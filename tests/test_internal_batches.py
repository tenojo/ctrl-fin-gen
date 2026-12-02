"""Neural batch configuration and isolated worker routing without model inference."""

import ast
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from linguistic_eval.args import parse_args
from linguistic_eval.cli import main
from linguistic_eval.trankit_support import TrankitParser
from linguistic_eval.trankit_support.internal_batches import configure_internal_batches
from linguistic_eval.trankit_support.parallel import TrankitParserPool


def fixture_pipeline(*, large=True, gpu=True):
    return SimpleNamespace(_config=SimpleNamespace(treebank_name='UD_Finnish-TDT',
                           embedding_name='xlm-roberta-large' if large else 'xlm-roberta-base'),
                           _tokbatchsize=6 if gpu else 2, _tagbatchsize=24 if gpu else 12)


class InternalBatchTests(unittest.TestCase):
    def configure(self, parser, **options):
        return configure_internal_batches(parser, tokenizer_overrides={}, tagger_overrides={}, **options)

    def test_omitted_options_preserve_cpu_gpu_and_base_defaults(self):
        for gpu, large, expected in [(True, True, (3, 8)), (False, True, (1, 4)), (True, False, (6, 24))]:
            parser = fixture_pipeline(gpu=gpu, large=large)
            before = (parser._tokbatchsize, parser._tagbatchsize)
            effective = self.configure(parser)
            self.assertEqual((effective['tokenizer'], effective['tagger']), expected)
            self.assertEqual((parser._tokbatchsize, parser._tagbatchsize), before)

    def test_requested_sizes_are_effective_not_reduced_by_upstream_divisors(self):
        for large in (True, False):
            for tokenizer, tagger in ((1, 1), (12, 32), (7, 19)):
                with self.subTest(large=large, tokenizer=tokenizer, tagger=tagger):
                    parser = fixture_pipeline(large=large)
                    actual = self.configure(parser, tokenizer_batch_size=tokenizer, tagger_batch_size=tagger)
                    self.assertEqual(actual, {'tokenizer': tokenizer, 'tagger': tagger})
                    self.assertEqual(parser._tokbatchsize, tokenizer * (2 if large else 1))
                    self.assertEqual(parser._tagbatchsize, tagger * (3 if large else 1))

    def test_one_override_is_local_to_its_instance_and_tables_are_not_modified(self):
        first, second = fixture_pipeline(), fixture_pipeline()
        tokenizer_table, tagger_table = {}, {'UD_Belarusian-HSE': 16}
        actual = configure_internal_batches(first, tokenizer_overrides=tokenizer_table,
                                            tagger_overrides=tagger_table, tagger_batch_size=32)
        self.assertEqual(actual, {'tokenizer': 3, 'tagger': 32})
        self.assertEqual(self.configure(second), {'tokenizer': 3, 'tagger': 8})
        self.assertEqual(tokenizer_table, {})
        self.assertEqual(tagger_table, {'UD_Belarusian-HSE': 16})

    def test_treebank_table_cannot_silently_ignore_an_override(self):
        tables = {'UD_Finnish-TDT': 48}
        parser = fixture_pipeline()
        actual = configure_internal_batches(parser, tokenizer_overrides={}, tagger_overrides=tables)
        self.assertEqual(actual['tagger'], 16)
        with self.assertRaisesRegex(RuntimeError, 'treebank override'):
            configure_internal_batches(parser, tokenizer_overrides={}, tagger_overrides=tables,
                                       tagger_batch_size=32)

    def test_invalid_options_rejected_before_any_worker_starts(self):
        for name in ('tokenizer_batch_size', 'tagger_batch_size'):
            for value in (0, -1, True, 1.5, '32'):
                with self.subTest(name=name, value=value), patch('subprocess.Popen') as spawn:
                    with self.assertRaises(ValueError):
                        TrankitParser(**{name: value})
                    with self.assertRaises(ValueError):
                        TrankitParserPool(workers=2, **{name: value})
                    spawn.assert_not_called()

    def test_cli_options_reach_each_entrypoint_and_reject_nonpositive_values(self):
        for command, source in [('parse-text', ['--text', 'Hei']), ('parse', ['--input-folder', 'fixture'])]:
            args = parse_args([command, *source, '--tokenizer-batch-size', '12', '--tagger-batch-size', '32'])
            self.assertEqual((args.tokenizer_batch_size, args.tagger_batch_size), (12, 32))
            for flag in ('--tokenizer-batch-size', '--tagger-batch-size'):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args([command, *source, flag, '0'])
        with patch('linguistic_eval.trankit_support.TrankitParser') as client, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            client.return_value.__enter__.return_value.parse.return_value = {'text': 'Hei'}
            self.assertEqual(main(['parse-text', '--text', 'Hei', '--device', 'cuda', '--tokenizer-batch-size', '12',
                                   '--tagger-batch-size', '32']), 0)
        self.assertEqual(client.call_args.kwargs['device'], 'cuda')
        self.assertEqual(client.call_args.kwargs['tokenizer_batch_size'], 12)
        self.assertEqual(client.call_args.kwargs['tagger_batch_size'], 32)

    def test_installed_trankit_loaders_receive_requested_sizes_without_loading_models(self):
        # Exercise the actual pinned methods with fake datasets and stop at the
        # DataLoader boundary. This is source-only: no NLP imports or inference.
        source = Path(__file__).resolve().parents[1] / '.venv-trankit/lib/python3.11/site-packages/trankit/pipeline.py'
        if not source.exists():
            self.skipTest('Pinned Trankit source not installed locally.')
        tree = ast.parse(source.read_text())
        pipeline_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Pipeline')
        sizes = []
        class ReachedLoader(Exception):
            pass
        def loader(dataset, *, batch_size, **kwargs):
            sizes.append(batch_size)
            raise ReachedLoader()
        dataset = Mock()
        namespace = {'tbname2tokbatchsize': {}, 'tbname2tagbatchsize': {},
                     'lang2treebank': {'finnish': 'UD_Finnish-TDT'}, 'tbname2max_input_length': {},
                     'TokenizeDatasetLive': Mock(return_value=dataset), 'TaggerDatasetLive': Mock(return_value=dataset),
                     'DataLoader': loader, 'deepcopy': lambda value: value}
        parser = fixture_pipeline()
        parser.active_lang = 'finnish'
        parser._config.wordpiece_splitter = None
        parser._load_adapter_weights = Mock()
        self.configure(parser, tokenizer_batch_size=12, tagger_batch_size=32)
        for name, value in [('_tokenize_doc', 'Hei'), ('_posdep_doc', [])]:
            method = next(node for node in pipeline_class.body if isinstance(node, ast.FunctionDef) and node.name == name)
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
            with self.assertRaises(ReachedLoader):
                namespace[name](parser, value)
        self.assertEqual(sizes, [12, 32])


if __name__ == '__main__':
    unittest.main()
