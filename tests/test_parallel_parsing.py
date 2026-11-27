"""CPU concurrency, resumable saved parsing, and read-only timing on fixtures."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from threading import Barrier, Lock, get_ident
import unittest
from unittest.mock import Mock, patch

from linguistic_eval._files import read_json, read_jsonl, write_json, write_text
from linguistic_eval.args import parse_args
from linguistic_eval.cli import main
from linguistic_eval.feature_extractor import extract_folder
from linguistic_eval.parser_process import parse_folder
from linguistic_eval.parser_checks import check_folder
from linguistic_eval.parsing_benchmark import benchmark_parsing
from linguistic_eval.trankit_support.parallel import TrankitParserPool


GOOD = '# text = Hei\n1\tHei\thei\tINTJ\t_\t_\t0\troot\t_\t_\n\n'


class PoolTests(unittest.TestCase):
    def test_independent_clients_overlap_keep_order_reuse_and_close(self):
        clients, lock, barrier = [], Lock(), Barrier(2)

        class Client:
            def __init__(self, **options):
                self.owner, self.options = get_ident(), options
                self.closed, self.started, self.calls = False, 0, []
                self.metadata = {'owner': self.owner}
                with lock:
                    clients.append(self)

            def start(self):
                self.started += 1

            def parse(self, text):
                self.assert_owner()
                self.calls.append(text)
                # Neither can proceed until the other model is also parsing.
                barrier.wait(timeout=5)
                if text == 'bad':
                    raise RuntimeError('fixture failure')
                return {'text': text, 'conllu': GOOD}

            def assert_owner(self):
                if get_ident() != self.owner:
                    raise AssertionError('Model shared across coordinator threads')

            def close(self):
                self.closed = True

        with patch('linguistic_eval.trankit_support.parallel.TrankitParser', Client):
            with TrankitParserPool(workers=2, threads=8, device='cpu') as parser:
                self.assertEqual(parser.parse_many([]), [])
                self.assertEqual(clients, [])
                parser.start()
                self.assertEqual(len(clients), 2)
                self.assertTrue(all(client.started == 1 for client in clients))
                for texts in (['first', 'second'], ['bad', 'last']):
                    outcomes = parser.parse_many(texts)
                    self.assertEqual(outcomes[-1]['result']['text'], texts[-1])
                self.assertIn('error', outcomes[0])
                self.assertEqual(parser.metadata['threads_per_worker'], 4)
                self.assertEqual({client.options['threads'] for client in clients}, {4})
                self.assertEqual(len(clients), 2)
            self.assertTrue(all(client.closed for client in clients))
            parser.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                parser.parse('new')

    def test_slurm_budget_is_shared_and_gpu_process_duplication_rejected(self):
        with patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': '8'}):
            parser = TrankitParserPool(workers=4, device='cpu')
            self.assertEqual((parser.threads, parser.total_threads), (2, 8))
            parser.close()
        with patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': ''}):
            self.assertEqual(TrankitParserPool(workers=4, device='cpu').threads, 1)
        for options in ({'workers': 0}, {'workers': 4, 'threads': 2}, {'workers': 2, 'device': 'cuda'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                TrankitParserPool(**options)

    def test_cleanup_after_worker_startup_error(self):
        clients = []
        class Client:
            def __init__(self, **kwargs):
                clients.append(self)
                self.closed = False
            def start(self):
                raise RuntimeError('fixture startup failure')
            def close(self):
                self.closed = True
        with patch('linguistic_eval.trankit_support.parallel.TrankitParser', Client):
            with self.assertRaisesRegex(RuntimeError, 'startup failure'):
                with TrankitParserPool(workers=2, threads=2, device='cpu') as parser:
                    parser.start()
        self.assertEqual(len(clients), 2)
        self.assertTrue(all(client.closed for client in clients))


class SavedBatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.experiment = self.root / 'experiments/pilot'
        self.original = self.experiment / 'generations/batch'
        self.output = self.root / 'evaluations/pilot'
        write_json(self.experiment / 'template/template.json', {})
        self.requests = [{'request_id': f'r{i}', 'conditions': {'constraints': {}}} for i in range(7)]
        write_json(self.original / 'manifest.json', {'submission_id': 'original'})
        write_text(self.original / 'requests.jsonl', ''.join(json.dumps(row) + '\n' for row in self.requests))
        rows = [{'request_id': f'r{i}', 'attempt_id': f'a{i}', 'status': 'completed' if i != 3 else 'failed',
                 'text': f'Text {i}' if i != 3 else ''} for i in range(7)]
        write_text(self.original / 'results.jsonl', ''.join(json.dumps(row) + '\n' for row in rows))
        retry = self.experiment / 'generations/retry'
        write_json(retry / 'manifest.json', {'submission_id': 'retry',
                   'retry_of': {'generation': 'batch', 'submission_id': 'original'}})
        write_text(retry / 'requests.jsonl', json.dumps(self.requests[3]) + '\n')
        write_text(retry / 'results.jsonl', json.dumps({'request_id': 'r3', 'attempt_id': 'retry3',
                   'status': 'completed', 'text': 'Text 3'}) + '\n')
        self.calls, self.fail = [], set()

        class Parser:
            workers, threads, device = 2, 4, 'cpu'
            metadata = {'device': 'cpu'}
            start = Mock()
            last_batch = {}
            def parse(parser, text):
                self.calls.append(text)
                if text in self.fail:
                    raise RuntimeError('fixture failure')
                return {'text': text, 'conllu': GOOD, 'parser': parser.metadata}
            def parse_many(parser, texts):
                self.calls.append(texts)
                return [{'error': 'fixture failure'} if text in self.fail else
                        {'result': {'text': text, 'conllu': GOOD, 'parser': parser.metadata}} for text in texts]
        self.parser = Parser()

    def parse(self, **kwargs):
        return parse_folder(self.original, self.output, parser=self.parser, **kwargs)[0]

    def test_full_groups_partial_tail_and_retry_source_mapping(self):
        before = {str(path): path.read_bytes() for path in self.experiment.rglob('*') if path.is_file()}
        result = self.parse(batch_size=2)
        self.assertEqual((result['parsed'], result['errors'], result['batches']), (7, 0, 2))
        self.assertEqual(self.calls, [[f'Text {i}' for i in range(4)], [f'Text {i}' for i in range(4, 7)]])
        index = read_json(self.output / 'constraints.json')
        self.assertTrue(index['complete'])
        self.assertEqual(index['retry_generations'], ['retry'])
        sidecars = [read_json(self.output / 'conllus' / (row['text_id'] + '.json')) for row in index['texts']]
        self.assertEqual(sidecars[3]['source_generation'], 'retry')
        self.assertEqual(sidecars[3]['attempt_id'], 'retry3')
        self.assertEqual(sidecars[3]['execution']['batch_size'], 2)
        self.assertEqual(sidecars[3]['batch']['text_ids'], [row['text_id'] for row in index['texts'][:4]])
        self.assertEqual(extract_folder(self.output)['extracted'], 7)
        self.assertEqual(check_folder(self.output)['checked'], 7)
        reports = read_jsonl(self.output / 'constraint_satisfaction.jsonl')
        self.assertEqual([row['request_id'] for row in reports], [f'r{i}' for i in range(7)])
        self.assertEqual(reports[3]['source_generation'], 'retry')
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.experiment.rglob('*') if path.is_file()})

    def test_cached_gaps_errors_and_batch_configuration_changes(self):
        self.parse(batch_size=2)
        index = read_json(self.output / 'constraints.json')
        for number in (1, 3, 6):
            (self.output / 'conllus' / (index['texts'][number]['text_id'] + '.conllu')).unlink()
        self.calls.clear()
        self.fail.add('Text 3')
        result = self.parse(batch_size=2, only_new=True)
        self.assertEqual((result['parsed'], result['reused'], result['errors']), (2, 4, 1))
        self.assertEqual(self.calls, [['Text 1', 'Text 3', 'Text 6']])
        self.calls.clear()
        self.fail.clear()
        result = self.parse(batch_size=2, only_new=True)
        self.assertEqual((result['parsed'], result['reused']), (1, 6))
        self.assertEqual(self.calls, ['Text 3'])
        self.calls.clear()
        self.assertEqual(self.parse(batch_size=2, only_new=True)['reused'], 7)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.parse(batch_size=1, only_new=True)['parsed'], 7)

    def test_all_cached_does_not_start_a_parallel_model(self):
        self.parse()
        with patch('linguistic_eval.trankit_support.parallel.TrankitParser') as client:
            with TrankitParserPool(workers=2, threads=8, device='cpu') as parser:
                result = parse_folder(self.original, self.output, parser=parser, only_new=True)[0]
            self.assertEqual(result['reused'], 7)
            client.assert_not_called()

    def test_neural_batch_changes_invalidate_cache_in_both_directions(self):
        self.parse(batch_size=2)
        self.parser.tokenizer_batch_size, self.parser.tagger_batch_size = 12, 32
        self.assertEqual(self.parse(batch_size=2, only_new=True)['parsed'], 7)
        index = read_json(self.output / 'constraints.json')
        metadata = read_json(self.output / 'conllus' / (index['texts'][0]['text_id'] + '.json'))
        self.assertEqual(metadata['execution']['tokenizer_batch_size'], 12)
        self.assertEqual(metadata['execution']['tagger_batch_size'], 32)
        self.calls.clear()
        self.assertEqual(self.parse(batch_size=2, only_new=True)['reused'], 7)
        self.assertEqual(self.calls, [])
        self.parser.tagger_batch_size = 64
        self.assertEqual(self.parse(batch_size=2, only_new=True)['parsed'], 7)
        self.parser.tokenizer_batch_size, self.parser.tagger_batch_size = None, None
        self.assertEqual(self.parse(batch_size=2, only_new=True)['parsed'], 7)

    def test_benchmark_warms_up_separately_reports_differences_and_writes_nothing(self):
        before = {str(path): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        changed = GOOD.replace('\tINTJ\t', '\tNOUN\t')
        self.parser.workers = 1
        self.parser.parse_many = lambda texts: [{'result': {'text': text, 'conllu': changed}} for text in texts]
        messages = []
        report = benchmark_parsing(self.original, parser=self.parser, batch_sizes=[1, 2], limit=4,
                                   progress=messages.append)
        self.parser.start.assert_called_once()
        self.assertGreaterEqual(report['startup_seconds'], 0)
        self.assertEqual(report['sample_size'], 4)
        self.assertEqual(len(self.calls), 5)  # One warm-up plus four timed individual parses.
        self.assertTrue(report['measurements'][0]['all_outputs_identical_to_first_setting'])
        self.assertEqual(len(report['measurements'][1]['conllu_differences_vs_first_setting']), 4)
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.root.rglob('*') if path.is_file()})
        self.assertFalse(self.output.exists())

    def test_cli_parallel_routing_invalid_options_and_existing_report_protection(self):
        with patch('linguistic_eval.trankit_support.parallel.TrankitParserPool') as backend, \
                patch('linguistic_eval.parser_process.parse_folder', return_value=[{'errors': 0}]) as parse, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(['parse', '--input-folder', str(self.original), '--workers', '2',
                                   '--threads', '8', '--batch-size', '3']), 0)
            self.assertEqual(backend.call_args.kwargs['workers'], 2)
            self.assertEqual(backend.call_args.kwargs['threads'], 8)
            self.assertEqual(parse.call_args.kwargs['batch_size'], 3)
        for flags in (['--workers', '0'], ['--workers', '4', '--threads', '2'], ['--batch-size', '0']):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(['parse', '--input-folder', str(self.original)] + flags)
        report = self.root / 'benchmark.json'
        report.write_text('original report')
        with patch('linguistic_eval.trankit_support.TrankitParser') as backend, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(['benchmark', '--input-folder', str(self.original), '--output', str(report)]), 1)
            backend.assert_not_called()
        self.assertEqual(report.read_text(), 'original report')


if __name__ == '__main__':
    unittest.main()
