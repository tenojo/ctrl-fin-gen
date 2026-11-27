"""Sampler CLI lifecycle, source reuse, and local validation."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ctrl_fin_gen.cli import main
from ctrl_fin_gen.sampling import load_sampling_source
from ctrl_fin_gen.storage import read_json, read_jsonl
from ctrl_fin_gen.stratification import Stratification
from support import FakeProvider


class SamplingCLITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'words.csv').write_text(
            'lemma;selected\nruoho#vartinen;1\nkoulu;1\npuu;0\n', encoding='utf-8',
        )

    def cli(self, args):
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = main(args, root=self.root)
        return code, output.getvalue(), errors.getvalue()

    def prepare_args(self):
        return ['sample', 'prepare', 'sampler', '--source', 'words.csv', '--features', '1',
                '--generations', '2', '--where', 'selected=1', '--backend', 'openai',
                '--model', 'test-model', '--reasoning-effort', 'none']

    def test_prepare_report_and_execute_are_separate(self):
        with patch.dict('sys.modules', {'openai': None}):
            code, output, errors = self.cli(self.prepare_args())
        self.assertEqual(code, 0, errors)
        self.assertEqual(json.loads(output)['status'], 'prepared')
        manifest = read_json(self.root / 'sampler/manifest.json')
        self.assertEqual(manifest['plan']['targets'], {'ruohovartinen': 1, 'koulu': 1})
        self.assertEqual(manifest['settings']['provider_options'], {'reasoning_effort': 'none'})
        self.assertEqual(self.cli(['sample', 'report', 'sampler'])[0], 0)
        provider = FakeProvider(actions=[
            {'text': '{"items":["ruohovartinen"],"theme":"Niityllä"}'},
            {'text': '{"items":["koulu"],"theme":"Välitunti"}'},
        ])
        with patch('ctrl_fin_gen.sampling_responses.create_sampling_provider', return_value=provider):
            code, output, errors = self.cli(['sample', 'run', 'sampler'])
            self.assertEqual(code, 0, errors)
            self.assertEqual(json.loads(output)['status'], 'completed')
            self.assertEqual(self.cli(['sample', 'run', 'sampler'])[0], 0)
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(len(read_jsonl(self.root / 'sampler/selections.jsonl')), 2)

    def test_saved_plan_can_be_reused_without_original_csv(self):
        self.assertEqual(self.cli(self.prepare_args())[0], 0)
        (self.root / 'words.csv').unlink()
        code, output, errors = self.cli([
            'sample', 'prepare', 'second', '--source', 'sampler/manifest.json',
            '--backend', 'openai', '--model', 'test-model',
        ])
        self.assertEqual(code, 0, errors)
        self.assertEqual(read_json(self.root / 'second/manifest.json')['plan'],
                         read_json(self.root / 'sampler/manifest.json')['plan'])

    def test_item_count_names_lemma_count_and_does_not_add_morphosyntax(self):
        arguments = self.prepare_args()
        arguments[arguments.index('--features')] = '--items-per-generation'
        code, _, errors = self.cli(arguments)
        self.assertEqual(code, 0, errors)
        provider = FakeProvider(actions=[
            {'text': '{"items":["ruohovartinen"],"theme":"Niityllä"}'},
            {'text': '{"items":["koulu"],"theme":"Välitunti"}'},
        ])
        with patch('ctrl_fin_gen.sampling_responses.create_sampling_provider', return_value=provider):
            self.assertEqual(self.cli(['sample', 'run', 'sampler'])[0], 0)
        request = provider.calls[0].request
        payload = json.loads(request.user_prompt)
        self.assertEqual(payload['items_per_generation'], 1)
        self.assertEqual([row['item'] for row in payload['item_coverage']], ['ruohovartinen', 'koulu'])
        self.assertEqual(set(request.conditions), {'sampling'})
        self.assertNotIn('linguistic_constraints', request.conditions)

    def test_raw_source_requires_a_count_but_saved_plan_rejects_conflicting_count(self):
        arguments = self.prepare_args()
        position = arguments.index('--features')
        del arguments[position:position + 2]
        code, _, errors = self.cli(arguments)
        self.assertEqual(code, 1)
        self.assertIn('number of lemmas', errors)
        self.assertEqual(self.cli(self.prepare_args())[0], 0)
        code, _, errors = self.cli([
            'sample', 'prepare', 'second', '--source', 'sampler/manifest.json',
            '--items-per-generation', '2', '--backend', 'openai', '--model', 'test-model',
        ])
        self.assertEqual(code, 1)
        self.assertIn('different generation/feature counts', errors)

    def test_vllm_preparation_does_not_enable_it_for_text_generation(self):
        from ctrl_fin_gen.providers import PROVIDERS
        code, _, errors = self.cli([
            'sample', 'prepare', 'local', '--source', 'words.csv', '--features', '1',
            '--backend', 'vllm_server', '--model', 'local-model', '--vllm-base-url', 'http://unit.test/v1',
        ])
        self.assertEqual(code, 0, errors)
        self.assertNotIn('vllm_server', PROVIDERS)

    def test_bad_filters_and_foreign_provider_options_fail_without_creating_run(self):
        for extra in [['--where', 'broken'], ['--where', 'selected=0'],
                      ['--vllm-base-url', 'http://unit.test/v1']]:
            with self.subTest(extra=extra):
                code, _, errors = self.cli(self.prepare_args() + extra)
                self.assertEqual(code, 1)
                self.assertFalse((self.root / 'sampler').exists())

    def test_json_items_targets_and_full_plans(self):
        source = self.root / 'source.json'
        for value in [['Case=Ine', 'SCONJ'], {'Case=Ine': 500, 'SCONJ': 500},
                      {'number_of_generations': 1000, 'number_of_features': 1,
                       'targets': {'Case=Ine': 500, 'SCONJ': 500}, 'seed': None}]:
            with self.subTest(value=value):
                source.write_text(json.dumps(value), encoding='utf-8')
                loaded, provenance = load_sampling_source(source)
                if isinstance(loaded, Stratification):
                    self.assertEqual(loaded.targets, value['targets'])
                else:
                    self.assertEqual(loaded, value)
                self.assertEqual(provenance['path'], str(source))
        source.write_text('false', encoding='utf-8')
        with self.assertRaises(ValueError):
            load_sampling_source(source)

    def test_random_cli_needs_no_model_and_can_select_morphosyntax_locally(self):
        source = self.root / 'features.json'
        source.write_text('["Case=Ine", "SCONJ", "PronType=Rel"]', encoding='utf-8')
        with patch.dict('sys.modules', {'openai': None}):
            code, _, errors = self.cli([
                'sample', 'prepare', 'local', '--source', 'features.json', '--features', '2',
                '--generations', '12', '--kind', 'features', '--method', 'random', '--seed', '2',
            ])
            self.assertEqual(code, 0, errors)
            code, output, errors = self.cli(['sample', 'run', 'local'])
        self.assertEqual(code, 0, errors)
        self.assertEqual(json.loads(output)['status'], 'completed')
        self.assertTrue(all(item['actual'] == 8 for item in json.loads(output)['items'].values()))

    def test_organize_command_is_local_and_does_not_change_progress(self):
        self.assertEqual(self.cli(self.prepare_args())[0], 0)
        before = (self.root / 'sampler/state.json').read_bytes()
        with patch.dict('sys.modules', {'openai': None}):
            code, output, errors = self.cli(['sample', 'organize', 'sampler'])
        self.assertEqual(code, 0, errors)
        self.assertEqual(json.loads(output)['moved'], {'requests': 0, 'results': 0, 'events': 0})
        self.assertEqual((self.root / 'sampler/state.json').read_bytes(), before)
