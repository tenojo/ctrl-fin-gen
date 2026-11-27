"""Explicit terminal retries preserve the source run and select only saved requests."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
import io
import json
from unittest.mock import patch

from ctrl_fin_gen.cli import main, parse_args
from ctrl_fin_gen.generation import (collect_results, prepare_retry, resume_generation,
                                    retry_generation, start_generation)
from ctrl_fin_gen.models import GenerationSettings
from ctrl_fin_gen.prepare import create_experiment
from ctrl_fin_gen.providers.base import ProviderError
from ctrl_fin_gen.sampling import prepare_sampling
from ctrl_fin_gen.storage import append_jsonl, content_hash, read_json, read_jsonl, write_json
from support import FakeProvider, WorkspaceTest


class RetryGenerationTests(WorkspaceTest):
    def setUp(self):
        super().setUp()
        self.create()
        self.failed = 'sample_000002'
        self.make_source('test')

    def make_source(self, experiment):
        settings = GenerationSettings('openai', 'saved-model', 2000, 'batch', {'reasoning_effort': 'none'})
        provider = FakeProvider(settings=settings)
        start_generation(self.root, experiment, 'batch', settings, 2, provider=provider)
        provider.batch_results[0] = replace(provider.batch_results[0], status='failed', text='',
                                           error={'code': 'invalid_prompt', 'message': 'Flagged prompt'})
        provider.job.status = 'completed'
        state = collect_results(self.root, experiment, 'batch', provider)
        self.assertEqual(state['successful_samples'], 1)
        self.source = self.root / 'experiments' / experiment / 'generations/batch'
        self.source_hashes = {p.name: content_hash(p) for p in self.source.iterdir() if p.is_file()}
        self.original = read_jsonl(self.source / 'requests.jsonl')[1]
        self.failed = self.original['request_id']

    def cli(self, args):
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = main(args, root=self.root)
        return code, json.loads(output.getvalue()) if output.getvalue() else None, errors.getvalue()

    def arguments(self):
        return ['generate', 'test', '--name', 'retry_stream', '--retry-from', 'batch',
                '--request-id', self.failed, '--stream']

    def test_preview_is_read_only_and_inherits_all_settings_except_mode(self):
        before = {str(p): content_hash(p) for p in self.root.rglob('*') if p.is_file()}
        with patch('ctrl_fin_gen.generation.create_provider', side_effect=AssertionError('No provider')):
            code, preview, error = self.cli(self.arguments() + ['--preview'])
        self.assertEqual(code, 0, error)
        self.assertEqual(preview['request_count'], 1)
        self.assertEqual(preview['settings'], {
            'backend': 'openai', 'model': 'saved-model', 'max_output_tokens': 2000,
            'mode': 'stream', 'provider_options': {'reasoning_effort': 'none'},
        })
        self.assertEqual(preview['requests'], [self.original])
        self.assertEqual(preview['retry_of']['outcomes'][0]['status'], 'failed')
        self.assertEqual(before, {str(p): content_hash(p) for p in self.root.rglob('*') if p.is_file()})

    def test_stream_retry_sends_only_one_unchanged_request_and_preserves_parent(self):
        provider = FakeProvider(settings=GenerationSettings('openai', 'saved-model', 2000, 'stream'))
        with patch('ctrl_fin_gen.generation.create_provider', return_value=provider):
            code, state, streamed = self.cli(self.arguments())
        self.assertEqual(code, 0, streamed)
        self.assertEqual(state['successful_samples'], 1)
        self.assertIn('Koulussa', streamed)
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(asdict(provider.calls[0].request), self.original)
        folder = self.root / 'experiments/test/generations/retry_stream'
        manifest = read_json(folder / 'manifest.json')
        source_manifest = read_json(self.source / 'manifest.json')
        self.assertEqual(manifest['samples'], 1)
        self.assertEqual(manifest['settings']['mode'], 'stream')
        self.assertNotEqual(manifest['submission_id'], source_manifest['submission_id'])
        result = read_jsonl(folder / 'results.jsonl')[0]
        parent_outcome = manifest['retry_of']['outcomes'][0]
        self.assertNotEqual(result['attempt_id'], parent_outcome['attempt_id'])
        self.assertEqual(manifest['retry_of']['submission_id'], source_manifest['submission_id'])
        self.assertEqual(manifest['retry_of']['generation'], 'batch')
        self.assertEqual(self.source_hashes, {p.name: content_hash(p) for p in self.source.iterdir() if p.is_file()})

    def test_completed_unknown_duplicate_and_uncollected_ids_are_rejected(self):
        for ids, message in ((['sample_000001'], 'already has a completed'),
                             (['absent'], 'not in the source'),
                             ([self.failed, self.failed], 'distinct'), ([], 'distinct')):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, message):
                prepare_retry(self.root, 'test', 'retry', 'batch', ids)
        (self.source / 'results.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'no terminal outcome'):
            prepare_retry(self.root, 'test', 'retry', 'batch', [self.failed])
        self.assertFalse((self.root / 'experiments/test/generations/retry').exists())

    def test_locked_changed_and_existing_source_or_destination_are_rejected(self):
        (self.source / '.lock').write_text('writer')
        with self.assertRaisesRegex(ValueError, 'locked'):
            prepare_retry(self.root, 'test', 'retry', 'batch', [self.failed])
        (self.source / '.lock').unlink()
        path = self.source / 'requests.jsonl'
        original = path.read_bytes()
        path.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'Frozen request plan has changed'):
            prepare_retry(self.root, 'test', 'retry', 'batch', [self.failed])
        path.write_bytes(original)
        with self.assertRaises(FileExistsError):
            prepare_retry(self.root, 'test', 'batch', 'batch', [self.failed])

    def test_current_template_changes_do_not_rewrite_saved_retry_inputs(self):
        self.template.write_text('{}')
        settings, requests, condition, lineage = prepare_retry(self.root, 'test', 'retry', 'batch', [self.failed])
        self.assertEqual(asdict(requests[0]), self.original)
        self.assertEqual(settings.mode, 'batch')
        self.assertEqual(condition, read_json(self.source / 'manifest.json')['condition'])

    def test_subsequent_refusal_is_retained_and_not_automatically_retried(self):
        provider = FakeProvider(actions=[{'status': 'refused', 'text': ''}])
        state = retry_generation(self.root, 'test', 'retry', 'batch', [self.failed],
                                 mode='stream', provider=provider)
        self.assertEqual(state['status'], 'completed_with_errors')
        resume_generation(self.root, 'test', 'retry', provider)
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(read_jsonl(self.root / 'experiments/test/generations/retry/results.jsonl')[0]['status'], 'refused')

    def test_interrupted_retry_resumes_its_own_frozen_stream_submission(self):
        def disconnect(attempt, events):
            raise ProviderError('Interrupted')
        provider = FakeProvider(actions=[disconnect])
        with self.assertRaises(ProviderError):
            retry_generation(self.root, 'test', 'retry', 'batch', [self.failed], mode='stream', provider=provider)
        state = resume_generation(self.root, 'test', 'retry', provider, retry_unknown=True)
        self.assertEqual(state['successful_samples'], 1)
        self.assertEqual(provider.calls[0].request, provider.calls[1].request)
        self.assertNotEqual(provider.calls[0].attempt_id, provider.calls[1].attempt_id)

    def test_subset_retry_works_for_sampled_experiment_without_relaxing_ordinary_plans(self):
        folder = self.root / 'build/words'
        prepare_sampling(folder, {'koulu': 1, 'kirja': 1}, 1, 2,
                         settings=GenerationSettings('openai', 'selector', 100))
        for i, lemma in enumerate(('koulu', 'kirja'), 1):
            append_jsonl(folder / 'selections.jsonl', {'selection_id': f'selection_{i:06d}',
                                                      'items': [lemma], 'theme': f'Teema {i}'})
        state = read_json(folder / 'state.json')
        write_json(folder / 'state.json', {**state, 'status': 'completed'})
        inputs = create_experiment(self.root, 'sampled', 'template_pilot', lemma_sampling=folder)
        self.make_source('sampled')
        with self.assertRaisesRegex(ValueError, 'External requests differ'):
            start_generation(self.root, 'sampled', 'ordinary', GenerationSettings('openai', 'x', 100),
                             requests=[inputs.requests[1]])
        provider = FakeProvider()
        retry_generation(self.root, 'sampled', 'retry', 'batch', [self.failed], mode='stream', provider=provider)
        self.assertEqual([a.request for a in provider.calls], [inputs.requests[1]])

    def test_multiple_failed_requests_preserve_source_plan_order(self):
        results = read_jsonl(self.source / 'results.jsonl')
        for row in results:
            row.update(status='incomplete', text='partial')
        (self.source / 'results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in results))
        settings, plan, condition, lineage = prepare_retry(
            self.root, 'test', 'retry', 'batch', ['sample_000002', 'sample_000001'])
        self.assertEqual([r.request_id for r in plan], ['sample_000001', 'sample_000002'])
        self.assertEqual(len(lineage['outcomes']), 2)

    def test_cli_rejects_ambiguous_retry_overrides_before_execution(self):
        cases = [
            ['generate', 'test', '--retry-from', 'batch', '--request-id', self.failed],
            ['generate', 'test', '--name', 'retry', '--retry-from', 'batch'],
            self.arguments() + ['--samples', '1'], self.arguments() + ['--model', 'different'],
            self.arguments() + ['--reasoning-effort', 'low'], self.arguments() + ['--requests', 'file'],
            self.arguments() + ['--retry-unknown'],
            ['generate', 'test', '--resume', 'batch', '--request-id', self.failed],
            ['generate', 'test', '--request-id', self.failed], ['generate', 'test', '--preview'],
        ]
        for args in cases:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(args)
