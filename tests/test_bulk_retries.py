"""Outcome-based retries across experiments need no hand-selected request IDs."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
import io
import json
from unittest.mock import patch

from ctrl_fin_gen.cli import main, parse_args
from ctrl_fin_gen.generation import collect_results, retry_generation, start_generation
from ctrl_fin_gen.models import GenerationSettings
from ctrl_fin_gen.retries import retry_experiments
from ctrl_fin_gen.storage import content_hash, read_json, read_jsonl, write_json
from support import FakeProvider, WorkspaceTest


class BulkRetryTests(WorkspaceTest):
    def setUp(self):
        super().setUp()
        self.source, self.source_provider = self.source_run('test')

    def source_run(self, experiment):
        self.create(experiment)
        settings = GenerationSettings('openai', 'saved-model', 2000, 'batch', {'reasoning_effort': 'none'})
        provider = FakeProvider(settings=settings)
        start_generation(self.root, experiment, 'batch', settings, 5, provider=provider)
        statuses = dict(zip([f'sample_{i:06d}' for i in range(1, 6)],
                            ['completed', 'failed', 'incomplete', 'refused', 'cancelled']))
        provider.batch_results = [replace(row, status=statuses[row.request_id]) for row in provider.batch_results]
        provider.job.status = 'completed'
        collect_results(self.root, experiment, 'batch', provider)
        return self.root / 'experiments' / experiment / 'generations/batch', provider

    def automatic(self, experiment='test', mode='stream', invalid=True, unknown=False, preview=True):
        return retry_experiments(self.root, experiment, 'batch', mode, invalid=invalid,
                                 unknown=unknown, preview=preview)

    def cli(self, args):
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = main(args, root=self.root)
        return code, json.loads(output.getvalue()) if output.getvalue() else None, errors.getvalue()

    def remove_result(self, key):
        path = self.source / 'results.jsonl'
        rows = [row for row in read_jsonl(path) if row['request_id'] != key]
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def test_preview_counts_selected_outcomes_without_provider_calls_or_writes(self):
        self.remove_result('sample_000002')
        before = {str(path): content_hash(path) for path in self.root.rglob('*') if path.is_file()}
        with patch('ctrl_fin_gen.generation.create_provider', side_effect=AssertionError('No API')):
            for invalid, unknown, expected in (
                (True, False, {'invalid': 3}),
                (False, True, {'unknown': 1}),
                (True, True, {'invalid': 3, 'unknown': 1}),
            ):
                with self.subTest(invalid=invalid, unknown=unknown):
                    result = self.automatic(invalid=invalid, unknown=unknown)
                    self.assertEqual(result['request_count'], sum(expected.values()))
                    summary = result['experiments'][0]
                    selected = {key: count for key, count in summary['selected_counts'].items() if count}
                    self.assertEqual(selected, expected)
                    self.assertEqual(summary['generation'], 'batch_retry_001')
                    self.assertEqual(summary['counts'], {'completed': 1, 'invalid': 3, 'unknown': 1, 'pending': 0})
                    self.assertEqual(summary['settings']['mode'], 'stream')
                    self.assertEqual(summary['settings']['provider_options'], {'reasoning_effort': 'none'})
        self.assertEqual(before, {str(path): content_hash(path) for path in self.root.rglob('*') if path.is_file()})

    def test_successful_retries_are_skipped_on_the_next_invocation(self):
        original = {p.name: content_hash(p) for p in self.source.iterdir() if p.is_file()}
        provider = FakeProvider(settings=GenerationSettings('openai', 'saved-model', 2000, 'stream'))
        with patch('ctrl_fin_gen.generation.create_provider', return_value=provider):
            first = self.automatic(preview=False)
        self.assertEqual(first['request_count'], 4)
        expected = read_jsonl(self.source / 'requests.jsonl')[1:]
        self.assertEqual([asdict(attempt.request) for attempt in provider.calls], expected)
        child = self.source.parent / 'batch_retry_001'
        self.assertEqual(read_json(child / 'manifest.json')['retry_of']['selection'], {'invalid': True, 'unknown': False})
        self.assertEqual(original, {p.name: content_hash(p) for p in self.source.iterdir() if p.is_file()})
        with patch('ctrl_fin_gen.generation.create_provider', side_effect=AssertionError('No duplicate calls')):
            again = self.automatic(preview=False, unknown=True)
        self.assertEqual(again['request_count'], 0)
        self.assertEqual(again['experiments'][0]['counts']['completed'], 5)
        self.assertFalse((self.source.parent / 'batch_retry_002').exists())

    def test_pending_batch_retries_are_collected_without_duplicate_submissions(self):
        provider = FakeProvider(settings=GenerationSettings('openai', 'saved-model', 2000, 'batch'))
        with patch('ctrl_fin_gen.generation.create_provider', return_value=provider):
            first = self.automatic(mode='batch', preview=False)
            pending = self.automatic(mode='batch', preview=False, unknown=True)
            self.assertEqual(provider.submissions, 1)
            self.assertEqual(first['request_count'], 4)
            self.assertEqual(pending['request_count'], 0)
            self.assertEqual(pending['experiments'][0]['counts']['pending'], 4)
            provider.job.status = 'completed'
            finished = self.automatic(mode='stream', preview=False, unknown=True)
        self.assertEqual(finished['request_count'], 0)
        self.assertEqual(finished['experiments'][0]['counts']['completed'], 5)
        self.assertEqual(provider.submissions, 1)

    def test_collect_reconciles_unknown_source_results_before_retrying_them(self):
        self.remove_result('sample_000001')
        self.assertEqual(self.automatic(invalid=False, unknown=True)['request_count'], 1)
        with patch('ctrl_fin_gen.generation.create_provider', return_value=self.source_provider):
            result = self.automatic(invalid=False, unknown=True, preview=False)
        self.assertEqual(result['request_count'], 0)
        self.assertEqual(self.source_provider.submissions, 1)
        self.assertEqual(len(read_jsonl(self.source / 'results.jsonl')), 5)

    def test_unknown_requests_are_retried_in_the_selected_mode_when_recovery_finds_no_result(self):
        self.remove_result('sample_000002')
        provider = FakeProvider()
        captured = []
        def factory(settings, workspace):
            captured.append(settings)
            return provider
        with patch('ctrl_fin_gen.retries.collect_results'), \
                patch('ctrl_fin_gen.generation.create_provider', side_effect=factory):
            result = self.automatic(invalid=False, unknown=True, mode='stream', preview=False)
        self.assertEqual(result['request_count'], 1)
        self.assertEqual([a.request.request_id for a in provider.calls], ['sample_000002'])
        self.assertEqual(captured[0].mode, 'stream')
        self.assertEqual(captured[0].model, 'saved-model')
        self.assertEqual(captured[0].provider_options, {'reasoning_effort': 'none'})
        lineage = read_json(self.source.parent / 'batch_retry_001/manifest.json')['retry_of']
        self.assertEqual(lineage['outcomes'][0]['category'], 'unknown')

    def test_retries_that_fail_again_are_selected_automatically_in_the_next_wave(self):
        first = FakeProvider(actions=[{'status': 'failed'}, {}, {}, {}])
        second = FakeProvider()
        with patch('ctrl_fin_gen.generation.create_provider', return_value=first):
            self.automatic(preview=False)
        with patch('ctrl_fin_gen.generation.create_provider', return_value=second):
            result = self.automatic(mode='stream', preview=False)
        self.assertEqual(result['request_count'], 1)
        self.assertEqual([a.request.request_id for a in second.calls], ['sample_000002'])
        lineage = read_json(self.source.parent / 'batch_retry_002/manifest.json')['retry_of']
        self.assertEqual(lineage['outcomes'][0]['generation'], 'batch_retry_001')
        self.assertEqual(lineage['generation'], 'batch')

    def test_prior_manually_selected_successes_are_also_recognized(self):
        retry_generation(self.root, 'test', 'manual_retry', 'batch', ['sample_000002'],
                         mode='stream', provider=FakeProvider())
        result = self.automatic()
        self.assertEqual(result['request_count'], 3)
        self.assertEqual(result['experiments'][0]['counts']['completed'], 2)

    def test_unrelated_model_runs_do_not_mask_the_source_failures(self):
        provider = FakeProvider()
        start_generation(self.root, 'test', 'another_model', provider.settings, 5, provider=provider)
        self.assertEqual(self.automatic()['request_count'], 4)

    def test_one_command_can_retry_multiple_experiments_and_skip_missing_sources(self):
        self.source_run('pilot_a')
        self.source_run('pilot_b')
        self.create('pilot_missing')
        providers = [FakeProvider(), FakeProvider()]
        with patch('ctrl_fin_gen.generation.create_provider', side_effect=providers):
            code, result, error = self.cli(['generate', 'pilot_*', '--resume', 'batch',
                                          '--retry-mode', 'stream', '--retry-invalid'])
        self.assertEqual(code, 0, error)
        self.assertEqual(result['experiments_matched'], 3)
        self.assertEqual(result['request_count'], 8)
        self.assertEqual([len(provider.calls) for provider in providers], [4, 4])
        self.assertEqual(result['experiments'][-1]['status'], 'source_missing')

    def test_bulk_processing_continues_after_one_error_and_reports_failure(self):
        source_a, _ = self.source_run('pilot_a')
        self.source_run('pilot_b')
        (source_a / '.lock').write_text('writer')
        provider = FakeProvider()
        with patch('ctrl_fin_gen.generation.create_provider', return_value=provider):
            code, result, error = self.cli(['generate', 'pilot_*', '--resume', 'batch',
                                          '--retry-mode', 'stream', '--retry-invalid'])
        self.assertEqual(code, 1)
        self.assertEqual(result['experiments'][0]['status'], 'error')
        self.assertEqual(len(provider.calls), 4)
        self.assertEqual(result['experiments'][1]['status'], 'completed')

    def test_known_running_batches_are_pending_rather_than_unknown(self):
        (self.source / 'results.jsonl').write_text('')
        state = read_json(self.source / 'state.json')
        state['job']['status'] = 'in_progress'
        write_json(self.source / 'state.json', state)
        result = self.automatic(unknown=True)
        self.assertEqual(result['request_count'], 0)
        self.assertEqual(result['experiments'][0]['counts']['pending'], 5)

    def test_unknown_requests_work_without_a_result_file_or_saved_batch_handle(self):
        (self.source / 'results.jsonl').unlink()
        state = read_json(self.source / 'state.json')
        state.update(job=None, status='submitting')
        write_json(self.source / 'state.json', state)
        result = self.automatic(invalid=False, unknown=True)
        self.assertEqual(result['request_count'], 5)
        self.assertEqual(result['experiments'][0]['selected_counts'], {'unknown': 5})

    def test_locked_retry_writers_are_not_duplicated(self):
        provider = FakeProvider(settings=GenerationSettings('openai', 'saved-model', 2000, 'batch'))
        with patch('ctrl_fin_gen.generation.create_provider', return_value=provider):
            self.automatic(mode='batch', preview=False)
        child = self.source.parent / 'batch_retry_001'
        (child / '.lock').write_text('writer')
        result = self.automatic(unknown=True)
        self.assertEqual(result['request_count'], 0)
        self.assertEqual(result['experiments'][0]['counts']['pending'], 4)

    def test_cli_selectors_and_mode_are_validated(self):
        for flags in (['--retry-invalid'], ['--retry-unknown'], ['--retry-invalid', '--retry-unknown']):
            args = parse_args(['generate', 'pilot_*', '--resume', 'batch', '--retry-mode', 'stream', *flags])
            self.assertEqual(args.retry_mode, 'stream')
        bad = [
            ['generate', 'test', '--resume', 'batch', '--retry-mode', 'stream'],
            ['generate', 'test', '--retry-mode', 'stream', '--retry-invalid'],
            ['generate', 'test', '--resume', 'batch', '--retry-invalid'],
            ['generate', 'test', '--resume', 'batch', '--retry-mode', 'stream', '--retry-invalid', '--model', 'x'],
        ]
        for args in bad:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(args)

    def test_no_match_and_no_selectors_fail_without_provider_calls(self):
        with patch('ctrl_fin_gen.generation.create_provider', side_effect=AssertionError('No provider')):
            with self.assertRaisesRegex(ValueError, 'No experiments match'):
                self.automatic(experiment='not_here*')
            with self.assertRaisesRegex(ValueError, 'Choose --retry-invalid'):
                self.automatic(invalid=False)
