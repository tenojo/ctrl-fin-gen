"""Original runs and retries form one complete, deduplicated evaluation set."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from linguistic_eval._files import digest, read_json, read_jsonl, write_json, write_text
from linguistic_eval.cli import main
from linguistic_eval.cohorts import select_generated_cohort
from linguistic_eval.feature_extractor import extract_folder
from linguistic_eval.generation_sets import logical_generations
from linguistic_eval.kfa_main import main as kfa_main
from linguistic_eval.kfa_support.corpus import extract_corpus, generated_sources
from linguistic_eval.kfa_support.references import reference_sources
from linguistic_eval.parser_checks import check_folder
from linguistic_eval.parser_process import parse_folder
from test_deterministic_workflow import CONSTRAINTS, TEXT, FakeParser


class LogicalGenerationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.experiment = self.root / 'experiments/pilot'
        self.output = self.experiment / 'evaluations'
        write_json(self.experiment / 'template/template.json', {'constraints': {'wrong': 'mutable'}})
        self.requests = [{'request_id': f'r{i}', 'configuration_id': f'c{i}', 'repetition_index': 1,
                          'system_prompt': 'System', 'user_prompt': f'Prompt {i}',
                          'conditions': {'constraints': deepcopy(CONSTRAINTS)}} for i in (1, 2)]
        self.original = self.run_fixture('batch', self.requests, [('r1', 'completed'), ('r2', 'failed')])
        self.retry = self.run_fixture('retry', [self.requests[1]], [('r2', 'completed')], parent='batch', mode='stream')
        self.parser = FakeParser()

    def run_fixture(self, name, requests, outcomes, parent=None, mode='batch'):
        folder = self.experiment / 'generations' / name
        manifest = {'submission_id': name, 'samples': len(requests),
                    'settings': {'backend': 'openai', 'model': 'fixture-model', 'mode': mode},
                    'condition': {'constraints': {'wrong': 'snapshot'}}}
        if parent:
            manifest['retry_of'] = {'generation': parent, 'submission_id': parent}
        write_json(folder / 'manifest.json', manifest)
        write_text(folder / 'requests.jsonl', ''.join(json.dumps(row) + '\n' for row in requests))
        write_text(folder / 'results.jsonl', ''.join(json.dumps({
            'request_id': key, 'attempt_id': f'{name}-{key}', 'submission_id': name,
            'status': status, 'text': TEXT if status == 'completed' else '',
            'configuration_id': f'c{key[1:]}', 'repetition_index': 1,
        }) + '\n' for key, status in outcomes))
        return folder

    def parse(self, input_folder=None, **kwargs):
        return parse_folder(input_folder or self.original, parser=self.parser, **kwargs)

    def test_original_and_retry_input_both_resolve_to_one_complete_generation(self):
        def experiment_inputs():
            return {path: path.read_bytes() for path in self.experiment.rglob('*')
                    if path.is_file() and self.output not in path.parents}
        before = experiment_inputs()
        parsed = self.parse()
        self.assertEqual(len(parsed), 1)
        self.assertEqual((parsed[0]['parsed'], parsed[0]['completed_requests'], parsed[0]['expected_requests']), (2, 2, 2))
        self.assertEqual(parsed[0]['skipped_results'], 1)
        folder = self.output / 'batch'
        index = read_json(folder / 'constraints.json')
        self.assertEqual(index['generation'], 'batch')
        self.assertEqual(index['retry_generations'], ['retry'])
        self.assertTrue(index['complete'])
        self.assertEqual([row['request_id'] for row in index['texts']], ['r1', 'r2'])
        self.assertEqual([row['source_generation'] for row in index['texts']], ['batch', 'retry'])
        self.assertEqual([row['submission_id'] for row in index['texts']], ['batch', 'retry'])
        self.assertEqual(index['texts'][1]['constraints'], CONSTRAINTS)
        self.assertEqual(len(list((folder / 'conllus').glob('*.conllu'))), 2)
        self.assertFalse((self.output / 'retry').exists())
        second = self.parse(self.retry, only_new=True)
        self.assertEqual(second[0]['output_folder'], str(folder))
        self.assertEqual(second[0]['reused'], 2)
        self.assertEqual(before, experiment_inputs())

    def test_experiment_scope_covers_all_three_stages_without_retry_loops(self):
        parsed = self.parse(self.experiment)
        self.assertEqual(len(parsed), 1)
        extracted = extract_folder(self.output)
        checked = check_folder(self.output)
        self.assertEqual((extracted['extracted'], checked['checked'], checked['successes']), (2, 2, 2))
        reports = read_jsonl(self.output / 'batch/constraint_satisfaction.jsonl')
        self.assertEqual([row['source_generation'] for row in reports], ['batch', 'retry'])
        self.assertEqual(check_folder(self.output, only_new=True)['reused'], 2)

    def test_unrelated_generation_runs_remain_separate_logical_sets(self):
        self.run_fixture('other_model', self.requests, [('r1', 'completed'), ('r2', 'completed')])
        parsed = self.parse(self.experiment)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(sum(item['parsed'] for item in parsed), 4)
        self.assertEqual({Path(item['output_folder']).name for item in parsed}, {'batch', 'other_model'})
        self.assertEqual(extract_folder(self.output)['extracted'], 4)
        self.assertEqual(check_folder(self.output)['checked'], 4)

    def test_nested_retries_are_included_without_creating_extra_evaluation_folders(self):
        rows = read_jsonl(self.retry / 'results.jsonl')
        rows[0].update(status='failed', text='')
        write_text(self.retry / 'results.jsonl', json.dumps(rows[0]) + '\n')
        self.run_fixture('retry2', [self.requests[1]], [('r2', 'completed')], parent='retry', mode='stream')
        self.parse()
        index = read_json(self.output / 'batch/constraints.json')
        self.assertEqual(len(index['texts']), 2)
        self.assertEqual(index['texts'][1]['source_generation'], 'retry2')
        self.assertEqual(index['skipped_noncompleted'], 2)

    def test_completed_duplicates_do_not_inflate_the_dataset(self):
        rows = read_jsonl(self.original / 'results.jsonl')
        rows[1].update(status='completed', text=TEXT)
        write_text(self.original / 'results.jsonl', ''.join(json.dumps(row) + '\n' for row in rows))
        self.run_fixture('retry_again', [self.requests[1]], [('r2', 'completed')], parent='retry', mode='stream')
        self.parse()
        index = read_json(self.output / 'batch/constraints.json')
        self.assertEqual(len(index['texts']), 2)
        self.assertEqual(index['texts'][1]['source_generation'], 'batch')
        self.assertEqual(index['duplicate_completed_results'], 2)
        sources, selection = generated_sources(self.experiment)
        self.assertEqual(len(sources), 2)
        self.assertEqual(selection['excluded_duplicate_completed'], 2)

    def test_incomplete_generations_require_explicit_opt_in_at_each_stage(self):
        (self.retry / 'results.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, '1/2 requests completed'):
            self.parse()
        self.assertEqual(self.parser.calls, [])
        self.assertFalse(self.output.exists())
        partial = self.parse(allow_incomplete=True)
        self.assertFalse(partial[0]['complete'])
        for stage in (extract_folder, check_folder):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, 'incomplete'):
                stage(self.output / 'batch')
        extract_folder(self.output, allow_incomplete=True)
        self.assertEqual(check_folder(self.output, allow_incomplete=True)['checked'], 1)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            generated_sources(self.experiment)
        self.assertEqual(len(generated_sources(self.experiment, allow_incomplete=True)[0]), 1)

    def test_only_new_adds_a_retry_completion_without_reparsing_original_texts(self):
        shutil.rmtree(self.retry)
        self.parse(allow_incomplete=True)
        check_folder(self.output, allow_incomplete=True)
        self.run_fixture('retry', [self.requests[1]], [('r2', 'completed')], parent='batch', mode='stream')
        parsed = self.parse(only_new=True)
        self.assertEqual((parsed[0]['reused'], parsed[0]['parsed']), (1, 1))
        checked = check_folder(self.output, only_new=True)
        self.assertEqual((checked['measurements_reused'], checked['measured']), (1, 1))
        self.assertEqual((checked['reused'], checked['checked'], checked['successes']), (1, 1, 2))

    def test_existing_separate_retry_parses_are_reused_and_legacy_retry_folders_are_ignored(self):
        self.parse()
        canonical = self.output / 'batch'
        legacy = self.output / 'retry'
        index = read_json(canonical / 'constraints.json')
        retry_entry = index['texts'][1]
        write_json(legacy / 'constraints.json', {'texts': [retry_entry], 'source_folder': str(self.retry)})
        original_row, retry_row = read_jsonl(canonical / 'parses.jsonl')
        write_json(canonical / 'conllus' / (original_row['text_id'] + '.json'), original_row)
        write_json(legacy / 'conllus' / (retry_row['text_id'] + '.json'), retry_row)
        filename = retry_entry['text_id'] + '.conllu'
        (canonical / 'conllus' / filename).replace(legacy / 'conllus' / filename)
        (canonical / 'parses.jsonl').unlink()
        index['texts'] = index['texts'][:1]
        index.pop('logical_generation')
        index.pop('retry_generations')
        write_json(canonical / 'constraints.json', index)
        calls = len(self.parser.calls)
        parsed = self.parse(only_new=True)
        self.assertEqual((parsed[0]['parsed'], parsed[0]['reused']), (0, 2))
        self.assertEqual(len(self.parser.calls), calls)
        self.assertEqual(read_jsonl(canonical / 'parses.jsonl'), [original_row, retry_row])
        self.assertTrue((legacy / 'conllus' / filename).exists())
        self.assertEqual(extract_folder(self.output)['extracted'], 2)
        self.assertEqual(check_folder(self.output)['checked'], 2)
        self.assertEqual(check_folder(legacy)['checked'], 2)
        self.assertEqual(extract_folder(legacy / 'conllus')['extracted'], 2)

    def test_interrupted_parse_recovers_rows_and_publishes_one_row_per_text(self):
        folder = self.output / 'batch'
        original_parser = self.parser.parse
        with patch.object(self.parser, 'parse', side_effect=[original_parser(TEXT), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                self.parse()
        table = folder / 'parses.jsonl'
        checkpoint = folder / 'parses.jsonl.partial'
        self.assertFalse(table.exists())
        self.assertEqual(len(read_jsonl(checkpoint)), 1)
        with checkpoint.open('ab') as stream:
            stream.write(b'{"text_id":')  # Interrupted during a row write.
        result = self.parse(only_new=True)[0]
        self.assertEqual((result['reused'], result['parsed']), (1, 1))
        self.assertEqual([row['request_id'] for row in read_jsonl(table)], ['r1', 'r2'])
        self.assertFalse(checkpoint.exists())

    def test_kfa_uses_the_same_selection_and_keeps_retry_execution_provenance(self):
        self.parse()
        sources, selection = generated_sources(self.original, where={'settings.mode': 'batch'})
        self.assertEqual(len(sources), 2)
        self.assertEqual({row['generation'] for row in sources}, {'batch'})
        self.assertEqual({row['source_generation'] for row in sources}, {'batch', 'retry'})
        self.assertEqual(sources[1]['execution_settings']['mode'], 'stream')
        self.assertIn('/batch/conllus/', sources[1]['path'])
        self.assertEqual(len(generated_sources(self.retry)[0]), 2)
        only_retry = generated_sources(self.experiment, where={'execution_settings.mode': 'stream'})[0]
        self.assertEqual(len(only_retry), 1)

    def test_cohorts_separate_measured_failures_unavailable_and_stale_checks(self):
        requests = deepcopy(self.requests)
        requests[0]['conditions']['constraints']['length_constraints']['number_of_sentences'] = {'min': 3, 'max': 3}
        third = deepcopy(requests[1])
        third['request_id'] = 'r3'
        third_controls = third['conditions']['constraints']
        third_controls.pop('vocabulary_constraints')
        third_controls['length_constraints']['max_word_length'] = None
        generation = self.run_fixture('comparison', [*requests, third],
                                      [('r1', 'completed'), ('r2', 'completed'), ('r3', 'completed')])
        self.parser.conllu = self.parser.conllu.replace('\tkirja\t', '\t_\t')
        self.parse(generation)
        check_folder(self.output / 'comparison')
        options = dict(run_names=['comparison'], requested_controls=['Case=Par'])
        sources, cohort = generated_sources(self.experiment, **options, check_status='failed')
        self.assertEqual([row['request_id'] for row in sources], ['r1'])
        self.assertEqual(cohort['check_outcomes'], {'passed': 1, 'failed': 1, 'unavailable': 1, 'not-checked': 0})
        self.assertEqual(select_generated_cohort(self.experiment, **options, failed_controls=['kirja'])[1]['selected_completed'], 0)
        self.assertEqual(select_generated_cohort(self.experiment, run_names=['comparison'],
                                                requested_controls=['Tense=Pres'])[1]['selected_completed'], 0)
        self.assertEqual(select_generated_cohort(self.experiment, run_names=['comparison'],
                                                requested_controls=['max_word_length'])[1]['selected_completed'], 2)

        output = io.StringIO()
        flags = ['extract-generations', '--input', str(self.experiment), '--run', 'comparison',
                 '--failed-control', 'length_constraints:number_of_sentences']
        with redirect_stdout(output), patch('linguistic_eval.kfa_main.extract_corpus', return_value={}) as extract:
            self.assertEqual(kfa_main([*flags, '--without-parsebank', '--output', str(self.root / 'cohort.json')]), 0)
        self.assertEqual([row['request_id'] for row in extract.call_args.args[0]], ['r1'])

        conllu = Path(sources[0]['path'])
        conllu.write_bytes(conllu.read_bytes() + b'\n')
        flags = ['extract-generations', '--input', str(self.experiment), '--run', 'comparison', '--preview',
                 '--requested-control', 'Case=Par', '--check-status', 'not-checked']
        output = io.StringIO()
        with redirect_stdout(output), patch('linguistic_eval.kfa_main.extract_corpus') as extract:
            self.assertEqual(kfa_main(flags), 0)
            extract.assert_not_called()
        preview = json.loads(output.getvalue())
        self.assertEqual(preview['check_outcomes'], {'passed': 1, 'failed': 0, 'unavailable': 1, 'not-checked': 1})
        self.assertEqual(preview['selected_completed'], 1)

    @unittest.skipUnless(find_spec('numpy'), 'profile distance and KFA need NumPy')
    def test_comparison_file_previews_and_runs_each_input_separately(self):
        experiments, generations = [], []
        requests = deepcopy(self.requests)
        for request in requests:
            request['conditions']['constraints'] = {
                'length_constraints': {'number_of_sentences': {'min': 10, 'max': 10}},
            }
        self.parser.conllu *= 5
        self.experiment = self.root / 'experiments/baseline'
        write_json(self.experiment / 'template/template.json', {})
        baseline = self.run_fixture('model', requests, [('r1', 'completed'), ('r2', 'completed')])
        self.parse(baseline)
        sources, selection = generated_sources(baseline)
        extract_corpus(sources, self.root / 'baseline.json', cache_root=self.root / 'cache', selection=selection)
        for request in requests:
            request['conditions']['constraints']['vocabulary_constraints'] = {'items': ['kirja']}

        for name in ('first', 'second'):
            experiment = self.root / 'experiments' / name
            write_json(experiment / 'template/template.json', {})
            self.experiment = experiment
            generation = self.run_fixture('model', requests, [('r1', 'completed'), ('r2', 'completed')])
            self.parse(generation)
            check_folder(experiment)
            experiments.append(experiment)
            generations.append(generation)

        parsed_reference = self.root / 'news'
        write_text(parsed_reference / 'first.conllu', self.parser.conllu)
        write_text(parsed_reference / 'second.conllu', self.parser.conllu.replace('Sähkövirta', 'Sähkömittari'))
        sources, selection = reference_sources(parsed_reference, name='news', register='news')
        extract_corpus(sources, self.root / 'news.json', cache_root=self.root / 'cache',
                       snippet_sentences=10, selection=selection)
        definition = self.root / 'definitions/repeat.json'
        write_json(definition, {
            'cohorts': {'baseline': {'manifest': '../baseline.json'},
                        'selected': {'runs': 'model', 'requested_controls': ['kirja'], 'check_status': 'passed'}},
            'references': {'news': '../news.json'},
            'comparisons': {'key-features': {'generated': 'selected', 'reference': 'news'},
                            'profile': {'method': 'profile-distance', 'generated': ['baseline', 'selected'], 'reference': ['news'],
                                        'options': {'bootstrap': 2, 'human_splits': 2}}},
        })

        def call(*args, expected=0):
            output, errors = io.StringIO(), io.StringIO()
            with redirect_stdout(output), redirect_stderr(errors):
                status = kfa_main(['run-comparison', '--file', str(definition), *args])
            self.assertEqual(status, expected, errors.getvalue() + output.getvalue())
            return json.loads(output.getvalue())

        inputs = ['--input', str(experiments[0]), str(generations[1])]
        preview = call(*inputs, '--preview')
        self.assertEqual([row['cohorts']['selected']['selected_completed'] for row in preview['inputs']], [2, 2])
        self.assertTrue(all(not (experiment / 'analyses').exists() for experiment in experiments))

        result = call(*inputs)
        for item, experiment in zip(result['inputs'], experiments):
            cohort = item['cohorts']['selected']
            self.assertEqual(cohort['documents'], 2)
            self.assertIn(experiment / 'analyses', Path(cohort['manifest']).parents)
            kfa = Path(item['comparisons']['key-features']['output'])
            profile = Path(item['comparisons']['profile']['output'])
            self.assertTrue((kfa / 'kfa.csv').is_file())
            profile_inputs = read_json(profile / 'analysis.json')['inputs']
            self.assertEqual({row['path'] for row in profile_inputs},
                             {cohort['manifest'], str(self.root / 'baseline.json'), str(self.root / 'news.json')})

        rerun = call('--input', str(self.root / 'missing'), *inputs, '--comparison', 'key-features', expected=1)
        self.assertIn('error', rerun['inputs'][0])
        for item in rerun['inputs'][1:]:
            self.assertEqual(item['cohorts']['selected']['reused_documents'], 2)
            self.assertEqual(set(item['comparisons']), {'key-features'})

    def test_changed_retry_inputs_or_models_and_invalid_parent_lineage_fail(self):
        manifest_path = self.retry / 'manifest.json'
        original_manifest = read_json(manifest_path)
        for change in ('parent', 'parent_id', 'model', 'cycle'):
            manifest = deepcopy(original_manifest)
            if change == 'parent':
                manifest['retry_of']['generation'] = 'absent'
            elif change == 'parent_id':
                manifest['retry_of']['submission_id'] = 'wrong'
            elif change == 'model':
                manifest['settings']['model'] = 'different'
            else:
                manifest['retry_of'] = {'generation': 'retry', 'submission_id': 'retry'}
            write_json(manifest_path, manifest)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.parse()
        write_json(manifest_path, original_manifest)
        changed = deepcopy(self.requests[1])
        changed['user_prompt'] = 'changed'
        write_text(self.retry / 'requests.jsonl', json.dumps(changed) + '\n')
        with self.assertRaisesRegex(ValueError, 'changes the original request'):
            self.parse()

    def test_cli_accepts_experiment_level_inputs_for_all_three_stages(self):
        def call(args):
            output, errors = io.StringIO(), io.StringIO()
            with redirect_stdout(output), redirect_stderr(errors):
                code = main(args)
            self.assertEqual(code, 0, errors.getvalue())
            return json.loads(output.getvalue())
        legacy = self.root / 'evaluations/deterministic_checks/pilot/batch'
        self.parse(output_folder=legacy)
        other = self.run_fixture('other_model', self.requests, [('r1', 'completed'), ('r2', 'completed')])
        local = self.output / other.name
        with patch('linguistic_eval.trankit_support.TrankitParser', return_value=self.parser):
            parsed = call(['parse', '--input-folder', str(self.experiment), '--only-new'])
        self.assertEqual([(row['output_folder'], row['parsed'], row['reused']) for row in parsed],
                         [(str(legacy), 0, 2), (str(local), 2, 0)])
        self.assertEqual(call(['extract', '--input', str(self.experiment)])['extracted'], 4)
        self.assertEqual(call(['check', '--input', str(self.experiment)])['successes'], 4)
        self.assertEqual(call(['check', '--input', str(self.retry), '--only-new'])['reused'], 2)
        for folder in (legacy, local):
            self.assertEqual(len(read_jsonl(folder / 'constraint_satisfaction.jsonl')), 2)
        sources, selection = generated_sources(self.experiment)
        self.assertEqual(len(sources), 4)
        self.assertEqual({Path(row['path']).parent.parent for row in sources}, {legacy, local})
        self.assertEqual(set(selection['parse_roots']), {str(legacy.parent), str(self.output)})
        self.assertEqual(generated_sources(self.retry, parse_root=legacy.parent)[0], sources[:2])

        # An explicitly requested local evaluation takes priority once it exists.
        local_original = self.output / self.original.name
        self.parse(self.retry, output_folder=local_original)
        current, _ = generated_sources(self.retry)
        self.assertEqual({Path(row['path']).parent.parent for row in current}, {local_original})
        self.assertEqual(check_folder(legacy, only_new=True)['reused'], 2)

    def test_unavailable_retry_parse_or_stale_selection_is_detected(self):
        self.parse()
        extract_folder(self.output)
        folder = self.output / 'batch'
        report_path = folder / 'constraint_satisfaction.jsonl'
        self.assertEqual(check_folder(folder)['successes'], 2)
        sources, _ = generated_sources(self.retry)
        conllu = Path(sources[1]['path'])
        original = conllu.read_bytes()
        conllu.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'Stale/failed parse'):
            generated_sources(self.retry)
        checked = check_folder(folder, only_new=True)
        self.assertEqual((checked['reused'], checked['errors']), (1, 1))
        report = read_jsonl(report_path)[1]
        self.assertEqual((report['source_generation'], report['success']), ('retry', 0))
        self.assertIn('Parsed text has changed', report['error'])

        conllu.unlink()
        with self.assertRaisesRegex(ValueError, 'Missing saved parse'):
            generated_sources(self.retry)
        self.assertEqual(check_folder(folder, only_new=True)['errors'], 1)

        conllu.write_bytes(original)
        self.assertEqual(check_folder(folder, only_new=True)['successes'], 2)
        self.assertEqual(generated_sources(self.retry)[0], sources)

        index_path = folder / 'constraints.json'
        index = read_json(index_path)
        index['texts'] = index['texts'][:1]
        write_json(index_path, index)
        with self.assertRaisesRegex(ValueError, 'selection changed'):
            generated_sources(self.experiment)

    def test_changed_frozen_request_file_is_rejected_before_evaluation(self):
        path = self.retry / 'requests.jsonl'
        manifest = read_json(self.retry / 'manifest.json')
        manifest['request_plan_sha256'] = sha256(path.read_bytes()).hexdigest()
        write_json(self.retry / 'manifest.json', manifest)
        path.write_text(path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'frozen request plan has changed'):
            self.parse()
        self.assertFalse(self.output.exists())

    def test_old_unconsolidated_evaluations_require_parse_before_extract_or_check(self):
        self.parse()
        path = self.output / 'batch/constraints.json'
        index = read_json(path)
        index.pop('logical_generation')
        index.pop('complete')
        index['texts'] = index['texts'][:1]
        write_json(path, index)
        for stage in (extract_folder, check_folder):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, 'rerun parse'):
                stage(self.output / 'batch')

    def test_cli_partial_processing_requires_the_flag_on_each_stage(self):
        (self.retry / 'results.jsonl').write_text('')
        def call(args):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                return main(args)
        with patch('linguistic_eval.trankit_support.TrankitParser', return_value=self.parser):
            command = ['parse', '--input-folder', str(self.original)]
            self.assertEqual(call(command), 1)
            self.assertEqual(call(command + ['--allow-incomplete']), 0)
        for stage in ('extract', 'check'):
            command = [stage, '--input', str(self.output)]
            self.assertEqual(call(command), 1)
            self.assertEqual(call(command + ['--allow-incomplete']), 0)

    def test_custom_generation_output_names_work_for_extraction_and_checking(self):
        custom = self.root / 'custom-analysis'
        parsed = self.parse(output_folder=custom)
        self.assertEqual(parsed[0]['output_folder'], str(custom))
        scratch = self.root / 'precomputed'
        self.assertEqual(extract_folder(custom, scratch)['extracted'], 2)
        table = scratch / 'measurements.jsonl'
        report = self.root / 'report.jsonl'
        checked = check_folder(custom, features_folder=table, output_file=report)
        self.assertEqual((checked['successes'], checked['measurements_reused']), (2, 2))
        self.assertTrue(report.is_file())
        self.assertFalse((custom / 'measurements.jsonl').exists())
