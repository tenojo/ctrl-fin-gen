"""Original runs and retries form one complete, deduplicated evaluation set."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from linguistic_eval._files import digest, read_json, read_jsonl, write_json, write_text
from linguistic_eval.cli import main
from linguistic_eval.feature_extractor import extract_folder
from linguistic_eval.generation_sets import logical_generations
from linguistic_eval.kfa_support.corpus import generated_sources
from linguistic_eval.parser_checks import check_folder
from linguistic_eval.parser_process import parse_folder
from test_deterministic_workflow import CONSTRAINTS, TEXT, FakeParser


class LogicalGenerationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.experiment = self.root / 'experiments/pilot'
        self.output = self.root / 'evaluations/deterministic_checks/pilot'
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
        before = {str(path): path.read_bytes() for path in self.experiment.rglob('*') if path.is_file()}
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
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.experiment.rglob('*') if path.is_file()})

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
        extract_folder(self.output, allow_incomplete=True)
        check_folder(self.output, allow_incomplete=True)
        self.run_fixture('retry', [self.requests[1]], [('r2', 'completed')], parent='batch', mode='stream')
        parsed = self.parse(only_new=True)
        self.assertEqual((parsed[0]['reused'], parsed[0]['parsed']), (1, 1))
        extracted = extract_folder(self.output, only_new=True)
        checked = check_folder(self.output, only_new=True)
        self.assertEqual((extracted['reused'], extracted['extracted']), (1, 1))
        self.assertEqual((checked['reused'], checked['checked']), (1, 1))

    def test_existing_separate_retry_parses_are_reused_and_legacy_retry_folders_are_ignored(self):
        self.parse()
        canonical = self.output / 'batch'
        legacy = self.output / 'retry'
        index = read_json(canonical / 'constraints.json')
        retry_entry = index['texts'][1]
        write_json(legacy / 'constraints.json', {'texts': [retry_entry], 'source_folder': str(self.retry)})
        for suffix in ('.conllu', '.json'):
            path = canonical / 'conllus' / (retry_entry['text_id'] + suffix)
            target = legacy / 'conllus' / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
        index['texts'] = index['texts'][:1]
        index.pop('logical_generation')
        index.pop('retry_generations')
        write_json(canonical / 'constraints.json', index)
        calls = len(self.parser.calls)
        parsed = self.parse(only_new=True)
        self.assertEqual((parsed[0]['parsed'], parsed[0]['reused']), (0, 2))
        self.assertEqual(len(self.parser.calls), calls)
        self.assertTrue((legacy / 'conllus' / (retry_entry['text_id'] + '.conllu')).exists())
        self.assertEqual(extract_folder(self.output)['extracted'], 2)
        self.assertEqual(check_folder(self.output)['checked'], 2)
        self.assertEqual(check_folder(legacy)['checked'], 2)
        self.assertEqual(extract_folder(legacy / 'conllus')['extracted'], 2)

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
        with patch('linguistic_eval.trankit_support.TrankitParser', return_value=self.parser):
            self.assertEqual(call(['parse', '--input-folder', str(self.experiment)])[0]['parsed'], 2)
        self.assertEqual(call(['extract', '--input', str(self.output)])['extracted'], 2)
        self.assertEqual(call(['check', '--input', str(self.output)])['checked'], 2)

    def test_missing_retry_parse_or_stale_generation_selection_is_detected(self):
        self.parse()
        index = read_json(self.output / 'batch/constraints.json')
        index['texts'] = index['texts'][:1]
        write_json(self.output / 'batch/constraints.json', index)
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
        self.assertEqual(extract_folder(custom)['extracted'], 2)
        self.assertEqual(check_folder(custom)['checked'], 2)
