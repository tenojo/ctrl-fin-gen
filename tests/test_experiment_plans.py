"""Completed sampler builds become experiments without any provider operations."""

from dataclasses import asdict, replace
import io
import json
import shutil
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch
from collections import Counter

from ctrl_fin_gen.cli import main
from ctrl_fin_gen.experiment_plans import load_completed_sampling, preview_experiment
from ctrl_fin_gen.generation import collect_results, start_generation, resume_generation
from ctrl_fin_gen.models import GenerationSettings
from ctrl_fin_gen.prepare import create_experiment, load_experiment, prepare_requests
from ctrl_fin_gen.prompts import build_messages
from ctrl_fin_gen.providers.base import ProviderError
from ctrl_fin_gen.sampling import prepare_sampling
from ctrl_fin_gen.storage import append_jsonl, content_hash, read_json, read_jsonl, write_json
from support import WorkspaceTest, FakeProvider


class ExperimentPlanTests(WorkspaceTest):
    def setUp(self):
        super().setUp()
        self.system = 'third_grade_science_pilot_actual'
        self.values = {'constraints': {'length_constraints': {'number_of_sentences': {'min': 10, 'max': 10}}}}
        self.words = self.build('words', 'lemmas', [['koulu'], ['kirja'], ['puu'], ['koulu']])
        self.features = self.build('features', 'features', [['Case=Ine'], ['SCONJ'], ['nsubj'], ['PartForm=Pres']])

    def build(self, name, kind, sets, method=None, targets=None):
        method = method or ('llm' if kind == 'lemmas' else 'random')
        folder = self.root / 'build' / name
        counts = dict(Counter(item for items in sets for item in items)) if targets is None else targets
        prepare_sampling(folder, counts, len(sets[0]), len(sets), kind=kind, method=method,
                         settings=GenerationSettings('openai', 'not-called', 100) if method == 'llm' else None)
        for index, items in enumerate(sets, 1):
            row = {'selection_id': f'selection_{index:06d}', 'items': items}
            if kind == 'lemmas' and method == 'llm':
                row['theme'] = f'Lasten retki {index}'
            append_jsonl(folder / 'selections.jsonl', row)
        state = read_json(folder / 'state.json')
        state.update(status='completed', completed_generations=len(sets))
        write_json(folder / 'state.json', state)
        return folder

    def sampled(self, name='sampled', **options):
        return create_experiment(self.root, name, self.system, options.pop('values', self.values),
                                 lemma_sampling=options.pop('lemma_sampling', self.words),
                                 feature_sampling=options.pop('feature_sampling', self.features), **options)

    def cli(self, args):
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = main(args, root=self.root)
        return code, json.loads(output.getvalue()) if output.getvalue() else None, errors.getvalue()

    def create_args(self, name='sampled'):
        return ['create', name, '--template', self.system, '--lemma-sampling', 'build/words',
                '--feature-sampling', 'build/features', '--sentences', '10', '10']

    def test_preview_validates_every_row_without_files_or_clients(self):
        before = {str(p): content_hash(p) for p in self.root.rglob('*') if p.is_file()}
        with patch('ctrl_fin_gen.providers.create_provider', side_effect=AssertionError('No provider')):
            code, preview, error = self.cli(self.create_args() + ['--preview'])
        self.assertEqual(code, 0, error)
        self.assertEqual(preview['request_count'], 4)
        self.assertEqual(len(preview['examples']), 3)
        self.assertEqual(preview['coverage_warnings'], [])
        self.assertFalse((self.root / 'experiments').exists())
        self.assertEqual(before, {str(p): content_hash(p) for p in self.root.rglob('*') if p.is_file()})

    def test_save_reload_preserves_all_assignments_and_union_of_definitions(self):
        prepared = self.sampled()
        loaded = load_experiment(self.root, 'sampled')
        self.assertEqual(loaded.requests, prepared.requests)
        self.assertEqual(loaded.template['prompt'], {'per_request': True})
        self.assertNotIn('items', loaded.template['constraints']['vocabulary_constraints'])
        for index, request in enumerate(loaded.requests, 1):
            self.assertEqual(request.metadata['sampling']['assignment_index'], index)
            self.assertEqual(request.metadata['sampling']['feature_selection_id'], f'selection_{index:06d}')
            self.assertIn(f'Lasten retki {index}', request.user_prompt)
            self.assertEqual(request.repetition_index, 1)
        definitions = read_json(self.root / 'experiments/sampled/template/control_definitions.json')
        self.assertIn('nsubj', definitions['syntax_tree_constraints'])
        self.assertIn('SCONJ', definitions['part_of_speech_constraints'])
        self.assertIn('PartForm=Pres', definitions['linguistic_constraints'])
        with self.assertRaisesRegex(ValueError, 'per-request'):
            build_messages(loaded)
        with self.assertRaises(FileExistsError):
            self.sampled()

    def test_no_features_and_zero_lemmas_keep_themes_without_presence_instructions(self):
        words = self.build('empty_words', 'lemmas', [[] for _ in range(4)])
        prepared = self.sampled(lemma_sampling=words, feature_sampling=None)
        for request in prepared.requests:
            constraints = request.conditions['constraints']
            self.assertEqual(constraints['vocabulary_constraints']['items'], [])
            for category in ('linguistic_constraints', 'syntax_tree_constraints', 'part_of_speech_constraints'):
                self.assertEqual(constraints[category]['items'], [])
            self.assertIsNone(request.metadata['sampling']['feature_selection_id'])
            self.assertIn('Lasten retki', request.user_prompt)
            self.assertNotIn('Case=', request.user_prompt)
        self.assertIsNone(prepared.request_plan['sources']['features'])

    def test_random_lemmas_do_not_gain_themes(self):
        words = self.build('random_words', 'lemmas', [['koulu'], ['kirja']], method='random')
        prepared = self.sampled(lemma_sampling=words, feature_sampling=None)
        self.assertTrue(all(request.conditions['prompt'] == '' for request in prepared.requests))

    def test_features_are_cleared_even_when_the_template_has_defaults(self):
        path = self.root / 'conditions/system_templates' / self.system / 'template.json'
        system = read_json(path)
        system['categories']['linguistic_constraints']['default_items'] = ['Case=Ine']
        write_json(path, system)
        prepared = self.sampled(feature_sampling=None)
        self.assertTrue(all(request.conditions['constraints']['linguistic_constraints']['items'] == []
                            for request in prepared.requests))

    def test_three_features_route_across_categories_and_use_presence_defaults(self):
        features = self.build('three', 'features', [
            ['Case=Ine', 'PronType=Rel', 'PartForm=Pres'], ['Case=Ine', 'nsubj', 'SCONJ'],
            ['PronType=Rel', 'nsubj', 'SCONJ'], ['PartForm=Pres', 'Case=Ine', 'nsubj'],
        ])
        prepared = self.sampled(feature_sampling=features)
        for request in prepared.requests:
            targets = [item for group in ('linguistic_constraints', 'syntax_tree_constraints', 'part_of_speech_constraints')
                       for item in request.conditions['constraints'][group]['items']]
            self.assertEqual(len(targets), 3)
            self.assertTrue(all(item['occurrences'] == {'min': 1, 'max': None} for item in targets))

    def test_counts_must_match_instead_of_truncating_or_crossing_sources(self):
        features = self.build('short', 'features', [['Case=Ine'], ['SCONJ']])
        with self.assertRaisesRegex(ValueError, 'matching assignment'):
            self.sampled(feature_sampling=features)
        self.assertFalse((self.root / 'experiments').exists())

    def test_invalid_late_feature_and_combined_cap_fail_before_writing(self):
        for name, sets in [('bad', [['Case=Ine'], ['Case=Gen']]),
                           ('too_many', [['Case=Ine', 'PronType=Rel', 'PartForm=Pres', 'SCONJ']] * 4)]:
            words = self.words if name == 'too_many' else self.build('two_words', 'lemmas', [['koulu'], ['kirja']])
            features = self.build(name, 'features', sets)
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.sampled(lemma_sampling=words, feature_sampling=features)
        self.assertFalse((self.root / 'experiments').exists())

    def test_ambiguous_catalogue_routing_fails(self):
        path = self.root / 'conditions/system_templates' / self.system / 'template.json'
        system = read_json(path)
        system['categories']['syntax_tree_constraints']['allowed_controls'].append('Case=Ine')
        write_json(path, system)
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            self.sampled()

    def test_owned_fields_conflict_and_feature_source_requires_words(self):
        for values in ({'prompt': 'replace theme'},
                       {'constraints': {'vocabulary_constraints': {'selection': {'mode': 'inline', 'items': []}}}},
                       {'constraints': {'linguistic_constraints': {'selection': {'mode': 'inline', 'items': []}}}},
                       {'metadata': {'sampling': {}}}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.sampled(values=values)
        with self.assertRaisesRegex(ValueError, 'requires --lemma-sampling'):
            create_experiment(self.root, 'bad', self.system, feature_sampling=self.features)
        code, _, error = self.cli(self.create_args() + ['--prompt', 'replace'])
        self.assertEqual(code, 1)
        self.assertIn('conflicting', error)

    def test_sources_must_be_complete_unlocked_correct_kind_and_frozen(self):
        with self.assertRaisesRegex(ValueError, 'Expected a lemmas'):
            load_completed_sampling(self.features, 'lemmas')
        state = read_json(self.words / 'state.json')
        write_json(self.words / 'state.json', {**state, 'status': 'running'})
        with self.assertRaisesRegex(ValueError, 'not complete'):
            self.sampled()
        write_json(self.words / 'state.json', state)
        (self.words / '.lock').write_text('not-a-live-process')
        with self.assertRaisesRegex(ValueError, 'locked'):
            self.sampled()
        (self.words / '.lock').unlink()
        with (self.words / 'selections.jsonl').open('a') as stream:
            stream.write('{"partial":')
        with self.assertRaisesRegex(ValueError, 'Invalid frozen JSONL'):
            self.sampled()

    def test_changed_source_manifest_and_invalid_length_fail_before_writing(self):
        path = self.words / 'manifest.json'
        original = path.read_bytes()
        path.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'manifest has changed'):
            self.sampled()
        path.write_bytes(original)
        with self.assertRaises(ValueError):
            self.sampled(values={'constraints': {'length_constraints': {'number_of_sentences': {'min': 5, 'max': 5}}}})
        self.assertFalse((self.root / 'experiments').exists())

    def test_coverage_deviations_are_retained_and_reported(self):
        words = self.build('unbalanced', 'lemmas', [['koulu']] * 4, targets={'koulu': 2, 'kirja': 2})
        prepared = self.sampled(lemma_sampling=words)
        self.assertEqual(preview_experiment(prepared)['coverage_warnings'], ['lemmas'])
        self.assertEqual(prepared.request_plan['sources']['lemmas']['coverage']['items']['koulu']['actual'], 4)
        self.assertTrue(all(r.conditions['constraints']['vocabulary_constraints']['items'] == ['koulu']
                            for r in prepared.requests))

    def test_saved_experiment_needs_no_original_sampling_builds(self):
        prepared = self.sampled()
        shutil.rmtree(self.root / 'build')
        self.assertEqual(load_experiment(self.root, 'sampled').requests, prepared.requests)

    def test_modified_saved_plan_manifest_and_prompts_fail(self):
        self.sampled()
        folder = self.root / 'experiments/sampled'
        for path in (folder / 'requests.jsonl', folder / 'request_plan.json', folder / 'template/system.txt'):
            before = path.read_bytes()
            path.write_bytes(before + b' changed')
            with self.subTest(path=path), self.assertRaises(ValueError):
                load_experiment(self.root, 'sampled')
            path.write_bytes(before)

    def test_copy_uses_common_settings_and_new_explicit_sources(self):
        first = self.sampled(values={**self.values, 'prompts': {'user_prefix': 'YHTEINEN ALKU'}})
        second = self.sampled('copy', copy_from='sampled', values={
            'constraints': {'length_constraints': {'number_of_sentences': {'min': 20, 'max': 20}}}})
        self.assertEqual(second.prompts['user_prefix'], 'YHTEINEN ALKU')
        self.assertEqual(first.requests[1].conditions['prompt'], second.requests[1].conditions['prompt'])
        self.assertIn('virkemäärän tulee olla 20', second.requests[1].user_prompt)
        with self.assertRaisesRegex(ValueError, 'requires --lemma-sampling'):
            create_experiment(self.root, 'bad_copy', self.system, copy_from='sampled')

    def test_generation_automatically_uses_the_plan_and_infers_samples(self):
        prepared = self.sampled()
        provider = FakeProvider()
        state = start_generation(self.root, 'sampled', 'run', provider.settings, provider=provider)
        self.assertEqual(state['finished_samples'], 4)
        self.assertEqual([a.request for a in provider.calls], prepared.requests)
        self.assertEqual(read_jsonl(self.root / 'experiments/sampled/generations/run/requests.jsonl'),
                         [asdict(request) for request in prepared.requests])

    def test_conflicting_count_or_external_plan_fails_before_provider_creation(self):
        prepared = self.sampled()
        with patch('ctrl_fin_gen.generation.create_provider', side_effect=AssertionError('No provider')):
            with self.assertRaisesRegex(ValueError, 'match'):
                start_generation(self.root, 'sampled', 'bad_count', GenerationSettings('openai', 'test', 20), 2)
            with self.assertRaisesRegex(ValueError, 'External requests differ'):
                start_generation(self.root, 'sampled', 'bad_plan', GenerationSettings('openai', 'test', 20),
                                 requests=[replace(r, user_prompt='different') for r in prepared.requests])
        self.assertFalse((self.root / 'experiments/sampled/generations').exists())

    def test_batch_submission_and_collection_use_the_experiment_plan(self):
        prepared = self.sampled()
        provider = FakeProvider(settings=GenerationSettings('fake', 'test-model', 500, 'batch'))
        start_generation(self.root, 'sampled', 'batch', provider.settings, provider=provider,
                         requests=prepared.requests)
        self.assertEqual(provider.submissions, 1)
        provider.job.status = 'completed'
        state = collect_results(self.root, 'sampled', 'batch', provider)
        self.assertEqual(state['successful_samples'], 4)
        results = read_jsonl(self.root / 'experiments/sampled/generations/batch/results.jsonl')
        self.assertEqual({row['request_id'] for row in results}, {r.request_id for r in prepared.requests})

    def test_cli_generation_can_omit_samples_for_a_saved_plan_only(self):
        code, created, error = self.cli(self.create_args())
        self.assertEqual(code, 0, error)
        self.assertEqual(created['request_count'], 4)
        provider = FakeProvider()
        with patch('ctrl_fin_gen.generation.create_provider', return_value=provider):
            code, state, error = self.cli(['generate', 'sampled', '--name', 'run', '--backend', 'openai',
                                         '--model', 'test-model', '--max-output-tokens', '500'])
        self.assertEqual(code, 0, error)
        self.assertEqual(state['finished_samples'], 4)
        self.create('fixed')
        code, _, error = self.cli(['generate', 'fixed', '--name', 'bad', '--backend', 'openai',
                                  '--model', 'test-model', '--max-output-tokens', '500'])
        self.assertEqual(code, 1)
        self.assertIn('--samples is required', error)

    def test_resume_uses_submission_snapshot_even_after_experiment_plan_changes(self):
        self.sampled()
        def disconnect(attempt, events):
            raise ProviderError('Interrupted')
        provider = FakeProvider(actions=[{}, disconnect])
        with self.assertRaises(ProviderError):
            start_generation(self.root, 'sampled', 'run', provider.settings, provider=provider)
        (self.root / 'experiments/sampled/requests.jsonl').write_text('changed')
        state = resume_generation(self.root, 'sampled', 'run', provider, retry_unknown=True)
        self.assertEqual(state['finished_samples'], 4)
        self.assertEqual(provider.calls[1].request, provider.calls[2].request)

    def test_pairings_are_stable_across_lengths_and_lemma_levels(self):
        ten = self.sampled('ten')
        twenty = self.sampled('twenty', values={
            'constraints': {'length_constraints': {'number_of_sentences': {'min': 20, 'max': 20}}}})
        zero_words = self.build('zero', 'lemmas', [[] for _ in range(4)])
        zero = self.sampled('zero', lemma_sampling=zero_words)
        for a, b, c in zip(ten.requests, twenty.requests, zero.requests):
            self.assertEqual(a.conditions['prompt'], b.conditions['prompt'])
            self.assertEqual(a.conditions['constraints']['vocabulary_constraints'], b.conditions['constraints']['vocabulary_constraints'])
            for group in ('linguistic_constraints', 'syntax_tree_constraints', 'part_of_speech_constraints'):
                self.assertEqual(a.conditions['constraints'][group], b.conditions['constraints'][group])
                self.assertEqual(a.conditions['constraints'][group], c.conditions['constraints'][group])
