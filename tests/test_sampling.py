"""Local pool-loading checks; no model calls or sampling jobs are performed."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ctrl_fin_gen.models import GenerationSettings
from ctrl_fin_gen.sampling import (SamplingError, load_lemma_pool, organize_sampling_artifacts,
                                   prepare_sampling, resume_sampling, sampling_report)
from ctrl_fin_gen.storage import read_json, read_jsonl, write_json
from support import FakeProvider


class LemmaPoolTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / 'words.csv'

    def test_curated_pool_uses_lemmas_and_normalizes_without_changing_source(self):
        self.path.write_text(
            'Word;lemma;selected\n'
            'Ruohovartiset; ruoho#vartinen ;1\n'
            'ja\u0308rvessä;ja\u0308rvi;1\n'
            'puissa;puu;0\n', encoding='utf-8-sig',
        )
        original = self.path.read_bytes()
        lemmas, provenance = load_lemma_pool(self.path, where={'selected': '1'})
        self.assertEqual(lemmas, ['ruohovartinen', 'järvi'])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(provenance['path'], str(self.path.resolve()))
        self.assertEqual(provenance['sha256'], hashlib.sha256(original).hexdigest())
        self.assertEqual(provenance['import']['where'], {'selected': '1'})
        self.assertTrue(provenance['import']['remove_compound_markers'])

    def test_duplicate_lemmas_after_normalization_are_rejected(self):
        for pair in [('ruoho#vartinen', 'ruohovartinen'), ('Ja\u0308rvi', 'järvi')]:
            with self.subTest(pair=pair):
                self.path.write_text('lemma\n' + '\n'.join(pair) + '\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Duplicate lemma'):
                    load_lemma_pool(self.path)

    def test_invalid_or_empty_pools_have_clear_errors(self):
        cases = [
            ('word;selected\nkoulu;1\n', 'configured columns'),
            ('lemma;grade\nkoulu;3\n', 'configured columns'),
            ('lemma;selected\nkoulu\n', 'incomplete row'),
            ('lemma;selected\n   ;1\n', 'nonempty string'),
            ('lemma;selected\n###;1\n', 'nonempty string'),
            ('lemma;selected\nkoulu;0\n', 'no eligible lemmas'),
            ('lemma;selected\n', 'no eligible lemmas'),
        ]
        for content, message in cases:
            with self.subTest(content=content):
                self.path.write_text(content, encoding='utf-8')
                with self.assertRaisesRegex(ValueError, message):
                    load_lemma_pool(self.path, where={'selected': '1'})

    def test_csv_settings_can_be_overridden(self):
        self.path.write_text('base,keep\nkoulu,yes\npuu,no\n', encoding='utf-8')
        lemmas, _ = load_lemma_pool(
            self.path, encoding='utf-8', delimiter=',', column='base', where={'keep': 'yes'},
        )
        self.assertEqual(lemmas, ['koulu'])


class SamplingRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / 'sampling'
        self.settings = GenerationSettings('openai', 'test-model', 500,
                                           provider_options={'reasoning_effort': 'none'})

    def prepare(self, source=None, number=4, size=1, **kwargs):
        return prepare_sampling(self.directory, ['a', 'b'] if source is None else source,
                                size, number, settings=self.settings, **kwargs)

    def choice(self, item, theme='Luontoretki'):
        return {'text': json.dumps({'items': [item], 'theme': theme})}

    def test_preparation_only_freezes_targets_and_does_not_initialize_sdk(self):
        with patch.dict('sys.modules', {'openai': None}):
            report = prepare_sampling(self.directory, ['a', 'b'], 1, settings=self.settings)
        manifest = read_json(self.directory / 'manifest.json')
        self.assertEqual(manifest['plan']['number_of_generations'], 1000)
        self.assertEqual(manifest['plan']['targets'], {'a': 500, 'b': 500})
        self.assertEqual(report['status'], 'prepared')
        self.assertFalse((self.directory / 'selections.jsonl').exists())
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()), ['manifest.json', 'state.json'])

    def test_joint_word_theme_choices_use_current_coverage_and_freeze_results(self):
        self.prepare()
        provider = FakeProvider(actions=[self.choice('a', 'Pihalla'), self.choice('b', 'Metsässä'),
                                         self.choice('b', 'Talvella'), self.choice('a', 'Keväällä')])
        report = resume_sampling(self.directory, provider=provider)
        self.assertEqual(report['status'], 'completed')
        records = read_jsonl(self.directory / 'selections.jsonl')
        self.assertEqual([r['theme'] for r in records], ['Pihalla', 'Metsässä', 'Talvella', 'Keväällä'])
        second = json.loads(provider.calls[1].request.user_prompt)
        self.assertEqual(second['item_coverage'][0]['selected'], 1)
        self.assertEqual(second['recent_selections'], [{'items': ['a'], 'theme': 'Pihalla'}])
        self.assertNotIn('sentences', second)
        self.assertIn('Valitse annettu määrä eri sanoja listasta.', provider.calls[0].request.system_prompt)
        self.assertIn('tilanteita ja teemoja myös samankaltaisilla sanajoukoilla.',
                      provider.calls[0].request.system_prompt)
        self.assertEqual(resume_sampling(self.directory, provider=provider), report)
        self.assertEqual(len(provider.calls), 4)
        self.assertEqual(len(read_jsonl(self.directory / 'attempts.jsonl')), 4)

    def test_underuse_is_still_reported_without_rewriting_accepted_choices(self):
        self.prepare(source={'a': 14, 'b': 13, 'c': 13}, number=40)
        provider = FakeProvider(actions=[self.choice('a')] * 15 + [self.choice('b')] * 14
                                         + [self.choice('c')] * 11)
        report = resume_sampling(self.directory, provider=provider)
        self.assertEqual(report['status'], 'completed_with_deviations')
        self.assertEqual(report['items']['a']['actual'], 15)
        self.assertEqual(report['items']['b']['actual'], 14)
        self.assertEqual(report['items']['c']['actual'], 11)
        self.assertEqual(len(read_jsonl(self.directory / 'selections.jsonl')), 40)

    def test_capped_words_are_removed_from_visible_pool_and_response_enum(self):
        self.prepare()
        provider = FakeProvider(actions=[self.choice('a')] * 3 + [self.choice('b')])
        report = resume_sampling(self.directory, provider=provider)
        self.assertEqual(report['status'], 'completed')
        # Target 2 plus the minimum tolerance 1 permits a third use, then caps it.
        third = json.loads(provider.calls[2].request.user_prompt)
        self.assertIn('a', [row['item'] for row in third['item_coverage']])
        fourth = provider.calls[3].request
        visible = json.loads(fourth.user_prompt)
        self.assertEqual([row['item'] for row in visible['item_coverage']], ['b'])
        self.assertEqual(fourth.conditions['sampling']['items'], ['b'])
        from ctrl_fin_gen.sampling_responses import create_sampling_provider
        adapter = create_sampling_provider(self.settings, self.directory / 'unused-provider')
        body = adapter.format_request(fourth)
        self.assertEqual(body['text']['format']['schema']['properties']['items']['items']['enum'], ['b'])
        self.assertEqual(report['items']['a']['actual'], 3)

    def test_a_model_cannot_bypass_the_pool_cap_by_returning_an_excluded_word(self):
        self.prepare()
        provider = FakeProvider(actions=[self.choice('a')] * 4 + [self.choice('b')])
        with self.assertRaisesRegex(SamplingError, 'occurrence limit: a'):
            resume_sampling(self.directory, provider=provider)
        self.assertEqual(sampling_report(self.directory)['completed_generations'], 3)
        self.assertEqual(len(read_jsonl(self.directory / 'results.jsonl')), 4)
        report = resume_sampling(self.directory, provider=provider, retry_invalid=True)
        self.assertTrue(report['complete'])
        self.assertEqual(report['items']['a']['actual'], 3)

    def test_mesi_is_available_at_80_uses_and_removed_at_its_cap_of_81(self):
        from ctrl_fin_gen.sampling import _selection_request
        from ctrl_fin_gen.stratification import stratify
        plan = stratify({'mesi': 77, 'routa': 923}, 1)
        manifest = {'kind': 'lemmas', 'audience': 'Kolmas luokka', 'context': ''}
        records = [{'items': ['mesi'], 'theme': 'Niitty'} for _ in range(80)]
        before = _selection_request(manifest, plan, records)
        self.assertIn('mesi', before.conditions['sampling']['items'])
        mesi = next(row for row in json.loads(before.user_prompt)['item_coverage'] if row['item'] == 'mesi')
        self.assertEqual(mesi['upper_limit'], 81)
        records.append({'items': ['mesi'], 'theme': 'Kukka'})
        after = _selection_request(manifest, plan, records)
        self.assertEqual(after.conditions['sampling']['items'], ['routa'])
        self.assertEqual([row['item'] for row in json.loads(after.user_prompt)['item_coverage']], ['routa'])

    def test_insufficient_available_pool_stops_before_another_model_call(self):
        from ctrl_fin_gen.storage import append_jsonl
        from ctrl_fin_gen.stratification import random_selection, stratify
        self.prepare(source=['a', 'b', 'c', 'd'], number=20, size=2)
        # A legacy/resumed prefix can leave only one uncapped item for a pair.
        prefix_plan = stratify({'a': 11, 'b': 11, 'c': 11, 'd': 5}, 2, 19)
        prefix = []
        for index in range(19):
            prefix.append(random_selection(prefix_plan, prefix))
            append_jsonl(self.directory / 'selections.jsonl', {
                'selection_id': f'selection_{index + 1:06d}', 'items': prefix[-1], 'theme': 'Testi',
            })
        provider = FakeProvider()
        with self.assertRaisesRegex(SamplingError, 'Too few items remain'):
            resume_sampling(self.directory, provider=provider)
        self.assertEqual(provider.calls, [])
        self.assertEqual(sampling_report(self.directory)['status'], 'needs_attention')
        self.assertEqual(sampling_report(self.directory)['completed_generations'], 19)

    def test_invalid_output_is_retained_and_needs_explicit_retry(self):
        self.prepare(number=2)
        provider = FakeProvider(actions=[self.choice('a'), self.choice('invented'), self.choice('b')])
        with self.assertRaisesRegex(SamplingError, 'outside the source pool'):
            resume_sampling(self.directory, provider=provider)
        self.assertEqual(sampling_report(self.directory)['completed_generations'], 1)
        with self.assertRaises(SamplingError):
            resume_sampling(self.directory, provider=provider)
        self.assertEqual(len(provider.calls), 2)
        report = resume_sampling(self.directory, provider=provider, retry_invalid=True)
        self.assertTrue(report['complete'])
        self.assertEqual(len(read_jsonl(self.directory / 'results.jsonl')), 3)
        self.assertEqual([r['items'] for r in read_jsonl(self.directory / 'selections.jsonl')], [['a'], ['b']])

    def test_unknown_remote_outcome_needs_explicit_retry(self):
        self.prepare(source=['a'], number=1)

        def lost(attempt, event):
            raise RuntimeError('Connection lost')

        provider = FakeProvider(actions=[lost, self.choice('a')])
        with self.assertRaises(RuntimeError):
            resume_sampling(self.directory, provider=provider)
        with self.assertRaisesRegex(SamplingError, 'unknown'):
            resume_sampling(self.directory, provider=provider)
        self.assertEqual(len(provider.calls), 1)
        self.assertTrue(resume_sampling(self.directory, provider=provider, retry_unknown=True)['complete'])
        attempts = read_jsonl(self.directory / 'attempts.jsonl')
        self.assertEqual(sum(row['event'] == 'prepared' for row in attempts), 2)
        self.assertTrue(any(row.get('outcome') == 'unknown' for row in attempts))

    def test_recovered_result_is_accepted_without_regenerating(self):
        self.prepare(source=['a'], number=1)
        provider = FakeProvider()

        def interrupted(attempt, event):
            provider.saved[attempt.attempt_id] = provider.format_result(self.choice('a'), attempt)
            raise RuntimeError('Interrupted after completion')

        provider.actions = [interrupted]
        with self.assertRaises(RuntimeError):
            resume_sampling(self.directory, provider=provider)
        self.assertTrue(resume_sampling(self.directory, provider=provider)['complete'])
        self.assertEqual(len(provider.calls), 1)

    def test_interruption_after_selection_append_is_idempotent(self):
        self.prepare(source=['a'], number=1)
        provider = FakeProvider(actions=[self.choice('a')])

        def interrupted(path, data):
            if Path(path).name == 'state.json' and data['status'] == 'completed':
                raise RuntimeError('Interrupted after append')
            write_json(path, data)

        with patch('ctrl_fin_gen.sampling.write_json', side_effect=interrupted):
            with self.assertRaises(RuntimeError):
                resume_sampling(self.directory, provider=provider)
        self.assertTrue(resume_sampling(self.directory, provider=provider)['complete'])
        self.assertEqual(len(read_jsonl(self.directory / 'selections.jsonl')), 1)
        self.assertEqual(len(provider.calls), 1)

    def test_morphosyntax_is_sampled_separately_without_themes(self):
        self.prepare(source=['Case=Ine', 'SCONJ'], number=2, kind='features')
        provider = FakeProvider(actions=[{'text': '{"items":["Case=Ine"]}'}, {'text': '{"items":["SCONJ"]}'}])
        report = resume_sampling(self.directory, provider=provider)
        self.assertTrue(report['complete'])
        records = read_jsonl(self.directory / 'selections.jsonl')
        self.assertTrue(all('theme' not in row for row in records))
        self.assertIn('Valitse annettu määrä eri piirteitä listasta.', provider.calls[0].request.system_prompt)
        self.assertNotIn('valittuja sanoja.', provider.calls[0].request.system_prompt)

    def test_zero_features_and_zero_lemmas_have_different_theme_behaviour(self):
        self.prepare(source=[], number=2, size=0, kind='features')
        provider = FakeProvider()
        self.assertTrue(resume_sampling(self.directory, provider=provider)['complete'])
        self.assertEqual(provider.calls, [])
        other = self.directory.parent / 'no_lemmas'
        prepare_sampling(other, [], 0, 2, settings=self.settings)
        provider.actions = [{'text': '{"items":[],"theme":"Syksy"}'}, {'text': '{"items":[],"theme":"Kevät"}'}]
        self.assertTrue(resume_sampling(other, provider=provider)['complete'])
        self.assertEqual(len(provider.calls), 2)

    def test_manifest_changes_and_overwrites_are_rejected(self):
        self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()
        manifest = read_json(self.directory / 'manifest.json')
        manifest['context'] = 'Changed'
        write_json(self.directory / 'manifest.json', manifest)
        provider = FakeProvider()
        with self.assertRaisesRegex(ValueError, 'manifest has changed'):
            resume_sampling(self.directory, provider=provider)
        self.assertEqual(provider.calls, [])

    def test_random_sampling_has_no_themes_model_settings_or_api_dependency(self):
        with patch.dict('sys.modules', {'openai': None}):
            prepare_sampling(self.directory, ['a', 'b', 'c'], 2, 12, method='random', seed=3)
            report = resume_sampling(self.directory)
        manifest = read_json(self.directory / 'manifest.json')
        self.assertIsNone(manifest['settings'])
        self.assertEqual(report['status'], 'completed')
        self.assertTrue(all(item['difference'] == 0 for item in report['items'].values()))
        records = read_jsonl(self.directory / 'selections.jsonl')
        self.assertTrue(all('theme' not in record and record['method'] == 'random' for record in records))
        self.assertFalse((self.directory / 'provider').exists())

    def test_random_sampling_resumes_the_same_sequence_after_interruption(self):
        prepare_sampling(self.directory, ['a', 'b', 'c', 'd'], 2, 8, method='random', seed=19)
        from ctrl_fin_gen.storage import append_jsonl

        def interrupt(path, row):
            append_jsonl(path, row)
            if Path(path).name == 'selections.jsonl' and row['selection_id'] == 'selection_000003':
                raise RuntimeError('Interrupted local draw')

        with patch('ctrl_fin_gen.sampling.append_jsonl', side_effect=interrupt):
            with self.assertRaises(RuntimeError):
                resume_sampling(self.directory)
        self.assertTrue(resume_sampling(self.directory)['complete'])
        other = self.directory.parent / 'uninterrupted'
        prepare_sampling(other, ['a', 'b', 'c', 'd'], 2, 8, method='random', seed=19)
        resume_sampling(other)
        self.assertEqual(read_jsonl(self.directory / 'selections.jsonl'), read_jsonl(other / 'selections.jsonl'))

    def test_organizing_artifacts_preserves_pending_progress_and_updates_saved_links(self):
        self.prepare(number=2)

        def interrupted(attempt, event):
            raise RuntimeError('Interrupted second selection')

        provider = FakeProvider(actions=[self.choice('a'), interrupted])
        with self.assertRaises(RuntimeError):
            resume_sampling(self.directory, provider=provider)
        prepared = [row for row in read_jsonl(self.directory / 'attempts.jsonl') if row['event'] == 'prepared']
        folder = self.directory / 'provider'
        folder.mkdir()
        for row in prepared:
            write_json(folder / f'{row["attempt_id"]}-request.json', {'input': row['request']['user_prompt']})
        first = prepared[0]['attempt_id']
        write_json(folder / f'{first}.json', {'status': 'completed', 'text': 'saved response'})
        results_path = self.directory / 'results.jsonl'
        rows = read_jsonl(results_path)
        rows[0]['native_artifacts'] = [f'provider/{first}.json']
        results_path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        original_journal = results_path.read_bytes()
        original_state = (self.directory / 'state.json').read_bytes()
        original_manifest = (self.directory / 'manifest.json').read_bytes()
        with patch.dict('sys.modules', {'openai': None}):
            report = organize_sampling_artifacts(self.directory)
        self.assertEqual(report['moved'], {'requests': 2, 'results': 1, 'events': 0})
        self.assertEqual(report['updated_result_records'], 1)
        self.assertEqual((self.directory / 'results-before-organize.jsonl').read_bytes(), original_journal)
        self.assertEqual((self.directory / 'state.json').read_bytes(), original_state)
        self.assertEqual((self.directory / 'manifest.json').read_bytes(), original_manifest)
        self.assertEqual(read_jsonl(results_path)[0]['native_artifacts'], [f'provider/results/{first}.json'])
        self.assertTrue((folder / f'results/{first}.json').is_file())
        self.assertFalse((folder / f'{first}.json').exists())
        self.assertEqual(sampling_report(self.directory)['completed_generations'], 1)
        again = organize_sampling_artifacts(self.directory)
        self.assertEqual(sum(again['moved'].values()), 0)
        self.assertEqual(again['updated_result_records'], 0)

    def test_artifact_organization_refuses_active_runs_and_conflicting_destinations(self):
        self.prepare(source=['a'], number=1)
        provider = FakeProvider(actions=[self.choice('a')])
        resume_sampling(self.directory, provider=provider)
        attempt = read_jsonl(self.directory / 'attempts.jsonl')[0]['attempt_id']
        folder = self.directory / 'provider'
        (folder / 'requests').mkdir(parents=True)
        old = folder / f'{attempt}-request.json'
        new = folder / f'requests/{attempt}.json'
        old.write_text('original', encoding='utf-8')
        new.write_text('different', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'different data'):
            organize_sampling_artifacts(self.directory)
        self.assertEqual(old.read_text(), 'original')
        lock = self.directory / '.lock'
        lock.write_text('another writer', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'locked'):
            organize_sampling_artifacts(self.directory)
        self.assertTrue(lock.exists())


if __name__ == '__main__':
    unittest.main()
