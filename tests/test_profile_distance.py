"""Regression checks for the batch estimand and its KFA command entry point."""

import csv
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from linguistic_eval._files import digest, write_json
from linguistic_eval.kfa_main import main
from linguistic_eval.kfa_support.inventory import FEATURE_NAMES
from linguistic_eval.kfa_support.parsebank import file_sha256

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'profile distances require NumPy')
class ProfileDistanceTests(unittest.TestCase):
    def test_feature_coverage_and_equal_category_weights(self):
        from linguistic_eval.profile_distance.categories import EXCLUSIONS, FEATURE_GROUPS
        from linguistic_eval.profile_distance.metrics import ScoreGroups, fit_scaling

        mapped = [name for subgroups in FEATURE_GROUPS.values()
                  for features in subgroups.values() for name in features]
        self.assertEqual(len(mapped), len(set(mapped)))
        self.assertEqual(set(mapped) | EXCLUSIONS.keys(), set(FEATURE_NAMES))
        names = ['MLS', 'nsubj', 'NOUN', 'MATTR', 'Case=Ine', 'Case=Gen', 'ADJ_MATTR', 'SMOG']
        matrices = {'human': np.array([[0, 10, 0, .1, 0, 0, .2, 0], [0, 20, 0, .2, 0, 0, .3, 5]]),
                    'control': np.array([[2, 10, 1, .2, 1, 1, np.nan, 10], [2, 20, 1, .3, 1, 1, .4, 15]])}
        scaled, eligible, coverage = fit_scaling(matrices, names, min_coverage=.8)
        self.assertNotIn('SMOG', eligible)
        self.assertNotIn('ADJ_MATTR', eligible)
        self.assertEqual([row['valid'] for row in coverage if row['feature'] == 'ADJ_MATTR'], [2, 1])
        np.testing.assert_allclose(scaled['human'][:, eligible.index('nsubj')], [0, 1])
        groups = ScoreGroups(eligible)
        scores = groups.scores(np.array([1, 0, 0, 0, 1, 1]))
        self.assertAlmostEqual(scores['overall', '', ''], .4)
        self.assertAlmostEqual(scores['overall_feature_mean', '', ''], .5)
        self.assertEqual(groups.feature_count('overall_feature_mean', '', ''), 6)
        self.assertNotIn(('subgroup', 'Syntax tree', 'General'), scores)
        self.assertEqual(set(ScoreGroups(['MLS']).scores(np.array([.1]))),
                         {('overall', '', ''), ('overall_feature_mean', '', ''),
                          ('category', 'Traditional readability', '')})

    def test_wasserstein_and_l2(self):
        from linguistic_eval.profile_distance.metrics import l2_normalize, wasserstein

        self.assertAlmostEqual(wasserstein(np.array([0, 2]), np.array([1])), 1)
        self.assertAlmostEqual(wasserstein(np.array([0, 1]), np.array([0, 0, 1])), 1 / 6)
        self.assertEqual(wasserstein(np.array([0, 1]), np.array([0, 1, 0, 1])), 0)
        values = np.array([[.1, .2], [.2, .4], [0, 0], [np.nan, 1]])
        vectors, complete = l2_normalize(values)
        np.testing.assert_allclose(vectors[0], vectors[1])
        np.testing.assert_array_equal(vectors[2], [0, 0])
        np.testing.assert_array_equal(complete, [True, True, True, False])

    def test_bootstrap_reuses_shared_prompts_and_reference(self):
        from linguistic_eval.profile_distance.resampling import bootstrap_distances

        generated = {'baseline': np.array([[0.], [1.], [.4]]), 'control': np.array([[1.], [.4], [0.]])}
        prompts = {'baseline': ['a', 'b', 'c'], 'control': ['b', 'c', 'a']}
        result = bootstrap_distances(generated, np.array([[.5], [.7], [.1]]), prompts,
                                     ['book1', 'book1', 'book2'], 10, np.random.default_rng(4))
        np.testing.assert_allclose(result['baseline'], result['control'])
        self.assertGreater(np.ptp(result['baseline']), 0)

    @unittest.skipUnless(find_spec('matplotlib'), 'profile plots require Matplotlib')
    def test_plots_pair_lengths_and_registers_and_skip_empty_groups(self):
        from matplotlib.axes import Axes
        from linguistic_eval.profile_distance.plots import plot_distances

        baseline = dict(method='minmax', metric='wasserstein', lemmas='0', features='0',
                        scope='subgroup', category='Syntax tree', subgroup='Clausal',
                        reference_age='ages-9-10', reference_age_label='Ages 9–10',
                        human_split_low='0.003', human_split_high='0.008')
        rows = []
        for sentences, genre, distance in [('10', 'textbooks', '0.025'), ('10', 'non-textbooks', '0.05'),
                                           ('20', 'textbooks', '0.035'), ('20', 'non-textbooks', '0.06')]:
            rows.append(dict(baseline, sentences=sentences, reference_genre=genre,
                             distance_to_human=distance, baseline_to_human=distance))
            rows.append(dict(rows[-1], subgroup='General', distance_to_human=''))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            news = dict(baseline, sentences='10', reference_kind='reference', reference_set='reference-local-news',
                        reference_label='local-news (news)', reference_genre='news', reference_age=None,
                        distance_to_human='0.04', baseline_to_human='0.04')
            with patch.object(Axes, 'axhline', autospec=True, side_effect=Axes.axhline) as line:
                plot_distances(root, [*reversed(rows), news])
            self.assertEqual([call.args[1] for call in line.call_args_list], [.025, .05, .035, .06, .04])
            figures = root / 'figures/ages-9-10/wasserstein'
            clausal = (figures / 'syntax-tree-clausal.svg').read_text()
            positions = [clausal.index(title) for title in ('10 sentences · Textbooks', '10 sentences · Non-textbooks',
                                                           '20 sentences · Textbooks', '20 sentences · Non-textbooks')]
            self.assertEqual(positions, sorted(positions))
            self.assertFalse((figures / 'syntax-tree-general.svg').exists())
            news_plot = root / 'figures/reference-local-news/wasserstein/syntax-tree-clausal.svg'
            self.assertIn('local-news (news)', news_plot.read_text())

    def test_cli_reports_all_pilot_settings_and_drops_short_reference_tails(self):
        names = ['MLS', 'nsubj', 'NOUN', 'MATTR', 'Case=Ine', 'LV_final']
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            generated, reference = [], []
            for sentences in (10, 20):
                reference.append(self._manifest(root, f'human{sentences}', 'tcbc', sentences, names,
                                                [[0, .05], [0, .05]], add_short_tail=True))
                for lemmas in (0, 1, 3, 5):
                    for features in (0, 1, 3):
                        offset = .1 + (lemmas + features) / 10
                        name = f'l{lemmas}_f{features}_s{sentences}'
                        generated.append(self._manifest(root, name, 'generations', sentences, names,
                                                        [[offset], [offset + .05]], lemmas, features))
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(['profile-distance', '--generated', *map(str, generated),
                               '--reference', *map(str, reference), '--output-root', str(root / 'results'),
                               '--bootstrap', '3', '--human-splits', '3', '--l2', '--require-pilot-grid'])
            self.assertEqual(status, 0, stderr.getvalue())
            result = json.loads(stdout.getvalue())
            self.assertEqual(result['metrics'], ['wasserstein'])
            output = Path(result['output'])
            with (output / 'scores.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row['metric'] for row in rows}, {'wasserstein'})
            overall = {row['collection']: row for row in rows
                       if row['scope'] == 'overall' and row['method'] == 'minmax'}
            self.assertEqual(set(overall), {path.stem for path in generated})
            baseline = overall['l0_f0_s10']
            self.assertAlmostEqual(float(baseline['distance_to_human']), .1 / .95)
            self.assertEqual(float(baseline['delta_from_baseline']), 0.)
            self.assertEqual(int(baseline['reference_units']), 4)
            self.assertEqual(int(baseline['human_split_valid']), 3)
            self.assertEqual(baseline['times_human_upper_95'], '')  # Identical reference halves give zero.
            self.assertAlmostEqual(float(overall['l5_f3_s10']['delta_from_baseline']), .8 / .95)
            self.assertEqual(overall['l5_f3_s10']['bootstrap_valid'], '3')
            with (output / 'adjacent_contrasts.csv').open() as stream:
                contrasts = [row for row in csv.DictReader(stream)
                             if row['method'] == 'minmax' and row['scope'] == 'overall']
            self.assertEqual(len(contrasts), 34)
            self.assertEqual({row['axis'] for row in contrasts}, {'lemmas', 'features'})

    def test_six_reference_sets_are_compared_on_the_same_scale(self):
        from linguistic_eval.profile_distance.corpora import TCBC_REFERENCE_SETS
        from linguistic_eval.profile_distance.report import compare_profiles

        names = ['MLS', 'nsubj', 'NOUN', 'MATTR', 'Case=Ine']
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            generated, references = [], []
            for sentences in (10, 20):
                for lemmas, offset in ((0, 0), (1, .5)):
                    generated.append(self._manifest(root, f'l{lemmas}_s{sentences}', 'generations',
                                                    sentences, names, [[offset], [offset + .02]], lemmas))
                for index, reference in enumerate(TCBC_REFERENCE_SETS):
                    offset = .05 + index * .07
                    selection = dict(genre=reference.genre, age_min=reference.age_min, age_max=reference.age_max)
                    references.append(self._manifest(root, f'{reference.key}_s{sentences}', 'tcbc',
                                                     sentences, names, [[offset, offset + .02]] * 2,
                                                     selection=selection))
            output = root / 'results'
            result = compare_profiles(generated, references, output_root=output, split_repetitions=1,
                                      require_reference_grid=True)
            self.assertEqual(result['reference_sets'], 6)
            self.assertEqual(result['settings'], 4)
            with (Path(result['output']) / 'reference_comparison.csv').open() as stream:
                overall = [row for row in csv.DictReader(stream) if row['scope'] == 'overall']
            self.assertEqual(len(overall), 4)
            for row in overall:
                if row['lemmas'] == '0':
                    self.assertEqual(row['closest_reference'], 'age-9-10-textbooks')
                    self.assertAlmostEqual(float(row['age-9-10-textbooks']), .05 / .52)
                    self.assertAlmostEqual(float(row['all-non-textbooks']), .40 / .52)
                else:
                    self.assertEqual(row['closest_reference'], 'all-non-textbooks')
                    self.assertAlmostEqual(float(row['all-non-textbooks']), .10 / .52)
            age_tables = Path(result['output']) / 'by_age'
            self.assertEqual({path.name for path in age_tables.glob('*.csv')},
                             {'ages-9-10.csv', 'ages-9-12.csv', 'whole.csv'})
            with (age_tables / 'ages-9-10.csv').open() as stream:
                overall_report = [row for row in csv.DictReader(stream)
                                  if row['Score group'].startswith('Overall')]
            self.assertEqual(len(overall_report), 8)
            self.assertEqual({row['Metric'] for row in overall_report}, {'Wasserstein-1 distance'})
            feature_mean_rows = [row for row in overall_report if row['Score group'] == 'Overall (feature mean)']
            self.assertEqual(len(feature_mean_rows), 4)
            for row in feature_mean_rows:
                self.assertAlmostEqual(float(row['Textbooks — feature mean minus category mean']), 0.)
            self.assertIn('Textbooks — times human 97.5th pct', overall_report[0])
            self.assertIn('Non-textbooks — distance to reference', overall_report[0])
            self.assertEqual(overall_report[0]['Closer reference by distance'], 'Textbooks')
            with self.assertRaisesRegex(ValueError, 'all-non-textbooks'):
                compare_profiles(generated, [path for path in references if not path.stem.startswith('all-non-textbooks')],
                                 output_root=output, require_reference_grid=True)
            malformed = next(path for path in references if path.stem == 'all-non-textbooks_s10')
            manifest = json.loads(malformed.read_text())
            manifest.pop('corpus_id')
            manifest['documents'][0]['register'] = 3
            manifest['corpus_id'] = digest(json.dumps(manifest, sort_keys=True))
            write_json(malformed, manifest)
            with self.assertRaisesRegex(ValueError, 'incompatible register'):
                compare_profiles(generated, references, output_root=output, require_reference_grid=True)

    def test_cli_mixes_references_and_splits_generic_snippets_by_document(self):
        names = ['MLS', 'Case=Ine']
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            generated = [self._manifest(root, f'generated-{lemmas}', 'generations', 10, names,
                                        [[offset], [offset + .05]], lemmas)
                         for lemmas, offset in ((0, .1), (1, .3))]
            generic = self._manifest(root, 'news', 'reference', 10, names, [[0., .2], [.8, 1.]],
                                     add_short_tail=True, selection={'name': 'local-news', 'register': 'news'})
            tcbc = self._manifest(root, 'books', 'tcbc', 10, names, [[.2, .4], [.4, .6]],
                                  selection={'genre': 'textbooks', 'age_min': 9, 'age_max': 10})
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                status = main(['profile-distance', '--generated', *map(str, generated), '--reference', str(generic),
                               str(tcbc), '--output-root', str(root / 'results'), '--bootstrap', '3', '--human-splits', '5'])
            self.assertEqual(status, 0, stderr.getvalue())
            output = Path(json.loads(stdout.getvalue())['output'])
            analysis = json.loads((output / 'analysis.json').read_text())
            self.assertEqual({name: row['resampling_unit'] for name, row in analysis['references'].items()},
                             {'age-9-10-textbooks': 'book', 'reference-local-news': 'document'})
            reference = next(row for row in analysis['inputs'] if row.get('reference_kind') == 'reference')
            self.assertEqual((reference['units'], reference['short_reference_tails_removed'], reference['clusters']), (4, 2, 2))
            with (output / 'human_splits.csv').open() as stream:
                splits = [row for row in csv.DictReader(stream)
                          if row['reference_set'] == 'reference-local-news' and row['scope'] == 'overall']
            self.assertEqual(len(splits), 5)
            for split in splits:
                self.assertEqual(split['units_per_half'], '2')
                self.assertAlmostEqual(float(split['distance']), .8)
            with (output / 'scores.csv').open() as stream:
                row = next(row for row in csv.DictReader(stream) if row['reference_set'] == 'reference-local-news')
            self.assertEqual(row['bootstrap_valid'], '3')
            self.assertEqual(row['reference_age'], '')
            self.assertEqual([path.name for path in (output / 'by_age').glob('*.csv')], ['ages-9-10.csv'])

    @staticmethod
    def _manifest(root, name, kind, sentences, names, documents, lemmas=0, features=0,
                  add_short_tail=False, selection=None):
        document_rows = []
        for number, values in enumerate(documents):
            document_id = f'{name}_document{number}'
            cache = root / document_id
            cache.mkdir()
            path = cache / 'features.csv'
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['unit_id', *names])
                for index, value in enumerate(values):
                    start = 1 + index * sentences
                    writer.writerow([f'{document_id}:sentences:{start}-{start + sentences - 1}', *([value] * len(names))])
                if add_short_tail:
                    start = 1 + len(values) * sentences
                    writer.writerow([f'{document_id}:sentences:{start}-{start}', *([100] * len(names))])
            conditions = {'constraints': {'length_constraints': {'number_of_sentences': {'min': sentences, 'max': sentences}},
                                          'vocabulary_constraints': {'items': ['lemma'] * lemmas},
                                          'linguistic_constraints': {'items': ['feature'] * features}},
                          'metadata': {'sampling': {'lemma_sampling_id': f'build{lemmas}', 'lemma_selection_id': str(number)}}}
            genre = (selection or {}).get('genre')
            document_rows.append(dict(document_id=document_id, units=len(values) + add_short_tail,
                                      cache=str(cache), artifact_sha256={'features.csv': file_sha256(path)},
                                      book_id=document_id if kind == 'tcbc' else None, conditions=conditions,
                                      register=(selection or {}).get('register', 3 if genre == 'textbooks' else 1),
                                      path=str(root / 'collection.conllu') if kind == 'reference' else None,
                                      generation='run', experiment=name, model='model', backend='backend'))
        manifest = dict(schema_version=1, feature_names=names, kind=kind, selection=selection or {},
                        documents=document_rows,
                        snippet_sentences=None if kind == 'generations' else sentences)
        manifest['corpus_id'] = digest(json.dumps(manifest, sort_keys=True))
        path = root / f'{name}.json'
        write_json(path, manifest)
        return path
