"""Scientific and data-integrity checks for the independent KFA implementation."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from linguistic_eval._files import digest, read_json, write_json
from linguistic_eval.kfa_main import main as kfa_main, parse_filters
from linguistic_eval.kfa_support.conllu import read_sentences, sentence_blocks
from linguistic_eval.kfa_support.corpus import extract_corpus, generated_sources, tcbc_sources
from linguistic_eval.kfa_support.features import extract_features, mattr, count_syllables_finnish
from linguistic_eval.kfa_support.lauseenvastike import detect
from linguistic_eval.kfa_support.parsebank import ZipfIndex, build_index
from linguistic_eval.kfa_support.references import reference_sources

try:
    import numpy as np
except ImportError:
    np = None


def sentence(rows):
    """Rows: FORM, UPOS, HEAD, DEPREL, optional FEATS."""
    return ''.join(f'{i}\t{form}\t{form.lower()}\t{pos}\t_\t{rest[0] if rest else "_"}\t{head}\t{dep}\t_\t_\n'
                   for i, (form, pos, head, dep, *rest) in enumerate(rows, 1)) + '\n'


SIMPLE = sentence([('Kissa', 'NOUN', 2, 'nsubj', 'Case=Nom|Number=Sing'),
                   ('nukkuu', 'VERB', 0, 'root', 'VerbForm=Fin|Tense=Pres'),
                   ('.', 'PUNCT', 2, 'punct')])


class FeatureTests(unittest.TestCase):
    def test_legacy_denominators_and_readability_are_explicit(self):
        values, audit = extract_features(list(read_sentences(SIMPLE)))
        self.assertAlmostEqual(values['NOUN'], 1 / 3)
        self.assertAlmostEqual(values['Case=Nom'], 1 / 3)
        self.assertAlmostEqual(values['VERB_Phrase'], 1 / 3)
        self.assertEqual(values['MLS'], 3)  # Punctuation deliberately included.
        self.assertAlmostEqual(values['Func2ContWordRatio'], 0.5)
        self.assertEqual(values['MeanTreeDepth'], 1)
        self.assertEqual(values['MLC'], 3)
        self.assertEqual(audit['words'], 2)
        self.assertEqual(audit['tokens'], 3)
        self.assertEqual(values['AvgSylPerSent'], 4)
        self.assertAlmostEqual(values['F-K-GradeLevel'], 0.39 * 3 + 11.8 * 4 / 3 - 15.59)
        self.assertIsNone(values['SMOG'])
        self.assertIsNone(values['MATTR'])
        self.assertIn('SMOG', audit['missing_values'])

    def test_complete_morph_values_and_exact_deprel_subtypes(self):
        text = sentence([('Talon', 'NOUN', 2, 'nmod:poss', 'Case=Acc,Gen|Number=Sing'),
                         ('tullessa', 'VERB', 0, 'root', 'VerbForm=Inf|InfForm=2|Case=Ine')])
        values, _ = extract_features(list(read_sentences(text)))
        self.assertEqual(values['Case=Gen'], 0)
        self.assertEqual(values['nmod'], 0)
        self.assertEqual(values['nmod:poss'], 0.5)

    def test_mattr_has_all_overlapping_windows_and_no_fallback(self):
        forms = ['a', 'a', 'b', 'b', 'c']
        self.assertAlmostEqual(mattr(forms, 3), (2 / 3 + 2 / 3 + 2 / 3) / 3)
        self.assertIsNone(mattr(['a'] * 29))
        self.assertEqual(mattr(['a'] * 30), 1 / 30)
        self.assertEqual(mattr([str(i) for i in range(31)]), 1)

    def test_pos_mattr_filters_before_window_and_corrected_variation_remains(self):
        text = sentence([(f'Kissa{i % 2}', 'NOUN', 0 if i == 0 else 1,
                          'root' if i == 0 else 'conj') for i in range(31)] +
                        [('juoksee', 'VERB', 1, 'acl')])
        values, audit = extract_features(list(read_sentences(text)))
        self.assertAlmostEqual(values['NOUN_MATTR'], 2 / 30)
        self.assertAlmostEqual(values['NOUN_Variation_Corrected'], 2 / (62 ** 0.5))
        self.assertIsNone(values['VERB_MATTR'])
        self.assertEqual(values['ADJ_Variation_Corrected'], 0)
        self.assertEqual(audit['pos_variation']['NOUN']['mattr_windows'], 2)

    def test_syllable_heuristic_retains_known_legacy_behavior(self):
        self.assertEqual(count_syllables_finnish('kissa'), 2)
        self.assertEqual(count_syllables_finnish('Aie'), 1)  # Known legacy limitation.
        self.assertEqual(count_syllables_finnish('.'), 0)
        self.assertEqual(count_syllables_finnish('123'), 0)

    def test_smog_deterministic_at_30_sentences(self):
        sentences = list(read_sentences(SIMPLE * 30))
        a, audit = extract_features(sentences)
        b, _ = extract_features(sentences)
        self.assertEqual(a['SMOG'], b['SMOG'])
        self.assertEqual(a['SMOG'], 3.1291)
        self.assertEqual(audit['smog_sentence_indices_in_unit'], list(range(1, 31)))

    def test_nested_clauses_and_non_destructive_clause_length(self):
        text = sentence([('Sanoo', 'VERB', 0, 'root'), ('tietävän', 'VERB', 1, 'ccomp'),
                         ('tulevan', 'VERB', 2, 'ccomp'), ('ja', 'CCONJ', 5, 'cc'),
                         ('menevän', 'VERB', 2, 'conj')])
        parsed = list(read_sentences(text))
        values, audit = extract_features(parsed)
        self.assertEqual(values['NestingOfClauses'], 1)
        self.assertEqual(values['StackingOfClauses'], 1)
        self.assertEqual(values['MeanTreeDepth'], 3)
        self.assertEqual(audit['clause_lengths'], [1, 3, 1])
        self.assertAlmostEqual(values['MLC'], 5 / 3)
        self.assertEqual(values, extract_features(parsed)[0])

    def test_frequency_cutoff_case_and_oov_are_not_conflated(self):
        text = sentence([('Kissa', 'NOUN', 0, 'root'), ('kissa', 'NOUN', 1, 'conj'),
                         ('harvinainen', 'ADJ', 1, 'amod'), ('puuttuu', 'VERB', 1, 'acl'),
                         ('.', 'PUNCT', 1, 'punct')])
        values, audit = extract_features(list(read_sentences(text)), {'Kissa': 3, 'kissa': 3.00001, 'harvinainen': 1})
        self.assertEqual(values['Parsebank_common'], 0.25)
        self.assertEqual(values['Parsebank_rare'], 0.5)
        self.assertEqual(values['Parsebank_oov'], 0.25)
        self.assertEqual(values['Parsebank_coverage'], 0.75)
        self.assertEqual(audit['parsebank_counts']['matched'], 3)
        self.assertEqual(audit['parsebank_wordforms'][-1]['category'], 'oov')
        unavailable, _ = extract_features(list(read_sentences(text)))
        self.assertIsNone(unavailable['Parsebank_rare'])

    def test_reader_ignores_mwt_and_empty_nodes_keeps_tails(self):
        text = '# comment\n1-2\tcompound\t_\t_\t_\t_\t_\t_\t_\t_\n' + SIMPLE.replace('\n\n', '\n2.1\textra\textra\tX\t_\t_\t2\tdep\t_\t_\n\n')
        parsed = list(read_sentences(text * 21))
        blocks = list(sentence_blocks(iter(parsed), 10))
        self.assertEqual([len(block) for _, block in blocks], [10, 10, 1])
        self.assertEqual([start for start, _ in blocks], [1, 11, 21])
        self.assertEqual(len(parsed[0]), 3)

    def test_reader_rejects_unmeasurable_trees_and_fused_forms(self):
        for text in (SIMPLE.replace('2\tnsubj', '99\tnsubj'),
                     SIMPLE.replace('0\troot', '1\troot'),
                     SIMPLE.replace('Kissa\t', 'Iso kissa\t', 1)):
            with self.subTest(text=text), self.assertRaises(ValueError):
                list(read_sentences(text, fused_forms='error'))

    def test_imported_root_tag_mismatches_and_preserved_fused_rows_are_audited(self):
        text = sentence([('eli', 'CCONJ', 0, 'cc')])
        values, audit = extract_features(list(read_sentences(text)))
        self.assertEqual(audit['root_tag_mismatches'], 1)
        self.assertEqual(values['root'], 0)
        self.assertIsNone(values['MLC'])
        fused = SIMPLE.replace('Kissa\t', 'Iso kissa\t', 1)
        values, audit = extract_features(list(read_sentences(fused, fused_forms='keep')))
        self.assertEqual(audit['fused_tokens'], 1)
        self.assertEqual(audit['words'], 2)  # Original parser rows, not guessed components.
        self.assertEqual(audit['fused_form_rows'][0]['form'], 'Iso kissa')

    def test_multiple_roots_retain_unit_but_make_tree_features_missing(self):
        text = sentence([('Kissa', 'NOUN', 0, 'root'), ('nukkuu', 'VERB', 0, 'root'),
                         ('_', 'PUNCT', 2, 'punct')])
        values, audit = extract_features(list(read_sentences(text)))
        self.assertEqual(audit['multiple_root_sentences'], 1)
        self.assertEqual(values['NOUN'], 1 / 3)
        self.assertIsNone(values['MeanTreeDepth'])
        self.assertIsNone(values['MLC'])
        self.assertIn('MeanTreeDepth', audit['missing_values'])


class LauseenvastikeTests(unittest.TestCase):
    def test_morphology_recognizes_suffix_variants_and_rejects_acl_from_total(self):
        for form, feats, rule in (
            ('tulevan', 'VerbForm=Part|PartForm=Pres|Case=Gen', 'referative_present'),
            ('tulleen', 'VerbForm=Part|PartForm=Past|Case=Gen|Voice=Act', 'referative_past_active'),
            ('tehdyn', 'VerbForm=Part|PartForm=Past|Case=Gen|Voice=Pass', 'referative_past_passive'),
            ('ollessa', 'VerbForm=Inf|InfForm=2|Case=Ine', 'temporal_simultaneous'),
            ('tultua', 'VerbForm=Part|PartForm=Past|Voice=Pass|Case=Par|Number=Sing', 'temporal_anterior'),
            ('tehdäkseen', 'VerbForm=Inf|InfForm=1|Case=Tra|Person[psor]=3', 'final'),
            ('tehden', 'VerbForm=Inf|InfForm=2|Case=Ins', 'modal'),
        ):
            with self.subTest(form=form):
                text = sentence([('Sanoi', 'VERB', 0, 'root'), (form, 'VERB', 1, 'xcomp:ds', feats)])
                counts, candidates = detect(list(read_sentences(text)))
                self.assertEqual(counts['total'], 1)
                self.assertEqual(counts[rule], 1)
                self.assertTrue(candidates[0]['core_accepted'])
        text = sentence([('Koira', 'NOUN', 0, 'root'),
                         ('tulevan', 'VERB', 1, 'acl', 'VerbForm=Part|PartForm=Pres|Case=Gen')])
        counts, _ = detect(list(read_sentences(text)))
        self.assertEqual(counts['total'], 0)
        self.assertEqual(counts['participial_acl'], 1)

    def test_aux_cop_and_conj_inherit_clausal_context(self):
        text = sentence([('Kuulin', 'VERB', 0, 'root'), ('hyvän', 'ADJ', 1, 'ccomp'),
                         ('olevan', 'AUX', 2, 'cop', 'VerbForm=Part|PartForm=Pres|Case=Gen'),
                         ('tulevan', 'VERB', 2, 'conj', 'VerbForm=Part|PartForm=Pres|Case=Gen')])
        counts, candidates = detect(list(read_sentences(text)))
        self.assertEqual(counts['total'], 2)
        self.assertEqual([row['context_relation'] for row in candidates], ['ccomp', 'ccomp'])

    def test_adposition_and_purpose_without_possessive_are_reviewable_rejections(self):
        text = sentence([('Tulin', 'VERB', 0, 'root'),
                         ('johtuen', 'VERB', 1, 'case', 'VerbForm=Inf|InfForm=2|Case=Ins'),
                         ('tehdäkse', 'VERB', 1, 'advcl', 'VerbForm=Inf|InfForm=1|Case=Tra')])
        counts, candidates = detect(list(read_sentences(text)))
        self.assertEqual(counts['total'], 0)
        self.assertEqual(len(candidates), 2)
        self.assertFalse(candidates[1]['possessive_requirement_met'])


class CacheAndSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def test_zipf_index_reuse_exact_lookup_and_changed_resource(self):
        source, output = self.root / 'zipfs.txt', self.root / 'index.sqlite'
        source.write_text('3 Kissa\n4 kissa\n1 harvinainen\n', encoding='utf-8')
        first = build_index(source, output)
        self.assertEqual(build_index(source, output), first)
        with ZipfIndex(output) as index:
            self.assertEqual(index.lookup(['Kissa', 'kissa', 'KISSA']), {'Kissa': 3, 'kissa': 4})
        source.write_text('4 kissa\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            build_index(source, output)
        self.assertNotEqual(build_index(source, output, overwrite=True)['source_sha256'], first['source_sha256'])

    def test_bad_index_is_not_published(self):
        source, output = self.root / 'zipfs.txt', self.root / 'index.sqlite'
        for text in ('nan kissa\n', '3 kissa\n2 kissa\n', ''):
            source.write_text(text)
            with self.assertRaises(Exception):
                build_index(source, output)
            self.assertFalse(output.exists())

    def test_subcorpora_tails_and_cache_invalidation(self):
        for name in ('one_9_3', 'two_10_3', 'three_9_1'):
            (self.root / (name + '.conllu')).write_text(SIMPLE * 21)
        sources = tcbc_sources(self.root, genre='textbooks', age_min=9, age_max=10)
        self.assertEqual([row['book_id'] for row in sources], ['one_9_3', 'two_10_3'])
        output = self.root / 'corpus.json'
        kwargs = dict(cache_root=self.root / 'cache', snippet_sentences=10)
        first = extract_corpus(sources, output, **kwargs)
        self.assertEqual(first['units'], 6)
        with patch('linguistic_eval.kfa_support.corpus.extract_features', side_effect=AssertionError('Cache not reused')):
            second = extract_corpus(sources, output, **kwargs)
        self.assertEqual(second['corpus_id'], first['corpus_id'])
        self.assertEqual(second['reused_documents'], 2)
        audit = Path(read_json(output)['documents'][0]['cache']) / 'audit.jsonl'
        records = [json.loads(row) for row in audit.read_text().splitlines()]
        self.assertTrue(records[-1]['short_tail'])
        self.assertEqual(records[-1]['book_id'], 'one_9_3')
        Path(sources[0]['path']).write_text(SIMPLE * 22)
        changed = extract_corpus(sources, output, **kwargs)
        self.assertEqual(changed['reused_documents'], 1)
        self.assertNotEqual(changed['corpus_id'], first['corpus_id'])
        self.assertEqual(extract_corpus(sources, output, overwrite=True, **kwargs)['reused_documents'], 0)

    def test_reference_cli_respects_document_boundaries_and_reuses_unchanged_documents(self):
        root = self.root / 'news'
        collection = root / 'local/collection.conllu'
        collection.parent.mkdir(parents=True)
        prefix = '# newdoc id = uutinen ä\n' + SIMPLE * 11 + '# newdoc\n' + SIMPLE * 3
        last_document = '# newdoc id = uutinen ä\n' + SIMPLE * 2
        collection.write_text(prefix + last_document, encoding='utf-8')
        (root / 'plain.conllu').write_text(SIMPLE * 4, encoding='utf-8')
        output = self.root / 'reference.json'
        command = ['extract-reference', '--input', str(root), '--name', 'local-news', '--register', 'news',
                   '--snippet-sentences', '10', '--without-parsebank', '--output', str(output),
                   '--cache-root', str(self.root / 'cache')]

        def extract():
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(kfa_main(command), 0, stderr.getvalue())
            return json.loads(stdout.getvalue())

        first = extract()
        self.assertEqual((first['documents'], first['units']), (4, 5))
        manifest = read_json(output)
        self.assertEqual(manifest['kind'], 'reference')
        self.assertEqual(manifest['selection']['name'], 'local-news')
        self.assertEqual(manifest['selection']['register'], 'news')
        documents = manifest['documents']
        self.assertEqual([document['source_document_id'] for document in documents], ['uutinen ä', None, 'uutinen ä', None])
        self.assertEqual([document['units'] for document in documents], [2, 1, 1, 1])
        self.assertEqual(documents[-1]['document_id'], 'plain.conllu')
        self.assertEqual(len({document['document_id'] for document in documents}), 4)
        self.assertEqual({document['relative_path'] for document in documents}, {'local/collection.conllu', 'plain.conllu'})

        collection.write_text(prefix.replace(SIMPLE * 11, SIMPLE * 12, 1) + last_document, encoding='utf-8')
        self.assertEqual(extract()['reused_documents'], 3)
        self.assertEqual(read_json(output)['totals']['sentences'], 21)

    def test_non_textbooks_can_be_selected_from_caches_without_source_parses(self):
        from linguistic_eval.kfa_support.corpus import load_corpus, subset_tcbc_corpus

        for name in ('fiction_9_1', 'nonfiction_10_2', 'textbook_10_3', 'older_12_1'):
            (self.root / (name + '.conllu')).write_text(SIMPLE * 21)
        self.assertEqual({book['register'] for book in tcbc_sources(self.root, genre='non-textbooks')}, {1, 2})
        source, output = self.root / 'whole.json', self.root / 'other.json'
        extract_corpus(tcbc_sources(self.root), source, cache_root=self.root / 'cache',
                       snippet_sentences=10, selection={'genre': 'whole'})
        for path in self.root.glob('*.conllu'):
            path.unlink()
        subset_tcbc_corpus(source, output, genre='non-textbooks', age_min=9, age_max=10)
        manifest, matrix, book_ids = load_corpus(output)
        self.assertEqual(set(book_ids), {'fiction_9_1', 'nonfiction_10_2'})
        self.assertEqual(manifest['units'], len(matrix))
        self.assertEqual(manifest['totals']['sentences'], 42)
        self.assertEqual(manifest['implementation'], read_json(source)['implementation'])
        with self.assertRaisesRegex(ValueError, 'extends beyond the source manifest'):
            subset_tcbc_corpus(output, self.root / 'wider.json', genre='non-textbooks')

    def make_generation(self):
        experiment = self.root / 'experiments' / 'demo'
        generation = experiment / 'generations' / 'model_run'
        generation.mkdir(parents=True)
        write_json(experiment / 'template/template.json', {})
        write_json(generation / 'manifest.json', {'settings': {'model': 'test-model'}})
        request = {'request_id': 'r', 'conditions': {'constraints': {'length_constraints': {'number_of_sentences': {'max': 10}}}}}
        (generation / 'requests.jsonl').write_text(json.dumps(request) + '\n')
        result = {'request_id': 'r', 'attempt_id': 'a', 'status': 'completed', 'text': 'Kissa nukkuu.'}
        (generation / 'results.jsonl').write_text(json.dumps(result) + '\n' + json.dumps({'status': 'failed'}) + '\n')
        text_id = digest('r\0a')[:24]
        conllu = self.root / 'evaluations/deterministic_checks/demo/model_run/conllus' / (text_id + '.conllu')
        conllu.parent.mkdir(parents=True)
        conllu.write_text(SIMPLE)
        write_json(conllu.with_suffix('.json'), {'status': 'parsed', 'text_sha256': digest(result['text']), 'conllu_sha256': digest(SIMPLE)})
        return generation, conllu

    def test_saved_condition_filters_keep_source_ids_and_require_fresh_parses(self):
        generation, conllu = self.make_generation()
        where = parse_filters(['conditions.constraints.length_constraints.number_of_sentences.max=10'], 'test-model')
        sources, selection = generated_sources(generation, where=where)
        self.assertEqual(sources[0]['request_id'], 'r')
        self.assertEqual(sources[0]['attempt_id'], 'a')
        self.assertEqual(selection['skipped_noncompleted'], 1)
        with self.assertRaises(ValueError):
            generated_sources(generation, where={'settings.model': 'another'})
        conllu.write_text(SIMPLE * 2)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            generated_sources(generation)


@unittest.skipIf(np is None, 'Install requirements/kfa.txt for scientific comparison tests.')
class StatisticsTests(unittest.TestCase):
    def test_weighted_d_matches_hand_calculation_and_reports_missingness(self):
        from linguistic_eval.kfa_support.statistics import comparison_rows
        g = np.array([[1, np.nan, 0], [3, 0, 0], [5, 2, 0]])
        r = np.array([[0, 1, 0], [2, 3, 0], [4, np.nan, 0], [6, 5, 0], [8, 7, 0]])
        rows, _, _ = comparison_rows(g, r, ['x', 'partial', 'constant'])
        # G mean=3, variance=4; R mean=4, variance=10; weighted pooled var=8.
        self.assertAlmostEqual(rows[0]['d'], -1 / np.sqrt(8))
        self.assertEqual(rows[1]['n_generated'], 2)
        self.assertEqual(rows[1]['n_reference'], 4)
        self.assertEqual(rows[2]['exclusion_reason'], 'zero_pooled_variance')
        self.assertTrue(np.isnan(rows[2]['d']))

    def test_book_aggregate_bootstrap_equals_explicit_duplicate_snippets_with_missing_values(self):
        from linguistic_eval.kfa_support.bootstrap import bootstrap_books
        from linguistic_eval.kfa_support.statistics import book_moments, cohens_d, mean_variance, moments
        r = np.array([[1, np.nan], [3, 5], [7, 4], [8, 9], [9, 3], [15, 8]])
        ids = ['a', 'a', 'b', 'c', 'c', 'c']
        g = np.array([[0, 2], [4, 7], [8, 9]])
        gm, gc = moments(g)
        gs = mean_variance(gm, gc)
        books, grouped, center = book_moments(r, ids)
        actual, _, _ = bootstrap_books(gs, grouped, center, ['x', 'y'], repetitions=25, seed=6, checkpoint_every=7)
        rng = np.random.default_rng(6)
        for replicate in actual:
            drawn = rng.integers(3, size=3)
            explicit = np.concatenate([r[np.array(ids) == books[j]] for j in drawn])
            rm, rc = moments(explicit)
            expected, _ = cohens_d(gs, mean_variance(rm, rc))
            np.testing.assert_allclose(replicate, expected, equal_nan=True, atol=1e-12)
        # Extending B / changing checkpoint boundaries retains the same prefix.
        longer, _, convergence = bootstrap_books(gs, grouped, center, ['x', 'y'], repetitions=30, seed=6, checkpoint_every=9)
        np.testing.assert_allclose(actual, longer[:25], equal_nan=True)
        self.assertEqual(convergence[-1]['repetitions'], 30)

    def test_leave_one_book_out_matches_direct_omission(self):
        from linguistic_eval.kfa_support.statistics import book_moments, comparison_rows, leave_one_book_out
        g, r = np.array([[0.], [1.], [3.]]), np.array([[2.], [4.], [5.], [9.]])
        _, gs, _ = comparison_rows(g, r, ['x'])
        books, grouped, center = book_moments(r, ['a', 'a', 'b', 'b'])
        rows = leave_one_book_out(gs, grouped, center, books, ['x'])
        expected, _, _ = comparison_rows(g, r[2:], ['x'])
        self.assertAlmostEqual(rows[0]['d_without_book'], expected[0]['d'])

    def test_comparison_workflow_emits_strict_json_bootstrap_and_auditable_caches(self):
        from linguistic_eval.kfa_support.comparison import compare_corpora
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'a_9_3.conllu').write_text(SIMPLE * 21)
            (root / 'b_9_3.conllu').write_text(SIMPLE.replace('Kissa', 'Pikkuinen') * 21)
            sources = tcbc_sources(root)
            extract_corpus(sources, root / 'reference.json', cache_root=root / 'cache', snippet_sentences=10)
            generated = [{**source, 'kind': 'generations', 'book_id': None} for source in sources]
            extract_corpus(generated, root / 'generated.json', cache_root=root / 'gen_cache')
            result = compare_corpora(root / 'generated.json', root / 'reference.json',
                                     output_root=root / 'analysis', repetitions=20, checkpoint_every=10)
            output = Path(result['output'])
            self.assertTrue((output / 'book_influence.csv').is_file())
            self.assertTrue((output / 'bootstrap_convergence.csv').is_file())
            self.assertNotIn('NaN', (output / 'comparison.json').read_text())
            self.assertEqual(np.load(output / 'book_bootstrap_samples.npz')['d'].shape, (20, 164))

            ordinary, selection = reference_sources(root, name='fixture-news', register='news')
            generic = root / 'generic.json'
            extract_corpus(ordinary, generic, cache_root=root / 'cache', selection=selection)
            compared = compare_corpora(root / 'generated.json', generic, output_root=root / 'analysis')
            self.assertTrue((Path(compared['output']) / 'kfa.csv').is_file())

            manifest = read_json(root / 'generated.json')
            feature_file = Path(manifest['documents'][0]['cache']) / 'features.csv'
            feature_file.write_text('corrupted')
            with self.assertRaisesRegex(ValueError, 'Changed feature cache'):
                compare_corpora(root / 'generated.json', root / 'reference.json', output_root=root / 'another')


if __name__ == '__main__':
    unittest.main()
