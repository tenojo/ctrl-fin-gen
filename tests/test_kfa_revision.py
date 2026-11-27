"""Revision checks use ONLY synthetic corpora and fake parsers, never TCBC."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from linguistic_eval.kfa_support.clauses import clause_relations
from linguistic_eval.kfa_support.conllu import read_sentences
from linguistic_eval.kfa_support.corpus import extract_corpus, tcbc_sources
from linguistic_eval.kfa_support.features import extract_features
from linguistic_eval.kfa_support.syllables import FinnSyllCounter


def sentence(rows, text=None):
    comment = '' if text is None else '# text = ' + text + '\n'
    return comment + ''.join(
        f'{i}\t{form}\t{lemma}\t{pos}\t_\t{feats}\t{head}\t{relation}\t_\t_\n'
        for i, (form, lemma, pos, head, relation, feats) in enumerate(rows, 1)) + '\n'


GOOD = sentence([('Kissa', 'kissa', 'NOUN', 2, 'nsubj', '_'),
                 ('nukkuu', 'nukkua', 'VERB', 0, 'root', 'VerbForm=Fin'),
                 ('.', '.', 'PUNCT', 2, 'punct', '_')], 'Kissa nukkuu.')
FUSED = GOOD.replace('Kissa\tkissa', 'Iso kissa\tiso#kissa').replace('# text = Kissa', '# text = Iso kissa')
BAD_LEMMA = GOOD.replace('\tkissa\t', '\tkissaan\t')


class ClauseTests(unittest.TestCase):
    def measure(self, rows):
        return clause_relations(next(read_sentences(sentence(rows))))

    def test_berman_9a_subordinate_two_member_coordination_is_one_stack(self):
        # went [because [getting old] and [going to die]]
        rows = [('went', 'go', 'VERB', 0, 'root', '_'),
                ('getting', 'get', 'VERB', 1, 'advcl', '_'),
                ('going', 'go', 'VERB', 2, 'conj', '_')]
        nesting, stacking, audit = self.measure(rows)
        self.assertEqual((nesting, stacking), (0, 1))
        self.assertEqual(audit['stacking_matches'][0]['number_of_clauses'], 2)

    def test_berman_9b_deeper_adverbial_in_complement_is_nesting(self):
        rows = [('thought', 'think', 'VERB', 0, 'root', '_'),
                ('hit', 'hit', 'VERB', 1, 'ccomp', '_'),
                ('did', 'do', 'VERB', 2, 'advcl', '_')]
        nesting, stacking, audit = self.measure(rows)
        self.assertEqual((nesting, stacking), (1, 0))
        self.assertEqual(audit['nesting_matches'][0]['outer_head'], 2)

    def test_nesting_at_every_depth_and_through_nominal_nodes(self):
        rows = [('sanoo', 'sanoa', 'VERB', 0, 'root', '_'),
                ('tietävän', 'tietää', 'VERB', 1, 'ccomp', '_'),
                ('miehen', 'mies', 'NOUN', 2, 'obj', '_'),
                ('tulevan', 'tulla', 'VERB', 3, 'acl:relcl', '_'),
                ('nukkuakseen', 'nukkua', 'VERB', 4, 'advcl', '_')]
        nesting, stacking, audit = self.measure(rows)
        self.assertEqual((nesting, stacking), (2, 0))
        self.assertEqual(audit['nesting_matches'][0]['intervening_word_paths']['4'], [3])

    def test_deeper_stacking_flat_and_chained_are_one_group(self):
        rows = [('sanoo', 'sanoa', 'VERB', 0, 'root', '_'),
                ('tietävän', 'tietää', 'VERB', 1, 'ccomp', '_'),
                ('tulevan', 'tulla', 'VERB', 2, 'ccomp', '_'),
                ('menevän', 'mennä', 'VERB', 3, 'conj', '_'),
                ('nukkuvan', 'nukkua', 'VERB', 4, 'conj', '_')]
        nesting, stacking, audit = self.measure(rows)
        self.assertEqual((nesting, stacking), (1, 1))
        self.assertEqual(audit['stacking_matches'][0]['clause_heads'], [3, 4, 5])

    def test_nominal_phrase_coordination_and_main_coordination_are_excluded(self):
        rows = [('kuulin', 'kuulla', 'VERB', 0, 'root', '_'),
                ('näkevän', 'nähdä', 'VERB', 1, 'ccomp', '_'),
                ('kissan', 'kissa', 'NOUN', 2, 'obj', '_'),
                ('koiran', 'koira', 'NOUN', 3, 'conj', '_'),
                ('menin', 'mennä', 'VERB', 1, 'conj', '_')]
        self.assertEqual(self.measure(rows)[:2], (0, 0))

    def test_nonverbal_predicates_require_evidence_and_ambiguity_is_audited(self):
        rows = [('tiedän', 'tietää', 'VERB', 0, 'root', '_'),
                ('vanha', 'vanha', 'ADJ', 1, 'ccomp', '_'),
                ('hän', 'hän', 'PRON', 2, 'nsubj:cop', '_'),
                ('heikko', 'heikko', 'ADJ', 2, 'conj', '_')]
        self.assertEqual(self.measure(rows)[1], 0)
        self.assertEqual(len(self.measure(rows)[2]['ambiguous_nonverbal_conjuncts']), 1)
        rows.append(('on', 'olla', 'AUX', 4, 'cop', 'VerbForm=Fin'))
        self.assertEqual(self.measure(rows)[1], 1)




class SyllableAdapterTests(unittest.TestCase):
    def fake_counter(self, root):
        package = root / 'finnsyll'
        package.mkdir()
        (package / '__init__.py').write_text('# synthetic engine fixture\n')
        class Engine:
            def __init__(self, **kwargs):
                self.options = kwargs
            def syllabify(self, word):
                return {'aie': ['a.ie'], 'runoja': ['ru.no.ja'], 'vapaus': ['va.pa.us', 'va.paus']}.get(word.lower(), [word])
        module = SimpleNamespace(__file__=str(package / '__init__.py'), FinnSyll=Engine)
        with patch('linguistic_eval.kfa_support.syllables.importlib.import_module', return_value=module):
            return FinnSyllCounter()

    def test_explicit_api_adapter_records_alternatives_and_handles_punctuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            counter = self.fake_counter(Path(tmp))
            self.assertEqual(counter('aie'), 2)
            self.assertEqual(counter('runoja'), 3)
            self.assertEqual(counter('...'), 0)
            self.assertEqual(counter('123'), 0)
            variants = counter.measure('vapaus')
            self.assertEqual((variants['count'], variants['minimum_variant_count'], variants['maximum_variant_count']), (3, 2, 3))
            values, audit = extract_features(list(read_sentences(sentence(
                [('aie', 'aie', 'NOUN', 0, 'root', '_')]))), syllable_counter=counter)
            self.assertEqual(values['AvgSylPerSent'], 2)
            self.assertEqual(audit['syllable_engine'], 'finnsyll')

    def test_counter_profile_invalidates_cache_and_changes_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counter = self.fake_counter(root)
            path = root / 'a_9_1.conllu'
            path.write_text(GOOD)
            sources = [{'path': str(path), 'kind': 'tcbc', 'book_id': path.stem, 'document_id': path.stem}]
            first = extract_corpus(sources, root / 'old.json', cache_root=root / 'cache')
            second = extract_corpus(sources, root / 'new.json', cache_root=root / 'cache', syllable_counter=counter)
            self.assertNotEqual(first['corpus_id'], second['corpus_id'])
            self.assertEqual(second['reused_documents'], 0)
            catalog = json.loads((root / 'new.json').read_text())['feature_catalog']
            self.assertEqual(next(row for row in catalog if row['name'] == 'AvgSylPerSent')['origin'], 'adjusted')


if __name__ == '__main__':
    unittest.main()
