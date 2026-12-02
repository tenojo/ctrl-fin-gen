"""Recover comments from original source text; never change token annotations."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from linguistic_eval._files import digest, read_json, read_jsonl, write_json, write_text
from linguistic_eval.cli import main
from linguistic_eval.conllu_export import export_conllu_metadata
from linguistic_eval.conllu_metadata import annotate_conllu
from linguistic_eval.feature_extractor import extract_features, extract_folder
from linguistic_eval.parser_checks import check_folder
from linguistic_eval.trankit_support._trankit_worker import finalize_parse


def row(key, form):
    return f'{key}\t{form}\t{form.lower()}\tNOUN\tN\tCase=Nom\t0\troot\t_\t_'


def token_rows(text):
    return [line for line in text.splitlines() if line and not line.startswith('#')]


class MetadataTests(unittest.TestCase):
    def test_original_punctuation_spacing_and_newlines_are_retained_in_single_line_comments(self):
        conllu = '\n'.join([row(1, '”'), row(2, 'Hei'), row(3, ','), row(4, 'maailma'),
                            row(5, '!'), row(6, '”')]) + '\n\n' + row(1, 'Taas.') + '\n\n'
        source = '  ”Hei,\nmaailma!”  \n\nTaas.  '
        annotated = annotate_conllu(conllu, document_id='doc-a', source_text=source)
        self.assertIn('# text = ”Hei, maailma!”\n', annotated)
        self.assertIn('# text = Taas.\n', annotated)
        self.assertIn('# sent_id = doc-a-0001\n', annotated)
        self.assertIn('# sent_id = doc-a-0002\n', annotated)
        self.assertEqual(annotated.count('# newdoc id = '), 1)
        self.assertEqual(token_rows(annotated), token_rows(conllu))
        self.assertEqual(extract_features(annotated), extract_features(conllu))

    def test_multiword_expansions_empty_nodes_and_new_sentence_ids_align_to_surface(self):
        conllu = '\n'.join([row('1-2', 'Ettei'), row(1, 'Että'), row('1.1', 'missing'),
                            row(2, 'ei'), row(3, 'tule'), row(4, '.')])
        conllu += '\n\n' + row(1, 'Ettei') + '\n\n'
        annotated = annotate_conllu(conllu, document_id='doc', source_text='Ettei tule. Ettei')
        self.assertIn('# text = Ettei tule.\n', annotated)
        self.assertIn('# text = Ettei\n', annotated)
        self.assertEqual(token_rows(annotated), token_rows(conllu))

    def test_repeated_sentences_stable_ids_and_idempotence(self):
        conllu = (row(1, 'Hei.') + '\n\n') * 2
        first = annotate_conllu(conllu, document_id='document', source_text='Hei. Hei.')
        self.assertEqual(first, annotate_conllu(first, document_id='document', source_text='Hei. Hei.'))
        second = annotate_conllu(first, document_id='other')
        self.assertIn('# sent_id = other-0002', second)
        self.assertNotIn('# sent_id = document', second)
        self.assertEqual(second.count('# text = Hei.'), 2)

    def test_unrelated_comments_survive_replacement(self):
        old = '# newdoc id = old\n# sent_id = old-1\n# text = old\n# text_en = Hello\n# speaker = teacher\n'
        old += row(1, 'Hei.') + '\n\n'
        new = annotate_conllu(old, document_id='new', source_text='Hei.')
        self.assertIn('# text_en = Hello\n# speaker = teacher\n', new)
        self.assertNotIn('# text = old', new)
        self.assertEqual(new.count('# sent_id = '), 1)

    def test_alignment_fails_rather_than_inventing_sentence_text(self):
        conllu = row(1, 'Hei') + '\n\n'
        for source in ('Moi', 'ennen Hei', 'Hei jälkeen'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                annotate_conllu(conllu, document_id='doc', source_text=source)
        with self.assertRaises(ValueError):
            annotate_conllu(conllu, document_id='doc')
        with self.assertRaises(ValueError):
            annotate_conllu(conllu, document_id='bad\nid', source_text='Hei')

    def test_native_finalization_adds_metadata_for_single_and_batched_result_paths(self):
        conllu = row(1, 'Hei.') + '\n\n'
        for batch_info in (None, {'policy': 'fixture', 'inputs': 2}):
            result = finalize_parse('Hei.', {'text': 'Hei.'}, convert=lambda _: conllu,
                                    metadata={}, repairs=[], batch_info=batch_info)
            self.assertIn('# text = Hei.', result['conllu'])
            self.assertIn('# sent_id = ', result['conllu'])
            self.assertEqual(result['parser']['conllu_metadata_version'], '1')
            self.assertEqual(token_rows(result['conllu']), token_rows(conllu))


class SavedExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'original/experiment/batch'
        self.output = self.root / 'annotated'
        self.text_id = 'a' * 24
        self.conllu = row(1, 'Hei.') + '\n\n'
        write_json(self.source / 'constraints.json', {'texts': [
            {'text_id': self.text_id, 'request_id': 'request', 'attempt_id': 'original-attempt',
             'text': 'Hei.', 'text_sha256': digest('Hei.'), 'constraints': {}}]})
        self.parse_path = self.source / 'conllus' / (self.text_id + '.json')
        write_text(self.parse_path.with_suffix('.conllu'), self.conllu)
        write_json(self.parse_path, {'text_id': self.text_id, 'text_sha256': digest('Hei.'),
                   'conllu_sha256': digest(self.conllu), 'status': 'parsed', 'parsing_version': '2',
                   'parser': {'device': 'cuda', 'internal_batch_sizes': {'tokenizer': 24, 'tagger': 64}},
                   'execution': {'batch_size': 128}, 'attempt_id': 'original-attempt'})

    def test_saved_export_preserves_sources_hashes_and_provenance_without_starting_models(self):
        before = {str(p): p.read_bytes() for p in self.source.rglob('*') if p.is_file()}
        with patch('subprocess.Popen') as spawn:
            result = export_conllu_metadata(self.source, self.output)
            spawn.assert_not_called()
        self.assertEqual((result['annotated'], result['sentences']), (1, 1))
        path = self.output / 'conllus' / (self.text_id + '.conllu')
        annotated = path.read_text()
        self.assertIn('# sent_id = ' + self.text_id + '-0001', annotated)
        self.assertEqual(token_rows(annotated), token_rows(self.conllu))
        [parsed] = read_jsonl(self.output / 'parses.jsonl')
        self.assertEqual(parsed['conllu_sha256'], digest(annotated))
        self.assertEqual(parsed['metadata_export']['source_conllu_sha256'], digest(self.conllu))
        self.assertEqual(parsed['parser'], read_json(self.parse_path)['parser'])
        self.assertEqual(parsed['execution']['batch_size'], 128)
        self.assertEqual(parsed['attempt_id'], 'original-attempt')
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.source.rglob('*') if p.is_file()})
        self.assertEqual(extract_folder(self.output)['extracted'], 1)
        self.assertEqual(check_folder(self.output)['checked'], 1)
        exported_again = self.root / 'annotated_again'
        self.assertEqual(export_conllu_metadata(self.output, exported_again)['annotated'], 1)
        self.assertEqual(read_jsonl(exported_again / 'parses.jsonl')[0]['conllu_sha256'], digest(annotated))

    def test_recursive_cli_export_and_existing_output_rejection(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), patch('subprocess.Popen') as spawn:
            command = ['annotate-conllu', '--input', str(self.root / 'original'),
                       '--output-folder', str(self.output)]
            self.assertEqual(main(command), 0)
            self.assertEqual(main(command), 1)
            spawn.assert_not_called()
        self.assertTrue((self.output / 'experiment/batch/conllus' / (self.text_id + '.conllu')).is_file())

    def test_hash_and_alignment_validation_happen_before_output_creation(self):
        write_json(self.parse_path, {**read_json(self.parse_path), 'conllu_sha256': 'wrong'})
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            export_conllu_metadata(self.source, self.output)
        self.assertFalse(self.output.exists())
        write_json(self.parse_path, {**read_json(self.parse_path), 'conllu_sha256': digest(self.conllu)})
        index = read_json(self.source / 'constraints.json')
        index['texts'][0].update(text='Mismatch', text_sha256=digest('Mismatch'))
        write_json(self.source / 'constraints.json', index)
        write_json(self.parse_path, {**read_json(self.parse_path), 'text_sha256': digest('Mismatch')})
        with self.assertRaisesRegex(ValueError, 'Cannot align'):
            export_conllu_metadata(self.source, self.output)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
