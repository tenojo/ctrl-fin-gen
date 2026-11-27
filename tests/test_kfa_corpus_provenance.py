"""Read-only cleaner artifact compatibility; no cleaner package or parser."""

import json
from pathlib import Path
import tempfile
import unittest

from linguistic_eval._files import digest, write_json
from linguistic_eval.kfa_support.corpus import tcbc_sources
from linguistic_eval.kfa_support.parsebank import file_sha256


class ReferenceProvenanceTests(unittest.TestCase):
    def make_collection(self, folder, *, standalone):
        path = folder / 'example_9_1.conllu'
        path.write_text('# fixture: no parsing is needed for source selection\n')
        run_name, index, reports = (('cleaning_run.json', 'source_documents', 'cleaning_reports') if standalone else
                                    ('repair_run.json', 'source_books', 'repair_reports'))
        run = {'status': 'finished', 'config': {index: {path.name: digest('original')}}}
        write_json(folder / run_name, run)
        write_json(folder / reports / 'example_9_1.json', {
            'output_sha256': file_sha256(path), 'source_sha256': digest('original'),
            'counts': {'reparsed_sentences': 1}, 'parser_provenance': {'fixture': {'device': 'cpu'}},
        })
        return path, folder / run_name

    def test_standalone_and_legacy_reports_retain_verified_provenance(self):
        for standalone in (False, True):
            with self.subTest(standalone=standalone), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                path, _ = self.make_collection(folder, standalone=standalone)
                source = tcbc_sources(folder)[0]
                self.assertEqual(source['book_id'], path.stem)
                self.assertEqual(source['repair_provenance']['original_book_sha256'], digest('original'))
                self.assertEqual(source['repair_provenance']['format'],
                                 'finnish-conllu-cleaner' if standalone else 'legacy_repair')
                self.assertIn('Mixed original/reparsed', source['parser_provenance'])

    def test_unfinished_changed_or_ambiguous_collections_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path, run_path = self.make_collection(folder, standalone=True)
            run = json.loads(run_path.read_text())
            run['status'] = 'running'
            write_json(run_path, run)
            with self.assertRaisesRegex(ValueError, 'not finished'):
                tcbc_sources(folder)
            run['status'] = 'finished'
            write_json(run_path, run)
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'differs'):
                tcbc_sources(folder)
            write_json(folder / 'repair_run.json', run)
            with self.assertRaisesRegex(ValueError, 'Ambiguous'):
                tcbc_sources(folder)


if __name__ == '__main__':
    unittest.main()
