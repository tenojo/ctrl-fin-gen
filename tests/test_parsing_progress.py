"""Progress visibility before blocking parses, with synthetic inputs only."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from linguistic_eval._files import write_json, write_text
from linguistic_eval.cli import main
from linguistic_eval.progress import ProgressTracker, stderr_progress


GOOD = '# text = Hei\n1\tHei\thei\tINTJ\t_\t_\t0\troot\t_\t_\n\n'
FUSED = GOOD.replace('Hei', 'Hei nyt').replace('\thei\t', '\thei#nyt\t')


class ProgressTests(unittest.TestCase):
    def test_rate_eta_throttle_and_final_update(self):
        messages = []
        with patch('linguistic_eval.progress.monotonic', return_value=0) as clock:
            tracker = ProgressTracker('Book example.conllu', 10, messages.append, unit='sentences')
            tracker.update(0, 'starting')
            clock.return_value = 1
            tracker.update(1, 'too soon')
            self.assertEqual(len(messages), 1)
            clock.return_value = 10
            tracker.update(2, 'working')
            self.assertIn('2/10 sentences (20.0%)', messages[-1])
            self.assertIn('0.20 sentences/s; ETA 40s', messages[-1])
            clock.return_value = 11
            tracker.update(10, 'saved')
            self.assertIn('10/10 sentences (100.0%)', messages[-1])
            self.assertEqual(len(messages), 3)

    def test_log_lines_are_flushed(self):
        with patch('linguistic_eval.progress.sys.stderr') as stream:
            stderr_progress('current book')
        stream.flush.assert_called_once()

    def test_generation_progress_precedes_parse_and_json_stdout_stays_clean(self):
        output, errors = io.StringIO(), io.StringIO()
        calls = []

        def parse(text):
            self.assertIn('processing generation/', errors.getvalue())
            self.assertIn('device=cuda', errors.getvalue())
            calls.append(text)
            if text == 'error':
                raise RuntimeError('fixture failure')
            return {'text': text, 'conllu': GOOD, 'parser': {'device': 'cuda'}}

        backend = Mock(device='cuda', threads=32)
        backend.__enter__ = Mock(return_value=backend)
        backend.__exit__ = Mock(return_value=False)
        backend.parse.side_effect = parse
        with tempfile.TemporaryDirectory() as tmp:
            experiment = Path(tmp, 'experiments/example')
            generation = experiment / 'generations/generation'
            write_json(experiment / 'template/template.json', {})
            write_json(generation / 'manifest.json', {})
            write_text(generation / 'requests.jsonl', ''.join(json.dumps({
                'request_id': f'r{i}', 'conditions': {'constraints': {}}}) + '\n' for i in range(2)))
            write_text(generation / 'results.jsonl', ''.join(json.dumps({
                'request_id': f'r{i}', 'attempt_id': str(i), 'status': 'completed', 'text': text}) + '\n'
                for i, text in enumerate(('Hei', 'error'))))
            argv = ['parse', '--input-folder', str(experiment), '--device', 'cuda']
            with patch('linguistic_eval.trankit_support.TrankitParser', return_value=backend), \
                    redirect_stdout(output), redirect_stderr(errors):
                self.assertEqual(main(argv), 1)
                self.assertEqual(main(argv + ['--only-new']), 1)
        # Each invocation emits one complete JSON document, with logs on stderr.
        decoder = json.JSONDecoder()
        first, offset = decoder.raw_decode(output.getvalue())
        second = json.loads(output.getvalue()[offset:].strip())
        self.assertEqual((first[0]['parsed'], first[0]['errors']), (1, 1))
        self.assertEqual((second[0]['reused'], second[0]['errors']), (1, 1))
        self.assertEqual(calls, ['Hei', 'error', 'error'])
        self.assertIn('Generation 1/1: generation', errors.getvalue())
        self.assertIn('CPU threads=32', errors.getvalue())
        self.assertIn('2/2 texts (100.0%)', errors.getvalue())
        self.assertIn('reused generation/', errors.getvalue())



if __name__ == '__main__':
    unittest.main()
