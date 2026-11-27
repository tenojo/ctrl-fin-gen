"""Checked batch boundaries and protocol/failure handling; no NLP models loaded."""

from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from linguistic_eval.parsing_batches import parse_batch
from linguistic_eval.trankit_support import ParserError, TrankitParser
from linguistic_eval.trankit_support import _trankit_worker as worker
from linguistic_eval.trankit_support.batching import BATCHING_POLICY, pack_texts, split_analysis


def fake_analysis(texts):
    packed, spans = pack_texts(texts)
    return {'text': packed, 'lang': 'finnish', 'sentences': [
        {'id': number, 'text': text, 'dspan': list(span), 'tokens': [
            {'id': 1, 'text': text, 'dspan': list(span), 'span': [0, len(text)]}]}
        for number, (text, span) in enumerate(zip(texts, spans), 1)]}


class BoundaryTests(unittest.TestCase):
    def test_duplicate_texts_repairs_and_expanded_words_keep_their_own_spans(self):
        texts = ['Hei.', 'Hei.', 'ettei']
        analysis = fake_analysis(texts)
        token = analysis['sentences'][-1]['tokens'][0]
        token['id'] = [1, 2]
        token['expanded'] = [{'id': 1, 'text': 'että', 'dspan': token['dspan'][:]},
                             {'id': 2, 'text': 'ei'}]
        original = deepcopy(analysis)
        parts, repairs = split_analysis(analysis, texts, [{'sentence_id': 2, 'form': 'x y', 'parts': ['x', 'y']}])
        self.assertEqual(analysis, original)
        self.assertEqual([part['text'] for part in parts], texts)
        self.assertEqual([part['sentences'][0]['id'] for part in parts], [1, 1, 1])
        self.assertEqual(parts[1]['sentences'][0]['tokens'][0]['dspan'], [0, 4])
        self.assertEqual(parts[2]['sentences'][0]['tokens'][0]['expanded'][0]['dspan'], [0, 5])
        self.assertEqual(repairs[1][0]['sentence_id'], 1)

    def test_internal_paragraphs_stay_in_the_original_text(self):
        texts = ['Hei.\n\nMoi.', 'Taas.']
        parts, _ = split_analysis(fake_analysis(['Hei.', 'Moi.', 'Taas.']), texts)
        self.assertEqual([len(part['sentences']) for part in parts], [2, 1])
        self.assertEqual(parts[1]['sentences'][0]['dspan'], [0, 5])

    def test_crossing_missing_reordered_or_incomplete_spans_are_rejected(self):
        texts = ['Hei.', 'Moi.']
        changes = [lambda a: a['sentences'][0]['dspan'].__setitem__(1, 7),
                   lambda a: a['sentences'][1].pop('dspan'),
                   lambda a: a['sentences'].reverse(),
                   lambda a: a['sentences'][0]['tokens'][0].update(dspan=[0, 5]),
                   lambda a: a['sentences'].pop(),
                   lambda a: a['sentences'][0].update(text='Hei', dspan=[0, 3]),
                   lambda a: a.update(text='changed')]
        for change in changes:
            analysis = fake_analysis(texts)
            change(analysis)
            with self.subTest(change=change), self.assertRaises(ValueError):
                split_analysis(analysis, texts)

    def test_invalid_inputs_do_not_launch_a_worker(self):
        with patch('subprocess.Popen') as spawn:
            parser = TrankitParser(device='cpu', threads=1)
            self.assertEqual(parser.parse_many([]), [])
            for texts in ('Hei', [' '], ['Hei', None]):
                with self.subTest(texts=texts), self.assertRaises(ValueError):
                    parser.parse_many(texts)
            spawn.assert_not_called()


class ProtocolTests(unittest.TestCase):
    def test_reuses_one_worker_and_returns_one_outcome_per_input(self):
        response = {'results': [{'result': {'text': 'Hei.'}}, {'error': 'fixture failure'}],
                    'batching': {'policy': BATCHING_POLICY}, 'batch_seconds': 2}
        process = Mock(stdin=io.StringIO(), stdout=io.StringIO(
            '{"ready":{"device":"cpu"}}\n' + json.dumps(response) + '\n' + json.dumps(response) + '\n'))
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'resources.json').write_text('{}')
            with patch('subprocess.Popen', return_value=process) as spawn:
                with TrankitParser(cache_dir=tmp, device='cpu', threads=1) as parser:
                    for _ in range(2):
                        self.assertEqual(len(parser.parse_many(['Hei.', 'Moi.'])), 2)
                    self.assertEqual(parser.last_batch['seconds'], 2)
                    messages = [json.loads(line) for line in process.stdin.getvalue().splitlines()]
                    self.assertEqual(messages, [{'texts': ['Hei.', 'Moi.']}] * 2)
            spawn.assert_called_once()

    def test_wrong_outcome_count_is_reported(self):
        parser = TrankitParser(device='cpu', threads=1)
        parser._process = Mock(stdin=io.StringIO(), stdout=io.StringIO('{"results":[]}\n'))
        with self.assertRaisesRegex(ParserError, 'wrong number'):
            parser.parse_many(['Hei.', 'Moi.'])

    def run_worker(self, *, failure=None, device='cpu'):
        torch = Mock()
        torch.inference_mode.side_effect = nullcontext
        torch.cuda.get_device_name.return_value = 'Fixture GPU'
        torch.cuda.get_device_capability.return_value = (9, 0)
        torch.version.cuda = 'fixture'
        calls = []

        class Pipeline:
            def __init__(self, **kwargs):
                self._config = SimpleNamespace(device=SimpleNamespace(type=device))
                self._config.embedding_name = 'xlm-roberta-large'
                self._config.treebank_name = 'UD_Finnish-TDT'
                self._tokbatchsize, self._tagbatchsize = (6, 24) if device == 'cuda' else (2, 12)
                self.whitespace_repairs = []

            def __call__(self, text):
                calls.append(text)
                if failure and ('\n\n' in text or text == 'bad'):
                    if failure == 'spans' and '\n\n' in text:
                        return {'text': text, 'sentences': []}
                    raise RuntimeError('fixture failure')
                return fake_analysis(text.split('\n\n'))

        trankit = ModuleType('trankit')
        trankit.Pipeline = Pipeline
        trankit.trankit2conllu = lambda a: '\n\n'.join(
            '1\t' + sentence['text'] + '\thei\tINTJ\t_\t_\t0\troot\t_\t_'
            for sentence in a['sentences']) + '\n\n'
        tbinfo = ModuleType('trankit.utils.tbinfo')
        tbinfo.tbname2tokbatchsize, tbinfo.tbname2tagbatchsize = {}, {}
        output = io.StringIO()
        texts = ['Hei.', 'bad', 'Moi.']
        with patch.dict(sys.modules, {'torch': torch, 'numpy': Mock(), 'trankit': trankit,
                                     'trankit.utils.tbinfo': tbinfo}), \
                patch.dict('os.environ', {}, clear=False), \
                patch.object(sys, 'argv', ['worker', '--cache-dir', '/fixture', '--threads', '1', '--device', device]), \
                patch.object(sys, 'stdin', io.StringIO(json.dumps({'texts': texts}) + '\n')), \
                patch('linguistic_eval.trankit_support.trankit_resources.verify_resources', return_value={}), \
                patch('importlib.metadata.version', return_value='fixture'), redirect_stdout(output):
            self.assertEqual(worker.main(), 0)
        return json.loads(output.getvalue().splitlines()[-1]), calls, torch

    def test_worker_splits_one_inference_back_into_original_texts(self):
        response, calls, _ = self.run_worker()
        self.assertEqual(calls, ['Hei.\n\nbad\n\nMoi.'])
        self.assertNotIn('fallback', response['batching'])
        results = [row['result'] for row in response['results']]
        self.assertEqual([row['text'] for row in results], ['Hei.', 'bad', 'Moi.'])
        self.assertEqual([row['analysis']['sentences'][0]['id'] for row in results], [1, 1, 1])
        self.assertEqual(results[1]['analysis']['sentences'][0]['dspan'], [0, 3])
        self.assertEqual(results[0]['parser']['tokenization_policy'], 'split_whitespace_word_forms_v1')

    def test_worker_batch_failure_isolated_per_text_and_cuda_cache_released(self):
        for failure, device in [('inference', 'cpu'), ('spans', 'cpu'), ('inference', 'cuda')]:
            with self.subTest(failure=failure, device=device):
                response, calls, torch = self.run_worker(failure=failure, device=device)
                self.assertEqual(calls, ['Hei.\n\nbad\n\nMoi.', 'Hei.', 'bad', 'Moi.'])
                self.assertEqual([next(iter(row)) for row in response['results']], ['result', 'error', 'result'])
                self.assertIn('fallback', response['batching'])
                self.assertEqual(torch.cuda.empty_cache.call_count, int(device == 'cuda'))


class DispatchTests(unittest.TestCase):
    def test_bad_inputs_and_per_text_errors_do_not_discard_good_results(self):
        parser = Mock()
        parser.parse_many.return_value = [{'result': {'text': 'Hei'}}, {'error': 'fixture failure'}]
        outcomes, _ = parse_batch(parser, ['', 'Hei', None, 'bad'])
        parser.parse_many.assert_called_once_with(['Hei', 'bad'])
        parser.parse.assert_not_called()
        self.assertEqual([next(iter(row)) for row in outcomes], ['error', 'result', 'error', 'error'])

    def test_broken_batch_or_swapped_texts_fall_back_to_the_original_inputs(self):
        for batch in ([], [{'result': {'text': 'Moi'}}, {'result': {'text': 'Hei'}}]):
            parser = Mock()
            parser.parse_many.return_value = batch
            parser.parse.side_effect = lambda text: {'text': text}
            outcomes, info = parse_batch(parser, ['Hei', 'Moi'])
            self.assertIn('fallback', info)
            self.assertEqual([row['result']['text'] for row in outcomes], ['Hei', 'Moi'])
            self.assertEqual([call.args[0] for call in parser.parse.call_args_list], ['Hei', 'Moi'])


if __name__ == '__main__':
    unittest.main()
