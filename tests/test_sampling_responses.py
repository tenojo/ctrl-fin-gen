"""Exercise actual Responses SDK serialization over in-memory HTTP only."""

import json
import tempfile
import unittest
from pathlib import Path

import httpx2
from openai import DefaultHttpxClient, OpenAI

from ctrl_fin_gen.models import GenerationAttempt, GenerationRequest, GenerationSettings
from ctrl_fin_gen.sampling_responses import create_sampling_provider
from ctrl_fin_gen.storage import read_json, write_json
from support import response


class SamplingResponsesTests(unittest.TestCase):
    def test_both_backends_send_structured_responses_and_preserve_native_evidence(self):
        for backend, options in [('openai', {'reasoning_effort': 'none'}),
                                 ('vllm_server', {'vllm_base_url': 'http://unit.test/v1'})]:
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temporary:
                sent = []

                def handler(request):
                    self.assertEqual(request.url.path, '/v1/responses')
                    sent.append(json.loads(request.content))
                    return httpx2.Response(200, json=response(text='{"items":["koulu"],"theme":"Välitunti"}'))

                client = OpenAI(api_key='test-only', base_url='http://unit.test/v1', max_retries=0,
                                http_client=DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
                self.addCleanup(client.close)
                settings = GenerationSettings(backend, 'test-model', 500, provider_options=options)
                provider = create_sampling_provider(settings, Path(temporary), client)
                request = GenerationRequest('r1', 'c1', 1, 'Valitse.', 'JSON', {'sampling': {
                    'items': ['koulu', 'kirja'], 'number_of_features': 1, 'kind': 'lemmas',
                }})
                result = provider.generate(GenerationAttempt(request, 'run1', 'attempt1'), lambda event: None)
                self.assertEqual(result.status, 'completed')
                schema = sent[0]['text']['format']['schema']
                self.assertEqual(schema['properties']['items']['items']['enum'], ['koulu', 'kirja'])
                self.assertEqual(schema['properties']['items']['minItems'], 1)
                self.assertEqual(schema['required'], ['items', 'theme'])
                if backend == 'openai':
                    self.assertEqual(sent[0]['reasoning'], {'effort': 'none'})
                else:
                    self.assertNotIn('store', sent[0])
                self.assertEqual(read_json(Path(temporary) / 'results/attempt1.json')['id'], 'resp_1')
                self.assertTrue((Path(temporary) / 'requests/attempt1.json').is_file())
                self.assertFalse((Path(temporary) / 'attempt1-request.json').exists())
                self.assertEqual(result.native_artifacts, ['provider/results/attempt1.json'])

    def test_legacy_flat_response_can_be_recovered_without_a_remote_call(self):
        for backend, options in [('openai', {}), ('vllm_server', {'vllm_base_url': 'http://unit.test/v1'})]:
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temporary:
                def forbidden(request):
                    self.fail('Local legacy recovery must not contact a service')

                client = OpenAI(api_key='test-only', base_url='http://unit.test/v1', max_retries=0,
                                http_client=DefaultHttpxClient(transport=httpx2.MockTransport(forbidden)))
                self.addCleanup(client.close)
                settings = GenerationSettings(backend, 'test-model', 500, provider_options=options)
                provider = create_sampling_provider(settings, Path(temporary), client)
                request = GenerationRequest('r1', 'c1', 1, '', '', {})
                attempt = GenerationAttempt(request, 'run1', 'old-attempt')
                original = Path(temporary) / 'old-attempt.json'
                write_json(original, response())
                evidence = original.read_bytes()
                recovered = provider.recover_request(attempt, {})
                self.assertEqual(recovered.outcome, 'finished')
                self.assertEqual(recovered.result.native_artifacts, ['provider/results/old-attempt.json'])
                self.assertEqual(read_json(Path(temporary) / 'results/old-attempt.json')['id'], 'resp_1')
                self.assertEqual(original.read_bytes(), evidence)

    def test_unsupported_backend_mode_and_missing_vllm_host_fail_locally(self):
        cases = [GenerationSettings('gemini', 'test-model', 500),
                 GenerationSettings('openai', 'test-model', 500, mode='batch'),
                 GenerationSettings('vllm_server', 'test-model', 500),
                 GenerationSettings('openai', '', 500),
                 GenerationSettings('openai', 'test-model', 0)]
        for settings in cases:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                create_sampling_provider(settings, '.')
