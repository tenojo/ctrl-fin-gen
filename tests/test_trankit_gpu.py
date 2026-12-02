"""GPU routing/provisioning checks; no downloads, real CUDA, or corpus access."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from linguistic_eval.trankit_support import ParserError, TrankitParser
from linguistic_eval.trankit_support import _trankit_worker as worker


ROOT = Path(__file__).resolve().parents[1]


class DeviceTests(unittest.TestCase):
    def test_threads_follow_slurm_allocation_unless_explicitly_overridden(self):
        with patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': '32'}):
            self.assertEqual(TrankitParser().threads, 32)
            self.assertEqual(TrankitParser(threads=4).threads, 4)
            self.assertEqual(TrankitParser(threads=1).threads, 1)
        with patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': ''}):
            self.assertEqual(TrankitParser().threads, 1)
        with patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': 'invalid'}):
            with self.assertRaisesRegex(ValueError, 'SLURM_CPUS_PER_TASK'):
                TrankitParser()
            self.assertEqual(TrankitParser(threads=4).threads, 4)

    def test_device_default_environment_override_and_validation(self):
        with patch.dict(os.environ, {'CTRL_FIN_GEN_TRANKIT_DEVICE': 'cuda',
                                     'CTRL_FIN_GEN_TRANKIT_PYTHON': ''}):
            self.assertEqual(TrankitParser().device, 'cuda')
            self.assertIn('.venv-trankit-cuda', TrankitParser().python)
            self.assertEqual(TrankitParser(device='cpu').device, 'cpu')
        with patch.dict(os.environ, {'CTRL_FIN_GEN_TRANKIT_DEVICE': ''}):
            self.assertEqual(TrankitParser().device, 'cpu')
        with self.assertRaisesRegex(ValueError, 'device'):
            TrankitParser(device='auto')

    def test_cuda_subprocess_receives_device_threads_and_batch_sizes(self):
        ready = {'device': 'cuda', 'internal_batch_sizes': {'tokenizer': 12, 'tagger': 32}}
        process = Mock(stdout=io.StringIO(json.dumps({'ready': ready}) + '\n'), stdin=io.StringIO())
        errors = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'resources.json').write_text('{}')
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'allocated-gpu', 'SLURM_CPUS_PER_TASK': '32'}), \
                    patch('subprocess.Popen', return_value=process) as spawn, redirect_stderr(errors):
                with TrankitParser(cache_dir=tmp, device='cuda', tokenizer_batch_size=12,
                                   tagger_batch_size=32) as parser:
                    parser.start()
                    self.assertEqual(parser.metadata, ready)
                argv = spawn.call_args.args[0]
                expected_flags = {'--device': 'cuda', '--threads': '32',
                                  '--tokenizer-batch-size': '12', '--tagger-batch-size': '32'}
                for flag, value in expected_flags.items():
                    self.assertEqual(argv[argv.index(flag) + 1], value)
                env = spawn.call_args.kwargs['env']
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'allocated-gpu')
                self.assertEqual(env['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
                self.assertEqual(env['OMP_NUM_THREADS'], '32')
                self.assertEqual(env['MKL_NUM_THREADS'], '32')
        self.assertIn('tokenizer=12 windows; tagger=32 sentences', errors.getvalue())

    def test_gpu_startup_failure_is_reported_instead_of_cpu_fallback(self):
        process = Mock(stdout=io.StringIO('{"error":"CUDA was requested but is unavailable"}\n'),
                       stdin=io.StringIO())
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'resources.json').write_text('{}')
            with patch('subprocess.Popen', return_value=process):
                with self.assertRaisesRegex(ParserError, 'CUDA'):
                    TrankitParser(cache_dir=tmp, device='cuda').start()
        self.assertTrue(process.stdin.closed)


class WorkerTests(unittest.TestCase):
    def run_worker(self, *, available=True, actual_device='cuda', batch_options=()):
        torch = Mock()
        torch.cuda.is_available.return_value = available
        torch.cuda.get_device_name.return_value = 'Fixture GH200'
        torch.cuda.get_device_capability.return_value = (9, 0)
        torch.version.cuda = '13.0'
        torch.inference_mode.side_effect = nullcontext
        calls = []

        class Pipeline:
            def __init__(self, **kwargs):
                calls.append(kwargs)
                self._config = SimpleNamespace(device=SimpleNamespace(type=actual_device))
                self._config.embedding_name = 'xlm-roberta-large'
                self._config.treebank_name = 'UD_Finnish-TDT'
                self._tokbatchsize, self._tagbatchsize = 6, 24
                self.whitespace_repairs = []

            def __call__(self, text):
                return {'text': text, 'sentences': []}

        trankit = ModuleType('trankit')
        trankit.Pipeline = Pipeline
        trankit.trankit2conllu = lambda a: '1\t' + a['text'] + '\thei\tINTJ\t_\t_\t0\troot\t_\t_\n\n'
        tbinfo = ModuleType('trankit.utils.tbinfo')
        tbinfo.tbname2tokbatchsize, tbinfo.tbname2tagbatchsize = {}, {}
        output = io.StringIO()
        with patch.dict(sys.modules, {'torch': torch, 'numpy': Mock(), 'trankit': trankit,
                                     'trankit.utils.tbinfo': tbinfo}), \
                patch.dict(os.environ, {}, clear=False), \
                patch.object(sys, 'argv', ['worker', '--cache-dir', '/fixture', '--threads', '2', '--device', 'cuda', *batch_options]), \
                patch.object(sys, 'stdin', io.StringIO('{"text":"Hei."}\n')), \
                patch('linguistic_eval.trankit_support.trankit_resources.verify_resources', return_value={'verified': True}), \
                patch('importlib.metadata.version', return_value='fixture'), redirect_stdout(output):
            status = worker.main()
            legacy_loading = os.environ.get('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD')
        return status, [json.loads(line) for line in output.getvalue().splitlines()], calls, legacy_loading

    def test_gpu_worker_records_device_and_effective_batch_provenance(self):
        defaults = {'tokenizer': 3, 'tagger': 8}
        overrides = {'tokenizer': 12, 'tagger': 32}
        for flags, batch_sizes in (([], defaults),
                                   (['--tokenizer-batch-size', '12', '--tagger-batch-size', '32'], overrides)):
            with self.subTest(batch_sizes=batch_sizes):
                status, messages, calls, legacy_loading = self.run_worker(batch_options=flags)
                self.assertEqual(status, 0)
                self.assertTrue(calls[0]['gpu'])
                ready = messages[0]['ready']
                parser = messages[1]['result']['parser']
                self.assertEqual(ready['device'], 'cuda')
                self.assertEqual(ready['cuda']['device_name'], 'Fixture GH200')
                self.assertEqual(parser['cuda']['runtime'], '13.0')
                self.assertEqual(legacy_loading, '1')
                self.assertEqual(ready['internal_batch_sizes'], batch_sizes)
                if flags:
                    self.assertEqual(parser['internal_batch_size_overrides'], batch_sizes)

    def test_unavailable_cuda_does_not_construct_pipeline(self):
        status, messages, calls, _ = self.run_worker(available=False)
        self.assertEqual(status, 1)
        self.assertIn('CUDA was requested but is unavailable', messages[0]['error'])
        self.assertEqual(calls, [])

    def test_unexpected_cpu_selection_fails_before_ready(self):
        status, messages, _, _ = self.run_worker(actual_device='cpu')
        self.assertEqual(status, 1)
        self.assertIn('requested device', messages[0]['error'])
        self.assertNotIn('ready', messages[0])


class SetupTests(unittest.TestCase):
    def test_cuda_setup_keeps_module_torch_and_can_defer_gpu_test(self):
        spec = importlib.util.spec_from_file_location('setup_trankit_test', ROOT / 'scripts/setup_trankit.py')
        setup = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(setup)
        commands, dependencies, constraints = [], [], []

        def run(argv, **kwargs):
            commands.append(argv)
            if '-c' in argv and '-r' in argv:
                dependencies.append(Path(argv[argv.index('-r') + 1]).read_text())
                constraints.append(Path(argv[argv.index('-c') + 1]).read_text())

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(setup.sys, 'version_info', (3, 12)), \
                patch.object(setup.subprocess, 'check_output', return_value='2.10.0+fixture\n'), \
                patch.object(setup.subprocess, 'run', side_effect=run), redirect_stdout(io.StringIO()):
            env_dir = str(Path(tmp, 'venv'))
            setup.main(['--device', 'cuda', '--env-dir', env_dir,
                        '--cache-dir', str(Path(tmp, 'cache')), '--skip-smoke-test'])
        self.assertEqual(commands[0], [sys.executable, '-m', 'venv', '--system-site-packages', env_dir])
        self.assertNotIn('torch==', dependencies[0])
        self.assertIn('adapters==0.1.1', dependencies[0])
        self.assertEqual(constraints, ['torch==2.10.0+fixture\n'])
        source_install = next(cmd for cmd in commands if '--no-deps' in cmd)
        self.assertIn('54e863327391262cf72f6adc1b0ff104e972a1dc', source_install[-1])
        self.assertFalse(any('parse-text' in cmd for cmd in commands))
        self.assertFalse(any('torch==2.0.1+cpu' in cmd for cmd in commands))
        self.assertTrue(any('linguistic_eval.trankit_support.trankit_resources' in cmd for cmd in commands))


if __name__ == '__main__':
    unittest.main()
