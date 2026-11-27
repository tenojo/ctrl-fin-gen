"""Create a CPU parser, or extend a CUDA PyTorch module (e.g. CSC Roihu)."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu',
                        help='cuda: inherit an already installed CUDA PyTorch; never install CPU PyTorch.')
    parser.add_argument('--env-dir', type=Path,
                        help='Default: .venv-trankit (cpu), .venv-trankit-cuda (cuda).')
    parser.add_argument('--cache-dir', type=Path, default=Path('.cache/trankit-large-tdt'))
    parser.add_argument('--skip-smoke-test', action='store_true',
                        help='Provision only; run a GPU parse-text test later inside an allocation.')
    args = parser.parse_args(argv)
    if args.device == 'cpu' and sys.version_info[:2] != (3, 11):
        parser.error('Run this setup with Python 3.11; the main project can use a newer Python.')
    if args.device == 'cuda' and sys.version_info[:2] not in ((3, 11), (3, 12)):
        parser.error('The CUDA dependency profile supports Python 3.11/3.12; '
                     'load a compatible CUDA PyTorch module first.')
    root = Path(__file__).resolve().parents[1]
    env_dir = (args.env_dir or Path('.venv-trankit-cuda' if args.device == 'cuda' else '.venv-trankit')).resolve()
    cache_dir = args.cache_dir.resolve()
    python = env_dir / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.exists():
        if args.device == 'cuda':
            subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(env_dir)],
                           check=True)
        else:
            venv.EnvBuilder(with_pip=True).create(env_dir)
    worker_env = os.environ.copy()
    worker_env['PYTHONPATH'] = str(root / 'src')
    install_env = os.environ.copy()
    install_env.pop('PYTHONPATH', None)

    def run(*cmd):
        # Source-tree egg-info on PYTHONPATH would make pip check incorrectly
        # inspect the main project's provider requirements inside the worker.
        env = worker_env if cmd[1].startswith('linguistic_eval') else install_env
        subprocess.run([str(python), *cmd], check=True, cwd=root, env=env)
    if args.device == 'cuda':
        # Roihu GPU nodes are ARM. Keep CSC's working CUDA PyTorch rather than
        # trying to install the old x86 CPU wheel or downgrade the module's torch.
        probe = ('import importlib.metadata as m; import torch; '
                 'assert torch.version.cuda, "Load a CUDA PyTorch module and use a new CUDA env-dir."; '
                 'print(m.version("torch"))')
        try:
            torch_version = subprocess.check_output(
                [str(python), '-c', probe], cwd=root, env=install_env, text=True).strip()
        except subprocess.CalledProcessError:
            parser.error('CUDA PyTorch is missing; load the GPU module before setup and choose a new env-dir.')
        lines = (root / 'requirements/trankit.txt').read_text().splitlines()
        trankit = next(line for line in lines if line.startswith('trankit @'))
        dependencies = '\n'.join(line for line in lines
                                 if not line.startswith(('trankit @', 'torch==')))
        with tempfile.TemporaryDirectory() as tmp:
            requirements = Path(tmp, 'dependencies.txt')
            requirements.write_text(dependencies + '\n')
            constraint = Path(tmp, 'torch.txt')
            constraint.write_text(f'torch=={torch_version}\n')
            run('-m', 'pip', 'install', '-r', str(requirements), '-c', str(constraint))
        # Upstream declares torch<=2.0.1, unavailable for Roihu's CUDA/ARM stack.
        # Override that metadata bound explicitly, retaining the pinned source.
        run('-m', 'pip', 'install', '--no-deps', trankit)
        run('-c', 'import importlib.metadata as m; import trankit; '
            f'assert m.version("torch") == {torch_version!r}, "PyTorch changed during setup."')
        print(f'Kept CUDA PyTorch {torch_version}. Upstream Trankit torch<=2.0.1 bound is overridden; '
              'GPU compatibility must be checked with parse-text on the target node. '
              'Global pip check is not used for this module overlay.')
    elif sys.platform == 'darwin':
        run('-m', 'pip', 'install', 'torch==2.0.1')
    else:
        run('-m', 'pip', 'install', 'torch==2.0.1+cpu',
            '--index-url', 'https://download.pytorch.org/whl/cpu')
    if args.device == 'cpu':
        run('-m', 'pip', 'install', '-r', str(root / 'requirements/trankit.txt'))
        run('-m', 'pip', 'check')
    # Run the project's worker from source, without installing provider SDKs here.
    run('-m', 'linguistic_eval.trankit_support.trankit_resources', '--cache-dir', str(cache_dir))
    if not args.skip_smoke_test:
        run('-m', 'linguistic_eval', 'parse-text', '--python', str(python), '--cache-dir', str(cache_dir),
            '--device', args.device, '--text', 'Koulussa lapset lukevat kirjoja. Opettaja auttaa heitä.')


if __name__ == '__main__':
    main()
