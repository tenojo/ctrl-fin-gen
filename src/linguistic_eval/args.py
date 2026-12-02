"""Arguments for the independent linguistic evaluator."""

import argparse
from pathlib import Path


def _parser_options(command):
    command.add_argument('--python', help='Python executable for the isolated Trankit worker.')
    command.add_argument('--cache-dir', type=Path)
    command.add_argument('--threads', type=int,
                         help='CPU thread budget; split between --workers when parallel. '
                              'Default: SLURM_CPUS_PER_TASK, otherwise one thread per worker.')
    command.add_argument('--device', choices=('cpu', 'cuda'),
                         help='Parser device; defaults to CTRL_FIN_GEN_TRANKIT_DEVICE or cpu.')
    command.add_argument('--tokenizer-batch-size', type=int,
                         help='Actual tokenizer windows per neural minibatch; omitted keeps Trankit defaults.')
    command.add_argument('--tagger-batch-size', type=int,
                         help='Actual sentences per tagging/dependency neural minibatch; omitted keeps Trankit defaults.')


def gen_parser():
    parser = argparse.ArgumentParser(prog='linguistic-eval', description='Parse, extract, and check Finnish generation outputs.')
    commands = parser.add_subparsers(dest='command', required=True)
    text = commands.add_parser('parse-text', help='Parse a single text for inspection.')
    source = text.add_mutually_exclusive_group()
    source.add_argument('--text')
    source.add_argument('--input', type=Path, help='UTF-8 file; defaults to stdin.')
    text.add_argument('--format', choices=('json', 'conllu'), default='json')
    _parser_options(text)

    saved = commands.add_parser('parse', help='Parse complete logical generations, including their retries.')
    saved.add_argument('--input-folder', type=Path, required=True)
    saved.add_argument('--output-folder', type=Path,
                       help='Output root for the selected scope. New evaluations default to the experiment’s evaluations/ directory.')
    _parser_options(saved)
    saved.add_argument('--workers', type=int, default=1,
                       help='Independent persistent CPU parser processes (default 1). Each loads a model.')
    saved.add_argument('--batch-size', type=int, default=1,
                       help='Texts per model call per worker (default 1); useful for CUDA throughput.')

    metadata = commands.add_parser('annotate-conllu', help='Add sentence metadata to copies of saved parses; no inference.')
    metadata.add_argument('--input', type=Path, required=True, help='Saved generation evaluation or evaluation root.')
    metadata.add_argument('--output-folder', type=Path, required=True, help='New output folder outside the source evaluations.')

    extract = commands.add_parser('extract', help='Precompute deterministic measurements from CoNLL-U.')
    extract.add_argument('--input', type=Path, required=True,
                         help='An experiment, saved generation, evaluation folder, or conllus folder.')
    extract.add_argument('--output-folder', type=Path, help='Directory for measurements.jsonl or standalone CoNLL-U results.')

    check = commands.add_parser('check', help='Check a logical generation or an experiment evaluation root.')
    check.add_argument('--input', type=Path, required=True, help='An experiment, saved generation, or evaluation folder.')
    check.add_argument('--constraints', type=Path, help='Defaults to Y/constraints.json.')
    check.add_argument('--feature-analysis', type=Path, help='Optional measurements table or legacy feature_analysis folder.')
    check.add_argument('--output', type=Path, help='Write only the report to this path. Default: constraint_satisfaction.jsonl.')
    for command in (saved, extract, check):
        command.add_argument('--only-new', action='store_true', help='Reuse unchanged existing entries; process new/changed inputs.')
        command.add_argument('--allow-incomplete', action='store_true',
                             help='Explicitly process partial generation sets; default requires all original requests completed.')
    return parser


def parse_args(argv=None):
    parser = gen_parser()
    args = parser.parse_args(argv)
    if args.command in ('parse-text', 'parse'):
        if args.threads is not None and args.threads < 1:
            parser.error('--threads must be a positive integer.')
        for flag in ('tokenizer_batch_size', 'tagger_batch_size'):
            value = getattr(args, flag)
            if value is not None and value < 1:
                parser.error(f'--{flag.replace("_", "-")} must be a positive integer.')
    if args.command == 'parse':
        if args.workers < 1:
            parser.error('--workers must be a positive integer.')
        if args.threads is not None and args.threads < args.workers:
            parser.error('--threads must be at least --workers; the budget is divided across processes.')
        if args.batch_size < 1:
            parser.error('--batch-size must be a positive integer.')
    return args
