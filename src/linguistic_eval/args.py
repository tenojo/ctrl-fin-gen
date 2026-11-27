"""Arguments for the independent three-stage linguistic evaluator."""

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
    saved.add_argument('--output-folder', type=Path, help='Output root for the selected experiment or generation.')
    _parser_options(saved)
    saved.add_argument('--workers', type=int, default=1,
                       help='Independent persistent CPU parser processes (default 1). Each loads a model.')
    saved.add_argument('--batch-size', type=int, default=1,
                       help='Texts per model call per worker (default 1); useful for CUDA throughput.')

    benchmark = commands.add_parser('benchmark', help='Measure parsing throughput and annotation differences without writing evaluations.')
    benchmark.add_argument('--input-folder', type=Path, required=True)
    benchmark.add_argument('--limit', type=int, default=32, help='Number of completed texts to benchmark (default 32).')
    benchmark.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 4, 8])
    benchmark.add_argument('--workers', type=int, default=1)
    benchmark.add_argument('--output', type=Path, help='Optional new benchmark JSON file; never overwrites.')
    _parser_options(benchmark)

    metadata = commands.add_parser('annotate-conllu', help='Add sentence metadata to copies of saved parses; no inference.')
    metadata.add_argument('--input', type=Path, required=True, help='Saved generation evaluation or evaluation root.')
    metadata.add_argument('--output-folder', type=Path, required=True, help='New output folder outside the source evaluations.')

    extract = commands.add_parser('extract', help='Extract features from every CoNLL-U in a folder.')
    extract.add_argument('--input', type=Path, required=True, help='A conllus folder, generation evaluation, or experiment evaluation root.')
    extract.add_argument('--output-folder', type=Path, help='Defaults to sibling feature_analysis/.')

    check = commands.add_parser('check', help='Check a logical generation or an experiment evaluation root.')
    check.add_argument('--input', type=Path, required=True, help='Generation evaluation folder or experiment evaluation root.')
    check.add_argument('--constraints', type=Path, help='Defaults to Y/constraints.json.')
    check.add_argument('--feature-analysis', type=Path, help='Defaults to Y/feature_analysis/.')
    check.add_argument('--output', type=Path, help='Defaults to Y/constraint_satisfaction.jsonl.')
    for command in (saved, extract, check):
        command.add_argument('--only-new', action='store_true', help='Reuse unchanged existing entries; process new/changed inputs.')
        command.add_argument('--allow-incomplete', action='store_true',
                             help='Explicitly process partial generation sets; default requires all original requests completed.')
    return parser


def parse_args(argv=None):
    parser = gen_parser()
    args = parser.parse_args(argv)
    if args.command in ('parse-text', 'parse', 'benchmark') and args.threads is not None and args.threads < 1:
        parser.error('--threads must be a positive integer.')
    if args.command in ('parse-text', 'parse', 'benchmark'):
        for flag in ('tokenizer_batch_size', 'tagger_batch_size'):
            value = getattr(args, flag)
            if value is not None and value < 1:
                parser.error(f'--{flag.replace("_", "-")} must be a positive integer.')
    if args.command in ('parse', 'benchmark'):
        if args.workers < 1:
            parser.error('--workers must be a positive integer.')
        if args.threads is not None and args.threads < args.workers:
            parser.error('--threads must be at least --workers; the budget is divided across processes.')
        if args.command == 'parse' and args.batch_size < 1:
            parser.error('--batch-size must be a positive integer.')
        if args.command == 'benchmark' and (args.limit < 1 or any(size < 1 for size in args.batch_sizes)):
            parser.error('--limit and --batch-sizes must be positive integers.')
    return args
