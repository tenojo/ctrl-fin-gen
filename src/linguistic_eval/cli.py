"""Thin CLI dispatch; generation never calls or imports this module."""

import json
import sys
from time import monotonic

from .args import parse_args
from .progress import stderr_progress


def run_command(args):
    if args.command == 'annotate-conllu':
        from .conllu_export import export_conllu_metadata
        return export_conllu_metadata(args.input, args.output_folder, progress=stderr_progress)
    if args.command == 'extract':
        from .feature_extractor import extract_folder
        return extract_folder(args.input, args.output_folder, only_new=args.only_new,
                              allow_incomplete=args.allow_incomplete)
    if args.command == 'check':
        from .parser_checks import check_folder
        return check_folder(args.input, constraints_path=args.constraints,
                            features_folder=args.feature_analysis, output_file=args.output, only_new=args.only_new,
                            allow_incomplete=args.allow_incomplete)
    from .trankit_support import TrankitParser
    backend = TrankitParser
    options = {}
    for key in ('tokenizer_batch_size', 'tagger_batch_size'):
        value = getattr(args, key)
        if value is not None:
            options[key] = value
    if getattr(args, 'workers', 1) > 1:
        from .trankit_support.parallel import TrankitParserPool
        backend = TrankitParserPool
        options['workers'] = args.workers
    if args.command == 'benchmark' and args.output is not None and args.output.exists():
        raise ValueError('Choose a new benchmark output path; existing reports are not overwritten.')
    # Construction is lazy: --only-new does not load a model when every parse exists.
    with backend(python=args.python, cache_dir=args.cache_dir, threads=args.threads,
                 device=args.device, **options) as parser:
        if args.command == 'parse':
            from .parser_process import parse_folder
            return parse_folder(args.input_folder, args.output_folder, parser=parser,
                                only_new=args.only_new, progress=stderr_progress,
                                allow_incomplete=args.allow_incomplete, batch_size=args.batch_size)
        if args.command == 'benchmark':
            from .parsing_benchmark import benchmark_parsing
            result = benchmark_parsing(args.input_folder, parser=parser, batch_sizes=args.batch_sizes,
                                       limit=args.limit, progress=stderr_progress)
            if args.output is not None:
                from ._files import write_json
                write_json(args.output, result)
            return result
        text = args.text if args.text is not None else (
            args.input.read_text(encoding='utf-8') if args.input else sys.stdin.read())
        document = str(args.input) if args.input else ('inline text' if args.text is not None else 'stdin')
        stderr_progress(f'Document {document}: parsing {len(text)} characters; '
                        f'device={parser.device}; CPU threads={parser.threads}')
        started = monotonic()
        result = parser.parse(text)
        elapsed = monotonic() - started
        detail = f'Document {document}: parsed in {elapsed:.1f}s'
        sentences = result.get('analysis', {}).get('sentences')
        if sentences is not None:
            detail += f'; {len(sentences)} sentences'
            if elapsed > 0:
                detail += f'; {len(sentences) / elapsed:.2f} sentences/s'
        stderr_progress(detail)
        return result


def main(argv=None):
    args = parse_args(argv)
    try:
        result = run_command(args)
        if args.command == 'parse-text' and args.format == 'conllu':
            print(result['conllu'], end='')
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        summaries = result if isinstance(result, list) else [result]
        if args.command == 'benchmark':
            return int(any(row['failed_inputs'] for row in result['measurements']))
        return int(any(row.get('errors', 0) for row in summaries))
    except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
        print(f'Evaluation failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
