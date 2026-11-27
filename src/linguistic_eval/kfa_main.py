"""Standalone KFA commands. Run: python -m linguistic_eval.kfa_main --help.

All implementation lives here and in kfa_support; existing evaluation scripts
remain independent. See kfa_support/README.md and FEATURE_GUIDE.md first.
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sqlite3
import sys

from ._files import write_json
from .kfa_support.corpus import extract_corpus, generated_sources, tcbc_sources
from .kfa_support.inventory import feature_catalog
from .kfa_support.parsebank import ZipfIndex, build_index


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    index = commands.add_parser('index-parsebank', help='Build/reuse the exact-wordform Zipf index once.')
    index.add_argument('--source', type=Path, default=Path('data/parsebank_frequencies/parsebank_zipfs.txt'))
    index.add_argument('--output', type=Path, default=Path('analysis/KFA/resources/parsebank.sqlite'))
    index.add_argument('--overwrite', action='store_true')
    catalog = commands.add_parser('catalog', help='List every feature, origin, definition and review flag.')
    catalog.add_argument('--output', type=Path)
    catalog.add_argument('--syllable-engine', choices=('legacy', 'finnsyll'), default='legacy')
    for kind in ('tcbc', 'generations'):
        command = commands.add_parser('extract-' + kind, help='Select saved CoNLL-U and cache KFA features.')
        command.add_argument('--input', type=Path, required=kind == 'generations',
                             default=Path('data/TCBC') if kind == 'tcbc' else None)
        command.add_argument('--output', type=Path, required=True, help='Output corpus manifest JSON.')
        command.add_argument('--cache-root', type=Path, default=Path('analysis/KFA/feature_cache'))
        command.add_argument('--snippet-sentences', type=int, choices=(10, 20), default=10 if kind == 'tcbc' else None,
                             help='TCBC default: 10; generations default: whole texts. Short tails are retained.')
        resource = command.add_mutually_exclusive_group(required=True)
        resource.add_argument('--parsebank-index', type=Path, help='Existing index from index-parsebank.')
        resource.add_argument('--without-parsebank', action='store_true', help='Explicitly leave Parsebank features missing.')
        command.add_argument('--overwrite', action='store_true', help='Recompute selected document feature caches.')
        command.add_argument('--syllable-engine', choices=('legacy', 'finnsyll'), default='legacy',
                             help='legacy: reproduce old counter; finnsyll: explicit compound-aware backend, optional dependency.')
        command.add_argument('--fused-forms', choices=('error', 'keep'), default='keep',
                             help='Default keep: preserve/audit parser rows with spaces; error: require repaired parses.')
        if kind == 'tcbc':
            command.add_argument('--genre', type=str.lower, choices=('whole', 'fiction', 'non-fiction', 'textbooks'), default='whole')
            command.add_argument('--age-min', type=int)
            command.add_argument('--age-max', type=int)
        else:
            command.add_argument('--parse-root', type=Path, help='Experiment-level saved evaluation folder, even for one generation.')
            command.add_argument('--allow-incomplete', action='store_true',
                                 help='Explicitly extract partial logical generations; default requires completion.')
            command.add_argument('--model', help='Exact saved settings.model filter.')
            command.add_argument('--where', action='append', default=[], metavar='PATH=JSON',
                                 help='Exact requested-condition filter, e.g. conditions.constraints.length_constraints.number_of_sentences.max=10')
    compare = commands.add_parser('compare', help='KFA; optional book influence and book bootstrap.')
    compare.add_argument('--generated', type=Path, required=True, help='Generated corpus manifest.')
    compare.add_argument('--reference', type=Path, required=True, help='TCBC (or other corpus) manifest.')
    compare.add_argument('--output-root', type=Path, default=Path('analysis/KFA'))
    compare.add_argument('--experiment', help='Output experiment folder; normally inferred from generations.')
    compare.add_argument('--bootstrap', type=int, default=0, help='Number of book-cluster replicates; default off.')
    compare.add_argument('--seed', type=int, default=40)
    compare.add_argument('--checkpoint-every', type=int, default=500)
    compare.add_argument('--no-influence', action='store_true', help='Skip leave-one-book-out influence.')
    compare.add_argument('--min-nonzero-fraction', type=float, default=0,
                         help='Optional pooled valid-unit nonzero prevalence filter; default includes all estimable features.')
    return parser


def parse_filters(items, model=None):
    filters = {} if model is None else {'settings.model': model}
    for item in items:
        key, separator, value = item.partition('=')
        if not separator or not key or key in filters:
            raise ValueError('Each --where needs a unique PATH=JSON value.')
        filters[key] = json.loads(value)
    return filters


def main(argv=None):
    args = build_parser().parse_args(argv)
    progress = lambda message: print(message, file=sys.stderr, flush=True)
    try:
        if args.command == 'catalog':
            result = feature_catalog(args.syllable_engine)
            if args.output:
                write_json(args.output, result)
                result = {'catalog': str(args.output.resolve()), 'features': len(result)}
        elif args.command == 'index-parsebank':
            result = build_index(args.source, args.output, overwrite=args.overwrite)
        elif args.command.startswith('extract-'):
            if args.command == 'extract-tcbc':
                selection = {'genre': args.genre, 'age_min': args.age_min, 'age_max': args.age_max}
                sources = tcbc_sources(args.input, **selection)
            else:
                sources, selection = generated_sources(args.input, parse_root=args.parse_root,
                                                       where=parse_filters(args.where, args.model),
                                                       allow_incomplete=args.allow_incomplete)
            resource = ZipfIndex(args.parsebank_index) if args.parsebank_index else nullcontext(None)
            counter = None
            if args.syllable_engine == 'finnsyll':
                from .kfa_support.syllables import FinnSyllCounter
                counter = FinnSyllCounter()
            with resource as index:
                result = extract_corpus(sources, args.output, cache_root=args.cache_root,
                                        snippet_sentences=args.snippet_sentences, zipf_index=index,
                                        selection=selection, overwrite=args.overwrite,
                                        fused_forms=args.fused_forms, syllable_counter=counter, progress=progress)
        else:
            from .kfa_support.comparison import compare_corpora
            result = compare_corpora(args.generated, args.reference, output_root=args.output_root,
                                     experiment=args.experiment, repetitions=args.bootstrap, seed=args.seed,
                                     checkpoint_every=args.checkpoint_every, influence=not args.no_influence,
                                     min_nonzero_fraction=args.min_nonzero_fraction, progress=progress)
    except ModuleNotFoundError as error:
        if error.name != 'numpy':
            raise
        print('KFA comparison needs NumPy: install requirements/kfa.txt (the existing .venv-trankit also has it).', file=sys.stderr)
        return 1
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        print(f'KFA failed: {error}', file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

