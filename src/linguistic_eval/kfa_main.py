"""Standalone KFA commands. Run: python -m linguistic_eval.kfa_main --help.

See kfa_support/README.md for extraction and profile_distance/README.md for
batch-level comparisons.
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sqlite3
import sys

from ._files import write_json
from .cohorts import CHECK_STATUSES, select_generated_cohort
from .kfa_support.corpus import extract_corpus, generated_sources, subset_tcbc_corpus
from .kfa_support.inventory import feature_catalog
from .kfa_support.parsebank import ZipfIndex, build_index
from .kfa_support.references import GENRES, reference_sources, tcbc_sources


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
    for kind in ('tcbc', 'reference', 'generations'):
        command = commands.add_parser('extract-' + kind, help='Select saved CoNLL-U and cache KFA features.')
        command.add_argument('--input', type=Path, required=kind != 'tcbc',
                             default=Path('data/TCBC') if kind == 'tcbc' else None)
        command.add_argument('--output', type=Path, required=kind != 'generations', help='Output corpus manifest JSON.')
        command.add_argument('--cache-root', type=Path, default=Path('analysis/KFA/feature_cache'))
        command.add_argument('--snippet-sentences', type=int, choices=(10, 20), default=10 if kind == 'tcbc' else None,
                             help='TCBC defaults to 10 and other corpora default to whole documents. Short tails are retained.')
        resource = command.add_mutually_exclusive_group(required=kind != 'generations')
        resource.add_argument('--parsebank-index', type=Path, help='Existing index from index-parsebank.')
        resource.add_argument('--without-parsebank', action='store_true', help='Explicitly leave Parsebank features missing.')
        command.add_argument('--overwrite', action='store_true', help='Recompute selected document feature caches.')
        command.add_argument('--syllable-engine', choices=('legacy', 'finnsyll'), default='legacy',
                             help='legacy: reproduce old counter; finnsyll: explicit compound-aware backend, optional dependency.')
        command.add_argument('--fused-forms', choices=('error', 'keep'), default='keep',
                             help='Default keep: preserve/audit parser rows with spaces; error: require repaired parses.')
        if kind == 'tcbc':
            command.add_argument('--genre', type=str.lower, choices=GENRES, default='whole')
            command.add_argument('--age-min', type=int)
            command.add_argument('--age-max', type=int)
        elif kind == 'reference':
            command.add_argument('--name', required=True, help='Reference corpus name or ID.')
            command.add_argument('--register', required=True, help='Register of this corpus, e.g. news.')
        else:
            command.add_argument('--parse-root', type=Path, help='Experiment-level saved evaluation folder, even for one generation.')
            command.add_argument('--allow-incomplete', action='store_true',
                                 help='Explicitly extract partial logical generations; default requires completion.')
            command.add_argument('--model', help='Exact saved settings.model filter.')
            command.add_argument('--run', action='append', default=[], help='Select a logical run by name. Repeat for multiple runs.')
            command.add_argument('--requested-control', action='append', default=[], metavar='CONTROL',
                                 help='Require this frozen control, e.g. Case=Ine. Repeat to require every listed control.')
            command.add_argument('--check-status', choices=CHECK_STATUSES, help='Select by the current saved check result.')
            command.add_argument('--failed-control', action='append', default=[], metavar='CONTROL',
                                 help='Require a measured failure on this control. Repeat to require every listed failure.')
            command.add_argument('--preview', action='store_true', help='Show cohort counts without extracting or writing features.')
            command.add_argument('--where', action='append', default=[], metavar='PATH=JSON',
                                 help='Exact requested-condition filter, e.g. conditions.constraints.length_constraints.number_of_sentences.max=10')
    subset = commands.add_parser('subset-tcbc', help='Select books from a cached TCBC feature manifest.')
    subset.add_argument('--input', type=Path, required=True, help='Existing TCBC feature manifest.')
    subset.add_argument('--output', type=Path, required=True, help='New subset manifest.')
    subset.add_argument('--genre', type=str.lower, choices=GENRES, required=True)
    subset.add_argument('--age-min', type=int)
    subset.add_argument('--age-max', type=int)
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
    profile = commands.add_parser('profile-distance', help='Compare generated settings with length-matched reference profiles.')
    profile.add_argument('--generated', nargs='+', action='extend', type=Path, required=True,
                         help='KFA manifests, one per generated setting.')
    profile.add_argument('--reference', nargs='+', action='extend', type=Path, required=True,
                         help='TCBC or generic KFA manifests, one per reference selection and requested length.')
    profile.add_argument('--require-pilot-grid', action='store_true', help='Require all 24 pilot settings.')
    profile.add_argument('--require-reference-grid', action='store_true', help='Require textbook and non-textbook references for all three age groups.')
    profile.add_argument('--output-root', type=Path, default=Path('analysis/KFA/profile_distance'))
    profile.add_argument('--min-coverage', type=float, default=0.8,
                         help='Required valid fraction per feature in every collection (default 0.8).')
    profile.add_argument('--bootstrap', type=int, default=0,
                         help='Number of joint reference-cluster and prompt bootstrap replicates (default off).')
    profile.add_argument('--human-splits', type=int, default=50,
                         help='Number of disjoint-book human comparisons (default 50).')
    profile.add_argument('--seed', type=int, default=40)
    profile.add_argument('--l2', action='store_true', help='Also score complete vectors before and after row-wise L2 normalization.')
    profile.add_argument('--plot', action='store_true', help='Save SVG plots (requires Matplotlib from requirements/notebooks.txt).')
    study = commands.add_parser('run-comparison', help='Apply a JSON comparison file to saved experiments or runs.')
    study.add_argument('--file', type=Path, required=True, help='Comparison definition JSON.')
    study.add_argument('--input', nargs='+', action='extend', type=Path, required=True,
                       help='Saved experiment or generation paths. Analyze each independently.')
    study.add_argument('--comparison', action='append', help='Run only this named comparison. Repeat to select several.')
    study.add_argument('--preview', action='store_true', help='Resolve cohorts and references without writing files.')
    study.add_argument('--output-root', type=Path, help='Override the default experiment-local analyses directory.')
    study.add_argument('--cache-root', type=Path, help='Optional shared KFA feature-cache directory.')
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
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == 'extract-generations' and not args.preview:
        if args.output is None or not (args.parsebank_index or args.without_parsebank):
            parser.error('extract-generations requires --output and either --parsebank-index or --without-parsebank. Preview needs neither.')
    progress = lambda message: print(message, file=sys.stderr, flush=True)
    try:
        if args.command == 'extract-generations':
            cohort = dict(parse_root=args.parse_root, where=parse_filters(args.where, args.model),
                          run_names=args.run, requested_controls=args.requested_control, check_status=args.check_status,
                          failed_controls=args.failed_control, allow_incomplete=args.allow_incomplete)
        if args.command == 'catalog':
            result = feature_catalog(args.syllable_engine)
            if args.output:
                write_json(args.output, result)
                result = {'catalog': str(args.output.resolve()), 'features': len(result)}
        elif args.command == 'index-parsebank':
            result = build_index(args.source, args.output, overwrite=args.overwrite)
        elif args.command == 'subset-tcbc':
            result = subset_tcbc_corpus(args.input, args.output, genre=args.genre,
                                        age_min=args.age_min, age_max=args.age_max)
        elif args.command == 'extract-generations' and args.preview:
            _, result = select_generated_cohort(args.input, **cohort, summarize_checks=True)
        elif args.command.startswith('extract-'):
            if args.command == 'extract-tcbc':
                selection = {'genre': args.genre, 'age_min': args.age_min, 'age_max': args.age_max}
                sources = tcbc_sources(args.input, **selection)
            elif args.command == 'extract-reference':
                sources, selection = reference_sources(args.input, name=args.name, register=args.register)
            else:
                sources, selection = generated_sources(args.input, **cohort)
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
        elif args.command == 'profile-distance':
            from .profile_distance.report import compare_profiles
            result = compare_profiles(args.generated, args.reference, output_root=args.output_root,
                                      min_coverage=args.min_coverage, repetitions=args.bootstrap,
                                      split_repetitions=args.human_splits, seed=args.seed,
                                      include_l2=args.l2, plot=args.plot, require_pilot_grid=args.require_pilot_grid,
                                      require_reference_grid=args.require_reference_grid,
                                      progress=progress)
        elif args.command == 'run-comparison':
            from .comparison_files import run_comparison_file
            result = run_comparison_file(args.file, args.input, comparison_names=args.comparison,
                                         output_root=args.output_root, cache_root=args.cache_root,
                                         preview=args.preview, progress=progress)
        else:
            from .kfa_support.comparison import compare_corpora
            result = compare_corpora(args.generated, args.reference, output_root=args.output_root,
                                     experiment=args.experiment, repetitions=args.bootstrap, seed=args.seed,
                                     checkpoint_every=args.checkpoint_every, influence=not args.no_influence,
                                     min_nonzero_fraction=args.min_nonzero_fraction, progress=progress)
    except ModuleNotFoundError as error:
        if error.name == 'matplotlib' and args.command in ('profile-distance', 'run-comparison'):
            print('Profile plots need Matplotlib from requirements/notebooks.txt.', file=sys.stderr)
            return 1
        if error.name != 'numpy':
            raise
        print('KFA comparison needs NumPy: install requirements/kfa.txt (the existing .venv-trankit also has it).', file=sys.stderr)
        return 1
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        print(f'KFA failed: {error}', file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return int(args.command == 'run-comparison' and result['errors'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())

