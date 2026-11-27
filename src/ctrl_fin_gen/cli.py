"""Thin CLI: declare common options, collect provider-owned flags, and dispatch.

Preparation and preview need no service SDK. Provider classes declare/extract
native options; the CLI saves them without interpreting them. Results/events
are shared records, and errors from providers use the common ProviderError.
"""

import argparse
import json
import sys
from pathlib import Path

from .models import GenerationSettings, GenerationRequest
from .storage import read_jsonl
from .providers import provider_classes, get_provider_class

from .generation import collect_results, get_status, resume_generation, retry_generation, start_generation
from .prepare import create_experiment, load_values
from .prompts import build_messages


def gen_parser() -> argparse.ArgumentParser:
    """Return the generation/sampling ArgumentParser without performing any I/O.

    Parser-level checks cover types, required arguments, and mutually exclusive
    flags. Template bounds and folder existence are checked by the application
    functions after parsing; declaring a backend choice does not implement it.
    """
    parser = argparse.ArgumentParser(
        prog="ctrl-fin-gen",
        description="Create controlled-generation experiments and manage submissions.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    # Create an experiment and choose its linguistic conditions.
    create = commands.add_parser("create", help="Create a new experiment.")
    create.add_argument("experiment", help="New folder name under experiments/.")
    create.add_argument(
        "--template", type=Path, required=True,
        help="System-template name, folder path, or template JSON file.",
    )
    create.add_argument(
        "--copy-from", help="Copy values from an experiment using the same system template."
    )
    create.add_argument(
        "--condition", type=Path,
        help="Values for controls exposed by the selected system template.",
    )
    create.add_argument(
        "--preview", action="store_true",
        help="Preview the proposed experiment without creating its folder.",
    )

    # The prefix, theme/task, and reminder occupy separate prompt sections.
    prompts = create.add_argument_group("Prompt text")
    system = prompts.add_mutually_exclusive_group()
    system.add_argument("--system-prompt", help="Separate system instructions.")
    system.add_argument("--system-prompt-file", type=Path, help="System prompt file.")

    prefix = prompts.add_mutually_exclusive_group()
    prefix.add_argument("--user-prefix", help="General user prompt prefix.")
    prefix.add_argument("--user-prefix-file", type=Path, help="User prefix file.")

    theme = prompts.add_mutually_exclusive_group()
    theme.add_argument("--prompt", help="Free-form style, theme, or task instructions.")
    theme.add_argument("--prompt-file", type=Path, help="Style/theme/task prompt file.")

    reminder = prompts.add_mutually_exclusive_group()
    reminder.add_argument("--user-reminder", help="Closing user prompt reminder.")
    reminder.add_argument("--user-reminder-file", type=Path, help="User reminder file.")

    # None means no CLI override; template/condition defaults are resolved later.
    length = create.add_argument_group("Length and target audience")
    length.add_argument(
        "--sentences", type=int, nargs=2, metavar=("MIN", "MAX"),
        help="Sentence-count bounds; use 5 5 for exactly five sentences.",
    )
    length.add_argument(
        "--words", type=int, nargs=2, metavar=("MIN", "MAX"),
        help="Word-count bounds; use equal bounds for an exact count.",
    )
    length.add_argument("--max-word-length", type=int, help="Maximum word length.")
    length.add_argument(
        "--word-length-unit", choices=("letters", "characters"),
        help="Unit used for the maximum word length.",
    )
    audience = length.add_mutually_exclusive_group()
    audience.add_argument(
        "--audience", help="Target audience, including education level or discipline."
    )
    audience.add_argument(
        "--audience-file", type=Path, help="File describing the target audience."
    )

    # Empty inline lists explicitly request zero items.
    vocabulary = create.add_argument_group("Vocabulary selection")
    source = vocabulary.add_mutually_exclusive_group()
    source.add_argument("--lemmas", nargs="*", metavar="LEMMA", help="Lemmas to use.")
    source.add_argument(
        "--lemmas-file", type=Path, help="Chosen lemmas, one per line."
    )
    source.add_argument(
        "--vocabulary-pool", type=Path,
        help="Vocabulary pool or import specification to sample from.",
    )
    source.add_argument(
        '--lemma-sampling', type=Path,
        help='Completed lemma/theme sampling build; freeze one request per assignment.',
    )
    vocabulary.add_argument(
        '--feature-sampling', type=Path,
        help='Completed feature sampling build paired by selection ID; omitted means no feature instruction.',
    )
    vocabulary.add_argument(
        "--sample-lemmas", type=int, help="Number of lemmas to sample from the pool."
    )
    vocabulary.add_argument("--seed", type=int, help="Vocabulary sampling seed.")
    vocabulary.add_argument(
        "--selection-scope", choices=("condition", "request"),
        help="Sample once per condition or separately for each request.",
    )

    controls = create.add_argument_group("Catalogue presence controls")
    controls.add_argument(
        "--linguistic-controls", nargs="*", metavar="CODE",
        help="Morpho-lexical presence controls, such as Case=Gen.",
    )
    controls.add_argument(
        "--syntax-controls", nargs="*", metavar="CODE",
        help="Syntax-tree presence controls, such as acl:relcl.",
    )
    controls.add_argument(
        "--pos-controls", nargs="*", metavar="CODE",
        help="Part-of-speech presence controls, such as NOUN.",
    )

    # Each new submission gets its own named generation folder.
    generate = commands.add_parser("generate", help="Start or resume a generation.")
    generate.add_argument("experiment", help="Experiment name, or a quoted glob when using --retry-mode.")
    target = generate.add_mutually_exclusive_group()
    target.add_argument(
        "--name", help="New generation folder name; ask for one when omitted."
    )
    target.add_argument(
        "--resume", metavar="GENERATION",
        help="Continue a saved generation, or select its outcomes with --retry-mode.",
    )
    generate.add_argument("--requests", type=Path, help="Reuse a frozen shared requests.jsonl plan.")
    generate.add_argument('--retry-from', metavar='GENERATION',
                          help='Create a new submission from selected terminal failures in a saved generation.')
    generate.add_argument('--request-id', action='append', metavar='ID',
                          help='Request to retry with --retry-from; repeat to select several.')
    generate.add_argument('--preview', action='store_true',
                          help='With retry options, inspect the selection without saving or calling a model.')
    generate.add_argument('--retry-mode', choices=('stream', 'batch', 'immediate'),
                          help='With --resume, retry selected outcomes in this mode; experiment globs are supported.')
    generate.add_argument('--retry-invalid', action='store_true',
                          help='With --retry-mode, automatically select failed/incomplete/refused/cancelled requests.')
    generate.add_argument(
        "--retry-unknown", action="store_true",
        help="Retry unresolved outcomes; combine with --retry-mode and optionally --retry-invalid.",
    )

    settings = generate.add_argument_group(
        "Generation settings",
        "New submissions require backend, model, and max-length. "
        "Samples may be inherited from an experiment request plan. "
        "Resume uses saved settings instead.",
    )
    settings.add_argument("--backend", help="Registered provider name.")
    settings.add_argument("--model", help="Model name or identifier.")
    settings.add_argument(
        "--max-length", "--max-output-tokens", dest="max_output_tokens",
        type=int, metavar="TOKENS", help="Maximum model output budget, in tokens.",
    )
    settings.add_argument(
        "--samples", type=int, help="Number of text requests; inherited from a saved experiment plan when omitted."
    )
    for provider_class in provider_classes():
        provider_class.add_cli_arguments(generate)
    processing = settings.add_mutually_exclusive_group()
    processing.add_argument("--stream", action="store_true", help="Stream immediate responses.")
    processing.add_argument("--batch", action="store_true", help="Submit a provider batch.")

    # These commands use the provider/job information saved in the submission.
    status = commands.add_parser("status", help="Check the status of a generation.")
    status.add_argument("experiment", help="Existing experiment folder name.")
    status.add_argument("generation", help="Existing generation folder name.")

    collect = commands.add_parser("collect", help="Fetch and format generation results.")
    collect.add_argument("experiment", help="Existing experiment folder name.")
    collect.add_argument("generation", help="Existing generation folder name.")

    sample = commands.add_parser('sample', help='Prepare or run item/theme sampling, or report its coverage.')
    sampling = sample.add_subparsers(dest='sampling_action', required=True)
    prepare = sampling.add_parser('prepare', help='Stratify one source and save sampler settings locally; make no API calls.')
    prepare.add_argument('directory', type=Path, help='New sampling-run directory.')
    prepare.add_argument('--source', type=Path, required=True, help='CSV/text items, JSON targets, or a saved sampling plan/manifest.')
    prepare.add_argument('--generations', type=int,
                         help='Number of sampled assignments (default: saved plan count, otherwise 1000).')
    prepare.add_argument('--items-per-generation', '--features', dest='items_per_generation', type=int,
                         help='Items per selection: lemmas for --kind lemmas, morphosyntactic features for '
                              '--kind features. Inherited from a saved plan when omitted. Zero is allowed; '
                              '--features is the legacy alias.')
    prepare.add_argument('--kind', choices=('lemmas', 'features'), default='lemmas',
                         help='Joint lemma/theme selection, or independent linguistic-feature selection.')
    prepare.add_argument('--method', choices=('llm', 'random'), default='llm',
                         help='LLM selection, or fully local stratified random selection without themes.')
    prepare.add_argument('--seed', type=int, default=0, help='Tie-breaking seed for balanced occurrence targets.')
    prepare.add_argument('--column', help='CSV item column (default: lemma).')
    prepare.add_argument('--delimiter', help='CSV delimiter (default: semicolon).')
    prepare.add_argument('--encoding', help='CSV encoding (default: utf-8-sig).')
    prepare.add_argument('--where', action='append', metavar='COLUMN=VALUE', help='CSV row filter; repeat for multiple columns.')
    prepare.add_argument('--audience', default='Peruskoulun 3. luokan oppilaat', help='Audience for the reading materials.')
    prepare.add_argument('--context', default='', help='Optional thematic/domain context for the selector.')
    prepare.add_argument('--backend', choices=('openai', 'vllm_server'))
    prepare.add_argument('--model')
    prepare.add_argument('--max-output-tokens', type=int)
    # Sampling supports these adapters without changing the generation registry.
    from .providers.openai import OpenAIProvider
    from .providers.vllm_server import VLLMServerProvider
    OpenAIProvider.add_cli_arguments(prepare)
    VLLMServerProvider.add_cli_arguments(prepare)
    execute = sampling.add_parser('run', help='Execute/resume one prepared sampler: local random or LLM selection.')
    execute.add_argument('directory', type=Path)
    execute.add_argument('--retry-unknown', action='store_true', help='Explicitly retry an uncertain remote outcome.')
    execute.add_argument('--retry-invalid', action='store_true', help='Explicitly retry a completed but invalid selection.')
    report = sampling.add_parser('report', help='Read target/actual counts without making API calls.')
    report.add_argument('directory', type=Path)
    organize = sampling.add_parser('organize', help='Move old sampler artifacts into request/result subfolders locally.')
    organize.add_argument('directory', type=Path)

    return parser


def parse_args(argv=None) -> argparse.Namespace:
    """Return parsed arguments, or let argparse exit on invalid combinations.

    argv=None reads the process arguments; passing a list is useful for tests.
    A new generation requires explicit settings. Resume forbids overrides so it
    cannot silently change a submission's saved model, budget, or sample count.
    This function does not read an existing submission or contact a provider.
    """
    parser = gen_parser()
    args = parser.parse_args(argv)
    if args.command != "generate":
        return args

    if args.retry_mode is not None:
        if args.resume is None or args.retry_from is not None:
            parser.error('--retry-mode requires --resume SOURCE.')
        if not args.retry_invalid and not args.retry_unknown:
            parser.error('Choose --retry-invalid, --retry-unknown, or both.')
        overrides = (args.backend, args.model, args.max_output_tokens, args.samples, args.requests,
                     *[value for cls in provider_classes() for value in cls.options_from_args(args).values()])
        if any(value is not None for value in overrides) or args.stream or args.batch or args.request_id:
            parser.error('--retry-mode inherits saved settings and selects outcomes automatically; no extra generation options are needed.')
    elif args.retry_invalid:
        parser.error('--retry-invalid requires --retry-mode.')
    elif args.resume is not None:
        overrides = (
            args.backend, args.model, args.max_output_tokens, args.samples, args.requests,
            *[value for cls in provider_classes() for value in cls.options_from_args(args).values()],
        )
        if (any(value is not None for value in overrides) or args.stream or args.batch
                or args.retry_from or args.request_id or args.preview):
            parser.error("--resume reuses saved settings; do not supply generation settings.")
    elif args.retry_from is not None:
        if args.name is None or not args.request_id:
            parser.error('--retry-from requires --name and at least one --request-id.')
        overrides = (args.backend, args.model, args.max_output_tokens, args.samples, args.requests,
                     *[value for cls in provider_classes() for value in cls.options_from_args(args).values()])
        if any(value is not None for value in overrides) or args.retry_unknown:
            parser.error('--retry-from inherits the source settings and selected count; only --stream/--batch may change the mode.')
    else:
        if args.request_id or args.preview:
            parser.error('--request-id and generate --preview require --retry-from.')
        if args.retry_unknown:
            parser.error("--retry-unknown requires --resume.")
        required = (args.backend, args.model, args.max_output_tokens)
        if any(value is None for value in required):
            parser.error("A new generation requires --backend, --model, and --max-length.")
        if args.max_output_tokens <= 0 or (args.samples is not None and args.samples <= 0):
            parser.error("--max-length and --samples must be positive integers.")

    return args


def creation_values(args):
    """Return condition choices from a create Namespace, with CLI flags winning.

    Start from --condition JSON if present, then replace only explicitly supplied
    fields. The result is a selection recipe, not a realized template: defaults,
    allowed controls, and vocabulary draws are resolved in prepare_experiment.
    None means no override; an empty --lemmas/control list deliberately clears it.
    File reads here are limited to input conditions and optional prompt text.
    """
    values = load_values(args.condition) if args.condition else {}
    constraints = values.setdefault('constraints', {})
    for option, key in (('sentences', 'number_of_sentences'), ('words', 'number_of_words')):
        value = getattr(args, option)
        if value is not None:
            constraints.setdefault('length_constraints', {})[key] = {'min': value[0], 'max': value[1]}
    if args.max_word_length is not None:
        constraints.setdefault('length_constraints', {})['max_word_length'] = args.max_word_length
    if args.word_length_unit is not None:
        values['word_length_unit'] = args.word_length_unit

    # CLI control lists express presence. JSON condition files can also express
    # occurrence counts, numeric ranges, and proportions using richer objects.
    for option, group in (
        ('linguistic_controls', 'linguistic_constraints'),
        ('syntax_controls', 'syntax_tree_constraints'),
        ('pos_controls', 'part_of_speech_constraints'),
    ):
        items = getattr(args, option)
        if items is not None:
            constraints[group] = {'selection': {'mode': 'inline', 'items': items}}

    # Keep the recipe here; preparation reads/freezes the vocabulary source later.
    # A seed affects lemma selection, not the model's text-generation randomness.
    selection = None
    if args.lemmas is not None:
        selection = {'mode': 'inline', 'items': args.lemmas}
    elif args.lemmas_file is not None:
        selection = {'mode': 'file', 'path': str(args.lemmas_file.resolve())}
    elif args.vocabulary_pool is not None:
        selection = {'mode': 'sample', 'pool': str(args.vocabulary_pool.resolve())}
    sampling_options = {'count': args.sample_lemmas, 'seed': args.seed, 'scope': args.selection_scope}
    if any(value is not None for value in sampling_options.values()):
        selection = selection or constraints.get('vocabulary_constraints', {}).get('selection')
        if not selection or selection.get('mode') != 'sample':
            raise ValueError('Sampling options require --vocabulary-pool or a sample selection in --condition.')
    if selection is not None:
        selection.update({key: value for key, value in sampling_options.items() if value is not None})
        constraints['vocabulary_constraints'] = {'selection': selection}

    # A theme/task is separate from the general prefix and the closing reminder.
    for option, key in (
        ('system_prompt', 'system'), ('user_prefix', 'user_prefix'),
        ('user_reminder', 'user_reminder'), ('prompt', 'prompt'), ('audience', 'audience'),
    ):
        text = getattr(args, option)
        path = getattr(args, option + '_file')
        if path is not None:
            text = path.read_text(encoding='utf-8')
        if text is not None:
            if key == 'audience':
                values[key] = {'description': text}
            elif key == 'prompt':
                values[key] = text
            else:
                values.setdefault('prompts', {})[key] = text
    return values


def print_stream_text(text):
    """Display a received text fragment immediately without mixing it into JSON stdout."""
    print(text, end='', file=sys.stderr, flush=True)


def run_command(args, root):
    """Execute one parsed command and return its JSON-serializable summary.

    root is the workspace containing conditions/ and experiments/. This is the
    CLI's dispatch point; domain work stays in preparation/generation functions.
    Only a missing new generation name prompts for terminal input.
    """
    if args.command == 'sample':
        from .sampling import (load_sampling_source, organize_sampling_artifacts,
                               prepare_sampling, resume_sampling, sampling_report)
        directory = (root / args.directory).resolve()
        if args.sampling_action == 'report':
            return sampling_report(directory)
        if args.sampling_action == 'organize':
            return organize_sampling_artifacts(directory)
        if args.sampling_action == 'run':
            return resume_sampling(directory, retry_unknown=args.retry_unknown, retry_invalid=args.retry_invalid)
        filters = None
        if args.where:
            filters = {}
            for entry in args.where:
                key, separator, value = entry.partition('=')
                if not separator or not key or key in filters:
                    raise ValueError('Use --where COLUMN=VALUE with distinct column names.')
                filters[key] = value
        source, provenance = load_sampling_source(
            root / args.source, encoding=args.encoding, delimiter=args.delimiter,
            column=args.column, where=filters,
        )
        from .stratification import Stratification
        generations = args.generations
        items_per_generation = args.items_per_generation
        if isinstance(source, Stratification):
            if generations is None:
                generations = source.number_of_generations
            if items_per_generation is None:
                items_per_generation = source.number_of_features
        if generations is None:
            generations = 1000
        if items_per_generation is None:
            unit = 'lemmas' if args.kind == 'lemmas' else 'morphosyntactic features'
            raise ValueError(f'Supply --items-per-generation for the number of {unit} per selection, '
                             'or supply a saved stratification containing that count.')
        from .providers.openai import OpenAIProvider
        from .providers.vllm_server import VLLMServerProvider
        classes = {'openai': OpenAIProvider, 'vllm_server': VLLMServerProvider}
        settings = None
        if args.method == 'random':
            if (any(value is not None for value in (args.backend, args.model, args.max_output_tokens))
                    or any(cls.options_from_args(args) for cls in classes.values())):
                raise ValueError('Random sampling does not use model settings.')
        else:
            if args.backend is None or args.model is None:
                raise ValueError('LLM sampling requires --backend and --model.')
            selected = classes[args.backend]
            for backend, cls in classes.items():
                if cls is not selected and cls.options_from_args(args):
                    raise ValueError(f'{cls.__name__} options cannot be used with {args.backend}.')
            settings = GenerationSettings(args.backend, args.model,
                                          args.max_output_tokens if args.max_output_tokens is not None else 1024,
                                          provider_options=selected.options_from_args(args))
        return prepare_sampling(
            directory, source, items_per_generation, generations, settings=settings,
            kind=args.kind, method=args.method, audience=args.audience, context=args.context, seed=args.seed,
            source_provenance=provenance,
        )
    if args.command == 'create':
        prepared = create_experiment(
            root, args.experiment, args.template, creation_values(args), args.copy_from, args.preview,
            lemma_sampling=args.lemma_sampling, feature_sampling=args.feature_sampling,
        )
        if args.preview:
            if prepared.requests is not None:
                from .experiment_plans import preview_experiment
                return preview_experiment(prepared)
            return {'template': prepared.template, 'messages': build_messages(prepared)}
        summary = {'experiment': args.experiment, 'path': str(root / 'experiments' / args.experiment)}
        if prepared.requests is not None:
            summary.update(request_count=len(prepared.requests),
                           request_plan=str(root / 'experiments' / args.experiment / 'requests.jsonl'),
                           coverage_warnings=[key for key, source in prepared.request_plan['sources'].items()
                                              if source and not source['coverage']['within_tolerance']])
        return summary
    if args.command == 'generate':
        if args.retry_mode is not None:
            from .retries import retry_experiments
            return retry_experiments(
                root, args.experiment, args.resume, args.retry_mode,
                invalid=args.retry_invalid, unknown=args.retry_unknown,
                preview=args.preview, on_text=print_stream_text,
            )
        if args.resume:
            return resume_generation(
                root, args.experiment, args.resume, retry_unknown=args.retry_unknown,
                on_text=print_stream_text,
            )
        if args.retry_from is not None:
            return retry_generation(
                root, args.experiment, args.name, args.retry_from, args.request_id,
                mode='stream' if args.stream else 'batch' if args.batch else None,
                preview=args.preview, on_text=print_stream_text,
            )
        name = args.name if args.name is not None else input('New generation folder name: ').strip()
        provider_class = get_provider_class(args.backend)
        for other_class in provider_classes():
            if other_class is not provider_class and other_class.options_from_args(args):
                raise ValueError(f'{other_class.__name__} options cannot be used with {args.backend}.')
        settings = GenerationSettings(
            backend=args.backend, model=args.model, max_output_tokens=args.max_output_tokens,
            mode='batch' if args.batch else 'stream' if args.stream else 'immediate',
            provider_options=provider_class.options_from_args(args),
        )
        requests = None
        if args.requests is not None:
            requests = [GenerationRequest(**row) for row in read_jsonl(args.requests)]
        return start_generation(root, args.experiment, name, settings, args.samples,
                                on_text=print_stream_text, requests=requests)
    if args.command == 'status':
        return get_status(root, args.experiment, args.generation)
    return collect_results(root, args.experiment, args.generation)


def main(argv=None, root=None):
    """Run the CLI and return 0 for success, 1 for handled errors, or 130 for Ctrl-C.

    root defaults to the current working directory. Tests can pass both root and
    argv explicitly. argparse handles invalid command syntax separately (exit 2).
    Successful summaries go to stdout; errors and streamed fragments go to stderr.
    """
    args = parse_args(argv)
    root = Path(root).resolve() if root is not None else Path.cwd()
    try:
        result = run_command(args, root)
    except KeyboardInterrupt:
        if args.command == 'sample':
            print('\nInterrupted. Continue with ctrl-fin-gen sample run DIRECTORY.', file=sys.stderr)
        else:
            print('\nInterrupted. Use generate EXPERIMENT --resume NAME to continue.', file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, EOFError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if (args.command == 'generate' and args.retry_mode is not None
                 and any(item['status'] == 'error' for item in result['experiments'])) else 0


if __name__ == "__main__":
    raise SystemExit(main())
