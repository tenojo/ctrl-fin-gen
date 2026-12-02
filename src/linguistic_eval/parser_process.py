"""Parse completed saved outputs using one backend, without importing generation."""

from pathlib import Path
from time import monotonic
from typing import Mapping, Protocol

from ._files import digest, read_json, read_jsonl, write_json, write_text
from .progress import ProgressTracker
from .generation_sets import default_evaluation_folder, frozen_constraints, logical_generations
from .parsing_batches import parse_batch
from .conllu_metadata import CONLLU_METADATA_VERSION, MissingSentenceText, annotate_conllu
from .saved_parses import PARSE_TABLE, SavedParses, parse_metadata_line, read_parse_checkpoint, write_parse_table

PARSING_VERSION = '2'


def _validate_output_location(destination, experiment, *, allow_evaluation_root=False):
    path = destination.resolve()
    evaluations = experiment / 'evaluations'
    if path == evaluations and allow_evaluation_root:
        return
    if path.is_relative_to(experiment) and evaluations not in path.parents:
        raise ValueError('Evaluation output must be outside the source experiment or under its evaluations/ directory.')


def _same_batch_settings(metadata, execution):
    old = metadata.get('execution', {})
    return (old.get('batch_size', 1) == execution['batch_size']
            and all(old.get(key) == execution[key]
                    for key in ('tokenizer_batch_size', 'tagger_batch_size')))


def _reusable(metadata, entry, execution, conllu):
    return (metadata.get('status') == 'parsed' and metadata.get('parsing_version') == PARSING_VERSION
            and metadata.get('text_sha256') == entry['text_sha256']
            and metadata.get('conllu_sha256') == digest(conllu)
            and _same_batch_settings(metadata, execution))


class TextParser(Protocol):
    def parse(self, text: str) -> Mapping[str, object]:
        """Return text, conllu, and parser provenance; raise on failure."""
        ...


def parse_generation(generation_dir, output_dir, *, parser: TextParser, only_new=False, progress=None,
                     allow_incomplete=False, batch_size=1, _run=None):
    """Parse one logical generation, including retry completions, in original request order."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer.')
    workers = getattr(parser, 'workers', 1)
    workers = workers if type(workers) is int and workers > 0 else 1
    execution = {'batch_size': batch_size, 'workers': workers}
    for key in ('tokenizer_batch_size', 'tagger_batch_size'):
        value = getattr(parser, key, None)
        execution[key] = value if type(value) is int else None
    for key, value in (('threads_per_worker', getattr(parser, 'threads', None)),
                       ('thread_budget', getattr(parser, 'total_threads', None)),
                       ('device', getattr(parser, 'device', None))):
        if type(value) in (int, str):
            execution[key] = value
    if _run is None:
        _, runs = logical_generations(generation_dir, allow_incomplete=allow_incomplete)
        if len(runs) != 1:
            raise ValueError('Supply one logical generation.')
        _run = runs[0]
    generation_dir, output_dir = _run['root'], Path(output_dir).resolve()
    experiment = generation_dir.parent.parent
    conllus = output_dir / 'conllus'
    _validate_output_location(output_dir, experiment)
    _validate_output_location(conllus, experiment)
    entries, seen = [], set()
    for selected in _run['selected']:
        request, result, source = selected['request'], selected['result'], selected['source']
        request_id = result.get('request_id', result.get('sample_id'))
        attempt_id, text_id = result['attempt_id'], selected['text_id']
        seen.add(text_id)
        constraints = frozen_constraints(request, source['manifest'])
        text = result.get('text', '')
        if not isinstance(text, str):
            raise ValueError(f'Invalid text for {request_id}.')
        entries.append({
            'text_id': text_id, 'request_id': request_id, 'attempt_id': attempt_id,
            'configuration_id': result.get('configuration_id', request.get('configuration_id')),
            'repetition_index': result.get('repetition_index', request.get('repetition_index')),
            'text': text, 'text_sha256': digest(text), 'constraints': constraints,
            'word_length_unit': 'characters', 'source_generation': source['generation'],
            'source_folder': source['folder'],
            'submission_id': result.get('submission_id', source['manifest'].get('submission_id')),
        })
    constraints_path = output_dir / 'constraints.json'
    previous = read_json(constraints_path) if constraints_path.exists() else {'texts': []}
    write_json(constraints_path, {
        'schema_version': '1.0', 'source_folder': str(generation_dir),
        'experiment': generation_dir.parent.parent.name, **_run['index'],
        'logical_generation': True, 'parsing_options': execution,
        'source_generations': [{key: value for key, value in source.items() if key != 'manifest'}
                               for source in _run['sources']],
        'texts': entries,
    })
    conllus.mkdir(parents=True, exist_ok=True)
    # Remove only files owned by a previously indexed, now absent completed text.
    for old in previous['texts']:
        old_id = old['text_id']
        if (old_id not in seen and len(old_id) == 24
                and all(c in '0123456789abcdef' for c in old_id)):
            for suffix in ('.conllu', '.json'):
                (conllus / (old_id + suffix)).unlink(missing_ok=True)
    counts = {'output_folder': str(output_dir), 'parsed': 0, 'reused': 0, 'errors': 0,
              'skipped_results': _run['index']['skipped_results'],
              'expected_requests': _run['index']['expected_requests'],
              'completed_requests': len(entries), 'complete': _run['index']['complete']}
    tracker = ProgressTracker(f'Generation {generation_dir.name}', len(entries), progress, unit='texts')
    pending = []
    completed = {}
    counts.update(batches=0, batch_fallbacks=0, batch_size=batch_size, workers=workers)

    def done():
        return counts['parsed'] + counts['reused'] + counts['errors']

    def record_parse(metadata):
        checkpoint.write(parse_metadata_line(metadata).encode('utf-8'))
        checkpoint.flush()
        completed[metadata['text_id']] = metadata

    def flush():
        if not pending:
            return
        started = monotonic()
        first = pending[0][0]
        tracker.update(done(), f"processing {generation_dir.name}/{first['text_id']}; "
                       f"device={getattr(parser, 'device', 'unknown')}; "
                       f"CPU threads={getattr(parser, 'threads', 'unknown')}; "
                       f"workers={workers}; batch of {len(pending)} texts", force=True)
        outcomes, details = parse_batch(parser, [entry['text'] for entry, _, _ in pending])
        counts['batches'] += 1
        if details.get('fallback'):
            counts['batch_fallbacks'] += 1
            if progress:
                progress(f"Generation {generation_dir.name}: batch retried individually: {details['fallback']}")
        batch_ids = [entry['text_id'] for entry, _, _ in pending]
        for (entry, path, provenance), outcome in zip(pending, outcomes):
            metadata = {'text_id': entry['text_id'], 'text_sha256': entry['text_sha256'],
                        'parsing_version': PARSING_VERSION, 'execution': execution,
                        'batch': {'text_ids': batch_ids, 'backend': details}, **provenance}
            try:
                if 'error' in outcome:
                    raise ValueError(outcome['error'])
                parsed = outcome['result']
                if parsed.get('text', entry['text']) != entry['text']:
                    raise ValueError('Parser returned a different input text.')
                conllu = parsed['conllu']
                if not isinstance(conllu, str) or not conllu.strip():
                    raise ValueError('Parser returned no CoNLL-U.')
                try:
                    conllu = annotate_conllu(conllu, document_id=entry['text_id'])
                except MissingSentenceText:
                    conllu = annotate_conllu(conllu, document_id=entry['text_id'], source_text=entry['text'])
                write_text(path, conllu)
                metadata.update(status='parsed', conllu_sha256=digest(conllu), parser=parsed.get('parser', {}),
                                conllu_metadata_version=CONLLU_METADATA_VERSION)
                counts['parsed'] += 1
            except (RuntimeError, ValueError, OSError, KeyError, TypeError) as error:
                path.unlink(missing_ok=True)
                metadata.update(status='error', error=str(error))
                counts['errors'] += 1
            record_parse(metadata)
            tracker.update(done(), f"{metadata['status']} {generation_dir.name}/{entry['text_id']}; "
                           f"batch time {monotonic() - started:.1f}s", force=True)
        pending.clear()

    checkpoint_path = output_dir / (PARSE_TABLE + '.partial')
    previous_parses = SavedParses(output_dir) if only_new else None
    retry_parses = {}
    with checkpoint_path.open('a+b' if only_new else 'wb') as checkpoint:
        interrupted = read_parse_checkpoint(checkpoint) if only_new else {}
        for entry in entries:
            text_id, source_generation = entry['text_id'], entry['source_generation']
            document = f'{generation_dir.name}/{text_id}'
            path = conllus / (text_id + '.conllu')
            provenance = {key: entry[key] for key in
                          ('request_id', 'attempt_id', 'source_generation', 'source_folder', 'submission_id')}
            reusable = None
            if only_new and path.is_file():
                old = interrupted.get(text_id) or previous_parses.metadata(text_id)
                if old and _reusable(old, entry, execution, path.read_text(encoding='utf-8')):
                    reusable = old
            elif only_new and source_generation != generation_dir.name:
                # Bring forward parses from older separate retry evaluations.
                if source_generation not in retry_parses:
                    retry_parses[source_generation] = SavedParses(output_dir.parent / source_generation)
                retry = retry_parses[source_generation]
                previous_path = retry.conllus / path.name
                if previous_path.is_file():
                    candidate = retry.metadata(text_id)
                    conllu = previous_path.read_text(encoding='utf-8')
                    if _reusable(candidate, entry, execution, conllu):
                        write_text(path, conllu)
                        reusable = candidate
            if reusable is not None:
                record_parse({**reusable, **provenance, 'text_id': text_id})
                counts['reused'] += 1
                tracker.update(done(), f'reused {document}', force=True)
                continue
            pending.append((entry, path, provenance))
            if len(pending) >= batch_size * workers:
                flush()
        flush()
        write_parse_table(output_dir, (completed[entry['text_id']] for entry in entries))
    checkpoint_path.unlink()
    if not entries:
        tracker.update(0, 'no completed texts', force=True)
    return counts


def parse_experiment(experiment_dir, output_dir, *, parser: TextParser, only_new=False, progress=None,
                     allow_incomplete=False, batch_size=1):
    """Compatibility entry point that groups output by original run name."""
    return parse_folder(experiment_dir, output_dir, parser=parser, only_new=only_new, progress=progress,
                        allow_incomplete=allow_incomplete, batch_size=batch_size, _group_output=True)


def parse_folder(input_folder, output_folder=None, *, parser: TextParser, only_new=False, progress=None,
                 allow_incomplete=False, batch_size=1, _group_output=False):
    """Detect scope and resolve retry inputs to their original logical generation."""
    folder = Path(input_folder).resolve()
    experiment, runs = logical_generations(folder, allow_incomplete=allow_incomplete)
    group_output = _group_output or folder == experiment
    output = Path(output_folder).resolve() if output_folder is not None else None
    if output is not None:
        _validate_output_location(output, experiment, allow_evaluation_root=group_output)
    outputs = []
    for number, run in enumerate(runs, 1):
        if progress and group_output:
            progress(f"Generation {number}/{len(runs)}: {run['root'].name}")
        if output is None:
            destination = default_evaluation_folder(run['root'])
        else:
            destination = output / run['root'].name if group_output else output
        outputs.append(parse_generation(run['root'], destination, parser=parser, only_new=only_new,
                                        progress=progress, allow_incomplete=allow_incomplete, batch_size=batch_size, _run=run))
    return outputs
