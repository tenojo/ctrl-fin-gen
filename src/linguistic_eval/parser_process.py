"""Parse completed saved outputs using one backend, without importing generation."""

from copy import deepcopy
from pathlib import Path
from time import monotonic
from typing import Mapping, Protocol

from ._files import digest, read_json, read_jsonl, write_json, write_text
from .progress import ProgressTracker
from .generation_sets import logical_generations
from .parsing_batches import parse_batch
from .conllu_metadata import CONLLU_METADATA_VERSION, MissingSentenceText, annotate_conllu

PARSING_VERSION = '2'


def _same_batch_settings(metadata, execution):
    old = metadata.get('execution', {})
    return (old.get('batch_size', 1) == execution['batch_size']
            and all(old.get(key) == execution[key]
                    for key in ('tokenizer_batch_size', 'tagger_batch_size')))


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
    if output_dir == experiment or experiment in output_dir.parents:
        raise ValueError('Evaluation output must be outside the source experiment folder.')
    entries, seen = [], set()
    for selected in _run['selected']:
        request, result, source = selected['request'], selected['result'], selected['source']
        request_id = result.get('request_id', result.get('sample_id'))
        attempt_id, text_id = result['attempt_id'], selected['text_id']
        seen.add(text_id)
        conditions = request.get('conditions', source['manifest'].get('condition'))
        if not isinstance(conditions, dict) or 'constraints' not in conditions:
            raise ValueError(f'Missing frozen constraints for {request_id}.')
        constraints = deepcopy(conditions['constraints'])
        if 'vocabulary' in request:
            constraints['vocabulary_constraints']['items'] = request['vocabulary']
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
    conllus = output_dir / 'conllus'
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
    counts.update(batches=0, batch_fallbacks=0, batch_size=batch_size, workers=workers)

    def done():
        return counts['parsed'] + counts['reused'] + counts['errors']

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
            write_json(path.with_suffix('.json'), metadata)
            tracker.update(done(), f"{metadata['status']} {generation_dir.name}/{entry['text_id']}; "
                           f"batch time {monotonic() - started:.1f}s", force=True)
        pending.clear()

    for entry in entries:
        document = f'{generation_dir.name}/{entry["text_id"]}'
        path = conllus / (entry['text_id'] + '.conllu')
        metadata_path = path.with_suffix('.json')
        old = read_json(metadata_path) if only_new and metadata_path.exists() else {}
        # Reuse a valid parse from an older separate retry evaluation folder.
        # The canonical generation now owns the selected text; originals remain.
        if only_new and not path.exists() and entry['source_generation'] != generation_dir.name:
            previous_path = output_dir.parent / entry['source_generation'] / 'conllus' / path.name
            previous_metadata = previous_path.with_suffix('.json')
            if previous_path.is_file() and previous_metadata.is_file():
                candidate = read_json(previous_metadata)
                conllu = previous_path.read_text(encoding='utf-8')
                if (candidate.get('status') == 'parsed' and candidate.get('parsing_version') == PARSING_VERSION
                        and candidate.get('text_sha256') == entry['text_sha256']
                        and candidate.get('conllu_sha256') == digest(conllu)
                        and _same_batch_settings(candidate, execution)):
                    write_text(path, conllu)
                    old = candidate
        provenance = {key: entry[key] for key in
                      ('request_id', 'attempt_id', 'source_generation', 'source_folder', 'submission_id')}
        if (only_new and path.exists() and old.get('status') == 'parsed'
                and old.get('parsing_version') == PARSING_VERSION
                and old.get('text_sha256') == entry['text_sha256']
                and old.get('conllu_sha256') == digest(path.read_text(encoding='utf-8'))
                and _same_batch_settings(old, execution)):
            if any(old.get(key) != value for key, value in provenance.items()) or not metadata_path.exists():
                write_json(metadata_path, {**old, **provenance})
            counts['reused'] += 1
            tracker.update(done(), f'reused {document}', force=True)
            continue
        pending.append((entry, path, provenance))
        if len(pending) >= batch_size * workers:
            flush()
    flush()
    if not entries:
        tracker.update(0, 'no completed texts', force=True)
    return counts


def parse_experiment(experiment_dir, output_dir, *, parser: TextParser, only_new=False, progress=None,
                     allow_incomplete=False, batch_size=1):
    """Parse each original generation with its retries into one canonical folder."""
    _, runs = logical_generations(experiment_dir, allow_incomplete=allow_incomplete)
    outputs = []
    for number, run in enumerate(runs, 1):
        if progress:
            progress(f"Generation {number}/{len(runs)}: {run['root'].name}")
        outputs.append(parse_generation(run['root'], Path(output_dir) / run['root'].name, parser=parser,
                                        only_new=only_new, progress=progress,
                                        allow_incomplete=allow_incomplete, batch_size=batch_size, _run=run))
    return outputs


def parse_folder(input_folder, output_folder=None, *, parser: TextParser, only_new=False, progress=None,
                 allow_incomplete=False, batch_size=1):
    """Detect scope and resolve retry inputs to their original logical generation."""
    folder = Path(input_folder).resolve()
    experiment, runs = logical_generations(folder, allow_incomplete=allow_incomplete)
    whole_experiment = folder == experiment
    output = (Path(output_folder).resolve() if output_folder is not None else
              experiment.parent.parent / 'evaluations/deterministic_checks' / experiment.name)
    if not whole_experiment and output_folder is None:
        output /= runs[0]['root'].name
    if output == experiment or experiment in output.parents:
        raise ValueError('Evaluation output must be outside the source experiment folder.')
    outputs = []
    for number, run in enumerate(runs, 1):
        if progress and whole_experiment:
            progress(f"Generation {number}/{len(runs)}: {run['root'].name}")
        destination = output / run['root'].name if whole_experiment else output
        outputs.append(parse_generation(run['root'], destination, parser=parser, only_new=only_new,
                                        progress=progress, allow_incomplete=allow_incomplete, batch_size=batch_size, _run=run))
    return outputs
