"""Retry saved experiments by outcome, with automatic selection and run naming."""

from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, replace
from fnmatch import fnmatchcase
from pathlib import Path

from .generation import _start_submission, collect_results, validate_generation_settings
from .models import GenerationRequest, GenerationSettings, JOB_TERMINAL, RESULT_STATUSES
from .storage import content_hash, load_manifest, named_folder, read_json, read_jsonl, submission_lock


INVALID_STATUSES = {'failed', 'incomplete', 'refused', 'cancelled'}


def _family(root, experiment, source):
    """Find the source and its retry descendants, excluding unrelated model runs."""
    generations = named_folder(Path(root) / 'experiments', experiment) / 'generations'
    folder = named_folder(generations, source)
    manifest = load_manifest(folder)
    candidates = []
    for candidate in sorted(generations.iterdir()):
        path = candidate / 'manifest.json'
        if candidate != folder and path.is_file():
            value = read_json(path)
            if value.get('retry_of'):
                candidates.append((candidate, value))
    family = [(folder, manifest)]
    submission_ids = {manifest['submission_id']}
    while True:
        included = [(path, value) for path, value in candidates
                    if value['retry_of'].get('submission_id') in submission_ids]
        if not included:
            break
        for path, value in included:
            family.append((path, load_manifest(path)))
            submission_ids.add(value['submission_id'])
            candidates.remove((path, value))
    return [family[0], *sorted(family[1:], key=lambda item: (item[1]['created_at'], item[0].name))]


def _read_run(folder, manifest):
    paths = [folder / filename for filename in ('manifest.json', 'requests.jsonl', 'results.jsonl', 'state.json')]
    hashes = {path.name: content_hash(path) if path.exists() else None for path in paths}
    requests = read_jsonl(folder / 'requests.jsonl')
    results = read_jsonl(folder / 'results.jsonl')
    state = read_json(folder / 'state.json')
    if any((content_hash(path) if path.exists() else None) != hashes[path.name] for path in paths):
        raise ValueError(f'Submission changed while retry inputs were read: {folder.name}')
    if hashes['requests.jsonl'] != manifest['request_plan_sha256']:
        raise ValueError(f'Frozen request plan has changed: {folder.name}')
    return {'folder': folder, 'manifest': manifest, 'requests': requests, 'results': results,
            'state': state, 'hashes': hashes, 'locked': (folder / '.lock').exists()}


def _collect_pending(root, experiment, family):
    """Collect/recover existing outcomes first; never submit work while reconciling."""
    for folder, manifest in family:
        if (folder / '.lock').exists():
            continue
        completed_ids = {row['request_id'] for row in read_jsonl(folder / 'results.jsonl')}
        if len(completed_ids) == manifest['samples']:
            continue
        state = read_json(folder / 'state.json')
        if manifest['settings']['mode'] == 'batch' and not state.get('job'):
            continue
        # collect_results can retrieve/recover outcomes but cannot generate texts.
        collect_results(root, experiment, folder.name)


def _prepare(root, experiment, source, mode, invalid, unknown):
    family = [_read_run(folder, manifest) for folder, manifest in _family(root, experiment, source)]
    original = family[0]
    if original['locked']:
        raise ValueError('The source submission is locked; wait until its writer has finished.')
    originals = {row['request_id']: row for row in original['requests']}
    outcomes = {}
    successful = set()
    for run in family:
        folder, manifest, state = run['folder'], run['manifest'], run['state']
        results = {}
        for row in run['results']:
            if row['submission_id'] != manifest['submission_id'] or row['status'] not in RESULT_STATUSES:
                raise ValueError(f'Invalid saved result in {folder.name}.')
            results[row['request_id']] = row
            if row['status'] == 'completed':
                successful.add(row['request_id'])
        job = state.get('job')
        running_batch = bool(job and job['status'] not in JOB_TERMINAL)
        attempts = {entry['request']['request_id']: entry['attempt_id']
                    for entry in state.get('batch_attempts', [])}
        attempts.update({entry['attempt']['request']['request_id']: key
                         for key, entry in state.get('active', {}).items()})
        for request in run['requests']:
            key = request['request_id']
            if originals.get(key) != request:
                raise ValueError(f'Retry inputs differ from the original request: {key}')
            result = results.get(key)
            if run['locked']:
                category = 'pending'
            elif result:
                category = 'invalid' if result['status'] in INVALID_STATUSES else 'completed'
            else:
                category = 'pending' if running_batch else 'unknown'
            outcomes[key] = {
                'request_id': key, 'category': category,
                'status': result['status'] if result else category,
                'attempt_id': result['attempt_id'] if result else attempts.get(key),
                'generation': folder.name, 'submission_id': manifest['submission_id'],
            }
    # A successful retry satisfies the original request even when its source
    # still retains a failed outcome or another older unresolved attempt.
    for key in successful:
        outcomes[key]['category'] = 'completed'
    counts = {category: 0 for category in ('completed', 'invalid', 'unknown', 'pending')}
    counts.update(Counter(item['category'] for item in outcomes.values()))
    categories = ({'invalid'} if invalid else set()) | ({'unknown'} if unknown else set())
    selected = [outcomes[row['request_id']] for row in original['requests']
                if outcomes[row['request_id']]['category'] in categories]
    selected_ids = {item['request_id'] for item in selected}
    plan = [GenerationRequest(**row) for row in original['requests'] if row['request_id'] in selected_ids]
    settings = replace(GenerationSettings(**original['manifest']['settings']), mode=mode)
    validate_generation_settings(settings)
    index = 1
    while (original['folder'].parent / f'{source}_retry_{index:03d}').exists():
        index += 1
    name = f'{source}_retry_{index:03d}'
    lineage = {
        'generation': source, 'submission_id': original['manifest']['submission_id'],
        'request_plan_sha256': original['manifest']['request_plan_sha256'],
        'results_sha256': original['hashes']['results.jsonl'],
        'selection': {'invalid': invalid, 'unknown': unknown}, 'outcomes': selected,
        'sources': [{'generation': run['folder'].name, 'hashes': run['hashes']} for run in family],
    }
    summary = {'experiment': experiment, 'source': source, 'generation': name if plan else None,
               'request_count': len(plan), 'counts': counts,
               'selected_counts': dict(Counter(item['category'] for item in selected)),
               'settings': asdict(settings), 'status': 'ready' if plan else 'nothing_to_retry'}
    return settings, plan, original['manifest']['condition'], lineage, summary


def retry_experiments(root, pattern, source, mode, *, invalid=False, unknown=False,
                      preview=False, on_text=None):
    """Retry all matching experiments by outcome; preview is strictly local/read-only.

    Invalid means terminal noncompleted provider outcomes. Unknown means no saved
    terminal outcome, including missing batch records and interrupted/unstarted
    requests. Known running batches and active writers are never reissued.
    """
    if not invalid and not unknown:
        raise ValueError('Choose --retry-invalid, --retry-unknown, or both.')
    if mode not in {'stream', 'batch', 'immediate'}:
        raise ValueError('Retry mode must be stream, batch, or immediate.')
    experiments = Path(root) / 'experiments'
    named_folder(experiments, pattern)  # Limit patterns to experiment folder names.
    names = sorted(path.name for path in experiments.iterdir()
                   if path.is_dir() and fnmatchcase(path.name, pattern))
    if not names:
        raise ValueError(f'No experiments match {pattern!r}.')
    summaries = []
    for experiment in names:
        summary = None
        folder = named_folder(experiments / experiment / 'generations', source)
        if not (folder / 'manifest.json').exists():
            if len(names) == 1:
                raise ValueError(f'Source generation {source!r} does not exist in {experiment}.')
            summaries.append({'experiment': experiment, 'status': 'source_missing', 'request_count': 0})
            continue
        try:
            lock = nullcontext() if preview else submission_lock(experiments / experiment)
            with lock:
                if not preview:
                    _collect_pending(root, experiment, _family(root, experiment, source))
                settings, plan, condition, lineage, summary = _prepare(
                    root, experiment, source, mode, invalid, unknown,
                )
                if preview:
                    summary['status'] = 'preview' if plan else 'nothing_to_retry'
                elif plan:
                    state = _start_submission(root, experiment, summary['generation'], settings,
                                              plan, condition, None, on_text, lineage)
                    summary.update(status=state['status'], progress={key: state[key] for key in
                                   ('finished_samples', 'successful_samples', 'failed_samples', 'remaining_samples')})
                summaries.append(summary)
        except (OSError, ValueError, RuntimeError) as error:
            # A problem in one run must not prevent independent experiments
            # from getting their selected retries.
            if len(names) == 1:
                raise
            summaries.append({**(summary or {'experiment': experiment, 'request_count': 0}),
                              'status': 'error', 'error': str(error)})
    return {'retry_mode': mode, 'selection': {'invalid': invalid, 'unknown': unknown},
            'preview': preview, 'experiments_matched': len(names),
            'request_count': sum(item['request_count'] for item in summaries),
            'experiments': summaries}
