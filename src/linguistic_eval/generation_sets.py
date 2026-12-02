"""Resolve an original generation and its retry descendants into one text set.

This module reads saved artifacts only. It neither imports generation code nor
contacts providers, and the original request order defines the analysis unit.
"""

from pathlib import Path
from hashlib import sha256

from ._files import digest, read_json, read_jsonl


def _file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _generation_scope(folder):
    if (folder / 'template/template.json').is_file():
        return folder, None
    if folder.parent.name == 'generations' and (folder.parent.parent / 'template/template.json').is_file():
        return folder.parent.parent, folder.name
    return None, None


def generation_families(input_folder):
    """Return logical roots/families for an experiment or any member generation."""
    folder = Path(input_folder).resolve()
    experiment, selected = _generation_scope(folder)
    if experiment is None:
        raise ValueError('Supply an experiment with template/template.json, or one of its generations.')
    directory = experiment / 'generations'
    manifests = {path.name: (path, read_json(path / 'manifest.json'))
                 for path in sorted(directory.iterdir()) if (path / 'manifest.json').is_file()}
    by_id = {}
    for name, (_, manifest) in manifests.items():
        identifier = manifest.get('submission_id')
        if identifier:
            if identifier in by_id:
                raise ValueError(f'Duplicate submission ID in {directory}.')
            by_id[identifier] = name
    parents = {}
    for name, (_, manifest) in manifests.items():
        lineage = manifest.get('retry_of')
        if not lineage:
            continue
        parent = lineage.get('generation') or by_id.get(lineage.get('submission_id'))
        if parent not in manifests:
            raise ValueError(f'Missing original generation for retry {name}.')
        expected = lineage.get('submission_id')
        if expected and manifests[parent][1].get('submission_id') != expected:
            raise ValueError(f'Retry {name} identifies a different parent submission.')
        parents[name] = parent
    def root(name):
        seen = set()
        while name in parents:
            if name in seen:
                raise ValueError('Cyclic retry lineage.')
            seen.add(name)
            name = parents[name]
        return name
    if selected is not None and selected not in manifests:
        raise ValueError(f'No saved generation manifest: {folder}')
    wanted = root(selected) if selected else None
    groups = {}
    for name, item in manifests.items():
        original = root(name)
        if wanted is None or original == wanted:
            groups.setdefault(original, []).append(item)
    families = []
    for name, members in sorted(groups.items()):
        members.sort(key=lambda item: (item[0].name != name, item[1].get('created_at', ''), item[0].name))
        if selected or any((path / 'results.jsonl').is_file() for path, _ in members):
            families.append((manifests[name][0], members))
    return experiment, families


def require_complete(index, *, allow_incomplete=False):
    if index.get('complete') is False and not allow_incomplete:
        raise ValueError(
            f"Generation {index.get('generation', '')} is incomplete: "
            f"{index['completed_requests']}/{index['expected_requests']} requests completed. "
            'Complete its retries first, or explicitly use --allow-incomplete.'
        )


def assemble_generation(root, members, *, allow_incomplete=False):
    """Select the first completed outcome per original request; retain all lineage."""
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    requests = read_jsonl(root / 'requests.jsonl')
    by_request = {row.get('request_id', row.get('sample_id')): row for row in requests}
    if (len(by_request) != len(requests)
            or any(not isinstance(key, str) or not key for key in by_request)):
        raise ValueError(f'Duplicate or invalid saved request IDs: {root}')
    if manifest.get('samples', len(requests)) != len(requests):
        raise ValueError(f'The original request count differs from its manifest: {root}')
    chosen, duplicate_completed, skipped = {}, 0, 0
    sources = []
    for folder, source_manifest in members:
        if (folder / '.lock').exists():
            raise ValueError(f'Generation is still being written: {folder}')
        source_requests = read_jsonl(folder / 'requests.jsonl')
        request_hash = _file_hash(folder / 'requests.jsonl')
        if (source_manifest.get('request_plan_sha256', request_hash) != request_hash
                or source_manifest.get('samples', len(source_requests)) != len(source_requests)):
            raise ValueError(f'The frozen request plan has changed: {folder}')
        source_by_id = {row.get('request_id', row.get('sample_id')): row for row in source_requests}
        if len(source_by_id) != len(source_requests):
            raise ValueError(f'Duplicate saved request IDs: {folder}')
        for key, request in source_by_id.items():
            if by_request.get(key) != request:
                raise ValueError(f'Retry {folder.name} changes the original request {key}.')
        original_settings = {key: value for key, value in manifest.get('settings', {}).items() if key != 'mode'}
        source_settings = {key: value for key, value in source_manifest.get('settings', {}).items() if key != 'mode'}
        if source_settings != original_settings:
            raise ValueError(f'Retry {folder.name} changes the original model/settings.')
        result_path = folder / 'results.jsonl'
        results = read_jsonl(result_path) if result_path.exists() else []
        source = {'generation': folder.name, 'folder': str(folder), 'manifest': source_manifest,
                  'manifest_sha256': _file_hash(folder / 'manifest.json'),
                  'requests_sha256': request_hash,
                  'results_sha256': _file_hash(result_path) if result_path.exists() else None}
        sources.append(source)
        seen = set()
        for result in results:
            if result.get('status') != 'completed':
                skipped += 1
                continue
            key, attempt = result.get('request_id', result.get('sample_id')), result.get('attempt_id')
            if key not in source_by_id or not isinstance(attempt, str) or not attempt:
                raise ValueError(f'Cannot match completed result to a request/attempt in {folder}.')
            if (key, attempt) in seen:
                raise ValueError(f'Duplicate completed attempt in {folder}: {attempt}')
            seen.add((key, attempt))
            if key in chosen:
                duplicate_completed += 1
                continue
            chosen[key] = {'request': source_by_id[key], 'result': result, 'source': source,
                           'text_id': digest(f'{key}\0{attempt}')[:24]}
    missing = [key for key in by_request if key not in chosen]
    index = {
        'generation': root.name, 'root_folder': str(root), 'expected_requests': len(requests),
        'completed_requests': len(chosen), 'missing_request_ids': missing, 'complete': not missing,
        'selection_policy': 'first_completed_per_request',
        'retry_generations': [path.name for path, _ in members if path != root],
        'skipped_results': skipped + duplicate_completed,
        'skipped_noncompleted': skipped, 'duplicate_completed_results': duplicate_completed,
    }
    require_complete(index, allow_incomplete=allow_incomplete)
    return {'root': root, 'manifest': manifest, 'requests': requests,
            'selected': [chosen[key] for key in by_request if key in chosen], 'sources': sources, 'index': index}


def logical_generations(input_folder, *, allow_incomplete=False):
    experiment, families = generation_families(input_folder)
    return experiment, [assemble_generation(root, members, allow_incomplete=allow_incomplete)
                        for root, members in families]


def frozen_constraints(request, manifest):
    """Use the saved request and honor the prototype's per-request vocabulary."""
    conditions = request.get('conditions', manifest.get('condition'))
    if not isinstance(conditions, dict) or 'constraints' not in conditions:
        request_id = request.get('request_id', request.get('sample_id'))
        raise ValueError(f'Missing frozen constraints for {request_id}.')
    constraints = conditions['constraints']
    if 'vocabulary' in request:
        return {**constraints, 'vocabulary_constraints': {
            **constraints['vocabulary_constraints'], 'items': request['vocabulary'],
        }}
    return constraints


def validate_evaluation(index, *, allow_incomplete=False):
    """Reject partial/stale selections before extraction or constraint checking."""
    require_complete(index, allow_incomplete=allow_incomplete)
    source = Path(index.get('source_folder', ''))
    if source.is_dir() and (source / 'requests.jsonl').is_file():
        _, runs = logical_generations(source, allow_incomplete=allow_incomplete)
        selected = {item['text_id'] for item in runs[0]['selected']}
        if selected != {item['text_id'] for item in index['texts']}:
            raise ValueError('Generation selection changed; rerun parse to consolidate the original and its retries.')


def default_evaluation_folder(generation):
    """Write new evaluations locally and resume saved evaluations in place."""
    experiment = generation.parent.parent
    local = experiment / 'evaluations' / generation.name
    legacy = experiment.parent.parent / 'evaluations/deterministic_checks' / experiment.name / generation.name
    for folder in (local, legacy):
        if (folder / 'constraints.json').is_file() or (folder / 'conllus').is_dir():
            return folder
    return local


def evaluation_folders(folder):
    """Find logical evaluation folders, ignoring old separate retry outputs."""
    folder = Path(folder).resolve()
    if (folder / 'constraints.json').is_file():
        index = read_json(folder / 'constraints.json')
        generation = index.get('generation') or Path(index.get('source_folder', '')).name or folder.name
        for sibling in folder.parent.iterdir():
            path = sibling / 'constraints.json'
            if sibling != folder and path.is_file():
                if generation in read_json(path).get('retry_generations', []):
                    return [sibling]
        source = Path(index.get('source_folder', ''))
        if source.is_dir() and (source / 'manifest.json').is_file():
            _, families = generation_families(source)
            if families and families[0][0] != source.resolve():
                canonical = folder.parent / families[0][0].name
                if (canonical / 'constraints.json').is_file() and read_json(canonical / 'constraints.json').get('logical_generation'):
                    return [canonical]
                raise ValueError('This is a separate retry evaluation; rerun parse for its original logical generation.')
        return [folder]
    if _generation_scope(folder)[0] is not None:
        _, families = generation_families(folder)
        candidates = [default_evaluation_folder(root) for root, _ in families]
        evaluations = [path for path in candidates if (path / 'constraints.json').is_file()]
        if not evaluations:
            raise ValueError(f'No saved evaluations in {folder}. Run parse first.')
        return evaluations
    if not folder.is_dir():
        raise ValueError(f'No evaluation folder: {folder}')
    children = [path for path in sorted(folder.iterdir()) if (path / 'constraints.json').is_file()]
    indexes = {path: read_json(path / 'constraints.json') for path in children}
    retries = {name for index in indexes.values() for name in index.get('retry_generations', [])}
    return [path for path, index in indexes.items()
            if (index.get('generation') or Path(index.get('source_folder', '')).name or path.name) not in retries]
