"""Apply named comparison definitions to saved experiments and generation runs."""

from contextlib import nullcontext
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from ._files import read_json, write_text
from .cohorts import select_generated_cohort
from .generation_sets import generation_families
from .kfa_support.corpus import extract_corpus, generated_sources, read_corpus_manifest
from .kfa_support.parsebank import ZipfIndex

METHOD_OPTIONS = {
    'kfa': {'bootstrap': 'repetitions', 'seed': 'seed', 'checkpoint_every': 'checkpoint_every',
            'influence': 'influence', 'min_nonzero_fraction': 'min_nonzero_fraction'},
    'profile-distance': {'bootstrap': 'repetitions', 'human_splits': 'split_repetitions', 'seed': 'seed',
                         'min_coverage': 'min_coverage', 'l2': 'include_l2', 'plot': 'plot',
                         'require_pilot_grid': 'require_pilot_grid', 'require_reference_grid': 'require_reference_grid'},
}
ANALYSIS_ERRORS = (ValueError, KeyError, TypeError, OSError, RuntimeError, sqlite3.Error)


def _object(value, label, keys=None):
    if not isinstance(value, dict):
        raise ValueError(f'{label} must be a JSON object.')
    if keys is not None and (unknown := value.keys() - keys):
        raise ValueError(f'Unknown {label} fields: {", ".join(sorted(unknown))}.')
    return value


def _strings(value, label):
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not all(isinstance(item, str) and item.strip() for item in values):
        raise ValueError(f'{label} must contain names or paths.')
    return list(dict.fromkeys(values))


def _path(base, value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a path.')
    return (base / Path(value).expanduser()).resolve()


def _safe_name(name):
    if not name.strip() or name in ('.', '..') or Path(name).name != name or '\\' in name:
        raise ValueError(f'Use a single name without path separators: {name!r}.')


def _cohort_config(raw, base):
    raw = _object(raw, 'cohort', {'input', 'manifest', 'runs', 'requested_controls', 'failed_controls',
                                  'check_status', 'where', 'model', 'parse_root', 'allow_incomplete'})
    if 'manifest' in raw:
        if len(raw) != 1:
            raise ValueError('A cohort manifest already defines its selection. Supply only its manifest path.')
        return {'manifest': _path(base, raw['manifest'], 'cohort manifest')}
    where = dict(_object(raw.get('where', {}), 'where'))
    if 'model' in raw:
        if 'settings.model' in where:
            raise ValueError('Specify a model using either model or where.settings.model.')
        where['settings.model'] = raw['model']
    options = dict(where=where, check_status=raw.get('check_status'), allow_incomplete=raw.get('allow_incomplete', False))
    if not isinstance(options['allow_incomplete'], bool):
        raise ValueError('allow_incomplete must be true or false.')
    for field in ('runs', 'requested_controls', 'failed_controls'):
        options['run_names' if field == 'runs' else field] = _strings(raw.get(field, []), field)
    if 'parse_root' in raw:
        options['parse_root'] = _path(base, raw['parse_root'], 'parse_root')
    return {'input': _path(base, raw['input'], 'cohort input') if 'input' in raw else None, 'options': options}


def _load_definition(path, comparison_names):
    raw = _object(read_json(path), 'comparison file', {'cohorts', 'references', 'comparisons', 'features'})
    cohorts = {name: _cohort_config(value, path.parent)
               for name, value in _object(raw.get('cohorts', {}), 'cohorts').items()}
    references = {name: [_path(path.parent, value, 'reference manifest') for value in _strings(paths, name)]
                  for name, paths in _object(raw.get('references', {}), 'references').items()}
    for name in cohorts.keys() | references.keys():
        _safe_name(name)
    if cohorts.keys() & references.keys():
        raise ValueError('Use distinct cohort and reference names.')
    all_comparisons = _object(raw.get('comparisons', {}), 'comparisons')
    if not all_comparisons:
        raise ValueError('The comparison file needs at least one named comparison.')
    comparisons = {}
    for name in dict.fromkeys(comparison_names or all_comparisons):
        _safe_name(name)
        if name not in all_comparisons:
            raise ValueError(f'Unknown comparison: {name}.')
        row = _object(all_comparisons[name], 'comparison', {'method', 'generated', 'reference', 'options'})
        method = row.get('method', 'kfa')
        if not isinstance(method, str) or method not in METHOD_OPTIONS:
            raise ValueError(f'{name} uses an unknown method: {method}.')
        generated = _strings(row.get('generated'), f'{name}.generated')
        reference = _strings(row.get('reference'), f'{name}.reference')
        accepted = references.keys() | cohorts.keys() if method == 'kfa' else references.keys()
        if not generated or not reference or set(generated) - cohorts.keys() or set(reference) - accepted:
            raise ValueError(f'{name} needs known generated cohorts and references.')
        if method == 'kfa' and (len(generated) != 1 or len(reference) != 1):
            raise ValueError(f'{name} needs one generated cohort and one KFA reference.')
        keys = METHOD_OPTIONS[method]
        options = _object(row.get('options', {}), f'{name} options', keys.keys())
        comparisons[name] = dict(method=method, generated=generated, reference=reference,
                                 options={keys[key]: value for key, value in options.items()})
    features = _object(raw.get('features', {}), 'features', {'parsebank_index', 'syllable_engine', 'fused_forms'})
    engine, fused_forms = features.get('syllable_engine', 'legacy'), features.get('fused_forms', 'keep')
    if engine not in ('legacy', 'finnsyll') or fused_forms not in ('keep', 'error'):
        raise ValueError('Use syllable_engine legacy or finnsyll and fused_forms keep or error.')
    index = features.get('parsebank_index')
    index = _path(path.parent, index, 'parsebank_index') if index is not None else None
    return cohorts, references, comparisons, dict(index=index, engine=engine, fused_forms=fused_forms)


def _manifest_summary(path):
    manifest = read_corpus_manifest(path)
    return dict(manifest=str(path), kind=manifest['kind'], documents=len(manifest['documents']),
                units=sum(row['units'] for row in manifest['documents']), snippet_sentences=manifest['snippet_sentences'])


def _save_cohort(sources, selection, directory, cache_root, features, progress):
    resource = ZipfIndex(features['index']) if features['index'] is not None else nullcontext(None)
    with resource as index, TemporaryDirectory() as temporary:
        staged = Path(temporary) / 'cohort.json'
        counter = None
        if features['engine'] == 'finnsyll':
            from .kfa_support.syllables import FinnSyllCounter
            counter = FinnSyllCounter()
        result = extract_corpus(sources, staged, cache_root=cache_root, selection=selection,
                                zipf_index=index, fused_forms=features['fused_forms'],
                                syllable_counter=counter, progress=progress)
        path = directory / (result['corpus_id'] + '.json')
        content = staged.read_text(encoding='utf-8')
        if not path.is_file() or path.read_text(encoding='utf-8') != content:
            write_text(path, content)
    return dict(manifest=str(path), kind='generations', snippet_sentences=None, selection=selection,
                documents=result['documents'], units=result['units'], reused_documents=result['reused_documents'])


def _run_input(input_path, directory, cache_root, cohorts, references, comparisons, features, preview, progress):
    result = {'input': str(input_path), 'cohorts': {}, 'comparisons': {}}

    def cohort(name):
        saved = result['cohorts']
        if name not in saved:
            spec = cohorts[name]
            try:
                if 'manifest' in spec:
                    saved[name] = _manifest_summary(spec['manifest'])
                    if saved[name]['kind'] != 'generations':
                        raise ValueError('A named cohort needs a generated-text manifest.')
                elif preview:
                    _, saved[name] = select_generated_cohort(spec['input'] or input_path, **spec['options'], summarize_checks=True)
                else:
                    source, selection = generated_sources(spec['input'] or input_path, **spec['options'])
                    saved[name] = _save_cohort(source, selection, directory / 'cohorts' / name, cache_root, features, progress)
            except ANALYSIS_ERRORS as error:
                saved[name] = {'error': str(error)}
        if 'error' in saved[name]:
            raise ValueError(f'Cohort {name}: {saved[name]["error"]}')
        return saved[name]

    for name, spec in comparisons.items():
        comparison = {key: spec[key] for key in ('method', 'generated', 'reference')}
        result['comparisons'][name] = comparison
        try:
            generated = [cohort(label) for label in spec['generated']]
            reference = [row for label in spec['reference'] for row in (references[label] if label in references else [cohort(label)])]
            if not reference or any('error' in row for row in reference):
                failed = next((row['error'] for row in reference if 'error' in row), 'Reference has no manifests.')
                raise ValueError(failed)
            if spec['method'] == 'kfa' and len(reference) != 1:
                raise ValueError('KFA needs exactly one reference manifest per comparison.')
            if preview:
                comparison['empty_cohorts'] = [label for label in [*spec['generated'], *spec['reference']]
                                               if result['cohorts'].get(label, {}).get('selected_completed') == 0]
                continue
            if progress:
                progress(f'{input_path.name} · {name}')
            comparison_root = directory / 'comparisons'
            if spec['method'] == 'kfa':
                from .kfa_support.comparison import compare_corpora
                comparison.update(compare_corpora(generated[0]['manifest'], reference[0]['manifest'],
                                                   output_root=comparison_root, experiment=name,
                                                   progress=progress, **spec['options']))
            else:
                from .profile_distance.report import compare_profiles
                comparison.update(compare_profiles([row['manifest'] for row in generated], [row['manifest'] for row in reference],
                                                     output_root=comparison_root / name, progress=progress, **spec['options']))
        except ANALYSIS_ERRORS as error:
            comparison['error'] = str(error)
    return result


def run_comparison_file(path, inputs, *, comparison_names=(), output_root=None, cache_root=None, preview=False, progress=None):
    """Run each named comparison independently on each supplied experiment or run."""
    path = Path(path).resolve()
    _safe_name(path.stem)
    cohorts, reference_paths, comparisons, features = _load_definition(path, comparison_names)
    references = {}
    for name in dict.fromkeys(label for spec in comparisons.values() for label in spec['reference'] if label in reference_paths):
        try:
            references[name] = [_manifest_summary(reference) for reference in reference_paths[name]]
        except ANALYSIS_ERRORS as error:
            references[name] = [{'error': f'Reference {name}: {error}'}]
    output_root = Path(output_root).resolve() if output_root is not None else None
    results, destinations, errors = [], set(), 0
    for input_path in dict.fromkeys(Path(value).resolve() for value in inputs):
        try:
            experiment, _ = generation_families(input_path)
            scope = Path('experiment') if input_path == experiment else Path('runs') / input_path.name
            analyses = experiment / 'analyses' if output_root is None else output_root / experiment.name
            directory = analyses / path.stem / scope
            if directory in destinations:
                raise ValueError(f'Inputs resolve to the same analysis directory: {directory}.')
            destinations.add(directory)
            cache = cache_root if cache_root is not None else analyses / 'feature_cache'
            item = _run_input(input_path, directory, cache, cohorts, references, comparisons, features, preview, progress)
            errors += sum('error' in comparison for comparison in item['comparisons'].values())
            results.append(item)
        except ANALYSIS_ERRORS as error:
            errors += 1
            results.append({'input': str(input_path), 'error': str(error)})
    return {'file': str(path), 'preview': preview, 'references': references, 'inputs': results, 'errors': errors}
