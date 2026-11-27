"""Select saved parses and cache each source document independently for KFA.

No generation, parsing, or deterministic-check scripts are modified or called.
CSV contains the feature vectors; JSONL contains identifiers and intermediates.
Subcorpus manifests reuse those files rather than re-extracting their books.
"""

from collections import Counter
import csv
import json
from pathlib import Path

from .._files import digest, read_json, read_jsonl, write_json
from ..generation_sets import logical_generations, require_complete
from .conllu import read_sentences, sentence_blocks
from .features import extract_features
from .inventory import FEATURE_NAMES, feature_catalog
from .parsebank import file_sha256

EXTRACTION_VERSION = '2'
GENRES = {'whole': {1, 2, 3}, 'fiction': {1}, 'non-fiction': {2}, 'textbooks': {3}}


def implementation_signature():
    """Code edits invalidate caches without relying on a manually bumped version."""
    folder = Path(__file__).parent
    names = ('conllu.py', 'features.py', 'inventory.py', 'lauseenvastike.py', 'parsebank.py',
             'clauses.py', 'syllables.py', 'corpus.py', '../generation_sets.py')
    hashes = {name: file_sha256(folder / name) for name in names}
    return {'version': EXTRACTION_VERSION, 'files': hashes, 'sha256': digest(json.dumps(hashes, sort_keys=True))}


def tcbc_sources(folder, *, genre='whole', age_min=None, age_max=None):
    folder = Path(folder).resolve()
    genre = genre.lower()
    if genre not in GENRES:
        raise ValueError(f'Unknown genre: {genre}')
    if age_min is not None and age_max is not None and age_min > age_max:
        raise ValueError('Minimum age exceeds maximum age.')
    paths = sorted(folder.glob('*.conllu'))
    # Read standalone cleaner artifacts without importing its package. Legacy
    # repair artifacts remain valid inputs; neither format can trigger cleaning.
    profiles = [('cleaning_run.json', 'source_documents', 'cleaning_reports'),
                ('repair_run.json', 'source_books', 'repair_reports')]
    profiles = [profile for profile in profiles if (folder / profile[0]).is_file()]
    if len(profiles) > 1:
        raise ValueError('Ambiguous reference collection: both cleaning and legacy repair manifests exist.')
    repair_path = folder / profiles[0][0] if profiles else None
    repair = read_json(repair_path) if repair_path else None
    if repair_path and not isinstance(repair, dict):
        raise ValueError(f'Invalid reference provenance manifest: {repair_path.name}.')
    if repair is not None:
        if repair.get('status') not in {'finished', 'finished_with_failures'}:
            raise ValueError(f'The cleaned collection is not finished; inspect {repair_path.name} first.')
        indexed = repair.get('config', {}).get(profiles[0][1])
        if not isinstance(indexed, dict):
            raise ValueError(f'Missing source-document index in {repair_path.name}.')
        if set(path.name for path in paths) != set(indexed):
            raise ValueError('The cleaned collection does not contain exactly its indexed books.')
    sources = []
    for path in paths:
        try:
            _, age, register = path.stem.rsplit('_', 2)
            age, register = int(age), int(register)
        except ValueError as error:
            raise ValueError(f'Expected ISBN_age_register filename: {path}') from error
        if (register not in GENRES[genre] or (age_min is not None and age < age_min)
                or (age_max is not None and age > age_max)):
            continue
        source = {'path': str(path), 'document_id': path.stem, 'book_id': path.stem,
                  'age': age, 'register': register, 'kind': 'tcbc',
                  'parser_provenance': 'Imported TCBC CoNLL-U; parser equivalence is not assumed.'}
        if repair is not None:
            report_path = folder / profiles[0][2] / (path.stem + '.json')
            report = read_json(report_path)
            if not isinstance(report, dict) or not {
                    'output_sha256', 'source_sha256', 'counts', 'parser_provenance'} <= report.keys():
                raise ValueError(f'Invalid reference provenance report: {report_path}')
            if file_sha256(path) != report['output_sha256']:
                raise ValueError(f'Repaired book differs from its recorded output: {path}')
            source['repair_provenance'] = {
                'run_sha256': file_sha256(repair_path), 'report_path': str(report_path),
                'report_sha256': file_sha256(report_path), 'original_book_sha256': report['source_sha256'],
                'counts': report['counts'], 'replacement_parsers': report['parser_provenance'],
                'format': 'finnish-conllu-cleaner' if profiles[0][0] == 'cleaning_run.json' else 'legacy_repair',
            }
            source['parser_provenance'] = 'Mixed original/reparsed annotations; see repair_provenance and per-sentence repair report.'
        sources.append(source)
    if not sources:
        raise ValueError(f'No TCBC books match this selection in {folder}.')
    return sources


def dotted_value(value, path):
    for key in path.split('.'):
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isdecimal() and int(key) < len(value):
            value = value[int(key)]
        else:
            raise KeyError(path)
    return value


def generated_sources(input_folder, *, parse_root=None, where=None, allow_incomplete=False):
    """Select one completed text per original request, including retry completions.

    settings/conditions filters describe the logical original generation. Actual
    retry execution settings are available under execution_settings for filters.
    """
    experiment, runs = logical_generations(input_folder, allow_incomplete=True)
    parse_root = (Path(parse_root).resolve() if parse_root else
                  experiment.parent.parent / 'evaluations/deterministic_checks' / experiment.name)
    sources, skipped, filtered, duplicates = [], 0, 0, 0
    for run in runs:
        generation, manifest = run['root'], run['manifest']
        skipped += run['index']['skipped_noncompleted']
        duplicates += run['index']['duplicate_completed_results']
        selected_rows = []
        for entry in run['selected']:
            request, result, source = entry['request'], entry['result'], entry['source']
            conditions = request.get('conditions', manifest.get('condition', {}))
            settings = request.get('settings', manifest.get('settings', {}))
            execution_settings = source['manifest'].get('settings', {})
            context = {'settings': settings, 'conditions': conditions, 'request': request,
                       'result': result, 'execution_settings': execution_settings}
            try:
                selected = all(dotted_value(context, key) == expected for key, expected in (where or {}).items())
            except KeyError:
                selected = False
            if selected:
                selected_rows.append((entry, conditions, settings, execution_settings))
            else:
                filtered += 1
        if not selected_rows:
            continue
        require_complete(run['index'], allow_incomplete=allow_incomplete)
        index_path = parse_root / generation.name / 'constraints.json'
        if index_path.exists():
            index = read_json(index_path)
            require_complete(index, allow_incomplete=allow_incomplete)
            if (index.get('logical_generation') and {item['text_id'] for item in index['texts']}
                    != {item['text_id'] for item in run['selected']}):
                raise ValueError('Logical generation selection changed; run linguistic-eval parse first.')
        for entry, conditions, settings, execution_settings in selected_rows:
            request, result, source = entry['request'], entry['result'], entry['source']
            request_id = result.get('request_id', result.get('sample_id'))
            attempt_id, text_id = result['attempt_id'], entry['text_id']
            if not isinstance(result.get('text'), str):
                raise ValueError(f'Completed result has no text string: {generation.name}/{attempt_id}')
            conllu = parse_root / generation.name / 'conllus' / (text_id + '.conllu')
            sidecar_path = conllu.with_suffix('.json')
            if not conllu.is_file() or not sidecar_path.is_file():
                raise ValueError(f'Missing saved parse for {generation.name}/{attempt_id}; run linguistic-eval parse first. Expected {conllu}')
            sidecar = read_json(sidecar_path)
            if (sidecar.get('status') != 'parsed' or sidecar.get('text_sha256') != digest(result.get('text', ''))
                    or sidecar.get('conllu_sha256') != file_sha256(conllu)):
                raise ValueError(f'Stale/failed parse: {conllu}; run linguistic-eval parse first.')
            sources.append({
                'path': str(conllu), 'document_id': f'{generation.name}/{text_id}', 'book_id': None,
                'kind': 'generations', 'experiment': experiment.name, 'generation': generation.name,
                'source_generation': source['generation'],
                'submission_id': result.get('submission_id', source['manifest'].get('submission_id')),
                'execution_settings': execution_settings,
                'text_id': text_id, 'request_id': request_id, 'attempt_id': attempt_id,
                'configuration_id': result.get('configuration_id', request.get('configuration_id')),
                'repetition_index': result.get('repetition_index', request.get('repetition_index')),
                'model': settings.get('model'), 'backend': settings.get('backend'),
                'conditions': conditions, 'parser_provenance': sidecar.get('parser', {}),
                'sidecar_sha256': file_sha256(sidecar_path),
                'manifest_sha256': file_sha256(generation / 'manifest.json'),
                'source_manifest_sha256': source['manifest_sha256'],
                'text_sha256': sidecar['text_sha256'],
            })
    if not sources:
        raise ValueError('No completed generations match the requested selection.')
    return sources, {'experiment': experiment.name, 'where': where or {},
                     'skipped_noncompleted': skipped, 'excluded_duplicate_completed': duplicates,
                     'selection_policy': 'first_completed_per_request',
                     'filtered_completed': filtered, 'parse_root': str(parse_root)}


def add_totals(totals, audit):
    for key in ('tokens', 'words', 'sentences', 'syllables', 'characters', 'fused_tokens',
                'root_tag_mismatches', 'multiple_root_sentences', 'units_with_fused_forms',
                'units_with_root_tag_mismatches', 'units_with_multiple_roots'):
        totals[key] = totals.get(key, 0) + audit[key]
    for key in ('deprel_counts', 'morph_counts', 'upos_counts', 'root_pos_counts', 'lv_counts', 'parsebank_counts'):
        if audit[key] is not None:
            counter = Counter(totals.get(key, {}))
            counter.update(audit[key])
            totals[key] = dict(counter)


def valid_cache(folder, key):
    summary_path = folder / 'summary.json'
    if not summary_path.is_file():
        return None
    try:
        summary = read_json(summary_path)
        if summary.get('key') != key:
            return None
        for name, expected in summary['artifact_sha256'].items():
            if file_sha256(folder / name) != expected:
                return None
        return summary
    except (OSError, ValueError, KeyError):
        return None


def extract_document(source, folder, key, *, snippet_sentences, zipf_index, fused_forms, syllable_counter):
    """Write a document's vectors and their audit data. Summary is written last."""
    folder.mkdir(parents=True, exist_ok=True)
    text = Path(source['path']).read_bytes().decode('utf-8')
    if digest(text) != key['conllu_sha256']:
        raise ValueError(f'Input changed during extraction: {source["path"]}')
    totals, units = {}, 0
    features_path, audit_path = folder / 'features.csv', folder / 'audit.jsonl'
    with features_path.with_suffix('.csv.tmp').open('w', encoding='utf-8', newline='') as features_file, audit_path.with_suffix('.jsonl.tmp').open('w', encoding='utf-8') as audit_file:
        writer = csv.writer(features_file)
        writer.writerow(['unit_id', *FEATURE_NAMES])
        for start, block in sentence_blocks(read_sentences(text, fused_forms=fused_forms), snippet_sentences):
            zipfs = None if zipf_index is None else zipf_index.lookup(
                token.form for sentence in block for token in sentence if token.upos not in {'PUNCT', 'SYM'})
            values, audit = extract_features(block, zipfs, syllable_counter=syllable_counter)
            end = start + len(block) - 1
            unit_id = f'{source["document_id"]}:sentences:{start}-{end}'
            writer.writerow([unit_id, *(values[name] for name in FEATURE_NAMES)])
            audit.update(unit_id=unit_id, document_id=source['document_id'], book_id=source.get('book_id'),
                         source_path=source['path'], sentence_start=start, sentence_end=end,
                         short_tail=snippet_sentences is not None and len(block) < snippet_sentences)
            audit_file.write(json.dumps(audit, ensure_ascii=False, allow_nan=False) + '\n')
            add_totals(totals, audit)
            units += 1
    if not units:
        raise ValueError(f'Empty CoNLL-U: {source["path"]}')
    features_path.with_suffix('.csv.tmp').replace(features_path)
    audit_path.with_suffix('.jsonl.tmp').replace(audit_path)
    summary = {'key': key, 'units': units, 'totals': totals,
               'artifact_sha256': {path.name: file_sha256(path) for path in (features_path, audit_path)}}
    write_json(folder / 'summary.json', summary)
    return summary


def extract_corpus(sources, output, *, cache_root, snippet_sentences=None, zipf_index=None,
                   selection=None, overwrite=False, fused_forms='keep', syllable_counter=None, progress=None):
    """Default reuse requires matching content, settings, resource and code hashes."""
    if not sources:
        raise ValueError('Empty corpus selection.')
    kinds = {source['kind'] for source in sources}
    if len(kinds) != 1 or len({source['document_id'] for source in sources}) != len(sources):
        raise ValueError('Expected one corpus kind and unique document IDs.')
    if snippet_sentences not in (None, 10, 20):
        raise ValueError('Snippet size must be 10 or 20, or whole documents.')
    if fused_forms not in {'error', 'keep'}:
        raise ValueError('fused_forms must be error or keep.')
    code = implementation_signature()
    resource = zipf_index.metadata if zipf_index else None
    syllable_policy = (syllable_counter.provenance if syllable_counter is not None else
                       {'engine': 'legacy_TCBC_tools', 'definition': 'preserved heuristic; see FEATURE_GUIDE.md'})
    if syllable_counter is not None and syllable_policy.get('engine') != 'finnsyll':
        raise ValueError('Supply FinnSyllCounter or None; undeclared syllable engines cannot share this feature profile.')
    documents, totals, reused = [], {}, 0
    for i, source in enumerate(sources, 1):
        key = {'source_path': source['path'], 'document_id': source['document_id'],
               'kind': source['kind'], 'book_id': source.get('book_id'),
               'conllu_sha256': file_sha256(source['path']), 'implementation': code['sha256'],
               'snippet_sentences': snippet_sentences, 'fused_forms': fused_forms,
               'parsebank': resource, 'syllable_policy': syllable_policy}
        cache_id = digest(json.dumps(key, sort_keys=True))
        folder = Path(cache_root).resolve() / cache_id
        summary = None if overwrite else valid_cache(folder, key)
        cached = summary is not None
        if cached:
            reused += 1
        else:
            try:
                summary = extract_document(source, folder, key, snippet_sentences=snippet_sentences,
                                           zipf_index=zipf_index, fused_forms=fused_forms,
                                           syllable_counter=syllable_counter)
            except ValueError as error:
                raise ValueError(f'{source["path"]}: {error}') from error
        documents.append({**source, 'conllu_sha256': key['conllu_sha256'], 'cache': str(folder),
                          'units': summary['units'], 'artifact_sha256': summary['artifact_sha256']})
        # Cached totals have the same shape as the additive part of one audit.
        add_totals(totals, {**summary['totals'], 'parsebank_counts': summary['totals'].get('parsebank_counts')})
        if progress:
            progress(f'{i}/{len(sources)} {source["document_id"]}: {"reused" if cached else "extracted"} {summary["units"]} units')
    manifest = {'schema_version': 1, 'kind': next(iter(kinds)), 'selection': selection or {},
                'snippet_sentences': snippet_sentences, 'keep_short_tails': True, 'fused_forms': fused_forms,
                'implementation': code, 'parsebank': resource, 'feature_names': FEATURE_NAMES,
                'feature_catalog': feature_catalog('legacy' if syllable_counter is None else 'finnsyll'),
                'syllable_policy': syllable_policy, 'documents': documents, 'totals': totals,
                'units': sum(document['units'] for document in documents)}
    manifest['corpus_id'] = digest(json.dumps(manifest, sort_keys=True))
    write_json(output, manifest)
    return {'manifest': str(Path(output).resolve()), 'documents': len(documents),
            'units': manifest['units'], 'reused_documents': reused, 'corpus_id': manifest['corpus_id'],
            'fused_form_tokens': totals['fused_tokens'], 'units_with_fused_forms': totals['units_with_fused_forms'],
            'root_tag_mismatches': totals['root_tag_mismatches']}


def load_corpus(path):
    """Read cached CSV values; reject corrupt or mixed-schema artifacts."""
    import numpy as np

    manifest = read_json(path)
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported corpus manifest schema.')
    identity = {key: value for key, value in manifest.items() if key != 'corpus_id'}
    if digest(json.dumps(identity, sort_keys=True)) != manifest.get('corpus_id'):
        raise ValueError('Corpus manifest checksum mismatch; re-extract the selection.')
    names = manifest['feature_names']
    arrays, unit_ids, book_ids = [], [], []
    for document in manifest['documents']:
        folder = Path(document['cache'])
        feature_path = folder / 'features.csv'
        if file_sha256(feature_path) != document['artifact_sha256']['features.csv']:
            raise ValueError(f'Changed feature cache: {feature_path}; re-extract.')
        with feature_path.open(encoding='utf-8', newline='') as stream:
            reader = csv.reader(stream)
            if next(reader) != ['unit_id', *names]:
                raise ValueError(f'Feature schema mismatch: {feature_path}')
            rows = []
            for row in reader:
                if len(row) != len(names) + 1:
                    raise ValueError(f'Invalid feature row: {feature_path}')
                unit_ids.append(row[0])
                book_ids.append(document.get('book_id'))
                rows.append([float(value) if value else np.nan for value in row[1:]])
            if len(rows) != document['units']:
                raise ValueError(f'Unit count mismatch: {feature_path}')
            arrays.append(np.asarray(rows, dtype=float))
    matrix = np.concatenate(arrays)
    if np.isinf(matrix).any() or len(set(unit_ids)) != len(unit_ids):
        raise ValueError('Non-finite values or duplicate unit IDs in feature cache.')
    return manifest, matrix, book_ids
