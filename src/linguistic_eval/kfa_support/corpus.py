"""Select saved parses and cache each source document independently for KFA.

No generation, parsing, or deterministic-check scripts are modified or called.
CSV contains the feature vectors; JSONL contains identifiers and intermediates.
Subcorpus manifests reuse those files rather than re-extracting their books.
"""

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from .._files import digest, read_json, read_jsonl, write_json
from ..cohorts import select_generated_cohort
from ..generation_sets import require_complete
from ..saved_parses import SavedParses
from .conllu import read_sentences, sentence_blocks
from .features import extract_features
from .inventory import FEATURE_NAMES, feature_catalog
from .parsebank import file_sha256
from .references import GENRES, read_document_bytes, tcbc_sources as tcbc_sources, validate_tcbc_selection

EXTRACTION_VERSION = '2'


def implementation_signature():
    """Code edits invalidate caches without relying on a manually bumped version."""
    folder = Path(__file__).parent
    names = ('conllu.py', 'features.py', 'inventory.py', 'lauseenvastike.py', 'parsebank.py',
             'clauses.py', 'syllables.py', 'corpus.py', '../generation_sets.py')
    hashes = {name: file_sha256(folder / name) for name in names}
    return {'version': EXTRACTION_VERSION, 'files': hashes, 'sha256': digest(json.dumps(hashes, sort_keys=True))}


def generated_sources(input_folder, *, parse_root=None, where=None, run_names=(), requested_controls=(),
                      check_status=None, failed_controls=(), allow_incomplete=False):
    """Resolve valid saved parses for the selected generated cohort."""
    selections, summary = select_generated_cohort(
        input_folder, parse_root=parse_root, where=where, run_names=run_names, requested_controls=requested_controls,
        check_status=check_status, failed_controls=failed_controls, allow_incomplete=allow_incomplete,
    )
    sources = []
    for run, run_folder, selected_rows in selections:
        generation = run['root']
        index_path = run_folder / 'constraints.json'
        if index_path.exists():
            index = read_json(index_path)
            require_complete(index, allow_incomplete=allow_incomplete)
            if (index.get('logical_generation') and {item['text_id'] for item in index['texts']}
                    != {item['text_id'] for item in run['selected']}):
                raise ValueError('Logical generation selection changed; run linguistic-eval parse first.')
        parses = SavedParses(run_folder)
        metadata_checksum = 'parse_metadata_sha256' if parses.has_table else 'sidecar_sha256'
        for entry, conditions, settings, execution_settings in selected_rows:
            request, result, source = entry['request'], entry['result'], entry['source']
            request_id = result.get('request_id', result.get('sample_id'))
            attempt_id, text_id = result['attempt_id'], entry['text_id']
            if not isinstance(result.get('text'), str):
                raise ValueError(f'Completed result has no text string: {generation.name}/{attempt_id}')
            saved_parse = parses.read(text_id)
            conllu = saved_parse.conllu_path
            if not saved_parse.conllu_sha256 or not saved_parse.metadata_sha256:
                raise ValueError(f'Missing saved parse for {generation.name}/{attempt_id}; run linguistic-eval parse first. Expected {conllu}')
            try:
                sidecar = saved_parse.validated_metadata(result['text'])
            except ValueError as exception:
                raise ValueError(f'Stale/failed parse: {conllu}; run linguistic-eval parse first.') from exception
            sources.append({
                'path': str(conllu), 'document_id': f'{generation.name}/{text_id}', 'book_id': None,
                'kind': 'generations', 'experiment': summary['experiment'], 'generation': generation.name,
                'source_generation': source['generation'],
                'submission_id': result.get('submission_id', source['manifest'].get('submission_id')),
                'execution_settings': execution_settings,
                'text_id': text_id, 'request_id': request_id, 'attempt_id': attempt_id,
                'configuration_id': result.get('configuration_id', request.get('configuration_id')),
                'repetition_index': result.get('repetition_index', request.get('repetition_index')),
                'model': settings.get('model'), 'backend': settings.get('backend'),
                'conditions': conditions, 'parser_provenance': sidecar.get('parser', {}),
                metadata_checksum: saved_parse.metadata_sha256,
                'manifest_sha256': file_sha256(generation / 'manifest.json'),
                'source_manifest_sha256': source['manifest_sha256'],
                'text_sha256': sidecar['text_sha256'],
            })
    if not sources:
        raise ValueError('No completed generations match the requested selection. Use --preview to see the counts.')
    return sources, summary


def add_totals(totals, audit):
    for key in ('tokens', 'words', 'sentences', 'syllables', 'characters', 'fused_tokens',
                'root_tag_mismatches', 'multiple_root_sentences', 'units_with_fused_forms',
                'units_with_root_tag_mismatches', 'units_with_multiple_roots'):
        totals[key] = totals.get(key, 0) + audit[key]
    for key in ('deprel_counts', 'morph_counts', 'upos_counts', 'root_pos_counts', 'lv_counts', 'parsebank_counts'):
        # A cached summary omits Parsebank counts when no index was used.
        counts = audit.get(key) if key == 'parsebank_counts' else audit[key]
        if counts is not None:
            counter = Counter(totals.get(key, {}))
            counter.update(counts)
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


def extract_document(source, folder, key, *, snippet_sentences, zipf_index, fused_forms, syllable_counter, content=None):
    """Write a document's vectors and their audit data. Summary is written last."""
    folder.mkdir(parents=True, exist_ok=True)
    text = (read_document_bytes(source) if content is None else content).decode('utf-8')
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
        content = None
        if 'byte_span' in source:
            content = read_document_bytes(source)
            conllu_sha256 = sha256(content).hexdigest()
            if conllu_sha256 != source['conllu_sha256']:
                raise ValueError(f'Reference document changed during selection: {source["path"]}')
        else:
            conllu_sha256 = file_sha256(source['path'])
        key = {'source_path': source['path'], 'document_id': source['document_id'],
               'kind': source['kind'], 'book_id': source.get('book_id'),
               'conllu_sha256': conllu_sha256, 'implementation': code['sha256'],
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
                                           syllable_counter=syllable_counter, content=content)
            except ValueError as error:
                raise ValueError(f'{source["path"]}: {error}') from error
        documents.append({**source, 'conllu_sha256': key['conllu_sha256'], 'cache': str(folder),
                          'units': summary['units'], 'artifact_sha256': summary['artifact_sha256']})
        # Cached totals have the same shape as the additive part of one audit.
        add_totals(totals, summary['totals'])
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


def read_corpus_manifest(path):
    manifest = read_json(path)
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported corpus manifest schema.')
    identity = {key: value for key, value in manifest.items() if key != 'corpus_id'}
    if digest(json.dumps(identity, sort_keys=True)) != manifest.get('corpus_id'):
        raise ValueError('Corpus manifest checksum mismatch; re-extract the selection.')
    return manifest


def subset_tcbc_corpus(input_path, output, *, genre, age_min=None, age_max=None):
    """Select books from an existing KFA manifest, reusing their saved features."""
    validate_tcbc_selection(genre, age_min, age_max)
    source = read_corpus_manifest(input_path)
    if source['kind'] != 'tcbc':
        raise ValueError('Expected a TCBC feature manifest.')
    if Path(input_path).resolve() == Path(output).resolve():
        raise ValueError('Write the subset to a new manifest path.')
    selection = source['selection']
    source_min, source_max = selection.get('age_min'), selection.get('age_max')
    if (not GENRES[genre] <= GENRES[selection.get('genre', 'whole')]
            or source_min is not None and (age_min is None or age_min < source_min)
            or source_max is not None and (age_max is None or age_max > source_max)):
        raise ValueError('The requested age and register range extends beyond the source manifest.')
    documents, totals = [], {}
    for document in source['documents']:
        age, register = document['age'], document['register']
        if (register not in GENRES[genre] or (age_min is not None and age < age_min)
                or (age_max is not None and age > age_max)):
            continue
        summary_path = Path(document['cache']) / 'summary.json'
        summary = read_json(summary_path)
        if (summary['units'] != document['units'] or summary['artifact_sha256'] != document['artifact_sha256']
                or summary['key']['conllu_sha256'] != document['conllu_sha256']):
            raise ValueError(f'Cache summary differs from the source manifest: {summary_path}')
        documents.append(document)
        add_totals(totals, summary['totals'])
    if not documents:
        raise ValueError('No TCBC books match this selection in the source manifest.')
    manifest = {key: value for key, value in source.items() if key != 'corpus_id'}
    manifest.update(selection=dict(genre=genre, age_min=age_min, age_max=age_max, subset_of=source['corpus_id']),
                    documents=documents, totals=totals, units=sum(book['units'] for book in documents))
    manifest['corpus_id'] = digest(json.dumps(manifest, sort_keys=True))
    write_json(output, manifest)
    return {'manifest': str(Path(output).resolve()), 'documents': len(documents),
            'units': manifest['units'], 'corpus_id': manifest['corpus_id']}


def load_corpus(path, *, include_unit_ids=False):
    """Read checked feature caches, optionally returning unit IDs after book IDs."""
    import numpy as np

    manifest = read_corpus_manifest(path)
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
    result = manifest, matrix, book_ids
    return (*result, unit_ids) if include_unit_ids else result
