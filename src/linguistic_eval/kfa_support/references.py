"""Identify reference documents and attach corpus-specific metadata to them."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from urllib.parse import quote

from .._files import read_json
from .parsebank import file_sha256

GENRES = {'whole': {1, 2, 3}, 'fiction': {1}, 'non-fiction': {2}, 'textbooks': {3}, 'non-textbooks': {1, 2}}
_NEWDOC = re.compile(rb'#\s+newdoc(?:\s+id\s*=\s*(.*))?\s*')


def _conllu_files(folder, *, recursive=False):
    paths = folder.rglob('*.conllu') if recursive else folder.glob('*.conllu')
    return sorted(path for path in paths if path.is_file())


def _reference_document(path, *, kind, document_id, register, **metadata):
    return {'path': str(path), 'kind': kind, 'document_id': document_id, 'register': register, **metadata}


def _document_spans(path):
    """Scan byte spans and recognize both named and bare CoNLL-U newdoc comments."""
    start = end = 0
    name = None
    has_rows = False
    checksum = sha256()
    with path.open('rb') as stream:
        for line in stream:
            marker = _NEWDOC.fullmatch(line.rstrip(b'\r\n')) if line.startswith(b'#') else None
            if marker:
                if has_rows:
                    yield start, end, name, checksum.hexdigest()
                    start, checksum = end, sha256()
                    has_rows = False
                name = (marker[1] or b'').decode('utf-8').strip() or None
            elif line.strip() and not line.startswith(b'#'):
                has_rows = True
            end += len(line)
            checksum.update(line)
    if has_rows:
        yield start, end, name, checksum.hexdigest()


def reference_sources(folder, *, name, register):
    """Load a named CoNLL-U collection and retain document boundaries within files."""
    folder = Path(folder).resolve()
    name, register = name.strip(), register.strip()
    if not name or not register:
        raise ValueError('Supply a reference corpus name and register.')
    paths = _conllu_files(folder, recursive=True)
    if not paths:
        raise ValueError(f'No reference CoNLL-U files in {folder}.')
    sources = []
    for path in paths:
        relative = path.relative_to(folder).as_posix()
        spans = list(_document_spans(path))
        if not spans:
            raise ValueError(f'No CoNLL-U document rows in {path}.')
        occurrences = Counter()
        for number, (start, end, source_id, checksum) in enumerate(spans, 1):
            document_id = quote(relative, safe='/')
            if source_id is not None:
                document_id += '#id=' + quote(source_id, safe='')
                occurrences[source_id] += 1
                if occurrences[source_id] > 1:
                    document_id += f'#occurrence={occurrences[source_id]}'
            elif len(spans) > 1:
                document_id += f'#document={number}'
            sources.append(_reference_document(
                path, kind='reference', document_id=document_id, register=register,
                relative_path=relative, source_document_id=source_id, byte_span=[start, end], conllu_sha256=checksum,
            ))
    return sources, {'name': name, 'register': register, 'source_folder': str(folder)}


def read_document_bytes(source):
    """Read a complete file or one document from a multi-document file."""
    path = Path(source['path'])
    if 'byte_span' not in source:
        return path.read_bytes()
    start, end = source['byte_span']
    with path.open('rb') as stream:
        stream.seek(start)
        return stream.read(end - start)


def validate_tcbc_selection(genre, age_min, age_max):
    if genre not in GENRES:
        raise ValueError(f'Unknown genre: {genre}')
    if age_min is not None and age_max is not None and age_min > age_max:
        raise ValueError('Minimum age exceeds maximum age.')


def tcbc_sources(folder, *, genre='whole', age_min=None, age_max=None):
    """Adapt each TCBC book to a reference document with its book metadata."""
    folder = Path(folder).resolve()
    genre = genre.lower()
    validate_tcbc_selection(genre, age_min, age_max)
    paths = _conllu_files(folder)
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
        repair_sha256 = file_sha256(repair_path)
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
        source = _reference_document(
            path, kind='tcbc', document_id=path.stem, register=register, book_id=path.stem, age=age,
            parser_provenance='Imported TCBC CoNLL-U; parser equivalence is not assumed.',
        )
        if repair is not None:
            report_path = folder / profiles[0][2] / (path.stem + '.json')
            report = read_json(report_path)
            if not isinstance(report, dict) or not {
                    'output_sha256', 'source_sha256', 'counts', 'parser_provenance'} <= report.keys():
                raise ValueError(f'Invalid reference provenance report: {report_path}')
            if file_sha256(path) != report['output_sha256']:
                raise ValueError(f'Repaired book differs from its recorded output: {path}')
            source['repair_provenance'] = {
                'run_sha256': repair_sha256, 'report_path': str(report_path),
                'report_sha256': file_sha256(report_path), 'original_book_sha256': report['source_sha256'],
                'counts': report['counts'], 'replacement_parsers': report['parser_provenance'],
                'format': 'finnish-conllu-cleaner' if profiles[0][0] == 'cleaning_run.json' else 'legacy_repair',
            }
            source['parser_provenance'] = 'Mixed original/reparsed annotations; see repair_provenance and per-sentence repair report.'
        sources.append(source)
    if not sources:
        raise ValueError(f'No TCBC books match this selection in {folder}.')
    return sources
