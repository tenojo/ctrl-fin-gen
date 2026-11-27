"""NEW: one persistent SQLite index of the supplied wordform Zipf file.

The source is streamed once. Lookups are exact/case-sensitive; no lemmatization,
normalization, or inference that an absent form is rare. No third-party packages.
"""

import hashlib
import json
from math import isfinite
from pathlib import Path
import sqlite3


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_index(source, output, *, overwrite=False):
    """Index `ZIPF FORM` lines atomically. A different source needs overwrite."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError('Index must not replace the source file.')
    source_hash = file_sha256(source)
    if output.exists() and not overwrite:
        with ZipfIndex(output) as existing:
            if existing.metadata['source_sha256'] == source_hash:
                return existing.metadata
        raise ValueError('Index has a different source; use --overwrite.')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.tmp')
    if temporary.exists():
        raise ValueError(f'Unfinished index exists: {temporary}; inspect/remove it before retrying.')
    count = 0
    try:
        with sqlite3.connect(temporary) as connection, source.open(encoding='utf-8') as stream:
            connection.execute('CREATE TABLE zipfs (form TEXT PRIMARY KEY COLLATE BINARY, zipf REAL NOT NULL) WITHOUT ROWID')
            connection.execute('CREATE TABLE metadata (value TEXT NOT NULL)')
            batch = []
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                parts = line.strip().split(maxsplit=1)
                if len(parts) != 2 or len(parts[1].split()) != 1:
                    raise ValueError(f'Expected ZIPF and one wordform on line {line_number}.')
                value = float(parts[0])
                if not isfinite(value):
                    raise ValueError(f'Non-finite Zipf on line {line_number}.')
                batch.append((parts[1], value))
                if len(batch) == 50_000:
                    connection.executemany('INSERT INTO zipfs VALUES (?, ?)', batch)
                    count += len(batch)
                    batch = []
            connection.executemany('INSERT INTO zipfs VALUES (?, ?)', batch)
            count += len(batch)
            if not count:
                raise ValueError('Empty Parsebank file.')
            metadata = {'version': 1, 'source': str(source), 'source_sha256': source_hash,
                        'forms': count, 'matching': 'exact_case_sensitive', 'common_cutoff': '>3'}
            connection.execute('INSERT INTO metadata VALUES (?)', (json.dumps(metadata),))
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return metadata


class ZipfIndex:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.connection = sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)
        try:
            self.metadata = json.loads(self.connection.execute('SELECT value FROM metadata').fetchone()[0])
            if self.metadata.get('version') != 1:
                raise ValueError('Unsupported Parsebank index version.')
        except Exception:
            self.connection.close()
            raise

    def lookup(self, forms):
        forms = sorted(set(forms))
        found = {}
        for start in range(0, len(forms), 900):
            batch = forms[start:start + 900]
            query = 'SELECT form, zipf FROM zipfs WHERE form IN (' + ','.join('?' for _ in batch) + ')'
            found.update(self.connection.execute(query, batch))
        return found

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.connection.close()
