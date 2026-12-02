"""Read and validate a parse saved under a logical run's evaluation folder."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from ._files import digest, write_text

PARSE_TABLE = 'parses.jsonl'


def _validate_text_id(text_id):
    if not isinstance(text_id, str) or not re.fullmatch('[0-9a-f]{24}', text_id):
        raise ValueError(f'Invalid parse text_id: {text_id}')


def _decode_metadata(record):
    metadata = json.loads(record) if record else {}
    if not isinstance(metadata, dict):
        raise ValueError('Saved parse metadata must be a JSON object.')
    return metadata


def _metadata_row(line):
    metadata = _decode_metadata(line)
    text_id = metadata.get('text_id')
    _validate_text_id(text_id)
    return text_id, metadata


def parse_metadata_line(metadata):
    return json.dumps(metadata, ensure_ascii=False, allow_nan=False) + '\n'


def write_parse_table(run_folder, rows):
    write_text(Path(run_folder) / PARSE_TABLE, ''.join(parse_metadata_line(row) for row in rows))


def read_parse_checkpoint(checkpoint):
    """Recover the last complete record per text and discard any torn final line."""
    rows = {}
    offset = 0
    checkpoint.seek(0)
    for line in checkpoint:
        if not line.endswith(b'\n'):
            checkpoint.truncate(offset)
            break
        offset += len(line)
        text_id, metadata = _metadata_row(line)
        rows[text_id] = metadata
    return rows


@dataclass(frozen=True)
class SavedParse:
    conllu_path: Path
    conllu_sha256: str
    metadata_text: str
    metadata_sha256: str
    conllu_text: str | None = None

    def validated_metadata(self, text, *, parsing_version=None):
        """Verify the parse belongs to the supplied text and matches its metadata."""
        metadata = _decode_metadata(self.metadata_text)
        if metadata.get('status') != 'parsed':
            raise ValueError(metadata.get('error', 'Parsed text is missing.'))
        if parsing_version is not None and metadata.get('parsing_version') != parsing_version:
            raise ValueError('Parser processing has changed; rerun parse.')
        if (not self.conllu_sha256 or metadata.get('conllu_sha256') != self.conllu_sha256
                or metadata.get('text_sha256') != digest(text)):
            raise ValueError('Parsed text has changed; rerun parse.')
        return metadata


class SavedParses:
    """Index one run's parse table, with a fallback for older sidecar-only runs."""

    def __init__(self, run_folder):
        self.conllus = Path(run_folder) / 'conllus'
        table = self.conllus.parent / PARSE_TABLE
        self._rows = None
        if table.is_file():
            self._rows = {}
            with table.open('rb') as source:
                for number, line in enumerate(source, 1):
                    try:
                        text_id, _ = _metadata_row(line)
                    except ValueError as error:
                        raise ValueError(f'Invalid parse metadata at {table}:{number}: {error}') from error
                    if text_id in self._rows:
                        raise ValueError(f'Duplicate parse text_id {text_id} in {table}.')
                    self._rows[text_id] = line.rstrip(b'\r\n')

    @property
    def has_table(self):
        return self._rows is not None

    def _record(self, text_id):
        _validate_text_id(text_id)
        if self._rows is not None:
            return self._rows.get(text_id)
        sidecar = self.conllus / (text_id + '.json')
        return sidecar.read_bytes() if sidecar.is_file() else None

    def metadata(self, text_id):
        return _decode_metadata(self._record(text_id))

    def read(self, text_id, *, normalize_conllu_newlines=False):
        """Read the parse checksum and retain the metadata text for checker cache keys."""
        record = self._record(text_id)
        conllu_path = self.conllus / (text_id + '.conllu')
        conllu_sha256 = ''
        conllu_text = None
        if conllu_path.is_file():
            # The checker uses the extractor's text checksum. KFA uses the file bytes.
            if normalize_conllu_newlines:
                conllu_text = conllu_path.read_text(encoding='utf-8')
                conllu_sha256 = digest(conllu_text)
            else:
                conllu_sha256 = sha256(conllu_path.read_bytes()).hexdigest()
        metadata_text = record.decode('utf-8').replace('\r\n', '\n').replace('\r', '\n') if record else ''
        metadata_sha256 = sha256(record).hexdigest() if record is not None else ''
        return SavedParse(conllu_path, conllu_sha256, metadata_text, metadata_sha256, conllu_text)
