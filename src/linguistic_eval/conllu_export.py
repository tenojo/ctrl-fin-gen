"""Export metadata-complete copies of saved parses without inference."""

from pathlib import Path
import re

from ._files import digest, read_json, write_json, write_text
from .conllu_metadata import CONLLU_METADATA_VERSION, annotate_conllu
from .saved_parses import SavedParses, write_parse_table


def export_conllu_metadata(input_folder, output_folder, *, progress=None):
    source, output = Path(input_folder).resolve(), Path(output_folder).resolve()
    if not source.is_dir():
        raise ValueError(f'No evaluation folder: {source}')
    if output.exists() or source == output or source in output.parents:
        raise ValueError('Choose a new output folder outside the source evaluations.')
    paths = ([source / 'constraints.json'] if (source / 'constraints.json').is_file()
             else sorted(source.rglob('constraints.json')))
    if not paths:
        raise ValueError('No saved constraints indexes found.')
    indexes = [(path, read_json(path)) for path in paths]

    def documents(path, index):
        parses = SavedParses(path.parent)
        seen = set()
        for entry in index['texts']:
            text_id = entry['text_id']
            if not re.fullmatch('[0-9a-f]{24}', text_id) or text_id in seen:
                raise ValueError('Invalid or duplicate text_id in constraints index.')
            seen.add(text_id)
            parsed = parses.metadata(text_id)
            if not parsed:
                raise ValueError(f'Missing parse metadata for {text_id} in {path.parent}.')
            if parsed.get('status') != 'parsed':
                yield entry, parsed, None, None
                continue
            conllu_path = parses.conllus / (text_id + '.conllu')
            conllu = conllu_path.read_text(encoding='utf-8')
            if (digest(conllu) != parsed.get('conllu_sha256')
                    or digest(entry['text']) != entry['text_sha256']
                    or parsed.get('text_sha256') != entry['text_sha256']):
                raise ValueError(f'Saved parse/source hash mismatch: {conllu_path}')
            annotated = annotate_conllu(conllu, document_id=text_id, source_text=entry['text'])
            yield entry, parsed, conllu, annotated

    # Validate every alignment/hash before creating output. No text is guessed
    # from punctuation-spacing heuristics and no parser environment is started.
    for path, index in indexes:
        for _ in documents(path, index):
            pass
    counts = {'output_folder': str(output), 'generations': len(indexes), 'annotated': 0,
              'sentences': 0, 'retained_parser_errors': 0}
    provenance = []
    for path, index in indexes:
        target = output / path.parent.relative_to(source)
        write_json(target / 'constraints.json', index)
        provenance.append({'source': str(path), 'sha256': digest(path.read_text(encoding='utf-8'))})
        rows = []
        for entry, parsed, conllu, annotated in documents(path, index):
            text_id = entry['text_id']
            parsed = {**parsed, 'text_id': text_id}
            if annotated is None:
                rows.append(parsed)
                counts['retained_parser_errors'] += 1
                continue
            filename = text_id + '.conllu'
            write_text(target / 'conllus' / filename, annotated)
            rows.append({**parsed, 'conllu_sha256': digest(annotated),
                         'conllu_metadata_version': CONLLU_METADATA_VERSION,
                         'metadata_export': {'source_conllu': str(path.parent / 'conllus' / filename),
                                             'source_conllu_sha256': digest(conllu),
                                             'policy': 'align_original_surface_forms_preserve_token_rows_v1'}})
            counts['annotated'] += 1
            counts['sentences'] += sum(line.startswith('# sent_id = ') for line in annotated.splitlines())
        (target / 'conllus').mkdir(exist_ok=True)
        write_parse_table(target, rows)
        if progress:
            progress(f"Added CoNLL-U metadata: {path.parent}; {counts['annotated']} texts saved")
    write_json(output / 'conllu_metadata_export.json', {
        'schema_version': '1.0', 'metadata_version': CONLLU_METADATA_VERSION,
        'source_folder': str(source), 'source_indexes': provenance, **counts})
    return counts
