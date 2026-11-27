"""Sentence comments and document IDs without changing linguistic annotations."""

import re

CONLLU_METADATA_VERSION = '1'


class MissingSentenceText(ValueError):
    """Metadata requires source alignment because sentence comments are absent."""


def _sentences(conllu):
    blocks, block = [], []
    for line in conllu.splitlines() + ['']:
        if line.strip():
            block.append(line)
        elif block:
            if not any(not item.startswith('#') for item in block):
                raise ValueError('CoNLL-U has a comment block without tokens.')
            blocks.append(block)
            block = []
    if not blocks:
        raise ValueError('CoNLL-U contains no sentences.')
    return blocks


def _surface_forms(block):
    covered = 0
    for line in block:
        if line.startswith('#'):
            continue
        row = line.split('\t')
        if len(row) != 10:
            raise ValueError('Expected ten tab-separated CoNLL-U columns.')
        key, form = row[:2]
        if not form:
            raise ValueError('CoNLL-U has an empty FORM.')
        if re.fullmatch(r'\d+\.\d+', key):
            continue  # Empty nodes do not occur in the surface text.
        if re.fullmatch(r'\d+-\d+', key):
            begin, covered = map(int, key.split('-'))
            if begin >= covered:
                raise ValueError('Invalid multiword-token range.')
            yield form
        elif key.isdecimal() and int(key) > 0:
            if int(key) > covered:
                yield form
        else:
            raise ValueError('Invalid CoNLL-U token ID.')


def _source_sentences(blocks, source_text):
    cursor, sentences = 0, []
    for number, block in enumerate(blocks, 1):
        start = None
        for form in _surface_forms(block):
            at = source_text.find(form, cursor)
            if at < 0 or source_text[cursor:at].strip():
                raise ValueError(f'Cannot align sentence {number} token {form!r} with the saved source text.')
            if start is None:
                start = at
            cursor = at + len(form)
        if start is None:
            raise ValueError(f'Sentence {number} has no surface tokens.')
        sentences.append(source_text[start:cursor])
    if source_text[cursor:].strip():
        raise ValueError('CoNLL-U does not cover the complete saved source text.')
    return sentences


def annotate_conllu(conllu, *, document_id, source_text=None):
    """Add canonical comments; preserve every token row and other comments.

    Use original source text to recover spacing and punctuation. Expanded MWT
    children and empty nodes are excluded from surface alignment. Without source
    text, require existing # text comments (e.g. a native worker result).
    """
    if not isinstance(document_id, str) or not document_id or any(c.isspace() for c in document_id):
        raise ValueError('document_id must be a nonempty string without whitespace.')
    blocks = _sentences(conllu)
    if source_text is not None:
        if not isinstance(source_text, str):
            raise ValueError('source_text must be a string.')
        texts = _source_sentences(blocks, source_text)
    else:
        texts = []
        for block in blocks:
            values = [line.split('=', 1)[1].lstrip() for line in block
                      if line.startswith('#') and line.split('=', 1)[0].strip() == '# text' and '=' in line]
            if len(values) != 1:
                raise MissingSentenceText('Supply original source text to add missing sentence text comments.')
            texts.append(values[0])
    output = []
    for number, (block, text) in enumerate(zip(blocks, texts), 1):
        text = text.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')
        comments = [line for line in block if line.startswith('#')
                    and line.split('=', 1)[0].strip() not in ('# sent_id', '# text', '# newdoc id')]
        rows = [line for line in block if not line.startswith('#')]
        header = [f'# newdoc id = {document_id}'] if number == 1 else []
        header += [f'# sent_id = {document_id}-{number:04d}', f'# text = {text}']
        output.append('\n'.join(header + comments + rows))
    return '\n\n'.join(output) + '\n\n'
