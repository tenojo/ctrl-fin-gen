"""Small, strict CoNLL-U reader used only by KFA. No parser/model imports."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Token:
    id: int
    form: str
    lemma: str
    upos: str
    feats: frozenset[str]
    head: int
    deprel: str


def read_sentences(text, *, fused_forms='keep'):
    """Yield integer-ID rows; ignore comments, MWT headers and empty nodes.

    Fail on missing tags, broken heads or cycles. FEATS '_' is a valid empty set.
    fused_forms='keep' preserves imported parser rows containing spaces, as the
    legacy code did; extraction records them in its audit. It never invents tags
    for their individual orthographic components.
    """
    if fused_forms not in {'error', 'keep'}:
        raise ValueError('fused_forms must be error or keep.')
    sentence = []
    for line_number, line in enumerate(text.splitlines() + [''], 1):
        if not line.strip():
            if sentence:
                try:
                    validate_sentence(sentence)
                except ValueError as error:
                    raise ValueError(f'Sentence ending at line {line_number}: {error}') from error
                yield sentence
                sentence = []
            continue
        if line.startswith('#'):
            continue
        columns = line.split('\t')
        if len(columns) != 10:
            raise ValueError('Expected ten CoNLL-U columns.')
        token_id, form, lemma, upos, _, feats, head, deprel, _, _ = columns
        if '-' in token_id or '.' in token_id:
            continue
        if not token_id.isdecimal() or not head.isdecimal():
            raise ValueError('KFA requires integer word IDs and HEADs.')
        if not form or (form == '_' and upos not in {'PUNCT', 'SYM'}):
            raise ValueError('Missing FORM.')
        if len(form.split()) != 1 and fused_forms == 'error':
            raise ValueError('Fused FORM; re-parse this document or explicitly choose --fused-forms keep.')
        if upos == '_' or deprel == '_':
            raise ValueError('KFA requires UPOS and DEPREL annotations.')
        entries = frozenset() if feats == '_' else frozenset(feats.split('|'))
        if any('=' not in entry for entry in entries):
            raise ValueError('Invalid FEATS entry.')
        sentence.append(Token(int(token_id), form, lemma, upos, entries, int(head), deprel))


def validate_sentence(sentence):
    by_id = {token.id: token for token in sentence}
    if len(by_id) != len(sentence) or any(token.id < 1 for token in sentence):
        raise ValueError('Duplicate or invalid word IDs within a sentence.')
    roots = [token for token in sentence if token.head == 0]
    if not roots:
        raise ValueError('No HEAD=0 in sentence.')
    for token in sentence:
        visited, current = set(), token.id
        while current:
            if current in visited or current not in by_id:
                raise ValueError('Cyclic or missing dependency HEAD.')
            visited.add(current)
            current = by_id[current].head


def sentence_blocks(sentences, size=None):
    """Non-overlapping blocks, within one document; keep the final short block."""
    if size is None:
        block = list(sentences)
        if block:
            yield 1, block
        return
    if size not in (10, 20):
        raise ValueError('Snippet size must be 10 or 20 sentences.')
    block, start = [], 1
    for number, sentence in enumerate(sentences, 1):
        block.append(sentence)
        if len(block) == size:
            yield start, block
            block, start = [], number + 1
    if block:
        yield start, block
