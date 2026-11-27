"""Batch raw inputs as separate Trankit paragraphs, then restore input boundaries.

The pinned Trankit tokenizer builds examples separately for blank-line-separated
paragraphs. No input is pre-tokenized or joined into another input's paragraph.
Every output sentence/token span is checked before accepting the mapping.
"""

from bisect import bisect_right
from copy import deepcopy

BATCHING_POLICY = 'separate_paragraphs_checked_spans_v1'


def pack_texts(texts):
    if not isinstance(texts, list) or not texts or any(
            not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError('texts must be a nonempty list of nonempty strings.')
    spans, offset = [], 0
    for text in texts:
        spans.append((offset, offset + len(text)))
        offset += len(text) + 2
    return '\n\n'.join(texts), spans


def split_analysis(analysis, texts, tokenization_repairs=()):
    """Return per-input analyses/repairs; reject missing or crossing boundaries."""
    packed, spans = pack_texts(texts)
    if not isinstance(analysis, dict) or analysis.get('text') != packed:
        raise ValueError('Batched parser changed the packed input text.')
    starts = [start for start, _ in spans]
    groups = [[] for _ in texts]
    repairs = [[] for _ in texts]
    sentence_ids, previous_end = {}, 0

    def checked_span(value):
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(type(number) is not int for number in value) or value[0] >= value[1]):
            raise ValueError('Missing or invalid document character span in batch output.')
        return value

    def rebase_token(token, offset, sentence_start, sentence_end):
        if 'dspan' in token:
            begin, end = checked_span(token['dspan'])
            if not sentence_start <= begin < end <= sentence_end:
                raise ValueError('Token span crosses its batch sentence boundary.')
            token['dspan'] = [begin - offset, end - offset]
        for word in token.get('expanded', []):
            rebase_token(word, offset, sentence_start, sentence_end)

    for original in analysis.get('sentences', []):
        begin, end = checked_span(original.get('dspan'))
        owner = bisect_right(starts, begin) - 1
        if (owner < 0 or begin < previous_end or end > spans[owner][1]
                or original.get('id') in sentence_ids):
            raise ValueError('Batch output crosses input boundaries or reorders sentences.')
        if original.get('text') != packed[begin:end]:
            raise ValueError('Batch sentence text disagrees with its character span.')
        previous_end = end
        offset = starts[owner]
        sentence = deepcopy(original)
        sentence['id'] = len(groups[owner]) + 1
        sentence_ids[original['id']] = (owner, sentence['id'])
        sentence['dspan'] = [begin - offset, end - offset]
        for token in sentence['tokens']:
            rebase_token(token, offset, begin, end)
        groups[owner].append(sentence)

    if any(not group for group in groups):
        raise ValueError('Batched parser produced no sentences for an input.')
    for text, group in zip(texts, groups):
        if ''.join(''.join(sentence['text'].split()) for sentence in group) != ''.join(text.split()):
            raise ValueError('Batch sentence spans do not preserve all input characters.')
    for repair in tokenization_repairs:
        if repair['sentence_id'] not in sentence_ids:
            raise ValueError('Cannot map a tokenization repair back to its input.')
        owner, local_id = sentence_ids[repair['sentence_id']]
        repairs[owner].append({**repair, 'sentence_id': local_id})
    parts = [{**{key: value for key, value in analysis.items() if key not in ('text', 'sentences')},
              'text': text, 'sentences': group} for text, group in zip(texts, groups)]
    return parts, repairs
