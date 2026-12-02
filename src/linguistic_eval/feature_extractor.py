"""Extract strict lemma/UD counts and character-based lengths from CoNLL-U."""

from collections import Counter
from pathlib import Path

from ._files import digest, read_json, read_jsonl, write_json, write_jsonl
from .generation_sets import evaluation_folders, require_complete, validate_evaluation

EXTRACTOR_VERSION = '2'
MEASUREMENTS_FILE = 'measurements.jsonl'
POLICIES = {
    'matching': 'exact_case_sensitive', 'lemmas': 'remove_#_only',
    'words': 'whitespace_separated_FORMS_excluding_PUNCT_and_SYM',
    'word_length': 'Unicode_characters', 'proportion_denominator': 'all_integer_ID_rows',
}


def extract_features(conllu: str):
    """Measure a document; ignore MWT headers/empty nodes and retain exact tags.

    Sentence boundaries are blank lines. FEATS '_' means no morphological tags,
    whereas absent lemmas/POS/deprels make their respective checks unavailable.
    """
    counts = {group: Counter() for group in (
        'vocabulary_constraints', 'linguistic_constraints',
        'syntax_tree_constraints', 'part_of_speech_constraints',
    )}
    missing, unreliable = Counter(), Counter()
    words, token_count, sentences, in_sentence = [], 0, 0, False
    for line in conllu.splitlines() + ['']:
        if not line.strip():
            sentences += int(in_sentence)
            in_sentence = False
            continue
        if line.startswith('#'):
            continue
        columns = line.split('\t')
        if len(columns) != 10:
            raise ValueError('Expected ten tab-separated CoNLL-U columns.')
        token_id, form, lemma, upos, _, feats, head, deprel, _, _ = columns
        if '-' in token_id or '.' in token_id:
            continue
        if not token_id.isdecimal() or int(token_id) < 1 or not form or form == '_':
            raise ValueError('Invalid CoNLL-U word ID or FORM.')
        in_sentence, token_count = True, token_count + 1
        if len(form.split()) > 1:
            # Imported/old CoNLL-U may still contain a merged word row. Its
            # orthographic lengths are measurable; its linguistic labels aren't
            # reliable measurements for the component words. Never guess lemmas.
            unreliable.update(counts.keys())
        for group, value in (
            ('vocabulary_constraints', lemma.replace('#', '')),
            ('part_of_speech_constraints', upos), ('syntax_tree_constraints', deprel),
        ):
            if value and value != '_':
                counts[group][value] += 1
            else:
                missing[group] += 1
        if feats != '_':
            for feature in feats.split('|'):
                if '=' not in feature:
                    raise ValueError(f'Invalid morphological feature: {feature}')
                counts['linguistic_constraints'][feature] += 1
        if upos not in ('PUNCT', 'SYM'):
            words.extend(form.split())
        if head == '0' and deprel == 'root' and upos in ('NOUN', 'VERB', 'ADJ'):
            counts['part_of_speech_constraints'][upos + '_headed_phrase'] += 1
    if not token_count:
        raise ValueError('CoNLL-U contains no word rows.')
    return {
        **{group: dict(value) for group, value in counts.items()},
        'length_constraints': {'number_of_words': len(words), 'number_of_sentences': sentences,
                               'max_word_length': max(map(len, words), default=0)},
        'word_lengths': {word: len(word) for word in words},
        'token_count': token_count, 'missing_annotations': dict(missing),
        'unreliable_annotations': dict(unreliable),
    }


class SavedMeasurements:
    """Reuse successful deterministic measurements from a table or legacy files."""

    def __init__(self, path, *, legacy_folder=None):
        self.legacy_folder = Path(legacy_folder) if legacy_folder is not None else None
        self.rows = {}
        if path is not None and Path(path).is_file():
            try:
                rows = read_jsonl(path)
                by_id = {row['text_id']: row for row in rows}
                if len(by_id) == len(rows):
                    self.rows = by_id
            except (OSError, ValueError, KeyError, TypeError):
                pass  # The table is a cache, so it can be rebuilt from CoNLL-U.

    def reusable(self, text_id, conllu_sha256):
        row = self.rows.get(text_id)
        if _same_measurement(row, conllu_sha256):
            return row
        if self.legacy_folder is not None:
            path = self.legacy_folder / (text_id + '.json')
            if path.is_file():
                try:
                    row = read_json(path)
                except (OSError, ValueError):
                    return None
                if _same_measurement(row, conllu_sha256):
                    return {**row, 'text_id': text_id}
        return None


def _same_measurement(row, conllu_sha256):
    return (isinstance(row, dict) and row.get('status') == 'extracted'
            and row.get('conllu_sha256') == conllu_sha256
            and row.get('extractor_version') == EXTRACTOR_VERSION
            and isinstance(row.get('features'), dict))


def measure_conllu(text_id, conllu, conllu_sha256):
    """Record counts for one document, or explain why measurement failed."""
    result = {'text_id': text_id, 'conllu_sha256': conllu_sha256,
              'extractor_version': EXTRACTOR_VERSION, 'policies': POLICIES}
    try:
        result.update(status='extracted', features=extract_features(conllu))
    except ValueError as error:
        result.update(status='error', error=str(error))
    return result


def extract_folder(input_folder, output_folder=None, *, only_new=False, allow_incomplete=False):
    """Extract one CoNLL-U folder, logical generation, or experiment evaluation root."""
    folder = Path(input_folder).resolve()
    if not folder.is_dir():
        raise ValueError(f'No CoNLL-U folder: {folder}')
    generations = evaluation_folders(folder)
    if generations:
        if generations == [folder]:
            require_complete(read_json(folder / 'constraints.json'), allow_incomplete=allow_incomplete)
            return extract_folder(folder / 'conllus', output_folder, only_new=only_new,
                                  allow_incomplete=allow_incomplete)
        for generation in generations:
            require_complete(read_json(generation / 'constraints.json'), allow_incomplete=allow_incomplete)
        results = [extract_folder(generation, Path(output_folder) / generation.name if output_folder else None,
                                  only_new=only_new, allow_incomplete=allow_incomplete) for generation in generations]
        return {'output_folder': str(output_folder or folder), 'generations': results,
                **{key: sum(item[key] for item in results) for key in ('extracted', 'reused', 'errors')}}
    index_path = folder.parent / 'constraints.json'
    index = read_json(index_path) if index_path.exists() else None
    if index:
        canonical = evaluation_folders(folder.parent)
        if canonical != [folder.parent]:
            return extract_folder(canonical[0], output_folder, only_new=only_new,
                                  allow_incomplete=allow_incomplete)
        validate_evaluation(index, allow_incomplete=allow_incomplete)
    legacy = folder.parent / 'feature_analysis'
    output = folder.parent if index else legacy
    if output_folder is not None:
        output = Path(output_folder).resolve()
    if output == folder:
        raise ValueError('Feature output must be separate from the CoNLL-U folder.')
    output.mkdir(parents=True, exist_ok=True)
    table = output / MEASUREMENTS_FILE if index else None
    legacy_cache = legacy if index and output_folder is None else output
    cache = SavedMeasurements(table, legacy_folder=legacy_cache) if only_new else None
    rows = []
    counts = {'output_folder': str(output), 'extracted': 0, 'reused': 0, 'errors': 0}
    paths = ([folder / (entry['text_id'] + '.conllu') for entry in index['texts']] if index
             else sorted(folder.glob('*.conllu')))
    for path in paths:
        if not path.exists():
            continue  # Recorded parser failures are reported by the check stage.
        text = path.read_text(encoding='utf-8')
        fingerprint = digest(text)
        cached = cache.reusable(path.stem, fingerprint) if cache is not None else None
        if cached is not None:
            result = cached
            counts['reused'] += 1
        else:
            result = measure_conllu(path.stem, text, fingerprint)
            counts['extracted' if result['status'] == 'extracted' else 'errors'] += 1
        if table is not None:
            rows.append(result)
        elif cached is None:
            write_json(output / (path.stem + '.json'), result)
    if table is not None:
        write_jsonl(table, rows)
    return counts
