"""KFA extraction, separate from the existing deterministic feature_extractor.

Read inventory.feature_catalog() and FEATURE_GUIDE.md before interpreting values.
The legacy definitions intentionally retain punctuation in many denominators.
Brand new measurements: MATTR, POS MATTR, Parsebank, and lauseenvastike.
"""

from collections import Counter
from functools import lru_cache
from itertools import product
from math import sqrt
import string

from .inventory import DEPRELS, MORPH, POS, VARIATION_POS, FEATURE_NAMES
from .lauseenvastike import detect, RULES
from .clauses import clause_relations

WINDOW = 30
SUBORDINATE = {'csubj', 'ccomp', 'xcomp', 'advcl', 'acl', 'acl:relcl', 'xcomp:ds'}
CONTENT = {'NOUN', 'PROPN', 'ADJ', 'NUM', 'VERB'}

# Port of TCBC_tools.FeatureExtraction.countSyllablesFinnish. The capitalization,
# vowel groups, and known edge cases (e.g. Aie) are deliberately preserved.
CONSONANTS = 'bcdfghjklmnpqrstvwxz'
VOWELS = 'aeiouyåäö'
DIPHTHONGS_1 = 'ai ei oi ui yi äi öi ey iy äy öy au eu iu ou aa ee ii oo uu yy ää öö'.split()
DIPHTHONGS_2 = {'ie', 'uo', 'yö'}
SYLL_SET_1 = {a + b for a, b in product(CONSONANTS, VOWELS)}
SYLL_SET_2 = {a + b for a, b in product(VOWELS, VOWELS)} - set(DIPHTHONGS_1) - DIPHTHONGS_2


@lru_cache(maxsize=100_000)
def count_syllables_finnish(word):
    word = str(word).capitalize()
    first_round = ''
    if len(word) > 1 and word[0] not in string.punctuation and not word[0].isnumeric():
        start = 0
        for i in range(1, len(word)):
            if word[i - 1:i + 1] in SYLL_SET_1:
                first_round += word[start:i - 1] + '#'
                start = i - 1
        first_round += word[start:]
    if '#' in first_round:
        count = 0
        for i, part in enumerate(first_round.split('#')):
            if not part:
                continue
            count += 1
            for j in range(1, len(part)):
                bigram = part[j - 1:j + 1]
                if bigram in SYLL_SET_2 or (i != 0 and bigram in DIPHTHONGS_2):
                    count += 1
        return count
    return int(bool(word) and word[0] not in string.punctuation and not word[0].isnumeric())


def mattr(forms, window=WINDOW):
    """NEW: all overlapping windows; no short-text TTR fallback. O(tokens)."""
    if len(forms) < window:
        return None
    counts = Counter(forms[:window])
    type_sum = len(counts)
    for i in range(window, len(forms)):
        outgoing = forms[i - window]
        counts[outgoing] -= 1
        if counts[outgoing] == 0:
            del counts[outgoing]
        counts[forms[i]] += 1
        type_sum += len(counts)
    return type_sum / (window * (len(forms) - window + 1))


def tree_measurements(sentence):
    """Legacy lengths/depths, plus revised Berman-style clause dependencies."""
    by_id = {token.id: token for token in sentence}
    children = {token.id: [] for token in sentence}
    root = next(token.id for token in sentence if token.head == 0)
    for token in sentence:
        if token.head:
            children[token.head].append(token.id)
    depth, stack = 0, [(root, 0)]
    while stack:
        node, level = stack.pop()
        depth = max(depth, level)
        stack.extend((child, level + 1) for child in children[node])
    nesting, stacking, clause_audit = clause_relations(sentence)
    lengths = []
    for token in sentence:
        if token.deprel not in SUBORDINATE | {'root'}:
            continue
        size, stack = 1, list(children[token.id])
        while stack:
            child = stack.pop()
            if by_id[child].deprel in SUBORDINATE:
                continue
            size += 1
            stack.extend(children[child])
        lengths.append(size)
    preposed = sum(token.deprel == 'advcl' and token.id < root for token in sentence)
    return depth, nesting, stacking, lengths, preposed, clause_audit


def extract_features(sentences, zipfs=None, *, syllable_counter=None):
    """Return (feature values, audit intermediates) for one snippet/document.

    zipfs maps original, case-sensitive FORMs to Zipf values; missing keys are
    OOV. None explicitly means no resource, making all Parsebank features null.
    """
    tokens = [token for sentence in sentences for token in sentence]
    if not tokens:
        raise ValueError('Cannot extract an empty unit.')
    n, s = len(tokens), len(sentences)
    words = [token for token in tokens if token.upos not in {'PUNCT', 'SYM'}]
    deps = Counter(token.deprel for token in tokens)
    morph = Counter(entry for token in tokens for entry in token.feats)
    pos = Counter(token.upos for token in tokens)
    root_pos = Counter(token.upos for token in tokens if token.deprel == 'root')
    values = {name: deps[name] / n for name in DEPRELS}
    values.update({name: morph[name] / n for name in MORPH})
    values.update({name: pos[name] / n for name in POS})
    missing = {}
    pos_details = {}
    for tag in VARIATION_POS:
        forms = [token.form.lower() for token in tokens if token.upos == tag]
        types = len(set(forms))
        values[tag + '_Phrase'] = root_pos[tag] / n
        values[tag + '_Variation_Corrected'] = types / sqrt(2 * len(forms)) if forms else 0.0
        values[tag + '_MATTR'] = mattr(forms)
        pos_details[tag] = {'tokens': len(forms), 'types': types, 'mattr_windows': max(0, len(forms) - WINDOW + 1)}
        if len(forms) < WINDOW:
            missing[tag + '_MATTR'] = f'Fewer than {WINDOW} {tag} tokens.'
    values['MATTR'] = mattr([token.form.lower() for token in words])
    if len(words) < WINDOW:
        missing['MATTR'] = f'Fewer than {WINDOW} word tokens.'
    counter = count_syllables_finnish if syllable_counter is None else syllable_counter
    syllables_by_sentence = [[counter(token.form) for token in sentence] for sentence in sentences]
    syllables = sum(map(sum, syllables_by_sentence))
    characters = sum(len(token.form) for token in tokens)
    values.update(MLS=n / s, AvgSylPerSent=syllables / s,
                  **{'F-K-GradeLevel': 0.39 * n / s + 11.8 * syllables / n - 15.59},
                  ColemanLiau=0.0588 * characters / n * 100 - 0.296 * s / n * 100 - 15.8,
                  ARI=4.71 * characters / n + 0.5 * n / s - 21.43)
    # ADJUSTED: deterministic 30-sentence sample, unavailable on 10/20 snippets.
    sample = [] if s < 30 else [*range(10), *range((s - 10) // 2, (s - 10) // 2 + 10), *range(s - 10, s)]
    polysyllables = sum(value >= 5 for i in sample for value in syllables_by_sentence[i])
    values['SMOG'] = 1.0430 * sqrt(polysyllables) + 3.1291 if sample else None
    if not sample:
        missing['SMOG'] = 'Fewer than 30 sentences; legacy zero is not used.'
    content = sum(pos[tag] for tag in CONTENT)
    values['Func2ContWordRatio'] = (n - content) / content if content else 1.0
    invalid_trees = [{'sentence_in_unit': i, 'roots': [token.id for token in sentence if token.head == 0]}
                     for i, sentence in enumerate(sentences, 1) if sum(token.head == 0 for token in sentence) != 1]
    trees = [] if invalid_trees else [tree_measurements(sentence) for sentence in sentences]
    depths = [row[0] for row in trees]
    clause_lengths = [length for row in trees for length in row[3]]
    if invalid_trees:
        for name in ('MeanTreeDepth', 'MaxTreeDepth', 'NestingOfClauses', 'StackingOfClauses', 'PrepAdvcl', 'MLC'):
            values[name] = None
            missing[name] = 'Multiple HEAD=0 rows in a sentence; see invalid_tree_sentences. Unit retained for other features.'
    else:
        values.update(MeanTreeDepth=sum(depths) / s, MaxTreeDepth=max(depths),
                      NestingOfClauses=sum(row[1] for row in trees),
                      StackingOfClauses=sum(row[2] for row in trees),
                      PrepAdvcl=sum(row[4] for row in trees),
                      MLC=sum(clause_lengths) / len(clause_lengths) if clause_lengths else None)
    if not invalid_trees and not clause_lengths:
        missing['MLC'] = 'No root/subordinate DEPREL heads; inspect HEAD=0 / root tag mismatches.'
    lv, candidates = detect(sentences)
    for name in ['total', *RULES, 'participial_acl']:
        values['LV_' + name] = lv[name] / s
    frequency = {'common': 0, 'rare': 0, 'oov': 0, 'matched': 0}
    frequency_forms = []
    if zipfs is not None:
        for form, count in Counter(token.form for token in words).items():
            zipf = zipfs.get(form)
            if zipf is None:
                frequency['oov'] += count
                category = 'oov'
            else:
                frequency['matched'] += count
                category = 'common' if zipf > 3 else 'rare'
                frequency[category] += count
            frequency_forms.append({'form': form, 'count': count, 'zipf': zipf, 'category': category})
    for name, key in [('common', 'common'), ('rare', 'rare'), ('oov', 'oov'), ('coverage', 'matched')]:
        feature = 'Parsebank_' + name
        values[feature] = frequency[key] / len(words) if zipfs is not None and words else None
        if values[feature] is None:
            missing[feature] = 'No Parsebank resource supplied.' if zipfs is None else 'No word tokens.'
    assert set(values) == set(FEATURE_NAMES), 'Inventory/extractor disagree.'
    fused = [{'sentence_in_unit': i, 'token_id': token.id, 'form': token.form,
              'upos': token.upos, 'deprel': token.deprel, 'feats': sorted(token.feats)}
             for i, sentence in enumerate(sentences, 1) for token in sentence if len(token.form.split()) != 1]
    root_mismatches = [{'sentence_in_unit': i, 'token_id': token.id, 'form': token.form,
                        'head': token.head, 'deprel': token.deprel}
                       for i, sentence in enumerate(sentences, 1) for token in sentence
                       if (token.head == 0) != (token.deprel == 'root')]
    audit = {
        'tokens': n, 'words': len(words), 'sentences': s,
        'fused_tokens': len(fused), 'fused_form_rows': fused,
        'units_with_fused_forms': int(bool(fused)),
        'root_tag_mismatches': len(root_mismatches), 'root_tag_mismatch_rows': root_mismatches,
        'units_with_root_tag_mismatches': int(bool(root_mismatches)),
        'multiple_root_sentences': len(invalid_trees), 'invalid_tree_sentences': invalid_trees,
        'units_with_multiple_roots': int(bool(invalid_trees)),
        'quality_flags': [name for name, present in (
            ('fused_forms', fused), ('root_tag_mismatch', root_mismatches),
            ('multiple_roots_tree_metrics_missing', invalid_trees)) if present],
        'deprel_counts': dict(deps), 'morph_counts': dict(morph), 'upos_counts': dict(pos),
        'root_pos_counts': dict(root_pos), 'syllables': syllables, 'characters': characters,
        'content_tokens': content, 'pos_variation': pos_details,
        'mattr_windows': max(0, len(words) - WINDOW + 1),
        'tree_depths': depths, 'clause_lengths': clause_lengths,
        'clause_structure': [dict(sentence_in_unit=i, **row[5]) for i, row in enumerate(trees, 1)],
        'syllable_engine': 'legacy_TCBC_tools' if syllable_counter is None else syllable_counter.provenance['engine'],
        'syllable_counts': [{'form': form, 'occurrences': occurrences, 'count': counter(form)}
                            for form, occurrences in Counter(token.form for token in tokens).items()],
        'syllable_variants': ([{'form': form, **syllable_counter.measure(form)}
                               for form in sorted({token.form for token in tokens})
                               if syllable_counter.measure(form)['minimum_variant_count']
                               != syllable_counter.measure(form)['maximum_variant_count']]
                              if syllable_counter is not None else None),
        'smog_sentence_indices_in_unit': [i + 1 for i in sample],
        'smog_polysyllables': polysyllables if sample else None,
        'lv_counts': dict(lv), 'lv_candidates': candidates,
        'parsebank_counts': frequency if zipfs is not None else None,
        'parsebank_wordforms': frequency_forms if zipfs is not None else None,
        'missing_values': missing,
    }
    return values, audit
