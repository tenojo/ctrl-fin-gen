"""NEW, provisional lauseenvastike detector: review rules and saved candidates.

This is structured code derived from the user's awk proposal, not TCBC_tools.
No substring/suffix guessing is used. A candidate needs both morphology and
clausal context. Each sentence/token anchor contributes at most one occurrence.
"""

from collections import Counter


# Every required entry must be present as a complete FEATS entry.
RULES = {
    'referative_present': {'VerbForm=Part', 'PartForm=Pres', 'Case=Gen'},
    'referative_past_active': {'VerbForm=Part', 'PartForm=Past', 'Case=Gen', 'Voice=Act'},
    'referative_past_passive': {'VerbForm=Part', 'PartForm=Past', 'Case=Gen', 'Voice=Pass'},
    'temporal_simultaneous': {'VerbForm=Inf', 'InfForm=2', 'Case=Ine'},
    'temporal_anterior': {'VerbForm=Part', 'PartForm=Past', 'Voice=Pass', 'Case=Par', 'Number=Sing'},
    'final': {'VerbForm=Inf', 'InfForm=1', 'Case=Tra'},
    'modal': {'VerbForm=Inf', 'InfForm=2', 'Case=Ins'},
}
CLAUSAL_RELATIONS = {'ccomp', 'xcomp', 'advcl'}  # Subtypes included below.


def clause_context(token, by_id):
    """AUX/cop goes to its lexical head; conj inherits its head's context."""
    current = token
    if token.upos == 'AUX' and token.deprel.split(':')[0] in {'aux', 'cop'}:
        current = by_id.get(token.head, token)
    anchor = current.id
    while current.deprel == 'conj' and current.head in by_id:
        current = by_id[current.head]
    return anchor, current.deprel


def detect(sentences):
    counts, candidates = Counter(), []
    for sentence_number, sentence in enumerate(sentences, 1):
        by_id = {token.id: token for token in sentence}
        seen = set()
        for token in sentence:
            if token.upos not in {'VERB', 'AUX'}:
                continue
            matches = [name for name, required in RULES.items() if required <= token.feats]
            # Participial acl modifiers remain separate from the core LV total.
            anchor, relation = clause_context(token, by_id)
            acl = (relation.split(':')[0] == 'acl' and 'VerbForm=Part' in token.feats)
            if not matches and not acl:
                continue
            rule = matches[0] if matches else 'participial_acl'
            context_ok = relation.split(':')[0] in CLAUSAL_RELATIONS
            possessive_ok = (rule != 'final' or any(
                entry.startswith('Person[psor]=') for entry in token.feats))
            duplicate = anchor in seen
            accepted = bool(matches and context_ok and possessive_ok and not duplicate)
            acl_accepted = bool(acl and not duplicate)
            if accepted:
                counts[rule] += 1
                counts['total'] += 1
                seen.add(anchor)
            if acl_accepted:
                counts['participial_acl'] += 1
                seen.add(anchor)
            candidates.append({
                'sentence_in_unit': sentence_number, 'token_id': token.id,
                'form': token.form, 'lemma': token.lemma, 'upos': token.upos,
                'feats': sorted(token.feats), 'deprel': token.deprel,
                'clause_anchor': anchor, 'context_relation': relation,
                'rule': rule, 'core_accepted': accepted, 'participial_acl': acl,
                'acl_accepted': acl_accepted,
                'decision': ('accepted_core' if accepted else 'accepted_separate_acl' if acl_accepted else
                             'duplicate_anchor' if duplicate else 'missing_possessive_tag' if not possessive_ok else
                             'nonclausal_context'),
                'possessive_requirement_met': possessive_ok,
            })
    return counts, candidates
