"""NEW operationalization of the Berman (2018) excerpt supplied by the user.

Clause edges are not always direct word dependencies: a relative clause inside
an object NP can be embedded in a complement clause. Trace to the nearest clause
ancestor. Coordination adds a clause at the SAME embedding level, not a new
subordination level. This is an explicit Finnish UD approximation, not a Berman
parser or a validated replacement for manual clause annotation.
"""

SUBORDINATE_BASES = {'csubj', 'ccomp', 'xcomp', 'advcl', 'acl'}


def clause_relations(sentence):
    """Return counts plus concrete nesting/stacking matches for one valid tree.

    Nesting counts subordinate clause heads containing at least one immediately
    embedded subordinate clause in the clause graph (intervening NP nodes allowed).
    Stacking counts maximal groups of at least TWO coordinated clausal predicates
    in a subordinate context: the first member plus >=1 conj member. Root-level
    coordination and nominal/adjectival phrase coordination do not count.
    """
    by_id = {token.id: token for token in sentence}
    children = {token.id: [] for token in sentence}
    for token in sentence:
        if token.head:
            children[token.head].append(token.id)
    base = lambda token: token.deprel.split(':')[0]
    heads = {token.id for token in sentence if token.head == 0 or base(token) in SUBORDINATE_BASES}
    ambiguous = []
    # UD does not distinguish verbal phrase coordination from clause coordination
    # perfectly. Verbal predicates are included; nonverbal conjuncts require their
    # OWN subject or copula, avoiding "a large and beautiful house" as two clauses.
    def predicate(token):
        return (token.upos in {'VERB', 'AUX'} or any(
            base(by_id[child]) in {'nsubj', 'csubj', 'cop'} for child in children[token.id]))

    changed = True
    while changed:
        changed = False
        for token in sentence:
            if base(token) == 'conj' and token.head in heads and token.id not in heads:
                if predicate(token):
                    heads.add(token.id)
                    changed = True
    for token in sentence:
        if base(token) == 'conj' and token.head in heads and token.id not in heads:
            ambiguous.append({'token_id': token.id, 'form': token.form, 'upos': token.upos,
                              'head': token.head, 'decision': 'phrase_or_elliptical_predicate_not_counted'})

    parent, paths = {}, {}
    for head in heads:
        current, path = by_id[head].head, []
        while current and current not in heads:
            path.append(current)
            current = by_id[current].head
        parent[head], paths[head] = current or None, path

    def coordination_anchor(head):
        while base(by_id[head]) == 'conj' and by_id[head].head in heads:
            head = by_id[head].head
        return head

    def subordinate_context(head):
        return base(by_id[coordination_anchor(head)]) in SUBORDINATE_BASES

    nesting = []
    for outer in sorted(heads):
        inner = [head for head in sorted(heads) if parent[head] == outer
                 and base(by_id[head]) in SUBORDINATE_BASES]
        if subordinate_context(outer) and inner:
            nesting.append({'outer_head': outer, 'embedded_heads': inner,
                            'intervening_word_paths': {str(head): paths[head] for head in inner}})
    groups = {}
    for head in sorted(heads):
        anchor = coordination_anchor(head)
        groups.setdefault(anchor, []).append(head)
    stacking = [{'anchor': anchor, 'clause_heads': members, 'number_of_clauses': len(members)}
                for anchor, members in sorted(groups.items())
                if len(members) >= 2 and subordinate_context(anchor)]
    return len(nesting), len(stacking), {
        'definition_version': 'berman_excerpt_ud_v1', 'clause_heads': sorted(heads),
        'nearest_clause_parent': {str(head): parent[head] for head in sorted(heads)},
        'nesting_matches': nesting, 'stacking_matches': stacking,
        'ambiguous_nonverbal_conjuncts': ambiguous,
    }
