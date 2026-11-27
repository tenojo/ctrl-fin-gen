# Dependency-tree complexity: evidence and proposed next features

Review date: 11 November 2026. Additional features below are a **research
shortlist**, not silently added KFA columns. The active inventory still has 164
columns. The implemented changes are the two revised Berman-style counts and
the optional FinnSyll backend. Finnish UD mappings below are proposals requiring
manual validation, not replications of English Biber Tagger features.

## What the literature supports

[Biber, Gray & Poonpon (2011)](https://jan.ucc.nau.edu/biber/Biber/Biber_Gray_Poonpon_2011.pdf)
argue against treating syntactic complexity as one scale. Embedded phrases in
noun phrases deserve attention alongside dependent clauses, and structural type
should be separated from grammatical function. Their English developmental
progression is a hypothesis, not an age scale validated for Finnish TCBC.

[Staples, Egbert, Biber & Gray (2016)](https://doi.org/10.1177/0741088316631527)
find contrasting phrasal/clausal development in English university writing,
with discipline and genre affecting the patterns. The publisher abstract was
available; its full feature inventory was not independently verified here.

[Gray, Geluso & Nguyen (2019)](https://doi.org/10.1002/ets2.12280) provide an open
longitudinal study with a detailed annotation appendix. It distinguishes clause
function, finiteness and controlling-word class, plus several kinds of noun
modification. Some distinctions required manual annotation; their operational
definitions are not all parser-label lookups. Rates per words and head-based
ratios also measure different things and should not be conflated.

The recent [Larsson, Biber, Egbert et al. (2026)](https://doi.org/10.1016/j.acorp.2026.100257)
paper, available online 25 October, revisits noun-modifying dependent phrases and
finite clause-level complements. Its abstract supports retaining separate
frequency and across-text co-occurrence perspectives. Only the abstract/indexed
description was accessible, so no exact implementation is attributed to its
unread methods. We retain ordinary KFA rather than introducing a composite score.

## Prioritized shortlist

The detection rules in this table are **our proposed Finnish operationalizations**.
They follow the broad type/function distinctions above without claiming the
same measures or acquisition stages. Export raw counts and denominators with
every eventual rate, and keep nominal and clausal outcomes separate.

| Priority | Candidate | Proposed Finnish UD measurement | Review needed |
| --- | --- | --- | --- |
| High | Clausal structure × function | Separate complement, adverbial and noun-modifying clauses; distinguish finite/nonfinite/unknown using the predicate and its AUX/cop dependents. | Finiteness is not reliably inferred from the lexical head alone, especially copulas. |
| High | Complement controller class | Classify ccomp/xcomp attachments by verbal, adjectival or nominal governor; retain relation subtypes. | Finnish nominal complements and acl attachments need examples; English that/to categories do not transfer literally. |
| High | Attributive modification | amod dependents of common-noun heads, separating participial morphology and pre/post-head position. | Predicative adjectives and adjectival coordination must remain separate. |
| High | Nominal modification | nmod/compound dependents of NOUN heads, separating genitive possessors, other genitives, case-marked phrases and adpositional phrases. | Finnish compounds are often one token; an English noun-premodifier count would miss them. |
| High | Multiple modifiers on one noun | Count heads with >=2 modifiers and modifier-type combinations; retain coordinated members and group counts separately. | Two adjectives, two nominal modifiers, and adjective-plus-clausal-modifier represent different structures. |
| High | Nominal embedding depth | Follow noun-to-noun modifying paths; measure nested phrase depth and number of multiply embedded nominal heads. | Nested modifiers versus modifiers attached in parallel; punctuation and relative-clause boundaries. |
| Medium | Relative/participial modifiers | Contextual acl:relcl and acl rates under noun heads, split by morphology and position. | A participial modifier is not automatically a core lauseenvastike. |
| Medium | Clause embedding depth | Maximum/mean number of subordinating clause edges, with coordination at the same level. | Which nonfinite clauses and copular/elliptical predicates belong in the clause graph. |
| Medium | Phrasal coordination | Separate nominal and adjectival coordination groups from the revised clausal stacking measure. | Shared predicates and ellipsis remain ambiguous in basic UD. |
| Medium | Preposed adverbial clauses | Compare the entire adverbial clause's span with its own matrix clause, including subordinate matrices. | Current PrepAdvcl compares heads with the sentence root; overlapping/discontinuous spans need care. |
| Medium | Nominalization in NP context | Link noun heads to derivational evidence and a vetted lexical resource, then measure their modifiers. | Neither an arbitrary suffix list nor Case=Gen alone identifies nominalization. |
| Supplementary | Direct dependent load | Modifier/argument counts per eligible nominal/clausal head, with a distribution rather than only a mean. | A dependent count is different from phrase word length or the current MLC. |
| Supplementary | Dependency distance | Distances for selected relations, separately from structural embedding. | General dependency-complexity measure, not a specific Biber/Egbert developmental feature. |

The first implementation round should prioritize contextual noun modification,
multiple-modifier patterns and clause type/function, before a large collection
of aggregate depth statistics. These add information that global amod/nmod/POS
proportions do not provide. Common nouns and proper names should initially be
reported separately, given TCBC fiction's character names. Word-normalized rates,
head-normalized ratios and raw counts must have distinct names.

Do not import English developmental stages, T-unit segmentation, wh-relative
rules, or of-phrase categories without Finnish validation. Case morphology is
not a one-to-one substitute for an English prepositional phrase. Likewise,
stacking clauses, coordinating nominal modifiers, and packing several modifiers
into one noun phrase are separate constructions.

## Implemented Berman operationalization

Source: the user-supplied excerpt of [Berman (2018)](https://doi.org/10.1515/9781614514909-013);
chapter identity was checked, and the implementation uses the supplied excerpt,
not an independently read full chapter. `clauses.py` is a new rewrite of the
previous restricted TCBC_tools detectors. Both feature origins are now adjusted.

**NestingOfClauses** counts subordinate clause heads containing at least one
immediately embedded subordinate clause in an abstract clause graph, at any
depth. A relative clause inside an object NP can qualify: intervening word nodes
do not prevent nesting. Several embedded children of one outer clause count as
one nesting-bearing outer clause. A three-level subordinate chain has two such
outer clauses. Coordination by itself adds no subordination level.

**StackingOfClauses** counts maximal coordination groups in subordinate contexts.
Two clauses means the first clausal predicate plus one coordinated predicate;
it does not require two additional conj nodes. Flat and chained coordination
represent one group. Main-clause coordination and coordination inside nominal
phrases are excluded. Nonverbal conjuncts need their own subject/copula; ambiguous
shared-copula adjective coordination is audited and excluded conservatively.
Verbal predicate coordination is included, including nonfinite predicates, so
shared-subject verbal phrase/clause ambiguity remains a validation issue.

The raw counts retain their previous names but have changed definitions. Full
clause-head/parent mappings, intervening paths, detected groups and ambiguous
nonverbal candidates are saved under `clause_structure` in unit audits. Cache
fingerprints and extraction version 2 prevent reuse of old results as new ones.
These are operational approximations to inspect, not claims of validated
automatic annotation of Berman's constructs. Other legacy tree/MLC definitions
remain unchanged.

## Syllable alternatives

[FinnSyll](https://github.com/tsnaomi/finnsyll) explicitly supports Finnish
syllabification, compound segmentation and alternative syllabifications. Its
documented example for vapaus has both two- and three-syllable analyses, so a
single scalar needs a stated choice. [Ikwut-Ukwa et al. (2025)](https://www.lingref.com/cpp/wccfl/42/paper3817.pdf)
used FinnSyll on approximately 15,000 frequent Finnish wordform types, followed
by manual verification. This is useful precedent, not an automatic accuracy
guarantee for children's books or generated Finnish.

`syllables.py` adds an explicit optional FinnSyll backend: compound splitting,
first returned variant for the feature value, per-FORM counts/occurrences, and
full alternative segmentations where variant counts differ. Version, dependency
versions and package/resource hashes enter the cache policy. There is no silent
fallback to the old heuristic. Pure punctuation and numerals contribute zero;
letter components of hyphenated/fused FORMs are measured without guessing POS or
lemmas. Numbers/abbreviations are not expanded into spoken forms.

The legacy counter remains the default for reproducibility; select
`--syllable-engine finnsyll` on **both corpora** for the new backend. The adapter
was tested with the documented API represented by a synthetic engine; FinnSyll
is not installed in the current extraction environment, and no real-package
benchmark or collection-wide syllable pass was launched. Compatibility of its
older dependency stack still needs an environment smoke test before adoption as
the default. Its installation is explicit via `requirements/kfa-syllables.txt`.

Voikko is a useful alternative comparator, but ordinary line-breaking output
should not be treated as phonological syllable counts: [Korpela's distinction](https://www.jkorpela.fi/finnish/Hyphenation.html)
includes boundaries that ordinary hyphenation suppresses. Its [official API](https://github.com/voikko/corevoikko/blob/master/libvoikko/python/libvoikko.py)
provides hyphenation options, but these would need syllable-level validation.
Generic English readability/CMU counters are inappropriate substitutes here.
