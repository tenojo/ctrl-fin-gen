# Feature extraction: provenance and review guide

**No TCBC_tools functions are imported at runtime.** The implementation is plain
Python in new KFA files. The labels below distinguish preserved definitions from
changed definitions and new measurements; they do not imply that old pandas
source was copied verbatim. Numeric correctness of code is separate from
linguistic validity of the measurements.

The active `TCBC_tools.MachineLearning.customConlluVectorizer` inventory has 148
columns. This version preserves its 147 non-TTR columns, replaces TTR with MATTR,
adds three POS MATTR columns, nine LV columns, and four Parsebank columns:
**164 columns.** With the legacy syllable counter: **70 ported, 77 adjusted,
17 new**. Selecting FinnSyll changes two more origins: **68 ported, 79 adjusted,
17 new**. Nesting/stacking are now revised detectors; their old restricted
definitions are not carried forward under a “ported” label.

`inventory.py` is the single per-feature catalogue. Run
`python -m linguistic_eval.kfa_main catalog` to see the name, origin, original
function, complete definition, current implementation and `review_required` for
each column. Every corpus/comparison saves that catalogue with its results.

## Common input policy

CoNLL-U blank lines define sentences. Only integer-ID rows enter the analysis;
multiword-token range headers and empty nodes are excluded. Graphs require at
least one HEAD=0, existing heads and no cycles. A HEAD=0/DEPREL=root inconsistency is
retained and explicitly audited; tag counts use DEPREL, tree depth uses HEAD.
If a sentence has multiple HEAD=0 rows, retain its whole unit but mark all six
tree-based measurements missing (depths, nesting, stacking, preposing,
MLC), with the sentence/root IDs in the audit. Do not select one root silently.
MLC is also missing if no root/subordinate DEPREL heads exist. Literal underscore
FORMS tagged PUNCT/SYM are retained; missing lexical FORMs are errors.
Missing POS/dependencies, malformed input or
failed/stale selected generation parses stop extraction. Lemmas are retained in
LV audits but not used for lexical diversity or Parsebank.

`tokens` means all integer-ID rows **including punctuation and symbols**.
`words` means rows whose UPOS is neither PUNCT nor SYM. Sentence snippets contain
10 or 20 non-overlapping sentences, within books, including final short tails.
MATTR windows cross sentence boundaries within a unit, never unit boundaries.

Merged FORMs are governed by `--fused-forms error|keep`, recorded in manifests.
The agreed pilot default is **keep and flag**.
Under `keep`, each original parser row remains one token, even if its FORM has
spaces. This preserves TCBC_tools' unit convention; it does not repair bad tags.
Each affected row, its tags and position appear in the audit, and aggregate
affected-token counts are reported. Multiword headers are a separate CoNLL-U
mechanism and are always ignored. No hidden whitespace splitting is performed.

## Preserved TCBC_tools definitions (70 with legacy syllables)

Original source: `TCBC_tools/FeatureExtraction.py`, coordinated by
`TCBC_tools/MachineLearning.py::customConlluVectorizer`.

| Columns | Original function(s) | Definition retained |
| --- | --- | --- |
| 43 dependency relations | `getDeprelFeaturePerBook` | Exact relation/subtype count divided by all tokens. `acl` excludes `acl:relcl`. |
| 13 UPOS tags | `getPosFeaturePerBook` | Exact POS count divided by all tokens. |
| NOUN/VERB/ADJ_Phrase | `getPosPhraseCounts` | Roots of that POS / all tokens. These do **not** count all phrases of that type. |
| NOUN/VERB/ADJ_Variation_Corrected | `getCorrectedPOSVariation` | Lowercase surface-form types divided by sqrt(2 × tokens of the POS). Zero if POS absent. |
| MLS | `getAvgSentenceLens` | All tokens / sentences, including punctuation. This differs from ordinary words-per-sentence. |
| AvgSylPerSent | `getAverageSyllablesPerSentence` | Sum of legacy syllable heuristic over all token FORMs / sentences. |
| F-K-GradeLevel | `getFleschKincaidGradeLevel` | 0.39 × tokens/sentences + 11.8 × syllables/tokens − 15.59. |
| ColemanLiau | `getColemanLiauIndex` | 0.0588 × 100 × FORM characters/tokens − 0.296 × 100 × sentences/tokens − 15.8. |
| ARI | `getARI` | 4.71 × FORM characters/tokens + 0.5 × tokens/sentences − 21.43. |
| Func2ContWordRatio | `getRatioOfFunctionWords` | (All tokens − content tokens) / content tokens. Content = NOUN, PROPN, ADJ, NUM, VERB. Punctuation contributes to the numerator. Legacy fallback 1.0 when content count is zero. |
| MeanTreeDepth, MaxTreeDepth | `getMeanSyntacticTreeDepth`, `getMaxSyntacticTreeDepth`, `getDepthOfTree` | Sentence maximum root-to-leaf depth in edges, root = 0; mean or maximum across sentences. Punctuation nodes included. |

Subordinate relations are exactly `csubj`, `ccomp`, `xcomp`, `advcl`, `acl`,
`acl:relcl`, `xcomp:ds`, as in the original tree helpers. The syllable heuristic
is ported with its capitalization and diphthong rules; known cases such as `Aie`
remain imperfect. Readability names do not establish validation for Finnish
children's snippets. The code intentionally does not silently repair these
legacy linguistic choices.

## Adjusted TCBC_tools definitions (77 with legacy syllables)

| Columns | Source | Explicit change |
| --- | --- | --- |
| 72 morphological columns | `getFeatsFeaturePerBook` | Match complete FEATS entries, not substrings. `Case=Gen` does not match `Case=Acc,Gen`; `Derivation=Inen` does not match another value containing that text. Divide by all tokens as before. |
| PrepAdvcl | final definition of `getPreposingAdverbialClauses` | Count exact `advcl` heads with token position before the actual sentence root. Remove the old index/sentinel dependence. Still a raw count, with no recursive search for an earlier phrase boundary. |
| MLC | `findMeanLengthOfClause`, `getNonClausalChildrenAmount` | Copy child lists instead of mutating the tree during traversal. For each root/subordinate head, count itself and descendants, stopping before other subordinate heads. Mean of clause lengths. As in the original definition, `conj` is not a separate boundary and punctuation is included. |
| SMOG | `getModifiedSmogIndexForFinnish` | Keep Finnish ≥5-syllable threshold and formula 1.0430 × sqrt(polysyllables in 30 sampled sentences) + 3.1291. Select the first ten, centered middle ten and last ten deterministically. Accept exactly 30 sentences. Below 30, return missing instead of the original artificial zero. |
| NestingOfClauses | `findNestingSubclauses`, rewritten in `clauses.py` | Count subordinate clauses containing an immediately embedded subordinate clause in a clause graph, at any depth; intervening NP nodes are allowed. Count outer clauses with nesting, not all possible ancestor-descendant pairs. |
| StackingOfClauses | `findStackingClauses`, rewritten in `clauses.py` | Count maximal groups of ≥2 coordinated clausal predicates within subordinate contexts; first predicate plus one conj qualifies. Exclude main-clause and nominal phrase coordination; audit ambiguous nonverbal coordination. |

The nesting/stacking changes implement the user-provided Berman (2018) excerpt
as an explicit Finnish UD approximation. Their code is **newly rewritten**, not
a small change to the old direct-root-child checks. See
[COMPLEXITY_REVIEW.md](COMPLEXITY_REVIEW.md) for counting examples, limitations,
research references and the proposed next feature families. Unit audit field
`clause_structure` contains matched heads, clause parents, intervening paths and
coordination groups. These new definitions need manual linguistic validation.

Optional `--syllable-engine finnsyll` also changes AvgSylPerSent and
F-K-GradeLevel to adjusted; SMOG is already adjusted. The formulas/denominators
are retained, while their syllable counts come from FinnSyll. Select the same
backend for both corpora. The old syllable function remains available for
reproducibility. The new adapter is described in the complexity review; its
package/model compatibility has not been smoke-tested in the current environment.

SMOG is consequently **unavailable for every 10/20-sentence TCBC snippet**. It
remains in the inventory for transparency and longer whole-text analyses, but
will be excluded from these KFA comparisons. A longer pooled SMOG or short-text
extrapolation has not been substituted. Subordinate-clause changes have not been
expanded into a new general theory of clausal segmentation.

The active feature lists retain the original removals, including the misspelled
`Cilitic` columns and malformed/composite derivation entries the original code
removed. This implementation does not silently add corrected/new columns under
those old names. Unsupported or newly occurring tags remain visible in raw audit
counters even when they are outside this fixed inventory.

## New code requiring substantive review (17)

**MATTR (4):** overall, NOUN, VERB, ADJ. Lowercase surface FORMs; 30-token windows;
average the type/token ratio of **every overlapping** window. Overall excludes
PUNCT/SYM. POS versions first filter the sequence to that exact UPOS, then slide
over 30 POS tokens (not 30 general tokens). NOUN excludes PROPN; VERB excludes
AUX. Fewer than 30 eligible tokens gives missing, not zero or ordinary TTR.
Corrected variation remains alongside POS MATTR. No lemmatized variants, shorter
fallback windows, or windowed tree-depth features are included.

The POS procedure follows [Kim et al. (2026)](https://doi.org/10.1002/tesq.70154)
for nouns and lexical verbs; ADJ is exploratory. That study does not validate all
these choices for Finnish, nor eliminate short-unit missingness. The original
moving-average approach is [Covington & McFall (2010)](https://doi.org/10.1080/09296171003643098).

**Parsebank (4):** common, rare, OOV and coverage proportions, all divided by
eligible word tokens (PUNCT/SYM excluded). Lookup uses the original case-sensitive
surface FORM in the supplied Zipf resource. Common is **Zipf > 3**; provisional
rare/complex is **Zipf ≤ 3** among matched forms. Missing forms are OOV and never
automatically rare. A missing resource makes all four features missing. The
audit lists each distinct FORM, count, Zipf and classification; raw class counts
also allow calculation of rates conditional on matched words. There is no claim
that low frequency alone establishes linguistic complexity.

**Lauseenvastike (9):** seven core subtype rates, their total, and a separate
participial-acl rate. All are occurrences / sentences. `lauseenvastike.py` is a
**new provisional detector**, based on the user's awk rules and Finnish UD
morphology, with these explicit adjustments:

| Subtype | Required complete FEATS entries |
| --- | --- |
| referative_present | VerbForm=Part, PartForm=Pres, Case=Gen |
| referative_past_active | VerbForm=Part, PartForm=Past, Case=Gen, Voice=Act |
| referative_past_passive | VerbForm=Part, PartForm=Past, Case=Gen, Voice=Pass |
| temporal_simultaneous | VerbForm=Inf, InfForm=2, Case=Ine |
| temporal_anterior | VerbForm=Part, PartForm=Past, Voice=Pass, Case=Par, Number=Sing |
| final | VerbForm=Inf, InfForm=1, Case=Tra, plus Person[psor] |
| modal | VerbForm=Inf, InfForm=2, Case=Ins |

Candidates need UPOS VERB or AUX. Core acceptance also needs `ccomp`, `xcomp` or
`advcl`, including their subtypes. AUX attached by `aux`/`cop` uses its lexical
head's relation; `conj` inherits its governing construction's context. Each
clause anchor is counted at most once per sentence. Participles in `acl` or
`acl:*` contexts are measured separately and excluded from the core total.

Morphology replaces suffix substring checks so variants such as `tulleen` and
`tehdyn` are not missed solely because they lack `neen`/`tun`. Conversely, a
suffix alone is insufficient. Fused/lexicalized forms or mis-tagged constructions
can still produce false positives and false negatives. The rule requiring a
possessive suffix for final constructions and the restrictions on anterior
temporal forms are deliberate conservative choices for review. There is no
extra suffix fallback, semantic disambiguation or trained detector.

`audit.jsonl` retains every morphology candidate, including rejected candidates:
FORM/lemma, tags, token and sentence positions, rule, clause anchor, context,
possessive requirement and acceptance flag. This enables manual precision
inspection; assessing recall also requires reading sentences without detected
candidates. Synthetic checks establish rule behavior, **not linguistic precision
or recall on TCBC/generations**.

Construction terminology: [Kotus](https://kielitoimistonohjepankki.fi/ohje/lauseenvastikkeet/).
Annotation context: [Finnish UD InfForm](https://universaldependencies.org/fi/feat/InfForm.html),
[PartForm](https://universaldependencies.org/fi/feat/PartForm.html),
[cop](https://universaldependencies.org/fi/dep/cop.html),
[xcomp:ds](https://universaldependencies.org/fi/dep/xcomp-ds.html).

## Source snapshot and verification

Source files were inspected read-only at `/home/tenojo/Codings/TCBC_f_a/TCBC_tools`.
Their SHA-256 values at implementation were:

```text
FeatureExtraction.py a52224f42fdc67c3cc4192033c5d4c6fec2fe84138b57411b764a62dc63645a5
MachineLearning.py   a1798429cad965801b47a0982657d26ce1331da1905351caa400f7b7c77236d9
Structure.py         f46aaa867ed13234847e1b7d1ccebd5b1318a7f418dc4b999419d297620ecc32
```

`tests/test_kfa.py` checks hand-computed feature fixtures, exact tags, punctuation,
short-unit missingness, morphology/context rules, the Zipf cutoff, cache reuse
and invalidation, weighted d, missing values, and book resampling against explicit
snippet duplication. The historical numeric audit compared the original
TCBC_tools functions on the same selected rows. Its source revision and rerun
command are recorded in the [validation notes](VALIDATION.md#direct-original-code-audit).
New features are labelled
as having no old counterpart; adjusted features are expected to differ in the
documented cases. Neither test suite substitutes for linguistic validation of
the new LV and POS diversity measurements.
