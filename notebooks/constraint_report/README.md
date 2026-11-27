# Constraint-satisfaction notebook support

Everything specific to [`../constraint_satisfaction.ipynb`](../constraint_satisfaction.ipynb)
is here. Nothing in this directory submits requests, loads a language/parser
model, writes caches, or exports analysis files. It reads saved selected
completions and parses. Reusable deterministic checks and KFA feature definitions
remain in `src/linguistic_eval/`; notebook UI and analysis do not.

## Find the code

| File | Edit here to change |
| --- | --- |
| `dashboard.py` | The six report sections, selectors, local calculation buttons and result caches |
| `plots.py` | Figure layouts, labels, GLUE colours, interval plots, single-render widget handling |
| `summaries.py` | Success denominators, failure families, requested feature/triplet grouping, occurrence groups |
| `models.py` | Logistic random-intercept fitting, categorical terms, model tests/contrasts, exposure-offset NB2 fitting |
| `correlations.py` | Conditional Spearman tests, verified permutation blocks, bootstrap intervals, BH/BY correction |
| `kfa.py` | Generated-setting comparisons against same-length l0_f0, joint/independent prompt bootstrap |
| `feature_links.py` | Approved linguistic links, four colours, request exposure, lexical POS loading and category filtering; no contrast links |
| `data.py` | Read-only evaluation loading, frozen provenance checks, full KFA extraction in memory, supporting summaries |
| `legacy_views.py` | Earlier dependency-free HTML/SVG views, including the original GLUE implementation |

The former `linguistic_eval.constraint_reporting`, `constraint_plots` and
`report_views` modules have been moved here, without compatibility wrappers in
the production package. Tests import this directory directly through
`notebooks.constraint_report`.

## Run and edit

Use the `ctrl` conda kernel. The optional environment requirements are in
[`../../requirements/notebooks.txt`](../../requirements/notebooks.txt).
SciPy is used for statistical calculations; it is not a generation/parser dependency.
After editing a helper or the configuration cell, **Restart Kernel → Run All**.
The notebook adds the project root and `src/` to its import path so it works when
opened from either the repository root or `notebooks/`.

`ENABLE_KFA=True` calculates the full inventory from saved CoNLL-U in memory.
It does not call the KFA extraction CLI or write caches. This takes longer than
basic-rate loading. No Parsebank resource is downloaded: those columns remain
missing when a resource is not supplied. SMOG, short POS MATTR and other
unavailable measurements retain missing values and exclusion reasons.

Run All draws descriptive plots. Model fits, KFA bootstrap intervals and complete
correlation test families run only when their labelled buttons are clicked.
Presence/frequency views calculate descriptive intervals locally; figure
switches reuse those summaries. Bootstrap draws and permutations use configured
seeds. The seed and repetitions are included with the detailed results.

## The six estimands

1. **Success:** passes / assessable requesting texts. A family passes only if all
   its requested checks pass. Overall requires every applicable constraint.
   Absent controls are not applicable, not 100%. Unknown analyses remain separate.
   `confirmed_pct_of_planned` also reports known passes / planned requests,
   including missing completions in that denominator. Wilson intervals concern
   observed assessable rates, not uncertainty about missing results.
2. **Control effects:** observed overall success by lemma count, with feature-count
   lines and separate requested-length panels. The optional model uses categorical
   L × F × S, allowing nonlinearity and interactions. Repeated observations use
   the verified lemma/theme assignment as a random-intercept cluster.
3. **Feature difficulty:** failure of the requested morphosyntax alone, grouped by
   a single feature or an unordered triplet. Triplets fail if any component fails.
   Lemma and sentence-count failures do not affect this outcome. Actual group n
   is shown; stratifying item occurrence targets does not imply equal triplet n.
4. **Occurrence:** three disjoint groups: F=0; F=k without the feature; F=k with
   the feature (k is 1 or 3). Presence is count > 0. Frequency is mean per-text
   count / all integer-ID tokens × 100, including punctuation. Descriptive mean
   intervals resample within each single-prompt group. Model inference accounts
   for shared prompts across groups/lengths. Missing detector values are not zero.
5. **KFA:** per-text pooled-SD Cohen's d, controlled setting minus l0_f0 with the
   same requested length. The core KFA formula is reused. Shared prompts are
   resampled together; unmatched prompts independently within each group. Both
   generated samples vary. These are not reference-book intervals. Top 20 means
   largest absolute observed d, not 20 significant discoveries; intervals are
   pointwise, exploratory and not selection-adjusted. The approved four-category
   linguistic mapping colours exact/direct/likely/unmapped features. Category
   filters apply before top-20 ranking, without changing statistics or samples.
6. **Correlation:** Spearman on all valid per-text pairs in a conditional stratum.
   L varies at fixed F/S; F varies at fixed L/S. Individual feature inclusion is
   a binary indicator at fixed L/F/S (F=1 or 3). No arbitrary numeric coding of
   nominal feature/triplet identities is used. The primary population is all
   assessable outputs, not just successful generations.

## Inference details and limits

The binary model in `models.py` maximizes the integrated normal random-intercept
log likelihood using nonadaptive Gauss–Hermite quadrature (default 20 nodes).
`binary_objective` exposes the objective and analytic gradient for verification.
The observed-information covariance is calculated by central differences of the
analytic score. Population-average probabilities integrate over the random
intercept; percentage-point contrast intervals use the delta method. Control
likelihood-ratio tests remove all terms involving that control, preserving model
hierarchy. The three control tests receive BH/BY adjustments as a family.
Fixed-effect boundary estimates, separation, failed optimization or singular
information suppress Wald inference. A random-variance boundary is reported and
uses the fixed-effect information block. A plot with all passes can still have a
Wilson interval when an unpenalized logistic coefficient is not estimable.
Feature difficulty uses feature/combination identity plus lemma count and length.

Frequency models use NB2 with `Var(Y)=mu + alpha*mu²` and log(token count) offset.
They estimate rates, not raw count changes due merely to more tokens. The
covariance is a finite-sample-corrected prompt-cluster sandwich. A lower dispersion
boundary approximates the Poisson limit and is flagged. Occurrence-model FDR
covers all estimable group contrasts across the five controlled features for the
selected measure, feature-count condition, lemma setting and run. Fits adjust for
requested length; group effects are common on the logit/log-rate scale.

Correlation permutation inference requires exchangeability under the null.
With repeated prompt IDs, the predictor is shuffled **within each prompt**;
independent singleton prompts permit global shuffling. Unknown IDs or a predictor
constant within all repeated prompts produce a descriptive rho without a p-value.
Incomplete blocks remain and their sizes are recorded. Rho is calculated before
jitter or display sampling. Bootstrap intervals resample whole prompt clusters
and rerank each sample. Missing values are excluded separately for each outcome.

Count-family FDR covers both count predictors × configured outcomes × all
conditional settings in the selected run. Inclusion-family FDR covers all five
inclusion indicators × outcomes × all relevant L/F/S settings. Constant or
undefined tests remain in the results but are excluded from the correction's m.
BH uses the usual independence/positive-dependence conditions; BY is also shown
as a conservative correction allowing arbitrary dependence. Adjusted p-values
belong to this **defined family**, not only the currently selected figure.
Monte Carlo p-values are `(extreme + 1)/(repetitions + 1)`, never zero. Increase
permutations if their minimum attainable value limits a multiple-testing tail.
A statistically significant but small correlation should still be read as small.

No bootstrap or model automatically validates the Finnish tagger/detectors,
exchangeability, random-intercept specification or generalization beyond the
sampled pools and generation protocol. Model intervals are approximate and
pointwise. These design assumptions remain part of interpretation.

## Inspect results without exporting

The notebook's `report` object retains:

- `dataset`, `records`, `coverage`: frozen provenance, annotations and failures.
- `summaries[0]`, `summaries[SENTENCE_TOLERANCE]`: family and overall rates,
  intervals, unknown counts, and confirmed/planned rates.
- `occurrences[1]`, `occurrences[3]`: presence/frequency, actual n and intervals
  after each request count has been viewed.
- `model_results`: model diagnostics, control tests, all contrasts, occurrence
  families and available feature-difficulty fits, keyed by selection.
- `kfa_cache`: complete unfiltered KFA effects, exclusions, link metadata,
  bootstrap counts and audit for every viewed comparison; the interval button
  replaces that selection's cached result with its bootstrap-enriched version.
- `lemma_pos`, `lemma_pos_provenance`: normalized intended lexical classes and
  the explicitly configured CSV path/hash; no POS is inferred from generated texts.
- `correlation_cache`: complete count/inclusion test families, raw p, BH/BY
  adjusted p, stratum, seed, repetitions, n, missingness and permutation scheme.
- `interval_cache`: selected correlation intervals and valid bootstrap counts.
- `selectors` and `panels`: the named widgets and their current output state.

Detailed supporting tables are at the bottom of the notebook. Automatic exports
remain deferred. The notebook source is saved with cleared outputs/widget state.

## KFA linguistic links and category filters

The mapping is a small, editable `RULES` dictionary in `feature_links.py`.
It uses the approved grammatical/annotation properties, not observed correlations
or effect directions. Version `1.0-no-contrasts` contains **no contrast links**.
For example, inessive does not classify the other cases as linked, and a present
participle does not classify other participle values or `Tense=Pres` as linked.
Subject-case companions under `nsubj` remain: those are approved constructional
links, not rules opposing one case to another.

| Requested control | Red: exact | Orange: direct | Green: likely/construction-dependent |
| --- | --- | --- | --- |
| Relative pronoun | PronType=Rel | PRON | acl:relcl, PUNCT, VerbForm=Fin |
| Present participle | PartForm=Pres | VerbForm=Part | VERB/AUX as alternative carriers, acl, LV_participial_acl |
| Inessive | Case=Ine | — | NOUN, obl, nmod |
| Nominal subject | nsubj | — | NOUN/PROPN/PRON as alternative heads; Case=Nom and construction-dependent Case=Par/Gen |
| Subordinating conjunction | SCONJ | mark as the canonical immediate role | advcl, ccomp, PUNCT, VerbForm=Fin |

Each rule retains its explanation, conditions and source. Green is a qualitative
linguistic expectation, not an estimated probability or a guaranteed increase.
Blue means **no predefined link**, not proof of independence. The separate
`root`/`MLS` mathematical-dependence note uses a dagger and does not assign a
request-link category. No transitive rule propagation or automatic colouring of
all derived readability/diversity measures is performed.

The optional `LEMMA_POS_SOURCE` points to the curated semicolon-separated CSV.
Only normalized `lemma`, intended `upos`, and optional `selected` are used.
Compound markers are removed and Unicode/case is normalized for lookup. A
single recorded lexical class is a direct link in the intended sense; multiple
recorded classes (duplicate rows or pipe/comma-separated UPOS) are likely links.
These entries describe the curated lexical reading, not universal absence of
homonymy. The original `Word` and its inflected form never imply case or tense.
Unmapped requested lemmas are reported; setting the source to None disables only
lemma-POS links, not morphosyntactic links. The CSV path/hash is retained in audit.

In a mixed setting, a KFA feature receives the strongest applicable category:
exact > direct > likely > unmapped. Its bracketed percentage is the share of
controlled-group requests with a link **at that displayed category**. Exposure
at any mapped category is separately retained. One request linked through two
controls counts once in the union; each source rule still has its own count.
These are request exposures, not realized occurrences or constraint pass rates.

Four independent checkboxes show or hide any categories. Presets show all,
hide exact requests, or retain only blue. Filtering precedes absolute-d ranking
and the top-20 limit. No surviving features gives an explicit empty view, with
no fallback to hidden categories. Filters do not alter d, samples, bootstrap
intervals or the comparison cache key. The per-plot collapsed audit lists the
displayed features; the appendix retains the complete unfiltered mapping audit.

## Validation and references

Offline tests check exact/tolerant outcomes, missingness, detector-specific
failure denominators, disjoint occurrence groups, analytic GLMM/NB gradients,
the zero-random-variance likelihood limit, simulated effect recovery, quadrature
sensitivity, blocked permutation paths, known BH/BY values, undefined effects,
matched KFA resampling and single figure rendering.

```bash
PYTHONPATH=src conda run -n ctrl python -m unittest discover -s tests -q
```

- [Brown, Cai & DasGupta (2001)](https://doi.org/10.1214/ss/1009213286)
- [Jaeger (2008)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2613284/)
- [Zeileis, Kleiber & Jackman (2008)](https://www.jstatsoft.org/article/view/v027i08)
- [Egbert & Biber (2023)](https://doi.org/10.3366/cor.2023.0275)
- [Ho et al. (2019)](https://doi.org/10.1038/s41592-019-0470-3)
- [Winkler et al. (2015)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4644991/)
- [Benjamini & Hochberg (1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
- [Benjamini & Yekutieli (2001)](https://doi.org/10.1214/aos/1013699998)
