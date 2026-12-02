# KFA: extraction, comparison and book resampling

Start the feature review with [FEATURE_GUIDE.md](FEATURE_GUIDE.md). This workflow
is independent of generation and deterministic constraint checks. It reads their
saved parses without running generation or parsing. There are no imports from
TCBC_f_a at runtime.

## Where the code is

| File | Responsibility |
| --- | --- |
| `../kfa_main.py` | Standalone command line interface |
| `inventory.py` | Explicit feature lists and provenance/definition for **every feature** |
| `features.py` | Feature formulas, Finnish syllables, MATTR and tree measurements |
| `clauses.py` | Revised Berman-style nesting/stacking plus explicit clause-graph matches |
| `syllables.py` | Optional FinnSyll adapter and variant/provenance recording |
| `lauseenvastike.py` | **New, provisional** construction detector and candidate audit |
| `conllu.py` | CoNLL-U reading, tree validation, non-overlapping snippets |
| `parsebank.py` | **New** persistent exact-wordform SQLite Zipf index |
| `references.py` | Reference document boundaries, identifiers, and TCBC book metadata |
| `corpus.py` | Generated corpus selection, feature caches and manifests |
| `statistics.py` | Weighted Cohen's d and leave-one-book-out influence |
| `bootstrap.py` | Optional book-cluster resampling using cached moments |
| `comparison.py` | Comparison files and reproducibility metadata |
| `../../../notebooks/kfa_comparisons.ipynb` | Separate results/review notebook |

## Commands

Use a [comparison file](COMPARISON_FILES.md) to repeat named comparisons across
several saved experiments or generation runs.

Reference-corpus cleaning belongs to the independent `finnish-conllu-cleaner`
project. KFA only reads supplied `.conllu` files. It can verify both legacy
`repair_run.json` / `repair_reports` artifacts and standalone
`cleaning_run.json` / `cleaning_reports` artifacts without importing the
cleaner. Supply the reference folder with `extract-tcbc --input PATH`;
neither parsing nor cleaning is launched by extraction.

For the Biber/Egbert feature sweep, revised clause
definitions and syllabifier comparison, see [COMPLEXITY_REVIEW.md](COMPLEXITY_REVIEW.md).

From the repository root, use an editable project installation or `PYTHONPATH=src`.
Legacy-syllable extraction and indexing use only the standard library. Comparison needs NumPy:
`python -m pip install -r requirements/kfa.txt`. The existing `.venv-trankit`
already supplies NumPy; these commands never load its parser/model.

```bash
python -m linguistic_eval.kfa_main --help
python -m linguistic_eval.kfa_main catalog --output analysis/KFA/feature_catalog.json

# Once: builds a disk index of the supplied Zipf values, not a lemma resource.
# A full resource can take substantial disk space/time to index.
python -m linguistic_eval.kfa_main index-parsebank

# Reference: default Whole, ten-sentence snippets; retain final short snippets.
# Existing TCBC contains fused FORMs: these examples explicitly keep/audit them.
python -m linguistic_eval.kfa_main extract-tcbc \
  --input /path/to/TCBC_cleaned \
  --output analysis/KFA/corpora/tcbc_whole_10.json \
  --fused-forms keep \
  --parsebank-index analysis/KFA/resources/parsebank.sqlite

# Genre plus inclusive ages. For a single age give the same minimum and maximum.
python -m linguistic_eval.kfa_main extract-tcbc \
  --input /path/to/TCBC_cleaned \
  --genre textbooks --age-min 9 --age-max 10 --snippet-sentences 20 \
  --output analysis/KFA/corpora/tcbc_textbooks_9_10_20.json \
  --fused-forms keep \
  --parsebank-index analysis/KFA/resources/parsebank.sqlite

# Supply a whole experiment, or experiments/NAME/generations/RUN.
# Existing parses are required; use the existing linguistic-eval parse stage first.
python -m linguistic_eval.kfa_main extract-generations \
  --input experiments/science_pilot \
  --output analysis/KFA/corpora/science_pilot.json \
  --fused-forms keep \
  --parsebank-index analysis/KFA/resources/parsebank.sqlite

# Exact filters on saved requested conditions; these do not test realized output.
python -m linguistic_eval.kfa_main extract-generations \
  --input experiments/science_pilot --model gpt-6-sol \
  --where 'conditions.constraints.length_constraints.number_of_sentences.max=10' \
  --output analysis/KFA/corpora/science_pilot_filtered.json \
  --fused-forms keep \
  --parsebank-index analysis/KFA/resources/parsebank.sqlite

# Default: ordinary KFA plus leave-one-book-out influence; bootstrap is OFF.
python -m linguistic_eval.kfa_main compare \
  --generated analysis/KFA/corpora/science_pilot.json \
  --reference analysis/KFA/corpora/tcbc_whole_10.json

# Optional: generations fixed; resample whole TCBC books with all their snippets.
python -m linguistic_eval.kfa_main compare \
  --generated analysis/KFA/corpora/science_pilot.json \
  --reference analysis/KFA/corpora/tcbc_whole_10.json \
  --bootstrap 2000 --seed 40 --checkpoint-every 500
```

To omit Parsebank deliberately, replace `--parsebank-index ...` with
`--without-parsebank` on **both** extractions. Those features become missing,
not zero. The index is reused when its source checksum matches. A changed
resource needs `index-parsebank --overwrite`; extraction caches then invalidate.

The optional compound-aware syllable backend is selected with
`--syllable-engine finnsyll` on both extraction commands. It requires
`requirements/kfa-syllables.txt`; installation and an environment smoke test are
explicit steps, not automatic downloads. The default remains `legacy` for
reproducibility. `syllable_policy` records the backend, selected-variant policy,
dependency versions and package/resource hashes. Audits store counts per distinct
FORM and detailed alternatives when syllable counts differ. Different syllable
policies cannot be mixed in a comparison; changing policy invalidates caches.

`--genre` accepts Whole, Fiction, Non-fiction and Textbooks, case-insensitively.
Non-fiction means register 2 (non-textbook), following TCBC_tools. All selected
books contribute their full contents. Snippets never cross book boundaries.
Generation texts remain whole by default; `--snippet-sentences 10` or `20` also
works there when desired. Neither corpus is trimmed to match the other's count.

By default, KFA finds each run's evaluation under the source experiment's
`evaluations/` folder or the older `evaluations/deterministic_checks/<experiment>/`
location. If both contain a saved evaluation for a run, KFA uses the
experiment-local one. Use `--parse-root PATH` to select an alternate
**experiment-level** evaluation directory, even when selecting one generation.
Model filters use saved `settings.model` exactly.
Other `--where PATH=JSON` filters can traverse `conditions`, `settings`, `request`
`result`, and `execution_settings`, including numeric list indices. Missing paths
do not match.

Each original generation includes its retry descendants, with one selected
completion per original request. Its original successful outcome has priority;
otherwise the first completed retry supplies it. Additional completed attempts
are excluded, and unrelated model runs remain separate. Full original request
completion is required by default; `--allow-incomplete` explicitly permits a
partial set. Parsing must first create the consolidated original-generation
folder; KFA uses exactly that selection.

`settings` filters refer to the original logical generation. A batch generation
completed by a streaming retry therefore still matches `settings.mode="batch"`.
Use `execution_settings.mode` to filter actual execution modes deliberately.
Sources retain actual `source_generation`, `submission_id`, and execution settings.
Missing/stale/failed selected parses stop extraction, so they cannot silently bias
selection. Noncompleted results and filtered completed
results are counted separately.

Imported TCBC and older generated parses can have merged FORMs (several written
words in one tagged row). The default is **keep and flag**, as agreed for this
pilot. `--fused-forms error` stops on them; `--fused-forms keep`
preserves the parser rows as TCBC_tools did and records each row in `audit.jsonl`.
The same policy must be used for both corpora. Under `keep`, a merged row remains
one token for the token-based features, including MATTR and Parsebank; it is not split with
guessed POS tags. Such forms normally have no Parsebank match. Inspect the
reported affected-token count and the audit before interpreting those features.
HEAD=0/DEPREL=root inconsistencies in imported annotations are also counted and
audited; original tags are preserved, and the dependency tree follows HEADs.
For multiple HEAD=0 rows within one sentence, the unit remains included but its
six tree-based measurements become missing; the audit identifies the
sentence and roots. Missing heads and cycles stop extraction. Literal underscore
PUNCT/SYM FORMs are retained as annotated punctuation/symbols.

### Add a reference corpus

Provide a name, register, and directory of annotated CoNLL-U files. For example,
extract a news reference for ordinary KFA comparisons.

```bash
python -m linguistic_eval.kfa_main extract-reference \
  --input /path/to/parsed_news --name local-news --register news \
  --output analysis/KFA/corpora/local_news.json \
  --parsebank-index analysis/KFA/resources/parsebank.sqlite
```

Use the resulting manifest with `compare --reference`. Use matching feature
settings on both sides, including the Parsebank index or `--without-parsebank`,
the syllable engine, and the fused-form policy. Manifests produced with an older
KFA implementation signature need a fresh extraction to compare with new ones.

The input can contain subdirectories. A file without `# newdoc` markers supplies
one document with an ID based on its path relative to the corpus folder. When a
file contains document markers, KFA retains the marked IDs and keeps the documents
separate. Repeated IDs within the same file are distinguished by occurrence.
Whole documents are the default. `--snippet-sentences 10` or `20` keeps snippets
within document boundaries and retains the final short snippet. Audited sentence
spans are relative to the document.

Use `extract-tcbc` for TCBC's genre and age selection, book provenance, and book-level
resampling. For profile distance with a generic reference, extract the 10- or
20-sentence snippets that match your generated settings. [Generic profile comparison](../profile_distance/README.md#compare-with-a-generic-reference)

### Preview a generated cohort

Run the selector against the saved experiment before extracting KFA features.

```bash
python -m linguistic_eval.kfa_main extract-generations \
  --input experiments/science_pilot --run luna_batch_v1 \
  --requested-control Case=Ine --check-status failed --preview
```

`--run` accepts an original generation name. Repeat it to select several runs.
`--requested-control` matches exact names in the frozen instructions, including
lemmas, length controls, UD features and relations. Repeat it to require every
listed control. A group prefix such as `linguistic_constraints:Case=Ine` resolves
names shared by several groups. Combine these filters with `--model` or `--where`.

`--check-status` filters by the overall saved result.

| Status | Meaning |
| --- | --- |
| `passed` | All requested checks passed. |
| `failed` | At least one measured control failed, even if another check was unavailable. |
| `unavailable` | The report has a parser or analysis error, or checks were unavailable or unsupported with no measured violation. |
| `not-checked` | There is no report row for this text, or the row no longer matches the saved request and evaluation inputs. |

The example selects texts that requested `Case=Ine` and failed any control. To
select measured failures of inessive itself, use `--failed-control Case=Ine`.
Repeating `--failed-control` requires a measured failure on every named control.
Run `linguistic-eval check --only-new --input EXPERIMENT` to refresh check results
after updating parses or constraints.

The preview writes JSON to stdout with counts before and after the check filter
and coverage by outcome. It needs no feature cache or Parsebank index. To extract
the same cohort, replace `--preview` with `--output PATH` and either
`--parsebank-index PATH` or `--without-parsebank`. Extraction requires usable
CoNLL-U for every selected text. The corpus manifest records the filters and
the selected text IDs.

## Cache and audit files

The default shared cache is `analysis/KFA/feature_cache/<document-settings-hash>/`:

```text
features.csv      # unit_id and all 164 named numeric columns; blank = missing
audit.jsonl       # same unit IDs, source/book IDs, sentence spans, raw counts,
                  # tree/clause intermediates, MATTR window counts,
                  # Parsebank FORM/Zipf/class/count, LV candidates, missing reasons
summary.json      # source/code/resource/settings key, totals, artifact checksums
```

The selected corpus manifest lists these files, source metadata, hashes, feature
catalogue, unit sizes, full-book IDs and pooled counts. Generated documents also
retain generation/request/attempt/configuration/repetition/text IDs and parser
provenance. Unit IDs include their document and inclusive sentence span.

Default extraction reuses unchanged document caches, including across different
subcorpora. Source content, extraction code, snippet size, fused-FORM policy and
Parsebank resource are part of the key. Changing any of them invalidates reuse.
`--overwrite` recomputes selected documents. Feature and audit checksums are
verified before extraction reuse; comparison also verifies feature checksums.
Changes to a selection replace its manifest, but old comparison manifests are
frozen beside their results. Old caches are not automatically deleted.

The cache assumes sequential writers. Index building streams the source once;
its original checksum is stored. Feature extraction does not repeatedly scan the
gigabyte-sized Parsebank text file. A comparison only reads cached feature CSVs.

## Statistical definitions

Feature-by-feature effect-size comparison follows
[Egbert & Biber (2023)](https://doi.org/10.3366/cor.2023.0275).
The KFA measurement unit is a snippet/generated text. Features receive equal
weight per valid unit; longer TCBC books intentionally contribute more snippets.
For each feature, `ng`, `nr` are valid-unit counts and `vg`, `vr` are sample
variances (ddof=1):

```text
pooled_sd = sqrt(((ng - 1)*vg + (nr - 1)*vr) / (ng + nr - 2))
d = (mean_generated - mean_reference) / pooled_sd
```

This preserves TCBC_tools' weighted formula and the sample-size-weighted option
discussed by [Larsson, Kim & Egbert (2025)](https://doi.org/10.1016/j.rmal.2025.100245).
Positive d means a higher generated mean. Shared min-max normalization is omitted
because it cannot change d. Pooled descriptive rates are saved separately and
never used instead of per-unit KFA. There are no p-values or automatic claims of
statistical significance. Magnitude labels use absolute d cutoffs .2/.5/.8.

Missing values are excluded per feature in each corpus; observed zero remains a
valid observation. Both corpora need at least two valid observations. Zero pooled
variance gives undefined d, including an all-zero feature. All columns remain
in the report with an exclusion reason. The optional `--min-nonzero-fraction`
filter uses nonzero valid units / all valid units, pooling the two corpora; its
default is zero. There is no hidden legacy 150-book frequency filter.

`book_influence.csv` omits each reference book once, recalculating snippet-based
d with the same fixed generations. It reports the change, sign changes and
magnitude-band changes. It is an influence diagnostic, not a confidence interval.

For the optional bootstrap, draw J book IDs uniformly **with replacement** from
the J selected books. Include every selected book's snippets, duplicating them
when its book is drawn more than once. There is no age/register stratification
inside an already selected subcorpus. The number of snippets can vary by draw;
generations remain fixed. There is no independent snippet-level bootstrap or
equal-size subsampling. This is the cluster-resampling design described by
[Huang (2018)](https://doi.org/10.1177/0013164416678980), applied to the fixed KFA
statistic; it is not a claim of published validation of this exact Finnish KFA
procedure.

Speed comes from precomputing each book's valid count, centered sum and centered
sum of squares for every feature. Multiplicity-weighted sums reproduce the same
means, sample variances and d as explicit duplication. Counts are feature-specific
so missing POS MATTR values are handled correctly. The tests compare this with
explicit resampling, including unequal book lengths and missing observations.

Bootstrap output includes all replicate d values, valid/invalid counts, percentile
endpoints, sign/magnitude proportions, and cumulative checkpoints. Percentiles
describe **conditional TCBC composition sensitivity**, not uncertainty across
possible generation sets. The Monte Carlo SE of the bootstrap mean is
`bootstrap_sd / sqrt(valid_replicates)`; it is not the feature's sampling SE or
an estimate of percentile-endpoint error. Undefined replicates are reported and
excluded from numeric summaries. Do not interpret summaries with substantial
invalid-replicate rates as reliable intervals.

Increase `--bootstrap` to inspect stabilization of means and percentile endpoints,
and repeat with another seed. Extending the repetition count with the same seed
retains the same draw prefix, independent of checkpoint interval (within the
recorded NumPy environment). No arbitrary stopping threshold or 100,000-replicate
requirement is imposed; see [Andrews & Buchinsky (2000)](https://doi.org/10.1111/1468-0262.00092).

## Comparison output and validation

Each comparison writes `analysis/KFA/<experiment>/<comparison_id>/`:

- `kfa.csv`: all features, means/SDs, valid/missing/nonzero counts, d and inclusion reason.
- `comparison.json`: formula, selections, versions, code hashes and feature provenance.
- `pooled_descriptives.json`: additive corpus totals and pooled rates, labelled separately.
- `generated_corpus.json`, `reference_corpus.json`: frozen input manifests.
- `book_influence.csv`: leave-one-book-out d and changes (default for TCBC references).
- `book_bootstrap.csv`, `book_bootstrap_samples.npz`, `bootstrap_convergence.csv`: only when requested.

Comparison IDs include corpus identities, statistical code and settings. Rerunning
the same comparison replaces that result set. Different snippet settings, seed,
repetition count or code produce a different comparison ID.

See [VALIDATION.md](VALIDATION.md) for implementation checks and their scope.
Run the focused scientific/data-integrity checks with:

```bash
PYTHONPATH=src .venv-trankit/bin/python -m unittest discover -s tests -p test_kfa.py -v
```

Open `notebooks/kfa_comparisons.ipynb` in a notebook environment to inspect ranked
effects, feature origins, missingness, individual audits, book influence and
bootstrap convergence. Its tables use the standard library; optional plots need
Matplotlib. It never triggers extraction or parsing.
