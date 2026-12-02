# Implementation validation

Checks performed on 11 November 2026. These establish implementation behavior;
they do not establish linguistic precision/recall or bootstrap interval coverage.

## Current project boundary

Corpus cleaning has moved to the independent `finnish-conllu-cleaner` project.
Cleaning rule/backend/batching tests are maintained there. This project retains
generation parsing, KFA feature extraction/comparison, progress reporting, and
read-only verification of legacy repair and standalone cleaning artifacts.
Reference-provenance fixtures check both report formats, hashes, completion and
ambiguous manifests without importing or executing the cleaner. Feature
formulas were not changed by the migration.

## Revision: Berman definitions and syllable backend

The KFA revision checks retained here exercise clause definitions, explicit
syllable policies, feature-cache identity, and source/profile provenance.

Clause fixtures cover the supplied Berman examples, deeper nesting, intervening
NP nodes, flat/chained coordination, and exclusion of nominal/main-clause
coordination. FinnSyll adapter checks use a synthetic implementation of the
documented API; the actual package is not installed in the current extraction
environment, so real-package compatibility/accuracy is **not** claimed.

Extraction version 2 and code/profile fingerprints invalidate older feature
caches. Nesting/stacking are now adjusted definitions. The old numeric audit
below describes the initial implementation, not evidence validating the revised
Berman detectors or FinnSyll.

## Initial implementation checks (historical)

## Automated checks

- The focused KFA suite passes all 23 tests with NumPy available. It checks
  hand-calculated feature values, exact tag matching, short-unit missingness,
  lauseenvastike contexts, the Zipf cutoff/case/OOV policy, cache reuse and
  invalidation, preserved source IDs, stale parses, and malformed inputs.
- Weighted d matches a hand calculation for unequal corpus sizes. Book-moment
  bootstrap replicates match explicitly duplicated snippet rows, including
  missing observations and unequal book lengths. Fixed-seed prefixes remain
  stable when extending repetitions/changing checkpoint intervals.
- Leave-one-book-out d matches direct omission of the book's snippet rows.
- The existing project suite passes in the `ctrl` environment: 197 tests,
  five skipped (four KFA numerical tests because that environment lacks NumPy,
  plus one existing integration test). The four KFA numerical tests also pass
  separately in `.venv-trankit`; no KFA numerical test was left unexecuted.

## Direct original-code audit

`scripts/audit_kfa_legacy.py` was run read-only against the original
TCBC_tools functions, with bytecode writing disabled, on the first twenty
ten-sentence snippets from each of:

- `9789511214007_9_3`: textbook.
- `9788728238400_8_1`: fiction.
- `9789510448496_14_2`: non-fiction.

All **4,320 ported-feature values** (72 × 60 units) matched within 1e-10 relative
and absolute tolerances. Adjusted features were reported separately: expected
differences occurred for SMOG's missing-value policy and some composite
Derivation FEATS values. This is a sampled numeric audit, not an exhaustive proof
that every imported annotation reproduces the old loader's behavior. Both
implementations received the same integer-ID rows, with range/empty-node rows
excluded. Source hashes are recorded in FEATURE_GUIDE.md and audit output.

To rerun the retired tool, use revision `302b3986d6470ead5c38b3deed204b650bd0895d`
for both the script and the KFA feature code. Match the TCBC_tools files using
the [recorded source hashes](FEATURE_GUIDE.md#source-snapshot-and-verification).
Use an environment with pandas and NumPy, and repeat the command for each of the
three saved books listed above.

```bash
git worktree add --detach /tmp/ctrl-fin-gen-legacy-audit 302b3986d6470ead5c38b3deed204b650bd0895d
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/ctrl-fin-gen-legacy-audit/src \
  python /tmp/ctrl-fin-gen-legacy-audit/scripts/audit_kfa_legacy.py \
  --legacy-root /path/to/TCBC_tools \
  --conllu /path/to/9789511214007_9_3.conllu \
  --snippet-sentences 10 --max-units 20 --fused-forms keep \
  --output /tmp/9789511214007_9_3-legacy-audit.csv
```

## Real-input checks

The new input reader processed all **525 TCBC books / 2,057,771 sentences** under
the agreed preserve-and-flag policy. It found 19,110 merged FORM rows, 9,617
HEAD=0/DEPREL=root inconsistencies, and two sentences with multiple HEAD=0 rows.
These annotations are preserved. Merged rows and root inconsistencies are
reported in unit audits. Multiple roots make the six legacy tree measurements
missing for the affected unit, without dropping its other measurements.

This was a reader/graph check of the full corpus, **not** full extraction of all
164 features for every book.

A complete extraction/comparison check used three full textbooks (the first
three matching textbook ages 9–10) and five already parsed saved generations
from `new_science_pilot/gemini_test_1`:

- Ten-sentence reference: 754 units; twenty-sentence reference: 377 units.
- All source content retained, including short tails and merged FORM rows.
- Ordinary KFA, leave-one-book-out influence and 2,000 book-bootstrap replicates
  ran for both settings; generations remained fixed.
- The comparison notebook passed notebook-format validation and all eight code
  cells executed against saved comparison output, including its optional plot.

The smoke comparisons deliberately omitted Parsebank. SQLite indexing/lookup
and class membership were tested with a small controlled Zipf file, including
case distinctions, exact Zipf=3, OOV, duplicate rows, invalid values and index
replacement. The full gigabyte-sized Parsebank index was **not** built during
implementation. Use the documented indexing command before a full comparison
with frequency features.

## Remaining scientific review

The new lauseenvastike rules need manually reviewed positive and negative
sentences from both TCBC and generations to estimate precision and recall.
Noun/verb MATTR choices and the exploratory adjective variant need inspection of
coverage and interpretation in Finnish snippets. Low-frequency wordforms remain
a provisional complexity proxy. The provenance catalogue, raw audit files and
notebook expose these measurements for that review; no quality score or
validation claim is inferred from passing code tests.
