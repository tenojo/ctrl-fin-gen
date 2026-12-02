# Linguistic profile distance

Compare generated batches with TCBC or generic reference snippets using the per-unit
features produced by [KFA extraction](../kfa_support/README.md). The score
describes distance from the selected reference in linguistic feature space.
Human-to-human comparisons put the size of that distance in context.
Save the analysis and its cohorts in a [comparison file](../kfa_support/COMPARISON_FILES.md)
to repeat it across saved inputs.

## Run the pilot grid

Use an editable installation or set `PYTHONPATH=src`. NumPy from
`requirements/kfa.txt` is enough for the tables. Add Matplotlib from
`requirements/notebooks.txt` for `--plot`.

Each age group compares textbooks with non-textbooks, which pools fiction and
non-fiction. The all-ages comparison uses the same register split across ages.
If the whole-corpus manifests already exist, `subset-tcbc` can select books
using their saved feature caches. For example, to prepare one of the references:

```bash
export PYTHONPATH=src
inputs=analysis/KFA/profile_inputs
python -m linguistic_eval.kfa_main subset-tcbc \
  --input "$inputs/human_references/whole-corpus_s10.json" \
  --output "$inputs/human_references/age-9-10-non-textbooks_s10.json" \
  --genre non-textbooks --age-min 9 --age-max 10
```

To prepare the six TCBC reference sets directly from saved parses, set `tcbc`
to the local reference CoNLL-U directory. Use the same extraction settings for
every corpus. The KFA cache reuses book features where reference sets overlap.

```bash
export PYTHONPATH=src
tcbc=data/TCBC
run=luna_batch_v1
inputs=analysis/KFA/profile_inputs
resource=(--without-parsebank)

while read -r label genre low high; do
  age=()
  if [ "$low" != '-' ]; then age=(--age-min "$low" --age-max "$high"); fi
  for sentences in 10 20; do
    python -m linguistic_eval.kfa_main extract-tcbc \
      --input "$tcbc" --genre "$genre" "${age[@]}" --snippet-sentences "$sentences" \
      --output "$inputs/human_references/${label}_s${sentences}.json" "${resource[@]}" || break 2
  done
done <<'REFERENCES'
age-9-10-textbooks textbooks 9 10
age-9-10-non-textbooks non-textbooks 9 10
age-9-12-textbooks textbooks 9 12
age-9-12-non-textbooks non-textbooks 9 12
all-textbooks textbooks - -
all-non-textbooks non-textbooks - -
REFERENCES
for experiment in experiments/pilot_actual_*; do
  python -m linguistic_eval.kfa_main extract-generations \
    --input "$experiment/generations/$run" \
    --output "$inputs/generated/${experiment##*/}.json" "${resource[@]}" || break
done

python -m linguistic_eval.kfa_main profile-distance \
  --generated "$inputs"/generated/*.json --reference "$inputs"/human_references/*-textbooks_s*.json \
  --require-pilot-grid --require-reference-grid --human-splits 200 --plot
```

Each reference selection needs one TCBC manifest per supplied length. Each
length also needs an `l0_f0` batch. The pilot grid contains `L = 0, 1, 3, 5`
by `F = 0, 1, 3` at both lengths. The scorer reads setting values from
saved requests and reference labels from the manifest's age and genre filters.
Omit `--require-pilot-grid` for smaller generated grids and
`--require-reference-grid` to use fewer reference sets. Extract the generated
outputs as whole texts. The scorer
filters short book tails from the human references using the saved sentence
spans. All manifests must use matching feature definitions, syllabification,
fused-form policy and Parsebank resource. Compare generated batches from the
same model and backend within a grid. TCBC and the generations can have
different parser histories, which remain in the input manifests.

## Compare with a generic reference

Extract reference features from the saved CoNLL-U with the snippet length you
want to compare. For a ten-sentence comparison with a news corpus, run the
following from the repository root.

```bash
python -m linguistic_eval.kfa_main extract-reference \
  --input /path/to/parsed_news --name local-news --register news \
  --snippet-sentences 10 --without-parsebank \
  --output analysis/KFA/corpora/local_news_s10.json

python -m linguistic_eval.kfa_main profile-distance \
  --generated analysis/KFA/corpora/generated_l0_f0_s10.json \
              analysis/KFA/corpora/generated_l3_f1_s10.json \
  --reference analysis/KFA/corpora/local_news_s10.json \
  --bootstrap 100 --plot
```

Use the same feature settings for the generated manifests. Supply one reference
manifest per corpus name and requested length, and one generated `l0_f0` baseline
per length. For comparisons at both 10 and 20 sentences, extract both snippet
sizes with the same corpus name and register. Generic and TCBC references can
share a comparison. The `--require-reference-grid` preset applies to the six
TCBC reference selections.

Short reference tails are excluded. In each resample, snippets from one generic
document stay in the same cluster, including when several documents were stored
in one CoNLL-U file. TCBC uses books as its clusters. The bootstrap needs at least
two eligible reference clusters and two clusters per generated setting.

## Score and feature groups

- `categories.py` defines the five categories adapted from [Nojonen et al.
  (2026), Table 1 and Appendix A](https://doi.org/10.1016/j.acorp.2026.100240).
  Syntax retains the General, Clausal and Phrasal subgroups. The
  *lauseenvastike* subtypes and participial `acl` are Clausal. Overall MATTR
  takes the place of plain TTR. POS MATTR and corrected POS variation both
  contribute to lexical variation. Word frequency, SMOG and `LV_total` are
  outside this report's score, including Overall.
- `metrics.py` fits each feature's min and max once across the supplied
  length-matched references and all generated batches, including `l0_f0`.
  All reference sets therefore use the same scale and feature set for direct
  comparisons. A feature needs at least two
  valid values and `--min-coverage` in each collection (default 0.8), and
  must vary somewhere in the combined pool. This can omit POS-specific MATTR
  for short texts. The coverage table records every decision. Missing values
  are ignored in the affected univariate distributions. A group with zero
  eligible features is omitted.
- **Wasserstein-1** uses the empirical distributions of the scaled feature
  values directly. It integrates the absolute difference between their
  cumulative distributions and accounts for the magnitude of value differences.
- **Overall (category mean)** averages the feature distances within
  each category, then gives each available category equal weight. Categories
  each have 20% weight when all five are available. **Overall (feature mean)**
  averages all eligible features directly. In this score each category's
  weight is its share of the eligible features. Both versions use the same
  feature distances. Subgroup means are reported for inspection.
  Both scores depend on the feature inventory and fitted range. Extreme values
  can compress other differences. Compare absolute values within the same
  scaling run. A zero distance means identical empirical marginals.
- `--l2` adds row-wise L2 normalization as a sensitivity analysis on complete
  vectors. The paired `minmax_complete` result uses the same texts without
  row normalization. Use the unit counts to see how many texts the complete
  vector requirement removes. L2 makes proportional vectors equivalent.

## Read the outputs

The command prints the directory containing these results.

| File | Contents |
|---|---|
| `scores.csv` | Absolute distance to the reference, `l0_f0` distance to the reference, signed difference from that gap, and direct distance to `l0_f0`, at overall, category and subgroup level |
| `by_age/*.csv` | Side-by-side textbook and non-textbook distances and ratios, with the closer reference identified by absolute distance. The feature-mean rows show the signed change from the category mean |
| `reference_comparison.csv` | Side-by-side absolute distances and the closest reference for each setting and score level when several references are supplied |
| `adjacent_contrasts.csv` | Changes in distance to the reference across neighboring observed L levels at fixed F, and neighboring F levels at fixed L |
| `feature_distances.csv` | Individual distances and valid counts for eligible features |
| `feature_coverage.csv` | Per-collection coverage, fitted bounds and exclusions |
| `human_splits.csv` | Human-to-human distances and realized sample sizes from disjoint halves of books or documents |
| `analysis.json` | Input manifest IDs and paths, reference cluster units, settings, feature groups and analysis code hashes |
| `figures/<age>/wasserstein/*.svg` | One figure per reported score group. Rows represent 10 and 20 sentences, with textbooks on the left and non-textbooks on the right |
| `figures/reference-<name>/wasserstein/*.svg` | One figure per reported score group for a generic reference, with a row per supplied length |

Figures share y-axis limits across references for the same score group and
normalization. The two Overall plots also share y-axis limits with each other
for the same normalization. The side-by-side tables use each reference's full set
of eligible snippets. Textbook and non-textbook references are disjoint within an age
group. The age groups themselves overlap. Reference collections may differ
in size, genre composition and heterogeneity. The results describe
resemblance to those collections as assembled.

Positive signed changes mean farther from the reference than `l0_f0`.

## How the central 95% human-to-human range is calculated

1. Work within one reference, one snippet length and one normalization at a time.
   Start with the full-length eligible snippets and their source book or document
   IDs. The scale and eligible feature list stay fixed
   throughout the calculation.
2. For each replicate, randomly permute the cluster IDs and divide them into two
   groups with cluster counts as equal as possible. All snippets from a cluster
   belong to the same side in that replicate. New splits can reuse clusters and
   snippets from previous replicates.
3. Let `n` be the minimum of the same-length generated `l0_f0` sample size and
   the number of snippets available on either side. Draw `n` snippets uniformly
   without replacement from each side. This makes the samples equal in size.
   It gives sources with more eligible snippets more chances to contribute and
   allows `n` to vary between replicates. `human_splits.csv` records `n`.
4. Compute Wasserstein-1 distances between the two human samples using the same
   feature rules as for generated-to-human comparisons. Average per-feature scores
   to form each subgroup, category and both Overall values for the replicate.
   A replicate with an undefined score for a group is excluded from that group's
   percentile calculation.
5. For each group, sort the valid replicate scores and take the
   2.5th and 97.5th percentiles, with linear interpolation between adjacent
   ordered scores as needed. The 50th percentile is the median. The bounds
   form the shaded band in the figures. The CLI defaults to 50 replicates.
   The example uses 200 to stabilize the tail estimates. Use
   `--human-splits 0` to disable the calibration.

The band is a central empirical 95% range for human-to-human discrepancies
under this split procedure, conditional on the source books or documents in the chosen reference.
It describes variation across splits. The generated distance uses all the
eligible reference snippets on one side, while the human range compares two
equally sized samples from disjoint source clusters. Treat the band as a descriptive
scale for ordinary within-reference variation.

The CSV's **times human 97.5th pct** is the generated-to-reference score
divided by the upper band endpoint. For example, a distance of `0.06` and
an upper endpoint of `0.02` yield `3.0`. **Times human median** uses the
median split score and describes the gap relative to a typical split. A
zero or unavailable denominator leaves the corresponding ratio blank.

Use `--bootstrap 1000` for pointwise percentile intervals on the signed
contrasts. Each replicate shares the same book or document draw across settings at that
length. Generated texts sharing saved lemma/theme build and assignment IDs
are drawn together, with unmatched blocks sampled within their own strata.
The fitted scale and eligible features are fixed across draws. Resampling can
be slow for the full grid. Use a small number of draws for a smoke check.
The existing pilot changes themes across L, so its L contrasts describe the
lemma-count prompting setup as a whole.

`corpora.py` handles manifest checks and setting selection, `resampling.py`
handles the draws, and `report.py` assembles the outputs. `presentation.py`
selects report groups and formats the age-group CSVs. `plots.py` handles the
optional SVG figures.
