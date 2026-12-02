# Repeat comparisons from a file

Use a JSON comparison file to keep cohort filters, reference manifests, and
analysis options together. Apply it to one or more saved experiments or generation
runs. Each input gets its own results.

## Define a comparison

This example applies the same two analyses to texts that requested inessive and
passed their checks. Profile distance also uses a saved baseline from the same
model, backend, and requested length. Prepare the reference and baseline manifests
once using the [feature extraction commands](README.md#commands).

```json
{
  "cohorts": {
    "selected": {
      "requested_controls": ["Case=Ine"],
      "check_status": "passed"
    },
    "baseline": {
      "manifest": "../analysis/KFA/corpora/baseline_s10.json"
    }
  },
  "references": {
    "news": "../analysis/KFA/corpora/local_news_s10.json"
  },
  "comparisons": {
    "key-features": {
      "generated": "selected",
      "reference": "news"
    },
    "profile": {
      "method": "profile-distance",
      "generated": ["baseline", "selected"],
      "reference": "news",
      "options": {"human_splits": 100, "bootstrap": 100}
    }
  }
}
```

Paths inside the file are relative to its directory. A cohort with filters uses
the experiment or run passed on the command line. Give a cohort an `input` path
to select from a fixed experiment or run, or a `manifest` path to reuse an
already extracted generated cohort. An empty object selects every eligible text
in the supplied input scope.

| Cohort field | Use |
| --- | --- |
| `runs`, `model` | Select named logical runs or an exact model. |
| `requested_controls`, `failed_controls` | Require every listed frozen instruction or measured failure. |
| `check_status` | Select `passed`, `failed`, `unavailable`, or `not-checked`. |
| `where` | Match exact values under dotted paths such as `conditions.constraints.length_constraints.number_of_sentences.max`. |
| `parse_root`, `allow_incomplete` | Use an alternate evaluation root or deliberately admit partial runs. |

A KFA comparison takes one generated cohort and one reference manifest. Its
`reference` can also name another generated cohort. A profile-distance comparison
takes one or more generated cohort names and one or more reference names. A named
reference can list multiple manifests, such as the 10- and 20-sentence extractions
of one corpus. Profile distance still needs an `l0_f0` baseline and a matching
reference manifest at every supplied length. [Profile inputs](../profile_distance/README.md#compare-with-a-generic-reference)

Use `options` for analysis settings such as `bootstrap` and `seed`. Profile
distance also accepts `human_splits`, `min_coverage`, `l2`, `plot`, and its grid
presets. KFA accepts `influence`, `checkpoint_every`, and `min_nonzero_fraction`.
An optional top-level `features` object sets `parsebank_index`, `syllable_engine`,
and `fused_forms` for newly extracted cohorts. Defaults are no Parsebank index,
the legacy syllable engine, and `keep` for fused forms. Use matching feature
settings in the saved manifests and in the comparison file.

## Preview and run

```bash
python -m linguistic_eval.kfa_main run-comparison --file comparisons/science.json \
  --input experiments/pilot_actual_l3_f1_s10/generations/luna_batch_v1 \
          experiments/pilot_actual_l5_f3_s10/generations/luna_batch_v1 \
  --preview
```

Preview reports cohort and reference counts without writing files. Remove
`--preview` to run the comparisons. Add `--comparison key-features` to run one
named analysis, or repeat the option to select several. The command reports
errors for individual comparisons and continues with the remaining inputs.

By default, results are written under the owning experiment’s `analyses/`
directory, grouped by comparison-file name and input scope. The JSON summary
gives each report path. A named cohort is extracted once per input and reused
by all comparisons that use it. Its manifest records the selected text IDs.
`--cache-root` can point at an existing shared KFA cache, and `--output-root`
places the analysis results under a different directory.
