# Experiment workflow

This is the target workflow for the next round of development. [README.md](README.md) describes the commands available today. [MAINTENANCE_AUDIT.md](MAINTENANCE_AUDIT.md) records the current duplication and the code that can be retired.

## From conditions to analysis

| Step | What a person does | What the project keeps |
| --- | --- | --- |
| 1. Prepare | Pick the template, conditions, and lemma and feature assignments. Select or sample lemmas and themes as needed, then create the experiment. | Realized controls and prompts, including sampled items and assignment IDs where applicable. These are the inputs to generation and the targets for checking. |
| 2. Generate | Run one or more backends, each with a named run. Reuse the same prepared requests across runs when the design calls for a matched comparison. | Backend and model, effective generation settings, outputs and attempt history. Retry completions join the original run’s evaluation set while retaining their actual source. |
| 3. Parse | Choose one or more saved runs and parse their selected completions. | CoNLL-U, parser and relevant annotation settings, per-text status, and a way to resolve each parse to its source text. |
| 4. Check constraints | Check each parsed text against the controls saved with its request. | Per-control outcomes, overall status, and reasons for failures or unavailable checks. |
| 5. Extract linguistic features | Choose a feature inventory and extract values from the parsed texts. | A table of feature values keyed by text or analysis unit, with the feature definitions and measurement options used. |
| 6. Compare | Define cohorts and select an analysis such as KFA or profile distance. Compare groups within or across runs, or against a reference corpus. | The comparison inputs, selection criteria, analysis options, counts, and result tables or plots. |

Constraint checking needs a small set of measurements such as lemma occurrences and sentence counts. `check` computes or reuses those counts. The broader linguistic extraction in step 5 is separate and can run for every successfully parsed text, including texts that failed a requested control. Keep `failed`, `unavailable`, and `not checked` distinct so people can select genuine failures without pulling in parser errors or missing results.

The deterministic workflow is `parse → check`. Use `extract` when you want to precompute the counts. KFA extraction is a separate command for step 5. [Evaluation guide](src/linguistic_eval/README.md#run-the-workflow)

## Where results belong

Use the experiment as the home for its generated texts and their derivatives. This layout illustrates the intended ownership. File names and formats can evolve as long as a reader can follow each result back to a text.

```text
experiments/<experiment>/
  template/                         # realized conditions and prompt snapshots
  generations/<run>/                 # frozen requests, completions, attempts and retry history
  evaluations/<original-run>/
    conllus/                        # parsed texts in the existing interoperable format
    parses.jsonl                    # parse locations, statuses and text IDs
    measurements.jsonl              # deterministic counts keyed by text ID
    constraint_satisfaction.jsonl   # outcomes against that text's frozen controls
    features.csv                    # one row per text or analysis unit and feature set
  analyses/<comparison>/            # selection, settings, result tables and plots
```

A cross-experiment comparison can live under one explicitly named owning experiment. Its input selections point to the other experiments or shared reference corpora. A later evaluation or comparison can reuse the same saved parses and feature table. Store additional versions under clear names when they are needed for a comparison.

The parser now writes new evaluations under the experiment's `evaluations/` subtree. A run with an existing evaluation under `evaluations/deterministic_checks/` keeps using its saved location by default. Extraction, checking and CLI KFA can resolve both layouts from the source experiment. The current files are documented in the evaluation guide. [Current evaluation layout](src/linguistic_eval/README.md#logical-generations-and-retries)

New parses and annotation exports write `parses.jsonl` with one metadata row per selected text. Legacy evaluations remain readable through their JSON sidecars. `check` writes `measurements.jsonl` and `constraint_satisfaction.jsonl` and can reuse compatible counts from older `feature_analysis/` caches. [Incremental parsing and recovery](src/linguistic_eval/README.md#replacement-and-incremental-runs)

### Identity and storage

- Use the existing `text_id` as the join key within its experiment and run. Across experiments and runs, carry the scope with the key. A parse, check, feature row or future judgment should resolve to the original request and the selected completion, including the actual run and attempt that produced it. Use the frozen request ID or sampling assignment when matching across runs.
- If a feature row covers a snippet, keep its parent text or reference document ID and sentence span. Preserve reference book or document IDs so analyses can group or resample observations at the right level.
- Favor one table per run and stage, or per meaningful set of feature definitions, over a JSON sidecar for each row. Keep CoNLL-U as a standard exchange format. Grouping existing derived metadata and vectors brings the immediate reduction in small files.
- Keep essential provenance where it is used. Record frozen controls and prompts once, generation and parser settings at the run level, failure or availability status next to the relevant row, and feature and analysis settings with their results. Use relative paths inside an experiment where practical.
- Validate what a stage relies on, such as required columns, duplicate IDs, links to texts, and feature definitions used in a comparison. Existing readers can continue to honor their stored checks. For new metadata, add a checksum only where it serves a specific integrity or cache reuse requirement. Stable IDs and the recorded settings serve ordinary lookup and tracing.

## Add a comparison without editing Python

The generated-text KFA CLI supports `--run`, `--requested-control`, `--check-status`
and `--failed-control`. Use `--preview` to review membership counts before extraction.
The saved corpus records the selected texts and filters. [Cohort selector](src/linguistic_eval/kfa_support/README.md#preview-a-generated-cohort)

Use `run-comparison` with an optional JSON file to name cohorts, references and analyses. Pass several experiment or run paths to repeat the same definitions independently. A preview shows membership and reference counts before extraction. Direct CLI commands remain available for one-off comparisons. [Comparison files](src/linguistic_eval/kfa_support/COMPARISON_FILES.md)

| Question | How the cohort is selected |
| --- | --- |
| Which texts requested inessive? | Filter the frozen requests by `Case=Ine`. The feature may be present even in texts where it was never requested. |
| Which texts came from model X? | Select one or more saved runs by recorded model and, when needed, backend. |
| How do genuine constraint failures differ? | Filter check outcomes to `failed`, optionally by control, and report how many unavailable checks were excluded. |
| How do two generation batches differ? | Name both batches and any relevant setting filters. Use verified shared request or assignment IDs when the comparison is paired. |
| How do generations compare with human text? | Select a reference corpus and optional register or age subset. Specify the feature inventory and analysis unit used for both cohorts. |

Preview the resolved inputs and text counts before calculating. Report how many texts were selected, measurable, and excluded. Save the resolved selection and options with the result, adding explicit membership IDs when inputs can change or an exact rerun requires them. The comparison can read shared feature tables by ID. It does not need to create a copied corpus or a separate manifest for each filter.

### Reference corpora

KFA uses the same feature extractor for generic CoNLL-U references and TCBC. `extract-reference` accepts a corpus name, register and source directory. It uses corpus-relative file paths for document IDs and respects document markers within files. `extract-tcbc` supplies book identity, register, age and cleaning provenance for book-based analyses. [Reference input](src/linguistic_eval/kfa_support/README.md#add-a-reference-corpus)

Shared corpora can stay in their own location and be referenced by multiple experiments. Add optional document or collection metadata when finer groups are needed.

Profile distance uses full reference snippets at the generated target lengths. Human splits and bootstrap draws group TCBC snippets by book and generic snippets by document. [Profile comparison](src/linguistic_eval/profile_distance/README.md#compare-with-a-generic-reference)

Record the feature definitions, analysis unit and document selection policy for each comparison. For example, a ten-sentence TCBC snippet and a whole generated text with a target of ten sentences can have different realized lengths. Make the choice visible and keep TCBC-specific policies in its adapter or the analysis that calls for them.

## Start the refactor here

1. Separate notebook KFA vector validity from deterministic check measurements. Establish one saved-parse reader and a stable text lookup.
2. Add experiment-local evaluation output and grouped tables while retaining readers for existing outputs. Let constraint checking obtain its own counts. Keep analysis feature extraction reusable across runs and reference corpora.
3. Add a shared cohort selector and the generic CoNLL-U reference input. Adapt TCBC to provide its extra metadata through the same interface. Let KFA and profile distance consume the selected feature rows with their respective methods and resampling rules.
4. Repeat analyses with optional comparison files. Keep runtime commands and offline tests focused on supported workflows.

## Future evaluation

LLM judges and fluency evaluators are later work. Give each evaluator a named result table alongside the experiment’s other evaluation results. Each row should identify the text and evaluator configuration and carry its score or label, availability status, and any relevant rationale. An LLM judgment should also be traceable to the model and the prompt or rubric used. Later analyses can then select texts by these labels just as they select by constraint outcome today.
