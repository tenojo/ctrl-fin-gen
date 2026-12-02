# Parser-based deterministic checks

This package consumes saved generation files without importing `ctrl_fin_gen`.
Constraint checking follows parsing and handles its own measurements.

| Module | Responsibility |
| --- | --- |
| `generation_sets.py` | Resolve original runs and retry lineage, require completion, select one text per original request |
| `parser_process.py` | Parse the logical generation, preserve source provenance, save constraints and CoNLL-U |
| `parsing_batches.py` | Dispatch ordered text batches with per-text errors and individual fallback |
| `feature_extractor.py` | Compute and cache deterministic lemma, tag, dependency, and length counts |
| `parser_checks.py` | Validate saved parses, obtain the counts, and compare them with frozen per-text targets |
| `trankit_support/` | Configure the offline Trankit-large/Finnish-TDT backend |
| `args.py`, `cli.py` | Arguments, dispatch, and short stage summaries |

## Run the workflow

Install the project with `python -m pip install -e .` and configure the parser
once with `python3.11 scripts/setup_trankit.py`. From the repository root:

```bash
linguistic-eval parse --input-folder experiments/science_pilot
linguistic-eval check --input experiments/science_pilot
```

Use `extract` to precompute the deterministic counts if needed.

CPU is the default. For NVIDIA GPUs, generation parsing commands accept
`--device cuda`; the Python API accepts `TrankitParser(device='cuda')`.
See the [Roihu GPU setup guide](trankit_support/GPU.md) for installation using
CSC's CUDA PyTorch module and an allocated sample test. GPU requests fail when
CUDA is unavailable. The GPU environment has not yet been verified on Roihu.

Parsing reports the current generation/text or input filename, selected device,
CPU thread count, elapsed time, and completed-text counts to stderr, flushed for Slurm logs.
JSON/CoNLL-U on stdout stays machine-readable. The first parse includes model
startup. The `parse-text` command reports its beginning and completion.
Programmatic `parse_folder` and `parse_generation` accept a `progress` callback.
The `parse_experiment` wrapper delegates to `parse_folder` and groups output by
original run name.

`python -m linguistic_eval` is equivalent to `linguistic-eval`.

## Faster parsing

The default remains one model worker and one text per call. `--threads` controls
CPU operations inside a model; it alone does not process documents concurrently.
Two options now complement it:

- `--workers N` runs N independent persistent **CPU** parser processes. Each loads
  its own model, so memory usage grows with N. `--threads` is the total CPU budget,
  divided into `floor(threads / workers)` threads per model. If omitted, the budget
  is `SLURM_CPUS_PER_TASK`, otherwise one thread per worker. A budget smaller than
  the worker count is rejected.
- `--batch-size N` sends up to N complete texts to each worker per call. This
  allows Trankit to batch inference across their sentences. It is especially useful
  for CUDA, where one worker uses one visible GPU. Multiple CUDA workers are
  rejected; multi-GPU orchestration is not provided. A batch is measured in whole
  passages, so start small for 10/20-sentence inputs and measure memory/throughput.

Passage batching and neural minibatching are separate controls. The pinned Finnish
large-model GPU defaults are **3 tokenizer windows** and **8 tagging/dependency
sentences** per neural minibatch. Supplying 64 passages does not increase those
internal limits. Override them independently with:

- `--tokenizer-batch-size N`: actual tokenizer windows processed together.
- `--tagger-batch-size N`: actual sentences processed together for POS, morphology,
  and dependency prediction.

These values are the effective DataLoader sizes. The worker accounts for Trankit's
large-model division by two/three, without modifying the installed library or
global lookup tables. Omitting either option retains that stage's upstream default
(on CPU, the large-model defaults are 1 tokenizer window and 4 tagging sentences).
The flags also work with `parse-text` and CPU workers.

For the HPC passage workflow, an initial larger-neural-batch configuration is:

```bash
srun python -m linguistic_eval parse --input-folder "$FOLDER" --only-new \
  --device cuda --threads 8 --batch-size 64 \
  --tokenizer-batch-size 12 --tagger-batch-size 32
```

This raises both neural limits fourfold relative to the GPU defaults; it is a
starting configuration, not a measured optimum. Memory use and annotations can
change. Startup logs show the effective sizes, and each parse's parser metadata
records both effective sizes and requested overrides. Existing individual fallback
on a failed passage batch remains in place; it does not silently reduce the neural
settings. Hardware throughput and memory usage still need observation on the target
machine. No real-model speedup is established by offline tests.

```bash
# Four CPU models, two threads each, eight threads in total:
linguistic-eval parse --input-folder experiments/science_pilot \
  --device cpu --workers 4 --threads 8 --only-new

# One GPU model, up to eight complete passages per call:
linguistic-eval parse --input-folder experiments/science_pilot \
  --device cuda --batch-size 8 --only-new
```

Batching adapts the boundary checks from `finnish-conllu-cleaner`; there is no
runtime dependency on that project and no change to this parser's lemma or
tokenization policies. Inputs are packed as separate paragraphs. Sentence spans,
token spans where supplied, ordering, and complete text coverage are checked before
splitting the analysis back into individual texts. Local sentence IDs and document
spans are restored, including repair records. A batch inference/mapping failure
falls back to individual inputs; one failed input does not discard successful ones.
CUDA's unused cached memory is released before that fallback.

Only texts needing parsing enter the queue. A group holds at most
`batch_size * workers` texts, and a smaller final group is processed too. Each
result is saved separately by the coordinator in request order, preserving original
and retry provenance. Parse metadata records the requested execution settings, actual
group membership, and batch/fallback details. Progress and summaries include batch
and worker counts. `--only-new` can reuse saved successful results after interruption;
an unfinished group must be processed again. Avoid concurrent commands writing
to the same evaluation folder.

The pilot helper supports these options through environment variables while
retaining its eight-thread default:

```bash
PARSER_WORKERS=4 PARSER_THREADS=8 bash condition_checks_pilot_actual.sh
# For CUDA after GPU setup:
CTRL_FIN_GEN_TRANKIT_DEVICE=cuda PARSER_BATCH_SIZE=8 bash condition_checks_pilot_actual.sh
# Larger passage and neural batches:
CTRL_FIN_GEN_TRANKIT_DEVICE=cuda PARSER_BATCH_SIZE=64 \
  PARSER_TOKENIZER_BATCH_SIZE=12 PARSER_TAGGER_BATCH_SIZE=32 \
  bash condition_checks_pilot_actual.sh
```

## Logical generations and retries

A generation is the original request plan completed by its original run plus any
retry descendants recorded in `manifest.json` under `retry_of`. All three stages
operate on that logical generation by default. A batch with 999 completed texts
and one successful retry becomes one 1,000-text evaluation set under the original
batch name.

The original successful outcome takes priority for each request. Otherwise the
first completed retry in stable creation order supplies that request. Additional
completed attempts are counted as excluded duplicates; they do not inflate the
corpus. Failed/refused/cancelled/incomplete outcomes stay in generation history
and are counted in `skipped_noncompleted`. A completed result with empty text is
still a parser error, not a valid empty analysis.

By default every original request must have a completed outcome before analysis.
An incomplete run fails with its completed/planned counts. For deliberate partial
work, pass `--allow-incomplete` explicitly to parse, extract, and check. The saved
index then records `complete: false` and the missing request IDs. This distinguishes
execution completeness from linguistic success: a complete generation can still
have parser errors or fail its requested constraints.

Supplying `experiments/X` processes its independent original generations, each
with its retry family. Supplying `experiments/X/generations/Y` processes only Y's
logical generation. A retry-folder input also resolves to its original generation.
Detection uses `X/template/template.json`; no filename convention identifies retries.
Unrelated model-comparison runs remain separate sets.

The default for a new evaluation is `experiments/X/evaluations/Y/`, where Y is
the **original generation name**. Retry texts share its constraints index,
CoNLL-U folder, feature analysis, and satisfaction report. When a run already
has saved parses in `evaluations/deterministic_checks/X/Y/`, it continues in
that folder. If both locations exist, the experiment-local evaluation takes
priority. The choice is made for each original run.

With `parse --output-folder PATH`, experiment input writes to `PATH/Y/` and
generation input writes to `PATH`. Within the source experiment, put overrides
under `evaluations/` to keep templates and generations protected. For an
evaluation saved at a custom path, pass that path to `extract` and `check`.

```text
Y/
    constraints.json
    parses.jsonl
    conllus/
        <text_id>.conllu
    measurements.jsonl
    constraint_satisfaction.jsonl
```

`constraints.json` contains one `texts` entry per selected original request: its
text, request/attempt/configuration/repetition IDs, text hash, and frozen targets.
It records completeness, the selection policy, retry/source hashes, and excluded
duplicate counts. Each entry also preserves its actual `source_generation`,
`source_folder`, and `submission_id`; retry provenance is not lost when grouped.
Use the saved request's conditions, including its sampled lemma list; never
reconstruct targets from the current experiment template. The older prototype's
`sample_id`/manifest-condition format is also supported. Stable text IDs are
hashes of request/attempt IDs and are used only as filenames and join keys.
`parses.jsonl` has one row per selected `text_id`, in original request order.
It records parse status, errors, checksums, and parser and retry provenance.
When a table exists it is the source of parse metadata for that run. Older
evaluations without a table still load their `conllus/<text_id>.json` sidecars.
New parser outputs also include `# newdoc id`, `# sent_id`, and `# text` comments.
Saved-generation document IDs use the stable `text_id`; sentence IDs append a
one-based, four-digit number, such as `<text_id>-0001`. Standalone `parse-text`
uses a content-derived document ID. Sentence text comes from the original source,
preserving punctuation and spacing; internal line breaks become spaces so the
comment occupies one line. Token rows, multiword expansions, and empty nodes are
preserved. IDs are independent of processing batch size and worker scheduling.

### Add sentence comments to older saved parses

Earlier exports used Trankit's token-row converter directly, which omitted
sentence comments. Existing cached files remain reusable under `--only-new`.
There is no need to rerun inference to add the missing metadata:

```bash
python -m linguistic_eval annotate-conllu \
  --input evaluations/deterministic_checks \
  --output-folder evaluations/deterministic_checks_annotated
```

Input may be a single generation evaluation or a root containing multiple
evaluations. The output folder must be new and outside the source tree. The
command validates saved hashes and aligns surface FORMs with the original text
in `constraints.json`; it respects multiword tokens and skips empty nodes rather
than guessing punctuation spacing. Any alignment failure stops the export.
Original files stay unchanged. Copies retain parser/execution/request provenance,
update the CoNLL-U hashes in `parses.jsonl`, and record the source hashes and export
policy. Recorded parser errors remain errors.

The export writes the constraints index, parsed files, and parse table. Run
`check` on the exported generation or experiment folder to produce measurements
and reports for that copy. Checking and metadata export run without a model.

The Finnish backend enforces whitespace boundaries before POS/dependency tagging
and lemmatization. If its tokenizer fuses several written words into one word
token, the components receive fresh predictions. Sentence boundaries, source
spans, and existing multi-word-token expansions are preserved. Sidecars record
the policy and any repaired forms; no word-specific exceptions are used.

`check --input` accepts an experiment, a saved generation or an evaluation
folder. It validates each parse against the saved text and uses a measurement
record when its CoNLL-U checksum and extractor version match. Otherwise, it
measures the current parse. The resulting `measurements.jsonl` contains
deterministic counts keyed by `text_id`. The `constraint_satisfaction.jsonl`
report retains the source submission, run and attempt IDs. Parser failures and
stale parses produce unavailable results. Existing `feature_analysis/` files
are still eligible for reuse.

Pass a single run's evaluation folder when using `--constraints`,
`--feature-analysis` or `--output`. `--feature-analysis` can supply a table or
a directory containing a table or older per-text count files. `--output`
writes only the report at the requested path and can reuse measurements in place.

The optional `extract --input` accepts the same inputs as `check` as well as a
`conllus/` subfolder. For an indexed logical run it writes `measurements.jsonl`
in the run's evaluation folder. An `--output-folder` override moves that table
to the specified directory. At experiment scope it uses one subfolder per
generation. For standalone CoNLL-U without a run index, `extract` writes its
per-file JSON results in `feature_analysis/` or the requested output folder.

Old separately parsed retry folders are not processed as independent generations
when their consolidated parent index exists. A direct old retry evaluation input
redirects to that parent. Rerun parse before extracting/checking older data so the
logical generation selection is current.

## Matching and reports

- Lemmas match whole strings, case-sensitively, after removing `#` from both
  parsed and requested lemmas. No stemming, substring matching, or case folding.
- Morphological features match complete FEATS entries. `Case=Nom` does not match
  `Case=Acc,Nom`. Dependency relations and subtypes match exactly: `acl` does not
  match `acl:relcl`. POS uses UPOS; the three existing `*_headed_phrase` controls
  count roots of that POS.
- Presence, occurrence bounds, and token-proportion bounds use the saved target.
  Proportions divide by all integer-ID word rows, including punctuation/symbols.
- Sentence count uses CoNLL-U sentence boundaries. Word count excludes UPOS
  `PUNCT` and `SYM`. Multi-word-token headers and empty nodes never count again.
  Word FORMs are also split on whitespace when measuring lengths, so imported
  fused forms cannot inflate the maximum. Maximum word length is the number of
  Unicode characters in each component, including internal hyphens/digits, and
  excludes punctuation/symbol tokens. Linguistic checks on unrepaired fused word
  tokens are unavailable until re-parsing; their component lemmas are never guessed.
- Complex constructions, tree-depth metrics, and frequency/readability measures
  are not implemented in this first version. Requested unsupported controls
  receive explicit failure reasons, never a successful zero measurement.

Each report line retains its source IDs and contains `success` (0/1),
`satisfied_groups`, `satisfied_features`, `failed_groups`, `failed_features`, and
`failure_reasons`. Each failure records `feature`, `target`, and `realized_value`,
plus its group and an explanation when a measurement is unavailable/unsupported.
Word-length failures also list the offending written words and their character
counts under `words`, so the result can be traced back to the text.
Group names match generation's constraint categories. A group is satisfied only
if all its selected constraints pass; empty groups are omitted. Individual
features may pass within a group that fails overall. With no selected constraints,
valid analysis passes vacuously.

Missing parser output, missing annotations, malformed CoNLL-U, and stale feature
files cannot count as successful checks. Reports retain these errors explicitly
and use null rather than invented measurements. Operational errors give the CLI
exit status 1; ordinary target violations still give exit status 0 because the
check itself ran successfully.

## Replacement and incremental runs

`check` reuses valid measurements by default. Add `--only-new` to reuse existing
reports with matching inputs. An explicit `extract` recomputes counts by
default and supports `--only-new` to reuse compatible measurements. The first
check with the current checker version refreshes reports from older versions.
Run tables are rewritten with one row per text ID. With `parse --only-new`, valid parses
in older separate retry folders can also be reused into the consolidated folder,
leaving those older artifacts intact. When an older evaluation is parsed again,
reusable sidecar metadata is included in the new table. The first check after
that conversion refreshes the report using the table. During parsing, completed
rows are checkpointed in `parses.jsonl.partial` for `--only-new` to recover after
an interruption. A finished parse publishes the table and removes the checkpoint.
A new retry completion adds its text without reparsing unchanged original texts.
Changed text, CoNLL-U, constraints, or processing
versions are recomputed at the appropriate stage. Unchanged saved parses can be
reused without loading Trankit, which is useful for whole experiments.
Changing `--batch-size`, `--tokenizer-batch-size`, or `--tagger-batch-size` also
recomputes parses, since batch inference can affect annotations. Returning a neural
option to its omitted/default value recomputes parses too. Old sidecars without
these options are treated as passage batch size 1 and no neural overrides.
Changing worker/thread counts alone reuses successful parses with the same batch
size; their historical execution metadata is retained. To replace annotations
after changing devices, models, or other execution settings, omit `--only-new`.
Parser and measurement errors are retried. If results are removed or cease
being completed, rerunning the workflow removes their previously indexed parse
files and their rows in the measurement table and report. Run commands that
write to the same evaluation folder sequentially.

## Inspect one text or use Python

```bash
linguistic-eval parse-text --text "Koulussa lapset lukevat kirjoja."
linguistic-eval parse-text --input Finnish.txt --format conllu
```

```python
from linguistic_eval.trankit_support import TrankitParser
from linguistic_eval.parser_process import parse_folder
from linguistic_eval.parser_checks import check_folder

with TrankitParser() as parser:
    outputs = parse_folder("experiments/science_pilot", parser=parser, only_new=True)

for output in outputs:
    folder = output["output_folder"]
    check_folder(folder, only_new=True)
```

For CPU concurrency, import `TrankitParserPool` from
`linguistic_eval.trankit_support.parallel` and use it as the same context manager,
for example `TrankitParserPool(workers=4, threads=8, device='cpu')`.
`parse_folder`, `parse_experiment`, and `parse_generation` accept `batch_size=1`;
increase it to enable batching per worker. A single `TrankitParser` also exposes
`parse_many(texts)`, returning an ordered list of `{'result': ...}` or
`{'error': ...}` outcomes. Individual clients are sequential; the pool gives each
coordinator thread a separate model subprocess rather than sharing a client.
Both constructors accept `tokenizer_batch_size=None` and `tagger_batch_size=None`
as optional positive-integer overrides of the effective neural minibatch sizes.

Fluency/custom evaluation, filtering, and statistical analysis remain separate
future stages. An application-level coordinator can invoke generation followed
by these stages; orchestration does not belong in the generation package.
