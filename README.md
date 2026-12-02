# ctrl-fin-gen

Controlled Finnish text generation for education and research. The workflow is:
**choose a system template → prepare content and controls → create experiments
and frozen requests → generate → collect → evaluate**.

See the [target experiment workflow](WORKFLOW.md) for the planned stages,
experiment-local results, and comparisons with generated and reference corpora.
[AGENTS.md](AGENTS.md) is the central entry point for agents working in this repo.

For the planned third-grade science experiment, follow the
[pilot workflow](docs/pilot.md). It records the completed word/theme runs and
the remaining steps for the 24 experimental conditions.

## 1. Choose or define a system template

Start in [`conditions/system_templates/`](conditions/system_templates/README.md).
A system template defines the available controls, their defaults and permitted
ranges, the audience, and the prompt layout. It is the reusable specification
from which experiments are prepared.

| File in a system-template folder | What to define |
| --- | --- |
| `template.json` | Unique template ID/version, catalogue references, allowed controls, bounds, defaults, and editable fields |
| `system.txt` | Instructions applying to the complete response, including output format |
| `user_prefix.txt` | General task, such as writing reading-comprehension materials |
| `prompt_layout.txt` | Placement of length, vocabulary, morphosyntax, audience, theme, and reminder sections |
| `user_reminder.txt` | Closing instructions |

Use an existing folder, or copy it to a new named folder and give the derivative
its own `template_id`. Edit its exposed controls and prompt files before creating
experiments. Control definitions and Finnish feature wording come from
[`conditions/linguistic_controls/`](conditions/README.md); select existing keys
rather than duplicating their definitions. Template authoring currently means
editing these files; there is no template-creation wizard.

The pilot uses `third_grade_science_pilot_actual`: 0–5 lemmas, up to three
morphosyntactic targets from its five-feature pool, and sentence counts within
10–20. Those bounds permit values; the experiment chooses the actual levels.
For example, `--sentences 10 10` requests exactly ten sentences.

Requires Python 3.10+. Install and run commands from the repository root, where
the CLI finds `conditions/` and `experiments/`:

```bash
python -m pip install -e .
ctrl-fin-gen --help
```

`python -m ctrl_fin_gen` is an equivalent entry point. No credentials are needed
for template validation or local preparation.

## 2. Prepare the words, themes, and optional features

Choose how each text will receive its content:

| Intended inputs | Preparation route |
| --- | --- |
| One fixed lemma list and theme | Supply `--lemmas` / `--lemmas-file` and `--prompt` when creating the experiment |
| Random lemma draws without themes or corpus-level occurrence targets | Use `create --vocabulary-pool ... --sample-lemmas ... --selection-scope request` |
| Reusable, stratified word sets and LLM-selected themes | Use the separate `sample` workflow below |
| Stratified morphosyntactic feature sets | Prepare a separate `sample` run with `--kind features --method random` |

For an LLM sampler, preparation loads/normalizes a pool, assigns occurrence
targets, and saves settings. Execution then selects actual words and themes:

```bash
ctrl-fin-gen sample prepare build/example_words_3 \
  --source data/pilot_actual/test_word_list.csv --where selected=1 \
  --items-per-generation 3 --generations 1000 --kind lemmas --method llm \
  --backend openai --model gpt-6-luna --reasoning-effort none
ctrl-fin-gen sample run build/example_words_3
ctrl-fin-gen sample report build/example_words_3
```

Only the LLM `sample run` command above makes model requests. Preparation and
reporting are local. For the pilot, **reuse the completed sampling runs** instead
of repeating this example. A sampler's `--generations 1000` means 1,000 content
assignments, not 1,000 reading texts already generated.

`selections.jsonl` stores the actual chosen items and, for LLM lemma sampling,
themes. Reuse these rows across lengths and optional feature conditions. A
sampling `manifest.json` stores targets/settings; using it as a new sampler's
source samples new assignments. The [sampling guide](docs/sampling.md) explains
normalization, occurrence tolerances, random sampling, and recovery.

## 3. Create and preview the realized experiment

For a fixed set of inputs, choose values exposed by the system template:

```bash
ctrl-fin-gen create science_example \
  --template third_grade_science_pilot_actual \
  --sentences 10 10 --lemmas metsä puu lehti \
  --linguistic-controls Case=Ine PronType=Rel --pos-controls SCONJ \
  --prompt "Kirjoita metsäretkestä, jolla lapset tutkivat puita." \
  --preview
```

Preview prints the realized settings and exact system/user messages without
writing an experiment. Remove `--preview` to save it. Audience defaults come
from the template; `--audience` overrides them when allowed. Unsupported controls
and values outside the template bounds fail during preparation.

`create --condition FILE.json` accepts reusable input values; explicit CLI values
override them. Omitted values use template defaults. An empty `--lemmas`,
`--linguistic-controls`, `--syntax-controls`, or `--pos-controls` explicitly clears
that category. Empty controls add no presence or absence instruction. See
[condition-file examples](conditions/inputs.md).

The saved experiment lives under `experiments/science_example/template/`, with
the realized values, input selection, prompt snapshots, selected definitions, and
references/hashes for its source system template and catalogues. A new experiment
can copy values using `--copy-from science_example` with the same source template.
Changed source definitions require a new experiment for new submissions;
existing submissions resume their frozen requests.

## 4. Freeze the requests for the experiment

For a fixed experiment, `generate --samples N` prepares N requests from the saved
values before contacting a provider. With fixed lemmas and a fixed theme, all N
requests use those same inputs. Request-scoped vocabulary draws are frozen here.

For an experiment with a **different sampled word list, theme, and feature set
per text**, supply completed sampling builds to the same `create` command:

```bash
ctrl-fin-gen create pilot_actual_l3_f1_s10 \
  --template third_grade_science_pilot_actual \
  --lemma-sampling build/pilot_actual/lemmas_3 \
  --feature-sampling build/pilot_actual/features_1 \
  --sentences 10 10 --preview
```

This validates every assignment and shows the request count, source coverage
reports, and three example prompts. Remove `--preview` to save the experiment
and its complete request plan. Omit `--feature-sampling` for no morphosyntactic
instruction; no absent-feature build is needed. The zero-lemma build still
supplies its saved themes.

Rows are paired by matching selection IDs; counts must match. The source builds
remain unchanged. `create` freezes exact prompts and per-text conditions in
`experiments/NAME/requests.jsonl`, with hashes and provenance in
`request_plan.json`. The template explicitly marks varying fields as
`per_request`, rather than representing the first row as the entire experiment.
Inline lemma/feature selections and a replacement theme conflict with this mode.

`generate` automatically uses this saved plan and inherits its request count.
See the [pilot workflow](docs/pilot.md#6-materialize-the-experiments-and-request-plans)
for preparing all 24 cells through `create`.

## 5. Run the generation

Set `OPENAI_API_KEY` in the environment used to run generation. For the fixed
example above, submit a batch:

```bash
ctrl-fin-gen generate science_example \
  --name luna_batch --backend openai --model gpt-6-luna \
  --reasoning-effort none --max-output-tokens 2000 --samples 5 --batch
```

This command starts model work. `--max-output-tokens` is the output budget,
separate from the requested sentence count. Choose it to accommodate the intended
length; a token limit does not enforce ten or twenty sentences.

For an experiment created from samplings, omit `--requests` and `--samples`:
the experiment's frozen plan and count are used automatically. An explicit
`--samples` must match that count. Other experiments can still reuse an external
plan with `--requests PATH/requests.jsonl --samples N`. For sequential requests
omit `--batch`; add `--stream` to
display text as it arrives. `--batch` and `--stream` are mutually exclusive.
Model/parameter compatibility is checked by the service.

Generation supports OpenAI and Gemini (`google_cloud` is a Gemini alias). The
sampler also supports a vLLM Responses server; that adapter is not registered for
the text-generation CLI. See the [CLI and provider reference](docs/cli.md) for
Gemini installation, provider settings, request reuse, and recovery.

New inference adapters implement the shared `Provider` operations for settings,
request formatting, execution, result translation, and recovery where applicable.
Register a working adapter in the provider package. [Provider interface](src/ctrl_fin_gen/providers/base.py)

## 6. Check progress and collect the generations

```bash
ctrl-fin-gen status science_example luna_batch
ctrl-fin-gen collect science_example luna_batch
```

Batch collection downloads available native output/error records and writes
normalized outcomes matched to their requests. Repeat collection as needed;
it is safe to repeat. Immediate/streaming runs save terminal outcomes as they
arrive. Generation keeps incomplete texts, refusals, and failures too.

Each submission lives in `experiments/EXPERIMENT/generations/NAME/`:

| Artifact | Purpose |
| --- | --- |
| `manifest.json` | Frozen model/settings, experiment snapshot, source references, request-plan hash |
| `requests.jsonl` | Exact prompts, per-text realized conditions, request/configuration IDs and repetition indices |
| `results.jsonl` | Returned text, terminal status, usage and request/attempt identifiers |
| `state.json` | Progress and batch job information |
| `attempts.jsonl`, `events.jsonl` | Attempt history, retries, streaming evidence, recovery checkpoints |
| `provider/` | Native requests, responses, streams, batch inputs, and downloaded files |

`results.jsonl` is the collected generation dataset. Join it to `requests.jsonl`
using `request_id` within the submission; retain `attempt_id` when counting
outcomes. For varied-input plans, the request's conditions are the per-text
targets. The manifest's experiment snapshot does not replace them.

Resume an interrupted submission with its saved settings:

```bash
ctrl-fin-gen generate science_example --resume luna_batch
```

Resume preserves terminal outcomes and does not redraw content or automatically
replace failed/incomplete texts. Unknown remote outcomes stop for review;
`--retry-unknown` explicitly permits another attempt. See
[recovery details](docs/cli.md#recovery-and-request-reuse).

Retry unsuccessful requests automatically, without selecting request IDs:

```bash
ctrl-fin-gen generate 'pilot_actual_*' --resume luna_batch_v1 \
  --retry-mode stream --retry-invalid --retry-unknown
```

`--retry-invalid` selects failed/incomplete/refused/cancelled outcomes.
`--retry-unknown` selects unresolved requests without a terminal outcome. Use
either flag alone or both together. Use `--retry-mode batch` for batch retries.
The quoted pattern applies the operation to every matching experiment; an exact
experiment name works too.

Add `--preview` for local counts without model calls. Model/settings and prompts
are inherited, retry run names are automatic, and successes from earlier retries
are skipped. Known running work is not duplicated. See the
[retry workflow](docs/cli.md#retry-saved-experiments-by-outcome).

## 7. Analyze the saved texts

Generation and evaluation are separate. After configuring the optional Finnish
parser, parse the saved texts and check them against the frozen controls.

```bash
linguistic-eval parse --input-folder experiments/science_example --only-new
linguistic-eval check --input experiments/science_example --only-new
```

An original generation and its retries form one logical generation. The pipeline
selects one completed text per original request and writes one combined evaluation
under the original generation name. New evaluations go under the experiment's
`evaluations/` folder. Runs already evaluated in `evaluations/deterministic_checks/`
continue using that location. Pass the experiment to each command to pick up
both layouts. Use `--allow-incomplete` for deliberate partial analysis.

`check` computes or reuses the deterministic counts it needs and saves them in
`measurements.jsonl` beside `constraint_satisfaction.jsonl`. The optional
`extract` command precomputes the same counts. KFA extracts its own linguistic
features from the saved parses for corpus comparisons.

The [linguistic-evaluation guide](src/linguistic_eval/README.md) covers parser
setup, per-text constraint checks, provenance, and output locations. CPU setup
uses `python3.11 scripts/setup_trankit.py`; GPU setup has a
[separate guide](src/linguistic_eval/trankit_support/GPU.md).
Parsing supports `--workers 4 --threads 8` for four CPU model processes sharing
an eight-thread budget, or `--device cuda --batch-size 8` for batched GPU parsing.
Defaults remain one worker and one text per call. Each CPU worker loads its own
model. The [throughput guide](src/linguistic_eval/README.md#faster-parsing) covers
memory, passage and neural batching, and incremental reuse.
`--tokenizer-batch-size` and `--tagger-batch-size` independently control the actual
neural minibatches; passage `--batch-size` alone leaves those internal limits
unchanged. Their defaults remain upstream values.
New CoNLL-U exports include document IDs, sentence IDs, and original sentence text
comments. Older saved parses can receive these comments without inference using
`linguistic-eval annotate-conllu`; see the
[metadata export workflow](src/linguistic_eval/README.md#add-sentence-comments-to-older-saved-parses).

[KFA extraction and corpus comparison](src/linguistic_eval/kfa_support/README.md)
consume saved parses. Preview a cohort by run, requested controls and measured
outcomes before extracting its features. [Cohort selector](src/linguistic_eval/kfa_support/README.md#preview-a-generated-cohort)

To compare with a reference corpus such as news, give KFA a CoNLL-U directory,
corpus name and register. TCBC has its own age and genre filters. [Reference corpus input](src/linguistic_eval/kfa_support/README.md#add-a-reference-corpus)

Save named cohorts, references, and analysis settings in one comparison file
to repeat KFA and profile-distance analyses across experiments or runs. [Comparison files](src/linguistic_eval/kfa_support/COMPARISON_FILES.md)

The [linguistic profile distance workflow](src/linguistic_eval/profile_distance/README.md)
uses cached features from TCBC and generic references to compare batches across constraint settings.
MAUVE, fluency evaluation and reading-comprehension question generation remain later work.
Keep the complete generation pool when defining evaluated subsets.

For interactive review, open [constraint_satisfaction.ipynb](notebooks/constraint_satisfaction.ipynb),
select the saved evaluation root and generation, and use **Restart Kernel → Run All**
in the `ctrl` kernel. Install its optional dependencies from
`requirements/notebooks.txt` (Matplotlib, pandas, ipywidgets and SciPy).

The six views cover success by constraint family, success versus control counts,
individual-feature/triplet difficulty, natural versus requested feature
occurrence, top-20 KFA effects against the same-length l0_f0 baseline, and
conditional control–feature correlations. Statistical buttons run local model
fits, bootstrap intervals and permutation/FDR families on the saved data.
Full KFA extraction runs in memory; generation and parsing are never launched.
Automatic exports remain deferred, and detailed tables are in the appendix.

All notebook-specific functions are together in
[notebooks/constraint_report/](notebooks/constraint_report/README.md), with a file
map for loading, summaries, models, resampling, plots and UI wiring. Core
linguistic measurements remain reusable in `src/linguistic_eval/`. GLUE success
colours are retained. After editing a helper, restart the notebook kernel.

## Development and further documentation

The CLI uses ordinary functions in `src/ctrl_fin_gen/`; independent analysis
lives in `src/linguistic_eval/`. Preparation and prompt rendering require no API
client. Run the offline tests after installation:

```bash
python -m unittest discover -s tests -v
```

See [test coverage](tests/README.md), [template authoring](conditions/system_templates/README.md),
[condition inputs](conditions/inputs.md), [sampling](docs/sampling.md),
[CLI/provider details](docs/cli.md), and the [pilot workflow](docs/pilot.md).
