# GPU parsing of generated texts

This project keeps its own Trankit backend and parser environment. Corpus
cleaning belongs to the independent `finnish-conllu-cleaner` project; it is
not imported or executed here.

CPU is the default. Select CUDA with `--device cuda`,
`TrankitParser(device='cuda')`, or `CTRL_FIN_GEN_TRANKIT_DEVICE=cuda`.
CUDA selection fails if no GPU is available. One worker uses one visible GPU,
respecting Slurm's `CUDA_VISIBLE_DEVICES`.

## CSC Roihu setup

Roihu GPU nodes use ARM CPUs and GH200 GPUs. Create the environment on
`roihu-gpu.csc.fi` using CSC's CUDA PyTorch module, not the laptop's environment:

```bash
module load python-pytorch/2.10
python -m venv --system-site-packages ".venv-trankit-cuda"
python scripts/setup_trankit.py --device cuda \
  --env-dir ".venv-trankit-cuda" --skip-smoke-test
```

The CUDA profile retains the module's PyTorch and explicitly overrides
upstream Trankit's `torch<=2.0.1` declaration. It installs the other pinned NLP
dependencies and verifies model hashes; global `pip check` is not used for
that module overlay. CPU setup retains its pinned PyTorch and `pip check`.
The CUDA profile supports Python 3.11/3.12, CPU setup Python 3.11.

Run a sample in an allocated GPU job, with the same module loaded:

```bash
source .venv-trankit-cuda/bin/activate
export PYTHONPATH="$PWD/src"
export CTRL_FIN_GEN_TRANKIT_PYTHON="$PWD/.venv-trankit-cuda/bin/python"
export CTRL_FIN_GEN_TRANKIT_CACHE="$PWD/.cache/trankit-large-tdt"
srun python -m linguistic_eval parse-text --device cuda \
  --text 'Koulussa lapset lukevat kirjoja.'

# Parse saved completed generations, preserving frozen request/provenance data:
srun python -m linguistic_eval parse --device cuda \
  --input-folder experiments/EXPERIMENT --batch-size 8
```

Use absolute worker/cache paths when running from elsewhere. Normal parsing
is offline and records resource/library/device provenance. Modern PyTorch's
legacy checkpoint override is confined to the CUDA worker after model-hash
verification. A target GPU sample remains necessary to establish compatibility.

## CPU threads and progress

Omitted `--threads` uses `SLURM_CPUS_PER_TASK`, otherwise one CPU tensor-operation
thread per worker. An explicit value overrides this. This controls PyTorch
intra-operation threads and OpenMP/MKL settings, not GPU threads.
On CPU, `--workers N` runs independent model processes and divides that total
thread budget between them. Each process needs memory for its own model.
CUDA requires `--workers 1` (the default); it does not orchestrate multiple GPUs.

`--batch-size` batches whole passages in one model call, using separate paragraphs
and checked character spans to map results back to their inputs. It defaults to 1.
Batch failures fall back to individual parsing, releasing CUDA cached memory
first. Increase gradually and measure on representative 10/20-sentence texts;
Python preprocessing/tree decoding still run sequentially within each model.

That passage count is separate from Trankit's neural minibatch limits. For the
pinned Finnish large-model GPU backend, these default to 3 tokenizer windows and
8 tagging/dependency sentences. To increase the actual neural batches, use for
example:

```bash
srun python -m linguistic_eval parse --device cuda --threads 8 \
  --input-folder experiments/EXPERIMENT --batch-size 64 \
  --tokenizer-batch-size 12 --tagger-batch-size 32 --only-new
```

The numbers passed to these two flags are effective sizes, after accounting for
Trankit's internal large-model reductions. They default to the upstream settings
when omitted. Startup reports actual sizes; provenance records requested and
effective values. Changing either flag invalidates `--only-new` parse reuse,
including when reverting to defaults. Larger sizes increase memory requirements
and may change annotations; this example is not a measured throughput optimum.

```bash
srun python -m linguistic_eval benchmark --device cuda \
  --input-folder experiments/EXPERIMENT --limit 32 --batch-sizes 1 4 8 \
  --output build/parsing_benchmark_gpu.json
```

The benchmark performs real inference on saved texts without creating evaluation
artifacts. It separates startup and warm-up from measured inference and reports
throughput, errors, fallbacks, and annotation differences against the first setting.
The optional output path must be new. See the
[parsing guide](../README.md#faster-parsing) for CPU comparisons and cache behavior.

The model is loaded once per worker, inference mode stays enabled, and upstream
Trankit uses FP16 on GPU. Seeds/deterministic algorithms are retained, but
CPU/GPU, cross-version, and cross-batch-size predictions are not guaranteed
identical. Inspect
actual utilization with CSC's job monitor, `seff JOB_ID`, or `nvidia-smi`.

Logs on flushed stderr show the current generation/text or filename, device,
CPU threads, elapsed time and progress. JSON/CoNLL-U on stdout remains clean.
The first parse includes model startup. Use separate output folders for
independent jobs; omit `--only-new` when intentionally replacing old parses.

References: [CSC Roihu](https://docs.csc.fi/computing/systems-roihu/),
[PyTorch module](https://docs.csc.fi/apps/pytorch/),
[virtual environments](https://docs.csc.fi/support/tutorials/python-usage-guide/),
[GPU monitoring](https://docs.csc.fi/support/tutorials/gpu-ml/).
