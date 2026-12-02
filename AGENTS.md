# Instructions for agents

Read [WORKFLOW.md](WORKFLOW.md) for the project’s target direction and [README.md](README.md) for the current commands. Use [MAINTENANCE_AUDIT.md](MAINTENANCE_AUDIT.md) for specific refactor candidates and compatibility concerns. Follow the user’s requested scope and distinguish proposals from implemented behavior.

## Where to work

| Area | Location |
| --- | --- |
| Conditions, prompt templates and control catalogues | `conditions/` |
| Experiment creation, lemma and feature sampling, generation, retries and provider adapters | `src/ctrl_fin_gen/` |
| Saved-run selection, parsing, constraint checks, feature extraction and reusable analysis | `src/linguistic_eval/` |
| KFA extraction and comparison, plus profile distances | `src/linguistic_eval/kfa_support/` and `src/linguistic_eval/profile_distance/` |
| Constraint notebook UI, plots and notebook-specific analysis | `notebooks/constraint_report/` |
| Offline tests and their scope | [tests/README.md](tests/README.md) |

Keep notebook-specific helpers beside the notebook. Reuse stable data readers and linguistic measurements from the packages when multiple workflows need them. Put study choices in templates, conditions, or a small optional analysis definition a person can edit. Keep pilot values out of generic parsers, readers, and metrics.

## Artifact and analysis conventions

- Work from the frozen request when checking constraints or building a cohort. Preserve every original request, completion, attempt and retry link. For multiple backends, keep each named run and its effective settings distinguishable.
- Keep each generated text traceable from its parse, checks, features and later labels. Reuse the existing `text_id` and its experiment/run scope. Preserve book/document IDs and sentence spans when working with reference snippets. Use verified request or assignment IDs for matched analyses.
- Keep constraint failure, unavailable analysis and absence of a request distinct. Keep deterministic detector values and KFA vectors semantically separate. Preserve definitions, denominators, missing-value handling and statistical units when refactoring.
- Place new evaluation results with their experiment when implementing the target layout. Prefer grouped, inspectable tables, essential metadata and relative paths. Reuse existing identifiers and formats before adding manifests or hashes. Introduce validation and checksums for specific needs, and retain necessary compatibility with saved data.
- Keep TCBC’s book, register and age information. Design new reference-corpus inputs around CoNLL-U plus basic metadata so they can be used without adopting the TCBC layout. LLM judging and fluency scoring remain future work.

## Making changes

Inspect the working tree and preserve changes and saved experiments unrelated to the task. Use local previews, fixtures and saved artifacts for normal development. Run live generation, model downloads, GPU jobs or destructive artifact migrations only when the task authorizes them. Keep human-facing guidance in tracked files and check links from the README.

Run relevant offline tests in the existing project environment. From the repository root, the suite can run with `PYTHONPATH=src python -m unittest discover -s tests -q`. Use the `ctrl` environment when checking notebooks or optional analysis dependencies if it is available. Consolidate tests that cover the same invariant, and keep distinct recovery, integrity and statistical cases. Update the workflow guide when a command, file location or analysis contract changes.
