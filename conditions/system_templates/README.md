# System templates

Each named subfolder defines a reusable generation specification: prompt layout,
system/user text, exposed controls, and permitted tuning ranges. Control definitions
are shared from `../linguistic_controls/`; they are not copied into system folders.

Users create a new system template here when they need different controls or
bounds. Copy a source template into a new named folder, give it a distinct ID,
and edit that definition while preserving the source. A generation request only
changes exposed values; it does not expand the system template.

The supplied pilots' `system.txt` requests only the generated Finnish text,
without introductory phrases, headings, explanations, or Markdown wrappers.
Length constraints apply to the complete response. This system instruction is
separate from the user prompt's specific constraints.

Experiments save their own prompt snapshots. Updating a source `system.txt`
applies to newly created experiments; existing experiments and submissions keep
their saved prompts. To use the new default with the same conditions, create a
new experiment with `--copy-from` (unless its selection explicitly overrides the
system prompt).

See [the three-tier model](../README.md).

## Author a template before realizing experiments

1. Choose an existing template close to the intended task. For the current pilot,
   use `third_grade_science_pilot_actual/` directly. For a different experiment
   specification, copy a folder to a new named sibling.
2. Set a unique `template_id` in `template.json` and maintain its
   `template_version`. The folder name is how the CLI can find it; the JSON ID
   and version are its recorded identity. Adjust relative catalogue paths if
   moving it outside this directory.
3. Choose catalogue categories and their `allowed_controls`. Set per-category
   `count_range`, `default_items`, and default occurrence requirements. Use
   `selection_limits` for a combined cap across morphology, syntax, and POS.
4. Expose the required length measures and their bounds. `allow_disable` permits
   a null value; `default: null` means the request must explicitly supply the
   length if that experiment needs it. A range such as 10–20 permits intermediate
   values too; the experiment design chooses its discrete levels separately.
5. Set `request_fields.audience` and `request_fields.prompt` defaults and whether
   they are tunable. Edit `system.txt`, `user_prefix.txt`, and `user_reminder.txt`
   for the general task, output format, and closing instructions. Individual
   sampled themes belong in realized requests' `prompt` values.
6. Keep the text-file references in `prompts` consistent with the actual files.
   Edit `prompt_layout.txt` and `section_groups` to place the exposed categories.
   Use supported placeholders from an existing template; arbitrary template
   expressions are not supported.
7. Validate representative concrete conditions using `create --preview` before
   saving experiments or submitting generation.

For example, with the existing pilot template:

```bash
ctrl-fin-gen create template_check \
  --template third_grade_science_pilot_actual --sentences 10 10 \
  --lemmas metsä puu lehti --linguistic-controls Case=Ine \
  --syntax-controls nsubj --pos-controls SCONJ \
  --prompt "Kirjoita lasten metsäretkestä." --preview
```

This reads and validates the template and prints the complete messages. It does
not create `experiments/template_check/` or call a provider. Repeat with empty
control lists and the other planned length to check the intended baselines.
An empty selection omits its instruction; it does not prohibit that property.

## Realize values and prepare the requests

`create` without `--preview` saves one realized experiment under
`experiments/NAME/template/`. It does not ask a model to invent the template or
create an experimental matrix. Its `--condition` input supplies choices, not a
replacement system-template definition.

For fixed inputs, `generate --samples N` repeats that realized condition. For
saved sampler rows with different words/themes/features per text, use
`create --lemma-sampling DIR [--feature-sampling DIR]`. Creation pairs and
validates the assignments, then saves the complete plan with the experiment.
`generate` automatically uses that plan and its count. See the complete
[pilot preparation workflow](../../docs/pilot.md) and
[CLI reference](../../docs/cli.md).
