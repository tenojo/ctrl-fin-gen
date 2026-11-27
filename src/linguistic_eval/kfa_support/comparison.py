"""Save reviewable KFA, influence and optional bootstrap results."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np

from .._files import digest, write_json
from .bootstrap import bootstrap_books
from .corpus import load_corpus
from .parsebank import file_sha256
from .statistics import comparison_rows, book_moments, leave_one_book_out


def clean(value):
    """JSON/CSV never contain NaN or Infinity; undefined values become null/blank."""
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(clean(rows))
    temporary.replace(path)


def pooled_descriptives(manifest):
    """Additive descriptive rates only; never substitute these for KFA's d."""
    totals = manifest['totals']
    result = {'counts': totals, 'rates': {}}
    for field in ('deprel_counts', 'morph_counts', 'upos_counts', 'root_pos_counts'):
        result['rates'][field] = {key: value / totals['tokens'] for key, value in totals[field].items()}
    result['rates']['lv_counts'] = {key: value / totals['sentences'] for key, value in totals['lv_counts'].items()}
    if totals.get('parsebank_counts') and totals['words']:
        result['rates']['parsebank_counts'] = {key: value / totals['words'] for key, value in totals['parsebank_counts'].items()}
    return result


def compare_corpora(generated_path, reference_path, *, output_root='analysis/KFA',
                    experiment=None, repetitions=0, seed=40, checkpoint_every=500,
                    influence=True, min_nonzero_fraction=0, progress=None):
    if repetitions < 0:
        raise ValueError('Bootstrap repetitions cannot be negative.')
    generated, g, _ = load_corpus(generated_path)
    reference, r, book_ids = load_corpus(reference_path)
    if generated['feature_names'] != reference['feature_names']:
        raise ValueError('The two corpora have different feature inventories.')
    for key in ('implementation', 'parsebank', 'fused_forms', 'syllable_policy'):
        if generated.get(key) != reference.get(key):
            raise ValueError(f'The two corpora use different {key}; re-extract with matching policies/resources.')
    if repetitions and reference['kind'] != 'tcbc':
        raise ValueError('This book bootstrap requires a TCBC reference corpus.')
    names = generated['feature_names']
    settings = {'bootstrap_repetitions': repetitions, 'seed': seed,
                'checkpoint_every': checkpoint_every, 'book_influence': influence,
                'min_nonzero_fraction': min_nonzero_fraction}
    statistic_hashes = {name: file_sha256(Path(__file__).with_name(name)) for name in
                        ('statistics.py', 'bootstrap.py', 'comparison.py')}
    identity = {'generated': generated['corpus_id'], 'reference': reference['corpus_id'],
                'settings': settings, 'statistics_code_sha256': statistic_hashes}
    comparison_id = digest(json.dumps(identity, sort_keys=True))[:20]
    experiment = experiment or generated['selection'].get('experiment', 'comparison')
    if not experiment or experiment in ('.', '..') or Path(experiment).name != experiment:
        raise ValueError('Experiment output name must be a single folder name.')
    output = Path(output_root).resolve() / experiment / comparison_id
    output.mkdir(parents=True, exist_ok=True)
    rows, generated_stats, _ = comparison_rows(g, r, names, min_nonzero_fraction=min_nonzero_fraction)
    rows.sort(key=lambda row: (not row['included'], -row['abs_d'] if np.isfinite(row['abs_d']) else float('inf')))
    write_csv(output / 'kfa.csv', rows)
    grouped = center = books = None
    if reference['kind'] == 'tcbc' and (influence or repetitions):
        books, grouped, center = book_moments(r, book_ids)
    if influence and books:
        write_csv(output / 'book_influence.csv', leave_one_book_out(generated_stats, grouped, center, books, names))
    if repetitions:
        samples, summary, convergence = bootstrap_books(
            generated_stats, grouped, center, names, repetitions=repetitions, seed=seed,
            checkpoint_every=checkpoint_every, progress=progress)
        np.savez_compressed(output / 'book_bootstrap_samples.npz', d=samples, feature_names=np.array(names))
        write_csv(output / 'book_bootstrap.csv', summary)
        write_csv(output / 'bootstrap_convergence.csv', convergence)
    metadata = {
        'comparison_id': comparison_id, **identity,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'numpy': np.__version__,
        'generated_manifest': str(Path(generated_path).resolve()),
        'reference_manifest': str(Path(reference_path).resolve()),
        'd_definition': '(mean_generated - mean_reference) / sqrt(((ng-1)*vg + (nr-1)*vr)/(ng+nr-2))',
        'd_origin': 'TCBC_tools.FeatureExtraction.cohensdForSubcorps formula; feature-specific missing-value handling added.',
        'unit_weighting': 'Equal weight per valid snippet/text; longer books intentionally supply more snippets.',
        'bootstrap_definition': ('Off' if not repetitions else
            'Draw J TCBC books with replacement; retain all their snippets with multiplicity; generations fixed. Percentiles describe conditional TCBC-composition sensitivity.'),
        'bootstrap_stratification': 'None: books are sampled uniformly within the chosen subcorpus.',
        'bootstrap_rng': 'numpy.random.default_rng (PCG64); one J-book draw per replicate',
        'feature_catalog': generated['feature_catalog'],
        'generated_selection': generated['selection'], 'reference_selection': reference['selection'],
        'generated_unit_size': generated['snippet_sentences'], 'reference_unit_size': reference['snippet_sentences'],
        'fused_forms_policy': generated['fused_forms'],
        'syllable_policy': generated.get('syllable_policy'),
        'reference_books': books, 'generated_units': len(g), 'reference_units': len(r),
        'notes': ['Missing values excluded separately for each feature; inspect n and missing counts.',
                  'Constant features with zero pooled SD have undefined d, even when both means are zero.',
                  'SMOG is unavailable on 10/20-sentence snippets; it is never reported as an observed zero.',
                  'POS MATTR may be unavailable on many short units; no fallback to shorter windows.',
                  'Bootstrap percentiles are conditional on the fixed generation set and the selected book population; snippets are not independent resampling units.'],
    }
    write_json(output / 'comparison.json', clean(metadata))
    write_json(output / 'pooled_descriptives.json', clean({
        'generated': pooled_descriptives(generated), 'reference': pooled_descriptives(reference)}))
    # Freeze the exact input manifests beside the comparison, including cache paths.
    write_json(output / 'generated_corpus.json', generated)
    write_json(output / 'reference_corpus.json', reference)
    return {'comparison_id': comparison_id, 'output': str(output), 'features': len(names),
            'included_features': sum(row['included'] for row in rows), 'bootstrap_repetitions': repetitions}
