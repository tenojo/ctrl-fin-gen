"""Optional BOOK-cluster bootstrap; generations fixed, KFA measured on snippets.

Draw N books uniformly with replacement from N selected books. Retain every
snippet from each draw, with book multiplicity. The number of snippets varies;
there is no equal-count subsampling and no independent snippet bootstrap here.
Per-book moments give the same d as explicitly duplicating the snippet rows.
"""

import numpy as np

from .statistics import cohens_d, mean_variance


def summarize(samples, names, *, repetitions):
    rows = []
    for i, name in enumerate(names):
        valid = samples[np.isfinite(samples[:, i]), i]
        if len(valid):
            mean = float(valid.mean())
            sd = float(valid.std(ddof=1)) if len(valid) > 1 else None
            low, high = np.quantile(valid, [0.025, 0.975])
        else:
            mean = sd = low = high = None
        row = {'feature': name, 'repetitions': repetitions, 'valid_replicates': len(valid),
               'invalid_replicates': repetitions - len(valid), 'mean_d': mean, 'sd_d': sd,
               'percentile_2_5': low, 'percentile_97_5': high,
               'mcse_mean_d': sd / np.sqrt(len(valid)) if sd is not None else None,
               'proportion_positive': float(np.mean(valid > 0)) if len(valid) else None}
        for threshold in (0.2, 0.5, 0.8):
            row[f'proportion_abs_d_ge_{threshold}'] = float(np.mean(np.abs(valid) >= threshold)) if len(valid) else None
        rows.append(row)
    return rows


def bootstrap_books(generated_stats, grouped, center, names, *, repetitions,
                    seed=40, checkpoint_every=500, progress=None):
    if repetitions < 1 or checkpoint_every < 1:
        raise ValueError('Bootstrap repetitions and checkpoint interval must be positive.')
    n_books = grouped[0].shape[0]
    if n_books < 2:
        raise ValueError('Book bootstrap needs at least two books.')
    rng = np.random.default_rng(seed)
    samples = np.empty((repetitions, len(names)))
    convergence, previous = [], {}
    # One book draw per replicate makes the prefix reproducible when extending B
    # or changing the checkpoint interval. Feature extraction is never repeated.
    for start in range(0, repetitions, checkpoint_every):
        stop = min(start + checkpoint_every, repetitions)
        weights = np.zeros((stop - start, n_books))
        for row in weights:
            row[:] = np.bincount(rng.integers(n_books, size=n_books), minlength=n_books)
        moments = tuple(weights @ part for part in grouped)
        samples[start:stop], _ = cohens_d(generated_stats, mean_variance(moments, center))
        for row in summarize(samples[:stop], names, repetitions=stop):
            last = previous.get(row['feature'])
            for key in ('mean_d', 'percentile_2_5', 'percentile_97_5'):
                row['change_' + key] = (row[key] - last[key] if last and row[key] is not None and last[key] is not None else None)
            convergence.append(row)
            previous[row['feature']] = row
        if progress:
            progress(f'Book bootstrap: {stop}/{repetitions} replicates')
    return samples, summarize(samples, names, repetitions=repetitions), convergence
