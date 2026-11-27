"""KFA's sample-size-weighted Cohen's d and reusable per-book moments.

Positive d means a higher generated-corpus mean. Each valid unit has equal weight.
Nulls are excluded feature by feature; zero is an observed value, not missingness.
No min-max scaling is needed: shared positive affine scaling leaves d unchanged.
"""

import numpy as np


def moments(matrix, center=None):
    """(valid n, sum(x-center), sum((x-center)^2)), independently per column."""
    valid = np.isfinite(matrix)
    if center is None:
        n = valid.sum(axis=0)
        center = np.divide(np.where(valid, matrix, 0).sum(axis=0), n,
                           out=np.zeros(matrix.shape[1]), where=n > 0)
    residuals = np.where(valid, matrix - center, 0)
    return (valid.sum(axis=0).astype(float), residuals.sum(axis=0),
            np.square(residuals).sum(axis=0)), center


def mean_variance(moment, center):
    n, total, squares = moment
    offset = np.divide(total, n, out=np.zeros_like(total), where=n > 0)
    mean = np.where(n > 0, center + offset, np.nan)
    # Tiny negative residual sums of squares can result from floating point math.
    variance = np.divide(np.maximum(0, squares - total * offset), n - 1,
                         out=np.full_like(total, np.nan), where=n > 1)
    return n, mean, variance


def cohens_d(generated, reference):
    """Each argument is (n, mean, sample variance); supports rows of replicates."""
    ng, mg, vg = generated
    nr, mr, vr = reference
    with np.errstate(invalid='ignore', divide='ignore'):
        pooled_variance = ((ng - 1) * vg + (nr - 1) * vr) / (ng + nr - 2)
        pooled_sd = np.sqrt(pooled_variance)
        d = (mg - mr) / pooled_sd
    valid = (ng >= 2) & (nr >= 2) & (pooled_sd > 0)
    return np.where(valid, d, np.nan), np.where(valid, pooled_sd, np.nan)


def book_moments(matrix, book_ids):
    """Aggregate snippet observations by book, without changing the KFA unit."""
    if len(book_ids) != len(matrix) or any(not book for book in book_ids):
        raise ValueError('Every reference unit needs a retained book ID.')
    books = sorted(set(book_ids))
    index = {book: i for i, book in enumerate(books)}
    groups = np.asarray([index[book] for book in book_ids])
    _, center = moments(matrix)
    valid = np.isfinite(matrix)
    residuals = np.where(valid, matrix - center, 0)
    grouped = []
    for values in (valid.astype(float), residuals, np.square(residuals)):
        totals = np.zeros((len(books), matrix.shape[1]))
        np.add.at(totals, groups, values)
        grouped.append(totals)
    return books, tuple(grouped), center


def magnitude(value):
    absolute = abs(value)
    return 'large' if absolute >= 0.8 else 'medium' if absolute >= 0.5 else 'small' if absolute >= 0.2 else 'below_small'


def comparison_rows(generated, reference, names, *, min_nonzero_fraction=0):
    if not 0 <= min_nonzero_fraction <= 1:
        raise ValueError('min_nonzero_fraction must be between zero and one.')
    gm, gc = moments(generated)
    rm, rc = moments(reference)
    gs, rs = mean_variance(gm, gc), mean_variance(rm, rc)
    ds, pooled = cohens_d(gs, rs)
    rows = []
    for i, name in enumerate(names):
        ng, nr = int(gs[0][i]), int(rs[0][i])
        nonzero_g = int((np.isfinite(generated[:, i]) & (generated[:, i] != 0)).sum())
        nonzero_r = int((np.isfinite(reference[:, i]) & (reference[:, i] != 0)).sum())
        fraction = (nonzero_g + nonzero_r) / (ng + nr) if ng + nr else 0
        reason = ('insufficient_valid_units' if min(ng, nr) < 2 else
                  'zero_pooled_variance' if not np.isfinite(ds[i]) else
                  'below_min_nonzero_fraction' if fraction < min_nonzero_fraction else '')
        rows.append({
            'feature': name, 'n_generated': ng, 'n_reference': nr,
            'missing_generated': len(generated) - ng, 'missing_reference': len(reference) - nr,
            'nonzero_generated': nonzero_g, 'nonzero_reference': nonzero_r,
            'mean_generated': gs[1][i], 'mean_reference': rs[1][i],
            'sd_generated': np.sqrt(gs[2][i]), 'sd_reference': np.sqrt(rs[2][i]),
            'pooled_sd': pooled[i], 'd': ds[i], 'abs_d': abs(ds[i]),
            'magnitude': magnitude(ds[i]) if np.isfinite(ds[i]) else None,
            'included': not reason, 'exclusion_reason': reason,
        })
    return rows, gs, rs


def leave_one_book_out(generated_stats, grouped, center, books, names):
    """Hold generations fixed; omit each TCBC book's entire set of snippets."""
    all_moments = tuple(part.sum(axis=0) for part in grouped)
    baseline, _ = cohens_d(generated_stats, mean_variance(all_moments, center))
    omitted = tuple(total - part for total, part in zip(all_moments, grouped))
    ds, _ = cohens_d(generated_stats, mean_variance(omitted, center))
    rows = []
    for j, book in enumerate(books):
        for i, name in enumerate(names):
            valid = bool(np.isfinite(ds[j, i]) and np.isfinite(baseline[i]))
            rows.append({'book_id': book, 'feature': name, 'd_without_book': ds[j, i],
                         'delta_d': ds[j, i] - baseline[i],
                         'sign_changed': bool(np.sign(ds[j, i]) != np.sign(baseline[i])) if valid else None,
                         'magnitude_changed': magnitude(ds[j, i]) != magnitude(baseline[i]) if valid else None})
    return rows
