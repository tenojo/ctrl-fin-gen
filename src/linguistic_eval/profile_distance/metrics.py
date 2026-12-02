"""Shared feature scaling, empirical distances and category averages."""

import numpy as np

from .categories import FEATURE_GROUPS, OVERALL_CATEGORY, OVERALL_FEATURE

METRIC_ID = 'wasserstein'
METRIC_LABEL = 'Wasserstein-1 distance'


def fit_scaling(corpora, names, min_coverage):
    """Choose one feature set and min/max bounds for all supplied collections."""
    columns = {name: index for index, name in enumerate(names)}
    selected, bounds, coverage = [], [], []
    for category, subgroups in FEATURE_GROUPS.items():
        for subgroup, features in subgroups.items():
            for feature in features:
                index = columns.get(feature)
                arrays = [values[:, index] for values in corpora.values()] if index is not None else []
                valid = [values[np.isfinite(values)] for values in arrays]
                counts = [len(values) for values in valid] if arrays else [0] * len(corpora)
                observed = [values for values in valid if len(values)]
                lower = min(float(values.min()) for values in observed) if observed else None
                upper = max(float(values.max()) for values in observed) if observed else None
                if index is None:
                    reason = 'absent from feature inventory'
                elif any(n < 2 or n / len(values) < min_coverage for n, values in zip(counts, arrays)):
                    reason = 'insufficient valid observations in one or more collections'
                elif lower == upper:
                    reason = 'constant across the calibration pool'
                else:
                    reason = ''
                    selected.append(index)
                    bounds.append((lower, upper))
                for (corpus, values), n in zip(corpora.items(), counts):
                    coverage.append(dict(collection=corpus, category=category, subgroup=subgroup,
                                         feature=feature, valid=n, units=len(values),
                                         minimum=lower, maximum=upper, included=not reason, reason=reason))
    if not selected:
        raise ValueError('No mapped feature has nonconstant values and sufficient coverage.')
    lower, upper = np.asarray(bounds).T
    scaled = {name: (values[:, selected] - lower) / (upper - lower) for name, values in corpora.items()}
    return scaled, [names[index] for index in selected], coverage


def l2_normalize(values):
    """Use a common vector dimension; return the mask to align cluster IDs."""
    complete = np.isfinite(values).all(axis=1)
    vectors = values[complete]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms > 0, norms, 1), complete


def wasserstein(left, right):
    """Exact 1-D Wasserstein distance: integrate the absolute CDF difference."""
    # Walk across the pooled ordered observations. Ties have zero interval width.
    if not len(left) or not len(right):
        return np.nan
    observations = np.concatenate((left, right))
    order = np.argsort(observations)
    steps = np.where(order < len(left), 1 / len(left), -1 / len(right))
    return float(np.sum(np.diff(observations[order]) * np.abs(np.cumsum(steps)[:-1])))


def feature_distances(left, right):
    return np.array([wasserstein(a[np.isfinite(a)], b[np.isfinite(b)])
                     for a, b in zip(left.T, right.T)])


class ScoreGroups:
    """Aggregate feature distances by category and by feature count."""

    def __init__(self, features):
        columns = {name: index for index, name in enumerate(features)}
        self.categories = {}
        self.subgroups = {}
        for category, groups in FEATURE_GROUPS.items():
            category_indices = []
            for subgroup, names in groups.items():
                indices = [columns[name] for name in names if name in columns]
                category_indices.extend(indices)
                if subgroup and indices:
                    self.subgroups[(category, subgroup)] = indices
            if category_indices:
                self.categories[category] = category_indices
        self.feature_indices = [index for indices in self.categories.values() for index in indices]

    def scores(self, distances):
        """Accept a vector or a matrix of replicates. Preserve undefined draws."""
        category_scores = {('category', category, ''): distances[..., indices].mean(axis=-1)
                           for category, indices in self.categories.items()}
        result = {
            OVERALL_CATEGORY: np.mean(list(category_scores.values()), axis=0),
            OVERALL_FEATURE: distances[..., self.feature_indices].mean(axis=-1),
            **category_scores,
        }
        result.update({('subgroup', category, subgroup): distances[..., indices].mean(axis=-1)
                       for (category, subgroup), indices in self.subgroups.items()})
        return result

    def feature_count(self, scope, category, subgroup):
        if (scope, category, subgroup) in (OVERALL_CATEGORY, OVERALL_FEATURE):
            return len(self.feature_indices)
        if scope == 'category':
            return len(self.categories[category])
        return len(self.subgroups[(category, subgroup)])
