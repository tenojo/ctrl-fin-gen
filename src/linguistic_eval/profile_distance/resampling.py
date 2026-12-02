"""Disjoint reference splits and clustered intervals for baseline contrasts."""

import numpy as np

from .corpora import cluster_indices
from .metrics import feature_distances


def human_splits(reference, reference_ids, sample_size, repetitions, rng):
    """Split source clusters first, then draw equal samples of their snippets."""
    groups = list(cluster_indices(reference_ids).values())
    if len(groups) < 2:
        return
    for _ in range(repetitions):
        permuted = rng.permutation(len(groups))
        halves = np.array_split(permuted, 2)
        left, right = [np.concatenate([groups[index] for index in half]) for half in halves]
        size = min(sample_size, len(left), len(right))
        a = reference[rng.choice(left, size, replace=False)]
        b = reference[rng.choice(right, size, replace=False)]
        yield size, feature_distances(a, b)


def bootstrap_distances(generated, reference, prompt_ids, reference_ids, repetitions, rng, *, progress=None):
    """Reuse the same reference clusters and matched prompt blocks across settings.

    Group prompt IDs by their observed settings. Sampling within each such
    group preserves paired blocks and independently samples exclusive blocks.
    """
    by_setting = {setting: cluster_indices(prompt_ids[setting]) for setting in generated}
    membership = {}
    for setting, groups in by_setting.items():
        for prompt in groups:
            membership.setdefault(prompt, []).append(setting)
    strata = {}
    for prompt, settings in membership.items():
        strata.setdefault(tuple(settings), []).append(prompt)

    reference_groups = list(cluster_indices(reference_ids).values())
    if len(reference_groups) < 2 or any(len(groups) < 2 for groups in by_setting.values()):
        raise ValueError('Bootstrap requires at least two clusters per generated setting and two reference clusters.')
    result = {setting: [] for setting in generated}
    for replicate in range(1, repetitions + 1):
        chosen_groups = rng.integers(len(reference_groups), size=len(reference_groups))
        human_draw = reference[np.concatenate([reference_groups[index] for index in chosen_groups])]
        draw = {setting: [] for setting in generated}
        for settings, prompts in strata.items():
            chosen = [prompts[index] for index in rng.integers(len(prompts), size=len(prompts))]
            for setting in settings:
                draw[setting].extend(by_setting[setting][prompt] for prompt in chosen)
        for setting, indices in draw.items():
            result[setting].append(feature_distances(generated[setting][np.concatenate(indices)], human_draw))
        if progress and (replicate % 50 == 0 or replicate == repetitions):
            progress(f'  Bootstrap: {replicate}/{repetitions} draws')
    return {setting: np.asarray(draws) for setting, draws in result.items()}
