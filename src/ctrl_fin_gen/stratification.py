"""Assign occurrence targets without choosing any per-generation combinations.

Items are stable strings: lemmas, linguistic feature codes, or IDs representing
feature combinations. Each item can be selected at most once per generation.
This module performs no model calls and knows nothing about prompt wording.
"""

import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass


def _integer(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{label} must be an integer of at least {minimum}.')


def occurrence_tolerance(target):
    """Return the shared 5% tolerance, rounded up to at least one occurrence."""
    _integer(target, 'Occurrence target')
    return max(1, (target + 19) // 20)


def _items(values):
    if isinstance(values, (str, bytes)):
        raise ValueError('Supply a collection of item names, not a single string.')
    try:
        result = list(values)
    except TypeError:
        raise ValueError('Supply a collection of item names.') from None
    if any(not isinstance(item, str) or not item.strip() or item != item.strip() for item in result):
        raise ValueError('Sampling items must be nonempty strings without surrounding whitespace.')
    if len(set(result)) != len(result):
        raise ValueError('Sampling items must be distinct.')
    return result


@dataclass(frozen=True)
class Stratification:
    """A reusable target allocation; no realized combinations are stored here."""
    number_of_generations: int
    number_of_features: int
    targets: dict
    seed: int | None = None

    def __post_init__(self):
        _integer(self.number_of_generations, 'Number of generations', 1)
        _integer(self.number_of_features, 'Number of features')
        if not isinstance(self.targets, Mapping):
            raise ValueError('Occurrence targets must map item names to counts.')
        names = _items(self.targets)
        if self.number_of_features > len(names):
            raise ValueError('The pool cannot supply that many distinct features per generation.')
        for count in self.targets.values():
            _integer(count, 'Occurrence target')
            if count > self.number_of_generations:
                raise ValueError('An item cannot occur in more generations than requested.')
        if sum(self.targets.values()) != self.number_of_generations * self.number_of_features:
            raise ValueError('Occurrence targets must total generations times features per generation.')
        if self.seed is not None:
            _integer(self.seed, 'Stratification seed')
        object.__setattr__(self, 'targets', dict(self.targets))


def stratify(source, number_of_features, number_of_generations=1000, *, seed=0):
    """Return occurrence targets from item names or an existing allocation.

    A sequence receives balanced floor/ceiling counts. A seeded shuffle decides
    which items receive the extra occurrences, avoiding a source-order bias.
    A mapping supplies explicit counts, and a Stratification can be reused if
    its dimensions match. Targets describe selections, not occurrences in the
    eventual generated texts. Empty pools are valid only for zero-feature runs.
    """
    _integer(number_of_generations, 'Number of generations', 1)
    _integer(number_of_features, 'Number of features')
    _integer(seed, 'Stratification seed')
    if isinstance(source, Stratification):
        if (source.number_of_generations, source.number_of_features) != (number_of_generations, number_of_features):
            raise ValueError('The supplied stratification has different generation/feature counts.')
        return Stratification(source.number_of_generations, source.number_of_features, source.targets, source.seed)
    if isinstance(source, Mapping):
        return Stratification(number_of_generations, number_of_features, source)
    names = _items(source)
    if number_of_features > len(names):
        raise ValueError('The pool cannot supply that many distinct features per generation.')
    low, remainder = divmod(number_of_generations * number_of_features, len(names)) if names else (0, 0)
    extras = set(random.Random(seed).sample(names, remainder))
    targets = {item: low + (item in extras) for item in names}
    return Stratification(number_of_generations, number_of_features, targets, seed)


def validate_selection(plan, items):
    """Validate a single model-selected combination without changing its items."""
    names = _items(items)
    if len(names) != plan.number_of_features:
        raise ValueError('The selection has the wrong number of features.')
    if set(names) - set(plan.targets):
        raise ValueError('The selection contains items outside the source pool.')
    return names


def random_selection(plan, selections, *, seed=0):
    """Draw the next distinct item set while preserving exact marginal targets.

    Items needed in every remaining generation are mandatory. Other items are
    drawn without replacement, weighted by their remaining occurrence counts.
    This prevents end-of-run allocation dead ends. A seed plus the selection
    index makes interrupted/resumed runs reproduce the same choices. This is
    randomized stratified selection, not uniform sampling over all schedules.
    """
    _integer(seed, 'Sampling seed')
    selections = list(selections)
    left = plan.number_of_generations - len(selections)
    if left <= 0:
        raise ValueError('All planned selections have already been drawn.')
    counts = Counter(item for selection in selections for item in validate_selection(plan, selection))
    remaining = {item: target - counts[item] for item, target in plan.targets.items()}
    if any(count < 0 or count > left for count in remaining.values()):
        raise ValueError('Previous selections cannot satisfy the remaining occurrence targets.')
    rng = random.Random(f'{seed}:{len(selections)}')
    chosen = [item for item, count in remaining.items() if count == left]
    while len(chosen) < plan.number_of_features:
        eligible = [item for item, count in remaining.items() if count > 0 and item not in chosen]
        chosen.append(rng.choices(eligible, weights=[remaining[item] for item in eligible], k=1)[0])
    rng.shuffle(chosen)
    return chosen


def stratification_report(plan, selections):
    """Compare actual selections to targets, allowing ceil(5%), at least one.

    The tolerance is a reporting threshold, not permission to silently replace
    model choices. Reports can describe a partial run; complete distinguishes
    a final allocation from work still in progress.
    """
    selections = list(selections)
    if len(selections) > plan.number_of_generations:
        raise ValueError('There are more selections than planned generations.')
    counts = Counter(item for selection in selections for item in validate_selection(plan, selection))
    items = {}
    for item, target in plan.targets.items():
        tolerance = occurrence_tolerance(target)
        difference = counts[item] - target
        items[item] = {
            'target': target, 'actual': counts[item], 'difference': difference,
            'allowed_deviation': tolerance, 'within_tolerance': abs(difference) <= tolerance,
        }
    return {
        'number_of_generations': plan.number_of_generations,
        'number_of_features': plan.number_of_features,
        'completed_generations': len(selections),
        'complete': len(selections) == plan.number_of_generations,
        'within_tolerance': all(item['within_tolerance'] for item in items.values()),
        'items': items,
    }
