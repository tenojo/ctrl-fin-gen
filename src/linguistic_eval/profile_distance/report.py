"""Orchestrate profile comparisons and write reviewable tables."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .._files import digest, write_json
from ..kfa_support.comparison import clean, write_csv
from ..kfa_support.parsebank import file_sha256
from .categories import EXCLUSIONS, FEATURE_GROUPS
from .corpora import TCBC_REFERENCE_SETS, Setting, load_collections
from .metrics import METRIC_ID, METRIC_LABEL, ScoreGroups, feature_distances, fit_scaling, l2_normalize
from .presentation import write_age_reports
from .resampling import bootstrap_distances, human_splits


def interval(values):
    valid = values[np.isfinite(values)]
    if not len(valid):
        return None, None, 0
    low, high = np.quantile(valid, [0.025, 0.975])
    return low, high, len(valid)


def split_summary(values):
    valid = values[np.isfinite(values)]
    if not len(valid):
        return None, None, None, 0
    low, median, high = np.quantile(valid, [0.025, 0.5, 0.975])
    return low, median, high, len(valid)


def ratio(distance, reference):
    if reference is None or reference <= 0 or not np.isfinite(distance):
        return None
    return distance / reference


def adjacent_settings(settings):
    """Compare neighboring observed levels on one axis at a time."""
    for axis, fixed in (('lemmas', 'features'), ('features', 'lemmas')):
        strata = defaultdict(list)
        for setting in settings:
            strata[getattr(setting, fixed)].append(setting)
        for group in strata.values():
            ordered = sorted(group, key=lambda setting: getattr(setting, axis))
            for before, after in zip(ordered, ordered[1:]):
                yield axis, before, after


def reference_comparison(scores, references):
    """Put distances on the same row so the reference sets can be compared directly."""
    columns = ('method', 'metric', 'sentences', 'lemmas', 'features', 'scope', 'category', 'subgroup', 'n_features')
    by_setting = defaultdict(dict)
    for row in scores:
        identity = tuple(row[key] for key in columns)
        by_setting[identity][row['reference_set']] = row['distance_to_human']
    for identity, distances in by_setting.items():
        finite = {key: distance for key, distance in distances.items() if np.isfinite(distance)}
        best = min(finite.values(), default=None)
        closest = ', '.join(key for key, distance in finite.items() if distance == best)
        yield dict(zip(columns, identity), closest_reference=closest,
                   **{reference.key: distances[reference.key] for reference in references})


def compare_profiles(generated_paths, reference_paths, *, output_root='analysis/KFA/profile_distance',
                     min_coverage=0.8, repetitions=0, split_repetitions=50, seed=40,
                     include_l2=False, plot=False, require_pilot_grid=False,
                     require_reference_grid=False, progress=None):
    """Score every supplied setting on a shared feature set and min–max scale."""
    if not 0 <= min_coverage <= 1 or min(repetitions, split_repetitions, seed) < 0:
        raise ValueError('Use coverage in [0, 1] and nonnegative repetitions and seed.')
    settings, references, corpora, clusters, names, inputs = load_collections(generated_paths, reference_paths)
    if require_pilot_grid:
        expected = {Setting(sentences, lemmas, features) for sentences in (10, 20)
                    for lemmas in (0, 1, 3, 5) for features in (0, 1, 3)}
        missing = expected.difference(settings)
        extra = set(settings).difference(expected)
        if missing or extra:
            raise ValueError(f'Expected the 24 pilot settings. Missing: {[s.name for s in sorted(missing)]}; '
                             f'unexpected: {[s.name for s in sorted(extra)]}.')
    if require_reference_grid:
        missing = [item.key for item in TCBC_REFERENCE_SETS if item not in references]
        extra = [item.key for item in references if item not in TCBC_REFERENCE_SETS]
        if missing or extra:
            raise ValueError(f'Expected the six TCBC reference sets. Missing: {missing}; unexpected: {extra}.')
    values, features, coverage = fit_scaling(corpora, names, min_coverage)
    del corpora  # The scaled matrices contain every observation used below.
    groups = ScoreGroups(features)
    methods = {'minmax': (values, clusters)}
    if include_l2:
        complete_values, complete_clusters, l2_values = {}, {}, {}
        for name, matrix in values.items():
            vectors, complete = l2_normalize(matrix)
            if len(vectors) < 2:
                raise ValueError(f'Fewer than two complete vectors for L2 in {name}. Use the min–max analysis.')
            complete_values[name], l2_values[name] = matrix[complete], vectors
            complete_clusters[name] = [group for group, keep in zip(clusters[name], complete) if keep]
        # This comparator lets readers distinguish the effect of L2 from the
        # effect of requiring complete vectors for a meaningful row norm.
        methods['minmax_complete'] = complete_values, complete_clusters
        methods['minmax_l2'] = l2_values, complete_clusters

    summaries, details, calibrations, contrasts = [], [], [], []
    reference_runs = [(selection, length, name) for selection, by_length in references.items()
                      for length, name in sorted(by_length.items())]
    for method, (collections, group_ids) in methods.items():
        # The generated-to-generated distance does not depend on the human reference.
        to_generated_baseline = {setting: feature_distances(collections[setting.name],
                                                            collections[Setting(setting.sentences, 0, 0).name])
                                 for setting in settings}
        for selection, sentences, reference_id in reference_runs:
            if progress:
                progress(f'Profile distance: {method}, {selection.label}, {sentences} sentences')
            reference_fields = dict(reference=reference_id, reference_set=selection.key, reference_label=selection.label,
                                    reference_age=selection.age_key, reference_age_label=selection.age_label,
                                    reference_genre=selection.register, reference_kind=selection.kind,
                                    reference_resampling_unit=selection.resampling_unit)
            names_at_length = [setting for setting in settings if setting.sentences == sentences]
            generated = {setting: collections[setting.name] for setting in names_at_length}
            reference, reference_clusters = collections[reference_id], group_ids[reference_id]
            baseline = Setting(sentences, 0, 0)
            baseline_matrix = generated[baseline]
            to_reference = {setting: feature_distances(matrix, reference) for setting, matrix in generated.items()}
            random_split, random_bootstrap = [np.random.default_rng(child) for child in
                                               np.random.SeedSequence([seed, sentences]).spawn(2)]
            split_results = list(human_splits(reference, reference_clusters, len(baseline_matrix), split_repetitions,
                                              random_split))
            if not split_results and split_repetitions and progress:
                progress(f'Human-to-human calibration unavailable for {reference_id}: '
                         f'fewer than two reference {selection.resampling_unit}s.')

            draws = {}
            if repetitions:
                prompt_ids = {setting: group_ids[setting.name] for setting in generated}
                draws = bootstrap_distances(generated, reference, prompt_ids, reference_clusters, repetitions,
                                            random_bootstrap, progress=progress)
            fields = dict(method=method, metric=METRIC_ID, sentences=sentences, **reference_fields)
            score_rows, feature_rows, split_rows, contrast_rows = comparison_rows(
                fields, generated, reference, baseline, groups, features,
                to_reference, to_generated_baseline, split_results, draws)
            summaries.extend(score_rows)
            details.extend(feature_rows)
            calibrations.extend(split_rows)
            contrasts.extend(contrast_rows)

    options = dict(min_coverage=min_coverage, bootstrap_repetitions=repetitions,
                   split_repetitions=split_repetitions, seed=seed, l2=include_l2, plot=plot,
                   require_pilot_grid=require_pilot_grid, require_reference_grid=require_reference_grid)
    hashes = {path.name: file_sha256(path) for path in sorted(Path(__file__).parent.glob('*.py'))}
    identity = dict(inputs=inputs, options=options, code_sha256=hashes)
    run_id = digest(json.dumps(identity, sort_keys=True))[:20]
    output = Path(output_root).resolve() / run_id
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'scores.csv', summaries)
    write_csv(output / 'feature_distances.csv', details)
    write_csv(output / 'feature_coverage.csv', coverage)
    write_csv(output / 'human_splits.csv', calibrations)
    write_csv(output / 'adjacent_contrasts.csv', contrasts)
    if len(references) > 1:
        write_csv(output / 'reference_comparison.csv', list(reference_comparison(summaries, references)))
    write_age_reports(output, summaries)
    if plot:
        from .plots import plot_distances
        plot_distances(output, summaries)
    group_membership = {category: {subgroup or 'all': members for subgroup, members in subgroups.items()}
                        for category, subgroups in FEATURE_GROUPS.items()}
    write_json(output / 'analysis.json', clean(dict(
        id=run_id, **identity, categories=group_membership, excluded_by_design=EXCLUSIONS,
        references={selection.key: dict(label=selection.label, kind=selection.kind, register=selection.register,
                                        resampling_unit=selection.resampling_unit, collections=by_length)
                    for selection, by_length in references.items()},
        eligible_features=features, numpy=np.__version__,
        normalization='Shared feature-wise min/max across all supplied human and generated corpora and lengths.',
        metrics={METRIC_ID: METRIC_LABEL},
        aggregation={'overall': 'Equal weight per available category after averaging within categories.',
                     'overall_feature_mean': 'Equal weight per eligible feature across categories.'},
        missing='Univariate distances use valid values. The two complete-case variants share the same rows; zero vectors stay zero.',
        resampling='Human reference by TCBC book or generic document. Generated texts by saved lemma/theme assignment, otherwise by request. Bounds and eligibility are fixed.',
        human_splits='Random disjoint halves of reference clusters. Draw equally sized samples of snippets without replacement, up to baseline n per half.',
        human_split_summary='Empirical percentiles 2.5, 50 and 97.5. Ratios divide the distance to human by the median or upper percentile.',
        reference_units='Full-length reference snippets, each weighted equally. Generated units are whole outputs grouped by requested length.',
    )))
    return dict(output=str(output), settings=len(settings), reference_sets=len(references),
                methods=list(methods), metrics=[METRIC_ID], features=len(features))


def comparison_rows(fields, generated, reference, baseline, groups, features,
                    to_reference, to_generated_baseline, split_results, draws):
    """Format the distances for one reference, length and normalization."""
    summaries, details, calibrations, contrasts = [], [], [], []
    human_ranges = {}
    empty = np.empty(0)
    if split_results:
        sizes, distances = zip(*split_results)
        for key, values in groups.scores(np.asarray(distances)).items():
            scope, category, subgroup = key
            human_ranges[key] = split_summary(values)
            for replicate, (size, distance) in enumerate(zip(sizes, values), 1):
                calibrations.append(dict(**fields, replicate=replicate, scope=scope, category=category,
                                         subgroup=subgroup, units_per_half=size, distance=distance))
    baseline_distances = to_reference[baseline]
    baseline_scores = groups.scores(baseline_distances)
    human_counts = np.isfinite(reference).sum(axis=0)
    for setting, matrix in generated.items():
        keys = dict(**fields, lemmas=setting.lemmas, features=setting.features, collection=setting.name)
        distances = to_reference[setting]
        to_baseline = to_generated_baseline[setting]
        direct_scores = groups.scores(to_baseline)
        delta_draws = groups.scores(draws[setting] - draws[baseline]) if draws else {}
        for key, distance in groups.scores(distances).items():
            scope, category, subgroup = key
            low, high, valid_draws = interval(delta_draws.get(key, empty))
            human_low, median, human_high, valid_splits = human_ranges.get(key, (None, None, None, 0))
            baseline_distance = baseline_scores[key]
            summaries.append(dict(**keys, scope=scope, category=category, subgroup=subgroup,
                                  n_features=groups.feature_count(*key), generated_units=len(matrix),
                                  reference_units=len(reference), baseline_units=len(generated[baseline]),
                                  distance_to_human=distance, baseline_to_human=baseline_distance,
                                  delta_from_baseline=distance - baseline_distance,
                                  distance_to_generated_baseline=direct_scores[key],
                                  delta_ci_low=low, delta_ci_high=high, bootstrap_valid=valid_draws,
                                  human_split_low=human_low, human_split_median=median, human_split_high=human_high,
                                  human_split_valid=valid_splits, times_human_median=ratio(distance, median),
                                  times_human_upper_95=ratio(distance, human_high)))
        generated_counts = np.isfinite(matrix).sum(axis=0)
        for index, feature in enumerate(features):
            details.append(dict(**keys, feature=feature, generated_valid=generated_counts[index],
                                human_valid=human_counts[index], distance_to_human=distances[index],
                                baseline_to_human=baseline_distances[index],
                                delta_from_baseline=distances[index] - baseline_distances[index],
                                distance_to_generated_baseline=to_baseline[index]))
    for axis, before, after in adjacent_settings(generated):
        differences = groups.scores(to_reference[after] - to_reference[before])
        contrast_draws = groups.scores(draws[after] - draws[before]) if draws else {}
        for key, difference in differences.items():
            scope, category, subgroup = key
            low, high, valid = interval(contrast_draws.get(key, empty))
            contrasts.append(dict(**fields, axis=axis, before=before.name, after=after.name, scope=scope,
                                  category=category, subgroup=subgroup, delta_to_human=difference,
                                  delta_ci_low=low, delta_ci_high=high, bootstrap_valid=valid))
    return summaries, details, calibrations, contrasts
