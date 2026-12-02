"""Reader-facing age tables shared with the figure layout."""

from collections import defaultdict
from math import isclose, isfinite

from ..kfa_support.comparison import write_csv
from .categories import OVERALL_CATEGORY, OVERALL_FEATURE, REPORT_GROUPS
from .metrics import METRIC_ID, METRIC_LABEL


def number(value):
    """Accept native numbers and blank fields from a saved CSV."""
    return float(value) if value is not None and value != '' else float('nan')


def reported_rows(rows):
    """Yield the report score labels and rows with finite Wasserstein results."""
    for row in rows:
        key = tuple(row[field] for field in ('scope', 'category', 'subgroup'))
        if row['metric'] == METRIC_ID and key in REPORT_GROUPS and isfinite(number(row['distance_to_human'])):
            yield REPORT_GROUPS[key], row


def ordered_genres(genres):
    """Keep the textbook and non-textbook references in a fixed order."""
    genres = set(genres)
    pair = ['textbooks', 'non-textbooks']
    return [genre for genre in pair if genre in genres] + sorted(genres.difference(pair))


def genre_label(genre):
    return {'textbooks': 'Textbooks', 'whole': 'All registers'}.get(genre, genre.capitalize())


def closer_reference(by_genre):
    textbook = number(by_genre.get('textbooks', {}).get('distance_to_human'))
    non_textbook = number(by_genre.get('non-textbooks', {}).get('distance_to_human'))
    if not (isfinite(textbook) and isfinite(non_textbook)):
        return ''
    if isclose(textbook, non_textbook, rel_tol=0, abs_tol=1e-12):
        return 'Tie'
    return 'Textbooks' if textbook < non_textbook else 'Non-textbooks'


def write_age_reports(output, scores):
    """Write one comparison CSV per age, with reference registers side by side."""
    by_age = defaultdict(dict)
    for group, row in reported_rows(scores):
        if row['method'] != 'minmax' or row.get('reference_kind', 'tcbc') != 'tcbc':
            continue
        key = (group, int(row['sentences']), int(row['lemmas']), int(row['features']))
        by_age[row['reference_age']].setdefault(key, {})[row['reference_genre']] = row
    if not by_age:
        return
    directory = output / 'by_age'
    directory.mkdir(exist_ok=True)
    group_order = {group: index for index, group in enumerate(REPORT_GROUPS.values())}
    category_mean = REPORT_GROUPS[OVERALL_CATEGORY]
    feature_mean = REPORT_GROUPS[OVERALL_FEATURE]
    fields = {'distance_to_human': 'distance to reference', 'baseline_to_human': 'l0_f0 distance',
              'delta_from_baseline': 'change vs l0_f0', 'human_split_low': 'human 2.5th pct',
              'human_split_median': 'human median', 'human_split_high': 'human 97.5th pct',
              'times_human_median': 'times human median', 'times_human_upper_95': 'times human 97.5th pct',
              'reference_units': 'reference snippets', 'human_split_valid': 'valid human splits'}
    for age, comparisons in by_age.items():
        genres = ordered_genres({genre for rows in comparisons.values() for genre in rows})
        table = []
        for key in sorted(comparisons, key=lambda k: (group_order[k[0]], *k[1:])):
            group, sentences, lemmas, features = key
            by_genre = comparisons[key]
            label = next(iter(by_genre.values()))['reference_age_label']
            rendered = {'Age group': label, 'Score group': group, 'Metric': METRIC_LABEL,
                        'Requested sentences': sentences, 'Requested lemmas (L)': lemmas,
                        'Requested morphosyntactic features (F)': features,
                        'Measured features': next(iter(by_genre.values()))['n_features'],
                        'Closer reference by distance': closer_reference(by_genre)}
            macro = comparisons.get((category_mean, sentences, lemmas, features), {})
            for genre in genres:
                values = by_genre.get(genre, {})
                prefix = genre_label(genre)
                for field, heading in fields.items():
                    value = values.get(field)
                    if value is not None and field not in ('reference_units', 'human_split_valid'):
                        value = format(value, '.7g')
                    rendered[f'{prefix} — {heading}'] = value
                difference = ''
                if group == feature_mean and genre in by_genre and genre in macro:
                    difference = format(values['distance_to_human'] - macro[genre]['distance_to_human'], '.7g')
                rendered[f'{prefix} — feature mean minus category mean'] = difference
            table.append(rendered)
        write_csv(directory / f'{age}.csv', table)
