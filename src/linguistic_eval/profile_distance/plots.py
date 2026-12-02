"""Plot length-matched profiles for TCBC registers and named reference corpora."""

from collections import defaultdict
from math import isfinite

from .categories import OVERALL_CATEGORY, OVERALL_FEATURE, REPORT_GROUPS
from .metrics import METRIC_ID, METRIC_LABEL
from .presentation import genre_label, number, ordered_genres, reported_rows


def plot_distances(output, rows):
    from matplotlib import rc_context

    figures, maxima = defaultdict(list), defaultdict(float)
    overall_labels = {REPORT_GROUPS[OVERALL_CATEGORY], REPORT_GROUPS[OVERALL_FEATURE]}
    for group, row in reported_rows(rows):
        method = row['method']
        reference_group = row['reference_set'] if row.get('reference_kind') == 'reference' else row['reference_age']
        figures[reference_group, method, group].append(row)
        scale_key = method, 'Overall' if group in overall_labels else group
        maxima[scale_key] = max(maxima[scale_key], number(row['distance_to_human']), number(row['human_split_high']))

    # Keep labels searchable and selectable in the exported SVG.
    with rc_context({'svg.fonttype': 'none'}):
        for (reference_group, method, group), selected in figures.items():
            directory = output / 'figures' / reference_group / (METRIC_ID if method == 'minmax' else f'{METRIC_ID}_{method}')
            directory.mkdir(parents=True, exist_ok=True)
            name = group.lower().replace(' (', '-').replace(')', '').replace(' ', '-')
            upper = maxima[method, 'Overall' if group in overall_labels else group] * 1.05
            plot_profile(directory / f'{name}.svg', selected, group, upper)


def plot_profile(path, rows, group, upper):
    from matplotlib.backends.backend_svg import FigureCanvasSVG
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    panels = defaultdict(list)
    for row in rows:
        panels[int(row['sentences']), row['reference_genre']].append(row)
    lengths = sorted({length for length, _ in panels})
    genres = ordered_genres({genre for _, genre in panels})
    lemma_counts = sorted({int(row['lemmas']) for row in rows})
    feature_counts = sorted({int(row['features']) for row in rows})
    colors = {count: f'C{index % 10}' for index, count in enumerate(feature_counts)}
    figure = Figure(figsize=(5.2 * len(genres), 2.9 * len(lengths) + 1.1), layout='constrained')
    FigureCanvasSVG(figure)
    generic = rows[0].get('reference_kind') == 'reference'
    heading = rows[0]['reference_label' if generic else 'reference_age_label']
    figure.suptitle(f'{heading} · {group} · {METRIC_LABEL}', fontsize=14)
    axes = figure.subplots(len(lengths), len(genres), sharex=True, sharey=True, squeeze=False)

    legend = [Line2D([], [], color=colors[count], marker='o', label=f'F = {count}') for count in feature_counts]
    has_range = False
    for row_index, length in enumerate(lengths):
        for column_index, genre in enumerate(genres):
            axis = axes[row_index, column_index]
            panel_title = f'{length} sentences'
            if not generic:
                panel_title += f' · {genre_label(genre)}'
            axis.set_title(panel_title, fontsize=11)
            panel = panels[length, genre]
            if not panel:
                axis.text(.5, .5, 'Reference unavailable', ha='center', va='center', transform=axis.transAxes)
                axis.set_axis_off()
                continue
            has_range |= plot_panel(axis, panel, colors)
            axis.set(xticks=lemma_counts, ylim=(0, upper or None))
            axis.grid(axis='y', alpha=.2)
    legend.append(Line2D([], [], color='0.35', linestyle='--', label='Generated baseline (l0_f0)'))
    if has_range:
        legend.append(Patch(color='0.85', label='Central 95% human–human split range'))
    figure.legend(handles=legend, loc='outside lower center', ncols=min(5, len(legend)), fontsize=9)
    figure.supxlabel('Requested lemmas (L)')
    figure.supylabel(METRIC_LABEL)
    figure.savefig(path)


def plot_panel(axis, rows, colors):
    baseline = next(row for row in rows if int(row['lemmas']) == int(row['features']) == 0)
    low, high = (number(baseline[key]) for key in ('human_split_low', 'human_split_high'))
    has_range = isfinite(low) and isfinite(high)
    if has_range:
        axis.axhspan(low, high, color='0.85', zorder=0)
    axis.axhline(number(baseline['baseline_to_human']), color='0.35', linestyle='--')
    lines = defaultdict(list)
    for row in rows:
        lines[int(row['features'])].append((int(row['lemmas']), number(row['distance_to_human'])))
    for count, points in sorted(lines.items()):
        lemmas, distances = zip(*sorted(points))
        axis.plot(lemmas, distances, marker='o', color=colors[count])
    return has_range
