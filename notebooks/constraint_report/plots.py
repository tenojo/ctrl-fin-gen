"""Labelled Matplotlib views and notebook selectors for constraint reports.

Reads the reporting layer's in-memory records. No exports or inference. Keep
report_views.heatmaps unchanged: it contains the user's GLUE rate colour scheme.
"""

from collections import defaultdict
from contextvars import ContextVar
from html import escape

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from . import data as report
from linguistic_eval.kfa_support.inventory import DEPRELS, MORPH, POS

FACTOR_LABELS = {'lemma_count': 'Required lemmas', 'feature_count': 'Required morphosyntactic controls',
                 'target_sentences': 'Requested sentences'}
METRIC_LABELS = {'words': 'Words per text', 'sentences': 'Realized sentences per text',
                 'characters': 'Characters per text (including whitespace)',
                 'characters_no_whitespace': 'Characters per text (excluding whitespace)',
                 'words_per_sentence': 'Words per sentence', 'mean_word_characters': 'Characters per word',
                 'sentence_deviation': 'Realized − requested sentences'}
FEATURE_LABELS = {'MATTR': 'Lexical diversity (MATTR)', 'MLS': 'Tokens per sentence',
                  'NOUN': 'Nouns', 'VERB': 'Verbs', 'ADJ': 'Adjectives', 'PRON': 'Pronouns',
                  'SCONJ': 'Subordinating conjunctions', 'PronType=Rel': 'Relative pronouns',
                  'Case=Ine': 'Inessive case', 'PartForm=Pres': 'Present participles',
                  'acl:relcl': 'Relative clauses', 'nsubj': 'Nominal subjects',
                  'ccomp': 'Clausal complements', 'advcl': 'Adverbial clauses'}
FAMILY_LABELS = {'vocabulary_constraints': 'Lemma requirements', 'linguistic_constraints': 'Morphosyntax',
                 'syntax_tree_constraints': 'Morphosyntax', 'part_of_speech_constraints': 'Morphosyntax'}
RATE_FEATURES = set(DEPRELS + MORPH + POS) | {'NOUN_Phrase', 'VERB_Phrase', 'ADJ_Phrase'}
COLORS = ['#667085', '#0072B2', '#D55E00', '#009E73', '#CC79A7']
_PANEL_OUTPUT = ContextVar('constraint_report_output', default=None)


def level(value):
    return 'Absent' if value == 0 else str(value)


def setting_label(row):
    return f"Lemmas: {level(row['lemma_count'])} · Morphosyntax: {level(row['feature_count'])} · {row['target_sentences']} sentences"


def _select_generation(rows, generation):
    names = sorted({row['generation'] for row in rows})
    if generation is None:
        if len(names) > 1:
            raise ValueError('Select a generation; plots must not pool independent runs.')
        generation = names[0] if names else None
    return [row for row in rows if row['generation'] == generation]


def show_content(content):
    """Put content in one output location, including on the first widget draw."""
    from IPython.display import display
    output = _PANEL_OUTPUT.get()
    if output is None:
        display(content)
    else:
        output.append_display_data(content)


def show_figure(fig):
    # Deregister before display so the inline backend cannot display it again.
    plt.close(fig)
    show_content(fig)


def _empty(ax, message='No applicable observations'):
    ax.text(.5, .5, message, ha='center', va='center', transform=ax.transAxes, color='#667085')
    ax.set_axis_off()


def _matrix(ax, values, rows, columns, *, signed=False, limit=None, labels=None, cmap=None):
    values = np.asarray(values, dtype=float)
    if signed:
        finite = values[np.isfinite(values)]
        limit = max(1e-6, float(np.max(np.abs(finite)))) if limit is None and finite.size else (limit or 1)
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        cmap = plt.get_cmap(cmap or 'RdBu_r').copy()
        kwargs = {'norm': norm}
    else:
        cmap = plt.get_cmap(cmap or 'Reds').copy()
        kwargs = {'vmin': 0, 'vmax': 100}
    cmap = cmap.with_extremes(bad='#e9ecef')
    artist = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, aspect='auto', **kwargs)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    for i in range(len(rows)):
        for j in range(len(columns)):
            value = values[i, j]
            caption = (labels[i][j] if labels is not None else f'{value:+.1f}' if signed else f'{value:.1f}%') if np.isfinite(value) else '—'
            rgba = artist.cmap(artist.norm(value)) if np.isfinite(value) else (1, 1, 1, 1)
            linear = [c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4 for c in rgba[:3]]
            luminance = .2126*linear[0] + .7152*linear[1] + .0722*linear[2]
            ax.text(j, i, caption, ha='center', va='center', fontsize=9,
                    color='white' if luminance < .179 else 'black')
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    return artist


def _family(check):
    if check['group'] == 'length_constraints':
        return 'Sentence count' if check['feature'] == 'number_of_sentences' else 'Other length'
    return FAMILY_LABELS.get(check['group'], 'Other controls')


def failure_compilation(records, *, tolerance=0):
    """One observation per requested family/text; unavailable is not a failure."""
    cells = {}
    for row in records:
        cell = cells.setdefault(row['setting'], {**{k: row[k] for k in (*report.FACTORS, 'generation', 'setting')},
                                               'texts': 0, 'unavailable': 0, 'families': {}})
        cell['texts'] += 1
        cell['unavailable'] += not row['analysis_ok']
        families = defaultdict(list)
        for check in report.tolerant_checks(row['checks'], tolerance):
            families[_family(check)].append(check['status'])
        for name, statuses in families.items():
            total = cell['families'].setdefault(name, {'requested': 0, 'measured': 0, 'failed': 0})
            total['requested'] += 1
            if all(status in ('passed', 'failed') for status in statuses):
                total['measured'] += 1
                total['failed'] += any(status == 'failed' for status in statuses)
    return list(cells.values())


def failure_overview(records, *, generation=None, target_sentences=None, tolerance=1):
    rows = _select_generation(records, generation)
    targets = sorted({r['target_sentences'] for r in rows})
    if target_sentences is None:
        if len(targets) > 1:
            raise ValueError('Select a requested sentence count for the failure comparison.')
        target_sentences = targets[0] if targets else None
    rows = [r for r in rows if r['target_sentences'] == target_sentences]
    comparisons = [failure_compilation(rows, tolerance=n) for n in (0, tolerance)]
    families = [name for name in ('Lemma requirements', 'Morphosyntax', 'Sentence count', 'Other length', 'Other controls')
                if any(name in r['families'] for r in comparisons[0])]
    labels = [name.replace('Lemma requirements', 'Lemma\nrequirements').replace('Sentence count', 'Sentence\ncount')
              for name in families] + ['Analysis\nunavailable']
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, .4*len(comparisons[0])+1.8)), sharey=True, layout='constrained')
    for ax, cells, title in zip(axes, comparisons, ('Strict sentence count', f'Sentence count loosened to ±{tolerance}')):
        cells = sorted(cells, key=lambda r:(r['lemma_count'], r['feature_count']))
        if not cells:
            _empty(ax); continue
        values = []
        for row in cells:
            vv = []
            for family in families:
                count = row['families'].get(family, {})
                n = count.get('measured', 0)
                vv.append(100*count['failed']/n if n else np.nan)
            vv.append(100*row['unavailable']/row['texts'])
            values.append(vv)
        image = _matrix(ax, values, [f"L={r['lemma_count']} · F={r['feature_count']}" for r in cells], labels)
        ax.set_title(title, fontweight='bold')
    if rows:
        fig.colorbar(image, ax=axes.tolist(), label='Texts failing (%)', shrink=.75)
    fig.suptitle(f'Where do constraints fail? · {target_sentences} requested sentences', fontsize=13)
    fig.supxlabel('L = lemma controls; F = morphosyntax controls; 0 = absent.\n'
                  'Each family: % failing among measurable requesting texts; — = no measurable request.\n'
                  'Analysis unavailable: % of all texts, shown separately from failures.', fontsize=9)
    return fig


def failure_setting(records, *, label='Selected setting', tolerance=1):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True, layout='constrained')
    comparisons = [failure_compilation(records, tolerance=n) for n in (0, tolerance)]
    families = sorted({f for row in comparisons[0] for f in row['families']})
    for ax, cells, title in zip(axes, comparisons, ('Strict sentence count', f'Sentence count loosened to ±{tolerance}')):
        if not cells or not families:
            _empty(ax); continue
        values = []
        for family in families:
            totals = [r['families'].get(family, {}) for r in cells]
            n = sum(t.get('measured', 0) for t in totals)
            values.append(100*sum(t.get('failed', 0) for t in totals)/n if n else np.nan)
        ax.barh(families, values, color=COLORS[1], height=.5)
        for i, value in enumerate(values):
            measured = np.isfinite(value)
            ax.text(min(value+2, 96) if measured else 2, i,
                    f'{value:.1f}%' if measured else 'No measurable checks', va='center', fontsize=10)
        ax.set(xlim=(0, 106), xticks=[0, 25, 50, 75, 100], xlabel='Texts failing this family (%)', title=title)
        ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(label, fontsize=12)
    fig.supxlabel('Only measurable requesting texts enter each family rate. Unavailable checks are reported above.', fontsize=9)
    return fig


def paired_length_plot(pairs, *, generation=None, tolerance=1):
    pairs = _select_generation(pairs, generation)
    comparisons = sorted({(r['from_sentences'], r['to_sentences']) for r in pairs})
    fig, axes = plt.subplots(1, max(1,len(comparisons)), figsize=(9*max(1,len(comparisons)), max(4,.42*len(pairs)+1.8)),
                             squeeze=False, layout='constrained')
    if not comparisons:
        _empty(axes[0,0], 'No verified paired assignments'); return fig
    for ax, (old, new) in zip(axes[0], comparisons):
        rows = sorted([r for r in pairs if (r['from_sentences'],r['to_sentences'])==(old,new)],
                      key=lambda r:(r['lemma_count'],r['feature_count']))
        yy = np.arange(len(rows))
        for offset, key, label, color in [(-.12,'strict_difference_pp','Strict',COLORS[1]),
                                         (.12,'relaxed_difference_pp',f'±{tolerance} sentences',COLORS[2])]:
            ax.scatter([np.nan if r[key] is None else r[key] for r in rows], yy+offset, color=color, label=label, s=40)
        ax.axvline(0, color='#667085', lw=1)
        ax.set_yticks(yy,[f"L={r['lemma_count']} · F={r['feature_count']}  (n={r['verified_pairs']:,})" for r in rows])
        ax.invert_yaxis()
        ax.set_title(f'{old} → {new} requested sentences')
        ax.set_xlabel('Change in pass rate (percentage points) · longer − shorter\n'
                      'Positive favours longer texts. n = usable matched pairs; L/F = lemma/morphosyntax controls.', fontsize=9)
        ax.grid(axis='x',alpha=.2); ax.spines[['top','right']].set_visible(False)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('Does a longer text help? · Matched word/theme and feature assignments', fontsize=12)
    return fig


def _mean_lines(ax, rows, *, x, series, value, scale=1):
    levels = sorted({r[x] for r in rows}); series_levels = sorted({r[series] for r in rows})
    count = 0
    for i, group in enumerate(series_levels):
        points = sorted([r for r in rows if r[series] == group and r.get(value) is not None], key=lambda r:r[x])
        if not points: continue
        short_label = {'lemma_count':'Lemmas', 'feature_count':'Morphosyntax', 'target_sentences':'Sentences'}[series]
        ax.plot([r[x] for r in points], [scale*r[value] for r in points],
                marker='o', ms=4, lw=1.8, color=COLORS[i % len(COLORS)], label=f'{short_label}: {level(group)}')
        count += 1
    ax.set_xticks(levels, [level(v) for v in levels])
    ax.grid(axis='y', alpha=.2); ax.spines[['top', 'right']].set_visible(False)
    if not count:
        ax.text(.5, .5, 'Feature unavailable in this subset', ha='center', va='center', transform=ax.transAxes, color='#667085')


def satisfaction_curves(summaries, *, varying='lemma_count', series='feature_count', fixed_value=10,
                        generation=None, tolerance=1):
    if varying == series:
        raise ValueError('Choose distinct varied and line controls.')
    fixed = next(k for k in report.FACTORS if k not in (varying,series))
    rows = [r for r in _select_generation(summaries,generation) if r[fixed]==fixed_value]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True, layout='constrained')
    for ax, metric, title in zip(axes, ('strict_pct','relaxed_pct'), ('Strict sentence count',f'Sentence count loosened to ±{tolerance}')):
        _mean_lines(ax, rows, x=varying, series=series, value=metric)
        ax.set(xlabel=FACTOR_LABELS[varying], ylim=(0,100), title=title)
    axes[0].set_ylabel('All constraints satisfied (% of planned requests)')
    handles, labels = axes[0].get_legend_handles_labels()
    if handles: fig.legend(handles,labels,loc='outside lower center',ncol=min(4,len(handles)),frameon=False)
    fig.suptitle(f'Constraint satisfaction · {FACTOR_LABELS[fixed]} held at {level(fixed_value)}',fontsize=12)
    return fig


def distribution_plot(records, *, metric='words', label='', tolerance=1):
    fig, ax = plt.subplots(figsize=(10, 4.6), layout='constrained')
    values = [(r['target_sentences'], r.get(metric)) for r in records if r.get(metric) is not None]
    if not values: _empty(ax); return fig
    all_values = [v for _, v in values]
    integer = metric in ('sentences', 'sentence_deviation')
    edges = np.arange(min(all_values)-.5, max(all_values)+1.5) if integer else np.histogram_bin_edges(all_values, bins=20)
    for i, target in enumerate(sorted({t for t, _ in values})):
        data = [v for t, v in values if t == target]; color = COLORS[(i+1) % len(COLORS)]
        mean = float(np.mean(data))
        ax.hist(data, bins=edges, weights=np.full(len(data), 100/len(data)), alpha=.28, edgecolor=color, color=color,
                label=f'{target} requested sentences · n={len(data):,} · mean={mean:.1f}')
        ax.axvline(mean, color=color, ls=':', lw=1.8)
        if metric == 'sentences':
            ax.axvline(target, color=color, ls='--', lw=1)
            ax.axvspan(target-tolerance-.5, target+tolerance+.5, alpha=.06, color=color)
    if integer and max(all_values)-min(all_values) <= 35:
        ax.set_xticks(np.arange(min(all_values), max(all_values)+1))
    ax.set(xlabel=METRIC_LABELS[metric], ylabel='Texts in bin (% of that requested-length group)',
           title=f'{label}\n{METRIC_LABELS[metric]} distribution')
    ax.legend(fontsize=9, frameon=False); ax.spines[['top','right']].set_visible(False)
    caption = 'Shared bins; dotted lines mark observed means.'
    if metric == 'sentences': caption += f' Dashed lines = targets; pale bands = ±{tolerance}-sentence tolerance.'
    fig.supxlabel(caption, fontsize=9)
    return fig


def _relationship_data(records, metric, varying, fixed, generation, linguistic):
    required = set(report.FACTORS) - {varying}
    if varying not in report.FACTORS or set(fixed) != required:
        raise ValueError('Fix exactly the two controls other than the varied control.')
    rows = [r for r in _select_generation(records, generation) if all(r[k] == v for k,v in fixed.items())]
    pairs = []
    missing = 0
    for row in rows:
        value = row.get('linguistic', {}).get(metric) if linguistic else row.get(metric)
        if value is None or not np.isfinite(value):
            missing += 1
        else:
            pairs.append((row[varying], float(value)))
    return pairs, missing


def _boxes(ax, pairs, *, varying, scale=1, points=False):
    """Boxes use every observation; optional dots are a deterministic sample."""
    levels = sorted({x for x,y in pairs})
    if not levels:
        _empty(ax, 'No valid feature values in this selection'); return
    data = [[y*scale for x,y in pairs if x==value] for value in levels]
    positions = np.arange(len(levels))
    ax.boxplot(data, positions=positions, widths=.45,
                       patch_artist=True, showfliers=False, manage_ticks=False,
                       medianprops={'color':'#202124','linewidth':1.8},
                       boxprops={'facecolor':'#d5e8f2','edgecolor':COLORS[1]},
                       whiskerprops={'color':COLORS[1]}, capprops={'color':COLORS[1]})
    if points:
        rng = np.random.default_rng(42)
        width = .12
        for value, values in zip(positions,data):
            sample = rng.choice(values,size=min(120,len(values)),replace=False)
            ax.scatter(value+rng.uniform(-width,width,len(sample)), sample, s=8, alpha=.22,
                       color=COLORS[1], edgecolors='none', rasterized=True, zorder=1)
        # Keep the full range visible even if an extreme is not in the dot sample.
        lo,hi = min(y for values in data for y in values), max(y for values in data for y in values)
        pad = (hi-lo)*.05 or max(.05, abs(lo)*.05)
        ax.set_ylim(lo-pad,hi+pad)
    # Discrete requested settings are groups, evenly spaced for legible labels.
    # The coefficient still uses the original numeric control values.
    ax.set_xticks(positions,[f'{level(v)}\n(n={len(values):,})' for v,values in zip(levels,data)])
    ax.set_xlabel(FACTOR_LABELS[varying]); ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True); ax.spines[['top','right']].set_visible(False)


def _fixed_label(fixed):
    return ' · '.join(f'{FACTOR_LABELS[k]} = {level(v)}' for k,v in fixed.items())


def relationship_plot(records, *, metric, varying, fixed, generation=None, linguistic=False, correlation=False):
    """One outcome against one requested control, conditional on the other two.

    Spearman uses all valid per-text pairs, before scaling or display jitter.
    These ordinal/discrete controls need no fitted regression line.
    """
    pairs, missing = _relationship_data(records,metric,varying,fixed,generation,linguistic)
    fig, ax = plt.subplots(figsize=(9,5),layout='constrained')
    scale = 100 if linguistic and metric in RATE_FEATURES else 1
    _boxes(ax,pairs,varying=varying,scale=scale,points=True)
    label = FEATURE_LABELS.get(metric,metric) if linguistic else METRIC_LABELS.get(metric,metric)
    units = ' (% of all tokens)' if scale==100 else ''
    ax.set_ylabel(label+units)
    if correlation:
        rho = report.spearman([x for x,y in pairs],[y for x,y in pairs])
        value = f'{rho:+.3f}' if rho is not None else 'undefined (constant or insufficient data)'
        title = f'Spearman ρ = {value} · n = {len(pairs):,}'
    else:
        title = label+' by '+FACTOR_LABELS[varying].lower()
    ax.set_title(title,fontsize=12,pad=14)
    fig.suptitle('Held fixed: '+_fixed_label(fixed),fontsize=10)
    fig.supxlabel('Boxes: median and middle 50%; whiskers: 1.5 × IQR. All valid texts used in boxes'+
                  (' and ρ.' if correlation else '.')+'\n'+
                  f'Dots: up to 120 texts per group; horizontal jitter is for visibility only. Missing values excluded: {missing:,}.',fontsize=9)
    return fig


def feature_profile(records, feature, *, fixed, generation=None):
    """One selected feature, three small panels; no grid of feature names."""
    fig, axes = plt.subplots(1,3,figsize=(13,4.6),sharey=True,layout='constrained')
    scale = 100 if feature in RATE_FEATURES else 1
    for ax,varying in zip(axes,report.FACTORS):
        held = {k:fixed[k] for k in report.FACTORS if k!=varying}
        pairs, missing = _relationship_data(records,feature,varying,held,generation,True)
        _boxes(ax,pairs,varying=varying,scale=scale)
        short = {'lemma_count':'Lemmas','feature_count':'Morphosyntax','target_sentences':'Sentences'}
        ax.set_title('Hold '+', '.join(f'{short[k]}={level(v)}' for k,v in held.items()),fontsize=10)
    label = FEATURE_LABELS.get(feature,feature)
    axes[0].set_ylabel(label+(' (% of all tokens)' if scale==100 else ''))
    fig.suptitle(label+' · vary one control at a time',fontsize=13)
    fig.supxlabel('Boxes: median and middle 50%; whiskers: 1.5 × IQR; outlier dots omitted. n = valid texts.\n'
                  'Each panel fixes the other two controls at the displayed values.',fontsize=9)
    return fig


def relationship_controls(records, *, varying='lemma_count'):
    """Disable the value selector for the varied control: all its values are used."""
    import ipywidgets as widgets
    base = controls(records)
    varied = widgets.Dropdown(options=[(label,key) for key,label in FACTOR_LABELS.items()],value=varying,
                             description='Vary',layout=widgets.Layout(width='330px'))
    selectors = {'generation':base.pop('generation'),'varying':varied,**base}
    def update(change=None):
        for factor in report.FACTORS:
            selectors[factor].disabled = factor==varied.value
            selectors[factor].description = ('Vary all: ' if factor==varied.value else 'Hold: ')+FACTOR_LABELS[factor]
            selectors[factor].layout.width = '340px'
    varied.observe(update,names='value'); update()
    return selectors


def effect_controls(records):
    """Choose x and line controls, with one explicitly held control."""
    import ipywidgets as widgets
    selectors = relationship_controls(records)
    series = widgets.Dropdown(options=[(FACTOR_LABELS[k],k) for k in report.FACTORS if k!='lemma_count'],
                             value='feature_count',description='Lines',layout=widgets.Layout(width='340px'))
    selectors['series'] = series
    updating = False
    def update(change=None):
        nonlocal updating
        if updating: return
        updating = True
        try:
            choices = [k for k in report.FACTORS if k!=selectors['varying'].value]
            old = series.value
            series.options = [(FACTOR_LABELS[k],k) for k in choices]
            series.value = old if old in choices else choices[0]
            for factor in report.FACTORS:
                disabled = factor in (selectors['varying'].value,series.value)
                selectors[factor].disabled = disabled
                selectors[factor].description = ('Vary all: ' if disabled else 'Hold: ')+FACTOR_LABELS[factor]
        finally:
            updating = False
    # Register before the plotting observers, so every draw sees valid controls.
    selectors['varying'].observe(update,names='value')
    series.observe(update,names='value'); update()
    return selectors


def cards(items):
    from IPython.display import HTML
    body=''.join(f'<div style="padding:12px 18px;border:1px solid #98a2b3;border-radius:6px"><div>{escape(str(label))}</div>'
                 f'<strong style="font-size:22px">{escape(str(value))}</strong></div>' for label,value in items)
    show_content(HTML('<div style="display:flex;gap:10px;flex-wrap:wrap;margin:12px 0">'+body+'</div>'))


def dataframe(rows, columns=None):
    frame=pd.DataFrame(rows)
    if columns is not None: frame=frame.reindex(columns=columns)
    frame=frame.rename(columns={**FACTOR_LABELS, 'levels':'Distinct requested values', 'n':'Valid texts',
                                'missing':'Missing values', 'spearman_rho':'Spearman ρ', 'metric':'Measure'})
    with pd.option_context('display.max_rows', 40, 'display.max_columns', None, 'display.float_format', lambda x:f'{x:.4g}'):
        show_content(frame)


def details_table(rows, *, label='Numerical details', columns=None):
    """Keep supporting numbers available without dominating the main figures."""
    from IPython.display import HTML
    frame=pd.DataFrame(rows)
    if columns is not None:frame=frame.reindex(columns=columns)
    html=frame.to_html(index=False,escape=True,float_format=lambda x:f'{x:.4g}')
    show_content(HTML('<details><summary>'+escape(label)+'</summary><div style="overflow:auto">'+html+'</div></details>'))


def controls(records, *, include_length=True, default_lemmas=3, default_features=0, default_sentences=10):
    """Human-readable selectors; no list indices. Used by notebook dashboards."""
    import ipywidgets as widgets
    choices={key:sorted({r[key] for r in records}) for key in ('generation', *report.FACTORS)}
    defaults={'lemma_count':default_lemmas,'feature_count':default_features,'target_sentences':default_sentences}
    result={}
    for key in ('generation','lemma_count','feature_count','target_sentences'):
        if not include_length and key=='target_sentences': continue
        values=choices[key]
        if not values: raise ValueError('No records available for this selection.')
        options=[(level(v),v) for v in values] if key in ('lemma_count','feature_count') else [(str(v),v) for v in values]
        result[key]=widgets.Dropdown(options=options,value=defaults.get(key) if defaults.get(key) in values else values[0],
                                     description={'generation':'Run', 'lemma_count':'Lemmas','feature_count':'Morphosyntax','target_sentences':'Sentences'}[key],
                                     style={'description_width':'initial'},layout=widgets.Layout(width='250px'))
    return result



def interactive_panel(function, selectors):
    """Render each update once, entirely in the widget's saved output state.

    interactive_output also flushes the inline backend around the callback. An
    explicit figure display can then be duplicated by that automatic path. Here
    plotting is noninteractive, figures are closed before display, and rich
    content is appended directly to the Output widget, including the first draw.
    """
    import ipywidgets as widgets
    output = widgets.Output()
    def redraw(change=None):
        output.outputs = ()
        token = _PANEL_OUTPUT.set(output)
        try:
            with plt.ioff(), output:
                function(**{key:selector.value for key,selector in selectors.items()})
        finally:
            _PANEL_OUTPUT.reset(token)
    for selector in selectors.values():
        selector.observe(redraw, names='value')
    redraw()
    panel = widgets.VBox([widgets.HBox(list(selectors.values()), layout=widgets.Layout(flex_flow='row wrap')), output])
    panel.redraw = redraw
    return panel

# Six agreed report views. The older exploratory views above remain available
# for the appendix; all new calculations live beside this module.
from matplotlib.colors import LinearSegmentedColormap
from . import summaries
GLUE = LinearSegmentedColormap.from_list('GLUE',[(1,50/255,0),(0,50/255,1)])


def success_heatmaps(strict, relaxed, *, generation, target_sentences, tolerance=1):
    selected=[[r for r in rows if r['generation']==generation and r['target_sentences']==target_sentences]
              for rows in (strict,relaxed)]
    settings=sorted({(r['lemma_count'],r['feature_count']) for r in selected[0]})
    fig,axes=plt.subplots(1,2,figsize=(12,max(4,.4*len(settings)+1.8)),sharey=True,layout='constrained')
    for ax,rows,title in zip(axes,selected,('Strict sentence count',f'Sentence count loosened to ±{tolerance}')):
        lookup={(r['lemma_count'],r['feature_count'],r['family']):r for r in rows}
        values=[[lookup.get((*setting,family),{}).get('success_pct',np.nan) for family in summaries.FAMILY_NAMES] for setting in settings]
        values=[[np.nan if v is None else v for v in row] for row in values]
        if not settings:_empty(ax);continue
        image=_matrix(ax,values,[f'L={l} · F={f}' for l,f in settings],summaries.FAMILY_NAMES,cmap=GLUE)
        ax.set_title(title,fontweight='bold')
    if settings:fig.colorbar(image,ax=axes.tolist(),label='Success rate (%)',shrink=.75)
    fig.suptitle(f'Constraint success · {target_sentences} requested sentences',fontsize=13)
    fig.supxlabel('Rates use assessable requesting texts; — = absent or unavailable. L/F = requested lemma/feature counts.\n'
                  'Each family passes only if all of its requirements pass. Coverage and confirmed/planned rates are in the appendix.',fontsize=9)
    return fig


def control_success_lines(statistics, *, generation):
    rows=[r for r in statistics if r['generation']==generation and r['family']=='Overall']
    lengths=sorted({r['target_sentences'] for r in rows})
    fig,axes=plt.subplots(1,max(1,len(lengths)),figsize=(6*max(1,len(lengths)),4.2),sharey=True,squeeze=False,layout='constrained')
    for ax,s in zip(axes[0],lengths):
        for i,f in enumerate(sorted({r['feature_count'] for r in rows})):
            points=sorted([r for r in rows if r['target_sentences']==s and r['feature_count']==f and r['success_pct'] is not None],key=lambda r:r['lemma_count'])
            y=np.array([r['success_pct'] for r in points]);lo=np.array([r['low'] for r in points]);hi=np.array([r['high'] for r in points])
            ax.errorbar([r['lemma_count'] for r in points],y,yerr=[y-lo,hi-y],marker='o',lw=1.7,capsize=2,
                        color=COLORS[i],label=f'Features: {level(f)}')
        levels=sorted({r['lemma_count'] for r in rows});ax.set_xticks(levels,[level(v) for v in levels])
        ax.set(xlabel='Required lemmas',ylim=(0,100),title=f'{s} requested sentences');ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].set_ylabel('All constraints satisfied (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    fig.suptitle('Adding constraints · observed rates with 95% Wilson intervals',fontsize=13)
    return fig


def difficulty_plot(statistics, *, generation, lemma_count, target_sentences, n_features):
    import textwrap
    rows=[r for r in statistics if r['generation']==generation and r['lemma_count']==lemma_count
          and r['target_sentences']==target_sentences and r['feature_count']==n_features]
    rows=sorted(rows,key=lambda r:r['failure_pct'] if r['failure_pct'] is not None else -1,reverse=True)
    fig,ax=plt.subplots(figsize=(11,max(4,.7*len(rows)+1.4)),layout='constrained')
    if not rows:_empty(ax);return fig
    for i,row in enumerate(rows):
        y=row['failure_pct']
        if y is not None:ax.errorbar(y,i,xerr=[[y-row['failure_low']],[row['failure_high']-y]],fmt='o',color=COLORS[1],capsize=3)
    ax.set_yticks(range(len(rows)),['\n'.join(textwrap.wrap(r['label'],35))+f"  (n={r['n']:,})" for r in rows]);ax.invert_yaxis()
    ax.set(xlim=(-1,101),xlabel='Requested requirements failing (%) · 95% Wilson interval',
           title=f'{n_features} requested feature'+('s' if n_features!=1 else '')+f' · lemmas={level(lemma_count)} · {target_sentences} sentences')
    ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    return fig


def occurrence_plot(statistics, *, generation, lemma_count, measure='presence'):
    rows=[r for r in statistics if r['generation']==generation and r['lemma_count']==lemma_count]
    lengths=sorted({r['target_sentences'] for r in rows});features=list(summaries.CONTROL_FEATURES)
    fig,axes=plt.subplots(1,max(1,len(lengths)),figsize=(12,5),sharey=True,squeeze=False,layout='constrained')
    for ax,s in zip(axes[0],lengths):
        for j,group in enumerate(summaries.OCCURRENCE_GROUPS):
            for i,feature in enumerate(features):
                row=next((r for r in rows if r['target_sentences']==s and r['group']==group and r['feature']==feature),None)
                if row is None:continue
                value=row['success_pct' if measure=='presence' else 'rate_mean']
                lo=row['low' if measure=='presence' else 'rate_low'];hi=row['high' if measure=='presence' else 'rate_high']
                if value is None:continue
                err=[[max(0,value-lo)],[max(0,hi-value)]] if lo is not None else None
                ax.errorbar(value,i+(j-1)*.18,xerr=err,fmt='o',ms=5,color=COLORS[j],capsize=2,
                            label=group if i==0 else None)
        ax.set_yticks(range(len(features)),[summaries.CONTROL_FEATURES[f] for f in features])
        ax.set_title(f'{s} requested sentences');ax.set_xlabel('Texts with ≥1 occurrence (%)' if measure=='presence' else 'Mean occurrences per 100 tokens')
        if measure=='presence':ax.set_xlim(-1,101)
        ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0,0].invert_yaxis();handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    fig.suptitle(f'Feature occurrence · required lemmas = {level(lemma_count)}\n'+
                 ('95% Wilson intervals' if measure=='presence' else '95% bootstrap intervals; tokens include punctuation'),fontsize=12)
    return fig


def kfa_forest(effects, *, label='', top=20, categories=None):
    from matplotlib.lines import Line2D
    from . import feature_links
    allowed=tuple(feature_links.CATEGORIES if categories is None else categories)
    rows=feature_links.eligible_effects(effects,allowed,top=top)
    fig,ax=plt.subplots(figsize=(10,max(4,.34*len(rows)+2.4)),layout='constrained')
    if not rows:
        _empty(ax,'No features remain in the selected categories.' if not allowed or any(r['included'] for r in effects)
               else 'No estimable KFA effects; inspect feature availability.')
        ax.set_title(label);return fig
    for i,row in enumerate(rows):
        value=row['d'];lo,hi=row['ci_low'],row['ci_high']
        color=feature_links.CATEGORY_COLORS[row.get('link_category','unmapped')]
        if lo is not None:ax.hlines(i,lo,hi,color=color,lw=1.4)
        ax.scatter(value,i,color=color,s=30,zorder=3)
    ax.axvline(0,color='#667085',lw=1)
    labels=[]
    for row in rows:
        name=FEATURE_LABELS.get(row['feature'],row['feature'])
        if row.get('link_category','unmapped')!='unmapped':name+=f" [{row['link_exposure_pct']:.1f}%]"
        if row.get('dependence_note'):name+=' †'
        labels.append(name)
    ax.set_yticks(range(len(rows)),labels);ax.invert_yaxis()
    caption="Cohen's d · controlled setting − same-length l0_f0 baseline\nBracketed % = requests exposed to the displayed link category."
    if any(r.get('dependence_note') for r in rows):caption+='\n† Length proxy: root = 1/MLS with one root per parsed sentence.'
    ax.set_xlabel(caption,fontsize=9);ax.set_title(label)
    ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    handles=[Line2D([],[],marker='o',ls='',color=feature_links.CATEGORY_COLORS[c],label=feature_links.CATEGORY_LABELS[c])
             for c in feature_links.CATEGORIES if c in allowed]
    fig.legend(handles=handles,loc='outside lower center',ncol=2,frameon=False)
    return fig


def correlation_plot(records, *, feature, predictor, fixed, generation, test=None, interval=None):
    from .correlations import observations
    valid,missing=observations(records,feature,predictor,fixed,generation)
    pairs=[(x,y) for r,x,y in valid];scale=100 if feature in RATE_FEATURES else 1
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    # _boxes is also used by descriptive views; labels are set explicitly here.
    varying=predictor if predictor in FACTOR_LABELS else 'feature_count'
    _boxes(ax,pairs,varying=varying,scale=scale,points=True)
    if predictor.startswith('requested:'):
        f=predictor.partition(':')[2];label='Request '+summaries.CONTROL_FEATURES.get(f,f)
        levels=sorted({x for x,y in pairs});ax.set_xticks(range(len(levels)),['Requested' if x else 'Not requested' for x in levels]);ax.set_xlabel(label)
    else:label=FACTOR_LABELS[predictor]
    ax.set_ylabel(FEATURE_LABELS.get(feature,feature)+(' (% of all tokens)' if scale==100 else ''))
    rho=report.spearman([x for x,y in pairs],[y for x,y in pairs])
    coefficient=f'{rho:+.3f}' if rho is not None else 'undefined'
    ax.set_title(f'Spearman ρ = {coefficient} · n = {len(pairs):,}',fontsize=12)
    fig.suptitle(_fixed_label(fixed),fontsize=10)
    caption='All valid texts used for ρ and boxes; dots show up to 120 texts per group.\n'
    if test is None:caption+='Significance not calculated: run the defined test family below.'
    else:
        q=test.get('p_adjusted_BH');caption+=f"BH-adjusted p = {q:.4g}" if q is not None else test['status']
        if interval and interval[0] is not None:caption+=f' · 95% bootstrap interval [{interval[0]:+.3f}, {interval[1]:+.3f}]'
    fig.supxlabel(caption,fontsize=9)
    return fig


def action_panel(label, function):
    """A local calculation button; output is replaced, with visible failures."""
    import ipywidgets as widgets
    from IPython.display import HTML
    output=widgets.Output();button=widgets.Button(description=label,layout=widgets.Layout(width='auto'),button_style='info')
    status=widgets.HTML()
    def run(_=None):
        button.disabled=True;status.value='Calculating from saved data…';output.outputs=()
        token=_PANEL_OUTPUT.set(output)
        try:
            with plt.ioff(),output:function()
            status.value='Calculation finished.'
        except Exception as error:
            status.value='Calculation failed.'
            show_content(HTML('<p>'+escape(str(error))+'</p>'))
            raise
        finally:
            _PANEL_OUTPUT.reset(token);button.disabled=False
    button.on_click(run)
    panel=widgets.VBox([button,status,output]);panel.run=run
    return panel


def contrast_plot(rows, *, label='Model contrasts', value='difference_pp', low='ci_low_pp', high='ci_high_pp', row_label=None, reference=0):
    fig,ax=plt.subplots(figsize=(10,max(3,.45*len(rows)+1.4)),layout='constrained')
    if not rows:_empty(ax,'No estimable contrasts');return fig
    for i,row in enumerate(rows):
        ax.hlines(i,row[low],row[high],color=COLORS[1]);ax.scatter(row[value],i,color=COLORS[1],s=30)
    labels=[row_label(row) if row_label else str(i+1) for i,row in enumerate(rows)]
    ax.set_yticks(range(len(rows)),labels);ax.invert_yaxis();ax.axvline(reference,color='#667085',lw=1)
    ax.set(title=label,xlabel='Pass-rate difference (percentage points) · 95% model interval' if reference==0 else 'Occurrence rate ratio · 95% cluster-robust interval')
    ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    return fig
