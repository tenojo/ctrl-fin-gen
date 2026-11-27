"""Small dependency-free HTML/SVG notebook views; no automatic file exports."""

from collections import defaultdict
from html import escape
from math import isfinite


def _value(value):
    if value is None:
        return '—'
    if isinstance(value,float):
        return f'{value:,.3f}' if isfinite(value) else '—'
    return str(value)


def _display(html):
    try:
        from IPython.display import HTML, display
    except ImportError:
        return html
    display(HTML(html))
    return None


def table(rows, columns=None, limit=30):
    rows=list(rows)
    if not rows:
        return _display('<p>No matching rows.</p>')
    columns=columns or list(rows[0])
    head=''.join('<th style="padding:6px;text-align:left">'+escape(c)+'</th>' for c in columns)
    body=''.join('<tr>'+''.join('<td style="padding:5px;border-top:1px solid #ddd">'+escape(_value(r.get(c)))+'</td>'
                               for c in columns)+'</tr>' for r in rows[:limit])
    return _display(f'<p>Showing {min(limit,len(rows)):,} of {len(rows):,} rows.</p>'
                    f'<div style="overflow:auto"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def heatmaps(summaries, metric='strict_pct'):
    groups=defaultdict(list)
    for row in summaries:
        groups[row['generation'],row['target_sentences']].append(row)
    html=[]
    for (generation,target),rows in sorted(groups.items()):
        cells={(r['lemma_count'],r['feature_count']):r for r in rows}
        lemmas,features=sorted({r['lemma_count'] for r in rows}),sorted({r['feature_count'] for r in rows})
        label=lambda x:'absent (0)' if x==0 else str(x)
        html.append(f'<h4>{escape(generation)} · target {target} sentences · {escape(metric)}</h4>')
        html.append('<table><tr><th>Lemmas / features</th>'+''.join(f'<th style="padding:8px">{label(f)}</th>' for f in features)+'</tr>')
        for l in lemmas:
            html.append(f'<tr><th style="padding:8px">{label(l)}</th>')
            for f in features:
                row=cells.get((l,f)); value=row.get(metric) if row else None
                if value is not None:
                    # GLUE-style color scale (blue to red)
                    # Normalize value to 0-100 range for color mapping
                    normalized = min(100, max(0, value)) / 100
                    # Blue (low) to Red (high) gradient
                    r = int(255 * normalized)
                    b = int(255 * (1 - normalized))
                    color = f'rgb({r}, 50, {b})'

                    # Ensure text is readable - white for dark backgrounds, black for light
                    brightness = (r * 0.299 + 50 * 0.587 + b * 0.114)
                    text_color = 'white' if brightness < 128 else 'black'

                    caption=f'<span style="color:{text_color}">{value:.1f}%</span><br><small style="color:{text_color}">planned n={row["planned"]}</small>'
                else:
                    color = '#f0f0f0'
                    caption = '<span style="color:#666">missing</span>'

                html.append(f'<td style="padding:10px;text-align:center;background:{color}">{caption}</td>')
            html.append('</tr>')
        html.append('</table>')
    return _display(''.join(html))


def lines(rows, *, x='lemma_count', y='strict_pct', title='', percent=False):
    """Facet by target sentence count and generation; series = other count."""
    rows=[r for r in rows if r.get(y) is not None]
    if not rows:
        return _display('<p>No valid values for this plot.</p>')
    facet='feature_count' if x=='target_sentences' else 'target_sentences'
    other=next(k for k in ('lemma_count','feature_count','target_sentences') if k not in (x,facet))
    groups=defaultdict(list)
    for row in rows:
        groups[row['generation'],row[facet]].append(row)
    colors=['#0072B2','#D55E00','#009E73','#CC79A7','#666666']
    result=[]
    for (generation,target),data in sorted(groups.items()):
        width,height=620,310; left,right,top,bottom=65,25,35,65
        xs=sorted({r[x] for r in data}); ys=[r[y] for r in data]
        lo,hi=(0,100) if percent else (min(0,min(ys)),max(ys))
        if lo==hi: hi=lo+1
        px=lambda value:left+xs.index(value)*(width-left-right)/max(1,len(xs)-1)
        py=lambda value:height-bottom-(value-lo)*(height-top-bottom)/(hi-lo)
        svg=[f'<h4>{escape(title)} · {escape(generation)} · {facet}={target}</h4>',
             f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" style="max-width:680px;width:100%;background:white;color:#222">']
        for tick in range(5):
            value=lo+(hi-lo)*tick/4; yy=py(value)
            svg.append(f'<line x1="{left}" x2="{width-right}" y1="{yy}" y2="{yy}" stroke="#ddd"/>')
            svg.append(f'<text x="{left-8}" y="{yy+4}" text-anchor="end" font-size="12" fill="#333">{value:.2g}</text>')
        for value in xs:
            svg.append(f'<text x="{px(value)}" y="{height-bottom+20}" text-anchor="middle" font-size="12" fill="#333">{value}</text>')
        for i,level in enumerate(sorted({r[other] for r in data})):
            points=sorted([r for r in data if r[other]==level],key=lambda r:r[x]); color=colors[i%len(colors)]
            coords=' '.join(f'{px(r[x])},{py(r[y])}' for r in points)
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
            for row in points:
                svg.append(f'<circle cx="{px(row[x])}" cy="{py(row[y])}" r="4" fill="{color}"><title>{escape(row["setting"])}: {row[y]:.3f}</title></circle>')
            svg.append(f'<text x="{left+i*130}" y="{height-8}" fill="{color}" font-size="12">{other}={level}</text>')
        svg.append(f'<text x="{width/2}" y="{height-30}" text-anchor="middle" font-size="12" fill="#333">{escape(x)} (0 = absent instruction)</text></svg>')
        result.extend(svg)
    return _display(''.join(result))


def histogram(values, title='', bins=20):
    values=[v for v in values if v is not None]
    if not values: return _display('<p>No valid values.</p>')
    low,high=min(values),max(values)
    if low==high: high=low+1
    counts=[0]*bins
    for v in values: counts[min(bins-1,int((v-low)/(high-low)*bins))]+=1
    bars=[]
    for i,count in enumerate(counts):
        height=160*count/max(counts)
        bars.append(f'<rect x="{45+i*25}" y="{190-height}" width="23" height="{height}" fill="#0072B2"><title>{low+i*(high-low)/bins:.1f}–{low+(i+1)*(high-low)/bins:.1f}: {count}</title></rect>')
    return _display(f'<h4>{escape(title)} (n={len(values):,})</h4><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {bins*25+90} 235" style="max-width:680px;background:white">'+''.join(bars)+
                    f'<text x="45" y="215" fill="#333" font-size="13">{low:g}</text><text x="{45+bins*25}" y="215" text-anchor="end" fill="#333" font-size="13">{high:g}</text></svg>')
