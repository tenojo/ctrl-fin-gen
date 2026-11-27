"""The denominators and grouping rules for views 1–4. No plotting or fitting."""
from collections import defaultdict
import numpy as np
from . import data

CONTROL_FEATURES = {'PronType=Rel':'Relative pronoun', 'PartForm=Pres':'Present participle',
                    'Case=Ine':'Inessive case', 'nsubj':'Nominal subject', 'SCONJ':'Subordinating conjunction'}
FAMILY_NAMES = ('Overall','Lemmas','Morphosyntax','Sentences')
OCCURRENCE_GROUPS = ('No feature controls','Other features requested','This feature requested')


def prompt_id(row):
    """Only frozen, verified lemma/theme IDs establish a repeated prompt."""
    key = row.get('pairing_key')
    return (row['generation'], *key[:2]) if key is not None else None


def requested(row, feature):
    return feature in {name.partition(':')[2] for name in row['requested_features']}


def check_family(check):
    if check['group']=='vocabulary_constraints': return 'Lemmas'
    if check['group']=='length_constraints':
        return 'Sentences' if check['feature']=='number_of_sentences' else 'Other length'
    return 'Morphosyntax'


def outcome(row, family='Overall', tolerance=0):
    checks = data.tolerant_checks(row['checks'],tolerance)
    if family!='Overall': checks=[c for c in checks if check_family(c)==family]
    if not checks or any(c['status'] not in ('passed','failed') for c in checks): return None
    return all(c['status']=='passed' for c in checks)


def proportions(values):
    values=list(values); valid=[v for v in values if v is not None]
    passed=sum(valid); n=len(valid)
    low,high=data.wilson(passed,n)
    return dict(passed=passed,failed=n-passed,n=n,unknown=len(values)-n,
                success_pct=100*passed/n if n else None,low=low,high=high)


def success_summary(records, coverage, *, tolerance=0):
    grouped=defaultdict(list)
    for row in records:grouped[row['setting']].append(row)
    result=[]
    for cell in coverage:
        for family in FAMILY_NAMES:
            rows=grouped[cell['setting']]
            applicable=family=='Overall' or any(check_family(c)==family for r in rows for c in r['checks'])
            stats=proportions(outcome(r,family,tolerance) for r in rows) if applicable else proportions([])
            result.append({**cell,**stats,'family':family,'applicable':applicable,
                           'confirmed_pct_of_planned':100*stats['passed']/cell['planned'] if applicable and cell['planned'] else None})
    return result


def difficulty_summary(records, *, overall=False, tolerance=0):
    grouped=defaultdict(list)
    for row in records:
        if row['feature_count'] not in (1,3):continue
        features=tuple(sorted(name.partition(':')[2] for name in row['requested_features']))
        key=(row['generation'],row['lemma_count'],row['target_sentences'],row['feature_count'],features)
        grouped[key].append(outcome(row,'Overall' if overall else 'Morphosyntax',tolerance))
    result=[]
    for (g,l,s,f,features),values in sorted(grouped.items()):
        stats=proportions(values)
        result.append(dict(generation=g,lemma_count=l,target_sentences=s,feature_count=f,features=features,
                           label=' + '.join(CONTROL_FEATURES.get(v,v) for v in features),**stats,
                           failure_pct=100-stats['success_pct'] if stats['n'] else None,
                           failure_low=100-stats['high'] if stats['n'] else None,
                           failure_high=100-stats['low'] if stats['n'] else None))
    return result


def occurrence_group(row, feature, n_features):
    if row['feature_count']==0:return OCCURRENCE_GROUPS[0]
    if row['feature_count']!=n_features:return None
    return OCCURRENCE_GROUPS[2 if requested(row,feature) else 1]


def occurrence_summary(records, *, n_features=1, repetitions=500, seed=40):
    """Per-text presence and mean count/100 integer-ID tokens, including PUNCT.

    Every plotted group has at most one text per verified prompt at a fixed
    length/lemma setting. Its mean CI resamples texts within this group. Cross-
    group inference separately accounts for repeated prompts in models.py.
    """
    rng=np.random.default_rng(seed); result=[]
    for feature in CONTROL_FEATURES:
        grouped=defaultdict(list)
        for row in records:
            group=occurrence_group(row,feature,n_features)
            if group is not None:grouped[row['generation'],row['lemma_count'],row['target_sentences'],group].append(row)
        for (g,l,s,group),rows in sorted(grouped.items()):
            counts=[r['linguistic'].get('count:'+feature) for r in rows]
            stats=proportions(None if value is None else value>0 for value in counts)
            rates=np.array([100*value/r['tokens'] for value,r in zip(counts,rows)
                            if value is not None and r.get('tokens',0)>0])
            lo=hi=None
            if len(rates)>1 and repetitions:
                draws=rng.choice(rates,size=(repetitions,len(rates)),replace=True).mean(axis=1)
                lo,hi=np.quantile(draws,[.025,.975])
            result.append(dict(generation=g,lemma_count=l,target_sentences=s,group=group,feature=feature,**stats,
                               rate_mean=float(rates.mean()) if len(rates) else None,
                               rate_low=lo,rate_high=hi,rate_n=len(rates),bootstrap_repetitions=repetitions))
    return result
