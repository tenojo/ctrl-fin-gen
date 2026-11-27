"""Conditional Spearman tests, prompt-aware resampling, and a defined FDR family.

No p-value is produced without verified assignment IDs. Repeated prompts permit
within-prompt permutations; independent singleton prompts permit global
permutations. Both require exchangeability under the null, not just matching row
numbers. Incomplete blocks are retained and their sizes are reported.
"""
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from .data import FACTORS
from .summaries import prompt_id,requested,CONTROL_FEATURES


def adjust_fdr(values, method='BH'):
    if method not in ('BH','BY'):raise ValueError('FDR method must be BH or BY.')
    values=np.asarray([np.nan if v is None else v for v in values],dtype=float)
    valid=np.flatnonzero(np.isfinite(values));result=np.full(len(values),np.nan)
    if not len(valid):return result
    if np.any((values[valid]<0)|(values[valid]>1)):raise ValueError('p-values must be between zero and one.')
    order=valid[np.argsort(values[valid])];m=len(order)
    multiplier=sum(1/i for i in range(1,m+1)) if method=='BY' else 1
    adjusted=values[order]*m/np.arange(1,m+1)*multiplier
    result[order]=np.minimum(1,np.minimum.accumulate(adjusted[::-1])[::-1])
    return result


def predictor_value(row, predictor):
    return int(requested(row,predictor.partition(':')[2])) if predictor.startswith('requested:') else row[predictor]


def fixed_factors(predictor):
    return tuple(FACTORS) if predictor.startswith('requested:') else tuple(k for k in FACTORS if k!=predictor)


def observations(records, feature, predictor, fixed, generation):
    rows=[r for r in records if r['generation']==generation and all(r[k]==v for k,v in fixed.items())]
    valid=[]
    for row in rows:
        value=row['linguistic'].get(feature)
        if value is not None and np.isfinite(value):valid.append((row,predictor_value(row,predictor),value))
    return valid,len(rows)-len(valid)


def _blocks(ids):
    grouped=defaultdict(list)
    for i,key in enumerate(ids):grouped[key].append(i)
    return [np.array(v,dtype=int) for v in grouped.values()]


def correlation_test(x,y,ids,*,repetitions=9999,seed=40):
    if type(repetitions) is not int or repetitions<1:raise ValueError('Permutation repetitions must be a positive integer.')
    x=np.asarray(x);y=np.asarray(y);n=len(x)
    if len(y)!=n or len(ids)!=n:raise ValueError('Values and IDs must have equal lengths.')
    base=dict(n=n,permutations=repetitions,seed=seed,p_value=None,spearman_rho=None)
    if n<3 or np.unique(x).size<2 or np.unique(y).size<2:return {**base,'status':'constant or insufficient data'}
    rx=rankdata(x);ry=rankdata(y);rx-=rx.mean();ry-=ry.mean();denominator=np.linalg.norm(rx)*np.linalg.norm(ry)
    observed=float(rx@ry/denominator);base['spearman_rho']=observed
    if any(k is None for k in ids):return {**base,'status':'descriptive only: unverified prompt IDs'}
    blocks=_blocks(ids);repeated=any(len(b)>1 for b in blocks)
    if repeated and not any(np.unique(x[b]).size>1 for b in blocks):
        return {**base,'status':'descriptive only: predictor does not vary within repeated prompts'}
    grouped=defaultdict(list)
    for block in blocks:grouped[len(block)].append(block)
    buckets=[np.array(v) for v in grouped.values()]
    rng=np.random.default_rng(seed);extreme=0
    for start in range(0,repetitions,128):
        size=min(128,repetitions-start)
        if not repeated:
            shuffled=rng.permuted(np.broadcast_to(rx,(size,n)),axis=1)
        else:
            shuffled=np.empty((size,n))
            for members in buckets:
                values=rx[members]
                shuffled[:,members.ravel()]=rng.permuted(np.broadcast_to(values,(size,*values.shape)),axis=2).reshape(size,-1)
        null=shuffled@ry/denominator
        extreme+=int(np.count_nonzero(np.abs(null)>=abs(observed)-1e-12))
    return {**base,'p_value':(extreme+1)/(repetitions+1),'status':'ok',
            'scheme':'within verified prompt blocks' if repeated else 'independent verified prompts',
            'prompt_clusters':len(blocks),'singleton_clusters':sum(len(b)==1 for b in blocks),
            'min_attainable_p':1/(repetitions+1)}


def correlation_interval(x,y,ids,*,repetitions=500,seed=41):
    """Percentile CI; rerank every resample, resampling whole prompt clusters."""
    if any(k is None for k in ids):return None,None,0
    blocks=_blocks(ids);x=np.asarray(x);y=np.asarray(y);rng=np.random.default_rng(seed);samples=[]
    if len(blocks)<2:return None,None,0
    for _ in range(repetitions):
        indices=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        rx=rankdata(x[indices]);ry=rankdata(y[indices]);rx-=rx.mean();ry-=ry.mean()
        denominator=np.linalg.norm(rx)*np.linalg.norm(ry)
        if denominator:samples.append(float(rx@ry/denominator))
    return (*map(float,np.quantile(samples,[.025,.975])),len(samples)) if samples else (None,None,0)


def correlation_family(records, features, *, predictors=('lemma_count','feature_count'), repetitions=9999, seed=40, progress=None):
    """BH/BY cover ALL defined tests returned by this call, not the selected plot.

    Family = chosen predictors × chosen outcomes × all observed conditional
    settings × selected generation(s). Constants/undefined tests are retained.
    """
    result=[];rng=np.random.default_rng(seed)
    for predictor in predictors:
        fixed_keys=fixed_factors(predictor)
        strata=sorted({(r['generation'],tuple(r[k] for k in fixed_keys)) for r in records
                       if not predictor.startswith('requested:') or r['feature_count'] in (1,3)})
        for generation,values in strata:
            fixed=dict(zip(fixed_keys,values))
            for feature in features:
                valid,missing=observations(records,feature,predictor,fixed,generation)
                test=correlation_test([x for r,x,y in valid],[y for r,x,y in valid],[prompt_id(r) for r,x,y in valid],
                                      repetitions=repetitions,seed=int(rng.integers(2**31)))
                result.append(dict(generation=generation,predictor=predictor,feature=feature,**fixed,missing=missing,**test))
            if progress:progress(f'{predictor}: {len(result)} conditional tests completed')
    for method in ('BH','BY'):
        adjusted=adjust_fdr([r['p_value'] for r in result],method)
        for row,value in zip(result,adjusted):row['p_adjusted_'+method]=float(value) if np.isfinite(value) else None
    m=sum(r['p_value'] is not None for r in result)
    for row in result:
        row['family_tests']=m;row['family_predictors']=tuple(predictors);row['family_features']=tuple(features)
    return result
