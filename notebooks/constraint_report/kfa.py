"""Generated setting versus l0_f0 at the same requested length.

Reuse the core KFA statistic, not its reference-book bootstrap. Both generated
samples vary. Shared verified prompts are resampled together; exclusive prompts
are independently resampled within their own condition. Intervals are pointwise
and exploratory: selecting the largest 20 effects is not a significance test.
"""
import numpy as np
from linguistic_eval.kfa_support.statistics import comparison_rows,cohens_d,moments,mean_variance
from .summaries import prompt_id
from . import feature_links


def compare_setting(records,features,*,generation,lemma_count,feature_count,target_sentences,repetitions=0,seed=40,lemma_pos=None):
    if lemma_count==0 and feature_count==0:return [],{'status':'Select a controlled setting; l0_f0 is the reference.'}
    selected=[r for r in records if r['generation']==generation and r['target_sentences']==target_sentences]
    controlled=[r for r in selected if r['lemma_count']==lemma_count and r['feature_count']==feature_count]
    baseline=[r for r in selected if r['lemma_count']==0 and r['feature_count']==0]
    if not controlled or not baseline:return [],{'status':'Controlled setting or same-length l0_f0 baseline is missing.'}
    def matrix(rows):return np.array([[np.nan if r['linguistic'].get(f) is None else r['linguistic'][f] for f in features] for r in rows])
    a,b=matrix(controlled),matrix(baseline)
    effects,_,_=comparison_rows(a,b,features)
    link_audit=feature_links.annotate_effects(effects,controlled,lemma_pos=lemma_pos)
    for effect in effects:
        effect.update(ci_low=None,ci_high=None,valid_bootstraps=0)
    audit={'status':'ok','controlled_texts':len(a),'baseline_texts':len(b),'bootstrap_repetitions':repetitions,
           'seed':seed,'interval_note':'Pointwise exploratory percentile intervals, not simultaneous or selection-adjusted.',
           'baseline':f'l0_f0_s{target_sentences}',**link_audit}
    if repetitions:
        aid=[prompt_id(r) for r in controlled];bid=[prompt_id(r) for r in baseline]
        if any(v is None for v in aid+bid):
            audit['bootstrap_status']='Unavailable: verified prompt IDs are missing.'
        elif len(set(aid))!=len(aid) or len(set(bid))!=len(bid):
            audit['bootstrap_status']='Unavailable: more than one text per prompt/condition; inspect selection.'
        else:
            draws=_bootstrap_effects(a,b,aid,bid,repetitions,seed)
            for i,row in enumerate(effects):
                values=draws[:,i];values=values[np.isfinite(values)]
                if len(values):row['ci_low'],row['ci_high']=map(float,np.quantile(values,[.025,.975]))
                row['valid_bootstraps']=len(values)
            audit['bootstrap_status']='ok';audit['matched_prompts']=len(set(aid)&set(bid))
    effects.sort(key=lambda r:(not r['included'],-r['abs_d'] if np.isfinite(r['abs_d']) else 0))
    return effects,audit


def _bootstrap_effects(a,b,aid,bid,repetitions,seed):
    rng=np.random.default_rng(seed);shared=sorted(set(aid)&set(bid));shared_set=set(shared)
    lookups=[{key:i for i,key in enumerate(ids)} for ids in (aid,bid)]
    exclusive=[[i for i,key in enumerate(ids) if key not in shared_set] for ids in (aid,bid)]
    centers=[np.divide(np.where(np.isfinite(matrix),matrix,0).sum(axis=0),np.isfinite(matrix).sum(axis=0),
                       out=np.zeros(matrix.shape[1]),where=np.isfinite(matrix).sum(axis=0)>0) for matrix in (a,b)]
    # An all-missing column stays missing; its numerical centering origin is arbitrary.
    centers=[np.nan_to_num(center) for center in centers]
    samples=[]
    for start in range(0,repetitions,64):
        size=min(64,repetitions-start)
        shared_weights=rng.multinomial(len(shared),np.full(len(shared),1/len(shared)),size=size) if shared else None
        stats=[]
        for j,matrix in enumerate((a,b)):
            weights=np.zeros((size,len(matrix)))
            if shared:weights[:,[lookups[j][key] for key in shared]]=shared_weights
            own=exclusive[j]
            if own:weights[:,own]=rng.multinomial(len(own),np.full(len(own),1/len(own)),size=size)
            valid=np.isfinite(matrix);residual=np.where(valid,matrix-centers[j],0)
            totals=(weights@valid.astype(float),weights@residual,weights@(residual**2))
            stats.append(mean_variance(totals,centers[j]))
        samples.append(cohens_d(*stats)[0])
    return np.vstack(samples)
