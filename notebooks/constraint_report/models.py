"""Optional local model fits for views 2–4 (SciPy only).

Binary outcomes: frequentist random-intercept logistic model, normal random
intercepts integrated by Gauss–Hermite quadrature. Counts: NB2 log-link model
with log(token count) offset and a prompt-cluster sandwich covariance.

Fixed categorical terms use treatment coding. Model diagnostics are returned,
not hidden: unavailable prompt IDs, separation, rank deficiency, failed
optimization or nonpositive information suppress inferential results. No
penalties/priors are silently added to obtain finite coefficients.
"""
from itertools import combinations,product
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,gammaln,digamma
from scipy.stats import chi2,norm
from .summaries import outcome,prompt_id,occurrence_group,CONTROL_FEATURES


def categorical_design(rows, factors, *, interactions=False, schema=None):
    if schema is None:
        levels={key:sorted({r[key] for r in rows}) for key in factors}
        terms=[(key,) for key in factors]
        if interactions:terms += [term for n in range(2,len(factors)+1) for term in combinations(factors,n)]
        columns=[()]
        for term in terms:
            columns += [tuple(zip(term,values)) for values in product(*(levels[key][1:] for key in term))]
        schema={'factors':tuple(factors),'levels':levels,'columns':columns}
    x=np.ones((len(rows),len(schema['columns'])))
    for j,column in enumerate(schema['columns'][1:],1):
        x[:,j]=[all(row[key]==value for key,value in column) for row in rows]
    return x,schema


def _information(gradient, theta):
    hessian=np.empty((len(theta),len(theta)))
    for j in range(len(theta)):
        step=1e-4*max(1,abs(theta[j])); delta=np.zeros(len(theta));delta[j]=step
        hessian[:,j]=(gradient(theta+delta)-gradient(theta-delta))/(2*step)
    return (hessian+hessian.T)/2


def _covariance(gradient, theta, *, boundary=False):
    info=_information(gradient,theta)
    if boundary:info=info[:-1,:-1]
    eigen=np.linalg.eigvalsh(info)
    if eigen[0]<=1e-7 or eigen[-1]/eigen[0]>1e10:
        return None,'Observed information is singular or poorly conditioned; no Wald inference.'
    inverse=np.linalg.inv(info)
    if boundary:
        inverse=np.pad(inverse,((0,1),(0,1)))
    return inverse,None


def binary_objective(x,y,groups,nodes=20):
    """Return negative integrated log likelihood and its analytic gradient.

    Exposed for numerical validation. Group labels must be consecutive integers.
    """
    z,w=np.polynomial.hermite.hermgauss(nodes);z=z*np.sqrt(2);logw=np.log(w/np.sqrt(np.pi))
    n_groups=int(groups.max())+1
    def objective(theta):
        sigma=np.exp(theta[-1]); eta=x@theta[:-1,None]+sigma*z[None,:]
        ll=y[:,None]*eta-np.logaddexp(0,eta)
        grouped=np.zeros((n_groups,nodes));np.add.at(grouped,groups,ll)
        integrated=logsumexp(grouped+logw,axis=1)
        posterior=np.exp(grouped+logw-integrated[:,None])
        residual=(y[:,None]-expit(eta))*posterior[groups]
        gradient=np.r_[x.T@residual.sum(axis=1),np.sum(residual*(sigma*z))]
        return -integrated.sum(),-gradient
    return objective


def fit_binary(rows, values, factors, *, interactions=False, nodes=20):
    pairs=[(r,y) for r,y in zip(rows,values) if y is not None]
    rows=[r for r,y in pairs];y=np.array([v for r,v in pairs],dtype=float)
    base={'method':'Random-intercept logistic regression (maximum likelihood)', 'n':len(rows),'quadrature_nodes':nodes}
    def unavailable(reason):return {**base,'status':'not estimable','reason':reason}
    if len(rows)<10 or len(set(y))<2:return unavailable('Too few observations or no outcome variation.')
    keys=[prompt_id(r) for r in rows]
    if any(k is None for k in keys):return unavailable('Verified lemma/theme assignment IDs are required for repeated-prompt inference.')
    unique=list(dict.fromkeys(keys));lookup={k:i for i,k in enumerate(unique)};groups=np.array([lookup[k] for k in keys])
    x,schema=categorical_design(rows,factors,interactions=interactions)
    if np.linalg.matrix_rank(x)<x.shape[1]:return unavailable('Categorical design is rank deficient.')
    # A pure category with no failures/successes makes an unpenalized coefficient infinite.
    for column in range(x.shape[1]):
        subset=y[x[:,column]==1]
        if len(subset) and len(set(subset))==1:
            return unavailable('Complete separation: a modeled category has only passes or only failures. Use observed Wilson intervals; no finite ML coefficient is claimed.')
    objective=binary_objective(x,y,groups,nodes)
    initial=np.zeros(x.shape[1]+1);initial[0]=np.log((y.sum()+.5)/(len(y)-y.sum()+.5));initial[-1]=np.log(.5)
    result=minimize(objective,initial,jac=True,method='L-BFGS-B',
                    bounds=[(-25,25)]*x.shape[1]+[(-6,3)],options={'maxiter':400,'ftol':1e-11,'gtol':1e-5})
    if not result.success or max(abs(result.x[:-1]))>24.5:
        return unavailable('Fit did not converge to finite interior fixed effects: '+str(result.message))
    if result.x[-1]>2.99:
        return unavailable('Random-intercept variance reached the integration/optimization upper bound; no Wald inference.')
    covariance,error=_covariance(lambda theta:objective(theta)[1],result.x,boundary=result.x[-1]<-5.9)
    if error:return unavailable(error)
    return {**base,'status':'ok','reason':None,'schema':schema,'theta':result.x,'covariance':covariance,
            'log_likelihood':-float(result.fun),'parameters':x.shape[1], 'prompt_clusters':len(unique),
            'random_intercept_sd':float(np.exp(result.x[-1])), 'rows':rows,
            'variance_boundary':bool(result.x[-1]<-5.9)}


def binary_predictions(model, rows):
    x,_=categorical_design(rows,(),schema=model['schema'])
    z,w=np.polynomial.hermite.hermgauss(model['quadrature_nodes']);z*=np.sqrt(2);w/=np.sqrt(np.pi)
    sigma=np.exp(model['theta'][-1]);p=expit(x@model['theta'][:-1,None]+sigma*z)
    probability=p@w; derivative=p*(1-p)
    jac=np.column_stack(((derivative@w)[:,None]*x,derivative@(w*sigma*z)))
    return probability,jac


def binary_contrasts(model, varying, *, comparisons=None):
    if model['status']!='ok':return []
    factors=model['schema']['factors'];fixed=[k for k in factors if k!=varying]
    contexts=sorted({tuple(r[k] for k in fixed) for r in model['rows']})
    levels=model['schema']['levels'][varying]
    result=[]
    for context in contexts:
        for a,b in comparisons or list(combinations(levels,2)):
            rows=[dict(zip(fixed,context))|{varying:value} for value in (a,b)]
            p,jac=binary_predictions(model,rows);gradient=jac[1]-jac[0]
            se=np.sqrt(max(0,gradient@model['covariance']@gradient));difference=p[1]-p[0]
            result.append(dict(zip(fixed,context))|dict(varying=varying,from_value=a,to_value=b,
                difference_pp=100*difference,ci_low_pp=100*(difference-1.96*se),ci_high_pp=100*(difference+1.96*se),
                p_value=float(2*norm.sf(abs(difference/se))) if se else None))
    return result


def success_models(records, *, tolerance=0, nodes=20):
    """One selected run. Categorical L × F × S; three hierarchy-preserving LR tests."""
    if len({r['generation'] for r in records})!=1:raise ValueError('Select one generation for model fitting.')
    factors=('lemma_count','feature_count','target_sentences');values=[outcome(r,tolerance=tolerance) for r in records]
    model=fit_binary(records,values,factors,interactions=True,nodes=nodes)
    tests=[]
    if model['status']=='ok':
        for factor in factors:
            reduced=fit_binary(records,values,tuple(k for k in factors if k!=factor),interactions=True,nodes=nodes)
            valid=reduced['status']=='ok'
            statistic=max(0,2*(model['log_likelihood']-reduced['log_likelihood'])) if valid else None
            df=model['parameters']-reduced['parameters'] if valid else None
            tests.append(dict(control=factor,likelihood_ratio=statistic,df=df,p_value=float(chi2.sf(statistic,df)) if valid else None,
                              note='All terms containing this control removed.' if valid else reduced['reason']))
    return model,tests,binary_contrasts(model,'lemma_count')


def difficulty_model(records, n_features, *, nodes=20):
    selected=[dict(r,feature_set=tuple(sorted(r['requested_features']))) for r in records if r['feature_count']==n_features]
    return fit_binary(selected,[outcome(r,'Morphosyntax') for r in selected],
                      ('feature_set','lemma_count','target_sentences'),nodes=nodes)


def nb_objective(x,y,exposure):
    def scores(theta):
        alpha=np.exp(theta[-1]);k=1/alpha;eta=x@theta[:-1]+np.log(exposure);mu=np.exp(eta)
        loglik=gammaln(y+k)-gammaln(k)-gammaln(y+1)+k*(np.log(k)-np.log(k+mu))+y*(eta-np.log(k+mu))
        beta=((y-mu)/(1+alpha*mu))[:,None]*x
        dispersion=-k*(digamma(y+k)-digamma(k)+np.log(k)-np.log(k+mu)+1-(k+y)/(k+mu))
        return loglik,np.column_stack((beta,dispersion))
    def objective(theta):
        ll,score=scores(theta);return -ll.sum(),-score.sum(axis=0)
    return objective,scores


def occurrence_model(records, feature, n_features, *, measure='presence', nodes=20):
    selected=[];values=[]
    for row in records:
        group=occurrence_group(row,feature,n_features);count=row['linguistic'].get('count:'+feature)
        if group is not None and count is not None and row.get('tokens',0)>0:
            selected.append(dict(row,occurrence_group=group));values.append(int(count>0) if measure=='presence' else count)
    factors=('occurrence_group','lemma_count','target_sentences')
    if measure=='presence':return fit_binary(selected,values,factors,nodes=nodes)
    base=dict(method='NB2 regression; log-token offset; prompt-cluster robust covariance',n=len(selected))
    if len(selected)<10 or not any(values):return {**base,'status':'not estimable','reason':'Insufficient nonzero count data.'}
    keys=[prompt_id(r) for r in selected]
    if any(k is None for k in keys):return {**base,'status':'not estimable','reason':'Verified prompt IDs required for cluster covariance.'}
    x,schema=categorical_design(selected,factors)
    if np.linalg.matrix_rank(x)<x.shape[1]:return {**base,'status':'not estimable','reason':'Rank-deficient design.'}
    y=np.array(values);exposure=np.array([r['tokens'] for r in selected]);objective,scores=nb_objective(x,y,exposure)
    initial=np.zeros(x.shape[1]+1);initial[0]=np.log((sum(y)+.5)/sum(exposure));initial[-1]=np.log(.1)
    fit=minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=[(-25,15)]*x.shape[1]+[(-8,5)],
                 options={'maxiter':400,'ftol':1e-11,'gtol':1e-5})
    if not fit.success:return {**base,'status':'not estimable','reason':str(fit.message)}
    bread,error=_covariance(lambda theta:objective(theta)[1],fit.x,boundary=fit.x[-1]<-7.9)
    if error:return {**base,'status':'not estimable','reason':error}
    _,score=scores(fit.x);lookup={k:i for i,k in enumerate(dict.fromkeys(keys))};cluster=np.zeros((len(lookup),len(fit.x)))
    np.add.at(cluster,[lookup[k] for k in keys],score)
    if len(lookup)<2:return {**base,'status':'not estimable','reason':'At least two prompt clusters are required.'}
    correction=len(lookup)/(len(lookup)-1)*(len(y)-1)/(len(y)-len(fit.x))
    covariance=bread@(cluster.T@cluster)@bread*correction
    # Group log-rate contrasts, holding lemma count and length fixed (main-effects model).
    levels=schema['levels']['occurrence_group'];anchor=selected[0];contrasts=[]
    for a,b in combinations(levels,2):
        rows=[dict(anchor,occurrence_group=v) for v in (a,b)];design,_=categorical_design(rows,(),schema=schema)
        contrast=np.r_[design[1]-design[0],0];estimate=contrast@fit.x;se=np.sqrt(max(0,contrast@covariance@contrast))
        contrasts.append(dict(from_group=a,to_group=b,rate_ratio=float(np.exp(estimate)),
                              ci_low=float(np.exp(estimate-1.96*se)),ci_high=float(np.exp(estimate+1.96*se)),
                              p_value=float(2*norm.sf(abs(estimate/se))) if se else None))
    return {**base,'status':'ok','reason':None,'dispersion_alpha':float(np.exp(fit.x[-1])),
            'prompt_clusters':len(lookup),'contrasts':contrasts,'dispersion_boundary':bool(fit.x[-1]<-7.9)}
