"""Independent statistical checks for the six notebook questions; no model APIs."""
import importlib.util
import unittest
import json
from pathlib import Path

AVAILABLE=all(importlib.util.find_spec(m) for m in ('numpy','scipy','pandas','matplotlib','ipywidgets'))
if AVAILABLE:
    import numpy as np
    from scipy.optimize import check_grad
    from scipy.special import expit
    from notebooks.constraint_report import summaries,models,correlations,kfa,plots
    import matplotlib.pyplot as plt


@unittest.skipUnless(AVAILABLE,'Install requirements/notebooks.txt.')
class NotebookAnalysisTests(unittest.TestCase):
    def tearDown(self):plt.close('all')

    def row(self,i=0,l=0,f=0,s=10,feature='Case=Ine',value=.1):
        return dict(generation='run',setting=f'{l}-{f}-{s}',lemma_count=l,feature_count=f,target_sentences=s,
                    requested_features=('linguistic_constraints:'+feature,) if f else (),
                    pairing_key=('pool',str(i),None,None),tokens=100,measured=True,analysis_ok=True,
                    linguistic={feature:value,'count:'+feature:round(value*100) if value is not None else None},
                    checks=[dict(group='length_constraints',feature='number_of_sentences',status='failed',
                                 target={'min':s,'max':s},realized_value=s-1)]+([
                        dict(group='linguistic_constraints',feature=feature,status='passed' if value else 'failed')] if f else []))

    def test_success_denominators_absent_unknown_and_real_tolerance(self):
        rows=[self.row(),self.row(1)];rows[1]['checks'][0]['status']='unavailable'
        coverage=[dict(setting='0-0-10',generation='run',lemma_count=0,feature_count=0,target_sentences=10,planned=3)]
        strict=summaries.success_summary(rows,coverage);loose=summaries.success_summary(rows,coverage,tolerance=1)
        self.assertEqual((strict[0]['n'],strict[0]['unknown'],strict[0]['success_pct']),(1,1,0))
        self.assertEqual(loose[0]['success_pct'],100)
        self.assertAlmostEqual(loose[0]['confirmed_pct_of_planned'],100/3)
        self.assertIsNone(next(r for r in loose if r['family']=='Morphosyntax')['success_pct'])
        self.assertEqual(rows[0]['checks'][0]['status'],'failed')
        fig=plots.success_heatmaps(strict,loose,generation='run',target_sentences=10)
        self.assertEqual(float(fig.axes[0].images[0].get_array()[0,0]),0)
        self.assertEqual(float(fig.axes[1].images[0].get_array()[0,0]),100)

    def test_feature_difficulty_ignores_unrelated_length_failure(self):
        rows=[self.row(f=1),self.row(1,f=1,value=0)]
        feature=summaries.difficulty_summary(rows)[0];overall=summaries.difficulty_summary(rows,overall=True)[0]
        self.assertEqual(feature['failure_pct'],50)
        self.assertEqual(overall['failure_pct'],100)

    def test_occurrence_groups_are_disjoint_and_rates_use_tokens(self):
        rows=[self.row(value=.02),self.row(f=1,feature='SCONJ',value=.03),self.row(f=1,value=.04)]
        for row in rows:row['linguistic'].setdefault('count:Case=Ine',3)
        groups=[summaries.occurrence_group(r,'Case=Ine',1) for r in rows]
        self.assertEqual(groups,list(summaries.OCCURRENCE_GROUPS))
        result=[r for r in summaries.occurrence_summary(rows,repetitions=0) if r['feature']=='Case=Ine']
        self.assertEqual(sorted(r['rate_mean'] for r in result),[2,3,4])

    def test_glmm_gradient_and_zero_variance_limit(self):
        x=np.array([[1,0],[1,1],[1,0],[1,1]],dtype=float);y=np.array([0,1,1,0]);groups=np.array([0,0,1,1])
        objective=models.binary_objective(x,y,groups,nodes=30);theta=np.array([-.4,.8,-.3])
        error=check_grad(lambda p:objective(p)[0],lambda p:objective(p)[1],theta)
        self.assertLess(error,1e-5)
        value,_=objective(np.array([-.4,.8,-18]))
        eta=x@theta[:-1];expected=np.sum(np.logaddexp(0,eta)-y*eta)
        self.assertAlmostEqual(value,expected,places=10)

    def test_mixed_logistic_recovers_simulated_direction_and_random_variation(self):
        rng=np.random.default_rng(15);rows=[];y=[]
        for i,b in enumerate(rng.normal(0,.7,180)):
            for f in (0,0,1,1):
                rows.append(self.row(i,f=f));y.append(int(rng.random()<expit(-.5+.9*f+b)))
        fit=models.fit_binary(rows,y,('feature_count',),nodes=24)
        self.assertEqual(fit['status'],'ok',fit.get('reason'))
        self.assertGreater(fit['theta'][1],.3)
        self.assertTrue(np.isfinite(fit['random_intercept_sd']))
        contrast=models.binary_contrasts(fit,'feature_count')[0]
        self.assertGreater(contrast['difference_pp'],0)
        self.assertLess(contrast['ci_low_pp'],contrast['ci_high_pp'])
        higher=models.fit_binary(rows,y,('feature_count',),nodes=36)
        np.testing.assert_allclose(fit['theta'][:2],higher['theta'][:2],atol=.01)

    def test_missing_prompt_ids_and_separation_do_not_return_spurious_p_values(self):
        rows=[self.row(i,f=i%2) for i in range(20)]
        self.assertEqual(models.fit_binary(rows,[True]*20,('feature_count',))['status'],'not estimable')
        rows[0]['pairing_key']=None
        fit=models.fit_binary(rows,[i%3==0 for i in range(20)],('feature_count',))
        self.assertEqual(fit['status'],'not estimable')
        self.assertIn('IDs',fit['reason'])

    def test_negative_binomial_gradient_including_exposure(self):
        x=np.array([[1,0],[1,1],[1,0],[1,1]],float);y=np.array([0,3,1,8]);exposure=np.array([40,80,60,100])
        objective,_=models.nb_objective(x,y,exposure);theta=np.array([-3.,.5,-1.])
        self.assertLess(check_grad(lambda p:objective(p)[0],lambda p:objective(p)[1],theta),1e-4)

    def test_fdr_adjustment_known_values_and_constants(self):
        adjusted=correlations.adjust_fdr([.01,.03,.04,None,.002])
        np.testing.assert_allclose(adjusted[[0,1,2,4]],[.02,.04,.04,.008])
        self.assertTrue(np.isnan(adjusted[3]))
        by=correlations.adjust_fdr([.01,.03,.04,None,.002],'BY')
        np.testing.assert_allclose(by[[0,1,2,4]],adjusted[[0,1,2,4]]*sum(1/i for i in range(1,5)))

    def test_permutations_respect_verified_repeated_prompt_blocks(self):
        x=[0,1]*8;y=[a+b for a in range(8) for b in (0,1)];ids=[('p',i) for i in range(8) for _ in (0,1)]
        result=correlations.correlation_test(x,y,ids,repetitions=199,seed=2)
        self.assertEqual(result['scheme'],'within verified prompt blocks')
        self.assertEqual(result['prompt_clusters'],8)
        self.assertGreaterEqual(result['p_value'],1/200)
        missing=correlations.correlation_test(x,y,[None]*16,repetitions=19)
        self.assertIsNone(missing['p_value']);self.assertIsNotNone(missing['spearman_rho'])
        constant=correlations.correlation_test(x,[1]*16,ids,repetitions=19)
        self.assertIsNone(constant['spearman_rho'])
        self.assertIsNone(constant['p_value'])

    def test_correlation_family_corrects_all_conditional_tests_not_selected_pair(self):
        rows=[self.row(i,l=l,f=f,value=.01*(i+l+f)) for l in (0,1,3) for f in (0,1) for i in range(8)]
        result=correlations.correlation_family(rows,['Case=Ine'],repetitions=39)
        self.assertEqual(len(result),5) # 2 F strata for L; 3 L strata for F
        self.assertTrue(all(r['family_tests']==5 for r in result))
        self.assertTrue(all(r['p_adjusted_BH']>=r['p_value'] for r in result))

    def test_kfa_same_length_baseline_shared_prompts_and_undefined_features(self):
        rows=[]
        for i in range(12):
            for f in (0,1):
                r=self.row(i,f=f,value=.02*(i+1+2*f));r['linguistic'].update(constant=1,missing=None);rows.append(r)
        effects,audit=kfa.compare_setting(rows,['Case=Ine','constant','missing'],generation='run',lemma_count=0,feature_count=1,target_sentences=10,repetitions=49)
        self.assertEqual(audit['matched_prompts'],12)
        effect=next(r for r in effects if r['feature']=='Case=Ine')
        self.assertGreater(effect['d'],0);self.assertTrue(effect['directly_requested']);self.assertEqual(effect['valid_bootstraps'],49)
        self.assertTrue(all(not r['included'] for r in effects if r['feature']!='Case=Ine'))
        absent,_=kfa.compare_setting(rows,['Case=Ine'],generation='run',lemma_count=0,feature_count=1,target_sentences=20)
        self.assertEqual(absent,[])


class NotebookLocationTests(unittest.TestCase):
    def test_notebook_support_lives_outside_main_packages(self):
        root=Path(__file__).resolve().parents[1]
        for name in ('constraint_reporting.py','constraint_plots.py','report_views.py'):
            self.assertFalse((root/'src/linguistic_eval'/name).exists())
        self.assertTrue((root/'notebooks/constraint_report/dashboard.py').is_file())


if __name__=='__main__':unittest.main()
