"""Plot semantics, conditional statistics and single widget rendering; no NLP."""

import importlib.util
import unittest
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(name) for name in ('matplotlib', 'numpy', 'pandas', 'ipywidgets'))
if AVAILABLE:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from notebooks.constraint_report import plots


@unittest.skipUnless(AVAILABLE, 'Install requirements/notebooks.txt for notebook plot checks.')
class PlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def summaries(self):
        return [{'setting':f'{l}-{f}', 'generation':'run', 'lemma_count':l, 'feature_count':f,
                 'target_sentences':10, 'planned':100, 'strict_pct':v, 'relaxed_pct':v+10}
                for l,f,v in [(0,0,80),(1,0,70),(0,1,60),(1,1,30)]]

    def failures(self):
        base={'setting':'cell','generation':'run','lemma_count':0,'feature_count':1,'target_sentences':10}
        return [{**base,'analysis_ok':True,'checks':[
            {'group':'linguistic_constraints','feature':'Case=Ine','status':status},
            {'group':'length_constraints','feature':'number_of_sentences','status':'failed',
             'target':{'min':10,'max':10},'realized_value':sentences}]}
            for sentences,status in [(9,'passed'),(12,'failed')]]

    def test_failure_panels_recompute_only_sentence_failures(self):
        rows=self.failures()
        fig=plots.failure_overview(rows,tolerance=1)
        strict,loose=[ax.images[0].get_array() for ax in fig.axes if ax.images]
        # Morphosyntax remains 50%; sentence failures fall from 100% to 50%.
        np.testing.assert_allclose(strict,[[50,100,0]])
        np.testing.assert_allclose(loose,[[50,50,0]])
        zero=plots.failure_overview(rows,tolerance=0)
        np.testing.assert_equal(zero.axes[0].images[0].get_array(),zero.axes[1].images[0].get_array())
        self.assertEqual(rows[0]['checks'][1]['status'],'failed')
        setting=plots.failure_setting(rows,tolerance=1)
        self.assertEqual([p.get_width() for p in setting.axes[0].patches],[50,100])
        self.assertEqual([p.get_width() for p in setting.axes[1].patches],[50,50])

    def test_absent_families_and_unavailable_checks_are_not_fabricated_failures(self):
        good=self.failures()[0]
        bad={**good,'analysis_ok':False,'checks':[{'group':'linguistic_constraints','feature':'Case=Ine','status':'unavailable'}]}
        cell=plots.failure_compilation([good,bad],tolerance=1)[0]
        self.assertNotIn('Lemma requirements',cell['families'])
        self.assertEqual(cell['families']['Morphosyntax'],{'requested':2,'measured':1,'failed':0})
        self.assertEqual(cell['unavailable'],1)
        fig=plots.failure_overview([good,bad])
        for ax in fig.axes[:2]:self.assertEqual(float(ax.images[0].get_array()[0,-1]),50)
        with self.assertRaisesRegex(ValueError,'Select a requested sentence count'):
            plots.failure_overview([good,{**good,'target_sentences':20}])

    def test_satisfaction_panels_use_distinct_metrics_and_one_fixed_control(self):
        rows=self.summaries()+[{**r,'target_sentences':20,'strict_pct':0,'relaxed_pct':0} for r in self.summaries()]
        fig=plots.satisfaction_curves(rows,fixed_value=10,tolerance=2)
        self.assertEqual(len(fig.axes),2)
        np.testing.assert_equal(fig.axes[0].lines[0].get_ydata(),[80,70])
        np.testing.assert_equal(fig.axes[1].lines[0].get_ydata(),[90,80])
        self.assertIn('±2',fig.axes[1].get_title())
        with self.assertRaises(ValueError):plots.satisfaction_curves(rows,varying='lemma_count',series='lemma_count')

    def test_paired_dots_retain_counts_and_difference_direction(self):
        row={'generation':'run','lemma_count':1,'feature_count':0,'from_sentences':10,'to_sentences':20,
             'verified_pairs':95,'strict_difference_pp':-12,'relaxed_difference_pp':4}
        fig=plots.paired_length_plot([row])
        self.assertEqual(len(fig.axes),1)
        self.assertEqual(float(fig.axes[0].collections[0].get_offsets()[0,0]),-12)
        self.assertEqual(float(fig.axes[0].collections[1].get_offsets()[0,0]),4)
        self.assertIn('n=95',fig.axes[0].get_yticklabels()[0].get_text())
        self.assertIn('longer − shorter',fig.axes[0].get_xlabel())

    def feature_rows(self):
        rows=[{**r,'linguistic':{'NOUN':v}} for r,v in zip(self.summaries(),(.1,.3,.8,.9))]
        return rows

    def test_selected_feature_profile_has_only_three_panels_and_percent_units(self):
        fig=plots.feature_profile(self.feature_rows(),'NOUN',fixed={'lemma_count':1,'feature_count':0,'target_sentences':10})
        self.assertEqual(len(fig.axes),3)
        self.assertIn('% of all tokens',fig.axes[0].get_ylabel())
        self.assertEqual(fig.axes[0].get_xlabel(),'Required lemmas')
        self.assertEqual(fig.axes[2].get_xlabel(),'Requested sentences')

    def test_correlation_uses_all_text_values_in_exactly_one_stratum(self):
        rows=[{'generation':'run','lemma_count':x,'feature_count':1,'target_sentences':10,
               'linguistic':{'NOUN':y}} for x,y in [(0,.1),(0,.2),(1,.3),(1,.4),(1,None)]]
        # These must not affect the plotted coefficient or sample count.
        rows += [{**rows[0],'feature_count':0,'linguistic':{'NOUN':100}},
                 {**rows[0],'generation':'other','linguistic':{'NOUN':100}}]
        with patch.object(plots.report,'spearman',wraps=plots.report.spearman) as rho:
            fig=plots.relationship_plot(rows,metric='NOUN',varying='lemma_count',
                fixed={'feature_count':1,'target_sentences':10},generation='run',linguistic=True,correlation=True)
        self.assertEqual(rho.call_args.args,([0,0,1,1],[.1,.2,.3,.4]))
        self.assertIn('+0.894',fig.axes[0].get_title())
        self.assertIn('n = 4',fig.axes[0].get_title())
        self.assertIn('Missing values excluded: 1',fig.get_supxlabel())
        self.assertIn('% of all tokens',fig.axes[0].get_ylabel())
        self.assertEqual(len(fig.axes),1)

    def test_constant_feature_has_undefined_correlation_and_fixed_controls_required(self):
        rows=[{**r,'linguistic':{'NOUN':.2}} for r in self.summaries()]
        fig=plots.relationship_plot(rows,metric='NOUN',varying='lemma_count',
            fixed={'feature_count':0,'target_sentences':10},linguistic=True,correlation=True)
        self.assertIn('undefined',fig.axes[0].get_title())
        with self.assertRaisesRegex(ValueError,'Fix exactly'):
            plots.relationship_plot(rows,metric='NOUN',varying='lemma_count',fixed={},linguistic=True)

    def test_histogram_labels_units_and_normalizes_each_length_group(self):
        rows=[{'target_sentences':s,'words':v} for s in (10,20) for v in (10,20)]
        fig=plots.distribution_plot(rows,metric='words',label='Lemmas: 1')
        ax=fig.axes[0]
        self.assertEqual(ax.get_xlabel(),'Words per text')
        self.assertIn('%',ax.get_ylabel())
        self.assertAlmostEqual(sum(p.get_height() for p in ax.patches),200)
        self.assertTrue(all('n=2' in text.get_text() for text in ax.get_legend().get_texts()))

    def test_widget_renders_once_on_creation_and_replaces_figure_on_change(self):
        selectors=plots.controls(self.summaries())
        def draw(**values):
            fig,ax=plt.subplots();ax.plot([0,values['lemma_count']])
            plots.show_figure(fig)
        with patch('IPython.display.display') as outside_display:
            panel=plots.interactive_panel(draw,selectors)
            output=panel.children[1]
            self.assertEqual(len(output.outputs),1)
            selectors['lemma_count'].value=0
            self.assertEqual(len(output.outputs),1)
            outside_display.assert_not_called()
        self.assertEqual(plt.get_fignums(),[])
        panel.close()

    def test_selectors_distinguish_varied_controls_from_held_values(self):
        selectors=plots.relationship_controls(self.summaries())
        self.assertTrue(selectors['lemma_count'].disabled)
        self.assertFalse(selectors['feature_count'].disabled)
        selectors['varying'].value='feature_count'
        self.assertFalse(selectors['lemma_count'].disabled)
        self.assertTrue(selectors['feature_count'].disabled)
        effects=plots.effect_controls(self.summaries())
        for varying in plots.report.FACTORS:
            effects['varying'].value=varying
            self.assertNotEqual(effects['varying'].value,effects['series'].value)
            self.assertEqual(sum(effects[k].disabled for k in plots.report.FACTORS),2)

    def test_independent_generations_cannot_be_pooled_silently(self):
        rows=self.summaries()+[{**r,'generation':'other'} for r in self.summaries()]
        with self.assertRaisesRegex(ValueError,'Select a generation'):
            plots.satisfaction_curves(rows)


if __name__=='__main__':unittest.main()
