"""Approved linguistic links, request exposure and filter-before-ranking semantics."""
from copy import deepcopy
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from notebooks.constraint_report import feature_links as links

PLOTS_AVAILABLE=all(importlib.util.find_spec(m) for m in ('matplotlib','numpy','pandas','scipy','ipywidgets'))
if PLOTS_AVAILABLE:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    import numpy as np
    from notebooks.constraint_report import plots,kfa
    from notebooks.constraint_report.dashboard import ConstraintReport


def effect(feature,d=1):
    return dict(feature=feature,d=d,abs_d=abs(d),included=True,ci_low=d-.1,ci_high=d+.1)


def row(*features,lemmas=()):
    return dict(requested_features=tuple('linguistic_constraints:'+f for f in features),requested_lemmas=lemmas)


class FeatureLinkTests(unittest.TestCase):
    def test_approved_mapping_and_no_contrast_or_tense_inference(self):
        effects=[effect(f) for f in ('PartForm=Pres','VerbForm=Part','VERB','AUX','acl','LV_participial_acl',
                                     'Tense=Pres','Tense=Past','PartForm=Past','PartForm=Agt','PartForm=Neg','Voice=Act')]
        links.annotate_effects(effects,[row('PartForm=Pres')])
        categories={r['feature']:r['link_category'] for r in effects}
        self.assertEqual(categories['PartForm=Pres'],'exact')
        self.assertEqual(categories['VerbForm=Part'],'direct')
        for f in ('VERB','AUX','acl','LV_participial_acl'):self.assertEqual(categories[f],'likely')
        for f in ('Tense=Pres','Tense=Past','PartForm=Past','PartForm=Agt','PartForm=Neg','Voice=Act'):
            self.assertEqual(categories[f],'unmapped')
        cases=[effect(f) for f in ('Case=Ine','Case=Nom','Case=Par','Case=Gen')]
        links.annotate_effects(cases,[row('Case=Ine')])
        self.assertEqual([r['link_category'] for r in cases],['exact','unmapped','unmapped','unmapped'])
        links.annotate_effects(cases,[row('nsubj')])
        self.assertEqual([r['link_category'] for r in cases],['unmapped','likely','likely','likely'])

    def test_precedence_and_exposure_do_not_double_count_shared_controls(self):
        effects=[effect('PRON'),effect('PUNCT')]
        records=[row('PronType=Rel','SCONJ'),row('nsubj')]
        links.annotate_effects(effects,records)
        pron,punct=effects
        self.assertEqual((pron['link_category'],pron['link_exposure_pct'],pron['any_link_exposure_pct']),('direct',50,100))
        self.assertEqual((punct['link_category'],punct['link_requests'],punct['link_exposure_pct']),('likely',1,50))
        self.assertEqual(len(punct['link_details']),2)
        self.assertTrue(all(r['requests']==1 for r in punct['link_details']))
        records.append(row('PRON'))
        links.annotate_effects(effects,records)
        self.assertEqual(pron['link_category'],'exact')
        self.assertAlmostEqual(pron['link_exposure_pct'],100/3)
        self.assertEqual(pron['any_link_exposure_pct'],100)

    def test_lemma_pos_uses_normalized_lemma_not_inflected_source_form(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'words.csv'
            path.write_text('Word;lemma;upos;selected\nruohovartisissa;ruoho#vartinen;ADJ;1\nvalo;valo;NOUN|VERB;1\nvirtaa;virrata;VERB;0\n',encoding='utf-8')
            mapping,source=links.load_lemma_pos(path)
            self.assertEqual(mapping,{'ruohovartinen':('ADJ',),'valo':('NOUN','VERB')})
            self.assertEqual(len(source['sha256']),64)
            effects=[effect(f) for f in ('ADJ','NOUN','VERB','Case=Ine','Tense=Pres')]
            audit=links.annotate_effects(effects,[row(lemmas=('ruohovartinen','valo','missing'))],lemma_pos=mapping)
            self.assertEqual([r['link_category'] for r in effects],['direct','likely','likely','unmapped','unmapped'])
            self.assertEqual(audit['unmapped_lemmas'],['missing'])

    def test_blue_and_mathematical_dependence_are_separate(self):
        effects=[effect('root'),effect('MLS'),effect('MATTR')]
        links.annotate_effects(effects,[row('SCONJ')])
        self.assertTrue(all(r['link_category']=='unmapped' for r in effects))
        self.assertIn('1/MLS',effects[0]['dependence_note'])
        self.assertIsNone(effects[2]['dependence_note'])
        details=links.link_details(effects)
        self.assertEqual(len(details),3)
        self.assertTrue(all(r['category']=='unmapped' for r in details))

    def test_filtering_precedes_limit_and_preserves_all_statistics(self):
        effects=[dict(effect(f'exact{i}',30-i),link_category='exact') for i in range(20)]
        effects += [dict(effect(f'blue{i}',-i),link_category='unmapped') for i in range(1,6)]
        before=deepcopy(effects)
        selected=links.eligible_effects(effects,('unmapped',),top=3)
        self.assertEqual([r['feature'] for r in selected],['blue5','blue4','blue3'])
        self.assertEqual(links.eligible_effects(effects,(),top=20),[])
        self.assertEqual(effects,before)
        with self.assertRaises(ValueError):links.eligible_effects(effects,['contrast'])


@unittest.skipUnless(PLOTS_AVAILABLE,'Install requirements/notebooks.txt.')
class FeatureLinkPlotTests(unittest.TestCase):
    def tearDown(self):plt.close('all')

    def test_four_colours_and_exposure_labels(self):
        effects=[dict(effect(f,d=4-i),link_category=category,link_exposure_pct=25,dependence_note=None)
                 for i,(f,category) in enumerate(zip(('red','orange','green','blue'),links.CATEGORIES))]
        fig=plots.kfa_forest(effects)
        colours=[c.get_facecolors()[0] for c in fig.axes[0].collections if len(c.get_facecolors())]
        np.testing.assert_allclose(colours,[to_rgba(links.CATEGORY_COLORS[c]) for c in links.CATEGORIES])
        self.assertIn('[25.0%]',fig.axes[0].get_yticklabels()[0].get_text())
        self.assertNotIn('%',fig.axes[0].get_yticklabels()[-1].get_text())
        empty=plots.kfa_forest(effects,categories=())
        self.assertTrue(any('No features remain' in t.get_text() for t in empty.axes[0].texts))

    def dataset(self):
        records=[];coverage=[];features=('PartForm=Pres','VerbForm=Part','VERB','NOUN','Tense=Pres')
        for f,l in ((0,0),(1,3)):
            setting=f'l{l}f{f}'
            for i in range(8):
                record=row(*(['PartForm=Pres'] if f else []),lemmas=('puro',) if l else ())
                record.update(generation='run',setting=setting,experiment=setting,lemma_count=l,feature_count=f,target_sentences=10,
                    pairing_key=('pool',str(i),None,None),analysis_ok=True,measured=True,
                    checks=[dict(group='length_constraints',feature='number_of_sentences',status='passed',target={'min':10,'max':10},realized_value=10)],
                    linguistic={name:.01*(i+1)+f*(j+1)*.02 for j,name in enumerate(features)})
                records.append(record)
            coverage.append(dict(setting=setting,generation='run',lemma_count=l,feature_count=f,target_sentences=10,planned=8))
        return dict(records=records,coverage=coverage,issues=[],parser_profiles={},feature_catalog={f:{} for f in features},with_kfa=True)

    def test_category_changes_and_bootstrap_share_unfiltered_cache(self):
        report=ConstraintReport(self.dataset(),features=['NOUN'],bootstrap_repetitions=29)
        report.lemma_pos={'puro':('NOUN',)}
        with patch.object(kfa,'compare_setting',wraps=kfa.compare_setting) as calculate:
            report.kfa_view()
            self.assertEqual(calculate.call_count,1)
            cached=next(iter(report.kfa_cache.values()))
            before=[(r['feature'],r['d']) for r in cached[0]]
            report.panels['kfa_presets'].children[-1].click()
            self.assertEqual(calculate.call_count,1)
            self.assertEqual([r['feature'] for r in links.eligible_effects(cached[0],['unmapped'])],['Tense=Pres'])
            for checkbox in report.selectors['kfa_categories'].values():checkbox.value=False
            self.assertEqual(calculate.call_count,1)
            report.panels['kfa_bootstrap'].run()
            self.assertEqual(calculate.call_count,2)
            updated=next(iter(report.kfa_cache.values()))
            self.assertEqual(updated[1]['bootstrap_repetitions'],29)
            self.assertEqual([(r['feature'],r['d']) for r in updated[0]],before)
            self.assertTrue(all(r['valid_bootstraps']==29 for r in updated[0]))
            self.assertNotIn('show_exact',calculate.call_args.kwargs)
        self.assertFalse(plt.get_fignums())


if __name__=='__main__':unittest.main()
