"""Notebook calculations, denominators and read-only file workflow, without NLP."""

from copy import deepcopy
import json
from math import sqrt
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from linguistic_eval._files import digest, write_json, write_text
from notebooks.constraint_report import data as report
from notebooks.constraint_report import legacy_views as report_views
from test_deterministic_workflow import TEXT, CONLLU, CONSTRAINTS


class ReportingMathTests(unittest.TestCase):
    def make_row(self, length=9, lemma_status='passed'):
        return {'analysis_ok':True,'checks':[
            {'group':'vocabulary_constraints','feature':'koulu','status':lemma_status,'target':{'min':1},'realized_value':1},
            {'group':'length_constraints','feature':'number_of_sentences','status':'passed' if length==10 else 'failed',
             'target':{'min':10,'max':10},'realized_value':length}]}

    def test_tolerance_relaxes_only_sentence_count_and_never_rescues_unavailable_checks(self):
        rows=[self.make_row(),self.make_row(lemma_status='failed'),self.make_row(12),self.make_row(10)]
        rows.append({**self.make_row(),'analysis_ok':False})
        before=deepcopy(rows)
        relaxed=report.apply_tolerance(rows,1)
        self.assertEqual([r['strict_pass'] for r in relaxed],[False,False,False,True,False])
        self.assertEqual([r['relaxed_pass'] for r in relaxed],[True,False,False,True,False])
        self.assertEqual(rows,before)
        self.assertEqual([r['strict_pass'] for r in report.apply_tolerance(rows,0)],
                         [r['relaxed_pass'] for r in report.apply_tolerance(rows,0)])
        other=self.make_row()
        other['checks'].append({'group':'length_constraints','feature':'number_of_words','status':'failed'})
        self.assertFalse(report.apply_tolerance([other],1)[0]['relaxed_pass'])
        for n in (-1,1.5,True):
            with self.assertRaises(ValueError):report.apply_tolerance([],n)

    def test_rank_correlation_ties_constants_missing_and_sign(self):
        self.assertAlmostEqual(report.spearman([0,0,1,1],[1,2,3,4]),2/sqrt(5))
        self.assertAlmostEqual(report.spearman([1,2,3],[2,3,1]),-.5)
        self.assertEqual(report.spearman([1,2,3],[3,2,1]),-1)
        self.assertIsNone(report.spearman([1,1],[2,3]))
        self.assertIsNone(report.spearman([],[]))
        with self.assertRaises(ValueError):report.spearman([1],[])
        rows=[{'lemma_count':i,'feature_count':1,'target_sentences':10,'generation':'run',
               'linguistic':{'Case=Ine':v}} for i,v in [(0,.1),(1,.2),(3,None),(5,.4)]]
        result=report.feature_correlations(rows,['Case=Ine'])[0]
        self.assertEqual((result['n'],result['missing'],result['levels']),(3,1,3))
        self.assertEqual(result['spearman_rho'],1)

    def test_tolerant_failure_view_preserves_missing_results_and_saved_bounds(self):
        checks = self.make_row(9)['checks']
        before = deepcopy(checks)
        loose = report.tolerant_checks(checks,1)
        self.assertEqual(loose[-1]['status'],'passed')
        self.assertEqual(loose[-1]['target'],{'min':10,'max':10})
        self.assertEqual(checks,before)
        for status in ('unavailable','unsupported'):
            unmeasured = [{**checks[-1],'status':status}]
            self.assertEqual(report.tolerant_checks(unmeasured,5)[0]['status'],status)
        impossible = [{**checks[-1],'realized_value':0}]
        self.assertEqual(report.tolerant_checks(impossible,100)[0]['status'],'failed')

    def test_missing_linguistic_annotations_are_not_zero_rates(self):
        conllu=CONLLU.replace('\tNOUN\t','\t_\t')
        from linguistic_eval.feature_extractor import extract_features
        values,_=report._linguistic_values(conllu,extract_features(conllu))
        self.assertIsNone(values['NOUN'])
        self.assertEqual(values['Case=Ine'],1/8)

    def test_absent_groups_and_paired_unavailable_denominators(self):
        row=self.make_row(10)
        row.update(setting='cell',pairing_key=('pool','one',None,None),generation='run',
                   lemma_count=1,feature_count=0,target_sentences=10)
        first=report.apply_tolerance([row])[0]
        second={**first,'target_sentences':20,'analysis_ok':False}
        result=report.paired_length_comparison([first,second])[0]
        self.assertEqual((result['available_sampling_pairs'],result['verified_pairs'],result['excluded_unusable_pairs']),(1,0,1))
        self.assertIsNone(result['strict_difference_pp'])
        self.assertNotIn('linguistic_constraints',{r['group'] for r in report.group_summary([first])})

    def test_stratified_contrasts_interactions_and_wilson(self):
        rows=[{'setting':f'{l}-{f}','lemma_count':l,'feature_count':f,'target_sentences':10,
               'generation':'run','strict_pct':v} for l,f,v in [(0,0,80),(1,0,70),(0,1,60),(1,1,30)]]
        contrasts=report.contrasts(rows,metrics=('strict_pct',))
        self.assertEqual([r['difference'] for r in contrasts],[-10,-30])
        self.assertEqual(report.interactions(rows)[0]['difference_in_differences_pp'],-20)
        low,high=report.wilson(0,10)
        self.assertAlmostEqual(low,0);self.assertGreater(high,0)
        self.assertEqual(report.wilson(0,0),(None,None))

    def test_views_are_valid_svg_and_escape_source_labels(self):
        rows=[{'setting':'<unsafe>','generation':'run','lemma_count':i,'feature_count':0,
               'target_sentences':10,'strict_pct':i*10,'planned':100} for i in [0,1,3,5]]
        with patch.object(report_views,'_display',side_effect=lambda html:html):
            html=report_views.lines(rows,title='<unsafe>',percent=True)
            self.assertNotIn('<unsafe>',html)
            for svg in re.findall(r'<svg.*?</svg>',html,re.S): ET.fromstring(svg)
            self.assertIn('absent (0)',report_views.heatmaps(rows))
            ET.fromstring(re.search(r'<svg.*?</svg>',report_views.histogram([1,1,2]),re.S).group())


class SavedReportingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.eval=self.root/'evaluations'

    def fixture(self,name='pilot_l3_f4_s2',target=2,missing=False):
        folder=self.eval/name/'run'
        constraints=deepcopy(CONSTRAINTS)
        constraints['length_constraints']['number_of_sentences']={'min':target,'max':target}
        entry={'text_id':digest(name)[:24],'request_id':name+'-r1','attempt_id':'a1',
               'text':TEXT,'text_sha256':digest(TEXT),'constraints':constraints,'source_generation':'run'}
        write_json(folder/'constraints.json',{'experiment':name,'generation':'run','logical_generation':True,
            'complete':not missing,'expected_requests':2 if missing else 1,'texts':[entry]})
        path=folder/'conllus'/(entry['text_id']+'.conllu')
        write_text(path,CONLLU)
        write_json(path.with_suffix('.json'),{'status':'parsed','parsing_version':'2',
            'text_sha256':digest(TEXT),'conllu_sha256':digest(CONLLU),'parser':{},'execution':{}})
        request={'request_id':entry['request_id'],'conditions':{'constraints':constraints},
                 'metadata':{'sampling':dict(lemma_sampling_id='lemmas',lemma_selection_id='one',
                                            feature_sampling_id='features',feature_selection_id='one')}}
        request_path=self.root/'experiments'/name/'requests.jsonl'
        write_text(request_path,json.dumps(request)+'\n')
        write_json(request_path.with_name('request_plan.json'),{'requests_sha256':digest(request_path.read_text())})
        return folder,entry,path

    def test_loading_without_caches_is_read_only_and_planned_denominator_includes_missing(self):
        folder,entry,path=self.fixture(missing=True)
        before={str(p):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with patch('subprocess.Popen') as spawn:
            data=report.load_evaluations(self.eval,experiment_prefix='pilot',generation='run',project_root=self.root)
            spawn.assert_not_called()
        rows=report.apply_tolerance(data['records'])
        summary=report.setting_summary(rows,data['coverage'])[0]
        self.assertEqual((summary['strict_pass'],summary['strict_pct'],summary['strict_pct_of_usable']),(1,50,100))
        self.assertEqual(data['coverage'][0]['verified_sampling_metadata'],1)
        self.assertEqual(before,{str(p):p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        stats=report.describe(report.population(rows))
        self.assertEqual(next(r for r in stats if r['metric']=='words')['mean'],6)

    def test_stale_parse_is_an_error_not_a_pass_or_a_zero_feature_value(self):
        folder,entry,path=self.fixture()
        sidecar=json.loads(path.with_suffix('.json').read_text());sidecar['conllu_sha256']='wrong'
        write_json(path.with_suffix('.json'),sidecar)
        data=report.load_evaluations(self.eval,experiment_prefix='pilot',generation='run')
        row=report.apply_tolerance(data['records'])[0]
        self.assertFalse(row['strict_pass']);self.assertFalse(row['relaxed_pass'])
        self.assertEqual(row['linguistic'],{})
        self.assertEqual(len(data['issues']),1)
        details=report.constraint_summary([row])
        self.assertTrue(all(r.get('unavailable',0)==1 or r.get('unsupported',0)==1 for r in details))

    def test_duplicate_settings_are_rejected_and_explicit_selection_works(self):
        self.fixture()
        self.fixture('pilot_copy')
        with self.assertRaisesRegex(ValueError,'Multiple evaluations'):
            report.load_evaluations(self.eval,experiment_prefix='pilot',generation='run')
        data=report.load_evaluations(self.eval,experiment_prefix='pilot',generation='run',experiments=['pilot_copy'])
        self.assertEqual(len(data['coverage']),1)

    def test_verified_sampling_pairs_and_optional_kfa(self):
        self.fixture('pilot_s2',target=2)
        self.fixture('pilot_s3',target=3)
        data=report.load_evaluations(self.eval,experiment_prefix='pilot',generation='run',project_root=self.root,with_kfa=True)
        rows=report.apply_tolerance(data['records'])
        paired=report.paired_length_comparison(rows)[0]
        self.assertEqual(paired['verified_pairs'],1)
        self.assertEqual(paired['strict_difference_pp'],-100)
        self.assertEqual(paired['relaxed_difference_pp'],0)
        self.assertIn('MeanTreeDepth',rows[0]['linguistic'])
        self.assertIsNone(rows[0]['linguistic']['SMOG'])
        self.assertIsNone(rows[0]['linguistic']['Parsebank_common'])

    def test_full_kfa_does_not_overwrite_unavailable_basic_detector_values(self):
        folder,entry,path=self.fixture()
        changed=path.read_text().replace('\tNOUN\t','\t_\t')
        path.write_text(changed)
        sidecar=json.loads(path.with_suffix('.json').read_text())
        sidecar['conllu_sha256']=digest(changed)
        write_json(path.with_suffix('.json'),sidecar)
        dataset=report.load_evaluations(self.eval,experiment_prefix='pilot',generation='run',with_kfa=True)
        self.assertIsNone(dataset['records'][0]['linguistic']['NOUN'])


if __name__=='__main__':unittest.main()
