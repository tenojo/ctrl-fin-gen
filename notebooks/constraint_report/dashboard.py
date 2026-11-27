"""The notebook's UI wiring. Each public view corresponds to one report section.

Statistical calculations run only on explicit local-analysis buttons. Results
are cached by the complete selection and settings; changing a selector never
silently reuses a result from another selection. No generation/parsing/export.
"""
from collections import defaultdict
from html import escape
import json
from pathlib import Path
import numpy as np
import ipywidgets as widgets
from IPython.display import HTML
from scipy.stats import chi2
from . import data,plots,summaries,models,kfa,correlations,feature_links


def dropdown(options, label, value=None, width='290px'):
    options=list(options)
    kwargs={} if value is None else {'value':value}
    return widgets.Dropdown(options=options,description=label,layout=widgets.Layout(width=width),
                            style={'description_width':'initial'},**kwargs)


def values(selectors):return {key:widget.value for key,widget in selectors.items()}


class ConstraintReport:
    def __init__(self,dataset,*,tolerance=1,features=None,seed=40,bootstrap_repetitions=500,permutations=9999,quadrature_nodes=20,lemma_pos_source=None):
        self.dataset=dataset;self.records=data.apply_tolerance(dataset['records'],tolerance);self.tolerance=tolerance
        self.lemma_pos,self.lemma_pos_provenance=feature_links.load_lemma_pos(lemma_pos_source)
        self.seed=seed;self.bootstrap_repetitions=bootstrap_repetitions;self.permutations=permutations;self.nodes=quadrature_nodes
        self.features=tuple(data.BASIC_FEATURES if features is None else features)
        if not self.features:raise ValueError('Select at least one correlation outcome.')
        for name,value in [('bootstrap repetitions',bootstrap_repetitions),('permutations',permutations),('quadrature nodes',quadrature_nodes)]:
            if type(value) is not int or value<1:raise ValueError(f'{name} must be a positive integer.')
        unknown=set(self.features)-dataset['feature_catalog'].keys()
        if unknown:raise ValueError(f'Unknown analysis features: {sorted(unknown)}')
        if not dataset['with_kfa'] and set(self.features)-set(data.BASIC_FEATURES):
            raise ValueError('Load ENABLE_KFA=True for the selected additional linguistic features.')
        self.runs=sorted({r['generation'] for r in self.records})
        self.coverage=dataset['coverage'];self.summaries={n:summaries.success_summary(self.records,self.coverage,tolerance=n) for n in {0,tolerance}}
        self.occurrences={};self.kfa_cache={};self.correlation_cache={};self.interval_cache={};self.panels={};self.selectors={};self.model_results={}

    def _remember(self,name,selectors,panel):
        self.panels[name]=panel;self.selectors[name]=selectors;return panel

    def _mode(self):return dropdown([('Strict',0),(f'±{self.tolerance} sentences',self.tolerance)],'Sentence check') if self.tolerance else dropdown([('Strict',0)],'Sentence check')

    def _run(self):return dropdown(self.runs,'Run',width='330px')

    def success_view(self):
        base=plots.controls(self.records);selectors={k:base[k] for k in ('generation','target_sentences')}
        def draw(generation,target_sentences):
            plots.show_figure(plots.success_heatmaps(self.summaries[0],self.summaries[self.tolerance],generation=generation,
                target_sentences=target_sentences,tolerance=self.tolerance))
        return self._remember('success',selectors,plots.interactive_panel(draw,selectors))

    def controls_view(self):
        selectors={'generation':self._run(),'tolerance':self._mode()}
        def draw(generation,tolerance):plots.show_figure(plots.control_success_lines(self.summaries[tolerance],generation=generation))
        panel=plots.interactive_panel(draw,selectors)
        def fit():
            current=values(selectors);selected=[r for r in self.records if r['generation']==current['generation']]
            result,tests,contrasts=models.success_models(selected,tolerance=current['tolerance'],nodes=self.nodes)
            self.model_results['success',tuple(current.items())]=(result,tests,contrasts)
            self._model_status(result)
            if result['status']=='ok':
                for method in ('BH','BY'):
                    adjusted=correlations.adjust_fdr([r['p_value'] for r in tests],method)
                    for row,value in zip(tests,adjusted):row['p_adjusted_'+method]=float(value)
                plots.dataframe(tests)
                levels=sorted({r['lemma_count'] for r in selected});a,b=levels[-2:]
                shown=[r for r in contrasts if (r['from_value'],r['to_value'])==(a,b)]
                plots.show_figure(plots.contrast_plot(shown,label=f'Adjusted change: {a} → {b} lemmas',
                    row_label=lambda r:f"{r['target_sentences']} sentences · features={plots.level(r['feature_count'])}"))
                plots.show_content(HTML('<p>All lemma-count contrasts are available in report.model_results. Intervals are pointwise Wald approximations.</p>'))
        action=plots.action_panel('Fit success model (local analysis)',fit)
        self._remember('controls',selectors,panel);self.panels['success_model']=action
        return widgets.VBox([panel,action])

    def difficulty_view(self):
        base=plots.controls(self.records)
        selectors={k:base[k] for k in ('generation','lemma_count','target_sentences')}
        selectors['n_features']=dropdown([1,3],'Requested features')
        stats=summaries.difficulty_summary(self.records)
        def draw(generation,lemma_count,target_sentences,n_features):
            plots.show_figure(plots.difficulty_plot(stats,generation=generation,lemma_count=lemma_count,target_sentences=target_sentences,n_features=n_features))
        panel=plots.interactive_panel(draw,selectors)
        def fit():
            current=values(selectors);rows=[r for r in self.records if r['generation']==current['generation']]
            result=models.difficulty_model(rows,current['n_features'],nodes=self.nodes)
            self.model_results['difficulty',current['generation'],current['n_features']]=result;self._model_status(result)
            if result['status']=='ok':
                reduced=models.fit_binary(result['rows'],[summaries.outcome(r,'Morphosyntax') for r in result['rows']],
                    ('lemma_count','target_sentences'),nodes=self.nodes)
                if reduced['status']=='ok':
                    statistic=max(0,2*(result['log_likelihood']-reduced['log_likelihood']));df=result['parameters']-reduced['parameters']
                    plots.dataframe([{'test':'Requested feature/triplet identity, adjusted for lemma count and length',
                                      'likelihood_ratio':statistic,'df':df,'p_value':float(chi2.sf(statistic,df))}])
                else:plots.show_content(HTML('<p>'+escape(reduced['reason'])+'</p>'))
        action=plots.action_panel('Fit feature-difficulty model',fit)
        self._remember('difficulty',selectors,panel);self.panels['difficulty_model']=action
        return widgets.VBox([panel,action])

    def _occurrence_stats(self,n_features):
        if n_features not in self.occurrences:
            self.occurrences[n_features]=summaries.occurrence_summary(self.records,n_features=n_features,
                repetitions=self.bootstrap_repetitions,seed=self.seed)
        return self.occurrences[n_features]

    def occurrence_view(self):
        base=plots.controls(self.records)
        selectors={k:base[k] for k in ('generation','lemma_count')}
        selectors.update(n_features=dropdown([1,3],'Feature controls'),measure=dropdown([('Presence','presence'),('Frequency / 100 tokens','frequency')],'Measure'))
        def draw(generation,lemma_count,n_features,measure):
            plots.show_figure(plots.occurrence_plot(self._occurrence_stats(n_features),generation=generation,lemma_count=lemma_count,measure=measure))
        panel=plots.interactive_panel(draw,selectors)
        outcome_feature=dropdown([(v,k) for k,v in summaries.CONTROL_FEATURES.items()],'Inspect feature',width='360px')
        self.selectors['occurrence_model_feature']=outcome_feature
        model_output=widgets.Output();last={}
        def show_model(_=None):
            model_output.outputs=();token=plots._PANEL_OUTPUT.set(model_output)
            try:
                feature=outcome_feature.value;current=values(selectors)
                if last.get('selection')!=current:plots.show_content(HTML('<p>Fit the five-feature family for the current selection.</p>'));return
                result=last['models'][feature];self._model_status(result)
                contrasts=last['contrasts'].get(feature,[])
                if result['status']=='ok' and contrasts:
                    if current['measure']=='presence':
                        plots.show_figure(plots.contrast_plot(contrasts,label=summaries.CONTROL_FEATURES[feature]+': adjusted presence contrasts',
                            row_label=lambda r:f"{r['target_sentences']} s · {r['from_value']} → {r['to_value']}"))
                    else:
                        plots.show_figure(plots.contrast_plot(contrasts,label=summaries.CONTROL_FEATURES[feature]+': frequency contrasts',
                            value='rate_ratio',low='ci_low',high='ci_high',reference=1,
                            row_label=lambda r:f"{r['from_group']} → {r['to_group']}"))
                    plots.details_table(contrasts,label='Contrasts and adjusted p-values')
            finally:plots._PANEL_OUTPUT.reset(token)
        def fit():
            current=values(selectors);rows=[r for r in self.records if r['generation']==current['generation'] and r['lemma_count']==current['lemma_count']]
            fits={};contrasts={};all_contrasts=[]
            for feature in summaries.CONTROL_FEATURES:
                result=models.occurrence_model(rows,feature,current['n_features'],measure=current['measure'],nodes=self.nodes);fits[feature]=result
                cc=(models.binary_contrasts(result,'occurrence_group') if current['measure']=='presence' else result.get('contrasts',[])) if result['status']=='ok' else []
                contrasts[feature]=cc;all_contrasts.extend(cc)
            for method in ('BH','BY'):
                adjusted=correlations.adjust_fdr([r['p_value'] for r in all_contrasts],method)
                for row,value in zip(all_contrasts,adjusted):row['p_adjusted_'+method]=float(value) if np.isfinite(value) else None
            last.update(selection=current,models=fits,contrasts=contrasts)
            self.model_results['occurrence',tuple(current.items())]=last.copy();show_model()
            plots.show_content(HTML('<p>FDR family: all estimable group contrasts across all five controlled features for this measure and selection.</p>'))
        outcome_feature.observe(show_model,names='value')
        for widget in selectors.values():widget.observe(show_model,names='value')
        action=plots.action_panel('Fit occurrence models (all five features)',fit)
        self._remember('occurrence',selectors,panel);self.panels['occurrence_models']=action
        return widgets.VBox([panel,action,outcome_feature,model_output])

    def _kfa_comparison(self,current,*,repetitions=None):
        """Presentation filters never enter the statistics/bootstrap cache key."""
        key=tuple(current.items())
        if repetitions is None and key in self.kfa_cache:return self.kfa_cache[key]
        effects,audit=kfa.compare_setting(self.records,tuple(self.dataset['feature_catalog']),**current,
            repetitions=0 if repetitions is None else repetitions,seed=self.seed,lemma_pos=self.lemma_pos)
        audit['lemma_pos_source']=self.lemma_pos_provenance
        self.kfa_cache[key]=(effects,audit)
        return effects,audit

    def kfa_view(self):
        selectors=plots.controls(self.records,default_features=1)
        category_selectors={f'show_{category}':widgets.Checkbox(value=True,indent=False,
            description=f'{feature_links.CATEGORY_LABELS[category]} ({color})',layout=widgets.Layout(width='280px'))
            for category,color in zip(feature_links.CATEGORIES,('red','orange','green','blue'))}
        def draw(**current):
            if not self.dataset['with_kfa']:
                plots.show_content(HTML('<p>Full KFA is disabled. Set ENABLE_KFA=True and reload; a basic-feature subset is not presented as a full KFA ranking.</p>'));return
            setting={key:current[key] for key in selectors}
            allowed=tuple(category for category in feature_links.CATEGORIES if current[f'show_{category}'])
            effects,audit=self._kfa_comparison(setting)
            if audit['status']!='ok':plots.show_content(HTML('<p>'+escape(audit['status'])+'</p>'));return
            eligible=feature_links.eligible_effects(effects,allowed)
            label=f"KFA · top {min(20,len(eligible))} of {len(eligible)} eligible features · L={setting['lemma_count']}, F={setting['feature_count']}, {setting['target_sentences']} sentences"
            plots.show_figure(plots.kfa_forest(effects,label=label,categories=allowed))
            plots.cards([('Controlled texts',audit['controlled_texts']),('Baseline texts',audit['baseline_texts']),
                         ('Estimable features',sum(r['included'] for r in effects)),('Bootstrap repetitions',audit['bootstrap_repetitions'])])
            plots.details_table(feature_links.link_details(eligible[:20]),label='Displayed feature links, sources and request exposure',
                columns=['feature','display_category','display_category_exposure_pct','category','control','reason','source','requests','exposure_pct','dependence_note'])
            if audit.get('unmapped_lemmas'):
                plots.show_content(HTML('<p>Some requested lemmas have no supplied lexical POS: '+escape(', '.join(audit['unmapped_lemmas']))+'. No POS links were inferred for them.</p>'))
            if audit.get('bootstrap_status') not in (None,'ok'):plots.show_content(HTML('<p>'+escape(audit['bootstrap_status'])+'</p>'))
        panel=plots.interactive_panel(draw,{**selectors,**category_selectors})
        def preset(enabled):
            for category in feature_links.CATEGORIES:category_selectors[f'show_{category}'].value=category in enabled
        buttons=[]
        for label,enabled in [('All categories',feature_links.CATEGORIES),('Hide exact requests',feature_links.CATEGORIES[1:]),('Only blue',('unmapped',))]:
            button=widgets.Button(description=label,layout=widgets.Layout(width='auto'))
            button.on_click(lambda _,enabled=enabled:preset(enabled));buttons.append(button)
        def bootstrap():
            current=values(selectors)
            if not self.dataset['with_kfa']:raise ValueError('Enable full KFA and reload first.')
            self._kfa_comparison(current,repetitions=self.bootstrap_repetitions)
            panel.redraw()
        action=plots.action_panel('Calculate KFA bootstrap intervals',bootstrap)
        self._remember('kfa',selectors,panel);self.panels['kfa_bootstrap']=action
        self.selectors['kfa_categories']=category_selectors
        self.panels['kfa_presets']=widgets.HBox(buttons)
        return widgets.VBox([self.panels['kfa_presets'],panel,action])

    def correlation_view(self):
        base=plots.controls(self.records,default_features=1)
        predictors=[(plots.FACTOR_LABELS[k],k) for k in ('lemma_count','feature_count')]+[(f'Request {name}','requested:'+key) for key,name in summaries.CONTROL_FEATURES.items()]
        selectors={'generation':base.pop('generation'),'predictor':dropdown(predictors,'Predictor',width='370px'),**base,
                   'feature':dropdown([(plots.FEATURE_LABELS.get(f,f),f) for f in self.features],'Outcome',width='370px')}
        def update(_=None):
            predictor=selectors['predictor'].value
            feature_counts=sorted({r['feature_count'] for r in self.records})
            allowed=[f for f in feature_counts if f in (1,3)] if predictor.startswith('requested:') else feature_counts
            current=selectors['feature_count'].value
            if allowed:
                selectors['feature_count'].options=[(plots.level(f),f) for f in allowed]
                selectors['feature_count'].value=current if current in allowed else allowed[0]
            for key in data.FACTORS:
                selectors[key].disabled=key==predictor
                selectors[key].description=('Vary all: ' if key==predictor else 'Hold: ')+plots.FACTOR_LABELS[key]
                selectors[key].layout.width='340px'
        selectors['predictor'].observe(update,names='value');update()
        status=widgets.HTML()
        def family_key(current):return (current['generation'],'inclusion' if current['predictor'].startswith('requested:') else 'counts')
        def draw(generation,predictor,feature,lemma_count,feature_count,target_sentences):
            current=locals();fixed={k:current[k] for k in correlations.fixed_factors(predictor)}
            family=self.correlation_cache.get(family_key(current),[])
            test=next((r for r in family if r['predictor']==predictor and r['feature']==feature and all(r[k]==v for k,v in fixed.items())),None)
            interval=None
            if test is not None and test['status']=='ok':
                ikey=(generation,predictor,feature,tuple(fixed.items()))
                if ikey not in self.interval_cache:
                    valid,_=correlations.observations(self.records,feature,predictor,fixed,generation)
                    self.interval_cache[ikey]=correlations.correlation_interval([x for r,x,y in valid],[y for r,x,y in valid],
                        [summaries.prompt_id(r) for r,x,y in valid],repetitions=self.bootstrap_repetitions,seed=self.seed)
                interval=self.interval_cache[ikey]
            plots.show_figure(plots.correlation_plot(self.records,feature=feature,predictor=predictor,fixed=fixed,generation=generation,test=test,interval=interval))
            if test is not None:
                plots.details_table([test],label='Test, FDR and resampling details',columns=['spearman_rho','n','missing','p_value',
                    'p_adjusted_BH','p_adjusted_BY','family_tests','permutations','scheme','prompt_clusters','singleton_clusters','status'])
        panel=plots.interactive_panel(draw,selectors)
        def calculate():
            current=values(selectors);key=family_key(current)
            predictors=tuple('requested:'+f for f in summaries.CONTROL_FEATURES) if key[1]=='inclusion' else ('lemma_count','feature_count')
            rows=[r for r in self.records if r['generation']==current['generation']]
            self.correlation_cache[key]=correlations.correlation_family(rows,self.features,predictors=predictors,
                repetitions=self.permutations,seed=self.seed,progress=lambda message:setattr(status,'value',escape(message)))
            panel.redraw()
            m=sum(r['p_value'] is not None for r in self.correlation_cache[key])
            plots.show_content(HTML(f'<p>Adjusted across {m} estimable tests: all configured outcomes, all relevant conditional settings, and '+
                                   ('both count predictors.' if key[1]=='counts' else 'all five requested-feature indicators.')+'</p>'))
        action=plots.action_panel('Run correlation test family',calculate)
        self._remember('correlation',selectors,panel);self.panels['correlation_tests']=action
        return widgets.VBox([panel,status,action])

    @staticmethod
    def _model_status(result):
        plots.cards([('Model',result['method']),('Status',result['status']),('Valid texts',result['n'])])
        if result['status']!='ok':plots.show_content(HTML('<p>'+escape(result['reason'])+'</p>'))
        else:
            details={k:result[k] for k in ('prompt_clusters','random_intercept_sd','variance_boundary','dispersion_alpha','dispersion_boundary') if k in result}
            plots.dataframe([details])

    def coverage_details(self):
        plots.dataframe(self.coverage)
        plots.dataframe(self.dataset['issues'])
        plots.dataframe(self.summaries[0],['experiment','lemma_count','feature_count','target_sentences','family','planned','n','unknown','passed','success_pct','low','high','confirmed_pct_of_planned'])
        profiles=[{'variant':key,**(value.get('execution') or {}),'packages':value.get('packages'),
                   'model_revision':(value.get('resources') or {}).get('model_revision')}
                  for key,value in self.dataset['parser_profiles'].items()]
        plots.details_table(profiles,label='Parser versions and execution settings')

    def audit_view(self):
        selectors=plots.controls(self.records)
        def draw(**current):
            rows=[r for r in self.records if all(r[k]==v for k,v in current.items())]
            for label,result in [('Individual requested checks',data.constraint_summary(rows)),('Failure combinations',data.failure_patterns(rows)),
                                 ('Requested morphosyntactic combinations',data.feature_combinations(rows))]:
                plots.show_content(HTML('<h4>'+escape(label)+'</h4>'));plots.dataframe(result)
        return plots.interactive_panel(draw,selectors)

    def statistics_view(self):
        selectors=plots.relationship_controls(self.records)
        selectors['metric']=dropdown([(v,k) for k,v in plots.METRIC_LABELS.items()],'Measure',width='450px')
        def draw(generation,varying,metric,**controls):
            fixed={k:v for k,v in controls.items() if k!=varying}
            rows=[r for r in data.population(self.records) if r['generation']==generation and all(r[k]==v for k,v in fixed.items())]
            plots.show_figure(plots.relationship_plot(rows,generation=generation,metric=metric,varying=varying,fixed=fixed))
            plots.details_table(data.describe(rows,[metric]),label='Means, medians and variation',
                columns=[*data.FACTORS,'n','missing','mean','median','std','min','max'])
        return plots.interactive_panel(draw,selectors)

    def text_view(self):
        selector=widgets.Text(description='Full request ID',placeholder='Empty: first strict failure',
                              continuous_update=False,layout=widgets.Layout(width='650px'))
        def draw(request_id):
            row=next((r for r in self.records if r['request_id']==request_id),None) if request_id else next(
                (r for r in self.records if not r['strict_pass']),self.records[0])
            if row is None:plots.show_content(HTML('<p>Request not found in the selected data.</p>'));return
            plots.dataframe([{k:row.get(k) for k in ('request_id','text_id','source_generation','setting','strict_pass','relaxed_pass','error')}])
            plots.details_table(row['checks'],label='Frozen strict check results')
            index=json.loads((Path(row['source_path']).parent.parent/'constraints.json').read_text(encoding='utf-8'))
            source=next(item for item in index['texts'] if item['text_id']==row['text_id'])
            plots.show_content(HTML('<pre style="white-space:pre-wrap">'+escape(source['text'])+'</pre>'))
        return plots.interactive_panel(draw,{'request_id':selector})

    def kfa_details_view(self):
        selectors=plots.controls(self.records,default_features=1)
        def draw(**current):
            if not self.dataset['with_kfa']:plots.show_content(HTML('<p>Full KFA is disabled.</p>'));return
            effects,audit=self._kfa_comparison(current)
            plots.dataframe([audit]);plots.dataframe(effects)
            plots.details_table(feature_links.link_details(effects),label='Complete feature-link mapping audit')
        return plots.interactive_panel(draw,selectors)


def load_dataset(root, *, status=None, **kwargs):
    """Progress is widget state, not thousands of persistent notebook outputs."""
    def progress(message):
        if status is not None:status.value='<p>'+escape(message)+'</p>'
    dataset=data.load_evaluations(root,progress=progress,**kwargs)
    if status is not None:
        status.value=f"<p>Loaded {len(dataset['records']):,} texts in {len(dataset['coverage'])} settings; {len(dataset['issues'])} analysis issues retained.</p>"
    return dataset
