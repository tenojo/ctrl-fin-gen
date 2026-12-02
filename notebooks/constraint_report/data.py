"""Read-only, per-text constraint and linguistic summaries for notebooks.

No generation, inference, downloads, caches, or report files are written here.
The existing deterministic checker defines compliance; only sentence bounds
change in the relaxed view. Percentages explicitly identify their denominators.
"""

from collections import Counter, defaultdict
import json
from math import sqrt
from pathlib import Path
import statistics as stats

from linguistic_eval._files import digest, read_json
from linguistic_eval.feature_extractor import MEASUREMENTS_FILE, SavedMeasurements, extract_features
from linguistic_eval.parser_checks import check_constraints
from linguistic_eval.parser_process import PARSING_VERSION
from linguistic_eval.saved_parses import SavedParses
from linguistic_eval.kfa_support.features import mattr
from linguistic_eval.kfa_support.inventory import feature_catalog

FACTORS = ('lemma_count', 'feature_count', 'target_sentences')
METRICS = ('words', 'sentences', 'characters', 'characters_no_whitespace',
           'words_per_sentence', 'mean_word_characters', 'sentence_deviation')
BASIC_FEATURES = ('NOUN', 'VERB', 'ADJ', 'PRON', 'SCONJ', 'PronType=Rel',
                  'PartForm=Pres', 'Case=Ine', 'nsubj', 'acl:relcl', 'ccomp', 'advcl', 'MATTR', 'MLS')


def _controls(constraints):
    lemmas = constraints.get('vocabulary_constraints', {}).get('items', [])
    controls = [(group, item if isinstance(item, str) else item['control'])
                for group, value in constraints.items()
                if group not in ('vocabulary_constraints', 'length_constraints')
                for item in value.get('items', [])]
    bounds = constraints.get('length_constraints', {}).get('number_of_sentences') or {}
    low, high = bounds.get('min'), bounds.get('max')
    # Comparisons across requested length need an exact, frozen sentence target.
    if low is None or low != high:
        raise ValueError('This notebook requires an exact requested sentence count for each setting.')
    return len(lemmas), len(controls), low, tuple(f'{g}:{c}' for g, c in sorted(controls))


def _linguistic_values(conllu, features):
    n = features['token_count']
    values = {}
    for group in ('part_of_speech_constraints', 'linguistic_constraints', 'syntax_tree_constraints'):
        values.update({key: value / n for key, value in features[group].items()})
    categories = {'part_of_speech_constraints': ('NOUN','VERB','ADJ','PRON','SCONJ'),
                  'linguistic_constraints': ('PronType=Rel','PartForm=Pres','Case=Ine'),
                  'syntax_tree_constraints': ('nsubj','acl:relcl','ccomp','advcl')}
    for group,names in categories.items():
        if features['missing_annotations'].get(group) or features['unreliable_annotations'].get(group):
            values.update(dict.fromkeys(names))
    forms, words = [], []
    for line in conllu.splitlines():
        if not line or line.startswith('#'):
            continue
        row = line.split('\t')
        if row[0].isdecimal() and row[3] not in ('PUNCT', 'SYM'):
            forms.append(row[1].lower())  # KFA FORM-based MATTR definition.
            words.extend(row[1].split())
    values = {key: values.get(key, 0.0) for key in BASIC_FEATURES if key not in ('MATTR', 'MLS')}
    values['MATTR'] = mattr(forms)
    values['MLS'] = n / features['length_constraints']['number_of_sentences']
    return values, sum(map(len, words)) / len(words) if words else None


def load_evaluations(root, *, experiment_prefix='pilot_actual', generation='luna_batch_v1',
                     experiments=None, with_kfa=False, project_root=None, progress=None):
    """Load indexed logical generations; reject duplicate settings and stale parses.

    Stale/missing feature caches are recalculated in memory. Per-text parse errors
    remain rows in the dataset, so they cannot silently inflate satisfaction.
    Sampling joins use verified frozen constraints and full source/selection IDs.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'No evaluation folder: {root}')
    records, coverage, issues, signatures = [], [], [], set()
    parser_profiles = {}
    paths = [root / 'constraints.json'] if (root / 'constraints.json').is_file() else sorted(root.rglob('constraints.json'))
    for path in paths:
        index = read_json(path)
        experiment = index.get('experiment', path.parent.parent.name)
        run = index.get('generation', path.parent.name)
        if not experiment.startswith(experiment_prefix) or generation is not None and run != generation:
            continue
        if experiments is not None and experiment not in experiments:
            continue
        if not index.get('logical_generation'):
            raise ValueError(f'Consolidate original/retry parses first: {path}')
        entries = index['texts']
        if index.get('expected_requests', len(entries)) < len(entries):
            raise ValueError(f'More selected texts than planned requests: {path}')
        if len({entry['text_id'] for entry in entries}) != len(entries) or len({entry['request_id'] for entry in entries}) != len(entries):
            raise ValueError(f'Duplicate selected texts or requests: {path}')
        settings = {_controls(entry['constraints'])[:3] for entry in entries}
        if len(settings) != 1:
            raise ValueError(f'Expected one nonempty constraint setting per index: {path}')
        lemma_count, feature_count, target = settings.pop()
        signature = (run, lemma_count, feature_count, target)
        if signature in signatures:
            raise ValueError(f'Multiple evaluations for the same setting {signature}; select one evaluation root/run.')
        signatures.add(signature)
        setting = f'{experiment}/{run}'
        lookup = {entry['request_id']: entry for entry in entries}
        pairs = {}
        if project_root is not None:
            requests = Path(project_root) / 'experiments' / experiment / 'requests.jsonl'
            plan_path = requests.with_name('request_plan.json')
            verified_plan = (requests.is_file() and plan_path.is_file()
                             and read_json(plan_path).get('requests_sha256') == digest(requests.read_text(encoding='utf-8')))
            if verified_plan:
                with requests.open(encoding='utf-8') as stream:
                    for line in stream:
                        request = json.loads(line)
                        entry = lookup.get(request['request_id'])
                        sampling = request.get('metadata', {}).get('sampling', {})
                        if (entry and request.get('conditions', {}).get('constraints') == entry['constraints']
                                and sampling.get('lemma_sampling_id') and sampling.get('lemma_selection_id')
                                and (feature_count == 0 or sampling.get('feature_sampling_id') and sampling.get('feature_selection_id'))):
                            pairs[entry['request_id']] = tuple(sampling.get(key) for key in
                                ('lemma_sampling_id', 'lemma_selection_id', 'feature_sampling_id', 'feature_selection_id'))
        source_counts = Counter()
        parser_variants = Counter()
        parses = SavedParses(path.parent)
        measurements = SavedMeasurements(path.parent / MEASUREMENTS_FILE, legacy_folder=path.parent / 'feature_analysis')
        for entry in entries:
            text_id = entry['text_id']
            if len(text_id) != 24 or any(c not in '0123456789abcdef' for c in text_id):
                raise ValueError(f'Invalid text ID: {text_id}')
            record = {key: entry.get(key) for key in ('text_id', 'request_id', 'attempt_id', 'source_generation')}
            record.update(setting=setting, experiment=experiment, generation=run, lemma_count=lemma_count,
                          feature_count=feature_count, target_sentences=target,
                          requested_features=_controls(entry['constraints'])[3],
                          requested_lemmas=tuple(entry['constraints'].get('vocabulary_constraints',{}).get('items',[])),
                          source_path=str(path.parent / 'conllus' / (text_id + '.conllu')),
                          pairing_key=pairs.get(entry['request_id']), parsed=False, measured=False,
                          analysis_ok=False, error=None, checks=check_constraints(None, entry['constraints']),
                          linguistic={}, kfa_error=None)
            text = entry['text']
            record.update(characters=len(text), characters_no_whitespace=sum(not c.isspace() for c in text))
            try:
                metadata = parses.metadata(text_id)
                if metadata.get('status') != 'parsed':
                    raise ValueError(metadata.get('error', 'Parser did not produce an analysis.'))
                conllu = Path(record['source_path']).read_text(encoding='utf-8')
                fingerprint = digest(conllu)
                if (metadata.get('parsing_version') != PARSING_VERSION or metadata.get('conllu_sha256') != fingerprint
                        or metadata.get('text_sha256') != digest(text) or entry['text_sha256'] != digest(text)):
                    raise ValueError('Stale or modified parse/source; rerun the parsing workflow explicitly.')
                record['parsed'] = True
                parser = metadata.get('parser', {})
                policy = {'execution': metadata.get('execution'), 'packages': parser.get('packages'),
                          'resources': parser.get('resources'), 'tokenization_policy': parser.get('tokenization_policy')}
                profile_id = digest(json.dumps(policy, sort_keys=True))[:12]
                parser_variants[profile_id] += 1
                parser_profiles[profile_id] = policy
                saved = measurements.reusable(text_id, fingerprint)
                if saved is not None:
                    features = saved['features']
                    source_counts['saved_features'] += 1
                else:
                    features = extract_features(conllu)
                    source_counts['features_computed_in_memory'] += 1
                lengths = features['length_constraints']
                record.update(measured=True, tokens=features['token_count'], words=lengths['number_of_words'], sentences=lengths['number_of_sentences'],
                              words_per_sentence=lengths['number_of_words']/lengths['number_of_sentences'],
                              sentence_deviation=lengths['number_of_sentences']-target)
                record['linguistic'], record['mean_word_characters'] = _linguistic_values(conllu, features)
                for group in ('part_of_speech_constraints', 'linguistic_constraints', 'syntax_tree_constraints'):
                    for feature in BASIC_FEATURES:
                        if feature not in ('MATTR', 'MLS'):
                            record['linguistic'].setdefault('count:'+feature, 0)
                            record['linguistic']['count:'+feature] += features[group].get(feature, 0)
                for feature in BASIC_FEATURES:
                    if record['linguistic'].get(feature) is None and feature not in ('MATTR','MLS'):
                        record['linguistic']['count:'+feature] = None
                record['checks'] = check_constraints(features, entry['constraints'])
                record['analysis_ok'] = all(check['status'] in ('passed', 'failed') for check in record['checks'])
                if not record['analysis_ok']:
                    reasons = {check.get('reason') or check['status'] for check in record['checks']
                               if check['status'] not in ('passed', 'failed')}
                    record['error'] = 'Unavailable requested checks: ' + '; '.join(sorted(reasons))
                if with_kfa:
                    from linguistic_eval.kfa_support.conllu import read_sentences
                    from linguistic_eval.kfa_support.features import extract_features as extract_kfa
                    try:
                        values, audit = extract_kfa(list(read_sentences(conllu)))
                        unavailable_basic = {key: None for key in BASIC_FEATURES
                                             if record['linguistic'].get(key) is None}
                        record['linguistic'].update(values)
                        # Full KFA must not turn an unavailable deterministic
                        # detector value into an observed zero/basic rate.
                        record['linguistic'].update(unavailable_basic)
                        record['kfa_missing'] = audit['missing_values']
                    except (ValueError, KeyError, TypeError) as error:
                        record['kfa_error'] = str(error)
            except (OSError, ValueError, KeyError, TypeError) as error:
                record['error'] = str(error)
            if record['error']:
                issues.append({'setting': setting, 'text_id': text_id, 'error': record['error']})
            records.append(record)
        selected = [row for row in records if row['setting'] == setting]
        coverage.append({'setting': setting, 'experiment': experiment, 'generation': run,
                         'lemma_count': lemma_count, 'feature_count': feature_count, 'target_sentences': target,
                         'planned': index.get('expected_requests', len(entries)), 'available': len(entries),
                         'missing_requests': index.get('expected_requests',len(entries))-len(entries),
                         'parsed': sum(row['parsed'] for row in selected),
                         'usable': sum(row['analysis_ok'] for row in selected),
                         'verified_sampling_metadata': len(pairs), 'complete': index.get('complete'),
                         'saved_features':source_counts['saved_features'],
                         'features_computed_in_memory':source_counts['features_computed_in_memory'],
                         'parser_variants': dict(parser_variants), **source_counts})
        if progress:
            progress(f'{experiment}: {len(entries)} texts; {sum(row["analysis_ok"] for row in selected)} usable')
    if not coverage:
        raise ValueError('No evaluations match the selected experiment group and generation.')
    return {'records': records, 'coverage': coverage, 'issues': issues,
            'feature_catalog': {row['name']: row for row in feature_catalog()},
            'parser_profiles': parser_profiles, 'with_kfa': with_kfa}


def tolerant_checks(checks, n=1):
    """Copy check results, relaxing only a measurable sentence-count check.

    The saved strict checks and their requested bounds remain unchanged. This
    same view is used for pass totals and failure breakdowns.
    """
    if type(n) is not int or n < 0:
        raise ValueError('Sentence tolerance must be a nonnegative integer.')
    result = []
    for check in checks:
        adjusted = dict(check)
        if (check['group'] == 'length_constraints' and check['feature'] == 'number_of_sentences'
                and check['status'] in ('passed', 'failed')):
            bounds, value = check['target'], check['realized_value']
            passed = (value is not None
                      and (bounds.get('min') is None or value >= max(1, bounds['min']-n))
                      and (bounds.get('max') is None or value <= bounds['max']+n))
            adjusted['status'] = 'passed' if passed else 'failed'
        result.append(adjusted)
    return result


def apply_tolerance(records, n=1):
    # Validate even when the selected cohort is empty.
    tolerant_checks([], n)
    result = []
    for row in records:
        checks = row['checks']
        strict = row['analysis_ok'] and all(c['status'] == 'passed' for c in checks)
        relaxed_checks = tolerant_checks(checks, n)
        failed = tuple(sorted({c['group'] + ':' + c['feature'] for c in checks if c['status'] != 'passed'}))
        result.append({**row, 'strict_pass': bool(strict),
                       'relaxed_pass': row['analysis_ok'] and all(c['status'] == 'passed' for c in relaxed_checks),
                       'failure_pattern': failed if row['analysis_ok'] else ('analysis_error',)})
    return result


def wilson(successes, total):
    if not total:
        return None, None
    z = 1.959963984540054
    p, denominator = successes/total, 1+z*z/total
    center = (p+z*z/(2*total))/denominator
    half = z*sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return 100*max(0, center-half), 100*min(1, center+half)


def constraint_summary(records):
    grouped = defaultdict(Counter)
    for row in records:
        for check in row['checks']:
            key = (row['setting'], check['group'], check['feature'])
            grouped[key]['requested'] += 1
            grouped[key][check['status']] += 1
    return [{'setting': key[0], 'group': key[1], 'constraint': key[2],
             **{state:counts[state] for state in ('requested','passed','failed','unavailable','unsupported')},
             'pass_pct': 100*counts['passed']/counts['requested']} for key, counts in sorted(grouped.items())]


def failure_patterns(records):
    counts = Counter((r['setting'], r['failure_pattern']) for r in records if not r['strict_pass'])
    return [{'setting': s, 'failures': ', '.join(p), 'texts': n} for (s, p), n in counts.most_common()]


def feature_combinations(records):
    counts=Counter((r['setting'],r['requested_features']) for r in records)
    return [{'setting':s,'requested_combination':', '.join(features) or 'absent','texts':n}
            for (s,features),n in sorted(counts.items())]


def population(records, name='all'):
    if name not in ('all', 'strict', 'relaxed'):
        raise ValueError('Population must be all, strict, or relaxed.')
    return [r for r in records if r['measured'] and (name == 'all' or r[name+'_pass'])]


def describe(records, metrics=METRICS, *, linguistic=False):
    groups = defaultdict(list)
    for row in records:
        groups[row['setting']].append(row)
    result = []
    for setting, rows in groups.items():
        for metric in metrics:
            values = [(r['linguistic'].get(metric) if linguistic else r.get(metric)) for r in rows]
            valid = sorted(v for v in values if v is not None)
            quartiles = stats.quantiles(valid, n=4, method='inclusive') if len(valid) > 1 else valid*3
            result.append({'setting': setting, **{k: rows[0][k] for k in FACTORS}, 'generation': rows[0]['generation'],
                           'metric': metric, 'n': len(valid), 'missing': len(values)-len(valid),
                           'mean': stats.mean(valid) if valid else None, 'median': stats.median(valid) if valid else None,
                           'std': stats.stdev(valid) if len(valid)>1 else None,
                           'q25': quartiles[0] if valid else None, 'q75': quartiles[2] if valid else None,
                           'min': valid[0] if valid else None, 'max': valid[-1] if valid else None})
    return result


def _ranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0]*len(values)
    start=0
    while start<len(values):
        end=start+1
        while end<len(values) and values[ordered[end]]==values[ordered[start]]:
            end+=1
        for i in ordered[start:end]:
            ranks[i]=(start+1+end)/2
        start=end
    return ranks


def spearman(x,y):
    if len(x)!=len(y):
        raise ValueError('Correlation inputs must have equal lengths.')
    if len(x)<2 or len(set(x))<2 or len(set(y))<2:
        return None
    a,b=_ranks(x),_ranks(y)
    ma,mb=stats.mean(a),stats.mean(b)
    numerator=sum((v-ma)*(w-mb) for v,w in zip(a,b))
    denominator=sqrt(sum((v-ma)**2 for v in a)*sum((w-mb)**2 for w in b))
    return max(-1.0,min(1.0,numerator/denominator))
