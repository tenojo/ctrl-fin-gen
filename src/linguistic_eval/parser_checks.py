"""Pure category comparisons, plus writing one short report per saved text."""

import json
from pathlib import Path
import re

from ._files import digest, read_json, read_jsonl, write_jsonl
from .feature_extractor import EXTRACTOR_VERSION, MEASUREMENTS_FILE, SavedMeasurements, measure_conllu
from .parser_process import PARSING_VERSION
from .generation_sets import evaluation_folders, require_complete, validate_evaluation
from .saved_parses import SavedParses

UPOS = set('ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X'.split())
CHECKER_VERSION = '3'


def _compare(group, feature, target, realized, reason=None):
    status = 'unavailable' if reason else 'failed'
    if not reason:
        if not isinstance(target, dict) or not set(target) <= {'min', 'max'}:
            status, reason = 'unsupported', 'Unsupported target.'
        else:
            low, high = target.get('min'), target.get('max')
            if realized is None:
                status, reason = 'unavailable', 'No measurement is available.'
            elif ((low is None or realized >= low) and (high is None or realized <= high)):
                status = 'passed'
    return {'group': group, 'feature': feature, 'target': target,
            'realized_value': realized, 'status': status, 'reason': reason}


def check_vocabulary(features, constraints):
    group = 'vocabulary_constraints'
    counts = features.get(group, {}) if features else {}
    reason = 'Lemma annotations are unavailable.' if not features or features.get('missing_annotations', {}).get(group) else None
    if features and features.get('unreliable_annotations', {}).get(group):
        reason = 'Whitespace-spanning word tokens require re-parsing before lemma checks.'
    target = {'min': constraints.get('min_occurrences_per_item', 1), 'max': None}
    return [_compare(group, lemma, target, counts.get(lemma.replace('#', ''), 0) if not reason else None, reason)
            for lemma in constraints.get('items', [])]


def check_length(features, constraints):
    group, results = 'length_constraints', []
    for feature, target in constraints.items():
        if target is None:
            continue
        reason = 'Length measurements are unavailable.' if not features else None
        if (features and feature != 'number_of_sentences'
                and features.get('missing_annotations', {}).get('part_of_speech_constraints')):
            reason = 'Missing POS annotations prevent word counting.'
        realized = features.get(group, {}).get(feature) if features and not reason else None
        bounds = {'min': None, 'max': target} if feature == 'max_word_length' else target
        result = _compare(group, feature, bounds, realized, reason)
        if feature == 'max_word_length' and result['status'] == 'failed':
            result['words'] = [{'word': word, 'characters': length}
                               for word, length in features.get('word_lengths', {}).items() if length > target]
        if feature not in ('number_of_words', 'number_of_sentences', 'max_word_length'):
            result.update(status='unsupported', reason='Unsupported length feature.')
        results.append(result)
    return results


def _check_tags(features, constraints, group):
    results = []
    for item in constraints.get('items', []):
        item = {'control': item} if isinstance(item, str) else item
        feature = item['control']
        target = item.get('occurrences', item.get('proportion', item.get('target', {'min': 1, 'max': None})))
        supported = (
            (group == 'linguistic_constraints' and '=' in feature)
            or (group == 'syntax_tree_constraints' and re.fullmatch('[a-z]+(?::[a-z]+)?', feature))
            or (group == 'part_of_speech_constraints' and
                feature in UPOS | {'NOUN_headed_phrase', 'VERB_headed_phrase', 'ADJ_headed_phrase'})
        )
        reason = 'Annotations are unavailable.' if not features or features.get('missing_annotations', {}).get(group) else None
        if features and features.get('unreliable_annotations', {}).get(group):
            reason = 'Whitespace-spanning word tokens require re-parsing before linguistic checks.'
        realized = features.get(group, {}).get(feature, 0) if features and not reason else None
        if 'proportion' in item and not reason:
            denominator = features['token_count']
            if not denominator:
                reason, realized = 'Proportion denominator is zero.', None
            else:
                realized /= denominator
        result = _compare(group, feature, target, realized, reason)
        if not supported:
            result.update(status='unsupported', realized_value=None,
                          reason='This feature is not implemented in the first evaluator version.')
        results.append(result)
    return results


def check_linguistic(features, constraints):
    return _check_tags(features, constraints, 'linguistic_constraints')


def check_syntax(features, constraints):
    return _check_tags(features, constraints, 'syntax_tree_constraints')


def check_pos(features, constraints):
    return _check_tags(features, constraints, 'part_of_speech_constraints')


def check_constraints(features, conditions):
    """Return individual checks; conditions may be a full request or its constraints."""
    groups = conditions.get('constraints', conditions)
    checkers = {'vocabulary_constraints': check_vocabulary, 'length_constraints': check_length,
                'linguistic_constraints': check_linguistic, 'syntax_tree_constraints': check_syntax,
                'part_of_speech_constraints': check_pos}
    checks = []
    for group, targets in groups.items():
        if group in checkers:
            checks.extend(checkers[group](features, targets))
        else:
            for item in targets.get('items', []):
                feature = item if isinstance(item, str) else item['control']
                result = _compare(group, feature, item, None)
                result.update(status='unsupported', reason='Unsupported constraint group.')
                checks.append(result)
    return checks


def satisfaction_report(checks):
    failed = [c for c in checks if c['status'] != 'passed']
    failed_groups = list(dict.fromkeys(c['group'] for c in failed))
    return {
        'success': int(not failed),
        'satisfied_groups': list(dict.fromkeys(c['group'] for c in checks if c['group'] not in failed_groups)),
        'satisfied_features': list(dict.fromkeys(c['feature'] for c in checks if c['status'] == 'passed')),
        'failed_groups': failed_groups,
        'failed_features': list(dict.fromkeys(c['feature'] for c in failed)),
        'failure_reasons': [
            {key: value for key, value in c.items() if key in ('feature', 'group', 'target', 'realized_value', 'words')}
            | ({'reason': c['reason'], 'status': c['status']} if c['reason'] else {}) for c in failed
        ],
    }


def check_input_fingerprint(entry, saved_parse, measurement, error):
    return digest(json.dumps([CHECKER_VERSION, PARSING_VERSION, EXTRACTOR_VERSION, entry,
                              saved_parse.metadata_text, saved_parse.conllu_sha256, measurement, error], sort_keys=True))


def check_folder(input_folder, *, constraints_path=None, features_folder=None, output_file=None, only_new=False,
                 allow_incomplete=False):
    """Check a logical generation or experiment; incomplete sets require an opt-in."""
    folder = Path(input_folder).resolve()
    if (folder / 'constraints.json').is_file() and constraints_path is None:
        canonical = evaluation_folders(folder)
        if canonical != [folder]:
            return check_folder(canonical[0], features_folder=features_folder, output_file=output_file,
                                only_new=only_new, allow_incomplete=allow_incomplete)
    if not (folder / 'constraints.json').exists() and constraints_path is None:
        generations = evaluation_folders(folder)
        if not generations:
            raise ValueError(f'No generation evaluations in {folder}. Run parse first.')
        if features_folder is not None or output_file is not None:
            raise ValueError('Feature/output overrides require one generation evaluation folder.')
        for generation in generations:
            require_complete(read_json(generation / 'constraints.json'), allow_incomplete=allow_incomplete)
        results = [check_folder(generation, only_new=only_new, allow_incomplete=allow_incomplete)
                   for generation in generations]
        return {'output_folder': str(folder), 'generations': results,
                **{key: sum(item[key] for item in results)
                   for key in ('checked', 'reused', 'successes', 'errors', 'measured', 'measurements_reused')}}
    constraints_path = Path(constraints_path) if constraints_path else folder / 'constraints.json'
    save_measurements = output_file is None
    output_file = Path(output_file) if output_file else folder / 'constraint_satisfaction.jsonl'
    measurements_path = folder / MEASUREMENTS_FILE
    if output_file.resolve() == measurements_path.resolve():
        raise ValueError('Choose a report output separate from the measurements table.')
    index = read_json(constraints_path)
    validate_evaluation(index, allow_incomplete=allow_incomplete)
    entries = index['texts']
    previous = {r['text_id']: r for r in read_jsonl(output_file)} if only_new and output_file.exists() else {}
    parses = SavedParses(folder)
    cache = SavedMeasurements(measurements_path, legacy_folder=folder / 'feature_analysis')
    supplied = None
    if features_folder is not None:
        source = Path(features_folder)
        supplied = (SavedMeasurements(source / MEASUREMENTS_FILE, legacy_folder=source) if source.is_dir()
                    else SavedMeasurements(source))
    measurements = []
    measured, measurements_reused = 0, 0
    reports, checked, reused = [], 0, 0
    for entry in entries:
        text_id = entry['text_id']
        saved_parse = parses.read(text_id, normalize_conllu_newlines=True)
        conllu_hash = saved_parse.conllu_sha256
        measurement, features, error = None, None, None
        try:
            parsed = saved_parse.validated_metadata(entry['text'], parsing_version=PARSING_VERSION)
            if parsed['text_sha256'] != entry['text_sha256']:
                raise ValueError('Parsed text has changed; rerun parse.')
            if supplied is not None:
                measurement = supplied.reusable(text_id, conllu_hash)
            measurement = measurement or cache.reusable(text_id, conllu_hash)
            if measurement is None:
                measurement = measure_conllu(text_id, saved_parse.conllu_text, conllu_hash)
                measured += int(measurement['status'] == 'extracted')
            else:
                measurements_reused += 1
            measurements.append(measurement)
            if measurement['status'] == 'extracted':
                features = measurement['features']
            else:
                error = measurement['error']
        except (ValueError, KeyError) as exception:
            error = str(exception)
        fingerprint = check_input_fingerprint(entry, saved_parse, measurement, error)
        if only_new and previous.get(text_id, {}).get('input_sha256') == fingerprint:
            reports.append(previous[text_id])
            reused += 1
            continue
        report = {key: entry.get(key) for key in
                  ('text_id', 'request_id', 'attempt_id', 'configuration_id', 'repetition_index',
                   'source_generation', 'source_folder', 'submission_id')}
        report.update(satisfaction_report(check_constraints(features, entry['constraints'])))
        if error:
            report.update(success=0, error=error)
            if not report['failure_reasons']:
                report['failure_reasons'].append({'feature': 'analysis', 'target': 'available',
                                                  'realized_value': None, 'reason': error})
        report['input_sha256'] = fingerprint
        report['checker_version'] = CHECKER_VERSION
        reports.append(report)
        checked += 1
    if save_measurements:
        write_jsonl(measurements_path, measurements)
    write_jsonl(output_file, reports)
    return {'output_file': str(output_file), 'checked': checked, 'reused': reused,
            'successes': sum(r['success'] for r in reports), 'errors': sum('error' in r for r in reports),
            'measured': measured, 'measurements_reused': measurements_reused}
