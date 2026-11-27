"""Compose completed sampling assignments into frozen, provider-neutral experiments.

Preparation and loading are local. Original sampling builds are never changed,
and saved experiments need neither those builds nor a provider client to load.
"""

from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path

from .models import SCHEMA_VERSION, ExperimentInputs, GenerationRequest
from .prepare import (load_experiment, prepare_experiment, system_template_path,
                      validate_realized)
from .prompts import build_prompt
from .sampling import sampling_report
from .storage import content_hash, read_json, write_json


PLAN_VERSION = 'experiment_plan.1'
FEATURE_CATEGORIES = ('linguistic_constraints', 'syntax_tree_constraints', 'part_of_speech_constraints')


def _records(path):
    """Frozen inputs must be complete JSONL, including their final record."""
    try:
        return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    except (ValueError, UnicodeError) as error:
        raise ValueError(f'Invalid frozen JSONL: {path}') from error


def load_completed_sampling(directory, kind):
    """Return accepted rows and provenance/coverage from an unlocked completed run."""
    directory = Path(directory).resolve()
    if (directory / '.lock').exists():
        raise ValueError(f'Sampling build is locked: {directory}')
    paths = {name: directory / name for name in ('manifest.json', 'selections.jsonl')}
    hashes = {name: content_hash(path) for name, path in paths.items()}
    report = sampling_report(directory)  # Validates manifest hash and every selection.
    manifest = read_json(paths['manifest.json'])
    rows = _records(paths['selections.jsonl'])
    if manifest['kind'] != kind:
        raise ValueError(f'Expected a {kind} sampling build: {directory}')
    if not report['complete'] or report['status'] not in {'completed', 'completed_with_deviations'}:
        raise ValueError(f'Sampling build is not complete: {directory}')
    if len(rows) != report['number_of_generations']:
        raise ValueError(f'Sampling assignment count differs from its plan: {directory}')
    if (directory / '.lock').exists() or any(content_hash(paths[name]) != digest for name, digest in hashes.items()):
        raise ValueError(f'Sampling build changed while being read: {directory}')
    return rows, {
        'directory': str(directory), 'sampling_id': manifest['sampling_id'],
        'kind': kind, 'method': manifest['method'],
        'manifest_sha256': hashes['manifest.json'], 'selections_sha256': hashes['selections.jsonl'],
        'item_count': manifest['plan']['number_of_features'], 'coverage': report,
    }


def _merge_common(original, overrides):
    result = deepcopy(original)
    for key, value in overrides.items():
        if key == 'constraints':
            for category, target in value.items():
                if category == 'length_constraints':
                    result.setdefault(key, {}).setdefault(category, {}).update(target)
                else:
                    result.setdefault(key, {})[category] = deepcopy(target)
        elif key == 'prompts':
            result.setdefault(key, {}).update(value)
        else:
            result[key] = deepcopy(value)
    return result


def prepare_sampled_experiment(root, name, template, values, copy_from, lemma_sampling, feature_sampling):
    """Validate all paired assignments and return common settings plus every request."""
    root = Path(root)
    values = deepcopy(values if values is not None else {})
    if not isinstance(values, dict) or not isinstance(values.get('constraints', {}), dict):
        raise ValueError('Condition values and constraints must be objects.')
    if not isinstance(values.get('metadata', {}), dict):
        raise ValueError('Experiment metadata must be an object.')
    owned = {'vocabulary_constraints', *FEATURE_CATEGORIES}
    if 'prompt' in values or owned & set(values.get('constraints', {})):
        raise ValueError('Sampled inputs own the lemmas, themes, and feature selections; remove conflicting condition/CLI values.')
    if 'sampling' in values.get('metadata', {}):
        raise ValueError('metadata.sampling is reserved for sampling provenance.')
    system = read_json(system_template_path(root, template))
    if copy_from:
        copied = load_experiment(root, copy_from)
        if copied.request_plan is not None:
            reference = copied.template['source_system_template']
            path = system_template_path(root, template)
            if (reference['id'], reference['version'], reference['sha256']) != (
                    system['template_id'], system['template_version'], content_hash(path)):
                raise ValueError('--copy-from must use the same system-template definition.')
            values = _merge_common(copied.selection, values)
            copy_from = None
    words, word_source = load_completed_sampling(root / lemma_sampling, 'lemmas')
    feature_rows, feature_source = (load_completed_sampling(root / feature_sampling, 'features')
                                   if feature_sampling is not None else (None, None))
    if feature_rows is not None and {r['selection_id'] for r in words} != {r['selection_id'] for r in feature_rows}:
        raise ValueError('Word and feature builds must contain matching assignment IDs and counts.')
    feature_by_id = {r['selection_id']: r for r in feature_rows or []}
    routing = {}
    for category in FEATURE_CATEGORIES:
        for code in system['categories'].get(category, {}).get('allowed_controls', []):
            if code in routing:
                raise ValueError(f'Ambiguous feature category for {code}.')
            routing[code] = category
    requests = []
    first = None
    for index, word in enumerate(words, 1):
        feature = feature_by_id.get(word['selection_id'])
        row_values = deepcopy(values)
        constraints = row_values.setdefault('constraints', {})
        constraints['vocabulary_constraints'] = {'selection': {'mode': 'inline', 'items': word['items']}}
        for category in FEATURE_CATEGORIES:
            if category in system['categories']:
                constraints[category] = {'selection': {'mode': 'inline', 'items': []}}
        for code in feature['items'] if feature is not None else []:
            if code not in routing:
                raise ValueError(f'Feature {code} is not exposed by the selected system template.')
            constraints[routing[code]]['selection']['items'].append(code)
        theme = word.get('theme', '')
        row_values['prompt'] = f'Tekstin teema tai tilanne: {theme}' if theme else ''
        sampling = {
            'assignment_index': index, 'lemma_selection_id': word['selection_id'],
            'feature_selection_id': feature['selection_id'] if feature else None,
            'lemma_sampling_id': word_source['sampling_id'],
            'feature_sampling_id': feature_source['sampling_id'] if feature_source else None,
            'lemma_count': len(word['items']), 'feature_count': len(feature['items']) if feature else 0,
        }
        row_values.setdefault('metadata', {})['sampling'] = sampling
        prepared = prepare_experiment(root, template, row_values, copy_from)
        if first is None:
            first = prepared
        conditions = deepcopy(prepared.template)
        conditions.pop('catalogues', None)
        conditions.pop('prompts', None)
        conditions['experiment'] = name
        requests.append(GenerationRequest(
            request_id=f'{name}_sample_{index:06d}', configuration_id=f'{name}_config_{index:06d}',
            repetition_index=1, conditions=conditions, metadata=deepcopy(prepared.template['metadata']),
            **build_prompt(prepared),
        ))
    common = deepcopy(first.template)
    common['prompt'] = {'per_request': True}
    common['metadata'].pop('sampling', None)
    common['selection_provenance'].pop('vocabulary_constraints', None)
    common['constraints']['vocabulary_constraints'] = {
        'per_request': True, 'item_count': word_source['item_count'],
        'min_occurrences_per_item': first.template['constraints']['vocabulary_constraints']['min_occurrences_per_item'],
    }
    if feature_source:
        for category in FEATURE_CATEGORIES:
            if category in common['constraints']:
                common['constraints'][category] = {'per_request': True}
    selection = deepcopy(first.selection)
    selection.pop('prompt', None)
    selection.get('metadata', {}).pop('sampling', None)
    for category in owned:
        selection['constraints'].pop(category, None)
    plan = {
        'schema_version': PLAN_VERSION, 'samples': len(requests), 'pairing': 'matching_selection_id',
        'sources': {'lemmas': word_source, 'features': feature_source},
        'lemma_count': word_source['item_count'], 'feature_count': feature_source['item_count'] if feature_source else 0,
    }
    common['request_plan'] = {'schema_version': PLAN_VERSION, 'samples': len(requests)}
    return ExperimentInputs(selection, common, first.controls, first.prompts, requests, plan)


def save_experiment_plan(directory, prepared):
    """Publish the complete request file before the template references its manifest."""
    directory = Path(directory)
    path = directory / 'requests.jsonl'
    temporary = directory / 'requests.jsonl.tmp'
    with temporary.open('x', encoding='utf-8') as stream:
        for request in prepared.requests:
            stream.write(json.dumps(asdict(request), ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    prepared.request_plan['requests_sha256'] = content_hash(path)
    write_json(directory / 'request_plan.json', prepared.request_plan)
    prepared.template['request_plan'].update(
        requests_file='requests.jsonl', manifest_file='request_plan.json',
        manifest_sha256=content_hash(directory / 'request_plan.json'),
    )


def load_experiment_plan(directory, prepared, system):
    """Verify the saved plan and every realized condition/prompt, without its sources."""
    directory = Path(directory)
    descriptor = prepared.template['request_plan']
    if (descriptor.get('schema_version') != PLAN_VERSION
            or descriptor.get('requests_file') != 'requests.jsonl'
            or descriptor.get('manifest_file') != 'request_plan.json'):
        raise ValueError('Unsupported experiment request-plan reference.')
    if content_hash(directory / 'request_plan.json') != descriptor['manifest_sha256']:
        raise ValueError('The experiment request-plan manifest has changed.')
    plan = read_json(directory / 'request_plan.json')
    if (plan.get('schema_version') != PLAN_VERSION or plan.get('samples') != descriptor['samples']
            or content_hash(directory / 'requests.jsonl') != plan['requests_sha256']):
        raise ValueError('The experiment request plan has changed.')
    rows = _records(directory / 'requests.jsonl')
    if (isinstance(plan['samples'], bool) or not isinstance(plan['samples'], int)
            or not rows or len(rows) != plan['samples'] or len({r['request_id'] for r in rows}) != len(rows)):
        raise ValueError('Experiment request-plan counts or IDs are invalid.')
    requests = []
    for index, row in enumerate(rows, 1):
        request = GenerationRequest(**row)
        if (request.schema_version != SCHEMA_VERSION or isinstance(request.repetition_index, bool)
                or request.repetition_index != 1):
            raise ValueError('Invalid experiment request version or repetition index.')
        conditions = request.conditions
        if conditions.get('source_system_template') != prepared.template['source_system_template']:
            raise ValueError('A request names a different source system template.')
        validate_realized(system, conditions, prepared.controls)
        for category, common in prepared.template['constraints'].items():
            if not common.get('per_request') and conditions['constraints'][category] != common:
                raise ValueError('Request constraints differ from the common experiment settings.')
        if (conditions['audience'] != prepared.template['audience']
                or conditions.get('word_length_unit') != prepared.template.get('word_length_unit')):
            raise ValueError('Request audience or word-length unit differs from the common experiment settings.')
        sampling = request.metadata.get('sampling', {})
        constraints = conditions['constraints']
        counts = (len(constraints['vocabulary_constraints']['items']),
                  sum(len(constraints.get(category, {}).get('items', [])) for category in FEATURE_CATEGORIES))
        expected_sampling = {
            'assignment_index': index, 'lemma_selection_id': f'selection_{index:06d}',
            'feature_selection_id': f'selection_{index:06d}' if plan['sources']['features'] else None,
            'lemma_sampling_id': plan['sources']['lemmas']['sampling_id'],
            'feature_sampling_id': plan['sources']['features']['sampling_id'] if plan['sources']['features'] else None,
            'lemma_count': plan['lemma_count'], 'feature_count': plan['feature_count'],
        }
        if counts != (plan['lemma_count'], plan['feature_count']) or sampling != expected_sampling:
            raise ValueError('Request assignment metadata or item counts differ from the experiment plan.')
        if conditions['metadata'] != request.metadata:
            raise ValueError('Request metadata differs from its realized conditions.')
        if {key: value for key, value in request.metadata.items() if key != 'sampling'} != prepared.template['metadata']:
            raise ValueError('Request metadata differs from the common experiment settings.')
        render_values = {**conditions, 'prompts': prepared.template['prompts']}
        rendered = build_prompt(ExperimentInputs({}, render_values, prepared.controls, prepared.prompts))
        if (request.system_prompt, request.user_prompt) != (rendered['system_prompt'], rendered['user_prompt']):
            raise ValueError('Saved request prompts do not match their realized conditions.')
        requests.append(request)
    return requests, plan


def preview_experiment(prepared):
    """Summarize all validated assignments, showing only three example prompts."""
    return {
        'template': prepared.template, 'request_count': len(prepared.requests),
        'pairing': prepared.request_plan['pairing'], 'sources': prepared.request_plan['sources'],
        'coverage_warnings': [name for name, source in prepared.request_plan['sources'].items()
                              if source and not source['coverage']['within_tolerance']],
        'examples': [asdict(request) for request in prepared.requests[:3]],
    }
