"""Select saved generated texts by run, frozen requests and check outcomes."""

from collections import Counter
import json
from pathlib import Path

from ._files import digest, read_json, read_jsonl
from .feature_extractor import MEASUREMENTS_FILE, SavedMeasurements
from .generation_sets import (
    assemble_generation, default_evaluation_folder, frozen_constraints, generation_families, require_complete,
)
from .parser_checks import CHECKER_VERSION, check_input_fingerprint
from .saved_parses import SavedParses

CHECK_STATUSES = ('passed', 'failed', 'unavailable', 'not-checked')


def _dotted_value(value, path):
    for key in path.split('.'):
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isdecimal() and int(key) < len(value):
            value = value[int(key)]
        else:
            raise KeyError(path)
    return value


def _control_keys(group, name):
    return {name, f'{group}:{name}'}


def _requested_keys(constraints):
    keys = set()
    for group, targets in constraints.items():
        if group == 'length_constraints':
            names = (name for name, target in targets.items() if target is not None)
        else:
            names = (item if isinstance(item, str) else item['control'] for item in targets.get('items', []))
        for name in names:
            keys.update(_control_keys(group, name))
    return keys


def _rows_by_text(rows, path):
    try:
        indexed = {row['text_id']: row for row in rows}
    except (KeyError, TypeError) as error:
        raise ValueError(f'Every row needs a text ID in {path}.') from error
    if len(indexed) != len(rows):
        raise ValueError(f'Duplicate text IDs in {path}.')
    return indexed


class _SavedChecks:
    def __init__(self, folder):
        self.folder = folder
        self.entries, self.reports = {}, {}
        path = folder / 'constraint_satisfaction.jsonl'
        index = folder / 'constraints.json'
        if path.is_file() and index.is_file():
            self.reports = _rows_by_text(read_jsonl(path), path)
            self.entries = _rows_by_text(read_json(index)['texts'], index)
            self.parses = SavedParses(folder)
            self.measurements = SavedMeasurements(folder / MEASUREMENTS_FILE, legacy_folder=folder / 'feature_analysis')

    def outcome(self, selected):
        text_id = selected['text_id']
        report, entry = self.reports.get(text_id), self.entries.get(text_id)
        if report is None or entry is None:
            return 'not-checked', set()
        request, result, source = selected['request'], selected['result'], selected['source']
        try:
            constraints = frozen_constraints(request, source['manifest'])
            if (entry.get('text') != result.get('text') or entry.get('constraints') != constraints
                    or report.get('attempt_id') != result.get('attempt_id')
                    or report.get('request_id') != result.get('request_id', result.get('sample_id'))):
                return 'not-checked', set()
            fingerprint = self._fingerprint(report, entry)
        except (KeyError, OSError, ValueError):
            return 'not-checked', set()
        if not fingerprint or report.get('input_sha256') != fingerprint:
            return 'not-checked', set()
        if report.get('error'):
            return 'unavailable', set()
        if report.get('success') == 1:
            return 'passed', set()
        failures = set()
        for reason in report.get('failure_reasons', []):
            # Saved reports omit the status for ordinary measured failures.
            status = reason.get('status', 'unavailable' if reason.get('reason') else 'failed')
            if status == 'failed':
                failures.update(_control_keys(reason.get('group'), reason['feature']))
        return ('failed' if failures else 'unavailable'), failures

    def _fingerprint(self, report, entry):
        text_id = entry['text_id']
        saved = self.parses.read(text_id, normalize_conllu_newlines=True)
        if report.get('checker_version') == CHECKER_VERSION:
            measurement = self.measurements.rows.get(text_id)
            if measurement is None and not report.get('error'):
                measurement = self.measurements.reusable(text_id, saved.conllu_sha256)
            return check_input_fingerprint(entry, saved, measurement, report.get('error'))
        if report.get('checker_version') == '2':
            feature_path = self.folder / 'feature_analysis' / (text_id + '.json')
            feature_text = feature_path.read_text(encoding='utf-8') if feature_path.is_file() else ''
            return digest('2' + json.dumps(entry, sort_keys=True) + feature_text + saved.metadata_text + saved.conllu_sha256)
        return None


def select_generated_cohort(input_folder, *, parse_root=None, where=None, run_names=(), requested_controls=(),
                            check_status=None, failed_controls=(), allow_incomplete=False, summarize_checks=False):
    """Return selected originals/retries by logical run, and counts before and after outcome filtering."""
    where = where or {}
    wanted_runs = set(run_names)
    requested = set(requested_controls)
    failed = set(failed_controls)
    if check_status is not None and check_status not in CHECK_STATUSES:
        raise ValueError(f'Unknown check status: {check_status}')
    if failed and check_status not in (None, 'failed'):
        raise ValueError('A failed control requires the failed check status.')
    if failed:
        check_status = 'failed'
    inspect_checks = summarize_checks or check_status is not None
    experiment, families = generation_families(input_folder)
    unknown = wanted_runs - {generation.name for generation, _ in families}
    if unknown:
        raise ValueError(f'Unknown logical run in the input: {", ".join(sorted(unknown))}')
    parse_root = Path(parse_root).resolve() if parse_root else None
    selections, by_run, roots = [], {}, set()
    outcomes = Counter(dict.fromkeys(CHECK_STATUSES, 0))
    skipped, duplicates, completed, candidates, selected = 0, 0, 0, 0, 0
    for generation, members in families:
        if wanted_runs and generation.name not in wanted_runs:
            continue
        run = assemble_generation(generation, members, allow_incomplete=True)
        skipped += run['index']['skipped_noncompleted']
        duplicates += run['index']['duplicate_completed_results']
        completed += len(run['selected'])
        folder = parse_root / generation.name if parse_root else default_evaluation_folder(generation)
        matching = []
        for entry in run['selected']:
            request, result, source = entry['request'], entry['result'], entry['source']
            conditions = request.get('conditions', run['manifest'].get('condition', {}))
            settings = request.get('settings', run['manifest'].get('settings', {}))
            execution = source['manifest'].get('settings', {})
            context = {'conditions': conditions, 'settings': settings, 'request': request,
                       'result': result, 'execution_settings': execution}
            try:
                if any(_dotted_value(context, key) != expected for key, expected in where.items()):
                    continue
            except KeyError:
                continue
            if requested and not requested <= _requested_keys(frozen_constraints(request, source['manifest'])):
                continue
            matching.append((entry, conditions, settings, execution))
        counts = {'completed': len(run['selected']), 'candidates': len(matching), 'selected': 0}
        by_run[generation.name] = counts
        candidates += len(matching)
        if not matching:
            continue
        require_complete(run['index'], allow_incomplete=allow_incomplete)
        if inspect_checks:
            checks = _SavedChecks(folder)
            included = []
            for row in matching:
                status, failures = checks.outcome(row[0])
                outcomes[status] += 1
                if (check_status is None or check_status == status) and failed <= failures:
                    included.append(row)
            matching = included
        if matching:
            counts['selected'] = len(matching)
            selected += len(matching)
            roots.add(str(folder.parent))
            selections.append((run, folder, matching))
    summary = {'experiment': experiment.name, 'where': where, 'skipped_noncompleted': skipped,
               'excluded_duplicate_completed': duplicates, 'selection_policy': 'first_completed_per_request',
               'filtered_completed': completed - selected, 'candidate_completed': candidates,
               'selected_completed': selected, 'by_run': by_run}
    if wanted_runs:
        summary['runs'] = sorted(wanted_runs)
    if requested:
        summary['requested_controls'] = sorted(requested)
    if check_status is not None:
        summary['check_status'] = check_status
    if failed:
        summary['failed_controls'] = sorted(failed)
    if inspect_checks:
        summary['check_outcomes'] = dict(outcomes)
    summary.update({'parse_root': next(iter(roots))} if len(roots) == 1 else {'parse_roots': sorted(roots)})
    return selections, summary
