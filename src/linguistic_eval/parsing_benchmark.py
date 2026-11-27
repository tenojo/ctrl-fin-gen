"""Read-only parsing benchmark on the same selected logical-generation texts."""

from time import monotonic

from ._files import digest
from .generation_sets import logical_generations
from .parsing_batches import parse_batch


def benchmark_parsing(input_folder, *, parser, batch_sizes=(1, 4, 8), limit=32, progress=None):
    if type(limit) is not int or limit < 1 or not batch_sizes or any(type(size) is not int or size < 1 for size in batch_sizes):
        raise ValueError('Benchmark limits and batch sizes must be positive integers.')
    _, runs = logical_generations(input_folder)
    entries = [entry for run in runs for entry in run['selected']][:limit]
    if not entries:
        raise ValueError('No completed texts to benchmark.')
    workers = getattr(parser, 'workers', 1)
    workers = workers if type(workers) is int and workers > 0 else 1
    started = monotonic()
    parser.start()
    startup = monotonic() - started
    measurements, baseline = [], None
    texts = [entry['result']['text'] for entry in entries]
    for size in dict.fromkeys(batch_sizes):
        window = size * workers
        if progress:
            progress(f'Benchmark: batch size={size}, workers={workers}; warming up then timing {len(texts)} texts')
        parse_batch(parser, texts[:window])
        hashes, errors, fallbacks = [], [], 0
        started = monotonic()
        for offset in range(0, len(texts), window):
            outcomes, details = parse_batch(parser, texts[offset:offset + window])
            fallbacks += int(bool(details.get('fallback')))
            for i, outcome in enumerate(outcomes, offset):
                try:
                    if 'error' in outcome:
                        raise ValueError(outcome['error'])
                    parsed = outcome['result']
                    if parsed.get('text', texts[i]) != texts[i]:
                        raise ValueError('Parser returned a different input text.')
                    conllu = parsed['conllu']
                    if not isinstance(conllu, str) or not conllu.strip():
                        raise ValueError('Parser returned no CoNLL-U.')
                    hashes.append(digest(conllu))
                except (ValueError, KeyError, TypeError) as error:
                    hashes.append(None)
                    errors.append({'text_id': entries[i]['text_id'], 'error': str(error)})
        elapsed = monotonic() - started
        if baseline is None:
            baseline = hashes
        comparable = [i for i, (old, new) in enumerate(zip(baseline, hashes)) if old and new]
        differences = [entries[i]['text_id'] for i in comparable if baseline[i] != hashes[i]]
        row = {'batch_size': size, 'workers': workers, 'seconds': elapsed,
               'texts_per_second': len(texts) / elapsed if elapsed else None,
               'errors': errors, 'failed_inputs': len(errors), 'batch_fallbacks': fallbacks,
               'comparable_inputs': len(comparable), 'conllu_differences_vs_first_setting': differences,
               'all_outputs_identical_to_first_setting': len(comparable) == len(entries) and not differences}
        measurements.append(row)
        if progress:
            rate = f"{row['texts_per_second']:.2f}" if elapsed else 'unmeasurable'
            progress(f"Benchmark batch size={size}: {rate} texts/s; "
                     f"{len(errors)} errors; {fallbacks} fallbacks; {len(differences)} differing annotations")
    return {'startup_seconds': startup, 'sample_size': len(entries),
            'texts': [{'text_id': entry['text_id'], 'request_id': entry['request'].get('request_id'),
                       'attempt_id': entry['result']['attempt_id'],
                       'text_sha256': digest(entry['result']['text'])} for entry in entries],
            'parser': parser.metadata, 'measurements': measurements}
