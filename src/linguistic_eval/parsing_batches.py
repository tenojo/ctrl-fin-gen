"""Ordered per-text outcomes for individual, batched, and parallel parsers."""


def parse_batch(parser, texts):
    """Use parse_many when available; isolate bad inputs and malformed batches."""
    if not isinstance(texts, list):
        raise ValueError('texts must be a list.')
    if not texts:
        return [], {}
    valid = [i for i, text in enumerate(texts) if isinstance(text, str) and text.strip()]
    outcomes = [{'error': 'Completed output has no text.'} for _ in texts]
    if not valid:
        return outcomes, {}
    inputs = [texts[i] for i in valid]
    info = {}
    selected = None
    batch = getattr(parser, 'parse_many', None)
    if len(inputs) > 1 and callable(batch):
        try:
            selected = batch(inputs)
            if (not isinstance(selected, list) or len(selected) != len(inputs)
                    or any(not isinstance(row, dict) or ('result' in row) == ('error' in row)
                           for row in selected)):
                raise ValueError('Malformed batch outcomes.')
            for text, row in zip(inputs, selected):
                if 'result' in row and (not isinstance(row['result'], dict)
                        or row['result'].get('text', text) != text):
                    raise ValueError('Batch output does not match its input text.')
            details = getattr(parser, 'last_batch', None)
            info = details if isinstance(details, dict) else {}
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
            selected = None
            info = {'fallback': str(error)}
    if selected is None:
        selected = []
        for text in inputs:
            try:
                selected.append({'result': parser.parse(text)})
            except (ValueError, RuntimeError, OSError, KeyError, TypeError) as error:
                selected.append({'error': str(error)})
    for i, row in zip(valid, selected):
        outcomes[i] = row
    return outcomes, info
