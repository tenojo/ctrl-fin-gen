"""Effective neural minibatch sizes for the pinned Trankit implementation.

Trankit divides tokenizer/tagger settings by 2/3 with XLM-R-large. Public
options denote the sizes actually passed to its DataLoaders, after division.
Only this worker's model instance is modified; upstream files/tables stay intact.
"""


def validate_batch_size(value, name):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError(f'{name} must be a positive integer.')


def configure_internal_batches(pipeline, *, tokenizer_batch_size=None, tagger_batch_size=None,
                               tokenizer_overrides, tagger_overrides):
    validate_batch_size(tokenizer_batch_size, 'tokenizer_batch_size')
    validate_batch_size(tagger_batch_size, 'tagger_batch_size')
    config = pipeline._config
    large = config.embedding_name == 'xlm-roberta-large'
    treebank = config.treebank_name
    settings = [('tokenizer', tokenizer_batch_size, '_tokbatchsize', 2 if large else 1, tokenizer_overrides),
                ('tagger', tagger_batch_size, '_tagbatchsize', 3 if large else 1, tagger_overrides)]
    effective = {}
    for name, requested, attribute, divisor, overrides in settings:
        base = overrides.get(treebank, getattr(pipeline, attribute))
        if type(base) is not int or base < divisor:
            raise RuntimeError(f'Unsupported Trankit {name} batch configuration.')
        if requested is not None:
            # Finnish-TDT has no table override in the pinned revision. Fail
            # explicitly on upstream drift rather than silently ignoring a flag.
            if treebank in overrides:
                raise RuntimeError(f'Trankit supplies a treebank override for {name}; '
                                   'cannot apply the requested internal batch size.')
            base = requested * divisor
            setattr(pipeline, attribute, base)
        effective[name] = base // divisor
    return effective
