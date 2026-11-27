"""Private JSON-lines worker for the separate CPU or CUDA parser environment."""

import argparse
from contextlib import redirect_stdout
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
from time import monotonic

from .batching import BATCHING_POLICY, pack_texts, split_analysis
from .internal_batches import configure_internal_batches, validate_batch_size
from .._files import digest
from ..conllu_metadata import CONLLU_METADATA_VERSION, annotate_conllu


TOKENIZATION_POLICY = 'split_whitespace_word_forms_v1'


def split_whitespace_tokens(sentences):
    """Enforce written-word boundaries before tagging, not after predictions.

    Preserve sentence boundaries, source spans, and existing MWT expansions.
    Renumber every word/MWT range in an affected sentence so the tagger can
    predict fresh heads and lemmas for the corrected segmentation.
    """
    repairs = []
    for sentence in sentences:
        tokens = sentence['tokens']
        if not any(len(word['text'].split()) > 1
                   for token in tokens for word in token.get('expanded', [token])):
            continue
        next_id, corrected = 1, []

        def split_word(word):
            parts = list(re.finditer(r'\S+', word['text']))
            if len(parts) > 1:
                repairs.append({'sentence_id': sentence['id'], 'form': word['text'],
                                'parts': [part.group() for part in parts]})
            result = []
            for part in parts:
                item = {**word, 'text': part.group()}
                for key in ('span', 'dspan'):
                    if key in word:
                        start = word[key][0]
                        item[key] = (start + part.start(), start + part.end())
                result.append(item)
            if not result:
                raise ValueError('Tokenizer returned an empty word.')
            return result

        for token in tokens:
            words = [part for word in token.get('expanded', [token]) for part in split_word(word)]
            for offset, word in enumerate(words):
                word['id'] = next_id + offset
            if 'expanded' in token:
                corrected.append({**token, 'id': (next_id, next_id + len(words) - 1), 'expanded': words})
            else:
                corrected.extend(words)
            next_id += len(words)
        sentence['tokens'] = corrected
    return repairs


def send(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def finalize_parse(text, analysis, *, convert, metadata, repairs, batch_info=None):
    conllu = convert(analysis)
    if conllu is None:
        raise RuntimeError('Trankit could not produce CoNLL-U.')
    conllu = annotate_conllu(conllu, document_id=digest(text)[:24], source_text=text)
    provenance = {**metadata, 'tokenization_repairs': repairs,
                  'conllu_metadata_version': CONLLU_METADATA_VERSION}
    if batch_info:
        provenance['batching'] = batch_info
    return {'schema_version': '1.0', 'text': text, 'parser': provenance,
            'analysis': analysis, 'conllu': conllu}


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--cache-dir', type=Path, required=True)
    args.add_argument('--threads', type=int, required=True)
    args.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args.add_argument('--tokenizer-batch-size', type=int)
    args.add_argument('--tagger-batch-size', type=int)
    options = args.parse_args()
    try:
        validate_batch_size(options.tokenizer_batch_size, 'tokenizer_batch_size')
        validate_batch_size(options.tagger_batch_size, 'tagger_batch_size')
        from .trankit_resources import EMBEDDING, LANGUAGE, verify_resources

        resources = verify_resources(options.cache_dir)
        with redirect_stdout(sys.stderr):
            import numpy as np
            import torch
            if options.device == 'cuda':
                if not torch.cuda.is_available():
                    raise RuntimeError('CUDA was requested but is unavailable. Use a CUDA-enabled '
                                       'PyTorch environment inside an allocated GPU job.')
                # Trankit's verified legacy checkpoints contain Python objects.
                # PyTorch >=2.6 otherwise defaults torch.load to weights_only=True.
                os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
            from trankit import Pipeline, trankit2conllu
            from trankit.utils.tbinfo import tbname2tokbatchsize, tbname2tagbatchsize

            class FinnishPipeline(Pipeline):
                # Trankit's pinned implementation calls this before POS/dependency
                # prediction and lemmatization. Keep its MWT expansion machinery.
                def _tokenize_doc(self, in_doc):
                    sentences = super()._tokenize_doc(in_doc)
                    self.whitespace_repairs = split_whitespace_tokens(sentences)
                    return sentences

            torch.set_num_threads(options.threads)
            torch.set_num_interop_threads(1)
            torch.manual_seed(0)
            np.random.seed(0)
            torch.use_deterministic_algorithms(True)
            if options.device == 'cuda':
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
            pipeline = FinnishPipeline(lang=LANGUAGE, embedding=EMBEDDING,
                                       cache_dir=str(options.cache_dir), gpu=options.device == 'cuda')
            if pipeline._config.device.type != options.device:
                raise RuntimeError('Trankit did not select the requested device.')
            internal_batch_sizes = configure_internal_batches(
                pipeline, tokenizer_batch_size=options.tokenizer_batch_size,
                tagger_batch_size=options.tagger_batch_size,
                tokenizer_overrides=tbname2tokbatchsize, tagger_overrides=tbname2tagbatchsize)
        metadata = {
            'resources': resources, 'python': platform.python_version(),
            'packages': {name: importlib.metadata.version(name) for name in (
                'trankit', 'torch', 'adapters', 'transformers', 'numpy',
                'huggingface-hub', 'sentencepiece', 'tokenizers',
            )},
            'device': options.device, 'threads': options.threads, 'seed': 0,
            'deterministic_algorithms': True,
            'tokenization_policy': TOKENIZATION_POLICY,
            'internal_batch_sizes': internal_batch_sizes,
            'internal_batch_size_overrides': {'tokenizer': options.tokenizer_batch_size,
                                              'tagger': options.tagger_batch_size},
        }
        if options.device == 'cuda':
            metadata['cuda'] = {
                'runtime': torch.version.cuda, 'device_name': torch.cuda.get_device_name(),
                'capability': list(torch.cuda.get_device_capability()),
                'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                'legacy_checkpoint_loading': True,
            }
            metadata['machine'] = platform.machine()
        send({'ready': metadata})
    except Exception as error:
        send({'error': f'{type(error).__name__}: {error}'})
        return 1

    def parse_one(text, batch_info=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Text must be a non-empty string.')
        return finalize_parse(text, pipeline(text), convert=trankit2conllu, metadata=metadata,
                              repairs=pipeline.whitespace_repairs, batch_info=batch_info)

    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr), torch.inference_mode():
                if 'texts' not in request:
                    response = {'result': parse_one(request['text'])}
                else:
                    texts = request['texts']
                    packed, _ = pack_texts(texts)
                    started = monotonic()
                    info = {'policy': BATCHING_POLICY, 'inputs': len(texts)}
                    try:
                        analysis = pipeline(packed)
                        parts, repairs = split_analysis(analysis, texts, pipeline.whitespace_repairs)
                        outcomes = [{'result': finalize_parse(text, part, convert=trankit2conllu,
                                     metadata=metadata, repairs=fixes, batch_info=info)}
                                    for text, part, fixes in zip(texts, parts, repairs)]
                    except Exception as error:
                        info = {**info, 'fallback': str(error)}
                        outcomes = None
                    # Release the failed batch's traceback/tensors before retrying.
                    if outcomes is None:
                        if options.device == 'cuda':
                            torch.cuda.empty_cache()
                        outcomes = []
                        for text in texts:
                            try:
                                outcomes.append({'result': parse_one(text, info)})
                            except Exception as error:
                                outcomes.append({'error': f'{type(error).__name__}: {error}'})
                    response = {'results': outcomes, 'batching': info, 'batch_seconds': monotonic() - started}
            send(response)
        except Exception as error:
            send({'error': f'{type(error).__name__}: {error}'})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
