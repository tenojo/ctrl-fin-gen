"""Read-only numeric comparison with the original TCBC_tools implementation.

Example (environment needs pandas and numpy):
  PYTHONPATH=src python scripts/audit_kfa_legacy.py --conllu data/TCBC/BOOK.conllu \
      --fused-forms keep --output /tmp/kfa_legacy_audit.csv

The source repository is never edited, and bytecode writes are disabled. This
is an optional review tool, not part of extraction or a runtime dependency.
Both implementations receive the same integer-ID rows, without MWT headers or
empty nodes. Auditing the original loader's treatment of those rows is separate.
"""

import argparse
import ast
from copy import deepcopy
import csv
import importlib.util
import json
from math import isclose, isfinite
from pathlib import Path
import random
import sys


def load_legacy(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def active_inventory(path):
    """Evaluate only the original constant assignments, without importing ML."""
    namespace = {}
    wanted = {'DEPRELS', 'FEATS', 'POS', 'FEATS_TO_DEL'}
    module = ast.parse(path.read_text(encoding='utf-8'))
    for node in module.body:
        if isinstance(node, ast.FunctionDef):
            break
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name.startswith('POS_') or name in {'CONLLU_FEATS'}:
            continue
        try:
            namespace[name] = eval(compile(ast.Expression(node.value), str(path), 'eval'), namespace)
        except NameError:
            if name in wanted:
                raise
    return {key: namespace[key] for key in ('DEPRELS', 'FEATS', 'POS')}


def legacy_values(fe, st, df, inventory):
    corpus = {'unit': df}
    n = len(df)
    tree = st.buildIdTreeFromConllu(df.copy())
    values = {}
    for name in inventory['DEPRELS']:
        values[name] = fe.getDeprelFeaturePerBook(corpus, name, False)['unit'] / n
    for name in inventory['FEATS']:
        values[name] = fe.getFeatsFeaturePerBook(corpus, name, False)['unit'] / n
    for name in inventory['POS']:
        values[name] = fe.getPosFeaturePerBook(corpus, name, False)['unit'] / n
    for pos in ('NOUN', 'VERB', 'ADJ'):
        values[pos + '_Phrase'] = fe.getPosPhraseCounts(corpus, pos)['unit'] / n
        values[pos + '_Variation_Corrected'] = fe.getCorrectedPOSVariation(df, pos)
    values.update({
        'MLS': fe.getAvgSentenceLens(corpus)['unit'],
        'AvgSylPerSent': fe.getAverageSyllablesPerSentence(df, tree),
        'F-K-GradeLevel': fe.getFleschKincaidGradeLevel(corpus)['unit'],
        'SMOG': fe.getModifiedSmogIndexForFinnish(df, tree),
        'ColemanLiau': fe.getColemanLiauIndex(df, tree),
        'ARI': fe.getARI(df, tree),
        'PrepAdvcl': fe.getPreposingAdverbialClauses(corpus)['unit'],
        'Func2ContWordRatio': fe.getRatioOfFunctionWords(df),
        'MeanTreeDepth': fe.getMeanSyntacticTreeDepth(tree),
        'MaxTreeDepth': fe.getMaxSyntacticTreeDepth(tree),
        'NestingOfClauses': len(fe.findNestingSubclauses(df, tree)),
        'StackingOfClauses': len(fe.findStackingClauses(df, tree)),
        'MLC': fe.findMeanLengthOfClause(df, deepcopy(tree)),
    })
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-root', type=Path, default=Path('/home/tenojo/Codings/TCBC_f_a/TCBC_tools'))
    parser.add_argument('--conllu', type=Path, required=True)
    parser.add_argument('--snippet-sentences', type=int, choices=(10, 20), default=10)
    parser.add_argument('--max-units', type=int, default=3)
    parser.add_argument('--fused-forms', choices=('error', 'keep'), default='keep')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.max_units < 1:
        parser.error('--max-units must be positive.')
    sys.dont_write_bytecode = True
    try:
        import pandas as pd
        from linguistic_eval.kfa_support.conllu import read_sentences, sentence_blocks
        from linguistic_eval.kfa_support.features import extract_features
        from linguistic_eval.kfa_support.inventory import DEPRELS, MORPH, POS, feature_catalog
        from linguistic_eval.kfa_support.parsebank import file_sha256
    except ImportError as error:
        parser.exit(1, f'Legacy audit needs the project on PYTHONPATH plus pandas and NumPy: {error}\n')
    inventory = active_inventory(args.legacy_root / 'MachineLearning.py')
    if inventory != {'DEPRELS': DEPRELS, 'FEATS': MORPH, 'POS': POS}:
        parser.exit(1, 'Original active inventory differs; review source versions before comparing.\n')
    fe = load_legacy(args.legacy_root / 'FeatureExtraction.py', 'kfa_original_feature_extraction')
    st = load_legacy(args.legacy_root / 'Structure.py', 'kfa_original_structure')
    catalog = feature_catalog()
    rows, mismatches = [], 0
    parsed = read_sentences(args.conllu.read_bytes().decode('utf-8'), fused_forms=args.fused_forms)
    for number, (start, block) in enumerate(sentence_blocks(parsed, args.snippet_sentences), 1):
        if number > args.max_units:
            break
        data = [[str(token.id), token.form, token.lemma, token.upos, '_',
                 '|'.join(sorted(token.feats)) or '_', str(token.head), token.deprel, '_', '_']
                for sentence in block for token in sentence]
        df = pd.DataFrame(data, columns=['id', 'text', 'lemma', 'upos', 'xpos', 'feats', 'head', 'deprel', 'deps', 'misc'])
        random.seed(40)
        old = legacy_values(fe, st, df, inventory)
        new, _ = extract_features(block)
        for feature in catalog:
            name = feature['name']
            before, after = old.get(name), new[name]
            paired = before is not None and after is not None and isfinite(before) and isfinite(after)
            equal = isclose(before, after, rel_tol=1e-10, abs_tol=1e-10) if paired else None
            unexpected = feature['origin'] == 'ported' and equal is not True
            mismatches += unexpected
            rows.append({'sentence_start': start, 'feature': name, 'origin': feature['origin'],
                         'legacy_function': feature['legacy_function'],
                         'legacy_value': before if before is not None and isfinite(before) else None,
                         'kfa_value': after, 'difference': after - before if paired else None,
                         'equal': equal, 'unexpected_ported_difference': unexpected})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {'input': str(args.conllu.resolve()), 'input_sha256': file_sha256(args.conllu),
                'fused_forms': args.fused_forms, 'snippet_sentences': args.snippet_sentences,
                'legacy_source_sha256': {name: file_sha256(args.legacy_root / name)
                                         for name in ('FeatureExtraction.py', 'Structure.py', 'MachineLearning.py')},
                'unexpected_ported_differences': mismatches}
    args.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(metadata, indent=2))
    return int(mismatches > 0)


if __name__ == '__main__':
    raise SystemExit(main())
