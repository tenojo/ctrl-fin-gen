"""Explicit TCBC_f_a inventory and a per-feature provenance catalogue.

Lists are the ACTIVE lists in TCBC_tools/MachineLearning.py, after its removals:
43 dependencies, 72 morphological features, 13 POS tags. No runtime dependency
on that repository. 'ported' describes a preserved definition, not identical
source text: pandas operations are rewritten as plain Python counts.
"""

from .lauseenvastike import RULES

DEPRELS = (
    'root nsubj advmod obl obj conj aux cc amod nmod:poss mark cop nsubj:cop '
    'advcl xcomp case det ccomp nmod parataxis acl:relcl acl xcomp:ds discourse '
    'nummod fixed cop:own appos flat:name compound:nn aux:pass vocative nmod:gobj '
    'nmod:gsubj compound:prt csubj:cop flat:foreign orphan cc:preconj csubj compound flat goeswith'
).split()
MORPH = (
    'Case=Nom Case=Gen Case=Par Case=Ill Case=Ine Case=Ela Case=Ade Case=All Case=Ess '
    'Case=Abl Case=Tra Case=Acc Case=Ins Case=Abe Case=Com '
    'VerbForm=Fin VerbForm=Inf VerbForm=Part Tense=Pres Tense=Past Voice=Act Voice=Pass '
    'Mood=Ind Mood=Cnd Mood=Imp Person=0 Person=1 Person=2 Person=3 Number=Sing Number=Plur '
    'Connegative=Yes Degree=Pos Degree=Cmp Degree=Sup Style=Arch Style=Coll Reflex=Yes '
    'PronType=Dem PronType=Ind PronType=Int PronType=Prs PronType=Rcp PronType=Rel Polarity=Neg '
    'Person[psor]=1 Person[psor]=2 Person[psor]=3 PartForm=Agt PartForm=Neg PartForm=Past '
    'PartForm=Pres NumType=Card NumType=Ord Number[psor]=Plur Number[psor]=Sing '
    'InfForm=1 InfForm=2 InfForm=3 Foreign=Yes Derivation=Inen Derivation=Ja '
    'Derivation=Lainen Derivation=Llinen Derivation=Tar Derivation=Ton Derivation=Ttain '
    'Derivation=U Derivation=Vs AdpType=Post AdpType=Prep Abbr=Yes'
).split()
POS = 'NOUN VERB PRON ADV AUX ADJ PROPN CCONJ SCONJ ADP NUM INTJ PUNCT'.split()
VARIATION_POS = ('NOUN', 'VERB', 'ADJ')
LEGACY_ROOT = '/home/tenojo/Codings/TCBC_f_a/TCBC_tools/'


def feature_catalog(syllable_engine='legacy'):
    if syllable_engine not in {'legacy', 'finnsyll'}:
        raise ValueError('Unknown syllable engine.')
    rows = []

    def add(name, origin, source, definition, implementation='features.extract_features'):
        rows.append(dict(name=name, origin=origin, legacy_function=source,
                         legacy_file=LEGACY_ROOT + 'FeatureExtraction.py' if source else None,
                         legacy_source_sha256='a52224f42fdc67c3cc4192033c5d4c6fec2fe84138b57411b764a62dc63645a5' if source else None,
                         definition=definition, implementation=implementation,
                         review_required=origin != 'ported'))

    for name in DEPRELS:
        add(name, 'ported', 'getDeprelFeaturePerBook', 'Exact DEPREL count / all integer-ID rows, including punctuation.')
    for name in MORPH:
        add(name, 'adjusted', 'getFeatsFeaturePerBook', 'Complete FEATS entry count / all integer-ID rows; replaces legacy substring matching.')
    for name in POS:
        add(name, 'ported', 'getPosFeaturePerBook', 'Exact UPOS count / all integer-ID rows.')
    for pos in VARIATION_POS:
        add(pos + '_Phrase', 'ported', 'getPosPhraseCounts', f'Roots with UPOS={pos} / all integer-ID rows; these are root POS counts, not all phrases.')
    for pos in VARIATION_POS:
        add(pos + '_Variation_Corrected', 'ported', 'getCorrectedPOSVariation', f'Lowercase FORM types / sqrt(2 * {pos} rows); zero if no such POS.')
    add('MATTR', 'new', None, 'Mean TTR of every overlapping 30-word window; lowercase FORM, excludes PUNCT/SYM; null below 30 words.', 'features.mattr')
    for pos in VARIATION_POS:
        add(pos + '_MATTR', 'new', None, f'Filter to UPOS={pos} first, then MATTR over 30 POS tokens; null below 30. ADJ is exploratory.', 'features.mattr')
    legacy = [
        ('MLS', 'ported', 'getAvgSentenceLens', 'All integer-ID rows / sentences, INCLUDING punctuation (legacy definition).'),
        ('AvgSylPerSent', 'ported', 'getAverageSyllablesPerSentence', 'Legacy Finnish syllable heuristic summed over all rows / sentences.'),
        ('F-K-GradeLevel', 'ported', 'getFleschKincaidGradeLevel', '0.39*tokens/sentences + 11.8*syllables/tokens - 15.59; tokens include punctuation.'),
        ('SMOG', 'adjusted', 'getModifiedSmogIndexForFinnish', 'Finnish >=5-syllable cutoff; deterministic first/middle/last ten sentences; null below 30 instead of legacy zero below 31.'),
        ('ColemanLiau', 'ported', 'getColemanLiauIndex', '0.0588*100*FORM_characters/tokens - 0.296*100*sentences/tokens - 15.8; punctuation included.'),
        ('ARI', 'ported', 'getARI', '4.71*FORM_characters/tokens + 0.5*tokens/sentences - 21.43; punctuation included.'),
        ('PrepAdvcl', 'adjusted', 'getPreposingAdverbialClauses', 'Raw count of exact advcl heads before the sentence root; removes legacy sentinel/index dependence.'),
        ('Func2ContWordRatio', 'ported', 'getRatioOfFunctionWords', '(All rows - NOUN/PROPN/ADJ/NUM/VERB rows) / content rows; legacy 1.0 if no content rows; punctuation included.'),
        ('MeanTreeDepth', 'ported', 'getMeanSyntacticTreeDepth', 'Mean sentence maximum root-to-leaf depth in edges; root depth zero; punctuation included.'),
        ('MaxTreeDepth', 'ported', 'getMaxSyntacticTreeDepth', 'Maximum sentence tree depth in edges; punctuation included.'),
        ('NestingOfClauses', 'adjusted', 'findNestingSubclauses', 'Berman excerpt / Finnish UD approximation: count subordinate clause heads containing an immediately embedded subordinate clause in the clause graph, at any depth; NP-intervening paths allowed; coordination alone is not nesting.'),
        ('StackingOfClauses', 'adjusted', 'findStackingClauses', 'Berman excerpt / Finnish UD approximation: count maximal groups of >=2 coordinated clausal predicates in subordinate contexts, including the first member; exclude main-clause and nominal phrase coordination. Nonverbal conjuncts need their own subject or copula.'),
        ('MLC', 'adjusted', 'findMeanLengthOfClause', 'Mean subtree size of root/subordinate heads, stopping before subordinate heads; punctuation and conj included; fixes destructive traversal of legacy child lists.'),
    ]
    for name, origin, source, definition in legacy:
        implementation = 'clauses.clause_relations' if name in {'NestingOfClauses', 'StackingOfClauses'} else 'features.extract_features'
        if syllable_engine != 'legacy' and name in {'AvgSylPerSent', 'F-K-GradeLevel', 'SMOG'}:
            origin = 'adjusted'
            if name == 'AvgSylPerSent':
                definition = 'FinnSyll syllable counts summed over all token FORMs / sentences.'
            definition += ' Uses FinnSyll with compound splitting, first variant; alternatives audited; replaces legacy syllable heuristic.'
        add(name, origin, source, definition, implementation)
    for name in ['total', *RULES, 'participial_acl']:
        add('LV_' + name, 'new', None, 'Matched constructions / sentences. Participial acl is separate from the core total; provisional detector; inspect audit candidates.', 'lauseenvastike.detect')
    for name, definition in (
        ('Parsebank_common', 'Matched word tokens with Zipf > 3 / all word tokens.'),
        ('Parsebank_rare', 'Matched word tokens with Zipf <= 3 / all word tokens; provisional rare/complex proxy.'),
        ('Parsebank_oov', 'Unmatched word tokens / all word tokens; not counted as rare.'),
        ('Parsebank_coverage', 'Matched word tokens / all word tokens.'),
    ):
        add(name, 'new', None, definition + ' Exact case-sensitive FORM lookup, excludes PUNCT/SYM; null without a resource or words.')
    return rows


FEATURE_NAMES = [row['name'] for row in feature_catalog()]
