"""Feature groups adapted from Nojonen et al. (2026), Table 1 and Appendix A.

Each entry maps one category to its subgroups. None means that the category
has no separately reported subgroups. Every scored column appears once.
"""

from ..kfa_support.inventory import MORPH, POS, VARIATION_POS
from ..kfa_support.lauseenvastike import RULES as LAUSEENVASTIKE_TYPES


FEATURE_GROUPS = {
    'Traditional readability': {
        None: ('F-K-GradeLevel', 'ColemanLiau', 'ARI', 'AvgSylPerSent', 'MLS', 'MLC'),
    },
    'Syntax tree': {
        'General': (
            'root', 'conj', 'aux', 'cc', 'discourse', 'fixed', 'flat:name', 'aux:pass',
            'vocative', 'flat:foreign', 'orphan', 'cc:preconj', 'flat', 'goeswith',
            'MaxTreeDepth', 'MeanTreeDepth',
        ),
        'Clausal': (
            'mark', 'cop', 'advcl', 'xcomp', 'ccomp', 'parataxis', 'acl:relcl', 'acl',
            'xcomp:ds', 'cop:own', 'csubj:cop', 'csubj', 'NestingOfClauses',
            'StackingOfClauses', 'PrepAdvcl',
            *(f'LV_{name}' for name in LAUSEENVASTIKE_TYPES), 'LV_participial_acl',
        ),
        'Phrasal': (
            'nsubj', 'advmod', 'obl', 'obj', 'amod', 'nmod:poss', 'nsubj:cop', 'case',
            'det', 'nmod', 'nummod', 'appos', 'compound:nn', 'nmod:gobj', 'nmod:gsubj',
            'compound:prt', 'compound',
        ),
    },
    'Part of speech': {
        None: (*POS, *(f'{pos}_Phrase' for pos in VARIATION_POS), 'Func2ContWordRatio'),
    },
    'Lexical variation': {
        'Diversity': (
            'MATTR', *(f'{pos}_MATTR' for pos in VARIATION_POS),
            *(f'{pos}_Variation_Corrected' for pos in VARIATION_POS),
        ),
    },
    'Morpho-lexical': {None: tuple(MORPH)},
}

# The LV total sums its scored subtypes. Parsebank coverage is 1 minus OOV.
EXCLUSIONS = {
    'SMOG': 'Excluded from the passage score; requires 30 sentences.',
    'LV_total': 'Diagnostic; sums the seven scored LV subtype rates.',
    'Parsebank_coverage': 'Diagnostic; equals one minus the OOV rate.',
    'Parsebank_common': 'Word frequency is outside the current profile score.',
    'Parsebank_rare': 'Word frequency is outside the current profile score.',
    'Parsebank_oov': 'Word frequency is outside the current profile score.',
}

# Scope, category and subgroup keys for the reader-facing tables and figures.
OVERALL_CATEGORY = ('overall', '', '')
OVERALL_FEATURE = ('overall_feature_mean', '', '')
REPORT_GROUPS = {
    OVERALL_CATEGORY: 'Overall (category mean)',
    OVERALL_FEATURE: 'Overall (feature mean)',
    ('category', 'Traditional readability', ''): 'Traditional readability',
    **{('subgroup', 'Syntax tree', subgroup): f'Syntax tree ({subgroup})'
       for subgroup in FEATURE_GROUPS['Syntax tree']},
    ('category', 'Part of speech', ''): 'POS',
    ('category', 'Lexical variation', ''): 'Lexical variation',
    ('category', 'Morpho-lexical', ''): 'Morpho-lexical',
}
