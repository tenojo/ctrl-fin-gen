"""Approved linguistic KFA links, independent of observed frequencies/effects.

Edit RULES here. No contrast links, transitive closure, co-occurrence estimates,
case/tense inference from source word forms, or empirical direction predictions.
Colours describe links to requests, not whether those requests were satisfied.
"""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import unicodedata

MAPPING_VERSION = '1.0-no-contrasts'
CATEGORIES = ('exact', 'direct', 'likely', 'unmapped')
CATEGORY_LABELS = {'exact':'Exact request', 'direct':'Directly linked',
                   'likely':'Likely linked', 'unmapped':'No predefined link'}
CATEGORY_COLORS = {'exact':'#D62728', 'direct':'#E69F00', 'likely':'#2CA02C', 'unmapped':'#0072B2'}
UPOS = {'ADJ','ADP','ADV','AUX','CCONJ','DET','INTJ','NOUN','NUM','PART','PRON','PROPN','PUNCT','SCONJ','SYM','VERB','X'}

# Feature -> (category, explanation, source). Conditions/alternative carriers
# are explicit: green is a grammatical expectation, not a measured probability.
RULES = {
    'PronType=Rel': {
        'PRON': ('direct', 'Relative pronouns belong to PRON in the Finnish-TDT annotation scheme.',
                 'https://universaldependencies.org/fi/feat/PronType.html'),
        'acl:relcl': ('likely', 'Ordinary relative-pronoun clauses modify an antecedent; free relatives and ellipsis are exceptions.',
                     'https://universaldependencies.org/fi/dep/acl-relcl.html'),
        'PUNCT': ('likely', 'Relative clauses normally take boundary commas; short free-relative constructions can differ.',
                  'https://kielitoimistonohjepankki.fi/ohje/pilkku-ja-joka-mika-relatiivilause/'),
        'VerbForm=Fin': ('likely', 'An ordinary relative clause introduces a finite predicate; elliptical uses need not.',
                        'https://universaldependencies.org/fi/dep/acl-relcl.html'),
    },
    'PartForm=Pres': {
        'VerbForm=Part': ('direct', 'Present participles are participial verb forms. This does not imply Tense=Pres.',
                         'https://universaldependencies.org/fi/feat/VerbForm.html'),
        'VERB': ('likely', 'A present participle can be carried by VERB; AUX is an alternative, not an additional requirement.',
                 'https://universaldependencies.org/treebanks/fi_tdt/fi_tdt-feat-PartForm.html'),
        'AUX': ('likely', 'Auxiliary participles are an alternative to lexical VERB participles, not obligatory.',
                'https://universaldependencies.org/treebanks/fi_tdt/fi_tdt-feat-PartForm.html'),
        'acl': ('likely', 'Attributive participial clauses attach with acl; other participial constructions use other relations.',
                'https://universaldependencies.org/fi/dep/acl.html'),
        'LV_participial_acl': ('likely', 'The local detector counts participial acl constructions; a present participle need not occur in that context.',
                              'src/linguistic_eval/kfa_support/lauseenvastike.py'),
    },
    'Case=Ine': {
        'NOUN': ('likely', 'A noun is a typical carrier of a nominal inessive locative; pronouns and nonfinite forms are alternatives.',
                 'https://universaldependencies.org/fi/feat/Case.html'),
        'obl': ('likely', 'Inessive nominal locatives can serve as oblique dependents of a predicate.',
                'https://universaldependencies.org/u/dep/obl.html'),
        'nmod': ('likely', 'An inessive nominal can occur as a nominal modifier; no single dependency role is required.',
                 'https://universaldependencies.org/fi/dep/nmod.html'),
    },
    'nsubj': {
        'NOUN': ('likely', 'Nouns are one possible nominal-subject head, alongside proper nouns and pronouns.',
                 'https://universaldependencies.org/u/dep/nsubj.html'),
        'PROPN': ('likely', 'Proper nouns are an alternative nominal-subject head, not obligatory.',
                  'https://universaldependencies.org/u/dep/nsubj.html'),
        'PRON': ('likely', 'Pronouns are an alternative nominal-subject head, not obligatory.',
                 'https://universaldependencies.org/u/dep/nsubj.html'),
        'Case=Nom': ('likely', 'Nominative is the default Finnish nominal-subject case, not an obligatory case.',
                     'https://fl.finnlectura.fi/verkkosuomi/Syntaksi/sivu331.htm'),
        'Case=Par': ('likely', 'Partitive subjects occur in particular Finnish constructions; this is a subject-case link, not a contrast rule.',
                     'https://fl.finnlectura.fi/verkkosuomi/Syntaksi/sivu331.htm'),
        'Case=Gen': ('likely', 'Genitive subjects occur in particular Finnish constructions; this is a subject-case link, not a contrast rule.',
                     'https://fl.finnlectura.fi/verkkosuomi/Syntaksi/sivu331.htm'),
    },
    'SCONJ': {
        'mark': ('direct', 'Canonical SCONJ use directly marks its subordinate construction; coordination and multiword annotation can differ.',
                 'https://universaldependencies.org/fi/dep/mark.html'),
        'advcl': ('likely', 'An adverbial subordinate clause is a common conjunction-bearing construction.',
                  'https://universaldependencies.org/fi/dep/mark.html'),
        'ccomp': ('likely', 'Complementizers such as että introduce clausal complements; not every SCONJ introduces one.',
                  'https://universaldependencies.org/fi/dep/mark.html'),
        'PUNCT': ('likely', 'Finnish subordinate-clause boundaries normally take commas; short clauses and comparative constructions have exceptions.',
                  'https://kielitoimistonohjepankki.fi/ohje/pilkku-ja-alistuskonjunktiolla-esim-etta-jos-alkava-lause/'),
        'VerbForm=Fin': ('likely', 'Conjunction-bearing full subordinate clauses normally contain a finite predicate; comparative/elliptical uses can differ.',
                        'https://universaldependencies.org/fi/dep/mark.html'),
    },
}

# Separate mathematical notes; these never assign a request-link category.
DEPENDENCE_NOTES = {
    'root': 'Length proxy: root frequency equals 1/MLS when each parsed sentence has one root.',
    'MLS': 'Length proxy: MLS is reciprocal root frequency when each parsed sentence has one root.',
}


def normalize_lemma(lemma):
    return unicodedata.normalize('NFC', lemma.strip().replace('#','')).casefold()


def load_lemma_pos(path):
    """Read intended lexical POS from the curated semicolon CSV, not its FORMs.

    Selected rows are used if a selected column exists. Repeated lemmas or a
    pipe/comma-separated UPOS can declare multiple classes, which receive only
    the likely category. Single-class entries are treated as the curated intended
    POS, not a claim that the spelling is unambiguous in every possible context.
    """
    if path is None:return {},None
    path=Path(path).resolve();entries=defaultdict(set)
    with path.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream,delimiter=';')
        if not {'lemma','upos'}<=set(reader.fieldnames or []):
            raise ValueError('Lemma POS source needs lemma and upos columns in a semicolon-separated CSV.')
        for row in reader:
            if 'selected' in row and row['selected'].strip()!='1':continue
            lemma=normalize_lemma(row['lemma'])
            tags={v.strip().upper() for v in row['upos'].replace(',','|').split('|') if v.strip()}
            if not lemma or not tags:raise ValueError('Selected lemma POS entries must have a lemma and at least one UPOS.')
            if tags-UPOS:raise ValueError(f'Unknown UPOS for {lemma}: {sorted(tags-UPOS)}')
            entries[lemma].update(tags)
    return {key:tuple(sorted(value)) for key,value in entries.items()}, {
        'path':str(path),'sha256':sha256(path.read_bytes()).hexdigest(),'lemmas':len(entries),
        'policy':'Curated intended lexical POS; multiple recorded classes are likely links only.'}


def annotate_effects(effects, records, *, lemma_pos=None):
    """Attach categories and request exposure to a complete unfiltered comparison.

    Highest precedence across requests: exact > direct > likely > unmapped.
    link_exposure_pct is the share exposed to that strongest category. Exposure
    at ANY mapped category is separately retained. Source links retain their own
    shares, so union shares never double-count a request carrying several links.
    """
    lemma_pos=lemma_pos or {};rules=defaultdict(Counter);exposure=defaultdict(Counter)
    requested_lemma_types=set();mapped_lemma_types=set();n=len(records)
    for row in records:
        per_feature=defaultdict(set)
        for item in set(row.get('requested_features',())):
            control=item.partition(':')[2] if ':' in item else item
            per_feature[control].add(('exact',control,'Explicitly requested in frozen constraints.','Frozen request constraints'))
            for feature,(category,reason,source) in RULES.get(control,{}).items():
                per_feature[feature].add((category,control,reason,source))
        for lemma in set(row.get('requested_lemmas',())):
            normalized=normalize_lemma(lemma);requested_lemma_types.add(normalized);tags=lemma_pos.get(normalized,())
            if not tags:continue
            mapped_lemma_types.add(normalized);category='direct' if len(tags)==1 else 'likely'
            reason=('Intended lexical POS recorded for this requested normalized lemma.' if len(tags)==1 else
                    'One of several recorded lexical POS classes for this requested normalized lemma.')
            for tag in tags:per_feature[tag].add((category,'lemma:'+normalized,reason,'Curated lemma POS source'))
        for feature,links in per_feature.items():
            for link in links:rules[feature][link]+=1
            categories={link[0] for link in links}
            for category in categories:exposure[feature][category]+=1
            exposure[feature]['any']+=1
    for effect in effects:
        feature=effect['feature'];counts=exposure[feature]
        category=next((c for c in CATEGORIES[:-1] if counts[c]),'unmapped')
        effect.update(link_category=category,link_category_label=CATEGORY_LABELS[category],
                      link_requests=counts[category],link_exposure_pct=100*counts[category]/n if n else 0,
                      any_link_requests=counts['any'],any_link_exposure_pct=100*counts['any']/n if n else 0,
                      link_mapping_version=MAPPING_VERSION,directly_requested=bool(counts['exact']),
                      dependence_note=DEPENDENCE_NOTES.get(feature))
        effect['link_details']=[dict(category=c,control=control,reason=reason,source=source,requests=count,
                                     exposure_pct=100*count/n if n else 0)
                                for (c,control,reason,source),count in sorted(rules[feature].items(),key=lambda item:(CATEGORIES.index(item[0][0]),item[0][1]))]
    return dict(link_mapping_version=MAPPING_VERSION,requested_lemma_types=len(requested_lemma_types),
                mapped_lemma_types=len(mapped_lemma_types),unmapped_lemmas=sorted(requested_lemma_types-mapped_lemma_types))


def eligible_effects(effects, categories=CATEGORIES, *, top=None):
    """Filter categories BEFORE abs(d) ranking; never modify statistics/intervals."""
    allowed=set(CATEGORIES if categories is None else categories)
    unknown=allowed-set(CATEGORIES)
    if unknown:raise ValueError(f'Unknown KFA link categories: {sorted(unknown)}')
    rows=[r for r in effects if r['included'] and r.get('link_category','unmapped') in allowed]
    rows.sort(key=lambda r:(-abs(r['d']),r['feature']))
    return rows if top is None else rows[:top]


def link_details(effects):
    """Flat audit rows, including blue features and mathematical notes."""
    result=[]
    for row in effects:
        links=row.get('link_details') or [dict(category='unmapped',control=None,reason='No predefined linguistic link.',source=None,requests=0,exposure_pct=0)]
        for link in links:
            result.append(dict(feature=row['feature'],display_category=row.get('link_category','unmapped'),
                               display_category_exposure_pct=row.get('link_exposure_pct',0),
                               dependence_note=row.get('dependence_note'),**link))
    return result
