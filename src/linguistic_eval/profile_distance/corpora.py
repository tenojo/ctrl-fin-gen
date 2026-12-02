"""Load KFA manifests and recover batch settings and sampling units."""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np

from ..kfa_support.corpus import GENRES, load_corpus


@dataclass(frozen=True, order=True)
class Setting:
    sentences: int
    lemmas: int
    features: int

    @property
    def name(self):
        return f'l{self.lemmas}_f{self.features}_s{self.sentences}'


@dataclass(frozen=True)
class ReferenceSelection:
    genre: str
    age_min: int | None = None
    age_max: int | None = None
    kind = 'tcbc'
    resampling_unit = 'book'

    @property
    def register(self):
        return self.genre

    @property
    def age_key(self):
        return 'whole' if self.age_min is None and self.age_max is None else f'ages-{self.age_min or "any"}-{self.age_max or "any"}'

    @property
    def age_label(self):
        lower, upper = self.age_min, self.age_max
        if lower is None and upper is None:
            return 'All ages'
        if lower is None:
            return f'Ages up to {upper}'
        if upper is None:
            return f'Ages {lower}+'
        return f'Ages {lower}–{upper}'

    @property
    def key(self):
        if self.age_min is None and self.age_max is None:
            return 'whole-corpus' if self.genre == 'whole' else f'all-{self.genre}'
        genre = 'overall' if self.genre == 'whole' else self.genre
        return f'age-{self.age_min or "any"}-{self.age_max or "any"}-{genre}'

    @property
    def label(self):
        if self.age_min is None and self.age_max is None:
            return 'Whole corpus' if self.genre == 'whole' else f'All {self.genre}'
        genre = 'overall' if self.genre == 'whole' else self.genre
        return f'{self.age_label} · {genre}'


@dataclass(frozen=True)
class CorpusReference:
    name: str
    register: str
    kind = 'reference'
    resampling_unit = 'document'
    age_key = age_label = None

    @property
    def key(self):
        return 'reference-' + quote(self.name, safe='')

    @property
    def label(self):
        return f'{self.name} ({self.register})'


TCBC_REFERENCE_SETS = (
    ReferenceSelection('textbooks', 9, 10),
    ReferenceSelection('non-textbooks', 9, 10),
    ReferenceSelection('textbooks', 9, 12),
    ReferenceSelection('non-textbooks', 9, 12),
    ReferenceSelection('textbooks'),
    ReferenceSelection('non-textbooks'),
)


def reference_order(selection):
    if selection in TCBC_REFERENCE_SETS:
        return TCBC_REFERENCE_SETS.index(selection), selection.key
    return len(TCBC_REFERENCE_SETS), selection.key


def generation_setting(document):
    constraints = document.get('conditions', {}).get('constraints', {})
    bounds = constraints.get('length_constraints', {}).get('number_of_sentences') or {}
    target = bounds.get('min')
    if type(target) is not int or target not in (10, 20) or target != bounds.get('max'):
        raise ValueError('Each generated text needs a saved exact 10- or 20-sentence target.')
    lemmas = len(constraints.get('vocabulary_constraints', {}).get('items', []))
    features = sum(len(group.get('items', [])) for name, group in constraints.items()
                   if name not in ('vocabulary_constraints', 'length_constraints'))
    return Setting(target, lemmas, features)


def prompt_cluster(document):
    # Source build ID + assignment ID identifies the same lemma/theme prompt.
    # A row number alone cannot establish pairing across different lemma builds.
    sampling = document.get('conditions', {}).get('metadata', {}).get('sampling', {})
    ids = tuple(sampling.get(key) for key in ('lemma_sampling_id', 'lemma_selection_id'))
    if all(isinstance(value, str) and value for value in ids):
        return ('assignment', *ids)
    return ('request', document['experiment'], document['generation'], document['document_id'])


def reference_units(manifest, matrix, book_ids, unit_ids, path, checksums):
    """Keep exact-length snippets and use the adapter's source grouping."""
    target = manifest['snippet_sentences']
    if target not in (10, 20):
        raise ValueError(f'Extract reference features with --snippet-sentences 10 or 20: {path}')
    documents, selection = manifest['documents'], manifest['selection']
    if manifest['kind'] == 'tcbc':
        genre = selection.get('genre', 'whole')
        if genre not in GENRES:
            raise ValueError(f'Unknown reference genre in {path}: {genre}')
        if genre in ('textbooks', 'non-textbooks') and any(d.get('register') not in GENRES[genre] for d in documents):
            raise ValueError(f'TCBC {genre} selection includes a book with an incompatible register: {path}')
        reference = ReferenceSelection(genre, selection.get('age_min'), selection.get('age_max'))
        source_id = 'book_id'
        group_ids = book_ids
        checksum_scope = 'tcbc'
    else:
        name, register = selection.get('name'), selection.get('register')
        if not all(isinstance(value, str) and value.strip() for value in (name, register)):
            raise ValueError(f'Generic reference manifests need a saved corpus name and register: {path}')
        reference = CorpusReference(name, register)
        source_id = 'document_id'
        group_ids = [document.get(source_id) for document in documents for _ in range(document['units'])]
        checksum_scope = reference.key
    if any(not isinstance(group, str) or not group for group in group_ids):
        raise ValueError(f'Expected reference {reference.resampling_unit} IDs: {path}')
    for document in documents:
        identity = document[source_id]
        checksum = document.get('conllu_sha256')
        if checksum and checksums.setdefault((checksum_scope, identity), checksum) != checksum:
            raise ValueError(f'Reference {reference.resampling_unit} {identity} differs across manifests: {path}')

    keep = []
    for unit_id in unit_ids:
        start, end = map(int, unit_id.rsplit(':sentences:', 1)[1].split('-'))
        keep.append(end - start + 1 == target)
    return reference, target, matrix[keep], [group for group, full in zip(group_ids, keep) if full]


def load_collections(generated_paths, reference_paths):
    settings, references, values, clusters, inputs = {}, {}, {}, {}, []
    signature, model = None, None
    reference_hashes = {}
    for allowed_kinds, paths in ((('generations',), generated_paths), (('tcbc', 'reference'), reference_paths)):
        for path in sorted(map(Path, paths)):
            manifest, matrix, book_ids, unit_ids = load_corpus(path, include_unit_ids=True)
            fields = ('feature_names', 'feature_catalog', 'implementation', 'parsebank',
                      'fused_forms', 'syllable_policy')
            current = {field: manifest.get(field) for field in fields}
            if signature is None:
                signature = current
            elif current != signature:
                mismatch = ', '.join(field for field in fields if current[field] != signature[field])
                raise ValueError(f'Incompatible KFA manifests ({mismatch}): {path}')
            kind = manifest['kind']
            if kind not in allowed_kinds:
                raise ValueError(f'Expected a {" or ".join(allowed_kinds)} KFA manifest: {path}')
            documents = manifest['documents']
            provenance = {}
            if kind == 'generations':
                if manifest['snippet_sentences'] is not None or any(d['units'] != 1 for d in documents):
                    raise ValueError(f'Extract generations as whole texts: {path}')
                batch = {generation_setting(document) for document in documents}
                models = {(d['generation'], d.get('model'), d.get('backend')) for d in documents}
                if len(batch) != 1 or len(models) != 1:
                    raise ValueError(f'Expected one setting and one generation/model per manifest: {path}')
                setting = batch.pop()
                generation, model_name, backend = models.pop()
                if model is not None and model != (model_name, backend):
                    raise ValueError(f'Compare control settings from the same model/backend: {path}')
                model = model_name, backend
                provenance = dict(generation=generation, model=model_name, backend=backend)
                name = setting.name
                settings[setting] = name
                group_ids = [prompt_cluster(document) for document in documents]
                removed = 0
            else:
                reference, target, matrix, group_ids = reference_units(
                    manifest, matrix, book_ids, unit_ids, path, reference_hashes,
                )
                removed = len(unit_ids) - len(group_ids)
                name = f'{reference.key}_s{target}'
                references.setdefault(reference, {})[target] = name
                provenance = dict(reference_set=reference.key, reference_label=reference.label,
                                  reference_kind=reference.kind, reference_resampling_unit=reference.resampling_unit)
            if name in values:
                raise ValueError(f'Found more than one corpus for {name}: {path}')
            if len(matrix) < 2:
                raise ValueError(f'Fewer than two eligible units in {name}: {path}')
            values[name], clusters[name] = matrix, group_ids
            inputs.append(dict(collection=name, path=str(path.resolve()), corpus_id=manifest['corpus_id'],
                               units=len(matrix), short_reference_tails_removed=removed,
                               clusters=len(set(group_ids)), selection=manifest['selection'], **provenance))
    lengths = {setting.sentences for setting in settings}
    if not lengths or not references or any(Setting(s, 0, 0) not in settings for s in lengths):
        raise ValueError('Each supplied length needs a reference and an l0_f0 generated baseline.')
    if len({reference.key for reference in references}) != len(references):
        raise ValueError('Use a distinct corpus name for each generic reference register.')
    for reference, by_length in references.items():
        if set(by_length) != lengths:
            raise ValueError(f'{reference.label} needs exactly the generated lengths {sorted(lengths)}. '
                             f'Found {sorted(by_length)}.')
        if reference.kind == 'tcbc' and reference.genre == 'textbooks':
            other = ReferenceSelection('non-textbooks', reference.age_min, reference.age_max)
            for length, collection in references.get(other, {}).items():
                if set(clusters[by_length[length]]) & set(clusters[collection]):
                    raise ValueError(f'Overlapping textbook and non-textbook book IDs for {reference.age_label}, {length} sentences.')
    ordered_references = {reference: references[reference] for reference in sorted(references, key=reference_order)}
    return sorted(settings), ordered_references, values, clusters, signature['feature_names'], inputs


def cluster_indices(clusters):
    groups = {}
    for index, cluster in enumerate(clusters):
        groups.setdefault(cluster, []).append(index)
    return {cluster: np.asarray(indices) for cluster, indices in groups.items()}
