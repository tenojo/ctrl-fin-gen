"""Optional FinnSyll adapter, separate from the preserved TCBC_tools counter.

No installation/download/model load on import. FinnSyll is initialized only on
explicit selection. Its first returned syllabification defines the scalar count;
alternative counts remain in the audit. Orthographic syllables do not expand
numbers or abbreviations into spoken Finnish. No silent legacy fallback.
"""

from functools import lru_cache
import importlib
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import re
import unicodedata

from .parsebank import file_sha256


class FinnSyllCounter:
    def __init__(self):
        try:
            module = importlib.import_module('finnsyll')
            self.engine = module.FinnSyll(variation=True, split_compounds=True)
        except Exception as error:
            raise RuntimeError('FinnSyll is unavailable: install requirements/kfa-syllables.txt in the extraction environment. '
                               'Use --syllable-engine legacy only when deliberately reproducing the old counter. '
                               f'Original error: {type(error).__name__}: {error}') from error
        folder = Path(module.__file__).resolve().parent
        packages = {}
        for name in ('FinnSyll', 'morfessor', 'dill', 'numpy', 'scikit-learn', 'joblib'):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                pass
        self.provenance = {
            'engine': 'finnsyll', 'packages': packages, 'variation': True, 'split_compounds': True,
            'selection': 'first_returned_variant; alternatives_audited',
            'input': 'NFC lowercase letter segments of FORM; hyphens/spaces separate components; no lemma lookup',
            'package_files': {str(path.relative_to(folder)): file_sha256(path)
                              for path in sorted(folder.rglob('*'))
                              if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc'},
        }

    @lru_cache(maxsize=100_000)
    def measure(self, form):
        components = []
        form = unicodedata.normalize('NFC', form)
        for word in re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", form, flags=re.UNICODE):
            variants = self.engine.syllabify(word.lower())
            if isinstance(variants, str):
                variants = [variants]
            if not variants or any(not isinstance(value, str) or not value for value in variants):
                raise ValueError(f'FinnSyll returned invalid variants for {word!r}.')
            counts = [sum(any(char.isalpha() for char in part)
                          for part in re.split(r'[.=\s-]+', value)) for value in variants]
            components.append({'form_component': word, 'variants': variants,
                               'variant_counts': counts, 'selected_count': counts[0]})
        return {'count': sum(row['selected_count'] for row in components), 'components': components,
                'minimum_variant_count': sum(min(row['variant_counts']) for row in components),
                'maximum_variant_count': sum(max(row['variant_counts']) for row in components)}

    def __call__(self, form):
        return self.measure(form)['count']
