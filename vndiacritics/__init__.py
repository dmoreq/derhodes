"""Vietnamese diacritic restoration.

Public surface: `Model` for restoration (with optional case correction), the two
stripping helpers for preparing input. Everything else is internal and may move
between versions.
"""

from vndiacritics.model import Model
from vndiacritics.normalize import strip_accent, strip_accent_keep_case

__version__ = "0.4.0"

__all__ = ["Model", "__version__", "strip_accent", "strip_accent_keep_case"]
