"""Official ToxiPep architecture & RDKit atom-channel reference package (Guan et al., CSBJ 2025)."""
import sys as _sys
from pathlib import Path as _Path

_THIS_DIR = str(_Path(__file__).resolve().parent)
if _THIS_DIR not in _sys.path:
    _sys.path.append(_THIS_DIR)
