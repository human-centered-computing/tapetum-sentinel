"""Clean Python import bridge for the hyphenated `feedback/dataset-export/` directory."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_EXPORT_FILE = Path(__file__).resolve().parent / "dataset-export" / "exporter.py"
_ALIAS = "feedback._dataset_export_exporter"

if _ALIAS not in sys.modules:
    spec = importlib.util.spec_from_file_location(_ALIAS, str(_EXPORT_FILE))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {_EXPORT_FILE}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_ALIAS] = mod
    spec.loader.exec_module(mod)
else:
    mod = sys.modules[_ALIAS]

DatasetExporter = mod.DatasetExporter
DatasetExportError = mod.DatasetExportError

__all__ = ["DatasetExporter", "DatasetExportError"]
