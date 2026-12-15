"""Loading the bundled sample corpus.

Kept separate from the pipeline so the demo data is obviously demo data and
can be dropped without touching application logic.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .config import SAMPLES_DIR

MANIFEST_PATH = SAMPLES_DIR / "manifest.json"


def sample_specs() -> List[Dict[str, str]]:
    """[{"path": ..., "acl": ...}] for every sample file that exists on disk."""
    if not MANIFEST_PATH.exists():
        return []
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    specs: List[Dict[str, str]] = []
    for entry in manifest.get("documents", []):
        path = SAMPLES_DIR / entry["file"]
        if path.exists():
            specs.append({"path": str(path), "acl": entry.get("acl", "employee")})
    return specs


def sample_acl_map() -> Dict[str, str]:
    return {Path(s["path"]).name: s["acl"] for s in sample_specs()}
