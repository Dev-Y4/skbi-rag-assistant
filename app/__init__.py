"""Application package.

Two things must happen before anything else imports transformers:

1. ``USE_TF=0`` -- transformers probes for TensorFlow at import time. On this
   machine that probe pulls in a TF build whose protobuf runtime is older than
   the installed protobuf, and BERT fails to import. We only ever use the
   PyTorch path, so the probe is pure cost.
2. ``PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`` -- belt and braces for the
   same clash if TF is imported by something else.

We also load ``.env`` here, so ``streamlit run`` and ``pytest`` both pick up
``GOOGLE_API_KEY`` without the caller having to export it. A real deployment
would inject these as container environment variables instead.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def _load_dotenv() -> None:
    """Minimal .env reader. Existing environment variables always win."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


_load_dotenv()
