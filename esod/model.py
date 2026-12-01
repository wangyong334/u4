"""Loads the official FDDNet code, which is kept unchanged in ../model."""
import hashlib
import os
import sys

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
sys.path.insert(0, MODEL_DIR)
from ESOD_model import FDDNet  # noqa: E402,F401

# SHA-256 (Unix line endings) of https://github.com/Lqm26/ESOD, main branch
OFFICIAL_SHA256 = {
    "ESOD_model.py": "7112b293dc5c0a1513a8e1f038fc5a3fa1c3a0bf947e552c99bc6ef2a680a681",
    "Mamba.py": "7408c6c1569fb5c4af860f21532b5e40fc32d6b48e51d0946a8bbe759709af12",
    "Defor_transformer.py": "322a38a001482454fcf1a2f83a37e70db471a31445cf790754fd7b5fa2b2988f",
}


def is_official():
    """True if the model files are the same as in the official repository."""
    for name, digest in OFFICIAL_SHA256.items():
        with open(os.path.join(MODEL_DIR, name), "rb") as f:
            if hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest() != digest:
                return False
    return True
