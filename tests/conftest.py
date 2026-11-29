import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ARTIFACTS_READY = (ROOT / "models" / "manifest.json").exists() and (ROOT / "models" / "flower_representations.npz").exists()
needs_artifacts = pytest.mark.skipif(not ARTIFACTS_READY, reason="train models and build artifacts first")


@pytest.fixture(scope="session")
def artifacts():
    if not ARTIFACTS_READY:
        pytest.skip("train models and build artifacts first")
    from src.pipeline import load_artifacts
    return load_artifacts()
