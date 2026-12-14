import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_improved import validate_checkpoint_models


def test_checkpoint_validation_rejects_missing_generated_model(tmp_path):
    with pytest.raises(RuntimeError, match="start a fresh run"):
        validate_checkpoint_models([["missing-gene"]], variant_dir=tmp_path)


def test_checkpoint_validation_accepts_existing_generated_models(tmp_path):
    (tmp_path / "model_existing-gene.py").write_text("model")

    validate_checkpoint_models([["existing-gene"]], variant_dir=tmp_path)
