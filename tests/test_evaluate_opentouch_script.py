from pathlib import Path
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf

from scripts.evaluate_opentouch import _bootstrap_summary


def _cfg(*, run_bootstrap: bool, samples: int = 10000):
    return OmegaConf.create({
        "seed": 42,
        "evaluation": {
            "run_bootstrap": run_bootstrap,
            "bootstrap_samples": samples,
            "print_prediction_activity_top_fraction": 0.5,
        },
    })


def test_disabled_bootstrap_does_not_read_outputs_or_validate_sample_count(tmp_path):
    with patch("scripts.evaluate_opentouch.summarize_bootstrap_outputs") as summarize:
        result = _bootstrap_summary(
            _cfg(run_bootstrap=False, samples=0),
            Path(tmp_path) / "missing_eval_dir",
        )

    summarize.assert_not_called()
    assert result == {
        "enabled": False,
        "reason": "evaluation.run_bootstrap=false",
    }


def test_bootstrap_defaults_to_disabled_when_switch_is_omitted(tmp_path):
    cfg = OmegaConf.create({"seed": 42, "evaluation": {"bootstrap_samples": 10000}})
    with patch("scripts.evaluate_opentouch.summarize_bootstrap_outputs") as summarize:
        result = _bootstrap_summary(cfg, Path(tmp_path) / "missing_eval_dir")

    summarize.assert_not_called()
    assert result["enabled"] is False


def test_enabled_bootstrap_requires_positive_samples(tmp_path):
    with pytest.raises(ValueError, match="bootstrap_samples must be > 0"):
        _bootstrap_summary(_cfg(run_bootstrap=True, samples=0), Path(tmp_path))


def test_enabled_bootstrap_preserves_existing_summary(tmp_path):
    expected = {"passes_success_criterion": True}
    with patch(
        "scripts.evaluate_opentouch.summarize_bootstrap_outputs",
        return_value=expected,
    ) as summarize:
        result = _bootstrap_summary(
            _cfg(run_bootstrap=True, samples=123),
            Path(tmp_path) / "eval",
        )

    summarize.assert_called_once_with(
        Path(tmp_path) / "eval",
        samples=123,
        seed=42,
        activity_top_fraction=0.5,
    )
    assert result == {"enabled": True, **expected}
