import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from scripts.analyze_opentouch_evaluation import (
    error_statistics,
    load_generation_outputs,
    resolve_mode,
    run_analysis,
)


def _sample_arrays(*, sequence: str, frame: int, force: bool = True, bridge: str = "gated"):
    action_error = np.arange(1, 8, dtype=np.float32).reshape(1, 1, 7)
    action_error = np.repeat(action_error, 32, axis=1)
    arrays = {
        "sequence_id": np.asarray([sequence]),
        "current_frame": np.asarray([frame]),
        "split_group": np.asarray([f"group-{sequence}"]),
        "action_pred_normalized": action_error / 10.0,
        "action_gt_normalized": np.zeros_like(action_error),
        "action_valid": np.ones((1, 32), dtype=bool),
        "action_pred_canonical": action_error,
        "action_gt_canonical": np.zeros_like(action_error),
        "future_force_activity_score": np.asarray([0.5], dtype=np.float32),
        "force_bridge_mode": np.asarray(bridge),
    }
    if force:
        pressure_error = np.zeros((1, 32, 2), dtype=np.float32)
        pressure_error[..., 0] = 10.0
        pressure_error[..., 1] = 20.0
        arrays.update({
            "force_pred_normalized": pressure_error / 100.0,
            "force_gt_normalized": np.zeros_like(pressure_error),
            "effective_force_valid": np.ones_like(pressure_error, dtype=bool),
            "force_pred_relative_pressure": pressure_error,
            "force_gt_relative_pressure": np.zeros_like(pressure_error),
            "observed_force_normalized": np.zeros((1, 1, 2), dtype=np.float32),
            "observed_force_valid": np.ones((1, 1, 2), dtype=bool),
        })
    return arrays


def _write_run(tmp_path: Path, *, force=True, bridge="gated", ranks=2):
    eval_dir = tmp_path / "evaluation"
    npz_dir = eval_dir / "eval"
    npz_dir.mkdir(parents=True)
    (eval_dir / "metrics.json").write_text(json.dumps({
        "val_loss": 1.5,
        "val_loss_video": 0.4,
        "val_loss_action": 0.8,
        **({"val_force_loss": 0.3} if force else {}),
    }), encoding="utf-8")
    metadata = {
        "training_stage": "joint",
        "force_enabled": force,
        "force_bridge_mode": bridge if force else None,
        "force_history_frames": 0,
        "run_bootstrap": False,
    }
    for rank in range(ranks):
        arrays = _sample_arrays(
            sequence=f"sequence-{rank}", frame=rank, force=force,
            bridge=bridge if force else "none",
        )
        np.savez_compressed(
            npz_dir / f"opentouch_generation_step_000001_rank_{rank:03d}.npz",
            **arrays,
        )
        (npz_dir / f"opentouch_generation_step_000001_rank_{rank:03d}.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
    return eval_dir


def _args(eval_dir: Path, *, mode: str):
    return Namespace(
        eval_dir=str(eval_dir),
        output_dir=str(eval_dir / "analysis"),
        mode=mode,
        statistics_bootstrap_samples=0,
        seed=42,
        image_width=1000,
    )


def _metric(report, domain, representation, component, metric):
    return next(
        row["value"] for row in report["summary_metrics"]
        if row["domain"] == domain and row["representation"] == representation
        and row["component"] == component and row["metric"] == metric
    )


def test_gated_analysis_computes_group_dimension_and_finger_metrics(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("g")
    eval_dir = _write_run(tmp_path, force=True, bridge="gated")
    report = run_analysis(_args(eval_dir, mode="gated"))

    assert report["mode"] == "gated"
    assert report["num_samples"] == 2
    assert np.isclose(
        _metric(report, "action", "canonical", "translation", "mae"), 2.0
    )
    assert np.isclose(
        _metric(report, "action", "canonical", "translation", "rmse"),
        np.sqrt(14.0 / 3.0),
    )
    assert np.isclose(_metric(report, "action", "canonical", "dx", "mae"), 1.0)
    assert np.isclose(_metric(report, "action", "canonical", "gripper_target", "rmse"), 7.0)
    assert np.isclose(_metric(report, "force", "relative_pressure", "thumb", "mae"), 10.0)
    assert np.isclose(_metric(report, "force", "relative_pressure", "index", "rmse"), 20.0)

    output_dir = eval_dir / "analysis"
    for name in (
        "loss_overview.png", "action_group_metrics.png", "action_dimension_metrics.png",
        "action_horizon_metrics.png", "action_prediction_vs_gt.png",
        "action_error_distribution.png", "force_finger_metrics.png",
        "force_horizon_metrics.png", "force_prediction_vs_gt.png",
        "force_error_distribution.png", "summary_metrics.csv",
        "per_horizon_metrics.csv", "per_sample_metrics.csv", "analysis_summary.json",
    ):
        path = output_dir / name
        assert path.exists() and path.stat().st_size > 0


def test_noforce_mode_skips_force_outputs(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("n")
    eval_dir = _write_run(tmp_path, force=False, bridge="none", ranks=1)
    stale_force_figure = eval_dir / "analysis" / "force_finger_metrics.png"
    stale_force_figure.parent.mkdir(parents=True)
    stale_force_figure.write_bytes(b"stale")
    report = run_analysis(_args(eval_dir, mode="noforce"))

    assert report["mode"] == "noforce"
    assert not any(row["domain"] == "force" for row in report["summary_metrics"])
    assert (eval_dir / "analysis" / "action_group_metrics.png").exists()
    assert not stale_force_figure.exists()


def test_auto_mode_recognizes_warmup_and_ignores_action(tmp_path):
    arrays = _sample_arrays(sequence="sequence", frame=0, force=True, bridge="direct")
    assert resolve_mode(
        "auto", arrays, {"force_bridge_mode": "direct"},
        {"training_stage": "joint", "force_bridge_mode": "direct"},
    ) == "direct"
    mode = resolve_mode(
        "auto", arrays, {"force_bridge_mode": "direct"},
        {"training_stage": "force_warmup", "force_bridge_mode": "direct"},
    )
    assert mode == "warmup"


def test_single_model_group_bootstrap_returns_finite_intervals():
    error = np.asarray([[[1.0]], [[3.0]]])
    valid = np.ones_like(error, dtype=bool)
    result = error_statistics(
        error,
        valid,
        np.asarray(["group-a", "group-b"]),
        bootstrap_samples=200,
        seed=42,
        label="test",
    )

    assert np.isclose(result["mae"], 2.0)
    assert np.isclose(result["rmse"], np.sqrt(5.0))
    assert result["mae_ci95_low"] is not None
    assert result["rmse_ci95_high"] is not None


def test_multirank_duplicate_sample_is_rejected(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("d")
    eval_dir = _write_run(tmp_path, force=True, ranks=2)
    second = eval_dir / "eval" / "opentouch_generation_step_000001_rank_001.npz"
    arrays = _sample_arrays(sequence="sequence-0", frame=0, force=True)
    np.savez_compressed(second, **arrays)

    with pytest.raises(ValueError, match="duplicate evaluation sample"):
        load_generation_outputs(eval_dir)


def test_invalid_and_masked_force_values_do_not_enter_statistics(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("i")
    eval_dir = _write_run(tmp_path, force=True, ranks=1)
    path = eval_dir / "eval" / "opentouch_generation_step_000001_rank_000.npz"
    arrays = _sample_arrays(sequence="sequence-0", frame=0, force=True)
    arrays["force_pred_relative_pressure"][0, 0, 0] = np.nan
    arrays["force_pred_relative_pressure"][0, 1, 0] = 10000.0
    arrays["effective_force_valid"][0, 1, 0] = False
    np.savez_compressed(path, **arrays)

    report = run_analysis(_args(eval_dir, mode="gated"))
    assert np.isclose(_metric(report, "force", "relative_pressure", "thumb", "mae"), 10.0)
