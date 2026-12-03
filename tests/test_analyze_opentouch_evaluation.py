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
    select_single_sample_index,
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


def _args(
    eval_dir: Path,
    *,
    mode: str,
    sequence_id: str | None = None,
    current_frame: int | None = None,
    split_group: str | None = None,
    output_dir: Path | None = None,
):
    return Namespace(
        eval_dir=str(eval_dir),
        output_dir=str(output_dir or (eval_dir / "analysis")),
        mode=mode,
        statistics_bootstrap_samples=0,
        single_sample_sequence_id=sequence_id,
        single_sample_current_frame=current_frame,
        single_sample_split_group=split_group,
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


def test_exact_single_sample_identity_is_shared_across_modes(tmp_path_factory):
    root = tmp_path_factory.mktemp("s")
    target = {
        "sequence_id": "sequence-1",
        "current_frame": 1,
        "split_group": "group-sequence-1",
    }
    runs = {
        "gated": _write_run(root / "g", force=True, bridge="gated"),
        "direct": _write_run(root / "d", force=True, bridge="direct"),
        "noforce": _write_run(root / "n", force=False, bridge="none"),
    }
    reports = {
        mode: run_analysis(_args(
            eval_dir, mode=mode, output_dir=eval_dir.parent / "o", **target
        ))
        for mode, eval_dir in runs.items()
    }

    hashes = {report["single_sample"]["sample_key_hash"] for report in reports.values()}
    assert len(hashes) == 1
    for report in reports.values():
        selected = report["single_sample"]
        assert selected["sequence_id"] == target["sequence_id"]
        assert selected["current_frame"] == target["current_frame"]
        assert selected["split_group"] == target["split_group"]
        output_dir = Path(selected["output_dir"])
        assert (output_dir / "selected_sample.json").exists()
        assert (output_dir / "single_sample_summary.csv").exists()
        assert (output_dir / "single_sample_steps.csv").exists()
        assert (output_dir / "single_sample_summary.json").exists()
    assert (Path(reports["gated"]["single_sample"]["output_dir"]) / "force_finger_metrics.png").exists()
    assert (Path(reports["direct"]["single_sample"]["output_dir"]) / "force_finger_metrics.png").exists()
    assert not (Path(reports["noforce"]["single_sample"]["output_dir"]) / "force_finger_metrics.png").exists()


def test_single_sample_summary_and_steps_use_exact_action_and_force_values(tmp_path_factory):
    root = tmp_path_factory.mktemp("v")
    eval_dir = _write_run(root, force=True, bridge="gated", ranks=1)
    report = run_analysis(_args(
        eval_dir,
        mode="gated",
        output_dir=root / "o",
        sequence_id="sequence-0",
        current_frame=0,
        split_group="group-sequence-0",
    ))
    selected = report["single_sample"]
    assert np.isclose(
        _metric({"summary_metrics": selected["summary_metrics"]}, "action", "canonical", "translation", "mae"),
        2.0,
    )
    assert np.isclose(
        _metric({"summary_metrics": selected["summary_metrics"]}, "force", "relative_pressure", "thumb", "rmse"),
        10.0,
    )
    summary_metrics = selected["summary_metrics"]
    assert any(
        row["domain"] == "action" and row["component"] == "dx"
        and row["metric"] == "mse" and np.isclose(row["value"], 1.0)
        for row in summary_metrics
    )
    steps_path = Path(selected["output_dir"]) / "single_sample_steps.csv"
    text = steps_path.read_text(encoding="utf-8")
    assert "absolute_error" in text
    assert "gripper_target" in text
    assert "thumb" in text
    assert (root / "o" / "available_samples.csv").exists()


def test_single_sample_selector_rejects_missing_ambiguous_and_partial_identity(tmp_path_factory):
    root = tmp_path_factory.mktemp("x")
    eval_dir = _write_run(root, force=True, ranks=1)
    with pytest.raises(ValueError, match="single sample not found"):
        run_analysis(_args(
            eval_dir, mode="gated", sequence_id="missing", current_frame=0,
        ))
    incomplete = _args(eval_dir, mode="gated", sequence_id="sequence-0")
    with pytest.raises(ValueError, match="must be provided together"):
        run_analysis(incomplete)

    first = _sample_arrays(sequence="same", frame=3, force=True)
    second = _sample_arrays(sequence="same", frame=3, force=True)
    second["split_group"] = np.asarray(["different-group"])
    merged = {
        name: np.concatenate((first[name], second[name]), axis=0)
        for name in first if np.asarray(first[name]).ndim > 0
    }
    with pytest.raises(ValueError, match="ambiguous"):
        select_single_sample_index(merged, sequence_id="same", current_frame=3)


def test_warmup_single_sample_outputs_force_only(tmp_path_factory):
    root = tmp_path_factory.mktemp("w")
    eval_dir = _write_run(root, force=True, bridge="direct", ranks=1)
    metadata_path = next((eval_dir / "eval").glob("*.json"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["training_stage"] = "force_warmup"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    report = run_analysis(_args(
        eval_dir,
        mode="auto",
        output_dir=root / "o",
        sequence_id="sequence-0",
        current_frame=0,
        split_group="group-sequence-0",
    ))

    assert report["mode"] == "warmup"
    selected_dir = Path(report["single_sample"]["output_dir"])
    assert (selected_dir / "force_finger_metrics.png").exists()
    assert not (selected_dir / "action_group_metrics.png").exists()
    assert all(
        row["domain"] == "force" for row in report["single_sample"]["summary_metrics"]
    )
