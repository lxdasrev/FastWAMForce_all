"""Analyze one OpenTouch offline-evaluation run and render PNG/CSV/JSON reports.

The script is intentionally model-free: it consumes ``metrics.json`` and the
rank-local ``opentouch_generation_*.npz`` files written by
``scripts/evaluate_opentouch.py``.  It therefore runs on CPU and supports
outputs produced with tactile bootstrap/ablations disabled.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ACTION_NAMES = ("dx", "dy", "dz", "drx", "dry", "drz", "gripper_target")
ACTION_GROUPS = {
    "translation": (0, 1, 2),
    "rotation": (3, 4, 5),
    "gripper": (6,),
}
ACTION_UNITS = {
    "translation": "palm_width",
    "rotation": "radian",
    "gripper": "normalized_opening",
}
FORCE_NAMES = ("thumb", "index")
COLORS = ("#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2")
REPORT_PNG_NAMES = (
    "loss_overview.png",
    "action_group_metrics.png",
    "action_dimension_metrics.png",
    "action_horizon_metrics.png",
    "action_prediction_vs_gt.png",
    "action_error_distribution.png",
    "force_finger_metrics.png",
    "force_horizon_metrics.png",
    "force_prediction_vs_gt.png",
    "force_error_distribution.png",
)
SUMMARY_FIELDS = (
    "domain", "representation", "component", "metric", "value", "count", "unit",
    "ci95_low", "ci95_high",
)
HORIZON_FIELDS = (
    "domain", "representation", "component", "horizon_step", "metric", "value", "count", "unit",
)
SAMPLE_FIELDS = (
    "sequence_id", "current_frame", "split_group", "domain", "representation", "component",
    "metric", "value", "count", "unit",
)
AVAILABLE_SAMPLE_FIELDS = (
    "sequence_id", "current_frame", "split_group", "future_force_activity_score",
)
SINGLE_STEP_FIELDS = (
    "sequence_id", "current_frame", "split_group", "horizon_step", "domain",
    "representation", "component", "prediction", "ground_truth", "error",
    "absolute_error", "squared_error", "valid", "unit",
)
SINGLE_SAMPLE_PNG_NAMES = (
    "action_group_metrics.png",
    "action_dimension_metrics.png",
    "action_prediction_vs_gt.png",
    "action_absolute_error.png",
    "force_finger_metrics.png",
    "force_prediction_vs_gt.png",
    "force_absolute_error.png",
)


def _finite_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _read_json(path: Path, *, required: bool = True) -> dict:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"missing evaluation file: {path}")
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload


def _load_metadata(eval_dir: Path) -> dict:
    candidates = sorted((eval_dir / "eval").glob("opentouch_generation_step_*_rank_*.json"))
    if not candidates:
        candidates = sorted((eval_dir / "eval").glob("opentouch_eval_step_*.json"))
    return _read_json(candidates[0], required=False) if candidates else {}


def load_generation_outputs(eval_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, object], list[Path]]:
    paths = sorted((eval_dir / "eval").glob("opentouch_generation_step_*_rank_*.npz"))
    if not paths:
        raise FileNotFoundError(
            f"no opentouch_generation_step_*_rank_*.npz files under {eval_dir / 'eval'}"
        )
    chunks: dict[str, list[np.ndarray]] = defaultdict(list)
    scalars: dict[str, object] = {}
    fields: set[str] | None = None
    for path in paths:
        with np.load(path, allow_pickle=False) as payload:
            current = set(payload.files)
            if fields is None:
                fields = current
            elif current != fields:
                missing = sorted(fields - current)
                extra = sorted(current - fields)
                raise ValueError(f"rank NPZ fields differ for {path}: missing={missing}, extra={extra}")
            for name in payload.files:
                value = np.asarray(payload[name])
                if value.ndim == 0:
                    scalar = value.item()
                    if name in scalars and str(scalars[name]) != str(scalar):
                        raise ValueError(f"rank NPZ scalar mismatch for {name}: {scalars[name]!r} != {scalar!r}")
                    scalars[name] = scalar
                else:
                    chunks[name].append(value)
    merged = {name: np.concatenate(values, axis=0) for name, values in chunks.items()}
    required_ids = {"sequence_id", "current_frame", "split_group"}
    missing_ids = sorted(required_ids - set(merged))
    if missing_ids:
        raise ValueError(f"generation outputs are missing identifiers: {missing_ids}")
    sample_count = len(merged["sequence_id"])
    for name, value in merged.items():
        if len(value) != sample_count:
            raise ValueError(f"field {name} has {len(value)} samples, expected {sample_count}")
    seen: set[tuple[str, int, str]] = set()
    for sequence, frame, group in zip(
        merged["sequence_id"], merged["current_frame"], merged["split_group"]
    ):
        key = (str(sequence), int(frame), str(group))
        if key in seen:
            raise ValueError(f"duplicate evaluation sample across rank files: {key}")
        seen.add(key)
    return merged, scalars, paths


def _has_action(arrays: dict[str, np.ndarray]) -> bool:
    return all(name in arrays for name in (
        "action_pred_normalized", "action_gt_normalized", "action_pred_canonical",
        "action_gt_canonical", "action_valid",
    ))


def _has_force(arrays: dict[str, np.ndarray]) -> bool:
    return all(name in arrays for name in (
        "force_pred_normalized", "force_gt_normalized", "force_pred_relative_pressure",
        "force_gt_relative_pressure", "effective_force_valid",
    ))


def resolve_mode(requested: str, arrays: dict[str, np.ndarray], scalars: dict, metadata: dict) -> str:
    action_available = _has_action(arrays)
    force_available = _has_force(arrays)
    recorded_bridge = str(
        metadata.get("force_bridge_mode", scalars.get("force_bridge_mode", "none"))
    ).lower()
    stage = str(metadata.get("training_stage", "joint")).lower()
    if requested == "auto":
        if stage == "force_warmup":
            mode = "warmup"
        elif not force_available:
            mode = "noforce"
        elif recorded_bridge in {"gated", "direct"}:
            mode = recorded_bridge
        else:
            raise ValueError("cannot infer Force bridge mode; pass --mode gated or --mode direct")
    else:
        mode = requested
    if mode in {"gated", "direct"}:
        if not action_available or not force_available:
            raise ValueError(f"mode={mode} requires both Action and Force prediction fields")
        if recorded_bridge in {"gated", "direct"} and recorded_bridge != mode:
            raise ValueError(f"requested mode={mode}, but evaluation metadata records {recorded_bridge}")
    elif mode == "noforce":
        if not action_available:
            raise ValueError("mode=noforce requires Action prediction fields")
        if force_available:
            raise ValueError("mode=noforce was requested, but Force prediction fields are present")
    elif mode == "warmup":
        if not force_available:
            raise ValueError("mode=warmup requires Force prediction fields")
    else:
        raise ValueError(f"unsupported mode: {mode}")
    return mode


def _stable_seed(seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{seed}:{label}".encode("utf-8")).digest()
    return (seed + int.from_bytes(digest[:8], "little")) % (2**63 - 1)


def error_statistics(
    error: np.ndarray,
    valid: np.ndarray,
    group_ids: np.ndarray,
    *,
    bootstrap_samples: int,
    seed: int,
    label: str,
) -> dict[str, float | int | None]:
    error = np.asarray(error, dtype=np.float64)
    valid = np.broadcast_to(np.asarray(valid, dtype=bool), error.shape)
    finite = np.isfinite(error)
    dropped_nonfinite = int(np.count_nonzero(valid & ~finite))
    mask = valid & finite
    count = int(mask.sum())
    if count == 0:
        return {
            "mae": None, "rmse": None, "count": 0, "dropped_nonfinite": dropped_nonfinite,
            "mae_ci95_low": None, "mae_ci95_high": None,
            "rmse_ci95_low": None, "rmse_ci95_high": None,
        }
    abs_sum = float(np.abs(error)[mask].sum())
    sq_sum = float(np.square(error)[mask].sum())
    result: dict[str, float | int | None] = {
        "mae": abs_sum / count,
        "rmse": math.sqrt(sq_sum / count),
        "count": count,
        "dropped_nonfinite": dropped_nonfinite,
        "mae_ci95_low": None, "mae_ci95_high": None,
        "rmse_ci95_low": None, "rmse_ci95_high": None,
    }
    if bootstrap_samples <= 0:
        return result
    groups = np.asarray(group_ids).astype(str)
    if error.shape[0] != len(groups):
        raise ValueError(f"bootstrap sample axis mismatch for {label}")
    unique = np.unique(groups)
    group_abs, group_sq, group_count = [], [], []
    for group in unique:
        selected = groups == group
        group_mask = mask[selected]
        group_error = error[selected]
        group_abs.append(float(np.abs(group_error)[group_mask].sum()))
        group_sq.append(float(np.square(group_error)[group_mask].sum()))
        group_count.append(int(group_mask.sum()))
    group_abs = np.asarray(group_abs, dtype=np.float64)
    group_sq = np.asarray(group_sq, dtype=np.float64)
    group_count = np.asarray(group_count, dtype=np.float64)
    usable = group_count > 0
    group_abs, group_sq, group_count = group_abs[usable], group_sq[usable], group_count[usable]
    if not len(group_count):
        return result
    rng = np.random.default_rng(_stable_seed(seed, label))
    draws = rng.integers(0, len(group_count), size=(bootstrap_samples, len(group_count)))
    draw_count = group_count[draws].sum(axis=1)
    draw_mae = group_abs[draws].sum(axis=1) / draw_count
    draw_rmse = np.sqrt(group_sq[draws].sum(axis=1) / draw_count)
    result["mae_ci95_low"], result["mae_ci95_high"] = (
        float(value) for value in np.quantile(draw_mae, [0.025, 0.975])
    )
    result["rmse_ci95_low"], result["rmse_ci95_high"] = (
        float(value) for value in np.quantile(draw_rmse, [0.025, 0.975])
    )
    return result


def _append_summary(
    rows: list[dict], *, domain: str, representation: str, component: str,
    unit: str, stats: dict,
) -> None:
    for metric in ("mae", "rmse"):
        rows.append({
            "domain": domain,
            "representation": representation,
            "component": component,
            "metric": metric,
            "value": stats[metric],
            "count": stats["count"],
            "unit": unit,
            "ci95_low": stats[f"{metric}_ci95_low"],
            "ci95_high": stats[f"{metric}_ci95_high"],
        })


def _simple_stats(error: np.ndarray, valid: np.ndarray) -> tuple[float | None, float | None, int]:
    error = np.asarray(error, dtype=np.float64)
    mask = np.broadcast_to(np.asarray(valid, dtype=bool), error.shape) & np.isfinite(error)
    count = int(mask.sum())
    if not count:
        return None, None, 0
    values = error[mask]
    return float(np.abs(values).mean()), float(np.sqrt(np.square(values).mean())), count


def analyze_action(
    arrays: dict[str, np.ndarray], groups: np.ndarray, *, bootstrap_samples: int, seed: int,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    summary_rows: list[dict] = []
    horizon_rows: list[dict] = []
    sample_rows: list[dict] = []
    plot_data: dict = {}
    action_valid = np.asarray(arrays["action_valid"], dtype=bool)
    if action_valid.ndim != 2:
        raise ValueError(f"action_valid must be [N,T], got {action_valid.shape}")
    identifiers = zip(arrays["sequence_id"], arrays["current_frame"], arrays["split_group"])
    id_rows = [(str(s), int(f), str(g)) for s, f, g in identifiers]
    representations = {
        "normalized": (
            arrays["action_pred_normalized"], arrays["action_gt_normalized"],
        ),
        "canonical": (
            arrays["action_pred_canonical"], arrays["action_gt_canonical"],
        ),
    }
    for representation, (pred, target) in representations.items():
        pred = np.asarray(pred, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if pred.shape != target.shape or pred.ndim != 3 or pred.shape[-1] != 7:
            raise ValueError(f"Action {representation} arrays must be identical [N,T,7]")
        if pred.shape[:2] != action_valid.shape:
            raise ValueError(f"Action mask shape {action_valid.shape} does not match {pred.shape}")
        error = pred - target
        for component, dimensions in ACTION_GROUPS.items():
            unit = "normalized" if representation == "normalized" else ACTION_UNITS[component]
            component_error = error[..., list(dimensions)]
            component_valid = np.broadcast_to(action_valid[..., None], component_error.shape)
            stats = error_statistics(
                component_error, component_valid, groups,
                bootstrap_samples=bootstrap_samples, seed=seed,
                label=f"action:{representation}:{component}",
            )
            _append_summary(
                summary_rows, domain="action", representation=representation,
                component=component, unit=unit, stats=stats,
            )
            if representation == "canonical":
                for sample_index, identifiers in enumerate(id_rows):
                    mae, rmse, count = _simple_stats(
                        component_error[sample_index], component_valid[sample_index]
                    )
                    for metric, value in (("mae", mae), ("rmse", rmse)):
                        sample_rows.append({
                            "sequence_id": identifiers[0], "current_frame": identifiers[1],
                            "split_group": identifiers[2], "domain": "action",
                            "representation": representation, "component": component,
                            "metric": metric, "value": value, "count": count, "unit": unit,
                        })
                for step in range(pred.shape[1]):
                    mae, rmse, count = _simple_stats(
                        component_error[:, step], component_valid[:, step]
                    )
                    for metric, value in (("mae", mae), ("rmse", rmse)):
                        horizon_rows.append({
                            "domain": "action", "representation": representation,
                            "component": component, "horizon_step": step + 1,
                            "metric": metric, "value": value, "count": count, "unit": unit,
                        })
        for dim, name in enumerate(ACTION_NAMES):
            component = name
            if representation == "normalized":
                unit = "normalized"
            elif dim < 3:
                unit = ACTION_UNITS["translation"]
            elif dim < 6:
                unit = ACTION_UNITS["rotation"]
            else:
                unit = ACTION_UNITS["gripper"]
            stats = error_statistics(
                error[..., dim], action_valid, groups,
                bootstrap_samples=bootstrap_samples, seed=seed,
                label=f"action:{representation}:{component}",
            )
            _append_summary(
                summary_rows, domain="action", representation=representation,
                component=component, unit=unit, stats=stats,
            )
        if representation == "canonical":
            plot_data = {
                "pred": pred, "target": target, "valid": action_valid, "error": error,
            }
    return summary_rows, horizon_rows, sample_rows, plot_data


def analyze_force(
    arrays: dict[str, np.ndarray], groups: np.ndarray, *, bootstrap_samples: int, seed: int,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    summary_rows: list[dict] = []
    horizon_rows: list[dict] = []
    sample_rows: list[dict] = []
    valid = np.asarray(arrays["effective_force_valid"], dtype=bool)
    if valid.ndim != 3 or valid.shape[-1] != 2:
        raise ValueError(f"effective_force_valid must be [N,T,2], got {valid.shape}")
    id_rows = [
        (str(s), int(f), str(g))
        for s, f, g in zip(arrays["sequence_id"], arrays["current_frame"], arrays["split_group"])
    ]
    representations = {
        "normalized": (
            arrays["force_pred_normalized"], arrays["force_gt_normalized"], "normalized",
        ),
        "relative_pressure": (
            arrays["force_pred_relative_pressure"], arrays["force_gt_relative_pressure"],
            "relative_adc_3072_minus_adc",
        ),
    }
    plot_data: dict = {}
    for representation, (pred, target, unit) in representations.items():
        pred = np.asarray(pred, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if pred.shape != target.shape or pred.shape != valid.shape:
            raise ValueError(f"Force {representation} arrays and mask must have identical [N,T,2] shapes")
        error = pred - target
        for finger, name in enumerate(FORCE_NAMES):
            stats = error_statistics(
                error[..., finger], valid[..., finger], groups,
                bootstrap_samples=bootstrap_samples, seed=seed,
                label=f"force:{representation}:{name}",
            )
            _append_summary(
                summary_rows, domain="force", representation=representation,
                component=name, unit=unit, stats=stats,
            )
            if representation == "relative_pressure":
                for sample_index, identifiers in enumerate(id_rows):
                    mae, rmse, count = _simple_stats(
                        error[sample_index, :, finger], valid[sample_index, :, finger]
                    )
                    for metric, value in (("mae", mae), ("rmse", rmse)):
                        sample_rows.append({
                            "sequence_id": identifiers[0], "current_frame": identifiers[1],
                            "split_group": identifiers[2], "domain": "force",
                            "representation": representation, "component": name,
                            "metric": metric, "value": value, "count": count, "unit": unit,
                        })
                for step in range(pred.shape[1]):
                    mae, rmse, count = _simple_stats(
                        error[:, step, finger], valid[:, step, finger]
                    )
                    for metric, value in (("mae", mae), ("rmse", rmse)):
                        horizon_rows.append({
                            "domain": "force", "representation": representation,
                            "component": name, "horizon_step": step + 1,
                            "metric": metric, "value": value, "count": count, "unit": unit,
                        })
        if representation == "relative_pressure":
            plot_data = {"pred": pred, "target": target, "valid": valid, "error": error}
    return summary_rows, horizon_rows, sample_rows, plot_data


def _masked_mean(values: np.ndarray, valid: np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    mask = np.broadcast_to(np.asarray(valid, dtype=bool), values.shape) & np.isfinite(values)
    numerator = np.where(mask, values, 0.0).sum(axis=axis)
    denominator = mask.sum(axis=axis)
    return np.divide(
        numerator, denominator, out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 0,
    )


def _write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def available_sample_rows(arrays: dict[str, np.ndarray]) -> list[dict]:
    sample_count = len(arrays["sequence_id"])
    activity = arrays.get("future_force_activity_score")
    rows = []
    for index in range(sample_count):
        score = None
        if activity is not None:
            score = _finite_float(np.asarray(activity)[index])
        rows.append({
            "sequence_id": str(arrays["sequence_id"][index]),
            "current_frame": int(arrays["current_frame"][index]),
            "split_group": str(arrays["split_group"][index]),
            "future_force_activity_score": score,
        })
    return rows


def select_single_sample_index(
    arrays: dict[str, np.ndarray], *, sequence_id: str, current_frame: int,
    split_group: str | None = None,
) -> int:
    sequences = np.asarray(arrays["sequence_id"]).astype(str)
    frames = np.asarray(arrays["current_frame"], dtype=np.int64)
    groups = np.asarray(arrays["split_group"]).astype(str)
    selected = (sequences == str(sequence_id)) & (frames == int(current_frame))
    if split_group is not None:
        selected &= groups == str(split_group)
    matches = np.flatnonzero(selected)
    identity = f"sequence_id={sequence_id!r} current_frame={int(current_frame)}"
    if split_group is not None:
        identity += f" split_group={split_group!r}"
    if len(matches) == 0:
        same_sequence = np.flatnonzero(sequences == str(sequence_id))[:8]
        nearby = [
            {
                "current_frame": int(frames[index]),
                "split_group": str(groups[index]),
            }
            for index in same_sequence
        ]
        raise ValueError(
            f"single sample not found: {identity}. "
            f"Available entries for this sequence (up to 8): {nearby}"
        )
    if len(matches) > 1:
        matched_groups = sorted({str(groups[index]) for index in matches})
        raise ValueError(
            f"single sample identity is ambiguous: {identity}; matching split_groups={matched_groups}. "
            "Pass --single-sample-split-group."
        )
    return int(matches[0])


def _slice_sample_arrays(arrays: dict[str, np.ndarray], index: int) -> dict[str, np.ndarray]:
    sample_count = len(arrays["sequence_id"])
    result = {}
    for name, value in arrays.items():
        array = np.asarray(value)
        if array.ndim == 0 or len(array) != sample_count:
            raise ValueError(f"cannot slice sample field {name} with shape {array.shape}")
        result[name] = array[index:index + 1]
    return result


def _sample_key_hash(sequence_id: str, current_frame: int, split_group: str) -> str:
    canonical = json.dumps(
        {
            "sequence_id": str(sequence_id),
            "current_frame": int(current_frame),
            "split_group": str(split_group),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _safe_sample_directory(sequence_id: str, current_frame: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(sequence_id)).strip("._-") or "sequence"
    if len(cleaned) > 72:
        suffix = hashlib.sha256(str(sequence_id).encode("utf-8")).hexdigest()[:10]
        cleaned = f"{cleaned[:61]}_{suffix}"
    return f"{cleaned}_frame_{int(current_frame)}"


def _with_mse_rows(rows: Sequence[dict]) -> list[dict]:
    result = [dict(row) for row in rows]
    for row in rows:
        if row.get("metric") != "rmse" or row.get("value") is None:
            continue
        mse = dict(row)
        mse["metric"] = "mse"
        mse["value"] = float(row["value"]) ** 2
        mse["ci95_low"] = None
        mse["ci95_high"] = None
        result.append(mse)
    return result


def _step_value_row(
    *, identity: dict, step: int, domain: str, representation: str, component: str,
    prediction: float, target: float, valid: bool, unit: str,
) -> dict:
    finite = math.isfinite(float(prediction)) and math.isfinite(float(target))
    effective_valid = bool(valid and finite)
    error = float(prediction) - float(target) if effective_valid else None
    return {
        **identity,
        "horizon_step": int(step),
        "domain": domain,
        "representation": representation,
        "component": component,
        "prediction": float(prediction) if effective_valid else None,
        "ground_truth": float(target) if effective_valid else None,
        "error": error,
        "absolute_error": abs(error) if error is not None else None,
        "squared_error": error * error if error is not None else None,
        "valid": effective_valid,
        "unit": unit,
    }


def single_sample_step_rows(
    arrays: dict[str, np.ndarray], *, include_action: bool, include_force: bool,
) -> list[dict]:
    identity = {
        "sequence_id": str(arrays["sequence_id"][0]),
        "current_frame": int(arrays["current_frame"][0]),
        "split_group": str(arrays["split_group"][0]),
    }
    rows: list[dict] = []
    if include_action:
        valid = np.asarray(arrays["action_valid"][0], dtype=bool)
        representations = {
            "normalized": (
                arrays["action_pred_normalized"][0], arrays["action_gt_normalized"][0],
            ),
            "canonical": (
                arrays["action_pred_canonical"][0], arrays["action_gt_canonical"][0],
            ),
        }
        for representation, (pred, target) in representations.items():
            for step in range(pred.shape[0]):
                for dim, component in enumerate(ACTION_NAMES):
                    if representation == "normalized":
                        unit = "normalized"
                    elif dim < 3:
                        unit = ACTION_UNITS["translation"]
                    elif dim < 6:
                        unit = ACTION_UNITS["rotation"]
                    else:
                        unit = ACTION_UNITS["gripper"]
                    rows.append(_step_value_row(
                        identity=identity, step=step + 1, domain="action",
                        representation=representation, component=component,
                        prediction=pred[step, dim], target=target[step, dim],
                        valid=valid[step], unit=unit,
                    ))
    if include_force:
        valid = np.asarray(arrays["effective_force_valid"][0], dtype=bool)
        representations = {
            "normalized": (
                arrays["force_pred_normalized"][0], arrays["force_gt_normalized"][0],
                "normalized",
            ),
            "relative_pressure": (
                arrays["force_pred_relative_pressure"][0],
                arrays["force_gt_relative_pressure"][0],
                "relative_adc_3072_minus_adc",
            ),
        }
        for representation, (pred, target, unit) in representations.items():
            for step in range(pred.shape[0]):
                for finger, component in enumerate(FORCE_NAMES):
                    rows.append(_step_value_row(
                        identity=identity, step=step + 1, domain="force",
                        representation=representation, component=component,
                        prediction=pred[step, finger], target=target[step, finger],
                        valid=valid[step, finger], unit=unit,
                    ))
    return rows


def _font(size: int = 16):
    candidates = (
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _format_value(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.3f}"
    return f"{value:.5f}"


def _new_figure(title: str, panel_count: int, width: int, panel_height: int = 330):
    height = 80 + max(panel_count, 1) * panel_height
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((25, 20), title, fill="#111827", font=_font(24))
    return image, draw, height


def render_bar_panels(path: Path, title: str, panels: Sequence[dict], *, width: int = 1800) -> None:
    image, draw, _ = _new_figure(title, len(panels), width)
    title_font, label_font, tick_font = _font(18), _font(14), _font(12)
    for panel_index, panel in enumerate(panels):
        top = 70 + panel_index * 330
        left, right, bottom = 100, width - 35, top + 265
        draw.text((left, top), panel["title"], fill="#111827", font=title_font)
        plot_top = top + 40
        categories = list(panel["categories"])
        series = panel["series"]
        finite_values = [float(v) for values in series.values() for v in values if _finite_float(v) is not None]
        ymax = max(finite_values, default=1.0)
        ymax = max(ymax * 1.15, 1e-12)
        draw.line((left, plot_top, left, bottom), fill="#374151", width=2)
        draw.line((left, bottom, right, bottom), fill="#374151", width=2)
        for grid in range(5):
            y = bottom - (bottom - plot_top) * grid / 4
            value = ymax * grid / 4
            draw.line((left, y, right, y), fill="#e5e7eb", width=1)
            draw.text((8, y - 8), _format_value(value), fill="#4b5563", font=tick_font)
        group_width = (right - left) / max(len(categories), 1)
        bar_width = group_width * 0.72 / max(len(series), 1)
        for series_index, (series_name, values) in enumerate(series.items()):
            color = COLORS[series_index % len(COLORS)]
            for category_index, raw_value in enumerate(values):
                value = _finite_float(raw_value)
                if value is None:
                    continue
                x0 = left + category_index * group_width + group_width * 0.14 + series_index * bar_width
                x1 = x0 + bar_width * 0.88
                y0 = bottom - (value / ymax) * (bottom - plot_top)
                draw.rectangle((x0, y0, x1, bottom), fill=color)
                draw.text((x0, max(plot_top, y0 - 16)), _format_value(value), fill=color, font=tick_font)
            legend_x = left + series_index * 190
            draw.rectangle((legend_x, top + 14, legend_x + 14, top + 28), fill=color)
            draw.text((legend_x + 20, top + 12), series_name, fill="#374151", font=label_font)
        for index, category in enumerate(categories):
            x = left + (index + 0.5) * group_width
            draw.text((x - 45, bottom + 8), str(category), fill="#374151", font=label_font)
        draw.text((right - 160, plot_top + 4), str(panel.get("unit", "")), fill="#6b7280", font=tick_font)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def render_line_panels(path: Path, title: str, panels: Sequence[dict], *, width: int = 1800) -> None:
    image, draw, _ = _new_figure(title, len(panels), width)
    title_font, label_font, tick_font = _font(18), _font(14), _font(12)
    for panel_index, panel in enumerate(panels):
        top = 70 + panel_index * 330
        left, right, bottom = 100, width - 35, top + 265
        plot_top = top + 40
        draw.text((left, top), panel["title"], fill="#111827", font=title_font)
        series = panel["series"]
        finite_values = [float(v) for values in series.values() for v in values if _finite_float(v) is not None]
        ymin = min(finite_values, default=0.0)
        ymax = max(finite_values, default=1.0)
        if ymin >= 0:
            ymin = 0.0
        if math.isclose(ymin, ymax):
            ymax = ymin + 1.0
        padding = (ymax - ymin) * 0.08
        ymax += padding
        draw.line((left, plot_top, left, bottom), fill="#374151", width=2)
        draw.line((left, bottom, right, bottom), fill="#374151", width=2)
        for grid in range(5):
            y = bottom - (bottom - plot_top) * grid / 4
            value = ymin + (ymax - ymin) * grid / 4
            draw.line((left, y, right, y), fill="#e5e7eb", width=1)
            draw.text((8, y - 8), _format_value(value), fill="#4b5563", font=tick_font)
        max_points = max((len(values) for values in series.values()), default=1)
        for series_index, (series_name, values) in enumerate(series.items()):
            color = COLORS[series_index % len(COLORS)]
            points, previous = [], None
            for point_index, raw_value in enumerate(values):
                value = _finite_float(raw_value)
                if value is None:
                    previous = None
                    continue
                x = left + point_index * (right - left) / max(max_points - 1, 1)
                y = bottom - (value - ymin) / (ymax - ymin) * (bottom - plot_top)
                current = (x, y)
                if previous is not None:
                    draw.line((*previous, *current), fill=color, width=3)
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
                previous = current
                points.append(current)
            legend_x = left + series_index * 220
            draw.line((legend_x, top + 21, legend_x + 22, top + 21), fill=color, width=4)
            draw.text((legend_x + 28, top + 12), series_name, fill="#374151", font=label_font)
        draw.text((left, bottom + 8), "1", fill="#374151", font=tick_font)
        draw.text((right - 25, bottom + 8), str(max_points), fill="#374151", font=tick_font)
        draw.text((right - 160, plot_top + 4), str(panel.get("unit", "")), fill="#6b7280", font=tick_font)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def render_box_plot(path: Path, title: str, datasets: dict[str, Sequence[float]], *, width: int = 1800) -> None:
    image, draw, _ = _new_figure(title, 1, width)
    left, right, top, bottom = 100, width - 35, 120, 345
    cleaned = {
        name: np.asarray([value for value in values if _finite_float(value) is not None], dtype=np.float64)
        for name, values in datasets.items()
    }
    all_values = np.concatenate([values for values in cleaned.values() if len(values)]) if any(
        len(values) for values in cleaned.values()
    ) else np.asarray([0.0, 1.0])
    ymin, ymax = min(0.0, float(all_values.min())), float(all_values.max())
    if math.isclose(ymin, ymax):
        ymax = ymin + 1.0
    ymax += (ymax - ymin) * 0.08
    draw.line((left, top, left, bottom), fill="#374151", width=2)
    draw.line((left, bottom, right, bottom), fill="#374151", width=2)
    names = list(cleaned)
    group_width = (right - left) / max(len(names), 1)

    def py(value):
        return bottom - (value - ymin) / (ymax - ymin) * (bottom - top)

    for index, name in enumerate(names):
        values = cleaned[name]
        x = left + (index + 0.5) * group_width
        if len(values):
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            low, high = np.quantile(values, [0.05, 0.95])
            draw.line((x, py(low), x, py(high)), fill=COLORS[index % len(COLORS)], width=3)
            draw.rectangle(
                (x - group_width * 0.18, py(q3), x + group_width * 0.18, py(q1)),
                outline=COLORS[index % len(COLORS)], width=3,
            )
            draw.line(
                (x - group_width * 0.18, py(median), x + group_width * 0.18, py(median)),
                fill=COLORS[index % len(COLORS)], width=3,
            )
        draw.text((x - 55, bottom + 10), name, fill="#374151", font=_font(14))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _summary_value(rows: Sequence[dict], domain: str, representation: str, component: str, metric: str):
    for row in rows:
        if (
            row["domain"] == domain and row["representation"] == representation
            and row["component"] == component and row["metric"] == metric
        ):
            return row["value"]
    return None


def _horizon_values(rows: Sequence[dict], domain: str, component: str, metric: str) -> list:
    selected = [
        row for row in rows
        if row["domain"] == domain and row["component"] == component and row["metric"] == metric
    ]
    return [row["value"] for row in sorted(selected, key=lambda item: item["horizon_step"])]


def render_reports(
    output_dir: Path, metrics: dict, summary_rows: list[dict], horizon_rows: list[dict],
    sample_rows: list[dict], action_plot: dict | None, force_plot: dict | None,
    *, image_width: int,
) -> list[str]:
    created: list[str] = []
    loss_names = (
        ("total", "val_loss"), ("video", "val_loss_video"), ("action", "val_loss_action"),
        ("force", "val_force_loss"), ("raw_force", "val_raw_force_loss"),
        ("weighted_force", "val_scheduler_weighted_force_loss"),
    )
    loss_categories, loss_values = [], []
    for label, key in loss_names:
        value = _finite_float(metrics.get(key))
        if value is not None:
            loss_categories.append(label)
            loss_values.append(value)
    if loss_values:
        path = output_dir / "loss_overview.png"
        render_bar_panels(path, "OpenTouch test loss overview", [{
            "title": "Aggregate evaluation losses", "categories": loss_categories,
            "series": {"loss": loss_values}, "unit": "loss",
        }], width=image_width)
        created.append(path.name)

    if action_plot:
        group_panels = []
        for component in ACTION_GROUPS:
            group_panels.append({
                "title": component,
                "categories": [component],
                "series": {
                    "MAE": [_summary_value(summary_rows, "action", "canonical", component, "mae")],
                    "RMSE": [_summary_value(summary_rows, "action", "canonical", component, "rmse")],
                },
                "unit": ACTION_UNITS[component],
            })
        path = output_dir / "action_group_metrics.png"
        render_bar_panels(path, "Action canonical error by semantic group", group_panels, width=image_width)
        created.append(path.name)

        dim_panels = []
        for title, dimensions, unit in (
            ("Translation dimensions", ACTION_NAMES[:3], ACTION_UNITS["translation"]),
            ("Rotation dimensions", ACTION_NAMES[3:6], ACTION_UNITS["rotation"]),
            ("Gripper dimension", ACTION_NAMES[6:], ACTION_UNITS["gripper"]),
        ):
            dim_panels.append({
                "title": title, "categories": dimensions,
                "series": {
                    "MAE": [_summary_value(summary_rows, "action", "canonical", d, "mae") for d in dimensions],
                    "RMSE": [_summary_value(summary_rows, "action", "canonical", d, "rmse") for d in dimensions],
                }, "unit": unit,
            })
        path = output_dir / "action_dimension_metrics.png"
        render_bar_panels(path, "Action seven-dimensional MAE/RMSE", dim_panels, width=image_width)
        created.append(path.name)

        horizon_panels = [{
            "title": component,
            "series": {
                "MAE": _horizon_values(horizon_rows, "action", component, "mae"),
                "RMSE": _horizon_values(horizon_rows, "action", component, "rmse"),
            }, "unit": ACTION_UNITS[component],
        } for component in ACTION_GROUPS]
        path = output_dir / "action_horizon_metrics.png"
        render_line_panels(path, "Action error over the 32-step horizon", horizon_panels, width=image_width)
        created.append(path.name)

        prediction_panels = []
        pred, target, valid = action_plot["pred"], action_plot["target"], action_plot["valid"]
        for dim, name in enumerate(ACTION_NAMES):
            unit = ACTION_UNITS["translation" if dim < 3 else "rotation" if dim < 6 else "gripper"]
            prediction_panels.append({
                "title": name,
                "series": {
                    "prediction mean": _masked_mean(pred[..., dim], valid).tolist(),
                    "ground truth mean": _masked_mean(target[..., dim], valid).tolist(),
                }, "unit": unit,
            })
        path = output_dir / "action_prediction_vs_gt.png"
        render_line_panels(path, "Action prediction versus ground truth", prediction_panels, width=image_width)
        created.append(path.name)

        action_distribution = {
            component: [
                row["value"] for row in sample_rows
                if row["domain"] == "action" and row["component"] == component
                and row["metric"] == "rmse" and row["value"] is not None
            ] for component in ACTION_GROUPS
        }
        path = output_dir / "action_error_distribution.png"
        render_box_plot(path, "Per-sample Action RMSE distribution (5th-95th whiskers)", action_distribution, width=image_width)
        created.append(path.name)

    if force_plot:
        path = output_dir / "force_finger_metrics.png"
        render_bar_panels(path, "Force error by finger", [{
            "title": "relative_pressure_3072_minus_adc",
            "categories": FORCE_NAMES,
            "series": {
                "MAE": [_summary_value(summary_rows, "force", "relative_pressure", f, "mae") for f in FORCE_NAMES],
                "RMSE": [_summary_value(summary_rows, "force", "relative_pressure", f, "rmse") for f in FORCE_NAMES],
            }, "unit": "relative_adc_3072_minus_adc",
        }], width=image_width)
        created.append(path.name)

        horizon_panels = [{
            "title": finger,
            "series": {
                "MAE": _horizon_values(horizon_rows, "force", finger, "mae"),
                "RMSE": _horizon_values(horizon_rows, "force", finger, "rmse"),
            }, "unit": "relative_adc_3072_minus_adc",
        } for finger in FORCE_NAMES]
        path = output_dir / "force_horizon_metrics.png"
        render_line_panels(path, "Force error over the 32-step horizon", horizon_panels, width=image_width)
        created.append(path.name)

        pred, target, valid = force_plot["pred"], force_plot["target"], force_plot["valid"]
        prediction_panels = [{
            "title": finger,
            "series": {
                "prediction mean": _masked_mean(pred[..., index], valid[..., index]).tolist(),
                "ground truth mean": _masked_mean(target[..., index], valid[..., index]).tolist(),
            }, "unit": "relative_adc_3072_minus_adc",
        } for index, finger in enumerate(FORCE_NAMES)]
        path = output_dir / "force_prediction_vs_gt.png"
        render_line_panels(path, "Force prediction versus ground truth", prediction_panels, width=image_width)
        created.append(path.name)

        force_distribution = {
            finger: [
                row["value"] for row in sample_rows
                if row["domain"] == "force" and row["component"] == finger
                and row["metric"] == "rmse" and row["value"] is not None
            ] for finger in FORCE_NAMES
        }
        path = output_dir / "force_error_distribution.png"
        render_box_plot(path, "Per-sample Force RMSE distribution (5th-95th whiskers)", force_distribution, width=image_width)
        created.append(path.name)
    return created


def _ablation_rows(arrays: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for field, values in arrays.items():
        if not field.endswith("_action_mse"):
            continue
        finite = np.asarray(values, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if not len(finite):
            continue
        rows.append({
            "domain": "action_ablation", "representation": "normalized",
            "component": field.removesuffix("_action_mse"), "metric": "mse",
            "value": float(finite.mean()), "count": int(len(finite)), "unit": "normalized",
            "ci95_low": None, "ci95_high": None,
        })
    return rows


def _masked_single_series(values: np.ndarray, valid: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    mask = np.broadcast_to(np.asarray(valid, dtype=bool), values.shape) & np.isfinite(values)
    return np.where(mask, values, np.nan).tolist()


def render_single_sample_reports(
    output_dir: Path, summary_rows: list[dict], action_plot: dict | None,
    force_plot: dict | None, *, image_width: int,
) -> list[str]:
    for name in SINGLE_SAMPLE_PNG_NAMES:
        path = output_dir / name
        if path.exists():
            path.unlink()
    created: list[str] = []
    if action_plot:
        group_panels = []
        for component in ACTION_GROUPS:
            group_panels.append({
                "title": component,
                "categories": [component],
                "series": {
                    "MAE": [_summary_value(summary_rows, "action", "canonical", component, "mae")],
                    "RMSE": [_summary_value(summary_rows, "action", "canonical", component, "rmse")],
                },
                "unit": ACTION_UNITS[component],
            })
        path = output_dir / "action_group_metrics.png"
        render_bar_panels(path, "Selected-sample Action error by semantic group", group_panels, width=image_width)
        created.append(path.name)

        dimension_panels = []
        for title, dimensions, unit in (
            ("Translation dimensions", ACTION_NAMES[:3], ACTION_UNITS["translation"]),
            ("Rotation dimensions", ACTION_NAMES[3:6], ACTION_UNITS["rotation"]),
            ("Gripper dimension", ACTION_NAMES[6:], ACTION_UNITS["gripper"]),
        ):
            dimension_panels.append({
                "title": title,
                "categories": dimensions,
                "series": {
                    "MAE": [_summary_value(summary_rows, "action", "canonical", name, "mae") for name in dimensions],
                    "RMSE": [_summary_value(summary_rows, "action", "canonical", name, "rmse") for name in dimensions],
                },
                "unit": unit,
            })
        path = output_dir / "action_dimension_metrics.png"
        render_bar_panels(path, "Selected-sample Action seven-dimensional MAE/RMSE", dimension_panels, width=image_width)
        created.append(path.name)

        pred = action_plot["pred"][0]
        target = action_plot["target"][0]
        valid = action_plot["valid"][0]
        prediction_panels = []
        for dim, name in enumerate(ACTION_NAMES):
            unit = ACTION_UNITS["translation" if dim < 3 else "rotation" if dim < 6 else "gripper"]
            prediction_panels.append({
                "title": name,
                "series": {
                    "prediction": _masked_single_series(pred[:, dim], valid),
                    "ground truth": _masked_single_series(target[:, dim], valid),
                },
                "unit": unit,
            })
        path = output_dir / "action_prediction_vs_gt.png"
        render_line_panels(path, "Selected-sample Action prediction versus ground truth", prediction_panels, width=image_width)
        created.append(path.name)

        action_abs_error = np.abs(pred - target)
        error_panels = []
        for component, dimensions in ACTION_GROUPS.items():
            error_panels.append({
                "title": component,
                "series": {
                    ACTION_NAMES[dim]: _masked_single_series(action_abs_error[:, dim], valid)
                    for dim in dimensions
                },
                "unit": ACTION_UNITS[component],
            })
        path = output_dir / "action_absolute_error.png"
        render_line_panels(path, "Selected-sample Action absolute error", error_panels, width=image_width)
        created.append(path.name)

    if force_plot:
        path = output_dir / "force_finger_metrics.png"
        render_bar_panels(path, "Selected-sample Force error by finger", [{
            "title": "relative_pressure_3072_minus_adc",
            "categories": FORCE_NAMES,
            "series": {
                "MAE": [_summary_value(summary_rows, "force", "relative_pressure", name, "mae") for name in FORCE_NAMES],
                "RMSE": [_summary_value(summary_rows, "force", "relative_pressure", name, "rmse") for name in FORCE_NAMES],
            },
            "unit": "relative_adc_3072_minus_adc",
        }], width=image_width)
        created.append(path.name)

        pred = force_plot["pred"][0]
        target = force_plot["target"][0]
        valid = force_plot["valid"][0]
        prediction_panels = []
        error_panels = []
        for finger, name in enumerate(FORCE_NAMES):
            prediction_panels.append({
                "title": name,
                "series": {
                    "prediction": _masked_single_series(pred[:, finger], valid[:, finger]),
                    "ground truth": _masked_single_series(target[:, finger], valid[:, finger]),
                },
                "unit": "relative_adc_3072_minus_adc",
            })
            error_panels.append({
                "title": name,
                "series": {
                    "absolute error": _masked_single_series(
                        np.abs(pred[:, finger] - target[:, finger]), valid[:, finger]
                    ),
                },
                "unit": "relative_adc_3072_minus_adc",
            })
        path = output_dir / "force_prediction_vs_gt.png"
        render_line_panels(path, "Selected-sample Force prediction versus ground truth", prediction_panels, width=image_width)
        created.append(path.name)
        path = output_dir / "force_absolute_error.png"
        render_line_panels(path, "Selected-sample Force absolute error", error_panels, width=image_width)
        created.append(path.name)
    return created


def run_single_sample_analysis(
    arrays: dict[str, np.ndarray], *, index: int, mode: str, metadata: dict,
    scalars: dict, analysis_dir: Path, image_width: int,
) -> dict:
    selected = _slice_sample_arrays(arrays, index)
    sequence_id = str(selected["sequence_id"][0])
    current_frame = int(selected["current_frame"][0])
    split_group = str(selected["split_group"][0])
    sample_hash = _sample_key_hash(sequence_id, current_frame, split_group)
    output_dir = analysis_dir / "single_sample" / _safe_sample_directory(sequence_id, current_frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    include_action = mode != "warmup"
    include_force = mode != "noforce"
    summary_rows: list[dict] = []
    action_plot = force_plot = None
    sample_groups = np.asarray([split_group])
    if include_action:
        action_summary, _, _, action_plot = analyze_action(
            selected, sample_groups, bootstrap_samples=0, seed=0,
        )
        summary_rows.extend(action_summary)
    if include_force:
        force_summary, _, _, force_plot = analyze_force(
            selected, sample_groups, bootstrap_samples=0, seed=0,
        )
        summary_rows.extend(force_summary)
    summary_rows = _with_mse_rows(summary_rows)
    step_rows = single_sample_step_rows(
        selected, include_action=include_action, include_force=include_force,
    )
    selected_payload = {
        "sequence_id": sequence_id,
        "current_frame": current_frame,
        "split_group": split_group,
        "sample_key_hash": sample_hash,
        "mode": mode,
        "force_bridge_mode": metadata.get("force_bridge_mode", scalars.get("force_bridge_mode")),
        "training_stage": metadata.get("training_stage"),
        "force_history_frames": metadata.get("force_history_frames"),
        "future_force_activity_score": (
            _finite_float(selected["future_force_activity_score"][0])
            if "future_force_activity_score" in selected else None
        ),
    }
    (output_dir / "selected_sample.json").write_text(
        json.dumps(selected_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_csv(output_dir / "single_sample_summary.csv", summary_rows, SUMMARY_FIELDS)
    _write_csv(output_dir / "single_sample_steps.csv", step_rows, SINGLE_STEP_FIELDS)
    created = render_single_sample_reports(
        output_dir, summary_rows, action_plot, force_plot, image_width=image_width,
    )
    report = {
        **selected_payload,
        "output_dir": str(output_dir),
        "summary_metrics": summary_rows,
        "valid_action_steps": (
            int(np.asarray(selected["action_valid"], dtype=bool).sum()) if include_action else None
        ),
        "valid_force_elements": (
            int(np.asarray(selected["effective_force_valid"], dtype=bool).sum()) if include_force else None
        ),
        "created_pngs": created,
    }
    (output_dir / "single_sample_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def run_analysis(args: argparse.Namespace) -> dict:
    eval_dir = Path(args.eval_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else eval_dir / "analysis"
    single_sequence = getattr(args, "single_sample_sequence_id", None)
    single_frame = getattr(args, "single_sample_current_frame", None)
    single_group = getattr(args, "single_sample_split_group", None)
    if (single_sequence is None) != (single_frame is None):
        raise ValueError(
            "--single-sample-sequence-id and --single-sample-current-frame must be provided together"
        )
    if single_group is not None and single_sequence is None:
        raise ValueError(
            "--single-sample-split-group requires --single-sample-sequence-id and "
            "--single-sample-current-frame"
        )
    if args.statistics_bootstrap_samples < 0:
        raise ValueError("--statistics-bootstrap-samples must be >= 0")
    if args.image_width < 1000:
        raise ValueError("--image-width must be >= 1000")
    metrics = _read_json(eval_dir / "metrics.json")
    metadata = _load_metadata(eval_dir)
    arrays, scalars, npz_paths = load_generation_outputs(eval_dir)
    mode = resolve_mode(args.mode, arrays, scalars, metadata)
    groups = np.asarray(arrays["split_group"]).astype(str)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "available_samples.csv",
        available_sample_rows(arrays),
        AVAILABLE_SAMPLE_FIELDS,
    )
    summary_rows: list[dict] = []
    horizon_rows: list[dict] = []
    sample_rows: list[dict] = []
    action_plot = force_plot = None
    if mode != "warmup":
        action_summary, action_horizon, action_samples, action_plot = analyze_action(
            arrays, groups, bootstrap_samples=args.statistics_bootstrap_samples, seed=args.seed,
        )
        summary_rows.extend(action_summary)
        horizon_rows.extend(action_horizon)
        sample_rows.extend(action_samples)
    if mode != "noforce":
        force_summary, force_horizon, force_samples, force_plot = analyze_force(
            arrays, groups, bootstrap_samples=args.statistics_bootstrap_samples, seed=args.seed,
        )
        summary_rows.extend(force_summary)
        horizon_rows.extend(force_horizon)
        sample_rows.extend(force_samples)
    summary_rows.extend(_ablation_rows(arrays))
    # Avoid stale mode-specific figures when reusing an analysis directory
    # (for example, analyzing a no-Force run after a Force run).
    for name in REPORT_PNG_NAMES:
        path = output_dir / name
        if path.exists():
            path.unlink()
    _write_csv(output_dir / "summary_metrics.csv", summary_rows, SUMMARY_FIELDS)
    _write_csv(output_dir / "per_horizon_metrics.csv", horizon_rows, HORIZON_FIELDS)
    _write_csv(output_dir / "per_sample_metrics.csv", sample_rows, SAMPLE_FIELDS)
    created = render_reports(
        output_dir, metrics, summary_rows, horizon_rows, sample_rows,
        action_plot, force_plot, image_width=args.image_width,
    )
    single_sample_report = None
    if single_sequence is not None:
        single_index = select_single_sample_index(
            arrays,
            sequence_id=str(single_sequence),
            current_frame=int(single_frame),
            split_group=None if single_group is None else str(single_group),
        )
        single_sample_report = run_single_sample_analysis(
            arrays,
            index=single_index,
            mode=mode,
            metadata=metadata,
            scalars=scalars,
            analysis_dir=output_dir,
            image_width=args.image_width,
        )
    report = {
        "eval_dir": str(eval_dir),
        "mode": mode,
        "force_bridge_mode": metadata.get("force_bridge_mode", scalars.get("force_bridge_mode")),
        "training_stage": metadata.get("training_stage"),
        "force_history_frames": metadata.get("force_history_frames"),
        "run_bootstrap": metadata.get("run_bootstrap"),
        "statistics_bootstrap_samples": int(args.statistics_bootstrap_samples),
        "seed": int(args.seed),
        "num_samples": int(len(groups)),
        "num_split_groups": int(len(np.unique(groups))),
        "rank_npz_files": [str(path) for path in npz_paths],
        "metrics": metrics,
        "summary_metrics": summary_rows,
        "created_pngs": created,
        "single_sample": single_sample_report,
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Mode:                 {mode}")
    print(f"Samples/groups:       {len(groups)}/{len(np.unique(groups))}")
    print(f"Summary CSV:          {output_dir / 'summary_metrics.csv'}")
    print(f"Per-horizon CSV:      {output_dir / 'per_horizon_metrics.csv'}")
    print(f"Per-sample CSV:       {output_dir / 'per_sample_metrics.csv'}")
    print(f"Available samples:    {output_dir / 'available_samples.csv'}")
    print(f"JSON report:          {output_dir / 'analysis_summary.json'}")
    print(f"PNG figures:          {len(created)}")
    if single_sample_report is not None:
        print(f"Single-sample report: {single_sample_report['output_dir']}")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze one OpenTouch offline-evaluation directory.",
    )
    parser.add_argument("--eval-dir", required=True, help="Directory containing metrics.json and eval/*.npz")
    parser.add_argument("--output-dir", default=None, help="Defaults to <eval-dir>/analysis")
    parser.add_argument(
        "--mode", choices=("auto", "gated", "direct", "noforce", "warmup"), default="auto",
        help="Evaluation capability mode; auto infers it from metadata and NPZ fields.",
    )
    parser.add_argument(
        "--statistics-bootstrap-samples", type=int, default=1000,
        help="Group-bootstrap draws for single-model MAE/RMSE confidence intervals; 0 disables.",
    )
    parser.add_argument(
        "--single-sample-sequence-id", default=None,
        help="Exact sequence_id for an optional deterministic single-sample report.",
    )
    parser.add_argument(
        "--single-sample-current-frame", type=int, default=None,
        help="Exact current_frame paired with --single-sample-sequence-id.",
    )
    parser.add_argument(
        "--single-sample-split-group", default=None,
        help="Optional split_group disambiguator for the selected sample.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-width", type=int, default=1800)
    return parser.parse_args(argv)


def main() -> None:
    run_analysis(parse_args())


if __name__ == "__main__":
    main()
