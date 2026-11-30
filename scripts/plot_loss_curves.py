#!/usr/bin/env python3
"""Plot FastWAMForce training and OpenTouch validation loss histories.

The trainer writes one structured ``opentouch_eval_step_*.json`` file every
``eval_every`` steps.  This script turns those files into CSV histories and a
PNG without requiring matplotlib.  If a console log is available, it can also
extract the ``[train]`` records written every ``log_every`` steps.

Example:

    python scripts/plot_loss_curves.py \
        --output-dir /path/to/output_all/joint_h0_frozen_video \
        --train-log /path/to/output_all/joint_h0_frozen_video/training.log
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


EVAL_PATTERN = "opentouch_eval_step_*.json"
ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
STEP_FROM_NAME = re.compile(r"step_(\d+)")
TRAIN_HEADER = re.compile(
    r"(?:\[train\]\s*)?epoch=(?P<epoch>\d+)\s+"
    r"step=(?P<step>\d+)/(?P<max_steps>\d+)\s+"
    r"loss=(?P<loss>[-+0-9.eE]+)"
)
NUMBER_FIELD = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)=(?P<value>[-+0-9.eE]+)")

TRAIN_LOSS_METRICS = (
    "loss",
    "loss_video",
    "loss_action",
    "force_loss",
    "raw_force_loss",
    "scheduler_weighted_force_loss",
)
TRAIN_PREDICTION_METRICS = (
    "action_x0_mse",
    "force_x0_mse",
)
VAL_LOSS_METRICS = (
    "val_loss",
    "val_loss_video",
    "val_loss_action",
    "val_force_loss",
    "val_raw_force_loss",
    "val_scheduler_weighted_force_loss",
)
VAL_PREDICTION_METRICS = (
    "val_action_x0_mse",
    "val_force_x0_mse",
    "generation_action_mse_normalized",
    "generation_force_mse_normalized",
    "generation_translation_mse_canonical",
    "generation_rotation_mse_canonical",
    "generation_gripper_mae_canonical",
    "generation_force_mae_relative_pressure",
)

COLORS = (
    "#2563eb",
    "#dc2626",
    "#16a34a",
    "#9333ea",
    "#ea580c",
    "#0891b2",
    "#4f46e5",
    "#be123c",
)


def _finite_float(value) -> float | None:
    """Return a finite float, ignoring counters, strings and NaN values."""
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _step_from_path(path: Path) -> int:
    match = STEP_FROM_NAME.search(path.name)
    if match is None:
        raise ValueError(f"cannot obtain step from evaluation filename: {path}")
    return int(match.group(1))


def load_evaluation_history(eval_dir: Path) -> list[dict[str, float]]:
    """Load structured evaluation metrics, with one row per global step."""
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"evaluation directory does not exist: {eval_dir}")

    by_step: dict[int, dict[str, float]] = {}
    for path in sorted(eval_dir.glob(EVAL_PATTERN), key=_step_from_path):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"cannot read evaluation file {path}: {error}") from error
        metrics = payload.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError(f"evaluation file has no metrics object: {path}")
        step_value = payload.get("step", _step_from_path(path))
        try:
            step = int(step_value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid evaluation step in {path}: {step_value!r}") from error
        row: dict[str, float] = {"step": float(step)}
        for name, value in metrics.items():
            number = _finite_float(value)
            if number is not None:
                row[str(name)] = number
        by_step[step] = row
    return [by_step[step] for step in sorted(by_step)]


def load_training_history(log_path: Path) -> list[dict[str, float]]:
    """Extract the main-process ``[train]`` lines from a Hydra/tee log."""
    if not log_path.is_file():
        raise FileNotFoundError(f"training log does not exist: {log_path}")

    by_step: dict[int, dict[str, float]] = {}
    for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = ANSI_ESCAPE.sub("", raw_line)
        header = TRAIN_HEADER.search(line)
        if header is None:
            continue
        step = int(header.group("step"))
        row: dict[str, float] = {
            "step": float(step),
            "epoch": float(header.group("epoch")),
            "max_steps": float(header.group("max_steps")),
            "loss": float(header.group("loss")),
        }
        for field in NUMBER_FIELD.finditer(line[header.end():]):
            value = _finite_float(field.group("value"))
            if value is not None:
                row[field.group("name")] = value
        by_step[step] = row
    return [by_step[step] for step in sorted(by_step)]


def write_history_csv(rows: Sequence[dict[str, float]], path: Path) -> None:
    """Write a stable union of all metric columns."""
    if not rows:
        return
    fields = sorted({name for row in rows for name in row if name != "step"})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["step", *fields], extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            formatted = dict(row)
            formatted["step"] = int(row["step"])
            writer.writerow(formatted)


def _series(
    rows: Sequence[dict[str, float]],
    metric: str,
    *,
    smooth_window: int = 1,
) -> tuple[list[float], list[float]]:
    points = [
        (float(row["step"]), float(row[metric]))
        for row in rows
        if metric in row and math.isfinite(float(row[metric]))
    ]
    if not points:
        return [], []
    x = [point[0] for point in points]
    y = [point[1] for point in points]
    window = max(1, int(smooth_window))
    if window > 1:
        prefix = [0.0]
        for value in y:
            prefix.append(prefix[-1] + value)
        y = [
            (prefix[index + 1] - prefix[max(0, index + 1 - window)])
            / (index + 1 - max(0, index + 1 - window))
            for index in range(len(y))
        ]
    return x, y


def _available(rows: Sequence[dict[str, float]], metrics: Iterable[str]) -> list[str]:
    return [metric for metric in metrics if any(metric in row for row in rows)]


def _format_tick(value: float) -> str:
    absolute = abs(value)
    if absolute >= 10000 or (0 < absolute < 0.001):
        return f"{value:.2e}"
    if absolute >= 100:
        return f"{value:.0f}"
    if absolute >= 1:
        return f"{value:.2f}"
    return f"{value:.4f}"


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    title: str,
    rows: Sequence[dict[str, float]],
    metrics: Sequence[str],
    smooth_window: int,
    font: ImageFont.ImageFont,
) -> None:
    left, top, right, bottom = box
    plot_left, plot_top = left + 105, top + 48
    plot_right, plot_bottom = right - 30, bottom - 62
    draw.text((left + 8, top + 8), title, fill="#111827", font=font)

    data: list[tuple[str, list[float], list[float]]] = []
    for metric in metrics:
        x, y = _series(rows, metric, smooth_window=smooth_window)
        if x:
            data.append((metric, x, y))
    if not data:
        draw.text((plot_left, plot_top + 20), "No matching metrics", fill="#6b7280", font=font)
        return

    all_x = [value for _, x, _ in data for value in x]
    all_y = [value for _, _, y in data for value in y]
    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    if x_max <= x_min:
        x_max = x_min + 1.0
    if y_max <= y_min:
        padding = max(abs(y_min) * 0.05, 1e-6)
        y_min -= padding
        y_max += padding
    else:
        padding = (y_max - y_min) * 0.06
        y_min -= padding
        y_max += padding

    def px(value: float) -> float:
        return plot_left + (value - x_min) / (x_max - x_min) * (plot_right - plot_left)

    def py(value: float) -> float:
        return plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)

    for tick in range(6):
        ratio = tick / 5
        y_value = y_min + ratio * (y_max - y_min)
        y_pixel = py(y_value)
        draw.line((plot_left, y_pixel, plot_right, y_pixel), fill="#e5e7eb", width=1)
        draw.text((left + 5, y_pixel - 7), _format_tick(y_value), fill="#4b5563", font=font)
    for tick in range(6):
        ratio = tick / 5
        x_value = x_min + ratio * (x_max - x_min)
        x_pixel = px(x_value)
        draw.line((x_pixel, plot_top, x_pixel, plot_bottom), fill="#f3f4f6", width=1)
        label = str(int(round(x_value)))
        draw.text((x_pixel - 18, plot_bottom + 9), label, fill="#4b5563", font=font)

    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill="#374151", width=2)
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill="#374151", width=2)
    draw.text((plot_right - 35, plot_bottom + 34), "step", fill="#4b5563", font=font)

    legend_x = plot_left + 8
    legend_y = plot_top + 7
    for index, (metric, x, y) in enumerate(data):
        color = COLORS[index % len(COLORS)]
        points = [(px(x_value), py(y_value)) for x_value, y_value in zip(x, y)]
        if len(points) == 1:
            x_pixel, y_pixel = points[0]
            draw.ellipse((x_pixel - 3, y_pixel - 3, x_pixel + 3, y_pixel + 3), fill=color)
        else:
            draw.line(points, fill=color, width=3, joint="curve")
        draw.line((legend_x, legend_y + 6, legend_x + 24, legend_y + 6), fill=color, width=3)
        draw.text((legend_x + 30, legend_y), metric, fill="#111827", font=font)
        legend_x += 44 + max(90, len(metric) * 7)
        if legend_x > plot_right - 180:
            legend_x = plot_left + 8
            legend_y += 20


def render_loss_figure(
    *,
    evaluation_rows: Sequence[dict[str, float]],
    training_rows: Sequence[dict[str, float]],
    output_path: Path,
    smooth_window: int,
    width: int = 1800,
    panel_height: int = 440,
) -> None:
    """Render all available training/validation panels to a PNG."""
    panels: list[tuple[str, Sequence[dict[str, float]], list[str], int]] = []
    train_losses = _available(training_rows, TRAIN_LOSS_METRICS)
    train_prediction = _available(training_rows, TRAIN_PREDICTION_METRICS)
    val_losses = _available(evaluation_rows, VAL_LOSS_METRICS)
    val_prediction = _available(evaluation_rows, VAL_PREDICTION_METRICS)
    if train_losses:
        panels.append((f"Training losses (moving average window={smooth_window})", training_rows, train_losses, smooth_window))
    if train_prediction:
        panels.append((f"Training x0 MSE (moving average window={smooth_window})", training_rows, train_prediction, smooth_window))
    if val_losses:
        panels.append(("Validation losses", evaluation_rows, val_losses, 1))
    if val_prediction:
        panels.append(("Validation and generation prediction errors", evaluation_rows, val_prediction, 1))
    if not panels:
        raise ValueError("no supported loss metrics were found")

    width = max(900, int(width))
    panel_height = max(300, int(panel_height))
    image = Image.new("RGB", (width, panel_height * len(panels)), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for index, (title, rows, metrics, window) in enumerate(panels):
        top = index * panel_height
        _draw_panel(
            draw,
            (20, top + 5, width - 20, top + panel_height - 5),
            title=title,
            rows=rows,
            metrics=metrics,
            smooth_window=window,
            font=font,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _auto_training_log(output_dir: Path) -> Path | None:
    candidates = (output_dir / "training.log", Path.cwd() / "train.log")
    return next((path for path in candidates if path.is_file()), None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create FastWAMForce training/validation loss CSV files and a PNG plot."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Training output directory containing the eval/ subdirectory.",
    )
    parser.add_argument(
        "--train-log",
        type=Path,
        default=None,
        help="Optional Hydra or tee training log. Auto-detects output_dir/training.log or ./train.log.",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=None,
        help="PNG destination (default: OUTPUT_DIR/loss_curves.png).",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=10,
        help="Trailing moving-average window for training curves only (default: 10 log records).",
    )
    parser.add_argument("--width", type=int, default=1800, help="PNG width in pixels.")
    parser.add_argument("--panel-height", type=int, default=440, help="Height of each plot panel.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    eval_dir = output_dir / "eval"
    evaluation_rows = load_evaluation_history(eval_dir) if eval_dir.is_dir() else []

    train_log = args.train_log.expanduser().resolve() if args.train_log else _auto_training_log(output_dir)
    training_rows: list[dict[str, float]] = []
    if train_log is not None:
        training_rows = load_training_history(train_log)
        if not training_rows:
            print(f"Warning: no [train] records found in {train_log}")
    if not evaluation_rows and not training_rows:
        raise SystemExit(
            f"No {EVAL_PATTERN} files found in {eval_dir}, and no usable training log was found."
        )

    validation_csv = output_dir / "validation_loss_history.csv"
    training_csv = output_dir / "training_loss_history.csv"
    plot_output = (
        args.plot_output.expanduser().resolve()
        if args.plot_output
        else output_dir / "loss_curves.png"
    )
    if evaluation_rows:
        write_history_csv(evaluation_rows, validation_csv)
    if training_rows:
        write_history_csv(training_rows, training_csv)
    render_loss_figure(
        evaluation_rows=evaluation_rows,
        training_rows=training_rows,
        output_path=plot_output,
        smooth_window=max(1, args.smooth_window),
        width=args.width,
        panel_height=args.panel_height,
    )

    print(f"Evaluation records: {len(evaluation_rows)}")
    if evaluation_rows:
        print(f"Validation CSV:     {validation_csv}")
    if training_rows:
        print(f"Training records:   {len(training_rows)} from {train_log}")
        print(f"Training CSV:       {training_csv}")
    else:
        print("Training records:   unavailable (validation curves were still generated)")
    print(f"Loss plot:          {plot_output}")


if __name__ == "__main__":
    main()
