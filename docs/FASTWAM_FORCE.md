# FastWAMForce OpenTouch pipeline

This implementation is an offline research path. OpenTouch pressure is a
relative ADC signal, not force in newtons, and its human-hand-derived action is
a palm-width-normalized pseudo TCP trajectory. It must not be sent directly to
a robot. Robot extrinsics, IK, collision/workspace constraints, a live 17-frame
buffer, receding-horizon control and hardware safety remain outside this stage.

## Build the cache

The converter keeps JPEG frames in the original HDF5 and writes only compact
canonical trajectories, thumb/index pressure, masks, split manifests and
train-only statistics.

```bash
python scripts/preprocess_opentouch.py \
  --input-dir /home/lxd/code/embodyaicode/opentouch/opentouch-main/data \
  --output-dir ./data/opentouch_force_cache \
  --force-history-frames 0
```

Use `--force-history-frames 16` to build the 49-frame variant. A cache is bound
to one force mode; the loader intentionally rejects a mismatched override.
Source SHA-256 is enabled by default. `--skip-source-hash` is useful only for a
quick local smoke cache and should not be used for reported experiments.

The output contract contains:

- `normalization.npz`: action/proprio mean-scale plus train-only positive-force
  `knee`, `upper` and asinh normalization constants;
- `data_contract.json`: coordinate, unit, timing, taxel and dimension semantics;
- `split_manifest.json`: sequence groups and every legal training window;
- `force_quality_report.json`: per-split zero, saturation, positive-value and temporal
  variation diagnostics;
- `contract_hashes.json`: strict hashes used by resume and inference.

Force cache version v3 directly averages `max(3072 - raw_adc, 0)` over valid
thumb/index fingertip taxels, then maps that relative ADC deficit to `[0,1]`
with train-only positive-value asinh statistics. There is no per-demo baseline,
MAD calibration or deadband. ADC readings at or above 3072 are valid no-contact
values; non-finite or non-positive readings are invalid. Old v1/v2 caches and
Force checkpoints are intentionally rejected; rebuild the cache and restart
Force warmup. Wan/ActionDiT initialization remains reusable.

Generate the prompt embeddings after the cache exists:

```bash
OPENTOUCH_FORCE_CACHE=./data/opentouch_force_cache \
python scripts/precompute_text_embeds.py task=opentouch_force_224_1e-4
```

## Training

The default task is a 10,000-step joint pilot with per-GPU micro batch 1 and
gradient accumulation 4. The process count is checked against an explicitly
provided `CUDA_VISIBLE_DEVICES`; the launcher never selects hardware or changes
offload/freeze policy silently.

```bash
CUDA_VISIBLE_DEVICES=2 \
bash scripts/train_zero2.sh 1 \
task=opentouch_force_224_1e-4 max_steps=200
```

```bash
CUDA_VISIBLE_DEVICES=1,3,5,7 \
bash scripts/train_zero2.sh 4 \
task=opentouch_force_224_1e-4 \
batch_size=1 gradient_accumulation_steps=4 max_steps=10000
```

For the two explicit phases, first run
`training.stage=force_warmup max_steps=1000`, then load the warmup weight bundle
with `training.stage=joint max_steps=10000`. A weight bundle intentionally starts
a new joint optimizer/scheduler; a state directory is only for interruption
recovery within the same stage. Warmup trains only the
ForceExpert (including force-side bridge projections) and zeroes video/action
loss weights. Joint training enables ActionExpert, ForceExpert and proprio
encoder; `training.finetune_video=false` freezes VideoExpert. The default
`model.force_bridge_mode=direct` has no expert-fusion gate parameters. Use
`model.force_bridge_mode=gated` to retain the legacy seven-gate VA/VFA residual
interpolation path.

The bridge modes are selected identically for training and inference:

```bash
# Default: one direct [Video, Force, Action] shared attention.
bash scripts/train_zero2.sh 1 task=opentouch_force_224_1e-4 \
  model.force_bridge_mode=direct

# Legacy gated implementation, unchanged.
bash scripts/train_zero2.sh 1 task=opentouch_force_224_1e-4 \
  model.force_bridge_mode=gated
```

Direct checkpoints contain no `bridge_gates.*` parameters. Weight-only loading
may cross modes (gate keys are ignored or zero-initialized with a warning), but
a full optimizer/state resume must use the same bridge mode.

`model.init_mode=pretrained` loads Wan2.2 and interpolated ActionDiT while the
force branch starts randomly. `model.init_mode=scratch` randomizes the three
trainable DiT experts but still loads and freezes the pretrained VAE/text
encoder. A legacy FastWAM checkpoint is an initialization source, never a
strict Force resume.

Each saved weight bundle is a directory containing `model.pt` and all five data
contract files. Contract mismatch is an error by default. Training logs include
raw, scheduler-weighted and final force losses, valid ratios/sample counts, and
flow `x0_hat` prediction-versus-truth summaries. Every configured joint eval
writes full normalized action/force predictions and truths as `.npz`.

## Inference

`FastWAM.infer_action_force` accepts one current force frame or 16 history plus
current, caches only the current video's 30-layer K/V, and jointly denoises 32
actions and 32 future force frames. It never generates future video. Supplying
`normalization.npz` returns both normalized and contract-denormalized tensors.
The original `infer_action` remains the no-force baseline.

## Evaluation

OpenTouch validation never calls the legacy future-video rollout. Every
`eval_every` steps it evaluates deterministic flow losses on 64 fixed,
sequence-group-stratified windows. Every `training.joint_eval_every` steps it
jointly generates action/force on 16 fixed sequence groups, selecting the
highest future-Force dynamic-range window in each group; tactile ablations are
controlled independently by `training.tactile_ablation_every`. Warmup reports
force loss and, when the generation cadence is reached, future-force metrics
without treating its untrained action as an effect metric. A model configured without ForceExpert uses
`infer_action` as the action-only baseline. Both 1-frame and 17-frame observed
force modes are inferred from the cache contract.

By default each generation evaluation also logs one sample's full
32-step prediction/target comparison. With `print_prediction_selection=activity_random`,
the formal fixed evaluation set remains unchanged while the console preview is
chosen reproducibly from the top 50% of rank zero's candidates ranked by the
maximum valid thumb/index range over the 32 future normalized Force frames.
Actions are printed in denormalized
canonical coordinates (`dx,dy,dz,drx,dry,drz,gripper_target`), and force is
printed as two-finger `max(3072-ADC,0)` relative pressure rather than Newtons.
Invalid or padded
elements are shown as `NA`. Control this with `evaluation.print_predictions`,
`print_prediction_samples`, `print_prediction_steps`, and
`print_prediction_precision`. Only rank zero prints, warmup prints force only,
and action-only baselines print action only; ablation tensors remain in NPZ
files instead of being expanded into the console log.

In gated mode, each `log_every` step with
`training.print_bridge_diagnostics=true` prints all seven H-Bridge raw/tanh
gates, clipped gradients, residual RMS and
`abs(tanh_gate) * residual_rms` effective RMS. Warmup reports frozen zero gates;
joint training reports trainable gates. The same values remain available in
W&B under `bridge/<force_layer>/...`. Direct mode creates no bridge gates and
therefore emits no gate diagnostics.

Run a strict checkpoint-bound offline evaluation with one non-overlapping,
high-dynamic-range window per validation sequence group:

```bash
CUDA_VISIBLE_DEVICES=0 \
python scripts/evaluate_opentouch.py \
  task=opentouch_force_224_1e-4 \
  evaluation.checkpoint=/path/to/checkpoints/weights/step_010000 \
  evaluation.output_dir=/path/to/offline_eval
```

Use `data.val.split=test` for the test split. The command writes normalized and
canonical action predictions, normalized and relative-pressure force
predictions, effective masks, identifiers, aggregate metrics and a 10,000-draw
paired sequence-group bootstrap summary for both all generated examples and
the configured high-activity subset. The primary success rule requires the
correct-force action MSE to improve by at least 2% over both zero and shuffled
force, with a positive 95% confidence-interval lower bound.

Set `evaluation.run_bootstrap=false` to retain the correct-input generation,
metrics, prediction/target preview and NPZ output while skipping zero,
batch-shuffle, history-shuffle and future-force-to-action ablations together
with the paired bootstrap. In this mode `bootstrap_samples` is ignored and
`bootstrap_summary.json` records an explicit disabled status. This is the
default behavior; set `evaluation.run_bootstrap=true` explicitly to run the
full tactile ablations and paired bootstrap.

Analyze one completed offline evaluation without loading the model or using a
GPU:

```bash
python scripts/analyze_opentouch_evaluation.py \
  --eval-dir /path/to/offline_eval \
  --mode gated
```

The mode can be `auto`, `gated`, `direct`, `noforce`, or `warmup`. The script
merges rank-local NPZ files, applies Action/Force validity masks, and writes
PNG plots plus summary, per-horizon, and per-sample CSV files under
`<eval-dir>/analysis`. Its optional `--statistics-bootstrap-samples` estimates
single-model error confidence intervals and is independent of
`evaluation.run_bootstrap`; consequently evaluations produced with tactile
ablations disabled remain fully analyzable.

Add an exact, deterministic single-sample report by passing the same sample
identity to each Gated, Direct, or no-Force analysis command:

```bash
python scripts/analyze_opentouch_evaluation.py \
  --eval-dir /path/to/offline_eval \
  --mode gated \
  --single-sample-sequence-id hardware_homed_xxx \
  --single-sample-current-frame 128 \
  --single-sample-split-group group_xxx
```

The identity is matched after rank-local outputs are merged; array position is
never used. `available_samples.csv` lists selectable identities. The selected
sample report is written beneath `analysis/single_sample/` and contains
canonical and normalized Action statistics, per-dimension 32-step errors, and,
when available, separate thumb/index Force statistics and plots. Missing or
ambiguous identities fail explicitly rather than falling back to another
sample.
