# Analog RRAM Runner (aihwkit 1.0.0)

Use `scripts/analog_rram_runner.py` when you want to execute any forecasting
model from `models/` on IBM aihwkit resistive memory presets without modifying
TSLib internals.

## Requirements

- Clone `aihwkit` next to this repository (default search path:
  `../aihwkit/src` or set `AIHWKIT_SRC=/path/to/aihwkit/src`).
- Python dependencies already satisfied by TSLib; no pip install of aihwkit is
  needed if the repo is cloned locally.

## Example commands

```bash
# Standard digital baseline (identical to run.py)
python scripts/analog_rram_runner.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id demo \
  --model Autoformer \
  --data ETTh1

# Analog inference: train digitally, convert checkpoints to RRAM tiles for eval
python scripts/analog_rram_runner.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id demo \
  --model Autoformer \
  --data ETTh1 \
  --analog_mode analog_inference \
  --analog_preset reram_es \
  --analog_program_weights \
  --analog_drift_time 10

# Full hardware-aware training with analog-aware optimizers
python scripts/analog_rram_runner.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model_id demo \
  --model TimesNet \
  --data ETTh1 \
  --analog_mode hardware_aware_training \
  --analog_preset standard_hw \
  --analog_optimizer adam
```

## Key Flags

- `--analog_mode`  
  `digital` (default), `analog_inference`, `analog_training`,
  `hardware_aware_training`.

- `--analog_preset`  
  Choose built-in RRAM configs: `floating`, `standard_hw`, `reram_es`,
  `reram_sb`, `pcm`.

- `--analog_config_class`  
  Optional dotted path to any `InferenceRPUConfig` subclass for custom tiles.

- `--analog_program_weights` / `--analog_drift_time`  
  Program and drift analog weights prior to evaluation to emulate deployment.

- `--analog_exclude`  
  Comma-separated module names (e.g. `proj,encoder.embedding`) to keep as
  digital layers.

- `--analog_use_mapping`  
  Enables `convert_to_analog_mapped` so large matrices are automatically split
  across multiple tiles.

## Runtime Notes

- When `analog_mode=analog_inference`, training remains digital and the model is
  converted to analog right before `exp.test()`.
- Analog training modes swap the optimizer with `AnalogAdam`/`AnalogSGD` and
  reuse the existing experiment lifecycle (`train()` / `test()`).
- The runner reports how many layers were converted alongside the chosen
  `RPUConfig`, making it easier to verify that the analog mapping behaved as
  expected.

