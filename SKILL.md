---
name: rf-matching-skill
description: Train local RF impedance-matching networks, predict reflection coefficients from Excel or CSV, and compare measured or simulated power waveforms with CallMyNet.
---

# RF Matching

Resolve paths relative to this file. Run networks in the local Python/PyTorch environment through the panel or HTTP API. See [README.md](README.md) for setup.

## Open the panel

On Windows, run `open_panel.ps1 -Python <Python executable>` or `Open-CallMyNet.cmd`. The launcher starts or reuses a background service and opens the browser. Use `-NoBrowser` if opening the page through another tool. Logs are in `runs/panel/`.

For foreground use, run `python -B scripts/server.py` and open `http://127.0.0.1:8765/`. GitHub Pages hosts only the frontend.

## Train

Let the user select model types, names and count. Built-in types are residual MLP, Fourier ResMLP, conditional Flow, high-reflection MDN and response-initialized residual ensemble; a type may appear more than once. All five use the same training schema and prediction/export interface.

The MDN and residual ensemble are new implementations based on two legacy PKL designs and need new training. The residual baseline uses learned response search because the original physics formula is unavailable. See the network designs in [training.md](references/training.md); legacy PKLs are not compatible checkpoints.

Use measured data with initial magnitude/phase, L1/L2 and matched magnitude/phase. Select initial and matched magnitude units separately. Phases and electrical lengths are in degrees. Two-column prediction files cannot train a model.

Prepare one archive with fixed group splits for all selected models. Keep each model's checkpoint, history and summary in its own task directory. Activate only a fully successful task. Preserve existing active weights on failure or cancellation. Keep data, weights, runs and `*.local.json` out of public packages.

Read [training.md](references/training.md) for parameters, task APIs and model extensions.

## Predict and compare

Validate `mag0/deg0` inputs before computing; aliases include `mag/deg` and `mag0/meg0`. Failed uploads must not reuse previous input. Input, unit, model or evaluator changes invalidate prior results.

Select one or more trained models and one response evaluator from that selection. Rescore all candidates with the same evaluator. Require matching training data, splits, length units and bounds.

Report linear reflection magnitude `|Gamma|` and phase in degrees. Keep real/imaginary components in API and Excel output; reflected power ratio is `|Gamma|²`. Label these values as response-surrogate estimates.

For dynamic comparison, import measured or simulated traces for every selected model, bound to the current `run_id`, `sample_id` and `scenario_id`. Require the same initial condition, target, time grid and observation window. Without traces, report an estimated recommendation awaiting verification. If no scheme passes every stability threshold, report no stable scheme. Do not present synthesized traces as model responses.

Read [interface.md](references/interface.md) for schemas and metrics. Export predictions, supplied waveforms and analysis as Excel. Hardware control is not implemented.
