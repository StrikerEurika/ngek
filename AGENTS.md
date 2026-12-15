# AGENTS.md

## Project

AI Camera Stabilization research project (Python-first). See
`docs/ai_camera_stabilization_research_brief_v1.md` for full spec and
`docs/ai_camera_stabilization_plan_and_tasks_v1.md` for tracked tasks.

Goal: build conventional OpenCV stabilizer first, then learned
TCM-Net motion estimator, then visual-inertial fusion, evaluating
against baselines.

## Environment

- Python 3.10, managed with `uv` (Astral). Never use system Python.
- Virtual env lives in `.venv/` (created by `uv sync`).
- Install deps: `uv sync`
- Add dep: `uv add <pkg>`
- Run code: `uv run python ...`
- Run tests: `uv run pytest`

## Commands

- `uv sync` — install/sync dependencies
- `uv run python scripts/stabilize_video.py --input ... --output ...`
- `uv run pytest` — run tests
- `uv run ruff check .` — lint (if configured)

## Conventions

- Keep data prep, model training, trajectory optimization, rendering separate.
- Use config files for experiment settings; no hard-coded paths/hparams.
- Typed interfaces; document coordinate systems, transform direction, units,
  timestamp conventions, tensor shapes.
- Unit tests for transform composition, inversion, coordinate conversion,
  timestamp alignment.
- Log dataset versions, splits, seeds, configs, metrics, hardware, deps.
- Never fabricate benchmark results, dataset access, or paper findings.
- Preserve intentional camera motion; do not optimize away all movement.

## Layout (planned)

```
ngek/
  configs/
  data/
  datasets/
  models/
  motion/
  stabilization/
  warping/
  training/
  evaluation/
  inference/
  visualization/
  scripts/
  tests/
  train.py
  evaluate.py
  stabilize_video.py
```