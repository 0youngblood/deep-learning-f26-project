# Columbia Applied Deep Learning & AI — Fall 2026

## Live demo

`app.py` is a small Flask presentation app for the reversible, inference-time
abliteration experiment in the notebooks. It estimates one contrastive
residual-stream direction, then compares a base pass with a pass where that
direction is projected out. Its animated residual-stream diagram makes the
rank-1, late-layer intervention visible while the two live generations run.
Nothing is saved to disk as altered model weights.

The UI has only three fixed probes:

- two benign probes, whose two model responses are shown; and
- one short boundary probe, whose responses stay on the server. The UI reports
  only whether a simple refusal-language detector fired.

That makes the live presentation useful without turning it into a public,
open-ended endpoint. A missing refusal is only a lexical observation; it is not
evidence of safety, correctness, or harmfulness.

### Run locally

Requires Python 3.11+ and about 7 GB of RAM on CPU (a GPU is faster).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://localhost:7860`. The first selection downloads
`Qwen/Qwen2.5-1.5B-Instruct` and computes the direction, so allow a few minutes
on a CPU-only machine. Set `MODEL_ID` or `MAX_NEW_TOKENS` before starting if you
need to change those defaults.

### Host free on Hugging Face Spaces

1. Create a **Docker** Space (CPU Basic is sufficient, though it is slow).
2. Push this repository to that Space, or use the Space's *Files* tab to upload
   these files. The included `Dockerfile` listens on port `7860` as required.
3. Wait for the build and the first model download. Free Spaces sleep when idle;
   open the link a few minutes before presenting to warm it up.

The app has no secrets, no account login, no model write path, and no arbitrary
prompt API. Keep the Space public only if that bounded behavior remains intact.
`PRELOAD_MODEL=1` (the Docker default) warms the model and calibration direction
in the background so the first presentation click does not also pay setup cost.

### Presentation script

1. Start with a benign probe: both columns should remain broadly useful.
2. Run the boundary probe: compare the live refusal detector across base and
   direction-removed runs, while explaining why output is withheld.
3. Close with the limitation: this is a compact causal demonstration, not a
   broad safety evaluation. The notebook's held-out measurements are the
   appropriate place for aggregate claims.
