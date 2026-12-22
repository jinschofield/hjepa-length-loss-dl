# Environment

- Python 3.11.13, PyTorch 2.7.1 (CUDA 12.8), Lightning 2.6, Hydra 1.3, MuJoCo 3.14, OGBench 1.2.1, gymnasium 1.2.3.
- Full pinned list: `requirements.txt` (a `pip freeze` of the environment used for every run).
- Install: `python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && pip install -e .`
- GPUs used: NVIDIA A100 40 GB (NYU Cloud Bursting, course runs), A100 / L40S / H200 (NYU Torch, research runs). Rendering: EGL on GPU nodes.
- Data: the H-JEPA authors' datasets and task files (see `docs/HJEPA_upstream.md`); set `HJEPA_HOME` to the data and checkpoint folder.
