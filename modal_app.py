"""Run a GPU step of exp_fortune.py on a Modal H200, from the repo root:

    uvx modal run --detach modal_app.py python exp_fortune.py harvest

data/ is uploaded with the code; out/ (large intermediates) and data/ written by the step land on the `fortune-out`
volume (pull with `uvx modal volume get fortune-out <path> .`). Weights come from the shared `model-cache` volume.
"""

import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
PROJ, CACHE, PY = "/root/fortune", "/cache", "/opt/venv/bin/python"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("uv==0.11.17")
    .env(
        {
            "UV_PROJECT_ENVIRONMENT": "/opt/venv",
            "UV_LINK_MODE": "copy",
            "HF_HUB_CACHE": CACHE,
            "HF_HOME": f"{CACHE}/_hf_home",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_file(str(ROOT / "pyproject.toml"), f"{PROJ}/pyproject.toml", copy=True)
    .add_local_file(str(ROOT / "uv.lock"), f"{PROJ}/uv.lock", copy=True)
    .run_commands(f"cd {PROJ} && uv sync --frozen --group gpu --no-dev")
    # fast linear-attention kernels for Qwen3.6's linear-attention blocks; --no-deps keeps the lock's pins
    .run_commands(
        "uv pip install --python /opt/venv/bin/python --no-deps flash-linear-attention==0.5.2 fla-core==0.5.2 einops"
    )
    .add_local_file(str(ROOT / "exp_fortune.py"), f"{PROJ}/exp_fortune.py")
    .add_local_dir(str(ROOT / "data"), f"{PROJ}/data")
)
app = modal.App("fortune", image=image)
model_cache = modal.Volume.from_name("model-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("fortune-out", create_if_missing=True)


@app.function(
    gpu="H200",
    memory=131072,
    timeout=6 * 3600,
    cpu=8,
    volumes={CACHE: model_cache, "/vol": out_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def launch(cmd: list[str]) -> int:
    print(f"=== START {' '.join(cmd)}", flush=True)
    rc = subprocess.run([PY if c == "python" else c for c in cmd], cwd=PROJ, check=False).returncode
    # keep everything the step wrote
    subprocess.run(
        f"mkdir -p /vol/out /vol/data && cp -r {PROJ}/out/. /vol/out/ 2>/dev/null; cp -r {PROJ}/data/. /vol/data/",
        shell=True,
        check=False,
    )
    print(f"=== DONE rc={rc}", flush=True)
    out_vol.commit()
    model_cache.commit()
    return rc


@app.local_entrypoint()
def main(*argv: str):
    if not argv:
        sys.exit(__doc__)
    if rc := launch.remote(list(argv)):
        sys.exit(rc)
