"""Per-frame cost of the GPU implicit fallback vs CG iteration count (A10G).
Audit follow-up: at E*h = 1 kN/m the fallback needs ~300 Jacobi-PCG iterations to
converge (results/aaai/audit_summary.md), not the 30 used before.

  modal run experiments/fallback_timing.py
"""
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/mpm"
image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-runtime-ubuntu22.04", add_python="3.11")
    .apt_install("gcc", "g++")
    .pip_install(["torch>=2.6", "numpy>=1.26,<2.2", "scipy>=1.11", "pandas>=2.1", "pyyaml>=6.0"])
    .add_local_dir(str(ROOT / "src"), f"{REMOTE}/src", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(ROOT / "configs"), f"{REMOTE}/configs")
)
vol = modal.Volume.from_name("cloth-mpm-trajectories")
app = modal.App("cloth-fallback-timing")


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=7200)
def run() -> dict:
    import sys
    import time
    sys.path.insert(0, REMOTE)
    import numpy as np
    import torch
    from src.cloth_implicit import load_implicit_config
    from src.cloth_implicit_gpu import GPUImplicitClothSim
    clip = np.load("/data/cloth_v2/collision/clip_250001_050001.npz", allow_pickle=True)
    x = torch.as_tensor(clip["x"][300], device="cuda")
    v = torch.as_tensor(clip["v"][300], device="cuda")
    sim = GPUImplicitClothSim(load_implicit_config(f"{REMOTE}/configs/mpm.yaml"), device="cuda")
    sim.reset(x0=np.zeros((4096, 3), np.float32), pinned=[0, 63])
    out = {}

    def t(fn, reps):
        for _ in range(3):
            fn()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps * 1e3

    for it in (30, 100, 300):
        out[f"eager_it{it}"] = t(lambda: sim.solve_dv(x, v, 1e-3, it), 10)
        solver = torch.compile(sim.solve_dv, mode="reduce-overhead")
        t0 = time.perf_counter(); solver(x, v, 1e-3, it); torch.cuda.synchronize()
        out[f"compile_s_it{it}"] = time.perf_counter() - t0
        out[f"compiled_it{it}"] = t(lambda: solver(x, v, 1e-3, it), 30)
        torch._dynamo.reset()
    print(out)
    return out


@app.local_entrypoint()
def main():
    print(run.remote())
