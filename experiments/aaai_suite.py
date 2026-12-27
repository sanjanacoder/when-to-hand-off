"""AAAI-revision experiment suite (Modal / A10G). Rollout logic lives in
experiments/suite_lib.py; this file only fans work out and saves raw results to
the volume (/data/results/aaai/...). Analysis + figures: experiments/aaai_analyze.py.

Stages (run in order; each is fire-and-forget, poll the volume):
  manifest   build cloth_v2/index_heldout.csv (36 clips/scenario, tune/test split)
  baselines  neural (contact / no contact, all detector signals recorded) and
             fallback-only rollouts
  schedules  controlled switching: exact fallback budget, vary #hand-offs
  policies   detector-gated routing grid + detector ablation + random placement
             (needs thresholds.json from aaai_analyze.py --thresholds)
  timing     end-to-end wall-clock (torch container) + MPM (Taichi container)
  qual       full trajectories for figures

  modal run --detach experiments/aaai_suite.py --stage baselines
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/root/mpm"
OUT = "/data/results/aaai_fb300"   # v5 rerun with the converged fallback
DATA = "/data/cloth_v2"
CKPT = "results/checkpoints/gnn_v2scene_pf5/best.pt"
SCENARIOS = ("drape", "collision", "hang")
N_STEPS = 400
CHUNK = 6
FB_ITERS = 300          # converged Jacobi-PCG at E*h = 1 kN/m (audit: 30 was not enough)
HELDOUT_OFFSET = {"drape": 50_000, "collision": 50_000, "hang": 60_000}
SCEN_BASE = {"drape": 0, "wind": 100_000, "collision": 200_000, "hang": 300_000}

torch_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-runtime-ubuntu22.04", add_python="3.11")
    .apt_install("gcc", "g++")
    .pip_install(["torch>=2.6", "numpy>=1.26,<2.2", "scipy>=1.11", "pandas>=2.1", "pyyaml>=6.0"])
    .add_local_dir(str(ROOT / "src"), f"{REMOTE}/src", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(ROOT / "scripts"), f"{REMOTE}/scripts", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(ROOT / "configs"), f"{REMOTE}/configs")
    .add_local_file(str(ROOT / "experiments" / "suite_lib.py"), f"{REMOTE}/suite_lib.py")
    .add_local_file(str(ROOT / "experiments" / "manifests" / "index_heldout_large.csv"),
                    f"{REMOTE}/index_heldout_v4.csv")
)
taichi_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-runtime-ubuntu22.04", add_python="3.11")
    .apt_install("libx11-6", "libgl1", "libglib2.0-0")
    .pip_install(["taichi>=1.7,<2.0", "numpy>=1.26,<2.2", "scipy>=1.11", "pandas>=2.1", "pyyaml>=6.0"])
    .add_local_dir(str(ROOT / "src"), f"{REMOTE}/src", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(ROOT / "scripts"), f"{REMOTE}/scripts", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(ROOT / "configs"), f"{REMOTE}/configs")
)
vol = modal.Volume.from_name("cloth-mpm-trajectories")
app = modal.App("cloth-mpm-aaai")

# controlled switching: window, budgets and burst counts (period divisible so the
# budget is exact)
WINDOW = (40, 400)
SCHED = {0.5: (1, 2, 5, 10, 18, 36, 90, 180), 0.25: (1, 2, 5, 10, 18, 30, 45, 90)}
POLICIES = {"naive": (1.0, 1), "burst5": (1.0, 5), "burst20": (1.0, 20),
            "burst50": (1.0, 50), "hyst": (0.3, 1)}
QUANTILES = (50, 70, 85, 95)


def _setup():
    import sys
    sys.path.insert(0, REMOTE)
    import torch  # noqa: F401
    from suite_lib import Engine
    return Engine


def _heldout(scenario: str):
    import pandas as pd
    df = pd.read_csv(f"{DATA}/index_heldout.csv")
    return df[df.scenario == scenario].sort_values("seed").reset_index(drop=True)


def _load(path: str):
    import numpy as np
    return np.load(path if path.startswith("/") else "/" + path, allow_pickle=True)


@app.function(image=torch_image, volumes={"/data": vol}, timeout=1800)
def build_manifest() -> dict:
    import json as _j
    import pandas as pd
    vol.reload()
    rows = [_j.loads(p.read_text()) for p in Path(DATA).glob("*/*.row.json")]
    df = pd.DataFrame(rows)
    off = df.seed - df.scenario.map(SCEN_BASE)
    lo = df.scenario.map(HELDOUT_OFFSET)
    df = df[(df.status == "OK") & (off >= lo) & (off < lo + 36)]
    df = df.sort_values(["scenario", "seed"]).reset_index(drop=True)
    df["split"] = ["tune" if i % 2 == 0 else "test" for i in df.groupby("scenario").cumcount()]
    df.to_csv(f"{DATA}/index_heldout.csv", index=False)
    vol.commit()
    return df.groupby(["scenario", "split"]).size().to_dict()


@app.function(image=torch_image, gpu="A10G", cpu=8.0, volumes={"/data": vol}, timeout=14400)
def run_chunk(stage: str, scenario: str, lo: int, hi: int, thresholds: dict | None = None,
              ckpt: str = CKPT, tag: str = "") -> str:
    import numpy as np
    Engine = _setup()
    from suite_lib import periodic_mask, random_mask_like
    eng = Engine(f"/data/{ckpt}", f"{REMOTE}/configs/mpm.yaml", device="cuda",
                 fb_iters=FB_ITERS)
    df = _heldout(scenario).iloc[lo:hi]
    res = {}
    for _, row in df.iterrows():
        clip = _load(row["path"])
        c = eng.clip_ctx(clip, N_STEPS)
        key = f"{int(row['seed'])}"
        r = {}
        if stage == "baselines":
            r["neural"] = eng.rollout(c, {"kind": "never"}, record_signals=True)
            r["neural_nocontact"] = eng.rollout(c, {"kind": "never"}, contact=False)
            r["fallback"] = eng.rollout(c, {"kind": "always"})
            r["fallback_nocontact"] = eng.rollout(c, {"kind": "always"}, contact=False)
        elif stage == "placement":
            for b in (0.5, 0.25):
                L = int(round(b * (WINDOW[1] - WINDOW[0])))
                for s0 in np.linspace(WINDOW[0], WINDOW[1] - L, 10).round().astype(int):
                    m = np.zeros(c.steps, bool); m[s0:s0 + L] = True
                    r[f"b{b}_s{s0}"] = eng.rollout(c, {"kind": "schedule", "mask": m})
        elif stage == "schedules":
            for budget, ns in SCHED.items():
                for n in ns:
                    for ph in (0, 1):
                        m = periodic_mask(c.steps, WINDOW, n, budget, ph)
                        r[f"b{budget}_n{n}_p{ph}"] = eng.rollout(c, {"kind": "schedule", "mask": m})
        elif stage == "policies":
            th = thresholds[scenario]
            for q in QUANTILES:
                for name, (er, mb) in POLICIES.items():
                    r[f"{name}_strain_max_q{q}"] = eng.rollout(c, {
                        "kind": "detector", "signal": "strain_max", "thr": th["strain_max"][str(q)],
                        "exit_ratio": er, "min_burst": mb, "warm": 20})
                for sig in ("strain_mean", "edge_max", "cos"):
                    r[f"hyst_{sig}_q{q}"] = eng.rollout(c, {
                        "kind": "detector", "signal": sig, "thr": th[sig][str(q)],
                        "exit_ratio": 0.3, "min_burst": 1, "warm": 20})
                ref = r[f"hyst_strain_max_q{q}"]["modes"]
                for s in range(3):
                    m = random_mask_like(ref, 20, np.random.default_rng(1000 * q + s))
                    r[f"random_q{q}_s{s}"] = eng.rollout(c, {"kind": "schedule", "mask": m})
        res[key] = {"split": row["split"], "runs": r}
    out = Path(f"{OUT}{tag}/{stage}/{scenario}_{lo:03d}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, res=np.array(res, dtype=object))
    vol.commit()
    return str(out)


@app.function(image=torch_image, gpu="A10G", cpu=8.0, volumes={"/data": vol}, timeout=7200)
def run_qual(scenario: str, seeds: list[int], configs: dict, ckpt: str = CKPT) -> str:
    """Full trajectories (fp16, every frame) for the figures."""
    import numpy as np
    Engine = _setup()
    from suite_lib import periodic_mask
    eng = Engine(f"/data/{ckpt}", f"{REMOTE}/configs/mpm.yaml", device="cuda",
                 fb_iters=FB_ITERS)
    df = _heldout(scenario)
    res = {}
    for seed in seeds:
        row = df[df.seed == seed].iloc[0]
        clip = _load(row["path"])
        c = eng.clip_ctx(clip, N_STEPS)
        runs = {"reference": {"traj": c.xref[c.s0 + 1:].half().cpu().numpy()}}
        runs["neural"] = eng.rollout(c, {"kind": "never"}, save_traj=True, record_signals=True)
        runs["fallback"] = eng.rollout(c, {"kind": "always"}, save_traj=True)
        for name, pol in configs.items():
            if pol.get("kind") == "schedule":
                pol = {"kind": "schedule", "mask": periodic_mask(c.steps, WINDOW, pol["n"], pol["budget"], 0)}
            runs[name] = eng.rollout(c, pol, save_traj=True)
        res[str(seed)] = {"runs": runs, "meta": c.meta}
    out = Path(f"{OUT}/qual/{scenario}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, res=np.array(res, dtype=object))
    vol.commit()
    return str(out)


@app.function(image=torch_image, gpu="A10G", cpu=8.0, volumes={"/data": vol}, timeout=7200)
def run_timing(configs: dict, ckpt: str = CKPT, n_clips: int = 3) -> str:
    """End-to-end per-frame wall-clock of the deployed loop (fp16 + compiled
    emulator, compiled fallback, detector + host-synchronised routing decision +
    contact layer), plus a per-stage breakdown."""
    import time
    import numpy as np
    import torch
    Engine = _setup()
    eng = Engine(f"/data/{ckpt}", f"{REMOTE}/configs/mpm.yaml", device="cuda", fp16=True,
                 fb_iters=FB_ITERS)
    out = {}

    def tsync(fn, reps=200):
        for _ in range(10):
            fn()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps * 1e3

    for scen in SCENARIOS:
        df = _heldout(scen)
        df = df[df.split == "test"].head(n_clips)
        rows = []
        for _, row in df.iterrows():
            c = eng.clip_ctx(_load(row["path"]), N_STEPS)
            r = {}
            pols = {"neural_fp16": ({"kind": "never"}, True),
                    "neural_fp32": ({"kind": "never"}, False),
                    "fallback": ({"kind": "always"}, True)}
            from suite_lib import periodic_mask
            for name, pol in configs.get(scen, {}).items():
                if pol.get("kind") == "schedule" and "mask" not in pol:
                    pol = {"kind": "schedule",
                           "mask": periodic_mask(c.steps, WINDOW, pol["n"], pol["budget"], 0)}
                pols[name] = (pol, True)
            for name, (pol, u16) in pols.items():
                eng.rollout(c, pol, use16=u16, timed=True)            # warm-up / compile
                rr = [eng.rollout(c, pol, use16=u16, timed=True) for _ in range(3)]
                r[name] = {"ms": float(np.median([q["ms_per_step"] for q in rr])),
                           "fb_frac": rr[0]["fb_frac"], "switches": rr[0]["switches"]}
            # per-stage breakdown on a representative state
            x = c.xref[c.s0 + 200]; v = c.vref[c.s0 + 200]
            vh = torch.stack([c.vref[c.s0 + 196 + i] for i in range(5)], 1)
            Fp = eng.defgrad(x, c)
            r["stage_neural_fwd16"] = tsync(lambda: eng.neural_accel(x, vh, c, use16=True))
            r["stage_fallback"] = tsync(lambda: eng.fallback_step(x.clone(), v.clone(), c))
            r["stage_detector"] = tsync(lambda: (eng.defgrad(x, c) - Fp).pow(2).sum((-1, -2)).sqrt().max())
            r["stage_detector_sync"] = tsync(lambda: float((eng.defgrad(x, c) - Fp).pow(2).sum((-1, -2)).sqrt().max()))
            r["stage_contact"] = tsync(lambda: eng.project(x, v, c))
            r["seed"] = int(row["seed"])
            rows.append(r)
        out[scen] = rows
    p = Path(f"{OUT}/timing/torch.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    vol.commit()
    return str(p)


@app.function(image=taichi_image, gpu="A10G", cpu=8.0, volumes={"/data": vol}, timeout=3600)
def run_timing_mpm(n_clips: int = 3) -> str:
    """Reference MLS-MPM per-frame wall-clock (10 sub-steps per 1 ms frame), timed
    in its own container (Taichi and torch CUDA contexts conflict in one process)."""
    import sys
    import time
    import numpy as np
    import taichi as ti
    import yaml
    sys.path.insert(0, REMOTE); sys.path.insert(0, f"{REMOTE}/scripts")
    from generate_dataset import ClipSpec, cfg_for_clip
    from src.mpm_cloth import MPMClothSim
    base = yaml.safe_load(Path(f"{REMOTE}/configs/mpm.yaml").read_text())
    fields = set(ClipSpec.__dataclass_fields__)
    out = {}
    for scen in SCENARIOS:
        df = _heldout(scen)
        df = df[df.split == "test"].head(n_clips)
        rows = []
        for _, row in df.iterrows():
            meta = _load(row["path"])["meta"].item()
            spec = ClipSpec(**{k: meta[k] for k in fields})
            spec.sphere_center_m = tuple(spec.sphere_center_m)
            spec.wind_force_n = tuple(spec.wind_force_n)
            sim = MPMClothSim(cfg_for_clip(base, spec, False))
            pm = np.zeros(4096, bool); pm[list(spec.pinned_corner_indices)] = True
            sim.reset(pinned_mask=pm)
            for _ in range(200):                 # warm-up (JIT)
                sim.step()
            ti.sync(); t0 = time.perf_counter()
            for _ in range(N_STEPS * 10):
                sim.step()
            ti.sync()
            rows.append({"seed": int(row["seed"]), "ms_per_frame": (time.perf_counter() - t0) / N_STEPS * 1e3})
        out[scen] = rows
    p = Path(f"{OUT}/timing/mpm.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    vol.commit()
    return str(p)


# -- audit (v4 -> v5 decomposition, placement confound, fallback convergence) ----
AUDIT_N = (1, 5, 18, 90, 180)
# condition -> (checkpoint, fallback config, data, contact layer, fallback sphere)
DECOMP = {
    "A_v4": ("results/checkpoints/gnn_noF_b3k_pf5/best.pt", "mpm_v4.yaml", "v4", False, False),
    "B_v4data_newprotocol": ("results/checkpoints/gnn_noF_b3k_pf5/best.pt", "mpm_v4.yaml", "v4", True, None),
    "C_v5data_laggedtarget": ("results/checkpoints/gnn_v2_pf5/best.pt", "mpm.yaml", "v5", True, None),
    "D_v5data_fixedtarget": ("results/checkpoints/gnn_v2fix_pf5/best.pt", "mpm.yaml", "v5", True, None),
    "E_v5_final": (CKPT, "mpm.yaml", "v5", True, None),
}


@app.function(image=torch_image, gpu="A10G", cpu=8.0, volumes={"/data": vol}, timeout=14400)
def run_audit(task: str, tag: str, scenario: str, lo: int, hi: int) -> str:
    import numpy as np
    import pandas as pd
    Engine = _setup()
    from suite_lib import periodic_mask
    fb_sphere, contact = None, True
    if task == "decomp":
        ckpt, cfgname, data, contact, fb_sphere = DECOMP[tag]
    else:
        ckpt, cfgname, data = CKPT, "mpm.yaml", "v5"
    eng = Engine(f"/data/{ckpt}", f"{REMOTE}/configs/{cfgname}", device="cuda",
                 compile_fallback=(task != "cgstudy"))
    if data == "v4":
        df = pd.read_csv(f"{REMOTE}/index_heldout_v4.csv")
        df = df[(df.scenario == scenario) & (df.status == "OK")].sort_values("seed").reset_index(drop=True)
        df["split"] = "v4"
    else:
        df = _heldout(scenario)
        if task == "decomp":
            df = df[df.split == "test"].reset_index(drop=True)
    df = df.iloc[lo:hi]
    res = {}
    for _, row in df.iterrows():
        c = eng.clip_ctx(_load(row["path"]), N_STEPS, fallback_sphere=fb_sphere)
        r = {}
        if task == "placement":
            for b in (0.5, 0.25):
                L = int(round(b * (WINDOW[1] - WINDOW[0])))
                for s0 in np.linspace(WINDOW[0], WINDOW[1] - L, 10).round().astype(int):
                    m = np.zeros(c.steps, bool); m[s0:s0 + L] = True
                    r[f"b{b}_s{s0}"] = eng.rollout(c, {"kind": "schedule", "mask": m})
        elif task == "decomp":
            r["neural"] = eng.rollout(c, {"kind": "never"}, contact=contact)
            r["fallback"] = eng.rollout(c, {"kind": "always"}, contact=contact)
            for n in AUDIT_N:
                for ph in (0, 1):
                    m = periodic_mask(c.steps, WINDOW, n, 0.5, ph)
                    r[f"n{n}_p{ph}"] = eng.rollout(c, {"kind": "schedule", "mask": m}, contact=contact)
        elif task == "cgstudy":
            import torch
            for it in (30, 100, 300, 1000, 3000):
                eng.fb_iters = it
                rr = eng.rollout(c, {"kind": "always"}, save_traj=True)
                r[f"it{it}"] = {"l2": rr["l2"], "traj": rr["traj"][::10]}
            for tol in (1e-3, 1e-4, 1e-6):
                x = c.xref[c.s0].clone(); v = c.vref[c.s0].clone()
                l2, iters, traj = [], [], []
                with torch.no_grad():
                    for k in range(c.steps):
                        c.sim.x, c.sim.v = x, v
                        info = c.sim.step(dt=c.dt, cg_max_iters=5000, cg_tol=tol)
                        x, v = eng.project(c.sim.x, c.sim.v, c)
                        iters.append(int(info["cg_iters"]))
                        l2.append(float((x - c.xref[c.s0 + 1 + k]).norm(dim=-1).mean()))
                        if k % 10 == 0:
                            traj.append(x.half().cpu().numpy())
                r[f"tol{tol:g}"] = {"l2": np.array(l2), "iters": np.array(iters),
                                    "traj": np.stack(traj)}
        elif task == "cg":
            for it in (30, 100, 300):
                eng.fb_iters = it
                rr = eng.rollout(c, {"kind": "always"}, save_traj=True)
                r[f"it{it}"] = {"l2": rr["l2"], "traj": rr["traj"][::50]}
        res[str(int(row["seed"]))] = {"split": row["split"], "runs": r}
    out = Path(f"{OUT}/audit/{task}_{tag}_{scenario}_{lo:03d}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, res=np.array(res, dtype=object))
    vol.commit()
    return str(out)


@app.local_entrypoint()
def main(stage: str = "baselines", scenarios: str = ",".join(SCENARIOS), ckpt: str = CKPT,
         thresholds: str = "", configs: str = "", test: bool = False, tag: str = ""):
    scen = [s for s in scenarios.split(",") if s]
    th = json.loads(Path(thresholds).read_text()) if thresholds else None
    cf = json.loads(Path(configs).read_text()) if configs else {}
    if stage == "manifest":
        print(build_manifest.remote())
        return
    if test and stage in ("baselines", "schedules", "policies", "placement"):
        print(run_chunk.remote(stage, scen[0], 0, 1, th, ckpt, tag))   # one clip, blocking
        return
    if stage in ("baselines", "schedules", "policies", "placement"):
        for s in scen:
            for lo in range(0, 36, CHUNK):
                call = run_chunk.spawn(stage, s, lo, lo + CHUNK, th, ckpt, tag)
                print(f"spawned {stage} {s} [{lo},{lo + CHUNK}) -> {call.object_id}")
    elif stage == "audit":
        if test:          # --test: only the CG convergence study (1 clip per job)
            for s in SCENARIOS:
                for lo in (0, 1, 2):
                    print("spawned", run_audit.spawn("cgstudy", "v5", s, lo, lo + 1).object_id)
            return
        jobs = [("placement", "v5", s, lo) for s in SCENARIOS for lo in range(0, 36, CHUNK)]
        jobs += [("decomp", t, "drape", lo) for t in DECOMP for lo in (0, 6, 12)]
        jobs += [("cg", "v5", s, 0) for s in SCENARIOS]
        if test:          # --test: only the CG convergence study
            jobs = [("cgstudy", "v5", s, lo) for s in SCENARIOS for lo in (0, 1, 2)]
            for task, tag, s, lo in jobs:
                print("spawned", run_audit.spawn(task, tag, s, lo, lo + 1).object_id)
            return
        for task, tag, s, lo in jobs:
            call = run_audit.spawn(task, tag, s, lo, lo + CHUNK)
            print(f"spawned audit {task} {tag} {s} [{lo}] -> {call.object_id}")
    elif stage == "timing":
        print("spawned", run_timing.spawn(cf.get("timing", {}), ckpt).object_id)
        print("spawned", run_timing_mpm.spawn().object_id)
    elif stage == "qual":
        for s in scen:
            if s not in cf["qual"]:
                continue
            q = cf["qual"][s]
            if test:
                print(run_qual.remote(s, q["seeds"], q["configs"], ckpt))
            else:
                print("spawned", run_qual.spawn(s, q["seeds"], q["configs"], ckpt).object_id)
