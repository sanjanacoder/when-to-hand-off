"""Shared rollout engine for the AAAI-revision experiment suite (no Modal imports,
so it runs locally on CPU for debugging and remotely on GPU via aaai_suite.py).

Evaluation protocol (applies to every solver, every step):
  * contact safety layer after each step -- floor/box margin, the clip's sphere at
    MPM's effective contact radius (r + 2 dx: grid-level projection holds the cloth
    about two cells out), and pinned particles held at their rest positions. The
    emulator sees no obstacle geometry, so without this layer it sinks through the
    floor; the MPM code treats the same layer as an always-on safety net.
  * the fallback uses the clip's own pins and sphere.
  * accuracy runs use the fp32 emulator; timing uses fp16 + torch.compile.

Routing policies (``policy`` dicts):
  {"kind": "never"} | {"kind": "always"}
  {"kind": "schedule", "mask": bool array (steps,)}        -- detector-free
  {"kind": "detector", "signal": str, "thr": float, "exit_ratio": float,
   "min_burst": int, "warm": int}
Signals, evaluated on the current (predicted) state before each step:
  strain_max / strain_mean -- max / mean over nodes of ||F_i(t) - F_i(t-1)||_F,
      F_i the least-squares deformation gradient on the mesh 1-ring;
  edge_max -- max over mesh edges of |l_e(t) - l_e(t-1)| / L_e;
  cos -- mean over particles of 1 - cos(a_i(t-1), a_i(t-2)), accelerations from
      the velocity history (the cosine statistic of earlier hybrids).
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch

from src.cloth_implicit import load_implicit_config
from src.cloth_implicit_gpu import GPUImplicitClothSim
from src.data import (assemble_edge_features, assemble_node_features_for_gnn,
                      build_mesh_edge_index, scene_from_meta)
from scripts.eval_rollout import _load_ckpt

SIGNALS = ("strain_max", "strain_mean", "edge_max", "cos")


class Ctx:
    """Per-clip constants for a rollout."""


class Engine:
    def __init__(self, ckpt_path: str | Path, cfg_path: str | Path, device: str = "cuda",
                 compile_fallback: bool = True, fp16: bool = False, fb_iters: int = 30):
        self.dev = torch.device(device)
        model, stats, _mk, incF, C = _load_ckpt(Path(ckpt_path))
        self.model = model.to(self.dev).eval()
        self.incF, self.C = incF, C
        self.scene_features = bool(getattr(model, "scene_features", False))
        d = self.dev
        self.fm, self.fs = stats.feat_mean.to(d), stats.feat_std.to(d)
        self.em = stats.edge_mean.to(d) if stats.edge_mean is not None else None
        self.es = stats.edge_std.to(d) if stats.edge_std is not None else None
        self.tm, self.ts = stats.target_mean.to(d), stats.target_std.to(d)
        self.fwd16 = None
        if fp16:
            self.fwd16 = torch.compile(copy.deepcopy(self.model).half())
        self.cfg = load_implicit_config(cfg_path)
        mpm = self.cfg["mpm"]
        self.dx = float(mpm["domain_size_m"]) / int(mpm["grid_resolution"])
        self.domain = float(mpm["domain_size_m"])
        self.margin = 3 * self.dx               # box margin, as in src/contact.py
        self.compile_fallback = compile_fallback
        self.fb_iters = fb_iters
        self._sims: dict[tuple, tuple] = {}

    # -- solvers -------------------------------------------------------------
    def _sim(self, pins: tuple[int, ...]):
        """One fallback sim (and compiled solve) per pin layout: the compiled
        graph captures the pin mask, so it must not change under it."""
        if pins not in self._sims:
            sim = GPUImplicitClothSim(copy.deepcopy(self.cfg), device=str(self.dev))
            sim.reset(x0=np.zeros((sim._n, 3), np.float32), pinned=list(pins))
            solver = (torch.compile(sim.solve_dv, mode="reduce-overhead")
                      if self.compile_fallback and self.dev.type == "cuda" else None)
            self._sims[pins] = (sim, solver)
        return self._sims[pins]

    @torch.no_grad()
    def neural_accel(self, x, vh, ctx, use16=False):
        node = assemble_node_features_for_gnn(x, vh, ctx.F_id, ctx.f_ext,
                                              mean_center=True, include_F=self.incF,
                                              scene=ctx.scene)
        edge = assemble_edge_features(x, ctx.ei)
        nn = (node - self.fm) / self.fs
        ee = (edge - self.em) / self.es if self.em is not None else edge
        if use16:
            return self.fwd16(nn.half(), ee.half(), ctx.ei).float() * self.ts + self.tm
        return self.model(nn, ee, ctx.ei) * self.ts + self.tm

    def fallback_step(self, x, v, ctx):
        sim, solver = ctx.sim, ctx.solver
        sim.x, sim.v = x, v
        sim.step_fixed(n_iters=self.fb_iters, dt=ctx.dt, solver=solver)
        return sim.x, sim.v

    def project(self, x, v, ctx):
        """Contact safety layer (applied after every step of either solver)."""
        x = x.clone(); v = v.clone()
        if ctx.sphere_on:
            rel = x - ctx.sc
            dist = rel.norm(dim=-1, keepdim=True)
            inside = (dist < ctx.r_eff).float()
            n = rel / dist.clamp_min(1e-9)
            x = inside * (ctx.sc + n * ctx.r_eff) + (1 - inside) * x
            vn = (v * n).sum(-1, keepdim=True).clamp_max(0.0)
            v = v - inside * vn * n
        lo, hi = self.margin, self.domain - self.margin
        below, above = (x < lo).float(), (x > hi).float()
        x = x.clamp(lo, hi)
        v = v - below * v.clamp_max(0.0) - above * v.clamp_min(0.0)
        if ctx.pins.numel():
            x[ctx.pins] = ctx.x_pin
            v[ctx.pins] = 0.0
        return x, v

    # -- per-clip setup --------------------------------------------------------
    def clip_ctx(self, clip, n_steps: int, fallback_sphere: bool | None = None) -> Ctx:
        """fallback_sphere=False reproduces the v4 drape setting (fallback blind
        to the sphere); None uses the clip's sphere."""
        d = self.dev
        meta = clip["meta"].item() if hasattr(clip["meta"], "item") else clip["meta"]
        gx, gy = (int(g) for g in meta["grid"])
        N = gx * gy
        c = Ctx()
        c.meta = meta
        c.scenario = meta["scenario"]
        c.dt = float(meta["dt_s"]) * int(meta["log_every_substeps"])
        c.s0 = self.C - 1
        T = clip["x"].shape[0]
        c.steps = min(n_steps, T - 1 - c.s0)
        nf = c.s0 + c.steps + 1
        c.xref = torch.as_tensor(np.asarray(clip["x"][:nf]), dtype=torch.float32, device=d)
        c.vref = torch.as_tensor(np.asarray(clip["v"][:nf]), dtype=torch.float32, device=d)
        c.ei = build_mesh_edge_index(gx, gy).to(d)
        c.F_id = torch.eye(3, device=d).expand(N, 3, 3).contiguous()
        c.f_ext = torch.zeros(N, 3, device=d)
        pins = tuple(int(p) for p in meta.get("pinned_corner_indices", []))
        c.pins = torch.as_tensor(pins, dtype=torch.long, device=d)
        c.x_pin = c.xref[0, c.pins] if pins else None
        sc = np.asarray(meta["sphere_center_m"], np.float32)
        c.sphere_on = bool(sc[1] > 0)            # hang/wind park the sphere at y=-1
        c.sc = torch.as_tensor(sc, device=d)
        c.r_eff = float(meta["sphere_radius_m"]) + 2 * self.dx
        c.scene = ({k: v.to(d) for k, v in scene_from_meta(meta, N).items()}
                   if self.scene_features else None)
        c.sim, c.solver = self._sim(pins)
        c.sim.sphere_enabled = c.sphere_on if fallback_sphere is None else bool(fallback_sphere)
        c.sim.sphere_c = c.sc
        c.sim.sphere_r = c.r_eff
        # strain proxy precompute (rest = frame 0)
        x0 = c.xref[0]
        src, dst = c.ei[0].tolist(), c.ei[1].tolist()
        nl = [[] for _ in range(N)]
        for s, t in zip(src, dst):
            nl[s].append(t)
        K = max(len(a) for a in nl)
        nbr = torch.zeros(N, K, dtype=torch.long)
        msk = torch.zeros(N, K, 1)
        for i, a in enumerate(nl):
            nbr[i, :len(a)] = torch.as_tensor(a)
            msk[i, :len(a), 0] = 1.0
        c.nbr, c.msk = nbr.to(d), msk.to(d)
        c.dX = (x0[c.nbr] - x0[:, None, :]) * c.msk
        A = torch.einsum("nki,nkj->nij", c.dX, c.dX) + 1e-6 * torch.eye(3, device=d)
        c.Ainv = torch.linalg.inv(A)
        c.L0 = (x0[c.ei[1]] - x0[c.ei[0]]).norm(dim=-1).clamp_min(1e-9)
        return c

    def defgrad(self, x, c):
        dx = (x[c.nbr] - x[:, None, :]) * c.msk
        return torch.einsum("nki,nkj->nij", dx, c.dX) @ c.Ainv

    def edge_len(self, x, c):
        return (x[c.ei[1]] - x[c.ei[0]]).norm(dim=-1)

    # -- rollout ---------------------------------------------------------------
    @torch.no_grad()
    def rollout(self, c: Ctx, policy: dict, contact: bool = True, record_signals: bool = False,
                save_traj: bool = False, use16: bool = False, timed: bool = False) -> dict:
        kind = policy["kind"]
        sig_name = policy.get("signal", "strain_max")
        need = set(SIGNALS) if record_signals else ({sig_name} if kind == "detector" else set())
        warm = int(policy.get("warm", 20))
        thr = float(policy.get("thr", 0.0))
        exit_ratio = float(policy.get("exit_ratio", 1.0))
        min_burst = int(policy.get("min_burst", 1))
        mask = policy.get("mask")

        x = c.xref[c.s0].clone(); v = c.vref[c.s0].clone()
        vh = [c.vref[c.s0 - self.C + 1 + i].clone() for i in range(self.C)]
        Fprev = self.defgrad(x, c) if need & {"strain_max", "strain_mean"} else None
        lprev = self.edge_len(x, c) if "edge_max" in need else None
        fired = False; burst = 0
        modes = np.zeros(c.steps, bool)
        sigs = {s: [] for s in need}
        l2 = []
        traj = [] if save_traj else None
        if timed:
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        for k in range(c.steps):
            vals = {}
            if Fprev is not None:
                F = self.defgrad(x, c)
                dF = (F - Fprev).pow(2).sum((-1, -2)).sqrt()
                Fprev = F
                vals["strain_max"] = dF.max(); vals["strain_mean"] = dF.mean()
            if lprev is not None:
                ln = self.edge_len(x, c)
                vals["edge_max"] = ((ln - lprev).abs() / c.L0).max(); lprev = ln
            if "cos" in need:
                a1 = (vh[-1] - vh[-2]) / c.dt; a2 = (vh[-2] - vh[-3]) / c.dt
                cs = (a1 * a2).sum(-1) / (a1.norm(dim=-1) * a2.norm(dim=-1)).clamp_min(1e-9)
                vals["cos"] = (1.0 - cs).mean()
            for s in need:
                sigs[s].append(vals[s])
            # routing decision
            if kind == "never":
                fire = False
            elif kind == "always":
                fire = True
            elif kind == "schedule":
                fire = bool(mask[k])
            else:
                if k < warm:
                    fire = False
                elif burst > 0:
                    fire = True; burst -= 1
                else:
                    sc = float(vals[sig_name])          # host sync: routing needs it
                    fire = sc > (thr * exit_ratio if fired else thr)
                    if fire and not fired and min_burst > 1:
                        burst = min_burst - 1
            fired = fire
            modes[k] = fire
            if fire:
                x, v = self.fallback_step(x, v, c)
            else:
                a = self.neural_accel(x, torch.stack(vh, 1), c, use16=use16)
                v = v + c.dt * a
                x = x + c.dt * v
            if contact:
                x, v = self.project(x, v, c)
            vh = vh[1:] + [v]
            if not timed:
                l2.append((x - c.xref[c.s0 + 1 + k]).norm(dim=-1).mean())
            if save_traj:
                traj.append(x.half().cpu())
        out = {}
        if timed:
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            out["ms_per_step"] = (time.perf_counter() - t0) / c.steps * 1e3
        else:
            out["l2"] = torch.stack(l2).cpu().numpy()
        out["modes"] = modes
        out["switches"] = int((modes[1:] != modes[:-1]).sum())
        out["fb_frac"] = float(modes.mean())
        if need:
            out["signals"] = {s: torch.stack(sigs[s]).cpu().numpy() for s in need}
        if save_traj:
            out["traj"] = torch.stack(traj).numpy()
        return out


# -- schedules -----------------------------------------------------------------
def periodic_mask(steps: int, window: tuple[int, int], n_bursts: int, budget: float,
                  phase: int) -> np.ndarray:
    """Exactly-budgeted, detector-free schedule: the window is split into n equal
    periods and each period spends `budget` of its frames in the fallback, at the
    start (phase 0) or end (phase 1) of the period. Hand-offs ~ 2n."""
    lo, hi = window
    W = hi - lo
    P = W / n_bursts
    L = int(round(budget * P))
    m = np.zeros(steps, bool)
    for j in range(n_bursts):
        a = lo + int(round(j * P))
        b = lo + int(round((j + 1) * P))
        if phase == 0:
            m[a:a + L] = True
        else:
            m[b - L:b] = True
    return m


def random_mask_like(modes: np.ndarray, warm: int, rng: np.random.Generator) -> np.ndarray:
    """Random placement of the same bursts (count and lengths) as a detector run,
    non-overlapping and separated by >=1 neural frame, after the warm-up."""
    steps = len(modes)
    runs, k = [], 0
    while k < steps:
        if modes[k]:
            j = k
            while j < steps and modes[j]:
                j += 1
            runs.append(j - k); k = j
        else:
            k += 1
    m = np.zeros(steps, bool)
    if not runs:
        return m
    free = steps - warm - sum(runs) - len(runs)
    if free < 0:
        return modes.copy()
    gaps = rng.multinomial(free, np.ones(len(runs) + 1) / (len(runs) + 1))
    rng.shuffle(runs)
    pos = warm
    for g, r in zip(gaps[:-1], runs):
        pos += g + 1
        m[pos:pos + r] = True
        pos += r
    return m
