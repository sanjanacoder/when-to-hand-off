"""Qualitative figure from the suite's `qual` stage (results/aaai_fb300/qual/<scenario>.npz).

One row per scenario: reference / emulator / hybrid at the last frame (coloured by
per-particle error against the reference), the reference at the emulator's hardest
frame (largest detector score S), and error-over-time for the emulator, the hybrid
and a fragmented schedule with its fallback frames shaded.

  python experiments/aaai_render.py                 # paper Figure 4 (--hybrid sched_n180)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / __import__("os").environ.get("AAAI_RES", "aaai_fb300") / "qual"
FIG = ROOT / "paper" / "figures"
G = 64


def triangles():
    i, j = np.meshgrid(np.arange(G - 1), np.arange(G - 1), indexing="ij")
    a = i * G + j
    return np.concatenate([np.stack([a, a + G, a + 1], -1).reshape(-1, 3),
                           np.stack([a + 1, a + G, a + G + 1], -1).reshape(-1, 3)])


def draw(ax, x, err, tri, meta, vmax, cmap):
    import matplotlib
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    P = x[:, [0, 2, 1]].astype(float)                        # world y is up
    face_err = err[tri].mean(1) if err is not None else np.zeros(len(tri))
    col = matplotlib.colormaps[cmap](np.clip(face_err / vmax, 0, 1)) if err is not None else (0.55, 0.65, 0.8, 1)
    pc = Poly3DCollection(P[tri], facecolors=col, edgecolor="none", linewidth=0)
    ax.add_collection3d(pc)
    sc = np.asarray(meta["sphere_center_m"], float)
    if sc[1] > 0:
        r = float(meta["sphere_radius_m"])
        u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
        ax.plot_surface(sc[0] + r * np.cos(u) * np.sin(v), sc[2] + r * np.sin(u) * np.sin(v),
                        sc[1] + r * np.cos(v), color="0.75", alpha=0.6, linewidth=0)
    ax.set_xlim(0.35, 1.65); ax.set_ylim(0.35, 1.65); ax.set_zlim(0.0, 1.3)
    ax.view_init(elev=20, azim=-55)
    ax.set_axis_off()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", default="sched_n180")  # paper Figure 4
    ap.add_argument("--sched", default="sched_n18")
    ap.add_argument("--vmax", type=float, default=0.10)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    tri = triangles()
    files = [f for f in (RES / f"{s}.npz" for s in ("drape", "collision", "hang")) if f.exists()]
    fig = plt.figure(figsize=(7.0, 1.6 * len(files)))
    cols = 4
    for r, f in enumerate(files):
        scen = f.stem
        res = np.load(f, allow_pickle=True)["res"].item()
        seed, item = next(iter(res.items()))
        runs, meta = item["runs"], item["meta"]
        ref = runs["reference"]["traj"].astype(float)
        T = min(len(ref), len(runs["neural"]["traj"]))
        k_hard = int(np.argmax(runs["neural"]["signals"]["strain_max"][20:T])) + 20
        panels = [("reference", ref[T - 1], None),
                  ("emulator", runs["neural"]["traj"][T - 1].astype(float), None),
                  ("hybrid", runs[args.hybrid]["traj"][T - 1].astype(float), None)]
        for c, (name, x, _) in enumerate(panels):
            ax = fig.add_subplot(len(files), cols, r * cols + c + 1, projection="3d")
            err = None if name.startswith("reference") else np.linalg.norm(x - ref[T - 1], axis=-1)
            draw(ax, x, err, tri, meta, args.vmax, "magma_r")
            title = name if err is None else f"{name}: {err.mean() * 100:.1f} cm"
            ax.set_title(title, fontsize=7, pad=-4)
            if c == 0:
                ax.text2D(-0.05, 0.5, scen, transform=ax.transAxes, rotation=90, va="center", fontsize=8)
        ax = fig.add_subplot(len(files), cols, r * cols + cols)
        t = np.arange(1, T + 1)
        for name, lab, st in (("neural", "emulator", "-"), (args.hybrid, "hybrid", "-")):
            if name in runs:
                ax.plot(t, runs[name]["l2"][:T] * 100, st, lw=1, label=lab)
        if args.sched in runs:
            m = runs[args.sched]["modes"][:T]
            ax.fill_between(t, 0, 1, where=m, transform=ax.get_xaxis_transform(), color="0.85", lw=0)
        ax.set_xlabel("frame (1 frame = 1 ms)", fontsize=7); ax.set_ylabel("mean error (cm)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.spines[["top", "right"]].set_visible(False)
        if r == 0:
            ax.legend(frameon=False, fontsize=6)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(wspace=0.05, hspace=0.45, left=0.03, right=0.99, top=0.95, bottom=0.08)
    fig.savefig(FIG / "fig_qualitative.pdf", dpi=200)
    fig.savefig(FIG / "fig_qualitative.png", dpi=150)
    print("wrote", FIG / "fig_qualitative.pdf")


if __name__ == "__main__":
    main()
