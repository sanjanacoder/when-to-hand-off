"""Analysis for the AAAI-revision suite: thresholds, tables (mean and 95% bootstrap
CI over held-out clips), hand-off transient, detector AUROC, figures.

  modal volume get cloth-mpm-trajectories results/aaai_fb300 results/   # fetch raw npz
  python experiments/aaai_analyze.py --thresholds   # -> results/aaai_fb300/thresholds.json
  # AAAI_RES selects the run (default aaai_fb300, the paper's); AAAI_SEEDS adds the
  # training-seed table, e.g. AAAI_SEEDS=aaai_fb300_s1,aaai_fb300_s2
  python experiments/aaai_analyze.py                # tables + figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / __import__("os").environ.get("AAAI_RES", "aaai_fb300")
FIG = ROOT / "paper" / "figures"
SCEN = ("drape", "collision", "hang")
SIGNALS = ("strain_max", "strain_mean", "edge_max", "cos")
WARM = 20
RNG = np.random.default_rng(0)


# -- io / stats ------------------------------------------------------------------
def load(stage: str) -> dict:
    out: dict = {}
    for f in sorted((RES / stage).glob("*.npz")):
        scen = f.stem.rsplit("_", 1)[0]
        out.setdefault(scen, {}).update(np.load(f, allow_pickle=True)["res"].item())
    return out


def ci(v, n=10000):
    v = np.asarray(v, float)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    bs = v[RNG.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(t, d=3):
    m, lo, hi = t
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def auroc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    P, N = y.sum(), (~y).sum()
    if P == 0 or N == 0:
        return np.nan
    r = np.empty(len(s)); r[s.argsort(kind="mergesort")] = np.arange(1, len(s) + 1)
    return float((r[y].sum() - P * (P + 1) / 2) / (P * N))


def clips(data, scen, split=None):
    return {k: v for k, v in data.get(scen, {}).items() if split is None or v["split"] == split}


# -- thresholds --------------------------------------------------------------------
def thresholds(base) -> dict:
    th = {}
    for scen in SCEN:
        tune = clips(base, scen, "tune")
        if not tune:
            continue
        th[scen] = {}
        for sig in SIGNALS:
            pool = np.concatenate([v["runs"]["neural"]["signals"][sig][WARM:] for v in tune.values()])
            th[scen][sig] = {str(q): float(np.percentile(pool, q)) for q in (50, 70, 85, 95)}
    return th


# -- tables ------------------------------------------------------------------------
def baseline_table(base, lines):
    lines.append("## Baselines (all 36 held-out clips; final L2 at step 400, m; mean [95% CI])\n")
    lines.append("| scenario | neural | neural (no contact layer) | fallback | fallback (no contact layer) |")
    lines.append("|---|---|---|---|---|")
    summ = {}
    for scen in SCEN:
        c = clips(base, scen)
        if not c:
            continue
        row = {k: ci([v["runs"][k]["l2"][-1] for v in c.values()])
               for k in ("neural", "neural_nocontact", "fallback", "fallback_nocontact")}
        summ[scen] = row
        lines.append(f"| {scen} | " + " | ".join(fmt(row[k]) for k in row) + " |")
    lines.append("")
    return summ


def detector_table(base, lines, H=10):
    lines.append("## Detector AUROC (test clips; frames >= 20)\n")
    lines.append("Labels: acc_eps = 1[L2(t) > eps] (accumulated drift); fwd = 1[L2(t+H)-L2(t) in the "
                 f"scenario's top 20%] (imminent error growth, H={H}).\n")
    cols = SIGNALS + ("time",)          # time = frame index: a no-information baseline
    lines.append("| scenario | label | pos. rate | " + " | ".join(cols) + " |")
    lines.append("|---|---|---|" + "---|" * len(cols))
    out = {}
    for scen in SCEN:
        c = clips(base, scen, "test")
        if not c:
            continue
        S = {s: [] for s in SIGNALS}; L2 = []
        for v in c.values():
            r = v["runs"]["neural"]
            for s in SIGNALS:
                S[s].append(r["signals"][s])
            L2.append(r["l2"])
        labels = {}
        for eps in (0.02, 0.05, 0.10):
            labels[f"acc_{eps:g}"] = np.concatenate([l[WARM:] > eps for l in L2])
        fwd = [l[WARM + H:] - l[WARM:-H] for l in L2]
        cut = np.percentile(np.concatenate(fwd), 80)
        labels["fwd"] = np.concatenate([f > cut for f in fwd])
        out[scen] = {}
        for lab, y in labels.items():
            row = {}
            for s in SIGNALS:
                sv = np.concatenate([x[WARM:] if lab != "fwd" else x[WARM:-H] for x in S[s]])
                row[s] = auroc(sv, y)
            tt = [np.arange(len(l), dtype=float) for l in L2]
            row["time"] = auroc(np.concatenate([t[WARM:] if lab != "fwd" else t[WARM:-H] for t in tt]), y)
            out[scen][lab] = row
            lines.append(f"| {scen} | {lab} | {y.mean():.2f} | " + " | ".join(f"{row[s]:.3f}" for s in cols) + " |")
    lines.append("")
    return out


def schedule_table(sch, lines):
    from scipy.stats import spearmanr
    lines.append("## Controlled switching: exact fallback budget, vary hand-offs (all 36 clips; "
                 "per clip averaged over the two phases)\n")
    out = {}
    for scen in SCEN:
        c = clips(sch, scen)
        if not c:
            continue
        out[scen] = {}
        for budget in (0.5, 0.25):
            keys = sorted({int(k.split("_n")[1].split("_")[0]) for k in next(iter(c.values()))["runs"]
                           if k.startswith(f"b{budget}_")})
            lines.append(f"**{scen}, budget {budget:.0%}**\n")
            lines.append("| bursts n | hand-offs | fallback frac | final L2 | window-mean L2 |")
            lines.append("|---|---|---|---|---|")
            per_clip_final = []
            rows = {}
            for n in keys:
                fin, mean, sw, fb = [], [], [], []
                for v in c.values():
                    rr = [v["runs"][f"b{budget}_n{n}_p{p}"] for p in (0, 1)]
                    fin.append(np.mean([r["l2"][-1] for r in rr]))
                    mean.append(np.mean([r["l2"][40:].mean() for r in rr]))
                    sw.append(np.mean([r["switches"] for r in rr])); fb.append(np.mean([r["fb_frac"] for r in rr]))
                rows[n] = {"handoffs": float(np.mean(sw)), "fb": float(np.mean(fb)),
                           "final": ci(fin), "mean": ci(mean), "final_per_clip": fin}
                per_clip_final.append(fin)
                lines.append(f"| {n} | {np.mean(sw):.0f} | {np.mean(fb):.3f} | {fmt(ci(fin))} | {fmt(ci(mean))} |")
            A = np.array(per_clip_final)          # (n_values, clips)
            rho = [spearmanr(keys, A[:, j]).correlation for j in range(A.shape[1])]
            d = A[-1] - A[0]
            frac_worse = float((d > 0).mean())
            lines.append(f"\nper-clip Spearman(n, final L2): median {np.nanmedian(rho):.2f}; "
                         f"most-fragmented minus single-burst: {fmt(ci(d), 4)} m; "
                         f"worse in {frac_worse:.0%} of clips\n")
            out[scen][budget] = {"rows": rows, "rho_median": float(np.nanmedian(rho)),
                                 "diff": ci(d), "frac_worse": frac_worse}
    return out


def transient(sch, base, max_s=20, min_len=10):
    """Excess per-frame error growth after a hand-off: increment of the scheduled
    run minus the increment of the pure run of the *active* solver at the same
    frame, binned by frames since the last hand-off and split by direction."""
    out = {}
    for scen in SCEN:
        c = clips(sch, scen)
        if not c:
            continue
        acc = {"to_fallback": [[] for _ in range(max_s)], "to_neural": [[] for _ in range(max_s)]}
        for seed, v in c.items():
            pure_n = np.diff(base[scen][seed]["runs"]["neural"]["l2"])
            pure_f = np.diff(base[scen][seed]["runs"]["fallback"]["l2"])
            for k, r in v["runs"].items():
                m = r["modes"]; dl = np.diff(r["l2"])
                sw = np.flatnonzero(m[1:] != m[:-1]) + 1
                bounds = list(sw) + [len(m)]
                for a, b in zip(bounds[:-1], bounds[1:]):
                    if b - a < min_len:
                        continue
                    key = "to_fallback" if m[a] else "to_neural"
                    for s in range(min(max_s, b - a)):
                        t = a + s - 1
                        if t < 0 or t >= len(dl):
                            continue
                        ref = pure_f[t] if m[a] else pure_n[t]
                        acc[key][s].append(dl[t] - ref)
        out[scen] = {k: [ci(x, 2000) if x else (np.nan,) * 3 for x in vals] for k, vals in acc.items()}
    return out


def policy_table(pol, base, lines):
    lines.append("## Detector-gated routing (test clips). Config chosen on tune clips.\n")
    out = {}
    for scen in SCEN:
        c_t, c_s = clips(pol, scen, "tune"), clips(pol, scen, "test")
        if not c_s:
            continue
        names = sorted(next(iter(c_s.values()))["runs"].keys())
        def stats(cs, name):
            return (np.mean([v["runs"][name]["fb_frac"] for v in cs.values()]),
                    np.mean([v["runs"][name]["switches"] for v in cs.values()]),
                    [v["runs"][name]["l2"][-1] for v in cs.values()])
        det = [n for n in names if "_strain_max_" in n]
        best = min(det, key=lambda n: np.mean(stats(c_t, n)[2]))
        neu = [base[scen][k]["runs"]["neural"]["l2"][-1] for k in c_s]
        fb = [base[scen][k]["runs"]["fallback"]["l2"][-1] for k in c_s]
        lines.append(f"**{scen}** -- neural {fmt(ci(neu))}, fallback {fmt(ci(fb))}; "
                     f"selected on tune: `{best}`\n")
        lines.append("| config | fallback frac | switches | final L2 (test) | vs neural (paired) |")
        lines.append("|---|---|---|---|---|")
        rows = {}
        for n in names:
            f, s, l = stats(c_s, n)
            d = np.array(neu) - np.array(l)
            rows[n] = {"fb": float(f), "sw": float(s), "final": ci(l), "gain": ci(d)}
            mark = " **(selected)**" if n == best else ""
            lines.append(f"| {n}{mark} | {f:.2f} | {s:.1f} | {fmt(ci(l))} | {fmt(ci(d))} |")
        lines.append("")
        out[scen] = {"best": best, "rows": rows, "neural": ci(neu), "fallback": ci(fb)}
    return out


# -- figures -------------------------------------------------------------------------
def figures(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    FIG.mkdir(parents=True, exist_ok=True)
    col = {"drape": "#2a6fb0", "collision": "#d9822b", "hang": "#3a9a5b"}
    sch = summ.get("schedules", {})
    if sch:
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=False)
        for ax, budget in zip(axes, (0.5, 0.25)):
            for scen in SCEN:
                if scen not in sch or budget not in sch[scen]:
                    continue
                rows = sch[scen][budget]["rows"]
                h = [rows[n]["handoffs"] for n in rows]
                m = np.array([rows[n]["final"] for n in rows])
                ax.plot(h, m[:, 0], "o-", ms=3, color=col[scen], label=scen)
                ax.fill_between(h, m[:, 1], m[:, 2], color=col[scen], alpha=0.2, lw=0)
            ax.set_xscale("log"); ax.set_xlabel("solver hand-offs per rollout")
            ax.set_title(f"fallback budget fixed at {budget:.0%}")
        axes[0].set_ylabel("final position error (m)")
        axes[0].legend(frameon=False)
        fig.tight_layout(); fig.savefig(FIG / "fig_handoffs.pdf"); plt.close(fig)
    plc = summ.get("placement", {})
    if plc and sch:
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.2), sharey=False)
        for ax, (b, nmax) in zip(axes, ((0.5, 180), (0.25, 90))):
            for scen in SCEN:
                o = plc.get(f"{scen}_{b}")
                if not o:
                    continue
                xs = [int(k.split("_s")[1]) for k in o["curve"]]
                ax.plot(xs, list(o["curve"].values()), "o-", ms=3, color=col[scen], label=scen)
                inter = np.mean(sch[scen][b]["rows"][nmax]["final_per_clip"])
                ax.axhline(inter, color=col[scen], ls="--", lw=0.9)
            ax.set_xlabel("start frame of the single fallback block")
            ax.set_title(f"one block, {b:.0%} budget (dashed: interleaved)")
        axes[0].set_ylabel("final position error (m)")
        axes[0].legend(frameon=False)
        fig.tight_layout(); fig.savefig(FIG / "fig_placement.pdf"); plt.close(fig)
    tr = summ.get("transient", {})
    if tr:
        fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
        for ax, key, title in zip(axes, ("to_fallback", "to_neural"),
                                  ("into fallback", "into emulator")):
            for scen in SCEN:
                if scen not in tr:
                    continue
                m = np.array(tr[scen][key]) * 1e3
                s = np.arange(len(m))
                ax.plot(s, m[:, 0], "o-", ms=2.5, color=col[scen], label=scen)
                ax.fill_between(s, m[:, 1], m[:, 2], color=col[scen], alpha=0.2, lw=0)
            ax.axhline(0, color="0.5", lw=0.6)
            ax.set_xlabel("frames since hand-off"); ax.set_title(title)
        axes[0].set_ylabel("excess growth (mm/frame)")
        axes[0].legend(frameon=False, fontsize=6)
        fig.tight_layout(); fig.savefig(FIG / "fig_transient.pdf"); plt.close(fig)
    pol = summ.get("policies", {})
    if pol:
        fig, axes = plt.subplots(1, len(pol), figsize=(2.3 * len(pol), 2.2))
        axes = np.atleast_1d(axes)
        mk = {"naive": "o", "burst5": "v", "burst20": "^", "burst50": "s", "hyst": "D"}
        for ax, (scen, p) in zip(axes, pol.items()):
            for n, r in p["rows"].items():
                if "_strain_max_" not in n:
                    continue
                kind = n.split("_")[0]
                sc = ax.scatter(r["sw"], r["final"][0], c=[r["fb"]], vmin=0, vmax=1, cmap="viridis",
                                marker=mk[kind], s=16)
            ax.axhline(p["neural"][0], color="k", lw=0.7, ls="--")
            ax.axhline(p["fallback"][0], color="k", lw=0.7, ls=":")
            ax.set_title(scen); ax.set_xlabel("hand-offs")
        axes[0].set_ylabel("final error (m)")
        fig.colorbar(sc, ax=axes.tolist(), label="fallback fraction", shrink=0.8)
        fig.savefig(FIG / "fig_policies.pdf", bbox_inches="tight"); plt.close(fig)
    det = summ.get("detector", {})
    if det:
        fig, ax = plt.subplots(figsize=(3.3, 2.0))
        w = 0.2
        for i, s in enumerate(SIGNALS):
            v = [det[sc]["fwd"][s] for sc in SCEN if sc in det]
            ax.bar(np.arange(len(v)) + (i - 1.5) * w, v, w, label=s.replace("_", " "))
        ax.set_xticks(range(len(det))); ax.set_xticklabels([s for s in SCEN if s in det])
        ax.axhline(0.5, color="0.5", lw=0.6); ax.set_ylim(0.3, 1.0); ax.set_ylabel("AUROC (imminent growth)")
        ax.legend(frameon=False, fontsize=6, ncol=2)
        fig.tight_layout(); fig.savefig(FIG / "fig_detector.pdf"); plt.close(fig)


def placement_table(pl, sch, lines):
    """One fallback block slid across the window vs the most fragmented schedule.
    The block start is chosen on the tuning clips and scored on the test clips."""
    lines.append("## Placement: best single block vs interleaving (test clips)\n")
    lines.append("| scenario | budget | best block (start) | worst block | interleaved | interleaved minus best block |")
    lines.append("|---|---|---|---|---|---|")
    out = {}
    for scen in SCEN:
        clips = clips_all = pl.get(scen, {})
        if not clips:
            continue
        for b, nmax in ((0.5, 180), (0.25, 90)):
            keys = sorted({k for v in clips.values() for k in v["runs"] if k.startswith(f"b{b}_")},
                          key=lambda k: int(k.split("_s")[1]))
            tune = {k: v for k, v in clips.items() if v["split"] == "tune"}
            test = {k: v for k, v in clips.items() if v["split"] == "test"}
            mt = {k: np.mean([v["runs"][k]["l2"][-1] for v in tune.values()]) for k in keys}
            best = min(mt, key=mt.get)
            curve = {k: float(np.mean([v["runs"][k]["l2"][-1] for v in clips_all.values()])) for k in keys}
            worst = max(curve, key=curve.get)
            bl = [test[sd]["runs"][best]["l2"][-1] for sd in test]
            il = [np.mean([sch[scen][sd]["runs"][f"b{b}_n{nmax}_p{p}"]["l2"][-1] for p in (0, 1)]) for sd in test]
            d = np.array(il) - np.array(bl)
            lines.append(f"| {scen} | {b:.0%} | {fmt(ci(bl))} (s={best.split('_s')[1]}) | "
                         f"{curve[worst]:.3f} (s={worst.split('_s')[1]}) | {fmt(ci(il))} | {fmt(ci(d))} |")
            out[f"{scen}_{b}"] = {"curve": curve, "best": best, "block": ci(bl), "inter": ci(il), "diff": ci(d)}
    lines.append("")
    for k, o in out.items():
        lines.append(f"- {k}: " + ", ".join(f"s{c.split('_s')[1]}={v:.3f}" for c, v in o["curve"].items()))
    lines.append("")
    return out


def seeds_table(dirs: list[str], lines):
    """Emulator / fallback / schedule endpoints for each training seed."""
    import os
    lines.append("## Training-seed check (all 36 clips, 50% budget, final L2)\n")
    lines.append("| seed | scenario | emulator | fallback | 1 block early / late | 10 hand-offs | 360 hand-offs |")
    lines.append("|---|---|---|---|---|---|---|")
    global RES
    keep = RES
    for d in dirs:
        RES = ROOT / "results" / d
        base, sch = load("baselines"), load("schedules")
        for scen in SCEN:
            if scen not in base or scen not in sch:
                continue
            m = lambda dd, k: np.mean([v["runs"][k]["l2"][-1] for v in dd[scen].values()])
            row = [m(base, "neural"), m(base, "fallback"), m(sch, "b0.5_n1_p0"), m(sch, "b0.5_n1_p1"),
                   np.mean([m(sch, f"b0.5_n5_p{p}") for p in (0, 1)]),
                   np.mean([m(sch, f"b0.5_n180_p{p}") for p in (0, 1)])]
            lines.append(f"| {d} | {scen} | {row[0]:.3f} | {row[1]:.3f} | {row[2]:.3f} / {row[3]:.3f} | "
                         f"{row[4]:.3f} | {row[5]:.3f} |")
    RES = keep
    lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", action="store_true")
    args = ap.parse_args()
    base = load("baselines")
    if args.thresholds:
        th = thresholds(base)
        (RES / "thresholds.json").write_text(json.dumps(th, indent=1))
        print(json.dumps(th, indent=1))
        return
    lines = ["# AAAI suite results\n"]
    summ = {"baselines": baseline_table(base, lines), "detector": detector_table(base, lines)}
    sch = load("schedules")
    if sch:
        summ["schedules"] = schedule_table(sch, lines)
        summ["transient"] = transient(sch, base)
    pl = load("placement")
    if pl and sch:
        summ["placement"] = placement_table(pl, sch, lines)
    import os
    seed_dirs = [d for d in os.environ.get("AAAI_SEEDS", "").split(",") if d]
    if seed_dirs:
        seeds_table([RES.name] + seed_dirs, lines)
    pol = load("policies")
    if pol:
        summ["policies"] = policy_table(pol, base, lines)
    for t in ("torch", "mpm"):
        p = RES / "timing" / f"{t}.json"
        if p.exists():
            summ[f"timing_{t}"] = json.loads(p.read_text())
    (RES / "summary.md").write_text("\n".join(lines))
    (RES / "summary.json").write_text(json.dumps(summ, indent=1, default=lambda o: None))
    figures(summ)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
