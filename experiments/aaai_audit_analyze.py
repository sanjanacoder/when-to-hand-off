"""Analysis of the audit stage (results/aaai/audit/*.npz):

  placement  single fallback block slid across the window vs interleaving
  decomp     v4 -> v5 conditions A..E on drape (which fix flips the result)
  cg         fallback with 30 / 100 / 300 CG iterations

  python experiments/aaai_audit_analyze.py   # -> results/aaai/audit_summary.md
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import aaai_analyze as A

ROOT = Path(__file__).resolve().parents[1]
# The archived audit outputs live in results/aaai/audit. A fresh run of
# `aaai_suite.py --stage audit` writes to results/aaai_fb300/audit on the volume;
# point AAAI_AUDIT at that directory (relative to results/) to analyse it.
AUD = ROOT / "results" / __import__("os").environ.get("AAAI_AUDIT", "aaai/audit")
# The archived audit (placement comparison) was run against the schedules in
# results/aaai, not the paper's main run, so point aaai_analyze.load() there.
A.RES = ROOT / "results" / __import__("os").environ.get("AAAI_AUDIT_SCHED", "aaai")
F = A.fmt


def load(task: str) -> dict:
    out: dict = {}
    for f in sorted(AUD.glob(f"{task}_*.npz")):
        tag, scen, _lo = f.stem.split("_", 1)[1].rsplit("_", 2)   # <task>_<tag>_<scen>_<lo>

        out.setdefault((tag, scen), {}).update(np.load(f, allow_pickle=True)["res"].item())
    return out


def placement(lines):
    pl = load("placement")
    sch = A.load("schedules")
    lines.append("## Placement: one fallback block slid across the window vs interleaving\n")
    lines.append("Block start chosen on the tuning clips, scored on the test clips. "
                 "Interleaved = the most fragmented schedule (phase-averaged), no tuning.\n")
    lines.append("| scenario | budget | best block (start, chosen on tune) | worst block | interleaved | interleaved minus best block (paired) |")
    lines.append("|---|---|---|---|---|---|")
    out = {}
    for (tag, scen), clips in sorted(pl.items()):
        for b, nmax in ((0.5, 180), (0.25, 90)):
            keys = sorted({k for v in clips.values() for k in v["runs"] if k.startswith(f"b{b}_")},
                          key=lambda k: int(k.split("_s")[1]))
            tune = {k: v for k, v in clips.items() if v["split"] == "tune"}
            test = {k: v for k, v in clips.items() if v["split"] == "test"}
            mt = {k: np.mean([v["runs"][k]["l2"][-1] for v in tune.values()]) for k in keys}
            best = min(mt, key=mt.get)
            curve = {k: np.mean([v["runs"][k]["l2"][-1] for v in clips.values()]) for k in keys}
            worst = max(curve, key=curve.get)
            bl = [test[s]["runs"][best]["l2"][-1] for s in test]
            il = [np.mean([sch[scen][s]["runs"][f"b{b}_n{nmax}_p{p}"]["l2"][-1] for p in (0, 1)])
                  for s in test]
            d = np.array(il) - np.array(bl)
            lines.append(f"| {scen} | {b:.0%} | {F(A.ci(bl))} (s={best.split('_s')[1]}) | "
                         f"{curve[worst]:.3f} (s={worst.split('_s')[1]}) | {F(A.ci(il))} | {F(A.ci(d))} |")
            out[(scen, b)] = {"curve": curve, "best": best, "block": A.ci(bl), "inter": A.ci(il), "diff": A.ci(d)}
    lines.append("")
    lines.append("Error vs block start (all 36 clips, final L2):\n")
    for (scen, b), o in out.items():
        lines.append(f"- {scen} {b:.0%}: " + ", ".join(f"s{k.split('_s')[1]}={v:.3f}" for k, v in o["curve"].items()))
    lines.append("")
    return out


def decomp(lines):
    dc = load("decomp")
    lines.append("## Decomposition: v4 conditions -> v5, drape (18 clips, 50% budget)\n")
    lines.append("| condition | emulator | fallback | 1 block (early / late) | 5 bursts | 18 | 90 | 180 | rollouts > 0.5 m |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    order = ["A_v4", "B_v4data_newprotocol", "C_v5data_laggedtarget", "D_v5data_fixedtarget", "E_v5_final"]
    out = {}
    for tag in order:
        clips = dc.get((tag, "drape"), {})
        if not clips:
            continue
        m = lambda k: np.mean([v["runs"][k]["l2"][-1] for v in clips.values()])
        ph = lambda n: np.mean([m(f"n{n}_p{p}") for p in (0, 1)])
        blow = np.mean([v["runs"][k]["l2"][-1] > 0.5 for v in clips.values() for k in v["runs"]])
        row = [m("neural"), m("fallback"), m("n1_p0"), m("n1_p1")] + [ph(n) for n in (5, 18, 90, 180)]
        out[tag] = row
        lines.append(f"| {tag} | {row[0]:.3f} | {row[1]:.3f} | {row[2]:.3f} / {row[3]:.3f} | "
                     + " | ".join(f"{x:.3f}" for x in row[4:]) + f" | {blow:.0%} |")
    lines.append("")
    return out


def cg(lines):
    c = load("cg")
    lines.append("## Fallback convergence: 30 vs 100 vs 300 CG iterations (fallback alone, 6 clips)\n")
    lines.append("| scenario | final L2 it30 | it100 | it300 | max particle gap it30 vs it300 (m) |")
    lines.append("|---|---|---|---|---|")
    for (tag, scen), clips in sorted(c.items()):
        f = lambda it: np.mean([v["runs"][f"it{it}"]["l2"][-1] for v in clips.values()])
        gap = max(float(np.abs(v["runs"]["it30"]["traj"].astype(float) - v["runs"]["it300"]["traj"].astype(float)).max())
                  for v in clips.values())
        lines.append(f"| {scen} | {f(30):.4f} | {f(100):.4f} | {f(300):.4f} | {gap:.4f} |")
    lines.append("")


def main():
    lines = ["# Audit results\n"]
    placement(lines)
    decomp(lines)
    cg(lines)
    (ROOT / "results" / "aaai" / "audit_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()


def cgstudy():
    """Fallback convergence: fixed iteration counts vs tolerance-based solves.
    Reference trajectory = 3000 fixed iterations."""
    c = load("cgstudy")
    lines = ["## Fallback CG convergence study (fallback alone; 3 clips per scenario)\n",
             "| scenario | variant | final L2 to MPM | mean iters/step | max particle gap to it3000 (m) |",
             "|---|---|---|---|---|"]
    for (tag, scen), clips in sorted(c.items()):
        variants = list(next(iter(clips.values()))["runs"].keys())
        for var in variants:
            fin = np.mean([v["runs"][var]["l2"][-1] for v in clips.values()])
            gap = max(float(np.abs(v["runs"][var]["traj"].astype(float)
                                   - v["runs"]["it3000"]["traj"].astype(float)).max())
                      for v in clips.values())
            it = (np.mean([v["runs"][var]["iters"].mean() for v in clips.values()])
                  if "iters" in next(iter(clips.values()))["runs"][var] else float(var[2:]))
            lines.append(f"| {scen} | {var} | {fin:.4f} | {it:.0f} | {gap:.4f} |")
    return lines


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "cg":
    out = "\n".join(cgstudy())
    print(out)
