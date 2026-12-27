# When to Hand Off: Solver Switching in Hybrid Neural–Physics Cloth Simulation

Code, configs, the trained emulator, and the result summaries for:

> Sanjana Salkar and Prathamesh Dinesh Joshi. **When to Hand Off: An Empirical Study of Solver Switching in Hybrid Neural–Physics Cloth Simulation.** AI2ASE Workshop at AAAI 2027. Non-archival. The paper is in [`paper/main.pdf`](paper/main.pdf).

A hybrid simulator runs a learned emulator by default and hands some frames to a numerical solver. A common intuition says hand-offs should be rare, because each one gives a solver a state the other produced. We test this on a membrane cloth model with three components:

- an MLS-MPM reference;
- a MeshGraphNets-style graph-network emulator;
- an implicit mass–spring fallback.

Detector-free schedules fix the physics budget exactly. They vary either the number of hand-offs (2 to 360 per 400-frame rollout) or the position of a single fallback block. Findings:

- We measure **no error transient after a switch**.
- Where the physics frames go matters a great deal.
- **Frequent interleaving** comes within 0.01 m of the best single block, or beats it, without needing to know where that block should go.
- Detector-gated hysteresis routing loses to its own bursts placed at random.

At this resolution the converged fallback costs more per frame than the reference, so this is an accuracy study, not a speed result.

## What is in this repository

| Path | Contents |
|---|---|
| `src/` | Reference solver (`mpm_cloth.py`, Taichi), implicit fallback (`cloth_implicit*.py`), contact layer, data pipeline with scene features (`data.py`), graph network (`neural_solver.py`), training (`train.py`), hybrid and detector code |
| `scripts/` | Data generation (`generate_dataset*.py`), training on Modal (`train_modal.py`), npz→mmap conversion, checkpoint loading (`eval_rollout.py`) |
| `experiments/aaai_suite.py` | Every experiment in the paper, as stages run on [Modal](https://modal.com) A10G GPUs |
| `experiments/aaai_analyze.py` | Tables, bootstrap intervals, AUROC, and Figures 1–3 from the raw results |
| `experiments/aaai_render.py` | Figure 4 (qualitative frames) |
| `experiments/aaai_audit_analyze.py` | Placement sweep, the Table 6 decomposition, and the CG-iteration study |
| `experiments/fallback_timing.py` | Fallback CG solve timing at 30 / 100 / 300 iterations |
| `configs/` | `mpm.yaml` (reference physics, E·h = 1 kN/m), `gnn.yaml` (emulator and training), `mpm_v4.yaml` (the earlier configuration, Table 6 rows A–B) |
| `results/index_heldout_fb300.csv` | The 108 held-out clips (36 per scenario): seeds, tune/test split, per-clip `config_hash` |
| `results/aaai_fb300/` | `summary.md` / `summary.json` (every number in the paper), `thresholds.json`, `run_configs.json`, `timing/` |
| `results/aaai/audit_summary.md` | Placement, decomposition, and CG-study tables |
| `results/checkpoints/gnn_v2scene_pf5/best.pt` | The trained emulator used for all main results (training seed 0, 0.85M parameters) |
| `paper/` | LaTeX source of the camera-ready and its figures (`./build.sh`, pdfLaTeX) |
| `tests/` | Unit tests (`pytest`; CPU only) |

The raw per-clip results are about 140 MB compressed, so they are not in git. They are a release asset, `when-to-hand-off-raw-results.tar.gz`, on the [Releases page](https://github.com/sanjanacoder/when-to-hand-off/releases). The asset contains `results/aaai_fb300/{baselines,schedules,placement,policies,qual}`, the training-seed runs `results/aaai_fb300_s1`, `_s2`, and the audit runs under `results/aaai/`. The `.npz` files hold pickled object arrays, so load them with `numpy.load(..., allow_pickle=True)`.

## Setup

Python 3.11.

```bash
pip install -r requirements.txt
pytest                      # CPU unit tests; a few minutes
```

## Quick path: tables and figures from the archived results (CPU, minutes)

```bash
# download when-to-hand-off-raw-results.tar.gz from the Releases page, then, at the repo root:
tar -xzf when-to-hand-off-raw-results.tar.gz

AAAI_SEEDS=aaai_fb300_s1,aaai_fb300_s2 python experiments/aaai_analyze.py
python experiments/aaai_render.py           # Figure 4
python experiments/aaai_audit_analyze.py    # results/aaai/audit_summary.md
python experiments/aaai_audit_analyze.py cg # CG-iteration study
```

`aaai_analyze.py` rewrites `results/aaai_fb300/summary.md`, which should come out byte-identical to the committed file. Figures go to `paper/figures/`.

| Paper | Source in `summary.md` / script |
|---|---|
| Table 1, Figure 1 | Baselines and controlled switching (`aaai_analyze.py`) |
| Figure 2, Table 2 | Placement (`aaai_analyze.py`) |
| Figure 3 | Hand-off transient (`aaai_analyze.py`) |
| Tables 3–4 | Detector-gated routing and detector AUROC (`aaai_analyze.py`) |
| Table 5 | Training-seed check (`aaai_analyze.py` with `AAAI_SEEDS`) |
| Table 6, CG claims | `aaai_audit_analyze.py` |
| Figure 4 | `aaai_render.py` |
| Cost paragraph | `results/aaai_fb300/timing/*.json` |

## Full path: regenerate everything (Modal account and GPUs)

All numbers in the paper were produced in October 2026:

- data generation on Modal T4 GPUs;
- training and every experiment on Modal A10G GPUs, against a Modal volume named `cloth-mpm-trajectories`.

That volume no longer exists, so the data have to be regenerated. The exact package versions inside the containers were not recorded; the images pin only ranges (CUDA 12.1 runtime, `torch>=2.6`, `numpy>=1.26,<2.2`, `taichi>=1.7,<2.0`). GPU atomics and the chaotic folding dynamics mean regenerated references will not be bit-identical. The paper notes that rollouts are sensitive at the centimetre level, so expect small differences.

```bash
pip install modal && modal setup
modal volume create cloth-mpm-trajectories
```

**1. Data** (`cloth_v2`, 0.5 s clips):

```bash
# training: 1,000 drape (seeds 0-999) + 1,000 collision (seeds 200000-200999)
modal run --detach scripts/generate_dataset_modal.py --out-root cloth_v2 --n-drape 1000 --n-collision 1000 --duration 0.5
# held-out drape + collision (seeds 50000-50035, 250000-250035)
modal run --detach scripts/generate_dataset_modal.py --out-root cloth_v2 --n-drape 36 --n-collision 36 --seed-offset 50000 --duration 0.5
# held-out hang, never used in training (seeds 360000-360035)
modal run --detach scripts/generate_dataset_modal.py --out-root cloth_v2 --n-drape 0 --n-collision 0 --n-hang 36 --seed-offset 60000 --duration 0.5
modal run scripts/generate_dataset_modal.py --out-root cloth_v2 --rebuild-only
```

Compare the regenerated clips' `config_hash` with `results/index_heldout_fb300.csv`.

**2. Emulator.** Either upload the shipped checkpoint:

```bash
modal volume put cloth-mpm-trajectories results/checkpoints/gnn_v2scene_pf5/best.pt results/checkpoints/gnn_v2scene_pf5/best.pt
```

or retrain it, and seeds 1 and 2 for Table 5:

```bash
modal run scripts/train_modal.py --prepare-only --src-root cloth_v2 --mmap-subdir cloth_v2_mmap --train-seeds-only --scenarios drape,collision
modal run --detach scripts/train_modal.py --config configs/gnn.yaml --gpu A10G --batch-size 32 --window 5 --epochs 8 \
    --max-train-frames 50000 --scene-features --mmap-subdir cloth_v2_mmap --name gnn_v2scene_pf5
# repeat with: --seed 1 --name gnn_v2scene_pf5_s1   and   --seed 2 --name gnn_v2scene_pf5_s2
```

The shipped seed-0 model was trained without `--seed`, so it used `run.seed` from `configs/gnn.yaml`.

**3. Experiments** (`experiments/aaai_suite.py`; each stage runs detached, and you fetch results with `modal volume get cloth-mpm-trajectories results/aaai_fb300 results/`):

```bash
S=experiments/aaai_suite.py
modal run $S --stage manifest
modal run --detach $S --stage baselines
python experiments/aaai_analyze.py --thresholds                      # -> results/aaai_fb300/thresholds.json
modal run --detach $S --stage schedules
modal run --detach $S --stage placement
modal run --detach $S --stage policies --thresholds results/aaai_fb300/thresholds.json
modal run --detach $S --stage timing --configs results/aaai_fb300/run_configs.json
modal run --detach $S --stage qual   --configs results/aaai_fb300/run_configs.json
# training seeds 1 and 2 (Table 5)
for s in 1 2; do
  modal run --detach $S --stage baselines --ckpt results/checkpoints/gnn_v2scene_pf5_s$s/best.pt --tag _s$s
  modal run --detach $S --stage schedules --ckpt results/checkpoints/gnn_v2scene_pf5_s$s/best.pt --tag _s$s
done
modal run --detach $S --stage audit        # placement / decomposition / CG study
modal run experiments/fallback_timing.py
```

Then run the analysis commands from the quick path. A fresh audit run writes to `results/aaai_fb300/audit`, so pass `AAAI_AUDIT=aaai_fb300/audit` to `aaai_audit_analyze.py`.

## Known limits of reproduction

- Rows A–C of Table 6 use the earlier simulator configuration's held-out clips and an intermediate checkpoint (`gnn_v2_pf5`). Neither survives, so those rows can be re-analysed only from the archived results.
- `results/aaai_fb300/run_configs.json` was written by hand, not by a script. It lists the configurations the `timing` and `qual` stages run.
- Accuracy is measured with the emulator in fp32; timing uses fp16 with `torch.compile`.

## Citation

```bibtex
@inproceedings{salkar2027handoff,
  title     = {When to Hand Off: An Empirical Study of Solver Switching in Hybrid Neural--Physics Cloth Simulation},
  author    = {Salkar, Sanjana and Joshi, Prathamesh Dinesh},
  booktitle = {AI2ASE Workshop at AAAI},
  year      = {2027},
  note      = {Non-archival}
}
```

## License

MIT; see [LICENSE](LICENSE). Contact: sanjanacoder@gmail.com.
