# Data

The paper's trajectories are not stored here. They are generated into the Modal volume `cloth-mpm-trajectories` under `cloth_v2/` (see "Full path" in the top-level README).

Each clip is a `.npz` with per-frame particle positions, velocities and the scene metadata. Clips are 0.5 s long, logged at 1 ms per frame, with 4,096 particles. A `.row.json` sidecar per clip feeds the manifest (`index.csv`, and `index_heldout.csv` for the 108 held-out clips).

The unit tests write a few small smoke clips to `data/cloth_trajectories/`. That folder is ignored by git.
