# Audit results

## Placement: one fallback block slid across the window vs interleaving

Block start chosen on the tuning clips, scored on the test clips. Interleaved = the most fragmented schedule (phase-averaged), no tuning.

| scenario | budget | best block (start, chosen on tune) | worst block | interleaved | interleaved minus best block (paired) |
|---|---|---|---|---|---|
| collision | 50% | 0.152 [0.139, 0.166] (s=220) | 0.247 (s=40) | 0.152 [0.138, 0.166] | -0.000 [-0.001, 0.001] |
| collision | 25% | 0.168 [0.154, 0.182] (s=250) | 0.309 (s=70) | 0.223 [0.207, 0.238] | 0.054 [0.051, 0.057] |
| drape | 50% | 0.110 [0.098, 0.124] (s=40) | 0.229 (s=220) | 0.110 [0.100, 0.123] | 0.001 [-0.005, 0.006] |
| drape | 25% | 0.148 [0.125, 0.175] (s=100) | 0.250 (s=310) | 0.161 [0.141, 0.183] | 0.014 [0.000, 0.028] |
| hang | 50% | 0.134 [0.133, 0.135] (s=40) | 0.245 (s=220) | 0.144 [0.143, 0.146] | 0.011 [0.010, 0.011] |
| hang | 25% | 0.180 [0.179, 0.181] (s=130) | 0.233 (s=280) | 0.190 [0.189, 0.191] | 0.010 [0.009, 0.012] |

Error vs block start (all 36 clips, final L2):

- collision 50%: s40=0.247, s60=0.240, s80=0.226, s100=0.208, s120=0.199, s140=0.183, s160=0.185, s180=0.181, s200=0.166, s220=0.159
- collision 25%: s40=0.282, s70=0.309, s100=0.281, s130=0.235, s160=0.214, s190=0.202, s220=0.177, s250=0.175, s280=0.185, s310=0.200
- drape 50%: s40=0.108, s60=0.108, s80=0.110, s100=0.116, s120=0.130, s140=0.155, s160=0.184, s180=0.204, s200=0.219, s220=0.229
- drape 25%: s40=0.204, s70=0.155, s100=0.145, s130=0.170, s160=0.194, s190=0.213, s220=0.228, s250=0.240, s280=0.247, s310=0.250
- hang 50%: s40=0.134, s60=0.135, s80=0.135, s100=0.139, s120=0.157, s140=0.187, s160=0.206, s180=0.225, s200=0.241, s220=0.245
- hang 25%: s40=0.186, s70=0.184, s100=0.182, s130=0.181, s160=0.186, s190=0.202, s220=0.214, s250=0.222, s280=0.233, s310=0.231

## Decomposition: v4 conditions -> v5, drape (18 clips, 50% budget)

| condition | emulator | fallback | 1 block (early / late) | 5 bursts | 18 | 90 | 180 | rollouts > 0.5 m |
|---|---|---|---|---|---|---|---|---|
| A_v4 | 0.192 | 0.121 | 0.325 / 0.120 | 1.981 | 1.858 | 1.901 | 1.894 | 67% |
| B_v4data_newprotocol | 0.117 | 0.234 | 1.099 / 0.207 | 1.838 | 1.850 | 1.900 | 1.893 | 74% |
| C_v5data_laggedtarget | 0.313 | 0.129 | 0.149 / 0.218 | 0.207 | 0.207 | 0.138 | 0.160 | 0% |
| D_v5data_fixedtarget | 0.371 | 0.129 | 0.144 / 0.273 | 0.152 | 0.142 | 0.122 | 0.123 | 0% |
| E_v5_final | 0.273 | 0.129 | 0.110 / 0.232 | 0.133 | 0.127 | 0.109 | 0.110 | 0% |

## Fallback convergence: 30 vs 100 vs 300 CG iterations (fallback alone, 6 clips)

| scenario | final L2 it30 | it100 | it300 | max particle gap it30 vs it300 (m) |
|---|---|---|---|---|
| collision | 0.1691 | 0.0356 | 0.0562 | 0.2222 |
| drape | 0.1234 | 0.1334 | 0.1311 | 0.2100 |
| hang | 0.1065 | 0.0472 | 0.0474 | 0.1211 |
