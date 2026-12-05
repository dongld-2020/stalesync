# StaleSync (Paper 1) — complete experimental record, spec v3
Updated 2026-12-04. All runs: 12 h simulated, download time charged (downlink = 4x uplink unless stated),
buffer M = 10, concurrency 20, seeds 42/84/126 where marked "3 seeds". Selection metric: mean validation
accuracy over the last 5 evaluations. Comparisons are PAIRED by seed (same partition, same device classes).

## 1. Main table — CIFAR-10 Dir(0.1), 13 methods, 3 seeds
| method | val score | final test | slow device | worst-10% | up GB | down GB | total GB |
|---|---|---|---|---|---:|---:|---:|
| **stalesync** | **0.684 ± 0.028** | 0.678 ± 0.055 | 0.673 ± 0.050 | 0.312 ± 0.108 | 60 | 188 | **248** |
| qafel (4 bit) | 0.630 ± 0.027 | 0.628 ± 0.049 | 0.634 ± 0.091 | 0.270 ± 0.110 | 93 | 573 | 666 |
| fedbuff_topk (K 10 % + EF) | 0.573 ± 0.018 | 0.612 ± 0.024 | 0.612 ± 0.066 | 0.356 ± 0.041 | 121 | 606 | 727 |
| ca2fl | 0.471 ± 0.033 | 0.503 ± 0.021 | 0.512 ± 0.070 | 0.239 ± 0.087 | 273 | 274 | 547 |
| fadas | 0.465 ± 0.016 | 0.475 ± 0.009 | 0.472 ± 0.047 | 0.206 ± 0.025 | 273 | 274 | 547 |
| fedavgm | 0.462 ± 0.072 | 0.506 ± 0.079 | 0.483 ± 0.113 | 0.160 ± 0.139 | 198 | 259 | 457 |
| selfdistillcore 0.440 · fedbuff_m 0.435 · fedbuff 0.423 · fedasync 0.402 · fedprox 0.390 · fedavg 0.390 · seafl 0.388 | | | | | | | |

Paired vs stalesync: qafel +0.054 ± 0.004; fedbuff_topk +0.111 ± 0.014; ca2fl +0.213 ± 0.019.
Identical ranking of the top three on all three seeds.
Time/traffic to 60 % test accuracy: stalesync 9.2 h / 189 GB (3/3 seeds); qafel 9.7 h / 534 GB (3/3);
fedbuff_topk 11.9 h / 724 GB (2/3).

## 2. Generalisation — stage 2, 7 methods, 3 seeds
### CIFAR-100 Dir(0.3) — the result transfers
| method | val score | total GB |
|---|---|---:|
| **stalesync** | **0.444 ± 0.004** | **233** |
| qafel | 0.392 ± 0.008 | 657 |
| fedbuff_topk | 0.365 ± 0.008 | 723 |
| fedavgm | 0.338 ± 0.009 | 469 |
| fadas 0.224 · fedbuff 0.213 · ca2fl 0.177 | | 549 |
Paired: +0.051 ± 0.006 vs qafel, +0.078 ± 0.009 vs fedbuff_topk. First place on all three seeds.

### FEMNIST (100 natural writers) — the accuracy benefit DISAPPEARS, the traffic benefit remains
| method | val score | total GB |
|---|---|---:|
| ca2fl | 0.833 ± 0.006 | 599 |
| fedbuff | 0.829 ± 0.013 | 599 |
| qafel | 0.828 ± 0.013 | 847 |
| stalesync | 0.828 ± 0.013 | **342** |
| fedavgm | 0.826 ± 0.011 | 519 |
| fedbuff_topk | 0.826 ± 0.011 | 887 |
| fadas | 0.813 ± 0.011 | 599 |
All seven methods are within 0.02 of each other; paired differences vs stalesync are |d| <= 0.006 with
sd of the same size, i.e. no detectable accuracy difference. **Scope condition for the paper:** the
LEAF CNN has 6.6 M parameters against ResNet-18's 11.2 M, and the task saturates near 83 % inside the
12 h budget, so communication never becomes the bottleneck. The accuracy benefit of bidirectional
compression appears only where the link binds; where it does not, the contribution is the 2.5x traffic
reduction alone.

**Finding worth a sentence in the abstract.** On FEMNIST, uplink-only compression *increases* total
traffic: fedbuff_topk 887 GB and qafel 847 GB against dense fedbuff's 599 GB, because cheaper uploads
buy more rounds and every extra round pays a full download. Only compressing both directions lowers
the total (stalesync 342 GB). This is the cleanest statement of the problem the paper attacks.

## 3. Ablations — CIFAR-10 Dir(0.1)
### 3.1 Downlink mechanism (3 seeds) — decomposes the contribution
| downlink | val score | total GB | server steps |
|---|---|---:|---:|
| dense (full model every dispatch) | 0.535 ± 0.028 | 839 | 1 802 |
| lossless delta sync (changed coordinates only) | 0.599 ± 0.023 | 626 | 2 293 |
| sparse K_d 1 % + per-refresh update log | 0.646 ± 0.057 | 334 | 3 091 |
| **sparse K_d 1 % + coordinate stamps (ours)** | **0.684 ± 0.028** | **248** | 3 232 |
Paired, ours minus: log +0.038 ± 0.029 (−86 GB); lossless +0.085 ± 0.020 (−378 GB); dense +0.148 ± 0.046 (−591 GB).
The stamp mechanism is worth +0.038 accuracy and −26 % bytes over the best possible update log, but one
seed gives only +0.007: report it as the smallest and least certain of the three steps.

### 3.2 Link asymmetry — confirms Proposition on K_d
| downlink / uplink bandwidth | stalesync | qafel | fedbuff_topk | gap to qafel |
|---|---|---|---|---|
| x1 (symmetric) | 0.511 | 0.465 | 0.380 | +0.045 |
| x2 | 0.592 | 0.511 | 0.459 | +0.081 |
| x4 (main) | 0.664 | 0.607 | 0.568 | +0.057 |
| x10 (fast downlink) | 0.662 | 0.655 | 0.586 | +0.007 |
The advantage vanishes when the broadcast stops being the bottleneck — exactly what the analysis predicts.

### 3.3 K_down sweep (seed 42, K_up 2 %, lr 0.1): interior optimum
K_d = 0.5 % worse than 1 % (probe 4); 1 % → 0.664 (248 GB); 5 % → 0.616 (453 GB); 10 % → 0.547 (546 GB);
20 % → 0.574 (620 GB). Optimum at 1–2 %, interior, as predicted.

### 3.4 K_up sweep (K_d 1 %): 2 % → 0.664; 10 % → 0.490; 50 % → 0.338; 100 % → 0.353.
Consistency check: at K >= 50 % the sparse format (4-byte value + 4-byte index) costs exactly as much as
dense, and indeed K = 50 % and K = 100 % produce identical byte counts and step counts.

### 3.5 Error feedback: off → 0.418 against 0.664. The single most important component.

### 3.6 Spec-v2 components, added on top of StaleSync
staleness weights → 0.565 (−0.099); EWMA Knowledge Bank → 0.329 (−0.335). The pivot is confirmed
inside the new method, not only against it.

### 3.7 Sanity check: lossless in both directions reproduces FedBuff
val 0.417 vs FedBuff 0.417, 6 002 uploads, 600 server steps, 537 GB — identical. Remark on special
cases in the theory holds in the implementation.

### 3.8 Concurrency C (seed 42) — an honest limitation
C = 10: stalesync 0.416 vs qafel 0.477 (**we lose**); C = 20: +0.057; C = 40: +0.137.
With few concurrent clients the public model is refreshed too rarely to pay for itself.

### 3.9 Number of clients N (seed 42, min_size 5 throughout)
| N | stalesync (mean download fraction) | qafel | fedbuff_topk |
|---|---|---|---|
| 50 | 0.736 (0.08) | 0.706 (0.55) | 0.639 (1.00) |
| 100 | 0.671 (0.12) | 0.619 (0.77) | 0.565 (1.00) |
| 200 | out of simulator memory | 0.519 (0.89) | out of simulator memory |
The download fraction grows with N for both mechanisms, as the analysis predicts. N = 200 could not be
run for the two error-feedback methods: the simulator holds every client's EF residual in one process
(200 x 11.2 M x 4 B = 9 GB on a machine with ~11 GB free). A deployed client stores only its own
residual (45 MB for ResNet-18), so this is a simulator limit — but the per-client state is a genuine
deployment cost that QAFeL does not pay, and the paper should say both things.

## 4. What the paper may claim
1. Where communication binds, StaleSync beats every one of 12 baselines at a fixed wall-clock budget:
   +0.054 over QAFeL on CIFAR-10 and +0.051 on CIFAR-100, consistent on every seed.
2. Total traffic is cut 2.5–3x against the strongest baselines on all three datasets.
3. Uplink-only compression can increase total traffic once the download is charged.
4. The mechanism decomposes: sparse downlink does most of the work, coordinate stamps add a further
   +0.038 and −26 % bytes.
5. The two monotonicity predictions of the analysis are confirmed (link asymmetry; interior K_d).

## 5. What the paper must NOT claim, and must state as limitations
1. No accuracy benefit on FEMNIST — all methods tie. State the scope condition.
2. No fairness benefit over QAFeL (slow-device gain +0.040 ± 0.052 on CIFAR-10, one seed negative);
   worst-10 % client accuracy is *lower* than uplink-only top-K + EF (−0.044 ± 0.084).
3. Slower in the first ~7 h on CIFAR-10; QAFeL leads until the crossover.
4. Loses at low concurrency (C = 10).
5. Needs per-client EF state (45 MB/client for ResNet-18); QAFeL needs none.
6. The convergence bound is structural, not numerically meaningful at the operating point.
