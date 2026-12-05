# Spec v3 (DRAFT, 2026-11-22) — bidirectional compression for buffered asynchronous FL

Status: draft for the pivot decided after pilot v1 and the EF probe. Spec v2 (StaleBank with an EWMA
Knowledge Bank) stays in the repository as the documented negative result and as an ablation arm.

## 1. Why the pivot (evidence, CIFAR-10 Dir 0.1, seed 42, 12 h simulated, validation accuracy)
| Finding | Numbers |
|---|---|
| Uplink error feedback (EF) is the dominant factor | FedBuff+top-K 10%: 0.505 without EF, 0.680 with EF; K 5% + EF: 0.740 |
| The EWMA bank (server momentum) conflicts with EF | StaleBank+EF, K 10%: λ 0.9 → 0.600, λ 0.8 → 0.615, λ 0.5 → 0.636; FedBuff+top-K+EF (λ_eff = 0) → 0.680 |
| Quality weights are inert | q max/min ≈ 1.19, CV ≈ 5% |
| After uplink compression the downlink dominates | K 5%: 131 GB up vs 1,315 GB down; download time was not charged |

## 2. Method (working name: StaleSync; final name TBD)
Server state: true model `w`, public model `xhat` (also held by every client that has participated),
one version stamp per coordinate. Client state: its copy of `xhat` (version `v_k`), EF residual `e_k`.

1. **Dispatch** of client k at server version t: the server sends the coordinates with `stamp > v_k`
   (values of `xhat_t`); the client now holds `xhat_t`. Cost: `min(dense, n(4+4), 4n + d/8)` bytes
   for n coordinates; the first download is dense. The download therefore grows with the client's own
   gap `t - v_k` (union of the refreshes it missed, each coordinate once) and never exceeds the model.
2. **Local training** from `xhat_t`; upload `S_k = topK_up(Δ_k + e_k)`, `e_k ← Δ_k + e_k − S_k`.
3. **Buffered aggregation** (M updates): `w ← w + Σ_k a_k S_k` (FedBuff weights; staleness weights
   `s(τ) = (1+τ)^(-a)` kept as an option — to be decided by probe 2a).
4. **Public refresh**: `u = topK_down(w − xhat)`; `xhat[idx(u)] ← w[idx(u)]`; `stamp[idx(u)] ← t+1`.
   The unsent part of `w − xhat` stays in the gap and is re-offered at the next step (server-side
   counterpart of EF; "preserved central model"). `topK_down = 1` gives a lossless delta download.

Server memory O(d) beyond the model (public model + stamps): no per-client state and no update log.
Implemented in `code/stalebank/simulator.py` (`Downlink`), switch `compression.downlink: {mode: sync, topk: ...}`;
6 new unit tests (`proto/tests/test_downlink.py`), 112/112 pass.

## 3. Closest prior work (must be cited; baselines to add)
| Work | Relation | Difference to exploit |
|---|---|---|
| QAFeL — Ortega & Jafarkhani, "Asynchronous FL with bidirectional quantized communications and buffered aggregation" (ICML-FL workshop 2023; journal version arXiv 2410.00242) | Same skeleton: shared hidden state + compressed difference, buffered async. Appendix B.1 sketches a non-broadcast variant with a log of the last C_max updates | Quantizers, no uplink EF; broadcast mode by default; download cost not tied to staleness; download time not modelled; one small CNN on CelebA. **Mandatory baseline.** |
| GlueFL (He et al., 2022/MLSys 2023), STC (Sattler et al., 2019) | Synchronous downstream sparsification; stale clients must fetch all coordinates changed in skipped rounds | Synchronous; rely on sticky sampling / masks; no async buffer |
| Yang, Hou & Wu 2025 (arXiv 2504.19903) | Theory of uplink compression + EF + delay in async FL | Uplink only; dense broadcast |
| EF21-P / MCM (Gruntkowska et al. 2022; Philippenko & Dieuleveut 2021) | Theory of primal/downlink compression with a preserved model | Synchronous |

Honest novelty statement: the building blocks exist; the contribution would be (i) the coordinate-stamp
synchronisation whose download cost is coupled to each client's staleness with O(d) server memory,
(ii) uplink top-K + EF combined with compressed downlink under buffered asynchrony with a convergence
bound, and (iii) the first evaluation under a wall-clock model that charges both directions on
heterogeneous devices, with 12 baselines under an equal tuning budget — including the negative result
that server momentum hurts once EF is on. A full literature check (QAFeL journal version, 2024–2026
follow-ups) is required before this is claimed in the paper.

## 4. Known limitation to characterise, not hide
A client's download depends on the number of server steps between its own participations
(≈ N·M / concurrency-adjusted rate), not on τ alone. With N = 100 the gap is ≈ 10 steps, so
K_down = 5% gives a download of roughly 40% of the model; in cross-device regimes (large N) the
download tends to dense. Experiments must sweep N and concurrency.

## 5. Next experiments
- Probe 2 (running): weights-only test, K/lr edges, download-time sensitivity for five methods.
- Probe 3 (`scripts/run_probe3.sh`): download time ON; lossless sync and K_down ∈ {10, 5, 2}% against
  the dense-download control `dl_fbtk_K5_ef1_lr0.1` of probe 2.
- If probe 3 is positive: new pilot under the download-time model for all methods (equal budget),
  add QAFeL, then main runs + ablations; rewrite theory (contraction on both links) and the paper.

## 6. Probe 2 + 3 results (2026-11-23; CIFAR-10 Dir 0.1, seed 42, 12 h simulated, validation score)
Probe 2 (no download time unless "DL"):
- Weights only: StaleBank λ=0 + EF, K10, lr 0.03 → 0.650 with quality weights, 0.651 without; FedBuff+top-K+EF same K/lr → 0.673. Staleness and quality weights add nothing (spec v2 components are closed as a negative result).
- Edges: FedBuff+top-K+EF K2% → 0.763 (K5% 0.740); lr 0.3 → 0.741 (≈ lr 0.1).
- DL = download time charged, downlink 4× uplink: FedBuff+top-K+EF K5 falls 0.740 → 0.520 (uploads 29,395 → 15,586); CA2FL 0.471; FedAvgM 0.469; FedBuff 0.414.

Probe 3 (DL on; uplink top-K 5% + EF, lr 0.1):
| downlink | score | uploads | down GB | mean download / model | slow-device acc | worst-10% | time / total GB to 50% |
|---|---|---|---|---|---|---|---|
| dense (control) | 0.520 | 15,586 | 698 | 1.00 | 0.518 | 0.165 | 9.25 h / 592 |
| sync lossless | 0.541 | 17,131 | 609 | 0.79 | 0.551 | 0.141 | 8.75 h / 489 |
| sync K_down 10% | 0.590 | 19,600 | 471 | 0.54 | 0.526 | 0.246 | 7.75 h / 354 |
| sync K_down 5% | 0.604 | 21,645 | 365 | 0.38 | 0.578 | 0.207 | 7.25 h / 275 |
| sync K_down 2% | 0.670 | 24,519 | 228 | 0.21 | 0.702 | 0.343 | 7.00 h / 198 |
Positive and monotone in K_down (edge not reached). Early phase (first 4 h) shows no gain. One seed, lr tuned on the control only → probe 4 (seeds 84/126, K_down 1% / 0.5%, uplink K2%, lr 0.03) before the new pilot.

## 7. Probe 4 results (2026-11-24; download time charged; uplink top-K 5% + EF, lr 0.1)
| seed | dense download | sync K_down 2% | gain | down GB (dense → sync) | time to 50% (dense → sync) |
|---|---|---|---|---|---|
| 42 | 0.520 | 0.670 | +0.150 | 698 → 228 | 9.25 h → 7.0 h |
| 84 | 0.598 | 0.625 | +0.027 | 719 → 233 | 9.75 h → 7.5 h |
| 126 | 0.576 | 0.714 | +0.138 | 733 → 241 | 7.25 h → 5.0 h |
| mean ± sd | 0.565 ± 0.040 | 0.670 ± 0.045 | +0.105 | ≈ 3.1× less | ≈ 2.3 h earlier |
At 8 h the gap is +8 to +14 points on every seed. Seed-to-seed noise of the 12 h score is ≈ 0.04, so
single-seed differences below ≈ 0.05 are not meaningful (selection window widened to 5 evaluations).
Other runs (seed 42): K_down 1% → 0.640, 0.5% → 0.581 (optimum ≈ 1–2%); uplink K 2%: dense 0.515,
K_down 2% → 0.654, K_down 1% → 0.699; lr 0.03 → 0.606 (lr 0.1 better).

## 8. Pilot v2 (prepared 2026-11-24)
`scripts/make_pilot2.py` + `scripts/run_pilot2.sh`: 13 methods, 132 trials, download time charged
(downlink = 4× uplink), ≤ 16 trials per method, shared lr grid {0.003, 0.01, 0.03, 0.1}, selection =
mean validation accuracy of the last 5 evaluations at 12 h. New arms: `stalesync` (proposed:
K_up ∈ {2,5}% × K_down ∈ {1,2}%, EF on) and `qafel` (b ∈ {2,4,8} bits both ways, hidden state,
non-broadcast catch-up). Old StaleBank (EWMA bank) is dropped from the comparison and reported as a
negative result/ablation.
Assumption D-Q1 (to verify against the QAFeL code): quantiser = per-tensor uniform b-bit scalar
quantisation with nearest rounding. Unbiased QSGD with a 2-norm scale is not contractive for
10^6-dimensional tensors at 4 bits and made the hidden state diverge in our prototype.

## 9. Pilot v2 results (2026-11-28; 132/132 trials, 87 GPU-h; CIFAR-10 Dir 0.1, seed 42, download time charged)
Score = mean validation accuracy of the last 5 evaluations at 12 h simulated.
| rank | method | selected trial | score | total GB (up+down) | slow-device acc | time / GB to 55% |
|---|---|---|---|---|---|---|
| 1 | stalesync (proposed) | K_up 2%, K_down 1%, lr 0.1 | 0.664 | 238 | 0.656 | 9.25 h / 184 |
| 2 | qafel | 4 bit, lr 0.03 | 0.607 | 649 | 0.559 | 9.0 h / 487 |
| 3 | fedbuff_topk | K 10% + EF, lr 0.03 | 0.568 | 720 | 0.554 | 10.25 h / 612 |
| 4 | ca2fl | η 1.0, lr 0.01 | 0.469 | 537 | 0.453 | not reached |
| 5 | fedavgm | β 0.9, lr 0.01 | 0.463 | 464 | 0.460 | not reached |
| 6 | fadas | η 3e-5, lr 0.01 | 0.451 | 537 | 0.422 | not reached |
| 7–13 | selfdistillcore 0.425, fedbuff 0.417, fedbuff_m 0.409, fedprox 0.395, fedavg 0.394, fedasync 0.391, seafl 0.380 | | | | | |
Caveats to keep in the paper:
- Seed noise ≈ 0.04. The 16 stalesync trials span 0.55–0.66 and its top five are within 0.03; QAFeL's
  best two are 0.607 / 0.603. The +0.057 accuracy margin over QAFeL is NOT established by one seed
  (winner's-curse risk with 16 vs 12 trials). The robust differences are: 2.7× less total traffic than
  QAFeL (mean download 12–20% of the model vs 77%), and +10 / +20 points over uplink-only and dense methods.
- Uplink-only compression now prefers K 10% (download dominates): upper grid edge.
- Edge extension (rule stated before pilot v2), 8 trials: stalesync (K_up 1%; K_down 0.5%; lr 0.3),
  fedbuff_topk K 20% × lr {0.01, 0.03, 0.1}, fadas η 1e-5 × lr {0.01, 0.03}. Cap becomes 19 for those methods.

## 10. Main experiments, stage 1 (prepared 2026-11-28)
`scripts/make_main2.py` + `scripts/run_main2.sh`: CIFAR-10 Dir 0.1, 13 methods at locked pilot-v2
configs, seeds 42/84/126, 12 h simulated, full logging (39 runs). Decision gate after stage 1:
StaleSync vs QAFeL over 3 seeds on accuracy, total bytes, time-to-target, slow-device accuracy.
Machine limits: 25 GB RAM (one EF/CA2FL job at a time; light jobs 2 at a time), shared RTX A5000.

## 11. Main experiments, stage 1 — compressed methods, 3 seeds (2026-11-29)
CIFAR-10 Dir(0.1), 12 h simulated, download time charged (downlink = 4x uplink), locked pilot-v2 configs.
Score = mean validation accuracy of the last 5 evaluations; mean ± sd over seeds 42/84/126.

| method | val score | final test acc | slow-device | worst-10% client | up GB | down GB | total GB |
|---|---|---|---|---|---:|---:|---:|
| **stalesync** | **0.684 ± 0.028** | 0.678 ± 0.055 | 0.673 ± 0.050 | 0.312 ± 0.108 | 60 | 188 | **248** |
| qafel (4 bit) | 0.630 ± 0.027 | 0.628 ± 0.049 | 0.634 ± 0.091 | 0.270 ± 0.110 | 93 | 573 | 666 |
| fedbuff_topk (K 10% + EF) | 0.573 ± 0.018 | 0.612 ± 0.024 | 0.612 ± 0.066 | 0.356 ± 0.041 | 121 | 606 | 727 |
| ca2fl | 0.471 ± 0.033 | 0.503 ± 0.021 | 0.512 ± 0.070 | 0.239 ± 0.087 | 273 | 274 | 547 |

**Paired differences** (one seed = one data partition + one device-class assignment, so the comparison
is paired and the marginal seed spread of ~0.03–0.04 largely cancels):

| vs | val score | final test acc | slow-device | worst-10% | total GB |
|---|---|---|---|---|---|
| qafel | **+0.054 ± 0.004** (+0.057/+0.050/+0.056) | +0.050 ± 0.041 | +0.040 ± 0.052 | +0.042 ± 0.037 | **−418 ± 6 (−63%)** |
| fedbuff_topk | **+0.111 ± 0.014** | +0.065 ± 0.055 | +0.061 ± 0.035 | **−0.044 ± 0.084** | −480 ± 2 (−66%) |
| ca2fl | +0.213 ± 0.019 | +0.175 ± 0.049 | +0.161 ± 0.036 | +0.082 ± 0.064 | −299 ± 5 |

**Time and traffic to a test-accuracy target** (seeds that reach it / 3):

| target | stalesync | qafel | fedbuff_topk |
|---|---|---|---|
| 50% | 3/3 · 6.9 h · 143 GB | 3/3 · **6.1 h** · 337 GB | 3/3 · 8.3 h · 500 GB |
| 55% | 3/3 · 8.1 h · **167 GB** | 3/3 · 8.3 h · 461 GB | 3/3 · 9.3 h · 565 GB |
| 60% | 3/3 · **9.2 h** · **189 GB** | 3/3 · 9.7 h · 534 GB | 2/3 · 11.9 h · 724 GB |

**Reading of the evidence (what the paper may and may not claim).**
1. Established: the accuracy advantage over QAFeL at a fixed wall-clock budget (+0.054, all three seeds
   within 0.007; paired t = 23.5 on n = 3) and the traffic reduction (2.7x vs QAFeL, 2.9x vs uplink-only
   top-K + EF, sd < 1% of the effect). The earlier single-seed caution (§9) is resolved by pairing.
2. Established: +0.111 over uplink-only top-K + EF and ~+0.21 over the best uncompressed async method.
3. NOT established: the slow-device advantage over QAFeL (+0.040 ± 0.052, one seed negative). Do not
   claim a fairness benefit over QAFeL; against uplink-only top-K it does hold (+0.061 ± 0.035).
4. Honest negative: worst-10%-client accuracy is *lower* than uplink-only top-K + EF
   (−0.044 ± 0.084, not significant but to be reported) — the tail client is helped by a dense download.
5. Honest negative: StaleSync is SLOWER early. Mean val accuracy at 2/4/6/8/10/12 h:
   stalesync 0.286/0.326/0.441/0.549/0.641/0.681 vs qafel 0.309/0.385/0.460/0.496/0.578/0.635.
   QAFeL leads until ~7 h (its hidden state tracks the model from the first step; StaleSync's first
   download is dense and its public model lags while the stamps fill in). Reported as a limitation,
   with time-to-target at several targets rather than a single budget.
6. Final-test-accuracy differences are noisy (single point, ±0.04–0.06); the averaged validation score
   is the selection and reporting metric, and both are given.

## 12. Ablations (prepared 2026-11-29): `scripts/make_abl2.py` + `scripts/run_abl2.sh`, 41 runs
Each arm starts from the locked config of its method and changes ONE factor; lr is not re-tuned.
| factor | arms | purpose |
|---|---|---|
| mode (3 seeds) | dense / sync-lossless / sync + update-log (c_max 200) | isolates (a) sparse downlink and (b) the coordinate stamps: the log variant has an identical trajectory and pays for each missed refresh separately, so the difference is exactly the union saving |
| Kdown | 5 / 10 / 20 % | with pilot's 0.5/1/2 % gives the full curve |
| Kup | 10 / 50 / 100 % | uplink sparsity at fixed downlink |
| ef | off | uplink error feedback |
| ratio | 1x / 2x / 10x downlink bandwidth, 3 methods | how much of the gain is the link asymmetry |
| clients | N = 50 / 200 / 500, 3 methods | the known limitation: a client's download grows with the gap between its participations |
| conc | 10 / 40 | staleness level |
| extra | staleness weights; EWMA bank (spec v2) on top | documents the spec-v2 negative result inside the new method |
| special | lossless both ways | must reproduce FedBuff bit-for-bit (compare with main2/fedbuff/seed42, lr 0.01) |
Implementation note: `compression.downlink.send = "log"` added for the update-log arm (117 unit tests pass).

## 13. Stage 2 — generalisation (prepared 2026-11-29): `scripts/make_stage2.py` + `scripts/run_stage2.sh`
FEMNIST (natural per-writer non-IID) and CIFAR-100 Dir(0.3), 7 methods carried over from the CIFAR-10
table (stalesync, qafel, fedbuff_topk, ca2fl, fadas, fedbuff, fedavgm), seeds 42/84/126, same 12 h
budget with download time charged. The weak async baselines and the remaining synchronous ones stay
CIFAR-10-only; the paper states this.

Protocol fixed before the runs:
- every method keeps the server configuration locked on CIFAR-10 (`configs/locked2`);
- CIFAR-100 keeps the locked lr as well (same model family — rule D-P3, stated in pilot v1);
- FEMNIST changes model (LEAF CNN) and batch size, so the local lr is re-tuned there: 3 values
  {0.01, 0.03, 0.1} per method, equal budget, 21 trials. lr 0.003 is dropped because no method
  selected it anywhere in pilot v2.
- FEMNIST model selection needs a validation set, which `load_femnist` did not provide: added a
  class-stratified seeded hold-out (`data.val_size = 3000`) from the union of the writers' TRAIN
  splits, with the writers' natural test splits untouched and a guard that no writer is left with
  fewer than 5 training samples (118 unit tests pass).
- FEMNIST uses 200 of the 3 400 natural writers. This is a SIMULATOR memory artefact, not a property
  of any method: the process holds every client's error-feedback residual at once (200 x 6.6 M x 4 B =
  5.3 GB; 500 writers would need 13 GB, above the machine's 25 GB with the rest of the run), whereas a
  deployed client stores only its own residual (26 MB). N-scaling is measured separately in the
  "clients" ablation on CIFAR-10 (N = 50 / 200 / 500). State both facts in the paper.

Order of execution on the single shared GPU: ablations (41 runs) -> FEMNIST lr pilot (21) -> stage-2
main runs (42). CIFAR-100 runs before FEMNIST because it needs no new pilot.
