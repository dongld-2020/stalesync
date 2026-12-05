# StaleBank: research code

StaleBank is asynchronous federated learning with a Knowledge Bank that weighs each update by its staleness and quality, and with sparse (top-K) uploads. This code implements **`docs/ALGORITHM_SPEC.md` (spec v2, decisions of 2026-11-12)**, which is binding.

* The defaults chosen where the spec is silent are listed under [Defaults](#defaults-resolved-decisions).
* What still needs the authors is under [Open decisions](#open-decisions).

**Changes for spec v2**

* **Retention.** The default is now *decoupled*: s̄ = (1/M) Σ s_k. The v1 *coupled* rule, s̄ = Σ q_k s_k, is still available as `strategy.params.retention: coupled`, and as the `retention_coupled` ablation.
* **Buffer rule.** It applies to every buffered method (StaleBank, FedBuff, FedBuff-M, FedBuff+top-K, CA2FL, FADAS, SEAFL). Each client contributes at most one update per buffer. A client whose update sits in the current buffer gets no new work until the next flush. Its concurrency slot goes to another eligible client.
* **New baselines.** FedBuff-M, FedBuff+top-K(+EF) at StaleBank's K, CA2FL, FADAS and SEAFL.
* **Pilot then lock, with an equal tuning budget by default.** A pilot on CIFAR-10 Dir 0.1 (1 seed) uses a shared local-lr grid and each method's own server grid. It allows **at most 18 trials per method**, and `select_best.py --max-trials 18` refuses more. `analysis/select_best.py` picks the best trial by validation accuracy and writes `configs/locked/`. `scripts/make_configs.py` then rebuilds `configs/main` and `configs/ablation` from it.
* **Theory diagnostics.** `analysis/theory_diagnostics.py` computes the quantities of `theory/convergence.tex` (ε_H, δ_p, W_T, ν, τ̄/τ_max, \bar τ_T², κ, Φ, θ_q, δ_t) from the logs. The server now logs s_i, q_i, the lagged losses, both retentions and full-precision a_i at every flush, and each run writes `clients_meta.csv`.

The server, sparsifier, simulator and metrics are **backend-agnostic**: the same code runs on torch tensors on the GPU and on numpy arrays. The numpy prototype (`proto/`) and the unit tests therefore exercise the code that the GPU runs use. Only `data.py`, `models.py` and `client.py` depend on torch.

```
code/
├── run_experiment.py          one run: YAML + --set overrides -> runs/<group>/<name>/seed<seed>/
├── requirements.txt           pinned (python 3.11, torch 2.3.1)
├── stalebank/
│   ├── backend.py             NumpyOps / TorchOps (flat-vector ops, top-k, sqrt/max, host offload, cosine)
│   ├── weights.py             s(tau) {none, poly, exp}, FedNolowe quality, lambda_t, sbar (decoupled|coupled), lambda_eff
│   ├── sparsify.py            per-tensor top-K (values+indices), byte model (int32/int64 idx, fp32 val), EF
│   ├── partition.py           label-Dirichlet partition (seeded) + per-client local train/test split
│   ├── client_common.py       Task protocol, client state (EF residual, lagged loss), seeded client runtime
│   ├── client.py      (torch) TorchTask: local SGD E epochs on GPU-resident data, test/val eval, probe gradient
│   ├── data.py        (torch) FEMNIST (LEAF json / TFF h5 / flagged synthetic), CIFAR-10/100 (+held-out val), BloodMNIST
│   ├── models.py      (torch) CNN-GN, ResNet-18 (GN | BN), ResNet-20 (GN | BN)
│   ├── server.py              StaleBank, FedBuff(-M), CA2FL, FADAS, SEAFL, FedAsync | FedAvg/FedProx, FedAvgM, SelfDistillCore
│   ├── availability.py        always / on-off Markov chain / FedScale trace loader
│   ├── simulator.py           device classes + discrete-event async simulator (heap, buffer rule) + sync (over-selection, deadline)
│   ├── metrics.py             JSONL/CSV logging, val/test acc, client-level and per-class acc, staleness histogram, alignment
│   └── config.py              YAML (_base_ inheritance), dotted overrides, run orchestration
├── configs/
│   ├── base.yaml, datasets/*.yaml, methods/*.yaml     building blocks (pre-pilot defaults)
│   ├── pilot/<method>/<trial>.yaml                    120 pilot trials (<= 18 per method), CIFAR-10 Dir 0.1, seed 42 (TRIALS.md)
│   ├── locked/<method>[__lr].yaml                     written by analysis/select_best.py after the pilot
│   ├── main/<dataset>/<method>.yaml                   5 datasets x 12 methods (60)
│   ├── ablation/<factor>_<value>.yaml                 20 one-factor ablations on CIFAR-10 Dir 0.1
│   ├── proto/*.yaml, proto_pilot/                     numpy prototype (+ numpy twin of the pilot grid)
├── scripts/  make_configs.py · run_pilot.sh · run_all.sh · estimate_cost.py (+ cost_estimate.md) · pack_logs.sh
├── analysis/ select_best.py (pilot -> lock) · aggregate.py (tables) · plots.py (figures) · theory_diagnostics.py
└── proto/    numpy_task.py (MLP on sklearn digits) · run_proto.py · tests/ (106 pytest tests) · results/
```

## 1. Install

```bash
conda create -n stalebank python=3.11 -y && conda activate stalebank
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
python -m pytest -q proto/tests          # 106 tests, CPU, ~25 s
python proto/run_proto.py                # numpy prototype + pilot pipeline test, ~3 min -> proto/results/
```

**Data** goes under `./data` by default. To use another location, add `EXTRA="--set data.root=/path"` to `run_all.sh` or `run_pilot.sh`.

* **CIFAR-10/100** and **BloodMNIST** download automatically through torchvision and medmnist.
* **FEMNIST** needs the natural writer partition. Use one of these two sources:
  1. **LEAF:** `git clone https://github.com/TalwalkarLab/leaf && cd leaf/data/femnist && ./preprocess.sh -s niid --sf 1.0 -k 0 -t sample`. Then link `leaf/data/femnist/data/{train,test}` to `data/femnist/data/{train,test}`.
  2. **TFF:** extract `fed_emnist_train.h5` and `fed_emnist_test.h5` from TensorFlow Federated's `fed_emnist.tar.bz2` into `data/`. This source needs `h5py`.

  torchvision EMNIST has no writer ids. It is used only with `data.allow_synthetic_writers: true`, and those results must not be reported as FEMNIST.

`--dry-run` builds the data and model, prints the parameter count, upload size and local steps, and does not train.

## 2. Workflow: pilot → lock → main runs

```bash
# (1) pilot: 120 trials (<= 18 per method), 1 seed, 12 h simulated each (~67 GPU-h; see section 3)
GPUS="0 1 2 3" bash scripts/run_pilot.sh
#     -> runs/pilot_cifar10_a0.1/..., then analysis/select_best.py writes configs/locked/*.yaml,
#        results/pilot_selection.md and regenerates configs/main + configs/ablation
SELECT_ONLY=1 bash scripts/run_pilot.sh          # re-run only the selection
# (2) main + ablations with the locked configs: 80 configs x seeds {42,84,126} = 240 runs
GPUS="0 1 2 3" bash scripts/run_all.sh
FILTER="main/femnist|main/bloodmnist" JOBS_PER_GPU=3 bash scripts/run_all.sh   # pack small jobs
# (3) tables and figures
python analysis/aggregate.py --runs runs --out results          # skips pilot groups
python analysis/plots.py --runs runs --out results/figs --format pdf
python analysis/theory_diagnostics.py --runs runs --out results/theory_diagnostics.csv
```

**Equal tuning budget (the default).** Every method gets at most 18 pilot trials: its server grid × the 3 shared local learning rates. StaleBank's 18 trials follow a rule fixed before the pilot:
1. Fix the two switches that have their own ablations: **EF off and a = 0.5**. They are studied in `ablation/EF_*` and `ablation/staleness_*`.
2. Grid the remaining server settings: K ∈ {10, 20, 35}% × λ_final ∈ {0.8, 0.9}, i.e. 6 configurations.
3. Cross them with the lr grid, giving 18 trials.

The original 72-trial StaleBank grid is still available as `make_configs.py --stalebank-grid full`. `select_best.py` rejects it unless `--allow-unequal` is passed, and a paper using it must report the unequal budget.

Generated YAMLs are overwritten whenever `make_configs.py` runs; do not edit them by hand. Edit the tables at the top of `make_configs.py` instead.

### Pilot grids (equal tuning budget: at most 18 trials per method)

The local-lr grid is shared by every method: η_l ∈ {0.01, 0.03, 0.1}. Every server configuration below is crossed with it.

| Method | Server grid (× 3 lr) | Trials | Source of the grid |
|---|---|---:|---|
| StaleBank | K ∈ {10, 20, 35}% × λ_final ∈ {0.8, 0.9}; EF off and a = 0.5 fixed (rule above) | 18 | authors' decision (equal budget) |
| FedBuff | none (server lr 1) | 3 | |
| FedBuff-M | β ∈ {0.5, 0.9} × server lr ∈ {1−β, 1} | 12 | authors' decision (β); lr variants D-F3 |
| FedBuff+top-K | K ∈ {10, 20, 35}% × EF ∈ {off, on}; **selection restricted to StaleBank's locked K** | 18 | spec v2 "equal K" |
| FedAsync | α ∈ {0.4, 0.6, 0.8}, poly a = 0.5 | 9 | Xie et al. (they test α ∈ {0.4, 0.6, 0.8, 0.9}) |
| CA2FL | η ∈ {0.1, 1, 2} | 9 | paper, App. "global lr gridding from {0.1, 1.0, 2.0}" |
| FADAS | η ∈ {1e-4, 3e-4, 1e-3} × τ_c ∈ {1, 8} | 18 | official repo examples (lr 1e-4 / 1e-3, τ_c = 1); paper ablation (τ_c = 8 best) |
| SEAFL | α ∈ {1, 3, 5}; μ = 1, ϑ = 0.8, β = 10 fixed | 9 | paper (α = 3, μ = 1 best of a 0–10 grid; ϑ = 0.8) |
| FedAvg / FedProx / FedAvgM | – / μ ∈ {0.001, 0.01, 0.1} / β ∈ {0.5, 0.9} | 3 / 9 / 6 | |
| SelfDistillCore | λ_final ∈ {0.8, 0.9} | 6 | |

**Selection rule (D-P1).**
* Score = mean **validation** accuracy over the last 3 evaluation points at or before 12 h of simulated time.
* Validation sets: for CIFAR, 5 000 training images (class-stratified, seeded) are held out before partitioning. For BloodMNIST, the official val split is used.
* A run that diverged or did not reach 12 h scores −∞.
* Ties go to the trial with lower upload volume.
* `configs/locked/<m>.yaml` holds the server settings: strategy parameters, compression and `prox_mu`. They apply to all datasets.
* `configs/locked/<m>__lr.yaml` holds the local lr. It is applied only to CIFAR-10/100, which share the model and data family (D-P3).

### Switches (spec → config keys)

| Spec item | Key |
|---|---|
| buffer M | `strategy.params.buffer_size` |
| s(τ): none / poly a / exp b | `strategy.params.staleness_form` ∈ {none, poly, exp}, `a`, `b` |
| quality off / current / lagged | `strategy.params.quality` |
| retention decoupled (default) / coupled | `strategy.params.retention` |
| λ schedule (fixed: l_init = l_final, γ = 0) | `strategy.params.l_init`, `l_final`, `gamma` |
| top-K (1.0 = dense), EF, index bytes | `compression.topk`, `compression.error_feedback`, `compression.index_bytes` (4 or 8) |
| GN vs BN | `model.norm` ∈ {gn, bn} |
| system | `system.concurrency`, `device_classes`, `noise_sigma`, `latency_s`, `availability`, `over_selection`, `deadline_s` |
| budget, eval grid, alignment | `run.max_sim_time_h`, `run.eval_interval_h`, `run.align_every`, `run.probe_size` |
| global validation set | `data.val_size` (CIFAR; BloodMNIST uses its official val split) |

### Outputs per run (`runs/<group>/<name>/seed<seed>/`)

| File | Content |
|---|---|
| `config.yaml` | Fully resolved config, plus environment (GPU, torch and CUDA versions, host) |
| `eval.jsonl`, `eval.csv` | One row per point of the simulated-time evaluation grid: `time_h`, `version`, `acc`/`loss` (test), `val_acc`/`val_loss`, cumulative `bytes_up`/`bytes_down`/`uploads`, `wall_s`. Periodically and at the end also `client_acc_mean`, `client_acc_worst10` and `acc_fast`/`acc_medium`/`acc_slow` |
| `steps.jsonl` | One row per server step: clients, device classes, taus, weights, and strategy extras (`sbar`, `lambda_eff`, FADAS `lr_t`/`tau_max`, CA2FL `h_norm`, ...). Every `align_every` steps also `cos_buf_neg_grad`, `cos_step_neg_grad` |
| `clients_final.csv`, `summary.json` | Final per-client accuracy; totals, staleness histogram, final/best accuracy, divergence flag |

## 3. Expected runtime (compute budget)

`scripts/estimate_cost.py` produces the estimates; the full table is in `scripts/cost_estimate.md`. It replays the simulator's timing model, including the buffer rule, with the real model sizes and no training. GPU time is converted from assumed per-step costs on an A100 or RTX 4090-class GPU: 14 ms per ResNet-18-GN step (batch 32), 2 ms per CNN step and 6 ms per ResNet-20 step, plus per-participation and evaluation overheads. These are rough estimates. Calibrate them with `wall_s` from a 10-minute real run.

| Dataset (simulated budget) | StaleBank, FedBuff+top-K | FedBuff, FedBuff-M, CA2FL, FADAS, SEAFL, FedAsync | FedAvg, FedProx, FedAvgM | SelfDistillCore |
|---|---:|---:|---:|---:|
| CIFAR-10 Dir 0.1 / 0.5, CIFAR-100 Dir 0.3 (24 h) | 1.7 GPU-h | 0.9 | 0.65–0.7 | 0.9–1.0 |
| FEMNIST, 500 writers (12 h) | 0.24 | 0.13 | 0.11 | 0.15 |
| BloodMNIST Dir 0.3 (2 h) | 0.56 | 0.39 | 0.26 | 0.32 |

These figures use the pre-pilot defaults; the locked K changes the StaleBank and FedBuff+top-K costs. At K = 10%, a run costs about 1.5× the K = 20% figure, because smaller uploads mean more participations in the same simulated time.

| Block | GPU-h |
|---|---:|
| **Pilot** (120 trials, at most 18 per method, 12 h simulated each) | **≈ 67** (≈ 115 with `--stalebank-grid full`) |
| Main grid: 60 configs, ≈ 41.6 per seed × 3 seeds | ≈ 125 |
| Ablations: 20 configs, ≈ 33.5 per seed × 3 seeds | ≈ 100 |
| **Total** | **≈ 292** |

**Memory.**
* One GPU with at least 12 GB is enough for every method except those noted here.
* **CA2FL** keeps one cache per client in **host RAM**: about 4.5 GB for CIFAR (100 × 45 MB) and about 13 GB for FEMNIST (500 × 26 MB).
* **SEAFL** and **FedAsync** keep up to M + concurrency model copies on the GPU, about 1.4 GB for ResNet-18.
* **EF** keeps one residual per client on the GPU: about 4.5 GB for CIFAR.

## 4. Sending logs back

```bash
bash scripts/pack_logs.sh        # -> stalebank_logs_<host>_<date>.tar.gz (all of runs/ incl. pilot and _stdout/*.log)
```

No weights are saved, so a run takes about 1–5 MB. Please also send `configs/locked/` and `results/pilot_selection.md`. The theory diagnostics can be recomputed from the logs.

## 5. Prototype sanity checks (numpy, run here without a GPU)

The prototype is a 64-32-10 MLP on sklearn `digits`, split across 50 clients with Dirichlet α = 0.3. It uses the spec's device classes, with bandwidths scaled down so that communication dominates, concurrency 10, M = 5, 3 h of simulated time and 3 seeds. Results are in `proto/results/`: `sanity_checks.json`, `main_proto.md`, `pilot_selection.md`, `theory_diagnostics.csv`, `figs/` and `pytest_output.txt`. **106/106 tests pass.**

* **Exact special case.** StaleBank with a = 0, quality off, K = 100% and λ = 0 equals FedBuff. In a full simulation the final weights differ by a max |Δw| of 0.0 for all 3 seeds, and events, bytes and staleness are identical.
  * With a fixed λ, StaleBank equals buffered FedAvgM with β = λ and server lr 1 − λ, to 1e-11.
  * The server code matches an independent line-by-line transcription of the spec-v2 flush to 1e-12, for every staleness form × quality mode × K × retention.
* **Retention.** The decoupled s̄ equals the mean of s_k. The coupled s̄ equals Σ q_k s_k. The mixing weights a_k are the same in both modes.
* **Buffer rule.** One test per buffered method (6 tests) checks:
  * no duplicate client in any flushed buffer;
  * no client trains while its update is buffered;
  * when an eligible client exists, a free slot is always filled;
  * the starvation path, where every idle client is buffered, is actually exercised (N = 13, concurrency 10, M = 5).
  * Separate tests cover the guard that raises on a duplicate and recovery after each flush.
* **Baselines vs. independent transcriptions.**
  * CA2FL matches Alg. 2: its first flush equals FedBuff, and h̄ is the mean over all N clients.
  * FADAS matches AMSGrad with the delay-adaptive lr, both with τ_c binding and not binding.
  * SEAFL matches Eqs. 4–6 and 8.
* **Other checks:**
  * the Knowledge Bank has unit steady-state gain;
  * top-K byte accounting is correct for int32 and int64 indices;
  * the error-feedback invariant holds;
  * runs are deterministic;
  * Markov availability drops clients mid-training;
  * sync over-selection and the deadline work;
  * the validation split is logged.
* **Accuracy (final test accuracy over 3 seeds).** No method diverged; StaleBank also stayed finite in a stress test with lr 0.3 and concurrency 40.

  | Method | Accuracy (%) |
  |---|---|
  | StaleBank | 97.3 ± 1.0 |
  | FedBuff | 97.8 ± 0.6 |
  | FedBuff-M | 97.7 ± 0.7 |
  | FedBuff+top-20% | 97.8 ± 0.8 |
  | FedBuff+top-20%+EF | 97.9 ± 0.9 |
  | CA2FL | 97.9 ± 0.8 |
  | FADAS | 97.8 ± 1.6 |
  | SEAFL | 97.0 ± 0.5 |
  | FedAsync | 97.0 ± 0.6 |
  | FedAvg | 96.7 ± 0.8 |

  **This task is far too easy to separate the methods; it is a correctness check, not evidence for StaleBank.** The client-level metrics saturate because the local test sets are tiny.
* **Pilot pipeline.** All 120 equal-budget trials of `configs/proto_pilot`, the numpy twin of the CIFAR grid, ran. Selection and locking worked. FedBuff+top-K was restricted to StaleBank's selected K. A copy-based check confirmed that the locked files propagate into `main/` and `ablation/`, and that ablation entries equal to the locked default are skipped.

## 6. Reproducibility checklist mapping

| Item | Where |
|---|---|
| Algorithm and exact update rules | `docs/ALGORITHM_SPEC.md` v2; `stalebank/server.py`, `weights.py`; transcription tests in `proto/tests/test_server_spec.py` |
| Hyperparameters, search space, selection | `configs/pilot/` and `TRIALS.md`; `analysis/select_best.py`; `results/pilot_selection.md`; `configs/locked/`; resolved `config.yaml` per run |
| Equal tuning budget | At most 18 trials per method (enforced); StaleBank rule in section 2 |
| Data, splits, partitions, validation set | `stalebank/data.py`, `partition.py`; D-D1, D-D5 and D-P1 |
| Heterogeneity simulation | `stalebank/simulator.py` (docstring: time model, buffer rule), `availability.py` |
| Baselines | `stalebank/server.py` (docstrings cite the paper equations); D-F1 to D-F4 |
| Seeds and determinism | {42, 84, 126}; `participation_seed`; cuDNN deterministic; pilot seed 42 |
| Variance reporting | 3 seeds, mean ± sample std, k/n of seeds that reach a target |
| Metrics | `stalebank/metrics.py`; D-M1, D-M2 |
| Compute | Section 3; GPU, torch and CUDA logged per run |
| Code tests | `proto/tests` (106), `proto/run_proto.py` |
| Theory ↔ experiment | `analysis/theory_diagnostics.py` (section 7) |

## 7. Theory diagnostics (`analysis/theory_diagnostics.py`)

For every buffered run with step logs, the script computes the realised value, for one run, of each quantity in `theory/convergence.tex`. Expectations are replaced by these realised values; report them as mean ± std over seeds. Results go to `<run>/theory_diagnostics.json` and to one CSV for all runs.

| Output | Definition (convergence.tex) |
|---|---|
| `tau_mean`, `tau_max`, `tau2_s_Phi` (= \bar τ_T²), `tau2_s_unweighted` | Staleness. The Φ-weighted and unweighted means of τ²_{s,t} test the Chebyshev remark (Remark sb:rem:lambda) |
| `rho_min/max`, `kappa_max`, `Phi_min/max/bar` | λ_t = 1 − (1 − λ^s_t)·mean(s_i) (decoupled); κ_t = λ_t(1 + κ_{t+1}), with κ_T = λ_{T−1}/(1 − λ_{T−1}); Φ_t = ρ_t(1 + κ_{t+1}). Coupled runs still use the decoupled λ_t (Prop. sb:prop:coupled) |
| `*_theory` | s_min = (1 + τ_max)^−a, ρ_min = (1 − λ^s_max)·s_min, κ_max = (1 − ρ_min)/ρ_min (Lemma sb:lem:weights) |
| `R`, `theta_q`, `q_min/max`, `q_bound_ok` | Ratio of lagged losses, θ_q = (M − 1 + R)/(M − 1), and the q-bounds of Lemma (a) |
| `eps_H{H}`, `eps_H{H}_mean`, `delta_p` | Window balance (Assumption sb:ass:window) for H ∈ {1, 5, 10, 20, 50, 100}. p̃ is the realised long-run share, and p_k = n_k/n comes from `clients_meta.csv` |
| `W_T`, `nu_max/p95/median` | Weight drift (1/T) Σ \|c^{t,+} − c^t\| and relative stability ν, where c_i^t = Φ_t·a_i^t |
| `ef_condition_*` | θ_q·ν < K·√(1 − K)/√2 (Prop. sb:prop:ef (b)), evaluated with ν_max and ν_p95 |
| `delta_max`, `delta_bound` | \|λ^c_t − λ_t\| and the bound \bar δ (Lemma (d)) |

For the non-StaleBank buffered methods (FedBuff, FedBuff-M, CA2FL, FADAS, SEAFL), only the staleness statistics and ε_H are meaningful; they are computed with Φ_t = 1 and c = the logged weights.

**Unit tests** (`proto/tests/test_theory_diagnostics.py`, 9 tests):
* constant λ gives κ = λ/(1 − λ) and Φ ≡ 1;
* the κ recursion matches the infinite-sum definition;
* ε_H is 0 for a balanced round-robin, lies in [0, 2], and is 0 for a single window;
* W_T and ν follow their definitions;
* the logged a_i equals s_i·q_i/Σ s·q, and λ_dec matches its formula;
* on prototype runs the Lemma bounds hold: q-bounds, ρ_min ≥ its theoretical value, κ_max ≤ its theoretical value, δ ≤ \bar δ;
* FedBuff, and StaleBank with a = 0, quality off and constant λ, have W_T = 0 and Φ ≡ 1 (Prop. sb:prop:ef (c));
* coupled runs log λ^c.

**Prototype values (seed 42, StaleBank defaults).**
* \bar τ_T² is 4.32 Φ-weighted against 4.64 unweighted, so the negative association predicted by the Chebyshev remark is observed.
* κ_max = 16.5, against a theoretical bound of 41.4.
* Φ ranges over [0.70, 1.41].
* ε_10 = 0.83, ε_100 = 0.24, δ_p = 0.63; slow and fast devices are imbalanced.
* W_T = 0.20, ν_p95 = 0.57, θ_q = 32.

So the EF condition of Prop. sb:prop:ef (b) is **not** met, and EF remains an empirical option, as Remark sb:rem:ef anticipates. The large θ_q comes from lagged losses taken at very different training stages.

## Defaults (resolved decisions)

These items were open in v1. Each is now fixed to the default stated here, which applies unless the authors override it.

* **D-Q2 First participation under "lagged" quality.** The client has no previous loss, so its current loss is used. Lagged means the loss from the client's previous *successful* participation. EF residuals and lagged losses are committed only when the upload arrives.
* **D-B4 Sync protocol and deadlines.** Each round selects 26 clients (30% over-selection) and aggregates the first 20 to finish. Stragglers are cancelled; their downloads are counted and their uploads are not.
  * Deadline ≈ 1.4 × the median duration of a slow-class client with a dense upload: FEMNIST 300 s, CIFAR 600 s, BloodMNIST 120 s.
* **D-T5 Budgets.** Simulated time is the same for every method: CIFAR 24 h, FEMNIST 12 h, BloodMNIST 2 h.
  * Final accuracy is taken at the end of the budget.
  * The pilot selects at 12 h.
* **D-M2 Accuracy targets.** T1 and T2 are 90% and 95% of **FedBuff's** mean final test accuracy on the same dataset, computed after the runs (`aggregate.py --rel-targets 0.9 0.95 --ref-method fedbuff`). Ablations use their dataset's targets. Time and bytes to target are the first point on the evaluation grid at or above the target, with no smoothing.
* **D-D5 Partition.** The data seed equals the run seed. The Dirichlet partition, local splits and validation hold-out are therefore **identical across methods for a given seed** and differ between seeds.
* **D-P1 to D-P3 Pilot.** The selection rule is described in section 2. The pilot's local lr is transferred only to CIFAR-10/100. FEMNIST and BloodMNIST keep their dataset defaults (lr 0.05).
* **D-F1 FADAS.** AMSGrad without bias correction; ε is added after the square root; τ_max is the largest staleness in the buffer.
  * The rule is η_t = min(η, 1/τ_max) if τ_max > τ_c, otherwise η.
  * The paper does not give β1, β2 or ε. **They are assumed to be 0.9 / 0.99 / 1e-8**, the FedAMS defaults. Fetching `options.py` from the official repo was blocked here, so verify these values there.
* **D-F2 CA2FL.** Implemented as in Alg. 2: v = h̄ + mean_{i∈S}(Δ_i − h_i) and x += η·v. h̄ is the mean over **all N** clients, and caches are refreshed after the update.
  * Caches are stored in full precision on the host. The paper's 8/4-bit quantized-cache variant is not implemented.
  * Uploads are dense.
* **D-F3 FedBuff-M.** The update is m = β·m + Δ̄ and w += η·m. The pilot searches both the heavy-ball form (η = 1, Hsu et al.) and the EMA form (η = 1 − β). The EMA form is the StaleBank fixed-λ special case.
* **D-F4 SEAFL (base variant, Eqs. 4–6, 8).**
  * γ_k = αβ/(τ_k + β), s_k = μ(cos(Δ_k, w_g) + 1)/2, and p_k ∝ (n_k/n_buf)(γ_k + s_k), normalized.
  * w_new = Σ p_k·w_k with w_k = w^{v_k} + Δ_k, then w ← (1 − ϑ)·w + ϑ·w_new.
  * Defaults: α = 3, β = 10, μ = 1, ϑ = 0.8.
  * Eq. 5 compares the update with the **global model**, and the paper's notation is inconsistent. `importance_ref: global_update` switches to cosine with the last global step.
  * **Not simulated:** SEAFL's synchronous wait for clients whose staleness exceeds β, and the selective-training variant SEAFL².
* **D-K1 StaleBank defaults** now come from the pilot lock. Pre-pilot values: K = 20%, EF off, poly a = 0.5, lagged quality, decoupled retention, λ from 0.5 to 0.9 with γ = 0.01, M = 10.
* **Kept from v1:**
  * k_i = ceil(K·n_i) per tensor.
  * Uploads use int32 indices with fp32 values; K = 100% is sent dense.
  * Worst-10% = mean accuracy of the lowest ceil(10%) of clients.
  * Ablations change one factor at a time on CIFAR-10 Dir 0.1, with the default taken from `main/cifar10_a0.1/stalebank`.
  * GroupNorm uses 2 groups; ResNet-20 uses option-B shortcuts.
  * Download time is excluded.
  * Device classes use exact 30/50/20 shares.

## Open decisions

Each item marked ★ needs the authors.

* **O-1 Equal tuning budget: resolved.** The default is at most 18 trials per method, with the StaleBank rule given in section 2. The only remaining check: a and EF are fixed in the pilot, so their best values come from the ablations, not from tuning.
* ★ **O-2 FADAS β1, β2, ε.** These are assumed (D-F1) and need to be confirmed against `yujiaw98/FADAS/options.py`.
* ★ **O-3 Shared local protocol.** The original papers use their own local settings: CA2FL and FADAS use 2 epochs, B = 50 and wd 1e-4, and CA2FL uses local momentum 0.9. Here every method uses the same local SGD (CIFAR: 1 epoch, B = 32, no momentum), with only the lr tuned. This is fair, but baseline numbers will differ from the papers.
* ★ **O-4 SEAFL fidelity.** The open points are the cosine reference, the staleness cap and SEAFL² (D-F4). Please confirm the base variant is the intended comparison.
* ★ **O-5 SelfDistillCore.** Check it against the PeerJ CS 2026 algorithm: sync KB with λ_t, K = 30%, n_k-weighted, no EF.
* ★ **O-6 Pilot transfer to FEMNIST and BloodMNIST.** Server hyperparameters transfer; the local lr does not. Choose between a small per-dataset lr pilot and accepting the defaults.
* ★ **O-7 Time model.** base_batch_time (FEMNIST 0.15 s, CIFAR 0.5 s, BloodMNIST 0.1 s) is a guess. Download time is excluded, as in the spec. Please confirm both.
* **O-8 Not implemented:** SAFA (optional in the spec), QAFeL and the Yu et al. (2024) momentum approximation (recommended or discussion-only in `lit/gap_table.md`).
* **O-9 GPU nondeterminism.** `ablation/special_eq_fedbuff` should match `main/cifar10_a0.1/fedbuff` up to fp32 round-off, not bitwise.

Sources for the baseline details:
* [FADAS (ICML 2024, arXiv 2407.18365)](https://www.arxiv.org/pdf/2407.18365) and its [official code](https://github.com/yujiaw98/FADAS)
* [CA2FL (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/file/464c70add1e8119c4301de4e1dde17b4-Paper-Conference.pdf)
* [SEAFL (arXiv 2503.05755)](https://arxiv.org/html/2503.05755v1)
* `lit/gap_table.md`
