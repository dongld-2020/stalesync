#!/usr/bin/env python3
"""Fill the three red \\todo{} numbers of the revised manuscript from EXISTING logs (no new runs).

Usage (from the code_stalebank directory that holds runs/):
    python tools/check_rev.py runs
Prints:
  1. upload/step/byte consistency of runs/main2_cifar10_a0.1/* (Sec. 3.1, A1);
  2. paired test accuracy (mean of last five evaluations) of StaleSync vs QAFeL and vs
     FedBuff+top-K+EF on CIFAR-10, with 95% t-interval (Sec. 6.1);
  3. the validation score of the pilot trial K_u=2%, K_d=0.5%, lr=0.1 (Sec. 6.5).
"""
import glob, json, os, statistics as st, sys

R = sys.argv[1] if len(sys.argv) > 1 else "runs"
S = [42, 84, 126]
M = 10

def evals(d):
    seen = {}
    for line in open(os.path.join(d, "eval.jsonl")):
        r = json.loads(line); seen[r["time_s"]] = r
    return [seen[k] for k in sorted(seen)]

print("== 1. uploads vs steps, bytes vs uploads (main2_cifar10_a0.1)")
for f in sorted(glob.glob(os.path.join(R, "main2_cifar10_a0.1", "*", "seed*", "summary.json"))):
    d = json.load(open(f)); u, s = d["uploads"], d["server_steps"]
    per = d["bytes_up_mb"] / max(u, 1)
    flag = "" if 0 <= u - M * s < M and abs(per - d["upload_mb_per_client"]) < 1e-3 else "   <-- CHECK"
    print(f"{f.split(os.sep)[-3]:16s} {f.split(os.sep)[-2]:8s} steps {s:5d} uploads {u:6d} "
          f"diff {u - M * s:3d} up {d['bytes_up_mb'] / 1e3:6.1f} GB  MB/upload {per:.4f} "
          f"(expected {d['upload_mb_per_client']:.4f}){flag}")

print("== 2. CIFAR-10 paired test accuracy, mean of last 5 evaluations")
g = os.path.join(R, "main2_cifar10_a0.1")
def t5(m, s): return st.mean(r["acc"] for r in evals(os.path.join(g, m, f"seed{s}"))[-5:])
for m in ["qafel", "fedbuff_topk"]:
    dd = [t5("stalesync", s) - t5(m, s) for s in S]
    mu, sd = st.mean(dd), st.stdev(dd)
    print(f"stalesync - {m}: {mu:+.3f} +- {sd:.3f}  95% CI [{mu - 2.484 * sd:+.3f}, {mu + 2.484 * sd:+.3f}]  per seed {[round(x, 3) for x in dd]}")

print("== 3. pilot trial Ku2_Kd0.5 lr0.1")
for d in glob.glob(os.path.join(R, "pilot2_cifar10_a0.1", "*Ku2_Kd0.5*lr0.1*", "seed*")) + \
         glob.glob(os.path.join(R, "pilot2_cifar10_a0.1", "stalesync", "*Ku2_Kd0.5*lr0.1*")):
    try:
        va = [r["val_acc"] for r in evals(d) if r.get("val_acc") is not None]
        print(d, "score (mean val of last 5):", round(st.mean(va[-5:]), 4))
    except FileNotFoundError:
        pass
