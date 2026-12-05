#!/usr/bin/env python
"""Fix the two failing ablation factors (spec v3).

1. factor "clients": the Dirichlet partition cannot satisfy min_size = 20 at N >= 200 under
   alpha = 0.1, so the six N200/N500 runs died before training. The sweep now uses min_size = 5
   for EVERY N (including a new N = 100 point, so the sweep has an internal reference that is
   measured under the same partition constraint as the rest of the sweep). This must be stated
   in the paper: min_size is a property of the partition generator, not of any method, and
   min_size = 20 is simply not realizable at N >= 200 with alpha = 0.1.

2. arm "extra/ewma_bank_v2": the arm swaps in the spec-v2 StaleBank strategy, but the generic
   merge kept FedBuff's server_lr/server_momentum in strategy.params, which StaleBank.__init__
   does not accept. An override that names a strategy now REPLACES the strategy block instead
   of merging into it.

Run from the repository root:  python fix_abl2.py
"""
import os
import sys

P = os.path.join("scripts", "make_abl2.py")

OLD_CLIENTS = '''    "clients": [(f"{m}_N{n}", m, {"data": {"num_clients": n}}) for n in (50, 200, 500)
                for m in ("stalesync", "qafel", "fedbuff_topk")],'''
NEW_CLIENTS = '''    # min_size = 5 for every N: the Dirichlet(0.1) partition cannot reach min_size = 20 at
    # N >= 200, so the whole sweep (N = 100 included) is measured under the same constraint.
    "clients": [(f"{m}_N{n}", m, {"data": {"num_clients": n, "min_size": 5}}) for n in (50, 100, 200, 500)
                for m in ("stalesync", "qafel", "fedbuff_topk")],'''

OLD_MERGE = '''            cfg = merge(cfg, over)'''
NEW_MERGE = '''            cfg = merge(cfg, over)
            # an override that NAMES a strategy replaces the whole strategy block; merging would
            # keep the locked method's own server hyper-parameters (e.g. FedBuff's server_lr),
            # which another strategy class does not accept.
            if isinstance(over.get("strategy"), dict) and "name" in over["strategy"]:
                cfg["strategy"] = merge({}, over["strategy"])'''


def main() -> int:
    if not os.path.exists(P):
        print(f"ERROR: {P} not found. Run this from ~/stalebank/code_stalebank.")
        return 1
    s = open(P, encoding="utf8").read()
    done = []
    for name, old, new in (("clients", OLD_CLIENTS, NEW_CLIENTS), ("merge", OLD_MERGE, NEW_MERGE)):
        if new.split("\n")[-1] in s and name == "merge" and "replaces the whole strategy block" in s:
            print(f"[skip] {name}: already patched")
            continue
        if old not in s:
            print(f"ERROR: could not find the text to patch for '{name}'. Nothing was changed.")
            print("       Send this message back and I will adapt the patch.")
            return 1
        s = s.replace(old, new, 1)
        done.append(name)
    open(P, "w", encoding="utf8").write(s)
    print("patched:", ", ".join(done) or "nothing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
