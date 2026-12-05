import os, sys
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

if not os.path.exists(P):
    print("ERROR: %s not found. Run this from ~/stalebank/code_stalebank." % P); sys.exit(1)
s = open(P, encoding="utf8").read()
done = []
for name, old, new in (("clients", OLD_CLIENTS, NEW_CLIENTS), ("merge", OLD_MERGE, NEW_MERGE)):
    if "replaces the whole strategy block" in s and name == "merge":
        print("[skip] merge: already patched"); continue
    if "min_size\": 5" in s and name == "clients":
        print("[skip] clients: already patched"); continue
    if old not in s:
        print("ERROR: could not find the text to patch for '%s'. Nothing was changed." % name); sys.exit(1)
    s = s.replace(old, new, 1); done.append(name)
open(P, "w", encoding="utf8").write(s)
print("patched:", ", ".join(done) or "nothing")
