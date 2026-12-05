import os, sys
P = os.path.join("scripts", "make_abl2.py")
OLD = '''                "_base_": [f"../../datasets/{DS}.yaml", "../../methods/fedbuff.yaml"],'''
NEW = '''                # an arm that swaps in another strategy must inherit THAT strategy's method file:
                # the runtime config loader merges "params" shallowly, so inheriting fedbuff.yaml
                # would leave FedBuff's server_lr in the params of a different strategy class.
                "_base_": [f"../../datasets/{DS}.yaml",
                           "../../methods/%s.yaml" % (over["strategy"]["name"]
                               if isinstance(over.get("strategy"), dict) and "name" in over["strategy"]
                               else "fedbuff")],'''
s = open(P, encoding="utf8").read()
if "must inherit THAT strategy" in s:
    print("[skip] already patched")
elif OLD not in s:
    print("ERROR: cannot find the line to patch"); sys.exit(1)
else:
    open(P, "w", encoding="utf8").write(s.replace(OLD, NEW, 1)); print("patched")
