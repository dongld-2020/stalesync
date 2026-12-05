import os, sys
ok = True
def patch(path, pairs):
    global ok
    if not os.path.exists(path):
        print("ERROR: %s not found" % path); ok = False; return
    s = open(path, encoding="utf8").read(); done = []
    for name, old, new in pairs:
        if new in s:
            print("[skip] %s: already patched" % name); continue
        if old not in s:
            print("ERROR: %s: cannot find text for '%s'" % (path, name)); ok = False; return
        s = s.replace(old, new, 1); done.append(name)
    open(path, "w", encoding="utf8").write(s)
    print("%s patched: %s" % (path, ", ".join(done) or "nothing"))

patch(os.path.join("scripts", "make_stage2.py"), [
    ("femnist", 'FEMNIST_DATA = {"femnist_writers": 200, "val_size": 3000}',
                'FEMNIST_DATA = {"femnist_writers": 100, "val_size": 1500}')])

patch(os.path.join("scripts", "make_abl2.py"), [
    ("clients", '"min_size": 5}}) for n in (50, 100, 200, 500)',
                '"min_size": 5}}) for n in (50, 100, 200)')])
sys.exit(0 if ok else 1)
