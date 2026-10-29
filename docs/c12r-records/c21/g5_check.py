"""G5 c21 (EXPERIMENTS §51): маркеры лога c21 и f12 против c19 v2. usage: c21_check.py <c21_out> <c19_out_v2> <c19_sub.csv>"""
import csv, json, os, re, sys

new, ref, ref_sub = sys.argv[1], sys.argv[2], sys.argv[3]
logp = next(os.path.join(new, f) for f in sorted(os.listdir(new)) if f.endswith(".log"))
lines = []
for raw in open(logp, encoding="utf-8", errors="replace"):
    for m in re.finditer(r'"stream_name":"(\w+)","time":([0-9.]+),"data":"((?:[^"\\]|\\.)*)"', raw):
        lines.append((m.group(1), float(m.group(2)), json.loads('"' + m.group(3) + '"')))
text = [t for _, _, t in lines]


def first(pat):
    for i, t in enumerate(text):
        if re.search(pat, t):
            return i, t.strip()[:400]
    return None, None


checks = {}
ig, tg = first(r"V4B-OWN GUARD armed")
ia, ta = first(r"AHMED-SHA OK")
checks["guard_armed"] = (ig is not None, tg)
checks["ahmed_sha_93"] = (ta is not None and "AHMED-SHA OK: 93 files" in ta, ta)
checks["guard_before_ahmed_sha"] = (ig is not None and ia is not None and ig < ia, f"{ig} < {ia}")
_, te = first(r"E1-DET")
checks["e1_det"] = (te is not None and "d914bf9d5eb5" in te, te)
_, tb = first(r"V4B-OWN: bundle")
checks["bundle"] = (tb is not None and "d393162faa93" in tb and "db00d425" in tb, tb)
_, tn = first(r"V4B-OWN: Engine 1 on")
checks["engine1"] = (tn is not None and "fe_Dp.pt" in tn and "ranker_R1.pkl" in tn and re.search(r"violations\s+0\b", tn or "") is not None, tn)
iv, tv = first(r"V4B-OWN GUARD violation")
checks["no_guard_violation_lines"] = (iv is None, tv)
bad = [t.strip()[:300] for s, _, t in lines
       if re.search(r"Traceback|Error\b|FAILED|status': 'error|UPSTREAM FAIL", t) and "error_ppm" not in t]
checks["no_errors"] = (not bad, bad[:8])
for k, (ok, info) in checks.items():
    print(("PASS " if ok else "FAIL ") + k, "|", info)
print("log end t =", round(lines[-1][1]) if lines else None, "s")

ids = list(json.load(open(os.path.join(ref, "eng_lists.json"))))
a = {r["molecule_id"]: r["smiles"].split(";") for r in csv.DictReader(open(ref_sub))}
b = {r["molecule_id"]: r["smiles"].split(";") for r in csv.DictReader(open(os.path.join(new, "submission.csv")))}
assert set(a) == set(b), "molecule ids differ"
print("smoke ids:", len(ids))
f12 = [m for m in ids if a[m][0] != b[m][0]]
lists = [m for m in ids if a[m] != b[m]]
print("f12 (top-1 changed on smoke):", len(f12), f12)
print("smoke lists changed:", len(lists), lists)
for m in ids:
    ra, rb = a[m], b[m]
    pos = [rb.index(x) + 1 if x in rb else None for x in ra[:3]]
    print(f"  {m}: c19 top1..3 -> c21 ranks {pos}; len {len(ra)}->{len(rb)}")
other = [m for m in a if m not in ids and a[m] != b[m]]
print("non-smoke rows changed:", len(other))
print("G5:", "PASS" if all(ok for ok, _ in checks.values()) else "FAIL")
