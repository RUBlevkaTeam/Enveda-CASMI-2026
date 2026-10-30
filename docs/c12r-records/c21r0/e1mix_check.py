"""Проверка коммита c21r0 / c21o / c21od (EXPERIMENTS §52): маркеры E1-MIX и смены топ-1 на 12 смоук-молекулах против c19 v2
и c21 v1. usage: e1mix_check.py <out> <fe3> <ranker file> <res: v4b|bundle> <c19_out_v2> <c19 sub.csv> <c21 sub.csv>"""
import csv, json, os, re, sys

new, fe3, rk, res, ref, ref_sub, c21_sub = sys.argv[1:8]
logp = next(os.path.join(new, f) for f in sorted(os.listdir(new)) if f.endswith(".log"))
text = []
for raw in open(logp, encoding="utf-8", errors="replace"):
    for m in re.finditer(r'"stream_name":"(\w+)","time":([0-9.]+),"data":"((?:[^"\\]|\\.)*)"', raw):
        text.append(json.loads('"' + m.group(3) + '"'))


def first(pat):
    for i, t in enumerate(text):
        if re.search(pat, t):
            return i, t.strip()[:400]
    return None, None


checks = {}
_, ta = first(r"AHMED-SHA OK")
checks["ahmed_sha_95"] = (ta is not None and "AHMED-SHA OK: 95 files" in ta, ta)
_, te = first(r"E1-DET")
checks["e1_det"] = (te is not None and "d914bf9d5eb5" in te, te)
_, tm = first(r"E1-MIX: \{")
want_res = "v4b_own/res" if res == "bundle" else "fe_v4/res"
checks["mix_setup"] = (tm is not None and f"'{fe3}'" in tm and f"/{rk}" in tm and want_res in tm, tm)
_, tn = first(r"E1-MIX: Engine 1 on")
checks["mix_engine"] = (tn is not None and f"'{fe3}'" in tn and f"+ {rk}" in tn, tn)
_, td = first(r"derivation prior self-test mismatches")
checks["derivation_self_test_0"] = (td is not None and td.endswith(": 0"), td)
_, tv = first(r"V4B-OWN")
checks["no_v4b_own_lines"] = (tv is None, tv)
bad = [t.strip()[:300] for t in text
       if re.search(r"Traceback|Error\b|FAILED|status': 'error|UPSTREAM FAIL", t) and "error_ppm" not in t]
checks["no_errors"] = (not bad, bad[:8])
for k, (ok, info) in checks.items():
    print(("PASS " if ok else "FAIL ") + k, "|", info)

ids = list(json.load(open(os.path.join(ref, "eng_lists.json"))))
rd = lambda p: {r["molecule_id"]: r["smiles"].split(";") for r in csv.DictReader(open(p))}
a, b, c = rd(ref_sub), rd(os.path.join(new, "submission.csv")), rd(c21_sub)
assert set(a) == set(b) == set(c), "molecule ids differ"
for name, base in (("c19", a), ("c21", c)):
    f12 = [m for m in ids if base[m][0] != b[m][0]]
    lists = [m for m in ids if base[m] != b[m]]
    other = [m for m in base if m not in ids and base[m] != b[m]]
    print(f"vs {name}: f12 {len(f12)} {f12}; smoke lists changed {len(lists)}; non-smoke rows changed {len(other)}")
print("G:", "PASS" if all(ok for ok, _ in checks.values()) else "FAIL")
