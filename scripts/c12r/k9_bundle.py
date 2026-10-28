"""k9 casmi-c12r-v4b (CPU): the v4b-own bundle that c21 mounts through kernel_sources (docs/c12r-runbook.md §3.10).

out/v4b_own/ (a sub-directory: the bundle's MANIFEST.json must not sit next to the run manifest.json of the driver):
  fe_Dp.pt                  D' (k5: EMA of step 20 000)
  ranker_R1.pkl / .json     R1 (k8b: train_v4_ranker on feats_OD)
  res/**                    family resources: k2r out/res/** + res/derivation/parity_fixture.pkl (k8a, GR(d))
  LICENSE, NOTICE           full MIT texts (ahmed's training code; DreaMS port, Bushuiev) + the CC BY 4.0 line of the
                            DreaMS checkpoint with title / creators verbatim from k1 zenodo_record.json (§3.11)
  MANIFEST.json             the format of casmi26-v4b-models (build_v4v1.py:244–248): families, family_features,
                            fe_models [A, B, D'] (A / B: files of casmi26-v4b-models under the pins of scripts/ahmed_sha.json,
                            src 'v4b'; D': this bundle, src 'bundle'), ranker, files {rel: sha256}; plus the run_id of
                            every source kernel. fe_A, fe_B and ahmed's code are NOT copied (c21 mounts casmi26-v4b-models).
Nothing is unpickled here (R1's metadata comes from ranker_R1.json).
"""
from __future__ import annotations

import os
import time

import c12r_driver as D

BUNDLE = "v4b_own"


def ccby_line(zenodo_record: dict, what: str) -> str:
    meta = zenodo_record.get("metadata") or {}
    creators = "; ".join((c.get("name") or (c.get("person_or_org") or {}).get("name") or "")
                         for c in meta.get("creators") or [])
    return (f"{meta.get('title')} ({creators}), Zenodo record 10997887, https://zenodo.org/records/10997887, licensed "
            f"under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); fine-tuned (modified) by kratosyan, 2026 "
            f"({what}).")


def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    out = os.path.join(D.OUT, BUNDLE)
    os.makedirs(out, exist_ok=True)
    src = {n: os.path.join(roots[n], "out") for n in ("K1", "K2R", "K5", "K8A", "K8B")}
    files = {}

    def put(path: str, rel: str) -> None:
        sha, _ = D.copy_hashed(path, os.path.join(out, rel))
        files[rel] = sha

    put(os.path.join(src["K5"], "fe_Dp.pt"), "fe_Dp.pt")
    put(os.path.join(src["K8B"], "ranker_R1.pkl"), "ranker_R1.pkl")
    put(os.path.join(src["K8B"], "ranker_R1.json"), "ranker_R1.json")
    res = os.path.join(src["K2R"], "res")
    for rel in sorted(D.hash_tree(res)):
        put(os.path.join(res, rel), f"res/{rel}")
    put(os.path.join(src["K8A"], "res_O", "derivation", "parity_fixture.pkl"), "res/derivation/parity_fixture.pkl")
    zr = D.read_json(os.path.join(src["K1"], "zenodo_record.json"))
    cc = ccby_line(zr, "fe_Dp.pt = DreamsFP fine-tune of this checkpoint with the MIT code of Ahmed Berat Özer")
    with open(os.path.join(out, "LICENSE"), "w", encoding="utf-8") as f:
        f.write(cfg["license_text"])
    with open(os.path.join(out, "NOTICE"), "w", encoding="utf-8") as f:
        f.write(cfg["bundle_notice"] + "\n=== DreaMS checkpoint (base of fe_Dp.pt) ===\n" + cc + "\n")
    for n in ("LICENSE", "NOTICE"):
        files[n] = D.sha256_file(os.path.join(out, n))
    rk = D.read_json(os.path.join(src["K8B"], "ranker_R1.json"))
    v4b_man = D.read_json(os.path.join(roots["K0"], "out", "snap", "v4b", "MANIFEST.json"))
    fams = list(v4b_man.get("families") or [])
    fam_feats = [f for f in rk["features"] if "__" in f]
    seeds = [s for s in str(rk.get("seeds", "")).split(",") if s]
    res_fams = sorted({r.split("/")[1] for r in files if r.startswith("res/")})
    chk = dict(families_v4b=fams, families_R1=rk.get("fams"), families_equal=sorted(fams) == sorted(rk.get("fams") or []),
               family_features_in_families=all(f.split("__")[0] in fams for f in fam_feats),
               n_features=len(rk["features"]), n_features_ok=len(rk["features"]) == cfg["n_features"],
               res_families=res_fams, res_ok=set(cfg["res_families"]) <= set(res_fams),
               fixture=files.get("res/derivation/parity_fixture.pkl") is not None,
               ranker_sha_matches_pin=files["ranker_R1.pkl"] == (cfg["inputs"]["K8B"].get("pin") or {}).get(
                   "files", {}).get("out/ranker_R1.pkl"),
               fe_dp_sha_matches_pin=files["fe_Dp.pt"] == (cfg["inputs"]["K5"].get("pin") or {}).get(
                   "files", {}).get("out/fe_Dp.pt"))
    up = run.manifest.get("upstream", {})
    sources = {n: dict(ref=v.get("ref"), version=v.get("version"), run_id=v.get("run_id")) for n, v in sorted(up.items())}
    pins = cfg["v4b_pins"]
    man = dict(dataset=f"{cfg['user']}/{cfg['slug']} (kernel output out/{BUNDLE})", run_id=run.run_id,
               created=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), engine=v4b_man.get("engine"),
               families=fams, family_features=fam_feats,
               fe_models=[dict(name="A", file="fe_A.pt", src="v4b", dataset=cfg["v4b_dataset"], sha256=pins["fe_A.pt"]),
                          dict(name="B", file="fe_B.pt", src="v4b", dataset=cfg["v4b_dataset"], sha256=pins["fe_B.pt"]),
                          dict(name="D'", file="fe_Dp.pt", src="bundle", source=sources.get("K5"),
                               sha256=files["fe_Dp.pt"])],
               ranker=dict(file="ranker_R1.pkl", source=sources.get("K8B"), sha256=files["ranker_R1.pkl"],
                           n_features=len(rk["features"]), rounds=rk.get("rounds"), seeds=rk.get("seeds"),
                           n_boosters=len(seeds), n_groups=rk.get("n_groups"), n_rows=rk.get("n_rows")),
               res=dict(source=sources.get("K2R"), parity_fixture=sources.get("K8A"), families=res_fams),
               sources=sources, files=dict(sorted(files.items())),
               c12r=dict(runbook="docs/c12r-runbook.md §3.10", deviations=cfg["deviations"],
                         license="LICENSE (MIT: Ahmed Berat Özer; DreaMS port: Roman Bushuiev), NOTICE (CC BY 4.0)"))
    D.write_json(os.path.join(out, "MANIFEST.json"), man)
    ok = (chk["families_equal"] and chk["family_features_in_families"] and chk["n_features_ok"] and chk["res_ok"]
          and chk["fixture"] and chk["ranker_sha_matches_pin"] and chk["fe_dp_sha_matches_pin"]
          and [m["name"] for m in man["fe_models"]] == ["A", "B", "D'"])
    run.gate("bundle", ok, **chk)
    D.write_json(os.path.join(D.OUT, "k9_report.json"), dict(checks=chk, manifest_sha256=D.sha256_file(
        os.path.join(out, "MANIFEST.json")), files=len(files), ccby=cc, sources=sources))
    return "PASS" if ok else "FAIL"
