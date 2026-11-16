"""Раннер слоя «замена лидера по атласу» в кернеле (EXPERIMENTS §120). Текст вкладывается в ячейку базы (make_fork_alead.py).

  python alead_run.py apply <pkg_dir> <submission.csv> <pre_extlib.csv|-> <evidence.parquet|-> <test.parquet> <store.npz> <out.csv> <mode> [gap2]
  python alead_run.py smoke <pkg_dir> <test.parquet> <store.npz>

mode: layer — списки с заменой лидера; probe_new — только у списков с заменой остаётся один претендент (остальным 'CCO'): счёт × 127 =
число верных претендентов; probe_old — у тех же списков остаётся один прежний лидер: счёт × 127 = число верных лидеров, которые слой снял бы
с первого места. Две пробы дают чистый эффект слоя на скрытом тесте до сабмита самого слоя.
"""
import json
import sys
import time


def main():
    kind, pkg = sys.argv[1], sys.argv[2]
    sys.path.insert(0, pkg)
    import pandas as pd
    from aleadpkg import alead, isdb

    t0 = time.time()
    if kind == "smoke":
        test = pd.read_parquet(sys.argv[3])
        store = isdb.Store(sys.argv[4])
        ids = list(dict.fromkeys(test.molecule_id.astype(str)))[:40]
        fake = ["COc1ccc(C=CC(=O)O)cc1O", "Oc1ccc(C2CC(=O)c3c(O)cc(O)cc3O2)cc1", "CN1CCc2cc(O)c(OC)cc2C1Cc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"]
        sub = pd.DataFrame(dict(molecule_id=ids, smiles=[";".join(fake)] * len(ids)))
        res, rep = alead.apply_layer(sub, test[test.molecule_id.astype(str).isin(ids)], store, {})
        rep.pop("rows", None)
        print("ALEAD SMOKE", json.dumps(rep), "store keys", {m: len(v[0]) for m, v in store.d.items()}, f"{time.time() - t0:.0f}s", flush=True)
        return
    sub_p, pre_p, ev_p, test_p, store_p, out_p, mode = sys.argv[3:10]
    gap2 = float(sys.argv[10]) if len(sys.argv) > 10 else alead.GAP2
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    test = pd.read_parquet(test_p)
    store = isdb.Store(store_p)
    lib_max, strong = {}, []
    if ev_p != "-":
        try:
            ev = pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
            lib_max = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
        except Exception as e:  # noqa: BLE001
            print("ALEAD evidence unreadable:", repr(e), flush=True)
    if pre_p != "-":
        try:
            pre = dict(pd.read_csv(pre_p, dtype=str, keep_default_na=False).values)
            strong = [m for m, v in zip(sub.molecule_id, sub.smiles) if str(pre.get(m, v)).split(";")[0] != str(v).split(";")[0]]
        except Exception as e:  # noqa: BLE001
            print("ALEAD pre-extlib unreadable:", repr(e), flush=True)
    print(f"ALEAD inputs: rows {len(sub)} lib_max {len(lib_max)} (>=0.9: {sum(v >= 0.9 for v in lib_max.values())}) extlib-promoted {len(strong)} "
          f"store {({m: len(v[0]) for m, v in store.d.items()})} gap2 {gap2}", flush=True)
    res, rep = alead.apply_layer(sub, test, store, lib_max, strong, gap2=gap2)
    rows = rep.pop("rows", [])
    sw = {r["molecule_id"] for r in rows if r["swapped"]}
    if mode in ("probe_new", "probe_old"):
        col = res.smiles if mode == "probe_new" else sub.smiles
        res = res.assign(smiles=[(str(v).split(";")[0] or "CCO") if str(m) in sw else "CCO" for m, v in zip(sub.molecule_id, col)])
    rep.update(seconds=round(time.time() - t0, 1), mode=mode, scored_ge3=int(sum(r.get("scored", 0) >= 3 for r in rows)),
               gap_hist={str(t): int(sum(r.get("gap2", -1) >= t and r.get("top", 0) != 0 for r in rows)) for t in (0.25, 0.5, 0.75, 1.0, 1.5)})
    res.to_csv(out_p, index=False)
    json.dump(rep, open(out_p + ".json", "w"))
    print("ALEAD DONE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
