"""Раннер слоя «сеть внутри теста» в кернеле (EXPERIMENTS §108). Текст вкладывается в ячейку форка (make_fork_tnet.py).

  python tnet_run.py apply  <pkg_dir> <submission.csv> <pre_extlib.csv|-> <evidence.parquet|-> <test.parquet> <out.csv> <mode>
  python tnet_run.py smoke  <pkg_dir> <test.parquet> <out_dir>

apply: списки форка → слой → out.csv и out.csv.json (отчёт). mode: layer — списки со вставками; probe — только новые
продукты слоя (остальным молекулам 'CCO'), это измерение, а не кандидат в финалы.
smoke: видимый тест, поддельные лидеры — проверка, что код и RDKit работают в образе.
"""
import json
import sys
import time


def main():
    kind, pkg = sys.argv[1], sys.argv[2]
    sys.path.insert(0, pkg)
    import pandas as pd
    from tnetpkg import tnet

    t0 = time.time()
    if kind == "smoke":
        test = pd.read_parquet(sys.argv[3])
        ids = list(dict.fromkeys(test.molecule_id.astype(str)))
        fake = ["COc1ccc(C=CC(=O)O)cc1O", "Oc1ccc(C2CC(=O)c3c(O)cc(O)cc3O2)cc1", "CN1CCc2cc(O)c(OC)cc2C1Cc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"]
        sub = pd.DataFrame(dict(molecule_id=ids, smiles=[";".join(fake[i % 4:] + fake[:i % 4]) for i in range(len(ids))]))
        res, rep = tnet.apply_layer(sub, test, {}, ids[::3], tau=0.5)
        rep.pop("rows", None)
        print("TNET SMOKE", json.dumps(rep), f"{time.time() - t0:.0f}s", flush=True)
        return
    sub_p, pre_p, ev_p, test_p, out_p, mode = sys.argv[3:9]
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    test = pd.read_parquet(test_p)
    lib_max, keys, strong = {}, {}, []
    if ev_p != "-":
        try:
            ev = pd.read_parquet(ev_p)
            if "library_max" in ev.columns:
                lib_max = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
            if "metric_key" in ev.columns:
                keys = {str(s): str(k) for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str) and len(k) == 14}
        except Exception as e:  # noqa: BLE001
            print("TNET evidence unreadable:", repr(e), flush=True)
    if pre_p != "-":
        try:
            pre = dict(pd.read_csv(pre_p, dtype=str, keep_default_na=False).values)
            strong = [m for m, v in zip(sub.molecule_id, sub.smiles) if str(pre.get(m, v)).split(";")[0] != str(v).split(";")[0]]
        except Exception as e:  # noqa: BLE001
            print("TNET pre-extlib unreadable:", repr(e), flush=True)
    print(f"TNET inputs: rows {len(sub)} lib_max {len(lib_max)} (>=0.9: {sum(v >= 0.9 for v in lib_max.values())}) keys {len(keys)} extlib-promoted {len(strong)}", flush=True)
    res, rep = tnet.apply_layer(sub, test, lib_max, strong, keys=keys)
    if mode == "probe":
        old = dict(zip(sub.molecule_id, sub.smiles))
        rows = []
        for m, v in zip(res.molecule_id, res.smiles):
            was = set(old[m].split(";"))
            new = [x for x in v.split(";") if x not in was]
            rows.append(";".join(new) if new else "CCO")
        res = res.assign(smiles=rows)
        rep["probe_rows"] = int(sum(r != "CCO" for r in rows))
    rep["seconds"] = round(time.time() - t0, 1)
    rep["mode"] = mode
    rows = rep.pop("rows", [])
    rep["n_rows"] = len(rows)
    res.to_csv(out_p, index=False)
    json.dump(rep, open(out_p + ".json", "w"))
    print("TNET DONE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
