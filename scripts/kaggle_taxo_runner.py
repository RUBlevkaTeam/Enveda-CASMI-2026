"""Раннер слоя «таксономический приор по тесту» в кернеле (EXPERIMENTS §109). Текст вкладывается в ячейку форка.

  python taxo_run.py apply <pkg_dir> <submission.csv> <pre_extlib.csv|-> <evidence.parquet|-> <np.parquet> <genus.parquet> <out.csv>
  python taxo_run.py smoke <pkg_dir> <np.parquet> <genus.parquet>
"""
import json
import sys
import time


def metric_key(s):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    try:
        m = Chem.MolFromSmiles(s)
        return Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14] if m else None
    except Exception:  # noqa: BLE001
        return None


def main():
    kind, pkg = sys.argv[1], sys.argv[2]
    sys.path.insert(0, pkg)
    import pandas as pd
    from taxopkg import taxo

    t0 = time.time()
    if kind == "smoke":
        taxa = taxo.load_taxa(sys.argv[3], sys.argv[4])
        n = pd.read_parquet(sys.argv[3], columns=["scorer_key", "smiles", "formula"]).dropna()
        n = n[n.scorer_key.isin(taxa)]
        f = n.groupby("formula").filter(lambda g: 4 <= len(g) <= 12).groupby("formula").head(12)
        rows, keys = [], {}
        for i, (_, g) in enumerate(f.groupby("formula")):
            if i >= 60:
                break
            rows.append((f"s{i}", ";".join(g.smiles)))
            keys.update(dict(zip(g.smiles, g.scorer_key)))
        sub = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
        res, rep = taxo.apply_layer(sub, keys, taxa)
        print("TAXO SMOKE", json.dumps({k: v for k, v in rep.items() if k != "top_genera"}), "taxa", len(taxa), f"{time.time() - t0:.0f}s", flush=True)
        return
    sub_p, pre_p, ev_p, np_p, g_p, out_p = sys.argv[3:9]
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    taxa = taxo.load_taxa(np_p, g_p)
    lib_max, keys, strong = {}, {}, []
    if ev_p != "-":
        try:
            ev = pd.read_parquet(ev_p)
            if "library_max" in ev.columns:
                lib_max = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
            if "metric_key" in ev.columns:
                keys = {str(s): str(k) for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str) and len(k) == 14}
        except Exception as e:  # noqa: BLE001
            print("TAXO evidence unreadable:", repr(e), flush=True)
    if pre_p != "-":
        try:
            pre = dict(pd.read_csv(pre_p, dtype=str, keep_default_na=False).values)
            strong = [m for m, v in zip(sub.molecule_id, sub.smiles) if str(pre.get(m, v)).split(";")[0] != str(v).split(";")[0]]
        except Exception as e:  # noqa: BLE001
            print("TAXO pre-extlib unreadable:", repr(e), flush=True)
    # ключи лидеров, которых нет в кэше конвейера (вставки ExtLib), считаем сами; остальным кандидатам без ключа бонус не положен
    miss = [v.split(";")[0] for v in sub.smiles if v and v.split(";")[0] not in keys]
    for s in miss[:400]:
        k = metric_key(s)
        if k:
            keys[s] = k
    print(f"TAXO inputs: rows {len(sub)} taxa {len(taxa)} keys {len(keys)} leader keys computed {len(miss)} lib>=0.9 {sum(v >= 0.9 for v in lib_max.values())} extlib-promoted {len(strong)}", flush=True)
    res, rep = taxo.apply_layer(sub, keys, taxa, lib_max, strong)
    rep["seconds"] = round(time.time() - t0, 1)
    res.to_csv(out_p, index=False)
    json.dump(rep, open(out_p + ".json", "w"))
    print("TAXO DONE", json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
