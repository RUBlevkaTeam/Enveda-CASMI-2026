"""Features of the learned fusion (EXPERIMENTS §76): one code for training on dumps and for the last cell of a submission."""
import math

LISTS = ("final", "base_tail", "engine", "ours", "pubchem", "prefusion")
FEATS = [f"inv_{c}" for c in LISTS] + [f"in_{c}" for c in LISTS] + ["n_lists", "ice_z", "gl_z", "has_ice", "has_gl", "lib_max", "ours_p1", "ours_margin", "pc_S", "pc_pop",
                                                                       "same_formula_leader", "n_cand", "final_is_leader"]


def stack_z(v, s):
    x = [float(y) for y in v.values() if y is not None and math.isfinite(float(y))]
    y = v.get(s)
    if y is None or not math.isfinite(float(y)) or len(x) < 2:
        return 0.0
    mean = sum(x) / len(x)
    sd = math.sqrt(sum((a - mean) ** 2 for a in x) / len(x))
    return (float(y) - mean) / sd if sd > 0 else 0.0


def stack_rows(L, key, form, ice, gl, lib_max, oc, pm):
    """One molecule: L {list: SMILES} → [dict(key, smiles, final_rank, features)], first 60 of each list, one row per key."""
    rank = {c: {} for c in LISTS}
    rep = {}
    for c in LISTS:
        for i, s in enumerate((L.get(c) or [])[:60]):
            k = key(s)
            if k and s != "CCO":
                rank[c].setdefault(k, i + 1)
                rep.setdefault(k, s)
    lead = next((s for s in (L.get("final") or []) if s != "CCO"), None)
    fl = form(lead) if lead else None
    rows = []
    for k, s in rep.items():
        r = dict(key=k, smiles=s, final_rank=rank["final"].get(k, 999))
        for c in LISTS:
            x = rank[c].get(k)
            r[f"inv_{c}"] = 1.0 / x if x else 0.0
            r[f"in_{c}"] = int(x is not None)
        r.update(n_lists=sum(r[f"in_{c}"] for c in LISTS), ice_z=stack_z(ice, s), gl_z=stack_z(gl, s), has_ice=int(s in ice), has_gl=int(s in gl), lib_max=float(lib_max or 0),
                 ours_p1=float((oc or {}).get("p1") or 0), ours_margin=float((oc or {}).get("margin") or 0), pc_S=float((pm or {}).get("S") or 0),
                 pc_pop=float((pm or {}).get("top_pop") or 0), same_formula_leader=int(form(s) == fl), n_cand=len(rep), final_is_leader=int(rank["final"].get(k) == 1))
        rows.append(r)
    return rows
