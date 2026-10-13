"""Форк публичного E006 (canqiang/casmi26-e006-window-40-ice-fallback-true, LB 0.440 = наш ours0) + PubChem join.

PubChem join (huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421, Apache-2.0, модуль pc_join.py): лучшие
N кандидатов PubChem-канала (структуры вне пула) входят в набор кандидатов движка v1 и получают все его признаки и место
от его ранкера, а не только фиксированные слоты 2/4/6/8/10 или 4/8/12/16/20. На базе v4n 0.409 → 0.420.

Публичные ноутбуки в репозиторий не кладутся: скрипт берёт скачанные копии (`kaggle kernels pull … -m`) и меняет в E006:
1. ячейку PubChem-канала — глубина списка CASMI_PC_K (K = 25 в probe_core2 → из окружения); первые 25 (всё, что видит
   остальной E006: слоты, правило продвижения, вход ICEBERG/GLACIER, хвост) не меняются, глубокий список — PC_DEEP;
2. ячейку движка v1 — pc_join.install(E, V, 'first');
3. ячейку базовых списков — инъекция первых N из PC_DEEP перед V.run, если lib_max < PC_JOIN_MAX_LIB (на коммите —
   без ворот, чтобы код прошёл на всех 12 молекулах); в BASE у вставленных строк — исходный SMILES PubChem.
   Вставленные строки идут с pid −1, как продукты генератора: популярность пула их не двигает, группа формулы '|gen'
   (так же в оригинальном join).
Слияние PubChem по слотам дальше видит те же 25 структур и пропускает уже попавшие в список (merge сравнивает ключи).

  python scripts/prepare_kaggle_e006.py --user kratosyan --src <E006 .ipynb> --src-meta <его kernel-metadata.json> \
      --join-src <ноутбук huseyinemreaksoy .ipynb> --join-n 50 --join-max-lib 0.7
  kaggle kernels push -p artifacts/kaggle/e006_join_kernel --accelerator NvidiaTeslaT4
"""
from __future__ import annotations

import argparse
import ast
import json

from casmi import config

GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"

PC_RUN_OLD = "PC = {}\ntry:\n    rr = subprocess.run([sys.executable, '/kaggle/working/pc_runner.py'"
PC_WRITE_OLD = "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)\n"
PC_WRITE_NEW = '''PC_JOIN_N, PC_JOIN_MAX_LIB = {n}, {max_lib}   # JOIN (kratosyan): PubChem join huseyinemreaksoy
assert CORE.count('\\nK = 25\\n') == 1, 'probe_core2: K = 25 не найден'
CORE = CORE.replace('\\nK = 25\\n', "\\nK = int(os.environ.get('CASMI_PC_K', 25))\\n")   # JOIN: глубина списка
os.environ['CASMI_PC_K'] = str(max(25, PC_JOIN_N))
''' + PC_WRITE_OLD
PC_LOADED_OLD = "print('pubchem lists', len(PC), f'{time.time()-T0:.0f}s')\n"
PC_LOADED_NEW = '''PC_DEEP = {}                                 # JOIN: глубокий список — для инъекции; остальной E006 видит первые 25
for _m, _p in PC.items():
    PC_DEEP[_m] = dict(pc=list(_p['pc']), pc_fz=list(_p['pc_fz']), pc_keys=list(_p['pc_keys']),
                       best_pool_fz=_p.get('best_pool_fz'))
    for _k in ('pc', 'pc_fz', 'pc_keys'):
        _p[_k] = _p[_k][:25]
print('JOIN: deep PubChem lists', len(PC_DEEP), 'max depth', max([len(v['pc']) for v in PC_DEEP.values()] or [0]))
''' + PC_LOADED_OLD

ENGINE_OLD = "print('engine ready; ranker features', len(RK_FEATS), 'boosters', len(RK_B), f'{time.time()-T0:.0f}s')\n"
ENGINE_ADD = '''PC_JOIN_SRC = {src!r}   # JOIN: pc_join.py из huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421 (Apache-2.0)
open('/kaggle/working/pc_join.py', 'w').write(PC_JOIN_SRC)
if '/kaggle/working' not in sys.path:
    sys.path.append('/kaggle/working')
import pc_join
from casmi import frag as fragmod
pc_join.install(E, V, 'first')
print('JOIN: installed, N', PC_JOIN_N, 'max lib', PC_JOIN_MAX_LIB, flush=True)
'''

LOOP_INIT_OLD = "BASE, n_err = {}, 0\n"
LOOP_INIT_NEW = "BASE, n_err = {}, 0\nn_join, n_join_mol, n_join_err = 0, 0, 0   # JOIN\n"
RUN_OLD = '''        try:
            C, X, F, names, info = V.run(spectra, target)
            lib_max = float(info.get('lib_max', 0.0))
'''
RUN_NEW = '''        try:
            recs, _out = [], {}                      # JOIN: инъекция PubChem-кандидатов (pc_join), без неё — как в E006
            try:
                _p = PC_DEEP.get(mid) or PC_DEEP.get(str(mid))
                _gate = PC_JOIN_MAX_LIB if IS_RERUN else None     # коммит: join на каждой молекуле — баг должен уронить коммит
                if _p and PC_JOIN_N > 0 and (_gate is None or pc_join.library_max(E, spectra, target) < _gate):
                    _ix = pc_join.select_injection(_p, PC_JOIN_N)
                    recs = pc_join.build_records([_p['pc'][i] for i in _ix], [_p['pc_keys'][i] for i in _ix], chem, fragmod,
                                                 P.bits, fz=[_p['pc_fz'][i] for i in _ix])
                    recs = [r for r in recs if abs(r['mass'] - target) <= target * 30e-6]
            except Exception as e:
                if not IS_RERUN:
                    raise
                print('PC JOIN FAILED -> no injection', mid, repr(e)); recs = []; n_join_err += 1
            pc_join.set_injection(E, recs)
            try:
                C, X, F, names, info = V.run(spectra, target)
            except Exception as e:
                if not recs or not IS_RERUN:
                    raise
                print('JOINED RUN FAILED -> run without injection', mid, repr(e)); n_join_err += 1
                pc_join.set_injection(E, []); C, X, F, names, info = V.run(spectra, target)
            _ji = pc_join.injected_info(E)
            n_join += len(_ji); n_join_mol += int(len(_ji) > 0)
            _out = {len(C.pid) - len(_ji) + t: d['pc_smiles'] for t, d in enumerate(_ji)}   # исходный SMILES PubChem
            pc_join.set_injection(E, [])
            if (gi + 1) % 50 == 0:                   # кэши строк pid < 0 по SMILES (~33 МБ на молекулу при N 50)
                for _fm, _c in (('fragnet', '_GEN'), ('frag2', '_GF'), ('frag2', '_GC')):
                    if _fm in V.mods and hasattr(V.mods[_fm], _c):
                        getattr(V.mods[_fm], _c).clear()
            lib_max = float(info.get('lib_max', 0.0))
'''
APPEND_OLD = "seen.add(k); smis.append(C.smiles[i]); keys.append(k)"
APPEND_NEW = "seen.add(k); smis.append(_out.get(int(i), C.smiles[i])); keys.append(k)"
DONE_OLD = "print('errors', n_err, '| popularity re-ranked lists', n_pp)\n"
DONE_NEW = DONE_OLD + "print('JOIN: injected rows', n_join, 'in', n_join_mol, 'molecules, failures', n_join_err, flush=True)\n"


def embedded_module(nb: dict, name: str) -> str:
    """Исходник модуля из словаря EMBED ноутбука huseyinemreaksoy."""
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] != "code" or "EMBED = {" not in src:
            continue
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EMBED":
                return ast.literal_eval(node.value)[name]
    raise KeyError(name)


def patch_cell(nb: dict, marker: str, pairs: list[tuple[str, str]]) -> None:
    hit = [c for c in nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hit) == 1, (marker, len(hit))
    s = "".join(hit[0]["source"])
    for old, new in pairs:
        assert s.count(old) == 1, (marker, old[:60], s.count(old))
        s = s.replace(old, new)
    hit[0]["source"] = s.splitlines(keepends=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--src", required=True, help="скачанный .ipynb E006 (canqiang)")
    ap.add_argument("--src-meta", required=True, help="его kernel-metadata.json (датасеты)")
    ap.add_argument("--join-src", required=True, help="скачанный .ipynb huseyinemreaksoy с pc_join.py")
    ap.add_argument("--join-n", type=int, default=50, help="сколько PubChem-кандидатов входит в движок v1 (0 — выкл.)")
    ap.add_argument("--join-max-lib", type=float, default=0.7, help="инъекция только при lib_max < порога")
    ap.add_argument("--docker-image", default=GOOD_IMAGE)
    ap.add_argument("--slug", default="casmi26-e006-join")
    ap.add_argument("--out", default="e006_join_kernel")
    args = ap.parse_args()
    nb = json.load(open(args.src))
    join_src = embedded_module(json.load(open(args.join_src)), "pc_join.py")
    patch_cell(nb, PC_RUN_OLD, [(PC_WRITE_OLD, PC_WRITE_NEW.format(n=args.join_n, max_lib=args.join_max_lib)),
                                (PC_LOADED_OLD, PC_LOADED_NEW)])
    patch_cell(nb, ENGINE_OLD, [(ENGINE_OLD, ENGINE_OLD + ENGINE_ADD.format(src=join_src))])
    patch_cell(nb, "POOLPOP_MU = 0.15", [(LOOP_INIT_OLD, LOOP_INIT_NEW), (RUN_OLD, RUN_NEW), (APPEND_OLD, APPEND_NEW),
                                         (DONE_OLD, DONE_NEW)])
    for c in nb["cells"]:                       # все ячейки должны компилироваться
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "<cell>", "exec")
    nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": [
        "# CASMI26 E006 + PubChem join\n\n",
        "Fork of canqiang/casmi26-e006-window-40-ice-fallback-true (LB 0.440; credits there). Added: the PubChem join of "
        "huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-421 (Apache-2.0, pc_join.py): the best "
        f"{args.join_n} PubChem-only candidates of molecules with lib_max < {args.join_max_lib} are ranked by the main "
        "engine together with the pool candidates.\n"]})
    out = config.artifacts_dir() / "kaggle" / args.out
    out.mkdir(parents=True, exist_ok=True)
    fn = f"{args.slug}.ipynb"
    json.dump(nb, open(out / fn, "w"), ensure_ascii=False, indent=1)
    meta = json.load(open(args.src_meta))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": fn, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": [d for d in meta.get("dataset_sources", []) if d],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"], "kernel_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4", "docker_image": args.docker_image}, indent=1))
    print(f"готово: {out / fn}; join N {args.join_n}, lib_max < {args.join_max_lib}; ячеек {len(nb['cells'])}")


if __name__ == "__main__":
    main()
