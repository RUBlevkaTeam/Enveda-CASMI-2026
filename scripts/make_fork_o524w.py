"""o524w = o524s + ярус VT в «слабой» страте блоком со 2-го места, лидер не трогается (идея 1 третьего разбора, EXPERIMENTS §232).

  .venv/bin/python scripts/make_fork_o524w.py      # artifacts/kaggle/fork_o524w_kernel

В ячейке яруса (VT_RULE strat = 'notrestpos') молекулы слабой страты (только положительные спектры, библиотека < 0.825, ExtLib не
менял лидера) раньше получали список конвейера без изменений. Теперь для них vt_core.merge(L, d, {'mode': 'pos', 'positions':
[2..9]}): первые 8 новых кандидатов яруса (ключа нет в списке) встают на места 2–9, лидер и порядок остальных сохраняются.
Списки, где лидера сменил атлас, и молекулы без записи яруса не трогаются. Ошибка на молекуле — её список без изменений.
Дальше: согласие с аналогами этих молекул не касается (merge с VT_RULE ≠ текущий список → 'outside'); STRAT отдаёт слабым
спискам снимок submission_pre_overlay.csv, сделанный после яруса, — вставка сохраняется.
"""
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/kaggle/fork_o524s_kernel"
OUT = ROOT / "artifacts/kaggle/fork_o524w_kernel"
ENC = re.compile(r"_v66ag_lz\.decompress\(_v66ag_b64\.b85decode\('([^']+)'\)\)\nassert _v66ag_hash\.sha256\(_v66ag_body\)\.hexdigest\(\) == '([0-9a-f]{64})'")
OLD = """        if str(mid) in _al_sw or (strat is not None and str(mid) not in strat):      # outside the stratum: pipeline list (a probe scores only the stratum)
"""
NEW = """        if WEAK_RULE and not _probe and strat is not None and str(mid) not in strat and str(mid) not in _al_sw and d is not None:
            try:                               # kratosyan (EXPERIMENTS 232): weak stratum -> new tier candidates as a block from rank 2, leader kept
                M = vt_core.merge(L, d, WEAK_RULE)
                assert 1 <= len(M) <= 25 and M[0] == L[0] and all(isinstance(t, str) and t and ';' not in t for t in M), (mid, M[:3])
            except Exception as e:
                print('[vt-weak] merge failed', mid, repr(e), flush=True); M = L
            weak_n += 1; weak_changed += M != L
            new.append(';'.join(M)); continue
        if str(mid) in _al_sw or (strat is not None and str(mid) not in strat):      # outside the stratum: pipeline list (a probe scores only the stratum)
"""


def main():
    nb = json.loads(next(BASE.glob("*.ipynb")).read_text())
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    hit = 0
    for c in cells:
        s = "".join(c["source"])
        m = ENC.search(s)
        if not m:
            continue
        body = lzma.decompress(base64.b85decode(m.group(1)))
        assert hashlib.sha256(body).hexdigest() == m.group(2)
        t = body.decode()
        if "VT_RULE = {" not in t or OLD not in t:
            continue
        assert t.count(OLD) == 1
        t = t.replace(OLD, NEW)
        r = "VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}\n"
        assert t.count(r) == 1
        t = t.replace(r, r + "WEAK_RULE = {'mode': 'pos', 'positions': list(range(2, 10))}   # kratosyan (EXPERIMENTS 232); None = o524s\n")
        a = "    new, changed, firsts, bad = [], 0, [], 0\n"
        assert t.count(a) == 1
        t = t.replace(a, a + "    weak_n, weak_changed = 0, 0\n")
        p = "    print(f'VT OVERLAY {VT_RULE} molecules"
        assert t.count(p) == 1
        t = t.replace(p, "    print(f'[vt-weak] {WEAK_RULE}: weak molecules with a tier record {weak_n}, lists changed {weak_changed}', flush=True)\n" + p)
        compile(t, "vt", "exec")
        b = t.encode()
        src = s.replace(m.group(1), base64.b85encode(lzma.compress(b)).decode()).replace(m.group(2), hashlib.sha256(b).hexdigest())
        c["source"] = src
        hit += 1
    assert hit == 1, hit
    nb["cells"] = cells
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "casmi26-fork-o524w.ipynb"
    f.write_text(json.dumps(nb, ensure_ascii=False))
    assert f.stat().st_size < 1_048_576, f.stat().st_size
    meta.update(id="kratosyan/casmi26-fork-o524w", title="casmi26-fork-o524w", code_file=f.name, is_private=True)
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f, f.stat().st_size, len(cells))


if __name__ == "__main__":
    main()
