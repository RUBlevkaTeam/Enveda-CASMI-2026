"""Прогон o524s целиком на псевдотестах (идея 2 из §227: замена 1↔2 при согласии атласа, jnliang и ICE/GL; EXPERIMENTS §230).

  .venv/bin/python scripts/make_fork_pseudo_o524.py h      # kratosyan/casmi26-pseudo-o524s-h   (R1h, 333 молекулы)
  .venv/bin/python scripts/make_fork_pseudo_o524.py tln    # kratosyan/casmi26-pseudo-o524s-tln (R1t + R1l + R1n, 354)

Как make_fork_pseudo3.py (§204), но база — o524s, ячейки которой хранятся сжатыми (lzma + b85 + sha256): нужные распаковываются,
правятся и упаковываются заново (хэш пересчитывается). Правки: внешний COMP → наша папка псевдотеста; в замороженном конвейере
(FROZEN_B64) — те же две строки, что в make_fork_pseudo3. Последняя ячейка дополнительно сохраняет _C2_E160_STATE (баллы V10 / V9 /
CrossPhys / V11 / ICE / GL по кандидатам) в c2_state.json и всё в pseudo_lists.zip. Ответов в датасетах нет.
"""
import base64
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_fork_pseudo as MP  # noqa: E402
import make_fork_pseudo3 as P3  # noqa: E402

BASE = ROOT / "artifacts/kaggle/fork_o524s_kernel"
ENC = re.compile(r"_v66ag_lz\.decompress\(_v66ag_b64\.b85decode\('([^']+)'\)\)\nassert _v66ag_hash\.sha256\(_v66ag_body\)\.hexdigest\(\) == '([0-9a-f]{64})'")

STATE = '''# PSEUDO-O524 (kratosyan, EXPERIMENTS 230): keep the e160 member scores per candidate for the offline 1<->2 study
import json as _sj, math as _sm
def _sjf(v):
    try:
        v = float(v)
        return v if _sm.isfinite(v) else None
    except Exception:
        return None
_S = globals().get('_C2_E160_STATE')
if isinstance(_S, dict):
    _o = {}
    for _k, _v in _S.items():
        if _k == '_audit':
            _o[_k] = {a: (b if isinstance(b, (int, float, str, bool)) or b is None else str(b)) for a, b in (_v or {}).items()}
        elif isinstance(_v, dict):
            _o[_k] = {str(m): ({str(s): _sjf(x) for s, x in d.items()} if isinstance(d, dict) else
                              [str(s) for s in d] if isinstance(d, (list, tuple)) else None) for m, d in _v.items()}
    _sj.dump(_o, open('/kaggle/working/c2_state.json', 'w'))
    print('PSEUDO-O524 state', {k: len(v) for k, v in _o.items()}, flush=True)
else:
    print('PSEUDO-O524 state MISSING', type(_S), flush=True)
'''


def enc(body: bytes) -> tuple[str, str]:
    return base64.b85encode(lzma.compress(body)).decode(), hashlib.sha256(body).hexdigest()


def main(which):
    nb = json.loads(next(BASE.glob("*.ipynb")).read_text())
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    done = dict(comp=0, frozen=0)
    for i, s in enumerate(src):
        m = ENC.search(s)
        if not m:
            continue
        body = lzma.decompress(base64.b85decode(m.group(1)))
        assert hashlib.sha256(body).hexdigest() == m.group(2)
        t = body.decode()
        t0 = t
        if "COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26" in t:
            mm = re.search(r"COMP = next\(\(p for p in \(.*?\), None\)\n", t, re.S)
            t = t.replace(mm.group(0), "COMP = Path(os.environ['CASMI_COMP_DIR'])   # PSEUDO-O524: our pseudotest folder\n")
            done["comp"] += 1
        if "FROZEN_B64 = '" in t:
            b64 = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", t).group(1)
            old = re.search(r"FROZEN_SHA256 = '([0-9a-f]{64})'", t).group(1)
            raw = base64.b64decode(b64)
            assert hashlib.sha256(raw).hexdigest() == old
            fz = json.loads(raw)
            guard = "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}"
            comp = "COMP = os.path.dirname(find('test.parquet'))"
            g = n = 0
            for c in fz["cells"]:
                x = "".join(c["source"])
                if guard in x:
                    x = x.replace(guard, "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}', os.path.realpath(os.environ.get('CASMI_COMP_DIR', '/nonexistent'))}")
                    g += 1
                if comp in x:
                    x = x.replace(comp, "COMP = os.environ.get('CASMI_COMP_DIR') or os.path.dirname(find('test.parquet'))")
                    n += 1
                c["source"] = x.splitlines(keepends=True)
            assert g == 1 and n == 1, (g, n)
            nr = json.dumps(fz, ensure_ascii=False).encode()
            assert t.count(b64) == 1 and t.count(old) == 1
            t = t.replace(b64, base64.b64encode(nr).decode()).replace(old, hashlib.sha256(nr).hexdigest())
            done["frozen"] += 1
        if t != t0:
            b85, sha = enc(t.encode())
            src[i] = s.replace(m.group(1), b85).replace(m.group(2), sha)
            assert lzma.decompress(base64.b85decode(ENC.search(src[i]).group(1))).decode() == t
    # plain (not encoded) cells must not carry the competition COMP either
    for s in src:
        assert "COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26" not in s
    assert done == dict(comp=1, frozen=1), done
    last = P3.LAST.replace("_keep = [f for f in sorted(", "_keep = [f for f in sorted(set(").replace(
        "+ _p3_glob(_w + '/vt_lists.json'))", "+ _p3_glob(_w + '/vt_lists.json') + _p3_glob(_w + '/c2*.json') + _p3_glob(_w + '/c2*.csv') + _p3_glob(_w + '/analog_cands.json')))")
    out_src = [P3.GUARD, MP.FIRST + P3.PATCH, *src, STATE, last]
    assert "c2*.json" in out_src[-1]
    for s in out_src:
        compile(s, "cell", "exec")
    nb["cells"] = [dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=s) for s in out_src]
    slug = f"casmi26-pseudo-o524s-{which}"
    d = ROOT / f"artifacts/kaggle/pseudo_o524s_{which}_kernel"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{slug}.ipynb"
    f.write_text(json.dumps(nb, ensure_ascii=False))
    assert f.stat().st_size < 1_048_576, f.stat().st_size
    meta.update(id=f"kratosyan/{slug}", title=slug, code_file=f.name, is_private=True, enable_internet=False, enable_gpu=True,
                dataset_sources=[x for x in meta["dataset_sources"] if x != P3.SETS[which]] + [P3.SETS[which]])
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f, f.stat().st_size, "cells", len(out_src), done)


if __name__ == "__main__":
    main(sys.argv[1])
