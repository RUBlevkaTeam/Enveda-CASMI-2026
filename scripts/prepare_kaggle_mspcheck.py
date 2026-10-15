"""WP2 (docs/compliance-2026-10-15.md): сверка весов ICEBERG/GLACIER из датасетов ahmedberatozer с официальными
чекпойнтами ms-pred, обученными на MassSpecGym (ссылки Dropbox из README github.com/coleygroup/ms-pred, MIT).

  artifacts/kaggle/mspcheck_kernel/ — script-кернел <user>/casmi-mspcheck: CPU, интернет включён, без данных
                                      соревнования; датасеты — только ahmedberatozer/casmi26-iceberg и casmi26-glacier.
  Кернел скачивает официальные архивы (папки Dropbox, ?dl=1 → zip, вложенные *.zip распаковываются), грузит обе
  стороны torch.load(weights_only=False, map_location='cpu'), сравнивает каждый тензор state_dict (torch.equal)
  и hyper_parameters, проверяет, что набор — MSG, а не NIST, и sha256 исходного GLACIER best.ckpt; печатает sha256
  официальных файлов, таблицу PASS/FAIL и пишет /kaggle/working/result.json (итог — строка MSPCHECK VERDICT ...).
  Ожидаемое соответствие: gen.pt ↔ msg_all/gen/best.ckpt, inten.pt ↔ msg_all/inten_contr/best.ckpt,
  glacier.pt ↔ GLACIER_checkpoint/best.ckpt (sha256 5a47cecc…db11); матрица в логе сверяет каждый файл со всеми.

  python scripts/prepare_kaggle_mspcheck.py --selftest                 # проверка сравнения на крошечных state_dict
  python scripts/prepare_kaggle_mspcheck.py --user kratosyan           # → artifacts/kaggle/mspcheck_kernel
  kaggle kernels push -p artifacts/kaggle/mspcheck_kernel              # ~5 мин на CPU (скачивание ~265 МБ)
  kaggle kernels output kratosyan/casmi-mspcheck -p <папка>            # result.json + лог
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from casmi import config

# CPU-образ Kaggle на Python 3.12 (тот же, что у этапов prepare_kaggle_train.py); '' — образ по умолчанию
IMAGE = "gcr.io/kaggle-images/python@sha256:dafd4ce5668bbf1ad422e4c109e0f18c9623c3a7c7f48b0235f13142755c40b9"
DATASETS = ["ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-glacier"]

# Код кернела (без .format: фигурные скобки как есть). Ничего из скачанного не исполняется, кроме распаковки pickle
# чекпойнтов: weights_only=False нужен, в чекпойнтах Lightning лежат не-тензорные объекты (AttributeDict и т.п.).
RUN = r'''"""WP2: веса ICEBERG/GLACIER в датасетах ahmedberatozer против официальных чекпойнтов ms-pred (MassSpecGym).

Источник ссылок — README ms-pred (github.com/coleygroup/ms-pred, MIT): «open-source MassSpecGym-trained weights for
ICEBERG or GLACIER». Датасеты пересохранены как {hyper_parameters, state_dict}; официальные файлы — чекпойнты Lightning.
"""
import glob, hashlib, json, os, pickle, re, shutil, sys, time, types, urllib.parse, urllib.request, zipfile

import torch

SOURCES = {
    # ICEBERG 2.1 msg_all: папка msg_all → gen/best.ckpt, inten_contr/best.ckpt (+ hparams.yaml)
    "iceberg": "https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ"
               "?rlkey=f1n6pbzx94g1k2el2wcbmee61&st=dcl9pbyp&dl=0",
    # GLACIER (MassSpecGym): папка GLACIER_checkpoint → best.ckpt
    "glacier": "https://www.dropbox.com/scl/fo/ta99j0mp1w7qzek5zvy3w/AFCLQNO8W2EP7ZDMOj9nxWI"
               "?rlkey=563zxtyvvhwfu1uyz6n10n2ui&st=k8km33p3&dl=0",
}
# (датасет, путь файла внутри датасета, ожидаемый источник)
TARGETS = [("casmi26-iceberg", "ckpt/gen.pt", "iceberg"),
           ("casmi26-iceberg", "ckpt/inten.pt", "iceberg"),
           ("casmi26-glacier", "ckpt/glacier.pt", "glacier")]
# sha256 исходного best.ckpt, заявленный в MANIFEST casmi26-glacier (ckpt_source_sha256): входит в вердикт
EXPECTED_SHA = {"glacier": "5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11"}
# замер 2026-10-15 (msg_all.zip из Dropbox, 82 168 276 байт): справочно, на вердикт не влияет
KNOWN_SHA = {"gen/best.ckpt": "77d78adf7b60e2fdf68b45db39346c7bde2a1a2dbf57c5e7fc2b05223d43f16a",
             "inten_contr/best.ckpt": "d2785ff38beb52a1a22200832ed07b9817709470aa03d45bf6af75905bdaa7fa"}
CKPT_EXT = (".ckpt", ".pt", ".pth")
TRIES = 3
SIDE_EXT = (".yaml", ".yml", ".json", ".txt")
INPUT = os.environ.get("MSPCHECK_INPUT", "/kaggle/input")
WORK = os.environ.get("MSPCHECK_WORK", "/tmp/mspcheck")
OUT = os.environ.get("MSPCHECK_OUT", "/kaggle/working")


def log(*a):
    print(*a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------- скачивание и распаковка ----------

def url_variants(url):
    """Прямые ссылки: у Dropbox dl=1 (папка отдаётся zip-архивом); запасной вариант — без трекинговых st и e."""
    p = urllib.parse.urlsplit(url)
    if not p.netloc.lower().endswith("dropbox.com"):
        return [url]
    q = [(k, v) for k, v in urllib.parse.parse_qsl(p.query, keep_blank_values=True) if k != "dl"] + [("dl", "1")]
    bare = [(k, v) for k, v in q if k not in ("st", "e")]
    return list(dict.fromkeys(urllib.parse.urlunsplit(p._replace(query=urllib.parse.urlencode(x))) for x in (q, bare)))


def _safe_name(name):
    """Относительный путь члена архива без '..' и ведущего '/' (None — пропустить)."""
    parts = [x for x in name.replace("\\", "/").split("/") if x not in ("", ".")]
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def download(url, dest_dir, tries=None, timeout=120):
    """Качает url (варианты url_variants) в dest_dir → (путь, использованный url). HTML вместо файла — ошибка."""
    tries = tries or TRIES
    os.makedirs(dest_dir, exist_ok=True)
    errors = []
    for u in url_variants(url):
        for attempt in range(tries):
            part = os.path.join(dest_dir, "download.part")
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (casmi mspcheck)"})
                with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
                    name = r.headers.get_filename() if hasattr(r.headers, "get_filename") else None
                    name = os.path.basename(name or urllib.parse.urlsplit(u).path) or "download.bin"
                    total, n, mark = r.headers.get("Content-Length"), 0, 0
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        n += len(b)
                        if n - mark >= 50 << 20:
                            mark = n
                            log(f"  {n / 1e6:.0f} / {int(total) / 1e6 if total else float('nan'):.0f} МБ")
                with open(part, "rb") as f:
                    head = f.read(256).lstrip().lower()
                if head.startswith(b"<"):
                    raise ValueError(f"вместо файла пришла HTML-страница ({n} байт)")
                if total and n != int(total):
                    raise ValueError(f"скачано {n} байт из {total}")
                path = os.path.join(dest_dir, _safe_name(name) or "download.bin")
                os.replace(part, path)
                return path, u
            except Exception as e:
                errors.append(f"{u} [{attempt + 1}]: {e!r}")
                log("  ошибка:", errors[-1])
                if attempt + 1 < tries:
                    time.sleep(3 * (attempt + 1))
    raise RuntimeError("не скачалось: " + " | ".join(errors))


def is_torch_zip(path):
    """Чекпойнт torch нового формата — тоже zip (с data.pkl): такие файлы не распаковываем."""
    try:
        with zipfile.ZipFile(path) as z:
            return any(n == "data.pkl" or n.endswith("/data.pkl") for n in z.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def unpack(path, dest, depth=0):
    """Распаковывает zip (и вложенные *.zip) в dest → список файлов; не-архив и чекпойнт torch — как есть."""
    if depth > 4 or not zipfile.is_zipfile(path) or is_torch_zip(path):
        return [path]
    files = []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            name = _safe_name(info.filename)
            if info.is_dir() or name is None:
                continue
            out = os.path.join(dest, name)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            if name.lower().endswith(".zip") and zipfile.is_zipfile(out) and not is_torch_zip(out):
                files += unpack(out, out[:-4], depth + 1)
            else:
                files.append(out)
    return files


# ---------- загрузка чекпойнтов ----------

class _Stub(dict):
    """Заглушка класса, которого нет в окружении (AttributeDict из pytorch_lightning и т.п.): словарь + состояние."""
    _orig = "?"

    def __init__(self, *args, **kwargs):
        dict.__init__(self)
        if args or kwargs:
            self.__dict__["_args"] = list(args) + ([kwargs] if kwargs else [])

    def __setstate__(self, state):
        self.__dict__["_state"] = state


STUBBED = set()
_STUB_TYPES = {}


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            key = f"{module}.{name}"
            STUBBED.add(key)
            if key not in _STUB_TYPES:
                _STUB_TYPES[key] = type(name, (_Stub,), {"_orig": key, "__module__": "mspcheck_stub"})
            return _STUB_TYPES[key]


PICKLE = types.ModuleType("mspcheck_pickle")
PICKLE.Unpickler = _StubUnpickler
PICKLE.Pickler = pickle.Pickler
PICKLE.load = lambda f, **kw: _StubUnpickler(f, **kw).load()
PICKLE.loads = pickle.loads
PICKLE.dump, PICKLE.dumps = pickle.dump, pickle.dumps


def load_ckpt(path):
    """→ (state_dict, hyper_parameters | None, мета): чекпойнт Lightning, {hyper_parameters, state_dict} или state_dict."""
    obj = torch.load(path, map_location="cpu", weights_only=False, pickle_module=PICKLE)
    if isinstance(obj, dict) and "state_dict" in obj:
        sd, hp = obj["state_dict"], obj.get("hyper_parameters")
    elif isinstance(obj, dict) and obj and all(torch.is_tensor(v) for v in obj.values()):
        sd, hp = obj, None
    else:
        raise ValueError(f"неизвестный формат чекпойнта: {type(obj).__name__}")
    meta = {"top_keys": sorted(str(k) for k in obj)[:40]} if isinstance(obj, dict) else {}
    for k in ("epoch", "global_step", "pytorch-lightning_version", "hparams_name", "callbacks"):
        if isinstance(obj, dict) and k in obj:
            meta[k] = _plain(obj[k])
    return dict(sd), hp, meta


# ---------- сравнение ----------

def _tensor_sig(t):
    t = t.detach().cpu().contiguous().reshape(-1)
    try:
        raw = t.view(torch.uint8).numpy().tobytes()
    except (RuntimeError, TypeError):
        raw = repr(t.tolist()).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _bits_equal(a, b):
    """Побитовое равенство (NaN на тех же местах — равны; -0.0 и 0.0 — нет)."""
    try:
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
            a.detach().contiguous().reshape(-1).view(torch.uint8), b.detach().contiguous().reshape(-1).view(torch.uint8))
    except (RuntimeError, TypeError):
        return False


def _plain(x, depth=0):
    """Объект → JSON-подобная структура для сравнения hyper_parameters (AttributeDict ≡ dict, тензор → форма+хэш)."""
    if depth > 30:
        return repr(x)
    if isinstance(x, _Stub):
        items = {str(k): _plain(v, depth + 1) for k, v in x.items()}
        extra = dict(x.__dict__)
        if not extra:
            return items
        return {"__stub__": x._orig, "items": items, "extra": _plain(extra, depth + 1)}
    if isinstance(x, dict):
        return {str(k): _plain(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v, depth + 1) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((_plain(v, depth + 1) for v in x), key=repr)
    if torch.is_tensor(x):
        return {"__tensor__": list(x.shape), "dtype": str(x.dtype), "sig": _tensor_sig(x)}
    if type(x).__module__ == "numpy":
        if hasattr(x, "shape") and x.shape != ():
            return {"__ndarray__": list(x.shape), "dtype": str(x.dtype), "sig": _tensor_sig(torch.as_tensor(x))}
        return _plain(x.item(), depth + 1)
    if isinstance(x, float) and x != x:
        return "nan"
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if hasattr(x, "__dict__") and not isinstance(x, type):
        return {"__obj__": f"{type(x).__module__}.{type(x).__name__}", "attrs": _plain(vars(x), depth + 1)}
    return re.sub(r" at 0x[0-9a-fA-F]+", "", repr(x))


PREFIXES = ("", "model.", "module.", "_orig_mod.", "net.")


def _strip(sd, p):
    return {(k[len(p):] if p and k.startswith(p) else k): v for k, v in sd.items()}


def compare_state_dicts(ds, off, limit=20):
    """Сравнение state_dict датасета (ds) с официальным (off): каждый тензор — torch.equal.

    Ключи сверяются как есть; если множества не совпали — пробуются снятые префиксы (model., module., ...).
    all_equal: одинаковые множества ключей, все значения равны, state_dict не пуст.
    """
    pa, pb = "", ""
    if set(ds) != set(off):
        for x in PREFIXES:
            for y in PREFIXES:
                if (x or y) and set(_strip(ds, x)) == set(_strip(off, y)):
                    pa, pb = x, y
                    break
            if pa or pb:
                break
    a, b = _strip(ds, pa), _strip(off, pb)
    common = [k for k in a if k in b]
    missing = sorted(k for k in b if k not in a)
    extra = sorted(k for k in a if k not in b)
    mism, n_equal, n_bits, numel = [], 0, 0, 0
    for k in common:
        va, vb = a[k], b[k]
        if torch.is_tensor(va) and torch.is_tensor(vb):
            numel += vb.numel()
            if tuple(va.shape) != tuple(vb.shape):
                mism.append({"key": k, "reason": "shape", "dataset": list(va.shape), "official": list(vb.shape)})
            elif va.dtype != vb.dtype:
                try:
                    cast = torch.equal(va.to(vb.dtype), vb)
                except (RuntimeError, TypeError):
                    cast = False
                mism.append({"key": k, "reason": "dtype", "dataset": str(va.dtype), "official": str(vb.dtype),
                             "equal_after_cast": bool(cast)})
            elif torch.equal(va, vb) or _bits_equal(va, vb):
                n_equal += 1
                n_bits += int(_bits_equal(va, vb))
            else:
                d = {"key": k, "reason": "values", "n_diff": int((va != vb).sum())}
                if va.is_floating_point():
                    d["max_abs_diff"] = float((va.double() - vb.double()).abs().nan_to_num(0.0).max())
                mism.append(d)
        elif _plain(va) == _plain(vb):
            n_equal += 1
            n_bits += 1
        else:
            mism.append({"key": k, "reason": "non-tensor", "dataset": repr(va)[:200], "official": repr(vb)[:200]})
    return {"n_dataset": len(a), "n_official": len(b), "n_common": len(common), "n_equal": n_equal,
            "n_bitwise": n_bits, "numel": numel, "n_missing": len(missing), "missing_in_dataset": missing[:limit],
            "n_extra": len(extra), "extra_in_dataset": extra[:limit], "n_mismatched": len(mism),
            "mismatched": mism[:limit], "prefix": [pa, pb],
            "all_equal": bool(common) and not missing and not extra and not mism and n_equal == len(common)}


def _short(v, n=160):
    s = json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + "…"


def deep_diff(a, b, path=""):
    """Различия двух JSON-подобных структур → список строк."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            p = f"{path}/{k}"
            if k not in b:
                out.append(f"{p}: только в датасете = {_short(a[k])}")
            elif k not in a:
                out.append(f"{p}: только в официальном = {_short(b[k])}")
            else:
                out += deep_diff(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in deep_diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path or '/'}: датасет = {_short(a)}, официальный = {_short(b)}"]


def compare_hparams(hp_ds, hp_off):
    a, b = _plain(hp_ds), _plain(hp_off)
    diffs = deep_diff(a, b)
    return {"equal": not diffs, "n_diff": len(diffs), "diffs": diffs[:30], "dataset": a, "official": b}


_MSG_RE = re.compile(r"(?<![a-z])msg(?![a-z])|massspecgym")
_DS_KEY_RE = re.compile(r"dataset|data_name|data_dir|labels|split", re.I)


def dataset_evidence(plain, texts=()):
    """Упоминания набора данных: поля *dataset*/*split*/*labels*, строки с nist / msg / massspecgym."""
    ev = {"fields": [], "nist": [], "msg": []}

    def hit(where, s):
        s_l = s.lower()
        if "nist" in s_l:
            ev["nist"].append(f"{where}: {s[:120]}")
        if _MSG_RE.search(s_l):
            ev["msg"].append(f"{where}: {s[:120]}")

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                p = f"{path}/{k}"
                hit(p + " (ключ)", str(k))
                if _DS_KEY_RE.search(str(k)) and not isinstance(v, (dict, list)):
                    ev["fields"].append(f"{p} = {v!r}"[:200])
                walk(v, p)
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")
        elif isinstance(x, str):
            hit(path, x)

    walk(plain, "hp")
    for name, text in texts:
        for i, line in enumerate(text.splitlines()):
            if _DS_KEY_RE.search(line):
                ev["fields"].append(f"{name}:{i + 1}: {line.strip()}"[:200])
            hit(f"{name}:{i + 1}", line.strip())
    return ev


def dataset_verdict(ev_ds, ev_off, source_is_msg=True):
    """MSG, а не NIST: любое упоминание NIST — FAIL; явное MSG — PASS; без упоминаний — по источнику (ссылка MSG)."""
    nist = ev_ds["nist"] + ev_off["nist"]
    if nist:
        return "FAIL", "NIST", "найдено NIST: " + "; ".join(nist[:3])
    msg = ev_ds["msg"] + ev_off["msg"]
    if msg:
        return "PASS", "MSG", "MSG: " + "; ".join(msg[:3])
    if source_is_msg:
        return "PASS", "MSG(src)", "имени набора в hyper_parameters нет; MSG по источнику (ссылка MassSpecGym из README)"
    return "FAIL", "?", "набор не определён"


# ---------- кернел ----------

def find_target(input_root, ds, rel):
    """Файл датасета под /kaggle/input: путь …/<rel>, предпочтительно с именем датасета в пути."""
    cands = sorted(glob.glob(os.path.join(input_root, "**", rel), recursive=True), key=len)
    own = [c for c in cands if ds in c]
    return (own or cands or [None])[0]


def _sidecars(path):
    out = []
    d = os.path.dirname(path)
    for fn in sorted(os.listdir(d)):
        p = os.path.join(d, fn)
        if fn.lower().endswith(SIDE_EXT) and os.path.isfile(p) and os.path.getsize(p) < 65536:
            with open(p, encoding="utf-8", errors="replace") as f:
                out.append((fn, f.read()))
    return out


def fetch_official(sources, work):
    """Скачивает и распаковывает источники → (описание источников, {(источник, отн. путь): чекпойнт})."""
    info, cands = {}, {}
    for src, url in sources.items():
        rec = {"url": url, "files": []}
        info[src] = rec
        try:
            log(f"== {src}: скачиваю {url}")
            d = os.path.join(work, src)
            shutil.rmtree(d, ignore_errors=True)
            arc, used = download(url, d)
            rec.update(used_url=used, archive=os.path.basename(arc), archive_bytes=os.path.getsize(arc),
                       archive_sha256=sha256(arc))
            log(f"   {rec['archive']}: {rec['archive_bytes']} байт, sha256 {rec['archive_sha256']}")
            files = unpack(arc, os.path.join(d, "x"))
            if files != [arc]:
                os.remove(arc)
            for p in sorted(files):
                rel = os.path.relpath(p, os.path.join(d, "x")) if p != arc else os.path.basename(p)
                fr = {"path": rel, "bytes": os.path.getsize(p), "sha256": sha256(p)}
                rec["files"].append(fr)
                log(f"   {fr['sha256']}  {fr['bytes']:>11}  {rel}")
                if rel.lower().endswith(CKPT_EXT) or is_torch_zip(p):
                    try:
                        sd, hp, meta = load_ckpt(p)
                        side = _sidecars(p)
                        cands[(src, rel)] = {"sd": sd, "hp": hp, "meta": meta, "sha256": fr["sha256"], "side": side}
                        fr["meta"] = meta
                        fr["n_tensors"] = len(sd)
                        fr["n_params"] = int(sum(v.numel() for v in sd.values() if torch.is_tensor(v)))
                        log(f"     чекпойнт: {len(sd)} тензоров, {fr['n_params']} параметров, "
                            + _short({k: v for k, v in meta.items() if k != "callbacks"}, 600))
                        if "callbacks" in meta:
                            log("     callbacks:", _short(meta["callbacks"], 800))
                        for fn, text in side:
                            log(f"     --- {fn}:\n" + "\n".join("       " + s for s in text.splitlines()[:60]))
                    except Exception as e:
                        fr["load_error"] = repr(e)
                        log(f"     не загрузился: {e!r}")
        except Exception as e:
            rec["error"] = repr(e)
            log(f"   ОШИБКА {src}: {e!r}")
    return info, cands


def check_target(ds, rel, src, path, cands):
    """Сверка одного файла датасета со всеми официальными чекпойнтами → запись result.json."""
    rec = {"dataset": ds, "file": rel, "expected_source": src, "path": path, "verdict": "FAIL", "notes": []}
    if not path:
        rec["notes"].append("файл датасета не найден под /kaggle/input")
        return rec
    rec["sha256"] = sha256(path)
    root = path[: -len(rel)] if path.endswith(rel) else os.path.dirname(path)
    man = os.path.join(root, "MANIFEST.json")
    if os.path.exists(man):
        try:
            with open(man) as f:
                entry = json.load(f).get("files", {}).get(rel, {})
            rec["manifest_sha256"] = entry.get("sha256")
            rec["manifest_ok"] = entry.get("sha256") == rec["sha256"] if entry else None
        except Exception as e:
            rec["notes"].append(f"MANIFEST.json не читается: {e!r}")
    try:
        sd, hp, meta = load_ckpt(path)
    except Exception as e:
        rec["notes"].append(f"не загрузился: {e!r}")
        return rec
    rec.update(n_tensors=len(sd), n_params=int(sum(v.numel() for v in sd.values() if torch.is_tensor(v))), meta=meta)
    # матрица — со всеми официальными чекпойнтами; пара для вердикта — лучшая из ожидаемого источника
    rec["matrix"] = {}
    best, best_key = None, None
    for key, c in cands.items():
        cmp = compare_state_dicts(sd, c["sd"])
        rec["matrix"][f"{key[0]}:{key[1]}"] = f"{cmp['n_equal']}/{max(cmp['n_dataset'], cmp['n_official'])}"
        if cmp["all_equal"] and key[0] != src:
            rec["notes"].append(f"тензоры совпали с чекпойнтом чужого источника {key[0]}:{key[1]}")
        if key[0] == src and (best is None or (cmp["all_equal"], cmp["n_equal"]) > (best["all_equal"], best["n_equal"])):
            best, best_key = cmp, key
    if best is None:
        rec["notes"].append(f"нет официальных чекпойнтов источника {src} (не скачался или не загрузился)")
        return rec
    c = cands[best_key]
    rec["official"] = {"source": best_key[0], "path": best_key[1], "sha256": c["sha256"], "meta": c["meta"]}
    rec["tensors"] = best
    rec["hparams"] = compare_hparams(hp, c["hp"])
    ev_ds = dataset_evidence(rec["hparams"]["dataset"])
    # путь best_model_path в callbacks Lightning обычно содержит имя набора (results/iceberg_msg_all_…, …_nist20/…)
    ev_off = dataset_evidence({"hp": rec["hparams"]["official"], "callbacks": c["meta"].get("callbacks")}, c["side"])
    st, label, why = dataset_verdict(ev_ds, ev_off, source_is_msg=True)
    rec["dataset_name"] = {"status": st, "label": label, "why": why, "evidence_dataset": ev_ds,
                           "evidence_official": ev_off}
    exp = EXPECTED_SHA.get(src)
    rec["expected_sha"] = None if exp is None else {"expected": exp, "ok": c["sha256"] == exp}
    known = next((v for k, v in KNOWN_SHA.items() if best_key[1] == k or best_key[1].endswith("/" + k)), None)
    rec["known_sha_2026_10_15"] = None if known is None else {"expected": known, "ok": c["sha256"] == known}
    ok = (best["all_equal"] and rec["hparams"]["equal"] and st == "PASS"
          and (exp is None or rec["expected_sha"]["ok"]))
    rec["verdict"] = "PASS" if ok else "FAIL"
    return rec


def _cell(ok, text):
    return f"{'PASS' if ok else 'FAIL'} {text}".strip()


def print_table(checks):
    rows = [("файл датасета", "официальный файл", "тензоры", "hparams", "набор", "sha256 офиц.", "итог")]
    for r in checks:
        t, h, d = r.get("tensors"), r.get("hparams"), r.get("dataset_name")
        off = r.get("official") or {}
        sha = off.get("sha256", "")[:16]
        if r.get("expected_sha"):
            sha += " ok" if r["expected_sha"]["ok"] else " ≠ожид."
        rows.append((f"{r['dataset']}/{r['file']}", f"{off.get('source', '-')}:{off.get('path', '-')}",
                     _cell(t and t["all_equal"], f"{t['n_equal']}/{t['n_official']}") if t else "FAIL нет",
                     _cell(h and h["equal"], "" if not h or h["equal"] else f"{h['n_diff']} разл.") if h else "FAIL нет",
                     f"{d['status']} {d['label']}" if d else "FAIL нет", sha or "-", r["verdict"]))
    w = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for i, r in enumerate(rows):
        log("  ".join(str(x).ljust(w[j]) for j, x in enumerate(r)))
        if i == 0:
            log("  ".join("-" * x for x in w))


def main(input_root=INPUT, work=WORK, out=OUT, sources=None):
    sources = SOURCES if sources is None else sources
    t0 = time.time()
    res = {"verdict": "ERROR", "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
           "torch": torch.__version__, "python": sys.version.split()[0], "sources": {}, "checks": []}
    os.makedirs(out, exist_ok=True)
    try:
        log("torch", torch.__version__, "| input:", input_root)
        targets = [(ds, rel, src, find_target(input_root, ds, rel)) for ds, rel, src in TARGETS]
        for ds, rel, src, p in targets:
            log(f"датасет {ds}/{rel}: {p}")
        res["sources"], cands = fetch_official(sources, work)
        for ds, rel, src, p in targets:
            log(f"== сверка {ds}/{rel}")
            r = check_target(ds, rel, src, p, cands)
            res["checks"].append(r)
            for k, v in (r.get("matrix") or {}).items():
                log(f"   {k}: равных тензоров {v}")
            t = r.get("tensors")
            if t and not t["all_equal"]:
                log("   расхождения тензоров:", json.dumps({k: t[k] for k in ("n_missing", "missing_in_dataset",
                    "n_extra", "extra_in_dataset", "n_mismatched", "mismatched", "prefix")}, ensure_ascii=False))
            for d in (r.get("hparams") or {}).get("diffs", []):
                log("   hparams:", d)
            if r.get("dataset_name"):
                log("   набор:", r["dataset_name"]["why"])
                for f in r["dataset_name"]["evidence_official"]["fields"][:10]:
                    log("     ", f)
            for n in r["notes"]:
                log("   !", n)
            log(f"   sha256 файла датасета {r.get('sha256')}"
                + (f" (MANIFEST {'совпал' if r.get('manifest_ok') else 'НЕ совпал'})" if "manifest_ok" in r else ""))
        res["stubbed_classes"] = sorted(STUBBED)
        ok = len(res["checks"]) == len(TARGETS) and all(r["verdict"] == "PASS" for r in res["checks"])
        res["verdict"] = "PASS" if ok else "FAIL"
        log("\n" + "=" * 40 + " ИТОГ " + "=" * 40)
        print_table(res["checks"])
    except Exception as e:
        res["error"] = repr(e)
        log("ОШИБКА:", repr(e))
    finally:
        res["seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(out, "result.json"), "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    log(f"\nMSPCHECK VERDICT: {res['verdict']} ({res['seconds']} с) → {os.path.join(out, 'result.json')}")
    return res


if __name__ == "__main__":
    main()
'''


def _ns() -> dict:
    """Код кернела как модуль (без запуска main) — для самопроверки."""
    ns = {"__name__": "mspcheck_run"}
    exec(compile(RUN, "mspcheck_run.py", "exec"), ns)
    return ns


def selftest() -> None:
    """Самопроверка сравнения на крошечных state_dict и сквозной прогон main() на фальшивых архивах (file://)."""
    import os
    import sys as _sys
    import tempfile
    import types
    import zipfile

    import torch

    ns = _ns()
    cmp, hpc = ns["compare_state_dicts"], ns["compare_hparams"]
    torch.manual_seed(0)
    sd = {"enc.weight": torch.randn(3, 4), "enc.bias": torch.randn(3), "head.weight": torch.randn(2, 3),
          "steps": torch.tensor(7)}
    clone = {k: v.clone() for k, v in sd.items()}

    r = cmp(clone, sd)
    assert r["all_equal"] and r["n_equal"] == 4 and r["n_bitwise"] == 4 and r["numel"] == 12 + 3 + 6 + 1, r
    one = {k: v.clone() for k, v in sd.items()}
    one["enc.bias"][1] = torch.nextafter(one["enc.bias"][1], torch.tensor(1e9))   # сдвиг на 1 ulp
    r = cmp(one, sd)
    assert not r["all_equal"] and r["n_mismatched"] == 1 and r["mismatched"][0]["reason"] == "values", r
    assert r["mismatched"][0]["n_diff"] == 1 and 0 < r["mismatched"][0]["max_abs_diff"] < 1e-5, r
    r = cmp({**clone, "enc.weight": sd["enc.weight"].half()}, sd)
    assert not r["all_equal"] and r["mismatched"][0]["reason"] == "dtype", r
    r = cmp({**clone, "enc.weight": sd["enc.weight"][:2]}, sd)
    assert not r["all_equal"] and r["mismatched"][0]["reason"] == "shape", r
    r = cmp({k: v for k, v in clone.items() if k != "steps"}, sd)
    assert not r["all_equal"] and r["n_missing"] == 1 and r["missing_in_dataset"] == ["steps"], r
    r = cmp({**clone, "extra": torch.zeros(1)}, sd)
    assert not r["all_equal"] and r["extra_in_dataset"] == ["extra"], r
    r = cmp({"model." + k: v for k, v in clone.items()}, sd)
    assert r["all_equal"] and r["prefix"] == ["model.", ""], r
    nan = {"w": torch.tensor([1.0, float("nan")])}
    assert cmp({"w": nan["w"].clone()}, nan)["all_equal"]
    assert not cmp({}, {})["all_equal"]
    print("сравнение state_dict: ok")

    # hyper_parameters и набор данных
    h = hpc({"hidden_size": 512, "layers": 6, "node_feats": 98}, {"hidden_size": 512, "layers": 6, "node_feats": 98})
    assert h["equal"], h
    h = hpc({"hidden_size": 256, "layers": 6}, {"hidden_size": 512, "layers": 6, "dropout": 0.2})
    assert not h["equal"] and h["n_diff"] == 2, h
    ev, verdict = ns["dataset_evidence"], ns["dataset_verdict"]
    assert verdict(ev({"dataset_name": "nist20"}), ev({}))[0] == "FAIL"
    assert verdict(ev({}), ev({}, [("hparams.yaml", "dataset_name: msg_all_iceberg\n")]))[1] == "MSG"
    assert verdict(ev({"hidden_size": 512}), ev({"x": "message"}))[1] == "MSG(src)"
    assert ev({"data": "data/spec_datasets/nist20/labels.tsv"})["nist"]
    print("hyper_parameters и набор: ok")

    # ссылки Dropbox
    v = ns["url_variants"]("https://www.dropbox.com/scl/fo/abc/XYZ?rlkey=k1&st=s1&e=1&dl=0")
    assert v == ["https://www.dropbox.com/scl/fo/abc/XYZ?rlkey=k1&st=s1&e=1&dl=1",
                 "https://www.dropbox.com/scl/fo/abc/XYZ?rlkey=k1&dl=1"], v
    assert ns["url_variants"]("https://example.org/a.zip") == ["https://example.org/a.zip"]
    assert ns["_safe_name"]("/") is None and ns["_safe_name"]("../x") is None and ns["_safe_name"]("/a/./b") == "a/b"

    # чекпойнт Lightning с классом, которого нет в окружении (как AttributeDict без pytorch_lightning)
    mod = types.ModuleType("fake_lightning_parsing")

    class AttributeDict(dict):
        pass

    AttributeDict.__module__ = mod.__name__
    AttributeDict.__qualname__ = "AttributeDict"
    mod.AttributeDict = AttributeDict
    hp_off = {"hidden_size": 512, "layers": 6, "dropout": 0.2, "embed_adduct": True}

    with tempfile.TemporaryDirectory() as tmp:
        _sys.modules[mod.__name__] = mod
        try:
            ckpt = os.path.join(tmp, "best.ckpt")
            torch.save({"epoch": 41, "global_step": 1234, "pytorch-lightning_version": "2.1.0", "state_dict": sd,
                        "hyper_parameters": AttributeDict(hp_off),
                        "optimizer_states": [{"state": {0: {"exp_avg": torch.ones(3)}}}]}, ckpt)
        finally:
            del _sys.modules[mod.__name__]
        s2, h2, meta = ns["load_ckpt"](ckpt)
        assert cmp(s2, sd)["all_equal"] and meta["epoch"] == 41, meta
        assert type(h2).__name__ == "AttributeDict" and "fake_lightning_parsing.AttributeDict" in ns["STUBBED"]
        assert hpc(dict(hp_off), h2)["equal"]
        print("загрузка чекпойнта Lightning с заглушками: ok")

        # сквозной прогон: фальшивые /kaggle/input и архивы Dropbox (папка ICEBERG, вложенный zip GLACIER)
        def lightning(state, hp):
            return {"epoch": 3, "pytorch-lightning_version": "2.1.0", "state_dict": state, "hyper_parameters": hp,
                    "optimizer_states": [{}], "callbacks": {"ModelCheckpoint{'monitor': 'val_loss'}": {}}}

        sd_gen, sd_int, sd_gl = ({f"l{i}.w": torch.randn(4, 4), f"l{i}.b": torch.randn(4)} for i in range(3))
        hp_gen, hp_int, hp_gl = {"hidden_size": 512}, {"hidden_size": 256, "contr_weight": 1}, {"d": 64}
        offd = os.path.join(tmp, "off")
        os.makedirs(offd)
        for name, st, hp in (("gen", sd_gen, hp_gen), ("inten_contr", sd_int, hp_int), ("gl", sd_gl, hp_gl)):
            torch.save(lightning(st, hp), os.path.join(offd, f"{name}.ckpt"))
        ice_zip, gl_inner, gl_zip = (os.path.join(offd, n) for n in ("msg_all.zip", "GLACIER_checkpoint.zip", "gl.zip"))
        with zipfile.ZipFile(ice_zip, "w") as z:
            z.writestr("/", "")
            z.writestr("gen/", "")
            z.write(os.path.join(offd, "gen.ckpt"), "gen/best.ckpt")
            z.writestr("gen/hparams.yaml", "hidden_size: 512\n")
            z.write(os.path.join(offd, "inten_contr.ckpt"), "inten_contr/best.ckpt")
        with zipfile.ZipFile(gl_inner, "w") as z:
            z.write(os.path.join(offd, "gl.ckpt"), "best.ckpt")
        with zipfile.ZipFile(gl_zip, "w") as z:
            z.write(gl_inner, "GLACIER_checkpoint.zip")
        inp = os.path.join(tmp, "input")
        for ds, fn, st, hp in (("casmi26-iceberg", "gen.pt", sd_gen, hp_gen),
                               ("casmi26-iceberg", "inten.pt", sd_int, hp_int),
                               ("casmi26-glacier", "glacier.pt", sd_gl, hp_gl)):
            os.makedirs(os.path.join(inp, ds, "ckpt"), exist_ok=True)
            torch.save({"hyper_parameters": dict(hp), "state_dict": {k: v.clone() for k, v in st.items()}},
                       os.path.join(inp, ds, "ckpt", fn))
        gl_sha = ns["sha256"](os.path.join(offd, "gl.ckpt"))
        ns["EXPECTED_SHA"]["glacier"] = gl_sha
        srcs = {"iceberg": "file://" + ice_zip, "glacier": "file://" + gl_zip}
        res = ns["main"](inp, os.path.join(tmp, "work"), os.path.join(tmp, "out"), srcs)
        assert res["verdict"] == "PASS", json.dumps(res, default=str)[:3000]
        got = {(c["file"], c["official"]["path"]) for c in res["checks"]}
        assert got == {("ckpt/gen.pt", "gen/best.ckpt"), ("ckpt/inten.pt", "inten_contr/best.ckpt"),
                       ("ckpt/glacier.pt", "GLACIER_checkpoint/best.ckpt")}, got
        with open(os.path.join(tmp, "out", "result.json")) as f:
            assert json.load(f)["verdict"] == "PASS"

        # отрицательные случаи: изменённый тензор, NIST в hyper_parameters, чужой sha GLACIER
        bad = {k: v.clone() for k, v in sd_int.items()}
        bad["l1.w"][0, 0] += 1e-3
        torch.save({"hyper_parameters": dict(hp_int), "state_dict": bad},
                   os.path.join(inp, "casmi26-iceberg/ckpt/inten.pt"))
        torch.save({"hyper_parameters": {**hp_gen, "dataset_name": "nist20"}, "state_dict": sd_gen},
                   os.path.join(inp, "casmi26-iceberg/ckpt/gen.pt"))
        ns["EXPECTED_SHA"]["glacier"] = "0" * 64
        res = ns["main"](inp, os.path.join(tmp, "work"), os.path.join(tmp, "out"), srcs)
        by = {c["file"]: c for c in res["checks"]}
        assert res["verdict"] == "FAIL"
        assert by["ckpt/inten.pt"]["verdict"] == "FAIL" and by["ckpt/inten.pt"]["tensors"]["n_mismatched"] == 1
        assert by["ckpt/gen.pt"]["dataset_name"]["status"] == "FAIL" and not by["ckpt/gen.pt"]["hparams"]["equal"]
        assert by["ckpt/glacier.pt"]["tensors"]["all_equal"] and not by["ckpt/glacier.pt"]["expected_sha"]["ok"]
        ns["TRIES"] = 1
        res = ns["main"](inp, os.path.join(tmp, "work"), os.path.join(tmp, "out"),
                         {"iceberg": "file://" + os.path.join(tmp, "nope.zip"), "glacier": "file://" + gl_zip})
        assert res["verdict"] == "FAIL" and "error" in res["sources"]["iceberg"], res["sources"]
        assert "official" not in res["checks"][0] and res["checks"][2]["tensors"]["all_equal"], res["checks"]
    print("сквозной прогон main(): ok\nSELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user", help="владелец кернела на Kaggle")
    ap.add_argument("--kernel-slug", default="casmi-mspcheck")
    ap.add_argument("--out", default=None, help="папка кернела (по умолчанию artifacts/kaggle/mspcheck_kernel)")
    ap.add_argument("--docker-image", default=IMAGE, help="'' — образ Kaggle по умолчанию")
    ap.add_argument("--selftest", action="store_true", help="самопроверка кода кернела локально (torch CPU)")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    if not args.user:
        if not args.selftest:
            ap.error("нужен --user (или --selftest)")
        return
    kernel = Path(args.out) if args.out else config.artifacts_dir() / "kaggle" / "mspcheck_kernel"
    shutil.rmtree(kernel, ignore_errors=True)
    kernel.mkdir(parents=True)
    compile(RUN, "run.py", "exec")
    (kernel / "run.py").write_text(RUN)
    meta = {"id": f"{args.user}/{args.kernel_slug}", "title": args.kernel_slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_tpu": False, "enable_internet": True, "dataset_sources": DATASETS,
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if args.docker_image:
        meta["docker_image"] = args.docker_image
    (kernel / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"готово: {kernel} (kaggle kernels push -p {kernel}; вывод — result.json и лог)")


if __name__ == "__main__":
    main()
