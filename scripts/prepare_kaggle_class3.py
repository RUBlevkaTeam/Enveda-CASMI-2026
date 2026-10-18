"""Kaggle-кернелы трека A (класс 3, docs/class3-plan.md): A0, F0 (ассеты FRIGID), P (подготовка), A2-0, A2-1, A3.

Публикация (kernels push) — только по согласию пользователя, по одному этапу. Код трека (src/casmi/gen3/*.py) встраивается
в run.py (sha256 сверяется) поверх датасета кода <user>/casmi-e1fpnet-code (casmi.e1: Engine, sim, rank) — версию датасета
кода ради трека A обновлять не нужно. Образ закреплён (GOOD_IMAGE, как у E006 и симуляции E1).

Этапы (--stage), slug по умолчанию, входы, время:
  a0      casmi-c3-a0        CPU, ~0.3 ч. Выходы casmi-e1sim-s0..s5 (строки, группы) + casmi-e1rank (e1rank_oof.parquet) →
                             casmi.gen3.a0: гейт «класс 3 против 1–2», цена вставки, политики → class3_a0.json.
  assets  casmi-c3-assets    CPU + интернет, ~0.5 ч. F0: Zenodo 19685145 (tar 2.8 ГБ, md5 сверяется) → чекпойнт декодера
                             FRIGID-base (MIST/ICEBERG не берутся); клон github.com/coleygroup/FRIGID на закреплённом коммите
                             (src, exclude-list, лицензия); зависимости FRIGID `pip --target frigid_site --no-deps` (ключевые
                             пины — строго, остальное — добор по ImportError с записью версий в frigid_pins.txt; на
                             следующих запусках их закрепляет --extra-pins); токенайзер datamol-io/safe-gpt в HF-кэш;
                             дымовой тест на CPU; frigid_site + frigid_src + frigid_hf → один frigid_env.tar (тысячи
                             мелких файлов в выводе кернела медленно монтируются); exclude-list отдельно; manifest.json.
  prep    casmi-c3-prep-s<k> CPU, ~2 ч на шард (2 шарда). casmi.e1.sim prepare + casmi.gen3.prep run: clean (класс 3,
                             C3a/C3b) с двойниками twin (класс 2/1 на тех же структурах и спектрах), control (классы 1/2,
                             режим np), domain (npx и др.: только логиты H). Входы: код, пул v2, RDKit, соревнование,
                             casmi-e1fpnet-hs0 (H, e1_split), casmi-e1sim-s* (ключи ранкера), casmi-e1rank (ранкер),
                             casmi-c3-assets (exclude-list FRIGID), casmi-gen-data + casmi-train-base (сплиты).
  frigid0 casmi-c3-frigid0   T4, ≤ 1.5 ч. A2-0: загрузка офлайн, с/вызов (генерация + оценка сэмплов) fp32 и fp16 на 20
                             запросах (оракул), совпадение топ-1 fp16/fp32, оракул на 50 чистых → frigid0_check.json (K1:
                             старт и ≤ 60 с/вызов; K2: оракул top-1 ≥ 25% в порядке tan), правило условия — лучшее на
                             контролях по prep_s*.json, модель длины SAFE (наша).
  frigid1 casmi-c3-frigid1   2×T4 (по процессу на карту), ≤ 8 ч. A2-1 по приоритету (стадия, на которую не осталось
                             времени, пропускается): clean ours — первые 2×50 → K4 (top-1 < 3% — стоп), затем до --n-clean1;
                             twin ours; control ours (до --n-neg1 каждого); оракул clean (--n-oracle1) и control
                             (--n-oracle-seen: запоминание); ours_truef на clean.
  eval    casmi-c3-eval      CPU, ~0.5 ч. casmi.gen3.a3: гейты (a, a+f, a0), основная политика и разведка, поправки на домен,
                             новизну и выбор, бутстреп → class3_verdict.json (критерии GO §7).
Порядок: a0 и assets — независимо; prep — после assets; frigid0 — после prep; frigid1 — после frigid0; eval — в конце.

  python scripts/prepare_kaggle_class3.py --user kratosyan --stage a0       # → kaggle kernels push -p artifacts/kaggle/casmi-c3-a0
  python scripts/prepare_kaggle_class3.py --user kratosyan --stage assets
  python scripts/prepare_kaggle_class3.py --user kratosyan --stage prep     # 2 папки casmi-c3-prep-s0/-s1
  python scripts/prepare_kaggle_class3.py --user kratosyan --stage frigid0 # push --accelerator NvidiaTeslaT4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi import config  # noqa: E402

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
POOL_DATASET = "ahmedberatozer/casmi26-v2-pool"
GOOD_IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
SPLITS = ["enveda", "npx", "nph", "pcl", "npo"]
DOMAINS = ["npx", "nph", "npo", "pcl"]
ZENODO_RECORD = 19685145
TAR_NAME = "frigid_pretrained_checkpoints.tar.gz"
TAR_MD5 = "1059c193b5f3dd7034079076e943389b"
FRIGID_REPO = "https://github.com/coleygroup/FRIGID.git"
FRIGID_COMMIT = "d242a2c06d671e0fb6fbc1a5b31f0e19e24b456d"
# зависимости декодера FRIGID (pyproject.toml репозитория; torch, numpy, pandas, rdkit — из образа / колеса RDKit)
PINS = ["transformers==4.52.4", "tokenizers==0.21.1", "huggingface-hub==0.33.0", "bionemo-moco==0.0.2.1",
        "safe-mol==0.1.13", "lightning==2.5.1", "hydra-core==1.3.2", "omegaconf==2.3.0", "antlr4-python3-runtime==4.9.3",
        "easydict==1.13", "einops==0.7.0", "jaxtyping==0.2.36"]
# без этих пинов код FRIGID (BERT с cross-attention, Lightning-чекпойнт, SAFE) не гарантирован: подмена версии — отказ F0
CRITICAL_PINS = ("transformers", "tokenizers", "lightning", "bionemo-moco", "safe-mol")
MOD2PKG = {"safe": "safe-mol", "bionemo": "bionemo-moco", "lightning_utilities": "lightning-utilities",
           "hydra": "hydra-core", "antlr4": "antlr4-python3-runtime", "wadler_lindig": "wadler-lindig",
           "pyarrow_hotfix": "pyarrow-hotfix", "sklearn": "scikit-learn", "yaml": "pyyaml", "PIL": "pillow",
           "huggingface_hub": "huggingface-hub", "typing_extensions": "typing-extensions"}
STAGES = ("a0", "assets", "prep", "frigid0", "frigid1", "eval")

PRELUDE = r'''import glob, hashlib, json, os, shutil, subprocess, sys, time

T0 = time.time()
# пути переопределяются переменными окружения только в локальной проверке (tests/test_class3_eval.py)
INPUT = os.environ.get("C3_INPUT", "/kaggle/input")
OUT = os.environ.get("C3_OUT", "/kaggle/working")
TMP = os.environ.get("C3_TMP", "/tmp")
GEN3 = __GEN3__
GEN3_SHA = __GEN3_SHA__


def log(*a):
    print(f"[{time.time() - T0:.0f}s]", *a, flush=True)


def find(pattern, pred=None, need=True):
    hits = [h for h in sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=len) if pred is None or pred(h)]
    assert hits or not need, f"нет {pattern} во входах {INPUT}"
    return hits[0] if hits else None


up2 = lambda p: os.path.dirname(os.path.dirname(p))


def overlay(code=None):
    """Пакет casmi: ссылки на модули датасета кода (если есть) + встроенный casmi/gen3 (sha256 сверяется)."""
    ovl = f"{TMP}/c3pkg"
    shutil.rmtree(ovl, ignore_errors=True)
    os.makedirs(f"{ovl}/casmi/gen3")
    if code:
        for name in sorted(os.listdir(code)):
            if name not in ("gen3", "__pycache__"):
                os.symlink(os.path.join(code, name), os.path.join(ovl, "casmi", name))
    else:
        open(f"{ovl}/casmi/__init__.py", "w").write('"""casmi (только gen3)."""\n')
    for name, src in GEN3.items():
        assert hashlib.sha256(src.encode("utf-8")).hexdigest() == GEN3_SHA[name], f"встроенный gen3/{name} повреждён"
        with open(f"{ovl}/casmi/gen3/{name}", "w", encoding="utf-8") as f:
            f.write(src)
    return ovl


def ensure_rdkit():
    try:
        import rdkit
        rdv = rdkit.__version__
    except ImportError:
        rdv = None
    if rdv != "2026.03.3":
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        whl = [w for w in glob.glob(f"{INPUT}/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w]
        assert whl, f"нет колеса RDKit 2026.3.3 ({tag}); в образе {rdv}"
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
        rdv = "2026.03.3 (колесо)"
    log("rdkit:", rdv)


def code_dir():
    return up2(find("e1/sim.py", lambda p: os.path.exists(os.path.join(up2(p), "fpnet.py"))))
'''

RUN_A0 = PRELUDE + r'''
"""A0 трека A: разбор выходов симуляции E1 (casmi-e1sim-s*) и OOF ранкера E1-lite (casmi-e1rank) — casmi.gen3.a0."""
A0_ARGS = __A0_ARGS__
ovl = overlay(None)
env = dict(os.environ, PYTHONPATH=ovl, PYTHONDONTWRITEBYTECODE="1")
oof = find("e1rank_oof.parquet")
rows = glob.glob(f"{INPUT}/**/rows_s*_p*.parquet", recursive=True)
groups = glob.glob(f"{INPUT}/**/groups_s*.parquet", recursive=True)
log(f"частей строк {len(rows)}, групп {len(groups)}, OOF {oof}")
assert rows and groups, "нет выходов симуляции E1"
cmd = [sys.executable, "-m", "casmi.gen3.a0", "--rows", f"{INPUT}/**/rows_s*_p*.parquet",
       "--groups", f"{INPUT}/**/groups_s*.parquet", "--oof", oof, "--out", OUT, *A0_ARGS]
subprocess.run(cmd, env=env, check=True)
s = json.load(open(f"{OUT}/class3_a0.json"))
log("гейт:", json.dumps({k: v["3v12"] for k, v in s["gate"].items()}, ensure_ascii=False))
log("лучшая политика:", json.dumps(s["best_policy"], ensure_ascii=False, default=float))
log("готово")
'''

RUN_ASSETS = PRELUDE + r'''
"""F0 трека A: ассеты FRIGID для офлайн-кернелов (интернет включён). Веса — Zenodo 19685145 (CC BY-NC 4.0; хост
соревнования FRIGID разрешил), код — github.com/coleygroup/FRIGID (Apache-2.0), токенайзер — HF datamol-io/safe-gpt."""
import tarfile, urllib.request

REC, TAR_NAME, TAR_MD5 = __REC__, __TAR_NAME__, __TAR_MD5__
REPO, COMMIT = __REPO__, __COMMIT__
PINS, MOD2PKG, CRITICAL = __PINS__, __MOD2PKG__, __CRITICAL__
SITE, SRC, CK, HF = f"{OUT}/frigid_site", f"{OUT}/frigid_src", f"{OUT}/frigid_ckpt", f"{OUT}/frigid_hf"


def _cleanup_on_failure():
    # при сбое до архива окружения в выводе остались бы тысячи файлов пакетов (frigid_site/src/hf, чекпойнт):
    # листинг такого вывода упирается в лимит запросов Kaggle API (429) — оставляем только manifest.json и лог
    if not os.path.exists(f"{OUT}/frigid_env.tar"):
        for d in (SITE, SRC, HF, CK):
            shutil.rmtree(d, ignore_errors=True)


import atexit
atexit.register(_cleanup_on_failure)
man = dict(zenodo_record=REC, tar=TAR_NAME, md5_expected=TAR_MD5, repo=REPO, commit=COMMIT, licences=dict(
    code="Apache-2.0 (FRIGID LICENSE/license_code.txt)", weights="CC BY-NC 4.0 (Zenodo 19685145)",
    tokenizer="datamol-io/safe-gpt (HF)"), python=sys.version.split()[0])
ensure_rdkit()

# 1. веса: файл записи Zenodo, потоковая загрузка с md5
url = f"https://zenodo.org/records/{REC}/files/{TAR_NAME}?download=1"
try:
    meta = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{REC}", timeout=60))
    for f in meta.get("files", []):
        if f.get("key") == TAR_NAME:
            url = f["links"]["self"]
            man["zenodo_checksum"] = f.get("checksum")
    man["zenodo_license"] = (meta.get("metadata") or {}).get("license")
except Exception as e:  # запасной адрес — прямой
    man["zenodo_api_error"] = repr(e)
tar_path = f"{TMP}/{TAR_NAME}"
h = hashlib.md5()
t1 = time.time()
with urllib.request.urlopen(url, timeout=600) as r, open(tar_path, "wb") as f:
    while True:
        b = r.read(1 << 22)
        if not b:
            break
        h.update(b)
        f.write(b)
man["md5"] = h.hexdigest()
man["md5_ok"] = man["md5"] == TAR_MD5
man["download_s"] = round(time.time() - t1, 1)
log("tar:", os.path.getsize(tar_path), "байт, md5", man["md5"], "ok" if man["md5_ok"] else "НЕ СОВПАЛ")
assert man["md5_ok"], "md5 архива весов не совпал"
os.makedirs(CK, exist_ok=True)
with tarfile.open(tar_path, "r:gz") as tf:
    members = tf.getmembers()
    man["tar_members"] = [dict(name=m.name, size=m.size) for m in members if m.isfile()]
    skip = ("iceberg", "dag_gen", "dag_inten", "mist")
    dec = [m for m in members if m.isfile() and m.name.endswith(".ckpt") and not any(x in m.name.lower() for x in skip)]
    dec.sort(key=lambda m: (0 if "frigid_base" in m.name.lower() else 1 if "dlm" in m.name.lower() else 2, m.name))
    assert dec, f"нет чекпойнта декодера в архиве: {[m.name for m in members][:20]}"
    man["ckpt"] = []
    for m in dec:
        dst = f"{CK}/{os.path.basename(m.name)}"
        with tf.extractfile(m) as src, open(dst, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 22)
        hs = hashlib.sha256()
        with open(dst, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 22), b""):
                hs.update(blk)
        man["ckpt"].append(dict(name=m.name, file=dst, size=os.path.getsize(dst), sha256=hs.hexdigest()))
os.remove(tar_path)
log("чекпойнты:", [c["name"] for c in man["ckpt"]])

# 2. код FRIGID на закреплённом коммите (без сабмодуля ms-pred: декодеру он не нужен)
clone = f"{TMP}/frigid_clone"
subprocess.run(["git", "clone", "-q", REPO, clone], check=True)
subprocess.run(["git", "-C", clone, "checkout", "-q", COMMIT], check=True)
os.makedirs(SRC, exist_ok=True)
for item in ("src", "data", "configs", "LICENSE", "README.md", "VERSION", "pyproject.toml"):
    p = f"{clone}/{item}"
    if os.path.isdir(p):
        shutil.copytree(p, f"{SRC}/{item}", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    elif os.path.exists(p):
        shutil.copy(p, f"{SRC}/{item}")
ex = f"{SRC}/data/exclude_inchikeys.csv"
man["exclude_inchikeys_sha256"] = hashlib.sha256(open(ex, "rb").read()).hexdigest()
man["exclude_inchikeys_n"] = sum(1 for _ in open(ex)) - 1

# 3. зависимости: закреплённые — в frigid_site без зависимостей; недостающие — добор по ImportError
env = dict(os.environ, PYTHONPATH=f"{SITE}:{SRC}/src", HF_HOME=HF, PYTHONDONTWRITEBYTECODE="1")
pip = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", SITE]
installed, unpinned = [], []
for pin in PINS:                 # по одному; ключевые — строго, прочие — последняя версия (записывается в manifest)
    name = pin.split("==")[0]
    if subprocess.run(pip + [pin]).returncode != 0:
        if name in CRITICAL:
            man["pin_error"] = pin
            json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1, ensure_ascii=False)
            raise SystemExit(f"не ставится закреплённая версия {pin}: замена версии ломает код FRIGID")
        subprocess.run(pip + [name], check=True)
        unpinned.append(name)
    installed.append(name)
man["unpinned"] = unpinned
# safe-mol 0.1.13 импортирует из transformers.models.gpt2.modeling_gpt2 doc-константы (_CONFIG_FOR_DOC и др.), которых
# нет в transformers 4.52 (закреплён FRIGID): импорт-блок заменяется на getattr с пустой строкой по умолчанию —
# константы нужны только декораторам документации; модельные классы при этом берутся как есть
import re as _re
_mp = f"{SITE}/safe/trainer/model.py"
if os.path.exists(_mp):
    _src = open(_mp).read()
    _blk = _re.search(r"from transformers\.models\.gpt2\.modeling_gpt2 import \(([^)]*)\)", _src)
    if _blk:
        _names = [n.strip() for n in _blk.group(1).replace("\n", " ").split(",") if n.strip()]
        # имя есть в модуле → берётся оттуда; декораторы документации (add_*/replace_*) — из transformers.utils, иначе
        # тождественный декоратор; прочие doc-константы — пустая строка
        _new = ("import transformers.models.gpt2.modeling_gpt2 as _gpt2_mod\n"
                "import transformers.utils as _tf_utils\n"
                "def _noop_doc_decorator(*_a, **_k):\n"
                "    return lambda f: f\n"
                + "".join(f"{n} = getattr(_gpt2_mod, {n!r}, None) or getattr(_tf_utils, {n!r}, None) or "
                          + ("_noop_doc_decorator" if n.startswith(("add_", "replace_")) else "''") + "\n"
                          for n in _names))
        open(_mp, "w").write(_src[:_blk.start()] + _new + _src[_blk.end():])
        man["safe_patch"] = dict(file="safe/trainer/model.py", names=_names)
        log("safe-mol: импорт doc-констант GPT2 через getattr:", _names)
json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1, ensure_ascii=False)   # частичный — для разбора при падении
for _ in range(25):
    r = subprocess.run([sys.executable, "-c", "import dlm.sampler, dlm.utils.utils_data, safe, datamol"], env=env,
                       capture_output=True, text=True)
    if r.returncode == 0:
        break
    tail = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
    log("импорт:", tail)
    if "No module named" not in tail:
        man["import_error"] = r.stderr[-3000:]
        json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1, ensure_ascii=False)
        raise SystemExit(r.stderr[-3000:])
    mod = tail.split("No module named")[1].strip().strip("'\"").split(".")[0]
    pkg = MOD2PKG.get(mod, mod.replace("_", "-"))
    assert pkg not in installed, f"повтор установки {pkg}: {tail}"
    subprocess.run(pip + [pkg], check=True)
    installed.append(pkg)
    man.setdefault("auto_added", []).append(pkg)
else:
    raise SystemExit("зависимости FRIGID не собраны за 25 шагов")
man["pip"] = installed
freeze = json.loads(subprocess.run([sys.executable, "-m", "pip", "list", "--path", SITE, "--format", "json"],
                                   capture_output=True, text=True).stdout or "[]")
man["site_freeze"] = {d["name"].lower(): d["version"] for d in freeze}
# версии добранных пакетов — закрепить на следующих запусках: --extra-pins "$(cat frigid_pins.txt)"
added = {p.lower() for p in man.get("auto_added", []) + unpinned}
man["auto_added_versions"] = {k: v for k, v in man["site_freeze"].items() if k.replace("_", "-") in added}
open(f"{OUT}/frigid_pins.txt", "w").write(" ".join(f"{k}=={v}" for k, v in sorted(man["auto_added_versions"].items())))

# 4. токенайзер SAFE-GPT в HF-кэш (get_tokenizer FRIGID: сначала local_files_only, затем загрузка). v4 упал: в
# окружении кернела transformers считал режим офлайн («Offline mode: forcing local_files_only=True») и при открытом
# интернете — файл заранее явной загрузкой hf_hub_download, офлайн-флаги HF сброшены в "0"
log("HF offline-переменные кернела:", {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                                                       "HF_DATASETS_OFFLINE", "HF_HOME")})
env_on = dict(env, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
r = subprocess.run([sys.executable, "-c", "from huggingface_hub import hf_hub_download; "
                    "print(hf_hub_download('datamol-io/safe-gpt', 'tokenizer.json'))"],
                   env=env_on, capture_output=True, text=True)
log("tokenizer.json:", r.stdout.strip(), r.stderr.strip()[-300:])
assert r.returncode == 0, r.stderr[-2000:]
man["tokenizer_file"] = os.path.relpath(r.stdout.strip().splitlines()[-1], HF)
r = subprocess.run([sys.executable, "-c", "from dlm.utils.utils_data import get_tokenizer; t = get_tokenizer(); "
                    "print(len(t))"], env=dict(env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
                   capture_output=True, text=True)
log("токенайзер:", r.stdout.strip(), r.stderr.strip()[-300:])
assert r.returncode == 0, r.stderr[-2000:]

# 5. дымовой тест офлайн на CPU: загрузка, 4 сэмпла кверцетина (формула + истинный ecfp4)
smoke = f"{TMP}/c3_smoke.py"
open(smoke, "w").write(r"""
import json, sys, time
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from dlm.sampler import Sampler
t0 = time.time()
s = Sampler(sys.argv[1])
t1 = time.time()
smi = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
fp = np.zeros(4096, np.float32)
fp[list(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=4096).GetOnBits())] = 1
out = s.unified_conditioned_generation(formula="C15H10O7", fingerprint=fp, num_samples=4, softmax_temp=1.0,
                                       randomness=10.0, target_lengths=[40] * 4, min_add_len=2)
valid = [o for o in out if o and Chem.MolFromSmiles(o) is not None]
print(json.dumps(dict(load_s=t1 - t0, gen_s=time.time() - t1, n=len(out), valid=len(valid), samples=out)))
""")
env_off = dict(env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
r = subprocess.run([sys.executable, smoke, man["ckpt"][0]["file"]], env=env_off, capture_output=True, text=True,
                   timeout=3600)
try:
    man["smoke"] = json.loads(r.stdout.strip().splitlines()[-1])
    man["smoke"]["ok"] = man["smoke"]["valid"] > 0
except Exception:
    man["smoke"] = dict(ok=False, stderr=r.stderr[-3000:])
log("дымовой тест:", json.dumps(man["smoke"], ensure_ascii=False)[:600])
json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1, ensure_ascii=False)
assert man["smoke"]["ok"], "дымовой тест FRIGID не прошёл"

# 6. один архив вместо тысяч мелких файлов вывода; exclude-list и лицензия — отдельно (нужны этапу P без распаковки)
os.makedirs(f"{OUT}/frigid_exclude", exist_ok=True)
shutil.copy(ex, f"{OUT}/frigid_exclude/exclude_inchikeys.csv")
for lic in ("LICENSE", "README.md"):   # LICENSE в репозитории FRIGID — папка (license_code.txt, 3rd_party/)
    if os.path.isdir(f"{SRC}/{lic}"):
        shutil.copytree(f"{SRC}/{lic}", f"{OUT}/frigid_exclude/{lic}", dirs_exist_ok=True)
    elif os.path.exists(f"{SRC}/{lic}"):
        shutil.copy(f"{SRC}/{lic}", f"{OUT}/frigid_exclude/{lic}")
n_files = sum(len(fs) for d in (SITE, SRC, HF) for _, _, fs in os.walk(d))
subprocess.run(["tar", "-cf", f"{OUT}/frigid_env.tar", "-C", OUT, "frigid_site", "frigid_src", "frigid_hf"], check=True)
hs = hashlib.sha256()
with open(f"{OUT}/frigid_env.tar", "rb") as fh:
    for blk in iter(lambda: fh.read(1 << 22), b""):
        hs.update(blk)
man["env_tar"] = dict(file="frigid_env.tar", size=os.path.getsize(f"{OUT}/frigid_env.tar"), sha256=hs.hexdigest(),
                      n_files=n_files)
for d in (SITE, SRC, HF):
    shutil.rmtree(d)
json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1, ensure_ascii=False)
log("архив окружения:", man["env_tar"])
log("готово")
'''

RUN_PREP = PRELUDE + r'''
"""P трека A, шард SHARD из N_SHARDS: casmi.e1.sim prepare → casmi.gen3.prep run → проверка prep_s<k>.json."""
SHARD, N_SHARDS = __SHARD__, __N_SHARDS__
PREP_ARGS, PREPARE_ARGS = __PREP_ARGS__, __PREPARE_ARGS__
EXCL_KEYS = __EXCL_KEYS__        # ключи метрики псевдотеста: их структуры не берутся
SPLITS, DOMAINS = __SPLITS__, __DOMAINS__
MAX_ERR_FRAC = 0.05
WORK = f"{TMP}/c3work"           # не в OUT: pool_meta.parquet и т.п. не должны попасть в вывод
ensure_rdkit()
code = code_dir()
ovl = overlay(code)
env = dict(os.environ, PYTHONPATH=ovl, NUMBA_CACHE_DIR=f"{TMP}/numba_cache", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
pool = os.path.dirname(find("pool_meta.parquet", lambda p: os.path.exists(os.path.join(os.path.dirname(p), "pool_frag_off.npy"))))
train = find("train.parquet", lambda p: os.path.exists(os.path.join(os.path.dirname(p), "test.parquet")))
bank = find("H/holdout_H.pt")
split = find("e1_split.parquet")
ranker = find("ranker_e1lite.pkl", need=False)
fexcl = find("exclude_inchikeys.csv")       # casmi-c3-assets: frigid_exclude/ (или frigid_src/data/ старых версий)
log("code:", code, "| pool:", pool, "| train:", train, "| bank:", bank, "| ranker:", ranker, "| exclude:", fexcl,
    "| cpu:", os.cpu_count())
files = {}
for p in sorted(glob.glob(f"{INPUT}/**/splits/*.parquet", recursive=True)
                + glob.glob(f"{INPUT}/**/splits__*.parquet", recursive=True), key=len):
    files.setdefault(os.path.basename(p).replace("splits__", "").removesuffix(".parquet"), p)
miss = [s for s in SPLITS if s not in files]
assert not miss, f"нет сплитов {miss} во входах: {files}"
EXCL = f"{TMP}/c3_exclude_keys.txt"
with open(EXCL, "w") as f:
    f.write("\n".join(sorted(EXCL_KEYS)))
subprocess.run([sys.executable, "-m", "casmi.e1.sim", "prepare", "--train", train, "--pool", pool, "--work", WORK,
                *PREPARE_ARGS], env=env, check=True)
log("prepare готов")
cmd = [sys.executable, "-m", "casmi.gen3.prep", "run", "--work", WORK, "--out", OUT, "--train", train, "--bank", bank,
       "--split", split, "--frigid-exclude", fexcl, "--seen-groups", f"{INPUT}/**/groups_s*.parquet",
       "--exclude-keys", EXCL, "--shard", str(SHARD), "--n-shards", str(N_SHARDS),
       "--domain", *[f"{d}={files[d]}" for d in DOMAINS if d in files], *(["--ranker", ranker] if ranker else []),
       *PREP_ARGS]
log("run:", " ".join(cmd))
rc = subprocess.call(cmd, env=env)
s = json.load(open(f"{OUT}/prep_s{SHARD}.json"))
n_err = sum(s.get("errors", {}).values())
res = s.get("results", {})
log("итог:", json.dumps({k: s.get(k) for k in ("universe", "frigid_exclude", "planned_set", "done", "errors",
                                                "err_examples", "sec_per_query", "stopped_by_budget")},
                        ensure_ascii=False, default=str))
log("K3 покрытие ecfp4:", json.dumps(res.get("coverage_K3")), "| условие:", res.get("cond_rule_best_on_controls"))
for k in ("set=clean", "set=twin", "set=control"):
    log(k, json.dumps(res.get(k), ensure_ascii=False))
cov = (res.get("coverage_K3") or {}).get("total")
if cov is not None and cov < 0.6:
    log("ВНИМАНИЕ K3: покрытие ecfp4 отбором fp_bits < 0.6 — нужна голова ecfp4-4096 (docs/class3-plan.md §5)")
assert rc == 0, f"casmi.gen3.prep run: код {rc}"
assert s["done"] > 0, "ни одного запроса"
assert n_err <= MAX_ERR_FRAC * max(1, s["planned"]), f"ошибок {n_err} из {s['planned']}: {s.get('err_examples')}"
log("готово")
'''

FRIGID_ENV = r'''
ensure_rdkit()
code = code_dir()
ovl = overlay(code)
is_assets = lambda p: any(os.path.exists(os.path.join(os.path.dirname(p), x)) for x in ("frigid_env.tar", "frigid_site"))
man_path = find("manifest.json", is_assets)
A = os.path.dirname(man_path)
MAN = json.load(open(man_path))
assert MAN.get("md5_ok") and MAN.get("smoke", {}).get("ok"), "ассеты F0 не прошли проверку"
CKPT = os.path.join(A, "frigid_ckpt", os.path.basename(MAN["ckpt"][0]["file"]))
if os.path.exists(f"{A}/frigid_env.tar"):        # распаковка в /tmp: записываемо (lock-файлы HF) и без монтирования мелочи
    ENV = f"{TMP}/frigid_env"
    if not os.path.exists(f"{ENV}/.ok"):
        shutil.rmtree(ENV, ignore_errors=True)
        os.makedirs(ENV)
        subprocess.run(["tar", "-xf", f"{A}/frigid_env.tar", "-C", ENV], check=True)
        open(f"{ENV}/.ok", "w").close()
    SITE, SRC, HF = f"{ENV}/frigid_site", f"{ENV}/frigid_src", f"{ENV}/frigid_hf"
else:                                            # вывод F0 старой версии: папки
    SITE, SRC, HF = f"{A}/frigid_site", f"{A}/frigid_src", f"{TMP}/frigid_hf"
    if not os.path.exists(HF):
        shutil.copytree(os.path.join(A, "frigid_hf"), HF)
pool = os.path.dirname(find("pool_meta.parquet", lambda p: os.path.exists(os.path.join(os.path.dirname(p), "fp_bits.npy"))))
PREP = [f"{INPUT}/**/c3_queries_s*.parquet", f"{INPUT}/**/c3_z_s*.npz", f"{INPUT}/**/c3_window_s*.parquet"]
env = dict(os.environ, PYTHONPATH=f"{SITE}:{SRC}/src:{ovl}", HF_HOME=HF, HF_HUB_OFFLINE="1",
           TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1",
           PYTHONUNBUFFERED="1")           # вывод frigid_run в файл без буфера: при SIGKILL лог не теряется
sys.path.insert(0, ovl)
import pandas as pd
from casmi.gen3 import frigid_run as fr      # только numpy/pandas: сводки K2/K4 тем же кодом, что и A3
BASE = [sys.executable, "-m", "casmi.gen3.frigid_run", "--prep", *PREP, "--ckpt", CKPT, "--fp-bits", f"{pool}/fp_bits.npy",
        "--pool-meta", f"{pool}/pool_meta.parquet"]
log("ассеты:", A, "| ckpt:", CKPT, "| пул:", pool)


def frigid(tag, gpu, *extra, wait=True):
    # вывод процесса — в файл: в лог кернела-скрипта Kaggle вывод дочерних процессов не попадает (A2-0 v1 упал вслепую)
    cmd = BASE + ["--out", OUT, "--tag", tag, *extra]
    e = dict(env, CUDA_VISIBLE_DEVICES=str(gpu))
    log("frigid:", tag, "gpu", gpu, " ".join(extra))
    fo = open(f"{OUT}/frigid_{tag}.out", "w")
    p = subprocess.Popen(cmd, env=e, stdout=fo, stderr=subprocess.STDOUT)
    p.out_path = fo.name
    if wait:
        p.wait()
        fo.close()
        frigid_tail(p)
    return p


def frigid_tail(p, n=2500):
    log(f"frigid {os.path.basename(p.out_path)}: код {p.returncode}\n" + open(p.out_path, errors="replace").read()[-n:])


def summary(tag):
    p = f"{OUT}/frigid_{tag}.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def samples(tags):
    S = [pd.read_parquet(p) for t in tags for p in sorted(glob.glob(f"{OUT}/frigid_{t}_p*.parquet"))]
    C = [pd.read_parquet(p) for t in tags for p in glob.glob(f"{OUT}/frigid_calls_{t}.parquet")]
    return (pd.concat(S, ignore_index=True) if S else pd.DataFrame()), (pd.concat(C, ignore_index=True) if C else pd.DataFrame())


def cond_rule():
    rules = {}
    for p in glob.glob(f"{INPUT}/**/prep_s*.json", recursive=True):
        r = (json.load(open(p)).get("results") or {}).get("cond_{}".format("control"), {})
        for k, v in r.items():
            rules.setdefault(k, []).append(v)
    assert rules, "нет prep_s*.json с качеством условия"
    best = max(rules, key=lambda k: sum(rules[k]) / len(rules[k]))
    return best.replace("tan_thr", "thr=").replace("tan_top", "top="), {k: sum(v) / len(v) for k, v in rules.items()}
'''

RUN_FRIGID0 = PRELUDE + FRIGID_ENV + r'''
"""A2-0 трека A: загрузка офлайн, скорость fp32/fp16 (генерация + оценка сэмплов), оракул на 50 чистых → frigid0_check.json
(K1, K2)."""
N_SPEED, N_ORACLE, K1_SEC, K2_TOP1, FP16_AGREE = __N_SPEED__, __N_ORACLE__, __K1_SEC__, __K2_TOP1__, __FP16_AGREE__
rule, rules = cond_rule()
log("правило условия (лучшее на контролях):", rule, json.dumps(rules))
chk = dict(cond_rule=rule, cond_rules=rules)
import torch
DEV = ["--device", "cuda"] if torch.cuda.is_available() else ["--device", "cpu", "--budget", "16"]   # cpu — отладка
chk["device"] = DEV
p32 = frigid("spd32", 0, "--sets", "clean", "--n-per-set", str(N_SPEED), "--variants", "oracle", "--hours", "0.5", *DEV)
if p32.returncode != 0 or not len(samples(["spd32"])[0]):
    chk["error"] = dict(stage="spd32", returncode=p32.returncode, tail=open(p32.out_path, errors="replace").read()[-3000:])
    json.dump(chk, open(f"{OUT}/frigid0_check.json", "w"), indent=1, ensure_ascii=False)
    raise SystemExit("A2-0: spd32 без сэмплов — см. frigid_spd32.out")
if DEV[1] == "cuda":
    frigid("spd16", 0, "--sets", "clean", "--n-per-set", str(N_SPEED), "--variants", "oracle", "--hours", "0.5", "--fp16")
s32, s16 = summary("spd32"), summary("spd16")
chk["sec_fp32"] = (s32.get("sec_per_call") or {}).get("mean")
chk["sec_fp16"] = (s16.get("sec_per_call") or {}).get("mean")
chk["sec_parts"] = dict(fp32=s32.get("sec_parts"), fp16=s16.get("sec_parts"))
S16 = samples(["spd16"])[0]
a, b = fr.top1_keys(samples(["spd32"])[0]), (fr.top1_keys(S16) if len(S16) else {})
common = set(a) & set(b)
chk["fp16_top1_agree"] = sum(a[g] == b[g] for g in common) / len(common) if common else None
use16 = chk["fp16_top1_agree"] is not None and chk["fp16_top1_agree"] >= FP16_AGREE and (chk["sec_fp16"] or 1e9) < (chk["sec_fp32"] or 1e9)
chk["precision"] = "fp16" if use16 else "fp32"
sec = chk["sec_fp16"] if use16 else chk["sec_fp32"]
chk["K1"] = dict(ok=sec is not None and sec <= K1_SEC, sec_per_call=sec, limit=K1_SEC, note="генерация + оценка сэмплов")
if chk["K1"]["ok"]:
    frigid("orc", 0, "--sets", "clean", "--n-per-set", str(N_ORACLE), "--variants", "oracle", "--hours", "0.6",
           *(["--fp16"] if use16 else []), *DEV)
    S, C = samples(["orc"])
    r = fr.top1_rate(S, C, "oracle") if len(C) else {}
    chk["K2"] = dict(ok=r.get("tan", 0.0) >= K2_TOP1, oracle_top1=r.get("tan"), by_order=r, limit=K2_TOP1,
                     order="tan (порядок авторов)")
else:
    chk["K2"] = dict(ok=False, skipped="K1")
chk["go_to_A2_1"] = bool(chk["K1"]["ok"] and chk["K2"]["ok"])
lm = f"{OUT}/length_model.json"
chk["length_model"] = json.load(open(lm)).get("info") if os.path.exists(lm) else None
json.dump(chk, open(f"{OUT}/frigid0_check.json", "w"), indent=1, ensure_ascii=False)
log("итог A2-0:", json.dumps(chk, ensure_ascii=False, default=str))
log("готово")
'''

RUN_FRIGID1 = PRELUDE + FRIGID_ENV + r'''
"""A2-1 трека A: по процессу на T4, стадии по приоритету: clean ours (K4 по первым 2×N_K4) → clean ours до N_CLEAN →
twin ours → control ours → оракул clean → оракул control (запоминание) → ours_truef clean. Стадия, на которую осталось
меньше MIN_STAGE_H, пропускается. Подвыборки вложены (frigid_run.select_queries), двойники — те же структуры, что у clean."""
HOURS, K4_TOP1, N_K4, FORCE = __HOURS__, __K4_TOP1__, __N_K4__, __FORCE__
N_CLEAN, N_NEG, N_ORACLE, N_SEEN, MIN_STAGE_H = __N_CLEAN__, __N_NEG__, __N_ORACLE__, __N_SEEN__, 0.15
chk = json.load(open(find("frigid0_check.json")))
assert chk.get("go_to_A2_1") or FORCE, f"A2-0 не пройден: {chk.get('K1')} {chk.get('K2')}"
rule = chk["cond_rule"]
prec = ["--fp16"] if chk.get("precision") == "fp16" else []
lm = find("length_model.json")
shutil.copy(lm, f"{OUT}/length_model.json")
deadline = T0 + HOURS * 3600
left_h = lambda: (deadline - time.time()) / 3600 - 0.1
common = ["--cond-rule", rule, *prec]
res = dict(cond_rule=rule, precision=chk.get("precision"), stages=[])


def stage(tag, sets, variants, n_per, *extra):
    """n_per — на процесс (GPU); обе карты параллельно."""
    h = left_h()
    if h < MIN_STAGE_H:
        log("пропуск стадии (нет времени):", tag)
        res["stages"].append(dict(tag=tag, skipped=True))
        return
    ps = [frigid(f"{tag}_{i}", i, "--part", f"{i}/2", "--sets", *sets, "--n-per-set", str(n_per), "--variants",
                 *variants, "--hours", f"{h:.3f}", *common, *extra, wait=False) for i in (0, 1)]
    for p in ps:
        p.wait()
        frigid_tail(p, 1200)
    res["stages"].append(dict(tag=tag, sets=sets, variants=variants, n_per_gpu=n_per, hours_left=round(left_h(), 2)))


stage("c", ["clean"], ["ours"], N_K4)
S, C = samples(["c_0", "c_1"])
k4 = fr.top1_rate(S, C, "ours") if len(C) else {"n": 0}
best = max(k4.get("tan", 0.0), k4.get("freq", 0.0))     # правило остановки — мягкое: лучший из двух порядков
res["K4"] = dict(top1=best, by_order=k4, n=k4["n"], limit=K4_TOP1, ok=best >= K4_TOP1)
log("K4:", json.dumps(res["K4"]))
if res["K4"]["ok"] or FORCE:
    stage("c", ["clean"], ["ours"], N_CLEAN, "--resume")
    stage("w", ["twin"], ["ours"], N_NEG)
    stage("k", ["control"], ["ours"], N_NEG)
    stage("o", ["clean"], ["oracle"], N_ORACLE)
    stage("s", ["control"], ["oracle"], N_SEEN)
    stage("t", ["clean"], ["ours_truef"], N_CLEAN)
else:
    res["stopped"] = "K4: top-1 FRIGID на первых чистых ниже порога — NO-GO, квота сэкономлена"
res["summaries"] = {f"{t}_{i}": summary(f"{t}_{i}") for t in ("c", "w", "k", "o", "s", "t") for i in (0, 1)}
json.dump(res, open(f"{OUT}/frigid1_check.json", "w"), indent=1, ensure_ascii=False, default=str)
log("итог A2-1:", json.dumps({k: v for k, v in res.items() if k != "summaries"}, ensure_ascii=False, default=str))
log("готово")
'''

RUN_EVAL = PRELUDE + r'''
"""A3 трека A: casmi.gen3.a3 по выходам P и A2 → class3_verdict.json."""
EVAL_ARGS = __EVAL_ARGS__
ovl = overlay(None)
env = dict(os.environ, PYTHONPATH=ovl, PYTHONDONTWRITEBYTECODE="1")
chk = find("frigid0_check.json", need=False)
rule = json.load(open(chk))["cond_rule"] if chk else "thr=-1"
man = find("manifest.json", lambda p: any(os.path.exists(os.path.join(os.path.dirname(p), x))
                                         for x in ("frigid_env.tar", "frigid_site")), need=False)
a0 = find("class3_a0.json", need=False)
cmd = [sys.executable, "-m", "casmi.gen3.a3", "--prep", f"{INPUT}/**/c3_queries_s*.parquet",
       "--frigid", f"{INPUT}/**/frigid_*.parquet", "--out", OUT, "--cond-rule", rule,
       *(["--assets-manifest", man] if man else []), *(["--a0", a0] if a0 else []), *EVAL_ARGS]
log("a3:", " ".join(cmd))
subprocess.run(cmd, env=env, check=True)
v = json.load(open(f"{OUT}/class3_verdict.json"))
log("вердикт:", json.dumps(v.get("verdict"), ensure_ascii=False, default=float))
log("готово")
'''


# ------------------------------------------------------------------------------------------------ сборка
def gen3_sources() -> tuple[dict, dict]:
    d = ROOT / "src" / "casmi" / "gen3"
    src = {p.name: p.read_text(encoding="utf-8") for p in sorted(d.glob("*.py"))}
    return src, {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in src.items()}


def fill(tpl: str, **kw) -> str:
    for k, v in kw.items():
        tok = f"__{k}__"
        assert tok in tpl, tok
        tpl = tpl.replace(tok, repr(v))
    left = set(re.findall(r"__[A-Z][A-Z0-9_]*__", tpl))
    assert not left, f"незаполненные поля шаблона: {sorted(left)}"
    compile(tpl, "run.py", "exec")
    return tpl


def load_pseudo_keys(path: str | None) -> list[str]:
    p = Path(path) if path else config.artifacts_dir() / "pseudo" / "answers.csv"
    if not p.exists():
        raise SystemExit(f"нет {p}: передай --answers (answers.csv псевдотеста) или --no-pseudo")
    a = pd.read_csv(p)
    assert "metric_key" in a.columns, f"в {p} нет metric_key"
    return sorted(set(a["metric_key"].dropna().astype(str)))


def kernel_meta(user: str, slug: str, datasets: list[str], kernels: list[str], image: str | None, competition: bool,
                gpu: bool = False, internet: bool = False) -> dict:
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": internet,
            "dataset_sources": datasets, "competition_sources": [COMPETITION] if competition else [],
            "kernel_sources": kernels, "model_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    if image:
        meta["docker_image"] = image
    return meta


def write(root: Path, slug: str, run: str, meta: dict) -> Path:
    d = root / slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(run, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return d


def build(args) -> list[Path]:
    root = Path(args.root) if args.root else config.artifacts_dir() / "kaggle"
    image = args.docker_image or None
    u = args.user
    src, sha = gen3_sources()
    g3 = dict(GEN3=src, GEN3_SHA=sha)
    sim_kernels = [f"{u}/{args.sim_prefix}-s{k}" for k in range(args.sim_shards)]
    code_ds = f"{u}/{args.code_slug}"
    rd = f"{u}/{args.rdkit_dataset}"
    assets_k = f"{u}/{args.prefix}-assets"
    prep_slugs = [f"{args.prefix}-prep-s{k}" for k in range(args.prep_shards)]
    out = []
    st = args.stage
    if st == "a0":
        from casmi.gen3 import a0 as a0mod

        aa = shlex.split(args.a0_args)
        a0mod.build_parser().parse_args(["--rows", "r", "--groups", "g", "--oof", "o", "--out", "x", *aa])
        run = fill(RUN_A0, A0_ARGS=aa, **g3)
        meta = kernel_meta(u, f"{args.prefix}-a0", [], sim_kernels + [f"{u}/{args.rank_kernel}"], image, False)
        out.append(write(root, f"{args.prefix}-a0", run, meta))
    elif st == "assets":
        extra = shlex.split(args.extra_pins)
        assert all("==" in x for x in extra), f"--extra-pins: нужны пины вида пакет==версия: {extra}"
        names = {x.split("==")[0].lower() for x in extra}
        pins = [p_ for p_ in PINS if p_.split("==")[0].lower() not in names] + extra
        run = fill(RUN_ASSETS, REC=ZENODO_RECORD, TAR_NAME=TAR_NAME, TAR_MD5=TAR_MD5, REPO=FRIGID_REPO,
                   COMMIT=FRIGID_COMMIT, PINS=pins, MOD2PKG=MOD2PKG, CRITICAL=list(CRITICAL_PINS), **g3)
        meta = kernel_meta(u, f"{args.prefix}-assets", [rd], [], image, False, internet=True)
        out.append(write(root, f"{args.prefix}-assets", run, meta))
    elif st == "prep":
        from casmi.gen3 import prep as prepmod

        pa = shlex.split(args.prep_args)
        prepmod.build_parser().parse_args(["run", "--work", "w", "--out", "o", "--bank", "b", "--frigid-exclude", "f", *pa])
        excl = [] if args.no_pseudo else load_pseudo_keys(args.answers)
        datasets = [code_ds, args.pool_dataset, rd, f"{u}/{args.split_dataset}"]
        kernels = [f"{u}/{args.fpnet_kernel}", f"{u}/{args.rank_kernel}", assets_k, f"{u}/{args.split_kernel}"] + sim_kernels
        for k, slug in enumerate(prep_slugs):
            run = fill(RUN_PREP, SHARD=k, N_SHARDS=args.prep_shards, PREP_ARGS=pa, PREPARE_ARGS=shlex.split(args.prepare_args),
                       EXCL_KEYS=excl, SPLITS=SPLITS, DOMAINS=DOMAINS, **g3)
            out.append(write(root, slug, run, kernel_meta(u, slug, datasets, kernels, image, True)))
    elif st in ("frigid0", "frigid1"):
        datasets = [code_ds, args.pool_dataset, rd]
        kernels = [assets_k] + [f"{u}/{s}" for s in prep_slugs]
        if st == "frigid0":
            run = fill(RUN_FRIGID0, N_SPEED=args.n_speed, N_ORACLE=args.n_oracle0, K1_SEC=60.0, K2_TOP1=0.25,
                       FP16_AGREE=0.9, **g3)
        else:
            kernels.append(f"{u}/{args.prefix}-frigid0")
            run = fill(RUN_FRIGID1, HOURS=args.hours, K4_TOP1=0.03, N_K4=max(1, args.n_k4 // 2),
                       N_CLEAN=max(1, args.n_clean1 // 2), N_NEG=max(1, args.n_neg1 // 2),
                       N_ORACLE=max(1, args.n_oracle1 // 2), N_SEEN=max(1, args.n_oracle_seen // 2), FORCE=args.force, **g3)
        # --cpu-debug: тот же A2-0 на CPU (бюджет 16 сэмплов, без fp16) — отладка без GPU-квоты, кернел <prefix>-frigid0-cpu
        dbg = st == "frigid0" and args.cpu_debug
        slug = f"{args.prefix}-{st}" + ("-cpu" if dbg else "")
        out.append(write(root, slug, run, kernel_meta(u, slug, datasets, kernels, image, False, gpu=not dbg)))
    elif st == "eval":
        from casmi.gen3 import a3 as a3mod

        ea = shlex.split(args.eval_args)
        a3mod.build_parser().parse_args(["--prep", "p", "--out", "o", *ea])
        kernels = [f"{u}/{s}" for s in prep_slugs] + [f"{u}/{args.prefix}-frigid0", f"{u}/{args.prefix}-frigid1",
                                                       f"{u}/{args.prefix}-a0", assets_k]
        run = fill(RUN_EVAL, EVAL_ARGS=ea, **g3)
        out.append(write(root, f"{args.prefix}-eval", run, kernel_meta(u, f"{args.prefix}-eval", [], kernels, image, False)))
    for d in out:
        acc = " --accelerator NvidiaTeslaT4" if json.loads((d / "kernel-metadata.json").read_text())["enable_gpu"] else ""
        print(f"{st}: {d}  →  kaggle kernels push -p {d}{acc}")
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--user", required=True)
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--root", default=None, help="куда писать папки (по умолчанию artifacts/kaggle)")
    ap.add_argument("--prefix", default="casmi-c3")
    ap.add_argument("--code-slug", default="casmi-e1fpnet-code")
    ap.add_argument("--pool-dataset", default=POOL_DATASET)
    ap.add_argument("--rdkit-dataset", default="rdkit-wheel")
    ap.add_argument("--split-dataset", default="casmi-gen-data")
    ap.add_argument("--split-kernel", default="casmi-train-base")
    ap.add_argument("--fpnet-kernel", default="casmi-e1fpnet-hs0")
    ap.add_argument("--rank-kernel", default="casmi-e1rank")
    ap.add_argument("--sim-prefix", default="casmi-e1sim")
    ap.add_argument("--sim-shards", type=int, default=6)
    ap.add_argument("--prep-shards", type=int, default=2)
    ap.add_argument("--a0-args", default="", help="доп. аргументы casmi.gen3.a0 (строкой)")
    ap.add_argument("--prep-args", default="--n-clean 250 --n-ctrl 150 --n-domain 125 --workers 4 --hours 8.5",
                    help="аргументы casmi.gen3.prep run (строкой); двойники и режим контролей — по умолчанию модуля")
    ap.add_argument("--prepare-args", default="", help="доп. аргументы casmi.e1.sim prepare")
    ap.add_argument("--answers", default=None, help="answers.csv псевдотеста (metric_key)")
    ap.add_argument("--no-pseudo", action="store_true")
    ap.add_argument("--n-speed", type=int, default=20)
    ap.add_argument("--cpu-debug", action="store_true", help="frigid0: отладочный кернел на CPU (<prefix>-frigid0-cpu)")
    ap.add_argument("--n-oracle0", type=int, default=50)
    ap.add_argument("--n-k4", type=int, default=100, help="A2-1: clean для K4 (на обе карты)")
    ap.add_argument("--n-clean1", type=int, default=300, help="A2-1: потолок clean (ours и ours_truef)")
    ap.add_argument("--n-neg1", type=int, default=300, help="A2-1: потолок twin и control (ours), каждого")
    ap.add_argument("--n-oracle1", type=int, default=200, help="A2-1: оракул на clean")
    ap.add_argument("--n-oracle-seen", type=int, default=60, help="A2-1: оракул на control (замер запоминания)")
    ap.add_argument("--extra-pins", default="", help="F0: доп. пины (frigid_pins.txt прошлого запуска F0)")
    ap.add_argument("--hours", type=float, default=8.0, help="бюджет A2-1")
    ap.add_argument("--force", action="store_true", help="A2-1 без проверки K1/K2/K4 (только по решению пользователя)")
    ap.add_argument("--eval-args", default="", help="доп. аргументы casmi.gen3.a3 (строкой)")
    ap.add_argument("--docker-image", default=GOOD_IMAGE, help="образ ('' — по умолчанию Kaggle)")
    return ap


def main(argv=None) -> list[Path]:
    return build(build_parser().parse_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
