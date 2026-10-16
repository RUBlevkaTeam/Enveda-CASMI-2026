"""Прошлые прогоны → W&B задним числом.

Источники (каждый — по желанию, можно в одном вызове):
  --msnet DIR...          MSNet: history_f*.json (метрики по эпохам), прогон на фолд, группа = имя каталога
  --ltr FILE...           итоги LTR results/<model>[_subset].json от ltr.py evaluate, группа ltr
  --e1fpnet DIR...        вывод кернела casmi-e1fpnet-*: train_<имя>.log (шаги), <имя>/holdout_<имя>.json | fpnet_<имя>.json,
                          e1_parity.json, e1_run.json → прогон на вариант модели, группа e1fpnet-<кернел>
  --pvfp DIR...           вывод casmi-pvfp-train: <модель>.log (или лог кернела), pvfp_summary.json → прогон на модель, группа pvfp
  --bc DIR...             вывод casmi-train-bc*: art/results/bc_train_<ядро>.json, bc_eval_<ядро>.json и лог кернела →
                          прогон на ядро (BCC), группа blockgate
  --pseudo [ИМЯ=]FILE...  разбор ошибок псевдотеста (json от error_decomp_pseudo.py) → прогон на файл, группа pseudo
  --lb                    все сабмиты команды через Kaggle API → таблица-артефакт lb_submissions и график public_score
                          во времени в прогоне lb-history (группа lb)

Повторный запуск не плодит дубли: id прогона детерминирован (bf-<группа>-<имя>), уже залитый пропускается
(--force — залить заново отдельным прогоном). lb-history продолжает тот же прогон: в историю дописываются только новые
сабмиты, артефакт lb_submissions получает новую версию. --msnet/--ltr работают по-старому (без проверки дублей).

Логи Kaggle — поток JSON (список {stream_name, time, data}, бывает оборван); читаются и как обычный текст.
Локальные файлы онлайн-прогонов (WANDB_DIR, по умолчанию временная папка) удаляются после выгрузки — диск.

  python scripts/wandb_backfill.py --e1fpnet out/e1dev out/e1var --pvfp out/pvtrain --bc out/bccore \\
      --pseudo e006=decomp_pseudo.json min0=min0p/decomp.json --lb
  python scripts/wandb_backfill.py --bc out/bccore --dry-run      # только разбор, без W&B
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from casmi import tracking
from casmi.tracking import flatten_ltr

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
# «ключ число»: ключ латиницей (top1, hardneg-top1, f_single), число не часть слова («72s», «e-05 72» не ловятся)
KV = re.compile(r"(?<![\w.-])([A-Za-z_][\w-]*)\s+(" + NUM + r")(?![\w.])")


# ---------- чтение логов и json ----------

def log_lines(text: str) -> list[str]:
    """Текст лога → строки. Поток Kaggle (JSON-список {stream_name, time, data}; оборванный — разбор по записи на строку)
    склеивается по потокам: кусок data без перевода строки дописывается к своему потоку. Иначе — обычный текст."""
    s = text.lstrip("﻿ \t\r\n")
    recs = None
    if s[:1] in ("[", "{"):
        try:
            recs = json.loads(s)
        except ValueError:
            recs = []
            for ln in s.splitlines():
                ln = ln.strip()
                if ln[:1] in ("[", ","):
                    ln = ln[1:]
                if ln.endswith("]"):
                    ln = ln[:-1]
                try:
                    recs.append(json.loads(ln.strip().rstrip(",")))
                except ValueError:
                    continue
        if isinstance(recs, dict):
            recs = [recs]
        recs = [r for r in recs if isinstance(r, dict) and "data" in r] if isinstance(recs, list) else []
    if not recs:
        return s.splitlines()
    out, buf = [], {}
    for r in recs:
        st = r.get("stream_name") or "stdout"
        *full, buf[st] = (buf.get(st, "") + str(r.get("data") or "")).split("\n")
        out += full
    out += [b for b in buf.values() if b]
    return [ln.rstrip("\r") for ln in out]


def read_log(path: Path) -> list[str]:
    return log_lines(Path(path).read_text(errors="replace")) if Path(path).exists() else []


def load_json(path: Path):
    """json или None (нет файла / битый — предупреждение, разбор идёт дальше)."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except ValueError as e:
        print(f"  ! {p}: не json ({e})", flush=True)
        return None


def _num(v: str):
    f = float(v)
    return int(f) if re.fullmatch(r"[-+]?\d+", v) else f


def _kv(text: str) -> dict:
    return {k.replace("-", "_"): _num(v) for k, v in KV.findall(text)}


def _scalar(v) -> bool:
    return isinstance(v, (bool, int, float, str)) and not (isinstance(v, float) and math.isnan(v))


def _key(s) -> str:
    """Имя для ключа W&B: «/» внутри имени задаёт вложенность панелей — заменяем."""
    return str(s).replace("/", "|").strip()


def _prefixed(lines: list[str], prefix: str) -> list[str]:
    """Строки лога кернела, продублированные из лога задания с префиксом («train_H.log …», «fp_single_ours …»)."""
    p = prefix + " "
    return [ln[len(p):] for ln in lines if ln.startswith(p)]


def run_id(group: str, name: str) -> str:
    """Детерминированный id прогона W&B: bf-<группа>-<имя>, только [A-Za-z0-9_-], ≤ 64 символов."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", f"bf-{group}-{name}").strip("-")
    if len(s) > 64 or s != f"bf-{group}-{name}":  # обрезка или замена символов — хвост-хеш против коллизий
        s = s[:55].rstrip("-") + "-" + hashlib.sha1(f"{group}\0{name}".encode()).hexdigest()[:8]
    return s


def _spec(name, group, tags, config, summary, history=None, tables=None, bars=None, **kw) -> dict:
    """Описание прогона для выгрузки: history {шаг: {метрика: число}} (или список — шаги W&B по порядку),
    tables {ключ: (колонки, строки)}, bars [(ключ таблицы, x, y, заголовок)]."""
    return {"name": name, "group": group, "tags": tags, "config": config, "summary": summary,
            "history": history if history is not None else {}, "tables": tables or {}, "bars": bars or [], **kw}


def _merge_history(**series: dict) -> dict[int, dict]:
    """{префикс: {шаг: {k: v}}} → {шаг: {префикс/k: v}} (train и val на одном шаге — одна запись)."""
    h: dict[int, dict] = {}
    for pre, ser in series.items():
        for step, d in ser.items():
            h.setdefault(int(step), {}).update({f"{pre}/{k}": v for k, v in d.items() if isinstance(v, (int, float))})
    return dict(sorted(h.items()))


# ---------- E1 FPNet (кернелы casmi-e1fpnet-*) ----------

E1_STEP = re.compile(r"(?:^|\s)(?P<name>\S+) step (?P<step>\d+)/(?P<total>\d+)\s+(?P<rest>.*)$")
E1_EVAL = re.compile(r"(?:^|\s)(?P<name>\S+) eval\s+(?P<rest>.*)$")
E1_PARITY_COLS = ["mol_window", "mol_formula", "single_window", "single_formula", "merged_window", "merged_formula", "n_mol"]


def parse_e1_train_log(lines: list[str], name: str | None = None) -> tuple[dict[int, dict], dict[int, dict]]:
    """train_<имя>.log → ({шаг: ce/mse/top1/bce/gnorm/lr/queue/ms_per_step/steps_total}, {шаг: метрики eval})."""
    train, evals = {}, {}
    for ln in lines:
        m = E1_STEP.search(ln)
        if m and (name is None or m["name"] == name):
            rest = m["rest"]
            d = _kv(rest)
            if q := re.search(r"очередь\s+(\d+)", rest):
                d["queue"] = int(q[1])
            if q := re.search(r"(" + NUM + r")\s*мс/шаг", rest):
                d["ms_per_step"] = _num(q[1])
            d["steps_total"] = int(m["total"])
            train[int(m["step"])] = d
            continue
        m = E1_EVAL.search(ln)
        if m and (name is None or m["name"] == name):
            d = _kv(m["rest"])
            if "step" in d:
                evals[int(d.pop("step"))] = d
    return train, evals


def _e1_result(d: Path, name: str) -> dict | None:
    """Итог задания: <имя>/holdout_<имя>.json (отложенный фолд) или fpnet_<имя>.json (полный train), иначе поиск по дереву."""
    for p in (d / name / f"holdout_{name}.json", d / name / f"fpnet_{name}.json", d / f"holdout_{name}.json",
              d / f"fpnet_{name}.json"):
        if (j := load_json(p)) is not None:
            return j
    for p in sorted(d.rglob(f"*_{name}.json")):
        j = load_json(p)
        if isinstance(j, dict) and j.get("name") == name and "history" in j:
            return j
    return None


def _kernel_log(d: Path, prefix: str) -> Path | None:
    logs = [p for p in sorted(d.glob("*.log")) if not p.stem.startswith("train_")]
    return next((p for p in logs if p.stem.startswith(prefix)), logs[0] if logs else None)


def e1_specs(d: Path, tags: list[str] = ()) -> list[dict]:
    d = Path(d)
    info = load_json(d / "e1_run.json") or {}
    parity = load_json(d / "e1_parity.json") or {}
    jobs = {j.get("name"): j.get("args", "") for j in info.get("jobs", []) if isinstance(j, dict) and j.get("name")}
    names = list(jobs) + sorted({p.stem[len("train_"):] for p in d.glob("train_*.log")} - set(jobs))
    klog = _kernel_log(d, "casmi-e1fpnet")
    kernel = re.sub(r"^(casmi-)?(e1fpnet-)?", "", klog.stem) if klog else d.name
    kernel = kernel or d.name
    group = f"e1fpnet-{kernel}"
    klines = read_log(klog) if klog else []
    results = parity.get("results") or {}
    refs = [r for r in results if r not in jobs and r not in names]
    rows = [[m, "ref" if m in refs else "job", *[results[m].get(c) for c in E1_PARITY_COLS]] for m in results]
    specs = []
    for name in names:
        tl = d / f"train_{name}.log"
        lines = read_log(tl) if tl.exists() else _prefixed(klines, f"train_{name}.log")
        train, evals = parse_e1_train_log(lines, name)
        res = _e1_result(d, name) or {}
        for h in res.get("history") or []:  # json точнее лога (полные знаки) — перекрывает eval из лога
            if isinstance(h, dict) and "step" in h:
                evals[int(h["step"])] = {k: v for k, v in h.items() if k != "step"}
        if not train and not evals and not res and name not in results:
            continue
        s = {k: res[k] for k in ("best_wmrr", "best_step", "step", "steps_planned", "steps_final_plan", "cut",
                                 "stopped_early", "complete", "select", "val_in_train", "n_val", "n_val_structs",
                                 "n_excluded_structs", "n_train_spectra", "n_train_groups", "n_pool", "nbits",
                                 "params_m", "hours", "torch") if _scalar(res.get(k))}
        s.update({f"final/{k}": v for k, v in (res.get("final") or {}).items() if _scalar(v)})
        me = results.get(name) or {}
        s.update({f"parity/{k}": v for k, v in me.items() if _scalar(v)})
        for c, v in (me.get("mol_window_by_contributor") or {}).items():
            if isinstance(v, (list, tuple)) and v:
                s[f"parity/contrib/{_key(c)}"] = v[0]
                if len(v) > 1:
                    s[f"parity/contrib_n/{_key(c)}"] = v[1]
            elif _scalar(v):
                s[f"parity/contrib/{_key(c)}"] = v
        for ref in refs:
            for k in ("mol_window", "mol_formula"):
                if _scalar(results[ref].get(k)):
                    s[f"ref/{_key(ref)}/{k}"] = results[ref][k]
                    if _scalar(me.get(k)):
                        s[f"vs_{_key(ref)}/{k}"] = me[k] - results[ref][k]
        for gk, g in (parity.get("gate") or {}).items():
            if gk.split("=")[0] == name and isinstance(g, dict):
                s["parity/gate_ok"] = bool(g.get("ok"))
                s["parity/gate"] = gk
        for k in ("n_mol", "truth_in_pool"):
            if _scalar((parity.get("info") or {}).get(k)):
                s[f"parity/info_{k}"] = parity["info"][k]
        s.update({f"contract/{k}": v for k, v in ((info.get("contract") or {}).get(name) or {}).items() if _scalar(v)})
        if _scalar((info.get("rcs") or {}).get(name)):
            s["rc"] = info["rcs"][name]
        if train:
            last = train[max(train)]
            s.update({f"train_last/{k}": v for k, v in last.items()})
        cfg = {"source": "backfill", "kernel": klog.stem if klog else d.name, "dir": d.name, "model": name,
               "args": jobs.get(name), **{k: v for k, v in (res.get("recipe") or {}).items()}}
        tables = {"parity": (["model", "role", *E1_PARITY_COLS], rows)} if rows else {}
        specs.append(_spec(f"e1fpnet_{kernel}_{name}", group, ["e1fpnet", "backfill", *tags], cfg, s,
                           _merge_history(train=train, val=evals), tables))
    return specs


# ---------- prvsiyan FPNet (кернел casmi-pvfp-train) ----------

PV_VAL = re.compile(r"\bVAL step (\d+)\s+(.*)$")
PV_STEP = re.compile(r"(?:^|\s)step (\d+)\s+(.*)$")
PV_FINAL = re.compile(r"ИТОГ (\S+?):\s*hardneg-top1\s+(" + NUM + r")\s*\(шаг (\d+)\),\s*критерий\s*≥\s*(" + NUM
                      + r")\s*→\s*(\w+)(?:;\s*файл\s+(\S+))?")


def parse_pvfp_log(lines: list[str]) -> tuple[dict[int, dict], dict[int, dict], dict]:
    """Лог обучения модели prvsiyan → ({шаг: bce/ctr/top1/lr/elapsed_s/spec_per_s}, {шаг: bce/hardneg_top1/best}, мета).
    VAL step N — проверка после N+1 шагов: кладётся на шаг N+1 (как history в pvfp_summary.json)."""
    train, val, meta = {}, {}, {}
    for ln in lines:
        if m := PV_VAL.search(ln):
            d = _kv(m[2])
            d["best"] = int("<- best" in m[2])
            val[int(m[1]) + 1] = d
        elif m := PV_STEP.search(ln):
            d = _kv(m[2])
            if q := re.search(r"(?<![\w.])(\d+(?:\.\d+)?)s(?!\w|/)", m[2]):
                d["elapsed_s"] = _num(q[1])
            if q := re.search(r"(" + NUM + r")\s*spec/s", m[2]):
                d["spec_per_s"] = _num(q[1])
            train[int(m[1])] = d
        else:
            meta.update({k: _num(v) for k, v in re.findall(r"(\w+)=(" + NUM + r")(?![\w.])", ln)})
            if q := re.search(r"\bparams\s+(" + NUM + r")M\b", ln):
                meta["params_m"] = _num(q[1])
            if q := re.search(r"best hardneg-top1\s*=\s*(" + NUM + ")", ln):
                meta["best_hardneg_top1_log"] = _num(q[1])
            if "time budget reached" in ln:
                meta["time_budget_reached"] = True
    return train, val, meta


def parse_pvfp_final(lines: list[str]) -> dict[str, dict]:
    """Строки «ИТОГ <модель>: hardneg-top1 X (шаг N), критерий ≥ C → PASS; файл F» → {модель: {...}}."""
    out = {}
    for ln in lines:
        if m := PV_FINAL.search(ln):
            out[m[1]] = {"hardneg_top1": _num(m[2]), "step": int(m[3]), "criterion": _num(m[4]), "verdict": m[5],
                         **({"file": m[6]} if m[6] else {})}
    return out


def _args_dict(args) -> dict:
    """['--merge_p', '0.0', '--max_minutes', '110'] → {'merge_p': 0.0, 'max_minutes': 110}."""
    toks = args.split() if isinstance(args, str) else [str(a) for a in args or []]
    out = {}
    for i, t in enumerate(toks):
        if t.startswith("--"):
            v = toks[i + 1] if i + 1 < len(toks) and not toks[i + 1].startswith("--") else True
            out[t[2:].replace("-", "_")] = _num(v) if isinstance(v, str) and re.fullmatch(NUM, v) else v
    return out


def pvfp_specs(d: Path, tags: list[str] = ()) -> list[dict]:
    d = Path(d)
    summ = load_json(d / "pvfp_summary.json") or {}
    summ = summ if isinstance(summ, dict) else {}
    logs = sorted(d.glob("*.log"))
    kl = [p for p in logs if p.stem.startswith("casmi-")] or [p for p in logs if p.stem not in summ]
    klines = [ln for p in kl for ln in read_log(p)]
    finals = parse_pvfp_final(klines)
    # модели: итог json, свои логи, строки ИТОГ и строки шагов в логе кернела («<модель> step N …» — упала до итога)
    seen = {m[1] for ln in klines if (m := re.match(r"(\S+)\s+(?:step \d+ |VAL step \d+)", ln)) and m[1] not in ("step", "VAL")}
    models = list(summ) + sorted(({p.stem for p in logs if p not in kl} | set(finals) | seen) - set(summ))
    specs = []
    for model in models:
        ml = d / f"{model}.log"
        train, val, meta = parse_pvfp_log(read_log(ml) if ml.exists() else _prefixed(klines, model))
        js = summ.get(model) if isinstance(summ.get(model), dict) else {}
        if not val:  # нет лога — кривая валидации из pvfp_summary.json
            val = {int(h[0]): {"hardneg_top1": h[1]} for h in js.get("history") or [] if isinstance(h, (list, tuple))
                   and len(h) == 2}
        if not (train or val or js or model in finals):
            continue
        s = {k: v for k, v in js.items() if _scalar(v)}
        s.update({f"final/{k}": v for k, v in (finals.get(model) or {}).items()})
        if model in finals:
            s["verdict"] = finals[model]["verdict"]
        if train:
            s["train_steps"] = max(train)
            s.update({f"train_last/{k}": v for k, v in train[max(train)].items()})
        if val:
            best = max(val, key=lambda k: val[k].get("hardneg_top1", -1))
            s.setdefault("best_hardneg_top1", val[best].get("hardneg_top1"))
            s.setdefault("best_step", best)
        s.update({k: v for k, v in meta.items() if k in ("best_hardneg_top1_log", "time_budget_reached")})
        cfg = {"source": "backfill", "kernel": kl[0].stem if kl else d.name, "dir": d.name, "model": model,
               "args": " ".join(map(str, js.get("args") or [])), **_args_dict(js.get("args")),
               **{k: v for k, v in meta.items() if k not in ("best_hardneg_top1_log", "time_budget_reached")}}
        specs.append(_spec(model, "pvfp", ["pvfp", "backfill", *tags], cfg, s, _merge_history(train=train, val=val)))
    return specs


# ---------- блок-гейт BC (кернелы casmi-train-bc*) ----------

BC_OOF = re.compile(r"(?:^|\s)(\S+): OOF ΔRR (" + NUM + r")(?: \(макс (" + NUM + r")\))?(?: при δ (" + NUM + r") τ ("
                    + NUM + r"))?(?:, починок (\d+) / поломок (\d+))?(?:, смена топ-1 (" + NUM + r"))?")
BC_SEL = re.compile(r"^(\S+): (\w+), δ (" + NUM + r") τ (" + NUM + r"), OOF ΔRR (" + NUM + r")(?:, смена топ-1 ("
                    + NUM + r"))?")
BC_M1_ROW = re.compile(r"^\|\s*([a-z]+_[a-z]+)\s*\|\s*(\d+)\s*\|\s*(" + NUM + r")\s*\|\s*(" + NUM + r")\s*\|\s*(" + NUM
                       + r")\s*\|\s*\[(" + NUM + r"),\s*(" + NUM + r")\]\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|")
OOF_COLS = ["gain", "gain_max", "delta", "tau", "fix", "brk", "precision", "top1_rate", "swaps"]
M1_COLS = ["n", "mrr0", "mrr1", "delta", "ci_lo", "ci_hi", "fix", "brk", "precision", "top1_rate", "swaps", "ece"]


def parse_bc_log(lines: list[str]) -> dict:
    """Лог bc-train/bc-eval → {'oof': {вариант: {...}}, 'selected': {...}, 'm1': {сплит_режим: {...}}, 'verdict': str}."""
    out = {"oof": {}, "selected": {}, "m1": {}, "verdict": None}
    for raw in lines:
        ln = raw.strip()
        if m := BC_SEL.search(ln):
            out["selected"] = {"core": m[1], "model_kind": m[2], "delta": _num(m[3]), "tau": _num(m[4]),
                               "gain": _num(m[5]), **({"top1_rate": _num(m[6])} if m[6] else {})}
        elif m := BC_OOF.search(ln):
            name = "prov" if m[1] == "провенанс" else m[1]
            vals = dict(zip(["gain", "gain_max", "delta", "tau", "fix", "brk", "top1_rate"], m.groups()[1:]))
            out["oof"][name] = {k: _num(v) for k, v in vals.items() if v is not None}
        elif m := BC_M1_ROW.search(ln):
            out["m1"][m[1]] = dict(zip(["n", "mrr0", "mrr1", "delta", "ci_lo", "ci_hi", "fix", "brk"],
                                       map(_num, m.groups()[1:])))
        elif m := re.match(r"M1:\s*(\S+)", ln):
            out["verdict"] = m[1]
    return out


def _flat_ci(r: dict) -> dict:
    r = dict(r)
    ci = r.pop("ci", None)
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        r["ci_lo"], r["ci_hi"] = ci
    return r


def bc_specs(d: Path, tags: list[str] = ()) -> list[dict]:
    d = Path(d)
    rdir = next((p for p in (d / "art" / "results", d / "results", d) if p.is_dir() and any(p.glob("bc_*_*.json"))), d)
    logs = sorted(d.glob("*.log"))
    log = parse_bc_log([ln for p in logs for ln in read_log(p)])
    cores = sorted({p.stem.split("_", 2)[2] for p in rdir.glob("bc_eval_*.json")}
                   | {p.stem.split("_", 2)[2] for p in rdir.glob("bc_train_*.json")})
    if not cores and log["selected"].get("core"):
        cores = [log["selected"]["core"]]
    specs = []
    for core in cores:
        tr = load_json(rdir / f"bc_train_{core}.json") or {}
        ev = load_json(rdir / f"bc_eval_{core}.json") or {}
        from_log = log["selected"].get("core") in (None, core)  # лог одного кернела — к его ядру
        oof = {}
        for c in tr.get("candidates") or []:
            if isinstance(c, dict) and c.get("name"):
                oof[c["name"]] = c
        for k in ("clogit", "prov"):
            if isinstance(tr.get(k), dict):
                oof[k] = tr[k]
        if from_log:
            for k, v in log["oof"].items():
                oof.setdefault(k, v)
        sel = tr.get("oof") if isinstance(tr.get("oof"), dict) else (log["selected"] if from_log else {})
        if sel:
            oof["selected"] = sel
        s = {k: tr[k] for k in ("model_kind", "features_set", "l2", "delta", "tau", "top1_rate_oof", "seed_spread",
                                "n_rows", "base", "tag", "bc_tag", "seconds") if _scalar(tr.get(k))}
        for name, r in oof.items():
            s.update({f"oof/{_key(name)}/{k}": r[k] for k in OOF_COLS if _scalar(r.get(k))})
        m1 = {k: _flat_ci(v) for k, v in (ev.get("scenarios") or {}).items() if isinstance(v, dict)}
        if not m1 and from_log:
            m1 = log["m1"]
        for sm, r in m1.items():
            s.update({f"m1/{sm}/{k}": r[k] for k in M1_COLS if _scalar(r.get(k))})
        for st, r in (ev.get("strata") or {}).items():
            if isinstance(r, dict):
                r = _flat_ci(r)
                s.update({f"strata/{_key(st)}/{k}": r[k] for k in ("n", "delta", "ci_lo", "ci_hi", "fix", "brk",
                                                                    "precision") if _scalar(r.get(k))})
        cal = _flat_ci({k: v for k, v in (ev.get("calib") or {}).items() if k in ("delta", "ci")})
        s.update({f"calib/{k}": v for k, v in cal.items() if _scalar(v)})
        s.update({f"criteria/{_key(k)}": v for k, v in (ev.get("criteria") or {}).items() if _scalar(v)})
        s.update({f"flip/{k}": v for k, v in (ev.get("flip") or {}).items() if _scalar(v)})
        for k in ("top1_rate_valid", "m1_go", "n_valid_configs", "model_kind", "delta", "tau"):
            if _scalar(ev.get(k)):
                s[k if k not in ("delta", "tau") else f"eval_{k}"] = ev[k]
        verdict = ev.get("m1_verdict") or (log["verdict"] if from_log else None)
        if verdict:
            s["m1_verdict"] = verdict
        tables, bars = {}, []
        if oof:
            tables["oof_variants"] = (["variant", *OOF_COLS], [[n, *[r.get(k) for k in OOF_COLS]] for n, r in oof.items()])
            bars.append(("oof_variants", "variant", "gain", f"{core}: OOF ΔRR по вариантам"))
        if m1:
            tables["m1"] = (["split_mode", *M1_COLS], [[sm, *[r.get(k) for k in M1_COLS]] for sm, r in m1.items()])
            bars.append(("m1", "split_mode", "delta", f"{core}: M1 Δ MRR (+BC − база) по сплитам"))
        if ev.get("criteria"):
            tables["criteria"] = (["criterion", "ok"], [[k, None if v is None else str(v)] for k, v in ev["criteria"].items()])
        cfg = {"source": "backfill", "dir": d.name, "core": core, "kernel": logs[0].stem if logs else None,
               **{k: tr.get(k, ev.get(k)) for k in ("bc", "bc_tag", "build_id", "base", "tag", "model_kind",
                                                     "features_set", "l2", "delta", "tau", "rho_e") if
                  _scalar(tr.get(k, ev.get(k)))}}
        specs.append(_spec(core, "blockgate", ["blockgate", "bc", "backfill", *tags], cfg, s, tables=tables, bars=bars))
    return specs


# ---------- разбор ошибок псевдотеста ----------

PSEUDO_COLS = {"n": "n", "доля": "share", "MRR-вклад": "mrr_contrib", "потеря": "loss", "доля потери": "loss_share",
               "ср. RR в классе": "rr_mean", "MRR": "mrr", "Δ к текущему": "delta", "потеря всего": "loss"}


def _pseudo_name(arg: str) -> tuple[str | None, Path]:
    """'имя=путь' или 'путь' → (имя | None, путь)."""
    if "=" in arg and not Path(arg).exists():
        n, p = arg.split("=", 1)
        return n, Path(p)
    return None, Path(arg)


def pseudo_spec(path: Path, name: str | None = None, tags: list[str] = ()) -> dict | None:
    path = Path(path)
    d = load_json(path)
    if not isinstance(d, dict):
        return None
    name = name or (path.parent.name if path.stem in ("decomp", "decomposition") else path.stem)
    s = {k: d[k] for k in ("mrr_official", "mrr_control_official", "n") if _scalar(d.get(k))}
    tabs = d.get("tables") if isinstance(d.get("tables"), dict) else {}

    def rows(key):
        return [r for r in tabs.get(key) or [] if isinstance(r, dict)]

    for r in rows("classes"):
        c = r.get("класс", r.get("class"))
        s.update({f"cls/{_key(c)}/{PSEUDO_COLS.get(k, _key(k))}": v for k, v in r.items()
                  if k not in ("класс", "class") and _scalar(v)})
    for r in rows("oracles"):
        o = r.get("оракул", r.get("oracle"))
        for k in ("MRR", "Δ к текущему"):
            if _scalar(r.get(k)):
                s[f"oracle/{_key(o)}/{PSEUDO_COLS[k]}"] = r[k]
    for r in rows("by_contributor"):
        c = r.get("contributor")
        s.update({f"contrib/{_key(c)}/{PSEUDO_COLS[k]}": r[k] for k in ("n", "MRR", "потеря всего") if _scalar(r.get(k))})
    mols = [m for m in d.get("molecules") or [] if isinstance(m, dict)]
    if mols and "cls" in mols[0]:
        for c in sorted({m.get("cls") for m in mols} - {None}):
            s.setdefault(f"cls/{_key(c)}/n", sum(m.get("cls") == c for m in mols))
    tables = {}
    for k, rs in tabs.items():
        rs = [r for r in rs if isinstance(r, dict)] if isinstance(rs, list) else []
        if rs:
            cols = list(dict.fromkeys(c for r in rs for c in r))
            tables[k] = (cols, [[r.get(c) if r.get(c) is None or _scalar(r.get(c)) else str(r.get(c)) for c in cols]
                                for r in rs])
    bars = [(k, x, y, t) for k, x, y, t in (("classes", "класс", "потеря", f"{name}: потеря MRR по классам"),
                                            ("oracles", "оракул", "Δ к текущему", f"{name}: оракулы, Δ MRR"))
            if k in tables and x in tables[k][0] and y in tables[k][0]]
    cfg = {"source": "backfill", "file": str(path), "name": name}
    return _spec(name, "pseudo", ["pseudo", "backfill", *tags], cfg, s, tables=tables, bars=bars)


# ---------- лидерборд: сабмиты команды ----------

LB_COLS = ["date", "submitted_by", "description", "public_score", "private_score", "status", "kernel_url", "ref", "day",
           "best_so_far"]


def fetch_submissions(competition: str = COMPETITION, page_size: int = 100) -> list[dict]:
    """Все сабмиты команды (Kaggle API, постранично по next_page_token) → список dict (camelCase, как ApiSubmission.to_dict)."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    try:
        from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest
    except ImportError:  # старый клиент: одна страница competition_submissions
        return [s.to_dict() if hasattr(s, "to_dict") else dict(vars(s))
                for s in api.competition_submissions(competition, page_size=page_size) or [] if s]
    out, token = [], ""
    with api.build_kaggle_client() as k:
        for _ in range(1000):
            r = ApiListSubmissionsRequest()
            r.competition_name, r.page_size, r.page_token = competition, page_size, token
            resp = k.competitions.competition_api_client.list_submissions(r)
            out += [s.to_dict() for s in resp.submissions or [] if s]
            token = resp.next_page_token
            if not token:
                break
    return out


def _score(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _date(v) -> datetime | None:
    if isinstance(v, datetime):
        return v if v.tzinfo else v.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def lb_rows(subs: list[dict]) -> list[dict]:
    """Сабмиты → строки таблицы по времени: дубли по ref схлопнуты, public_score число или None, day — сутки от первого
    сабмита, best_so_far — лучший public на момент сабмита (только у оценённых), kernel_url — полный адрес."""
    def g(s, *ks):
        return next((s[k] for k in ks if s.get(k) not in (None, "")), None)
    uniq = {}
    for s in subs:
        if not isinstance(s, dict):
            continue
        ref = g(s, "ref")
        uniq[ref if ref is not None else (g(s, "date"), g(s, "description"), g(s, "url"))] = s
    rows = []
    for s in uniq.values():
        dt = _date(g(s, "date"))
        url = g(s, "url") or ""
        rows.append({"_dt": dt, "date": dt.strftime("%Y-%m-%d %H:%M") if dt else str(g(s, "date")),
                     "submitted_by": g(s, "submittedBy", "submitted_by", "submittedByRef", "submitted_by_ref"),
                     "description": g(s, "description") or "", "public_score": _score(g(s, "publicScore", "public_score")),
                     "private_score": _score(g(s, "privateScore", "private_score")),
                     "status": str(g(s, "status") or "").replace("SUBMISSION_STATUS_", ""),
                     "kernel_url": ("https://www.kaggle.com" + url) if url.startswith("/") else url, "ref": g(s, "ref")})
    rows.sort(key=lambda r: (r["_dt"] is None, r["_dt"] or datetime.min.replace(tzinfo=timezone.utc), str(r["ref"])))
    t0 = next((r["_dt"] for r in rows if r["_dt"]), None)
    best = None
    for r in rows:
        dt = r.pop("_dt")
        r["day"] = round((dt - t0).total_seconds() / 86400, 4) if dt and t0 else None
        if r["public_score"] is not None:
            best = r["public_score"] if best is None else max(best, r["public_score"])
            r["best_so_far"] = best
        else:
            r["best_so_far"] = None
    return rows


def lb_spec(rows: list[dict], last_idx: int = -1, tags: list[str] = ()) -> dict:
    """Прогон lb-history: таблица-артефакт lb_submissions (все сабмиты), история public_score по дням (только оценённые
    сабмиты с индексом > last_idx — при продолжении прогона уже залитые точки не дублируются), график по времени."""
    data = [[r[c] for c in LB_COLS] for r in rows]
    scored = [r for r in rows if r["public_score"] is not None and r["day"] is not None]
    hist = [{"lb/idx": i, "lb/day": r["day"], "lb/public_score": r["public_score"], "lb/best_so_far": r["best_so_far"]}
            for i, r in enumerate(scored) if i > last_idx]
    s = {"lb/n_submissions": len(rows), "lb/n_scored": len(scored)}
    if scored:
        b = max(scored, key=lambda r: r["public_score"])
        s.update({"lb/best_public": b["public_score"], "lb/best_description": b["description"],
                  "lb/best_by": b["submitted_by"] or "", "lb/best_date": b["date"], "lb/last_date": rows[-1]["date"],
                  "lb/idx": len(scored) - 1})
    for u in sorted({r["submitted_by"] for r in rows if r["submitted_by"]}):
        mine = [r["public_score"] for r in rows if r["submitted_by"] == u and r["public_score"] is not None]
        s[f"lb/by/{_key(u)}/n"] = sum(r["submitted_by"] == u for r in rows)
        if mine:
            s[f"lb/by/{_key(u)}/best"] = max(mine)
    meta = {"n": len(rows), "n_scored": len(scored), "best_public": s.get("lb/best_public"), "competition": COMPETITION}
    line = ([r["day"] for r in scored], [r["public_score"] for r in scored], [r["best_so_far"] for r in scored])
    return _spec("lb-history", "lb", ["lb", "backfill", *tags], {"source": "kaggle_api", "competition": COMPETITION},
                 s, hist, {"lb/submissions": (LB_COLS, data)}, id="lb-history", resume="allow",
                 define=[("lb/public_score", "lb/day"), ("lb/best_so_far", "lb/day")], line=line,
                 artifacts=[("lb_submissions", "dataset", "lb_submissions", (LB_COLS, data), meta)])


# ---------- выгрузка в W&B ----------

class Uploader:
    """Выгрузка описаний прогонов: детерминированный id, пропуск уже залитых, локальные файлы прогона удаляются."""

    def __init__(self, project: str, entity: str | None = None, mode: str = "online", force: bool = False,
                 dry_run: bool = False, keep_files: bool = False):
        self.project, self.mode, self.force, self.dry_run, self.keep_files = project, mode, force, dry_run, keep_files
        self.entity = entity
        self.urls: list[tuple[str, str, str]] = []  # (группа, имя, url | статус)
        self._api = None
        self._tmp = None
        self.dir = os.environ.get("WANDB_DIR")

    @property
    def api(self):
        if self._api is None:
            import wandb
            self._api = wandb.Api()
            self.entity = self.entity or self._api.default_entity
        return self._api

    def existing(self, rid: str):
        """Прогон W&B с этим id или None (офлайн/сухой прогон — всегда None)."""
        if self.dry_run or self.mode == "offline":
            return None
        try:
            return self.api.run(f"{self.entity}/{self.project}/{rid}")
        except Exception:  # noqa: BLE001 — 404 у wandb.Api бывает разных классов
            return None

    def _dir(self) -> str:
        if self.dir is None:
            self._tmp = tempfile.mkdtemp(prefix="wandb_backfill_")
            self.dir = self._tmp
        return self.dir

    def upload(self, spec: dict) -> str | None:
        rid = spec.get("id") or run_id(spec["group"], spec["name"])
        resume = spec.get("resume")
        hist = spec["history"]
        n_hist = len(hist)
        if self.dry_run:
            print(f"  [dry-run] {spec['group']}/{spec['name']} (id {rid}): {n_hist} шагов истории, "
                  f"{len(spec['summary'])} итоговых метрик, таблицы {list(spec['tables'])}", flush=True)
            self.urls.append((spec["group"], spec["name"], "dry-run"))
            return None
        if resume != "allow":
            old = self.existing(rid)
            if old is not None and not self.force:
                print(f"  {spec['group']}/{spec['name']}: уже в W&B — пропуск (--force: залить заново) {old.url}",
                      flush=True)
                self.urls.append((spec["group"], spec["name"], f"{old.url} (был)"))
                return old.url
            if old is not None:
                rid = f"{rid[:55]}-{uuid.uuid4().hex[:8]}"
        import wandb
        settings = wandb.Settings(console="off", silent=True, disable_code=True, disable_git=True,
                                  disable_job_creation=True, x_disable_stats=True)
        kw = {"resume": resume or "never"} if self.mode != "offline" else {}
        run = wandb.init(project=self.project, entity=self.entity, id=rid, name=spec["name"], group=spec["group"],
                         tags=list(dict.fromkeys(spec["tags"])), config=spec["config"], mode=self.mode, dir=self._dir(),
                         settings=settings, **kw)
        for metric, step_metric in spec.get("define") or []:
            run.define_metric(step_metric)
            run.define_metric(metric, step_metric=step_metric)
        extra, tabs = {}, {}
        for key, (cols, rows) in spec["tables"].items():
            tabs[key] = wandb.Table(columns=cols, data=rows, allow_mixed_types=True)
            extra[key if "/" in key else f"tables/{key}"] = tabs[key]
        for key, x, y, title in spec["bars"]:
            if key in tabs:
                extra[f"charts/{_key(key)}_{_key(y)}"] = wandb.plot.bar(tabs[key], x, y, title=title)
        if spec.get("line"):
            xs, ys, best = spec["line"]
            if xs:
                extra["charts/public_score_by_day"] = wandb.plot.line_series(
                    xs=xs, ys=[ys, best], keys=["public_score", "best_so_far"], title="LB: public score по времени",
                    xname="день от первого сабмита")
        if isinstance(hist, dict):  # явные шаги: таблицы и графики — на последнем шаге истории
            steps = sorted(hist)
            for st in steps[:-1]:
                run.log(_clean(hist[st]), step=st)
            last = {**(_clean(hist[steps[-1]]) if steps else {}), **extra}
            if last:
                run.log(last, step=steps[-1] if steps else 0)
        else:  # шаги W&B по порядку (продолжение прогона): ось — step_metric из define
            for rec in hist:
                run.log(_clean(rec))
            if extra:
                run.log(extra)
        for name, typ, key, (cols, rows), meta in spec.get("artifacts") or []:
            art = wandb.Artifact(name, type=typ, metadata=meta)
            art.add(wandb.Table(columns=cols, data=rows, allow_mixed_types=True), key)
            run.log_artifact(art)
        for k, v in spec["summary"].items():
            if v is not None and _scalar(v):
                run.summary[k] = v
        url = run.url if self.mode != "offline" else str(Path(run.dir).parent)
        rdir = Path(run.dir).parent
        run.finish()
        if self.mode != "offline" and not self.keep_files:
            shutil.rmtree(rdir, ignore_errors=True)
        print(f"  {spec['group']}/{spec['name']}: {n_hist} шагов, {len(spec['summary'])} метрик → {url}", flush=True)
        self.urls.append((spec["group"], spec["name"], url))
        return url

    def close(self) -> None:
        if self._tmp and not self.keep_files:
            shutil.rmtree(self._tmp, ignore_errors=True)


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default="casmi26")
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    ap.add_argument("--mode", default=os.environ.get("WANDB_MODE", "online"), choices=["online", "offline"])
    ap.add_argument("--msnet", nargs="*", default=[], help="каталоги заданий MSNet с history_f*.json")
    ap.add_argument("--ltr", nargs="*", default=[], help="results/<model>[_subset].json от ltr.py evaluate")
    ap.add_argument("--e1fpnet", nargs="*", default=[], help="каталоги вывода кернелов casmi-e1fpnet-*")
    ap.add_argument("--pvfp", nargs="*", default=[], help="каталоги вывода casmi-pvfp-train")
    ap.add_argument("--bc", nargs="*", default=[], help="каталоги вывода кернелов блок-гейта (art/results/bc_*.json + лог)")
    ap.add_argument("--pseudo", nargs="*", default=[], help="[имя=]json разбора ошибок псевдотеста")
    ap.add_argument("--lb", action="store_true", help="сабмиты команды из Kaggle API → lb-history")
    ap.add_argument("--competition", default=COMPETITION)
    ap.add_argument("--tag", nargs="*", default=[], help="доп. теги прогонов")
    ap.add_argument("--force", action="store_true", help="заливать и уже залитые (новым прогоном)")
    ap.add_argument("--dry-run", action="store_true", help="только разобрать источники и показать, что ушло бы в W&B")
    ap.add_argument("--keep-files", action="store_true", help="не удалять локальные файлы прогонов")
    args = ap.parse_args()
    os.environ["WANDB_MODE"] = args.mode  # tracking.init (--msnet/--ltr) читает режим из окружения
    for d in map(Path, args.msnet):
        for h in sorted(d.glob("history_f*.json")):
            hist = json.loads(h.read_text())
            fold = h.stem.split("_f")[-1]
            run = tracking.init(args.project, f"{d.name}_f{fold}", {"source": "backfill", "dir": d.name, "fold": int(fold)},
                                group=d.name, tags=["msnet", f"fold{fold}", "backfill", *args.tag])
            for e in hist:
                run.log({f"val/{k}": v for k, v in e.items()}, step=int(e.get("step", e.get("epoch", 0))))
            sel = "hard_iso_mrr_emb" if "hard_iso_mrr_emb" in hist[0] else "iso_mrr_emb"
            best = max(hist, key=lambda e: e.get(sel, 0))
            run.summary({f"best_{sel}": best[sel], "best_epoch": best["epoch"], "epochs": len(hist)})
            run.finish()
            print(f"MSNet {d.name} f{fold}: {len(hist)} эпох", flush=True)
    for p in map(Path, args.ltr):
        summary = json.loads(p.read_text())
        name = p.stem
        run = tracking.init(args.project, name, {"source": "backfill", "model": summary.get("name"), "tag": summary.get("tag"),
                                                  "base": (summary.get("vs_base") or {}).get("base")},
                            group="ltr", tags=["ltr", "backfill", *args.tag])
        run.summary(flatten_ltr(summary))
        run.finish()
        print(f"LTR {name}: {len(flatten_ltr(summary))} метрик", flush=True)

    up = Uploader(args.project, args.entity, args.mode, args.force, args.dry_run, args.keep_files)
    try:
        specs = []
        for src, fn in (("e1fpnet", e1_specs), ("pvfp", pvfp_specs), ("bc", bc_specs)):
            for d in map(Path, getattr(args, src)):
                got = fn(d, args.tag) if d.is_dir() else []
                print(f"{src} {d}: прогонов {len(got)}" + ("" if d.is_dir() else " (нет каталога)"), flush=True)
                specs += got
        for a in args.pseudo:
            name, p = _pseudo_name(a)
            sp = pseudo_spec(p, name, args.tag)
            print(f"pseudo {p}: {'прогон ' + sp['name'] if sp else 'нет данных'}", flush=True)
            specs += [sp] if sp else []
        if args.lb:
            rows = lb_rows(fetch_submissions(args.competition))
            old = up.existing("lb-history")
            last = old.summary.get("lb/idx", -1) if old is not None else -1
            last = int(last) if isinstance(last, (int, float)) else -1
            print(f"lb: сабмитов {len(rows)}, оценённых {sum(r['public_score'] is not None for r in rows)}, "
                  f"в истории W&B уже {last + 1}", flush=True)
            specs.append(lb_spec(rows, last, args.tag))
        for sp in specs:
            up.upload(sp)
    finally:
        up.close()
    if up.urls:
        print("\nПрогоны W&B:")
        for g, n, u in up.urls:
            print(f"  {g:<18} {n:<28} {u}")


if __name__ == "__main__":
    main()
