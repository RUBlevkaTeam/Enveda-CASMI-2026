"""Самопроверка L4 пакета icr (src/casmi/icr/selfcheck.py; docs/icr-design.md §3.5, §6).

Всё — в подпроцессе с -B: вендор и замены ставятся в sys.modules только там. Пакет icr грузится по пути под
приватным именем _icr_pkg ровно так, как в вызове из докстринга selfcheck (код вызова берётся из самого докстринга,
устройство — 'cpu'); tests/fixtures/icr_einops — в PYTHONPATH подпроцесса (плейсхолдер einops только для тестов), PL —
заглушка (stub_pl по умолчанию).

- CPU-прогон: ok, все десять проверок ok, на CPU ни одна строка таблицы §6.8 не пропущена;
- внесённые расхождения (GGC +1e-3, pack с инверсией bool, softmax ×1.001) дают ok False ровно в своих проверках и без
  исключения; сбой построения замен, неизвестное устройство и cuda без CUDA — тоже без исключения;
- после selfcheck состояние torch прежнее (детерминизм, grad, CPU-генератор);
- импорт модуля не тянет torch.
CUDA-прогон (selfcheck('cuda')) — только на Kaggle, в replay-кернеле.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ICR = ROOT / "src" / "casmi" / "icr"
EINOPS_FIXTURE = ROOT / "tests" / "fixtures" / "icr_einops"
CHECKS = ["device", "vendor", "ggc_oracle", "ggc_edgeless", "pack_oracle", "scatter_ref", "dgl_ref", "device_rules",
          "determinism", "raise_rows"]
LOAD = r'''
import importlib.util, json, sys
ICR_DIR = sys.argv[1]
spec = importlib.util.spec_from_file_location('_icr_pkg', ICR_DIR + '/__init__.py',
                                              submodule_search_locations=[ICR_DIR])
sys.modules['_icr_pkg'] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules['_icr_pkg'])
'''


def run_py(code, *args, cwd):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE")}
    env["PYTHONPATH"] = str(EINOPS_FIXTURE)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([sys.executable, "-B", "-c", code, *map(str, args)], capture_output=True, text=True, env=env,
                       cwd=cwd, timeout=900)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-4000:])
    return r.stdout


def documented_call():
    """Код вызова из докстринга модуля selfcheck: блок с отступом 4 пробела после строки «Вызов в replay-кернеле»."""
    doc = ast.get_docstring(ast.parse((ICR / "selfcheck.py").read_text(encoding="utf-8")))
    lines = doc.splitlines()
    start = next(i for i, s in enumerate(lines) if s.startswith("Вызов в replay-кернеле"))
    block, inside = [], False
    for s in lines[start + 1:]:
        if s.startswith("    "):
            inside = True
            block.append(s[4:])
        elif inside:
            break
    return "\n".join(block)


def test_documented_call_text():
    code = documented_call()
    assert "spec_from_file_location('_icr_pkg', ICR_DIR + '/__init__.py'" in code
    assert "submodule_search_locations=[ICR_DIR]" in code and "from _icr_pkg.selfcheck import selfcheck" in code
    assert "res = selfcheck('cuda')" in code and "assert res['ok']" in code
    compile(code, "selfcheck-call", "exec")


def test_documented_call_on_cpu_is_ok(tmp_path):
    """Вызов из докстринга (ICR_DIR — src/casmi/icr, устройство 'cpu'): результат {'ok', 'device', 'checks'}, все
    десять проверок ok, оракулы побитные, на CPU ни одна строка §6.8 не пропущена; состояние torch восстановлено."""
    code = documented_call().replace("'/tmp/icr_pkg/icr'", repr(str(ICR))).replace("selfcheck('cuda')",
                                                                                  "selfcheck('cpu')")
    assert repr(str(ICR)) in code and "selfcheck('cpu')" in code
    probe = r'''
import torch
before = (torch.are_deterministic_algorithms_enabled(), torch.is_grad_enabled(), torch.get_rng_state().sum().item())
''' + code + r'''
after = (torch.are_deterministic_algorithms_enabled(), torch.is_grad_enabled(), torch.get_rng_state().sum().item())
print(json.dumps({'state_same': before == after, 'modules': sorted(k for k in ('dgl', 'torch_scatter', 'ms_pred')
                                                                  if k in sys.modules)}))
'''
    out = run_py(probe, cwd=tmp_path)
    tail = json.loads(out.strip().splitlines()[-1])
    res = json.loads(out[out.index("{"):out.rindex("\n{")])
    assert set(res) == {"ok", "device", "checks"} and res["device"] == "cpu"
    assert list(res["checks"]) == CHECKS
    assert all(set(c) == {"ok", "detail"} and isinstance(c["detail"], str) for c in res["checks"].values())
    assert res["ok"] is True, {k: v["detail"] for k, v in res["checks"].items() if not v["ok"]}
    det = {k: v["detail"] for k, v in res["checks"].items()}
    assert det["ggc_oracle"].startswith("60/60 побитно") and det["pack_oracle"].startswith("150/150 побитно")
    assert "пропущены" not in det["raise_rows"] and det["raise_rows"].endswith("строк на cpu")
    assert "stub_pl=True" in det["vendor"] and "patches.install не вызывался" in det["vendor"]
    assert tail == {"state_same": True, "modules": ["dgl", "ms_pred", "torch_scatter"]}


PLANTED = LOAD + r'''
import torch
import _icr_pkg.dglsub as D
import _icr_pkg.patches as P
import _icr_pkg.tscatter as T
from _icr_pkg.selfcheck import selfcheck
res = {}
ggc, pack, soft = P.ggc_forward, P.pack_padded_tensor, T.scatter_softmax
P.ggc_forward = lambda self, graph, feat, etypes=None: ggc(self, graph, feat, etypes) + 1e-3
P.pack_padded_tensor = lambda input, lengths: (~pack(input, lengths) if input.dtype == torch.bool
                                               else pack(input, lengths))
T.scatter_softmax = lambda *a, **k: soft(*a, **k) * 1.001
res['planted'] = selfcheck('cpu')
P.ggc_forward, P.pack_padded_tensor, T.scatter_softmax = ggc, pack, soft
res['clean'] = selfcheck('cpu')


def boom():
    raise RuntimeError('planted: build')
build, D.build = D.build, boom
res['broken_build'] = selfcheck('cpu')
D.build = build
res['bad_device'] = selfcheck('nope')
res['cuda'] = selfcheck('cuda') if not torch.cuda.is_available() else None
print(json.dumps(res))
'''


def test_planted_mismatches_and_failures_never_raise(tmp_path):
    """Внесённые расхождения: GGC (+1e-3) → ggc_oracle и ggc_edgeless; pack (инверсия bool) → pack_oracle; softmax
    (×1.001) → scatter_ref; остальные проверки ok, ok False, исключения нет. После снятия — снова ok. Сбой
    dglsub.build, неизвестное устройство, cuda без CUDA → ok False с причиной, без исключения."""
    got = json.loads(run_py(PLANTED, ICR, cwd=tmp_path).strip().splitlines()[-1])
    planted = got["planted"]
    failed = sorted(k for k, v in planted["checks"].items() if not v["ok"])
    assert planted["ok"] is False and failed == ["ggc_edgeless", "ggc_oracle", "pack_oracle", "scatter_ref"]
    assert "scatter_softmax" in planted["checks"]["scatter_ref"]["detail"]
    assert planted["checks"]["vendor"]["detail"].startswith("загружен из ")
    assert got["clean"]["ok"] is True and got["clean"]["checks"]["vendor"]["detail"].startswith("уже загружен")
    broken = got["broken_build"]
    assert broken["ok"] is False and list(broken["checks"]) == CHECKS
    assert "planted: build" in broken["checks"]["device"]["detail"]
    assert all(not v["ok"] and "не выполнялась" in v["detail"] for k, v in broken["checks"].items() if k != "device")
    bad = got["bad_device"]
    assert bad["ok"] is False and bad["device"] == "nope" and "исключение" in bad["checks"]["device"]["detail"]
    if got["cuda"] is not None:
        assert got["cuda"]["ok"] is False and "CUDA недоступна" in got["cuda"]["checks"]["device"]["detail"]


def test_indexed_device_string_is_ok(tmp_path):
    """Регрессия selfcheck('cuda'): torch.device('cuda') != cuda:0, а тензоры и графы сообщают cuda:0, поэтому сравнения
    устройства в scatter_ref, dgl_ref, device_rules и raise_rows (G8) ложно падали на любом GPU. На CPU тот же механизм —
    строка 'cpu:0' (тензоры сообщают cpu): selfcheck сравнивает с каноничным устройством реального тензора → ok."""
    code = LOAD + r'''
from _icr_pkg.selfcheck import selfcheck
res = selfcheck('cpu:0')
print(json.dumps({'ok': res['ok'], 'device': res['device'], 'rows': res['checks']['raise_rows']['detail'],
                  'failed': {k: v['detail'] for k, v in res['checks'].items() if not v['ok']}}))
'''
    got = json.loads(run_py(code, ICR, cwd=tmp_path).strip().splitlines()[-1])
    assert got["failed"] == {} and got["ok"] is True and got["device"] == "cpu:0"
    assert got["rows"].endswith("строк на cpu") and "пропущены" not in got["rows"]


def test_import_is_torch_free(tmp_path):
    code = LOAD + r'''
import _icr_pkg.selfcheck as S
print(json.dumps({'torch': 'torch' in sys.modules, 'callable': callable(S.selfcheck), 'checks': list(S.CHECKS)}))
'''
    got = json.loads(run_py(code, ICR, cwd=tmp_path).strip().splitlines()[-1])
    assert got == {"torch": False, "callable": True, "checks": CHECKS}


@pytest.mark.parametrize("name", ["test_icr_dgl.py", "test_icr_scatter.py"])
def test_cuda_skips_point_at_selfcheck(name):
    """CUDA-случаи тестов L0 / L1 локально пропускаются, и причина пропуска называет selfcheck('cuda')."""
    text = (ROOT / "tests" / name).read_text(encoding="utf-8")
    reasons = [ln for ln in text.splitlines() if "нет CUDA" in ln]
    assert reasons and all("selfcheck('cuda')" in ln for ln in reasons)
