"""c12-R kernel driver (docs/c12r-runbook.md §1.2, §1.4, §3.0). Embedded into every run.py by
scripts/prepare_kaggle_c12r.py; stdlib only at module level (numpy / pandas / torch are imported inside functions).

  versions -> inputs (find_root) -> [RDKit wheel] -> pins (K0 snapshot + upstream run_id / status / sha256)
  -> layout of R = /tmp/c12r/R (copies, links, byte patches) -> kernel steps (subprocesses, explicit env, timeouts,
  logs in out/logs) -> out/gates.json + out/manifest.json (run_id, sha256 of every output file).

Every exception is caught: "C12R ERROR" + traceback, gates.status = "ERROR", exit code 0 (the output is kept, and no
downstream kernel accepts it). Paths can be overridden for local tests with C12R_OUT / C12R_R / C12R_INPUT.
"""
from __future__ import annotations

import fnmatch
import glob
import hashlib
import importlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid

OUT = os.environ.get("C12R_OUT", "/kaggle/working/out")
R = os.environ.get("C12R_R", "/tmp/c12r/R")
INPUT = os.environ.get("C12R_INPUT", "/kaggle/input")
T0 = time.time()
RDKIT_VERSION = "2026.03.3"
# Kaggle stops a session at 12 h and then keeps no gates.json / manifest.json: every step timeout is capped so that the
# last step ends by BUDGET_S after the start (the remaining ~18 min cover copies, hashing and the output upload).
BUDGET_S = float(os.environ.get("C12R_BUDGET_S", 11.7 * 3600))
# Kaggle has kept at most ~500 output files per notebook version (never tested above 412 here, k0): a kernel that writes
# many small files packs them (featlib.pack_feats); finish() notes any output above this count (review 28.10)
OUT_FILES_WARN = 450
CPU_FLAGS = ("avx", "avx2", "fma", "avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni", "avx512_bf16",
             "amx_tile", "amx_bf16")


def log(*a):
    print(f"[c12r {time.time() - T0:7.0f}s]", *a, flush=True)


class C12RFail(Exception):
    """A gate / pin / input failure that stops the kernel (status FAIL, not ERROR)."""


# ------------------------------------------------------------------------------------------------ hashing / files
_SHA_CACHE: dict = {}


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    rp = os.path.realpath(path)
    st = os.stat(rp)
    key = (rp, st.st_size, st.st_mtime_ns)
    if key in _SHA_CACHE:
        return _SHA_CACHE[key]
    h = hashlib.sha256()
    with open(rp, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def copy_hashed(src: str, dst: str, chunk: int = 1 << 24) -> tuple[str, int]:
    """Copy src -> dst (a real file, never a link) hashing on the fly. -> (sha256, bytes)."""
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    h = hashlib.sha256(); n = 0
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        for b in iter(lambda: fi.read(chunk), b""):
            h.update(b); fo.write(b); n += len(b)
    st = os.stat(dst)
    _SHA_CACHE[(os.path.realpath(dst), st.st_size, st.st_mtime_ns)] = h.hexdigest()
    return h.hexdigest(), n


def copy_tree(src: str, dst: str, exclude=()) -> int:
    """Copy a directory tree as NEW writable files / dirs (shutil.copytree would copy the read-only modes of
    /kaggle/input, and the byte patches must write into the copies)."""
    n = 0
    for dp, dn, fn in os.walk(src):
        dn[:] = sorted(d for d in dn if not _match(d, exclude))
        tgt = os.path.join(dst, os.path.relpath(dp, src))
        os.makedirs(tgt, exist_ok=True)
        for f in sorted(fn):
            if not _match(f, exclude):
                shutil.copyfile(os.path.join(dp, f), os.path.join(tgt, f)); n += 1
    return n


def hash_tree(root: str, follow_links: bool = True) -> dict:
    """{rel: {sha256, bytes}} of every file under root (sorted walk)."""
    out = {}
    for dp, dn, fn in os.walk(root, followlinks=follow_links):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            if not os.path.isfile(p):
                continue
            out[os.path.relpath(p, root)] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    return out


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ run state
class Run:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.run_id = f"{uuid.uuid4()}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        self.gates: dict = {}
        self.status = None
        self.manifest = dict(run_id=self.run_id, kernel=cfg["kernel"], slug=cfg["slug"], user=cfg.get("user"),
                             started_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), builder=cfg.get("builder"),
                             draft=bool(cfg.get("draft")), inputs={}, upstream={}, layout=[], patches=[], steps=[],
                             versions={}, devices={}, deviations=cfg.get("deviations", []),
                             weights_only_false=cfg.get("weights_only_false", []), seeds=cfg.get("seeds", {}),
                             notes=[])

    def gate(self, name: str, ok: bool, **info) -> bool:
        self.gates[name] = dict(ok=bool(ok), **info)
        log(f"GATE {name}: {'PASS' if ok else 'FAIL'}", json.dumps(info, default=str, sort_keys=True)[:600])
        return bool(ok)

    def note(self, text: str) -> None:
        self.manifest["notes"].append(text)
        log("NOTE", text)


# ------------------------------------------------------------------------------------------------ environment
def _try_version(mod: str):
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "?")
    except Exception as e:                                   # noqa: BLE001 (a missing package is a fact to log)
        return f"n/a ({type(e).__name__})"


def versions() -> dict:
    v = dict(python=sys.version.split()[0], platform=platform.platform(), cpu_count=os.cpu_count())
    for m in ("numpy", "pandas", "pyarrow", "numba", "lightgbm", "torch", "rdkit", "sklearn"):
        v[m] = _try_version(m)
    try:
        import torch
        v["cuda"] = torch.version.cuda
        v["cuda_available"] = bool(torch.cuda.is_available())
        v["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as e:                                   # noqa: BLE001
        v["gpus"] = f"n/a ({type(e).__name__})"
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        v["nvidia_smi"] = r.stdout.strip().splitlines()
    except Exception as e:                                   # noqa: BLE001
        v["nvidia_smi"] = f"n/a ({type(e).__name__})"
    try:
        with open("/proc/meminfo") as f:
            mi = dict(ln.split(":", 1) for ln in f.read().splitlines() if ":" in ln)
        v["mem_total_gb"] = round(int(mi["MemTotal"].split()[0]) / 1e6, 1)
    except Exception:                                        # noqa: BLE001
        pass
    v.update(cpu_info())
    return v


def cpu_info() -> dict:
    """CPU model and its vector-ISA flags (/proc/cpuinfo): float results of CPU kernels (oneDNN / MKL GEMM, ATen
    reductions) depend on the ISA picked at run time (AVX2 / AVX-512), so a CPU product is recorded with its host type
    (k6 / k7, GV2_D of k7; review 28.10)."""
    try:
        with open("/proc/cpuinfo") as f:
            first = f.read().split("\n\n")[0]
        kv = dict((k.strip(), v.strip()) for k, _, v in (ln.partition(":") for ln in first.splitlines()) if k.strip())
        flags = set(kv.get("flags", "").split())
        return dict(cpu_model=kv.get("model name"), cpu_vendor=kv.get("vendor_id"),
                    cpu_flags=[f for f in CPU_FLAGS if f in flags])
    except Exception as e:                                   # noqa: BLE001
        return dict(cpu_model=f"n/a ({type(e).__name__})")


def find_root(kind: str, ref: str) -> str:
    """Mounted input root. kind: competition | dataset | kernel; ref: '<owner>/<slug>' (competition: '<slug>')."""
    owner, name = ref.split("/", 1) if "/" in ref else (None, ref)
    cands = {"competition": [f"{INPUT}/competitions/{name}", f"{INPUT}/{name}"],
             "dataset": [f"{INPUT}/datasets/{owner}/{name}", f"{INPUT}/{name}"],
             "kernel": [f"{INPUT}/notebooks/{owner}/{name}", f"{INPUT}/kernels/{owner}/{name}", f"{INPUT}/{name}"]}[kind]
    for c in cands:
        if os.path.isdir(c):
            return c
    for dp, dn, fn in os.walk(INPUT):
        dn.sort()
        if os.path.basename(dp).lower() == name.lower():
            return dp
        if dp[len(INPUT):].count(os.sep) >= 3:
            dn[:] = []
    raise C12RFail(f"INPUT FAIL: {kind} {ref} is not mounted under {INPUT}")


def install_rdkit(rdk_root: str) -> str:
    """RDKit 2026.03.3 wheel from metric/rdkit-2026-3-3-wheel (as scripts/prepare_kaggle_e2rows.py), assert version."""
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    r = subprocess.run([sys.executable, "-c", "import rdkit; print(rdkit.__version__)"], capture_output=True, text=True)
    if r.stdout.strip() != RDKIT_VERSION:
        whl = sorted(w for w in glob.glob(f"{rdk_root}/**/rdkit-2026.3.3-*.whl", recursive=True) if tag in w)
        if not whl:
            raise C12RFail(f"RDKIT FAIL: no rdkit 2026.3.3 {tag} wheel under {rdk_root}; image has {r.stdout.strip()!r}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", whl[0]], check=True)
        r = subprocess.run([sys.executable, "-c", "import rdkit; print(rdkit.__version__)"], capture_output=True,
                           text=True)
    got = r.stdout.strip()
    if got != RDKIT_VERSION:
        raise C12RFail(f"RDKIT FAIL: {got!r} != {RDKIT_VERSION} ({r.stderr[-300:]})")
    log("rdkit", got)
    return got


# ------------------------------------------------------------------------------------------------ pins (§1.2)
def _match(rel: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(rel, p) for p in patterns)


def verify_upstream(run: Run, name: str, spec: dict, root: str) -> dict:
    """Upstream kernel output: gates.json status in spec['accept'], manifest run_id = pin, sha256 of every pinned file
    that matches spec['consume'] = pin. -> {rel: sha} verified. Raises C12RFail ("UPSTREAM FAIL")."""
    pin = spec.get("pin")
    slug = spec["ref"]
    if not pin:
        raise C12RFail(f"UPSTREAM FAIL {slug}: no pin in scripts/c12r_pins.json (draft build; release the upstream "
                       f"output first)")
    gp, mp = os.path.join(root, "out", "gates.json"), os.path.join(root, "out", "manifest.json")
    if not (os.path.isfile(gp) and os.path.isfile(mp)):
        raise C12RFail(f"UPSTREAM FAIL {slug}: no out/gates.json or out/manifest.json under {root}")
    g, m = read_json(gp), read_json(mp)
    if g.get("status") not in spec.get("accept", ["PASS"]):
        raise C12RFail(f"UPSTREAM FAIL {slug}: status {g.get('status')!r} not in {spec.get('accept', ['PASS'])}")
    if m.get("run_id") != pin["run_id"] or g.get("run_id") != pin["run_id"]:
        raise C12RFail(f"UPSTREAM FAIL {slug}: run_id {m.get('run_id')!r} != pin {pin['run_id']!r}")
    files = {rel: sha for rel, sha in sorted(pin["files"].items()) if _match(rel, spec.get("consume", ["*"]))}
    if not files:
        raise C12RFail(f"UPSTREAM FAIL {slug}: no pinned file matches {spec.get('consume')}")
    t = time.time(); bad = []
    for rel, sha in files.items():
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            bad.append(f"{rel}: missing")
        elif sha256_file(p) != sha:
            bad.append(f"{rel}: sha256 != pin")
    if bad:
        raise C12RFail(f"UPSTREAM FAIL {slug}: {len(bad)} files: {bad[:8]}")
    log(f"UPSTREAM OK {name} {slug} v{pin.get('version')} run_id {pin['run_id']}: {len(files)} files, "
        f"{time.time() - t:.0f}s")
    run.manifest["upstream"][name] = dict(ref=slug, version=pin.get("version"), run_id=pin["run_id"],
                                          status=g.get("status"), n_files=len(files))
    return files


def open_inputs(run: Run) -> dict:
    """find_root for every input of the kernel; verify upstream kernels (pins). -> {name: root}."""
    roots = {}
    for name, spec in run.cfg["inputs"].items():
        roots[name] = find_root(spec["kind"], spec["ref"])
        run.manifest["inputs"][name] = dict(kind=spec["kind"], ref=spec["ref"], root=roots[name])
        log("input", name, spec["kind"], spec["ref"], "->", roots[name])
    for name, spec in run.cfg["inputs"].items():
        if spec["kind"] == "kernel" and spec.get("verify", True):
            verify_upstream(run, name, spec, roots[name])
    return roots


# ------------------------------------------------------------------------------------------------ layout (§1.4)
def _src(roots: dict, src) -> str:
    return os.path.join(roots[src[0]], src[1]) if src[1] else roots[src[0]]


def layout(run: Run, roots: dict, ops: list) -> None:
    """Apply layout ops (built by the builder) under R. Copies are real files (patchable); links point into inputs."""
    import c12r_patch
    os.makedirs(R, exist_ok=True)
    for op in ops:
        kind = op["op"]
        dst = os.path.join(R, op["dst"]) if op.get("dst") else None
        if kind == "mkdir":
            os.makedirs(dst, exist_ok=True)
        elif kind in ("copy", "copytree", "copyglob", "link"):
            src = _src(roots, op["src"])
            if kind == "copy":
                if not os.path.isfile(src):
                    raise C12RFail(f"LAYOUT FAIL: no {src}")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(src, dst)
            elif kind == "copytree":
                if not os.path.isdir(src):
                    raise C12RFail(f"LAYOUT FAIL: no dir {src}")
                copy_tree(src, dst, op.get("exclude", []))
            elif kind == "copyglob":
                hits = sorted(p for p in glob.glob(os.path.join(src, op["pattern"])) if os.path.isfile(p))
                if not hits:
                    raise C12RFail(f"LAYOUT FAIL: no {op['pattern']} in {src}")
                os.makedirs(dst, exist_ok=True)
                for p in hits:
                    if not _match(os.path.basename(p), op.get("exclude", [])):
                        shutil.copyfile(p, os.path.join(dst, os.path.basename(p)))
            else:
                if not os.path.exists(src):
                    raise C12RFail(f"LAYOUT FAIL: link source {src} missing")
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(src, dst)
            run.manifest["layout"].append(dict(op=kind, src=list(op["src"]), dst=op["dst"]))
        elif kind == "patch":
            spec = dict(run.cfg["patches"][op["variant"]], variant=op["variant"])
            if os.path.islink(dst):
                raise C12RFail(f"PATCH FAIL: {dst} is a link")
            run.manifest["patches"].append(c12r_patch.patch_file(dst, spec, log))
        else:
            raise ValueError(f"unknown layout op {kind}")
    log(f"layout: {len(ops)} ops under {R}")


# ------------------------------------------------------------------------------------------------ steps (subprocesses)
BASE_ENV = {"PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"}


class Proc:
    """A step subprocess: stdout -> out/logs/<name>.log, stderr -> out/logs/<name>.err.log, both echoed to the kernel
    log with a [name] prefix. on_line(line) is called for every stdout line (watchdogs)."""

    def __init__(self, run: Run, name: str, cmd: list, env: dict | None = None, cwd: str | None = None,
                 timeout: float | None = None, on_line=None, echo: bool = True):
        self.run, self.name, self.cmd = run, name, [str(c) for c in cmd]
        self.env_explicit = dict(BASE_ENV, C12R_ROOT=R, **{k: str(v) for k, v in (env or {}).items()})
        self.cwd = cwd or R
        left = BUDGET_S - (time.time() - T0)                 # kernel wall budget (12 h session limit)
        self.timeout = left if timeout is None else min(float(timeout), left)
        if timeout is None or self.timeout < float(timeout):
            log(f"STEP {name}: timeout capped by the kernel budget to {self.timeout:.0f}s")
        self.lines: list = []
        self.err_tail: list = []
        self.on_line = on_line
        self.echo = echo
        os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
        self.log_path = os.path.join(OUT, "logs", f"{name}.log")
        self.err_path = os.path.join(OUT, "logs", f"{name}.err.log")
        full = dict(os.environ); full.update(self.env_explicit)
        self.t0 = time.time()
        log(f"STEP {name} start: {' '.join(self.cmd)} | env {self.env_explicit} | cwd {self.cwd}")
        self.p = subprocess.Popen(self.cmd, cwd=self.cwd, env=full, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1, start_new_session=True)
        self.th = [threading.Thread(target=self._pump, args=(self.p.stdout, self.log_path, True), daemon=True),
                   threading.Thread(target=self._pump, args=(self.p.stderr, self.err_path, False), daemon=True)]
        for t in self.th:
            t.start()
        self.rc = None
        self.timed_out = False

    def _pump(self, stream, path, is_out):
        with open(path, "a", encoding="utf-8") as f:
            for ln in stream:
                ln = ln.rstrip("\n")
                f.write(ln + "\n"); f.flush()
                if is_out:
                    self.lines.append(ln)
                    if self.on_line:
                        try:
                            self.on_line(ln)
                        except Exception:                    # noqa: BLE001 (a watchdog bug must not kill the pump)
                            traceback.print_exc()
                else:
                    self.err_tail.append(ln); del self.err_tail[:-200]
                if self.echo:
                    print(f"[{self.name}{'' if is_out else ' err'}] {ln}", flush=True)

    def poll(self):
        return self.p.poll()

    def terminate(self, grace: float = 60.0) -> None:
        if self.p.poll() is not None:
            return
        try:
            os.killpg(self.p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            self.p.wait(grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.p.wait()

    def wait(self) -> int:
        left = None if self.timeout is None else max(1.0, self.timeout - (time.time() - self.t0))
        try:
            self.p.wait(left)
        except subprocess.TimeoutExpired:
            self.timed_out = True
            log(f"STEP {self.name}: timeout {self.timeout:.0f}s -> SIGTERM / SIGKILL")
            self.terminate()
        for t in self.th:
            t.join(30)
        self.rc = self.p.returncode
        secs = round(time.time() - self.t0, 1)
        self.run.manifest["steps"].append(dict(name=self.name, cmd=self.cmd, env=self.env_explicit, cwd=self.cwd,
                                               rc=self.rc, timed_out=self.timed_out, secs=secs,
                                               log=os.path.relpath(self.log_path, OUT)))
        log(f"STEP {self.name} end: rc {self.rc}{' (timeout)' if self.timed_out else ''}, {secs}s")
        return self.rc


def run_step(run: Run, name: str, cmd: list, check: bool = True, **kw) -> Proc:
    p = Proc(run, name, cmd, **kw)
    p.wait()
    if check and p.rc != 0:
        raise C12RFail(f"STEP FAIL {name}: rc {p.rc}{' (timeout)' if p.timed_out else ''}; stderr tail: "
                       f"{p.err_tail[-5:]}")
    return p


class Sampler:
    """Background sampler: max RAM used (GB) and per-GPU max memory used (MiB) / mean utilisation (nvidia-smi)."""

    def __init__(self, every: float = 20.0):
        self.every = every; self.stop = threading.Event(); self.ram_max = 0.0; self.gpu = {}
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    def _loop(self):
        while not self.stop.is_set():
            try:
                with open("/proc/meminfo") as f:
                    mi = dict(ln.split(":", 1) for ln in f.read().splitlines() if ":" in ln)
                used = (int(mi["MemTotal"].split()[0]) - int(mi["MemAvailable"].split()[0])) / 1e6
                self.ram_max = max(self.ram_max, used)
            except Exception:                                # noqa: BLE001
                pass
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
                for ln in r.stdout.strip().splitlines():
                    i, mem, ut = [x.strip() for x in ln.split(",")]
                    g = self.gpu.setdefault(i, dict(mem_max_mib=0, util_sum=0.0, n=0))
                    g["mem_max_mib"] = max(g["mem_max_mib"], int(mem)); g["util_sum"] += float(ut); g["n"] += 1
            except Exception:                                # noqa: BLE001
                pass
            self.stop.wait(self.every)

    def snapshot(self) -> dict:
        return dict(ram_max_gb=round(self.ram_max, 2),
                    gpu={i: dict(mem_max_mib=g["mem_max_mib"], util_mean=round(g["util_sum"] / max(g["n"], 1), 1))
                         for i, g in self.gpu.items()})

    def reset(self):
        self.ram_max = 0.0; self.gpu = {}

    def close(self):
        self.stop.set()


# ------------------------------------------------------------------------------------------------ outputs
def write_notice(cfg: dict, extra: str = "") -> None:
    if cfg.get("notice"):
        with open(os.path.join(OUT, "NOTICE"), "w", encoding="utf-8") as f:
            f.write(cfg["notice"] + (("\n\n" + extra) if extra else ""))


def finish(run: Run, status: str) -> None:
    run.status = status
    write_json(os.path.join(OUT, "gates.json"), dict(status=status, run_id=run.run_id, kernel=run.cfg["kernel"],
                                                     slug=run.cfg["slug"], gates=run.gates,
                                                     finished_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())))
    files = {}
    for rel, v in hash_tree(OUT, follow_links=False).items():
        if rel != "manifest.json":
            files[os.path.join("out", rel)] = v
    if len(files) + 1 > OUT_FILES_WARN:
        run.note(f"OUTPUT FILES {len(files) + 1} > {OUT_FILES_WARN}: Kaggle may not keep them all (pack them)")
    run.manifest.update(status=status, files=files, seconds=round(time.time() - T0, 1),
                        finished_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    write_json(os.path.join(OUT, "manifest.json"), run.manifest)
    log(f"C12R {run.cfg['kernel']} {run.cfg['slug']}: status {status}; run_id {run.run_id}; {len(files)} output files; "
        f"{time.time() - T0:.0f}s")


def main(cfg: dict) -> None:
    """Entry point of run.py: dispatch to the kernel module cfg['module'].main(cfg, run)."""
    os.makedirs(OUT, exist_ok=True)
    run = Run(cfg)
    try:
        log(f"C12R kernel {cfg['kernel']} ({cfg['slug']}), run_id {run.run_id}, draft {bool(cfg.get('draft'))}")
        run.manifest["versions"] = versions()
        log("versions", json.dumps(run.manifest["versions"], default=str))
        write_notice(cfg)
        mod = importlib.import_module(cfg["module"])
        status = mod.main(cfg, run)
        finish(run, status)
    except C12RFail as e:
        log(f"C12R FAIL: {e}")
        run.gate("fatal", False, error=str(e))
        finish(run, "FAIL")
    except BaseException as e:                               # noqa: BLE001 (keep the output, never a non-zero exit)
        print("C12R ERROR", repr(e), flush=True)
        traceback.print_exc()
        run.gate("fatal", False, error=repr(e), traceback=traceback.format_exc()[-4000:])
        try:
            finish(run, "ERROR")
        except Exception:                                    # noqa: BLE001
            traceback.print_exc()
