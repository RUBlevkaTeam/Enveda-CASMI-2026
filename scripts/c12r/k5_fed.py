"""k5 casmi-c12r-fed (and k5-r casmi-c12r-fed-r): fe_D' — DreamsFP 20k steps with ahmed's review_fixes trainer, EMA of
step 20 000, metadata check and G1 (docs/c12r-runbook.md §3.6). GPU 0 trains, GPU 1 idles.

Watchdog (no --max_minutes): a stdout line 'step N+200' with N % save_every == 0 means _last.pt of step N is written;
at each such boundary the driver projects the end (elapsed + (steps − N)·bs / r + 0.6 h) and stops the trainer right
there (SIGTERM, SIGKILL after 60 s) if it would pass stop_h; ckpt/ and the logs then go to out/ (status PARTIAL) for
the second session (k5-r: --resume, copies ckpt/pilot_d1.pt + _last.pt + logs of the first session; deviation 14).
After a complete run: extract_step20k_ema.py (without --check, deviation 13), meta_cmp, G1 (g1_eval), outputs.
"""
from __future__ import annotations

import glob
import os
import shutil
import statistics
import sys
import threading
import time

import c12r_driver as D
import trainlog

TR = "work/analysis/dreams_ft/review_fixes/train_dreams_fp.py"
EXTRACT = "work/analysis/dreams_ft/extract_step20k_ema.py"
DFT = os.path.join("work", "analysis", "dreams_ft")


class Watchdog:
    def __init__(self, steps: int, bs: int, save_every: int, stop_h: float, log_every: int):
        self.steps, self.bs, self.save_every, self.stop_h, self.log_every = steps, bs, save_every, stop_h, log_every
        self.rates: list = []
        self.saved = None
        self.stop_at = None
        self.evt = threading.Event()
        self.decisions: list = []

    def on_line(self, ln: str) -> None:
        m = trainlog.STEP.match(ln)
        if not m:
            return
        n = int(m.group(1)); self.rates.append(int(m.group(10)))
        b = n - self.log_every
        if b > 0 and b % self.save_every == 0 and b < self.steps:
            self.saved = b
            r = statistics.median(self.rates[-10:])
            el = time.time() - D.T0
            end_h = (el + (self.steps - b) * self.bs / max(r, 1e-6)) / 3600 + 0.6
            self.decisions.append(dict(saved_step=b, elapsed_h=round(el / 3600, 3), rate=r, end_h=round(end_h, 3)))
            if end_h > self.stop_h and self.stop_at is None:
                self.stop_at = b
                D.log(f"WATCHDOG: _last.pt of step {b} written; projected end {end_h:.2f} h > {self.stop_h} h -> stop")
                self.evt.set()


def ccby_line(k1_root: str) -> str:
    p = os.path.join(k1_root, "out", "zenodo_record.json")
    rec = D.read_json(p)
    meta = rec.get("metadata") or {}
    creators = "; ".join((c.get("name") or (c.get("person_or_org") or {}).get("name") or "")
                         for c in meta.get("creators") or [])
    return (f"{meta.get('title')} ({creators}), Zenodo record 10997887, https://zenodo.org/records/10997887, licensed "
            f"under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); fine-tuned (modified) by kratosyan, 2026 "
            f"(fe_Dp.pt = DreamsFP fine-tune of this checkpoint with the MIT code of Ahmed Berat Özer).")


def copy_out(src_rel: str, dst_rel: str) -> None:
    p = os.path.join(D.R, src_rel)
    if os.path.isfile(p):
        D.copy_hashed(p, os.path.join(D.OUT, dst_rel))


def main(cfg: dict, run: D.Run) -> str:
    roots = D.open_inputs(run)
    D.layout(run, roots, cfg["layout"])
    py = sys.executable
    ck = os.path.join(D.R, "data", "external", "dreams", "ssl_model.ckpt")
    if not run.gate("ssl_ckpt_pin", D.sha256_file(ck) == cfg["ssl_sha256"], pin=cfg["ssl_sha256"]):
        raise D.C12RFail("PIN FAIL ssl_model.ckpt")
    for sub in ("ckpt", "evals", "logs", "s2"):
        os.makedirs(os.path.join(D.R, DFT, sub), exist_ok=True)
    args = list(cfg["train_args"])
    prev = None
    if cfg.get("resume_from"):
        prev = os.path.join(roots["K5PREV"], "out")
        for rel in ("ckpt/pilot_d1.pt", "ckpt/pilot_d1_last.pt", "logs_train/pilot_d1_summary.json", "runs.jsonl"):
            src = os.path.join(prev, rel)
            dst = os.path.join(D.R, DFT, rel.replace("logs_train/", "logs/"))
            if os.path.isfile(src):
                shutil.copyfile(src, dst)
                D.log("resume: copied", rel)
        for f in sorted(glob.glob(os.path.join(prev, "logs", "*.log"))):
            D.copy_hashed(f, os.path.join(D.OUT, "prev_logs", os.path.basename(f)))
        if not os.path.isfile(os.path.join(D.R, DFT, "ckpt", "pilot_d1_last.pt")):
            raise D.C12RFail("RESUME FAIL: no ckpt/pilot_d1_last.pt in the previous output")
        args.append("--resume")
    se = int(args[args.index("--save_every") + 1])
    wd = Watchdog(cfg["steps"], cfg["bs"], se, cfg["stop_h"], cfg["log_every"])
    timeout = cfg["hard_timeout_h"] * 3600 - (time.time() - D.T0)
    p = D.Proc(run, "train", [py, TR] + args, env={"CUDA_VISIBLE_DEVICES": "0"}, timeout=timeout, on_line=wd.on_line)
    while p.poll() is None:
        if wd.evt.wait(10):
            p.terminate(60)
            break
        if time.time() - p.t0 > timeout:                     # hard timeout: Proc.wait() terminates it
            break
    p.wait()
    parsed = trainlog.parse(p.lines)
    D.write_json(os.path.join(D.OUT, "watchdog.json"), dict(stop_at=wd.stop_at, decisions=wd.decisions,
                                                            timed_out=p.timed_out, rc=p.rc))
    # whatever happens next (trainer rc != 0 in final_eval, extract / meta_cmp / G1 errors), the checkpoints of a
    # 5–9 h run are already in out/ (ckpt/pilot_d1_last.pt holds model + EMA + opt + scaler of the last save)
    for rel in ("ckpt/pilot_d1.pt", "ckpt/pilot_d1_last.pt", "evals/pilot_d1.parquet", "logs/pilot_d1_summary.json",
                "runs.jsonl"):
        copy_out(os.path.join(DFT, rel), rel.replace("logs/", "logs_train/"))
    if wd.stop_at is not None or p.timed_out:
        run.gate("session", False, stopped_after_save=wd.stop_at, timed_out=p.timed_out, last_saved=wd.saved)
        run.note("first session stopped for a resume (k5-r with --resume, deviation 14)")
        return "PARTIAL"
    if p.rc != 0:
        raise D.C12RFail(f"STEP FAIL train: rc {p.rc}; {p.err_tail[-5:]}")
    summ = D.read_json(os.path.join(D.R, DFT, "logs", "pilot_d1_summary.json"))
    if summ.get("stop_reason") != "steps":                   # kill rule (:269–273): there is no step-20 000 EMA
        run.gate("G1_a_kill_rule", False, stop_reason=summ.get("stop_reason"),
                 val=[v for v in parsed["val"] if v["step"] >= 10000][:1])
        run.gate("G1", False)
        return "FAIL"
    # EMA of step 20 000, metadata, G1
    D.run_step(run, "extract", [py, EXTRACT, "--run_dir", DFT, "--name", "pilot_d1", "--out",
                                os.path.join(DFT, "s2", "pilot_d1_step20k_ema.pt")], timeout=cfg["timeouts"]["extract"])
    dp = os.path.join(D.R, DFT, "s2", "pilot_d1_step20k_ema.pt")
    fe_d = os.path.join(roots["K0"], "out", "snap", "v4b", "fe_D.pt")
    here = os.path.dirname(os.path.abspath(D.__file__))
    allowed = list(cfg["meta_allowed_args"]) + (["resume"] if prev else [])
    mc = D.run_step(run, "meta_cmp", [py, os.path.join(here, "meta_cmp.py"), "--ours", dp, "--ref", fe_d,
                                      "--allowed_args", ",".join(allowed), "--out", os.path.join(D.OUT, "meta_cmp.json")],
                    timeout=cfg["timeouts"]["meta_cmp"], check=False)
    g1 = D.run_step(run, "g1", [py, os.path.join(here, "g1_eval.py"), "--out", os.path.join(D.OUT, "g1.json"),
                                "--model", "A=fpnet:work/fpnet_a.pt", "--model", "B=fpnet:work/fpnet_b.pt",
                                "--model", f"D=dreams:{fe_d}", "--model", f"Dp=dreams:{dp}",
                                "--sets", "Dp,A+B+Dp,D,A+B+D,A,B,A+B"], env={"CUDA_VISIBLE_DEVICES": "0"},
                    timeout=cfg["timeouts"]["g1"], check=False)
    # outputs (ckpt/, evals/, logs_train/, runs.jsonl were copied right after the training)
    D.copy_hashed(dp, os.path.join(D.OUT, "fe_Dp.pt"))
    D.write_notice(cfg, "DreaMS SSL checkpoint (base of fe_Dp.pt): " + ccby_line(roots["K1"]))
    # gates
    E = cfg["g1_gates"]
    g = D.read_json(os.path.join(D.OUT, "g1.json")) if os.path.isfile(os.path.join(D.OUT, "g1.json")) else {"sets": {}}
    sets = g.get("sets", {})
    val10 = [v for v in parsed["val"] if v["step"] >= 10000]
    prev_val = []
    for f in sorted(glob.glob(os.path.join(D.OUT, "prev_logs", "train.log"))):
        prev_val = [v for v in trainlog.parse(open(f, encoding="utf-8").read().splitlines())["val"] if v["step"] >= 10000]
    first10 = (prev_val or val10)[0] if (prev_val or val10) else None
    run.gate("G1_a_kill_rule", summ.get("stop_reason") == "steps" and bool(first10) and first10["np"] >= E["np_dev_10k"],
             stop_reason=summ.get("stop_reason"), first_val_ge_10k=first10)
    sv = lambda s, k: (sets.get(s) or {}).get(k)
    run.gate("G1_b_np_merged", (sv("Dp", "np_merged") or 0) >= E["np_merged"], got=sv("Dp", "np_merged"),
             D=sv("D", "np_merged"))
    run.gate("G1_c_nplib_single", (sv("Dp", "nplib_single") or 0) >= E["nplib_single"], got=sv("Dp", "nplib_single"),
             D=sv("D", "nplib_single"))
    run.gate("G1_d_ABDp", (sv("A+B+Dp", "np_merged") or 0) >= E["abd_np_merged"], got=sv("A+B+Dp", "np_merged"),
             ABD=sv("A+B+D", "np_merged"))
    S = int(summ.get("steps_done") or 0)
    ns = [int(x) for x in summ.get("neg_stats") or []]
    nf = parsed["nonfinite"]
    chk = dict(extract_rc=0, stop_reason=summ.get("stop_reason"), final_eval="final_eval" in summ,
               evaluator_line=any(ln.startswith("[Evaluator] 15517 queries, 3247 windows") for ln in parsed["evaluator"]),
               load_missing=summ.get("load_missing"), load_unexpected=summ.get("load_unexpected"), neg_stats=ns,
               neg_ok=bool(ns) and ns[1] == 0 and 8064 * S <= sum(ns) <= 8064 * (S + 4), steps_done=S,
               nonfinite=len(nf), nonfinite_ok=len(nf) < 0.001 * cfg["steps"], meta_cmp_rc=mc.rc, g1_rc=g1.rc,
               g1_skipped=g.get("skipped") or {})
    mcr = D.read_json(os.path.join(D.OUT, "meta_cmp.json")) if os.path.isfile(os.path.join(D.OUT, "meta_cmp.json")) else {}
    chk["meta_cmp_ok"] = bool(mcr.get("ok"))
    ok_chk = (chk["stop_reason"] == "steps" and chk["final_eval"] and chk["evaluator_line"] and not chk["load_missing"]
              and not chk["load_unexpected"] and chk["neg_ok"] and chk["nonfinite_ok"] and chk["meta_cmp_ok"]
              and g1.rc == 0)
    run.gate("checks", ok_chk, **chk)
    D.write_json(os.path.join(D.OUT, "k5_report.json"), dict(checks=chk, g1=sets, val=parsed["val"],
                                                             speed=trainlog.median_speed(parsed, 0)))
    g1ok = all(run.gates[k]["ok"] for k in ("G1_a_kill_rule", "G1_b_np_merged", "G1_c_nplib_single", "G1_d_ABDp"))
    run.gate("G1", g1ok)
    return "PASS" if g1ok and ok_chk else "FAIL"
