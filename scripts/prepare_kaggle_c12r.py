"""c12-R: Kaggle kernels that retrain ahmed's Engine-1 models (fe_D = DreamsFP, ranker_v4b) with his own MIT code on
permitted data (docs/c12r-runbook.md; plan docs/e2-recovery-plan.md §3). Builds script kernels; never pushes.

  python scripts/prepare_kaggle_c12r.py build k0 --user kratosyan [--out-root DIR]   # -> DIR/casmi_c12r_k0/{run.py, kernel-metadata.json}
  python scripts/prepare_kaggle_c12r.py build-all --user kratosyan --out-root DIR    # k0 … k6 (shard 0), k7, k8a, k8b, k9
  python scripts/prepare_kaggle_c12r.py build k6 --shards 0,1 [--device cpu] [--resume-from casmi-c12r-sim-s01]
  python scripts/prepare_kaggle_c12r.py build k5 [--no-grad-ckpt] [--resume-from casmi-c12r-fed]
  python scripts/prepare_kaggle_c12r.py build k8a      # k7 / k9: [--k5-slug casmi-c12r-fed-r] if k5 was resumed
  python scripts/prepare_kaggle_c12r.py build k7 --resume-from casmi-c12r-dview        # PARTIAL k7 -> casmi-c12r-dview-r
  python scripts/prepare_kaggle_c12r.py build k8a --resume-from casmi-c12r-rank-a      # FAIL / ERROR k8a -> ...-rank-a-r
  python scripts/prepare_kaggle_c12r.py release k0 --out <downloaded out/ dir> --version N [--ahmed-code $A]
  python scripts/prepare_kaggle_c12r.py release <k> --out <downloaded out/ dir> --version N      # -> scripts/c12r_pins.json
  python scripts/prepare_kaggle_c12r.py release k8a --out <dir> --version N --resume-input    # pin of a FAIL / ERROR run

Kernels (all private, GOOD_IMAGE, internet only in k1; GPU = one 2×T4 session, machine_shape NvidiaTeslaT4):
  k0  casmi-c12r-snap           CPU  snapshot of ahmed's TC / POOL / V4B files under pins, sha of SC, sha of A4R.json
  k1  casmi-c12r-dreams-ckpt    CPU  DreaMS ssl_model.ckpt from Zenodo 10997887 (2 URLs, no redirects), gate GD
  k2  casmi-c12r-speccache      CPU  01 / 03 / 04 / np_split / evalsets rebuilt, compared with SC / POOL / TC (GS)
  k2r casmi-c12r-res            CPU  family resources res/** rebuilt (frag2, analog_struct, fragnet, priors), GR
  k3  casmi-c12r-probe          GPU  probes: fe_D' lane F (P0 / P1 / P2 / P1c, G1 control), sim lane S (S1–S3, B1, GV)
  k4c casmi-c12r-probe-sim-cpu  CPU  simulation probe on CPU (P-CPU)
  k5  casmi-c12r-fed            GPU  fe_D' 20k (watchdog, resume kernel casmi-c12r-fed-r), EMA step 20 000, G1
  k6  casmi-c12r-sim-s{K}       GPU  sim1x shards (N per kernel; CPU variant), G2 per shard
  k7  casmi-c12r-dview          CPU  D' view of the sim1x contexts (dview: GV, GV2, GV2_D, feats_Dp/model_views); device =
                                     k6's; PARTIAL keeps out/ctx_Dp for a resume (-r)
  k8a casmi-c12r-rank-a         CPU  sim1x assembly, G2 sum, GR(d), feats_A / feats_O (one pack per family), R0, G4, G3
                                     (v1_all4/5, v4b_A / O); resume (-r) from a FAIL / ERROR run reuses its packs
  k8b casmi-c12r-rank-b         CPU  feats_OD (k7 model_views), v4b_OD, R1, top-1 agreement R1 / v4b (f for c21)
  k9  casmi-c12r-v4b            CPU  bundle out/v4b_own (fe_Dp, R1, res, MANIFEST in the V4B format, LICENSE / NOTICE)

run.py is self-contained (kaggle kernels push sends only code_file): our modules scripts/c12r/*.py are embedded as
LIB = {name: source} with LIB_SHA, the configuration (pins, patch table, layout, commands, gates) as CFG; run.py writes
LIB to /tmp/c12r/lib, checks the sha256 and calls c12r_driver.main(CFG). ahmed's code runs only inside the kernels.
Upstream outputs are accepted only under the pins of scripts/c12r_pins.json (run_id, status, sha256 of every file);
without a pin the kernel is a DRAFT build and stops with UPSTREAM FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pprint
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_kaggle_glr import GOOD_IMAGE  # noqa: E402

LIB_DIR = ROOT / "scripts" / "c12r"
PINS = ROOT / "scripts" / "c12r_pins.json"                  # outputs of our kernels (release)
AHMED_SHA = ROOT / "scripts" / "ahmed_sha.json"              # POOL / V4B pins (kernel casmi-ahmed-sha)
TC_SHA = ROOT / "scripts" / "ahmed_tc_sha.json"              # TC pins (k0 release, checked against the local copy)
SC_SHA = ROOT / "scripts" / "ahmed_speccache_sha.json"       # SC pins (k0 release)
DEFAULT_OUT = ROOT / "artifacts" / "kaggle"
USER = "kratosyan"

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
TC = "ahmedberatozer/casmi26-training-code"
SC = "ahmedberatozer/casmi26-spec-cache"
POOL = "ahmedberatozer/casmi26-v2-pool"
V4B = "ahmedberatozer/casmi26-v4b-models"
MIR = "ahmedberatozer/casmi26-dreams-ssl-readiness-v1"
RDK = "metric/rdkit-2026-3-3-wheel"
A4PT = "casmi-train-a4ptrain"                                 # our kernel (A4R, 15.10), only hashed by k0

SLUGS = {"k0": "casmi-c12r-snap", "k1": "casmi-c12r-dreams-ckpt", "k2": "casmi-c12r-speccache", "k2r": "casmi-c12r-res",
         "k3": "casmi-c12r-probe", "k4c": "casmi-c12r-probe-sim-cpu", "k5": "casmi-c12r-fed", "k6": "casmi-c12r-sim-s",
         "k7": "casmi-c12r-dview", "k8a": "casmi-c12r-rank-a", "k8b": "casmi-c12r-rank-b", "k9": "casmi-c12r-v4b"}
KERNELS = ("k0", "k1", "k2", "k2r", "k3", "k4c", "k5", "k6", "k7", "k8a", "k8b", "k9")
GPU_KERNELS = ("k3", "k5", "k6", "k7")                      # k6 / k7: only on the GPU device (k7 follows k6)

SSL_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"   # README.md:109 of ahmed
SSL_BYTES = 1392710212
TC_N_FILES_LISTING = 363                                      # listing of 19.10 (= local copy of 23.10)

# ---------------------------------------------------------------------------------------------------------------------
# Patch table (docs/c12r-runbook.md §2.2): byte-level, one-line anchors, EOL of the anchor's line; sha256 of the
# original = pin (ahmed_sha.json for the files shared with V4B), sha256 after = constant checked by the kernel and by
# tests/test_prepare_c12r.py on the local copy ($CASMI_AHMED_TC). Variant = one patched copy of one file.
# ---------------------------------------------------------------------------------------------------------------------
TRAINER = "dreams_ft/review_fixes/train_dreams_fp.py"
WIN_ROOT = "'C:/Users/omen/Desktop/envedaCasmi'"
FP16 = "# C12R-FP16"


# (sha256 of the original, sha256 after the patch set) — computed byte-wise on the local copy of 23.10, verified by the
# tests on $CASMI_AHMED_TC and in the kernels
PATCH_SHA = {
    'trainer': ('7b4c8573f45c1f3e785528de70bb7ac528b7a17a458af4ad735b6e949b67bcdf',
               '14d9f081689fbc17243676450948fba4dd2994ecec0975031554d88ec49d7fbb'),
    'v2lib': ('01fac520347fe6f9f141105c52628c7695e49d7f483f23120786e0a3b10ad3e5',
             '9ab2e57e3c39fd3246d33644c5b7638e72a8bd2c45887cad2594da89763843f7'),
    'np_split': ('a32d130acb54f741beb38ea444f1e141732732ce55275d77d129f87a2cc51ea9',
                '47293f28999285051c3e3634527d9146815320c4fa61057be2d9b62b83059324'),
    'evalsets': ('77209e0b94c45f62330e364d2747cc71641a7760b6da913dd9016c0a5dd391ed',
                'f355f621a76fbacf2555728c818f94c44bcf00acbf872b7a6e24f76630ef2f58'),
    'priors_build': ('1c9a4188a0cd988ae004108532d1e524830b95aaf3d9f8324a9e15539dbc7a9a',
                    '0cc994a04ac607f453646a06a0a42d9977bb40bcd25489c76fe63ac877cba796'),
    'priors': ('32100de6406718491d58e8506b3d42a19775fe5c775edbd6f37f2b2d12641f36',
              '02695f9320dc5456bd41161be9ad514ed789f5c578bc26ea9059008852353689'),
    'traindata': ('cecb329d96362f11d16b40a26f1888f092610ff6202812408c13e2c293c6a2bc',
                 '3f9d0009e3d709fa2230fbed1208d9e052f60eacffbdc79a6b14c0f2a4516c93'),
    'engine_e1det': ('d914bf9d5eb56cfff434b5d53a4d55881b97697aa834a627d9932a4f8c650d27',
                    'e4943fb26a8141f47ea95e744910c2d0f4746e36e72ef43e3263e7f327cfc0b5'),
    'evalfe': ('597e7cfc350d07535d6a5a27f45c3b8cdc389c407731a6dcb7c3a0012652b42b',
              '803b0e6a24477ad36d9253213e7ef65af0d7b7b2aa28efdc2950b8ad06d39db6'),
    'simulate_cpu': ('11948e1145d8691abf04a20c48ca87defe30a1678e9db8e02f8c16a297dfb030',
                    'a24d0b3227f15e10ddaf2b4d674cf7744ce466c3f37b79c39ca62438ca5c0fb0'),
    'split_fallback': ('634f4382cb6ca8843529cc3938c76c87f30bb295c58edeb519cb31ca4c752e45',
                      '7f2caefa23cbe152173a1f674cb080e464809483e6cd520de82fd05b2237ef1d'),
}


def _p(pid, line, old, *new):
    return dict(id=pid, line=line, old=old, new=list(new) if new else [old])


PATCH_SETS = {
    "trainer": dict(file=TRAINER, orig_sha=PATCH_SHA["trainer"][0], sha_after=PATCH_SHA["trainer"][1],
                    patches=[
        _p("P-ROOT-T", 24, f"ROOT = {WIN_ROOT}; os.chdir(ROOT)", "ROOT = os.environ['C12R_ROOT']; os.chdir(ROOT)"),
        _p("P-FP16-T(a)", 152, "opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8, fused=True)",
           "opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8, fused=True); "
           f"scaler = torch.amp.GradScaler('cuda')   {FP16}"),
        _p("P-FP16-T(b)", 157, "    model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); "
                               "opt.load_state_dict(ck['opt'])",
           "    model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt'])",
           f"    if 'scaler' in ck: scaler.load_state_dict(ck['scaler'])   {FP16}"),
        _p("P-FP16-T(c)", 221, "    with torch.autocast('cuda', dtype=torch.bfloat16):",
           f"    with torch.autocast('cuda', dtype=torch.float16):   {FP16} (T4 sm75: no bf16)"),
        _p("P-FP16-T(d1)", 232, "    loss.backward()",
           f"    scaler.scale(loss).backward(); scaler.unscale_(opt)   {FP16}: unscale before the clip"),
        _p("P-FP16-T(d2)", 235, "        opt.step()", f"        scaler.step(opt)   {FP16}"),
        _p("P-FP16-T(d3)", 240, "        print(f'non-finite grad at step {step}, skipped', flush=True)",
           "        print(f'non-finite grad at step {step}, skipped (scale {scaler.get_scale():.3g})', flush=True)",
           f"    scaler.update()   {FP16}"),
        _p("P-FP16-T(e)", 276, "best=best, best_val=best_val), last)",
           "best=best, best_val=best_val, scaler=scaler.state_dict()), last)"),
    ]),
    "v2lib": dict(file="fpnet_v2/v2lib.py", orig_sha=PATCH_SHA["v2lib"][0], sha_after=PATCH_SHA["v2lib"][1], patches=[
        _p("P-ROOT-V", 7, f"ROOT = {WIN_ROOT}", "ROOT = os.environ['C12R_ROOT']"),
        _p("P-FP16-E", 130, "                with torch.autocast('cuda', dtype=torch.bfloat16):",
           f"                with torch.autocast('cuda', dtype=torch.float16):   {FP16}"),
    ]),
    "np_split": dict(file="fpnet_v2/np_split.py", orig_sha=PATCH_SHA["np_split"][0], sha_after=PATCH_SHA["np_split"][1], patches=[
        _p("P-ROOT-NS", 12, f"ROOT = {WIN_ROOT}", "ROOT = os.environ['C12R_ROOT']"),
    ]),
    "evalsets": dict(file="fpnet_v2/evalsets.py", orig_sha=PATCH_SHA["evalsets"][0], sha_after=PATCH_SHA["evalsets"][1], patches=[
        _p("P-ROOT-ES", 15, f"ROOT = {WIN_ROOT}", "ROOT = os.environ['C12R_ROOT']"),
    ]),
    "priors_build": dict(file="class3_v2/priors_build.py", orig_sha=PATCH_SHA["priors_build"][0], sha_after=PATCH_SHA["priors_build"][1], patches=[
        _p("P-ROOT-PB", 15, f"R = {WIN_ROOT}; os.chdir(R)", "R = os.environ['C12R_ROOT']; os.chdir(R)"),
    ]),
    "priors": dict(file="class3_v2/priors.py", orig_sha=PATCH_SHA["priors"][0], sha_after=PATCH_SHA["priors"][1], patches=[
        _p("P-ROOT-PR", 35, f"_R = {WIN_ROOT}", "_R = os.environ['C12R_ROOT']"),
    ]),
    "traindata": dict(file="casmi/traindata.py", orig_sha=PATCH_SHA["traindata"][0], sha_after=PATCH_SHA["traindata"][1], patches=[
        _p("P-FP16-W", 162, "            with torch.autocast('cuda', dtype=torch.bfloat16):",
           f"            with torch.autocast('cuda', dtype=torch.float16):   {FP16}"),
    ]),
    "engine_e1det": dict(file="v1fe_code_casmi/engine.py", orig_sha=PATCH_SHA["engine_e1det"][0], sha_after=PATCH_SHA["engine_e1det"][1], patches=[
        _p("P-E1DET", 356, "ad = max(set(adducts), key=adducts.count)", "ad = max(adducts, key=adducts.count)"),
    ]),
    "evalfe": dict(file="fe_v4/evalfe.py", orig_sha=PATCH_SHA["evalfe"][0], sha_after=PATCH_SHA["evalfe"][1], patches=[
        _p("P-EVALFE(1)", 157, "    gq = pd.read_csv(os.path.join(ctxlib.ROOT, 'work/analysis/diag_fpnet/class2_truth_g.csv'))"
                               ".groupby('sid').g.mean()",
           "    _c2 = os.path.join(ctxlib.ROOT, 'work/analysis/diag_fpnet/class2_truth_g.csv'); "
           "gq = pd.read_csv(_c2).groupby('sid').g.mean() if os.path.exists(_c2) else None   # C12R-EVALFE"),
        _p("P-EVALFE(2)", 158, "    g = m.sid.map(gq).values; cap = np.nanquantile(g, 0.98)",
           "    g = m.sid.map(gq).values if gq is not None else np.full(len(m), np.nan); "
           "cap = np.nanquantile(g, 0.98) if gq is not None else 0.0   # C12R-EVALFE"),
    ]),
    "simulate_cpu": dict(file="fe_v4/simulate_v1ctx.py", orig_sha=PATCH_SHA["simulate_cpu"][0], sha_after=PATCH_SHA["simulate_cpu"][1], patches=[
        _p("P-CPU(1)", 132, "    a = ap.parse_args()", "    a = ap.parse_args()",
           "    DEV = os.environ.get('C12R_DEVICE', 'cuda')   # C12R-CPU"),
        _p("P-CPU(2)", 139, "    bank = (fpnet.ModelBank(em, device='cuda') if em == ['work/fpnet_a.pt'] else "
                            "fpnet6.ModelBank(em, device='cuda'))",
           "    bank = (fpnet.ModelBank(em, device=DEV) if em == ['work/fpnet_a.pt'] else "
           "fpnet6.ModelBank(em, device=DEV))   # C12R-CPU"),
        _p("P-CPU(3)", 140, "    assert bank.dtype == torch.float16, bank.dtype",
           "    assert bank.dtype == (torch.float16 if DEV == 'cuda' else torch.float32), bank.dtype   # C12R-CPU"),
        _p("P-CPU(4)", 142, "    V = v1engine.V1FE(E1, [] if a.no_ctx else MODELS_FE, [], device='cuda')",
           "    V = v1engine.V1FE(E1, [] if a.no_ctx else MODELS_FE, [], device=DEV)   # C12R-CPU"),
    ]),
    "split_fallback": dict(file="scripts/04_make_split.py", orig_sha=PATCH_SHA["split_fallback"][0], sha_after=PATCH_SHA["split_fallback"][1], patches=[
        _p("P-SPLIT", 46, "    fp = np.load('work/train_fp_raw.npy')",
           "    raise SystemExit(0)   # C12R: fp_bits.npy not rebuilt; the POOL copy is pinned (fallback path)"),
    ]),
}

# ---------------------------------------------------------------------------------------------------------------------
# Attribution (docs/c12r-runbook.md §3.11): full MIT texts (ahmed: $A/LICENSE; DreaMS port: THIRD_PARTY_NOTICES.txt,
# verbatim — tests compare with the local copy) + the CC BY 4.0 statement for the DreaMS checkpoint.
# ---------------------------------------------------------------------------------------------------------------------
MIT_BODY = """Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
AHMED_LICENSE = "MIT License\n\nCopyright (c) 2026 Ahmed Berat Özer\n\n" + MIT_BODY
THIRD_PARTY_NOTICES = (
    "dreams_ft/dreams_model.py and engine_v6_casmi/dreams_model.py are a self-contained PyTorch port of the DreaMS "
    "backbone\n(Bushuiev et al., Nature Biotechnology 2025; code github.com/pluskal-lab/DreaMS, MIT). fe_D.pt is "
    "fine-tuned from the official\nDreaMS ssl_model.ckpt (Hugging Face roman-bushuiev/DreaMS, MIT; Zenodo 10997887, "
    "CC BY 4.0). Those parts carry this notice:\n\nMIT License\n\nCopyright (c) 2024 Roman Bushuiev\n\n" + MIT_BODY)
CCBY_GENERIC = ("DreaMS self-supervised checkpoint ssl_model.ckpt (Bushuiev et al., Nat Biotechnol 2025): Zenodo record "
                "10997887, https://zenodo.org/records/10997887, licensed under CC BY 4.0 "
                "(https://creativecommons.org/licenses/by/4.0/); code github.com/pluskal-lab/DreaMS (MIT).")
NOTICE = ("c12-R (kratosyan, Enveda CASMI 2026): this notebook runs and / or its output derives from the training code of "
          "ahmedberatozer/casmi26-training-code (MIT, Copyright (c) 2026 Ahmed Berat Özer), patched byte-wise "
          "(ROOT paths, fp16 + GradScaler on T4, CPU fp32 logits in the simulation and the D' view on CPU, deterministic "
          "adduct tie-break; table in docs/c12r-runbook.md §2.2).\n\n"
          "=== LICENSE of the training code ===\n" + AHMED_LICENSE + "\n=== THIRD_PARTY_NOTICES.txt ===\n"
          + THIRD_PARTY_NOTICES + "\n=== DreaMS checkpoint ===\n" + CCBY_GENERIC + "\n")
ATTRIBUTION_DOC = ("Uses the MIT-licensed training code of Ahmed Berat Özer (Kaggle dataset "
                   "ahmedberatozer/casmi26-training-code; full licence texts in out/NOTICE) and, where noted, the DreaMS "
                   "checkpoint ssl_model.ckpt (Zenodo 10997887, CC BY 4.0; DreaMS code MIT, (c) 2024 Roman Bushuiev).")

# ---------------------------------------------------------------------------------------------------------------------
# Embedded modules (scripts/c12r/*.py) per kernel
# ---------------------------------------------------------------------------------------------------------------------
LIB_COMMON = ("c12r_driver", "c12r_patch")
LIB_BY_KERNEL = {"k0": ("k0_snap",), "k1": ("k1_ckpt",), "k2": ("k2_speccache", "speccache_cmp"),
                 "k2r": ("k2r_res", "res_cmp"), "k3": ("k3_probe", "simlane", "trainlog", "g1_eval", "dview"),
                 "k4c": ("k3_probe", "simlane", "trainlog"), "k5": ("k5_fed", "trainlog", "g1_eval", "meta_cmp"),
                 "k6": ("k6_sim", "simlane"), "k7": ("k7_dview", "featlib", "dview"),
                 "k8a": ("k8a_rank", "featlib", "g4"), "k8b": ("k8b_rank", "featlib", "g4"), "k9": ("k9_bundle",)}
MODULE = {"k0": "k0_snap", "k1": "k1_ckpt", "k2": "k2_speccache", "k2r": "k2r_res", "k3": "k3_probe", "k4c": "k3_probe",
          "k5": "k5_fed", "k6": "k6_sim", "k7": "k7_dview", "k8a": "k8a_rank", "k8b": "k8b_rank", "k9": "k9_bundle"}


def lib_sources(kernel: str) -> dict:
    names = LIB_COMMON + LIB_BY_KERNEL[kernel]
    return {n: (LIB_DIR / f"{n}.py").read_text(encoding="utf-8") for n in sorted(set(names))}


# ---------------------------------------------------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------------------------------------------------
def load_json(path: Path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else default


def ahmed_pins() -> dict:
    """POOL (7 files) and the V4B files used by c12-R from scripts/ahmed_sha.json -> {key: {rel: [sha256, bytes]}}."""
    d = load_json(AHMED_SHA)["datasets"]
    pool = {r: [v["sha256"], v["bytes"]] for r, v in sorted(d[POOL]["files"].items())}
    v4b_use = ("fe_A.pt", "fe_B.pt", "fe_D.pt", "ranker_v4b.pkl", "MANIFEST.json", "LICENSE-NOTICE.txt")
    v4b = {r: [v["sha256"], v["bytes"]] for r, v in sorted(d[V4B]["files"].items())
           if r in v4b_use or r.startswith("code/fe_v4/res/")}
    assert len(pool) == 7 and all(n in v4b for n in v4b_use), (len(pool), sorted(v4b))
    return {"POOL": pool, "V4B": v4b}


def kernel_pins() -> dict:
    return (load_json(PINS, {"format": 1, "kernels": {}}) or {}).get("kernels", {})


def sc_pins() -> dict:
    d = load_json(SC_SHA)
    return {r: {"sha256": v["sha256"], "bytes": v["bytes"]} for r, v in sorted(d["files"].items())} if d else {}


# ---------------------------------------------------------------------------------------------------------------------
# Layout ops (docs/c12r-runbook.md §1.4); R = /tmp/c12r/R in the kernel
# ---------------------------------------------------------------------------------------------------------------------
SNAP = "out/snap"
TCS = f"{SNAP}/tc"
K2_WORK = ("spec_off.npy", "spec_mz.npy", "spec_it.npy", "spec_meta.parquet", "split.parquet", "train_structs.parquet",
           "fp_bits.npy")
POOL_WORK = ("pool_meta.parquet", "pool_fp.npy", "pool_frag_off.npy", "pool_frag_mass.npy", "train_fp_sel.npy")
DFT = "work/analysis/dreams_ft"


def _cp(key, rel, dst):
    return dict(op="copy", src=[key, rel], dst=dst)


def _tree(key, rel, dst):
    return dict(op="copytree", src=[key, rel], dst=dst)


def _glob(key, rel, pattern, dst):
    return dict(op="copyglob", src=[key, rel], pattern=pattern, dst=dst)


def _ln(key, rel, dst):
    return dict(op="link", src=[key, rel], dst=dst)


def _mk(dst):
    return dict(op="mkdir", dst=dst)


def _patch(dst, variant):
    return dict(op="patch", dst=dst, variant=variant)


PATCH_DST = {"traindata": "src/casmi/traindata.py", "trainer": f"{DFT}/review_fixes/train_dreams_fp.py",
             "v2lib": "work/analysis/fpnet_v2/v2lib.py", "np_split": "work/analysis/fpnet_v2/np_split.py",
             "evalsets": "work/analysis/fpnet_v2/evalsets.py", "priors_build": "work/analysis/class3_v2/priors_build.py",
             "priors": "work/analysis/class3_v2/priors.py", "engine_e1det": "work/analysis/v1fe/code/casmi/engine.py",
             "evalfe": "work/analysis/fe_v4/evalfe.py", "simulate_cpu": "work/analysis/fe_v4/simulate_v1ctx.py",
             "split_fallback": "scripts/04_make_split.py"}


def code_layout(cpu_sim: bool = False) -> list:
    """ahmed's code from the K0 snapshot (copies, so that the pinned patches apply), the work/ layout of README §4."""
    ops = [_tree("K0", f"{TCS}/casmi", "src/casmi"),
           _tree("K0", f"{TCS}/scripts", "scripts"),
           _glob("K0", f"{TCS}/dreams_ft", "*.py", DFT),
           _cp("K0", f"{TCS}/{TRAINER}", f"{DFT}/review_fixes/train_dreams_fp.py"),
           *[_mk(f"{DFT}/{d}") for d in ("logs", "ckpt", "evals", "s2")],
           _glob("K0", f"{TCS}/fpnet_v2", "*.py", "work/analysis/fpnet_v2"),
           _glob("K0", f"{TCS}/fe_v4", "*.py", "work/analysis/fe_v4"),
           _glob("K0", f"{TCS}/fe_v4", "*_only.txt", "work/analysis/fe_v4"),
           _cp("K0", f"{TCS}/fe_v4/ranker_v4b.json", "work/analysis/fe_v4/ranker_v4b.json"),
           _tree("K0", f"{TCS}/fe_v4/fams", "work/analysis/fe_v4/fams"),
           _cp("K0", f"{TCS}/class3_v2/priors_build.py", "work/analysis/class3_v2/priors_build.py"),
           _cp("K0", f"{TCS}/class3_v2/priors.py", "work/analysis/class3_v2/priors.py"),
           _tree("K0", f"{TCS}/engine_v6_casmi", "work/analysis/engine_v6/code/casmi"),
           _tree("K0", f"{TCS}/v1fe_code_casmi", "work/analysis/v1fe/code/casmi")]
    variants = ["traindata", "trainer", "v2lib", "np_split", "evalsets", "priors_build", "priors", "engine_e1det",
                "evalfe"] + (["simulate_cpu"] if cpu_sim else [])
    return ops + [_patch(PATCH_DST[v], v) for v in variants]


def data_layout() -> list:
    """k2 products (out/data) and the pinned POOL files of the snapshot, as links."""
    return ([_ln("K2", f"out/data/{n}", f"work/{n}") for n in K2_WORK]
            + [_ln("K2", f"out/data/{n}", f"work/analysis/fpnet_v2/{n}") for n in ("np_split.parquet", "evalq.parquet")]
            + [_ln("K0", f"{SNAP}/pool/{n}", f"work/{n}") for n in POOL_WORK])


def models_layout(with_d: bool = True) -> list:
    ops = [_ln("K0", f"{SNAP}/v4b/fe_A.pt", "work/fpnet_a.pt"), _ln("K0", f"{SNAP}/v4b/fe_B.pt", "work/fpnet_b.pt")]
    if with_d:                                                # MODELS_FE of simulate_v1ctx.py:36 (slot 2 = D)
        ops.append(_ln("K0", f"{SNAP}/v4b/fe_D.pt", f"{DFT}/s2/pilot_d1_step20k_ema.pt"))
    return ops


RES_AHMED = [_ln("K0", f"{SNAP}/v4b/code/fe_v4/res", "work/analysis/fe_v4/res")]
SSL = [_ln("K1", "out/ssl_model.ckpt", "data/external/dreams/ssl_model.ckpt")]

# K0 files each kernel consumes (only these are hashed against the pins)
K0_CODE = [f"{TCS}/*"]
K0_SIM = K0_CODE + [f"{SNAP}/pool/*", f"{SNAP}/v4b/fe_A.pt", f"{SNAP}/v4b/fe_B.pt", f"{SNAP}/v4b/fe_D.pt",
                    f"{SNAP}/v4b/code/fe_v4/res/*"]

# ---------------------------------------------------------------------------------------------------------------------
# Expected values (ahmed's logs / README; docs/c12r-runbook.md §3)
# ---------------------------------------------------------------------------------------------------------------------
FOLDS_SIM = ["np", "nplib", "syn", "plusk"]
SHARD_SIZES = [892, 892, 892, 892, 891, 891]                  # v1fe_sim1x/log_*.txt:4
SIM_EXPECT = dict(seed=21, init=["[Library] 2,539,608 spectra, 275,810 structures, 133,228,108 peaks",
                                 "[Pool] 710,701 structures, nbits 10226, frag yes", "[Engine] reps 445,686"])
SHARD_QUERIES_REF = {"3": 2607, "4": 2595}                    # log_3.txt:94, log_4.txt:94
G1_REF = {"A": {"np_merged": 0.6144, "nplib_single": 0.6904}, "B": {"np_merged": 0.6245, "nplib_single": 0.6919},
          "D": {"np_merged": 0.6369, "nplib_single": 0.6798}, "A+B": {"np_merged": 0.6309, "nplib_single": 0.6980},
          "A+B+D": {"np_merged": 0.6436, "nplib_single": 0.7059}}          # D20k_report.txt:56–63 (query level)
G1_GATES = dict(np_dev_10k=0.53, np_merged=0.627, nplib_single=0.670, abd_np_merged=0.634)
FAMS = "ids,derivation,frag2,analog_struct,model_views,fragnet"
TRAINER_ARGS = {
    "P0": ["--name", "probe_p60_bs128_ckpt", "--steps", "40", "--bs", "128", "--n_peaks", "60", "--warm", "20",
           "--log_every", "10", "--val_every", "0", "--no_save", "--grad_ckpt", "--mem_cap_gb", "6"],
    "P1": ["--name", "probe_p60", "--steps", "300", "--bs", "128", "--n_peaks", "60", "--grad_ckpt", "--no_save",
           "--log_every", "50", "--val_every", "300", "--mem_cap_gb", "9"],
    "P2": ["--name", "probe_p60_nockpt", "--steps", "300", "--bs", "128", "--n_peaks", "60", "--no_save",
           "--log_every", "50", "--val_every", "0", "--mem_cap_gb", "14"],
    "P1c": ["--name", "probe_p60_c", "--steps", "200", "--bs", "128", "--n_peaks", "60", "--grad_ckpt", "--no_save",
            "--log_every", "50", "--val_every", "0", "--mem_cap_gb", "9"]}
# README.md:91–92 without --attn_bf16 (deviation 2), --save_every 2000 instead of 4000 (deviation 14)
K5_ARGS = ["--name", "pilot_d1", "--steps", "20000", "--bs", "128", "--n_peaks", "60", "--grad_ckpt", "--save_every",
           "2000", "--final_eval", "--mem_cap_gb", "9"]
# seeds in force (unchanged from ahmed's recipe, docs/c12r-runbook.md §2.3 «Неизменно») — copied into every manifest
SEEDS = {"split_04": 2026, "select_bits_04": 0, "evalsets": 2027, "trainer_fe_D": 11, "negsampler": 10011,
         "simulation": 21, "ranker": "0,1,2,3", "fragnet_sets": "--nspec 32000 --seed 0",
         "priors_parents": "build 30000 (sample random_state 2026)", "probe_sids": 20261027, "python_hash": 0}
# loads with weights_only=False / pickle happen only inside ahmed's functions (recorded in the manifest, §3.0)
WEIGHTS_ONLY_FALSE = {
    "k2r": ["pickle in res_fragnet.py (sets.pkl) and priors_build.py (prior_tables.pkl) (ahmed)"],
    "k3": ["casmi.fpnet.load_model (g1_eval: A, B)", "fpnet.ModelBank / fpnet6.ModelBank in simulate_v1ctx.py and dview",
           "pickle of our own ctx files (dview, build_feats)"],
    "k4c": ["fpnet.ModelBank / fpnet6.ModelBank in simulate_v1ctx.py"],
    "k5": ["train_dreams_fp.py --resume (k5-r)", "dreams_model.load_dreams_fp (final_eval)", "extract_step20k_ema.py",
           "casmi.fpnet.load_model (g1_eval: A, B)"],
    "k6": ["fpnet.ModelBank / fpnet6.ModelBank in simulate_v1ctx.py"],
    "k7": ["fpnet6.ModelBank (load_model of fe_D / fe_Dp) in dview", "pickle of our own sim1x ctx files (dview, "
           "build_feats)", "np.load(allow_pickle=True) of the rows npz in ctxlib.BaseRows (ahmed)"],
    "k8a": ["pickle of our own sim1x ctx files (build_feats, res_derivation)", "pickle of the prior tables and the "
            "parity fixture (res_derivation.py, fams.derivation)", "RankerBag.load (engine_v6 casmi.ranker: pickle of "
            "booster strings) of ranker_v4b.pkl and R0 in g4.py", "np.load(allow_pickle=True) of rows / feature npz in "
            "ctxlib / evalfe / train_v4_ranker (ahmed)"],
    "k8b": ["RankerBag.load of ranker_v4b.pkl, R0 and R1 in g4.py", "np.load(allow_pickle=True) of rows / feature npz "
            "in ctxlib / evalfe / train_v4_ranker (ahmed)"],
    "k9": []}
DEVIATIONS = {"k0": [20], "k1": [], "k2": [12, 20], "k2r": [16, 20], "k3": [1, 2, 3, 4, 5, 6, 17, 19, 20],
              "k4c": [4, 6, 7, 8, 20], "k5": [1, 2, 3, 4, 5, 13, 14, 17, 20], "k6": [4, 6, 8, 18, 20],
              "k7": [4, 9, 19, 20], "k8a": [4, 5, 10, 16, 18, 19, 20], "k8b": [4, 5, 9, 10, 16, 18, 19, 20],
              "k9": [16, 20]}
# k7 / k8 (docs/c12r-runbook.md §3.7–§3.9): G2 sums (README.md:174–175, ranker_v4b.json), G3 references (ahmed's
# v1fe_sim1x/eval/v1_all{4,5}_b3.json, fold 'all' regime 'ALL'), G3 paired minimum, G4 tolerances, R0 / R1 width
G2_EXPECT = dict(queries=15701, has_truth=11086, rows_truth_groups=1204705, tol=0.005)
G3_REF = {"v1_all4_b3": dict(base=0.9051020733132245, new=0.9156590143752009),
          "v1_all5_b3": dict(base=0.9051020733132245, new=0.9171384487040553)}
G3_TOL, G3_PAIRED_MIN = 0.003, -0.003
G4_TOL = dict(dmrr=0.003, top1=0.95)
N_RANKER_FEATURES = 160                                       # 94 v1 base + 66 of fe_v4/v4b_only.txt
K6_CONSUME = ["out/sim1x/rows_[0-9].npz", "out/sim1x/rows_[0-9]_meta.parquet", "out/sim1x/ctx/*", "out/shard_report.json"]
K6_CONSUME_ROWS = ["out/sim1x/rows_[0-9].npz", "out/sim1x/rows_[0-9]_meta.parquet", "out/shard_report.json"]
K6_DEFAULT = (("casmi-c12r-sim-s01", (0, 1)), ("casmi-c12r-sim-s23", (2, 3)), ("casmi-c12r-sim-s45", (4, 5)))
# k8a saves feats_A / feats_O as one pack per family (featlib.pack_feats; review 28.10: <= 500 output files)
# k5 watchdog: stop at a saved checkpoint when the projected end passes this (session h); --stop-h lowers it so that a
# run started before the weekly reset ends as PARTIAL (resumable) rather than being cut by the quota (29.10)
K5_STOP_H = 11.4
K8A_PACKS = ["out/feats_A/*.c12rpack", "out/feats_O/*.c12rpack"]
# k8a v1 (28.10): at --procs 3 build_feats peaked at 32.2 of 32.9 GB, one pool worker was OOM-killed and Pool.map hung
# until the step timeout (featlib.build_feats: stall watchdog, restart with --procs 1); k7 (model_views) the same, 29.10
BUILD_PROCS = 2
RES_FAMILIES = ["analog_struct", "derivation", "frag2", "fragnet"]
# k9 bundle texts (docs/c12r-runbook.md §3.11): LICENSE = the two full MIT texts; NOTICE = this + the CC BY 4.0 line of
# the DreaMS checkpoint written by the kernel from k1's zenodo_record.json (title / creators verbatim)
LICENSE_TEXT = (AHMED_LICENSE + "\n=== DreaMS architecture port (dreams_ft/dreams_model.py; THIRD_PARTY_NOTICES.txt of "
                "the training code) ===\n" + THIRD_PARTY_NOTICES)
BUNDLE_NOTICE = (
    "casmi-c12r-v4b (kratosyan, Enveda CASMI 2026, c12-R): fe_Dp.pt (D'), ranker_R1.pkl (R1) and the family resources "
    "res/** were produced by us on Kaggle with the MIT-licensed training code of Ahmed Berat Özer "
    "(ahmedberatozer/casmi26-training-code, Copyright (c) 2026 Ahmed Berat Özer; full licence text in LICENSE), patched "
    "byte-wise (ROOT paths, fp16 + GradScaler on T4, CPU fp32 logits in the simulation and the D' view on CPU, "
    "deterministic adduct tie-break; docs/c12r-runbook.md §2.2) — derivative works of that code under the MIT licence. "
    "fe_Dp.pt is fine-tuned from the DreaMS checkpoint below; the DreaMS architecture port carries the MIT licence of "
    "Roman Bushuiev (Copyright (c) 2024; full text in LICENSE). fe_A.pt, fe_B.pt and the code are not part of this "
    "bundle: they stay in ahmedberatozer/casmi26-v4b-models (its own licence notice applies).\n")


# ---------------------------------------------------------------------------------------------------------------------
# Kernel configurations
# ---------------------------------------------------------------------------------------------------------------------
def _ds(ref):
    return dict(kind="dataset", ref=ref)


def _kern(user, slug, consume, pins, accept=("PASS",)):
    ref = f"{user}/{slug}"
    return dict(kind="kernel", ref=ref, verify=True, consume=list(consume), accept=list(accept), pin=pins.get(ref))


def k6_sources(user: str, pins: dict) -> list:
    """Accepted sim1x kernels: [(input name, slug, shards)] covering shards 0–5 once. A slug casmi-c12r-sim-s<digits>
    (+ '-r' per resume) with status PASS; of two kernels with the same shards the later resume (longer slug) wins.
    Without any pin: the default packing s01 / s23 / s45 (DRAFT build)."""
    import re
    rx = re.compile(r"^casmi-c12r-sim-s(\d{1,6})((?:-r)*)$")
    acc = {}
    for ref, v in pins.items():
        own, _, slug = ref.partition("/")
        m = rx.match(slug)
        if own != user or not m or v.get("status") != "PASS":
            continue
        sh = tuple(int(c) for c in m.group(1))
        if sh not in acc or len(slug) > len(acc[sh]):
            acc[sh] = slug
    if not acc:
        acc = {sh: slug for slug, sh in K6_DEFAULT}
    cover = sorted(x for sh in acc for x in sh)
    if cover != list(range(6)):
        raise ValueError(f"k6 pins cover shards {cover}, not 0–5 once: {acc}")
    return [(f"K6S{''.join(map(str, sh))}", slug, list(sh)) for sh, slug in sorted(acc.items())]


def k6_device(user: str, pins: dict, slugs) -> str | None:
    """Device of the accepted simulation (pins 'device', written by release k6): one value for all shards."""
    devs = {(pins.get(f"{user}/{s}") or {}).get("device") for s in slugs}
    if len(devs) > 1:
        raise ValueError(f"k6 shards on different devices {devs}: the D' view must follow one device")
    return devs.pop()


def accepted_source(user: str, pins: dict, kernel: str, override: str | None = None) -> str:
    """Slug of the accepted (PASS) kernel <SLUGS[kernel]>, its resume <slug>-r(-r…) or a repeat <slug>-v<N>; several ->
    ValueError (pass --<kernel>-slug); none -> the base slug (its pin, if any, is not PASS: the build is a DRAFT)."""
    import re
    if override:
        return override
    rx = re.compile(rf"^{re.escape(SLUGS[kernel])}(?:-r|-v\d+)*$")
    c = sorted(ref.partition("/")[2] for ref, v in pins.items()
               if ref.startswith(f"{user}/") and rx.match(ref.partition("/")[2]) and v.get("status") == "PASS")
    if len(c) > 1:
        raise ValueError(f"several accepted {kernel} kernels {c}: pass --{kernel}-slug")
    return c[0] if c else SLUGS[kernel]


def k5_source(user: str, pins: dict, override: str | None = None) -> str:
    """Slug of the accepted fe_D' kernel (casmi-c12r-fed, its resume -r or a -v2 repeat); several -> --k5-slug."""
    return accepted_source(user, pins, "k5", override)


def config(kernel: str, user: str = USER, *, shards=(0,), device: str = "gpu", grad_ckpt: bool = True,
           resume_from: str | None = None, slug: str | None = None, g1_gates: dict | None = None,
           k5_slug: str | None = None, k7_slug: str | None = None, k8a_slug: str | None = None,
           stop_h: float | None = None) -> dict:
    pins = kernel_pins()
    k0 = lambda consume: _kern(user, SLUGS["k0"], consume, pins)
    k2 = lambda: _kern(user, SLUGS["k2"], ["out/data/*"], pins)
    k1 = lambda: _kern(user, SLUGS["k1"], ["out/ssl_model.ckpt", "out/zenodo_record.json"], pins)
    rdk = _ds(RDK)
    cfg = dict(kernel=kernel, user=user, module=MODULE[kernel], notice=NOTICE, deviations=DEVIATIONS[kernel],
               seeds=SEEDS, weights_only_false=WEIGHTS_ONLY_FALSE.get(kernel, []),
               patches={v: dict(file=s["file"], orig_sha=s["orig_sha"], sha_after=s["sha_after"], patches=s["patches"])
                        for v, s in PATCH_SETS.items()},
               builder=dict(script="scripts/prepare_kaggle_c12r.py", runbook="docs/c12r-runbook.md"))
    T = lambda **kw: {k: int(v * 60) for k, v in kw.items()}                    # minutes -> seconds
    if kernel == "k0":
        cfg.update(slug=SLUGS["k0"], inputs=dict(TC=_ds(TC), SC=_ds(SC), POOL=_ds(POOL), V4B=_ds(V4B),
                                                 A4PT=dict(kind="kernel", ref=f"{user}/{A4PT}", verify=False)),
                   a4r_glob="**/models/A4R.json", tc_n_files_listing=TC_N_FILES_LISTING, pins_ahmed=ahmed_pins())
    elif kernel == "k1":
        cfg.update(slug=SLUGS["k1"], inputs=dict(MIR=_ds(MIR)),
                   gd=dict(record_url="https://zenodo.org/api/records/10997887", host="zenodo.org",
                           file_key="ssl_model.ckpt", size=SSL_BYTES, sha256=SSL_SHA256, mir_rel="weights/ssl_model.ckpt"))
    elif kernel == "k2":
        cfg.update(slug=SLUGS["k2"],
                   inputs=dict(COMP=dict(kind="competition", ref=COMPETITION), SC=_ds(SC), RDK=rdk,
                               K0=k0(K0_CODE + [f"{SNAP}/pool/train_structs.parquet", f"{SNAP}/pool/fp_bits.npy",
                                                f"{SNAP}/pool/pool_meta.parquet"])),
                   layout=code_layout() + [_ln("COMP", "train.parquet", "data/train.parquet"),
                                           _ln("K0", f"{SNAP}/pool/pool_meta.parquet", "work/pool_meta.parquet")],
                   pins_sc=sc_pins(), timeouts=T(s01=180, s03=90, s04=60, s05=30, s06=30),
                   expect=dict(spectra=2539608, peaks=133228108, nm_nan=339, structures=275810,
                               folds={"np": 250, "nplib": 3000, "syn": 1500, "plusk": 600}, evalq_total=15517,
                               evalq={"np_merged": 380, "np_single": 1184, "nplib_merged": 3818, "nplib_single": 8673,
                                      "npo_merged": 466, "npo_single": 996}, np_split={"dev": 125, "lock": 125}))
    elif kernel == "k2r":
        cfg.update(slug=SLUGS["k2r"],
                   inputs=dict(RDK=rdk, K0=k0(K0_CODE + [f"{SNAP}/pool/*", f"{SNAP}/v4b/code/fe_v4/res/*"]), K2=k2()),
                   layout=code_layout() + data_layout() + [_mk("work/analysis/fe_v4/res")],
                   timeouts=dict(T(default=90, r02_frag2_f1=150, r03_analog_rec=120, r04_analog_str=120,
                                   r05_fragnet_rec=90, r08_fragnet_featB=120, r11_priors_build=180)),
                   expect=dict(priors=dict(parents=30000, rows=3378874, found=36145, rows_after=3378502,
                                           parents_with_products=29994, found_tables=36145),
                               fragnet_mrr=0.7712, fragnet_tol=0.005))
    elif kernel in ("k3", "k4c"):
        cpu = kernel == "k4c"
        inputs = dict(RDK=rdk, K0=k0(K0_SIM), K2=k2())
        if not cpu:
            inputs["K1"] = k1()
        plan = ([["S1", 0, 15], ["S2a", 1, 15], ["S2b", 2, 15]] if cpu else
                [["S1", 0, 35], ["S2a", 1, 25], ["S2b", 2, 25], ["S3a", 3, 20], ["S3b", 4, 20], ["S3c", 5, 20],
                 ["S1c", 0, 20]])
        cfg.update(slug=SLUGS[kernel], mode="cpu" if cpu else "gpu", inputs=inputs,
                   layout=code_layout(cpu_sim=cpu) + data_layout() + models_layout() + RES_AHMED + ([] if cpu else SSL),
                   probe_dir="/tmp/c12r/probe", folds=FOLDS_SIM, shard_sizes=SHARD_SIZES, sim_seed=20261027,
                   sim_plan=plan, part_every=10, sim_expect=SIM_EXPECT, fams=FAMS,
                   timeouts=T(p0=20, p1=40, p2=40, p1c=40, sim=150 if cpu else 75, b1=45, self_test=15, gv=40, g1=40))
        if not cpu:
            cfg.update(ssl_sha256=SSL_SHA256, trainer_args=TRAINER_ARGS,
                       ref_logs=dict(P0="dreams_ft/logs/probe_p60_bs128_ckpt.log", pilot="dreams_ft/logs/pilot_d1.txt"),
                       g1_models=["A=fpnet:work/fpnet_a.pt", "B=fpnet:work/fpnet_b.pt",
                                  f"D=dreams:{DFT}/s2/pilot_d1_step20k_ema.pt"],
                       g1_sets=["A", "B", "D", "A+B", "A+B+D"], g1_ref=G1_REF, g1_tol=0.003,
                       d_path=f"{DFT}/s2/pilot_d1_step20k_ema.pt")
    elif kernel == "k5":
        args = list(K5_ARGS)
        allowed = ["attn_bf16", "save_every"]
        if not grad_ckpt:                                     # k3 decision (deviation 14)
            args.remove("--grad_ckpt"); args[args.index("--mem_cap_gb") + 1] = "14"
            allowed += ["grad_ckpt", "mem_cap_gb"]
        inputs = dict(K0=k0(K0_CODE + [f"{SNAP}/pool/*", f"{SNAP}/v4b/fe_A.pt", f"{SNAP}/v4b/fe_B.pt",
                                       f"{SNAP}/v4b/fe_D.pt"]), K1=k1(), K2=k2())
        if resume_from:
            inputs["K5PREV"] = _kern(user, resume_from, ["out/ckpt/*", "out/logs_train/*", "out/runs.jsonl", "out/logs/*"],
                                     pins, accept=("PARTIAL",))
        # a resumed run gets <previous slug>-r (fed -> fed-r -> fed-r-r): never the slug of the kernel it mounts
        cfg.update(slug=slug or (resume_from + "-r" if resume_from else SLUGS["k5"]), inputs=inputs, resume_from=resume_from,
                   layout=code_layout() + data_layout() + models_layout(with_d=False) + SSL, ssl_sha256=SSL_SHA256,
                   train_args=args, steps=20000, bs=128, log_every=200, stop_h=stop_h or K5_STOP_H,
                   hard_timeout_h=(stop_h or K5_STOP_H) + 0.2,
                   meta_allowed_args=allowed, g1_gates=dict(g1_gates or G1_GATES),
                   timeouts=T(extract=20, meta_cmp=20, g1=45))
    elif kernel == "k6":
        cpu = device == "cpu"
        shards = sorted({int(s) for s in shards})
        assert shards and all(0 <= s < 6 for s in shards) and len(shards) <= 3, shards
        inputs = dict(RDK=rdk, K0=k0(K0_SIM), K2=k2())
        if resume_from:
            inputs["K6PREV"] = _kern(user, resume_from, ["out/sim1x/*"], pins, accept=("PARTIAL",))
        cfg.update(slug=slug or (resume_from + "-r" if resume_from else SLUGS["k6"] + "".join(map(str, shards))),
                   inputs=inputs, device="cpu" if cpu else "gpu", shards=shards, resume_from=resume_from,
                   layout=code_layout(cpu_sim=cpu) + data_layout() + models_layout() + RES_AHMED,
                   folds=FOLDS_SIM, shard_sizes=SHARD_SIZES, sim_expect=SIM_EXPECT,
                   shard_queries_ref=SHARD_QUERIES_REF, budget_h=11.0)
        if cpu:
            cfg["deviations"] = sorted(set(cfg["deviations"]) | {7})
    elif kernel in ("k7", "k8a", "k8b"):
        k6s = k6_sources(user, pins)
        k6in = {n: _kern(user, sl, K6_CONSUME_ROWS if kernel == "k8b" else K6_CONSUME, pins) for n, sl, _ in k6s}
        common = dict(k6=[dict(name=n, ref=f"{user}/{sl}", shards=sh) for n, sl, sh in k6s], g2_expect=G2_EXPECT)
        if kernel == "k7":
            dev = k6_device(user, pins, [sl for _, sl, _ in k6s]) or "cpu"      # runbook §3.8: k7 follows k6
            cpu = dev == "cpu"
            inputs = dict(RDK=rdk, K0=k0(K0_CODE + [f"{SNAP}/pool/*", f"{SNAP}/v4b/fe_D.pt"]), K2=k2(),
                          K5=_kern(user, k5_source(user, pins, k5_slug), ["out/fe_Dp.pt", "out/g1.json"], pins), **k6in)
            if resume_from:                                   # PARTIAL k7: its finished out/ctx_Dp files (§3.8)
                inputs["K7PREV"] = _kern(user, resume_from, ["out/ctx_Dp/*"], pins, accept=("PARTIAL",))
            cfg.update(slug=slug or (resume_from + "-r" if resume_from else SLUGS["k7"]), resume_from=resume_from,
                       device=dev, inputs=inputs, layout=code_layout(cpu_sim=cpu) + data_layout(),
                       dview_procs=2, build_procs=BUILD_PROCS, gv_files_per_shard=2, gv2_tol=1e-6,
                       k6_devices={sl: (pins.get(f"{user}/{sl}") or {}).get("device") for _, sl, _ in k6s},
                       timeouts=T(gv=150 if cpu else 45, gv2=45, feats=120), **common)
            if cpu:
                cfg["deviations"] = sorted(set(cfg["deviations"]) | {7})
        elif kernel == "k8a":
            inputs = dict(RDK=rdk, K0=k0(K0_CODE + [f"{SNAP}/pool/*", f"{SNAP}/v4b/code/fe_v4/res/*",
                                                    f"{SNAP}/v4b/ranker_v4b.pkl"]), K2=k2(),
                          K2R=_kern(user, SLUGS["k2r"], ["out/res/*"], pins), **k6in)
            if resume_from:                                   # FAIL / ERROR / PARTIAL k8a: its feature packs (§3.9)
                inputs["K8APREV"] = _kern(user, resume_from, K8A_PACKS, pins, accept=("FAIL", "ERROR", "PARTIAL"))
            cfg.update(slug=slug or (resume_from + "-r" if resume_from else SLUGS["k8a"]), resume_from=resume_from,
                       inputs=inputs, layout=code_layout() + data_layout() + RES_AHMED,
                       g3_ref=G3_REF, g3_tol=G3_TOL, g3_paired_min=G3_PAIRED_MIN, g4=G4_TOL,
                       n_features=N_RANKER_FEATURES, build_procs=BUILD_PROCS,
                       timeouts=T(meta=20, res_derivation=45, self_test=15, feats_A=330, feats_O=270, ranker=120, g4=60,
                                  evalfe_base=180, evalfe=150), **common)
        else:
            inputs = dict(RDK=rdk, K0=k0(K0_CODE + [f"{SNAP}/pool/pool_meta.parquet", f"{SNAP}/v4b/ranker_v4b.pkl"]),
                          K8A=_kern(user, accepted_source(user, pins, "k8a", k8a_slug),
                                    K8A_PACKS + ["out/feats_O_links.json", "out/eval/*", "out/ranker_R0.pkl",
                                                 "out/ranker_R0.json"], pins),
                          K7=_kern(user, accepted_source(user, pins, "k7", k7_slug), ["out/feats_Dp/*", "out/gv.json"],
                                   pins), **k6in)
            cfg.update(slug=SLUGS["k8b"], inputs=inputs,
                       layout=code_layout() + [_ln("K0", f"{SNAP}/pool/pool_meta.parquet", "work/pool_meta.parquet")],
                       g3_paired_min=G3_PAIRED_MIN, n_features=N_RANKER_FEATURES,
                       timeouts=T(evalfe=150, ranker=120, g4=60), **common)
    elif kernel == "k9":
        v4b = ahmed_pins()["V4B"]
        inputs = dict(K0=k0([f"{SNAP}/v4b/MANIFEST.json"]), K1=_kern(user, SLUGS["k1"], ["out/zenodo_record.json"], pins),
                      K2R=_kern(user, SLUGS["k2r"], ["out/res/*"], pins),
                      K5=_kern(user, k5_source(user, pins, k5_slug), ["out/fe_Dp.pt"], pins),
                      K8A=_kern(user, accepted_source(user, pins, "k8a", k8a_slug),
                                ["out/res_O/derivation/parity_fixture.pkl"], pins),
                      K8B=_kern(user, SLUGS["k8b"], ["out/ranker_R1.pkl", "out/ranker_R1.json"], pins))
        cfg.update(slug=SLUGS["k9"], inputs=inputs, v4b_dataset=V4B,
                   v4b_pins={n: v4b[n][0] for n in ("fe_A.pt", "fe_B.pt")}, license_text=LICENSE_TEXT,
                   bundle_notice=BUNDLE_NOTICE, n_features=N_RANKER_FEATURES, res_families=RES_FAMILIES)
    else:
        raise ValueError(f"unknown kernel {kernel}")
    missing = [n for n, s in cfg["inputs"].items() if s["kind"] == "kernel" and s.get("verify")
               and (not s.get("pin") or s["pin"].get("status") not in s.get("accept", ["PASS"]))]
    if kernel == "k2" and not cfg["pins_sc"]:
        missing.append("SC pins (scripts/ahmed_speccache_sha.json)")
    cfg["draft"] = bool(missing)
    cfg["draft_missing"] = missing
    return cfg


def is_gpu(cfg: dict) -> bool:
    return cfg["kernel"] in ("k3", "k5") or (cfg["kernel"] in ("k6", "k7") and cfg["device"] == "gpu")


def kernel_metadata(cfg: dict) -> dict:
    user = cfg["user"]
    ds = [s["ref"] for s in cfg["inputs"].values() if s["kind"] == "dataset"]
    ks = [s["ref"] for s in cfg["inputs"].values() if s["kind"] == "kernel"]
    comp = [s["ref"] for s in cfg["inputs"].values() if s["kind"] == "competition"]
    gpu = is_gpu(cfg)
    meta = {"id": f"{user}/{cfg['slug']}", "title": cfg["slug"], "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": cfg["kernel"] == "k1", "dataset_sources": sorted(ds), "competition_sources": comp,
            "kernel_sources": sorted(ks), "model_sources": [], "docker_image": GOOD_IMAGE}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    return meta


RUN_TEMPLATE = '''"""c12-R __KERNEL__ __SLUG__ (kratosyan; built by scripts/prepare_kaggle_c12r.py, docs/c12r-runbook.md).
__DOC__
__ATTRIB__
Private notebook. Do not edit by hand: rebuild with the builder (CFG / LIB are generated)."""
import hashlib
import os
import sys

CFG = __CONFIG__

LIB = __LIB__

LIB_SHA = __LIB_SHA__

LIBDIR = os.environ.get("C12R_LIB", "/tmp/c12r/lib")
os.makedirs(LIBDIR, exist_ok=True)
for _n in sorted(LIB):
    _b = LIB[_n].encode("utf-8")
    _h = hashlib.sha256(_b).hexdigest()
    assert _h == LIB_SHA[_n], ("C12R LIB sha256 mismatch", _n, _h)
    with open(os.path.join(LIBDIR, _n + ".py"), "wb") as _f:
        _f.write(_b)
    print("C12R LIB", _n, _h[:12], len(_b), flush=True)
sys.path.insert(0, LIBDIR)
import c12r_driver  # noqa: E402

c12r_driver.main(CFG)
'''


def run_source(cfg: dict) -> str:
    lib = lib_sources(cfg["kernel"])
    lib_sha = {n: hashlib.sha256(s.encode("utf-8")).hexdigest() for n, s in lib.items()}
    doc = (sys.modules[__name__].__doc__ or "").split("\n")
    line = next((ln.strip() for ln in doc if ln.strip().startswith(cfg["kernel"] + " ")), "")
    src = (RUN_TEMPLATE.replace("__KERNEL__", cfg["kernel"]).replace("__SLUG__", cfg["slug"])
           .replace("__DOC__", line + (" DRAFT build: missing pins " + ", ".join(cfg["draft_missing"])
                                       if cfg["draft"] else ""))
           .replace("__ATTRIB__", ATTRIBUTION_DOC)
           .replace("__LIB_SHA__", pprint.pformat(lib_sha, width=120, sort_dicts=True))
           .replace("__LIB__", pprint.pformat(lib, width=120, sort_dicts=True))
           .replace("__CONFIG__", pprint.pformat(cfg, width=120, sort_dicts=True)))
    compile(src, "run.py", "exec")
    return src


def folder_name(cfg: dict) -> str:
    return "casmi_c12r_" + cfg["slug"].replace("casmi-c12r-", "").replace("-", "_")


def build(kernel: str, user: str = USER, out_root: Path | None = None, **kw) -> Path:
    cfg = config(kernel, user, **kw)
    d = Path(out_root or DEFAULT_OUT) / folder_name(cfg)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run.py").write_text(run_source(cfg), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(cfg), indent=1) + "\n")
    return d


# ---------------------------------------------------------------------------------------------------------------------
# release: downloaded small outputs of an accepted kernel -> pins (§1.2, §1.3)
# ---------------------------------------------------------------------------------------------------------------------
def _out_dir(path: Path) -> Path:
    p = Path(path)
    return p / "out" if (p / "out" / "manifest.json").is_file() else p


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def g0_local(tc_sha: dict, ahmed_code: Path) -> dict:
    """G0 (§3.1): every TC file hashed on Kaggle by k0 = the same file of the local copy of 23.10 (bytes only)."""
    local = {str(p.relative_to(ahmed_code)): p for p in sorted(Path(ahmed_code).rglob("*")) if p.is_file()}
    kag = tc_sha["files"]
    diff = sorted(r for r in set(kag) & set(local) if _sha_file(local[r]) != kag[r]["sha256"])
    return dict(n_kaggle=len(kag), n_local=len(local), only_kaggle=sorted(set(kag) - set(local)),
                only_local=sorted(set(local) - set(kag)), diff=diff,
                ok=not diff and set(kag) == set(local))


def release(kernel: str, out: Path, version: int, user: str = USER, slug: str | None = None,
            accept=("PASS",), ahmed_code: Path | None = None, pins_path: Path | None = None, write: bool = True) -> dict:
    o = _out_dir(out)
    man, gates = load_json(o / "manifest.json"), load_json(o / "gates.json")
    if not man or not gates:
        raise ValueError(f"no manifest.json / gates.json in {o}")
    slug = slug or man.get("slug")
    if man.get("kernel") != kernel or gates.get("run_id") != man.get("run_id"):
        raise ValueError(f"{o}: kernel {man.get('kernel')} / run_id mismatch")
    if gates.get("status") not in accept:
        raise ValueError(f"{o}: status {gates.get('status')} not in {list(accept)}")
    for rel in ("out/gates.json",):
        if man["files"][rel]["sha256"] != _sha_file(o / "gates.json"):
            raise ValueError(f"{o}: gates.json sha != manifest")
    entry = dict(version=int(version), run_id=man["run_id"], status=gates["status"],
                 files={r: v["sha256"] for r, v in sorted(man["files"].items())})
    extra = {}
    if kernel == "k0":
        tc, sc, a4r = load_json(o / "tc_sha.json"), load_json(o / "sc_sha.json"), load_json(o / "a4r_sha.json")
        if ahmed_code is None:
            raise ValueError("release k0 needs --ahmed-code (local copy of casmi26-training-code) for G0")
        g0 = g0_local(tc, Path(ahmed_code))
        if not g0["ok"]:
            raise ValueError(f"G0 FAIL: TC differs from the local copy: {json.dumps(g0)[:2000]}")
        src = dict(kernel=f"{user}/{slug}", kernel_version=int(version), run_id=man["run_id"])
        extra = dict(tc=dict(format=1, **src, dataset=TC, n_files=tc["n_files"], bytes=tc["bytes"], g0=g0,
                             files=tc["files"]),
                     sc=dict(format=1, **src, dataset=SC, n_files=sc["n_files"], bytes=sc["bytes"], files=sc["files"]))
        entry["a4r"] = a4r
    if kernel == "k6":                                        # k7 runs on the device of the simulation (§3.8)
        devs = set((man.get("devices") or {}).values())
        entry["device"] = ("cpu" if devs == {"cpu"} else
                           "gpu" if devs and all(str(d).startswith("cuda") for d in devs) else None)
        if entry["device"] is None:
            raise ValueError(f"{o}: k6 devices {sorted(devs)} are not one device")
    if kernel == "k7":
        entry["device"] = (man.get("devices") or {}).get("device")
    if write:
        pins_path = Path(pins_path or PINS)                   # resolved at call time (tests patch PINS)
        pins = load_json(pins_path, {"format": 1, "kernels": {}})
        pins["kernels"][f"{user}/{slug}"] = entry
        Path(pins_path).write_text(json.dumps(pins, indent=1, sort_keys=True) + "\n")
        if kernel == "k0":
            TC_SHA.write_text(json.dumps(extra["tc"], indent=1, sort_keys=True) + "\n")
            SC_SHA.write_text(json.dumps(extra["sc"], indent=1, sort_keys=True) + "\n")
    return dict(entry=entry, **extra)


# ---------------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("kernel", choices=KERNELS)
    b.add_argument("--user", default=USER)
    b.add_argument("--out-root", default=None)
    b.add_argument("--shards", default="0", help="k6: comma list (1–3 shards)")
    b.add_argument("--device", choices=["gpu", "cpu"], default="gpu", help="k6: simulation device")
    b.add_argument("--no-grad-ckpt", action="store_true", help="k5: k3 decided without --grad_ckpt (mem cap 14)")
    b.add_argument("--resume-from", default=None,
                   help="k5 / k6 / k7: slug of the interrupted kernel (PARTIAL); k8a: of a FAIL / ERROR / PARTIAL one")
    b.add_argument("--slug", default=None)
    b.add_argument("--g1-gates", default=None, help="k5: JSON overriding the G1 thresholds (relative G1, §3.5)")
    b.add_argument("--stop-h", type=float, default=None,
                   help=f"k5: watchdog stop (h of session) instead of {K5_STOP_H}, to fit the remaining GPU quota")
    b.add_argument("--k5-slug", default=None, help="k7 / k9: the accepted fe_D' kernel if not unique in the pins")
    b.add_argument("--k7-slug", default=None, help="k8b: the accepted k7 kernel if not unique in the pins")
    b.add_argument("--k8a-slug", default=None, help="k8b / k9: the accepted k8a kernel if not unique in the pins")
    ba = sub.add_parser("build-all")
    ba.add_argument("--user", default=USER)
    ba.add_argument("--out-root", default=None)
    r = sub.add_parser("release")
    r.add_argument("kernel", choices=KERNELS)
    r.add_argument("--out", required=True)
    r.add_argument("--version", type=int, required=True)
    r.add_argument("--user", default=USER)
    r.add_argument("--slug", default=None)
    r.add_argument("--partial", action="store_true", help="accept status PARTIAL (input of a -r kernel)")
    r.add_argument("--resume-input", action="store_true",
                   help="accept any status (PARTIAL / FAIL / ERROR): the pin only feeds --resume-from of k7 / k8a")
    r.add_argument("--ahmed-code", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        kw = {}
        if a.kernel == "k6":
            kw.update(shards=[int(x) for x in a.shards.split(",")], device=a.device)
        if a.kernel in ("k5", "k6", "k7", "k8a"):
            kw.update(resume_from=a.resume_from, slug=a.slug)
        if a.kernel == "k5":
            kw.update(grad_ckpt=not a.no_grad_ckpt, g1_gates=json.loads(a.g1_gates) if a.g1_gates else None,
                      stop_h=a.stop_h)
        if a.kernel in ("k7", "k9"):
            kw.update(k5_slug=a.k5_slug)
        if a.kernel in ("k8b", "k9"):
            kw.update(k8a_slug=a.k8a_slug)
        if a.kernel == "k8b":
            kw.update(k7_slug=a.k7_slug)
        d = build(a.kernel, a.user, Path(a.out_root) if a.out_root else None, **kw)
        cfg = config(a.kernel, a.user, **kw)
        print(f"build {a.kernel}: {d}" + (f"  [DRAFT: missing pins {cfg['draft_missing']}]" if cfg["draft"] else ""))
        return d
    if a.cmd == "build-all":
        out = []
        for k in KERNELS:
            d = build(k, a.user, Path(a.out_root) if a.out_root else None)
            cfg = config(k, a.user)
            print(f"build {k}: {d}" + (f"  [DRAFT: missing pins {cfg['draft_missing']}]" if cfg["draft"] else ""))
            out.append(d)
        return out
    acc = (("PASS", "PARTIAL", "FAIL", "ERROR") if a.resume_input else ("PASS", "PARTIAL") if a.partial else ("PASS",))
    if a.resume_input and a.kernel not in ("k7", "k8a"):
        raise SystemExit("--resume-input: only k7 / k8a outputs feed a resumed kernel")
    rel = release(a.kernel, Path(a.out), a.version, a.user, a.slug, acc, Path(a.ahmed_code) if a.ahmed_code else None)
    print(f"release {a.kernel}: run_id {rel['entry']['run_id']} status {rel['entry']['status']}, "
          f"{len(rel['entry']['files'])} files -> {PINS}")
    return rel


if __name__ == "__main__":
    main()
