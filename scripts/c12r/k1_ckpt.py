"""k1 casmi-c12r-dreams-ckpt (docs/c12r-runbook.md §3.2): the official DreaMS ssl_model.ckpt from Zenodo record 10997887
(CC BY 4.0). CPU, internet ON (the only c12-R kernel with internet). Stdlib only (urllib / hashlib).

Exactly two URLs on zenodo.org, no redirects followed:
  1. GET https://zenodo.org/api/records/10997887 -> out/zenodo_record.json (verbatim; the only source of the md5);
  2. GET the file link of ssl_model.ckpt from that record (host zenodo.org, https) -> out/ssl_model.ckpt, sha256 + md5
     on the fly; up to 3 attempts on network errors (same URL).
Gate GD: size 1392710212, sha256 = pin (README of ahmed, known before the download), md5 = Zenodo. Otherwise the file is
deleted and the kernel reports GD FAIL. The MIR copy (ahmedberatozer/casmi26-dreams-ssl-readiness-v1) is hashed for the
report only.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import c12r_driver as D


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused -> {newurl}", headers, fp)


def opener():
    return urllib.request.build_opener(NoRedirect)


def check_url(url: str, host: str) -> None:
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.hostname != host:
        raise D.C12RFail(f"GD FAIL: url {url!r} is not https://{host}/...")


def pick_file(record: dict, key: str) -> dict:
    """The file entry `key` of a Zenodo record (InvenioRDM: files = list of {key, size, checksum, links})."""
    files = record.get("files")
    if isinstance(files, dict):                              # some API versions: {"entries": {key: {...}}}
        files = list((files.get("entries") or {}).values())
    hits = [f for f in (files or []) if f.get("key") == key or f.get("filename") == key]
    if len(hits) != 1:
        raise D.C12RFail(f"GD FAIL: {len(hits)} entries named {key!r} in the record")
    f = hits[0]
    links = f.get("links") or {}
    link = links.get("content") or links.get("download") or links.get("self")
    checksum = str(f.get("checksum", ""))
    if not checksum.startswith("md5:"):
        raise D.C12RFail(f"GD FAIL: checksum {checksum!r} is not md5")
    return dict(size=int(f.get("size", f.get("filesize", -1))), md5=checksum[4:], link=link)


def main(cfg: dict, run: D.Run) -> str:
    g = cfg["gd"]
    requests = []
    ua = {"User-Agent": "casmi-c12r-k1 (Kaggle notebook; one-time download of the DreaMS checkpoint)"}
    # 1. record JSON (verbatim)
    check_url(g["record_url"], g["host"])
    t = time.time()
    with opener().open(urllib.request.Request(g["record_url"], headers=ua), timeout=120) as r:
        code = r.status; body = r.read()
    requests.append(dict(url=g["record_url"], status=code, bytes=len(body), secs=round(time.time() - t, 1)))
    with open(os.path.join(D.OUT, "zenodo_record.json"), "wb") as f:
        f.write(body)
    rec = json.loads(body.decode("utf-8"))
    fe = pick_file(rec, g["file_key"])
    meta = rec.get("metadata") or {}
    title = meta.get("title"); creators = [c.get("name") or (c.get("person_or_org") or {}).get("name")
                                           for c in (meta.get("creators") or [])]
    lic = (meta.get("license") or {}).get("id") if isinstance(meta.get("license"), dict) else meta.get("license")
    D.log("zenodo record:", title, creators, "license", lic, "file", fe)
    if fe["size"] != g["size"]:
        raise D.C12RFail(f"GD FAIL: record size {fe['size']} != {g['size']}")
    if not fe["link"]:
        raise D.C12RFail("GD FAIL: no file link in the record")
    check_url(fe["link"], g["host"])
    # 2. the file, no redirects, sha256 + md5 on the fly
    dst = os.path.join(D.OUT, "ssl_model.ckpt")
    sha = md5 = None; n = 0; last_err = None
    for attempt in range(1, 4):
        t = time.time(); h = hashlib.sha256(); m = hashlib.md5(); n = 0
        try:
            with opener().open(urllib.request.Request(fe["link"], headers=ua), timeout=600) as r, open(dst, "wb") as f:
                code = r.status
                for b in iter(lambda: r.read(1 << 22), b""):
                    h.update(b); m.update(b); f.write(b); n += len(b)
            requests.append(dict(url=fe["link"], status=code, bytes=n, secs=round(time.time() - t, 1), attempt=attempt))
            sha, md5 = h.hexdigest(), m.hexdigest()
            break
        except urllib.error.HTTPError as e:
            requests.append(dict(url=fe["link"], status=e.code, error=str(e.reason), attempt=attempt))
            if 300 <= e.code < 400:
                if os.path.exists(dst):
                    os.remove(dst)
                raise D.C12RFail(f"GD FAIL: redirect {e.code} {e.reason} (ask the user)")
            last_err = e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            requests.append(dict(url=fe["link"], error=repr(e), attempt=attempt))
            last_err = e
        time.sleep(30)
    if sha is None:
        if os.path.exists(dst):
            os.remove(dst)
        raise D.C12RFail(f"GD FAIL: download failed after 3 attempts: {last_err!r}")
    urls = sorted({q["url"] for q in requests})
    ok_size = n == g["size"]; ok_sha = sha == g["sha256"]; ok_md5 = md5 == fe["md5"]
    run.gate("GD", ok_size and ok_sha and ok_md5 and len(urls) == 2, bytes=n, sha256=sha, md5=md5, md5_zenodo=fe["md5"],
             sha256_pin=g["sha256"], urls=urls)
    # MIR copy: report only
    mir = None
    try:
        root = D.find_root("dataset", cfg["inputs"]["MIR"]["ref"])
        p = os.path.join(root, g["mir_rel"])
        if os.path.isfile(p):
            mir = dict(path=g["mir_rel"], bytes=os.path.getsize(p), sha256=D.sha256_file(p))
    except D.C12RFail as e:
        mir = dict(error=str(e))
    if not run.gates["GD"]["ok"]:
        os.remove(dst)
        status = "FAIL"
    else:
        with open(dst + ".sha256", "w") as f:
            f.write(f"{sha}  ssl_model.ckpt\n")
        status = "PASS"
    attrib = (f"{title} ({'; '.join(c for c in creators if c)}), Zenodo record 10997887, "
              f"https://zenodo.org/records/10997887, licensed under CC BY 4.0 "
              f"(https://creativecommons.org/licenses/by/4.0/).")
    prov = [
        "ssl_model.ckpt - provenance (kratosyan, c12-R k1, docs/c12r-runbook.md §3.2)",
        f"source: {fe['link']} (Zenodo record 10997887, file {g['file_key']})",
        f"record: {g['record_url']} (saved verbatim as zenodo_record.json)",
        f"license (record metadata): {lic}",
        f"attribution: {attrib} Unmodified copy (the fine-tuned derivative is produced by c12-R k5).",
        f"bytes {n}; sha256 {sha}; md5 {md5}",
        f"independent check: sha256 pin {g['sha256']} and size {g['size']} from the README of ahmedberatozer/"
        f"casmi26-training-code (known before the download): {'MATCH' if ok_sha and ok_size else 'MISMATCH'}",
        f"md5 {fe['md5']} comes from the same Zenodo record fetched in this kernel; it only checks the transfer: "
        f"{'MATCH' if ok_md5 else 'MISMATCH'}",
        "requests (exactly these URLs, no redirects followed):",
    ] + [f"  {json.dumps(q, sort_keys=True)}" for q in requests] + [
        f"MIR copy (report only): {json.dumps(mir, sort_keys=True)}",
        f"status: {status}"]
    with open(os.path.join(D.OUT, "PROVENANCE.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(prov) + "\n")
    D.write_notice(cfg, "DreaMS SSL checkpoint: " + attrib)
    D.write_json(os.path.join(D.OUT, "k1_report.json"),
                 dict(title=title, creators=creators, license=lic, file=fe, bytes=n, sha256=sha, md5=md5,
                      requests=requests, mir=mir, status=status))
    return status
