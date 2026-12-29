#!/usr/bin/env python3
"""Full-data pipeline: every master binpack -> verified .tsv.zst, binpack deleted.

Datasets whose on-disk binpacks were corrupted by the old downloader's
unverified Range resume (data_pv, dfrc, multinet, T60T70: larger than their
HF sizes) are re-downloaded fresh at exact catalog size and reconverted;
the contaminated pre-existing TSVs are replaced only after the new .zst
verifies (convert_binpack_zst exit 0 + row cross-check). The other
binpacks match their catalog sizes and are converted as-is. lc0d was
converted and verified separately (561,562,858 rows) before this existed
and is skipped here via its marker-compatible handling below (zst exists,
binpack already deleted).

Resume-safe: a <output>.done.json marker is written after a verified
conversion and before the binpack is deleted. Re-running skips marked
datasets (cleaning up any leftover binpack), discards stale .part files,
and stops at the first failure with the binpack kept.

Run under the supervisor:
  python tools/jobrun.py --log logs/full_pipeline.log --max-seconds 259200 \
      --stall-seconds 1800 -- python tools/full_pipeline.py
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = r"F:\rookchess\data"
TSV = os.path.join(DATA, "tsv")
# Overflow: completed .zst files may be relocated here when F: runs low
# (currently full_multinet.tsv.zst). Done-checks accept either location;
# training reads the D: path for relocated files.
ALT_TSV = r"D:\rookchess\data\tsv"

CATALOG = {
    "T60T70wIsRightFarseer.binpack": 32981564118,
    "data_pv-2_diff-100_nodes-5000.binpack": 31580023731,
    "dfrc_n5000.binpack": 37483192507,
    "multinet_pv-2_diff-100_nodes-5000.binpack": 27640096171,
}

# (key, binpack, zst, redownload_if_wrong_size, corrupt_tsv_to_replace)
STEPS = [
    ("lc0b", "selfplay-lc0-2026-09-26-b-2.1b.binpack", "full_lc0b.tsv.zst", False, None),
    ("fishpack32", "fishpack32.binpack", "full_fishpack32.tsv.zst", False, None),
    ("farseer76", "farseerT76.binpack", "full_farseer76.tsv.zst", False, None),
    ("multinet", "multinet_pv-2_diff-100_nodes-5000.binpack", "full_multinet.tsv.zst", True, None),
    ("lc0", "selfplay-lc0.binpack", "full_lc0.tsv.zst", False, None),
    ("t60t70", "T60T70wIsRightFarseer.binpack", "full_t60t70.tsv.zst", True, "full_t60t70.tsv"),
    ("farseer74", "farseerT74.binpack", "full_farseer74.tsv.zst", False, None),
    ("data_pv", "data_pv-2_diff-100_nodes-5000.binpack", "full_data_pv.tsv.zst", True, "full_data_pv.tsv"),
    ("dfrc", "dfrc_n5000.binpack", "full_dfrc.tsv.zst", True, "full_dfrc.tsv"),
    ("farseer75", "farseerT75.binpack", "full_farseer75.tsv.zst", False, None),
]


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def free_gb():
    return shutil.disk_usage("F:\\").free / 1e9


def run(cmd):
    log("RUN " + " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=None, text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout or ""


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    results = {}
    for key, bin_name, zst_name, redownload, corrupt_tsv in STEPS:
        if only and key != only:
            continue
        bin_path = os.path.join(DATA, bin_name)
        zst_path = os.path.join(TSV, zst_name)
        marker = zst_path + ".done.json"
        part = zst_path + ".part"

        done_marker = None
        for base in (TSV, ALT_TSV):
            cand_zst = os.path.join(base, zst_name)
            cand_marker = cand_zst + ".done.json"
            if os.path.exists(cand_zst) and os.path.exists(cand_marker):
                done_marker = cand_marker
                if base == ALT_TSV:
                    log(f"{key}: already done (marker in alt dir {base}), skipping")
                break
        if done_marker is not None:
            if done_marker == marker:
                log(f"{key}: already done (marker), skipping")
            results[key] = json.load(open(done_marker, encoding="utf-8"))
            if os.path.exists(bin_path):
                os.remove(bin_path)
                log(f"{key}: deleted leftover binpack after marker")
            continue

        if os.path.exists(part):
            os.remove(part)
            log(f"{key}: discarded stale .part")

        # Redownload datasets: a missing binpack (the common case - originals
        # were deleted after the corrupt conversions) must trigger the
        # download, not fall through to conversion. (Bug found 2026-12-29:
        # the elif chain skipped the download entirely for t60/pv/dfrc.)
        if redownload:
            want = CATALOG[bin_name]
            if os.path.exists(bin_path) and os.path.getsize(bin_path) == want:
                log(f"{key}: binpack already at catalog size ({want} bytes), skipping download")
            else:
                if os.path.exists(bin_path):
                    log(f"{key}: binpack size {os.path.getsize(bin_path)} != catalog {want} (corrupt splice); deleting and re-downloading")
                    os.remove(bin_path)
                else:
                    log(f"{key}: binpack missing; downloading fresh ({want} bytes)")
                if free_gb() < want / 1e9 + 15:
                    log(f"{key}: FAIL insufficient free space ({free_gb():.1f} GB) for download; stopping")
                    return 1
                rc, _ = run([sys.executable, os.path.join(HERE, "download_one.py"), bin_name])
                if rc != 0:
                    log(f"{key}: FAIL download rc={rc}; stopping")
                    return rc
        elif not os.path.exists(bin_path):
            log(f"{key}: FAIL binpack missing and not a redownload dataset; stopping")
            return 1

        if free_gb() < 15:
            log(f"{key}: FAIL free space down to {free_gb():.1f} GB (<15 GB guard); stopping")
            return 1

        rc, out = run([sys.executable, os.path.join(HERE, "convert_binpack_zst.py"), bin_path, zst_path])
        result = None
        for line in out.splitlines():
            if line.startswith("RESULT "):
                try:
                    result = json.loads(line[len("RESULT "):])
                except Exception:
                    pass
        if rc != 0 or result is None or result.get("converter_exit") != 0:
            log(f"{key}: FAIL conversion rc={rc} result={result}; binpack kept, stopping")
            return rc if rc else 1

        with open(marker, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        results[key] = result
        log(f"{key}: VERIFIED rows={result['streamed_rows']} tsvGB={result['tsv_bytes'] / 1e9:.1f} zstGB={result['zst_bytes'] / 1e9:.1f} ratio={result['ratio']}")

        os.remove(bin_path)
        log(f"{key}: deleted binpack {bin_name}; freeGB={free_gb():.1f}")
        if corrupt_tsv:
            old = os.path.join(TSV, corrupt_tsv)
            if os.path.exists(old):
                os.remove(old)
                log(f"{key}: deleted corrupt replaced TSV {corrupt_tsv}; freeGB={free_gb():.1f}")

    log("=== PIPELINE SUMMARY ===")
    tot_rows = 0
    for key, bin_name, zst_name, _r, _c in STEPS:
        marker = next((os.path.join(b, zst_name + ".done.json") for b in (TSV, ALT_TSV)
                       if os.path.exists(os.path.join(b, zst_name + ".done.json"))), None)
        if marker:
            r = json.load(open(marker, encoding="utf-8"))
            tot_rows += r["streamed_rows"]
            log(f"  {key:12s} rows={r['streamed_rows']:>13,} zstGB={r['zst_bytes'] / 1e9:7.1f}")
        else:
            log(f"  {key:12s} NOT DONE")
    # lc0d was converted before this pipeline existed:
    lc0d_marker = os.path.join(TSV, "full_lc0d.tsv.zst.done.json")
    if not os.path.exists(lc0d_marker) and os.path.exists(os.path.join(TSV, "full_lc0d.tsv.zst")):
        log(f"  {'lc0d':12s} rows={561562858:>13,} zstGB={7.77:7.1f} (pre-pipeline, verified)")
        tot_rows += 561562858
    log(f"TOTAL converted rows (11 datasets): {tot_rows:,}")
    log(f"F: freeGB={free_gb():.1f}")
    log("=== PIPELINE DONE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
