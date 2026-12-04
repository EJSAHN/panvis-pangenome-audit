"""
PanVis v8.0 — Run Patched Panaroo 1.8.1 (`--clean-mode strict --remove-invalid-genes --refind-mode strict`)
across ALL 10 bacterial species (636 identical RefSeq PGAP assemblies) in WSL2 Ubuntu-22.04,
WITHOUT modifying the stock Panaroo 1.8.1 installation (isolated patched package overlay).

Patch applied strictly to isolated copy of `panaroo/find_missing.py` line 330:
  - Stock v1.8.1: `if not is_valid_gene(hit, translate(search[0])):`
  - Patched v1.8.1:
      `if (not best_hit) or (not is_valid_gene(best_hit, translate_to_match(best_hit, translate(search[0])))):`

Also exports full raw sequence-level audit ledgers for independent offline verification:
  - `results/v8_panaroo_strict_refound_9973_calls.tsv.gz` (all 9,973 stock strict refound calls: DNA, protein, flags)
  - `results/v8_panaroo_strict_patched_refound_calls.tsv.gz` (all patched strict refound calls: DNA, protein, flags)
  - `results/v8_panaroo_strict_vs_patched_audit.json` (provenance SHA-256s, unified diff, exact stock vs patched audit, runtimes)
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WSL_SCRIPT_WIN = os.environ.get("PANVIS_WSL_SCRIPT_PATH", os.path.join(ROOT, "workdir", "run_panaroo_strict_patched_and_audit.py"))

WSL_RUNNER = r'''#!/usr/bin/env python3
import difflib
import glob
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd

PANAROO_PY = os.environ.get("PANVIS_PANAROO_PY", "python3")
PANAROO_BIN = os.environ.get("PANVIS_PANAROO_BIN", os.path.dirname(PANAROO_PY))
BASE = os.environ.get("PANVIS_WORKDIR", os.path.abspath("./panvis_panaroo_workdir"))
GFF_ROOT = os.path.join(BASE, "gffs")
PATCH_ROOT = os.path.join(BASE, "patched_panaroo_pkg")
RES_DIR = os.environ.get("PANVIS_RESULTS_DIR", os.path.abspath("./results"))

SPECIES_ORDER = [
    "Burkholderia_cenocepacia",
    "Escherichia_coli",
    "Burkholderia_thailandensis",
    "Vibrio_vulnificus",
    "Bacillus_subtilis",
    "Corynebacterium_glutamicum",
    "Pseudomonas_E_putida",
    "Lactiplantibacillus_plantarum",
    "Vibrio_natriegens",
    "Streptococcus_mutans",
]

OLD_LINE = "            if not is_valid_gene(hit, translate(search[0])):"
NEW_LINES = (
    "            if (not best_hit) or (not is_valid_gene(\n"
    "                best_hit, translate_to_match(best_hit, translate(search[0])))):"
)


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_isolated_patch():
    import panaroo
    stock_pkg_dir = os.path.dirname(os.path.abspath(panaroo.__file__))
    stock_fm = os.path.join(stock_pkg_dir, "find_missing.py")
    stock_iv = os.path.join(stock_pkg_dir, "isvalid.py")

    dst_pkg_dir = os.path.join(PATCH_ROOT, "panaroo")
    if os.path.exists(PATCH_ROOT):
        shutil.rmtree(PATCH_ROOT)
    os.makedirs(PATCH_ROOT, exist_ok=True)
    shutil.copytree(stock_pkg_dir, dst_pkg_dir)

    patched_fm = os.path.join(dst_pkg_dir, "find_missing.py")
    orig_txt = open(stock_fm, encoding="utf-8").read()
    assert orig_txt.count(OLD_LINE) == 1, f"Expected exact 1 occurrence of target line in {stock_fm}"
    new_txt = orig_txt.replace(OLD_LINE, NEW_LINES, 1)
    with open(patched_fm, "w", encoding="utf-8", newline="\n") as f:
        f.write(new_txt)

    diff_txt = "".join(difflib.unified_diff(
        orig_txt.splitlines(keepends=True),
        new_txt.splitlines(keepends=True),
        fromfile="a/panaroo/find_missing.py",
        tofile="b/panaroo/find_missing.py",
        n=3,
    ))
    return {
        "stock_pkg_dir": stock_pkg_dir,
        "stock_find_missing_sha256": sha256_file(stock_fm),
        "stock_isvalid_sha256": sha256_file(stock_iv),
        "patched_find_missing_sha256": sha256_file(patched_fm),
        "unified_diff": diff_txt,
    }


def run_one_patched(sp: str):
    out_dir = os.path.join(BASE, "out_strict_patched", sp)
    rtab = os.path.join(out_dir, "gene_presence_absence.Rtab")
    ref_fa = os.path.join(out_dir, "pan_genome_reference.fa")
    csv_p = os.path.join(out_dir, "gene_presence_absence.csv")
    gd_p = os.path.join(out_dir, "gene_data.csv")
    if all(os.path.exists(x) and os.path.getsize(x) > 500 for x in (rtab, ref_fa, csv_p, gd_p)):
        return {"species": sp, "status": "CACHED", "dt": 0.0}

    gffs = sorted(glob.glob(os.path.join(GFF_ROOT, sp, "*.gff")))
    if not gffs:
        return {"species": sp, "status": "NO_GFFS", "dt": 0.0}
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    list_f = os.path.join(out_dir, "_gff_list.txt")
    with open(list_f, "w") as f:
        for g in gffs:
            f.write(g + "\n")

    env = os.environ.copy()
    env["PATH"] = PANAROO_BIN + ":" + env.get("PATH", "/usr/bin:/bin")
    env["PYTHONPATH"] = PATCH_ROOT + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    entry_code = (
        "import sys, panaroo.find_missing as fm; "
        f"assert fm.__file__.startswith('{PATCH_ROOT}'), f'NOT PATCHED: {{fm.__file__}}'; "
        "from panaroo.__main__ import main; main()"
    )
    cmd = [
        PANAROO_PY, "-c", entry_code,
        "-i", list_f, "-o", out_dir,
        "--clean-mode", "strict",
        "--remove-invalid-genes",
        "--refind-mode", "strict",
        "-t", "4", "--quiet",
    ]
    t0 = time.time()
    res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dt = time.time() - t0
    if res.returncode != 0 or not os.path.exists(rtab) or not os.path.exists(gd_p):
        return {"species": sp, "status": f"ERR(rc={res.returncode})", "dt": round(dt, 1), "err": (res.stderr or res.stdout)[-500:]}
    return {"species": sp, "status": "OK", "n_gffs": len(gffs), "dt": round(dt, 1)}


def count_gpa_refounds(sub_dir: str, sp: str) -> int:
    p = os.path.join(BASE, sub_dir, sp, "gene_presence_absence.csv")
    gpa = pd.read_csv(p, dtype=str, low_memory=False).fillna("")
    acc_cols = [c for c in gpa.columns if c.startswith(("GCF_", "GCA_"))]
    return sum(int(gpa[c].str.contains("refound", case=False).sum()) for c in acc_cols)


def audit_gene_data_refounds(sub_dir: str, out_tsv_gz: str):
    from panaroo.isvalid import is_valid_gene
    all_rows = []
    per_sp = []
    for sp in SPECIES_ORDER:
        gd_p = os.path.join(BASE, sub_dir, sp, "gene_data.csv")
        gd_sha = sha256_file(gd_p)
        gd = pd.read_csv(gd_p, usecols=["gff_file", "scaffold_name", "clustering_id", "annotation_id", "prot_sequence", "dna_sequence"], dtype=str).fillna("")
        gd_nrows = len(gd)
        ref = gd[gd["annotation_id"].str.contains("refound", case=False)].copy()
        n = len(ref)
        n_m3 = n_stop = n_m3ok_stop = n_nonM = n_fail = 0
        n_nonM_alt_t11_start = 0

        for gff_f, scaf, cid, aid, prot, dna in zip(
            ref["gff_file"], ref["scaffold_name"], ref["clustering_id"],
            ref["annotation_id"], ref["prot_sequence"], ref["dna_sequence"]
        ):
            ps = prot.strip("X")
            len_mod3_ok = (len(dna) % 3 == 0)
            start_M_ok = (len(ps) > 0 and ps[0] == "M")
            no_int_stop = ("*" not in ps[:-1]) if len(ps) > 1 else True
            pan_valid = bool(is_valid_gene(dna, prot)) if len(ps) > 0 else False
            first_codon = dna[:3].upper() if len(dna) >= 3 else ""
            # Check if DNA starts with bacterial Table-11 alt start (GTG/TTG/CTG/ATT/ATC/ATA) or revcomp
            rc_first = ""
            if len(dna) >= 3:
                comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
                rc_first = dna[-3:].translate(comp)[::-1].upper()
            alt_t11 = (first_codon in {"GTG", "TTG", "CTG", "ATT", "ATC", "ATA"}) or (rc_first in {"GTG", "TTG", "CTG", "ATT", "ATC", "ATA"})

            if not len_mod3_ok:
                n_m3 += 1
            if not no_int_stop:
                n_stop += 1
                if len_mod3_ok:
                    n_m3ok_stop += 1
            if not start_M_ok:
                n_nonM += 1
                if alt_t11 and len_mod3_ok and no_int_stop:
                    n_nonM_alt_t11_start += 1
            if not pan_valid:
                n_fail += 1

            all_rows.append({
                "species": sp,
                "gff_file": gff_f,
                "scaffold_name": scaf,
                "clustering_id": cid,
                "annotation_id": aid,
                "dna_len": len(dna),
                "dna_len_mod3_ok": len_mod3_ok,
                "prot_len": len(ps),
                "panaroo_start_M_ok": start_M_ok,
                "panaroo_no_internal_stop": no_int_stop,
                "panaroo_is_valid_gene": pan_valid,
                "dna_sequence": dna,
                "prot_sequence": prot,
            })

        per_sp.append({
            "species": sp,
            "gene_data_sha256": gd_sha,
            "gene_data_total_rows": gd_nrows,
            "gpa_refound_cells": count_gpa_refounds(sub_dir, sp),
            "gene_data_refound_total": n,
            "n_not_mod3": n_m3,
            "pct_not_mod3": round(100.0 * n_m3 / max(1, n), 2),
            "n_internal_stop": n_stop,
            "pct_internal_stop": round(100.0 * n_stop / max(1, n), 2),
            "n_inframe_mod3_ok_but_internal_stop": n_m3ok_stop,
            "n_non_M_start_panaroo": n_nonM,
            "pct_non_M_start_panaroo": round(100.0 * n_nonM / max(1, n), 2),
            "n_non_M_only_but_alt_t11_start_dna": n_nonM_alt_t11_start,
            "n_fails_panaroo_own_is_valid_gene": n_fail,
            "pct_fails_panaroo_own_is_valid_gene": round(100.0 * n_fail / max(1, n), 2),
        })

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(out_tsv_gz, sep="\t", index=False, compression="gzip")
    df_sp = pd.DataFrame(per_sp)
    tot_n = int(df_sp["gene_data_refound_total"].sum())
    totals = {
        "gpa_refound_cells_total": int(df_sp["gpa_refound_cells"].sum()),
        "gene_data_refound_total": tot_n,
        "n_fails_panaroo_own_is_valid_gene": int(df_sp["n_fails_panaroo_own_is_valid_gene"].sum()),
        "pct_fails_panaroo_own_is_valid_gene": round(100.0 * df_sp["n_fails_panaroo_own_is_valid_gene"].sum() / max(1, tot_n), 2),
        "n_internal_stop": int(df_sp["n_internal_stop"].sum()),
        "pct_internal_stop": round(100.0 * df_sp["n_internal_stop"].sum() / max(1, tot_n), 2),
        "n_inframe_mod3_ok_but_internal_stop": int(df_sp["n_inframe_mod3_ok_but_internal_stop"].sum()),
        "n_not_mod3": int(df_sp["n_not_mod3"].sum()),
        "pct_not_mod3": round(100.0 * df_sp["n_not_mod3"].sum() / max(1, tot_n), 2),
        "n_non_M_start_panaroo": int(df_sp["n_non_M_start_panaroo"].sum()),
        "pct_non_M_start_panaroo": round(100.0 * df_sp["n_non_M_start_panaroo"].sum() / max(1, tot_n), 2),
        "n_non_M_only_but_alt_t11_start_dna": int(df_sp["n_non_M_only_but_alt_t11_start_dna"].sum()),
        "tsv_sha256": sha256_file(out_tsv_gz),
    }
    return totals, per_sp


if __name__ == "__main__":
    t0 = time.time()
    print("=== Preparing isolated Panaroo 1.8.1 patched overlay ===", flush=True)
    patch_info = prepare_isolated_patch()
    print(patch_info["unified_diff"], flush=True)

    print("=== Running Patched Panaroo 1.8.1 (--refind-mode strict) across 10 species ===", flush=True)
    run_res = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_one_patched, sp): sp for sp in SPECIES_ORDER}
        for fut in as_completed(futs):
            r = fut.result()
            run_res.append(r)
            print(f"  [{r['status']}] {r['species']:32s} dt={r['dt']:.1f}s {r.get('err', '')}", flush=True)

    errs = [r for r in run_res if r["status"] not in ("OK", "CACHED")]
    if errs:
        print(f"ERROR: {len(errs)} species failed!", flush=True)
        sys.exit(1)

    print("=== Exporting ALL 9,973 stock strict-refound calls & ALL patched strict-refound calls ===", flush=True)
    stock_tsv = os.path.join(RES_DIR, "v8_panaroo_strict_refound_9973_calls.tsv.gz")
    patched_tsv = os.path.join(RES_DIR, "v8_panaroo_strict_patched_refound_calls.tsv.gz")
    stock_tot, stock_sp = audit_gene_data_refounds("out_strict", stock_tsv)
    patched_tot, patched_sp = audit_gene_data_refounds("out_strict_patched", patched_tsv)

    # Also load stock strict runtime manifest if present
    stock_man_p = os.path.join(BASE, "panaroo_strict_run_manifest.json")
    stock_rt = json.load(open(stock_man_p)) if os.path.exists(stock_man_p) else {}
    def_gpa_tot = sum(count_gpa_refounds("out_def", sp) for sp in SPECIES_ORDER)

    audit = {
        "panaroo_version": "1.8.1",
        "patch_provenance": patch_info,
        "gpa_refound_cells_default_total": def_gpa_tot,
        "stock_strict": {
            "totals_10species": stock_tot,
            "per_species": stock_sp,
            "total_wall_s": stock_rt.get("total_wall_s"),
            "runs": stock_rt.get("runs", []),
        },
        "patched_strict": {
            "totals_10species": patched_tot,
            "per_species": patched_sp,
            "total_wall_s": round(time.time() - t0, 1),
            "runs": run_res,
        },
    }
    out_json = os.path.join(RES_DIR, "v8_panaroo_strict_vs_patched_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("\n=== STOCK vs PATCHED STRICT SUMMARY ===", flush=True)
    print(f"  Default GPA refound cells:  {def_gpa_tot:,}", flush=True)
    print(f"  Stock strict gene_data:     {stock_tot['gene_data_refound_total']:,} (invalid={stock_tot['n_fails_panaroo_own_is_valid_gene']:,} = {stock_tot['pct_fails_panaroo_own_is_valid_gene']:.2f}%, stop={stock_tot['n_internal_stop']:,}, mod3={stock_tot['n_not_mod3']:,}, non-M={stock_tot['n_non_M_start_panaroo']:,})", flush=True)
    print(f"  Patched strict gene_data:   {patched_tot['gene_data_refound_total']:,} (invalid={patched_tot['n_fails_panaroo_own_is_valid_gene']:,} = {patched_tot['pct_fails_panaroo_own_is_valid_gene']:.2f}%, stop={patched_tot['n_internal_stop']:,}, mod3={patched_tot['n_not_mod3']:,}, non-M={patched_tot['n_non_M_start_panaroo']:,})", flush=True)
    print(f"  Saved ledgers -> {stock_tsv} & {patched_tsv}", flush=True)
    print(f"  DONE in {time.time() - t0:.1f}s!", flush=True)
'''


def main():
    ap = argparse.ArgumentParser(description="Run isolated patched Panaroo 1.8.1 strict across 10 species in WSL2.")
    ap.add_argument("--wsl-distro", default="Ubuntu-22.04")
    ap.add_argument("--wsl-script", default=WSL_SCRIPT_WIN)
    args = ap.parse_args()
    with open(args.wsl_script, "w", encoding="utf-8", newline="\n") as f:
        f.write(WSL_RUNNER)
    p = subprocess.run(
        ["wsl", "-d", args.wsl_distro, "--", "python3", "./panvis_panaroo_workdir/run_panaroo_strict_patched_and_audit.py"],
        text=True,
    )
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
