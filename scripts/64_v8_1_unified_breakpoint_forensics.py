"""
PanVis v8.1 — Unified Breakpoint-Localization, Homopolymer, Sequencing-Technology,
and Position-Bin Recurrence Forensics.

Key v8.1 upgrades over v8.0:
  1. BOTH PanKB Class 3 (n = 873) AND Panaroo-off De Novo Class 3 (n = 8,081) now invoke
     the EXACT SAME shared `panvis.dna_classifier.locate_verified_disruption_breakpoint_v8`
     function sharing the exact HSP-support, monotonic-order, and reading-frame/phase-shift
     criteria of `analyze_core_hsp_disruption_v8`.
  2. Strict subtype x breakpoint-tier separation:
       - `Frameshift_verified_junction`: disruption_subtype == 'frameshift' AND bp_kind == 'verified_frameshift_junction'
         (zero unflagged `frameshift_split == False` leakage; zero internal-stop mixing!)
       - `Frameshift_stop_coord_only`: disruption_subtype == 'frameshift' AND bp_kind == 'exact_internal_stop'
         (reported transparently as its own stratum, never folded into "frameshift junctions")
       - `InternalStop_exact_stop`: disruption_subtype == 'internal_stop' AND bp_kind == 'exact_internal_stop'
       - `ALL_localized`: verified_frameshift_junction + exact_internal_stop
  3. Full HSP-pair provenance columns archived in both CSV.GZ ledgers:
     `bp_kind`, `bp_localization_tier`, `is_localized_bp`, `bp_genomic_pos`,
     `bp_win_lo`, `bp_win_hi`, `bp_interval_lo`, `bp_interval_hi`, `bp_qpos_norm`,
     `bp_strand`, `bp_phase_shift`, `bp_hsp1_qrange`, `bp_hsp1_srange`, `bp_hsp1_sframe`,
     `bp_hsp2_qrange`, `bp_hsp2_srange`, `bp_hsp2_sframe`, `bp_localization_basis`.
  4. Equal-width matched within-gene coding control (`c_hi - c_lo == whi - wlo`, zero parity bias)
     PLUS fixed-21-bp (`strict10`: +/-10 bp around `bp_genomic_pos` vs `ctrl_pos`) sensitivity.
  5. Reports BOTH two-sided Fisher's exact test AND paired exact McNemar's test
     (`scipy.stats.binomtest` on discordant pairs) for every stratum!
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from urllib.parse import unquote
import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from panvis.dna_classifier import (
    classify_c3_evidence_tier,
    locate_verified_disruption_breakpoint_v8,
)

RES_DIR = os.path.join(ROOT, "results")
DEFAULT_WSL_GFF_ROOT = os.environ.get("PANVIS_GFF_ROOT", os.path.join(ROOT, "data", "gffs"))
DEFAULT_WSL_FULL_GFF_ROOT = os.environ.get("PANVIS_FULL_GFF_ROOT", os.path.join(ROOT, "data", "full_gffs"))
WSL_WORKER_WIN = os.environ.get("PANVIS_WORKER_SCRIPT", os.path.join(ROOT, "workdir", "relocate_panaroo_off_c3.py"))
WSL_WORKER_LINUX = os.environ.get("PANVIS_WORKER_SCRIPT_LINUX", "./workdir/relocate_panaroo_off_c3.py")


WSL_WORKER_PY = r'''#!/usr/bin/env python3
"""Targeted WSL2 worker: re-localize all 8,081 Panaroo-off Class 3 breakpoints using
the exact unified `panvis.dna_classifier.locate_verified_disruption_breakpoint_v8`."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

PANAROO_BIN = os.environ.get("PANVIS_PANAROO_BIN", "")
MAKEBLASTDB = os.path.join(PANAROO_BIN, "makeblastdb")
TBLASTN = os.path.join(PANAROO_BIN, "tblastn")


def load_fasta_from_panaroo_gff(gff_path: str) -> dict:
    seqs, cur, buf, in_fa = {}, None, [], False
    with open(gff_path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if not in_fa:
                if ln.startswith("##FASTA"):
                    in_fa = True
                continue
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                cur = ln[1:].split()[0]
                buf = []
            else:
                buf.append(ln.strip())
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def read_pan_ref_fasta(path: str) -> dict:
    seqs, cur, buf = {}, None, []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                cur = ln[1:].strip().split()[0]
                buf = []
            else:
                buf.append(ln.strip())
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def max_homopolymer_in_span(seq: str, lo_1: int, hi_1: int):
    if not seq or lo_1 is None or hi_1 is None or lo_1 <= 0 or hi_1 < lo_1 or lo_1 > len(seq):
        return np.nan, ""
    win = seq[max(0, lo_1 - 1):min(len(seq), hi_1)]
    if not win:
        return np.nan, ""
    best_len, best_base = 1, win[0] if win[0] in "ACGT" else ""
    for m in re.finditer(r"([ACGT])\1+", win):
        L = m.end() - m.start()
        if L > best_len:
            best_len = L
            best_base = m.group(1)
    return int(best_len), best_base


def run_genome_worker(task):
    proj_root, sp_key, acc, gff_path, loci_items, max_gap_bp = task
    if proj_root not in sys.path:
        sys.path.insert(0, proj_root)
    from panvis.dna_classifier import (
        select_core_locus_hsps_v6,
        locate_verified_disruption_breakpoint_v8,
    )

    t_seqs = load_fasta_from_panaroo_gff(gff_path)
    wdir = tempfile.mkdtemp(prefix=f"v81bp_{acc}_")
    out_rows = []
    try:
        targ_fna = os.path.join(wdir, "targ.fna")
        with open(targ_fna, "w") as f:
            for k, s in t_seqs.items():
                f.write(f">{k}\n{s}\n")
        q_fa = os.path.join(wdir, "q.faa")
        with open(q_fa, "w") as f:
            seen = set()
            for it in loci_items:
                gc = it["cluster_gene"]
                if gc not in seen:
                    seen.add(gc)
                    f.write(f">{gc}\n{it['aa_seq']}\n")
        db_p = os.path.join(wdir, "db")
        tbl_out = os.path.join(wdir, "tbl.tsv")
        subprocess.run([MAKEBLASTDB, "-in", targ_fna, "-dbtype", "nucl", "-out", db_p],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run([
            TBLASTN, "-query", q_fa, "-db", db_p, "-out", tbl_out,
            "-evalue", "1e-5", "-max_target_seqs", "10", "-num_threads", "1",
            "-seg", "yes", "-soft_masking", "true", "-db_gencode", "11",
            "-outfmt", "6 qseqid sseqid pident length qlen qstart qend sstart send evalue bitscore sframe qcovs qseq sseq",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        hits = {}
        if os.path.exists(tbl_out):
            with open(tbl_out) as f:
                for ln in f:
                    p = ln.rstrip("\n").split("\t")
                    if len(p) < 15:
                        continue
                    qlen = max(1, int(p[4]))
                    qstart, qend = int(p[5]), int(p[6])
                    hits.setdefault(p[0], []).append({
                        "sseqid": p[1], "pident": float(p[2]), "aln_len": int(p[3]),
                        "qlen": qlen, "qstart": qstart, "qend": qend,
                        "q_span_cov": abs(qend - qstart + 1) / qlen,
                        "sstart": int(p[7]), "send": int(p[8]),
                        "evalue": float(p[9]), "bitscore": float(p[10]),
                        "sframe": int(p[11]), "qcovs": float(p[12]) / 100.0,
                        "qseq": p[13], "sseq": p[14],
                        "internal_stop": "*" in p[14][:-1],
                    })

        for it in loci_items:
            row_idx = it["row_idx"]
            gc = it["cluster_gene"]
            qlen_aa = int(it["query_len_aa"])
            exp_ctg = str(it["tblastn_sseqid"])
            exp_lo = int(it["tblastn_sstart"])
            exp_hi = int(it["tblastn_send"])
            hlist = hits.get(gc, [])

            loci_groups = []
            for h in hlist:
                h_mid = (h["sstart"] + h["send"]) // 2
                placed = False
                for grp in loci_groups:
                    g0 = grp[0]
                    if h["sseqid"] == g0["sseqid"] and abs(h_mid - (g0["sstart"] + g0["send"]) // 2) <= max(3000, qlen_aa * 15):
                        grp.append(h); placed = True; break
                if not placed:
                    loci_groups.append([h])

            chosen = None
            best_score = None
            for grp in loci_groups:
                cseq_g = t_seqs.get(grp[0]["sseqid"], "")
                core, u_qcov, s_lo, s_hi, fs_split, any_stop = select_core_locus_hsps_v6(
                    grp, qlen_aa=qlen_aa, max_gap_bp=max_gap_bp, contig_seq=cseq_g
                )
                ctg_g = core[0]["sseqid"]
                exact_match = (ctg_g == exp_ctg and s_lo == exp_lo and s_hi == exp_hi)
                ov = max(0, min(s_hi, exp_hi) - max(s_lo, exp_lo) + 1) if ctg_g == exp_ctg else 0
                sc = (1 if exact_match else 0, 1 if ctg_g == exp_ctg else 0, ov, core[0]["bitscore"])
                if best_score is None or sc > best_score:
                    best_score = sc
                    chosen = (core, s_lo, s_hi, fs_split, exact_match)

            if chosen is None:
                bp = locate_verified_disruption_breakpoint_v8([], qlen_aa, contig_seq="")
                fs_recheck = False
                exact_match = False
                hp_len = hp_strict10 = ctrl_hp = ctrl_strict10 = np.nan
                hp_base = ""
            else:
                core, lo_s, hi_s, fs_recheck, exact_match = chosen
                cseq = t_seqs.get(core[0]["sseqid"], "")
                bp = locate_verified_disruption_breakpoint_v8(core, qlen_aa, contig_seq=cseq)
                bp_pos = int(bp["bp_genomic_pos"])
                wlo, whi = int(bp["bp_win_lo"]), int(bp["bp_win_hi"])
                hp_len, hp_base = max_homopolymer_in_span(cseq, wlo, whi)
                hp_strict10, _ = max_homopolymer_in_span(cseq, bp_pos - 10, bp_pos + 10)
                if hi_s - lo_s > 60 and bp_pos > 0 and pd.notna(hp_len):
                    ctrl_pos = lo_s + ((bp_pos - lo_s + (hi_s - lo_s) // 2) % max(1, hi_s - lo_s))
                    span_w = max(20, whi - wlo)
                    c_lo = ctrl_pos - span_w // 2
                    c_hi = c_lo + span_w
                    ctrl_hp, _ = max_homopolymer_in_span(cseq, c_lo, c_hi)
                    ctrl_strict10, _ = max_homopolymer_in_span(cseq, ctrl_pos - 10, ctrl_pos + 10)
                else:
                    ctrl_hp = np.nan
                    ctrl_strict10 = np.nan

            rec = {"row_idx": row_idx, "exact_locus_match": exact_match, "fs_recheck": bool(fs_recheck)}
            rec.update(bp)
            rec["hp_max_len_pm10"] = hp_len
            rec["hp_max_len_strict10"] = hp_strict10
            rec["hp_base"] = hp_base
            rec["ctrl_hp_max_len_pm10"] = ctrl_hp
            rec["ctrl_hp_max_len_strict10"] = ctrl_strict10
            out_rows.append(rec)
    finally:
        shutil.rmtree(wdir, ignore_errors=True)
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj-root", required=True)
    ap.add_argument("--base-dir", default=os.environ.get("PANVIS_WORKDIR", "./panvis_panaroo_workdir"))
    ap.add_argument("--in-csv", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    sys.path.insert(0, args.proj_root)
    from panvis.dna_classifier import translate_t11

    t0 = time.time()
    with open(os.path.join(args.proj_root, "results", "v8_1_protocol_and_amendments.json")) as f:
        max_gap_bp = int(json.load(f)["thresholds"]["same_locus_hsp_merge_max_gap_bp"])

    df = pd.read_csv(args.in_csv, low_memory=False)
    df["row_idx"] = np.arange(len(df))

    # Load pan_genome_reference.fa protein translations for all 10 species (exact match to 56_census)
    aa_by_sp = {}
    for sp_key in sorted(df["sp_key"].unique()):
        ref_fa = os.path.join(args.base_dir, "out_off", sp_key, "pan_genome_reference.fa")
        ref_nt = read_pan_ref_fasta(ref_fa)
        aa_by_sp[sp_key] = {g: translate_t11(nt).rstrip("*").replace("*", "") for g, nt in ref_nt.items()}

    tasks = []
    for (sp_key, acc), g in df.groupby(["sp_key", "accession"]):
        gff_path = os.path.join(args.base_dir, "gffs", sp_key, f"{acc}.gff")
        items = []
        for _, r in g.iterrows():
            gc = str(r["cluster_gene"])
            aa = aa_by_sp[sp_key].get(gc, "")
            items.append({
                "row_idx": int(r["row_idx"]),
                "cluster_gene": gc,
                "aa_seq": aa,
                "query_len_aa": int(r["query_len_aa"]),
                "tblastn_sseqid": str(r["tblastn_sseqid"]),
                "tblastn_sstart": int(r["tblastn_sstart"]),
                "tblastn_send": int(r["tblastn_send"]),
            })
        tasks.append((args.proj_root, sp_key, acc, gff_path, items, max_gap_bp))

    print(f"[WSL v8.1] Re-localizing {len(df):,} Panaroo-off Class 3 loci across {len(tasks)} genomes ({args.workers} workers)...", flush=True)
    all_out = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(run_genome_worker, tasks):
            all_out.extend(res)

    out_df = pd.DataFrame(all_out).sort_values("row_idx").reset_index(drop=True)
    n_exact = int(out_df["exact_locus_match"].sum())
    print(f"[WSL v8.1] Done in {time.time() - t0:.1f}s | rows={len(out_df):,} | exact_locus_match={n_exact:,}/{len(out_df):,}", flush=True)
    out_df.to_csv(args.out_csv, index=False, compression="gzip")


if __name__ == "__main__":
    main()
'''


def load_pgap_pseudo_notes_from_full_gff(path: str) -> dict[str, str]:
    notes = {}
    if not os.path.exists(path):
        return notes
    with open(path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("##FASTA"):
                break
            if ln.startswith("#") or "\tCDS\t" not in ln:
                continue
            p = ln.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            attr = p[8]
            if "Note=" not in attr:
                continue
            ml = re.search(r"locus_tag=([^;]+)", attr)
            mn = re.search(r"Note=([^;]+)", attr)
            if ml and mn:
                lt = ml.group(1).strip()
                nt = unquote(mn.group(1)).strip()
                if lt:
                    notes[lt] = (notes[lt] + "; " + nt) if lt in notes else nt
    return notes


def load_fasta_from_panaroo_gff(path: str) -> dict[str, str]:
    seqs, cur, buf, in_fa = {}, None, [], False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if not in_fa:
                if ln.startswith("##FASTA"):
                    in_fa = True
                continue
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                cur = ln[1:].split()[0]
                buf = []
            else:
                buf.append(ln.strip())
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def max_homopolymer_in_span(seq: str, lo_1: int, hi_1: int):
    if not seq or lo_1 is None or hi_1 is None or lo_1 <= 0 or hi_1 < lo_1 or lo_1 > len(seq):
        return np.nan, ""
    win = seq[max(0, lo_1 - 1):min(len(seq), hi_1)]
    if not win:
        return np.nan, ""
    best_len, best_base = 1, win[0] if win[0] in "ACGT" else ""
    for m in re.finditer(r"([ACGT])\1+", win):
        L = m.end() - m.start()
        if L > best_len:
            best_len = L
            best_base = m.group(1)
    return int(best_len), best_base


def parse_pgap_pseudo_note(raw_attr: str, extra_note: str = "") -> str:
    combined = ""
    if raw_attr and isinstance(raw_attr, str):
        m = re.search(r"Note=([^;]+)", raw_attr)
        if m:
            combined += " " + unquote(m.group(1))
    if extra_note:
        combined += " " + unquote(str(extra_note))
    note = combined.strip().lower()
    if not note:
        return ""
    tags = []
    if "frameshift" in note:
        tags.append("pgap_frameshifted")
    if "internal stop" in note:
        tags.append("pgap_internal_stop")
    if "incomplete" in note:
        tags.append("pgap_incomplete")
    if "missing" in note:
        tags.append("pgap_missing_term")
    return ";".join(tags) if tags else "pgap_other_note"


def classify_subtype(dflags: str, pgap_note: str) -> str:
    if "frameshift_split" in dflags or "pgap_frameshifted" in pgap_note:
        return "frameshift"
    if "internal_stop" in dflags or "pgap_internal_stop" in pgap_note:
        return "internal_stop"
    if "missing_start" in dflags or "missing_stop" in dflags:
        return "missing_start_or_stop"
    if "pgap_pseudogene" in dflags:
        return "pgap_pseudo_other"
    return "other_hard"


def assign_quadrants(df: pd.DataFrame) -> pd.Series:
    is_ill_hyb = df["tech_category"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"])
    is_lr_only = df["tech_category"].isin(["ONT-only", "PacBio-only", "Long-read (ONT+PacBio)"])
    hp5 = df["hp_ge5"].fillna(False).astype(bool)
    hp6 = df["hp_ge6"].fillna(False).astype(bool)
    rec = df["is_5pct_bin_recurrent"].astype(bool)
    return pd.Series(
        np.where(
            rec & (~hp6), "A_Recurrent5pctBin_NonHP6",
            np.where(
                rec & hp6, "B_Recurrent5pctBin_HP6",
                np.where(
                    (~rec) & is_lr_only & hp5, "C_Private_LongReadOnly_HP5",
                    np.where(
                        (~rec) & is_ill_hyb & (~hp6), "D_Private_IlluminaHybrid_NonHP6",
                        np.where(
                            (~rec) & is_ill_hyb & hp6, "E_Private_IlluminaHybrid_HP6",
                            "F_Other_Private"
                        )
                    )
                )
            )
        ),
        index=df.index,
    )


def paired_and_fisher_stats(sub: pd.DataFrame, bp_col: str, ctrl_col: str) -> dict:
    valid = sub[sub[bp_col].notna() & sub[ctrl_col].notna()]
    nv = len(valid)
    if nv == 0:
        return {}
    bp_b = valid[bp_col].astype(bool).values
    ct_b = valid[ctrl_col].astype(bool).values
    a = int(bp_b.sum())
    c = int(ct_b.sum())
    or_f, p_f = fisher_exact([[a, nv - a], [c, nv - c]])
    # Paired exact McNemar's test on discordant pairs (b = bp=1 & ctrl=0; d = bp=0 & ctrl=1)
    disc_bp = int((bp_b & (~ct_b)).sum())
    disc_ct = int(((~bp_b) & ct_b).sum())
    n_disc = disc_bp + disc_ct
    p_mcn = float(binomtest(disc_bp, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    or_mcn = round(disc_bp / disc_ct, 3) if disc_ct > 0 else (float("inf") if disc_bp > 0 else 1.0)
    return {
        "n": int(nv),
        "bp_n": a, "bp_pct": round(100.0 * a / nv, 2),
        "ctrl_n": c, "ctrl_pct": round(100.0 * c / nv, 2),
        "fisher_or": round(float(or_f), 3), "fisher_p": float(p_f),
        "mcnemar_bp_only": disc_bp, "mcnemar_ctrl_only": disc_ct,
        "mcnemar_or": or_mcn, "mcnemar_p": p_mcn,
    }


def run_hp_battery_v8_1(df_in: pd.DataFrame) -> dict:
    res = {}
    strata = [
        ("ALL", df_in),
        ("Frameshift_verified_junction", df_in[(df_in["disruption_subtype"] == "frameshift") & (df_in["bp_kind"] == "verified_frameshift_junction")]),
        ("Frameshift_stop_coord_only", df_in[(df_in["disruption_subtype"] == "frameshift") & (df_in["bp_kind"] == "exact_internal_stop")]),
        ("Frameshift_all_in_subset", df_in[df_in["disruption_subtype"] == "frameshift"]),
        ("InternalStop_exact_stop", df_in[(df_in["disruption_subtype"] == "internal_stop") & (df_in["bp_kind"] == "exact_internal_stop")]),
        ("InternalStop_all_in_subset", df_in[df_in["disruption_subtype"] == "internal_stop"]),
        ("Illumina_or_Hybrid", df_in[df_in["tech_category"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"])]),
        ("ONT_only", df_in[df_in["tech_category"] == "ONT-only"]),
        ("PacBio_only", df_in[df_in["tech_category"] == "PacBio-only"]),
        ("VerifiedFS_Illumina_or_Hybrid", df_in[(df_in["bp_kind"] == "verified_frameshift_junction") & (df_in["tech_category"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"]))]),
        ("VerifiedFS_ONT_only", df_in[(df_in["bp_kind"] == "verified_frameshift_junction") & (df_in["tech_category"] == "ONT-only")]),
        ("VerifiedFS_PacBio_only", df_in[(df_in["bp_kind"] == "verified_frameshift_junction") & (df_in["tech_category"] == "PacBio-only")]),
    ]
    for tag, sub in strata:
        if len(sub) == 0:
            continue
        s5 = paired_and_fisher_stats(sub, "hp_ge5", "ctrl_hp_ge5")
        s6 = paired_and_fisher_stats(sub, "hp_ge6", "ctrl_hp_ge6")
        s5_s10 = paired_and_fisher_stats(sub, "hp_strict10_ge5", "ctrl_strict10_ge5")
        s6_s10 = paired_and_fisher_stats(sub, "hp_strict10_ge6", "ctrl_strict10_ge6")
        if not s5:
            continue
        res[tag] = {
            "n": s5["n"],
            "hp5_bp_pct": s5["bp_pct"], "hp5_ctrl_pct": s5["ctrl_pct"],
            "hp5_or": s5["fisher_or"], "hp5_p": s5["fisher_p"],
            "hp5_mcnemar_bp_only": s5["mcnemar_bp_only"], "hp5_mcnemar_ctrl_only": s5["mcnemar_ctrl_only"],
            "hp5_mcnemar_or": s5["mcnemar_or"], "hp5_mcnemar_p": s5["mcnemar_p"],
            "hp6_bp_pct": s6["bp_pct"], "hp6_ctrl_pct": s6["ctrl_pct"],
            "hp6_or": s6["fisher_or"], "hp6_p": s6["fisher_p"],
            "hp6_mcnemar_bp_only": s6["mcnemar_bp_only"], "hp6_mcnemar_ctrl_only": s6["mcnemar_ctrl_only"],
            "hp6_mcnemar_or": s6["mcnemar_or"], "hp6_mcnemar_p": s6["mcnemar_p"],
            "hp5_strict10_bp_pct": s5_s10.get("bp_pct"), "hp5_strict10_ctrl_pct": s5_s10.get("ctrl_pct"),
            "hp5_strict10_or": s5_s10.get("fisher_or"), "hp5_strict10_mcnemar_p": s5_s10.get("mcnemar_p"),
            "hp6_strict10_bp_pct": s6_s10.get("bp_pct"), "hp6_strict10_ctrl_pct": s6_s10.get("ctrl_pct"),
            "hp6_strict10_or": s6_s10.get("fisher_or"), "hp6_strict10_mcnemar_p": s6_s10.get("mcnemar_p"),
        }
    return res


def summarize_cohort_v8_1(
    df_c3: pd.DataFrame, man: pd.DataFrame, label: str,
    col_strict: str, col_strict_patched: str, col_def: str, col_off: str | None = None
):
    n_tot = len(df_c3)
    gen_by_tech = man.groupby("tech_category")["accession"].nunique()
    print(f"\n{'='*84}\nCOHORT: {label} (n={n_tot:,} Class 3 loci across {df_c3['accession'].nunique()} genomes)\n{'='*84}", flush=True)

    # Hard v8.1 invariant check: ZERO verified_frameshift_junction rows without frameshift_split!
    has_fs_flag = df_c3["disruption_flags"].fillna("").str.contains("frameshift_split")
    vfj = df_c3["bp_kind"] == "verified_frameshift_junction"
    n_unflagged_vfj = int((vfj & (~has_fs_flag)).sum())
    assert n_unflagged_vfj == 0, f"INVARIANT VIOLATION in {label}: {n_unflagged_vfj} verified_frameshift_junction rows lack frameshift_split!"

    # Subtype x breakpoint cross-tabulation
    xtab = {}
    for (st, bk), cnt in df_c3.groupby(["disruption_subtype", "bp_kind"]).size().items():
        xtab.setdefault(st, {})[bk] = int(cnt)

    summary = {
        "label": label,
        "n_total": int(n_tot),
        "n_genomes_with_c3": int(df_c3["accession"].nunique()),
        "n_unflagged_verified_fs_junctions": n_unflagged_vfj,
        "evidence_tier_counts": df_c3["c3_evidence_tier"].value_counts().to_dict(),
        "localization_tier_counts": df_c3["bp_localization_tier"].value_counts().to_dict(),
        "bp_kind_counts": df_c3["bp_kind"].value_counts().to_dict(),
        "subtype_by_bp_kind": xtab,
        "n_localized_bp": int(df_c3["is_localized_bp"].sum()),
        "pct_localized_bp": round(100.0 * df_c3["is_localized_bp"].mean(), 2),
        "n_verified_fs_junctions": int(vfj.sum()),
        "n_5pct_bin_recurrent": int(df_c3["is_5pct_bin_recurrent"].sum()),
        "n_0p1pct_bin_recurrent": int(df_c3["is_0p1pct_bin_recurrent"].sum()),
    }

    def pct_true(s):
        v = s.dropna()
        return round(float(v.astype(bool).mean() * 100.0), 2) if len(v) else None

    by_tech = {}
    for tc, g in df_c3.groupby("tech_category"):
        ng = int(gen_by_tech.get(tc, 1))
        gv = g[g["hp_max_len_pm10"].notna() & g["ctrl_hp_max_len_pm10"].notna()]
        gloc = gv[gv["is_localized_bp"]]
        gvfs = gv[gv["bp_kind"] == "verified_frameshift_junction"]
        by_tech[tc] = {
            "n_loci": int(len(g)), "pct_loci": round(100.0 * len(g) / n_tot, 2),
            "n_genomes_cohort": ng, "c3_per_genome": round(len(g) / ng, 3),
            "hp_ge5_pct": pct_true(gv["hp_ge5"]), "ctrl_hp_ge5_pct": pct_true(gv["ctrl_hp_ge5"]),
            "hp_ge6_pct": pct_true(gv["hp_ge6"]),
            "localized_n": int(len(gloc)),
            "localized_hp_ge5_pct": pct_true(gloc["hp_ge5"]), "localized_ctrl_hp_ge5_pct": pct_true(gloc["ctrl_hp_ge5"]),
            "verified_fs_n": int(len(gvfs)),
            "verified_fs_hp_ge5_pct": pct_true(gvfs["hp_ge5"]), "verified_fs_hp_ge6_pct": pct_true(gvfs["hp_ge6"]),
            "bin5pct_recurrent_pct": round(100.0 * g["is_5pct_bin_recurrent"].mean(), 2),
            "strict_present_pct": pct_true(g[col_strict]) if col_strict in g.columns else None,
            "strict_patched_present_pct": pct_true(g[col_strict_patched]) if col_strict_patched in g.columns else None,
            "def_present_pct": pct_true(g[col_def]) if col_def in g.columns else None,
        }
    summary["by_tech"] = by_tech

    by_sub = {}
    col_str_ref = col_strict.replace("present", "refound")
    col_sp_ref = col_strict_patched.replace("present", "refound")
    col_def_ref = col_def.replace("present", "refound")
    for st, g in df_c3.groupby("disruption_subtype"):
        gv = g[g["hp_max_len_pm10"].notna() & g["ctrl_hp_max_len_pm10"].notna()]
        gloc = gv[gv["is_localized_bp"]]
        by_sub[st] = {
            "n_loci": int(len(g)), "pct_loci": round(100.0 * len(g) / n_tot, 2),
            "n_localized": int(g["is_localized_bp"].sum()),
            "n_verified_fs_junction": int((g["bp_kind"] == "verified_frameshift_junction").sum()),
            "n_exact_internal_stop": int((g["bp_kind"] == "exact_internal_stop").sum()),
            "hp_ge5_pct": pct_true(gv["hp_ge5"]), "ctrl_hp_ge5_pct": pct_true(gv["ctrl_hp_ge5"]),
            "hp_ge6_pct": pct_true(gv["hp_ge6"]), "ctrl_hp_ge6_pct": pct_true(gv["ctrl_hp_ge6"]),
            "localized_hp_ge5_pct": pct_true(gloc["hp_ge5"]), "localized_ctrl_hp_ge5_pct": pct_true(gloc["ctrl_hp_ge5"]),
            "bin5pct_recurrent_pct": round(100.0 * g["is_5pct_bin_recurrent"].mean(), 2),
            "off_present_pct": pct_true(g[col_off]) if (col_off and col_off in g.columns) else None,
            "strict_present_pct": pct_true(g[col_strict]) if col_strict in g.columns else None,
            "strict_refound_pct": pct_true(g[col_str_ref]) if col_str_ref in g.columns else None,
            "strict_patched_present_pct": pct_true(g[col_strict_patched]) if col_strict_patched in g.columns else None,
            "strict_patched_refound_pct": pct_true(g[col_sp_ref]) if col_sp_ref in g.columns else None,
            "def_present_pct": pct_true(g[col_def]) if col_def in g.columns else None,
            "def_refound_pct": pct_true(g[col_def_ref]) if col_def_ref in g.columns else None,
        }
    summary["by_subtype"] = by_sub

    istop = df_c3[df_c3["disruption_subtype"] == "internal_stop"]
    istop_nonhp6 = istop[~istop["hp_ge6"].fillna(False).astype(bool)]
    summary["internal_stop_sensitivity"] = {
        "all_n": int(len(istop)),
        "all_strict_present_n": int(istop[col_strict].fillna(False).astype(bool).sum()) if col_strict in istop.columns else None,
        "all_strict_patched_present_n": int(istop[col_strict_patched].fillna(False).astype(bool).sum()) if col_strict_patched in istop.columns else None,
        "nonhp6_n": int(len(istop_nonhp6)),
        "nonhp6_strict_present_n": int(istop_nonhp6[col_strict].fillna(False).astype(bool).sum()) if col_strict in istop_nonhp6.columns else None,
        "nonhp6_strict_patched_present_n": int(istop_nonhp6[col_strict_patched].fillna(False).astype(bool).sum()) if col_strict_patched in istop_nonhp6.columns else None,
    }

    valid_ctrl = df_c3[df_c3["hp_max_len_pm10"].notna() & df_c3["ctrl_hp_max_len_pm10"].notna()].copy()
    valid_loc = valid_ctrl[valid_ctrl["is_localized_bp"]].copy()
    summary["homopolymer_vs_control_all"] = run_hp_battery_v8_1(valid_ctrl)
    summary["homopolymer_vs_control_localized_only"] = run_hp_battery_v8_1(valid_loc)

    loc_b = summary["homopolymer_vs_control_localized_only"]
    vf_s = loc_b.get("Frameshift_verified_junction", {})
    fs_st = loc_b.get("Frameshift_stop_coord_only", {})
    is_s = loc_b.get("InternalStop_exact_stop", {})
    print(f"  [PASS] unflagged verified_frameshift_junction = {n_unflagged_vfj}", flush=True)
    print(f"  Subtype x bp_kind: {json.dumps(xtab)}", flush=True)
    print(f"  PRIMARY Frameshift_verified_junction (n={vf_s.get('n')}): HP>=5 {vf_s.get('hp5_bp_pct')}% vs {vf_s.get('hp5_ctrl_pct')}% (Fisher OR={vf_s.get('hp5_or')}, McNemar P={vf_s.get('hp5_mcnemar_p'):.3e}) | HP>=6 {vf_s.get('hp6_bp_pct')}% vs {vf_s.get('hp6_ctrl_pct')}% (Fisher OR={vf_s.get('hp6_or')}, P={vf_s.get('hp6_p'):.3e}, McNemar P={vf_s.get('hp6_mcnemar_p'):.3e}) | strict10 HP>=6 OR={vf_s.get('hp6_strict10_or')}", flush=True)
    if fs_st:
        print(f"  SEPARATE Frameshift_stop_coord_only  (n={fs_st.get('n')}): HP>=5 {fs_st.get('hp5_bp_pct')}% vs {fs_st.get('hp5_ctrl_pct')}% | HP>=6 {fs_st.get('hp6_bp_pct')}% vs {fs_st.get('hp6_ctrl_pct')}% (OR={fs_st.get('hp6_or')})", flush=True)
    if is_s:
        print(f"  PRIMARY InternalStop_exact_stop      (n={is_s.get('n')}): HP>=5 {is_s.get('hp5_bp_pct')}% vs {is_s.get('hp5_ctrl_pct')}% (Fisher OR={is_s.get('hp5_or')}, P={is_s.get('hp5_p'):.3g}, McNemar P={is_s.get('hp5_mcnemar_p'):.3g}) | HP>=6 {is_s.get('hp6_bp_pct')}% vs {is_s.get('hp6_ctrl_pct')}% (OR={is_s.get('hp6_or')})", flush=True)

    def comp_of(col_name):
        if col_name not in df_c3.columns or not df_c3[col_name].notna().any():
            return {}
        r = df_c3[df_c3[col_name] == True].copy()
        nr = len(r)
        is_ih = r["tech_category"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"])
        is_lr = r["tech_category"].isin(["ONT-only", "PacBio-only", "Long-read (ONT+PacBio)"])
        nonhp6 = ~r["hp_ge6"].fillna(False).astype(bool)
        hp5 = r["hp_ge5"].fillna(False).astype(bool)
        rec = r["is_5pct_bin_recurrent"].astype(bool)
        cand_mask = (is_ih | rec) & nonhp6
        cand_loc_mask = cand_mask & r["is_localized_bp"]
        lr_hp5_mask = is_lr & (~rec) & hp5
        return {
            "n_restored": nr,
            "illumina_or_hybrid_n": int(is_ih.sum()),
            "illumina_or_hybrid_pct": round(100.0 * is_ih.sum() / max(1, nr), 2),
            "nonhp6_illhyb_or_5pctrec_all_n": int(cand_mask.sum()),
            "nonhp6_illhyb_or_5pctrec_all_pct": round(100.0 * cand_mask.sum() / max(1, nr), 2),
            "nonhp6_illhyb_or_5pctrec_localized_n": int(cand_loc_mask.sum()),
            "nonhp6_illhyb_or_5pctrec_localized_pct": round(100.0 * cand_loc_mask.sum() / max(1, nr), 2),
            "nonhp6_illhyb_or_5pctrec_unlocalized_midpoint_n": int((cand_mask & (r["bp_localization_tier"] == "unlocalized_pgap_pseudogene")).sum()),
            "nonhp6_illhyb_or_5pctrec_truncation_edge_n": int((cand_mask & (r["bp_localization_tier"] == "truncation_edge")).sum()),
            "bin5pct_recurrent_n": int(rec.sum()),
            "bin0p1pct_recurrent_n": int(r["is_0p1pct_bin_recurrent"].sum()),
            "multiclade_5pct_recurrent_n": int(r["is_multiclade_5pct_recurrent"].sum()),
            "internal_stop_n": int((r["disruption_subtype"] == "internal_stop").sum()),
            "frameshift_n": int((r["disruption_subtype"] == "frameshift").sum()),
            "private_longread_hp5_n": int(lr_hp5_mask.sum()),
            "private_longread_hp5_pct": round(100.0 * lr_hp5_mask.sum() / max(1, nr), 2),
            "private_longread_hp5_subtypes": r[lr_hp5_mask]["disruption_subtype"].value_counts().to_dict(),
        }

    summary["restored_def_composition"] = comp_of(col_def)
    summary["restored_strict_composition"] = comp_of(col_strict)
    summary["restored_strict_patched_composition"] = comp_of(col_strict_patched)
    return summary


def analyze_pankb_class3_v8_1(df_v8: pd.DataFrame, df_tech: pd.DataFrame, df_paired: pd.DataFrame | None, gff_root: str, full_gff_root: str):
    c3 = df_v8[df_v8["physical_class_resolved"] == "3_PSEUDO_OR_FRAMESHIFT"].copy()
    c3 = c3.merge(df_tech[["accession", "tech_category", "sequencing_tech_raw", "assembly_method", "genome_coverage"]], on="accession", how="left")
    c3["tech_category"] = c3["tech_category"].fillna("Unknown/Missing")

    aln_map = {}
    aln_dir = os.path.join(RES_DIR, "v8_census_per_species")
    for fn in sorted(os.listdir(aln_dir)):
        if fn.startswith("v8_alignments_") and fn.endswith(".tsv.gz"):
            adf = pd.read_csv(os.path.join(aln_dir, fn), sep="\t")
            for _, r in adf.iterrows():
                aln_map[(r["sp_key"], r["accession"], r["pankb_gene"])] = (
                    str(r.get("gff_raw_attr", "") or ""),
                    str(r.get("hsps_json", "[]") or "[]"),
                )

    seq_cache, note_cache, records = {}, {}, []
    for _, row in c3.iterrows():
        spk, acc, gene = row["sp_key"], row["accession"], row["pankb_gene"]
        key = (spk, acc)
        if key not in seq_cache:
            gp = os.path.join(gff_root, spk, f"{acc}.gff")
            seq_cache[key] = load_fasta_from_panaroo_gff(gp) if os.path.exists(gp) else {}
            fgp = os.path.join(full_gff_root, spk, f"{acc}.gff")
            note_cache[key] = load_pgap_pseudo_notes_from_full_gff(fgp)
        cseq = seq_cache[key].get(str(row["tblastn_sseqid"]), "")
        raw_attr, hsps_j = aln_map.get((spk, acc, gene), ("", "[]"))
        try:
            hsps = json.loads(hsps_j)
        except Exception:
            hsps = []

        qlen = int(row["query_len_aa"])
        bp = locate_verified_disruption_breakpoint_v8(hsps, qlen, contig_seq=cseq)
        gff_lt = str(row.get("gff_overlap_locus", "") or "").strip()
        extra_note = note_cache[key].get(gff_lt, "")
        pgap_note = parse_pgap_pseudo_note(raw_attr, extra_note=extra_note)
        dflags = str(row.get("disruption_flags", "") or "")
        sub_type = classify_subtype(dflags, pgap_note)
        ev_tier = str(row.get("c3_evidence_tier", "") or classify_c3_evidence_tier(dflags))

        bp_pos = int(bp["bp_genomic_pos"])
        wlo, whi = int(bp["bp_win_lo"]), int(bp["bp_win_hi"])
        bp_qpos = bp["bp_qpos_norm"]
        if bp_pos > 0:
            hp_len, hp_base = max_homopolymer_in_span(cseq, wlo, whi)
            hp_strict10, _ = max_homopolymer_in_span(cseq, bp_pos - 10, bp_pos + 10)
            lo_s, hi_s = int(row["tblastn_sstart"]), int(row["tblastn_send"])
            if hi_s - lo_s > 60 and pd.notna(hp_len):
                ctrl_pos = lo_s + ((bp_pos - lo_s + (hi_s - lo_s) // 2) % max(1, hi_s - lo_s))
                span_w = max(20, whi - wlo)
                c_lo = ctrl_pos - span_w // 2
                c_hi = c_lo + span_w
                ctrl_hp, _ = max_homopolymer_in_span(cseq, c_lo, c_hi)
                ctrl_strict10, _ = max_homopolymer_in_span(cseq, ctrl_pos - 10, ctrl_pos + 10)
            else:
                ctrl_hp = np.nan
                ctrl_strict10 = np.nan
        else:
            hp_len = hp_strict10 = ctrl_hp = ctrl_strict10 = np.nan
            hp_base = ""

        qbin5 = int(round(float(bp_qpos) * 20)) if pd.notna(bp_qpos) else -1
        qbin01 = int(round(float(bp_qpos) * 1000)) if pd.notna(bp_qpos) else -1
        rec = {
            "species": row["species"], "sp_key": spk, "accession": acc,
            "pankb_gene": gene, "phylo_group": str(row.get("phylo_group", "") or ""),
            "assembly_level": str(row.get("assembly_level", "") or ""),
            "tech_category": row["tech_category"],
            "sequencing_tech_raw": str(row.get("sequencing_tech_raw", "") or ""),
            "disruption_flags": dflags, "c3_evidence_tier": ev_tier,
            "pgap_note_subtype": pgap_note, "disruption_subtype": sub_type,
            "bp_qbin_5pct": qbin5, "bp_qbin_0p1pct": qbin01,
            "orf_len_aa": int(row["orf_len_aa"]), "query_len_aa": qlen,
            "hp_max_len_pm10": hp_len, "hp_max_len_strict10": hp_strict10, "hp_base": hp_base,
            "hp_ge5": (bool(hp_len >= 5) if pd.notna(hp_len) else np.nan),
            "hp_ge6": (bool(hp_len >= 6) if pd.notna(hp_len) else np.nan),
            "hp_ge7": (bool(hp_len >= 7) if pd.notna(hp_len) else np.nan),
            "ctrl_hp_max_len_pm10": ctrl_hp,
            "ctrl_hp_ge5": (bool(ctrl_hp >= 5) if pd.notna(ctrl_hp) else np.nan),
            "ctrl_hp_ge6": (bool(ctrl_hp >= 6) if pd.notna(ctrl_hp) else np.nan),
            "hp_strict10_ge5": (bool(hp_strict10 >= 5) if pd.notna(hp_strict10) else np.nan),
            "hp_strict10_ge6": (bool(hp_strict10 >= 6) if pd.notna(hp_strict10) else np.nan),
            "ctrl_hp_max_len_strict10": ctrl_strict10,
            "ctrl_strict10_ge5": (bool(ctrl_strict10 >= 5) if pd.notna(ctrl_strict10) else np.nan),
            "ctrl_strict10_ge6": (bool(ctrl_strict10 >= 6) if pd.notna(ctrl_strict10) else np.nan),
        }
        rec.update(bp)
        records.append(rec)

    df_out = pd.DataFrame(records)
    gene_n = df_out.groupby(["sp_key", "pankb_gene"])["accession"].transform("nunique")
    bin5_n = df_out.groupby(["sp_key", "pankb_gene", "disruption_subtype", "bp_qbin_5pct"])["accession"].transform("nunique")
    bin01_n = df_out.groupby(["sp_key", "pankb_gene", "disruption_subtype", "bp_qbin_0p1pct"])["accession"].transform("nunique")
    bin5_cl = df_out.groupby(["sp_key", "pankb_gene", "disruption_subtype", "bp_qbin_5pct"])["phylo_group"].transform("nunique")
    df_out["gene_n_genomes_c3"] = gene_n
    df_out["bin5pct_n_genomes_c3"] = bin5_n
    df_out["bin0p1pct_n_genomes_c3"] = bin01_n
    df_out["bin5pct_n_clades_c3"] = bin5_cl
    df_out["is_gene_recurrent"] = gene_n >= 2
    df_out["is_5pct_bin_recurrent"] = bin5_n >= 2
    df_out["is_0p1pct_bin_recurrent"] = bin01_n >= 2
    df_out["is_multiclade_5pct_recurrent"] = bin5_cl >= 2
    df_out["quadrant"] = assign_quadrants(df_out)

    if df_paired is not None:
        for md in ["roary_pgap", "off", "strict", "strict_patched", "def"]:
            sub = df_paired[(df_paired["mode"] == md) & (df_paired["panaroo_status"] != "unmapped_in_panaroo")]
            mp_pres = dict(zip(zip(sub["sp_key"], sub["accession"], sub["pankb_gene"]), sub["panaroo_present"].astype(bool)))
            mp_ref = dict(zip(zip(sub["sp_key"], sub["accession"], sub["pankb_gene"]), sub["panaroo_refound"].astype(bool)))
            df_out[f"present_{md}"] = [mp_pres.get((s, a, g), np.nan) for s, a, g in zip(df_out["sp_key"], df_out["accession"], df_out["pankb_gene"])]
            df_out[f"refound_{md}"] = [mp_ref.get((s, a, g), np.nan) for s, a, g in zip(df_out["sp_key"], df_out["accession"], df_out["pankb_gene"])]
    return df_out


def analyze_panaroo_off_class3_v8_1(
    df_off_raw: pd.DataFrame, df_reloc: pd.DataFrame, df_tech: pd.DataFrame,
    ncbi_meta: pd.DataFrame, full_gff_root: str
):
    assert len(df_off_raw) == len(df_reloc), f"Row mismatch: {len(df_off_raw)} vs {len(df_reloc)}"
    df = df_off_raw.copy().reset_index(drop=True)
    rel = df_reloc.sort_values("row_idx").reset_index(drop=True)

    # Verify exact consistency of frameshift_split between original census and unified re-localization!
    fs_orig = df["frameshift_split"].fillna(False).astype(bool).values
    fs_new = rel["fs_recheck"].fillna(False).astype(bool).values
    n_fs_diff = int((fs_orig != fs_new).sum())
    print(f"  [Re-check] Panaroo-off frameshift_split exact match: {len(df)-n_fs_diff:,}/{len(df):,} (diff={n_fs_diff})", flush=True)

    # Overwrite old v8.0 breakpoint/HP columns with unified v8.1 breakpoint + provenance columns!
    bp_cols = [
        "bp_kind", "bp_localization_tier", "is_localized_bp", "bp_genomic_pos",
        "bp_win_lo", "bp_win_hi", "bp_interval_lo", "bp_interval_hi", "bp_qpos_norm",
        "bp_strand", "bp_phase_shift",
        "bp_hsp1_qrange", "bp_hsp1_srange", "bp_hsp1_sframe",
        "bp_hsp2_qrange", "bp_hsp2_srange", "bp_hsp2_sframe",
        "bp_localization_basis",
        "hp_max_len_pm10", "hp_max_len_strict10", "hp_base",
        "ctrl_hp_max_len_pm10", "ctrl_hp_max_len_strict10",
    ]
    for c in bp_cols:
        df[c] = rel[c].values

    df = df.merge(ncbi_meta[["accession", "phylo_group", "assembly_level"]].drop_duplicates("accession"), on="accession", how="left")
    df = df.merge(df_tech[["accession", "tech_category", "sequencing_tech_raw", "assembly_method", "genome_coverage"]], on="accession", how="left")
    df["tech_category"] = df["tech_category"].fillna("Unknown/Missing")
    df["phylo_group"] = df["phylo_group"].fillna("")
    df["assembly_level"] = df["assembly_level"].fillna("")

    note_cache = {}
    enriched_notes = []
    for spk, acc, pnote, glt in zip(df["sp_key"], df["accession"], df["pgap_note_subtype"].fillna(""), df["gff_overlap_locus"].fillna("")):
        key = (spk, acc)
        if key not in note_cache:
            note_cache[key] = load_pgap_pseudo_notes_from_full_gff(os.path.join(full_gff_root, spk, f"{acc}.gff"))
        extra = note_cache[key].get(str(glt).strip(), "")
        enriched_notes.append(parse_pgap_pseudo_note("", extra_note=extra) if extra else str(pnote))
    df["pgap_note_subtype"] = enriched_notes
    df["disruption_subtype"] = [classify_subtype(str(d or ""), str(p or "")) for d, p in zip(df["disruption_flags"], df["pgap_note_subtype"])]
    if "c3_evidence_tier" not in df.columns:
        df["c3_evidence_tier"] = [classify_c3_evidence_tier(str(d or "")) for d in df["disruption_flags"]]

    hp_num = pd.to_numeric(df["hp_max_len_pm10"], errors="coerce")
    chp_num = pd.to_numeric(df["ctrl_hp_max_len_pm10"], errors="coerce")
    hs10_num = pd.to_numeric(df["hp_max_len_strict10"], errors="coerce")
    cs10_num = pd.to_numeric(df["ctrl_hp_max_len_strict10"], errors="coerce")
    df["hp_max_len_pm10"] = hp_num
    df["ctrl_hp_max_len_pm10"] = chp_num
    df["hp_max_len_strict10"] = hs10_num
    df["ctrl_hp_max_len_strict10"] = cs10_num
    df["hp_ge5"] = np.where(hp_num.notna(), hp_num >= 5, np.nan)
    df["hp_ge6"] = np.where(hp_num.notna(), hp_num >= 6, np.nan)
    df["hp_ge7"] = np.where(hp_num.notna(), hp_num >= 7, np.nan)
    df["ctrl_hp_ge5"] = np.where(chp_num.notna(), chp_num >= 5, np.nan)
    df["ctrl_hp_ge6"] = np.where(chp_num.notna(), chp_num >= 6, np.nan)
    df["hp_strict10_ge5"] = np.where(hs10_num.notna(), hs10_num >= 5, np.nan)
    df["hp_strict10_ge6"] = np.where(hs10_num.notna(), hs10_num >= 6, np.nan)
    df["ctrl_strict10_ge5"] = np.where(cs10_num.notna(), cs10_num >= 5, np.nan)
    df["ctrl_strict10_ge6"] = np.where(cs10_num.notna(), cs10_num >= 6, np.nan)
    df["bp_qbin_5pct"] = df["bp_qpos_norm"].apply(lambda x: int(round(float(x) * 20)) if pd.notna(x) else -1)
    df["bp_qbin_0p1pct"] = df["bp_qpos_norm"].apply(lambda x: int(round(float(x) * 1000)) if pd.notna(x) else -1)

    gene_n = df.groupby(["sp_key", "cluster_gene"])["accession"].transform("nunique")
    bin5_n = df.groupby(["sp_key", "cluster_gene", "disruption_subtype", "bp_qbin_5pct"])["accession"].transform("nunique")
    bin01_n = df.groupby(["sp_key", "cluster_gene", "disruption_subtype", "bp_qbin_0p1pct"])["accession"].transform("nunique")
    bin5_cl = df.groupby(["sp_key", "cluster_gene", "disruption_subtype", "bp_qbin_5pct"])["phylo_group"].transform("nunique")
    df["gene_n_genomes_c3"] = gene_n
    df["bin5pct_n_genomes_c3"] = bin5_n
    df["bin0p1pct_n_genomes_c3"] = bin01_n
    df["bin5pct_n_clades_c3"] = bin5_cl
    df["is_gene_recurrent"] = gene_n >= 2
    df["is_5pct_bin_recurrent"] = bin5_n >= 2
    df["is_0p1pct_bin_recurrent"] = bin01_n >= 2
    df["is_multiclade_5pct_recurrent"] = bin5_cl >= 2
    df["quadrant"] = assign_quadrants(df)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gff-root", default=DEFAULT_WSL_GFF_ROOT)
    ap.add_argument("--full-gff-root", default=DEFAULT_WSL_FULL_GFF_ROOT)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-wsl-reloc", action="store_true", help="Reuse cached WSL reloc output if already present")
    args = ap.parse_args()

    t0 = time.time()
    df_v8 = pd.read_csv(os.path.join(RES_DIR, "v8_direct_dna_census_10species_all_22065_cells.csv.gz"), low_memory=False)
    df_tech = pd.read_csv(os.path.join(RES_DIR, "v7_ncbi_636_sequencing_tech.csv"))
    man = pd.read_csv(os.path.join(RES_DIR, "v5_prespecified_genome_manifest.csv")).merge(
        df_tech[["accession", "tech_category"]], on="accession", how="left"
    )
    man["tech_category"] = man["tech_category"].fillna("Unknown/Missing")

    paired_p = os.path.join(RES_DIR, "v8_five_pipeline_paired_locus_ledger.csv.gz")
    df_paired = pd.read_csv(paired_p, low_memory=False) if os.path.exists(paired_p) else None

    print("=== PanVis v8.1 UNIFIED BREAKPOINT FORENSICS (SHARED LOCATOR + HSP PROVENANCE + PAIRED MCNEMAR) ===", flush=True)
    df_c3_pk = analyze_pankb_class3_v8_1(df_v8, df_tech, df_paired, args.gff_root, args.full_gff_root)
    out_pk = os.path.join(RES_DIR, "v8_1_class3_homopolymer_tech_recurrence_pankb.csv.gz")
    df_c3_pk.to_csv(out_pk, index=False, compression="gzip")

    full_summary = {}
    full_summary["pankb_class3"] = summarize_cohort_v8_1(
        df_c3_pk, man, "PanKB v8.1 Confirmed Class 3 (Unified Breakpoint Locator)",
        col_strict="present_strict", col_strict_patched="present_strict_patched",
        col_def="present_def", col_off="present_off",
    )

    off_in_win = os.path.join(RES_DIR, "v8_panaroo_off_class3_tracked_strict_patched_def.csv.gz")
    reloc_out_win = os.path.join(RES_DIR, "v8_1_panaroo_off_c3_relocalized_raw.csv.gz")
    if (not args.skip_wsl_reloc) or (not os.path.exists(reloc_out_win)):
        with open(WSL_WORKER_WIN, "w", encoding="utf-8", newline="\n") as f:
            f.write(WSL_WORKER_PY)
        # Convert Windows paths to WSL /mnt/c paths
        def win_to_wsl(p: str) -> str:
            p = os.path.abspath(p)
            drv = p[0].lower()
            rest = p[2:].replace("\\", "/")
            return f"/mnt/{drv}{rest}"
        cmd = [
            "wsl", "-d", "Ubuntu-22.04", "--",
            "python3",
            WSL_WORKER_LINUX,
            "--proj-root", win_to_wsl(ROOT),
            "--in-csv", win_to_wsl(off_in_win),
            "--out-csv", win_to_wsl(reloc_out_win),
            "--workers", str(args.workers),
        ]
        print(f"\nLaunching WSL2 unified breakpoint re-localization worker...", flush=True)
        subprocess.run(cmd, check=True)

    ncbi_meta = pd.read_csv(os.path.join(RES_DIR, "v4_ncbi_per_genome_16species.csv.gz"))
    df_off_raw = pd.read_csv(off_in_win, low_memory=False)
    df_reloc = pd.read_csv(reloc_out_win, low_memory=False)
    df_c3_off = analyze_panaroo_off_class3_v8_1(df_off_raw, df_reloc, df_tech, ncbi_meta, args.full_gff_root)
    out_off = os.path.join(RES_DIR, "v8_1_class3_homopolymer_tech_recurrence_panaroo_off.csv.gz")
    df_c3_off.to_csv(out_off, index=False, compression="gzip")

    full_summary["panaroo_off_class3"] = summarize_cohort_v8_1(
        df_c3_off, man, "Panaroo 1.8.1 (refind=off) De Novo Confirmed Class 3 (Unified Breakpoint Locator)",
        col_strict="in_strict_present", col_strict_patched="in_strict_patched_present",
        col_def="in_def_present", col_off=None,
    )

    sum_p = os.path.join(RES_DIR, "v8_1_class3_forensics_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    print(f"\nDONE in {time.time() - t0:.1f}s -> {sum_p}", flush=True)


if __name__ == "__main__":
    main()
