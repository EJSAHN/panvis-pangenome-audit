"""
PanVis v8.0 — Unified 5-Pipeline Same-GFF3 Direct-DNA Census + PanKB (6 Pipelines Total),
5-Way Paired Non-Circular Benchmark (with top-2 BLAST score margin & ambiguity-excluded sensitivity),
and Panaroo-off Class 3 Tracking across `strict`, `strict_patched`, and `default`.

"""
import argparse
import os
import subprocess
import sys

WSL_SCRIPT_WIN = os.environ.get("PANVIS_WSL_CENSUS_SCRIPT", os.path.abspath("./workdir/census_v8_six_pipelines.py"))

WSL_PY = r'''#!/usr/bin/env python3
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

DEFAULT_PROJ_ROOT = os.environ.get("PANVIS_PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
DEFAULT_BASE = os.environ.get("PANVIS_WORKDIR", os.path.abspath("./panvis_panaroo_workdir"))
PANAROO_BIN = os.environ.get("PANVIS_PANAROO_BIN", "")
MAKEBLASTDB = os.path.join(PANAROO_BIN, "makeblastdb")
TBLASTN = os.path.join(PANAROO_BIN, "tblastn")
BLASTP = os.path.join(PANAROO_BIN, "blastp")

SPECIES_ORDER = [
    "Burkholderia_thailandensis",
    "Pseudomonas_E_putida",
    "Vibrio_natriegens",
    "Corynebacterium_glutamicum",
    "Bacillus_subtilis",
    "Escherichia_coli",
    "Streptococcus_mutans",
    "Burkholderia_cenocepacia",
    "Vibrio_vulnificus",
    "Lactiplantibacillus_plantarum",
]

PIPELINES = [
    ("roary_pgap",     "out_roary_pgap",     "Roary 3.13.0 (PGAP, same 636)"),
    ("off",            "out_off",            "Panaroo 1.8.1 (PGAP, refind=off)"),
    ("strict",         "out_strict",         "Panaroo 1.8.1 (PGAP, refind=strict)"),
    ("strict_patched", "out_strict_patched", "Panaroo 1.8.1 (PGAP, strict patched)"),
    ("def",            "out_def",            "Panaroo 1.8.1 (PGAP, refind=default)"),
]

BASE = DEFAULT_BASE
GFF_ROOT = os.path.join(BASE, "gffs")
FULL_GFF_ROOT = os.path.join(BASE, "full_gffs")
RES_DIR = os.path.join(DEFAULT_PROJ_ROOT, "results")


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


def load_lt_coords_from_gff(gff_path: str) -> dict:
    lt_coords = {}
    with open(gff_path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("##FASTA"):
                break
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] not in ("CDS", "pseudogene"):
                continue
            m = re.search(r"locus_tag=([^;]+)", p[8])
            if m:
                lt = m.group(1).strip()
                if lt not in lt_coords:
                    lt_coords[lt] = (p[0], int(p[3]), int(p[4]), p[6])
    return lt_coords


def build_roary_ref_nt_from_gffs(sp_key: str, gpa: pd.DataFrame, acc_cols: list, pref_anc: str = "") -> dict:
    from panvis.dna_classifier import revcomp
    ordered_accs = ([pref_anc] + [a for a in acc_cols if a != pref_anc]) if pref_anc in acc_cols else list(acc_cols)
    need_by_acc = {}
    for _, row in gpa.iterrows():
        gcl = str(row["Gene"]).strip()
        if not gcl:
            continue
        for ac in ordered_accs:
            val = str(row.get(ac, "") or "").strip()
            if val:
                tok = re.split(r"[;\t ]+", val)[0].strip()
                if tok:
                    need_by_acc.setdefault(ac, []).append((gcl, tok))
                    break
    ref_nt = {}
    for ac, pairs in need_by_acc.items():
        gp = os.path.join(GFF_ROOT, sp_key, f"{ac}.gff")
        if not os.path.exists(gp):
            continue
        lt_coords = load_lt_coords_from_gff(gp)
        seqs = load_fasta_from_panaroo_gff(gp)
        for gcl, lt in pairs:
            cinfo = lt_coords.get(lt)
            if not cinfo:
                continue
            sq, st, en, strand = cinfo
            s = seqs.get(sq, "")
            if not s or st < 1 or en > len(s) or en < st:
                continue
            sub = s[st - 1:en]
            if strand == "-":
                sub = revcomp(sub)
            ref_nt[gcl] = sub
    return ref_nt


def read_pan_ref_fasta(path: str, is_roary: bool) -> dict:
    seqs, cur, buf = {}, None, []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                parts = ln[1:].strip().split()
                cur = parts[1] if (is_roary and len(parts) >= 2) else parts[0]
                buf = []
            else:
                buf.append(ln.strip())
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def max_homopolymer_in_window(seq: str, pos_1based: int, pad: int = 10):
    """Returns (max_run_len, base) or (np.nan, '') if sequence/coordinate missing (NEVER coerces missing -> 0!)."""
    if not seq or pos_1based is None or pos_1based <= 0 or pos_1based > len(seq):
        return np.nan, ""
    lo = max(0, pos_1based - 1 - pad)
    hi = min(len(seq), pos_1based + pad)
    win = seq[lo:hi]
    if not win:
        return np.nan, ""
    best_len, best_base = 1, win[0] if win[0] in "ACGT" else ""
    for m in re.finditer(r"([ACGT])\1+", win):
        L = m.end() - m.start()
        if L > best_len:
            best_len = L
            best_base = m.group(1)
    return int(best_len), best_base


def parse_pgap_pseudo_note(raw_attr: str) -> str:
    if not raw_attr:
        return ""
    m = re.search(r"Note=([^;]+)", raw_attr)
    if not m:
        return ""
    note = m.group(1).replace("%3B", ";").replace("%2C", ",").lower()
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


def locate_bp_from_core(core: list, qlen_aa: int):
    if not core:
        return -1, np.nan, "none"
    q_ord = sorted(core, key=lambda h: (h["qstart"], h["qend"]))
    strand = "+" if q_ord[0]["sframe"] > 0 else "-"
    for h1, h2 in zip(q_ord[:-1], q_ord[1:]):
        if strand == "+":
            g_pos = (max(h1["sstart"], h1["send"]) + min(h2["sstart"], h2["send"])) // 2
        else:
            g_pos = (min(h1["sstart"], h1["send"]) + max(h2["sstart"], h2["send"])) // 2
        q_pos = (h1["qend"] + h2["qstart"]) / (2.0 * max(1, qlen_aa))
        return g_pos, round(q_pos, 3), "frameshift_junction"
    for h in q_ord:
        sseq = str(h.get("sseq", ""))
        qseq = str(h.get("qseq", ""))
        if "*" in sseq:
            s_step = q_step = 0
            for qc, sc in zip(qseq, sseq):
                if sc == "*":
                    g_pos = (h["sstart"] + s_step * 3 + 1) if strand == "+" else (h["sstart"] - s_step * 3 - 1)
                    q_pos = (h["qstart"] + q_step) / max(1.0, qlen_aa)
                    return g_pos, round(q_pos, 3), "internal_stop_codon"
                if sc != "-":
                    s_step += 1
                if qc != "-":
                    q_step += 1
    h_f, h_l = q_ord[0], q_ord[-1]
    if h_l["qend"] < qlen_aa - 5:
        return h_l["send"], round(h_l["qend"] / max(1.0, qlen_aa), 3), "c_term_truncation_edge"
    if h_f["qstart"] > 5:
        return h_f["sstart"], round(h_f["qstart"] / max(1.0, qlen_aa), 3), "n_term_truncation_edge"
    lo = min(h_f["sstart"], h_f["send"]); hi = max(h_l["sstart"], h_l["send"])
    return (lo + hi) // 2, 0.50, "full_span_pseudo"


def run_genome_pipeline_census(task):
    from panvis.dna_classifier import (
        parse_target_gff_cds,
        select_core_locus_hsps_v6,
        analyze_core_hsp_disruption_v8,
        classify_c3_evidence_tier,
        check_gff_overlap_v6,
        extract_verified_table11_orf_v6,
        analyze_inter_flank_region,
        find_nearby_ngap,
        classify_locus_v6,
    )
    (sp_key, sp_name, mode, pipe_label, acc, pan_gff_path, full_gff_path,
     abs_clusters, cat_by_gene, anchor_prot_db, thr, block_tasks_for_acc) = task
    if not abs_clusters:
        return []

    wdir = tempfile.mkdtemp(prefix=f"v8pr_{mode}_{acc}_")
    try:
        t_seqs = load_fasta_from_panaroo_gff(pan_gff_path)
        t_gff = parse_target_gff_cds(full_gff_path)
        t_clens = {k: len(v) for k, v in t_seqs.items()}
        targ_fna = os.path.join(wdir, "targ.fna")
        with open(targ_fna, "w") as f:
            for k, s in t_seqs.items():
                f.write(f">{k}\n{s}\n")

        q_seqs = {}
        for g_cl, _, _ in abs_clusters:
            info = cat_by_gene[g_cl]
            q_seqs[g_cl] = info["aa_seq"]
            for fk in (info.get("flankL", ""), info.get("flankR", "")):
                if fk and fk in cat_by_gene:
                    q_seqs[fk] = cat_by_gene[fk]["aa_seq"]
        for _, binfo in block_tasks_for_acc.items():
            for fk in (binfo["b_flankL"], binfo["b_flankR"]):
                if fk and fk in cat_by_gene:
                    q_seqs[fk] = cat_by_gene[fk]["aa_seq"]

        q_fa = os.path.join(wdir, "q.faa")
        db_p = os.path.join(wdir, "db")
        tbl_out = os.path.join(wdir, "tbl.tsv")
        with open(q_fa, "w") as f:
            for qid, s in q_seqs.items():
                f.write(f">{qid}\n{s}\n")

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

        prelim = []
        rbh_queries = {}
        for g_cl, p_occ, p_nabs in abs_clusters:
            info = cat_by_gene[g_cl]
            qlen_aa = int(info["aa_len"])
            hlist = hits.get(g_cl, [])

            fl_c = info.get("flankL", "")
            fr_c = info.get("flankR", "")
            fl_hits = [h for h in hits.get(fl_c, []) if h["pident"] >= thr["flank_min_pident"] and h["q_span_cov"] >= thr["flank_min_qcov"]] if fl_c else []
            fr_hits = [h for h in hits.get(fr_c, []) if h["pident"] >= thr["flank_min_pident"] and h["q_span_cov"] >= thr["flank_min_qcov"]] if fr_c else []
            fl_top = fl_hits[0] if fl_hits else None
            fr_top = fr_hits[0] if fr_hits else None
            fl_ctg = fl_top["sseqid"] if fl_top else ""
            fr_ctg = fr_top["sseqid"] if fr_top else ""
            fl_mid = (fl_top["sstart"] + fl_top["send"]) // 2 if fl_top else -1
            fr_mid = (fr_top["sstart"] + fr_top["send"]) // 2 if fr_top else -1
            fl_dend = min(min(fl_top["sstart"], fl_top["send"]) - 1, max(0, t_clens.get(fl_ctg, 0) - max(fl_top["sstart"], fl_top["send"]))) if fl_top else -1
            fr_dend = min(min(fr_top["sstart"], fr_top["send"]) - 1, max(0, t_clens.get(fr_ctg, 0) - max(fr_top["sstart"], fr_top["send"]))) if fr_top else -1
            same_ctg_flanks = bool(fl_top and fr_top and fl_ctg == fr_ctg)
            diff_ctg_flanks = bool(fl_top and fr_top and fl_ctg != fr_ctg)
            diff_ctg_near_end = bool(
                diff_ctg_flanks and (
                    (0 <= fl_dend <= thr["diff_contig_flank_max_dist_to_end_bp"])
                    or (0 <= fr_dend <= thr["diff_contig_flank_max_dist_to_end_bp"])
                )
            )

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

            def check_syn(ctg, lo_s, hi_s):
                mid = (lo_s + hi_s) // 2
                near_fl = bool(fl_top and fl_ctg == ctg and abs(mid - fl_mid) <= thr["syntenic_one_flank_max_dist_bp"])
                near_fr = bool(fr_top and fr_ctg == ctg and abs(mid - fr_mid) <= thr["syntenic_one_flank_max_dist_bp"])
                brack = False
                if same_ctg_flanks and fl_ctg == ctg:
                    b_lo, b_hi = min(fl_mid, fr_mid), max(fl_mid, fr_mid)
                    if (b_hi - b_lo <= thr["syntenic_bracket_max_span_bp"]) and (b_lo - 2000 <= mid <= b_hi + 2000):
                        brack = True
                return brack, (near_fl or near_fr or brack)

            scored = []
            for grp in loci_groups:
                cseq_g = t_seqs.get(grp[0]["sseqid"], "")
                core, u_qcov, s_lo, s_hi, fs_split, any_stop = select_core_locus_hsps_v6(
                    grp, qlen_aa=qlen_aa, max_gap_bp=thr["same_locus_hsp_merge_max_gap_bp"],
                    contig_seq=cseq_g,
                )
                _, non_mono, _ = analyze_core_hsp_disruption_v8(core, "+" if core[0]["sframe"] > 0 else "-", contig_seq="")
                top_h = core[0]
                brack, syn_any = check_syn(top_h["sseqid"], s_lo, s_hi)
                scored.append((syn_any and u_qcov >= 0.50 and top_h["pident"] >= 60.0, top_h["bitscore"], u_qcov, s_lo, s_hi, brack, syn_any, core, fs_split, any_stop, non_mono))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

            if scored:
                _, _, union_qcov, lo_s, hi_s, syn_brack, syn_any, core, frameshift_split, any_tbl_stop, non_mono = scored[0]
                top = core[0]
                hit_strand = "+" if top["sframe"] > 0 else "-"
                top_lo, top_hi = min(top["sstart"], top["send"]), max(top["sstart"], top["send"])
                sseqid = top["sseqid"]
                cseq = t_seqs.get(sseqid, "")
                clen = len(cseq)
                d_end = min(lo_s - 1, max(0, clen - hi_s)) if clen > 0 else -1
                near_n_bp, _ = find_nearby_ngap(t_seqs, sseqid, lo_s, hi_s, pad=thr["nearby_N_gap_pad_bp"])
                gff_st, gff_g, gff_lt, gff_cs, gff_ce, gff_str, gff_attr = check_gff_overlap_v6(
                    t_gff, sseqid, top_lo, top_hi, hit_strand=hit_strand, min_ov=thr["gff_cds_min_overlap_frac"]
                )
                pgap_coords = (gff_cs, gff_ce, gff_str) if gff_st == "OVERLAP_INTACT_CDS" else None
                orf = extract_verified_table11_orf_v6(
                    cseq, top["sstart"], top["send"], top["sframe"], qlen_aa,
                    pgap_cds_coords=pgap_coords,
                    min_len_ratio=thr["intact_min_orf_len_ratio"],
                    max_len_ratio=thr["intact_max_orf_len_ratio"],
                )
                bp_pos, bp_qpos, bp_kind = locate_bp_from_core(core, qlen_aa)
                hp_len, hp_base = max_homopolymer_in_window(cseq, bp_pos, pad=10)
                if hi_s - lo_s > 60 and bp_pos > 0:
                    ctrl_pos = lo_s + ((bp_pos - lo_s + (hi_s - lo_s) // 2) % max(1, hi_s - lo_s))
                    ctrl_hp, _ = max_homopolymer_in_window(cseq, ctrl_pos, pad=10)
                else:
                    ctrl_hp = np.nan
                if union_qcov >= thr["disrupted_min_union_qcov"] and top["pident"] >= thr["disrupted_min_pident"] and len(orf["orf_aa_seq"]) >= 15:
                    rbh_queries[g_cl] = orf["orf_aa_seq"]
            else:
                union_qcov = 0.0; lo_s = hi_s = d_end = -1; clen = 0
                syn_brack = syn_any = frameshift_split = any_tbl_stop = non_mono = False
                sseqid = ""; near_n_bp = 0; gff_st = "NO_HIT"; gff_g = ""; gff_lt = ""; gff_attr = ""; top = None; core = []
                bp_pos, bp_qpos, bp_kind, hp_len, hp_base, ctrl_hp = -1, np.nan, "none", np.nan, "", np.nan
                orf = {
                    "orf_len_aa": 0, "orf_len_ratio": 0.0, "orf_start_codon": "",
                    "orf_start_is_canonical": False, "orf_has_start": False, "orf_has_stop": False,
                    "orf_internal_stops": 0, "orf_n_count": 0, "orf_nt_coords": "", "orf_aa_seq": "",
                    "orf_is_intact_full": False, "orf_source": "none", "pgap_cds_frame_consistent": False,
                }

            inter_span = inter_n = max_inter_n = -1; inter_n_coords = ""; circ_wrap = False
            if same_ctg_flanks:
                inter_span, inter_n, max_inter_n, inter_n_coords, circ_wrap = analyze_inter_flank_region(
                    t_seqs, fl_ctg, fl_mid, fr_mid, max_span=thr["inter_flank_deletion_max_span_bp"]
                )

            prelim.append({
                "g_cl": g_cl, "p_occ": p_occ, "p_nabs": p_nabs, "qlen_aa": qlen_aa, "top": top, "core": core,
                "lo_s": lo_s, "hi_s": hi_s, "sseqid": sseqid,
                "union_qcov": union_qcov, "orf": orf, "frameshift_split": frameshift_split,
                "non_mono": non_mono, "any_tbl_stop": any_tbl_stop, "syn_any": syn_any, "d_end": d_end,
                "near_n_bp": near_n_bp, "gff_st": gff_st, "gff_lt": gff_lt, "gff_attr": gff_attr,
                "bp_pos": bp_pos, "bp_qpos": bp_qpos, "bp_kind": bp_kind,
                "hp_len": hp_len, "hp_base": hp_base, "ctrl_hp": ctrl_hp,
                "same_ctg_flanks": same_ctg_flanks, "diff_ctg_flanks": diff_ctg_flanks,
                "diff_ctg_near_end": diff_ctg_near_end, "fl_ctg": fl_ctg, "fr_ctg": fr_ctg,
                "fl_dend": fl_dend, "fr_dend": fr_dend, "fl_top": fl_top, "fr_top": fr_top,
                "inter_span": inter_span, "inter_n": inter_n, "max_inter_n": max_inter_n,
                "inter_n_coords": inter_n_coords, "circ_wrap": circ_wrap,
            })

        rbh_map = {}
        if rbh_queries:
            rq_fa = os.path.join(wdir, "rbh_q.faa")
            rbh_out = os.path.join(wdir, "rbh.tsv")
            with open(rq_fa, "w") as f:
                for qid, s in rbh_queries.items():
                    f.write(f">{qid}\n{s}\n")
            subprocess.run([
                BLASTP, "-query", rq_fa, "-db", anchor_prot_db, "-out", rbh_out,
                "-evalue", "1e-5", "-max_target_seqs", "5", "-num_threads", "1",
                "-seg", "yes", "-soft_masking", "true",
                "-outfmt", "6 qseqid sseqid pident bitscore",
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            by_q = {}
            if os.path.exists(rbh_out):
                with open(rbh_out) as f:
                    for ln in f:
                        p = ln.rstrip("\n").split("\t")
                        if len(p) >= 4:
                            by_q.setdefault(p[0], []).append((p[1], float(p[2]), float(p[3])))
            for qid, blist in by_q.items():
                blist.sort(key=lambda x: -x[2])
                top_s, top_pid, top_bs = blist[0]
                is_match = any((s == qid) and (bs >= top_bs * (1.0 - thr["rbh_bitscore_tie_rel_tol"])) for s, _, bs in blist)
                rbh_map[qid] = (top_s, top_pid, is_match)

        rows = []
        max_blk_span = int(thr.get("stage2_block_max_span_bp", 300000))
        for item in prelim:
            g_cl = item["g_cl"]
            top = item["top"]
            orf = item["orf"]
            pident = top["pident"] if top else np.nan
            rbh_top, rbh_pid, rbh_ok = rbh_map.get(g_cl, ("", np.nan, False))
            pclass1, reason1, dflags, orth_ok, para_only = classify_locus_v6(
                has_hit=(top is not None), union_qcov=item["union_qcov"],
                pident=float(pident) if pd.notna(pident) else 0.0,
                orf=orf, frameshift_split=item["frameshift_split"], any_tbl_stop=item["any_tbl_stop"],
                syn_any=item["syn_any"], rbh_ok=rbh_ok, rbh_top=rbh_top,
                d_end=item["d_end"], near_n_bp=item["near_n_bp"],
                gff_st=item["gff_st"], gff_lt=item["gff_lt"],
                same_ctg_flanks=item["same_ctg_flanks"], diff_ctg_flanks=item["diff_ctg_flanks"],
                diff_ctg_near_end=item["diff_ctg_near_end"], fl_ctg=item["fl_ctg"], fr_ctg=item["fr_ctg"],
                fl_dend=item["fl_dend"], fr_dend=item["fr_dend"],
                fl_present=(item["fl_top"] is not None), fr_present=(item["fr_top"] is not None),
                inter_span=item["inter_span"], inter_n=item["inter_n"],
                max_inter_n=item["max_inter_n"], inter_n_coords=item["inter_n_coords"],
                circ_wrap=item["circ_wrap"], thr=thr,
            )

            pclass2 = pclass1
            bmode = "stage1_resolved"
            if pclass1 == "6_UNRESOLVED_NO_DNA" and g_cl in block_tasks_for_acc:
                binfo = block_tasks_for_acc[g_cl]
                fl_h_l = [h for h in hits.get(binfo["b_flankL"], []) if h["pident"] >= thr["flank_min_pident"] and h["q_span_cov"] >= thr["flank_min_qcov"]]
                fr_h_l = [h for h in hits.get(binfo["b_flankR"], []) if h["pident"] >= thr["flank_min_pident"] and h["q_span_cov"] >= thr["flank_min_qcov"]]
                if fl_h_l and fr_h_l:
                    flh, frh = fl_h_l[0], fr_h_l[0]
                    fc, rc = flh["sseqid"], frh["sseqid"]
                    fmid = (flh["sstart"] + flh["send"]) // 2
                    rmid = (frh["sstart"] + frh["send"]) // 2
                    fd = min(min(flh["sstart"], flh["send"]) - 1, max(0, t_clens.get(fc, 0) - max(flh["sstart"], flh["send"])))
                    rd = min(min(frh["sstart"], frh["send"]) - 1, max(0, t_clens.get(rc, 0) - max(frh["sstart"], frh["send"])))
                    if fc == rc:
                        spn, tn, mn, _, _ = analyze_inter_flank_region(t_seqs, fc, fmid, rmid, max_span=max_blk_span)
                        if 0 <= spn <= max_blk_span:
                            if mn >= thr["inter_flank_N_gap_min_run_bp"] or tn >= thr["inter_flank_N_gap_min_total_bp"]:
                                pclass2 = "4_ASSEMBLY_GAP_OR_CONTIG_BREAK"
                                bmode = "block_same_contig_N_gap"
                            else:
                                pclass2 = "5_CONFIRMED_SYNTENIC_DELETION"
                                bmode = "block_same_contig_clean_deletion"
                    elif (0 <= fd <= thr["diff_contig_flank_max_dist_to_end_bp"]) or (0 <= rd <= thr["diff_contig_flank_max_dist_to_end_bp"]):
                        pclass2 = "4_ASSEMBLY_GAP_OR_CONTIG_BREAK"
                        bmode = "block_split_contigs_near_end"

            c3_tier = classify_c3_evidence_tier(dflags) if pclass2 == "3_PSEUDO_OR_FRAMESHIFT" else ""
            rows.append({
                "pipeline_key": mode, "pipeline": pipe_label,
                "species": sp_name, "sp_key": sp_key, "accession": acc,
                "cluster_gene": g_cl, "cluster_occ": float(item["p_occ"]), "cluster_n_absent": int(item["p_nabs"]),
                "query_len_aa": int(item["qlen_aa"]),
                "tblastn_pident": pident, "tblastn_union_qcov": item["union_qcov"],
                "tblastn_sseqid": item["sseqid"], "tblastn_sstart": item["lo_s"], "tblastn_send": item["hi_s"],
                "tblastn_n_hsps_locus": len(item["core"]),
                "frameshift_split": bool(item["frameshift_split"]),
                "non_monotonic_hsp_order": bool(item["non_mono"]),
                "tblastn_internal_stop": bool(item["any_tbl_stop"]),
                "orf_nt_coords": orf["orf_nt_coords"], "orf_len_aa": int(orf["orf_len_aa"]),
                "orf_len_ratio": float(orf["orf_len_ratio"]), "orf_has_start": bool(orf["orf_has_start"]),
                "orf_has_stop": bool(orf["orf_has_stop"]), "orf_internal_stops": int(orf["orf_internal_stops"]),
                "orf_n_count": int(orf["orf_n_count"]), "orf_is_intact_full": bool(orf["orf_is_intact_full"]),
                "pgap_cds_frame_consistent": bool(orf["pgap_cds_frame_consistent"]),
                "gff_overlap_state": item["gff_st"], "gff_overlap_locus": item["gff_lt"],
                "pgap_note_subtype": parse_pgap_pseudo_note(item["gff_attr"]),
                "disruption_flags": dflags, "c3_evidence_tier": c3_tier,
                "ortholog_confirmed": orth_ok, "paralog_only_hit": para_only,
                "bp_genomic_pos": int(item["bp_pos"]), "bp_qpos_norm": item["bp_qpos"], "bp_kind": item["bp_kind"],
                "hp_max_len_pm10": item["hp_len"], "hp_base": item["hp_base"],
                "ctrl_hp_max_len_pm10": item["ctrl_hp"],
                "physical_class_1flank": pclass1, "physical_class_resolved": pclass2,
                "block_resolution_mode": bmode,
            })
        return rows
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def run_paired_five_pipeline_benchmark(df_pankb: pd.DataFrame, df_nc_cat: pd.DataFrame):
    """
    Track EVERY PanKB v8 locus across ALL 5 same-GFF3 pipelines:
      roary_pgap, off, strict, strict_patched, def
    Logs exact mapping method, top-1/top-2 BLAST bitscores & score margin, multi-target tie flag,
    and many-to-one ambiguity flag.
    """
    from panvis.dna_classifier import translate_t11
    paired_rows = []
    q_aa_map = {
        (r["sp_key"], r["pankb_gene"]): str(r["aminoacid_seq"] or "").strip().upper().rstrip("*")
        for _, r in df_nc_cat.iterrows() if r["eligible_protein_coding"]
    }

    for sp_key in SPECIES_ORDER:
        sub_pk = df_pankb[(df_pankb["sp_key"] == sp_key) & (df_pankb["physical_class_1flank"] != "0_EXCLUDED_NONCODING_OR_NO_QUERY")].copy()
        if len(sub_pk) == 0:
            continue
        sp_name = sub_pk["species"].iloc[0]

        for mode, out_sub, _ in PIPELINES:
            out_dir = os.path.join(BASE, out_sub, sp_key)
            csv_p = os.path.join(out_dir, "gene_presence_absence.csv")
            ref_fa = os.path.join(out_dir, "pan_genome_reference.fa")
            if not os.path.exists(csv_p):
                continue
            is_roary = (mode == "roary_pgap")
            if (not is_roary) and (not os.path.exists(ref_fa)):
                continue
            gpa = pd.read_csv(csv_p, dtype=str, low_memory=False).fillna("")
            acc_cols = [c for c in gpa.columns if c.startswith(("GCF_", "GCA_"))]
            acc_set = set(acc_cols)

            lt_to_pcluster = {}
            gpa_idx = {}
            for _, row in gpa.iterrows():
                pcl = row["Gene"]
                row_d = {}
                for ac in acc_cols:
                    val = row[ac].strip()
                    if val:
                        row_d[ac] = val
                        for tok in re.split(r"[;\t ]+", val):
                            tok = tok.strip()
                            if tok and ("refound" not in tok.lower()):
                                lt_to_pcluster[tok] = pcl
                gpa_idx[pcl] = row_d

            pk_genes = sorted(sub_pk["pankb_gene"].unique().tolist())
            pk_to_pcl = {}
            pk_map_method = {}
            pk_blast_meta = {}  # pg -> (top1_bs, top2_bs, margin, tie_flag)
            unmapped_pk = []
            anc_lt_by_gene = sub_pk.groupby("pankb_gene")["anchor_orig_locus_tag"].first().to_dict()
            for pg in pk_genes:
                alt = str(anc_lt_by_gene.get(pg, "") or "").strip()
                if alt and alt in lt_to_pcluster:
                    pk_to_pcl[pg] = lt_to_pcluster[alt]
                    pk_map_method[pg] = "exact_refseq_locus_tag"
                else:
                    unmapped_pk.append(pg)

            if unmapped_pk:
                wdir = tempfile.mkdtemp(prefix=f"v8pmap_{sp_key}_{mode}_")
                try:
                    ref_seqs = read_pan_ref_fasta(ref_fa, is_roary=is_roary) if os.path.exists(ref_fa) else build_roary_ref_nt_from_gffs(sp_key, gpa, acc_cols)
                    db_faa = os.path.join(wdir, "pan_ref.faa")
                    with open(db_faa, "w") as f:
                        for gid, nt in ref_seqs.items():
                            aa = translate_t11(nt).rstrip("*").replace("*", "")
                            if len(aa) >= 15:
                                f.write(f">{gid}\n{aa}\n")
                    db_p = os.path.join(wdir, "db")
                    q_faa = os.path.join(wdir, "q.faa")
                    with open(q_faa, "w") as f:
                        for pg in unmapped_pk:
                            aa = q_aa_map.get((sp_key, pg), "")
                            if len(aa) >= 15:
                                f.write(f">{pg}\n{aa}\n")
                    out_bp = os.path.join(wdir, "bp.tsv")
                    subprocess.run([MAKEBLASTDB, "-in", db_faa, "-dbtype", "prot", "-out", db_p],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                    subprocess.run([
                        BLASTP, "-query", q_faa, "-db", db_p, "-out", out_bp,
                        "-evalue", "1e-5", "-max_target_seqs", "5", "-num_threads", "4",
                        "-outfmt", "6 qseqid sseqid pident qlen qstart qend bitscore",
                    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                    cands_by_q = {}
                    if os.path.exists(out_bp):
                        with open(out_bp) as f:
                            for ln in f:
                                p = ln.rstrip("\n").split("\t")
                                if len(p) >= 7:
                                    qcov = abs(int(p[5]) - int(p[4]) + 1) / max(1, int(p[3]))
                                    pid = float(p[2]); bs = float(p[6])
                                    if pid >= 85.0 and qcov >= 0.75:
                                        # Keep best hit per distinct target cluster sseqid
                                        qmap = cands_by_q.setdefault(p[0], {})
                                        if (p[1] not in qmap) or (bs > qmap[p[1]][0]):
                                            qmap[p[1]] = (bs, pid, qcov, p[1])
                    for pg, tdict in cands_by_q.items():
                        ranked = sorted(tdict.values(), key=lambda x: (-x[0], -x[1], x[3]))
                        top1_bs, _, _, top1_cl = ranked[0]
                        top2_bs = ranked[1][0] if len(ranked) >= 2 else np.nan
                        margin = (top1_bs - top2_bs) if pd.notna(top2_bs) else np.nan
                        multi_tie = bool(pd.notna(top2_bs) and top2_bs >= 0.99 * top1_bs)
                        pk_to_pcl[pg] = top1_cl
                        pk_map_method[pg] = "blastp_fallback_85id_75cov"
                        pk_blast_meta[pg] = (top1_bs, top2_bs, margin, multi_tie)
                finally:
                    shutil.rmtree(wdir, ignore_errors=True)

            tgt_counts = {}
            for pg, pcl in pk_to_pcl.items():
                tgt_counts[pcl] = tgt_counts.get(pcl, 0) + 1

            for _, r in sub_pk.iterrows():
                acc = str(r["accession"])
                if acc not in acc_set:
                    continue
                pg = str(r["pankb_gene"])
                pcl = pk_to_pcl.get(pg, "")
                mmeth = pk_map_method.get(pg, "unmapped")
                many_to_one = bool(pcl and tgt_counts.get(pcl, 0) > 1)
                top1_bs, top2_bs, margin, multi_tie = pk_blast_meta.get(pg, (np.nan, np.nan, np.nan, False))
                ambig_any = bool(many_to_one or multi_tie)
                if not pcl:
                    status = "unmapped_in_panaroo"
                    is_pres = False; is_refound = False
                else:
                    cell = gpa_idx.get(pcl, {}).get(acc, "")
                    if cell:
                        is_pres = True
                        is_refound = ("refound" in cell.lower())
                        status = "present_refound" if is_refound else "present_annotated"
                    else:
                        is_pres = False; is_refound = False
                        status = "absent"
                paired_rows.append({
                    "species": sp_name, "sp_key": sp_key, "mode": mode,
                    "accession": acc, "pankb_gene": pg,
                    "pankb_class_1flank": r["physical_class_1flank"],
                    "pankb_class_resolved": r["physical_class_resolved"],
                    "native_ess_status": r["native_ess_status"],
                    "target_cluster": pcl, "mapping_method": mmeth,
                    "mapping_ambiguous_target": many_to_one,
                    "mapping_multi_target_tie": multi_tie,
                    "mapping_ambiguous_any": ambig_any,
                    "blast_top1_bitscore": top1_bs,
                    "blast_top2_bitscore": top2_bs,
                    "blast_bitscore_margin": margin,
                    "panaroo_status": status, "panaroo_present": is_pres, "panaroo_refound": is_refound,
                })
    return pd.DataFrame(paired_rows)


def track_panaroo_off_class3_in_strict_patched_def(df_all5: pd.DataFrame):
    """Track ALL Panaroo-off Class 3 loci into `strict`, `strict_patched`, AND `def`!"""
    off_c3 = df_all5[(df_all5["pipeline_key"] == "off") & (df_all5["physical_class_resolved"] == "3_PSEUDO_OR_FRAMESHIFT")].copy()
    if len(off_c3) == 0:
        return off_c3

    for tgt_mode, out_sub in [
        ("strict", "out_strict"),
        ("strict_patched", "out_strict_patched"),
        ("def", "out_def"),
    ]:
        pres_list, ref_list, stat_list = [], [], []
        sp_maps = {}
        for sp_key in off_c3["sp_key"].unique():
            off_gpa = pd.read_csv(os.path.join(BASE, "out_off", sp_key, "gene_presence_absence.csv"), dtype=str, low_memory=False).fillna("")
            tgt_gpa = pd.read_csv(os.path.join(BASE, out_sub, sp_key, "gene_presence_absence.csv"), dtype=str, low_memory=False).fillna("")
            acc_cols = [c for c in tgt_gpa.columns if c.startswith(("GCF_", "GCA_"))]

            lt_to_tgt = {}
            tgt_idx = {}
            for _, row in tgt_gpa.iterrows():
                tcl = row["Gene"]
                rd = {}
                for ac in acc_cols:
                    v = row[ac].strip()
                    if v:
                        rd[ac] = v
                        for tok in v.split(";"):
                            tok = tok.strip()
                            if tok and ("refound" not in tok.lower()):
                                lt_to_tgt[tok] = tcl
                tgt_idx[tcl] = rd

            off_to_tgt = {}
            for _, row in off_gpa.iterrows():
                ocl = row["Gene"]
                votes = {}
                for ac in acc_cols:
                    v = row[ac].strip()
                    if v:
                        for tok in v.split(";"):
                            tok = tok.strip()
                            if tok in lt_to_tgt:
                                tc = lt_to_tgt[tok]
                                votes[tc] = votes.get(tc, 0) + 1
                if votes:
                    off_to_tgt[ocl] = max(votes.items(), key=lambda x: x[1])[0]
            sp_maps[sp_key] = (off_to_tgt, tgt_idx)

        for _, r in off_c3.iterrows():
            off_to_tgt, tgt_idx = sp_maps[r["sp_key"]]
            tcl = off_to_tgt.get(r["cluster_gene"], "")
            if not tcl:
                pres_list.append(np.nan); ref_list.append(np.nan); stat_list.append("unmapped")
            else:
                cell = tgt_idx.get(tcl, {}).get(r["accession"], "")
                if cell:
                    is_r = ("refound" in cell.lower())
                    pres_list.append(True); ref_list.append(is_r)
                    stat_list.append("present_refound" if is_r else "present_annotated")
                else:
                    pres_list.append(False); ref_list.append(False); stat_list.append("absent")
        off_c3[f"in_{tgt_mode}_present"] = pres_list
        off_c3[f"in_{tgt_mode}_refound"] = ref_list
        off_c3[f"in_{tgt_mode}_status"] = stat_list
    return off_c3


def main():
    global BASE, GFF_ROOT, FULL_GFF_ROOT, RES_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj-root", default=DEFAULT_PROJ_ROOT)
    ap.add_argument("--base-dir", default=DEFAULT_BASE)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    sys.path.insert(0, args.proj_root)
    from panvis.dna_classifier import translate_t11

    BASE = args.base_dir
    GFF_ROOT = os.path.join(BASE, "gffs")
    FULL_GFF_ROOT = os.path.join(BASE, "full_gffs")
    RES_DIR = os.path.join(args.proj_root, "results")

    t0 = time.time()
    with open(os.path.join(RES_DIR, "v8_protocol_and_amendments.json")) as f:
        thr = json.load(f)["thresholds"]
    manifest = pd.read_csv(os.path.join(RES_DIR, "v5_prespecified_genome_manifest.csv"))
    df_pankb = pd.read_csv(os.path.join(RES_DIR, "v8_direct_dna_census_10species_all_22065_cells.csv.gz"), low_memory=False)
    df_nc_cat = pd.read_csv(os.path.join(RES_DIR, "v6_near_core_cluster_catalog_10010.csv.gz"))
    sp_name_map = manifest.groupby("sp_key")["species"].first().to_dict()
    sp_anc1_map = manifest.groupby("sp_key")["anchor1"].first().to_dict()

    all_rows = []
    summary_rows = []

    for sp_key in SPECIES_ORDER:
        sp_name = sp_name_map[sp_key]
        anc1 = str(sp_anc1_map[sp_key])

        pk_sp = df_pankb[(df_pankb["sp_key"] == sp_key) & (df_pankb["physical_class_1flank"] != "0_EXCLUDED_NONCODING_OR_NO_QUERY")]
        pk_vc = pk_sp["physical_class_resolved"].value_counts()
        pk_n = max(1, len(pk_sp))
        summary_rows.append({
            "species": sp_name, "sp_key": sp_key, "pipeline_key": "pankb", "pipeline": "PanKB (Prokka+Roary, full cohort)",
            "n_genomes": int(manifest[manifest["sp_key"] == sp_key]["accession"].nunique()),
            "n_near_core_clusters": int(df_nc_cat[df_nc_cat["sp_key"] == sp_key]["eligible_protein_coding"].sum()),
            "n_absence_loci": len(pk_sp),
            "class1_intact_cds": int(pk_vc.get("1_INTACT_REFSEQ_CDS", 0)),
            "class1b_divergent_intact": int(pk_vc.get("1b_DIVERGENT_INTACT_ORTHOLOG", 0)),
            "class2_unannotated_orf": int(pk_vc.get("2_INTACT_UNANNOTATED_ORF", 0)),
            "class3_pseudo_fs": int(pk_vc.get("3_PSEUDO_OR_FRAMESHIFT", 0)),
            "class3b_length_boundary_uncertain": int(pk_vc.get("3b_LENGTH_OR_BOUNDARY_UNCERTAIN", 0)),
            "class4_gap_break": int(pk_vc.get("4_ASSEMBLY_GAP_OR_CONTIG_BREAK", 0)),
            "class5_syntenic_del": int(pk_vc.get("5_CONFIRMED_SYNTENIC_DELETION", 0)),
            "class6_unresolved": int(pk_vc.get("6_UNRESOLVED_NO_DNA", 0)),
            "pct_class1": round(100.0 * pk_vc.get("1_INTACT_REFSEQ_CDS", 0) / pk_n, 2),
            "pct_strict_tech": round(100.0 * sum(pk_vc.get(k, 0) for k in ("1_INTACT_REFSEQ_CDS", "1b_DIVERGENT_INTACT_ORTHOLOG", "2_INTACT_UNANNOTATED_ORF", "4_ASSEMBLY_GAP_OR_CONTIG_BREAK")) / pk_n, 2),
            "pct_class3": round(100.0 * pk_vc.get("3_PSEUDO_OR_FRAMESHIFT", 0) / pk_n, 2),
            "pct_class4": round(100.0 * pk_vc.get("4_ASSEMBLY_GAP_OR_CONTIG_BREAK", 0) / pk_n, 2),
            "pct_class5": round(100.0 * pk_vc.get("5_CONFIRMED_SYNTENIC_DELETION", 0) / pk_n, 2),
        })

        for mode, out_sub, pipe_label in PIPELINES:
            out_dir = os.path.join(BASE, out_sub, sp_key)
            rtab_p = os.path.join(out_dir, "gene_presence_absence.Rtab")
            csv_p = os.path.join(out_dir, "gene_presence_absence.csv")
            ref_fa = os.path.join(out_dir, "pan_genome_reference.fa")
            if not (os.path.exists(rtab_p) and os.path.exists(csv_p)):
                print(f"[SKIP] {sp_name} mode={mode}: missing outputs in {out_dir}", flush=True)
                continue
            if (mode != "roary_pgap") and (not os.path.exists(ref_fa)):
                print(f"[SKIP] {sp_name} mode={mode}: missing ref_fa in {out_dir}", flush=True)
                continue

            t_m = time.time()
            is_roary = (mode == "roary_pgap")
            rtab = pd.read_csv(rtab_p, sep="\t", index_col=0)
            accs = list(rtab.columns)
            X = (rtab.values > 0).astype(np.uint8)
            occ = X.mean(axis=1)
            n_abs = (X == 0).sum(axis=1)
            genes = list(rtab.index)
            nc_idx = np.where((occ >= 0.95 - 1e-12) & (occ < 1.0 - 1e-12))[0]

            gpa = pd.read_csv(csv_p, dtype=str, low_memory=False).fillna("")
            use_anc = anc1 if anc1 in accs else accs[int(np.argmax(X[nc_idx, :].sum(axis=0)))]
            ref_nt = read_pan_ref_fasta(ref_fa, is_roary=is_roary) if os.path.exists(ref_fa) else build_roary_ref_nt_from_gffs(sp_key, gpa, accs, pref_anc=use_anc)
            anc_lt_coords = load_lt_coords_from_gff(os.path.join(GFF_ROOT, sp_key, f"{use_anc}.gff"))

            gene_pos = {}
            for _, gr in gpa.iterrows():
                gcl = gr["Gene"]
                cell = gr.get(use_anc, "").strip()
                if cell:
                    for tok in re.split(r"[;\t ]+", cell):
                        tok = tok.strip()
                        if tok in anc_lt_coords:
                            gene_pos[gcl] = anc_lt_coords[tok]
                            break

            cat_by_gene = {}
            for gcl in genes:
                nt = ref_nt.get(gcl, "")
                aa = translate_t11(nt).rstrip("*").replace("*", "")
                if len(aa) < 15:
                    continue
                pos = gene_pos.get(gcl, ("", -1, -1, ""))
                cat_by_gene[gcl] = {
                    "aa_seq": aa, "aa_len": len(aa),
                    "anc_seqid": pos[0], "anc_start": pos[1], "anc_end": pos[2],
                    "flankL": "", "flankR": "",
                }

            rep_orders, by_sq = {}, {}
            for gcl, info in cat_by_gene.items():
                if info["anc_seqid"]:
                    by_sq.setdefault(info["anc_seqid"], []).append((info["anc_start"], gcl))
            for sq, lst in by_sq.items():
                lst.sort()
                glist = [g for _, g in lst]
                rep_orders[sq] = (glist, {g: i for i, g in enumerate(glist)})
                m = len(glist)
                if m >= 3:
                    for i, g in enumerate(glist):
                        cat_by_gene[g]["flankL"] = glist[(i - 1) % m]
                        cat_by_gene[g]["flankR"] = glist[(i + 1) % m]

            sp_wdir = tempfile.mkdtemp(prefix=f"v8prdb_{sp_key}_{mode}_")
            try:
                prot_faa = os.path.join(sp_wdir, "pan_prot.faa")
                prot_db = os.path.join(sp_wdir, "pan_prot_db")
                with open(prot_faa, "w") as f:
                    for gcl, info in cat_by_gene.items():
                        f.write(f">{gcl}\n{info['aa_seq']}\n")
                subprocess.run([MAKEBLASTDB, "-in", prot_faa, "-dbtype", "prot", "-out", prot_db],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

                gene_to_row = {g: i for i, g in enumerate(genes)}
                nc_mapped = [(r_i, genes[r_i], float(occ[r_i]), int(n_abs[r_i])) for r_i in nc_idx if genes[r_i] in cat_by_gene]
                max_walk = int(thr.get("stage2_block_max_walk_genes", 250))

                tasks = []
                for g_col, acc in enumerate(accs):
                    abs_cl = [(gc, po, pna) for r_i, gc, po, pna in nc_mapped if X[r_i, g_col] == 0]
                    if not abs_cl:
                        continue
                    btasks = {}
                    for gc, _, _ in abs_cl:
                        sq = cat_by_gene[gc]["anc_seqid"]
                        if sq and sq in rep_orders:
                            glist, pmap = rep_orders[sq]
                            pos = pmap.get(gc)
                            if pos is not None and len(glist) >= 5:
                                m = len(glist)
                                bfl, bfr = "", ""
                                for step in range(1, min(max_walk + 1, m)):
                                    cand = glist[(pos - step) % m]
                                    if cand in gene_to_row and X[gene_to_row[cand], g_col] == 1:
                                        bfl = cand; break
                                for step in range(1, min(max_walk + 1, m)):
                                    cand = glist[(pos + step) % m]
                                    if cand in gene_to_row and X[gene_to_row[cand], g_col] == 1:
                                        bfr = cand; break
                                if bfl and bfr and bfl != bfr:
                                    btasks[gc] = {"b_flankL": bfl, "b_flankR": bfr}
                    pan_gff_p = os.path.join(GFF_ROOT, sp_key, f"{acc}.gff")
                    full_gff_p = os.path.join(FULL_GFF_ROOT, sp_key, f"{acc}.gff")
                    tasks.append((sp_key, sp_name, mode, pipe_label, acc, pan_gff_p, full_gff_p, abs_cl, cat_by_gene, prot_db, thr, btasks))

                sp_rows = []
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    for res_list in ex.map(run_genome_pipeline_census, tasks):
                        sp_rows.extend(res_list)
                all_rows.extend(sp_rows)

                df_sp = pd.DataFrame(sp_rows)
                vc = df_sp["physical_class_resolved"].value_counts() if len(df_sp) > 0 else pd.Series(dtype=int)
                n_tot = max(1, len(df_sp))
                summary_rows.append({
                    "species": sp_name, "sp_key": sp_key, "pipeline_key": mode, "pipeline": pipe_label,
                    "n_genomes": len(accs), "n_near_core_clusters": len(nc_mapped), "n_absence_loci": len(df_sp),
                    "class1_intact_cds": int(vc.get("1_INTACT_REFSEQ_CDS", 0)),
                    "class1b_divergent_intact": int(vc.get("1b_DIVERGENT_INTACT_ORTHOLOG", 0)),
                    "class2_unannotated_orf": int(vc.get("2_INTACT_UNANNOTATED_ORF", 0)),
                    "class3_pseudo_fs": int(vc.get("3_PSEUDO_OR_FRAMESHIFT", 0)),
                    "class3b_length_boundary_uncertain": int(vc.get("3b_LENGTH_OR_BOUNDARY_UNCERTAIN", 0)),
                    "class4_gap_break": int(vc.get("4_ASSEMBLY_GAP_OR_CONTIG_BREAK", 0)),
                    "class5_syntenic_del": int(vc.get("5_CONFIRMED_SYNTENIC_DELETION", 0)),
                    "class6_unresolved": int(vc.get("6_UNRESOLVED_NO_DNA", 0)),
                    "pct_class1": round(100.0 * vc.get("1_INTACT_REFSEQ_CDS", 0) / n_tot, 2),
                    "pct_strict_tech": round(100.0 * sum(vc.get(k, 0) for k in ("1_INTACT_REFSEQ_CDS", "1b_DIVERGENT_INTACT_ORTHOLOG", "2_INTACT_UNANNOTATED_ORF", "4_ASSEMBLY_GAP_OR_CONTIG_BREAK")) / n_tot, 2),
                    "pct_class3": round(100.0 * vc.get("3_PSEUDO_OR_FRAMESHIFT", 0) / n_tot, 2),
                    "pct_class4": round(100.0 * vc.get("4_ASSEMBLY_GAP_OR_CONTIG_BREAK", 0) / n_tot, 2),
                    "pct_class5": round(100.0 * vc.get("5_CONFIRMED_SYNTENIC_DELETION", 0) / n_tot, 2),
                })
                print(
                    f"[DONE] {sp_name:28s} | {pipe_label:36s} | nc={len(nc_mapped):4d} | loci={len(df_sp):5,d} | "
                    f"C1={int(vc.get('1_INTACT_REFSEQ_CDS',0)):4d} | C3={int(vc.get('3_PSEUDO_OR_FRAMESHIFT',0)):4d} | "
                    f"C4={int(vc.get('4_ASSEMBLY_GAP_OR_CONTIG_BREAK',0)):4d} | C5={int(vc.get('5_CONFIRMED_SYNTENIC_DELETION',0)):4d} | {time.time()-t_m:.1f}s",
                    flush=True,
                )
            finally:
                shutil.rmtree(sp_wdir, ignore_errors=True)

    df_all5 = pd.DataFrame(all_rows)
    df_sum = pd.DataFrame(summary_rows)
    out_all5 = os.path.join(RES_DIR, "v8_five_pipeline_direct_dna_census_all10.csv.gz")
    out_sum = os.path.join(RES_DIR, "v8_six_pipeline_cross_comparison_summary.csv")
    df_all5.to_csv(out_all5, index=False, compression="gzip")
    df_sum.to_csv(out_sum, index=False)

    print("\nRunning Paired 5-Pipeline Non-Circular Recovery Benchmark (with top-2 score margin & ambiguity sensitivity)...", flush=True)
    df_paired = run_paired_five_pipeline_benchmark(df_pankb, df_nc_cat)

    modes_present = sorted(df_paired["mode"].unique().tolist())
    mapped_sets = []
    for m in modes_present:
        sm = df_paired[(df_paired["mode"] == m) & (df_paired["panaroo_status"] != "unmapped_in_panaroo")]
        mapped_sets.append(set(zip(sm["sp_key"], sm["accession"], sm["pankb_gene"])))
    common_keys = set.intersection(*mapped_sets) if mapped_sets else set()
    df_paired["in_common_mapped"] = [
        (s, a, g) in common_keys for s, a, g in zip(df_paired["sp_key"], df_paired["accession"], df_paired["pankb_gene"])
    ]
    out_paired = os.path.join(RES_DIR, "v8_five_pipeline_paired_locus_ledger.csv.gz")
    df_paired.to_csv(out_paired, index=False, compression="gzip")

    p_rows = []
    for mode in modes_present:
        sub_all = df_paired[df_paired["mode"] == mode]
        for cls, grp_all in sub_all.groupby("pankb_class_resolved"):
            n_total = len(grp_all)
            grp_m = grp_all[grp_all["panaroo_status"] != "unmapped_in_panaroo"]
            grp_cm = grp_all[grp_all["in_common_mapped"]]
            grp_cm_unamb = grp_cm[~grp_cm["mapping_ambiguous_any"].astype(bool)]
            n_m = len(grp_m); n_unm = n_total - n_m
            n_pres = int(grp_m["panaroo_present"].sum())
            n_ref = int(grp_m["panaroo_refound"].sum())
            n_cm = len(grp_cm)
            n_cm_pres = int(grp_cm["panaroo_present"].sum())
            n_cm_ref = int(grp_cm["panaroo_refound"].sum())
            n_cm_un = len(grp_cm_unamb)
            n_cm_un_pres = int(grp_cm_unamb["panaroo_present"].sum())
            p_rows.append({
                "mode": mode, "pankb_class_resolved": cls,
                "n_total_pankb": n_total, "n_mapped": n_m, "n_unmapped": n_unm,
                "pct_mapped": round(100.0 * n_m / max(1, n_total), 2),
                "n_present_mapped": n_pres, "pct_present_mapped": round(100.0 * n_pres / max(1, n_m), 2),
                "n_refound_mapped": n_ref, "pct_refound_mapped": round(100.0 * n_ref / max(1, n_m), 2),
                "bound_lo_pct": round(100.0 * n_pres / max(1, n_total), 2),
                "bound_hi_pct": round(100.0 * (n_pres + n_unm) / max(1, n_total), 2),
                "n_common_mapped": n_cm,
                "n_present_common": n_cm_pres,
                "n_refound_common": n_cm_ref,
                "pct_present_common": round(100.0 * n_cm_pres / max(1, n_cm), 4),
                "pct_refound_common": round(100.0 * n_cm_ref / max(1, n_cm), 4),
                "n_common_unambig": n_cm_un,
                "pct_present_common_unambig": round(100.0 * n_cm_un_pres / max(1, n_cm_un), 4),
            })
    df_pb = pd.DataFrame(p_rows)
    df_pb.to_csv(os.path.join(RES_DIR, "v8_five_pipeline_paired_recovery_benchmark.csv"), index=False)

    print("\nTracking ALL Panaroo (refind=off) de novo Class 3 loci into strict, strict_patched, and default...", flush=True)
    off_c3_tracked = track_panaroo_off_class3_in_strict_patched_def(df_all5)
    off_c3_tracked.to_csv(os.path.join(RES_DIR, "v8_panaroo_off_class3_tracked_strict_patched_def.csv.gz"), index=False, compression="gzip")

    print(f"\n=== ALL 5 SAME-GFF3 PIPELINES (+ PANKB = 6 PIPELINES) COMPLETE in {(time.time()-t0)/60:.2f} min ===", flush=True)
    print("\n--- 6-Pipeline Totals Across 10 Species ---")
    print(df_sum.groupby("pipeline")[["n_near_core_clusters", "n_absence_loci", "class1_intact_cds", "class2_unannotated_orf", "class3_pseudo_fs", "class3b_length_boundary_uncertain", "class4_gap_break", "class5_syntenic_del", "class6_unresolved"]].sum().to_string())
    print("\n--- Paired 5-Way Common-Mapped Recovery ---")
    print(df_pb[["mode", "pankb_class_resolved", "n_common_mapped", "pct_present_common", "pct_refound_common", "pct_present_common_unambig"]].to_string(index=False))


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsl-distro", default="Ubuntu-22.04")
    ap.add_argument("--wsl-script", default=WSL_SCRIPT_WIN)
    args = ap.parse_args()
    with open(args.wsl_script, "w", encoding="utf-8", newline="\n") as f:
        f.write(WSL_PY)
    print("Wrote ->", args.wsl_script, flush=True)
    res = subprocess.run([
        "wsl", "-d", args.wsl_distro, "-e",
        "python3",
        "./panvis_panaroo_workdir/census_v8_six_pipelines.py",
    ])
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()
