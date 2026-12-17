#!/usr/bin/env python3
"""Archived upstream analysis for the four panels. Machine-specific paths have been removed. External inputs are not bundled."""
import argparse
import collections
import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import panvis_v9_2_classifier as clf

DEFAULT_WSL_BASE = "__INPUT_DIRECTORY__"
DEFAULT_PROJ_ROOT = "__PROJECT_ROOT__"
DEFAULT_V91_RES = os.path.join(DEFAULT_PROJ_ROOT, "PanVis_v9_1_work", "02_results")
DEFAULT_OUT_DIR = os.path.join(DEFAULT_PROJ_ROOT, "PanVis_v9_2_work", "02_results")
PANAROO_BIN = "__ENVIRONMENT__/bin"
MAKEBLASTDB = os.path.join(PANAROO_BIN, "makeblastdb")
TBLASTN = os.path.join(PANAROO_BIN, "tblastn")

CENSUS4 = [
    "Vibrio_natriegens",
    "Pseudomonas_E_putida",
    "Burkholderia_thailandensis",
    "Corynebacterium_glutamicum",
]

U_PRIORITY_ORDER = [
    "U_gap_or_edge",
    "U_conflicting_annotation",
    "U_conflicting_cds_vs_alignment",
    "U_annotation_only_pseudo",
    "U_length_uncertain",
    "U_partial_or_low_coverage",
    "U_nonsyntenic_hit_only",
    "U_no_tblastn_hit",
    "U_missing_gff_lt",
    "U_no_rep_prot",
]


def parse_panaroo_gpa(csv_path: str):
    with open(csv_path, encoding="utf-8", errors="replace", newline="") as f:
        rdr = csv.reader(f)
        hdr = next(rdr)
        genomes = hdr[3:]
        cls = {}
        ann = {}
        for row in rdr:
            if not row:
                continue
            cid = row[0]
            ann[cid] = row[2] if len(row) > 2 else ""
            d = {}
            for acc, cell in zip(genomes, row[3:]):
                cell = cell.strip()
                if cell:
                    toks = [t.strip() for t in cell.split(";") if t.strip()]
                    if toks:
                        d[acc] = toks
            cls[cid] = d
    return genomes, cls, ann


def annotated_tag_set(cls_dict):
    out = {}
    for cid, amap in cls_dict.items():
        s = set()
        for acc, toks in amap.items():
            for t in toks:
                if "_refound_" not in t:
                    s.add((acc, clf.PANAROO_SUFFIX_RE.sub("", t)))
        out[cid] = s
    return out


def match_two_panaroo_modes(src_cls, dst_cls):
    src_sets = annotated_tag_set(src_cls)
    dst_sets = annotated_tag_set(dst_cls)

    tag_to_dst = {}
    for dcid, s in dst_sets.items():
        for tg in s:
            tag_to_dst[tg] = dcid

    G = nx.Graph()
    for scid in src_cls:
        G.add_node(("S", scid))
    for dcid in dst_cls:
        G.add_node(("D", dcid))
    for scid, s in src_sets.items():
        linked_d = {tag_to_dst[tg] for tg in s if tg in tag_to_dst}
        for dc in linked_d:
            G.add_edge(("S", scid), ("D", dc))

    matched = {}
    excluded = []
    for comp in nx.connected_components(G):
        s_nodes = sorted(n[1] for n in comp if n[0] == "S")
        d_nodes = sorted(n[1] for n in comp if n[0] == "D")
        if len(s_nodes) == 1 and len(d_nodes) == 1:
            sc, dc = s_nodes[0], d_nodes[0]
            ss, ds = src_sets[sc], dst_sets[dc]
            if not ss and not ds:
                excluded.append({"src_cids": sc, "dst_cids": dc, "reason": "empty_annotated_tags", "n_src": 1, "n_dst": 1, "jaccard": 0.0})
                continue
            inter = len(ss & ds)
            union = len(ss | ds)
            jacc = inter / float(union) if union else 0.0
            if ss == ds:
                matched[sc] = (dc, "1:1_exact_annotated", 1.0)
            elif jacc >= 0.80:
                matched[sc] = (dc, "1:1_minor_reassignment", round(jacc, 6))
            else:
                excluded.append({"src_cids": sc, "dst_cids": dc, "reason": "1:1_low_jaccard_lt_0.80", "n_src": 1, "n_dst": 1, "jaccard": round(jacc, 4)})
        else:
            if len(s_nodes) == 1 and len(d_nodes) == 0:
                reason = "src_only_unmapped"
            elif len(s_nodes) == 0 and len(d_nodes) == 1:
                reason = "dst_only_refound_or_new"
            elif len(s_nodes) == 1 and len(d_nodes) > 1:
                reason = "split_1_to_many"
            elif len(s_nodes) > 1 and len(d_nodes) == 1:
                reason = "merge_many_to_1"
            else:
                reason = "complex_many_to_many"
            excluded.append({
                "src_cids": ";".join(s_nodes[:10]),
                "dst_cids": ";".join(d_nodes[:10]),
                "reason": reason,
                "n_src": len(s_nodes),
                "n_dst": len(d_nodes),
                "jaccard": np.nan,
            })
    return matched, excluded


def blast_verify_syntenic_worker_v9_2(args_tuple):
    sp, acc, base_dir, queries = args_tuple
    seqs, n_runs_by_ctg, locus_feats, contig_feats = clf.load_genome_full_pgap(base_dir, sp, acc)

    tmpd = tempfile.mkdtemp(prefix=f"v92_syn_{acc}_")
    results = {}
    try:
        fa_p = os.path.join(tmpd, "genome.fa")
        q_p = os.path.join(tmpd, "queries.faa")
        out_p = os.path.join(tmpd, "blast.tsv")
        with open(fa_p, "w") as f:
            for ctg, s in seqs.items():
                f.write(f">{ctg}\n{s}\n")
        with open(q_p, "w") as f:
            for q in queries:
                f.write(f">{q['fam_id']}\n{q['rep_prot']}\n")

        subprocess.run([MAKEBLASTDB, "-in", fa_p, "-dbtype", "nucl", "-out", fa_p],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run([
            TBLASTN, "-query", q_p, "-db", fa_p,
            "-evalue", "1e-5", "-max_target_seqs", "15",
            "-seg", "yes", "-soft_masking", "true", "-db_gencode", "11",
            "-outfmt", "6 qseqid sseqid pident length qlen qstart qend sstart send evalue bitscore sframe qseq sseq"
        ], stdout=open(out_p, "w"), stderr=subprocess.DEVNULL, check=True)

        hits_by_q = collections.defaultdict(list)
        with open(out_p) as f:
            for ln in f:
                cols = ln.rstrip("\n").split("\t")
                if len(cols) < 14:
                    continue
                hits_by_q[cols[0]].append({
                    "sseqid": cols[1], "pident": float(cols[2]), "length": int(cols[3]),
                    "qlen": int(cols[4]), "qstart": int(cols[5]), "qend": int(cols[6]),
                    "sstart": int(cols[7]), "send": int(cols[8]),
                    "evalue": float(cols[9]), "bitscore": float(cols[10]),
                    "sframe": int(cols[11]), "qseq": cols[12], "sseq": cols[13],
                })

        for q in queries:
            fid = q["fam_id"]
            med_len = q["med_len_aa"]
            flank_coords = []
            for flt in q["flank_lts"]:
                ft = locus_feats.get(flt)
                if ft is not None:
                    flank_coords.append((ft["contig"], ft["start"], ft["end"], ft["dist_end"]))

            hs = hits_by_q.get(fid, [])
            loci = clf.cluster_hsps_into_loci(hs) if hs else []

            syn_loci = []
            nonsyn_loci = []
            for (ctg, st, ta, tb, grp) in loci:
                atier, min_fdist, n_fw = clf.compute_anchor_tier(ctg, ta, tb, flank_coords, window_bp=50000)
                res_loc = clf.classify_hsp_cluster_v9_2(grp, ctg, seqs.get(ctg, ""), n_runs_by_ctg, contig_feats, med_len)
                entry = {
                    "res": res_loc,
                    "anchor_tier": atier,
                    "fdist": min_fdist,
                    "n_flanks_win": n_fw,
                    "bitscore": grp[0]["bitscore"],
                    "pident": grp[0]["pident"],
                }
                if atier != "no_flank_unanchored":
                    syn_loci.append(entry)
                else:
                    nonsyn_loci.append(entry)

            def has_alt_intact_excl(chosen_entry, all_entries):
                return any(
                    (e is not chosen_entry) and (e["res"]["state"] == "I") and (e["pident"] >= 70.0)
                    for e in all_entries
                )

            all_entries = syn_loci + nonsyn_loci

            if syn_loci:
                tier_rank = {"both_flanks_bracketing": 0, "two_plus_flanks_50kb": 1, "one_flank_50kb": 2}
                syn_loci.sort(key=lambda e: (0 if e["fdist"] <= 15000 else 1, tier_rank.get(e["anchor_tier"], 3), -e["bitscore"], e["fdist"]))
                best = syn_loci[0]
                r0 = best["res"]
                results[fid] = {
                    **r0,
                    "detail": f"anchor={best['anchor_tier']};fdist={best['fdist']};{r0['detail']}",
                    "anchor_tier": best["anchor_tier"],
                    "min_flank_dist": int(best["fdist"]),
                    "n_flanks_in_window": int(best["n_flanks_win"]),
                    "has_alt_intact": has_alt_intact_excl(best, all_entries),
                }
            elif not flank_coords and nonsyn_loci:
                nonsyn_loci.sort(key=lambda e: -e["bitscore"])
                best = nonsyn_loci[0]
                r0 = best["res"]
                results[fid] = {
                    **r0,
                    "detail": f"no_flanks_fallback;{r0['detail']}",
                    "anchor_tier": "no_flank_unanchored",
                    "min_flank_dist": -1,
                    "n_flanks_in_window": 0,
                    "has_alt_intact": has_alt_intact_excl(best, all_entries),
                }
            else:
                by_ctg = collections.defaultdict(list)
                for fc in flank_coords:
                    by_ctg[fc[0]].append(fc)
                resolved = None
                empty_extra = {
                    "old_buggy_fs": False, "fixed_fs": False, "has_internal_stop_hsp": False,
                    "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
                    "fs_hsp_query_overlap": False, "fs_hsp_subj_overlap": False, "fs_gap_sig": "",
                }
                for ctg, fcs in by_ctg.items():
                    if len(fcs) >= 2:
                        fcs.sort(key=lambda x: x[1])
                        span_a, span_b = fcs[0][2], fcs[-1][1]
                        if 0 <= span_b - span_a <= 200000:
                            inter_seq = seqs.get(ctg, "")[span_a:span_b]
                            has_any_n = any(ch not in "ACGT" for ch in inter_seq)
                            has_n20 = ("N" * 20) in inter_seq
                            if has_n20 or has_any_n:
                                resolved = {
                                    **empty_extra,
                                    "state": "U", "subcode": "U_gap_or_edge",
                                    "coords": f"{ctg}:{span_a}-{span_b}",
                                    "detail": f"syntenic_flanks_span_N;n20={has_n20};anyN={has_any_n};span={span_b - span_a}",
                                    "near_edge_or_gap": True, "anchor_tier": "both_flanks_bracketing",
                                    "min_flank_dist": 0, "n_flanks_in_window": len(fcs),
                                    "pident": 0.0, "qcov": 0.0, "n_hsps": 0,
                                }
                            else:
                                sp_hit = clf.scan_short_peptide_6frame(ctg, seqs.get(ctg, ""), span_a, span_b, q["rep_prot"], med_len)
                                if sp_hit is not None:
                                    resolved = {
                                        **empty_extra, **sp_hit,
                                        "anchor_tier": "both_flanks_bracketing",
                                        "min_flank_dist": 0, "n_flanks_in_window": len(fcs),
                                        "pident": 100.0, "qcov": 1.0, "n_hsps": 0,
                                    }
                                else:
                                    resolved = {
                                        **empty_extra,
                                        "state": "D", "subcode": "D_asm_supported_deletion",
                                        "coords": f"{ctg}:{span_a}-{span_b}",
                                        "detail": f"syntenic_flanks_joined_0N;span={span_b - span_a}",
                                        "near_edge_or_gap": False, "anchor_tier": "both_flanks_bracketing",
                                        "min_flank_dist": 0, "n_flanks_in_window": len(fcs),
                                        "pident": 0.0, "qcov": 0.0, "n_hsps": 0,
                                        "lesion_type": "asm_deletion", "lesion_source": "asm_deletion_no_qcoord",
                                    }
                            break
                if resolved is None:
                    if any(fc[3] <= 15000 for fc in flank_coords):
                        fc0 = min(flank_coords, key=lambda x: x[3])
                        resolved = {
                            **empty_extra,
                            "state": "U", "subcode": "U_gap_or_edge",
                            "coords": f"{fc0[0]}:{fc0[1]}-{fc0[2]}",
                            "detail": f"syntenic_flank_near_contig_end={fc0[3]}",
                            "near_edge_or_gap": True, "anchor_tier": "one_flank_50kb",
                            "min_flank_dist": 0, "n_flanks_in_window": 1,
                            "pident": 0.0, "qcov": 0.0, "n_hsps": 0,
                        }
                    elif nonsyn_loci:
                        nonsyn_loci.sort(key=lambda e: -e["bitscore"])
                        best = nonsyn_loci[0]
                        r0 = best["res"]
                        resolved = {
                            **empty_extra,
                            "state": "U", "subcode": "U_nonsyntenic_hit_only",
                            "coords": r0["coords"],
                            "detail": f"top_nonsyn={r0['subcode']};pident={best['pident']:.1f}",
                            "near_edge_or_gap": r0["near_edge_or_gap"], "anchor_tier": "no_flank_unanchored",
                            "min_flank_dist": -1, "n_flanks_in_window": 0,
                            "pident": r0["pident"], "qcov": r0["qcov"], "n_hsps": r0["n_hsps"],
                            "old_buggy_fs": r0["old_buggy_fs"], "fixed_fs": r0["fixed_fs"],
                        }
                    else:
                        resolved = {
                            **empty_extra,
                            "state": "U", "subcode": "U_no_tblastn_hit",
                            "coords": "NA", "detail": "no_hit_and_flanks_unresolved",
                            "near_edge_or_gap": False, "anchor_tier": "no_flank_unanchored",
                            "min_flank_dist": -1, "n_flanks_in_window": 0,
                            "pident": 0.0, "qcov": 0.0, "n_hsps": 0,
                        }
                resolved["has_alt_intact"] = any((e["res"]["state"] == "I" and e["pident"] >= 70.0) for e in nonsyn_loci)
                results[fid] = resolved
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
    return acc, results


def verdict_from_counts(ci: int, cu: int, k: int) -> str:
    return "Intact_supported" if ci >= k else ("Refuted_by_D" if (ci + cu) < k else "Unresolved_U")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsl-base", default=DEFAULT_WSL_BASE)
    ap.add_argument("--proj-root", default=DEFAULT_PROJ_ROOT)
    ap.add_argument("--v91-res", default=DEFAULT_V91_RES)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tdf = pd.read_csv(os.path.join(args.proj_root, "results", "v7_ncbi_636_sequencing_tech.csv"))
    tech_map = dict(zip(tdf["accession"], tdf["tech_category"]))
    asm_lvl_map = dict(zip(tdf["accession"], tdf["assembly_level_ncbi"]))
    cm_map = dict(zip(tdf["accession"], tdf["checkm_completeness_api"]))

    # Load frozen v9.1 tables ONLY for before-vs-after diff reconciliation!
    v91_fam = pd.read_csv(os.path.join(args.v91_res, "v9_1_syntenic_idu_families_census4.csv.gz"))
    v91_cell = pd.read_csv(os.path.join(args.v91_res, "v9_1_syntenic_idu_cells_census4.csv.gz"))

    family_rows = []
    cell_rows = []
    influence_rows = []
    mode_attr_rows = []
    unmatched_rows = []
    baugh_rows = []

    bpath = os.path.join(args.proj_root, "PanVis_v9_work", "01_design", "baugh2013_essential_tags.txt")
    with open(bpath) as f:
        baugh_tags = [ln.strip() for ln in f if ln.strip()]

    for sp in CENSUS4:
        print(f"\n==================== PanVis v9.2 Unified Audit: {sp} ====================")
        genomes, off_cls, off_ann = parse_panaroo_gpa(os.path.join(args.wsl_base, "out_off", sp, "gene_presence_absence.csv"))
        _, def_cls, _ = parse_panaroo_gpa(os.path.join(args.wsl_base, "out_def", sp, "gene_presence_absence.csv"))
        _, stk_cls, _ = parse_panaroo_gpa(os.path.join(args.wsl_base, "out_strict", sp, "gene_presence_absence.csv"))
        _, pat_cls, _ = parse_panaroo_gpa(os.path.join(args.wsl_base, "out_strict_patched", sp, "gene_presence_absence.csv"))
        N = len(genomes)

        m_def, excl_def = match_two_panaroo_modes(off_cls, def_cls)
        m_stk, excl_stk = match_two_panaroo_modes(off_cls, stk_cls)
        m_pat, excl_pat = match_two_panaroo_modes(off_cls, pat_cls)

        for mode_lbl, ex_list in [("off_vs_default", excl_def), ("off_vs_stock_strict", excl_stk), ("off_vs_patched_strict", excl_pat)]:
            for rec in ex_list:
                unmatched_rows.append({"species": sp, "contrast": mode_lbl, **rec})

        common_4mode_scids = set(m_def.keys()) & set(m_stk.keys()) & set(m_pat.keys())

        def_g_set = {sc for sc, (dc, _, _) in m_def.items() if len(off_cls[sc]) < N and len(def_cls[dc]) == N}
        def_c_set = {sc for sc, (dc, _, _) in m_def.items() if len(off_cls[sc]) == N and len(def_cls[dc]) == N}
        def_l_set = {sc for sc, (dc, _, _) in m_def.items() if len(off_cls[sc]) == N and len(def_cls[dc]) < N}
        stk_g_set = {sc for sc, (dc, _, _) in m_stk.items() if len(off_cls[sc]) < N and len(stk_cls[dc]) == N}
        pat_g_set = {sc for sc, (dc, _, _) in m_pat.items() if len(off_cls[sc]) < N and len(pat_cls[dc]) == N}
        nm1_stay_set = {sc for sc, (dc, _, _) in m_def.items() if len(off_cls[sc]) == N - 1 and len(def_cls[dc]) == N - 1}

        g_cnt_by_acc = {acc: sum(1 for sc in def_g_set if (acc not in off_cls[sc]) and (acc in def_cls[m_def[sc][0]])) for acc in genomes}
        top1_acc = max(g_cnt_by_acc, key=lambda a: g_cnt_by_acc[a])
        ont_accs = {a for a in genomes if tech_map.get(a) == "ONT-only"}
        lr_only_accs = {a for a in genomes if tech_map.get(a) in ("ONT-only", "PacBio-only")}
        ih_only_keep = {a for a in genomes if tech_map.get(a) in ("Illumina-only", "Hybrid (Illumina + Long-read)")}
        non_ih_accs = set(genomes) - ih_only_keep
        low_cm_accs = {a for a in genomes if pd.notna(cm_map.get(a)) and cm_map.get(a) < 98.0}

        scenarios = [
            ("all_genomes", set()),
            ("drop_top1_genome", {top1_acc}),
            ("drop_ONT_only", ont_accs),
            ("excl_ONT_and_PacBio_only", lr_only_accs),
            ("Illumina_and_Hybrid_strict", non_ih_accs),
            ("drop_CheckM_lt_98", low_cm_accs),
        ]

        extra_inf_g_set = set()
        for sc_name, drop_set in scenarios:
            if not drop_set:
                continue
            keep = [a for a in genomes if a not in drop_set]
            nk = len(keep)
            if nk == 0:
                continue
            for sc, (dc, _, _) in m_def.items():
                po = sum(1 for a in keep if a in off_cls[sc])
                pd_ = sum(1 for a in keep if a in def_cls[dc])
                if po < nk and pd_ == nk:
                    if sc not in def_g_set and sc not in def_c_set and sc not in nm1_stay_set:
                        extra_inf_g_set.add(sc)

        eval_scids = sorted(def_g_set | def_c_set | def_l_set | nm1_stay_set | extra_inf_g_set)
        print(f"  N={N} | M_def={len(m_def)} | M_common4={len(common_4mode_scids)} | C={len(def_c_set)} | G={len(def_g_set)} | L={len(def_l_set)} | Nm1_stay={len(nm1_stay_set)} | Extra_inf_G={len(extra_inf_g_set)}")

        G_gml = nx.read_gml(os.path.join(args.wsl_base, "out_def", sp, "final_graph.gml"))
        name_to_nbr_names = {}
        for nid, data in G_gml.nodes(data=True):
            nm = str(data.get("name", "")).strip()
            nbrs = [str(G_gml.nodes[nb].get("name", "")).strip() for nb in G_gml.neighbors(nid)]
            if nm:
                name_to_nbr_names[nm] = nbrs

        genome_feats = {}
        for acc in genomes:
            _, _, lfeats, _ = clf.load_genome_full_pgap(args.wsl_base, sp, acc)
            genome_feats[acc] = lfeats

        blast_jobs_by_genome = collections.defaultdict(list)
        fam_cache = {}

        for scid in eval_scids:
            dcid, match_cls, jacc = m_def[scid]
            off_toks = off_cls[scid]
            def_toks = def_cls[dcid]
            nbr_cids = name_to_nbr_names.get(dcid, [])

            if scid in def_g_set:
                grp_type = "G_gained"
            elif scid in def_c_set:
                grp_type = "Common"
            elif scid in def_l_set:
                grp_type = "L_lost"
            elif scid in nm1_stay_set:
                grp_type = "NearBoundary_Nm1"
            else:
                grp_type = "Influence_extra_G"

            fam_id = f"{sp}::{scid}"

            intact_lens, all_ann_lens = [], []
            for acc in genomes:
                for t in def_toks.get(acc, []):
                    if "_refound_" in t:
                        continue
                    lt = clf.PANAROO_SUFFIX_RE.sub("", t)
                    ft = genome_feats[acc].get(lt)
                    if ft is not None and ft["len_aa"] > 0:
                        all_ann_lens.append(ft["len_aa"])
                        if (not ft["is_pseudo"]) and (not ft["is_partial"]) and ft["len_mod3"] and ft["has_start"] and ft["has_term_stop"] and ft["n_int_stops"] == 0 and ft["n_non_acgt"] == 0 and ft["dist_end"] > 200 and ft["dist_n20"] >= 250:
                            intact_lens.append(ft["len_aa"])
            med_len_aa = float(np.median(intact_lens)) if intact_lens else (float(np.median(all_ann_lens)) if all_ann_lens else 100.0)

            rep_prot, best_diff = None, 10**9
            for acc in genomes:
                for t in def_toks.get(acc, []):
                    if "_refound_" in t:
                        continue
                    lt = clf.PANAROO_SUFFIX_RE.sub("", t)
                    ft = genome_feats[acc].get(lt)
                    if ft is not None and ft["len_aa"] > 0 and (not ft["is_pseudo"]) and ft["n_int_stops"] == 0 and ft["n_non_acgt"] == 0:
                        diff = abs(ft["len_aa"] - med_len_aa)
                        if diff < best_diff:
                            best_diff = diff
                            rep_prot = ft["prot"].rstrip("*")

            strain_states = {}
            for acc in genomes:
                in_off = acc in off_toks
                in_def = acc in def_toks
                toks_d = def_toks.get(acc, [])
                ann_lts = [clf.PANAROO_SUFFIX_RE.sub("", t) for t in toks_d if "_refound_" not in t]

                flank_lts = []
                flank_coords = []
                for nc in nbr_cids:
                    for nt in def_cls.get(nc, {}).get(acc, []):
                        if "_refound_" not in nt:
                            flt = clf.PANAROO_SUFFIX_RE.sub("", nt)
                            flank_lts.append(flt)
                            fft = genome_feats[acc].get(flt)
                            if fft is not None:
                                flank_coords.append((fft["contig"], fft["start"], fft["end"], fft["dist_end"]))

                if ann_lts:
                    copy_evals = []
                    for lt in ann_lts:
                        ft = genome_feats[acc].get(lt)
                        if ft is None:
                            copy_evals.append({
                                "state": "U", "subcode": "U_missing_gff_lt", "detail": f"lt={lt}",
                                "near_edge_or_gap": False, "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
                                "coords": "PGAP_MISSING", "anchor_tier": "no_flank_unanchored",
                                "min_flank_dist": -1, "n_flanks_in_window": 0,
                            })
                        else:
                            ev = clf.evaluate_annotated_copy_v9_2(ft, med_len_aa)
                            atier, min_fd, n_fw = clf.compute_anchor_tier(ft["contig"], ft["start"], ft["end"], flank_coords, window_bp=50000)
                            copy_evals.append({
                                **ev,
                                "coords": f"{ft['contig']}:{ft['start']}-{ft['end']}({ft['strand']})",
                                "anchor_tier": atier,
                                "min_flank_dist": int(min_fd) if min_fd < 10**9 else -1,
                                "n_flanks_in_window": int(n_fw),
                            })
                    i_syn = [c for c in copy_evals if c["state"] == "I" and c["anchor_tier"] != "no_flank_unanchored"]
                    i_any = [c for c in copy_evals if c["state"] == "I"]
                    u_c = [c for c in copy_evals if c["state"] == "U"]
                    d_c = [c for c in copy_evals if c["state"] == "D"]
                    chosen = i_syn[0] if i_syn else (i_any[0] if i_any else (u_c[0] if u_c else d_c[0]))
                    has_alt_i = (chosen["state"] != "I") and bool(i_any)
                    strain_states[acc] = {
                        "state": chosen["state"],
                        "state_any_copy": "I" if (chosen["state"] == "I" or has_alt_i) else chosen["state"],
                        "subcode": chosen["subcode"],
                        "detail": chosen["detail"],
                        "coords": chosen["coords"],
                        "near_edge_or_gap": chosen["near_edge_or_gap"],
                        "anchor_tier": chosen["anchor_tier"],
                        "min_flank_dist": chosen["min_flank_dist"],
                        "n_flanks_in_window": chosen["n_flanks_in_window"],
                        "has_alt_intact": has_alt_i,
                        "pident": 100.0, "qcov": 1.0, "n_hsps": 0,
                        "old_buggy_fs": False, "fixed_fs": False, "has_internal_stop_hsp": False,
                        "lesion_type": chosen["lesion_type"],
                        "lesion_source": chosen["lesion_source"],
                        "lesion_q_aa": chosen["lesion_q_aa"],
                        "fs_hsp_query_overlap": False, "fs_hsp_subj_overlap": False, "fs_gap_sig": "",
                        "in_off": in_off, "in_def": in_def,
                        "is_newly_gained": (not in_off) and in_def,
                        "n_ann_copies": len(ann_lts),
                        "raw_tokens": ";".join(toks_d),
                    }
                else:
                    strain_states[acc] = {
                        "state": "PENDING", "state_any_copy": "PENDING", "subcode": "PENDING",
                        "detail": "", "coords": "", "near_edge_or_gap": False,
                        "anchor_tier": "no_flank_unanchored", "min_flank_dist": -1, "n_flanks_in_window": 0,
                        "has_alt_intact": False, "pident": 0.0, "qcov": 0.0, "n_hsps": 0,
                        "old_buggy_fs": False, "fixed_fs": False, "has_internal_stop_hsp": False,
                        "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
                        "fs_hsp_query_overlap": False, "fs_hsp_subj_overlap": False, "fs_gap_sig": "",
                        "in_off": in_off, "in_def": in_def,
                        "is_newly_gained": (not in_off) and in_def,
                        "n_ann_copies": 0, "raw_tokens": ";".join(toks_d),
                    }
                    if rep_prot is not None:
                        blast_jobs_by_genome[acc].append({
                            "fam_id": fam_id, "rep_prot": rep_prot, "med_len_aa": med_len_aa, "flank_lts": flank_lts,
                        })
                    else:
                        strain_states[acc]["state"] = "U"
                        strain_states[acc]["state_any_copy"] = "U"
                        strain_states[acc]["subcode"] = "U_no_rep_prot"

            off_missing_accs = sorted(a for a in genomes if a not in off_toks)
            fam_cache[fam_id] = {
                "scid": scid, "dcid": dcid, "annotation": off_ann.get(scid, ""),
                "match_class": match_cls, "jaccard": jacc, "grp_type": grp_type,
                "med_len_aa": med_len_aa, "strain_states": strain_states,
                "in_common_4mode": scid in common_4mode_scids,
                "in_stock_strict_G": scid in stk_g_set,
                "in_patched_strict_G": scid in pat_g_set,
                "off_n": len(off_toks), "def_n": len(def_toks),
                "off_missing_accs": off_missing_accs,
            }

        n_q = sum(len(v) for v in blast_jobs_by_genome.values())
        print(f"  Running unified v9.2 tblastn on {n_q} non-annotated cells across {len(blast_jobs_by_genome)} genomes...")
        tasks = [(sp, acc, args.wsl_base, qs) for acc, qs in blast_jobs_by_genome.items()]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for acc, rmap in ex.map(blast_verify_syntenic_worker_v9_2, tasks):
                for fid, res in rmap.items():
                    ss = fam_cache[fid]["strain_states"][acc]
                    for k in ("state", "subcode", "detail", "coords", "near_edge_or_gap",
                              "anchor_tier", "min_flank_dist", "n_flanks_in_window",
                              "has_alt_intact", "pident", "qcov", "n_hsps",
                              "old_buggy_fs", "fixed_fs", "has_internal_stop_hsp",
                              "lesion_type", "lesion_source", "lesion_q_aa",
                              "fs_hsp_query_overlap", "fs_hsp_subj_overlap", "fs_gap_sig"):
                        ss[k] = res[k]
                    ss["state_any_copy"] = "I" if (res["state"] == "I" or res["has_alt_intact"]) else res["state"]

        k95 = int(np.ceil(0.95 * N))
        while 100 * (k95 - 1) >= 95 * N:
            k95 -= 1
        while 100 * k95 < 95 * N:
            k95 += 1

        for fid, obj in fam_cache.items():
            ss = obj["strain_states"]
            # HARD INVARIANT: NO cell classified as 'I' may EVER carry fixed_fs=True or has_internal_stop_hsp=True!
            for acc, v in ss.items():
                if v["state"] == "I":
                    assert (not v["fixed_fs"]) and (not v["has_internal_stop_hsp"]), f"Contradiction I+FS/stop on {fid}/{acc}: {v}"

            cI = sum(1 for v in ss.values() if v["state"] == "I")
            cD = sum(1 for v in ss.values() if v["state"] == "D")
            cU = sum(1 for v in ss.values() if v["state"] == "U")
            assert cI + cD + cU == N, f"Sum mismatch on {fid}: {cI}+{cD}+{cU} != {N}"

            # All sensitivity definitions (explicitly separating all-cells vs new-cells-only & two-flanks vs strict-bracketing!)
            cI_any = sum(1 for v in ss.values() if v["state_any_copy"] == "I")
            cU_any = sum(1 for v in ss.values() if v["state_any_copy"] == "U")

            cI_se = sum(1 for v in ss.values() if v["state"] == "I" and not v["near_edge_or_gap"])
            cU_se = sum(1 for v in ss.values() if v["state"] == "U" or (v["state"] == "I" and v["near_edge_or_gap"]))

            cI_an_all = sum(1 for v in ss.values() if v["state"] == "I" and v["anchor_tier"] != "no_flank_unanchored")
            cU_an_all = sum(1 for v in ss.values() if v["state"] == "U" or v["anchor_tier"] == "no_flank_unanchored")

            cI_an_new = sum(1 for v in ss.values() if v["state"] == "I" and ((not v["is_newly_gained"]) or v["anchor_tier"] != "no_flank_unanchored"))
            cU_an_new = sum(1 for v in ss.values() if v["state"] == "U" or (v["is_newly_gained"] and v["anchor_tier"] == "no_flank_unanchored"))

            def ok_two_flanks(v):
                return (v["n_ann_copies"] > 0) or (v["anchor_tier"] in ("both_flanks_bracketing", "two_plus_flanks_50kb"))
            cI_2f = sum(1 for v in ss.values() if v["state"] == "I" and ok_two_flanks(v))
            cU_2f = sum(1 for v in ss.values() if v["state"] == "U" or not ok_two_flanks(v))

            def ok_strict_bracketing(v):
                return (v["n_ann_copies"] > 0) or (v["anchor_tier"] == "both_flanks_bracketing")
            cI_br = sum(1 for v in ss.values() if v["state"] == "I" and ok_strict_bracketing(v))
            cU_br = sum(1 for v in ss.values() if v["state"] == "U" or not ok_strict_bracketing(v))

            # Sensitivity: treat U_conflicting_cds_vs_alignment as D
            cI_cd = cI
            cU_cd = sum(1 for v in ss.values() if v["state"] == "U" and v["subcode"] != "U_conflicting_cds_vs_alignment")

            # Sensitivity: restrict D strictly to query-coordinated tblastn stops or frameshift junctions
            def is_qcoord_d(v):
                return v["state"] == "D" and v["lesion_source"] in ("tblastn_internal_stop", "tblastn_frameshift_midpoint")
            cI_qd = cI
            cU_qd = sum(1 for v in ss.values() if v["state"] == "U" or (v["state"] == "D" and not is_qcoord_d(v)))

            sub_cnt = collections.Counter(v["subcode"] for v in ss.values())
            u_subcodes_present = [u for u in U_PRIORITY_ORDER if sub_cnt[u] > 0]
            primary_u_reason = u_subcodes_present[0] if (verdict_from_counts(cI, cU, N) == "Unresolved_U" and u_subcodes_present) else ""

            cI_ann_only = sub_cnt["I_annotated_intact"]
            cI_ann_or_ov = sub_cnt["I_annotated_intact"] + sub_cnt["I_annotated_overlap_intact"]

            d_new = sum(1 for v in ss.values() if v["state"] == "D" and v["is_newly_gained"])
            d_orig = sum(1 for v in ss.values() if v["state"] == "D" and v["in_off"])
            u_new = sum(1 for v in ss.values() if v["state"] == "U" and v["is_newly_gained"])
            u_orig = sum(1 for v in ss.values() if v["state"] == "U" and v["in_off"])
            i_new = sum(1 for v in ss.values() if v["state"] == "I" and v["is_newly_gained"])
            n_new_tot = sum(1 for v in ss.values() if v["is_newly_gained"])
            n_old_fs_changed = sum(1 for v in ss.values() if v["old_buggy_fs"] and not v["fixed_fs"])

            if cI == N:
                fail_origin = "all_intact"
            else:
                nb, ob = (d_new + u_new) > 0, (d_orig + u_orig) > 0
                fail_origin = "newly_gained_only" if (nb and not ob) else ("orig_present_only" if (ob and not nb) else ("both_new_and_orig" if (nb and ob) else "still_absent_only"))

            family_rows.append({
                "species": sp, "src_cid": obj["scid"], "dst_cid": obj["dcid"], "annotation": obj["annotation"],
                "match_class": obj["match_class"], "group": obj["grp_type"],
                "in_common_4mode": obj["in_common_4mode"],
                "in_stock_strict_G": obj["in_stock_strict_G"],
                "in_patched_strict_G": obj["in_patched_strict_G"],
                "N_genomes": N, "off_n_present": obj["off_n"], "off_n_missing": N - obj["off_n"],
                "def_n_present": obj["def_n"],
                "off_missing_accs": ";".join(obj["off_missing_accs"]),
                "n_newly_gained_cells": n_new_tot,
                "I": cI, "D": cD, "U": cU,
                "I_any_copy": cI_any, "D_any_copy": N - cI_any - cU_any, "U_any_copy": cU_any,
                "I_ge_Nm1_all": bool(cI >= N - 1),
                "I_ge_Nm1_annotated_only": bool(cI_ann_only >= N - 1),
                "I_ge_Nm1_annotated_or_overlap": bool(cI_ann_or_ov >= N - 1),
                "verdict_strict_N": verdict_from_counts(cI, cU, N),
                "verdict_strict_N_any_copy": verdict_from_counts(cI_any, cU_any, N),
                "verdict_strict_N_strict_edge_U": verdict_from_counts(cI_se, cU_se, N),
                "verdict_strict_N_anchored_all": verdict_from_counts(cI_an_all, cU_an_all, N),
                "verdict_strict_N_anchored_new_only": verdict_from_counts(cI_an_new, cU_an_new, N),
                "verdict_strict_N_two_plus_flanks": verdict_from_counts(cI_2f, cU_2f, N),
                "verdict_strict_N_strict_bracketing": verdict_from_counts(cI_br, cU_br, N),
                "verdict_strict_N_conflict_as_D": verdict_from_counts(cI_cd, cU_cd, N),
                "verdict_strict_N_qcoord_D_only": verdict_from_counts(cI_qd, cU_qd, N),
                "verdict_allow1": verdict_from_counts(cI, cU, N - 1),
                "verdict_soft95": verdict_from_counts(cI, cU, k95),
                "fail_origin_strict_N": fail_origin,
                "primary_U_reason": primary_u_reason,
                "n_distinct_U_reasons": len(u_subcodes_present),
                "has_multiple_U_reasons": bool(len(u_subcodes_present) > 1),
                "has_pgap_overlap_intact": any(v["subcode"] == "I_annotated_overlap_intact" for v in ss.values()),
                "has_short_peptide_6frame": any(v["subcode"] == "I_short_peptide_6frame_exact" for v in ss.values()),
                "has_unannotated_orf_intact": any(v["subcode"] in ("I_unannotated_orf_intact", "I_short_peptide_6frame_exact") for v in ss.values()),
                "has_unanchored_nonann_cell": any(v["anchor_tier"] == "no_flank_unanchored" and v["n_ann_copies"] == 0 for v in ss.values()),
                "n_cells_old_buggy_fs_fixed": n_old_fs_changed,
                "I_new": i_new, "D_new": d_new, "U_new": u_new, "D_orig": d_orig, "U_orig": u_orig,
                "D_frameshift": sub_cnt["D_seq_confirmed_frameshift"],
                "D_internal_stop": sub_cnt["D_seq_confirmed_internal_stop"],
                "D_missing_start_stop": sub_cnt["D_seq_confirmed_missing_start_stop"],
                "D_asm_deleted": sub_cnt["D_asm_supported_deletion"],
                "U_gap_or_edge": sub_cnt["U_gap_or_edge"],
                "U_conflicting_annotation": sub_cnt["U_conflicting_annotation"],
                "U_conflicting_cds_vs_alignment": sub_cnt["U_conflicting_cds_vs_alignment"],
                "U_annotation_only_pseudo": sub_cnt["U_annotation_only_pseudo"],
                "U_length_uncertain": sub_cnt["U_length_uncertain"],
                "U_partial_or_low_coverage": sub_cnt["U_partial_or_low_coverage"],
                "U_nonsyntenic_hit_only": sub_cnt["U_nonsyntenic_hit_only"],
                "U_no_tblastn_hit": sub_cnt["U_no_tblastn_hit"],
                "I_annotated_intact": cI_ann_only,
                "I_annotated_overlap": sub_cnt["I_annotated_overlap_intact"],
                "I_unannotated_orf": sub_cnt["I_unannotated_orf_intact"],
                "I_short_peptide_6frame": sub_cnt["I_short_peptide_6frame_exact"],
                "med_len_aa": round(obj["med_len_aa"], 1),
            })

            # Save detailed cell rows for ALL G_gained, NearBoundary_Nm1, Influence_extra_G (100% cell coverage!), and Common non-I/near-edge
            for acc, v in ss.items():
                keep_cell = (
                    (obj["grp_type"] == "G_gained" and (v["is_newly_gained"] or v["state"] != "I"))
                    or (obj["grp_type"] == "NearBoundary_Nm1" and ((not v["in_off"]) or v["state"] != "I"))
                    or (obj["grp_type"] == "Influence_extra_G" and ((not v["in_off"]) or v["state"] != "I"))
                    or (obj["grp_type"] == "Common" and (v["state"] != "I" or v["near_edge_or_gap"]))
                )
                if keep_cell:
                    cell_rows.append({
                        "species": sp, "src_cid": obj["scid"], "dst_cid": obj["dcid"],
                        "group": obj["grp_type"], "annotation": obj["annotation"],
                        "accession": acc, "seq_tech": tech_map.get(acc, "Unknown"),
                        "assembly_level": asm_lvl_map.get(acc, "Unknown"),
                        "checkm": cm_map.get(acc, np.nan),
                        "in_off": v["in_off"], "in_def": v["in_def"], "is_newly_gained": v["is_newly_gained"],
                        "in_stock_strict_G": obj["in_stock_strict_G"],
                        "in_patched_strict_G": obj["in_patched_strict_G"],
                        "state": v["state"], "state_any_copy": v["state_any_copy"],
                        "subcode": v["subcode"], "detail": v["detail"], "coords": v["coords"],
                        "near_edge_or_gap": v["near_edge_or_gap"],
                        "anchor_tier": v["anchor_tier"], "min_flank_dist": v["min_flank_dist"],
                        "n_flanks_in_window": v["n_flanks_in_window"],
                        "has_alt_intact": v["has_alt_intact"],
                        "pident": v["pident"], "qcov": v["qcov"], "n_hsps": v["n_hsps"],
                        "old_buggy_fs": v["old_buggy_fs"], "fixed_fs": v["fixed_fs"],
                        "has_internal_stop_hsp": v["has_internal_stop_hsp"],
                        "lesion_type": v["lesion_type"], "lesion_source": v["lesion_source"],
                        "lesion_q_aa": v["lesion_q_aa"],
                        "fs_hsp_query_overlap": v["fs_hsp_query_overlap"],
                        "fs_hsp_subj_overlap": v["fs_hsp_subj_overlap"],
                        "fs_gap_sig": v["fs_gap_sig"],
                        "raw_tokens": v["raw_tokens"],
                    })

        # 4-mode attribution on BOTH per-mode M and strict common M_common
        for scope_lbl, allowed_sc in [("per_mode_M", None), ("common_4mode_M", common_4mode_scids)]:
            for mode_lbl, gset, mdict in [
                ("default", def_g_set, m_def),
                ("stock_strict", stk_g_set, m_stk),
                ("patched_strict", pat_g_set, m_pat),
            ]:
                m_used = len(mdict) if allowed_sc is None else len(allowed_sc)
                g_used = gset if allowed_sc is None else (gset & allowed_sc)
                n_i = n_d = n_u = 0
                for sc in g_used:
                    fid = f"{sp}::{sc}"
                    if fid in fam_cache:
                        ss = fam_cache[fid]["strain_states"]
                        ci = sum(1 for v in ss.values() if v["state"] == "I")
                        cu = sum(1 for v in ss.values() if v["state"] == "U")
                        vd = verdict_from_counts(ci, cu, N)
                        if vd == "Intact_supported": n_i += 1
                        elif vd == "Refuted_by_D": n_d += 1
                        else: n_u += 1
                mode_attr_rows.append({
                    "species": sp, "scope": scope_lbl, "mode": mode_lbl,
                    "M_matched": m_used, "G_total": len(g_used),
                    "G_evaluated": n_i + n_d + n_u,
                    "G_I": n_i, "G_D": n_d, "G_U": n_u,
                })

        # Influence suite (ALL 6 scenarios, 100% evaluated WITH full cell storage!)
        for sc_name, drop_set in scenarios:
            keep = [a for a in genomes if a not in drop_set]
            nk = len(keep)
            if nk == 0:
                continue
            n_common_k = n_g_k = n_l_k = 0
            g_i = g_d = g_u = 0
            n_other_unk_retained = sum(1 for a in keep if tech_map.get(a, "Unknown") not in ("Illumina-only", "Hybrid (Illumina + Long-read)", "ONT-only", "PacBio-only"))
            for sc, (dc, _, _) in m_def.items():
                po = sum(1 for a in keep if a in off_cls[sc])
                pd_ = sum(1 for a in keep if a in def_cls[dc])
                if po == nk and pd_ == nk:
                    n_common_k += 1
                elif po < nk and pd_ == nk:
                    n_g_k += 1
                    fid = f"{sp}::{sc}"
                    assert fid in fam_cache
                    ss = fam_cache[fid]["strain_states"]
                    ci = sum(1 for a in keep if ss[a]["state"] == "I")
                    cu = sum(1 for a in keep if ss[a]["state"] == "U")
                    vd = verdict_from_counts(ci, cu, nk)
                    if vd == "Intact_supported": g_i += 1
                    elif vd == "Refuted_by_D": g_d += 1
                    else: g_u += 1
                elif po == nk and pd_ < nk:
                    n_l_k += 1
            n_eval = g_i + g_d + g_u
            assert n_eval == n_g_k
            influence_rows.append({
                "species": sp, "scenario": sc_name, "n_dropped_genomes": len(drop_set), "N_retained": nk,
                "n_other_or_unknown_tech_retained": n_other_unk_retained,
                "common_core": n_common_k, "gained_G": n_g_k, "lost_L": n_l_k,
                "G_share_of_def_core_pct": round(100.0 * n_g_k / (n_common_k + n_g_k), 2) if (n_common_k + n_g_k) else np.nan,
                "G_evaluated": n_eval,
                "G_Intact": g_i, "G_Refuted_D": g_d, "G_Unresolved_U": g_u,
                "G_Pct_Intact": round(100.0 * g_i / n_eval, 2) if n_eval else np.nan,
                "G_Pct_Refuted_D": round(100.0 * g_d / n_eval, 2) if n_eval else np.nan,
                "G_Pct_Unresolved_U": round(100.0 * g_u / n_eval, 2) if n_eval else np.nan,
                "dropped_label": top1_acc if sc_name == "drop_top1_genome" else sc_name,
            })

        # Baugh et al. (2013) Essentiality Crosswalk (406 candidate essential locus tags)
        if sp == "Burkholderia_thailandensis":
            e264_feats = genome_feats["GCF_000012365.1"]
            old_to_new_lts = collections.defaultdict(list)
            for lt, ft in e264_feats.items():
                olt = ft.get("old_locus_tag", "")
                if olt:
                    for tok in re.split(r"[,;\s]+", olt):
                        tok = tok.strip()
                        if tok:
                            old_to_new_lts[tok].append(lt)
            lt_to_off = collections.defaultdict(list)
            for sc, amap in off_cls.items():
                for t in amap.get("GCF_000012365.1", []):
                    if "_refound_" not in t:
                        lt_to_off[clf.PANAROO_SUFFIX_RE.sub("", t)].append(sc)
            lt_to_def = collections.defaultdict(list)
            for dc, amap in def_cls.items():
                for t in amap.get("GCF_000012365.1", []):
                    if "_refound_" not in t:
                        lt_to_def[clf.PANAROO_SUFFIX_RE.sub("", t)].append(dc)

            for btag in baugh_tags:
                mapped_lts = sorted(set(old_to_new_lts.get(btag, [])))
                if not mapped_lts:
                    baugh_rows.append({
                        "baugh_tag": btag, "mapping_status": "unmapped_in_E264_PGAP",
                        "e264_locus_tag": "", "gene_name": "", "product": "",
                        "off_cid": "", "def_cid": "", "in_M_def_1to1": False,
                        "group": "Unmapped", "verdict_strict_N": "", "I": np.nan, "D": np.nan, "U": np.nan,
                        "in_stock_strict_G": False, "in_patched_strict_G": False,
                    })
                    continue
                status = "unique_1to1" if len(mapped_lts) == 1 else f"multi_lt_{len(mapped_lts)}"
                for lt in mapped_lts:
                    ft = e264_feats[lt]
                    off_cids = sorted(set(lt_to_off.get(lt, [])))
                    def_cids = sorted(set(lt_to_def.get(lt, [])))
                    sc = off_cids[0] if len(off_cids) == 1 else (";".join(off_cids) if off_cids else "")
                    dc = def_cids[0] if len(def_cids) == 1 else (";".join(def_cids) if def_cids else "")
                    in_m = (len(off_cids) == 1 and off_cids[0] in m_def)
                    fid = f"{sp}::{off_cids[0]}" if (len(off_cids) == 1) else ""
                    if fid in fam_cache:
                        fo = fam_cache[fid]
                        ss = fo["strain_states"]
                        ci = sum(1 for v in ss.values() if v["state"] == "I")
                        cd = sum(1 for v in ss.values() if v["state"] == "D")
                        cu = sum(1 for v in ss.values() if v["state"] == "U")
                        vd = verdict_from_counts(ci, cu, N)
                        grp = fo["grp_type"]
                        in_stk = fo["in_stock_strict_G"]
                        in_pat = fo["in_patched_strict_G"]
                    else:
                        grp = "Neither_in_M" if in_m else ("not_in_1to1_M" if off_cids else "absent_in_Panaroo_off")
                        vd, ci, cd, cu, in_stk, in_pat = "", np.nan, np.nan, np.nan, False, False
                    baugh_rows.append({
                        "baugh_tag": btag, "mapping_status": status,
                        "e264_locus_tag": lt, "gene_name": ft["gene_name"], "product": ft["product"],
                        "off_cid": sc, "def_cid": dc, "in_M_def_1to1": in_m,
                        "group": grp, "verdict_strict_N": vd, "I": ci, "D": cd, "U": cu,
                        "in_stock_strict_G": in_stk, "in_patched_strict_G": in_pat,
                    })

    df_fam = pd.DataFrame(family_rows)
    df_cell = pd.DataFrame(cell_rows)
    df_inf = pd.DataFrame(influence_rows)
    df_mode = pd.DataFrame(mode_attr_rows)
    df_unm = pd.DataFrame(unmatched_rows)
    df_baugh = pd.DataFrame(baugh_rows)

    # Mode sensitivity matrix (primary + ALL sensitivity rules across default, stock_strict, patched_strict, Common!)
    sens_cols = [
        ("primary", "verdict_strict_N"),
        ("any_copy", "verdict_strict_N_any_copy"),
        ("strict_edge_U", "verdict_strict_N_strict_edge_U"),
        ("anchored_all_cells", "verdict_strict_N_anchored_all"),
        ("anchored_new_cells_only", "verdict_strict_N_anchored_new_only"),
        ("two_plus_flanks_new_only", "verdict_strict_N_two_plus_flanks"),
        ("strict_bracketing_new_only", "verdict_strict_N_strict_bracketing"),
        ("conflict_cds_vs_aln_as_D", "verdict_strict_N_conflict_as_D"),
        ("query_coord_D_only", "verdict_strict_N_qcoord_D_only"),
    ]
    g_common = df_fam[(df_fam["group"] == "G_gained") & (df_fam["in_common_4mode"])]
    c_all = df_fam[df_fam["group"] == "Common"]
    sens_rows = []
    for grp_lbl, sub in [
        ("default_G_Mcommon", g_common),
        ("stock_strict_G_Mcommon", g_common[g_common["in_stock_strict_G"]]),
        ("patched_strict_G_Mcommon", g_common[g_common["in_patched_strict_G"]]),
        ("Common_core_C", c_all),
    ]:
        for s_lbl, col in sens_cols:
            nt = len(sub)
            ni = int((sub[col] == "Intact_supported").sum())
            nd = int((sub[col] == "Refuted_by_D").sum())
            nu = int((sub[col] == "Unresolved_U").sum())
            sens_rows.append({
                "family_set": grp_lbl, "sensitivity_rule": s_lbl,
                "n_families": nt, "I": ni, "D": nd, "U": nu,
                "pct_I": round(100.0 * ni / nt, 2) if nt else np.nan,
                "pct_D": round(100.0 * nd / nt, 2) if nt else np.nan,
                "pct_U": round(100.0 * nu / nt, 2) if nt else np.nan,
            })
    df_sens = pd.DataFrame(sens_rows)

    # Disjoint U reason breakdown for default G
    u_g = df_fam[(df_fam["group"] == "G_gained") & (df_fam["verdict_strict_N"] == "Unresolved_U")]
    u_rows = []
    for ur in U_PRIORITY_ORDER:
        n_disj = int((u_g["primary_U_reason"] == ur).sum())
        n_any = int((u_g[ur] > 0).sum()) if ur in u_g.columns else 0
        if n_disj > 0 or n_any > 0:
            u_rows.append({"U_subcode": ur, "disjoint_priority_families": n_disj, "any_presence_families": n_any})
    u_rows.append({
        "U_subcode": "TOTAL_U_FAMILIES",
        "disjoint_priority_families": len(u_g),
        "any_presence_families": int(u_g["has_multiple_U_reasons"].sum()),
    })
    df_u_brk = pd.DataFrame(u_rows)

    # Matched N-1 comparison (overall, excl PGAP overlap, strict edge)
    nm1_df = df_fam[df_fam["off_n_present"] == df_fam["N_genomes"] - 1].copy()
    nm1_df["outcome_in_default"] = np.where(nm1_df["def_n_present"] == nm1_df["N_genomes"], "Entered_strict_core_G", "Remained_N_minus_1")
    nminus1_rows = []
    for sp_lbl, sub in [("ALL_4_SPECIES", nm1_df)] + [(sp, nm1_df[nm1_df["species"] == sp]) for sp in CENSUS4]:
        for subset_lbl, filt in [
            ("all_matched_Nminus1", sub),
            ("excl_pgap_overlap_intact", sub[~sub["has_pgap_overlap_intact"]]),
            ("strict_edge_U_sensitivity", sub),
        ]:
            vcol = "verdict_strict_N_strict_edge_U" if subset_lbl == "strict_edge_U_sensitivity" else "verdict_strict_N"
            for out_lbl in ["Entered_strict_core_G", "Remained_N_minus_1"]:
                s2 = filt[filt["outcome_in_default"] == out_lbl]
                nt = len(s2)
                ni = int((s2[vcol] == "Intact_supported").sum())
                nd = int((s2[vcol] == "Refuted_by_D").sum())
                nu = int((s2[vcol] == "Unresolved_U").sum())
                nminus1_rows.append({
                    "species": sp_lbl, "sensitivity_slice": subset_lbl, "outcome_in_default": out_lbl,
                    "n_families": nt, "I": ni, "D": nd, "U": nu,
                    "pct_I": round(100.0 * ni / nt, 2) if nt else np.nan,
                    "pct_D": round(100.0 * nd / nt, 2) if nt else np.nan,
                    "pct_U": round(100.0 * nu / nt, 2) if nt else np.nan,
                })
    df_nm1 = pd.DataFrame(nminus1_rows)

    # Matched N-1 entry rate by boundary-cell evidence AND within-assembly observability diagnostic!
    nm1_keys = nm1_df.set_index(["species", "src_cid"])[["outcome_in_default", "in_stock_strict_G", "in_patched_strict_G", "verdict_strict_N"]]
    nm1_cells = df_cell[(~df_cell["in_off"]) & (df_cell["group"].isin(["G_gained", "NearBoundary_Nm1"]))].copy()
    nm1_cells = nm1_cells.merge(nm1_keys.reset_index(), on=["species", "src_cid"], how="inner", suffixes=("", "_fam"))
    assert len(nm1_cells) == len(nm1_df), f"Expected 1 missing cell per N-1 family: {len(nm1_cells)} != {len(nm1_df)}"

    eb_rows = []
    for sp_lbl, sub in [("All", nm1_cells)] + [(sp, nm1_cells[nm1_cells["species"] == sp]) for sp in CENSUS4]:
        for scode, gsc in sub.groupby("subcode"):
            nt = len(gsc)
            ent = int((gsc["outcome_in_default"] == "Entered_strict_core_G").sum())
            not_ent = nt - ent
            stk_e = int(((gsc["outcome_in_default"] == "Entered_strict_core_G") & gsc["in_stock_strict_G_fam"]).sum())
            pat_e = int(((gsc["outcome_in_default"] == "Entered_strict_core_G") & gsc["in_patched_strict_G_fam"]).sum())
            eb_rows.append({
                "species": sp_lbl, "boundary_subcode": scode, "n": nt,
                "entered_default": ent, "not_entered": not_ent,
                "pct_entered": round(100.0 * ent / nt, 2) if nt else np.nan,
                "stock_entered": stk_e, "patched_entered": pat_e,
            })
    df_nm1_sub = pd.DataFrame(eb_rows)

    # Within-assembly observability diagnostic (comparing D rate of entered vs stayed across joint assemblies)
    obs_rows = []
    conds = [
        ("all", lambda d: pd.Series(True, index=d.index)),
        ("bracketing", lambda d: d["anchor_tier"] == "both_flanks_bracketing"),
        ("coverage_identity", lambda d: (d["qcov"] >= 0.85) & (d["pident"] >= 60.0)),
        ("bracketing_coverage_identity", lambda d: (d["anchor_tier"] == "both_flanks_bracketing") & (d["qcov"] >= 0.85) & (d["pident"] >= 60.0)),
        ("plus_no_edge_flag", lambda d: (d["anchor_tier"] == "both_flanks_bracketing") & (d["qcov"] >= 0.85) & (d["pident"] >= 60.0) & (~d["near_edge_or_gap"])),
        ("plus_no_edge_or_annotated_overlap", lambda d: (d["anchor_tier"] == "both_flanks_bracketing") & (d["qcov"] >= 0.85) & (d["pident"] >= 60.0) & (~d["near_edge_or_gap"]) & (d["subcode"] != "I_annotated_overlap_intact")),
    ]
    for clbl, fn in conds:
        filt_all = nm1_cells[fn(nm1_cells)]
        for sp_lbl, sub in [("All", filt_all)] + [(sp, filt_all[filt_all["species"] == sp]) for sp in CENSUS4]:
            ent_s = sub[sub["outcome_in_default"] == "Entered_strict_core_G"]
            sty_s = sub[sub["outcome_in_default"] == "Remained_N_minus_1"]
            deltas = []
            for acc, gacc in sub.groupby("accession"):
                ge = gacc[gacc["outcome_in_default"] == "Entered_strict_core_G"]
                gs = gacc[gacc["outcome_in_default"] == "Remained_N_minus_1"]
                if len(ge) > 0 and len(gs) > 0:
                    deltas.append(100.0 * (ge["state"] == "D").mean() - 100.0 * (gs["state"] == "D").mean())
            obs_rows.append({
                "species": sp_lbl, "condition": clbl,
                "n_entered": len(ent_s), "n_stayed": len(sty_s),
                "entered_D": int((ent_s["state"] == "D").sum()),
                "stayed_D": int((sty_s["state"] == "D").sum()),
                "entered_D_pct": round(100.0 * (ent_s["state"] == "D").mean(), 2) if len(ent_s) else np.nan,
                "stayed_D_pct": round(100.0 * (sty_s["state"] == "D").mean(), 2) if len(sty_s) else np.nan,
                "joint_assemblies": len(deltas),
                "higher_D": sum(1 for x in deltas if x > 0),
                "equal_D": sum(1 for x in deltas if x == 0),
                "lower_D": sum(1 for x in deltas if x < 0),
                "mean_within_assembly_delta_D_pp": round(float(np.mean(deltas)), 2) if deltas else np.nan,
                "median_within_assembly_delta_D_pp": round(float(np.median(deltas)), 2) if deltas else np.nan,
            })
    df_obs = pd.DataFrame(obs_rows)

    # EXACT v9.1 -> v9.2 cell & family reconciliation!
    v91_c_idx = v91_cell.set_index(["species", "src_cid", "accession"])
    v92_c_idx = df_cell.set_index(["species", "src_cid", "accession"])
    common_c_idx = v91_c_idx.index.intersection(v92_c_idx.index)
    diff_cell_rows = []
    for key in common_c_idx:
        r0 = v91_c_idx.loc[key]
        r1 = v92_c_idx.loc[key]
        if r0["state"] != r1["state"] or r0["subcode"] != r1["subcode"]:
            if r1["subcode"] == "U_conflicting_cds_vs_alignment":
                cause = "fix_I_with_fixed_fs_contradiction"
            elif r0["subcode"] == "U_gap_or_edge" and r1["subcode"] != "U_gap_or_edge":
                cause = "fix_PGAP_partial_in_middle_of_contig"
            else:
                cause = f"{r0['subcode']}->{r1['subcode']}"
            diff_cell_rows.append({
                "species": key[0], "src_cid": key[1], "accession": key[2],
                "group": r1["group"], "is_newly_gained": bool(r1["is_newly_gained"]),
                "in_stock_strict_G": bool(r1["in_stock_strict_G"]),
                "in_patched_strict_G": bool(r1["in_patched_strict_G"]),
                "v9_1_state": r0["state"], "v9_1_subcode": r0["subcode"],
                "v9_2_state": r1["state"], "v9_2_subcode": r1["subcode"],
                "cause": cause,
                "v9_1_detail": r0["detail"], "v9_2_detail": r1["detail"],
            })
    df_diff_cells = pd.DataFrame(diff_cell_rows)

    v91_f_idx = v91_fam.set_index(["species", "src_cid"])
    v92_f_idx = df_fam.set_index(["species", "src_cid"])
    common_f_idx = v91_f_idx.index.intersection(v92_f_idx.index)
    diff_fam_rows = []
    for key in common_f_idx:
        r0 = v91_f_idx.loc[key]
        r1 = v92_f_idx.loc[key]
        if r0["verdict_strict_N"] != r1["verdict_strict_N"]:
            diff_fam_rows.append({
                "species": key[0], "src_cid": key[1], "group": r1["group"], "annotation": r1["annotation"],
                "in_stock_strict_G": bool(r1["in_stock_strict_G"]),
                "in_patched_strict_G": bool(r1["in_patched_strict_G"]),
                "v9_1_verdict": r0["verdict_strict_N"], "v9_1_I_D_U": f"{int(r0['I'])}/{int(r0['D'])}/{int(r0['U'])}",
                "v9_2_verdict": r1["verdict_strict_N"], "v9_2_I_D_U": f"{int(r1['I'])}/{int(r1['D'])}/{int(r1['U'])}",
            })
    df_diff_fams = pd.DataFrame(diff_fam_rows)

    # Save ALL outputs cleanly
    df_fam.to_csv(os.path.join(args.out_dir, "v9_2_syntenic_idu_families_census4.csv.gz"), index=False, compression="gzip")
    df_cell.to_csv(os.path.join(args.out_dir, "v9_2_syntenic_idu_cells_census4.csv.gz"), index=False, compression="gzip")
    df_inf.to_csv(os.path.join(args.out_dir, "v9_2_influence_sensitivity_census4.csv"), index=False)
    df_mode.to_csv(os.path.join(args.out_dir, "v9_2_mode_attribution_and_patch_only.csv"), index=False)
    df_sens.to_csv(os.path.join(args.out_dir, "v9_2_mode_sensitivity_matrix.csv"), index=False)
    df_u_brk.to_csv(os.path.join(args.out_dir, "v9_2_U_reason_breakdown.csv"), index=False)
    df_unm.to_csv(os.path.join(args.out_dir, "v9_2_unmatched_families_audit.csv"), index=False)
    df_nm1.to_csv(os.path.join(args.out_dir, "v9_2_matched_Nminus1_comparison.csv"), index=False)
    df_nm1_sub.to_csv(os.path.join(args.out_dir, "v9_2_Nminus1_entry_by_subcode.csv"), index=False)
    df_obs.to_csv(os.path.join(args.out_dir, "v9_2_Nminus1_observability_diagnostic.csv"), index=False)
    df_baugh.to_csv(os.path.join(args.out_dir, "v9_2_baugh2013_essentiality_crosswalk.csv"), index=False)
    df_diff_cells.to_csv(os.path.join(args.out_dir, "v9_2_from_v9_1_reconciliation_cells.csv"), index=False)
    df_diff_fams.to_csv(os.path.join(args.out_dir, "v9_2_from_v9_1_reconciliation_families.csv"), index=False)

    print("\n" + "=" * 100)
    print("PANVIS v9.2 UNIFIED PRODUCTION AUDIT SUMMARY")
    print("=" * 100)
    for grp in ["G_gained", "Common", "NearBoundary_Nm1", "Influence_extra_G"]:
        sub = df_fam[df_fam["group"] == grp]
        vc = sub["verdict_strict_N"].value_counts()
        print(f"  {grp:18s} (n={len(sub):5d}): I={vc.get('Intact_supported',0):5d} | D={vc.get('Refuted_by_D',0):4d} | U={vc.get('Unresolved_U',0):4d}")
    print("\n  Mode Attribution (common_4mode_M vs per_mode_M):")
    print(df_mode.groupby(["scope", "mode"])[["M_matched", "G_total", "G_I", "G_D", "G_U"]].sum().to_string())
    print("\n  Disjoint U reason breakdown (default G):")
    print(df_u_brk.to_string(index=False))
    print("\n  Mode Sensitivity Matrix (default_G_Mcommon & patched_strict):")
    print(df_sens[df_sens["family_set"].isin(["default_G_Mcommon", "stock_strict_G_Mcommon", "patched_strict_G_Mcommon"])].to_string(index=False))
    print("\n  Matched N-1 Comparison (ALL_4_SPECIES):")
    print(df_nm1[df_nm1["species"] == "ALL_4_SPECIES"].to_string(index=False))
    print("\n  N-1 Entry by Boundary Evidence (All):")
    print(df_nm1_sub[df_nm1_sub["species"] == "All"].to_string(index=False))
    print("\n  N-1 Within-Assembly Observability (All):")
    print(df_obs[df_obs["species"] == "All"].to_string(index=False))
    print(f"\n  v9.1 -> v9.2 Cell changes: {len(df_diff_cells)} cells | Causes:")
    if len(df_diff_cells):
        print(df_diff_cells.groupby(["group", "cause", "v9_1_state", "v9_2_state"]).size().to_string())
    print(f"\n  v9.1 -> v9.2 Family verdict changes: {len(df_diff_fams)} families:")
    if len(df_diff_fams):
        print(df_diff_fams.groupby(["group", "v9_1_verdict", "v9_2_verdict"]).size().to_string())
    print("\n  Baugh 2013 Essentiality Crosswalk (406 tags):")
    print(df_baugh.groupby(["group", "verdict_strict_N"]).size().to_string())


if __name__ == "__main__":
    main()
