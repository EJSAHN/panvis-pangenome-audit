#!/usr/bin/env python3
"""Unit tests and integration checks for the archived data and classification rules. Run without Python optimization."""
import importlib
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import panvis_v9_2_classifier as clf
ext = importlib.import_module("03_v9_2_verified_same_strain_audit")

RES = os.path.abspath(os.path.join(HERE, "..", "02_results"))
SUPP = os.path.abspath(os.path.join(HERE, "..", "04_manuscript", "supplementary"))


def test_01_adjacent_same_frame_hsps():
    hsps_plus = [
        {"qstart": 1, "qend": 30, "sstart": 1, "send": 90, "sframe": 1},
        {"qstart": 31, "qend": 60, "sstart": 91, "send": 180, "sframe": 1},
    ]
    r_p = clf.check_hsp_frameshift(hsps_plus, "+")
    assert r_p["is_frameshift"] is False and r_p["old_buggy_frameshift"] is True

    hsps_minus = [
        {"qstart": 1, "qend": 30, "sstart": 180, "send": 91, "sframe": -1},
        {"qstart": 31, "qend": 60, "sstart": 90, "send": 1, "sframe": -1},
    ]
    r_m = clf.check_hsp_frameshift(hsps_minus, "-")
    assert r_m["is_frameshift"] is False and r_m["old_buggy_frameshift"] is True


def test_02_overlapping_and_inframe_indel_hsps():
    hsps_ov = [
        {"qstart": 1, "qend": 30, "sstart": 1, "send": 90, "sframe": 1},
        {"qstart": 28, "qend": 60, "sstart": 82, "send": 180, "sframe": 1},
    ]
    assert clf.check_hsp_frameshift(hsps_ov, "+")["is_frameshift"] is False
    hsps_inf = [
        {"qstart": 1, "qend": 30, "sstart": 1, "send": 90, "sframe": 1},
        {"qstart": 31, "qend": 60, "sstart": 94, "send": 183, "sframe": 1},
    ]
    assert clf.check_hsp_frameshift(hsps_inf, "+")["is_frameshift"] is False


def test_03_true_frameshift_detection_and_overlap_flags():
    hsps_fs1 = [
        {"qstart": 1, "qend": 30, "sstart": 1, "send": 90, "sframe": 1},
        {"qstart": 31, "qend": 60, "sstart": 92, "send": 181, "sframe": 2},
    ]
    r1 = clf.check_hsp_frameshift(hsps_fs1, "+")
    assert r1["is_frameshift"] is True and r1["phase_mod3"] == 1 and r1["lesion_q_aa"] == 30
    assert r1["fs_hsp_query_overlap"] is False and r1["fs_hsp_subj_overlap"] is False

    hsps_fs_ov = [
        {"qstart": 1, "qend": 51, "sstart": 1, "send": 153, "sframe": 1},
        {"qstart": 50, "qend": 100, "sstart": 148, "send": 300, "sframe": 2},
    ]
    r2 = clf.check_hsp_frameshift(hsps_fs_ov, "+")
    assert r2["is_frameshift"] is True and r2["fs_hsp_query_overlap"] is True and r2["fs_hsp_subj_overlap"] is True


def test_04_annotation_only_pseudo_never_calls_D():
    feat = {
        "locus_tag": "JMY07_RS31860", "contig": "ctg1", "start": 5000, "end": 5494, "strand": "-",
        "n_parts": 1, "is_pseudo": True, "is_partial": False, "is_internal_partial": False,
        "note": "frameshifted", "ftype": "CDS",
        "dna_len": 495, "len_mod3": True, "len_aa": 164, "has_start": True, "has_term_stop": True,
        "n_int_stops": 0, "int_stop_positions": [], "n_non_acgt": 0, "dist_end": 10000, "dist_n20": 10**9,
    }
    ev_a = clf.evaluate_annotated_copy_v9_2(feat, med_len_aa=300.0)
    assert ev_a["state"] == "U" and ev_a["subcode"] == "U_annotation_only_pseudo"
    ev_b = clf.evaluate_annotated_copy_v9_2(feat, med_len_aa=164.0)
    assert ev_b["state"] == "U" and ev_b["subcode"] == "U_conflicting_annotation"


def test_05_no_I_with_fixed_fs_contradiction():
    ctg_seq = ("C" * 500) + ("ATG" + "GCT" * 49 + "T" + "GCT" * 50 + "TAA") + ("C" * 500)
    ov_ft = {
        "locus_tag": "WI24_RS33975", "contig": "c1", "start": 580, "end": 882, "strand": "+",
        "n_parts": 1, "is_pseudo": False, "is_partial": False, "is_internal_partial": False,
        "note": "", "ftype": "CDS",
        "dna_len": 303, "len_mod3": True, "len_aa": 100, "has_start": True, "has_term_stop": True,
        "n_int_stops": 0, "int_stop_positions": [], "n_non_acgt": 0, "dist_end": 500, "dist_n20": 10**9,
    }
    hsps = [
        {"sseqid": "c1", "pident": 95.2, "length": 50, "qlen": 100, "qstart": 1, "qend": 50,
         "sstart": 501, "send": 650, "evalue": 1e-20, "bitscore": 100.0, "sframe": 3,
         "qseq": "M" + "A" * 49, "sseq": "M" + "A" * 49},
        {"sseqid": "c1", "pident": 95.2, "length": 50, "qlen": 100, "qstart": 51, "qend": 100,
         "sstart": 652, "send": 801, "evalue": 1e-20, "bitscore": 98.0, "sframe": 1,
         "qseq": "A" * 50, "sseq": "A" * 50},
    ]
    res = clf.classify_hsp_cluster_v9_2(hsps, "c1", ctg_seq, {"c1": []}, {"c1": [ov_ft]}, med_len=100.0)
    assert res["state"] == "U" and res["subcode"] == "U_conflicting_cds_vs_alignment" and res["fixed_fs"] is True


def test_06_middle_of_contig_partial_not_gap():
    orf_dna = "ATG" + ("GCT" * 98) + "TAA"
    ctg_seq = ("C" * 1000) + orf_dna + ("C" * 1000)
    ft_mid_intact = {
        "locus_tag": "NP430_RS28060", "contig": "c1", "start": 1001, "end": 1300, "strand": "+",
        "n_parts": 1, "is_pseudo": True, "is_partial": False, "is_internal_partial": True,
        "note": "incomplete; partial in the middle of a contig; missing N-terminus", "ftype": "CDS",
        "dna_len": 300, "len_mod3": True, "len_aa": 99, "has_start": True, "has_term_stop": True,
        "n_int_stops": 0, "int_stop_positions": [], "n_non_acgt": 0, "dist_end": 1000, "dist_n20": 10**9,
    }
    hsp_ok = [{
        "sseqid": "c1", "pident": 100.0, "length": 99, "qlen": 99, "qstart": 1, "qend": 99,
        "sstart": 1001, "send": 1297, "evalue": 1e-40, "bitscore": 200.0, "sframe": 2,
        "qseq": "M" + "A" * 98, "sseq": "M" + "A" * 98,
    }]
    r_3720 = clf.classify_hsp_cluster_v9_2(hsp_ok, "c1", ctg_seq, {"c1": []}, {"c1": [ft_mid_intact]}, med_len=99.0)
    assert r_3720["subcode"] == "U_conflicting_annotation"

    ft_mid_fs = dict(ft_mid_intact, locus_tag="WI24_RS18545", start=1050, end=1300, has_start=False)
    hsps_fs = [
        {"sseqid": "c1", "pident": 95.6, "length": 50, "qlen": 99, "qstart": 1, "qend": 50,
         "sstart": 1001, "send": 1150, "evalue": 1e-20, "bitscore": 100.0, "sframe": 2,
         "qseq": "M" + "A" * 49, "sseq": "M" + "A" * 49},
        {"sseqid": "c1", "pident": 95.6, "length": 49, "qlen": 99, "qstart": 51, "qend": 99,
         "sstart": 1152, "send": 1298, "evalue": 1e-20, "bitscore": 98.0, "sframe": 3,
         "qseq": "A" * 49, "sseq": "A" * 49},
    ]
    r_5319 = clf.classify_hsp_cluster_v9_2(hsps_fs, "c1", ctg_seq, {"c1": []}, {"c1": [ft_mid_fs]}, med_len=99.0)
    assert r_5319["state"] == "D" and r_5319["subcode"] == "D_seq_confirmed_frameshift"


def test_07_symmetric_edge_handling():
    orf_dna = "ATG" + ("GCT" * 98) + "TAA"
    ctg_seq = ("C" * 50) + orf_dna + ("C" * 500)
    feat = {
        "locus_tag": "LT1", "contig": "c1", "start": 51, "end": 350, "strand": "+",
        "n_parts": 1, "is_pseudo": False, "is_partial": False, "is_internal_partial": False,
        "note": "", "ftype": "CDS",
        "dna_len": 300, "len_mod3": True, "len_aa": 99, "has_start": True, "has_term_stop": True,
        "n_int_stops": 0, "int_stop_positions": [], "n_non_acgt": 0, "dist_end": 50, "dist_n20": 10**9,
    }
    ev_ann = clf.evaluate_annotated_copy_v9_2(feat, med_len_aa=99.0)
    hsp = [{
        "sseqid": "c1", "pident": 100.0, "length": 99, "qlen": 99, "qstart": 1, "qend": 99,
        "sstart": 51, "send": 347, "evalue": 1e-40, "bitscore": 200.0, "sframe": 3,
        "qseq": "M" + "A" * 98, "sseq": "M" + "A" * 98,
    }]
    ev_unann = clf.classify_hsp_cluster_v9_2(hsp, "c1", ctg_seq, {"c1": []}, {}, med_len=99.0)
    assert ev_ann["state"] == "I" and ev_ann["near_edge_or_gap"] is True
    assert ev_unann["state"] == "I" and ev_unann["near_edge_or_gap"] is True

    ctg_broken = ("C" * 50) + "ATG" + ("GCT" * 40) + "TAA" + ("GCT" * 57) + "TAA" + ("C" * 500)
    hsp_br = [{
        "sseqid": "c1", "pident": 98.0, "length": 99, "qlen": 99, "qstart": 1, "qend": 99,
        "sstart": 51, "send": 347, "evalue": 1e-40, "bitscore": 190.0, "sframe": 3,
        "qseq": "M" + "A" * 98, "sseq": "M" + "A" * 40 + "*" + "A" * 57,
    }]
    ev_br = clf.classify_hsp_cluster_v9_2(hsp_br, "c1", ctg_broken, {"c1": []}, {}, med_len=99.0)
    assert ev_br["state"] == "U" and ev_br["subcode"] == "U_gap_or_edge"


def test_08_short_peptide_6frame_0N_and_coords():
    pep_dna = "ATG" + ("GCT" * 14) + "TAA"
    pep_aa = "M" + ("A" * 14)
    ctg = ("C" * 300) + pep_dna + ("C" * 300)
    res_ok = clf.scan_short_peptide_6frame("c1", ctg, 250, 400, pep_aa, 15.0)
    assert res_ok is not None and res_ok["subcode"] == "I_short_peptide_6frame_exact" and res_ok["coords"] == "c1:301-348(+)"
    ctg_n = ("C" * 280) + "N" + ("C" * 19) + pep_dna + ("C" * 300)
    assert clf.scan_short_peptide_6frame("c1", ctg_n, 250, 400, pep_aa, 15.0) is None


def test_09_anchor_tiers_and_stop_positions():
    flanks = [("c1", 1000, 2000, 1000), ("c1", 5000, 6000, 5000)]
    assert clf.compute_anchor_tier("c1", 3000, 4000, flanks)[0] == "both_flanks_bracketing"
    assert clf.compute_anchor_tier("c1", 7000, 8000, flanks)[0] == "two_plus_flanks_50kb"
    assert clf.compute_anchor_tier("c1", 3000, 4000, [flanks[0]])[0] == "one_flank_50kb"
    assert clf.compute_anchor_tier("c2", 3000, 4000, flanks)[0] == "no_flank_unanchored"
    hsps = [{"qstart": 10, "qend": 16, "qlen": 50, "qseq": "AA--A*A", "sseq": "AACC**A"}]
    assert clf.extract_internal_stop_q_positions(hsps) == [12, 13]


def test_10_verified_strain_equivalences_and_rejections():
    k_atcc, _, _ = ext.canonical_strain_key("Vibrio_natriegens", "ATCC 14048")
    k_dsm, _, _ = ext.canonical_strain_key("Vibrio_natriegens", "DSM 759")
    k_ccug_type, _, _ = ext.canonical_strain_key("Vibrio_natriegens", "CCUG 70547")
    k_ccug_wrong, _, _ = ext.canonical_strain_key("Vibrio_natriegens", "CCUG 16374")
    k_vmax, _, _ = ext.canonical_strain_key("Vibrio_natriegens", "Vmax")
    assert k_atcc == k_dsm == k_ccug_type
    assert k_ccug_wrong != k_atcc and k_vmax != k_atcc

    k_b253, _, _ = ext.canonical_strain_key("Corynebacterium_glutamicum", "B253")
    k_13869, _, _ = ext.canonical_strain_key("Corynebacterium_glutamicum", "ATCC 13869")
    assert k_b253 != k_13869


def test_11_real_primary_and_s6_table_invariants():
    fam_p = os.path.join(RES, "v9_2_syntenic_idu_families_census4.csv.gz")
    cell_p = os.path.join(RES, "v9_2_syntenic_idu_cells_census4.csv.gz")
    inf_p = os.path.join(RES, "v9_2_influence_sensitivity_census4.csv")
    ubrk_p = os.path.join(RES, "v9_2_U_reason_breakdown.csv")
    loc_p = os.path.join(RES, "v9_2_external_same_strain_locus_verification.csv.gz")
    fun_p = os.path.join(RES, "v9_2_external_same_strain_matching_funnel.csv")
    s6_p = os.path.join(SUPP, "Supplementary_Table_S6_PanKB_636_Genomes.csv")
    # Strict requirement: ALL required files INCLUDING S6 MUST exist (zero silent skips!)
    for p in (fam_p, cell_p, inf_p, ubrk_p, loc_p, fun_p, s6_p):
        assert os.path.exists(p), f"REQUIRED output file missing (no silent skip!): {p}"

    df_f = pd.read_csv(fam_p)
    df_c = pd.read_csv(cell_p, low_memory=False)
    df_i = pd.read_csv(inf_p)
    df_u = pd.read_csv(ubrk_p)
    df_l = pd.read_csv(loc_p, low_memory=False)
    df_fn = pd.read_csv(fun_p)
    df_s6 = pd.read_csv(s6_p)

    # 1. Exact conservation I+D+U == N & 64,752 total default G cells
    assert ((df_f["I"] + df_f["D"] + df_f["U"]) == df_f["N_genomes"]).all()
    assert int(df_f.loc[df_f["group"] == "G_gained", "N_genomes"].sum()) == 64752
    # 2. ZERO I cells with fixed_fs=True or has_internal_stop_hsp=True
    bad_i = df_c[(df_c["state"] == "I") & (df_c["fixed_fs"] | df_c["has_internal_stop_hsp"])]
    assert len(bad_i) == 0, f"Found {len(bad_i)} I cells with fixed_fs/stop!"
    # 3. 100% of Influence_extra_G families have cell rows stored
    inf_extra_fams = set(zip(df_f.loc[df_f["group"] == "Influence_extra_G", "species"],
                             df_f.loc[df_f["group"] == "Influence_extra_G", "src_cid"]))
    inf_cell_fams = set(zip(df_c.loc[df_c["group"] == "Influence_extra_G", "species"],
                            df_c.loc[df_c["group"] == "Influence_extra_G", "src_cid"]))
    assert inf_extra_fams.issubset(inf_cell_fams)
    # 4. 100% influence evaluation & 0 Other/Unknown in Illumina_and_Hybrid_strict
    assert (df_i["G_evaluated"] == df_i["gained_G"]).all()
    assert (df_i.loc[df_i["scenario"] == "Illumina_and_Hybrid_strict", "n_other_or_unknown_tech_retained"] == 0).all()
    # 5. Disjoint U priority counts sum exactly to G_U (386)
    g_u_tot = int(((df_f["group"] == "G_gained") & (df_f["verdict_strict_N"] == "Unresolved_U")).sum())
    u_sum = int(df_u.loc[df_u["U_subcode"] != "TOTAL_U_FAMILIES", "disjoint_priority_families"].sum())
    assert u_sum == g_u_tot == 386
    # 6. No seq_only role disagreements across all 112 dual-role keys (107 G + 5 control)
    t_map = df_l.set_index(["species", "src_cid", "target_acc"])["target_seq_state"].to_dict()
    conflicts = sum(1 for _, r in df_l.iterrows() if (r["species"], r["src_cid"], r["ext_acc"]) in t_map and t_map[(r["species"], r["src_cid"], r["ext_acc"])] != r["ext_state"])
    assert conflicts == 0
    # 7. Strain mismatch rejections verified
    m = df_fn[df_fn["status"] == "MATCHED_VERIFIED"]
    bad1 = m[(m["species"] == "Vibrio_natriegens") & (m["target_strain"].astype(str).str.contains("16374") ^ m["ext_strain"].astype(str).str.contains("16374"))]
    bad2 = m[(m["species"] == "Corynebacterium_glutamicum") & (m["target_strain"].astype(str).str.contains("B253") | m["ext_strain"].astype(str).str.contains("B253"))]
    assert len(bad1) == 0 and len(bad2) == 0
    # 8. Strict S6 check (636 genomes, 628 NCBI v2 metadata, sampling weight sum = 5,335)
    assert len(df_s6) == 636 and df_s6["accession"].nunique() == 636
    assert int(df_s6["metadata_in_ncbi_v2"].sum()) == 628
    assert int(round(df_s6["ipw_weight"].sum())) == 5335


def test_12_dedup_order_invariance_on_real_table():
    loc_p = os.path.join(RES, "v9_2_external_same_strain_locus_verification.csv.gz")
    assert os.path.exists(loc_p)
    gl = pd.read_csv(loc_p, low_memory=False)
    gl = gl[gl["locus_role"] == "G_boundary"].copy()
    rng = np.random.default_rng(20261218)

    for st_col, ex_col in [("target_seq_state", "seq_exact_coord_match"), ("orig_state", "primary_exact_coord_match")]:
        strata = [
            gl,
            gl[gl[st_col] == "D"],
            gl[(gl[st_col] == "D") & (gl["missing_call_group"] == "one_missing")],
            gl[(gl[st_col] == "D") & (gl["missing_call_group"] == "multi_missing")],
            gl[(gl[st_col] == "D") & (gl["target_tech"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"]))],
        ]
        for sdf in strata:
            ref = ext.canonical_dedup_stratum(sdf, state_col_ext="ext_state", exact_col=ex_col)
            rev = ext.canonical_dedup_stratum(sdf.iloc[::-1], state_col_ext="ext_state", exact_col=ex_col)
            assert ref == rev
            for _ in range(25):
                perm = sdf.iloc[rng.permutation(len(sdf))] if len(sdf) > 1 else sdf
                assert ext.canonical_dedup_stratum(perm, state_col_ext="ext_state", exact_col=ex_col) == ref


def test_13_universe1_reconciled_zero_stale_and_identities():
    """Verify 100% reconciled Universe 1 table (282 rows, zero stale v9 fields, exact sub-identities)."""
    u1_p = os.path.join(RES, "v9_4_universe1_G_linked.csv")
    fam_p = os.path.join(RES, "v9_2_syntenic_idu_families_census4.csv.gz")
    assert os.path.exists(u1_p) and os.path.exists(fam_p)
    u1 = pd.read_csv(u1_p)
    fg = pd.read_csv(fam_p)
    fg = fg[fg["group"] == "G_gained"].set_index(["species", "src_cid"])
    assert len(u1) == 282
    assert ((u1["I"] + u1["D"] + u1["U"]) == u1["N_genomes"]).all()
    assert ((u1["D_new"] + u1["D_orig"]) == u1["D"]).all()
    assert ((u1["U_new"] + u1["U_orig"]) == u1["U"]).all()
    assert ((u1["I_any_copy"] + u1["D_any_copy"] + u1["U_any_copy"]) == u1["N_genomes"]).all()
    vc = u1["verdict_strict_N"].value_counts().to_dict()
    vc_any = u1["verdict_strict_N_any_copy"].value_counts().to_dict()
    assert (vc["Intact_supported"], vc["Refuted_by_D"], vc["Unresolved_U"]) == (4, 190, 88)
    assert (vc_any["Intact_supported"], vc_any["Refuted_by_D"], vc_any["Unresolved_U"]) == (11, 184, 87)
    # Cross-check ALL shared columns against primary family ledger -> 0 diffs!
    for col in ("I", "D", "U", "D_new", "D_orig", "U_new", "U_orig", "verdict_strict_N", "verdict_strict_N_any_copy"):
        expected = [fg.loc[(r["species"], r["src_cid"]), col] for _, r in u1.iterrows()]
        assert (u1[col].tolist() == expected), f"Stale mismatch in Universe 1 column {col}!"


def test_14_v9_4_context_occupancy95_D_defs_and_matched51():
    """Verify exact v9.4 panel-internal 2x2, outside-panel 0/26-3/8-15/16, mode D defs, role coverage, and matched-51 obs."""
    ctx = pd.read_csv(os.path.join(RES, "v9_4_comparator_context_counts.csv"))
    occ = pd.read_csv(os.path.join(RES, "v9_4_initial_occupancy_95_breakdown.csv"))
    ddef = pd.read_csv(os.path.join(RES, "v9_4_mode_D_definitions.csv")).set_index("mode")
    rk = pd.read_csv(os.path.join(RES, "v9_4_role_key_coverage.csv")).set_index("scope")
    m51 = pd.read_csv(os.path.join(RES, "v9_4_Nminus1_matched51_sensitivity.csv")).set_index(["sample", "min_each_side"])

    def gctx(s, g, v):
        r = ctx[(ctx["subset"] == s) & (ctx["grouper"] == g) & (ctx["additional_missing"] == v)].iloc[0]
        return int(r["D"]), int(r["pair_families"])

    assert gctx("inside_off_called", "left_after_pair", 0) == (0, 82)
    assert gctx("inside_off_called", "left_after_pair", 1) == (0, 29)
    assert gctx("inside_off_missing", "left_after_pair", 0) == (3, 3)
    assert gctx("inside_off_missing", "left_after_pair", 1) == (36, 36)
    assert gctx("outside", "several_initial", 0) == (0, 26)
    assert gctx("outside", "several_initial", 1) == (18, 24)
    assert gctx("outside_shared_4_pairs", "several_initial", 1) == (7, 12)
    assert gctx("outside_excl_any_internal_G_fams", "several_initial", 1) == (5, 9)

    oext = occ[(occ["unit"] == "pair_family") & (occ["scope"] == "outside")].set_index("occupancy_bin")
    assert (int(oext.loc["one", "D"]), int(oext.loc["one", "n"])) == (0, 26)
    assert (int(oext.loc["multiple_at_least_95", "D"]), int(oext.loc["multiple_at_least_95", "n"])) == (3, 8)
    assert (int(oext.loc["multiple_below_95", "D"]), int(oext.loc["multiple_below_95", "n"])) == (15, 16)

    assert (int(ddef.loc["stock_strict", "FS_or_stop_all"]), int(ddef.loc["stock_strict", "FS_or_stop_query_localized"]),
            int(ddef.loc["patched_strict", "FS_or_stop_all"]), int(ddef.loc["patched_strict", "other_D_only_missing_start_stop_or_del"])) == (117, 113, 0, 2)
    assert (int(rk.loc["ALL_COMBINED", "union_assemblies"]), int(rk.loc["G_gained", "dual_role_assemblies_with_shared_key"]),
            int(rk.loc["G_gained", "dual_role_unique_keys"]), int(rk.loc["Control_common_core", "dual_role_unique_keys"]),
            int(rk.loc["ALL_COMBINED", "seq_only_role_conflicts"])) == (33, 14, 107, 5, 0)
    assert abs(float(m51.loc[("same_51_unrestricted", 1), "mean_delta_D_pp"]) - 14.9933) < 0.01
    assert abs(float(m51.loc[("same_51_restricted", 1), "mean_delta_D_pp"]) - 3.8987) < 0.01
    assert int(m51.loc[("same_51_restricted", 1), "n_with_singleton_side"]) == 28


def test_15_frameshift_context_ledger():
    """Protect the two denominators, the archive subtype vocabulary and every family flag."""
    ctx = pd.read_csv(os.path.join(RES, "v9_4_comparator_context_counts.csv"))
    rows = ctx[(ctx["subset"] == "outside_shared_4_pairs_fs_only") &
               (ctx["grouper"] == "several_initial")].sort_values("additional_missing")
    got = rows[["additional_missing", "D", "pair_families"]].values.tolist()
    assert got == [[0, 0, 25], [1, 5, 9]], ("frameshift sensitivity", got)
    raw = pd.read_csv(os.path.join(RES, "v9_2_external_same_strain_locus_verification.csv.gz"), low_memory=False)
    raw = raw[(raw.locus_role == "G_boundary") & (raw.target_seq_state == "D")].copy()
    raw["is_fs"] = raw.target_seq_subcode.str.endswith("_confirmed_frameshift", na=False)
    assert len(raw) == 229 and raw.is_fs.sum() == 172
    raw["ends"] = [tuple(sorted([a, b])) for a, b in zip(raw.target_acc, raw.ext_acc)]
    expected = raw.groupby(["species", "src_cid", "ends"]).is_fs.any().to_dict()
    pairs = pd.read_csv(os.path.join(RES, "v9_4_comparator_context_200.csv"))
    import re
    actual = {(r.species, r.src_cid, tuple(sorted(re.findall(r"GCF_[0-9]+[.][0-9]+", r.pair_key)))): r.any_fs_subcode
              for r in pairs.itertuples()}
    assert len(actual) == len(pairs) == 200 and sum(actual.values()) == 157 and expected == actual


if __name__ == "__main__":
    tests = [
        test_01_adjacent_same_frame_hsps,
        test_02_overlapping_and_inframe_indel_hsps,
        test_03_true_frameshift_detection_and_overlap_flags,
        test_04_annotation_only_pseudo_never_calls_D,
        test_05_no_I_with_fixed_fs_contradiction,
        test_06_middle_of_contig_partial_not_gap,
        test_07_symmetric_edge_handling,
        test_08_short_peptide_6frame_0N_and_coords,
        test_09_anchor_tiers_and_stop_positions,
        test_10_verified_strain_equivalences_and_rejections,
        test_11_real_primary_and_s6_table_invariants,
        test_12_dedup_order_invariance_on_real_table,
        test_13_universe1_reconciled_zero_stale_and_identities,
        test_14_v9_4_context_occupancy95_D_defs_and_matched51,
        test_15_frameshift_context_ledger,
    ]
    print(f"Running {len(tests)} PanVis v9.4 Production Unit & Integration Tests (RES={RES})...")
    passed = 0
    for fn in tests:
        fn()
        passed += 1
        print(f"  [PASS] {fn.__name__}")
    assert passed == len(tests)
    print(f"ALL {passed}/{len(tests)} PANVIS v9.4 PRODUCTION TESTS PASSED (0 SKIPPED)!")
