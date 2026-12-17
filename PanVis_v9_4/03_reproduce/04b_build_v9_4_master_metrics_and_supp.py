#!/usr/bin/env python3
"""Derive manuscript statistics, metric provenance, the target flow and supplementary tables from archived records."""
import json
import os
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V94_ROOT = os.path.dirname(SCRIPT_DIR)
RES = os.path.join(V94_ROOT, "02_results")
LEG = os.path.join(RES, "legacy_inputs")
DES = os.path.join(V94_ROOT, "01_design")
SUPP = os.path.join(V94_ROOT, "04_manuscript", "supplementary")

os.makedirs(DES, exist_ok=True)
os.makedirs(SUPP, exist_ok=True)

CENSUS4 = [
    "Vibrio_natriegens",
    "Pseudomonas_E_putida",
    "Burkholderia_thailandensis",
    "Corynebacterium_glutamicum",
]
STRAT6 = [
    "Bacillus_subtilis",
    "Escherichia_coli",
    "Streptococcus_mutans",
    "Burkholderia_cenocepacia",
    "Vibrio_vulnificus",
    "Lactiplantibacillus_plantarum",
]


def rhu(num, den, places=1):
    if den == 0:
        return "NA"
    q = Decimal(10) ** (-places)
    val = (Decimal(str(num)) * Decimal(100) / Decimal(str(den))).quantize(q, rounding=ROUND_HALF_UP)
    return f"{val:.{places}f}"


def main():
    # 1. Load ALL real-data primary, comparator, and v9.4 reconciled ledgers
    df_fam = pd.read_csv(os.path.join(RES, "v9_2_syntenic_idu_families_census4.csv.gz"))
    df_inf = pd.read_csv(os.path.join(RES, "v9_2_influence_sensitivity_census4.csv"))
    df_mode = pd.read_csv(os.path.join(RES, "v9_2_mode_attribution_and_patch_only.csv"))
    df_sens = pd.read_csv(os.path.join(RES, "v9_2_mode_sensitivity_matrix.csv"))
    df_ubrk = pd.read_csv(os.path.join(RES, "v9_2_U_reason_breakdown.csv"))
    df_unm = pd.read_csv(os.path.join(RES, "v9_2_unmatched_families_audit.csv"))
    df_nm1 = pd.read_csv(os.path.join(RES, "v9_2_matched_Nminus1_comparison.csv"))
    df_nm1_sub = pd.read_csv(os.path.join(RES, "v9_2_Nminus1_entry_by_subcode.csv"))
    df_obs = pd.read_csv(os.path.join(RES, "v9_2_Nminus1_observability_diagnostic.csv"))
    df_baugh = pd.read_csv(os.path.join(RES, "v9_2_baugh2013_essentiality_crosswalk.csv"))
    df_dc = pd.read_csv(os.path.join(RES, "v9_2_from_v9_1_reconciliation_cells.csv"))
    df_df = pd.read_csv(os.path.join(RES, "v9_2_from_v9_1_reconciliation_families.csv"))

    df_fun = pd.read_csv(os.path.join(RES, "v9_2_external_same_strain_matching_funnel.csv"), keep_default_na=True)
    df_loc = pd.read_csv(os.path.join(RES, "v9_2_external_same_strain_locus_verification.csv.gz"), low_memory=False)
    df_pp = pd.read_csv(os.path.join(RES, "v9_2_external_per_pair_summary.csv"))
    df_esum = pd.read_csv(os.path.join(RES, "v9_2_external_summary_and_sensitivity.csv"))
    df_rec = pd.read_csv(os.path.join(RES, "v9_2_recurrence_and_comparator_context.csv"))
    df_moca = pd.read_csv(os.path.join(RES, "v9_2_missing_outside_compared_assemblies.csv"))
    df_oi = pd.read_csv(os.path.join(RES, "v9_2_dedup_order_invariance.csv"))
    df_loa = pd.read_csv(os.path.join(RES, "v9_2_both_roles_leave_one_assembly_out.csv"))
    df_lol = pd.read_csv(os.path.join(RES, "v9_2_leave_one_lineage_out.csv"))
    df_pcc = pd.read_csv(os.path.join(RES, "v9_2_patch_comparator_coverage.csv"))
    df_rdis = pd.read_csv(os.path.join(RES, "v9_2_role_disagreements_primary_vs_seq_only.csv"))

    # v9.4 freshly computed real-ledger reconciliation & context tables (from 03b)
    df_ctx200 = pd.read_csv(os.path.join(RES, "v9_4_comparator_context_200.csv"))
    df_ctx = pd.read_csv(os.path.join(RES, "v9_4_comparator_context_counts.csv"))
    df_occ95 = pd.read_csv(os.path.join(RES, "v9_4_initial_occupancy_95_breakdown.csv"))
    df_ddef = pd.read_csv(os.path.join(RES, "v9_4_mode_D_definitions.csv"))
    df_m51 = pd.read_csv(os.path.join(RES, "v9_4_Nminus1_matched51_sensitivity.csv"))
    df_rk = pd.read_csv(os.path.join(RES, "v9_4_role_key_coverage.csv"))
    df_u1_g = pd.read_csv(os.path.join(RES, "v9_4_universe1_G_linked.csv"))

    # Staged self-contained legacy summary tables
    df_u2 = pd.read_csv(os.path.join(LEG, "v9_universe2_whole_pangenome_core_transitions.csv"))
    df_u1 = pd.read_csv(os.path.join(LEG, "v9_universe1_pankb_unfolded_core_transitions.csv"))
    df_u1_197 = pd.read_csv(os.path.join(LEG, "v9_universe1_197_gains_linkage.csv"))
    df_u1_npz = pd.read_csv(os.path.join(LEG, "v9_universe1_npz_vs_census_audit.csv"))
    df_paired = pd.read_csv(os.path.join(LEG, "v8_five_pipeline_paired_locus_ledger.csv.gz"))
    df_gb_t1 = pd.read_csv(os.path.join(LEG, "Table_1_DNA_Classification_Census.csv"))
    df_gb_t2 = pd.read_csv(os.path.join(LEG, "Table_2_Six_Pipeline_Comparison.csv"))
    with open(os.path.join(LEG, "Table_3_Disrupted_Genes_Summary.json"), encoding="utf-8") as f:
        gb_t3 = json.load(f)
    df_gb_t4 = pd.read_csv(os.path.join(LEG, "Table_4_Native_Essentiality_Stage1_and_Stage2.csv"))
    df_gb_t5 = pd.read_csv(os.path.join(LEG, "Table_5_QC_Filter_and_Pipeline_Benchmark.csv"))
    with open(os.path.join(LEG, "v8_2_master_verified_summary.json"), encoding="utf-8") as f:
        v82_master = json.load(f)
    with open(os.path.join(LEG, "v8_panaroo_strict_vs_patched_audit.json"), encoding="utf-8") as f:
        aud_patch = json.load(f)
    df_yeast = pd.read_csv(os.path.join(LEG, "v4_scerevisiae_1011_quality_metadata.csv.gz"))
    df_s6 = pd.read_csv(os.path.join(LEG, "Supplementary_Table_S6_PanKB_636_Genomes_source.csv"))

    # 2. Verify exact 636-genome S6 manifest AND exact 5,335 eligible clean RefSeq population!
    assert len(df_s6) == 636 and df_s6["accession"].nunique() == 636, f"S6 mismatch: {len(df_s6)}"
    assert int(df_s6["metadata_in_ncbi_v2"].sum()) == 628, "Expected 628 with NCBI v2 metadata + 8 missing"
    pop_t1 = int(round(df_gb_t1[df_gb_t1["species"] != "Neurospora crassa"]["species_N_clean"].sum()))
    pop_s6 = int(round(df_s6["ipw_weight"].sum()))
    assert pop_t1 == 5335 and pop_s6 == 5335, f"Eligible 10-species population mismatch: Table1={pop_t1}, S6={pop_s6}"
    n_tech_recorded = int((df_s6["tech_for_grouping"] != "Unknown/Missing").sum())
    n_tech_unk_in_v2 = int((df_s6["metadata_in_ncbi_v2"] & (df_s6["tech_for_grouping"] == "Unknown/Missing")).sum())
    assert n_tech_recorded == 618 and n_tech_unk_in_v2 == 10

    # 3. Curated verified gene examples (S5 — careful, honest wording for pgsA/group_388 with NA comparator!)
    g_loc = df_loc[df_loc["locus_role"] == "G_boundary"].copy()
    c_loc = df_loc[df_loc["locus_role"] == "Common_control"].copy()
    example_specs = [
        ("Vibrio_natriegens", "group_4527", None, "Short-peptide intact ORF recovery (15 aa; no external comparison; retained in patched strict)"),
        ("Pseudomonas_E_putida", "ampC", "GCF_900455645.1", "PacBio-only frameshift (q_junc=209; one-missing family) -> intact in Tier-A independent hybrid ATCC 12633"),
        ("Burkholderia_thailandensis", "lnt", "GCF_003568605.1", "Hybrid-assembly candidate essential gene frameshift (q_junc=458; one-missing family) -> intact in outside-panel Tier-A E264"),
        ("Vibrio_natriegens", "dnaE", "GCF_000438785.2", "Illumina assembly gap in DSM 759 (one-missing family) -> intact in verified ATCC 14048 Complete Genome (Tier B)"),
        ("Pseudomonas_E_putida", "lapG", "GCF_900455645.1", "Multi-missing family: internal stop at query aa 90 repeated across three ATCC 12633 type-strain assemblies (1 Tier A + 2 Tier B directions)"),
        ("Burkholderia_thailandensis", "radC", "GCF_000567905.1", "Multi-missing family (<95% initial occupancy): frameshift junction summary (q_junc=202; identical gap signature) repeated in outside-panel H0587 assembly (Tier B)"),
        ("Vibrio_natriegens", "group_7089", "GCF_000438785.2", "Multi-missing family (<95% initial occupancy): internal stop at query aa 79 repeated across verified ATCC 14048/DSM 759 assemblies (Tier B)"),
        ("Corynebacterium_glutamicum", "group_4541", "GCF_000011325.1", "Multi-missing family: internal stop at query aa 143 repeated across ATCC 13032 / DSM 20300 assemblies (Tier B)"),
        ("Vibrio_natriegens", "rpoS", "GCF_000417905.1", "Discordant pair: internal stop at query aa 71 in two assemblies disagrees with intact comparator GCF_035621455.1; cause undetermined without raw reads"),
        ("Burkholderia_thailandensis", "pgsA", None, "Residual patched-strict D (1 of 2; no comparator available, NA): primary assessment records overlapping internal-partial PGAP feature with start=True, stop=False, consistent with Panaroo validator lacking a terminal-stop check"),
        ("Burkholderia_thailandensis", "group_388", None, "Residual patched-strict D (2 of 2; no comparator available, NA): primary assessment records overlapping internal-partial PGAP feature with start=True, stop=False, consistent with Panaroo validator lacking a terminal-stop check"),
        ("Burkholderia_thailandensis", "group_5366", "GCF_001718295.1", "Resolved v9.1 contradiction: offset alternate-frame intact PGAP CDS overlapping frameshifted tblastn hit -> U_conflicting_cds_vs_alignment in primary, D in seq_only"),
    ]
    ex_rows = []
    for sp, sc, tacc, note in example_specs:
        frow = df_fam[(df_fam["species"] == sp) & (df_fam["src_cid"] == sc)].iloc[0]
        lrow = None
        if tacc is not None:
            lsub = g_loc[(g_loc["species"] == sp) & (g_loc["src_cid"] == sc) & (g_loc["target_acc"] == tacc)]
            if len(lsub):
                lrow = lsub.iloc[0]
        ex_rows.append({
            "species": sp, "src_cid": sc, "annotation": frow["annotation"],
            "off_n_missing": int(frow["off_n_missing"]),
            "off_to_def_occ": f"{int(frow['off_n_present'])}/{int(frow['N_genomes'])} -> {int(frow['def_n_present'])}/{int(frow['N_genomes'])}",
            "in_stock_strict_G": bool(frow["in_stock_strict_G"]),
            "in_patched_strict_G": bool(frow["in_patched_strict_G"]),
            "primary_family_verdict": frow["verdict_strict_N"],
            "target_acc": tacc if tacc is not None else "",
            "target_tech": lrow["target_tech"] if lrow is not None else "",
            "target_strain": lrow["target_strain"] if lrow is not None else "",
            "ext_acc": lrow["ext_acc"] if lrow is not None else "",
            "ext_strain": lrow["ext_strain"] if lrow is not None else "",
            "ext_in_cohort": bool(lrow["ext_in_cohort"]) if lrow is not None else np.nan,
            "sra_provenance_tier": lrow["sra_provenance_tier"] if lrow is not None else "",
            "orig_subcode": lrow["orig_subcode"] if lrow is not None else "",
            "target_seq_subcode": lrow["target_seq_subcode"] if lrow is not None else "",
            "ext_subcode": lrow["ext_subcode"] if lrow is not None else "",
            "seq_exact_coord_match": bool(lrow["seq_exact_coord_match"]) if lrow is not None else np.nan,
            "interpretation_note": note,
        })
    df_ex = pd.DataFrame(ex_rows)
    df_ex.to_csv(os.path.join(RES, "v9_4_external_verified_examples.csv"), index=False)

    # 4. Compute ALL dynamic aggregates for master JSON & 42-metric traceability
    g_f = df_fam[df_fam["group"] == "G_gained"].copy()
    c_f = df_fam[df_fam["group"] == "Common"].copy()
    non_i_g = g_f[g_f["verdict_strict_N"] != "Intact_supported"]
    total_G_cells = int(g_f["N_genomes"].sum())
    assert total_G_cells == 64752, f"Expected 64,752 family-assembly cells, got {total_G_cells}"

    u2_c4_def = df_u2[(df_u2["species"].isin(CENSUS4)) & (df_u2["contrast"] == "off_vs_default") & (df_u2["threshold"] == "strict_100pct")]
    m_def_tot = int(u2_c4_def["M_unambiguous"].sum())
    n_unm_def = int((df_unm["contrast"] == "off_vs_default").sum())
    n_comp_tot = m_def_tot + n_unm_def
    mc4 = df_mode[df_mode["scope"] == "common_4mode_M"].groupby("mode")[["M_matched", "G_total", "G_I", "G_D", "G_U"]].sum()
    ddef_idx = df_ddef.set_index("mode")

    # Paired 10-species cells (100% self-contained from legacy_inputs/v8_five_pipeline_paired_locus_ledger.csv.gz)
    df_pcm = df_paired[df_paired["in_common_mapped"] == True].copy()
    p_off_df = df_pcm[df_pcm["mode"] == "off"][["species", "accession", "pankb_gene", "pankb_class_resolved", "panaroo_present"]].rename(columns={"panaroo_present": "off_pres"})
    p_def_df = df_pcm[df_pcm["mode"] == "def"][["species", "accession", "pankb_gene", "panaroo_present"]].rename(columns={"panaroo_present": "def_pres"})
    p_m = p_off_df.merge(p_def_df, on=["species", "accession", "pankb_gene"], how="inner")
    paired_tot = int(len(p_m))
    p_gain = p_m[(~p_m["off_pres"]) & (p_m["def_pres"])]
    p_loss = p_m[(p_m["off_pres"]) & (~p_m["def_pres"])]
    p_gain_c3 = int((p_gain["pankb_class_resolved"] == "3_PSEUDO_OR_FRAMESHIFT").sum())
    p_gain_c4 = int((p_gain["pankb_class_resolved"] == "4_ASSEMBLY_GAP_OR_CONTIG_BREAK").sum())

    # Legacy Class 3 annotation-only breakdown (distinguishing legacy Class 3 from v9.4 D!)
    c3_ev_off = v82_master["class3_homopolymer_tech_recurrence_forensics"]["panaroo_off_class3"]["evidence_tier_counts"]
    c3_ev_pk = v82_master["class3_homopolymer_tech_recurrence_forensics"]["pankb_class3"]["evidence_tier_counts"]
    c3_off_ann_only = int(c3_ev_off["pgap_pseudogene_annotation_only"])
    c3_off_align = int(c3_ev_off["alignment_confirmed_disruption"])
    c3_pankb_ann_only = int(c3_ev_pk["pgap_pseudogene_annotation_only"])
    assert c3_off_ann_only == 2257 and c3_off_align == 5824 and c3_pankb_ann_only == 265

    # Stage-1 vs Stage-2 essentiality denominators
    t4_bac = df_gb_t4[df_gb_t4["species"] != "Neurospora crassa"]
    s1_ess_den = int(t4_bac["n_ess_s1_resolved"].sum())
    s1_non_den = int(t4_bac["n_non_s1_resolved"].sum())
    s2_ess_den = int(t4_bac["n_ess_loci"].sum())
    s2_non_den = int(t4_bac["n_non_loci"].sum())
    assert (s1_ess_den, s1_non_den, s2_ess_den, s2_non_den) == (698, 7912, 800, 9352)

    # Exact N-1 matched stats & matched-51 observability
    nm_all = df_nm1[(df_nm1["species"] == "ALL_4_SPECIES") & (df_nm1["sensitivity_slice"] == "all_matched_Nminus1")].set_index("outcome_in_default")
    nm_noov = df_nm1[(df_nm1["species"] == "ALL_4_SPECIES") & (df_nm1["sensitivity_slice"] == "excl_pgap_overlap_intact")].set_index("outcome_in_default")
    m51_idx = df_m51.set_index(["sample", "min_each_side"])

    # Exact yeast metrics
    y_top5_eps = df_yeast[df_yeast["trimmed_eps_5pct"] == True]
    y_top5_dex = df_yeast[df_yeast["trimmed_dex_k3_5pct"] == True]
    y_clades = {}
    for label, pattern in [("Alpechin", "2. Alpechin"), ("Mexican_agave", "9. Mexican agave"),
                           ("Taiwanese", "17. Taiwanese"), ("CHNI", "16. CHNI")]:
        y_clades[label] = {
            "total": int(df_yeast["Clades"].astype(str).str.contains(pattern, regex=False, na=False).sum()),
            "eps_removed": int(y_top5_eps["Clades"].astype(str).str.contains(pattern, regex=False, na=False).sum()),
            "dex_removed": int(y_top5_dex["Clades"].astype(str).str.contains(pattern, regex=False, na=False).sum()),
        }
    y_pl = df_yeast["Ploidy"].astype(str).value_counts().to_dict()
    y_hap_tot = int(y_pl.get("1", 0))
    y_nonhap_tot = int(sum(v for k, v in y_pl.items() if k in ("2", "3", "4", "5")))
    y_unk_pl = int(len(df_yeast) - y_hap_tot - y_nonhap_tot)
    y_hap_trim = int((y_top5_eps["Ploidy"].astype(str) == "1").sum())
    y_nonhap_trim = int(y_top5_eps["Ploidy"].astype(str).isin(["2", "3", "4", "5"]).sum())
    cov_trim = df_yeast.loc[df_yeast["trimmed_eps_5pct"] == True, "Mean coverage"].dropna()
    cov_ret = df_yeast.loc[df_yeast["trimmed_eps_5pct"] == False, "Mean coverage"].dropna()
    _, y_cov_p = mannwhitneyu(cov_trim, cov_ret, alternative="two-sided")

    # Legacy platform & HP metrics
    po_c3 = gb_t3["panaroo_off_class3"]
    by_tech = po_c3["by_tech"]
    named4 = ["ONT-only", "PacBio-only", "Hybrid (Illumina + Long-read)", "Illumina-only"]
    hp_loc = po_c3["homopolymer_vs_control_localized_only"]
    hp_fs_s = hp_loc["Frameshift_verified_junction"]
    hp_is_s = hp_loc["InternalStop_exact_stop"]
    hp_fsc_s = hp_loc["Frameshift_stop_coord_only"]

    # Helper lookups for v9.4 context & occupancy
    def get_rec(ep, grp):
        return df_rec[(df_rec["eval_path"] == ep) & (df_rec["group"] == grp)].iloc[0]

    def get_ctx(sub, grp, val):
        return df_ctx[(df_ctx["subset"] == sub) & (df_ctx["grouper"] == grp) & (df_ctx["additional_missing"] == val)].iloc[0]

    def get_occ(unit, b, scope):
        return df_occ95[(df_occ95["unit"] == unit) & (df_occ95["occupancy_bin"] == b) & (df_occ95["scope"] == scope)].iloc[0]

    rk_idx = df_rk.set_index("scope")

    # 5. Build 42-Metric Dynamic Traceability Table (S7 — ALL sourced cleanly inside PanVis_v9_4_work!)
    trace = []
    def add_tr(tid, desc, num, den, fmt, src):
        val = rhu(int(num), int(den), 1) + "%" if fmt == "pct1" else (rhu(int(num), int(den), 2) + "%" if fmt == "pct2" else str(int(num)))
        trace.append({"metric_id": tid, "description": desc, "numerator": int(num), "denominator": int(den), "formatted": val, "source_table": src})

    add_tr("T01", "10-species eligible clean RefSeq PanKB population (sampled 636 / 5,335)", len(df_s6), pop_s6, "pct1", "Supplementary_Table_S6_PanKB_636_Genomes.csv")
    add_tr("T02", "4-species 1:1 matched off-vs-default families (M_def / total components)", m_def_tot, n_comp_tot, "pct1", "legacy_inputs/v9_universe2_whole_pangenome_core_transitions.csv")
    add_tr("T03", "4-species strict 4-mode common matched intersection (M_common / M_def)", mc4.loc["default", "M_matched"], m_def_tot, "pct2", "v9_2_mode_attribution_and_patch_only.csv")
    add_tr("T04", "Default strict-core additions G / destination strict core (C+G); 64,752 cells", len(g_f), len(g_f) + len(c_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T05", "Default G relative to off core (G/C)", len(g_f), len(c_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T06", "Default G intact in all species assemblies (primary)", (g_f["verdict_strict_N"] == "Intact_supported").sum(), len(g_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T07", "Default G with >=1 sequence-confirmed disruption D (primary)", (g_f["verdict_strict_N"] == "Refuted_by_D").sum(), len(g_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T08", "Default G unresolved U (D=0, U>=1; primary)", (g_f["verdict_strict_N"] == "Unresolved_U").sum(), len(g_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T09", "Default G with one missing call in off (off = N-1)", (g_f["off_n_missing"] == 1).sum(), len(g_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T10", "Default G with >=2 missing calls in off (off <= N-2)", (g_f["off_n_missing"] >= 2).sum(), len(g_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T11", "Default G any-copy intact sensitivity", (g_f["verdict_strict_N_any_copy"] == "Intact_supported").sum(), len(g_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T12", "Default G strict-edge-U intact sensitivity", (g_f["verdict_strict_N_strict_edge_U"] == "Intact_supported").sum(), len(g_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T13", "Default G strict-bracketing-flanks intact sensitivity", (g_f["verdict_strict_N_strict_bracketing"] == "Intact_supported").sum(), len(g_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T14", "Common core C intact (primary, D=0; pre-existing annotation path)", (c_f["verdict_strict_N"] == "Intact_supported").sum(), len(c_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T15", "Non-intact G (n=1,229) failing exclusively in newly refound cells", (non_i_g["fail_origin_strict_N"] == "newly_gained_only").sum(), len(non_i_g), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T16", "All default G (n=1,272) with all-evidence I >= N-1 (non-intact subset: 881/1,229)", g_f["I_ge_Nm1_all"].sum(), len(g_f), "pct1", "v9_2_syntenic_idu_families_census4.csv.gz")
    add_tr("T17", "Mode switch (default -> stock strict) D reduction on M_common (843 -> 119)", mc4.loc["default", "G_D"] - mc4.loc["stock_strict", "G_D"], mc4.loc["default", "G_D"], "pct1", "v9_2_mode_attribution_and_patch_only.csv")
    add_tr("T18", "Patch only (stock -> patched strict) D reduction on M_common (119 -> 2)", mc4.loc["stock_strict", "G_D"] - mc4.loc["patched_strict", "G_D"], mc4.loc["stock_strict", "G_D"], "pct1", "v9_2_mode_attribution_and_patch_only.csv")
    add_tr("T19", "Patch elimination of ALL frameshift/internal-stop D families (117 -> 0)", ddef_idx.loc["stock_strict", "FS_or_stop_all"] - ddef_idx.loc["patched_strict", "FS_or_stop_all"], ddef_idx.loc["stock_strict", "FS_or_stop_all"], "pct1", "v9_4_mode_D_definitions.csv")
    add_tr("T20", "Patch elimination of query-localized FS/internal-stop D subset (113 -> 0; +4 CDS-only)", ddef_idx.loc["stock_strict", "FS_or_stop_query_localized"] - ddef_idx.loc["patched_strict", "FS_or_stop_query_localized"], ddef_idx.loc["stock_strict", "FS_or_stop_query_localized"], "pct1", "v9_4_mode_D_definitions.csv")
    add_tr("T21", "Patch I retention (patched strict I / stock strict I)", mc4.loc["patched_strict", "G_I"], mc4.loc["stock_strict", "G_I"], "pct1", "v9_2_mode_attribution_and_patch_only.csv")
    add_tr("T22", "Patched strict remaining unresolved U share", mc4.loc["patched_strict", "G_U"], mc4.loc["patched_strict", "G_total"], "pct1", "v9_2_mode_attribution_and_patch_only.csv")
    add_tr("T23", "Matched N-1 (n=2,037): Entered G D share", nm_all.loc["Entered_strict_core_G", "D"], nm_all.loc["Entered_strict_core_G", "n_families"], "pct1", "v9_2_matched_Nminus1_comparison.csv")
    add_tr("T24", "Matched N-1 (n=2,037): Remained N-1 D share", nm_all.loc["Remained_N_minus_1", "D"], nm_all.loc["Remained_N_minus_1", "n_families"], "pct1", "v9_2_matched_Nminus1_comparison.csv")
    add_tr("T25", "Matched N-1 (excl. PGAP overlap): Entered G vs Remained N-1 I share (0.96% vs 0.99%)", nm_noov.loc["Entered_strict_core_G", "I"], nm_noov.loc["Entered_strict_core_G", "n_families"], "pct2", "v9_2_matched_Nminus1_comparison.csv")
    add_tr("T26", "Symmetric seq_only Common Core controls ext_I (0 ext_D; target 840/840 I)", (c_loc["ext_state"] == "I").sum(), len(c_loc), "pct1", "v9_2_external_same_strain_locus_verification.csv.gz")
    add_tr("T27", "Dual-role internal consistency: keys observed in both roles (107 G + 5 ctrl = 112; 0 conflicts)", rk_idx.loc["ALL_COMBINED", "dual_role_unique_keys"] - rk_idx.loc["ALL_COMBINED", "seq_only_role_conflicts"], rk_idx.loc["ALL_COMBINED", "dual_role_unique_keys"], "pct1", "v9_4_role_key_coverage.csv")
    r_s_all = get_rec("seq_only_symmetric", "all")
    r_s_1 = get_rec("seq_only_symmetric", "all | one_missing")
    r_s_m = get_rec("seq_only_symmetric", "all | multi_missing")
    add_tr("T28", "Symmetric seq_only target D -> comparator D (all 229 directed; 86 matching coord summaries)", r_s_all["dir_ext_D"], r_s_all["n_directed"], "pct1", "v9_2_recurrence_and_comparator_context.csv")
    add_tr("T29", "Symmetric seq_only target D -> comparator D: one-missing families (off = N-1)", r_s_1["dir_ext_D"], r_s_1["n_directed"], "pct1", "v9_2_recurrence_and_comparator_context.csv")
    add_tr("T30", "Symmetric seq_only target D -> comparator D: multi-missing families (off <= N-2)", r_s_m["dir_ext_D"], r_s_m["n_directed"], "pct1", "v9_2_recurrence_and_comparator_context.csv")
    o1 = get_occ("pair_family", "one", "outside")
    o23 = get_occ("pair_family", "multiple_at_least_95", "outside")
    o4 = get_occ("pair_family", "multiple_below_95", "outside")
    od4 = get_occ("directed", "multiple_below_95", "all")
    add_tr("T31", "Outside-panel (B. thailandensis, N-1 remaining): 1 missing D->D", o1["D"], o1["n"], "pct1", "v9_4_initial_occupancy_95_breakdown.csv")
    add_tr("T32", "Outside-panel (B. thailandensis, N-1 remaining): 2-3 missing (>=95% off) D->D (0 Tier A)", o23["D"], o23["n"], "pct1", "v9_4_initial_occupancy_95_breakdown.csv")
    add_tr("T33", "Outside-panel (B. thailandensis, N-1 remaining): >=4 missing (<95% off) D->D", o4["D"], o4["n"], "pct1", "v9_4_initial_occupancy_95_breakdown.csv")
    add_tr("T34", "Share of all 86 repeated directed disruptions from families with <95% initial off occupancy", od4["D"], r_s_m["dir_ext_D"], "pct1", "v9_4_initial_occupancy_95_breakdown.csv")
    ic0 = get_ctx("inside_off_called", "left_after_pair", 0)
    ic1 = get_ctx("inside_off_called", "left_after_pair", 1)
    im0 = get_ctx("inside_off_missing", "left_after_pair", 0)
    im1 = get_ctx("inside_off_missing", "left_after_pair", 1)
    add_tr("T35", "Within-panel (N-2 remaining), comparator present in off: combined D->D (0/82 + 0/29)", ic0["D"] + ic1["D"], ic0["pair_families"] + ic1["pair_families"], "pct1", "v9_4_comparator_context_counts.csv")
    add_tr("T36", "Within-panel (N-2 remaining), comparator missing in off: combined D->D (3/3 + 36/36)", im0["D"] + im1["D"], im0["pair_families"] + im1["pair_families"], "pct1", "v9_4_comparator_context_counts.csv")
    os4 = get_ctx("outside_shared_4_pairs", "several_initial", 1)
    oex = get_ctx("outside_excl_any_internal_G_fams", "several_initial", 1)
    add_tr("T37", "Outside-panel sensitivity: shared 4 pairs multi-missing D->D (single-missing 0/26)", os4["D"], os4["pair_families"], "pct1", "v9_4_comparator_context_counts.csv")
    add_tr("T38", "Outside-panel sensitivity: excl. all internal G families multi-missing D->D (all Tier B)", oex["D"], oex["pair_families"], "pct1", "v9_4_comparator_context_counts.csv")
    add_tr("T39", "Reconciled Universe 1 (n=282): any-copy intact / D / U (11 / 184 / 87; main 4/190/88)", (df_u1_g["verdict_strict_N_any_copy"] == "Refuted_by_D").sum(), len(df_u1_g), "pct1", "v9_4_universe1_G_linked.csv")
    add_tr("T40", "Baugh 2013 candidate essential tags (406) entering default G", (df_baugh["group"] == "G_gained").sum(), len(df_baugh), "pct1", "v9_2_baugh2013_essentiality_crosswalk.csv")
    add_tr("T41", "Paired 10-species PanKB cells off->default gained from Class 3 + Class 4 (self-contained ledger)", p_gain_c3 + p_gain_c4, len(p_gain), "pct1", "legacy_inputs/v8_five_pipeline_paired_locus_ledger.csv.gz")
    add_tr("T42", "Reconciled S6 10-species genome manifest with NCBI Datasets v2 metadata (618 tech + 10 unk)", df_s6["metadata_in_ncbi_v2"].sum(), len(df_s6), "pct1", "Supplementary_Table_S6_PanKB_636_Genomes.csv")

    df_trace = pd.DataFrame(trace)
    df_trace.to_csv(os.path.join(RES, "v9_4_raw_source_traceability.csv"), index=False)

    # 6. Master Target Flow TSV
    n_strat6_g = int(df_u2[(df_u2["species"].isin(STRAT6)) & (df_u2["contrast"] == "off_vs_default") & (df_u2["threshold"] == "strict_100pct")]["gained_G"].sum())
    flow_rows = [
        ("L0", "Eligible clean RefSeq genomes across 10 PanKB species (sampling frame)", pop_s6, "Sum of Table 1 species_N_clean and S6 ipw_weight = 5,335"),
        ("L0", "Sampled RefSeq assemblies in 10 bacterial study panels (S6 reconciled)", len(df_s6), "628 with NCBI v2 metadata (618 tech recorded + 10 unknown) + 8 missing metadata; 4 complete panels (196) + 6 stratified (440)"),
        ("L1", "4 fully sampled panels: total Panaroo off-default connected components", n_comp_tot, "V. natriegens (22), P. putida (37), B. thailandensis (60), C. glutamicum (77)"),
        ("L1", "4 panels: 1:1 matched off-vs-default families (M_def) / 4-mode intersection (M_common)", int(mc4.loc["default", "M_matched"]), f"M_def={m_def_tot:,}, M_common={int(mc4.loc['default','M_matched']):,}; {total_G_cells:,} family-assembly cells evaluated for default G"),
        ("L2", "4 panels: Common strict core (C, off=N & def=N)", len(c_f), f"{int((c_f['verdict_strict_N']=='Intact_supported').sum())} I / 0 D / {int((c_f['verdict_strict_N']=='Unresolved_U').sum())} U (pre-existing annotation path)"),
        ("L2", "4 panels: Default refinding additions G (off<N & def=N; L=0)", len(g_f), f"{int((g_f['verdict_strict_N']=='Intact_supported').sum())} I / {int((g_f['verdict_strict_N']=='Refuted_by_D').sum())} D / {int((g_f['verdict_strict_N']=='Unresolved_U').sum())} U ({int((g_f['off_n_missing']==1).sum())} one-missing, {int((g_f['off_n_missing']>=2).sum())} multi-missing)"),
        ("L2", "4 panels: Stock strict G (nested inside default G on M_common)", int(mc4.loc["stock_strict", "G_total"]), f"{int(mc4.loc['stock_strict','G_I'])} I / {int(mc4.loc['stock_strict','G_D'])} D (117 FS/stop [113 query-loc., 4 CDS-only] + 2 terminal-stop) / {int(mc4.loc['stock_strict','G_U'])} U"),
        ("L2", "4 panels: Patched strict G (nested inside stock strict G)", int(mc4.loc["patched_strict", "G_total"]), f"{int(mc4.loc['patched_strict','G_I'])} I / {int(mc4.loc['patched_strict','G_D'])} D (0 FS/stop; 2 terminal-stop truncations pgsA & group_388) / {int(mc4.loc['patched_strict','G_U'])} U"),
        ("L3", "Verified same-strain directed comparisons (symmetric seq_only)", len(df_pp), f"21 unordered pairs, 19 comparators, 12 lineages, 33 union assemblies (14 dual-role, 107 G + 5 ctrl = 112 dual-role keys, 0 conflicts); 8 Tier A, 20 Tier B, 6 outside-panel (B. thailandensis)"),
        ("L4", "Canonical target-D pair-families (n=200): within-panel (150, N-2) vs outside-panel (50, N-1)", len(df_ctx200), "Within-panel: comp called in off 0/82 & 0/29 vs missing in off 3/3 & 36/36; Outside-panel: 1 missing 0/26, 2-3 missing (>=95%) 3/8, >=4 missing (<95%) 15/16"),
    ]
    pd.DataFrame(flow_rows, columns=["level", "stage", "count", "notes"]).to_csv(os.path.join(DES, "v9_4_target_flow.tsv"), sep="\t", index=False)

    # 7. Assemble Single-Source Master JSON (read by 05 figures and 06 manuscript!)
    p4_g_i = int((g_f["verdict_strict_N"] == "Intact_supported").sum())
    p4_g_d = int((g_f["verdict_strict_N"] == "Refuted_by_D").sum())
    p4_g_u = int((g_f["verdict_strict_N"] == "Unresolved_U").sum())
    master = {
        "census4": {},
        "pooled4": {
            "N": int(g_f.groupby("species")["N_genomes"].first().sum()),
            "total_G_cells": total_G_cells,
            "n_comp_total": n_comp_tot,
            "M_def": m_def_tot,
            "M_common4": int(mc4.loc["default", "M_matched"]),
            "C": len(c_f),
            "C_I": int((c_f["verdict_strict_N"] == "Intact_supported").sum()),
            "C_D": int((c_f["verdict_strict_N"] == "Refuted_by_D").sum()),
            "C_U": int((c_f["verdict_strict_N"] == "Unresolved_U").sum()),
            "C_I_strict_edge": int((c_f["verdict_strict_N_strict_edge_U"] == "Intact_supported").sum()),
            "C_U_strict_edge": int((c_f["verdict_strict_N_strict_edge_U"] == "Unresolved_U").sum()),
            "G": len(g_f),
            "G_non_intact": len(non_i_g),
            "G_one_missing": int((g_f["off_n_missing"] == 1).sum()),
            "G_multi_missing": int((g_f["off_n_missing"] >= 2).sum()),
            "G_one_missing_D": int(((g_f["off_n_missing"] == 1) & (g_f["verdict_strict_N"] == "Refuted_by_D")).sum()),
            "G_multi_missing_D": int(((g_f["off_n_missing"] >= 2) & (g_f["verdict_strict_N"] == "Refuted_by_D")).sum()),
            "G_I": p4_g_i, "G_D": p4_g_d, "G_U": p4_g_u,
            "G_I_any": int((g_f["verdict_strict_N_any_copy"] == "Intact_supported").sum()),
            "G_D_any": int((g_f["verdict_strict_N_any_copy"] == "Refuted_by_D").sum()),
            "G_I_strict_edge": int((g_f["verdict_strict_N_strict_edge_U"] == "Intact_supported").sum()),
            "G_I_anchored_all": int((g_f["verdict_strict_N_anchored_all"] == "Intact_supported").sum()),
            "G_I_anchored_new": int((g_f["verdict_strict_N_anchored_new_only"] == "Intact_supported").sum()),
            "G_I_two_plus_flanks": int((g_f["verdict_strict_N_two_plus_flanks"] == "Intact_supported").sum()),
            "G_I_strict_bracketing": int((g_f["verdict_strict_N_strict_bracketing"] == "Intact_supported").sum()),
            "G_D_strict_bracketing": int((g_f["verdict_strict_N_strict_bracketing"] == "Refuted_by_D").sum()),
            "G_D_fs_or_stop_all": int(ddef_idx.loc["default", "FS_or_stop_all"]),
            "G_D_qcoord_only": int(ddef_idx.loc["default", "FS_or_stop_query_localized"]),
            "G_I_ge_Nm1_all": int(g_f["I_ge_Nm1_all"].sum()),
            "G_I_ge_Nm1_ann_only": int(g_f["I_ge_Nm1_annotated_only"].sum()),
            "G_I_ge_Nm1_ann_ov": int(g_f["I_ge_Nm1_annotated_or_overlap"].sum()),
            "G_non_intact_I_ge_Nm1_all": int(non_i_g["I_ge_Nm1_all"].sum()),
            "G_non_intact_I_ge_Nm1_ann_only": int(non_i_g["I_ge_Nm1_annotated_only"].sum()),
            "G_non_intact_I_ge_Nm1_ann_ov": int(non_i_g["I_ge_Nm1_annotated_or_overlap"].sum()),
            "G_fail_new_only": int((non_i_g["fail_origin_strict_N"] == "newly_gained_only").sum()),
            "G_fail_orig_only": int((non_i_g["fail_origin_strict_N"] == "orig_present_only").sum()),
            "G_fail_both": int((non_i_g["fail_origin_strict_N"] == "both_new_and_orig").sum()),
            "stock_G": int(mc4.loc["stock_strict", "G_total"]),
            "stock_I": int(mc4.loc["stock_strict", "G_I"]),
            "stock_D": int(mc4.loc["stock_strict", "G_D"]),
            "stock_U": int(mc4.loc["stock_strict", "G_U"]),
            "stock_D_fs_or_stop_all": int(ddef_idx.loc["stock_strict", "FS_or_stop_all"]),
            "stock_D_qcoord": int(ddef_idx.loc["stock_strict", "FS_or_stop_query_localized"]),
            "stock_D_cds_only": int(ddef_idx.loc["stock_strict", "FS_or_stop_cds_only_no_qcoord"]),
            "stock_D_other": int(ddef_idx.loc["stock_strict", "other_D_only_missing_start_stop_or_del"]),
            "patch_G": int(mc4.loc["patched_strict", "G_total"]),
            "patch_I": int(mc4.loc["patched_strict", "G_I"]),
            "patch_D": int(mc4.loc["patched_strict", "G_D"]),
            "patch_U": int(mc4.loc["patched_strict", "G_U"]),
            "patch_D_fs_or_stop_all": int(ddef_idx.loc["patched_strict", "FS_or_stop_all"]),
            "patch_D_qcoord": int(ddef_idx.loc["patched_strict", "FS_or_stop_query_localized"]),
            "patch_I_unann": int(g_f[g_f["in_patched_strict_G"] & (g_f["verdict_strict_N"] == "Intact_supported") & g_f["has_unannotated_orf_intact"]].shape[0]),
            "stock_I_unann": int(g_f[g_f["in_stock_strict_G"] & (g_f["verdict_strict_N"] == "Intact_supported") & g_f["has_unannotated_orf_intact"]].shape[0]),
            "U_disjoint": dict(zip(df_ubrk["U_subcode"], df_ubrk["disjoint_priority_families"].astype(int))),
            "U_multi_flag_families": int(df_ubrk.loc[df_ubrk["U_subcode"] == "TOTAL_U_FAMILIES", "any_presence_families"].iloc[0]),
            "strat6_G_total": n_strat6_g,
        },
        "paired_10sp": {
            "total_cells": paired_tot,
            "off_to_def_gains": int(len(p_gain)),
            "off_to_def_losses": int(len(p_loss)),
            "gains_c3": p_gain_c3,
            "gains_c4": p_gain_c4,
            "gains_c3_plus_c4": p_gain_c3 + p_gain_c4,
        },
        "external": {
            "n_directed_pairs": len(df_pp),
            "n_unordered_pairs": int(df_pp["unordered_pair"].nunique()),
            "n_unique_comparators": int(df_pp["ext_acc"].nunique()),
            "n_unique_lineages": int(df_pp[["species", "canonical_lineage"]].drop_duplicates().shape[0]),
            "n_involved_assemblies": int(rk_idx.loc["ALL_COMBINED", "union_assemblies"]),
            "n_dual_role_assemblies": int(rk_idx.loc["G_gained", "dual_role_assemblies_with_shared_key"]),
            "n_dual_role_G_keys": int(rk_idx.loc["G_gained", "dual_role_unique_keys"]),
            "n_dual_role_ctrl_keys": int(rk_idx.loc["Control_common_core", "dual_role_unique_keys"]),
            "n_dual_role_total_keys": int(rk_idx.loc["ALL_COMBINED", "dual_role_unique_keys"]),
            "seq_role_conflicts": int(rk_idx.loc["ALL_COMBINED", "seq_only_role_conflicts"]),
            "n_tier_a_dirs": int((df_pp["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap").sum()),
            "n_tier_a_pairs": int(df_pp.loc[df_pp["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap", "unordered_pair"].nunique()),
            "n_tier_a_lineages": int(df_pp[df_pp["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap"][["species", "canonical_lineage"]].drop_duplicates().shape[0]),
            "n_tier_b_dirs": int((df_pp["sra_provenance_tier"] != "Tier_A_both_SRA_confirmed_0_overlap").sum()),
            "n_out_of_cohort_dirs": int((~df_pp["ext_in_cohort"]).sum()),
            "n_G_loci": len(g_loc),
            "n_G_pair_families": int(g_loc[["species", "src_cid", "unordered_pair"]].drop_duplicates().shape[0]),
            "n_G_unique_fams": int(g_loc[["species", "src_cid"]].drop_duplicates().shape[0]),
            "n_ctrl": len(c_loc),
            "ctrl_seq_target_I": int((c_loc["target_seq_state"] == "I").sum()),
            "ctrl_seq_ext_I": int((c_loc["ext_state"] == "I").sum()),
            "ctrl_seq_ext_D": int((c_loc["ext_state"] == "D").sum()),
            "primary_vs_seq_disagree_G_rows": int(len(df_rdis)),
            "primary_vs_seq_disagree_target_rows": int(df_rdis["target_disagree"].sum()),
            "primary_vs_seq_disagree_comp_rows": int(df_rdis["comp_disagree"].sum()),
            "primary_vs_seq_comp_unique_keys": int(df_rdis[df_rdis["comp_disagree"]][["species", "src_cid", "ext_acc"]].drop_duplicates().shape[0]),
        },
        "matched51": {
            "all83_mean_pp": float(m51_idx.loc[("all_83", 1), "mean_delta_D_pp"]),
            "all83_median_pp": float(m51_idx.loc[("all_83", 1), "median_delta_D_pp"]),
            "same51_before_mean_pp": float(m51_idx.loc[("same_51_unrestricted", 1), "mean_delta_D_pp"]),
            "same51_before_median_pp": float(m51_idx.loc[("same_51_unrestricted", 1), "median_delta_D_pp"]),
            "same51_after_mean_pp": float(m51_idx.loc[("same_51_restricted", 1), "mean_delta_D_pp"]),
            "same51_after_median_pp": float(m51_idx.loc[("same_51_restricted", 1), "median_delta_D_pp"]),
            "same51_singleton_n": int(m51_idx.loc[("same_51_restricted", 1), "n_with_singleton_side"]),
            "min3_n": int(m51_idx.loc[("same_51_restricted", 3), "n_assemblies"]),
            "min3_before_mean_pp": float(m51_idx.loc[("same_51_restricted", 3), "same_assemblies_unrestricted_mean_pp"]),
            "min3_after_mean_pp": float(m51_idx.loc[("same_51_restricted", 3), "mean_delta_D_pp"]),
            "min3_after_median_pp": float(m51_idx.loc[("same_51_restricted", 3), "median_delta_D_pp"]),
        },
        "legacy_c3_platform": {
            "n_total_loci": int(po_c3["n_total"]),
            "n_align_confirmed": c3_off_align,
            "n_pgap_ann_only": c3_off_ann_only,
            "pankb_c3_pgap_ann_only": c3_pankb_ann_only,
            "n_total_asm": int(sum(v["n_genomes_cohort"] for v in by_tech.values())),
            "n_known_loci": int(sum(v["n_loci"] for k, v in by_tech.items() if k != "Unknown/Missing")),
            "n_known_asm": int(sum(v["n_genomes_cohort"] for k, v in by_tech.items() if k != "Unknown/Missing")),
            "n_named4_loci": int(sum(by_tech[k]["n_loci"] for k in named4)),
            "n_named4_asm": int(sum(by_tech[k]["n_genomes_cohort"] for k in named4)),
        },
        "legacy_hp_fixed10": {
            "fs_n": int(hp_fs_s["n"]),
            "fs_hp5_case": int(hp_fs_s["hp5_strict10_bp_n"]),
            "fs_hp5_ctrl": int(hp_fs_s["hp5_strict10_ctrl_n"]),
            "fs_hp5_or": float(hp_fs_s["hp5_strict10_or"]),
            "fs_hp5_p": float(hp_fs_s["hp5_strict10_mcnemar_p"]),
            "fs_hp6_case": int(hp_fs_s["hp6_strict10_bp_n"]),
            "fs_hp6_ctrl": int(hp_fs_s["hp6_strict10_ctrl_n"]),
            "fs_hp6_or": float(hp_fs_s["hp6_strict10_or"]),
            "fs_hp6_p": float(hp_fs_s["hp6_strict10_mcnemar_p"]),
            "is_n": int(hp_is_s["n"]),
            "is_hp5_case": int(hp_is_s["hp5_strict10_bp_n"]),
            "is_hp5_ctrl": int(hp_is_s["hp5_strict10_ctrl_n"]),
            "is_hp5_or": float(hp_is_s["hp5_strict10_or"]),
            "is_hp5_p": float(hp_is_s["hp5_strict10_mcnemar_p"]),
            "is_hp6_case": int(hp_is_s["hp6_strict10_bp_n"]),
            "is_hp6_ctrl": int(hp_is_s["hp6_strict10_ctrl_n"]),
            "is_hp6_or": float(hp_is_s["hp6_strict10_or"]),
            "is_hp6_p": float(hp_is_s["hp6_strict10_mcnemar_p"]),
            "fsc_n": int(hp_fsc_s["n"]),
        },
        "essentiality_denoms": {
            "stage1_resolved_ess": s1_ess_den,
            "stage1_resolved_non": s1_non_den,
            "stage2_all_ess": s2_ess_den,
            "stage2_all_non": s2_non_den,
        },
        "yeast": {
            "total": len(df_yeast),
            "trimmed_n": int(len(y_top5_eps)),
            "retained_n": int(len(df_yeast) - len(y_top5_eps)),
            "clades": y_clades,
            "haploid_total": y_hap_tot, "haploid_trim": y_hap_trim,
            "nonhap_total": y_nonhap_tot, "nonhap_trim": y_nonhap_trim,
            "unknown_ploidy": y_unk_pl,
            "med_cov_trim": round(float(cov_trim.median()), 1),
            "med_cov_ret": round(float(cov_ret.median()), 1),
            "cov_mwu_p": round(float(y_cov_p), 3),
        },
        "universe1": {
            "n_keys": int(df_u1_npz["n_nearcore_keys_npz"].sum()),
            "n_cells": int(df_u1_npz["n_unfolded_cells_npz"].sum()),
            "n_mapped": int(df_u1[(df_u1["universe"] == "Universe1_PanKB_nearcore_mapped_off_and_def") & (df_u1["contrast"] == "off_vs_default") & (df_u1["threshold"] == "strict_100pct")]["M_unambiguous"].sum()),
            "n_G": len(df_u1_g),
            "G_I": int((df_u1_g["verdict_strict_N"] == "Intact_supported").sum()),
            "G_D": int((df_u1_g["verdict_strict_N"] == "Refuted_by_D").sum()),
            "G_U": int((df_u1_g["verdict_strict_N"] == "Unresolved_U").sum()),
            "G_I_any": int((df_u1_g["verdict_strict_N_any_copy"] == "Intact_supported").sum()),
            "G_D_any": int((df_u1_g["verdict_strict_N_any_copy"] == "Refuted_by_D").sum()),
            "G_U_any": int((df_u1_g["verdict_strict_N_any_copy"] == "Unresolved_U").sum()),
            "from_180_keys": int(df_u1_g["in_180_exploratory_keys"].sum()),
            "outside_180_keys": int((~df_u1_g["in_180_exploratory_keys"]).sum()),
            "from_197_gains_in_G": int((df_u1_197["strict_core_cell"] == "G_gained").sum()),
        },
        "baugh2013": {
            "total_tags": len(df_baugh),
            "G_total": int((df_baugh["group"] == "G_gained").sum()),
            "G_I": int(((df_baugh["group"] == "G_gained") & (df_baugh["verdict_strict_N"] == "Intact_supported")).sum()),
            "G_D": int(((df_baugh["group"] == "G_gained") & (df_baugh["verdict_strict_N"] == "Refuted_by_D")).sum()),
            "G_U": int(((df_baugh["group"] == "G_gained") & (df_baugh["verdict_strict_N"] == "Unresolved_U")).sum()),
            "Common_total": int((df_baugh["group"] == "Common").sum()),
            "Unmapped": int((df_baugh["group"] == "Unmapped").sum()),
        },
        "s6_manifest": {
            "eligible_population_10sp": pop_s6,
            "total_genomes": int(len(df_s6)),
            "with_ncbi_v2_meta": int(df_s6["metadata_in_ncbi_v2"].sum()),
            "tech_recorded": n_tech_recorded,
            "tech_unknown_in_v2": n_tech_unk_in_v2,
            "missing_ncbi_v2_meta": int((~df_s6["metadata_in_ncbi_v2"]).sum()),
        },
    }
    for sp in CENSUS4:
        sub_g = g_f[g_f["species"] == sp]
        sub_c = c_f[c_f["species"] == sp]
        sub_m = df_mode[(df_mode["species"] == sp) & (df_mode["scope"] == "common_4mode_M")].set_index("mode")
        master["census4"][sp] = {
            "N": int(sub_g["N_genomes"].iloc[0]),
            "M_def": int(df_u2[(df_u2["species"] == sp) & (df_u2["contrast"] == "off_vs_default") & (df_u2["threshold"] == "strict_100pct")]["M_unambiguous"].iloc[0]),
            "M_common4": int(sub_m.loc["default", "M_matched"]),
            "C": len(sub_c),
            "C_I": int((sub_c["verdict_strict_N"] == "Intact_supported").sum()),
            "C_D": int((sub_c["verdict_strict_N"] == "Refuted_by_D").sum()),
            "G": len(sub_g),
            "G_I": int((sub_g["verdict_strict_N"] == "Intact_supported").sum()),
            "G_D": int((sub_g["verdict_strict_N"] == "Refuted_by_D").sum()),
            "G_U": int((sub_g["verdict_strict_N"] == "Unresolved_U").sum()),
            "stock_G": int(sub_m.loc["stock_strict", "G_total"]),
            "stock_I": int(sub_m.loc["stock_strict", "G_I"]),
            "stock_D": int(sub_m.loc["stock_strict", "G_D"]),
            "patch_G": int(sub_m.loc["patched_strict", "G_total"]),
            "patch_I": int(sub_m.loc["patched_strict", "G_I"]),
            "patch_D": int(sub_m.loc["patched_strict", "G_D"]),
            "patch_U": int(sub_m.loc["patched_strict", "G_U"]),
        }

    with open(os.path.join(RES, "v9_4_master_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    # 8. Tidy Non-Sparse Supplementary Tables (S1–S7; NO 76-column sparse mega-sheets!)
    # Normalize S3a blank strings so CSV and Excel match 100% identically
    df_fun_clean = df_fun.fillna("")
    supp_tables = {
        "S1a_Whole_Pangenome_Shifts": df_u2,
        "S1b_Mode_Attribution_Mcommon": df_mode,
        "S1c_Sensitivity_and_D_Defs": pd.concat([
            df_sens.assign(table_part="Primary_plus_8_sensitivities"),
            df_ddef.assign(table_part="Mode_D_definitions"),
            df_ubrk.assign(table_part="Disjoint_U_reasons"),
        ], ignore_index=True),
        "S1d_Unmatched_Components": df_unm,
        "S2a_Influence_6_Scenarios": df_inf,
        "S2b_Matched_Nm1_and_Obs51": pd.concat([
            df_nm1.assign(table_part="Matched_Nminus1_verdicts"),
            df_nm1_sub.assign(table_part="Entry_by_boundary_subcode"),
            df_obs.assign(table_part="Within_assembly_observability"),
            df_m51.assign(table_part="Matched_same51_sensitivity"),
        ], ignore_index=True),
        "S2c_v91_to_v92_Reconciliation": df_df,
        "S3a_SameStrain_Funnel": df_fun_clean,
        "S3b_Verified_Pairs_28": df_pp,
        "S3c_Context_and_Occupancy95": pd.concat([
            df_ctx.assign(table_part="Comparator_context_counts_200pf"),
            df_occ95.assign(table_part="Initial_occupancy_95_breakdown"),
        ], ignore_index=True),
        "S3d_Subgroups_and_Dedup": pd.concat([
            df_esum.assign(table_part="SameStrain_subgroups_summary"),
            df_oi.assign(table_part="Dedup_order_invariance_proof"),
        ], ignore_index=True),
        "S3e_LOO_33Asm_and_12Lin": pd.concat([
            df_loa.assign(table_part="Both_roles_LOO_33_assemblies"),
            df_lol.assign(table_part="Leave_one_lineage_out_12"),
        ], ignore_index=True),
        "S3f_RoleCov_PatchCov_Disagree": pd.concat([
            df_rk.assign(table_part="Dual_role_key_coverage"),
            df_pcc.assign(table_part="Patch_comparator_coverage"),
            df_rdis.assign(table_part="Primary_vs_seq_G_99rows"),
        ], ignore_index=True),
        "S4_Baugh2013_Essentiality": df_baugh,
        "S5_Verified_Gene_Examples": df_ex,
        "S6_PanKB_636_Genomes": df_s6,
        "S7_Traceability_42Metrics": df_trace,
    }
    for name, dft in supp_tables.items():
        dft.to_csv(os.path.join(SUPP, f"Supplementary_Table_{name}.csv"), index=False)

    xlsx_path = os.path.join(SUPP, "Supplementary_Tables_S1_to_S7.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        for name, dft in supp_tables.items():
            dft.to_excel(xw, sheet_name=name[:31], index=False)

    print(f"Wrote v9_4_master_metrics.json, traceability ({len(df_trace)} metrics), target_flow, verified_examples, and {len(supp_tables)} tidy Supplementary CSVs + {xlsx_path}")
    print("  S6 manifest:", master["s6_manifest"])
    print("  Universe 1 reconciled:", master["universe1"])
    print("  Matched 51 obs:", master["matched51"])


if __name__ == "__main__":
    main()
