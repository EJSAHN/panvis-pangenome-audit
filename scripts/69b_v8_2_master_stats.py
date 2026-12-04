"""
PanVis v8.2 — 100% Self-Contained Offline Master Statistical Analysis, Six-Pipeline Comparison,
Non-Circular Empirical QC Benchmark, Full-Precision Unified Breakpoint Forensics Integration,
Direct 69-Locus Class 2 Contig+Strand+Frame+ORF-AA Audit Integration, and Complete 21/21 Residual-Trace
Patched-Strict Integration.

Runs identically BOTH in the development workspace AND inside the unpacked offline bundle:
  - Loads all 10 bacterial PAV matrices (`Xf`, `gids`, `gene_ids`) from
    `results/v8_bundled_matrices/*_clean.npz`.
  - Loads N. crassa 35-WGS evidence from `results/Supplementary_Data_S3a_WGS_gene_sample_evidence.tsv.gz`.
  - Reads v8.2 full-precision forensics (`v8_2_class3_forensics_summary.json`), v8.2 21/21 residual
    trace (`v8_2_patched_strict_residual_21_trace.csv`), Class 2 direct 69-locus audit
    (`v8_1_class2_direct_69loci_summary.json`), and patched-strict signature audit
    (`v8_1_patched_strict_signature_audit.json`).
"""
import json
import os
import shutil
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import chi2, fisher_exact

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from panvis.core import (
    estimate_local_excess_dropout,
    rank_trim_by_score,
    singleton_clique_counts,
)

RES_DIR = os.path.join(ROOT, "results")
MAT_DIR = os.path.join(RES_DIR, "v8_bundled_matrices")
PILOT_NC = os.path.join(ROOT, "data", "pilot", "neurospora")
SEED = 20261203

INTACT_CLASSES = {"1_INTACT_REFSEQ_CDS", "1b_DIVERGENT_INTACT_ORTHOLOG", "2_INTACT_UNANNOTATED_ORF"}
TECH_CLASSES = INTACT_CLASSES | {"4_ASSEMBLY_GAP_OR_CONTIG_BREAK"}
DEL_CLASSES = {"5_CONFIRMED_SYNTENIC_DELETION"}
BIO_DEL_PLUS_REP = {"5_CONFIRMED_SYNTENIC_DELETION", "5b_WHOLE_REPLICON_ABSENT"}

DW503_ACCS = {"GCF_000567925.1", "GCF_002588555.1", "GCF_009909285.1"}
ECOLI_MISASM_ACCS = {"GCF_001901405.1", "GCF_032386315.1", "GCF_016889505.1"}


def load_species_clean_matrix(sp_key: str) -> tuple[np.ndarray, list[str], list[str]]:
    os.makedirs(MAT_DIR, exist_ok=True)
    npz_p = os.path.join(MAT_DIR, f"{sp_key}_clean.npz")
    if os.path.exists(npz_p):
        z = np.load(npz_p, allow_pickle=False)
        return (
            z["Xf"].astype(np.uint8),
            [str(x) for x in z["gids"].tolist()],
            [str(x) for x in z["gene_ids"].tolist()],
        )
    raise FileNotFoundError(f"Missing bundled PAV matrix: {npz_p}")


def ensure_neurospora_table() -> str:
    res_p = os.path.join(RES_DIR, "Supplementary_Data_S3a_WGS_gene_sample_evidence.tsv.gz")
    if os.path.exists(res_p):
        return res_p
    src_p = os.path.join(PILOT_NC, "Supplementary_Data_S3a_WGS_gene_sample_evidence.tsv.gz")
    if os.path.exists(src_p):
        shutil.copy2(src_p, res_p)
        return res_p
    raise FileNotFoundError(f"Missing Neurospora table at {res_p} and {src_p}")


def mantel_haenszel_or(df: pd.DataFrame, expose_col: str, outcome_col: str, strata_col: str):
    num = den = var_num = 0.0
    a_tot = b_tot = c_tot = d_tot = 0
    R_sum = S_sum = PR_sum = PS_QR_sum = QS_sum = 0.0
    n_valid = 0
    for _, grp in df.groupby(strata_col, observed=False):
        e = grp[expose_col].astype(bool)
        y = grp[outcome_col].astype(bool)
        a = int((e & y).sum())
        b = int((e & (~y)).sum())
        c = int(((~e) & y).sum())
        d = int(((~e) & (~y)).sum())
        n = a + b + c + d
        if n == 0 or (a + b) == 0 or (c + d) == 0:
            continue
        n_valid += 1
        a_tot += a; b_tot += b; c_tot += c; d_tot += d
        R = a * d / n; S = b * c / n
        P = (a + d) / n; Q = (b + c) / n
        R_sum += R; S_sum += S
        PR_sum += P * R; PS_QR_sum += P * S + Q * R; QS_sum += Q * S
        E_a = (a + b) * (a + c) / n
        V_a = (a + b) * (c + d) * (a + c) * (b + d) / (n * n * max(1, n - 1))
        num += (a - E_a)
        var_num += V_a

    if R_sum > 0 and S_sum > 0:
        or_mh = R_sum / S_sum
        se_log = np.sqrt(
            PR_sum / (2.0 * R_sum * R_sum)
            + PS_QR_sum / (2.0 * R_sum * S_sum)
            + QS_sum / (2.0 * S_sum * S_sum)
        )
        ci_lo = float(np.exp(np.log(or_mh) - 1.96 * se_log))
        ci_hi = float(np.exp(np.log(or_mh) + 1.96 * se_log))
    elif R_sum == 0 and S_sum > 0:
        or_mh, ci_lo, ci_hi = 0.0, 0.0, np.nan
    else:
        or_mh, ci_lo, ci_hi = np.inf, np.nan, np.inf

    if var_num > 0 and abs(num) > 0.5:
        cmh_stat = ((abs(num) - 0.5) ** 2) / var_num
        p_cmh = float(chi2.sf(cmh_stat, df=1))
    else:
        cmh_stat, p_cmh = 0.0, 1.0

    _, p_crude = fisher_exact([[a_tot, b_tot], [c_tot, d_tot]]) if (a_tot + b_tot > 0 and c_tot + d_tot > 0) else (np.nan, 1.0)
    return {
        "or_mh": float(or_mh), "ci95_lo": ci_lo, "ci95_hi": ci_hi,
        "cmh_stat": float(cmh_stat), "p_cmh": p_cmh, "p_crude_fisher": float(p_crude),
        "a": a_tot, "b": b_tot, "c": c_tot, "d": d_tot, "n_strata": n_valid,
    }


def cluster_bootstrap_diff(df: pd.DataFrame, cluster_col: str, expose_col: str, outcome_col: str, weight_col: str | None = None, B: int = 2000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    clusters = list(df[cluster_col].unique())
    g_data = []
    for cl in clusters:
        sub = df[df[cluster_col] == cl]
        w = sub[weight_col].values.astype(float) if weight_col else np.ones(len(sub), dtype=float)
        e = sub[expose_col].values.astype(bool)
        y = sub[outcome_col].values.astype(bool)
        g_data.append((w[e & y].sum(), w[e].sum(), w[(~e) & y].sum(), w[~e].sum()))
    arr = np.array(g_data, dtype=float)
    pt = (arr[:, 0].sum() / max(1e-12, arr[:, 1].sum())) - (arr[:, 2].sum() / max(1e-12, arr[:, 3].sum()))
    n_cl = len(arr)
    diffs = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n_cl, size=n_cl)
        s = arr[idx].sum(axis=0)
        diffs[b] = (s[0] / s[1] - s[2] / s[3]) if (s[1] > 0 and s[3] > 0) else np.nan
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_boot = 2.0 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    return float(pt), float(lo), float(hi), float(min(1.0, p_boot))


def ipw_bootstrap_class_rates(df_sp: pd.DataFrame, class_col: str, classes: list[str], B: int = 1000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    c_idx = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    strata_arrays = {}
    for st, grp in df_sp.groupby("sampling_stratum"):
        accs = list(grp["accession"].unique())
        mat = np.zeros((len(accs), K), dtype=float)
        w_acc = np.zeros(len(accs), dtype=float)
        for i, acc in enumerate(accs):
            sg = grp[grp["accession"] == acc]
            w_acc[i] = float(sg["ipw_weight"].iloc[0])
            for c_val, cnt in sg[class_col].value_counts().items():
                if c_val in c_idx:
                    mat[i, c_idx[c_val]] = float(cnt)
        strata_arrays[st] = (mat, w_acc)

    tot = np.zeros(K, dtype=float)
    for mat, w_acc in strata_arrays.values():
        tot += (mat * w_acc[:, None]).sum(axis=0)
    pt = tot / max(1e-12, tot.sum())

    boot_props = np.empty((B, K), dtype=float)
    for b in range(B):
        acc_tot = np.zeros(K, dtype=float)
        for mat, w_acc in strata_arrays.values():
            n_g = len(w_acc)
            idx = rng.integers(0, n_g, size=n_g)
            acc_tot += (mat[idx] * w_acc[idx, None]).sum(axis=0)
        s = acc_tot.sum()
        boot_props[b] = acc_tot / s if s > 0 else 0.0
    return pt, np.percentile(boot_props, 2.5, axis=0), np.percentile(boot_props, 97.5, axis=0)


def main():
    t0 = time.time()
    df_all = pd.read_csv(os.path.join(RES_DIR, "v8_direct_dna_census_10species_all_22065_cells.csv.gz"), low_memory=False)
    df = df_all[df_all["physical_class_1flank"] != "0_EXCLUDED_NONCODING_OR_NO_QUERY"].copy().reset_index(drop=True)
    df_excl = df_all[df_all["physical_class_1flank"] == "0_EXCLUDED_NONCODING_OR_NO_QUERY"].copy()
    manifest = pd.read_csv(os.path.join(RES_DIR, "v5_prespecified_genome_manifest.csv"))
    ncbi_meta = pd.read_csv(os.path.join(RES_DIR, "v4_ncbi_per_genome_16species.csv.gz"))
    sc_meta = pd.read_csv(os.path.join(RES_DIR, "v4_scerevisiae_1011_quality_metadata.csv.gz"))
    c1_sum = pd.read_csv(os.path.join(RES_DIR, "v8_class1_pankb_mechanism_summary.csv")).set_index("species")
    with open(os.path.join(RES_DIR, "v8_class1_pankb_mechanism_summary.json"), encoding="utf-8") as f:
        c1_json = json.load(f)
    pr_sum = pd.read_csv(os.path.join(RES_DIR, "v8_six_pipeline_cross_comparison_summary.csv"))
    pr_paired = pd.read_csv(os.path.join(RES_DIR, "v8_five_pipeline_paired_locus_ledger.csv.gz"), low_memory=False)
    pr_pbench = pd.read_csv(os.path.join(RES_DIR, "v8_five_pipeline_paired_recovery_benchmark.csv"))

    # Full-precision forensics & complete 21/21 residual trace
    c3_forensics = json.load(open(os.path.join(RES_DIR, "v8_2_class3_forensics_summary.json"), encoding="utf-8"))
    c2_direct = json.load(open(os.path.join(RES_DIR, "v8_1_class2_direct_69loci_summary.json"), encoding="utf-8"))
    sp_sig_audit = json.load(open(os.path.join(RES_DIR, "v8_1_patched_strict_signature_audit.json"), encoding="utf-8"))
    sp_audit = json.load(open(os.path.join(RES_DIR, "v8_panaroo_strict_vs_patched_audit.json"), encoding="utf-8"))
    tr21 = pd.read_csv(os.path.join(RES_DIR, "v8_2_patched_strict_residual_21_trace.csv"), dtype=str).fillna("")
    assert len(tr21) == 21 and int((tr21["emitted_frame"].str.strip() == "").sum()) == 0, "v8.2 trace must have 21/21 non-empty emitted_frame!"
    sp_sig_audit["residual_21_trace_summary"]["n_emitted_frame_nonempty"] = 21

    print(f"Loaded PanVis v8.2 Reconciled Census: {len(df_all):,} total cells ({len(df):,} analyzed + {len(df_excl):,} excluded)")
    c1_rows = df[df["physical_class_resolved"] == "1_INTACT_REFSEQ_CDS"]
    n_c1_bad_frame = int((~c1_rows["pgap_cds_frame_consistent"].astype(bool)).sum())
    assert n_c1_bad_frame == 0, f"Invariant violation: {n_c1_bad_frame} Class 1 loci lack frame-consistent PGAP CDS!"

    # TABLE 1: 10-Species Direct-DNA Census
    CLS_ORDER = [
        "1_INTACT_REFSEQ_CDS",
        "1b_DIVERGENT_INTACT_ORTHOLOG",
        "2_INTACT_UNANNOTATED_ORF",
        "3_PSEUDO_OR_FRAMESHIFT",
        "3b_LENGTH_OR_BOUNDARY_UNCERTAIN",
        "4_ASSEMBLY_GAP_OR_CONTIG_BREAK",
        "5_CONFIRMED_SYNTENIC_DELETION",
        "6_UNRESOLVED_NO_DNA",
    ]
    t1_rows = []
    for sp, grp in df.groupby("species", sort=False):
        n_samp = int((manifest["species"] == sp).sum())
        n_clean = int(manifest.loc[manifest["species"] == sp, "species_N_clean"].iloc[0])
        is_full = bool((manifest.loc[manifest["species"] == sp, "sampling_stratum"] == "full_species_census").all())
        n_excl_sp = int((df_excl["species"] == sp).sum())
        pt_s2, lo_s2, hi_s2 = ipw_bootstrap_class_rates(grp, "physical_class_resolved", CLS_ORDER, B=1000, seed=SEED)
        pt_s1, _, _ = ipw_bootstrap_class_rates(grp, "physical_class_1flank", CLS_ORDER, B=500, seed=SEED + 10)
        w = grp["ipw_weight"].values.astype(float)
        c1 = grp[grp["physical_class_resolved"] == "1_INTACT_REFSEQ_CDS"]
        row = {
            "species": sp,
            "species_N_clean": n_clean,
            "genomes_sampled": n_samp,
            "full_species_census": is_full,
            "expected_cells": len(grp) + n_excl_sp,
            "loci_analyzed": len(grp),
            "loci_excluded_no_query": n_excl_sp,
            "ipw_weight_sum": float(w.sum()),
            "paralog_hits_excluded": int(grp["paralog_only_hit"].sum()),
            "stage1_unresolved_pct": float((grp["physical_class_1flank"] == "6_UNRESOLVED_NO_DNA").mean() * 100),
            "stage2_unresolved_pct": float((grp["physical_class_resolved"] == "6_UNRESOLVED_NO_DNA").mean() * 100),
        }
        for i, c in enumerate(CLS_ORDER):
            row[f"raw_n_{c}"] = int((grp["physical_class_resolved"] == c).sum())
            row[f"raw_pct_{c}"] = float((grp["physical_class_resolved"] == c).mean() * 100)
            row[f"s1_ipw_pct_{c}"] = float(pt_s1[i] * 100)
            row[f"ipw_pct_{c}"] = float(pt_s2[i] * 100)
            row[f"ipw_ci95_lo_{c}"] = float(lo_s2[i] * 100)
            row[f"ipw_ci95_hi_{c}"] = float(hi_s2[i] * 100)

        is_tech = grp["physical_class_resolved"].isin(TECH_CLASSES).values
        is_int = grp["physical_class_resolved"].isin(INTACT_CLASSES).values
        is_del = grp["physical_class_resolved"].isin(DEL_CLASSES).values
        row["raw_strict_tech_pct"] = float(is_tech.mean() * 100)
        row["ipw_strict_tech_pct"] = float((w[is_tech].sum() / w.sum()) * 100)
        row["raw_intact_dna_pct"] = float(is_int.mean() * 100)
        row["ipw_intact_dna_pct"] = float((w[is_int].sum() / w.sum()) * 100)
        row["raw_conf_del_pct"] = float(is_del.mean() * 100)
        row["ipw_conf_del_pct"] = float((w[is_del].sum() / w.sum()) * 100)
        row["class1_in_checkm98_pct"] = float((c1["checkm_completeness"] >= 98.0).mean() * 100) if len(c1) > 0 else np.nan
        row["class1_in_complete_genome_pct"] = float((c1["assembly_level"] == "Complete Genome").mean() * 100) if len(c1) > 0 else np.nan
        row["class1_median_pident"] = float(c1["tblastn_pident"].median()) if len(c1) > 0 else np.nan
        row["class1_oversplit_pct"] = float(c1_sum.at[sp, "pct_any_cluster_split"]) if sp in c1_sum.index else np.nan
        row["class1_no_pankb_call_pct"] = float(c1_sum.at[sp, "pct_no_matching_pankb_gene_call"]) if sp in c1_sum.index else np.nan
        t1_rows.append(row)

    df_t1 = pd.DataFrame(t1_rows)
    tot_ipw = df_t1["ipw_weight_sum"].sum()
    df_t1["ipw_weight_share_pct"] = 100.0 * df_t1["ipw_weight_sum"] / tot_ipw
    df_t1.to_csv(os.path.join(RES_DIR, "v8_2_table1_cross_kingdom_census.csv"), index=False)

    sp_medians = {
        col: {
            "median": float(df_t1[col].median()),
            "min": float(df_t1[col].min()),
            "max": float(df_t1[col].max()),
            "iqr_lo": float(df_t1[col].quantile(0.25)),
            "iqr_hi": float(df_t1[col].quantile(0.75)),
        }
        for col in [
            "ipw_pct_1_INTACT_REFSEQ_CDS", "ipw_pct_1b_DIVERGENT_INTACT_ORTHOLOG",
            "ipw_pct_2_INTACT_UNANNOTATED_ORF", "ipw_pct_3_PSEUDO_OR_FRAMESHIFT",
            "ipw_pct_3b_LENGTH_OR_BOUNDARY_UNCERTAIN",
            "ipw_pct_4_ASSEMBLY_GAP_OR_CONTIG_BREAK", "ipw_pct_5_CONFIRMED_SYNTENIC_DELETION",
            "ipw_pct_6_UNRESOLVED_NO_DNA", "ipw_strict_tech_pct", "ipw_intact_dna_pct",
            "class1_in_checkm98_pct", "class1_oversplit_pct", "class1_no_pankb_call_pct",
        ]
    }

    # TABLE 2: Native Experimental Essentiality
    t2_rows, bact_frames, bact_s1res_frames = [], [], []
    for sp in ["Escherichia coli", "Bacillus subtilis", "Burkholderia thailandensis"]:
        sub = df[(df["species"] == sp) & (df["native_ess_status"].isin(["essential", "non_essential"]))].copy()
        sub["is_ess"] = sub["native_ess_status"] == "essential"
        sub["s1_tech"] = sub["physical_class_1flank"].isin(TECH_CLASSES)
        sub["s2_tech"] = sub["physical_class_resolved"].isin(TECH_CLASSES)
        sub["s1_intact"] = sub["physical_class_1flank"].isin(INTACT_CLASSES)
        sub["s2_intact"] = sub["physical_class_resolved"].isin(INTACT_CLASSES)
        sub["s1_del"] = sub["physical_class_1flank"] == "5_CONFIRMED_SYNTENIC_DELETION"
        sub["s2_del"] = sub["physical_class_resolved"] == "5_CONFIRMED_SYNTENIC_DELETION"
        sub["occ_bin"] = pd.cut(sub["pankb_occ"], bins=[0.949, 0.96, 0.97, 0.98, 0.99, 1.001], labels=["95-96", "96-97", "97-98", "98-99", "99-100"])
        sub["sp_occ_bin"] = sp + "_" + sub["occ_bin"].astype(str)
        bact_frames.append(sub)
        sub_s1res = sub[sub["physical_class_1flank"] != "6_UNRESOLVED_NO_DNA"].copy()
        bact_s1res_frames.append(sub_s1res)

        e = sub[sub["is_ess"]]; ne = sub[~sub["is_ess"]]
        e_r = sub_s1res[sub_s1res["is_ess"]]; ne_r = sub_s1res[~sub_s1res["is_ess"]]

        mh_s1_all = mantel_haenszel_or(sub, "is_ess", "s1_tech", "occ_bin")
        mh_s1_res = mantel_haenszel_or(sub_s1res, "is_ess", "s1_tech", "occ_bin")
        mh_s2_tech = mantel_haenszel_or(sub, "is_ess", "s2_tech", "occ_bin")
        mh_intact = mantel_haenszel_or(sub, "is_ess", "s2_intact", "occ_bin")
        mh_s1_del = mantel_haenszel_or(sub, "is_ess", "s1_del", "occ_bin")
        mh_s2_del = mantel_haenszel_or(sub, "is_ess", "s2_del", "occ_bin")

        dg_s2, log_s2, hig_s2, pbg_s2 = cluster_bootstrap_diff(sub, "pankb_gene", "is_ess", "s2_tech", "ipw_weight", B=2000, seed=SEED + 2)
        da_s2, loa_s2, hia_s2, pba_s2 = cluster_bootstrap_diff(sub, "accession", "is_ess", "s2_tech", "ipw_weight", B=2000, seed=SEED + 3)
        da_s1r, loa_s1r, hia_s1r, pba_s1r = cluster_bootstrap_diff(sub_s1res, "accession", "is_ess", "s1_tech", "ipw_weight", B=2000, seed=SEED + 4)

        sc_sub = sub[sub["query_self_paralog_max_pident"] < 60.0]
        sc_mh_s2 = mantel_haenszel_or(sc_sub, "is_ess", "s2_tech", "occ_bin")

        sens_label = ""; sens_mh_tech = {"or_mh": np.nan, "p_cmh": np.nan}; sens_mh_del = {"or_mh": np.nan, "p_cmh": np.nan}; sens_ess_del_n = np.nan
        if sp == "Burkholderia thailandensis":
            sens_label = "excl_3_DW503_lab_strains"
            s_clean = sub[~sub["accession"].isin(DW503_ACCS)]
            sens_mh_tech = mantel_haenszel_or(s_clean, "is_ess", "s2_tech", "occ_bin")
            sens_mh_del = mantel_haenszel_or(s_clean, "is_ess", "s2_del", "occ_bin")
            sens_ess_del_n = int(s_clean.loc[s_clean["is_ess"], "s2_del"].sum())
        elif sp == "Escherichia coli":
            sens_label = "excl_3_suspected_misassemblies"
            s_clean = sub[~sub["accession"].isin(ECOLI_MISASM_ACCS)]
            sens_mh_tech = mantel_haenszel_or(s_clean, "is_ess", "s2_tech", "occ_bin")
            sens_mh_del = mantel_haenszel_or(s_clean, "is_ess", "s2_del", "occ_bin")
            sens_ess_del_n = int(s_clean.loc[s_clean["is_ess"], "s2_del"].sum())

        t2_rows.append({
            "species": sp,
            "catalog": {"Escherichia coli": "Goodall 2018 (TraDIS)", "Bacillus subtilis": "Koo 2017 (KO library)", "Burkholderia thailandensis": "Baugh 2013 (Tn-seq)"}[sp],
            "n_ess_loci": len(e), "n_non_loci": len(ne),
            "n_ess_s1_resolved": len(e_r), "n_non_s1_resolved": len(ne_r),
            "n_ess_genes": int(e["pankb_gene"].nunique()), "n_non_genes": int(ne["pankb_gene"].nunique()),
            "ess_intact_pct": float(e["s2_intact"].mean() * 100), "non_intact_pct": float(ne["s2_intact"].mean() * 100),
            "mh_intact_or": mh_intact["or_mh"], "mh_intact_p": mh_intact["p_cmh"],
            "s1res_ess_tech_pct": float(e_r["s1_tech"].mean() * 100), "s1res_non_tech_pct": float(ne_r["s1_tech"].mean() * 100),
            "s1res_mh_tech_or": mh_s1_res["or_mh"], "s1res_mh_tech_ci_lo": mh_s1_res["ci95_lo"], "s1res_mh_tech_ci_hi": mh_s1_res["ci95_hi"], "s1res_mh_tech_p": mh_s1_res["p_cmh"],
            "s1res_genome_boot_diff_pp": float(da_s1r * 100), "s1res_genome_boot_p": pba_s1r,
            "s1all_ess_tech_pct": float(e["s1_tech"].mean() * 100), "s1all_non_tech_pct": float(ne["s1_tech"].mean() * 100),
            "s1all_mh_tech_or": mh_s1_all["or_mh"], "s1all_mh_tech_ci_lo": mh_s1_all["ci95_lo"], "s1all_mh_tech_ci_hi": mh_s1_all["ci95_hi"], "s1all_mh_tech_p": mh_s1_all["p_cmh"],
            "s1_ess_del_n": int(e["s1_del"].sum()), "s1_non_del_n": int(ne["s1_del"].sum()),
            "s1_mh_del_or": mh_s1_del["or_mh"], "s1_mh_del_p": mh_s1_del["p_cmh"],
            "s2_ess_tech_pct": float(e["s2_tech"].mean() * 100), "s2_non_tech_pct": float(ne["s2_tech"].mean() * 100),
            "s2_mh_tech_or": mh_s2_tech["or_mh"], "s2_mh_tech_ci_lo": mh_s2_tech["ci95_lo"], "s2_mh_tech_ci_hi": mh_s2_tech["ci95_hi"], "s2_mh_tech_p": mh_s2_tech["p_cmh"],
            "s2_ess_del_n": int(e["s2_del"].sum()), "s2_non_del_n": int(ne["s2_del"].sum()),
            "s2_ess_del_pct": float(e["s2_del"].mean() * 100), "s2_non_del_pct": float(ne["s2_del"].mean() * 100),
            "s2_mh_del_or": mh_s2_del["or_mh"], "s2_mh_del_ci_lo": mh_s2_del["ci95_lo"], "s2_mh_del_ci_hi": mh_s2_del["ci95_hi"], "s2_mh_del_p": mh_s2_del["p_cmh"],
            "s2_gene_boot_diff_pp": float(dg_s2 * 100), "s2_gene_boot_ci_lo": float(log_s2 * 100), "s2_gene_boot_ci_hi": float(hig_s2 * 100), "s2_gene_boot_p": pbg_s2,
            "s2_genome_boot_diff_pp": float(da_s2 * 100), "s2_genome_boot_ci_lo": float(loa_s2 * 100), "s2_genome_boot_ci_hi": float(hia_s2 * 100), "s2_genome_boot_p": pba_s2,
            "s2_single_copy_mh_or": sc_mh_s2["or_mh"], "s2_single_copy_mh_p": sc_mh_s2["p_cmh"],
            "sensitivity_label": sens_label,
            "sens_mh_tech_or": sens_mh_tech["or_mh"], "sens_mh_tech_p": sens_mh_tech["p_cmh"],
            "sens_mh_del_or": sens_mh_del["or_mh"], "sens_mh_del_p": sens_mh_del["p_cmh"],
            "sens_ess_del_n": sens_ess_del_n,
        })

    df_bact = pd.concat(bact_frames, ignore_index=True)
    df_bact_s1res = pd.concat(bact_s1res_frames, ignore_index=True)
    mh_pool_s1_res = mantel_haenszel_or(df_bact_s1res, "is_ess", "s1_tech", "sp_occ_bin")
    mh_pool_s1_all = mantel_haenszel_or(df_bact, "is_ess", "s1_tech", "sp_occ_bin")
    mh_pool_s2_tech = mantel_haenszel_or(df_bact, "is_ess", "s2_tech", "sp_occ_bin")
    mh_pool_intact = mantel_haenszel_or(df_bact, "is_ess", "s2_intact", "sp_occ_bin")
    mh_pool_s1_del = mantel_haenszel_or(df_bact, "is_ess", "s1_del", "sp_occ_bin")
    mh_pool_s2_del = mantel_haenszel_or(df_bact, "is_ess", "s2_del", "sp_occ_bin")

    df_bact_clean = df_bact[~df_bact["accession"].isin(DW503_ACCS | ECOLI_MISASM_ACCS)]
    mh_clean_s2_tech = mantel_haenszel_or(df_bact_clean, "is_ess", "s2_tech", "sp_occ_bin")
    mh_clean_s2_del = mantel_haenszel_or(df_bact_clean, "is_ess", "s2_del", "sp_occ_bin")

    s3 = pd.read_csv(ensure_neurospora_table(), sep="\t")
    nc_all = s3[(s3["is_wgs_primary"] == True) & (s3["raw_proteome_absence"] == True) & (s3["sample_global_qc_pass"] == True)].copy()
    nc_all = nc_all[nc_all["ko_gene_status"].isin(["heterokaryon_only", "homokaryon_available"])].copy()
    nc_all["is_ess"] = nc_all["ko_gene_status"] == "heterokaryon_only"
    nc_all["is_intact"] = nc_all["integrated_evidence_state"] == "ANNOTATION_RESCUED_INTACT"
    nc_all["is_gap_disrupt"] = nc_all["integrated_evidence_state"] == "READ_SUPPORTED_GAP_OR_DISRUPTION"
    nc_all["occ_bin"] = pd.cut(nc_all["occupancy_recomputed"], bins=[0.0, 0.25, 0.50, 0.75, 0.90, 1.01], labels=["<25", "25-50", "50-75", "75-90", "90-100"])

    nc_res = nc_all[nc_all["integrated_evidence_state"] != "UNRESOLVED_PROTEOME_ABSENCE"].copy()
    nc_res_mh = mantel_haenszel_or(nc_res, "is_ess", "is_intact", "occ_bin")
    nc_all_mh = mantel_haenszel_or(nc_all, "is_ess", "is_intact", "occ_bin")
    nc_re = nc_res[nc_res["is_ess"]]; nc_rne = nc_res[~nc_res["is_ess"]]
    nc_ae = nc_all[nc_all["is_ess"]]; nc_ane = nc_all[~nc_all["is_ess"]]
    nc_res_dg, nc_res_log, nc_res_hig, nc_res_pbg = cluster_bootstrap_diff(nc_res, "ncu_id", "is_ess", "is_intact", B=2000, seed=SEED)
    nc_res_da, nc_res_loa, nc_res_hia, nc_res_pba = cluster_bootstrap_diff(nc_res, "sample", "is_ess", "is_intact", B=2000, seed=SEED + 1)

    t2_rows.append({
        "species": "Neurospora crassa", "catalog": "Ahn 2026 G3 (FGSC KO + 35-WGS; 870 resolved primary)",
        "n_ess_loci": len(nc_re), "n_non_loci": len(nc_rne),
        "n_ess_s1_resolved": len(nc_re), "n_non_s1_resolved": len(nc_rne),
        "n_ess_genes": int(nc_re["ncu_id"].nunique()), "n_non_genes": int(nc_rne["ncu_id"].nunique()),
        "ess_intact_pct": float(nc_re["is_intact"].mean() * 100), "non_intact_pct": float(nc_rne["is_intact"].mean() * 100),
        "mh_intact_or": nc_res_mh["or_mh"], "mh_intact_p": nc_res_mh["p_cmh"],
        "s1res_ess_tech_pct": float(nc_re["is_intact"].mean() * 100), "s1res_non_tech_pct": float(nc_rne["is_intact"].mean() * 100),
        "s1res_mh_tech_or": nc_res_mh["or_mh"], "s1res_mh_tech_ci_lo": nc_res_mh["ci95_lo"], "s1res_mh_tech_ci_hi": nc_res_mh["ci95_hi"], "s1res_mh_tech_p": nc_res_mh["p_cmh"],
        "s1res_genome_boot_diff_pp": float(nc_res_da * 100), "s1res_genome_boot_p": nc_res_pba,
        "s1all_ess_tech_pct": float(nc_ae["is_intact"].mean() * 100), "s1all_non_tech_pct": float(nc_ane["is_intact"].mean() * 100),
        "s1all_mh_tech_or": nc_all_mh["or_mh"], "s1all_mh_tech_ci_lo": nc_all_mh["ci95_lo"], "s1all_mh_tech_ci_hi": nc_all_mh["ci95_hi"], "s1all_mh_tech_p": nc_all_mh["p_cmh"],
        "s2_ess_tech_pct": float(nc_re["is_intact"].mean() * 100), "s2_non_tech_pct": float(nc_rne["is_intact"].mean() * 100),
        "s2_mh_tech_or": nc_res_mh["or_mh"], "s2_mh_tech_ci_lo": nc_res_mh["ci95_lo"], "s2_mh_tech_ci_hi": nc_res_mh["ci95_hi"], "s2_mh_tech_p": nc_res_mh["p_cmh"],
        "s2_ess_del_n": int(nc_re["is_gap_disrupt"].sum()), "s2_non_del_n": int(nc_rne["is_gap_disrupt"].sum()),
        "s2_ess_del_pct": float(nc_re["is_gap_disrupt"].mean() * 100), "s2_non_del_pct": float(nc_rne["is_gap_disrupt"].mean() * 100),
        "s2_gene_boot_diff_pp": float(nc_res_dg * 100), "s2_gene_boot_ci_lo": float(nc_res_log * 100), "s2_gene_boot_ci_hi": float(nc_res_hig * 100), "s2_gene_boot_p": nc_res_pbg,
        "s2_genome_boot_diff_pp": float(nc_res_da * 100), "s2_genome_boot_ci_lo": float(nc_res_loa * 100), "s2_genome_boot_ci_hi": float(nc_res_hia * 100), "s2_genome_boot_p": nc_res_pba,
        "sensitivity_label": "all_910_incl_40_unresolved_noness",
        "sens_mh_tech_or": nc_all_mh["or_mh"], "sens_mh_tech_p": nc_all_mh["p_cmh"],
    })
    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(os.path.join(RES_DIR, "v8_2_table2_native_essentiality_stage1_and_stage2.csv"), index=False)

    # TABLE 3: Non-Circular Empirical QC Benchmark
    sp_keys = list(dict.fromkeys(manifest["sp_key"].tolist()))
    qc_sp_rows, qc_common_rows = [], []

    pr_mapped = pr_paired[pr_paired["panaroo_status"] != "unmapped_in_panaroo"].copy()
    pr_lookup = {}
    for (spk, md), g in pr_mapped.groupby(["sp_key", "mode"]):
        pr_lookup[(spk, md)] = dict(zip(zip(g["accession"], g["pankb_gene"]), zip(g["panaroo_present"].astype(bool), g["panaroo_refound"].astype(bool))))

    modes_5 = ["roary_pgap", "off", "strict", "strict_patched", "def"]
    common5_by_sp = {}
    for spk in sp_keys:
        sets = [set(pr_lookup.get((spk, md), {}).keys()) for md in modes_5]
        common5_by_sp[spk] = set.intersection(*sets) if all(sets) else set()

    for sp_key in sp_keys:
        sp_man = manifest[manifest["sp_key"] == sp_key]
        sp_name = sp_man["species"].iloc[0]
        Xf, gids, _ = load_species_clean_matrix(sp_key)
        N = len(gids)
        dec = estimate_local_excess_dropout(Xf, soft_core_thresh=0.95, k=3, genome_ids=gids)
        eps_j = dec["eps_j"]; dex_j = dec["delta_ex_j"]
        sing_m, _ = singleton_clique_counts(Xf)

        sp_m = ncbi_meta[ncbi_meta["species"] == sp_name].set_index("accession")
        cm = np.array([float(sp_m.at[g, "checkm_completeness"]) if (g in sp_m.index and pd.notna(sp_m.at[g, "checkm_completeness"])) else np.nan for g in gids])
        ct = np.array([float(sp_m.at[g, "checkm_contamination"]) if (g in sp_m.index and pd.notna(sp_m.at[g, "checkm_contamination"])) else np.nan for g in gids])
        n50 = np.array([float(sp_m.at[g, "contig_n50"]) if (g in sp_m.index and pd.notna(sp_m.at[g, "contig_n50"])) else np.nan for g in gids])

        def cm_drop_strict(thr_comp: float, max_contam: float | None = 5.0):
            return {gids[i] for i in range(N) if not ((np.isfinite(cm[i]) and cm[i] >= thr_comp) and (True if max_contam is None else ((not np.isfinite(ct[i])) or ct[i] < max_contam)))}

        def cm_drop_meas(thr_comp: float, max_contam: float | None = 5.0):
            return {gids[i] for i in range(N) if np.isfinite(cm[i]) and ((cm[i] < thr_comp) or ((max_contam is not None) and np.isfinite(ct[i]) and (ct[i] >= max_contam)))}

        fin_n50 = n50[np.isfinite(n50)]
        worst_score = float(np.max(-fin_n50)) + 1.0 if len(fin_n50) > 0 else 1.0
        n50_score = np.where(np.isfinite(n50), -n50, worst_score)
        _, idx_n50, _ = rank_trim_by_score(n50_score, trim_pct=5.0, genome_ids=gids)
        drop_n50 = {gids[i] for i in idx_n50}
        _, idx_eps, _ = rank_trim_by_score(eps_j, trim_pct=5.0, genome_ids=gids, degenerate=dec["diag"]["degenerate"])
        drop_eps = {gids[i] for i in idx_eps}
        _, idx_dex, _ = rank_trim_by_score(dex_j, trim_pct=5.0, genome_ids=gids, degenerate=dec["diag"]["degenerate"])
        drop_dex = {gids[i] for i in idx_dex}
        drop_dex_pos = {gids[i] for i in idx_dex if dex_j[i] > 0}
        _, idx_sing, _ = rank_trim_by_score(sing_m.astype(float), trim_pct=5.0, genome_ids=gids)
        drop_sing = {gids[i] for i in idx_sing}

        df_sp = df[df["species"] == sp_name].copy()
        w = df_sp["ipw_weight"].values.astype(float)
        is_tech = df_sp["physical_class_resolved"].isin(TECH_CLASSES).values
        is_intact = df_sp["physical_class_resolved"].isin(INTACT_CLASSES).values
        is_gap = (df_sp["physical_class_resolved"] == "4_ASSEMBLY_GAP_OR_CONTIG_BREAK").values
        is_pseudo = (df_sp["physical_class_resolved"] == "3_PSEUDO_OR_FRAMESHIFT").values
        is_del = df_sp["physical_class_resolved"].isin(BIO_DEL_PLUS_REP).values

        keys = list(zip(df_sp["accession"], df_sp["pankb_gene"]))
        in_c5 = np.array([k in common5_by_sp[sp_key] for k in keys], dtype=bool)

        def eval_mask(mask_sel: np.ndarray, eval_sub: np.ndarray, mname: str, mtype: str, drop_pct: float, target_list: list):
            ws = w[eval_sub]; sel = mask_sel[eval_sub]
            ts = is_tech[eval_sub]; ints = is_intact[eval_sub]; gs = is_gap[eval_sub]; ps = is_pseudo[eval_sub]; ds = is_del[eval_sub]
            target_list.append({
                "species": sp_name, "method": mname, "method_type": mtype,
                "genomes_dropped_pct": drop_pct, "n_eval_loci": int(eval_sub.sum()),
                "ipw_tech_recall_pct": 100.0 * ws[sel & ts].sum() / ws[ts].sum() if ws[ts].sum() > 0 else np.nan,
                "ipw_intact_recall_pct": 100.0 * ws[sel & ints].sum() / ws[ints].sum() if ws[ints].sum() > 0 else np.nan,
                "ipw_gap_recall_pct": 100.0 * ws[sel & gs].sum() / ws[gs].sum() if ws[gs].sum() > 0 else np.nan,
                "ipw_pseudo_affected_pct": 100.0 * ws[sel & ps].sum() / ws[ps].sum() if ws[ps].sum() > 0 else np.nan,
                "ipw_asmsupp_del_collateral_pct": 100.0 * ws[sel & ds].sum() / ws[ds].sum() if ws[ds].sum() > 0 else np.nan,
                "ipw_precision_tech_pct": 100.0 * ws[sel & ts].sum() / ws[sel].sum() if ws[sel].sum() > 0 else np.nan,
            })

        all_mask = np.ones(len(df_sp), dtype=bool)
        for mname, dset in [
            ("CheckM >= 90%, contam < 5% (measured)", cm_drop_meas(90.0, 5.0)),
            ("CheckM >= 95%, contam < 5% (measured)", cm_drop_meas(95.0, 5.0)),
            ("CheckM >= 98%, contam < 5% (measured)", cm_drop_meas(98.0, 5.0)),
            ("CheckM >= 90%, contam < 5% (strict)", cm_drop_strict(90.0, 5.0)),
            ("CheckM >= 95%, contam < 5% (strict)", cm_drop_strict(95.0, 5.0)),
            ("CheckM >= 98%, contam < 5% (strict)", cm_drop_strict(98.0, 5.0)),
            ("Contig N50 (bottom 5%)", drop_n50),
            ("Global dropout rate (top 5%)", drop_eps),
            ("Local-excess dropout (top 5%)", drop_dex),
            ("Local-excess dropout > 0 (<=5%)", drop_dex_pos),
            ("Singleton-count rank (top 5%)", drop_sing),
        ]:
            in_d = df_sp["accession"].isin(dset).values
            eval_mask(in_d, all_mask, mname, "Genome-level filter", 100.0 * len(dset) / N, qc_sp_rows)
            eval_mask(in_d, in_c5, mname, "Genome-level filter", 100.0 * len(dset) / N, qc_common_rows)

        for md, mlabel in [
            ("roary_pgap", "Roary 3.13.0 (PGAP, same 636)"),
            ("off", "Panaroo 1.8.1 (PGAP, refind=off)"),
            ("strict", "Panaroo 1.8.1 (PGAP, refind=strict)"),
            ("strict_patched", "Panaroo 1.8.1 (PGAP, strict patched)"),
            ("def", "Panaroo 1.8.1 (PGAP, refind=default)"),
        ]:
            lk = pr_lookup.get((sp_key, md), {})
            in_map = np.array([k in lk for k in keys], dtype=bool)
            rescued = np.array([lk[k][0] if k in lk else False for k in keys], dtype=bool)
            eval_mask(rescued, in_map, mlabel, "Independent pipeline (locus-level)", 0.0, qc_sp_rows)
            eval_mask(rescued, in_c5, mlabel, "Independent pipeline (locus-level)", 0.0, qc_common_rows)

    df_qc_sp = pd.DataFrame(qc_sp_rows)
    df_qc_c5 = pd.DataFrame(qc_common_rows)
    df_qc_sp.to_csv(os.path.join(RES_DIR, "v8_2_species_qc_benchmark_permode.csv"), index=False)
    df_qc_c5.to_csv(os.path.join(RES_DIR, "v8_2_species_qc_benchmark_common5.csv"), index=False)

    def agg_t3(d: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for (mname, mtype), grp in d.groupby(["method", "method_type"], sort=False):
            rows.append({
                "method": mname, "method_type": mtype,
                "med_genomes_dropped_pct": float(grp["genomes_dropped_pct"].median()),
                "med_tech_recall_pct": float(grp["ipw_tech_recall_pct"].median()),
                "med_intact_cds_recall_pct": float(grp["ipw_intact_recall_pct"].median()),
                "med_assembly_gap_recall_pct": float(grp["ipw_gap_recall_pct"].median()),
                "med_pseudo_affected_pct": float(grp["ipw_pseudo_affected_pct"].median()),
                "med_asmsupp_del_collateral_pct": float(grp["ipw_asmsupp_del_collateral_pct"].median()),
                "med_precision_tech_pct": float(grp["ipw_precision_tech_pct"].median()),
            })
        return pd.DataFrame(rows)

    df_t3_c5 = agg_t3(df_qc_c5)
    df_t3_pm = agg_t3(df_qc_sp)
    df_t3_c5.to_csv(os.path.join(RES_DIR, "v8_2_table3_noncircular_qc_benchmark_common5.csv"), index=False)
    df_t3_pm.to_csv(os.path.join(RES_DIR, "v8_2_table3_noncircular_qc_benchmark_permode.csv"), index=False)

    df_t4 = pr_sum.copy()
    df_t4.to_csv(os.path.join(RES_DIR, "v8_2_table4_six_pipeline_comparison.csv"), index=False)

    sc_pld = pd.to_numeric(sc_meta["Ploidy"], errors="coerce")
    sc_v = sc_meta[sc_pld.notna()].copy()
    sc_eps_trim = sc_v["trimmed_eps_5pct"].astype(bool)
    sc_dex_trim = sc_v["trimmed_dex_k3_5pct"].astype(bool)
    sc_hap = sc_pld[sc_pld.notna()] == 1
    or_hap_eps, p_hap_eps = fisher_exact([[int((sc_eps_trim & sc_hap).sum()), int((~sc_eps_trim & sc_hap).sum())],
                                          [int((sc_eps_trim & ~sc_hap).sum()), int((~sc_eps_trim & ~sc_hap).sum())]])
    or_hap_dex, p_hap_dex = fisher_exact([[int((sc_dex_trim & sc_hap).sum()), int((~sc_dex_trim & sc_hap).sum())],
                                          [int((sc_dex_trim & ~sc_hap).sum()), int((~sc_dex_trim & ~sc_hap).sum())]])

    map_summary = {}
    for md, g in pr_paired.groupby("mode"):
        gm = g[g["panaroo_status"] != "unmapped_in_panaroo"]
        map_summary[md] = {
            "n_total": int(len(g)),
            "n_mapped": int(len(gm)),
            "n_exact_tag": int((gm["mapping_method"] == "exact_refseq_locus_tag").sum()),
            "n_blast_fallback": int((gm["mapping_method"] == "blastp_fallback_85id_75cov").sum()),
            "pct_blast_fallback_of_mapped": float(100.0 * (gm["mapping_method"] == "blastp_fallback_85id_75cov").mean()),
            "n_ambiguous_any_in_common": int((g["in_common_mapped"] & g["mapping_ambiguous_any"].astype(bool)).sum()),
        }

    master = {
        "version": "8.2",
        "v8_2_reconciliation": {
            "total_expected_cells": int(len(df_all)),
            "analyzed_protein_coding_cells": int(len(df)),
            "excluded_no_query_cells": int(len(df_excl)),
            "total_sampled_genomes": int(len(manifest)),
            "genomes_with_absences": int(df["accession"].nunique()),
            "class1_frame_inconsistent_violations": n_c1_bad_frame,
            "stage1_counts": df_all["physical_class_1flank"].value_counts().to_dict(),
            "stage2_counts": df_all["physical_class_resolved"].value_counts().to_dict(),
            "c3_evidence_tier_counts": df[df["physical_class_resolved"] == "3_PSEUDO_OR_FRAMESHIFT"]["c3_evidence_tier"].value_counts().to_dict(),
            "species_medians_and_ranges": sp_medians,
            "ecoli_ipw_weight_share_pct": float(df_t1.loc[df_t1["species"] == "Escherichia coli", "ipw_weight_share_pct"].iloc[0]),
        },
        "class1_pankb_mechanism": c1_json,
        "class2_direct_69loci_audit": c2_direct,
        "native_essentiality_pooled": {
            "stage1_excl_unresolved_mh": mh_pool_s1_res,
            "stage1_all_loci_mh": mh_pool_s1_all,
            "stage2_tech_mh": mh_pool_s2_tech,
            "intact_only_mh": mh_pool_intact,
            "stage1_del_mh": mh_pool_s1_del,
            "stage2_del_mh": mh_pool_s2_del,
            "stage2_clean_excl_dw503_and_3misasm_tech_mh": mh_clean_s2_tech,
            "stage2_clean_excl_dw503_and_3misasm_del_mh": mh_clean_s2_del,
            "neurospora_primary_resolved870_mh": nc_res_mh,
            "neurospora_sensitivity_all910_mh": nc_all_mh,
        },
        "six_pipeline_totals": df_t4.groupby("pipeline")[["n_near_core_clusters", "n_absence_loci", "class1_intact_cds", "class1b_divergent_intact", "class2_unannotated_orf", "class3_pseudo_fs", "class3b_length_boundary_uncertain", "class4_gap_break", "class5_syntenic_del", "class6_unresolved"]].sum().to_dict("index"),
        "five_pipeline_paired_recovery": pr_pbench.to_dict("records"),
        "paired_mapping_summary": map_summary,
        "panaroo_strict_vs_patched_audit": {
            "stock_strict_totals": sp_audit.get("stock_strict", {}).get("totals_10species", {}),
            "patched_strict_totals": sp_audit.get("patched_strict", {}).get("totals_10species", {}),
            "signature_and_residual21_audit": sp_sig_audit,
        },
        "class3_homopolymer_tech_recurrence_forensics": c3_forensics,
        "scerevisiae_1011": {
            "n_genomes": int(len(sc_meta)),
            "eps_haploid_trimmed": f"{int((sc_eps_trim & sc_hap).sum())}/{int(sc_eps_trim.sum())}",
            "eps_haploid_or": float(or_hap_eps), "eps_haploid_p": float(p_hap_eps),
            "dex_haploid_trimmed": f"{int((sc_dex_trim & sc_hap).sum())}/{int(sc_dex_trim.sum())}",
            "dex_haploid_or": float(or_hap_dex), "dex_haploid_p": float(p_hap_dex),
        },
    }
    out_json = os.path.join(RES_DIR, "v8_2_master_verified_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"\nDONE PanVis v8.2 Master Analysis in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
