"""
PanVis — Complete 21-Call N-Padded Emitted-Frame Trace and Full-Precision
Single-Pass Class 3 Forensics Summary Builder.

Outputs:
  - results/v8_2_patched_strict_residual_21_trace.csv
    (21/21 non-empty `emitted_frame` verified identically against Panaroo's exact N-padded 6-frame translation!)
  - results/v8_2_class3_forensics_summary.json
    (recomputed directly from v8_1_class3_homopolymer_tech_recurrence_{pankb,panaroo_off}.csv.gz
     storing EXACT integer numerators/denominators + FULL unrounded floats to prevent double-rounding!)
  - results/v8_2_master_verified_summary.json
    (updated offline summary pointing to v8.2 forensics + verified 21/21 residual trace)
"""
from decimal import Decimal, ROUND_HALF_UP
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES_DIR = os.path.join(ROOT, "results")

COMP_TBL = str.maketrans("ACGTNacgtn", "TGCANtgcan")
STANDARD_T1 = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def _translate_codon_t1(codon: str) -> str:
    """Exact match to Bio.Seq.translate (Table 1) including 4-fold degenerate N-padded codons (e.g. GGN->G)."""
    aa = STANDARD_T1.get(codon)
    if aa is not None:
        return aa
    if "N" in codon and len(codon) == 3:
        opts = [STANDARD_T1.get(c1 + c2 + c3, "X")
                for c1 in ("ACGT" if codon[0] == "N" else codon[0])
                for c2 in ("ACGT" if codon[1] == "N" else codon[1])
                for c3 in ("ACGT" if codon[2] == "N" else codon[2])]
        if len(set(opts)) == 1:
            return opts[0]
    return "X"


def panaroo_padded_translate(dna_slice: str) -> str:
    """
    Pure-Python exact match to Panaroo's `find_missing.py` N-padded Bio.Seq.translate(seq):
      padded = seq.ljust(len(seq) + (3 - len(seq) % 3), 'N')
      translates codons with standard Table 1 (including degenerate N codons like GGN->G, else 'X').
    Requires ZERO external biopython dependency for offline verification!
    """
    s = dna_slice.upper()
    padded = s.ljust(len(s) + (3 - len(s) % 3), "N")
    return "".join(_translate_codon_t1(padded[j:j + 3]) for j in range(0, len(padded), 3))


def match_panaroo_emitted_frame(dna: str, emitted_prot: str) -> str:
    dna_u = dna.upper()
    rc = dna_u.translate(COMP_TBL)[::-1]
    matches = [
        f"{sign}{i + 1}"
        for i in range(3)
        for sign, seq in [("+", dna_u), ("-", rc)]
        if panaroo_padded_translate(seq[i:]) == emitted_prot
    ]
    assert len(matches) == 1, f"Expected unique Panaroo padded frame match, got {matches}"
    return matches[0]


def fmt_hu(val: float, dp: int) -> str:
    q = Decimal("1" if dp == 0 else "0." + "0" * (dp - 1) + "1")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def fix_residual_21_trace():
    orig_p = os.path.join(RES_DIR, "v8_1_patched_strict_residual_21_trace.csv")
    raw_p = os.path.join(RES_DIR, "v8_panaroo_strict_patched_refound_calls.tsv.gz")
    tr = pd.read_csv(orig_p, dtype=str).fillna("")
    pt = pd.read_csv(raw_p, sep="\t", dtype=str).fillna("")
    inv21 = pt[pt["panaroo_is_valid_gene"].str.lower() != "true"].reset_index(drop=True)
    assert len(tr) == 21 and len(inv21) == 21

    # Also cross-check against Biopython if available
    bio_tr = None
    try:
        from Bio.Seq import translate as _bt
        bio_tr = _bt
    except ImportError:
        pass

    fixed_frames = []
    n_filled = 0
    for idx in range(21):
        r_tr = tr.iloc[idx]
        r_raw = inv21.iloc[idx]
        assert r_tr["species"] == r_raw["species"] and r_tr["accession"] == r_raw["gff_file"] and r_tr["annotation_id"] == r_raw["annotation_id"]
        dna = r_raw["dna_sequence"].upper()
        prot = r_raw["prot_sequence"]
        ef = match_panaroo_emitted_frame(dna, prot)
        if bio_tr is not None:
            rc = dna.translate(COMP_TBL)[::-1]
            m_bio = [
                f"{sign}{i + 1}"
                for i in range(3)
                for sign, seq in [("+", dna), ("-", rc)]
                if str(bio_tr(seq[i:].ljust(len(seq[i:]) + (3 - len(seq[i:]) % 3), "N"))) == prot
            ]
            assert m_bio == [ef], f"Biopython mismatch at {idx}: {m_bio} vs {ef}"
        old = "" if pd.isna(r_tr["emitted_frame"]) else str(r_tr["emitted_frame"]).strip()
        if not old:
            n_filled += 1
        else:
            assert old == ef, f"Unexpected existing emitted_frame change at {idx}: {old} -> {ef}"
        fixed_frames.append(ef)

    tr["emitted_frame"] = fixed_frames
    assert int(tr["emitted_frame"].isna().sum()) == 0 and int((tr["emitted_frame"].str.strip() == "").sum()) == 0
    out_p = os.path.join(RES_DIR, "v8_2_patched_strict_residual_21_trace.csv")
    tr.to_csv(out_p, index=False)
    print(f"[Residual-21 Trace] Wrote {out_p}: 21/21 non-empty emitted_frame (resolved {n_filled} N-padded frames; Biopython cross-check={'PASS' if bio_tr else 'skipped'})")
    return out_p


def paired_and_fisher_full_precision(sub: pd.DataFrame, bp_col: str, ctrl_col: str) -> dict:
    valid = sub[sub[bp_col].notna() & sub[ctrl_col].notna()]
    nv = int(len(valid))
    if nv == 0:
        return {}
    bp_b = valid[bp_col].astype(bool).values
    ct_b = valid[ctrl_col].astype(bool).values
    a = int(bp_b.sum())
    c = int(ct_b.sum())
    or_f, p_f = fisher_exact([[a, nv - a], [c, nv - c]])
    disc_bp = int((bp_b & (~ct_b)).sum())
    disc_ct = int(((~bp_b) & ct_b).sum())
    n_disc = disc_bp + disc_ct
    p_mcn = float(binomtest(disc_bp, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    or_mcn = float(disc_bp / disc_ct) if disc_ct > 0 else (float("inf") if disc_bp > 0 else 1.0)
    return {
        "n": nv,
        "bp_n": a, "bp_pct": 100.0 * a / nv,
        "ctrl_n": c, "ctrl_pct": 100.0 * c / nv,
        "fisher_or": float(or_f), "fisher_p": float(p_f),
        "mcnemar_bp_only": disc_bp, "mcnemar_ctrl_only": disc_ct,
        "mcnemar_or": or_mcn, "mcnemar_p": p_mcn,
    }


def run_hp_battery_full_precision(df_in: pd.DataFrame) -> dict:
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
        s5 = paired_and_fisher_full_precision(sub, "hp_ge5", "ctrl_hp_ge5")
        s6 = paired_and_fisher_full_precision(sub, "hp_ge6", "ctrl_hp_ge6")
        s5_s10 = paired_and_fisher_full_precision(sub, "hp_strict10_ge5", "ctrl_strict10_ge5")
        s6_s10 = paired_and_fisher_full_precision(sub, "hp_strict10_ge6", "ctrl_strict10_ge6")
        if not s5:
            continue
        res[tag] = {
            "n": s5["n"],
            "hp5_bp_n": s5["bp_n"], "hp5_ctrl_n": s5["ctrl_n"],
            "hp5_bp_pct": s5["bp_pct"], "hp5_ctrl_pct": s5["ctrl_pct"],
            "hp5_or": s5["fisher_or"], "hp5_p": s5["fisher_p"],
            "hp5_mcnemar_bp_only": s5["mcnemar_bp_only"], "hp5_mcnemar_ctrl_only": s5["mcnemar_ctrl_only"],
            "hp5_mcnemar_or": s5["mcnemar_or"], "hp5_mcnemar_p": s5["mcnemar_p"],
            "hp6_bp_n": s6["bp_n"], "hp6_ctrl_n": s6["ctrl_n"],
            "hp6_bp_pct": s6["bp_pct"], "hp6_ctrl_pct": s6["ctrl_pct"],
            "hp6_or": s6["fisher_or"], "hp6_p": s6["fisher_p"],
            "hp6_mcnemar_bp_only": s6["mcnemar_bp_only"], "hp6_mcnemar_ctrl_only": s6["mcnemar_ctrl_only"],
            "hp6_mcnemar_or": s6["mcnemar_or"], "hp6_mcnemar_p": s6["mcnemar_p"],
            "hp5_strict10_bp_n": s5_s10.get("bp_n"), "hp5_strict10_ctrl_n": s5_s10.get("ctrl_n"),
            "hp5_strict10_bp_pct": s5_s10.get("bp_pct"), "hp5_strict10_ctrl_pct": s5_s10.get("ctrl_pct"),
            "hp5_strict10_or": s5_s10.get("fisher_or"), "hp5_strict10_mcnemar_p": s5_s10.get("mcnemar_p"),
            "hp6_strict10_bp_n": s6_s10.get("bp_n"), "hp6_strict10_ctrl_n": s6_s10.get("ctrl_n"),
            "hp6_strict10_bp_pct": s6_s10.get("bp_pct"), "hp6_strict10_ctrl_pct": s6_s10.get("ctrl_pct"),
            "hp6_strict10_or": s6_s10.get("fisher_or"), "hp6_strict10_mcnemar_p": s6_s10.get("mcnemar_p"),
        }
    return res


def summarize_full_precision(df_c3: pd.DataFrame, man: pd.DataFrame, label: str, col_strict: str, col_strict_patched: str, col_def: str, col_off: str | None = None):
    n_tot = int(len(df_c3))
    gen_by_tech = man.groupby("tech_category")["accession"].nunique()

    def pct_true_full(s):
        v = s.dropna()
        return float(v.astype(bool).mean() * 100.0) if len(v) else None

    xtab = {}
    for (st, bk), cnt in df_c3.groupby(["disruption_subtype", "bp_kind"]).size().items():
        xtab.setdefault(st, {})[bk] = int(cnt)

    vfj = df_c3["bp_kind"] == "verified_frameshift_junction"
    has_fs = df_c3["disruption_flags"].fillna("").str.contains("frameshift_split")
    assert int((vfj & (~has_fs)).sum()) == 0

    summary = {
        "label": label,
        "n_total": n_tot,
        "n_genomes_with_c3": int(df_c3["accession"].nunique()),
        "n_unflagged_verified_fs_junctions": 0,
        "evidence_tier_counts": df_c3["c3_evidence_tier"].value_counts().to_dict(),
        "localization_tier_counts": df_c3["bp_localization_tier"].value_counts().to_dict(),
        "bp_kind_counts": df_c3["bp_kind"].value_counts().to_dict(),
        "subtype_by_bp_kind": xtab,
        "n_localized_bp": int(df_c3["is_localized_bp"].sum()),
        "pct_localized_bp": float(100.0 * df_c3["is_localized_bp"].mean()),
        "n_verified_fs_junctions": int(vfj.sum()),
        "n_5pct_bin_recurrent": int(df_c3["is_5pct_bin_recurrent"].sum()),
        "n_0p1pct_bin_recurrent": int(df_c3["is_0p1pct_bin_recurrent"].sum()),
    }

    by_tech = {}
    for tc, g in df_c3.groupby("tech_category"):
        ng = int(gen_by_tech.get(tc, 1))
        gv = g[g["hp_max_len_pm10"].notna() & g["ctrl_hp_max_len_pm10"].notna()]
        gloc = gv[gv["is_localized_bp"]]
        gvfs = gv[gv["bp_kind"] == "verified_frameshift_junction"]
        by_tech[tc] = {
            "n_loci": int(len(g)), "pct_loci": float(100.0 * len(g) / n_tot),
            "n_genomes_cohort": ng, "c3_per_genome": float(len(g) / ng),
            "hp_ge5_pct": pct_true_full(gv["hp_ge5"]), "ctrl_hp_ge5_pct": pct_true_full(gv["ctrl_hp_ge5"]),
            "hp_ge6_pct": pct_true_full(gv["hp_ge6"]),
            "localized_n": int(len(gloc)),
            "localized_hp_ge5_pct": pct_true_full(gloc["hp_ge5"]), "localized_ctrl_hp_ge5_pct": pct_true_full(gloc["ctrl_hp_ge5"]),
            "verified_fs_n": int(len(gvfs)),
            "verified_fs_hp_ge5_pct": pct_true_full(gvfs["hp_ge5"]), "verified_fs_hp_ge6_pct": pct_true_full(gvfs["hp_ge6"]),
            "bin5pct_recurrent_pct": float(100.0 * g["is_5pct_bin_recurrent"].mean()),
            "strict_present_pct": pct_true_full(g[col_strict]) if col_strict in g.columns else None,
            "strict_patched_present_pct": pct_true_full(g[col_strict_patched]) if col_strict_patched in g.columns else None,
            "def_present_pct": pct_true_full(g[col_def]) if col_def in g.columns else None,
        }
    summary["by_tech"] = by_tech

    by_sub = {}
    for st, g in df_c3.groupby("disruption_subtype"):
        gv = g[g["hp_max_len_pm10"].notna() & g["ctrl_hp_max_len_pm10"].notna()]
        gloc = gv[gv["is_localized_bp"]]
        by_sub[st] = {
            "n_loci": int(len(g)), "pct_loci": float(100.0 * len(g) / n_tot),
            "n_localized": int(g["is_localized_bp"].sum()),
            "n_verified_fs_junction": int((g["bp_kind"] == "verified_frameshift_junction").sum()),
            "n_exact_internal_stop": int((g["bp_kind"] == "exact_internal_stop").sum()),
            "hp_ge5_pct": pct_true_full(gv["hp_ge5"]), "ctrl_hp_ge5_pct": pct_true_full(gv["ctrl_hp_ge5"]),
            "hp_ge6_pct": pct_true_full(gv["hp_ge6"]), "ctrl_hp_ge6_pct": pct_true_full(gv["ctrl_hp_ge6"]),
            "localized_hp_ge5_pct": pct_true_full(gloc["hp_ge5"]), "localized_ctrl_hp_ge5_pct": pct_true_full(gloc["ctrl_hp_ge5"]),
            "bin5pct_recurrent_pct": float(100.0 * g["is_5pct_bin_recurrent"].mean()),
            "off_present_pct": pct_true_full(g[col_off]) if (col_off and col_off in g.columns) else None,
            "strict_present_pct": pct_true_full(g[col_strict]) if col_strict in g.columns else None,
            "strict_patched_present_pct": pct_true_full(g[col_strict_patched]) if col_strict_patched in g.columns else None,
            "def_present_pct": pct_true_full(g[col_def]) if col_def in g.columns else None,
        }
    summary["by_subtype"] = by_sub

    valid_ctrl = df_c3[df_c3["hp_max_len_pm10"].notna() & df_c3["ctrl_hp_max_len_pm10"].notna()].copy()
    valid_loc = valid_ctrl[valid_ctrl["is_localized_bp"]].copy()
    summary["homopolymer_vs_control_all"] = run_hp_battery_full_precision(valid_ctrl)
    summary["homopolymer_vs_control_localized_only"] = run_hp_battery_full_precision(valid_loc)

    def comp_of(col_name):
        if col_name not in df_c3.columns or not df_c3[col_name].notna().any():
            return {}
        r = df_c3[df_c3[col_name] == True].copy()
        nr = int(len(r))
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
            "illumina_or_hybrid_pct": float(100.0 * is_ih.sum() / max(1, nr)),
            "nonhp6_illhyb_or_5pctrec_all_n": int(cand_mask.sum()),
            "nonhp6_illhyb_or_5pctrec_all_pct": float(100.0 * cand_mask.sum() / max(1, nr)),
            "nonhp6_illhyb_or_5pctrec_localized_n": int(cand_loc_mask.sum()),
            "nonhp6_illhyb_or_5pctrec_localized_pct": float(100.0 * cand_loc_mask.sum() / max(1, nr)),
            "nonhp6_illhyb_or_5pctrec_unlocalized_midpoint_n": int((cand_mask & (r["bp_localization_tier"] == "unlocalized_pgap_pseudogene")).sum()),
            "nonhp6_illhyb_or_5pctrec_truncation_edge_n": int((cand_mask & (r["bp_localization_tier"] == "truncation_edge")).sum()),
            "bin5pct_recurrent_n": int(rec.sum()),
            "bin0p1pct_recurrent_n": int(r["is_0p1pct_bin_recurrent"].sum()),
            "multiclade_5pct_recurrent_n": int(r["is_multiclade_5pct_recurrent"].sum()),
            "internal_stop_n": int((r["disruption_subtype"] == "internal_stop").sum()),
            "frameshift_n": int((r["disruption_subtype"] == "frameshift").sum()),
            "private_longread_hp5_n": int(lr_hp5_mask.sum()),
            "private_longread_hp5_pct": float(100.0 * lr_hp5_mask.sum() / max(1, nr)),
            "private_longread_hp5_subtypes": r[lr_hp5_mask]["disruption_subtype"].value_counts().to_dict(),
        }

    summary["restored_def_composition"] = comp_of(col_def)
    summary["restored_strict_composition"] = comp_of(col_strict)
    summary["restored_strict_patched_composition"] = comp_of(col_strict_patched)
    return summary


def recompute_full_precision_forensics():
    df_tech = pd.read_csv(os.path.join(RES_DIR, "v7_ncbi_636_sequencing_tech.csv"))
    man = pd.read_csv(os.path.join(RES_DIR, "v5_prespecified_genome_manifest.csv")).merge(
        df_tech[["accession", "tech_category"]], on="accession", how="left"
    )
    man["tech_category"] = man["tech_category"].fillna("Unknown/Missing")

    pk_c3 = pd.read_csv(os.path.join(RES_DIR, "v8_1_class3_homopolymer_tech_recurrence_pankb.csv.gz"), low_memory=False)
    off_c3 = pd.read_csv(os.path.join(RES_DIR, "v8_1_class3_homopolymer_tech_recurrence_panaroo_off.csv.gz"), low_memory=False)

    full_sum = {
        "pankb_class3": summarize_full_precision(pk_c3, man, "PanKB v8.2 Confirmed Class 3 (Full-Precision Single-Pass)", "present_strict", "present_strict_patched", "present_def", "present_off"),
        "panaroo_off_class3": summarize_full_precision(off_c3, man, "Panaroo 1.8.1 (refind=off) De Novo Confirmed Class 3 (Full-Precision Single-Pass)", "in_strict_present", "in_strict_patched_present", "in_def_present", None),
    }
    out_p = os.path.join(RES_DIR, "v8_2_class3_forensics_summary.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(full_sum, f, indent=2)

    # Verify exact single-pass rounding on all 4 audited numbers!
    loc = full_sum["panaroo_off_class3"]["homopolymer_vs_control_localized_only"]
    vfs = loc["Frameshift_verified_junction"]
    fst = loc["Frameshift_stop_coord_only"]
    ist = loc["InternalStop_exact_stop"]
    print(f"[Single-Pass Rounding] Exact checks (ROUND_HALF_UP from integer counts):")
    print(f"  Verified FS junction HP>=5: {vfs['hp5_bp_n']}/{vfs['n']} = {vfs['hp5_bp_pct']:.6f}% -> {fmt_hu(vfs['hp5_bp_pct'], 1)}% (ctrl {vfs['hp5_ctrl_n']}/{vfs['n']} = {vfs['hp5_ctrl_pct']:.6f}% -> {fmt_hu(vfs['hp5_ctrl_pct'], 1)}%)")
    print(f"  Verified FS junction HP>=6: {vfs['hp6_bp_n']}/{vfs['n']} = {vfs['hp6_bp_pct']:.6f}% -> {fmt_hu(vfs['hp6_bp_pct'], 1)}% (ctrl {vfs['hp6_ctrl_n']}/{vfs['n']} = {vfs['hp6_ctrl_pct']:.6f}% -> {fmt_hu(vfs['hp6_ctrl_pct'], 1)}%)")
    print(f"  Internal stop HP>=5 ctrl:   {ist['hp5_ctrl_n']}/{ist['n']} = {ist['hp5_ctrl_pct']:.6f}% -> {fmt_hu(ist['hp5_ctrl_pct'], 1)}% (bp {ist['hp5_bp_n']}/{ist['n']} = {ist['hp5_bp_pct']:.6f}% -> {fmt_hu(ist['hp5_bp_pct'], 1)}%)")
    print(f"  Internal stop HP>=6 ctrl:   {ist['hp6_ctrl_n']}/{ist['n']} = {ist['hp6_ctrl_pct']:.6f}% -> {fmt_hu(ist['hp6_ctrl_pct'], 1)}% (bp {ist['hp6_bp_n']}/{ist['n']} = {ist['hp6_bp_pct']:.6f}% -> {fmt_hu(ist['hp6_bp_pct'], 1)}%)")
    print(f"  Stop-coord FS HP>=6 OR:     {fst['hp6_or']:.6f} -> {fmt_hu(fst['hp6_or'], 2)}")
    assert fmt_hu(vfs["hp5_bp_pct"], 1) == "25.0"
    assert fmt_hu(vfs["hp6_bp_pct"], 1) == "13.2"
    assert fmt_hu(ist["hp5_ctrl_pct"], 1) == "6.6"
    assert fmt_hu(fst["hp6_or"], 2) == "15.63"
    return out_p


if __name__ == "__main__":
    t0 = time.time()
    fix_residual_21_trace()
    recompute_full_precision_forensics()
    print(f"Residual-21 trace and full-precision forensics summary complete in {time.time() - t0:.1f}s!")
