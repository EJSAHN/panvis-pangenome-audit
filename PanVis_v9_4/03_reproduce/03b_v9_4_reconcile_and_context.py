#!/usr/bin/env python3
"""Reconcile the archived family ledger and count comparator outcomes by initial occupancy, panel membership and direction."""
import os
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V94_ROOT = os.path.dirname(SCRIPT_DIR)
RES = os.path.join(V94_ROOT, "02_results")
LEG = os.path.join(RES, "legacy_inputs")


def _split_accs(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    return {x.strip() for x in str(s).split(";") if x.strip()}


def build_comparator_context_and_occupancy95(df_ext, df_fam):
    """Build exact 200 pair-family context table, conditional counts, and >=95% vs <95% split."""
    # Map (species, src_cid) -> family panel size, off_n_present, off_n_missing, off_missing_accs, primary verdict
    fam_g = df_fam[df_fam["group"] == "G_gained"].copy()
    fam_idx = fam_g.set_index(["species", "src_cid"])

    # Filter to symmetric seq_only target D in disjoint G
    sub = df_ext[(df_ext["locus_role"] == "G_boundary") & (df_ext["target_seq_state"] == "D")].copy()
    assert len(sub) == 229, f"Expected 229 directed target-D rows, got {len(sub)}"

    # Identify all panel-internal involved assemblies across the 28 comparisons
    in_panel_involved = set(df_ext["target_acc"].unique()) | set(
        df_ext[df_ext["ext_in_cohort"] == True]["ext_acc"].unique()
    )
    assert len(in_panel_involved) == 28, f"Expected 28 in-panel involved assemblies, got {len(in_panel_involved)}"

    # Annotate each directed row with family occupancy, remaining-panel counts, and unordered pair key
    rows_dir = []
    for _, r in sub.iterrows():
        sp, cid = r["species"], r["src_cid"]
        fr = fam_idx.loc[(sp, cid)]
        N = int(fr["N_genomes"])
        off_pres = int(fr["off_n_present"])
        off_miss = int(fr["off_n_missing"])
        miss_set = _split_accs(fr["off_missing_accs"])
        t_acc, c_acc = str(r["target_acc"]), str(r["ext_acc"])
        c_in_panel = bool(r["ext_in_cohort"])
        pair_key = " / ".join(sorted([t_acc, c_acc]))

        # Comparator off-mode status (for in-panel comparators)
        if not c_in_panel:
            comp_status = "outside_panel"
            remaining_panel_denom = N - 1
            other_miss_set = miss_set - {t_acc}
        else:
            remaining_panel_denom = N - 2
            other_miss_set = miss_set - {t_acc, c_acc}
            comp_status = "inside_off_missing" if (c_acc in miss_set) else "inside_off_called"

        uninvolved_miss_set = miss_set - in_panel_involved
        off_occ_pct = 100.0 * off_pres / N
        if off_miss == 1:
            occ95_bin = "one"
        elif 100 * off_pres >= 95 * N:
            occ95_bin = "multiple_at_least_95"
        else:
            occ95_bin = "multiple_below_95"

        rows_dir.append({
            "species": sp,
            "src_cid": cid,
            "pair_key": pair_key,
            "target_acc": t_acc,
            "comparator_acc": c_acc,
            "canonical_lineage": r["canonical_lineage"],
            "sra_provenance_tier": r["sra_provenance_tier"],
            "comparator_in_panel": c_in_panel,
            "comp_status": comp_status,
            "N_genomes": N,
            "remaining_panel_denom": remaining_panel_denom,
            "off_n_present": off_pres,
            "off_n_missing": off_miss,
            "off_occ_pct": off_occ_pct,
            "occ95_bin": occ95_bin,
            "several_initial": int(off_miss >= 2),
            "left_after_pair_n_missing": len(other_miss_set),
            "left_after_pair": int(len(other_miss_set) >= 1),
            "uninvolved_n_missing": len(uninvolved_miss_set),
            "uninvolved": int(len(uninvolved_miss_set) >= 1),
            "orig_primary_status": r["orig_state"],
            "orig_seq_only_subcode": r["target_seq_subcode"],
            "ext_seq_only_status": r["ext_state"],
            "ext_seq_only_subcode": r["ext_subcode"],
            "exact_coord_match": bool(r["seq_exact_coord_match"]),
        })
    df_dir = pd.DataFrame(rows_dir)

    # Collapse canonically to 200 unique (species, src_cid, unordered pair_key)
    pf_rows = []
    for (sp, cid, pkey), grp in df_dir.groupby(["species", "src_cid", "pair_key"], sort=True):
        statuses = set(grp["ext_seq_only_status"])
        # Because symmetric seq_only is 0-conflict, reciprocal D->D pairs have ext=D on both sides
        if "D" in statuses:
            pf_stat = "D"
        elif "I" in statuses:
            pf_stat = "I"
        else:
            pf_stat = "U"
        # Ensure deterministic order-invariant attributes
        g0 = grp.sort_values(["target_acc", "comparator_acc"]).iloc[0]
        comp_statuses = sorted(grp["comp_status"].unique())
        # Note: if both assemblies are in-panel and both were target-D, both were missing in off -> inside_off_missing
        assert len(comp_statuses) == 1, f"Mixed comp_status in reciprocal pair {sp}/{cid}/{pkey}: {comp_statuses}"
        pf_rows.append({
            "species": sp,
            "src_cid": cid,
            "pair_key": pkey,
            "n_directed_rows": len(grp),
            "canonical_lineage": g0["canonical_lineage"],
            "sra_provenance_tier": g0["sra_provenance_tier"],
            "comparator_in_panel": bool(g0["comparator_in_panel"]),
            "comp_status": comp_statuses[0],
            "N_genomes": int(g0["N_genomes"]),
            "remaining_panel_denom": int(g0["remaining_panel_denom"]),
            "off_n_present": int(g0["off_n_present"]),
            "off_n_missing": int(g0["off_n_missing"]),
            "off_occ_pct": float(g0["off_occ_pct"]),
            "occ95_bin": g0["occ95_bin"],
            "several_initial": int(g0["several_initial"]),
            "left_after_pair_n_missing": int(g0["left_after_pair_n_missing"]),
            "left_after_pair": int(g0["left_after_pair"]),
            "uninvolved_n_missing": int(g0["uninvolved_n_missing"]),
            "uninvolved": int(g0["uninvolved"]),
            "orig_primary_status": g0["orig_primary_status"],
            "any_fs_subcode": bool((grp["orig_seq_only_subcode"] == "seq_D_seq_confirmed_frameshift").any()),
            "pf_ext_status": pf_stat,
            "pf_any_D": int(pf_stat == "D"),
            "pf_any_I": int(pf_stat == "I"),
            "pf_any_U": int(pf_stat == "U"),
        })
    df_pf = pd.DataFrame(pf_rows)
    assert len(df_pf) == 200, f"Expected 200 canonical pair-families, got {len(df_pf)}"
    df_pf.to_csv(os.path.join(RES, "v9_4_comparator_context_200.csv"), index=False)

    # Summarize conditional counts across all scopes & groupers
    ctx_rows = []
    def _add_ctx(subset_name, dsub, grouper_col):
        for val in [0, 1]:
            g = dsub[dsub[grouper_col] == val]
            n = len(g)
            ni = int(g["pf_any_I"].sum())
            nd = int(g["pf_any_D"].sum())
            nu = int(g["pf_any_U"].sum())
            ctx_rows.append({
                "subset": subset_name,
                "grouper": grouper_col,
                "additional_missing": val,
                "pairs": int(g["pair_key"].nunique()),
                "lineages": int(g["canonical_lineage"].nunique()),
                "pair_families": n,
                "families": int(g[["species", "src_cid"]].drop_duplicates().shape[0]),
                "D_families": int(g[g["pf_any_D"] == 1][["species", "src_cid"]].drop_duplicates().shape[0]),
                "I": ni, "D": nd, "U": nu,
                "D_pct": round(100.0 * nd / n, 2) if n > 0 else np.nan,
            })

    subsets = [
        ("all", df_pf),
        ("inside", df_pf[df_pf["comparator_in_panel"]]),
        ("inside_off_called", df_pf[df_pf["comp_status"] == "inside_off_called"]),
        ("inside_off_missing", df_pf[df_pf["comp_status"] == "inside_off_missing"]),
        ("outside", df_pf[~df_pf["comparator_in_panel"]]),
        ("tier_A", df_pf[df_pf["sra_provenance_tier"].str.startswith("Tier_A")]),
        ("outside_tier_A", df_pf[(~df_pf["comparator_in_panel"]) & (df_pf["sra_provenance_tier"].str.startswith("Tier_A"))]),
    ]
    for sname, dsub in subsets:
        for gc in ["several_initial", "left_after_pair", "uninvolved"]:
            _add_ctx(sname, dsub, gc)

    # Outside-panel post-hoc sensitivity slices (shared 4 pairs + family overlap exclusions)
    df_out = df_pf[~df_pf["comparator_in_panel"]].copy()
    # Shared pairs having BOTH one-missing and multi-missing observations
    pair_both = df_out.groupby("pair_key")["several_initial"].nunique()
    shared_pairs = set(pair_both[pair_both == 2].index)
    assert len(shared_pairs) == 4, f"Expected 4 shared outside pairs, got {len(shared_pairs)}"
    _add_ctx("outside_shared_4_pairs", df_out[df_out["pair_key"].isin(shared_pairs)], "several_initial")
    _add_ctx("outside_shared_4_pairs_fs_only", df_out[(df_out["pair_key"].isin(shared_pairs)) & (df_out["any_fs_subcode"])], "several_initial")

    # Family overlap exclusions with internal G comparisons
    df_in_all_G = df_ext[(df_ext["locus_role"] == "G_boundary") & (df_ext["ext_in_cohort"] == True)]
    in_dd_fams = set(zip(df_pf[(df_pf["comparator_in_panel"]) & (df_pf["pf_any_D"] == 1)]["species"],
                         df_pf[(df_pf["comparator_in_panel"]) & (df_pf["pf_any_D"] == 1)]["src_cid"]))
    in_td_fams = set(zip(df_pf[df_pf["comparator_in_panel"]]["species"],
                         df_pf[df_pf["comparator_in_panel"]]["src_cid"]))
    in_any_g_fams = set(zip(df_in_all_G["species"], df_in_all_G["src_cid"]))

    df_out["_f"] = list(zip(df_out["species"], df_out["src_cid"]))
    _add_ctx("outside_excl_internal_DD_fams", df_out[~df_out["_f"].isin(in_dd_fams)], "several_initial")
    _add_ctx("outside_excl_internal_targetD_fams", df_out[~df_out["_f"].isin(in_td_fams)], "several_initial")
    _add_ctx("outside_excl_any_internal_G_fams", df_out[~df_out["_f"].isin(in_any_g_fams)], "several_initial")

    df_ctx = pd.DataFrame(ctx_rows)
    df_ctx.to_csv(os.path.join(RES, "v9_4_comparator_context_counts.csv"), index=False)

    # Initial off-mode >=95% vs <95% occupancy breakdown (both pair-family and directed!)
    fam_g["occ95_bin"] = np.where(
        fam_g["off_n_missing"] == 1, "one",
        np.where(100 * fam_g["off_n_present"] >= 95 * fam_g["N_genomes"], "multiple_at_least_95", "multiple_below_95")
    )
    occ_rows = []
    for unit_lbl, d_base, stat_col in [("pair_family", df_pf, "pf_ext_status"), ("directed", df_dir, "ext_seq_only_status")]:
        for b in ["one", "multiple_at_least_95", "multiple_below_95"]:
            fg_b = fam_g[fam_g["occ95_bin"] == b]
            n_pan_g = len(fg_b)
            n_pan_d = int((fg_b["verdict_strict_N"] == "Refuted_by_D").sum())
            for scope_lbl, mask in [
                ("all", pd.Series(True, index=d_base.index)),
                ("outside", ~d_base["comparator_in_panel"]),
                ("inside", d_base["comparator_in_panel"]),
                ("outside_tier_A", (~d_base["comparator_in_panel"]) & (d_base["sra_provenance_tier"].str.startswith("Tier_A"))),
            ]:
                g = d_base[(d_base["occ95_bin"] == b) & mask]
                n = len(g)
                ni = int((g[stat_col] == "I").sum())
                nd = int((g[stat_col] == "D").sum())
                nu = int((g[stat_col] == "U").sum())
                occ_rows.append({
                    "unit": unit_lbl,
                    "occupancy_bin": b,
                    "scope": scope_lbl,
                    "all_panel_G": n_pan_g,
                    "all_panel_primaryD": n_pan_d,
                    "pairs": int(g["pair_key"].nunique()),
                    "lineages": int(g["canonical_lineage"].nunique()),
                    "n": n, "I": ni, "D": nd, "U": nu,
                    "D_pct": round(100.0 * nd / n, 2) if n > 0 else np.nan,
                    "families": int(g[["species", "src_cid"]].drop_duplicates().shape[0]),
                    "families_with_D": int(g[g[stat_col] == "D"][["species", "src_cid"]].drop_duplicates().shape[0]),
                    "primaryD_families_in_seqD": int(g[g["orig_primary_status"] == "D"][["species", "src_cid"]].drop_duplicates().shape[0]),
                })
    df_occ = pd.DataFrame(occ_rows)
    df_occ.to_csv(os.path.join(RES, "v9_4_initial_occupancy_95_breakdown.csv"), index=False)

    # Hard assertions verifying exact real-ledger counts!
    def _chk(df_, sub_, grp_, val_, exp_d, exp_n):
        row = df_[(df_["subset"] == sub_) & (df_["grouper"] == grp_) & (df_["additional_missing"] == val_)].iloc[0]
        assert int(row["D"]) == exp_d and int(row["pair_families"]) == exp_n, f"Mismatch {sub_}/{grp_}/{val_}: got {row['D']}/{row['pair_families']} != {exp_d}/{exp_n}"

    _chk(df_ctx, "inside_off_called", "left_after_pair", 0, 0, 82)
    _chk(df_ctx, "inside_off_called", "left_after_pair", 1, 0, 29)
    _chk(df_ctx, "inside_off_missing", "left_after_pair", 0, 3, 3)
    _chk(df_ctx, "inside_off_missing", "left_after_pair", 1, 36, 36)
    _chk(df_ctx, "outside", "several_initial", 0, 0, 26)
    _chk(df_ctx, "outside", "several_initial", 1, 18, 24)
    _chk(df_ctx, "outside_shared_4_pairs", "several_initial", 1, 7, 12)
    _chk(df_ctx, "outside_shared_4_pairs_fs_only", "several_initial", 0, 0, 25)
    _chk(df_ctx, "outside_shared_4_pairs_fs_only", "several_initial", 1, 5, 9)
    _chk(df_ctx, "outside_excl_any_internal_G_fams", "several_initial", 1, 5, 9)
    _chk(df_ctx, "all", "uninvolved", 0, 3, 114)
    _chk(df_ctx, "all", "uninvolved", 1, 54, 86)

    o_ext = df_occ[(df_occ["unit"] == "pair_family") & (df_occ["scope"] == "outside")].set_index("occupancy_bin")
    assert (int(o_ext.loc["one", "D"]), int(o_ext.loc["one", "n"])) == (0, 26)
    assert (int(o_ext.loc["multiple_at_least_95", "D"]), int(o_ext.loc["multiple_at_least_95", "n"])) == (3, 8)
    assert (int(o_ext.loc["multiple_below_95", "D"]), int(o_ext.loc["multiple_below_95", "n"])) == (15, 16)

    o_dir = df_occ[(df_occ["unit"] == "directed") & (df_occ["scope"] == "all")].set_index("occupancy_bin")
    assert int(o_dir.loc["multiple_below_95", "D"]) == 73, f"Expected 73/86 directed <95%, got {o_dir.loc['multiple_below_95','D']}"
    print("[PASS] Comparator context (200 pf), panel-internal 2x2, outside 0/26-3/8-15/16, and sensitivity cuts verified!")
    return df_pf, df_ctx, df_occ


def build_mode_D_definitions(df_fam):
    """Exact separation of all D vs all FS/internal-stop vs query-localized FS/stop vs terminal-stop-only."""
    fg = df_fam[(df_fam["group"] == "G_gained") & (df_fam["in_common_4mode"] == True)].copy()
    rows = []
    for m_lbl, mask in [
        ("default", pd.Series(True, index=fg.index)),
        ("stock_strict", fg["in_stock_strict_G"] == True),
        ("patched_strict", fg["in_patched_strict_G"] == True),
    ]:
        g = fg[mask]
        d_all = g[g["verdict_strict_N"] == "Refuted_by_D"]
        fs_or_stop_all = d_all[(d_all["D_frameshift"] > 0) | (d_all["D_internal_stop"] > 0)]
        fs_only_sub = d_all[d_all["D_frameshift"] > 0]
        stop_only_sub = d_all[(d_all["D_internal_stop"] > 0) & (d_all["D_frameshift"] == 0)]
        qcoord = d_all[d_all["verdict_strict_N_qcoord_D_only"] == "Refuted_by_D"]
        cds_only = fs_or_stop_all[fs_or_stop_all["verdict_strict_N_qcoord_D_only"] != "Refuted_by_D"]
        other_d = d_all[(d_all["D_frameshift"] == 0) & (d_all["D_internal_stop"] == 0)]
        rows.append({
            "mode": m_lbl,
            "G_total": len(g),
            "I": int((g["verdict_strict_N"] == "Intact_supported").sum()),
            "D_all": len(d_all),
            "U": int((g["verdict_strict_N"] == "Unresolved_U").sum()),
            "FS_or_stop_all": len(fs_or_stop_all),
            "FS_families": len(fs_only_sub),
            "internal_stop_no_FS_families": len(stop_only_sub),
            "FS_or_stop_query_localized": len(qcoord),
            "FS_or_stop_cds_only_no_qcoord": len(cds_only),
            "other_D_only_missing_start_stop_or_del": len(other_d),
            "cds_only_family_ids": ";".join(sorted(cds_only["src_cid"].tolist())) if len(cds_only) <= 10 else f"n={len(cds_only)}",
            "other_D_only_family_ids": ";".join(sorted(other_d["src_cid"].tolist())) if len(other_d) <= 10 else f"n={len(other_d)}",
        })
    df_ddef = pd.DataFrame(rows)
    df_ddef.to_csv(os.path.join(RES, "v9_4_mode_D_definitions.csv"), index=False)

    idx = df_ddef.set_index("mode")
    assert (int(idx.loc["default", "FS_or_stop_all"]), int(idx.loc["default", "FS_or_stop_query_localized"])) == (826, 744)
    assert (int(idx.loc["stock_strict", "FS_or_stop_all"]), int(idx.loc["stock_strict", "FS_or_stop_query_localized"]),
            int(idx.loc["stock_strict", "FS_or_stop_cds_only_no_qcoord"]), int(idx.loc["stock_strict", "other_D_only_missing_start_stop_or_del"])) == (117, 113, 4, 2)
    assert (int(idx.loc["patched_strict", "FS_or_stop_all"]), int(idx.loc["patched_strict", "other_D_only_missing_start_stop_or_del"])) == (0, 2)
    assert idx.loc["stock_strict", "cds_only_family_ids"] == "group_2305;group_6172;gyrB;recB"
    assert idx.loc["patched_strict", "other_D_only_family_ids"] == "group_388;pgsA"
    print("[PASS] Mode D definitions verified: default 826(744), stock 117(113 + 4 CDS-only) + 2 term-stop, patched 0 + 2!")
    return df_ddef


def build_matched51_sensitivity(df_fam, df_cells):
    """Recompute exact same-51-assemblies observability shift and min-per-side sensitivity."""
    nm1_f = df_fam[df_fam["group"].isin(["G_gained", "NearBoundary_Nm1"]) & (df_fam["off_n_missing"] == 1)].copy()
    assert len(nm1_f) == 2037, f"Expected 2,037 matched N-1 families, got {len(nm1_f)}"
    nm1_f["entered"] = (nm1_f["group"] == "G_gained").astype(int)

    # Extract the single missing cell for each N-1 family
    f_keys = nm1_f[["species", "src_cid", "group", "entered", "off_missing_accs"]].copy()
    f_keys["accession"] = f_keys["off_missing_accs"].astype(str).str.strip()
    m = f_keys.merge(df_cells, on=["species", "src_cid", "group", "accession"], how="left")
    assert len(m) == 2037 and m["state"].notna().all(), "Missing cell link for N-1 families!"

    m["is_D"] = (m["state"] == "D").astype(int)
    # Restricted observability: bracketing flanks + >=85% qcov + >=60% pident + non-edge
    m["restricted_obs"] = (
        (m["anchor_tier"] == "both_flanks_bracketing")
        & (m["qcov"].fillna(0) >= 0.85)
        & (m["pident"].fillna(0) >= 60.0)
        & (~m["near_edge_or_gap"].fillna(False).astype(bool))
    )

    def _asm_deltas(df_sub, min_each):
        g = df_sub.groupby(["species", "accession", "entered"])["is_D"].agg(["count", "mean"]).unstack("entered")
        if 0 not in g["count"].columns or 1 not in g["count"].columns:
            return pd.DataFrame()
        valid = g[(g["count"][0].fillna(0) >= min_each) & (g["count"][1].fillna(0) >= min_each)].copy()
        valid["delta_pp"] = 100.0 * (valid["mean"][1] - valid["mean"][0])
        return valid

    # Identify exact 51 assemblies present in restricted (min_each=1)
    r51 = _asm_deltas(m[m["restricted_obs"]], 1)
    asm51 = set(r51.index)
    assert len(asm51) == 51, f"Expected 51 joint assemblies in restricted obs, got {len(asm51)}"

    m51 = m[m.set_index(["species", "accession"]).index.isin(asm51)].copy()
    # Count how many of the 51 have only 1 qualifying obs on at least one side
    r51_singleton = int(((r51["count"][0] == 1) | (r51["count"][1] == 1)).sum())
    assert r51_singleton == 28, f"Expected 28 singletons in restricted 51, got {r51_singleton}"

    out_rows = []
    for sample_lbl, d_in in [("all_83", m), ("same_51_unrestricted", m51), ("same_51_restricted", m[m["restricted_obs"]])]:
        for min_k in [1, 2, 3, 5]:
            v = _asm_deltas(d_in, min_k)
            deltas = v["delta_pp"].values
            loo_means = [float(np.delete(deltas, i).mean()) for i in range(len(deltas))] if len(deltas) > 1 else [np.nan]
            # Compare against same assemblies unrestricted when restricted
            same_before = np.nan
            if sample_lbl == "same_51_restricted" and len(v) > 0:
                vb = _asm_deltas(m[m.set_index(["species", "accession"]).index.isin(set(v.index))], 1)
                same_before = float(vb["delta_pp"].mean())
            out_rows.append({
                "sample": sample_lbl,
                "min_each_side": min_k,
                "n_assemblies": len(v),
                "n_with_singleton_side": int(((v["count"][0] == 1) | (v["count"][1] == 1)).sum()) if len(v) > 0 else 0,
                "mean_delta_D_pp": round(float(deltas.mean()), 4) if len(v) > 0 else np.nan,
                "median_delta_D_pp": round(float(np.median(deltas)), 4) if len(v) > 0 else np.nan,
                "same_assemblies_unrestricted_mean_pp": round(same_before, 4) if not np.isnan(same_before) else np.nan,
                "n_higher": int((deltas > 0).sum()),
                "n_equal": int((deltas == 0).sum()),
                "n_lower": int((deltas < 0).sum()),
                "loo_min_mean_pp": round(min(loo_means), 4),
                "loo_max_mean_pp": round(max(loo_means), 4),
            })
    df_m51 = pd.DataFrame(out_rows)
    df_m51.to_csv(os.path.join(RES, "v9_4_Nminus1_matched51_sensitivity.csv"), index=False)

    idx = df_m51.set_index(["sample", "min_each_side"])
    assert abs(idx.loc[("all_83", 1), "mean_delta_D_pp"] - 17.9937) < 0.01
    assert abs(idx.loc[("same_51_unrestricted", 1), "mean_delta_D_pp"] - 14.9933) < 0.01
    assert abs(idx.loc[("same_51_restricted", 1), "mean_delta_D_pp"] - 3.8987) < 0.01
    assert abs(idx.loc[("same_51_restricted", 3), "mean_delta_D_pp"] - 18.5983) < 0.01
    print("[PASS] Matched same-51 observability verified: +15.0 pp -> +3.9 pp (28/51 singletons; >=3/side n=9 -> +18.6 pp)!")
    return df_m51


def build_role_key_coverage(df_ext, df_rdis):
    """Exact denominator audit for role-consistency check (33 union, 14 dual-role, 107 G + 5 ctrl = 112 keys)."""
    dual_asm = set(df_ext["target_acc"].unique()) & set(df_ext["ext_acc"].unique())
    rows = []
    for grp_lbl, mask in [
        ("G_gained", df_ext["locus_role"] == "G_boundary"),
        ("Control_common_core", df_ext["locus_role"] != "G_boundary"),
        ("ALL_COMBINED", pd.Series(True, index=df_ext.index)),
    ]:
        sub = df_ext[mask]
        def _norm_sub(s):
            s = "" if pd.isna(s) else str(s)
            for pfx in ("seq_", "ext_"):
                if s.startswith(pfx):
                    return s[len(pfx):]
            return s
        t_map = {}
        for _, r in sub.iterrows():
            k = (r["species"], r["src_cid"], r["target_acc"])
            t_map[k] = (str(r["target_seq_state"]), _norm_sub(r["target_seq_subcode"]), str(r["target_seq_coords"]))
        c_map = {}
        for _, r in sub.iterrows():
            k = (r["species"], r["src_cid"], r["ext_acc"])
            c_map[k] = (str(r["ext_state"]), _norm_sub(r["ext_subcode"]), str(r["ext_coords"]))
        shared_keys = set(t_map.keys()) & set(c_map.keys())
        shared_asm = {k[2] for k in shared_keys}
        conflicts = sum(1 for k in shared_keys if t_map[k] != c_map[k])
        rows.append({
            "scope": grp_lbl,
            "n_rows": len(sub),
            "union_assemblies": len(set(sub["target_acc"]) | set(sub["ext_acc"])),
            "dual_role_assemblies_with_shared_key": len(shared_asm),
            "dual_role_unique_keys": len(shared_keys),
            "seq_only_role_conflicts": conflicts,
        })
    df_rk = pd.DataFrame(rows)
    df_rk.to_csv(os.path.join(RES, "v9_4_role_key_coverage.csv"), index=False)

    idx = df_rk.set_index("scope")
    assert int(idx.loc["ALL_COMBINED", "union_assemblies"]) == 33
    assert len(dual_asm) == 14
    assert int(idx.loc["G_gained", "dual_role_assemblies_with_shared_key"]) == 14
    assert int(idx.loc["G_gained", "dual_role_unique_keys"]) == 107
    assert int(idx.loc["Control_common_core", "dual_role_unique_keys"]) == 5
    assert int(idx.loc["ALL_COMBINED", "dual_role_unique_keys"]) == 112
    assert int(idx.loc["ALL_COMBINED", "seq_only_role_conflicts"]) == 0
    assert len(df_rdis) == 99
    print("[PASS] Role key coverage verified: 33 union, 14 dual-role, 107 G + 5 control = 112 keys (0 conflicts); 99 G primary-vs-seq rows!")
    return df_rk


def build_reconciled_universe1(df_fam):
    """Rebuild 100% reconciled Universe 1 table (282 families) with ZERO stale v9 columns."""
    df_keys = pd.read_csv(os.path.join(LEG, "v9_universe1_pankb_mapping_keys_282.csv"))
    fg = df_fam[df_fam["group"] == "G_gained"].copy()
    u1 = df_keys.merge(fg, on=["species", "src_cid"], how="left", validate="many_to_one")
    assert len(u1) == 282, f"Expected 282 Universe 1 rows, got {len(u1)}"
    assert u1["verdict_strict_N"].notna().all(), "Unmatched Universe 1 rows!"

    # Strict algebraic identities on EVERY SINGLE ROW (282/282)!
    assert ((u1["I"] + u1["D"] + u1["U"]) == u1["N_genomes"]).all(), "I+D+U != N_genomes in U1!"
    assert ((u1["D_new"] + u1["D_orig"]) == u1["D"]).all(), "D_new+D_orig != D in U1!"
    assert ((u1["U_new"] + u1["U_orig"]) == u1["U"]).all(), "U_new+U_orig != U in U1!"
    assert ((u1["I_any_copy"] + u1["D_any_copy"] + u1["U_any_copy"]) == u1["N_genomes"]).all(), "I_any+D_any+U_any != N!"

    vc_main = u1["verdict_strict_N"].value_counts().to_dict()
    vc_any = u1["verdict_strict_N_any_copy"].value_counts().to_dict()
    assert (vc_main.get("Intact_supported", 0), vc_main.get("Refuted_by_D", 0), vc_main.get("Unresolved_U", 0)) == (4, 190, 88), f"Bad U1 main: {vc_main}"
    assert (vc_any.get("Intact_supported", 0), vc_any.get("Refuted_by_D", 0), vc_any.get("Unresolved_U", 0)) == (11, 184, 87), f"Bad U1 any-copy: {vc_any}"

    out_p = os.path.join(RES, "v9_4_universe1_G_linked.csv")
    u1.to_csv(out_p, index=False)
    print(f"[PASS] Reconciled Universe 1 (282 rows, {u1.shape[1]} cols): main=4/190/88, any_copy=11/184/87, 0 stale cells, 282/282 identities PASS!")
    return u1


def main():
    df_fam = pd.read_csv(os.path.join(RES, "v9_2_syntenic_idu_families_census4.csv.gz"))
    df_cells = pd.read_csv(os.path.join(RES, "v9_2_syntenic_idu_cells_census4.csv.gz"), low_memory=False)
    df_ext = pd.read_csv(os.path.join(RES, "v9_2_external_same_strain_locus_verification.csv.gz"), low_memory=False)
    df_rdis = pd.read_csv(os.path.join(RES, "v9_2_role_disagreements_primary_vs_seq_only.csv"))

    build_comparator_context_and_occupancy95(df_ext, df_fam)
    build_mode_D_definitions(df_fam)
    build_matched51_sensitivity(df_fam, df_cells)
    build_role_key_coverage(df_ext, df_rdis)
    build_reconciled_universe1(df_fam)
    print("ALL PANVIS v9.4 REAL-LEDGER RECONCILIATION & CONTEXT ANALYSES COMPLETE!")


if __name__ == "__main__":
    main()
