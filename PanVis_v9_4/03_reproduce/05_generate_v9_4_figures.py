#!/usr/bin/env python3
"""Generate the five publication figures from saved tables and summary metrics."""
import json
import os
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "02_results")
LEG = os.path.join(RES, "legacy_inputs")
FIG_DIR = os.path.join(ROOT, "04_manuscript", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_VERM = "#D55E00"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#999999"
C_LGRAY = "#D9D9D9"
C_DARK = "#222222"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

CENSUS4 = [
    ("Vibrio_natriegens", r"$\it{V.\ natriegens}$", r"$\it{V.}$" + "\n" + r"$\it{natriegens}$"),
    ("Pseudomonas_E_putida", r"$\it{P.\ putida}$", r"$\it{P.}$" + "\n" + r"$\it{putida}$"),
    ("Burkholderia_thailandensis", r"$\it{B.\ thailandensis}$", r"$\it{B.}$" + "\n" + r"$\it{thailandensis}$"),
    ("Corynebacterium_glutamicum", r"$\it{C.\ glutamicum}$", r"$\it{C.}$" + "\n" + r"$\it{glutamicum}$"),
]
STRAT6 = [
    ("Lactiplantibacillus_plantarum", r"$\it{L.\ plantarum}$"),
    ("Escherichia_coli", r"$\it{E.\ coli}$"),
    ("Bacillus_subtilis", r"$\it{B.\ subtilis}$"),
    ("Streptococcus_mutans", r"$\it{S.\ mutans}$"),
    ("Vibrio_vulnificus", r"$\it{V.\ vulnificus}$"),
    ("Burkholderia_cenocepacia", r"$\it{B.\ cenocepacia}$"),
]


def rhu(num, den, places=1):
    if den == 0:
        return "0.0"
    q = Decimal(10) ** (-places)
    val = (Decimal(str(num)) * Decimal(100) / Decimal(str(den))).quantize(q, rounding=ROUND_HALF_UP)
    return f"{val:.{places}f}"


def rhu_f(v, places=1):
    q = Decimal(10) ** (-places)
    return f"{Decimal(str(v)).quantize(q, rounding=ROUND_HALF_UP):.{places}f}"


def fmt_p(p):
    if p < 0.001:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return f"$P$={mant:.1f}$\\times$10$^{{{exp}}}$"
    if p < 0.05:
        return f"$P$={p:.3f}"
    return f"$P$={p:.2f}"


def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, stem + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG_DIR, stem + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png and .pdf")


# ==============================================================================
# FIGURE 1: Strict-core catalog shift, coding integrity, additional species, thresholds
# ==============================================================================
def make_figure_1(M, df_u2):
    fig = plt.figure(figsize=(8.6, 7.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.12], height_ratios=[1.12, 0.96], wspace=0.49, hspace=0.58)

    # Panel a
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(CENSUS4)) * 2.45
    w = 0.44
    defs, stks, pats = [], [], []
    for sp, _, _ in CENSUS4:
        d = M["census4"][sp]
        defs.append((d["G"], d["C"] + d["G"]))
        stks.append((d["stock_G"], d["C"] + d["stock_G"]))
        pats.append((d["patch_G"], d["C"] + d["patch_G"]))
    b1 = ax.bar(x - w, [100.0 * n / dn for n, dn in defs], w * 0.86, color=C_VERM, label="Default search")
    b2 = ax.bar(x, [100.0 * n / dn for n, dn in stks], w * 0.86, color=C_ORANGE, label="Original strict")
    b3 = ax.bar(x + w, [100.0 * n / dn for n, dn in pats], w * 0.86, color=C_GREEN, label="Corrected strict")
    for idx_b, (bars, pairs) in enumerate([(b1, defs), (b2, stks), (b3, pats)]):
        for j, (bar, (n, dn)) in enumerate(zip(bars, pairs)):
            v = 100.0 * n / dn
            dy = 0.40
            if idx_b == 1 and j in (0, 1):
                dy = 2.45
            elif idx_b == 1 and j == 2:
                dy = 1.65
            if idx_b == 1:
                ax.text(bar.get_x() + 0.03, v + dy, f"{rhu(n, dn)}%\n({n})",
                        ha="left", va="bottom", fontsize=7.4, color=C_DARK)
            elif idx_b == 2:
                ax.text(bar.get_x() + 0.03, v + dy, f"{rhu(n, dn)}%\n({n})",
                        ha="left", va="bottom", fontsize=7.4, color=C_DARK)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{rhu(n, dn)}%\n({n})",
                        ha="center", va="bottom", fontsize=7.4, color=C_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl2}\n($N$={M['census4'][sp]['N']})" for sp, _, lbl2 in CENSUS4], fontsize=7.3)
    ax.set_ylabel("Added core share, $G/(C+G)$ (%)", fontsize=8.4)
    ax.set_ylim(0, 22.8)
    ax.set_xlim(-1.05, x[-1] + 1.50)
    ax.set_title("a  Strict-core additions in four species", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    # Panel b
    ax = fig.add_subplot(gs[0, 1])
    rows = []
    for sp, lbl, _ in CENSUS4:
        d = M["census4"][sp]
        rows.append((f"{lbl} default", d["G"], d["G_I"], d["G_D"], d["G_U"]))
    p4 = M["pooled4"]
    rows.append(("Pooled default ($G$)", p4["G"], p4["G_I"], p4["G_D"], p4["G_U"]))
    rows.append(("Original strict", p4["stock_G"], p4["stock_I"], p4["stock_D"], p4["stock_U"]))
    rows.append(("Corrected strict", p4["patch_G"], p4["patch_I"], p4["patch_D"], p4["patch_U"]))
    rows.append(("Pre-existing core ($C$)", p4["C"], p4["C_I"], p4["C_D"], p4["C_U"]))

    y = np.arange(len(rows))[::-1]
    for yi, (lbl, tot, ni, nd, nu) in zip(y, rows):
        pi, pd_, pu = 100.0 * ni / tot, 100.0 * nd / tot, 100.0 * nu / tot
        ax.barh(yi, pi, height=0.66, color=C_BLUE, edgecolor="white", linewidth=0.5)
        ax.barh(yi, pd_, left=pi, height=0.66, color=C_VERM, edgecolor="white", linewidth=0.5)
        ax.barh(yi, pu, left=pi + pd_, height=0.66, color=C_LGRAY, edgecolor=C_GRAY, hatch="///", linewidth=0.5)
        if pi >= 16:
            ax.text(pi / 2, yi, f"{rhu(ni, tot)}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        if pd_ >= 16:
            ax.text(pi + pd_ / 2, yi, f"{rhu(nd, tot)}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        if pu >= 16:
            ax.text(pi + pd_ + pu / 2, yi, f"{rhu(nu, tot)}%", ha="center", va="center", color=C_DARK, fontsize=7.8, fontweight="bold")
        ax.text(102.0, yi, f"{ni}/{nd}/{nu}", va="center", ha="left", fontsize=7.8, color=C_DARK)

    ax.axhline(3.5, color="#AAAAAA", linestyle="--", linewidth=0.7)
    ax.axhline(0.5, color="#AAAAAA", linestyle="--", linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax.set_xlim(0, 148)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of families (%) — $I$/$D$/$U$ counts", fontsize=8.4)
    ax.set_title("b  Coding integrity of core families", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    leg_h = [
        mpatches.Patch(facecolor=C_BLUE, label="Intact ($I$)"),
        mpatches.Patch(facecolor=C_VERM, label="Disrupted ($D$)"),
        mpatches.Patch(facecolor=C_LGRAY, edgecolor=C_GRAY, hatch="///", label="Unresolved ($U$)"),
    ]
    ax.legend(handles=leg_h, frameon=False, loc="lower center", bbox_to_anchor=(0.40, -0.32), ncol=3, fontsize=7.8, handlelength=1.2, columnspacing=1.0)

    # Panel c
    ax = fig.add_subplot(gs[1, 0])
    sub6 = df_u2[(df_u2["contrast"] == "off_vs_default") & (df_u2["threshold"] == "strict_100pct")].set_index("species")
    y6 = np.arange(len(STRAT6))[::-1]
    for yi, (sp, lbl) in zip(y6, STRAT6):
        r = sub6.loc[sp]
        g_cnt, c_cnt, ng = int(r["gained_G"]), int(r["common_core"]), int(r["N_genomes"])
        pct = 100.0 * g_cnt / (c_cnt + g_cnt)
        ax.barh(yi, pct, height=0.60, color=C_SKY, edgecolor=C_BLUE, linewidth=0.7)
        ax.text(pct + 1.0, yi, f"{rhu(g_cnt, c_cnt + g_cnt)}% (+{g_cnt}, $n$={ng})", va="center", ha="left", fontsize=7.8, color=C_DARK)
    ax.set_yticks(y6)
    ax.set_yticklabels([lbl for _, lbl in STRAT6], fontsize=8.2)
    ax.set_xlim(0, 70)
    ax.set_xlabel("Added share of sample core (%)", fontsize=8.4)
    ax.set_title("c  Six additional sampled species", loc="left", fontweight="bold", fontsize=9.3, pad=8)

    # Panel d
    ax = fig.add_subplot(gs[1, 1])
    sub_th = df_u2[(df_u2["contrast"] == "off_vs_default") & (df_u2["species"].isin([s for s, _, _ in CENSUS4]))]
    x4 = np.arange(len(CENSUS4)) * 2.45
    w4 = 0.44
    th_defs = [
        ("strict_100pct", "All genomes", C_VERM),
        ("allow_1_missing", "At most one missing", C_ORANGE),
        ("soft_95pct_int", "At least 95%", C_BLUE),
    ]
    allow_one = None
    for idx_t, (tk, tbase, col) in enumerate(th_defs):
        pairs_t, tot_g = [], 0
        for sp, _, _ in CENSUS4:
            r = sub_th[(sub_th["species"] == sp) & (sub_th["threshold"] == tk)].iloc[0]
            g_c, c_c = int(r["gained_G"]), int(r["common_core"])
            pairs_t.append((g_c, c_c + g_c))
            tot_g += g_c
        vals = [100.0 * n / dn for n, dn in pairs_t]
        bars = ax.bar(x4 + (idx_t - 1) * w4, vals, w4 * 0.88, color=col, label=f"{tbase} ($G$={tot_g:,})")
        if idx_t == 1:
            allow_one = pairs_t
        for j, (bar, (n, dn)) in enumerate(zip(bars, pairs_t)):
            dy = 2.05 if idx_t == 2 and allow_one is not None and rhu(*allow_one[j]) == rhu(n, dn) else 0.0
            if idx_t in (1, 2):
                ax.text(bar.get_x() + 0.03, 100.0 * n / dn + 0.35 + dy, f"{rhu(n, dn)}%", ha="left", va="bottom", fontsize=7.5, color=C_DARK)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, 100.0 * n / dn + 0.35 + dy, f"{rhu(n, dn)}%", ha="center", va="bottom", fontsize=7.5, color=C_DARK)
    ax.set_xticks(x4)
    ax.set_xticklabels([lbl2 for _, _, lbl2 in CENSUS4], fontsize=7.3)
    ax.set_xlim(-1.05, x4[-1] + 1.40)
    ax.set_ylabel("Default refinding share (%)", fontsize=8.4)
    ax.set_ylim(0, 22.8)
    ax.set_title("d  Core-threshold sensitivity", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    save_fig(fig, "Figure_1_Core_Catalog_Shift_and_Intactness")


# ==============================================================================
# FIGURE 2: Comparator context, same-strain audit, single-missing families, subsets
# Tuned so tight width <= 8.3 in & native fonts >= 8.0 pt -> >= 6.4 pt printed!
# ==============================================================================
def make_figure_2(M, df_nm1, df_ctx, df_occ95, df_esum, df_inf):
    fig = plt.figure(figsize=(8.2, 9.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.04, 1.04], height_ratios=[0.96, 1.30], wspace=0.58, hspace=0.52)

    # Panel a
    ax = fig.add_subplot(gs[0, 0])
    occ_out = df_occ95[(df_occ95["unit"] == "pair_family") & (df_occ95["scope"] == "outside")].set_index("occupancy_bin")

    def c_row(sub, grp, val):
        return df_ctx[(df_ctx["subset"] == sub) & (df_ctx["grouper"] == grp) & (df_ctx["additional_missing"] == val)].iloc[0]

    n_out_tot = int(occ_out["n"].sum())
    ic0 = c_row("inside_off_called", "left_after_pair", 0)
    ic1 = c_row("inside_off_called", "left_after_pair", 1)
    im0 = c_row("inside_off_missing", "left_after_pair", 0)
    im1 = c_row("inside_off_missing", "left_after_pair", 1)
    n_in_tot = int(ic0["pair_families"] + ic1["pair_families"] + im0["pair_families"] + im1["pair_families"])

    panel_a_rows = [
        ("1 missing (59/60)", int(occ_out.loc["one", "n"]), int(occ_out.loc["one", "I"]), int(occ_out.loc["one", "D"]), int(occ_out.loc["one", "U"]), 8.6),
        ("2–3 missing (57–58/60)", int(occ_out.loc["multiple_at_least_95", "n"]), int(occ_out.loc["multiple_at_least_95", "I"]), int(occ_out.loc["multiple_at_least_95", "D"]), int(occ_out.loc["multiple_at_least_95", "U"]), 7.6),
        ("≥4 missing (≤56/60)", int(occ_out.loc["multiple_below_95", "n"]), int(occ_out.loc["multiple_below_95", "I"]), int(occ_out.loc["multiple_below_95", "D"]), int(occ_out.loc["multiple_below_95", "U"]), 6.6),
        ("Called: 0 other miss.", int(ic0["pair_families"]), int(ic0["I"]), int(ic0["D"]), int(ic0["U"]), 4.4),
        ("Called: ≥1 other miss.", int(ic1["pair_families"]), int(ic1["I"]), int(ic1["D"]), int(ic1["U"]), 3.4),
        ("Missing: 0 other miss.", int(im0["pair_families"]), int(im0["I"]), int(im0["D"]), int(im0["U"]), 2.4),
        ("Missing: ≥1 other miss.", int(im1["pair_families"]), int(im1["I"]), int(im1["D"]), int(im1["U"]), 1.4),
    ]
    for lbl, nt, ni, nd, nu, yi in panel_a_rows:
        pi, pd_, pu = 100.0 * ni / nt, 100.0 * nd / nt, 100.0 * nu / nt
        ax.barh(yi, pi, height=0.62, color=C_BLUE, edgecolor="white", linewidth=0.5)
        ax.barh(yi, pd_, left=pi, height=0.62, color=C_VERM, edgecolor="white", linewidth=0.5)
        if nd > 0:
            ax.barh(yi, pd_, left=pi, height=0.62, color="none", edgecolor="#5A1500", hatch="\\\\\\", linewidth=0.4)
        ax.barh(yi, pu, left=pi + pd_, height=0.62, color=C_LGRAY, edgecolor=C_GRAY, hatch="///", linewidth=0.5)
        if pi >= 24:
            ax.text(pi / 2, yi, f"{rhu(ni, nt)}%", ha="center", va="center", color="white", fontsize=7.9, fontweight="bold")
        if pd_ >= 24:
            ax.text(pi + pd_ / 2, yi, f"{rhu(nd, nt)}%", ha="center", va="center", color="white", fontsize=7.9, fontweight="bold")
        ax.text(102.5, yi, f"{nd}/{nt}", va="center", ha="left", fontsize=8.0, color=C_DARK)

    ax.axhline(5.55, color="#555555", linestyle="--", linewidth=0.8)
    ax.text(2.5, 9.28, f"Outside panel ($\\it{{B.\\ thailandensis}}$, $n$={n_out_tot})", fontsize=7.9, color="#222222", style="italic")
    ax.text(2.5, 5.02, f"Within panel ($n$={n_in_tot}), before refinding", fontsize=7.9, color="#222222", style="italic")
    ax.set_ylim(0.7, 9.95)
    ax.set_yticks([x[5] for x in panel_a_rows])
    ax.set_yticklabels([x[0] for x in panel_a_rows], fontsize=8.0)
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Comparator outcome (%) — disr./total", fontsize=8.4)
    ax.set_title("a  Recurrence by comparator context", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    leg_a = [
        mpatches.Patch(facecolor=C_BLUE, label="Intact"),
        mpatches.Patch(facecolor=C_VERM, label="Disrupted"),
        mpatches.Patch(facecolor=C_VERM, edgecolor="#5A1500", hatch="\\\\\\", label="Same type & pos."),
        mpatches.Patch(facecolor=C_LGRAY, edgecolor=C_GRAY, hatch="///", label="Unresolved"),
    ]
    ax.legend(handles=leg_a, frameon=False, loc="lower center", bbox_to_anchor=(0.45, -0.36), ncol=2, fontsize=7.9, handlelength=1.2)

    # Panel b
    ax = fig.add_subplot(gs[0, 1])
    es = df_esum[(df_esum["eval_path"] == "seq_only_symmetric") & (df_esum["slice"] == "ALL_VERIFIED")].set_index("stratum")
    ext_bars = [
        ("Core control", "Control_all_common_core", 9.6),
        ("Target intact", "DISJOINT_G_target_I", 8.6),
        ("Target unresolved", "DISJOINT_G_target_U", 7.6),
        ("Target disrupted", "DISJOINT_G_target_D", 6.6),
        ("Gap or contig edge", "SUBGROUP_U_all_gaps", 4.3),
        ("Illumina gap/edge", "SUBGROUP_U_Illumina_gap", 3.3),
        ("PacBio frameshift", "SUBGROUP_D_PacBio_frameshift", 2.3),
        ("Illumina/hybrid disr.", "SUBGROUP_D_all_Illumina_Hybrid", 1.3),
        ("Internal stop", "SUBGROUP_D_internal_stop_all_tech", 0.3),
    ]
    for lbl, sk, yi in ext_bars:
        r = es.loc[sk]
        n, ni, nd, nu, nex = int(r["n_loci"]), int(r["ext_I"]), int(r["ext_D"]), int(r["ext_U"]), int(r["exact_coord_match"])
        pi, pd_, pu = 100.0 * ni / n, 100.0 * nd / n, 100.0 * nu / n
        ax.barh(yi, pi, height=0.62, color=C_BLUE, edgecolor="white", linewidth=0.5)
        ax.barh(yi, pd_, left=pi, height=0.62, color=C_VERM, edgecolor="white", linewidth=0.5)
        if nex > 0:
            ax.barh(yi, 100.0 * nex / n, left=pi, height=0.62, color="none", edgecolor="#5A1500", hatch="\\\\\\", linewidth=0.4)
        ax.barh(yi, pu, left=pi + pd_, height=0.62, color=C_LGRAY, edgecolor=C_GRAY, hatch="///", linewidth=0.5)
        if pi >= 24:
            ax.text(pi / 2, yi, f"{rhu(ni, n)}%", ha="center", va="center", color="white", fontsize=7.9, fontweight="bold")
        if pd_ >= 24:
            ax.text(pi + pd_ / 2, yi, f"{rhu(nd, n)}%", ha="center", va="center", color="white", fontsize=7.9, fontweight="bold")
        ax.text(102.0, yi, f"{n} ({int(r['n_strain_lineages'])})", va="center", ha="left", fontsize=7.9, color=C_DARK)

    ax.axhline(5.45, color="#333333", linestyle="-", linewidth=0.8)
    ax.text(2.5, 4.92, "Overlapping subgroups", fontsize=7.9, color="#333333", style="italic")
    ax.set_ylim(-0.35, 10.3)
    ax.set_yticks([x[2] for x in ext_bars])
    ax.set_yticklabels([x[0] for x in ext_bars], fontsize=8.0)
    ax.set_xlim(0, 142)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Comparator state (%) — obs. (lineages)", fontsize=8.4)
    ax.set_title("b  Same-strain sequence comparisons", loc="left", fontweight="bold", fontsize=9.3, pad=8)

    # Panel c
    ax = fig.add_subplot(gs[1, 0])
    nm = df_nm1[df_nm1["species"] == "ALL_4_SPECIES"]
    nm_rows = [
        ("All: entered core", "all_matched_Nminus1", "Entered_strict_core_G"),
        ("All: stayed outside", "all_matched_Nminus1", "Remained_N_minus_1"),
        ("No overlap: entered", "excl_pgap_overlap_intact", "Entered_strict_core_G"),
        ("No overlap: outside", "excl_pgap_overlap_intact", "Remained_N_minus_1"),
        ("Strict edge: entered", "strict_edge_U_sensitivity", "Entered_strict_core_G"),
        ("Strict edge: outside", "strict_edge_U_sensitivity", "Remained_N_minus_1"),
    ]
    y_nm = np.arange(len(nm_rows))[::-1]
    for yi, (lbl, sl, out) in zip(y_nm, nm_rows):
        r = nm[(nm["sensitivity_slice"] == sl) & (nm["outcome_in_default"] == out)].iloc[0]
        nt, ni, nd, nu = int(r["n_families"]), int(r["I"]), int(r["D"]), int(r["U"])
        pi, pd_, pu = 100.0 * ni / nt, 100.0 * nd / nt, 100.0 * nu / nt
        ax.barh(yi, pi, height=0.60, color=C_BLUE, edgecolor="white", linewidth=0.5)
        ax.barh(yi, pd_, left=pi, height=0.60, color=C_VERM, edgecolor="white", linewidth=0.5)
        ax.barh(yi, pu, left=pi + pd_, height=0.60, color=C_LGRAY, edgecolor=C_GRAY, hatch="///", linewidth=0.5)
        if pd_ >= 29:
            ax.text(pi + pd_ / 2, yi, f"{rhu(nd, nt)}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
        if pu >= 29:
            ax.text(pi + pd_ + pu / 2, yi, f"{rhu(nu, nt)}%", ha="center", va="center", color=C_DARK, fontsize=7.8, fontweight="bold")
        ax.text(102.0, yi, f"{nt:,} ({rhu(ni, nt)}/{rhu(nd, nt)}%)", va="center", ha="left", fontsize=7.8, color=C_DARK)
    ax.axhline(3.5, color="#BBBBBB", linestyle="--", linewidth=0.7)
    ax.axhline(1.5, color="#BBBBBB", linestyle="--", linewidth=0.7)
    ax.set_yticks(y_nm)
    ax.set_yticklabels([r[0] for r in nm_rows], fontsize=8.0)
    ax.set_xlim(0, 174)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share (%) — $n$ ($I$/$D$%)", fontsize=8.4)
    ax.set_title("c  Families initially missing one call", loc="left", fontweight="bold", fontsize=9.3, pad=8)

    # Panel d: Extra-spacious 6-bar spacing so zero vertical text-bbox overlap!
    ax = fig.add_subplot(gs[1, 1])
    sc_specs = [
        ("all_genomes", "All genomes", C_VERM),
        ("drop_top1_genome", "Remove top missing asm.", C_ORANGE),
        ("drop_ONT_only", "Exclude ONT-only", C_PURPLE),
        ("excl_ONT_and_PacBio_only", "Exclude ONT & PacBio", C_SKY),
        ("Illumina_and_Hybrid_strict", "Illumina or hybrid only", C_BLUE),
        ("drop_CheckM_lt_98", "CheckM ≥98%", C_GREEN),
    ]
    y_sp = np.arange(len(CENSUS4))[::-1] * 6.4
    offsets = np.linspace(2.45, -2.45, len(sc_specs))
    for idx_s, (sc_k, sc_lbl, col) in enumerate(sc_specs):
        sub = df_inf[df_inf["scenario"] == sc_k].set_index("species")
        for i_sp, (sp, _, _) in enumerate(CENSUS4):
            r = sub.loc[sp]
            yi = y_sp[i_sp] + offsets[idx_s]
            g_cnt, c_cnt = int(r["gained_G"]), int(r["common_core"])
            g_pct = 100.0 * g_cnt / (c_cnt + g_cnt)
            ax.barh(yi, g_pct, height=0.64, color=col, alpha=0.90, label=sc_lbl if i_sp == 0 else None)
            ax.text(g_pct + 0.35, yi, f"{rhu(g_cnt, c_cnt + g_cnt)}%", va="center", ha="left", fontsize=7.5, color=C_DARK)
    for sep in (3.2, 9.6, 16.0):
        ax.axhline(sep, color="#DDDDDD", linestyle="-", linewidth=0.7)
    ax.set_yticks(y_sp)
    ax.set_yticklabels([f"{lbl}\n($N$={M['census4'][sp]['N']})" for sp, lbl, _ in CENSUS4], fontsize=8.0)
    ax.set_ylim(-3.2, y_sp[0] + 3.2)
    ax.set_xlim(0, 18.2)
    ax.set_xlabel("Added core share, $G/(C+G)$ (%)", fontsize=8.4)
    ax.set_title("d  Sensitivity across genome subsets", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.35, -0.35), ncol=2, fontsize=7.9, handlelength=1.1, columnspacing=0.8)

    save_fig(fig, "Figure_2_Recurrence_Comparator_Context_and_Influence")


# ==============================================================================
# FIGURE 3: Apparent near-core absences in PanKB and five PGAP reconstructions
# ==============================================================================
def make_figure_3(M, df_gb_t1, df_gb_t2, v82_master):
    fig = plt.figure(figsize=(8.4, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.20, 1.04], wspace=0.46)

    ax = fig.add_subplot(gs[0, 0])
    bact = df_gb_t1[~df_gb_t1["species"].astype(str).str.contains("Neurospora", case=False)].copy()
    bact = bact.sort_values("ipw_strict_tech_pct", ascending=True).reset_index(drop=True)

    sp_short = {
        "Lactiplantibacillus plantarum": r"$\it{L.\ plantarum}$",
        "Pseudomonas putida": r"$\it{P.\ putida}$*",
        "Vibrio vulnificus": r"$\it{V.\ vulnificus}$",
        "Escherichia coli": r"$\it{E.\ coli}$",
        "Streptococcus mutans": r"$\it{S.\ mutans}$",
        "Bacillus subtilis": r"$\it{B.\ subtilis}$",
        "Burkholderia cenocepacia": r"$\it{B.\ cenocepacia}$",
        "Vibrio natriegens": r"$\it{V.\ natriegens}$*",
        "Burkholderia thailandensis": r"$\it{B.\ thailandensis}$*",
        "Corynebacterium glutamicum": r"$\it{C.\ glutamicum}$*",
    }
    labels_a = [r"$\it{N.\ crassa}$ (reads)"] + [sp_short.get(s, s) for s in bact["species"]]
    y_a = np.arange(len(labels_a))

    nc870 = v82_master["native_essentiality_pooled"]["neurospora_primary_resolved870_mh"]
    nc910 = v82_master["native_essentiality_pooled"]["neurospora_sensitivity_all910_mh"]
    nc_intact = int(nc870["a"] + nc870["c"])
    nc_del = int(nc870["b"] + nc870["d"])
    nc_res = nc_intact + nc_del
    nc_tot = int(nc910["a"] + nc910["b"] + nc910["c"] + nc910["d"])
    nc_unres = nc_tot - nc_res

    ax.barh(0, 100.0 * nc_intact / nc_tot, height=0.64, color=C_BLUE, edgecolor="white", linewidth=0.4)
    ax.barh(0, 100.0 * nc_del / nc_tot, left=100.0 * nc_intact / nc_tot, height=0.64, color=C_GREEN, edgecolor="#004D36", hatch="///", linewidth=0.4)
    ax.barh(0, 100.0 * nc_unres / nc_tot, left=100.0 * nc_res / nc_tot, height=0.64, color=C_LGRAY, edgecolor="white", linewidth=0.4)
    ax.text(101.8, 0, f"{rhu(nc_intact, nc_tot)}% overall\n{rhu(nc_intact, nc_res)}% of resolved cases", va="center", ha="left", fontsize=7.6, color=C_DARK)

    for idx_b, r in bact.iterrows():
        yi = idx_b + 1
        v1 = float(r["ipw_pct_1_INTACT_REFSEQ_CDS"])
        v1b2 = float(r["ipw_pct_1b_DIVERGENT_INTACT_ORTHOLOG"]) + float(r["ipw_pct_2_INTACT_UNANNOTATED_ORF"])
        v3b = float(r["ipw_pct_3b_LENGTH_OR_BOUNDARY_UNCERTAIN"])
        v3 = float(r["ipw_pct_3_PSEUDO_OR_FRAMESHIFT"])
        v4 = float(r["ipw_pct_4_ASSEMBLY_GAP_OR_CONTIG_BREAK"])
        v5 = float(r["ipw_pct_5_CONFIRMED_SYNTENIC_DELETION"])
        v6 = float(r["ipw_pct_6_UNRESOLVED_NO_DNA"])
        left = 0.0
        for val, col in [(v1, C_BLUE), (v1b2, C_SKY), (v3b, C_PURPLE), (v3, C_VERM), (v4, C_ORANGE), (v5, C_GREEN), (v6, C_LGRAY)]:
            ax.barh(yi, val, left=left, height=0.64, color=col, edgecolor="white", linewidth=0.35)
            left += val
        ax.text(101.8, yi, f"{rhu_f(float(r['ipw_strict_tech_pct']))}% technical ({int(r['loci_analyzed']):,})", va="center", ha="left", fontsize=7.6, color=C_DARK)

    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=0.7)
    ax.set_yticks(y_a)
    ax.set_yticklabels(labels_a, fontsize=8.0)
    ax.set_xlim(0, 178)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of apparent absences (%)", fontsize=8.4)
    ax.set_title("a  Near-core absences by species", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    leg3 = [
        mpatches.Patch(facecolor=C_BLUE, label="C1 Intact CDS (technical)"),
        mpatches.Patch(facecolor=C_SKY, label="C1b/2 Intact (technical)"),
        mpatches.Patch(facecolor=C_ORANGE, label="C4 Gap/edge (technical)"),
        mpatches.Patch(facecolor=C_PURPLE, label="C3b Uncertain length"),
        mpatches.Patch(facecolor=C_VERM, label="C3 Disrupted/pseudo."),
        mpatches.Patch(facecolor=C_GREEN, label="C5 Deletion"),
        mpatches.Patch(facecolor=C_GREEN, edgecolor="#004D36", hatch="///", label="$\\it{N.\\ crassa}$ del./disr."),
        mpatches.Patch(facecolor=C_LGRAY, label="C6 Unresolved"),
    ]
    ax.legend(handles=leg3, frameon=False, loc="lower center", bbox_to_anchor=(0.68, -0.34), ncol=3, fontsize=7.6, handlelength=1.2, columnspacing=1.0)

    # Panel b: Clean room for 11,832 AND callout box with zero overlap!
    ax = fig.add_subplot(gs[0, 1])
    agg = df_gb_t2.groupby("pipeline_key")[
        ["n_absence_loci", "class1_intact_cds", "class1b_divergent_intact", "class2_unannotated_orf",
         "class3_pseudo_fs", "class3b_length_boundary_uncertain", "class4_gap_break", "class5_syntenic_del", "class6_unresolved"]
    ].sum()
    p_map = {}
    for pk in agg.index:
        pl = pk.lower()
        if "pankb" in pl: p_map["pankb"] = pk
        elif "roary" in pl: p_map["roary"] = pk
        elif "off" in pl: p_map["off"] = pk
        elif "patch" in pl: p_map["patched"] = pk
        elif "strict" in pl: p_map["stock"] = pk
        elif "def" in pl: p_map["default"] = pk
    order = [
        ("pankb", "PanKB\n(Prokka + Roary)"),
        ("roary", "Roary (PGAP)"),
        ("off", "Panaroo off"),
        ("patched", "Corrected strict"),
        ("stock", "Original strict"),
        ("default", "Default refinding"),
    ]
    y_b = np.arange(len(order))[::-1]
    for yi, (k, lbl) in zip(y_b, order):
        r = agg.loc[p_map[k]]
        tot = int(r["n_absence_loci"])
        segs = [
            (int(r["class1_intact_cds"]), C_BLUE),
            (int(r["class1b_divergent_intact"] + r["class2_unannotated_orf"]), C_SKY),
            (int(r["class3b_length_boundary_uncertain"]), C_PURPLE),
            (int(r["class3_pseudo_fs"]), C_VERM),
            (int(r["class4_gap_break"]), C_ORANGE),
            (int(r["class5_syntenic_del"]), C_GREEN),
            (int(r["class6_unresolved"]), C_LGRAY),
        ]
        left = 0
        for val, col in segs:
            ax.barh(yi, val / 1000.0, left=left / 1000.0, height=0.60, color=col, edgecolor="white", linewidth=0.4)
            left += val
        ax.text(tot / 1000.0 + 0.5, yi, f"{tot:,}", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_DARK)

    ax.axhline(4.5, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_yticks(y_b)
    ax.set_yticklabels([o[1] for o in order], fontsize=8.0)
    ax.set_xlim(0, 42.5)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Apparent absences (thousands)", fontsize=8.4)
    p10 = M["paired_10sp"]
    ax.set_title("b  PanKB and five PGAP rebuilds", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    ax.text(
        21.6, -0.35,
        f"Matched {p10['total_cells']:,} records:\n{p10['gains_c3_plus_c4']} of {p10['off_to_def_gains']} gains in\nClasses 3 & 4 ({rhu(p10['gains_c3_plus_c4'], p10['off_to_def_gains'])}%)",
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.35", fc="#F7F7F7", ec="#CCCCCC"), va="bottom"
    )

    save_fig(fig, "Figure_3_PanKB_Baseline_and_Controlled_Rebuilds")


# ==============================================================================
# FIGURE 4: Disruption signals across platforms and gene search settings
# ==============================================================================
def make_figure_4(M, gb_t3, aud_patch):
    fig = plt.figure(figsize=(8.2, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.94, 1.20], wspace=0.46, hspace=0.44)

    po = gb_t3["panaroo_off_class3"]
    bt = po["by_tech"]

    # Panel a: 'recurrent' spelled out + crisp spacing
    ax = fig.add_subplot(gs[0, 0])
    plats = [
        ("ONT-only", "ONT\nonly", C_VERM),
        ("PacBio-only", "PacBio\nonly", C_ORANGE),
        ("Hybrid (Illumina + Long-read)", "Hybrid", C_BLUE),
        ("Illumina-only", "Illumina\nonly", C_GREEN),
    ]
    x_p = np.arange(len(plats)) * 1.50
    vals = [float(bt[k]["c3_per_genome"]) for k, _, _ in plats]
    bars = ax.bar(x_p, vals, width=0.66, color=[c for _, _, c in plats], edgecolor="white")
    for idx_p, (bar, (k, _, _)) in enumerate(zip(bars, plats)):
        v = float(bt[k]["c3_per_genome"])
        rec = float(bt[k]["bin5pct_recurrent_pct"])
        nl, ng = int(bt[k]["n_loci"]), int(bt[k]["n_genomes_cohort"])
        dy = 1.4 if idx_p != 2 else 3.2
        ax.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{rhu_f(v)}\n{rhu_f(rec)}%\nrecurrent\n({nl:,}/{ng})",
                ha="center", va="bottom", fontsize=7.5, color=C_DARK, linespacing=1.08)
    ax.set_xlim(-0.92, x_p[-1] + 0.92)
    ax.set_xticks(x_p)
    ax.set_xticklabels([lbl for _, lbl, _ in plats], fontsize=8.0)
    ax.set_ylabel("Class 3 loci per assembly", fontsize=8.4)
    ax.set_ylim(0, 74)
    ax.set_title("a  Class 3 loci per assembly", loc="left", fontweight="bold", fontsize=9.3, pad=8)

    # Panel b: wider x spacing so 'Internal stop' labels never touch!
    ax = fig.add_subplot(gs[0, 1])
    hp = M["legacy_hp_fixed10"]
    grps = [
        ("Frameshift\n≥5 bp", 100.0 * hp["fs_hp5_case"] / hp["fs_n"], 100.0 * hp["fs_hp5_ctrl"] / hp["fs_n"], f"OR={hp['fs_hp5_or']:.2f}"),
        ("Frameshift\n≥6 bp", 100.0 * hp["fs_hp6_case"] / hp["fs_n"], 100.0 * hp["fs_hp6_ctrl"] / hp["fs_n"], f"OR={hp['fs_hp6_or']:.2f}"),
        ("Internal\nstop\n≥5 bp", 100.0 * hp["is_hp5_case"] / hp["is_n"], 100.0 * hp["is_hp5_ctrl"] / hp["is_n"], f"OR={hp['is_hp5_or']:.2f}\n{fmt_p(hp['is_hp5_p'])}"),
        ("Internal\nstop\n≥6 bp", 100.0 * hp["is_hp6_case"] / hp["is_n"], 100.0 * hp["is_hp6_ctrl"] / hp["is_n"], f"OR={hp['is_hp6_or']:.2f}\n{fmt_p(hp['is_hp6_p'])}"),
    ]
    xb = np.arange(len(grps)) * 1.90
    xb[0] -= 0.18
    wb = 0.44
    gap = 0.28
    ax.bar(xb - gap, [g[1] for g in grps], wb, color=C_VERM, label="Disruption (±10 bp)")
    ax.bar(xb + gap, [g[2] for g in grps], wb, color=C_GRAY, label="Within-gene control")
    for idx_g, (lbl, vc, vct, note) in enumerate(grps):
        ax.text(xb[idx_g] - 0.08, vc + 0.7, f"{rhu_f(vc)}%", ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=C_VERM)
        ax.text(xb[idx_g] + 0.08, vct + 0.7, f"{rhu_f(vct)}%", ha="left", va="bottom", fontsize=7.5, color="#444444")
        ax.text(xb[idx_g], max(vc, vct) + 4.4, note, ha="center", va="bottom", fontsize=7.5, color=C_DARK)
    ax.set_xticks(xb)
    ax.set_xticklabels([g[0] for g in grps], fontsize=7.7)
    ax.set_xlim(-1.52, xb[-1] + 1.15)
    ax.set_ylabel("Homopolymer overlap (%)", fontsize=8.4)
    ax.set_ylim(0, 36.5)
    ax.set_title("b  Homopolymer overlap (21-bp window)", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)

    # Panel c: Horizontal grouped bars so EVERY % label sits strictly in clean white space!
    ax = fig.add_subplot(gs[1, 0])
    bs = po["by_subtype"]
    subs = [
        ("frameshift", f"Frameshift\n($n$={int(bs['frameshift']['n_loci']):,})"),
        ("internal_stop", f"Internal stop\n($n$={int(bs['internal_stop']['n_loci']):,})"),
        ("missing_start_or_stop", f"Missing\nstart/stop\n($n$={int(bs['missing_start_or_stop']['n_loci']):,})"),
        ("pgap_pseudo_other", f"Other annot.\npseudo.\n($n$={int(bs['pgap_pseudo_other']['n_loci']):,})"),
    ]
    yc = np.arange(len(subs))[::-1] * 2.5
    hc = 0.52
    off_c = 0.64
    v_def = [float(bs[k]["def_present_pct"]) for k, _ in subs]
    v_stk = [float(bs[k]["strict_present_pct"]) for k, _ in subs]
    v_pat = [float(bs[k]["strict_patched_present_pct"]) for k, _ in subs]
    ax.barh(yc + off_c, v_def, height=hc, color=C_VERM, label="Default refinding")
    ax.barh(yc, v_stk, height=hc, color=C_ORANGE, label="Original strict")
    ax.barh(yc - off_c, v_pat, height=hc, color=C_GREEN, label="Corrected strict")
    for yi, vd, vs, vp in zip(yc, v_def, v_stk, v_pat):
        ax.text(vd + 1.6, yi + off_c, f"{rhu_f(vd)}%", va="center", ha="left", fontsize=7.5, color=C_DARK)
        ax.text(vs + 1.6, yi, f"{rhu_f(vs)}%", va="center", ha="left", fontsize=7.5, color="#8A5A00")
        ax.text(vp + 1.6, yi - off_c, f"{rhu_f(vp)}%", va="center", ha="left", fontsize=7.5, color="#00664B", fontweight="bold")
    ax.set_yticks(yc)
    ax.set_yticklabels([s[1] for s in subs], fontsize=7.7)
    ax.set_xlim(0, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-1.3, yc[0] + 1.3)
    ax.set_xlabel("Class 3 loci called present (%)", fontsize=8.4)
    ax.set_title("c  Loci called present after refinding", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.20), ncol=2, fontsize=7.6, handlelength=1.2)

    # Panel d: Wide vertical spacing between paired bars so 0.0%-1.8% labels never touch upper bar!
    ax = fig.add_subplot(gs[1, 1])
    st_by_sp = {r["species"]: r for r in aud_patch["stock_strict"]["per_species"]}
    pt_by_sp = {r["species"]: r for r in aud_patch["patched_strict"]["per_species"]}
    sp_names_map = {
        "Streptococcus_mutans": r"$\it{S.\ mutans}$",
        "Bacillus_subtilis": r"$\it{B.\ subtilis}$",
        "Pseudomonas_E_putida": r"$\it{P.\ putida}$",
        "Lactiplantibacillus_plantarum": r"$\it{L.\ plantarum}$",
        "Escherichia_coli": r"$\it{E.\ coli}$",
        "Vibrio_natriegens": r"$\it{V.\ natriegens}$",
        "Corynebacterium_glutamicum": r"$\it{C.\ glutamicum}$",
        "Vibrio_vulnificus": r"$\it{V.\ vulnificus}$",
        "Burkholderia_cenocepacia": r"$\it{B.\ cenocepacia}$",
        "Burkholderia_thailandensis": r"$\it{B.\ thailandensis}$",
    }
    rows_d = []
    tot_st_n = tot_st_f = tot_pt_n = tot_pt_f = 0
    for sp in st_by_sp:
        st_n = int(st_by_sp[sp]["gene_data_refound_total"])
        st_f = int(st_by_sp[sp]["n_fails_panaroo_own_is_valid_gene"])
        pt_n = int(pt_by_sp[sp]["gene_data_refound_total"])
        pt_f = int(pt_by_sp[sp]["n_fails_panaroo_own_is_valid_gene"])
        tot_st_n += st_n; tot_st_f += st_f; tot_pt_n += pt_n; tot_pt_f += pt_f
        rows_d.append((sp_names_map.get(sp, sp), 100.0 * st_f / st_n, 100.0 * pt_f / pt_n, st_f, st_n, pt_f, pt_n))
    rows_d.sort(key=lambda t: t[1])
    yd = np.arange(len(rows_d)) * 1.75
    ax.barh(yd + 0.39, [r[1] for r in rows_d], height=0.40, color=C_ORANGE, label=f"Original strict ({tot_st_f:,}/{tot_st_n:,}; {rhu(tot_st_f, tot_st_n)}%)")
    ax.barh(yd - 0.39, [r[2] for r in rows_d], height=0.40, color=C_GREEN, label=f"Corrected strict ({tot_pt_f:,}/{tot_pt_n:,}; {rhu(tot_pt_f, tot_pt_n)}%)")
    for yi, r in zip(yd, rows_d):
        ax.text(r[1] + 1.8, yi + 0.39, f"{rhu(r[3], r[4])}%", va="center", ha="left", fontsize=7.5, color="#8A5A00")
        ax.text(r[2] + 1.8, yi - 0.41, f"{rhu(r[5], r[6])}%", va="center", ha="left", fontsize=7.5, color="#00664B", fontweight="bold")
    ax.set_yticks(yd)
    ax.set_yticklabels([r[0] for r in rows_d], fontsize=7.9)
    ax.set_ylim(-1.0, yd[-1] + 1.0)
    ax.set_xlim(0, 102)
    ax.set_xlabel("Recovered calls failing ORF check (%)", fontsize=8.4)
    ax.set_title("d  Recovered calls failing Panaroo check", loc="left", fontweight="bold", fontsize=9.3, pad=8)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.20), ncol=1, fontsize=7.7)

    save_fig(fig, "Figure_4_Disrupted_Genes_and_Panaroo_Fix")


# ==============================================================================
# FIGURE 5: 3-row spacious layout (a -> b -> c) with unobstructed legends!
# ==============================================================================
def make_figure_5(M, df_gb_t4, df_gb_t5, v82_master):
    fig = plt.figure(figsize=(7.6, 8.8))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.05, 1.55, 0.90], hspace=0.58)

    # Panel a (top row, legend placed cleanly above plot right-aligned -> 0 data overlap!)
    ax = fig.add_subplot(gs[0, 0])
    t4 = df_gb_t4.set_index("species")
    ep = v82_master["native_essentiality_pooled"]
    est_rows = [
        (r"$\it{E.\ coli}$",
         float(t4.loc["Escherichia coli", "s1res_mh_tech_or"]), float(t4.loc["Escherichia coli", "s1res_mh_tech_ci_lo"]), float(t4.loc["Escherichia coli", "s1res_mh_tech_ci_hi"]),
         float(t4.loc["Escherichia coli", "s2_mh_tech_or"]), float(t4.loc["Escherichia coli", "s2_mh_tech_ci_lo"]), float(t4.loc["Escherichia coli", "s2_mh_tech_ci_hi"])),
        (r"$\it{B.\ subtilis}$",
         float(t4.loc["Bacillus subtilis", "s1res_mh_tech_or"]), float(t4.loc["Bacillus subtilis", "s1res_mh_tech_ci_lo"]), float(t4.loc["Bacillus subtilis", "s1res_mh_tech_ci_hi"]),
         float(t4.loc["Bacillus subtilis", "s2_mh_tech_or"]), float(t4.loc["Bacillus subtilis", "s2_mh_tech_ci_lo"]), float(t4.loc["Bacillus subtilis", "s2_mh_tech_ci_hi"])),
        (r"$\it{B.\ thailandensis}$",
         float(t4.loc["Burkholderia thailandensis", "s1res_mh_tech_or"]), float(t4.loc["Burkholderia thailandensis", "s1res_mh_tech_ci_lo"]), float(t4.loc["Burkholderia thailandensis", "s1res_mh_tech_ci_hi"]),
         float(t4.loc["Burkholderia thailandensis", "s2_mh_tech_or"]), float(t4.loc["Burkholderia thailandensis", "s2_mh_tech_ci_lo"]), float(t4.loc["Burkholderia thailandensis", "s2_mh_tech_ci_hi"])),
        ("Pooled bacteria",
         float(ep["stage1_excl_unresolved_mh"]["or_mh"]), float(ep["stage1_excl_unresolved_mh"]["ci95_lo"]), float(ep["stage1_excl_unresolved_mh"]["ci95_hi"]),
         float(ep["stage2_tech_mh"]["or_mh"]), float(ep["stage2_tech_mh"]["ci95_lo"]), float(ep["stage2_tech_mh"]["ci95_hi"])),
        ("Pooled sensitivity analysis",
         None, None, None,
         float(ep["stage2_clean_excl_dw503_and_3misasm_tech_mh"]["or_mh"]), float(ep["stage2_clean_excl_dw503_and_3misasm_tech_mh"]["ci95_lo"]), float(ep["stage2_clean_excl_dw503_and_3misasm_tech_mh"]["ci95_hi"])),
        (r"$\it{N.\ crassa}$ (870 resolved)",
         None, None, None,
         float(ep["neurospora_primary_resolved870_mh"]["or_mh"]), float(ep["neurospora_primary_resolved870_mh"]["ci95_lo"]), float(ep["neurospora_primary_resolved870_mh"]["ci95_hi"])),
    ]
    ya = np.arange(len(est_rows))[::-1]
    ax.axvline(1.0, color="#666666", linestyle="--", linewidth=0.9)
    for yi, (lbl, o1, l1, h1, o2, l2, h2) in zip(ya, est_rows):
        if o1 is not None:
            ax.errorbar(o1, yi + 0.17, xerr=[[o1 - l1], [h1 - o1]], fmt="o", color=C_SKY,
                        mfc="white", mec=C_BLUE, ms=5.8, capsize=2.8, lw=1.2)
        ax.errorbar(o2, yi - (0.15 if o1 is not None else 0.0), xerr=[[o2 - l2], [h2 - o2]], fmt="s", color=C_VERM,
                    mfc=C_VERM, mec=C_DARK, ms=5.8, capsize=2.8, lw=1.3)
        ax.text(h2 * 1.12, yi - (0.15 if o1 is not None else 0.0), f"{o2:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_VERM)
    ax.set_xscale("log")
    ax.set_xlim(0.35, 38)
    ax.set_yticks(ya)
    ax.set_yticklabels([r[0] for r in est_rows], fontsize=8.3)
    ax.set_xlabel("Mantel–Haenszel odds ratio (95% CI, log scale)", fontsize=8.6)
    ax.set_title("a  Technical absence enrichment in essential genes", loc="left", fontweight="bold", fontsize=9.4, pad=18)
    lh = [
        Line2D([0], [0], marker="o", color=C_BLUE, mfc="white", lw=1.1, label="Single-locus (resolved)"),
        Line2D([0], [0], marker="s", color=C_VERM, mfc=C_VERM, lw=1.1, label="Block-resolved / read-based"),
    ]
    ax.legend(handles=lh, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.00), ncol=2, fontsize=7.9)

    # Panel b (middle row, full width — CheckM >=90% cleanly above x-axis spine!)
    ax = fig.add_subplot(gs[1, 0])
    t5 = df_gb_t5.copy()
    c_m, c_rec, c_del = "method", "med_tech_recall_pct", "med_asmsupp_del_collateral_pct"

    filter_items = [
        ("CheckM >= 90%, contam < 5% (strict)", "CheckM ≥90%", (1.5, -6.0)),
        ("CheckM >= 95%, contam < 5% (strict)", "CheckM ≥95%", (-2.0, 13.5)),
        ("CheckM >= 98%, contam < 5% (strict)", "CheckM ≥98%\n(23.2% dropped)", (54.5, 58.0)),
        ("Contig N50 (bottom 5%)", "N50 bottom 5%", (19.5, 5.2)),
        ("Singleton-count rank (top 5%)", "Singleton top 5%", (1.5, 24.5)),
        ("Global dropout rate (top 5%)", "Global dropout", (1.5, 36.0)),
        ("Local-excess dropout (top 5%)", "Local excess", (1.5, 47.5)),
    ]
    rebuild_items = [
        ("Roary 3.13.0 (PGAP, same 636)", "Roary (PGAP)"),
        ("Panaroo 1.8.1 (PGAP, refind=off)", "Panaroo off"),
        ("Panaroo 1.8.1 (PGAP, strict patched)", "Corrected strict"),
        ("Panaroo 1.8.1 (PGAP, refind=strict)", "Original strict"),
        ("Panaroo 1.8.1 (PGAP, refind=default)", "Default refinding"),
    ]
    for mkey, short_lbl, (tx, ty) in filter_items:
        r = t5[t5[c_m].astype(str) == mkey].iloc[0]
        xr, yd_ = float(r[c_rec]), float(r[c_del])
        ax.scatter(xr, yd_, s=18, marker="s", facecolors="white", edgecolors=C_VERM, linewidth=0.85, zorder=3)
        ax.annotate(short_lbl, xy=(xr, yd_), xytext=(tx, ty), textcoords="data",
                    fontsize=7.9, color=C_DARK, va="center",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7, shrinkA=1, shrinkB=4))

    for mkey, _ in rebuild_items:
        r = t5[t5[c_m].astype(str) == mkey].iloc[0]
        xr, yd_ = float(r[c_rec]), float(r[c_del])
        col = C_GREEN if "patched" in mkey.lower() else (C_VERM if "default" in mkey.lower() else C_BLUE)
        ax.scatter(xr, yd_, s=14, marker="o", color=col, edgecolor=C_DARK, linewidth=0.7, zorder=4)

    ax.set_xlim(-3, 94)
    ax.set_ylim(-9.8, 72)
    ax.set_xlabel("Technical absences removed or recovered (%)", fontsize=8.6)
    ax.set_ylabel("Assembly-supported deletions lost (%)", fontsize=8.6)
    ax.set_title("b  Genome filtering versus pangenome rebuilding (12 strategies)", loc="left", fontweight="bold", fontsize=9.4, pad=7)
    leg5b = [
        Line2D([0], [0], marker="o", color="w", mfc=C_BLUE, mec=C_DARK, ms=6.6, label="5 PGAP rebuilds (0% genomes dropped)"),
        Line2D([0], [0], marker="s", color="w", mfc="white", mec=C_VERM, mew=1.35, ms=6.6, label="7 genome filters (>0% dropped)"),
    ]
    ax.legend(handles=leg5b, frameon=False, loc="upper left", fontsize=7.9)

    axins = inset_axes(ax, width="55%", height="49%", loc="center right", bbox_to_anchor=(0.0, 0.04, 0.99, 0.94), bbox_transform=ax.transAxes)
    ins_offsets = {
        "Roary (PGAP)": (63.8, -0.18, "left"),
        "Panaroo off": (62.2, 0.88, "left"),
        "Corrected strict": (73.5, 0.06, "left"),
        "Original strict": (76.2, 1.24, "right"),
        "Default refinding": (84.6, 1.18, "right"),
    }
    for mkey, short_lbl in rebuild_items:
        r = t5[t5[c_m].astype(str) == mkey].iloc[0]
        xr, yd_ = float(r[c_rec]), float(r[c_del])
        col = C_GREEN if "patched" in mkey.lower() else (C_VERM if "default" in mkey.lower() else C_BLUE)
        axins.scatter(xr, yd_, s=56, marker="o", color=col, edgecolor=C_DARK, linewidth=0.7, zorder=4)
        tx, ty, ha_ = ins_offsets[short_lbl]
        axins.annotate(short_lbl, xy=(xr, yd_), xytext=(tx, ty), textcoords="data",
                       fontsize=7.6, color=C_DARK, va="center", ha=ha_,
                       arrowprops=dict(arrowstyle="-", color="#888888", lw=0.65, shrinkA=1, shrinkB=3))
    axins.set_xlim(61.5, 85.0)
    axins.set_ylim(-0.30, 1.48)
    axins.set_xticks([65, 70, 75, 80])
    axins.tick_params(labelsize=7.6)
    axins.set_facecolor("#FAFAFA")
    for spn in ("top", "right"):
        axins.spines[spn].set_visible(True)
        axins.spines[spn].set_color("#999999")
    for spn in ("bottom", "left"):
        axins.spines[spn].set_color("#999999")
    _, left_link, _ = mark_inset(ax, axins, loc1=3, loc2=4, fc="none", ec="#999999", lw=0.7, ls="--")
    left_link.set_visible(False)

    # Panel c (bottom row, legend placed cleanly above plot right-aligned -> 0 bar overlap!)
    ax = fig.add_subplot(gs[2, 0])
    yc = M["yeast"]["clades"]
    c_items = [
        ("Alpechin", f"Alpechin ($n$={yc['Alpechin']['total']})"),
        ("Mexican_agave", f"Mexican agave ($n$={yc['Mexican_agave']['total']})"),
        ("Taiwanese", f"Taiwanese ($n$={yc['Taiwanese']['total']})"),
        ("CHNI", f"16. CHNI ($n$={yc['CHNI']['total']})"),
    ]
    y_c = np.arange(len(c_items))[::-1]
    h_c = 0.30
    for yi, (ck, lbl) in zip(y_c, c_items):
        tot = yc[ck]["total"]
        e_r, d_r = yc[ck]["eps_removed"], yc[ck]["dex_removed"]
        pe, pd_ = 100.0 * e_r / tot, 100.0 * d_r / tot
        ax.barh(yi + 0.205, pe, height=h_c, color=C_VERM, label="Global dropout (top 5%)" if yi == 3 else None)
        ax.barh(yi - 0.205, pd_, height=h_c, color=C_BLUE, label="Local excess (top 5%)" if yi == 3 else None)
        ax.text(pe + 1.8, yi + 0.205, f"{e_r}/{tot}", va="center", ha="left", fontsize=8.0, color=C_VERM, fontweight="bold")
        ax.text(pd_ + 1.8, yi - 0.205, f"{d_r}/{tot}", va="center", ha="left", fontsize=8.0, color=C_BLUE, fontweight="bold")
    ax.set_yticks(y_c)
    ax.set_yticklabels([c[1] for c in c_items], fontsize=8.3)
    ax.set_xlim(0, 120)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Sampled clade isolates removed (%)", fontsize=8.6)
    ax.set_title(f"c  $\\mathbfit{{S.\\ cerevisiae}}$ clade isolates removed ({M['yeast']['total']:,} isolates)", loc="left", fontweight="bold", fontsize=9.4, pad=18)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.00), ncol=2, fontsize=7.9)

    save_fig(fig, "Figure_5_Essentiality_and_Genome_QC_Tradeoffs")


def main():
    with open(os.path.join(RES, "v9_4_master_metrics.json"), encoding="utf-8") as f:
        M = json.load(f)
    df_u2 = pd.read_csv(os.path.join(LEG, "v9_universe2_whole_pangenome_core_transitions.csv"))
    df_nm1 = pd.read_csv(os.path.join(RES, "v9_2_matched_Nminus1_comparison.csv"))
    df_ctx = pd.read_csv(os.path.join(RES, "v9_4_comparator_context_counts.csv"))
    df_occ95 = pd.read_csv(os.path.join(RES, "v9_4_initial_occupancy_95_breakdown.csv"))
    df_esum = pd.read_csv(os.path.join(RES, "v9_2_external_summary_and_sensitivity.csv"))
    df_inf = pd.read_csv(os.path.join(RES, "v9_2_influence_sensitivity_census4.csv"))
    df_gb_t1 = pd.read_csv(os.path.join(LEG, "Table_1_DNA_Classification_Census.csv"))
    df_gb_t2 = pd.read_csv(os.path.join(LEG, "Table_2_Six_Pipeline_Comparison.csv"))
    with open(os.path.join(LEG, "Table_3_Disrupted_Genes_Summary.json"), encoding="utf-8") as f:
        gb_t3 = json.load(f)
    df_gb_t4 = pd.read_csv(os.path.join(LEG, "Table_4_Native_Essentiality_Stage1_and_Stage2.csv"))
    df_gb_t5 = pd.read_csv(os.path.join(LEG, "Table_5_QC_Filter_and_Pipeline_Benchmark.csv"))
    with open(os.path.join(LEG, "v8_panaroo_strict_vs_patched_audit.json"), encoding="utf-8") as f:
        aud_patch = json.load(f)
    with open(os.path.join(LEG, "v8_2_master_verified_summary.json"), encoding="utf-8") as f:
        v82_master = json.load(f)

    make_figure_1(M, df_u2)
    make_figure_2(M, df_nm1, df_ctx, df_occ95, df_esum, df_inf)
    make_figure_3(M, df_gb_t1, df_gb_t2, v82_master)
    make_figure_4(M, gb_t3, aud_patch)
    make_figure_5(M, df_gb_t4, df_gb_t5, v82_master)
    print("ALL 5 PANVIS v9.4 FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
