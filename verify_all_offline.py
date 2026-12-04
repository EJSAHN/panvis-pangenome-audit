"""
PanVis — Full-Scope Offline Reproducibility Verifier (Strict exit(1) on ANY mismatch).

Checks performed completely offline (zero network):
  1. SHA-256 cryptographic verification of every file listed in SHA256_MANIFEST.json.
  2. Execution of all 40 automated unit, regression & raw-BLAST smoke tests (5 test modules).
  3. Live execution of portable scripts/62_run_v8_1_direct_dna_engine.py:
       - --check-tier2-preflight (exit 0)
       - --require-raw-data on missing dir (strict nonzero exit 2)
       - --raw-smoke-test (+1 live BLAST+ check when makeblastdb & tblastn are on PATH)
  4. Live isolated offline replay of scripts/69_residual_trace_and_rounding.py and
     scripts/69b_v8_2_master_stats.py verifying exact bit-for-bit equality of regenerated
     v8_2_patched_strict_residual_21_trace.csv and numerical identity of v8_2_table1..4 CSVs.
  5. Exact gene-level NPZ matrix reconciliation (Xf + gids + gene_ids -> exact 22,065 keys).
  6. Exact 22,065/22,065 reconciliation + 9 zero-violation census invariants + 0 truncated HSPs.
  7. Live sequence-level recalculation of Panaroo is_valid_gene() across all 9,973 stock + 4,014
     patched strict-refound calls + exact multiset signature overlap (3,900 shared, 93 patched-only,
     1 stock-only, net +92) + validator scope caveats (328/71/68) + live 21/21 N-padded emitted_frame
     translation verification against raw DNA/protein sequences.
  8. Direct Class 1 (11,130/11,301) & direct assembly-mapped 69-locus Class 2 audit (64/69 no match,
     5/69 verified same-contig/strand/frame/eval-ORF-AA match, 16/16 alt-frame PGAP no-match).
  9. Controlled 6-pipeline totals (101,020), unified-locator Class 3 forensics across PanKB (873) &
     Panaroo-off (8,081; 5,724 localized = 4,160 verified FS junctions + 252 stop-localized FS +
     1,312 exact internal stops; 0 unflagged; full HSP-pair provenance; live Fisher + paired exact
     McNemar + single-pass ROUND_HALF_UP verification).
 10. Direct recomputation of native experimental essentiality MH ORs (3 bacteria Stage-1 & Stage-2,
     N. crassa 870), Table 3 (CheckM 90/95/98% + 5 pipelines), and S. cerevisiae 1,011 audit.
 11. Documentation consistency checks for README.md and manuscript/Panaroo_GitHub_Issue_Draft.md.
"""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, fisher_exact

BUNDLE_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BUNDLE_ROOT)

INTACT_CLASSES = {
    "1_INTACT_REFSEQ_CDS",
    "1b_DIVERGENT_INTACT_ORTHOLOG",
    "2_INTACT_UNANNOTATED_ORF",
}
TECH_CLASSES = INTACT_CLASSES | {"4_ASSEMBLY_GAP_OR_CONTIG_BREAK"}
BIO_DEL_CLASSES = {"5_CONFIRMED_SYNTENIC_DELETION", "5b_WHOLE_REPLICON_ABSENT"}
DW503_ACCS = {"GCF_000567925.1", "GCF_002588555.1", "GCF_009909285.1"}
ECOLI_MISASM_ACCS = {"GCF_001901405.1", "GCF_032386315.1", "GCF_016889505.1"}
ALT_T11_STARTS = {"GTG", "TTG", "CTG", "ATT", "ATC", "ATA"}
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

failures = []
checks = 0


def check(name: str, cond: bool, detail: str = ""):
    global checks
    checks += 1
    if not cond:
        msg = f"[FAIL] {name}: {detail}"
        failures.append(msg)
        print("  " + msg)


def fmt_hu(val: float, dp: int) -> str:
    q = Decimal("1" if dp == 0 else "0." + "0" * (dp - 1) + "1")
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def _translate_codon_t1(codon: str) -> str:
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
    s = dna_slice.upper()
    padded = s.ljust(len(s) + (3 - len(s) % 3), "N")
    return "".join(_translate_codon_t1(padded[j:j + 3]) for j in range(0, len(padded), 3))


def mh_or(df, exp_c, out_c, st_c):
    R_s = S_s = num = var_n = 0.0
    for _, g in df.groupby(st_c, observed=False):
        e = g[exp_c].astype(bool)
        y = g[out_c].astype(bool)
        a = int((e & y).sum())
        b = int((e & ~y).sum())
        c = int((~e & y).sum())
        d = int((~e & ~y).sum())
        n = a + b + c + d
        if n == 0 or (a + b) == 0 or (c + d) == 0:
            continue
        R_s += a * d / n
        S_s += b * c / n
        num += a - (a + b) * (a + c) / n
        var_n += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * max(1, n - 1))
    or_v = R_s / S_s if S_s > 0 else np.inf
    stat = ((abs(num) - 0.5) ** 2) / var_n if (var_n > 0 and abs(num) > 0.5) else 0.0
    return float(or_v), float(chi2.sf(stat, 1))


def eval_panaroo_raw_and_sigs(tsv_path: str):
    df = pd.read_csv(tsv_path, sep="\t", dtype=str).fillna("")
    n_tot = len(df)
    n_fail = n_not_mod3 = n_stop = n_inframe_stop = n_nonM = n_alt_t11 = 0
    n_no_term_stop = n_non_acgt = n_int_X = 0
    sig_cnt = Counter()
    inv_rows = []
    for sp, acc, scaf, aid, dna, prot in zip(
        df["species"], df["gff_file"], df["scaffold_name"], df["annotation_id"], df["dna_sequence"], df["prot_sequence"]
    ):
        ps = prot.strip("X")
        mod3_ok = (len(dna) % 3 == 0)
        start_ok = (len(ps) > 0 and ps[0] == "M")
        no_stop = ("*" not in ps[:-1]) if len(ps) > 1 else True
        valid = bool(mod3_ok and len(ps) > 0 and start_ok and no_stop)
        if not mod3_ok:
            n_not_mod3 += 1
        if not no_stop:
            n_stop += 1
            if mod3_ok:
                n_inframe_stop += 1
        if not start_ok:
            n_nonM += 1
            if len(dna) >= 3 and mod3_ok and no_stop:
                fc = dna[:3].upper()
                rc = dna[-3:].translate(COMP_TBL)[::-1].upper()
                if fc in ALT_T11_STARTS or rc in ALT_T11_STARTS:
                    n_alt_t11 += 1
        if valid:
            if not ps.endswith("*"):
                n_no_term_stop += 1
            if set(dna.upper()) - set("ACGT"):
                n_non_acgt += 1
            if "X" in ps:
                n_int_X += 1
            sig_cnt[(sp, acc, scaf, hashlib.sha256(dna.encode()).hexdigest(), hashlib.sha256(prot.encode()).hexdigest())] += 1
        else:
            n_fail += 1
            inv_rows.append((sp, acc, aid, dna, prot))
    return {
        "n_tot": n_tot, "n_fail": n_fail, "n_valid": n_tot - n_fail,
        "n_not_mod3": n_not_mod3, "n_stop": n_stop, "n_inframe_stop": n_inframe_stop,
        "n_nonM": n_nonM, "n_alt_t11": n_alt_t11,
        "n_no_term_stop": n_no_term_stop, "n_non_acgt": n_non_acgt, "n_int_X": n_int_X,
        "sig_cnt": sig_cnt, "inv_rows": inv_rows,
    }


def main():
    print("=== PanVis FULL-SCOPE OFFLINE VERIFICATION ===")

    # 1. SHA-256 verification of EVERY bundled file
    man_path = os.path.join(BUNDLE_ROOT, "SHA256_MANIFEST.json")
    manifest = json.load(open(man_path, encoding="utf-8"))
    for rel, exp_sha in manifest.items():
        fp = os.path.join(BUNDLE_ROOT, rel)
        exists = os.path.exists(fp)
        check(f"sha_exists:{rel}", exists, "missing file")
        if exists:
            obs_sha = hashlib.sha256(open(fp, "rb").read()).hexdigest()
            check(f"sha_match:{rel}", obs_sha == exp_sha, f"{obs_sha[:12]} != {exp_sha[:12]}")

    # 2. Run ALL 40 automated unit, regression & smoke tests
    for tname in [
        "test_panvis.py",
        "test_v6_classifier.py",
        "test_v7_classifier.py",
        "test_v8_classifier.py",
        "test_v8_1_breakpoint_and_smoke.py",
    ]:
        tp = os.path.join(BUNDLE_ROOT, "tests", tname)
        env = os.environ.copy()
        env["PYTHONPATH"] = BUNDLE_ROOT + os.pathsep + env.get("PYTHONPATH", "")
        r = subprocess.run([sys.executable, tp], capture_output=True, text=True, cwd=BUNDLE_ROOT, env=env)
        check(f"tests:{tname}", r.returncode == 0, (r.stderr or r.stdout)[-400:])

    # 3. Portable Raw Engine Checks (preflight + strict missing-input exit(2) + live BLAST+ smoke test if installed)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    eng = os.path.join(BUNDLE_ROOT, "scripts", "62_run_v8_1_direct_dna_engine.py")
    r_pre = subprocess.run([sys.executable, eng, "--project-root", BUNDLE_ROOT, "--check-tier2-preflight"],
                           capture_output=True, text=True, cwd=BUNDLE_ROOT, env=env)
    check("engine_preflight_exit0", r_pre.returncode == 0, (r_pre.stderr or r_pre.stdout)[-400:])
    r_miss = subprocess.run([sys.executable, eng, "--project-root", BUNDLE_ROOT, "--data-root", os.path.join(BUNDLE_ROOT, "_nonexistent_raw_dir"), "--require-raw-data"],
                            capture_output=True, text=True, cwd=BUNDLE_ROOT, env=env)
    check("engine_missing_raw_exits_nonzero", r_miss.returncode == 2, f"got rc={r_miss.returncode}")
    if shutil.which("tblastn") and shutil.which("makeblastdb"):
        r_smk = subprocess.run([sys.executable, eng, "--project-root", BUNDLE_ROOT, "--raw-smoke-test"],
                               capture_output=True, text=True, cwd=BUNDLE_ROOT, env=env)
        check("engine_live_blast_smoke_4of4", r_smk.returncode == 0, (r_smk.stderr or r_smk.stdout)[-400:])

    # 4. LIVE OFFLINE REPLAY of scripts/69_residual_trace_and_rounding.py AND scripts/69b_v8_2_master_stats.py
    res = os.path.join(BUNDLE_ROOT, "results")
    replay_tmp = tempfile.mkdtemp(prefix="panvis_replay_")
    try:
        shutil.copytree(os.path.join(BUNDLE_ROOT, "panvis"), os.path.join(replay_tmp, "panvis"))
        shutil.copytree(os.path.join(BUNDLE_ROOT, "scripts"), os.path.join(replay_tmp, "scripts"))
        shutil.copytree(res, os.path.join(replay_tmp, "results"))
        for regen_f in [
            "v8_2_patched_strict_residual_21_trace.csv",
            "v8_2_class3_forensics_summary.json",
            "v8_2_table1_cross_kingdom_census.csv",
            "v8_2_table2_native_essentiality_stage1_and_stage2.csv",
            "v8_2_table3_noncircular_qc_benchmark_common5.csv",
            "v8_2_table4_six_pipeline_comparison.csv",
            "v8_2_master_verified_summary.json",
        ]:
            rp = os.path.join(replay_tmp, "results", regen_f)
            if os.path.exists(rp):
                os.remove(rp)
        r69 = subprocess.run(
            [sys.executable, os.path.join(replay_tmp, "scripts", "69_residual_trace_and_rounding.py")],
            capture_output=True, text=True, cwd=replay_tmp, env=env,
        )
        check("live_replay_script69_exit0", r69.returncode == 0, (r69.stderr or r69.stdout)[-500:])
        if r69.returncode == 0:
            tr_orig = pd.read_csv(os.path.join(res, "v8_2_patched_strict_residual_21_trace.csv"), dtype=str).fillna("")
            tr_new = pd.read_csv(os.path.join(replay_tmp, "results", "v8_2_patched_strict_residual_21_trace.csv"), dtype=str).fillna("")
            check("live_replay_match:v8_2_patched_strict_residual_21_trace.csv", tr_orig.equals(tr_new), "trace diff")

        r69b = subprocess.run(
            [sys.executable, os.path.join(replay_tmp, "scripts", "69b_v8_2_master_stats.py")],
            capture_output=True, text=True, cwd=replay_tmp, env=env,
        )
        check("live_replay_script69b_exit0", r69b.returncode == 0, (r69b.stderr or r69b.stdout)[-500:])
        if r69b.returncode == 0:
            for tbl_fn in [
                "v8_2_table1_cross_kingdom_census.csv",
                "v8_2_table2_native_essentiality_stage1_and_stage2.csv",
                "v8_2_table3_noncircular_qc_benchmark_common5.csv",
                "v8_2_table4_six_pipeline_comparison.csv",
            ]:
                df_orig = pd.read_csv(os.path.join(res, tbl_fn))
                df_new = pd.read_csv(os.path.join(replay_tmp, "results", tbl_fn))
                same_shape = df_orig.shape == df_new.shape and list(df_orig.columns) == list(df_new.columns)
                num_ok = True
                if same_shape:
                    for col in df_orig.select_dtypes(include=[np.number]).columns:
                        if not np.allclose(df_orig[col].to_numpy(dtype=float), df_new[col].to_numpy(dtype=float), rtol=1e-6, atol=1e-6, equal_nan=True):
                            num_ok = False
                            break
                check(f"live_replay_match:{tbl_fn}", same_shape and num_ok, f"shape={df_orig.shape} vs {df_new.shape}")
    finally:
        shutil.rmtree(replay_tmp, ignore_errors=True)

    # 5. EXACT GENE-LEVEL NPZ MATRIX RECONCILIATION (22,065 keys)
    c_df = pd.read_csv(os.path.join(res, "v8_direct_dna_census_10species_all_22065_cells.csv.gz"), low_memory=False)
    exp_df = pd.read_csv(os.path.join(res, "v6_expected_22065_absence_cells.csv.gz"), low_memory=False)
    man_df = pd.read_csv(os.path.join(res, "v5_prespecified_genome_manifest.csv"))
    mat_dir = os.path.join(res, "v8_bundled_matrices")
    npz_keys = set()
    for sp_key, grp in man_df.groupby("sp_key"):
        npz_p = os.path.join(mat_dir, f"{sp_key}_clean.npz")
        check(f"npz_exists:{sp_key}", os.path.exists(npz_p), "missing npz")
        z = np.load(npz_p, allow_pickle=True)
        check(f"npz_has_gene_ids:{sp_key}", "gene_ids" in z and len(z["gene_ids"]) == z["Xf"].shape[0], str(list(z.keys())))
        Xf = z["Xf"]
        gids = [str(x) for x in z["gids"]]
        gene_ids = [str(x) for x in z["gene_ids"]]
        gid_idx = {g: i for i, g in enumerate(gids)}
        occ = Xf.mean(axis=1)
        nc_rows = np.where((occ >= 0.95) & (occ < 1.0))[0]
        for acc in grp["accession"].astype(str):
            ci = gid_idx[acc]
            for ri in nc_rows:
                if Xf[ri, ci] == 0:
                    npz_keys.add((sp_key, acc, gene_ids[ri]))
    census_keys_sp = set(zip(c_df["sp_key"], c_df["accession"], c_df["pankb_gene"]))
    check("npz_exact_22065_gene_level_reconciliation", len(npz_keys) == 22065 and npz_keys == census_keys_sp, f"npz={len(npz_keys)}, diff={len(npz_keys ^ census_keys_sp)}")

    # 6. Exact 22,065 reconciliation + 9 invariants + 0 truncated HSPs
    t1 = pd.read_csv(os.path.join(res, "v8_2_table1_cross_kingdom_census.csv")).set_index("species")
    check("reconcile_22065_rows", len(c_df) == 22065 and len(exp_df) == 22065, f"{len(c_df)} vs {len(exp_df)}")
    check("reconcile_exact_keys", set(zip(c_df["species"], c_df["accession"], c_df["pankb_gene"])) == set(zip(exp_df["species"], exp_df["accession"], exp_df["pankb_gene"])), "key diff")
    an = c_df[c_df["physical_class_resolved"] != "0_EXCLUDED_NONCODING_OR_NO_QUERY"].copy()
    excl = c_df[c_df["physical_class_resolved"] == "0_EXCLUDED_NONCODING_OR_NO_QUERY"]
    check("analyzed_22051", len(an) == 22051 and len(excl) == 14, f"an={len(an)}, excl={len(excl)}")

    intact = an[an["physical_class_resolved"].isin(INTACT_CLASSES)]
    check("inv1_intact_has_start", int((~intact["orf_has_start"].astype(bool)).sum()) == 0, "missing start")
    check("inv2_intact_has_stop", int((~intact["orf_has_stop"].astype(bool)).sum()) == 0, "missing stop")
    check("inv3_intact_0_internal_stop", int((intact["orf_internal_stops"].fillna(0) > 0).sum()) == 0, "internal stop")
    check("inv4_intact_0_Ns", int((intact["orf_n_count"].fillna(0) > 0).sum()) == 0, "N in intact ORF")
    c1_rows = an[an["physical_class_resolved"] == "1_INTACT_REFSEQ_CDS"]
    check("inv5_c1_frame_consistent_pgap", int((c1_rows["gff_overlap_state"] != "OVERLAP_INTACT_CDS").sum()) == 0 and int((~c1_rows["pgap_cds_frame_consistent"].astype(bool)).sum()) == 0, "bad C1 PGAP frame")
    check("inv6_c1_zero_frameshift_or_nonmono", int(c1_rows["frameshift_split"].map(lambda x: bool(x) if pd.notna(x) else False).sum()) == 0 and int(c1_rows["non_monotonic_hsp_order"].map(lambda x: bool(x) if pd.notna(x) else False).sum()) == 0, "missed FS/nonmono")
    HARD_FLAG_RE = r"(?:internal_stop|frameshift_split|missing_start|missing_stop|pgap_pseudogene|pgap_partial)"
    c3_rows = an[an["physical_class_resolved"] == "3_PSEUDO_OR_FRAMESHIFT"]
    check("inv7_c3_all_hard_flagged", int((~c3_rows["disruption_flags"].fillna("").astype(str).str.contains(HARD_FLAG_RE, regex=True)).sum()) == 0, "unflagged C3")
    c3b_rows = an[an["physical_class_resolved"] == "3b_LENGTH_OR_BOUNDARY_UNCERTAIN"]
    check("inv8_c3b_zero_hard_flags", len(c3b_rows) == 103 and int(c3b_rows["disruption_flags"].fillna("").astype(str).str.contains(HARD_FLAG_RE, regex=True).sum()) == 0, f"len={len(c3b_rows)}")
    vc = an["physical_class_resolved"].value_counts().to_dict()
    check(
        "inv9_exact_8class_totals",
        vc.get("1_INTACT_REFSEQ_CDS") == 11301 and vc.get("1b_DIVERGENT_INTACT_ORTHOLOG") == 71
        and vc.get("2_INTACT_UNANNOTATED_ORF") == 69 and vc.get("3_PSEUDO_OR_FRAMESHIFT") == 873
        and vc.get("3b_LENGTH_OR_BOUNDARY_UNCERTAIN") == 103 and vc.get("4_ASSEMBLY_GAP_OR_CONTIG_BREAK") == 4625
        and vc.get("5_CONFIRMED_SYNTENIC_DELETION") == 3165 and vc.get("6_UNRESOLVED_NO_DNA") == 1844,
        str(vc),
    )

    aln_dir = os.path.join(res, "v8_census_per_species")
    aln_files = sorted(f for f in os.listdir(aln_dir) if f.startswith("v8_alignments_") and f.endswith(".tsv.gz"))
    check("alignment_archives_10", len(aln_files) == 10, f"found {len(aln_files)}")
    hsp_exp = {(r["sp_key"], r["accession"], r["pankb_gene"]): int(r["tblastn_n_hsps_locus"]) for _, r in an[["sp_key", "accession", "pankb_gene", "tblastn_n_hsps_locus"]].iterrows()}
    aln_total = hsp_mismatch = 0
    for fn in aln_files:
        adf = pd.read_csv(os.path.join(aln_dir, fn), sep="\t", usecols=["sp_key", "accession", "pankb_gene", "hsps_json"])
        aln_total += len(adf)
        for spk, acc, gene, hj in zip(adf["sp_key"], adf["accession"], adf["pankb_gene"], adf["hsps_json"]):
            arr = json.loads(hj) if isinstance(hj, str) and hj.strip() else []
            if len(arr) != hsp_exp.get((spk, acc, gene), -1):
                hsp_mismatch += 1
    check("alignment_archives_22051_zero_truncated", aln_total == 22051 and hsp_mismatch == 0, f"rows={aln_total}, mismatch={hsp_mismatch}")

    sp_tech_list = []
    for sp, grp in an.groupby("species"):
        w = grp["ipw_weight"].values.astype(float)
        obs_tech = float(w[grp["physical_class_resolved"].isin(TECH_CLASSES).values].sum() / w.sum() * 100.0)
        sp_tech_list.append(obs_tech)
        check(f"t1_ipw_tech:{sp}", abs(obs_tech - float(t1.loc[sp, "ipw_strict_tech_pct"])) < 1e-4, f"{obs_tech}")
    check("t1_median_tech_80.1", abs(float(np.median(sp_tech_list)) - 80.12) < 0.05, f"{np.median(sp_tech_list):.2f}")

    # 7. LIVE SEQUENCE-LEVEL PANAROO is_valid_gene() + MULTISET SIGNATURE + 21/21 N-PADDED RESIDUAL TRACE
    st_raw = eval_panaroo_raw_and_sigs(os.path.join(res, "v8_panaroo_strict_refound_9973_calls.tsv.gz"))
    pt_raw = eval_panaroo_raw_and_sigs(os.path.join(res, "v8_panaroo_strict_patched_refound_calls.tsv.gz"))
    shared_c = st_raw["sig_cnt"] & pt_raw["sig_cnt"]
    st_only_c = st_raw["sig_cnt"] - pt_raw["sig_cnt"]
    pt_only_c = pt_raw["sig_cnt"] - st_raw["sig_cnt"]
    check(
        "raw_seq_stock_9973_exact",
        st_raw["n_tot"] == 9973 and st_raw["n_fail"] == 6072 and st_raw["n_valid"] == 3901
        and st_raw["n_stop"] == 4614 and st_raw["n_inframe_stop"] == 3574
        and st_raw["n_not_mod3"] == 2137 and st_raw["n_nonM"] == 2035 and st_raw["n_alt_t11"] == 96,
        str({k: v for k, v in st_raw.items() if k not in ("sig_cnt", "inv_rows")}),
    )
    check(
        "raw_seq_patched_4014_exact",
        pt_raw["n_tot"] == 4014 and pt_raw["n_fail"] == 21 and pt_raw["n_valid"] == 3993
        and pt_raw["n_not_mod3"] == 0 and pt_raw["n_stop"] == 13 and pt_raw["n_nonM"] == 21
        and pt_raw["n_no_term_stop"] == 328 and pt_raw["n_non_acgt"] == 71 and pt_raw["n_int_X"] == 68,
        str({k: v for k, v in pt_raw.items() if k not in ("sig_cnt", "inv_rows")}),
    )
    check(
        "multiset_signatures_3900_93_1_net92",
        sum(shared_c.values()) == 3900 and len(shared_c) == 3887
        and sum(pt_only_c.values()) == 93 and sum(st_only_c.values()) == 1
        and (pt_raw["n_valid"] - st_raw["n_valid"]) == 92,
        f"shared={sum(shared_c.values())}, pt_only={sum(pt_only_c.values())}, st_only={sum(st_only_c.values())}",
    )
    tr21 = pd.read_csv(os.path.join(res, "v8_2_patched_strict_residual_21_trace.csv"), dtype=str).fillna("")
    n_ef_nonempty = int((tr21["emitted_frame"].str.strip() != "").sum())
    n_ef_seq_exact = 0
    for idx in range(min(len(tr21), len(pt_raw["inv_rows"]))):
        r_tr = tr21.iloc[idx]
        sp_r, acc_r, aid_r, dna_r, prot_r = pt_raw["inv_rows"][idx]
        ef = r_tr["emitted_frame"].strip()
        if r_tr["species"] == sp_r and r_tr["accession"] == acc_r and r_tr["annotation_id"] == aid_r and len(ef) == 2:
            seq_src = dna_r.upper() if ef[0] == "+" else dna_r.upper().translate(COMP_TBL)[::-1]
            off = int(ef[1]) - 1
            if panaroo_padded_translate(seq_src[off:]) == prot_r:
                n_ef_seq_exact += 1
    check(
        "residual_21_trace_21of21_emitted_frame_npadded_exact",
        len(tr21) == 21 and n_ef_nonempty == 21 and n_ef_seq_exact == 21
        and int((tr21["dna_len_mod3_ok"].str.lower() == "true").sum()) == 21
        and int((tr21["valid_alt_frame_exists"].str.lower() == "true").sum()) == 21
        and int((tr21["valid_alt_frame_id"] == "+1").sum()) == 21
        and int((tr21["emitted_start_M_ok"].str.lower() == "false").sum()) == 21
        and int((tr21["emitted_no_internal_stop"].str.lower() == "false").sum()) == 13,
        f"rows={len(tr21)}, nonempty={n_ef_nonempty}, seq_exact={n_ef_seq_exact}",
    )

    # 8. Class 1 (11,130/11,301) & Direct Assembly-Mapped 69-Locus Class 2 Audit
    m_df = pd.read_csv(os.path.join(res, "v8_class1_pankb_mechanism_ledger.csv.gz"), low_memory=False)
    m_sum = json.load(open(os.path.join(res, "v8_class1_pankb_mechanism_summary.json"), encoding="utf-8"))
    rc_df = pd.read_csv(os.path.join(res, "v8_complete_4species_rare_carriers.csv.gz"), low_memory=False)
    m_c1 = m_df[m_df["physical_class_resolved"] == "1_INTACT_REFSEQ_CDS"]
    check("c1_mech_11301_oversplit_11130", len(m_c1) == 11301 and int(m_sum["n_total_pankb_tables_loaded"]) == 606 and int(m_c1["mechanism_category"].isin(["exact_coord_cluster_oversplit", "near_exact_len_cluster_oversplit", "boundary_shift_and_split"]).sum()) == 11130, "c1 mech")
    carriers_ok = all(len([z for z in str(ca).split(";") if z.strip()]) == int(nc) for ca, nc in zip(rc_df["carrier_accessions"], rc_df["n_carriers"]))
    check("c1_rare_carriers_526_loci_415_clusters", len(rc_df) == 415 and int(rc_df["n_class1_split_loci"].sum()) == 526 and float(rc_df["occ_pct"].max()) < 15.0 and carriers_ok, "carriers")

    c2_df = pd.read_csv(os.path.join(res, "v8_1_class2_direct_69loci_audit.csv"))
    c2_alt16 = c2_df[c2_df["gff_overlap_state"] == "OVERLAP_INTACT_CDS"]
    c2_match = c2_df[c2_df["final_verdict"] == "same_locus_pankb_call_verified"]
    check(
        "class2_direct_69_loci_exact",
        len(c2_df) == 69
        and int((c2_df["final_verdict"] == "no_matching_same_locus_pankb_call").sum()) == 64
        and len(c2_match) == 5 and int(c2_match["same_contig"].sum()) == 5
        and int(c2_match["same_strand"].sum()) == 5 and int(c2_match["same_frame"].sum()) == 5
        and float(c2_match["eval_vs_pankb_aa_pident"].min()) >= 95.0
        and len(c2_alt16) == 16 and int((c2_alt16["final_verdict"] == "no_matching_same_locus_pankb_call").sum()) == 16,
        str(c2_df["final_verdict"].value_counts().to_dict()),
    )

    # 9. Controlled 6-Pipeline Totals (101,020) + Unified Breakpoint Provenance + Paired McNemar + Single-Pass Rounding
    fp_df = pd.read_csv(os.path.join(res, "v8_five_pipeline_direct_dna_census_all10.csv.gz"), low_memory=False)
    check("six_pipeline_101020_total", len(an) + len(fp_df) == 101020, f"{len(an)+len(fp_df)}")

    pk_c3 = pd.read_csv(os.path.join(res, "v8_1_class3_homopolymer_tech_recurrence_pankb.csv.gz"), low_memory=False)
    off_c3 = pd.read_csv(os.path.join(res, "v8_1_class3_homopolymer_tech_recurrence_panaroo_off.csv.gz"), low_memory=False)
    for lbl_c3, d_c3, exp_n, exp_vfj in [("pankb", pk_c3, 873, 342), ("panaroo_off", off_c3, 8081, 4160)]:
        vfj_m = d_c3["bp_kind"] == "verified_frameshift_junction"
        has_fs = d_c3["disruption_flags"].fillna("").astype(str).str.contains("frameshift_split")
        check(f"{lbl_c3}_zero_unflagged_vfj", len(d_c3) == exp_n and int(vfj_m.sum()) == exp_vfj and int((vfj_m & (~has_fs)).sum()) == 0, f"n={len(d_c3)}, vfj={int(vfj_m.sum())}")
        check(f"{lbl_c3}_hsp_provenance_complete", int((vfj_m & d_c3["bp_hsp1_qrange"].fillna("").eq("")).sum()) == 0 and int((vfj_m & d_c3["bp_hsp2_qrange"].fillna("").eq("")).sum()) == 0, "missing provenance")

    vfs_sub = off_c3[(off_c3["disruption_subtype"] == "frameshift") & (off_c3["bp_kind"] == "verified_frameshift_junction")].dropna(subset=["hp_ge6", "ctrl_hp_ge6"])
    b6 = int((vfs_sub["hp_ge6"].astype(bool) & (~vfs_sub["ctrl_hp_ge6"].astype(bool))).sum())
    c6 = int(((~vfs_sub["hp_ge6"].astype(bool)) & vfs_sub["ctrl_hp_ge6"].astype(bool)).sum())
    or6_f, _ = fisher_exact([[int(vfs_sub["hp_ge6"].astype(bool).sum()), len(vfs_sub) - int(vfs_sub["hp_ge6"].astype(bool).sum())],
                             [int(vfs_sub["ctrl_hp_ge6"].astype(bool).sum()), len(vfs_sub) - int(vfs_sub["ctrl_hp_ge6"].astype(bool).sum())]])
    p6_mcn = float(binomtest(b6, b6 + c6, 0.5).pvalue)
    or6_s10, _ = fisher_exact([[int(vfs_sub["hp_strict10_ge6"].astype(bool).sum()), len(vfs_sub) - int(vfs_sub["hp_strict10_ge6"].astype(bool).sum())],
                               [int(vfs_sub["ctrl_strict10_ge6"].astype(bool).sum()), len(vfs_sub) - int(vfs_sub["ctrl_strict10_ge6"].astype(bool).sum())]])
    check("off_4160_vfs_hp6_or7.23_strict10_9.78_mcnemar", len(vfs_sub) == 4160 and abs(or6_f - 7.232) < 0.05 and abs(or6_s10 - 9.776) < 0.05 and p6_mcn < 1e-80, f"or={or6_f:.3f}, s10={or6_s10:.3f}, p={p6_mcn:.2e}")

    ist_sub = off_c3[(off_c3["disruption_subtype"] == "internal_stop") & (off_c3["bp_kind"] == "exact_internal_stop")].dropna(subset=["hp_ge5", "ctrl_hp_ge5"])
    b5i = int((ist_sub["hp_ge5"].astype(bool) & (~ist_sub["ctrl_hp_ge5"].astype(bool))).sum())
    c5i = int(((~ist_sub["hp_ge5"].astype(bool)) & ist_sub["ctrl_hp_ge5"].astype(bool)).sum())
    p5i_mcn = float(binomtest(b5i, b5i + c5i, 0.5).pvalue)
    check("off_1312_istop_hp5_ns_mcnemar", len(ist_sub) == 1312 and p5i_mcn > 0.3, f"n={len(ist_sub)}, p_mcn={p5i_mcn:.3f}")

    fst_sub = off_c3[(off_c3["disruption_subtype"] == "frameshift") & (off_c3["bp_kind"] == "exact_internal_stop")].dropna(subset=["hp_ge6", "ctrl_hp_ge6"])
    or6_fst, _ = fisher_exact([[int(fst_sub["hp_ge6"].astype(bool).sum()), len(fst_sub) - int(fst_sub["hp_ge6"].astype(bool).sum())],
                               [int(fst_sub["ctrl_hp_ge6"].astype(bool).sum()), len(fst_sub) - int(fst_sub["ctrl_hp_ge6"].astype(bool).sum())]])
    or6_ist, _ = fisher_exact([[int(ist_sub["hp_ge6"].astype(bool).sum()), len(ist_sub) - int(ist_sub["hp_ge6"].astype(bool).sum())],
                               [int(ist_sub["ctrl_hp_ge6"].astype(bool).sum()), len(ist_sub) - int(ist_sub["ctrl_hp_ge6"].astype(bool).sum())]])
    vfs_hp5_pct = 100.0 * int(vfs_sub["hp_ge5"].astype(bool).sum()) / len(vfs_sub)
    vfs_hp6_pct = 100.0 * int(vfs_sub["hp_ge6"].astype(bool).sum()) / len(vfs_sub)
    ist_ctrl5_pct = 100.0 * int(ist_sub["ctrl_hp_ge5"].astype(bool).sum()) / len(ist_sub)
    check(
        "single_pass_exact_rounding_25.0_13.2_6.6_15.63_1.87",
        fmt_hu(vfs_hp5_pct, 1) == "25.0" and fmt_hu(vfs_hp6_pct, 1) == "13.2"
        and fmt_hu(ist_ctrl5_pct, 1) == "6.6" and fmt_hu(or6_fst, 2) == "15.63" and fmt_hu(or6_ist, 2) == "1.87",
        f"{vfs_hp5_pct:.4f}/{vfs_hp6_pct:.4f}/{ist_ctrl5_pct:.4f}/{or6_fst:.4f}/{or6_ist:.4f}",
    )

    # 10. Native Essentiality + Table 3 + S. cerevisiae 1,011
    nat_b = an[an["native_ess_status"].isin(["essential", "non_essential"])].copy()
    nat_b["is_ess"] = nat_b["native_ess_status"] == "essential"
    nat_b["s1_tech"] = nat_b["physical_class_1flank"].isin(TECH_CLASSES)
    nat_b["s2_tech"] = nat_b["physical_class_resolved"].isin(TECH_CLASSES)
    nat_b["s2_del"] = nat_b["physical_class_resolved"].isin(BIO_DEL_CLASSES)
    nat_b["occ_bin"] = pd.cut(nat_b["pankb_occ"], bins=[0.9499, 0.96, 0.97, 0.98, 0.99, 1.0001], labels=False)
    nat_b["sp_occ"] = nat_b["species"] + "_" + nat_b["occ_bin"].astype(str)
    or_s1r, p_s1r = mh_or(nat_b[nat_b["physical_class_1flank"] != "6_UNRESOLVED_NO_DNA"], "is_ess", "s1_tech", "sp_occ")
    or_s2, _ = mh_or(nat_b, "is_ess", "s2_tech", "sp_occ")
    or_cl, _ = mh_or(nat_b[~nat_b["accession"].isin(DW503_ACCS | ECOLI_MISASM_ACCS)], "is_ess", "s2_tech", "sp_occ")
    check("ess_pooled_s1_1.83_s2_3.80_clean_4.83", abs(or_s1r - 1.83) < 0.02 and p_s1r < 0.01 and abs(or_s2 - 3.80) < 0.02 and abs(or_cl - 4.83) < 0.02, f"{or_s1r:.2f}/{or_s2:.2f}/{or_cl:.2f}")

    nc = pd.read_csv(os.path.join(res, "Supplementary_Data_S3a_WGS_gene_sample_evidence.tsv.gz"), sep="\t")
    nc_all = nc[(nc["is_wgs_primary"] == True) & (nc["raw_proteome_absence"] == True) & (nc["sample_global_qc_pass"] == True) & (nc["ko_gene_status"].isin(["heterokaryon_only", "homokaryon_available"]))].copy()
    nc_all["is_ess"] = nc_all["ko_gene_status"] == "heterokaryon_only"
    nc_all["is_intact"] = nc_all["integrated_evidence_state"] == "ANNOTATION_RESCUED_INTACT"
    nc_all["occ_bin"] = pd.cut(nc_all["occupancy_recomputed"], bins=[0.0, 0.25, 0.50, 0.75, 0.90, 1.01], labels=False)
    nc_res = nc_all[nc_all["integrated_evidence_state"] != "UNRESOLVED_PROTEOME_ABSENCE"]
    or_nc870, _ = mh_or(nc_res, "is_ess", "is_intact", "occ_bin")
    check("ncrassa_870_or_2.05", len(nc_res) == 870 and abs(or_nc870 - 2.0545) < 0.01, f"{or_nc870:.4f}")

    t3 = pd.read_csv(os.path.join(res, "v8_2_table3_noncircular_qc_benchmark_common5.csv")).set_index("method")
    check("t3_patched_strict_71.3_cm98_23.2", abs(float(t3.loc["Panaroo 1.8.1 (PGAP, strict patched)", "med_tech_recall_pct"]) - 71.35) < 0.2 and abs(float(t3.loc["CheckM >= 98%, contam < 5% (strict)", "med_genomes_dropped_pct"]) - 23.2) < 0.2, "t3")

    sc = pd.read_csv(os.path.join(res, "v4_scerevisiae_1011_quality_metadata.csv.gz"))
    sc["Clades"] = sc["Clades"].fillna("").astype(str).str.strip()
    for cl_name, exp_n in [("2. Alpechin", 17), ("9. Mexican agave", 7), ("17. Taiwanese", 3)]:
        sub = sc[sc["Clades"] == cl_name]
        check(f"sc_erasure:{cl_name}", len(sub) == exp_n and int(sub["trimmed_eps_5pct"].sum()) == exp_n, f"{len(sub)}")

    # 11. Documentation consistency checks
    iss_txt = open(os.path.join(BUNDLE_ROOT, "manuscript", "Panaroo_GitHub_Issue_Draft.md"), encoding="utf-8").read()
    readme_txt = open(os.path.join(BUNDLE_ROOT, "README.md"), encoding="utf-8").read()
    check("readme_tier2_scope", "Raw-Data Research Workflow and External Staging Requirements" in readme_txt and "not a turnkey fresh-input 636-genome rebuild" in readme_txt, "README Tier 2 scope missing")
    check("issue_draft_stock_only_wording", "whose cause was not resolved by exact-signature comparison" in iss_txt, "issue draft stock-only wording missing")

    print(f"\nTOTAL CHECKS EXECUTED: {checks} | FAILURES: {len(failures)}")
    if failures:
        print("VERIFICATION FAILED!")
        sys.exit(1)
    print("ALL FULL-SCOPE OFFLINE CHECKS PASSED (EXIT 0)!")


if __name__ == "__main__":
    main()
