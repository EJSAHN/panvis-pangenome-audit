"""
PanVis — Portable Direct-DNA Classification Engine.

Capabilities:
  - Uses ONLY canonical v8.1 protocol (`results/v8_1_protocol_and_amendments.json`, falling back to v8)
    and bundled `gene_ids`-equipped NPZ matrices (`results/v8_bundled_matrices/*_clean.npz`).
  - Zero hardcoded personal paths required: accepts `--project-root`, `--data-root`, `--blast-bin-dir`,
    `--query-fasta`, `--target-fasta`, `--target-gff`, `--output`.
  - REAL raw FASTA + GFF3 -> `makeblastdb` + `tblastn` -> `select_core_locus_hsps_v6` +
    `analyze_core_hsp_disruption_v8` + `locate_verified_disruption_breakpoint_v8` +
    `extract_verified_table11_orf_v6` + `classify_locus_v6` execution path!
  - Strict NONZERO exit (`sys.exit(2)`) whenever required inputs or BLAST+ binaries are missing!
    (`--check-tier2-preflight` is strictly distinct from raw execution and ALSO exits nonzero if
     `--require-raw-data` is specified and raw files are absent.)
  - Supports `--raw-smoke-test` to execute an end-to-end raw FASTA/GFF3 -> BLAST+ tblastn ->
    HSP -> direct-DNA classification verification on the bundled 4-locus fixture in a clean temp dir.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd

DEFAULT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if DEFAULT_ROOT not in sys.path:
    sys.path.insert(0, DEFAULT_ROOT)

from panvis.dna_classifier import (
    analyze_core_hsp_disruption_v8,
    analyze_inter_flank_region,
    check_gff_overlap_v6,
    classify_c3_evidence_tier,
    classify_locus_v6,
    extract_verified_table11_orf_v6,
    find_nearby_ngap,
    locate_verified_disruption_breakpoint_v8,
    parse_target_gff_cds,
    read_fasta,
    select_core_locus_hsps_v6,
)


def find_blast_binaries(project_root: str, blast_bin_dir: str = "") -> tuple[str | None, str | None]:
    exe_ext = ".exe" if os.name == "nt" else ""
    candidates = []
    if blast_bin_dir:
        candidates.append(blast_bin_dir)
    candidates.append(os.path.join(project_root, "tools", "blast", "ncbi-blast-2.17.0+", "bin"))
    for d in candidates:
        mk = os.path.join(d, f"makeblastdb{exe_ext}")
        tb = os.path.join(d, f"tblastn{exe_ext}")
        if os.path.isfile(mk) and os.path.isfile(tb):
            return mk, tb
    mk = shutil.which("makeblastdb")
    tb = shutil.which("tblastn")
    if mk and tb:
        return mk, tb
    return None, None


def load_protocol(proto_path: str) -> dict:
    if not os.path.isfile(proto_path):
        raise FileNotFoundError(f"Protocol JSON not found: {proto_path}")
    with open(proto_path, encoding="utf-8") as f:
        return json.load(f)


def check_preflight(project_root: str, proto_path: str, data_root: str, blast_bin_dir: str) -> dict:
    res_dir = os.path.join(project_root, "results")
    mat_dir = os.path.join(res_dir, "v8_bundled_matrices")
    man_path = os.path.join(res_dir, "v5_prespecified_genome_manifest.csv")
    if not os.path.isfile(man_path):
        raise FileNotFoundError(f"Missing genome manifest: {man_path}")
    proto = load_protocol(proto_path)
    man = pd.read_csv(man_path)
    sp_keys = list(dict.fromkeys(man["sp_key"].tolist()))
    npz_ok = {}
    for spk in sp_keys:
        p = os.path.join(mat_dir, f"{spk}_clean.npz")
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing bundled NPZ matrix: {p}")
        z = np.load(p, allow_pickle=False)
        if not {"Xf", "gids", "gene_ids"}.issubset(set(z.files)):
            raise ValueError(f"{p} missing required keys (Xf, gids, gene_ids): found {z.files}")
        if z["Xf"].shape != (len(z["gene_ids"]), len(z["gids"])):
            raise ValueError(f"Shape mismatch in {p}")
        npz_ok[spk] = {"n_genes": int(len(z["gene_ids"])), "n_genomes": int(len(z["gids"]))}
    mk, tb = find_blast_binaries(project_root, blast_bin_dir)
    raw_gffs_ok = bool(data_root) and os.path.isdir(os.path.join(data_root, "gffs"))
    return {
        "protocol_version": proto.get("version", proto.get("protocol_version")),
        "protocol_thresholds_sha256": proto["protocol_thresholds_sha256"],
        "n_manifest_genomes": int(len(man)),
        "n_species_npz_verified": len(npz_ok),
        "blast_makeblastdb": mk or "",
        "blast_tblastn": tb or "",
        "blast_available": bool(mk and tb),
        "data_root_configured": data_root,
        "raw_gffs_accessible": raw_gffs_ok,
    }


def classify_raw_fasta_gff_loci(
    *,
    target_fasta: str,
    target_gff: str,
    query_fasta: str,
    loci_manifest: list[dict],
    thr: dict,
    makeblastdb_bin: str,
    tblastn_bin: str,
    out_csv: str,
) -> pd.DataFrame:
    """
    Execute real end-to-end raw FASTA/GFF3 -> makeblastdb -> tblastn -> HSP selection ->
    Table-11 ORF verification -> unified breakpoint localization -> 8-class classification.
    """
    for req_label, req_p in [
        ("target_fasta", target_fasta),
        ("target_gff", target_gff),
        ("query_fasta", query_fasta),
    ]:
        if not os.path.isfile(req_p):
            raise FileNotFoundError(f"Required {req_label} not found: {req_p}")

    t_seqs = read_fasta(target_fasta)
    t_gff = parse_target_gff_cds(target_gff)
    q_seqs = read_fasta(query_fasta)
    if not t_seqs:
        raise ValueError(f"Empty target FASTA: {target_fasta}")
    if not q_seqs:
        raise ValueError(f"Empty query FASTA: {query_fasta}")

    wdir = tempfile.mkdtemp(prefix="panvis_v8_1_raw_")
    try:
        # Copy to space-free temp paths for BLAST+ compatibility on Windows/Linux
        local_fna = os.path.join(wdir, "target.fna")
        local_qfa = os.path.join(wdir, "queries.faa")
        db_path = os.path.join(wdir, "target_db")
        tbl_out = os.path.join(wdir, "tblastn.tsv")
        shutil.copy2(target_fasta, local_fna)
        shutil.copy2(query_fasta, local_qfa)

        subprocess.run(
            [makeblastdb_bin, "-in", local_fna, "-dbtype", "nucl", "-out", db_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
        subprocess.run(
            [
                tblastn_bin,
                "-query", local_qfa,
                "-db", db_path,
                "-out", tbl_out,
                "-evalue", "1e-5",
                "-max_target_seqs", "10",
                "-seg", "yes",
                "-soft_masking", "true",
                "-db_gencode", "11",
                "-outfmt", "6 qseqid sseqid pident length qlen qstart qend sstart send evalue bitscore sframe qcovs qseq sseq",
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )

        hits_by_q: dict[str, list[dict]] = {}
        if os.path.isfile(tbl_out):
            with open(tbl_out, encoding="utf-8") as f:
                for ln in f:
                    p = ln.rstrip("\n").split("\t")
                    if len(p) < 15:
                        continue
                    qlen = max(1, int(p[4]))
                    qstart, qend = int(p[5]), int(p[6])
                    hits_by_q.setdefault(p[0], []).append({
                        "sseqid": p[1], "pident": float(p[2]), "aln_len": int(p[3]),
                        "qlen": qlen, "qstart": qstart, "qend": qend,
                        "q_span_cov": abs(qend - qstart + 1) / qlen,
                        "sstart": int(p[7]), "send": int(p[8]),
                        "evalue": float(p[9]), "bitscore": float(p[10]),
                        "sframe": int(p[11]), "qcovs": float(p[12]) / 100.0,
                        "qseq": p[13], "sseq": p[14],
                        "internal_stop": "*" in p[14][:-1],
                    })

        def best_flank_hit(fid: str):
            hl = hits_by_q.get(fid, [])
            if not hl:
                return None
            valid = [
                h for h in hl
                if h["pident"] >= thr["flank_min_pident"] and h["q_span_cov"] >= thr["flank_min_qcov"]
            ]
            if not valid:
                return None
            return max(valid, key=lambda h: (h["bitscore"], -h["evalue"]))

        rows = []
        for item in loci_manifest:
            gid = item["gene_id"]
            fl_id = item.get("flankL", "")
            fr_id = item.get("flankR", "")
            qlen_aa = len(q_seqs.get(gid, ""))
            hlist = hits_by_q.get(gid, [])

            fl_h = best_flank_hit(fl_id) if fl_id else None
            fr_h = best_flank_hit(fr_id) if fr_id else None
            fl_ctg = fl_h["sseqid"] if fl_h else ""
            fr_ctg = fr_h["sseqid"] if fr_h else ""
            fl_pres, fr_pres = bool(fl_h), bool(fr_h)
            fl_dend = min(min(fl_h["sstart"], fl_h["send"]) - 1, len(t_seqs[fl_ctg]) - max(fl_h["sstart"], fl_h["send"])) if fl_h else -1
            fr_dend = min(min(fr_h["sstart"], fr_h["send"]) - 1, len(t_seqs[fr_ctg]) - max(fr_h["sstart"], fr_h["send"])) if fr_h else -1
            same_ctg = bool(fl_pres and fr_pres and fl_ctg == fr_ctg)
            diff_ctg = bool(fl_pres and fr_pres and fl_ctg != fr_ctg)
            diff_near = bool(diff_ctg and (
                (0 <= fl_dend <= thr["diff_contig_flank_max_dist_to_end_bp"])
                or (0 <= fr_dend <= thr["diff_contig_flank_max_dist_to_end_bp"])
            ))
            inter_span = inter_n = max_inter_n = -1
            inter_nc = ""
            circ_wrap = False
            if same_ctg:
                p1 = (fl_h["sstart"] + fl_h["send"]) // 2
                p2 = (fr_h["sstart"] + fr_h["send"]) // 2
                inter_span, inter_n, max_inter_n, inter_nc, circ_wrap = analyze_inter_flank_region(
                    t_seqs, fl_ctg, p1, p2, max_span=thr["inter_flank_deletion_max_span_bp"]
                )

            if hlist:
                # Group by contig and pick best contig group
                by_ctg: dict[str, list[dict]] = {}
                for h in hlist:
                    by_ctg.setdefault(h["sseqid"], []).append(h)
                best_ctg = max(by_ctg.keys(), key=lambda c: max(h["bitscore"] for h in by_ctg[c]))
                cseq = t_seqs.get(best_ctg, "")
                core, uqcov, lo_s, hi_s, fs_split, any_stop = select_core_locus_hsps_v6(
                    by_ctg[best_ctg], qlen_aa, max_gap_bp=thr["same_locus_hsp_merge_max_gap_bp"], contig_seq=cseq
                )
                top = core[0]
                top_strand = "+" if top["sframe"] > 0 else "-"
                fs_v8, non_mono, bridge_stop = analyze_core_hsp_disruption_v8(core, top_strand, contig_seq=cseq)
                if bridge_stop:
                    any_stop = True
                top_lo, top_hi = min(top["sstart"], top["send"]), max(top["sstart"], top["send"])
                gff_st, _, gff_lt, cs, ce, cstr, _ = check_gff_overlap_v6(
                    t_gff, best_ctg, top_lo, top_hi, top_strand, min_ov=thr["gff_cds_min_overlap_frac"]
                )
                pgap_coords = (cs, ce, cstr) if (cs > 0 and gff_st == "OVERLAP_INTACT_CDS") else None
                orf = extract_verified_table11_orf_v6(
                    cseq, top["sstart"], top["send"], top["sframe"], qlen_aa,
                    pgap_cds_coords=pgap_coords,
                    min_len_ratio=thr["intact_min_orf_len_ratio"],
                    max_len_ratio=thr["intact_max_orf_len_ratio"],
                )
                d_end = min(lo_s - 1, len(cseq) - hi_s)
                near_n_bp, _ = find_nearby_ngap(t_seqs, best_ctg, lo_s, hi_s, pad=thr["nearby_N_gap_pad_bp"])
                mid_h = (lo_s + hi_s) // 2
                syn_any = False
                if fl_h and fl_h["sseqid"] == best_ctg and abs(mid_h - (fl_h["sstart"] + fl_h["send"]) // 2) <= thr["syntenic_one_flank_max_dist_bp"]:
                    syn_any = True
                if fr_h and fr_h["sseqid"] == best_ctg and abs(mid_h - (fr_h["sstart"] + fr_h["send"]) // 2) <= thr["syntenic_one_flank_max_dist_bp"]:
                    syn_any = True
                bp_info = locate_verified_disruption_breakpoint_v8(core, qlen_aa, contig_seq=cseq)
                pident_top = float(top["pident"])
                has_hit = True
            else:
                core, uqcov, pident_top, fs_v8, non_mono, any_stop = [], 0.0, 0.0, False, False, False
                orf = {
                    "orf_len_aa": 0, "orf_len_ratio": 0.0, "orf_start_codon": "",
                    "orf_has_start": False, "orf_has_stop": False, "orf_internal_stops": 0,
                    "orf_n_count": 0, "orf_nt_coords": "", "orf_is_intact_full": False,
                    "pgap_cds_frame_consistent": False,
                }
                syn_any, d_end, near_n_bp, gff_st, gff_lt = False, -1, 0, "NO_GFF_CDS_OVERLAP", ""
                bp_info = locate_verified_disruption_breakpoint_v8([], qlen_aa)
                has_hit = False

            cls1, reason, dflags, orth_ok, para_only = classify_locus_v6(
                has_hit=has_hit,
                union_qcov=uqcov,
                pident=pident_top,
                orf=orf,
                frameshift_split=fs_v8,
                any_tbl_stop=any_stop,
                syn_any=syn_any,
                rbh_ok=False,
                rbh_top="",
                d_end=d_end,
                near_n_bp=near_n_bp,
                gff_st=gff_st,
                gff_lt=gff_lt,
                same_ctg_flanks=same_ctg,
                diff_ctg_flanks=diff_ctg,
                diff_ctg_near_end=diff_near,
                fl_ctg=fl_ctg,
                fr_ctg=fr_ctg,
                fl_dend=fl_dend,
                fr_dend=fr_dend,
                fl_present=fl_pres,
                fr_present=fr_pres,
                inter_span=inter_span,
                inter_n=inter_n,
                max_inter_n=max_inter_n,
                inter_n_coords=inter_nc,
                circ_wrap=circ_wrap,
                thr=thr,
            )
            rows.append({
                "gene_id": gid,
                "physical_class_1flank": cls1,
                "disruption_flags": dflags,
                "c3_evidence_tier": classify_c3_evidence_tier(dflags) if cls1 == "3_PSEUDO_OR_FRAMESHIFT" else "",
                "frameshift_split": bool(fs_v8),
                "non_monotonic_hsp_order": bool(non_mono),
                "tblastn_n_hsps_locus": len(core),
                "tblastn_union_qcov": round(uqcov, 4),
                "tblastn_pident": round(pident_top, 2),
                "gff_overlap_state": gff_st,
                "gff_overlap_locus": gff_lt,
                "pgap_cds_frame_consistent": bool(orf["pgap_cds_frame_consistent"]),
                "orf_nt_coords": orf["orf_nt_coords"],
                "bp_kind": bp_info["bp_kind"],
                "bp_localization_tier": bp_info["bp_localization_tier"],
                "bp_genomic_pos": bp_info["bp_genomic_pos"],
                "bp_localization_basis": bp_info["bp_localization_basis"],
                "verdict_reason": reason,
            })

        df_res = pd.DataFrame(rows)
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        df_res.to_csv(out_csv, index=False)
        return df_res
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def run_raw_smoke_test(project_root: str, proto_path: str, blast_bin_dir: str, out_csv: str) -> pd.DataFrame:
    fx_dir = os.path.join(project_root, "tests", "fixtures", "raw_smoke_fixture")
    manifest_p = os.path.join(fx_dir, "loci_manifest.json")
    for p in [
        manifest_p,
        os.path.join(fx_dir, "target_genome.fna"),
        os.path.join(fx_dir, "target_genome.gff"),
        os.path.join(fx_dir, "queries.faa"),
    ]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing smoke fixture file: {p}")

    mk, tb = find_blast_binaries(project_root, blast_bin_dir)
    if not (mk and tb):
        raise RuntimeError("BLAST+ binaries (makeblastdb, tblastn) not found; pass --blast-bin-dir or add to PATH.")

    proto = load_protocol(proto_path)
    loci = json.load(open(manifest_p, encoding="utf-8"))
    df = classify_raw_fasta_gff_loci(
        target_fasta=os.path.join(fx_dir, "target_genome.fna"),
        target_gff=os.path.join(fx_dir, "target_genome.gff"),
        query_fasta=os.path.join(fx_dir, "queries.faa"),
        loci_manifest=loci,
        thr=proto["thresholds"],
        makeblastdb_bin=mk,
        tblastn_bin=tb,
        out_csv=out_csv,
    )
    by_g = df.set_index("gene_id")
    for item in loci:
        gid = item["gene_id"]
        exp_cls = item["expected_class"]
        obs_cls = str(by_g.loc[gid, "physical_class_1flank"])
        if obs_cls != exp_cls:
            raise AssertionError(f"Smoke test mismatch for {gid}: expected {exp_cls}, got {obs_cls} ({by_g.loc[gid, 'verdict_reason']})")
        if "expected_bp_kind" in item:
            obs_bp = str(by_g.loc[gid, "bp_kind"])
            if obs_bp != item["expected_bp_kind"]:
                raise AssertionError(f"Smoke test bp_kind mismatch for {gid}: expected {item['expected_bp_kind']}, got {obs_bp}")
    return df


def main():
    ap = argparse.ArgumentParser(description="PanVis v8.1 Portable Direct-DNA Classification Engine.")
    ap.add_argument("--project-root", default=DEFAULT_ROOT, help="Path to PanVis bundle or project root")
    ap.add_argument("--protocol", default="", help="Path to protocol JSON (defaults to v8_1 or v8 protocol)")
    ap.add_argument("--data-root", default="", help="Path to staged raw RefSeq FASTA/GFF3 root (Tier-2 raw mode)")
    ap.add_argument("--blast-bin-dir", default="", help="Directory containing makeblastdb and tblastn binaries")
    ap.add_argument("--target-fasta", default="", help="Single-genome raw mode: target assembly FASTA")
    ap.add_argument("--target-gff", default="", help="Single-genome raw mode: target PGAP GFF3")
    ap.add_argument("--query-fasta", default="", help="Single-genome raw mode: query + flank protein FASTA")
    ap.add_argument("--loci-manifest", default="", help="Single-genome raw mode: JSON list of {gene_id, flankL, flankR}")
    ap.add_argument("--output", default="", help="Output CSV path for classification results")
    ap.add_argument("--check-tier2-preflight", action="store_true", help="Verify protocol, manifest, and bundled NPZ matrices")
    ap.add_argument("--require-raw-data", action="store_true", help="With --check-tier2-preflight, fail nonzero if raw GFFs or BLAST+ are missing")
    ap.add_argument("--raw-smoke-test", action="store_true", help="Run real FASTA/GFF3 -> tblastn -> HSP -> classification smoke test on bundled 4-locus fixture")
    args = ap.parse_args()

    project_root = os.path.abspath(args.project_root)
    proto_path = args.protocol
    if not proto_path:
        p81 = os.path.join(project_root, "results", "v8_1_protocol_and_amendments.json")
        p80 = os.path.join(project_root, "results", "v8_protocol_and_amendments.json")
        proto_path = p81 if os.path.isfile(p81) else p80

    try:
        if args.check_tier2_preflight:
            pf = check_preflight(project_root, proto_path, args.data_root, args.blast_bin_dir)
            print(json.dumps(pf, indent=2))
            if args.require_raw_data and (not pf["raw_gffs_accessible"] or not pf["blast_available"]):
                print("ERROR: --require-raw-data failed: missing raw GFFs under --data-root or missing BLAST+ binaries.", file=sys.stderr)
                sys.exit(2)
            return

        if args.raw_smoke_test:
            out_p = args.output or os.path.join(tempfile.gettempdir(), "panvis_v8_1_raw_smoke_output.csv")
            df = run_raw_smoke_test(project_root, proto_path, args.blast_bin_dir, out_p)
            print(f"RAW SMOKE TEST PASSED ({len(df)}/4 loci matched exact expected classes & breakpoints) -> {out_p}")
            print(df[["gene_id", "physical_class_1flank", "frameshift_split", "bp_kind", "tblastn_n_hsps_locus"]].to_string(index=False))
            return

        # Explicit single-genome raw execution mode
        if args.target_fasta or args.target_gff or args.query_fasta or args.loci_manifest:
            if not (args.target_fasta and args.target_gff and args.query_fasta and args.loci_manifest and args.output):
                print("ERROR: Raw single-genome mode requires --target-fasta, --target-gff, --query-fasta, --loci-manifest, and --output.", file=sys.stderr)
                sys.exit(2)
            mk, tb = find_blast_binaries(project_root, args.blast_bin_dir)
            if not (mk and tb):
                print("ERROR: BLAST+ binaries (makeblastdb, tblastn) not found; pass --blast-bin-dir or add to PATH.", file=sys.stderr)
                sys.exit(2)
            proto = load_protocol(proto_path)
            loci = json.load(open(args.loci_manifest, encoding="utf-8"))
            df = classify_raw_fasta_gff_loci(
                target_fasta=args.target_fasta,
                target_gff=args.target_gff,
                query_fasta=args.query_fasta,
                loci_manifest=loci,
                thr=proto["thresholds"],
                makeblastdb_bin=mk,
                tblastn_bin=tb,
                out_csv=args.output,
            )
            print(f"Classified {len(df)} loci from raw FASTA/GFF3 -> {args.output}")
            return

        # If invoked with --data-root without explicit mode, verify required raw inputs exist (FAIL NONZERO if missing!)
        pf = check_preflight(project_root, proto_path, args.data_root, args.blast_bin_dir)
        if not pf["raw_gffs_accessible"] or not pf["blast_available"]:
            print(
                "ERROR: Raw execution requires staged RefSeq FASTA/GFF3 under --data-root/gffs and BLAST+ 2.17.0+ binaries.\n"
                f"Preflight status: {json.dumps(pf)}",
                file=sys.stderr,
            )
            sys.exit(2)
        print(
            "ERROR: Specify --raw-smoke-test, --check-tier2-preflight, or single-genome raw inputs "
            "(--target-fasta, --target-gff, --query-fasta, --loci-manifest, --output).",
            file=sys.stderr,
        )
        sys.exit(2)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
