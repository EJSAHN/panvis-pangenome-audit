"""
PanVis — Direct Assembly-Mapped Audit of All 69 Class 2 Loci (Contig + Strand + Frame + Evaluated Target-ORF AA)
and Complete 21-Call Residual Patched-Strict Frame-Selection Trace + Valid-Signature Audit.

Outputs:
  - results/v8_1_class2_direct_69loci_audit.csv
  - results/v8_1_class2_direct_69loci_summary.json
  - results/v8_1_patched_strict_residual_21_trace.csv
  - results/v8_1_patched_strict_signature_audit.json
"""
import difflib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from panvis.dna_classifier import revcomp, translate_t11

RES_DIR = os.path.join(ROOT, "results")
WSL_BASE = os.environ.get("PANVIS_WORKDIR", os.path.join(ROOT, "panvis_panaroo_workdir"))
WSL_GFFS = os.path.join(WSL_BASE, "gffs")
WSL_PATCHED = os.path.join(WSL_BASE, "out_strict_patched")
FULL_CACHE = os.path.join(tempfile.gettempdir(), "panvis_v8_1_pankb_full61")
os.makedirs(FULL_CACHE, exist_ok=True)


def load_fasta_from_panaroo_gff(path: str) -> dict[str, str]:
    seqs, cur, buf, in_fa = {}, None, [], False
    with open(path, encoding="utf-8", errors="ignore") as f:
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


def parse_orf_coords(coord_str: str) -> tuple[int, int, str]:
    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*\(([+-])\)\s*$", str(coord_str or ""))
    if not m:
        return -1, -1, ""
    return int(m.group(1)), int(m.group(2)), m.group(3)


def kmer_containment(a: str, b: str, k: int = 5) -> float:
    if not a or not b or len(a) < k or len(b) < k:
        return 0.0
    sa = {a[i:i + k] for i in range(len(a) - k + 1)}
    sb = {b[i:i + k] for i in range(len(b) - k + 1)}
    return len(sa & sb) / max(1, min(len(sa), len(sb)))


def aa_identity_and_cov(a: str, b: str) -> tuple[float, float]:
    """Direct pairwise AA identity & shorter-sequence coverage using SequenceMatcher."""
    if not a or not b:
        return 0.0, 0.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    matches = sum(bl.size for bl in sm.get_matching_blocks())
    max_l = max(len(a), len(b))
    min_l = min(len(a), len(b))
    return round(100.0 * matches / max(1, max_l), 2), round(100.0 * matches / max(1, min_l), 2)


def fetch_full_pankb_csv(sp_key: str, acc: str):
    cp = os.path.join(FULL_CACHE, f"{sp_key}__{acc}.csv.gz")
    if os.path.exists(cp) and os.path.getsize(cp) > 100:
        try:
            df = pd.read_csv(cp, dtype=str).fillna("")
            if "nucleotide_seq" in df.columns:
                return sp_key, acc, df
        except Exception:
            pass
    url = f"https://pankb.org/gene_function/genome_info/genes/csv/?species={sp_key}&genome_id={acc}"
    for _ in range(3):
        try:
            r = requests.get(url, timeout=90)
            if r.status_code == 200 and len(r.text) > 100 and "nucleotide_seq" in r.text[:600]:
                df = pd.read_csv(io.StringIO(r.text), dtype=str).fillna("")
                keep = [c for c in [
                    "locus_tag", "gene", "start_position", "end_position",
                    "nucleotide_seq", "aminoacid_seq", "original_locus_tag", "original_exact_match"
                ] if c in df.columns]
                df_s = df[keep].copy()
                df_s.to_csv(cp, index=False, compression="gzip")
                return sp_key, acc, df_s
        except Exception:
            time.sleep(1.5)
    return sp_key, acc, None


def map_pankb_gene_on_assembly(nt_seq: str, s_pos: int, e_pos: int, seqs: dict[str, str], prefer_contig: str = ""):
    """
    Directly locate a PanKB gene's exact contig, 1-based start/end, and strand (+/-)
    on the RefSeq assembly FASTA by matching its nucleotide_seq at start_position..end_position
    (or exact substring search if needed).
    Returns (contig, lo_1, hi_1, strand, method).
    """
    nt = str(nt_seq or "").strip().upper()
    if len(nt) < 12:
        return "", -1, -1, "", "no_nt_seq"
    nt_rc = revcomp(nt)
    ctgs = [prefer_contig] + [c for c in seqs.keys() if c != prefer_contig] if prefer_contig in seqs else list(seqs.keys())

    # 1. Exact coordinate check at (s_pos, e_pos) allowing 0-based/1-based offset (±3 bp)
    if s_pos > 0 and e_pos >= s_pos:
        for ctg in ctgs:
            cseq = seqs[ctg]
            clen = len(cseq)
            if e_pos > clen + 3:
                continue
            for delta_s in (0, -1, 1):
                lo0 = s_pos - 1 + delta_s
                hi0 = lo0 + len(nt)
                if 0 <= lo0 and hi0 <= clen:
                    sub = cseq[lo0:hi0]
                    if sub == nt:
                        return ctg, lo0 + 1, hi0, "+", "exact_coord_nt_match"
                    if sub == nt_rc:
                        return ctg, lo0 + 1, hi0, "-", "exact_coord_nt_match"

    # 2. Exact full-sequence substring search across contigs (handles 100% of coordinate shifts/contigs)
    for ctg in ctgs:
        cseq = seqs[ctg]
        idx = cseq.find(nt)
        if idx != -1:
            return ctg, idx + 1, idx + len(nt), "+", "exact_substring_nt_match"
        idx_r = cseq.find(nt_rc)
        if idx_r != -1:
            return ctg, idx_r + 1, idx_r + len(nt), "-", "exact_substring_nt_match"
    return "", -1, -1, "", "unmapped_nt_seq"


def calc_frame(lo_1: int, hi_1: int, strand: str, clen: int) -> int:
    if lo_1 <= 0 or hi_1 <= 0 or strand not in ("+", "-"):
        return 0
    return ((lo_1 - 1) % 3) + 1 if strand == "+" else -(((clen - hi_1) % 3) + 1)


def run_class2_direct_69loci_audit():
    t0 = time.time()
    df_v8 = pd.read_csv(os.path.join(RES_DIR, "v8_direct_dna_census_10species_all_22065_cells.csv.gz"), low_memory=False)
    c2 = df_v8[df_v8["physical_class_resolved"] == "2_INTACT_UNANNOTATED_ORF"].copy().reset_index(drop=True)
    assert len(c2) == 69, f"Expected 69 Class 2 loci, got {len(c2)}"
    pairs = sorted(set(zip(c2["sp_key"], c2["accession"])))
    print(f"[Class2-Audit] Auditing ALL {len(c2)} Class 2 loci across {len(pairs)} genomes (direct contig+strand+frame+ORF-AA)...", flush=True)

    pk_tables = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_full_pankb_csv, spk, acc) for spk, acc in pairs]
        for fut in as_completed(futs):
            spk, acc, gdf = fut.result()
            pk_tables[(spk, acc)] = gdf
    n_ok = sum(v is not None for v in pk_tables.values())
    assert n_ok == len(pairs), f"Failed to fetch full PanKB CSV for {len(pairs) - n_ok} genomes!"
    print(f"  Loaded {n_ok}/{len(pairs)} full PanKB CSVs with nucleotide_seq & aminoacid_seq.", flush=True)

    seq_cache = {}
    audit_rows = []
    for row in c2.itertuples(index=False):
        spk, acc, pg = row.sp_key, row.accession, row.pankb_gene
        if (spk, acc) not in seq_cache:
            gff_p = os.path.join(WSL_GFFS, spk, f"{acc}.gff")
            seq_cache[(spk, acc)] = load_fasta_from_panaroo_gff(gff_p)
        seqs = seq_cache[(spk, acc)]

        eval_ctg = str(row.tblastn_sseqid)
        eval_lo, eval_hi, eval_str = parse_orf_coords(row.orf_nt_coords)
        cseq = seqs.get(eval_ctg, "")
        clen = len(cseq)
        assert eval_lo > 0 and eval_hi <= clen and eval_str in ("+", "-"), f"Bad eval ORF coords for {acc} {pg}: {row.orf_nt_coords}"
        eval_dna = cseq[eval_lo - 1:eval_hi]
        if eval_str == "-":
            eval_dna = revcomp(eval_dna)
        eval_aa = translate_t11(eval_dna).rstrip("*")
        eval_frame = calc_frame(eval_lo, eval_hi, eval_str, clen)

        gdf = pk_tables[(spk, acc)]
        # Screen candidate PanKB genes:
        #   (A) ANY PanKB gene whose numeric start..end overlaps [eval_lo-100, eval_hi+100]
        #   (B) ANY PanKB gene with direct 5-mer containment >= 0.30 against eval_aa (genome-wide)
        same_locus_cands = []
        other_ov_cands = []
        gw_best = None
        gw_best_pid = -1.0

        for prow in gdf.itertuples(index=False):
            p_lt = str(prow.locus_tag).strip()
            p_cl = str(prow.gene).strip()
            p_s = int(float(prow.start_position)) if str(prow.start_position).strip() else -1
            p_e = int(float(prow.end_position)) if str(prow.end_position).strip() else -1
            p_nt = str(prow.nucleotide_seq).strip().upper()
            p_aa = str(prow.aminoacid_seq).strip().upper().rstrip("*")

            num_ov = (p_s > 0 and p_e >= eval_lo - 100 and p_s <= eval_hi + 100)
            km = kmer_containment(eval_aa, p_aa, k=5) if p_aa else 0.0

            if not num_ov and km < 0.30:
                continue

            pctg, plo, phi, pstr, pmeth = map_pankb_gene_on_assembly(p_nt, p_s, p_e, seqs, prefer_contig=eval_ctg)
            p_clen = len(seqs.get(pctg, "")) if pctg else 0
            pframe = calc_frame(plo, phi, pstr, p_clen) if pctg else 0
            pid, qcov = aa_identity_and_cov(eval_aa, p_aa) if p_aa else (0.0, 0.0)

            same_ctg = bool(pctg and pctg == eval_ctg)
            ov_bp = max(0, min(eval_hi, phi) - max(eval_lo, plo) + 1) if (same_ctg and plo > 0) else 0
            same_str = bool(same_ctg and pstr == eval_str)
            same_fr = bool(same_str and pframe == eval_frame)

            cand = {
                "locus_tag": p_lt, "cluster": p_cl, "contig": pctg, "lo": plo, "hi": phi,
                "strand": pstr, "frame": pframe, "map_method": pmeth,
                "same_contig": same_ctg, "same_strand": same_str, "same_frame": same_fr,
                "ov_bp": ov_bp, "aa_pident": pid, "aa_qcov": qcov, "kmer5": round(km, 4),
                "p_aa_len": len(p_aa),
            }
            if pid > gw_best_pid:
                gw_best_pid = pid
                gw_best = cand

            if same_ctg and ov_bp > 0:
                same_locus_cands.append(cand)
            elif num_ov:
                other_ov_cands.append(cand)

        # Pick best same-contig overlapping candidate (prioritizing same strand & highest AA identity)
        best_sl = None
        if same_locus_cands:
            best_sl = max(same_locus_cands, key=lambda d: (d["same_strand"], d["same_frame"], d["aa_pident"], d["ov_bp"]))

        # Final direct verdict strictly requires same contig + same strand + (same frame or >=70% direct AA identity & >=80% cov)!
        if best_sl is not None and best_sl["same_contig"] and best_sl["same_strand"] and best_sl["aa_pident"] >= 70.0 and best_sl["aa_qcov"] >= 80.0:
            verdict = "same_locus_pankb_call_verified"
            excl_reason = (
                "matched_same_contig_strand_frame_and_eval_orf_aa"
                if best_sl["same_frame"]
                else "matched_same_contig_strand_eval_orf_aa_shifted_start"
            )
            chosen = best_sl
        else:
            verdict = "no_matching_same_locus_pankb_call"
            if best_sl is not None:
                chosen = best_sl
                if not best_sl["same_strand"]:
                    excl_reason = f"same_contig_opposite_strand_only(pankb={best_sl['strand']},eval={eval_str},aa_pid={best_sl['aa_pident']}%)"
                elif not best_sl["same_frame"]:
                    excl_reason = f"same_contig_same_strand_alt_frame_only(pankb_fr={best_sl['frame']},eval_fr={eval_frame},aa_pid={best_sl['aa_pident']}%)"
                else:
                    excl_reason = f"same_contig_low_aa_identity(aa_pid={best_sl['aa_pident']}%,qcov={best_sl['aa_qcov']}%)"
            elif other_ov_cands:
                # Prefer same-contig adjacent (non-overlapping within +-100 bp) if any, else different contig
                sc_adj = [c for c in other_ov_cands if c["same_contig"]]
                if sc_adj:
                    chosen = sc_adj[0]
                    excl_reason = f"same_contig_adjacent_nonoverlapping_only(pankb={chosen['lo']}-{chosen['hi']},eval={eval_lo}-{eval_hi},aa_pid={chosen['aa_pident']}%)"
                else:
                    chosen = other_ov_cands[0]
                    excl_reason = f"different_contig_numeric_coord_only(pankb_ctg={chosen['contig']},eval_ctg={eval_ctg})"
            elif gw_best is not None and gw_best["aa_pident"] >= 70.0:
                chosen = gw_best
                excl_reason = f"distant_paralog_or_other_locus_only(pankb_ctg={chosen['contig']}:{chosen['lo']}-{chosen['hi']},aa_pid={chosen['aa_pident']}%)"
            else:
                chosen = None
                excl_reason = "no_overlapping_or_homologous_pankb_call_in_genome"

        audit_rows.append({
            "species": row.species,
            "sp_key": spk,
            "accession": acc,
            "pankb_gene": pg,
            "gff_overlap_state": str(row.gff_overlap_state),
            "gff_overlap_locus": str(row.gff_overlap_locus or ""),
            "eval_contig": eval_ctg,
            "eval_orf_start": eval_lo,
            "eval_orf_end": eval_hi,
            "eval_orf_strand": eval_str,
            "eval_orf_frame": eval_frame,
            "eval_orf_len_aa": len(eval_aa),
            "eval_orf_aa_sha256_12": hashlib.sha256(eval_aa.encode()).hexdigest()[:12],
            "eval_orf_aa_head20": eval_aa[:20],
            "cand_pankb_locus_tag": chosen["locus_tag"] if chosen else "",
            "cand_pankb_cluster": chosen["cluster"] if chosen else "",
            "cand_pankb_contig": chosen["contig"] if chosen else "",
            "cand_pankb_start": chosen["lo"] if chosen else -1,
            "cand_pankb_end": chosen["hi"] if chosen else -1,
            "cand_pankb_strand": chosen["strand"] if chosen else "",
            "cand_pankb_frame": chosen["frame"] if chosen else 0,
            "cand_map_method": chosen["map_method"] if chosen else "none",
            "same_contig": chosen["same_contig"] if chosen else False,
            "same_strand": chosen["same_strand"] if chosen else False,
            "same_frame": chosen["same_frame"] if chosen else False,
            "coord_overlap_bp": chosen["ov_bp"] if chosen else 0,
            "eval_vs_pankb_aa_pident": chosen["aa_pident"] if chosen else 0.0,
            "eval_vs_pankb_aa_qcov": chosen["aa_qcov"] if chosen else 0.0,
            "eval_vs_pankb_kmer5": chosen["kmer5"] if chosen else 0.0,
            "gw_best_pankb_cluster": gw_best["cluster"] if gw_best else "",
            "gw_best_aa_pident": gw_best["aa_pident"] if gw_best else 0.0,
            "final_verdict": verdict,
            "verdict_detail": excl_reason,
        })

    df_a = pd.DataFrame(audit_rows)
    out_csv = os.path.join(RES_DIR, "v8_1_class2_direct_69loci_audit.csv")
    df_a.to_csv(out_csv, index=False)

    n_nomatch = int((df_a["final_verdict"] == "no_matching_same_locus_pankb_call").sum())
    n_match = int((df_a["final_verdict"] == "same_locus_pankb_call_verified").sum())
    alt16 = df_a[df_a["gff_overlap_state"] == "OVERLAP_INTACT_CDS"]
    alt16_nomatch = int((alt16["final_verdict"] == "no_matching_same_locus_pankb_call").sum())

    summary = {
        "n_class2_total": int(len(df_a)),
        "n_genomes_audited": int(len(pairs)),
        "n_same_locus_pankb_call_verified": n_match,
        "n_no_matching_same_locus_pankb_call": n_nomatch,
        "pct_no_matching_same_locus_pankb_call": round(100.0 * n_nomatch / max(1, len(df_a)), 2),
        "n_alt_frame_pgap_16_total": int(len(alt16)),
        "n_alt_frame_pgap_16_no_match": alt16_nomatch,
        "verdict_detail_counts": df_a["verdict_detail"].apply(lambda s: s.split("(")[0]).value_counts().to_dict(),
        "matched_loci_details": df_a[df_a["final_verdict"] == "same_locus_pankb_call_verified"][
            ["species", "accession", "pankb_gene", "cand_pankb_cluster", "same_contig", "same_strand", "same_frame", "eval_vs_pankb_aa_pident", "eval_vs_pankb_aa_qcov"]
        ].to_dict(orient="records"),
    }
    with open(os.path.join(RES_DIR, "v8_1_class2_direct_69loci_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[Class2-Audit] DONE in {time.time()-t0:.1f}s: {n_nomatch}/69 ({summary['pct_no_matching_same_locus_pankb_call']:.2f}%) no matching same-locus PanKB call; {n_match}/69 verified same-contig/strand/eval-ORF-AA matches!")
    print("  Breakdown:", summary["verdict_detail_counts"])
    print("  Alt-frame PGAP 16 no-match:", f"{alt16_nomatch}/{len(alt16)}")
    print("  Matched loci:", summary["matched_loci_details"])
    return summary


def panaroo_valid_check(dna: str, prot: str) -> bool:
    if len(dna) % 3 != 0:
        return False
    ps = prot.strip("X")
    if not ps:
        return False
    if "*" in ps[:-1]:
        return False
    return ps[0] == "M"


def run_residual21_and_signature_audit():
    t0 = time.time()
    st_df = pd.read_csv(os.path.join(RES_DIR, "v8_panaroo_strict_refound_9973_calls.tsv.gz"), sep="\t", dtype=str).fillna("")
    pt_df = pd.read_csv(os.path.join(RES_DIR, "v8_panaroo_strict_patched_refound_calls.tsv.gz"), sep="\t", dtype=str).fillna("")

    # 1. Exact multiset (Counter) comparison of validator-passing calls (stock vs patched) + validator scope metrics
    from collections import Counter

    def sig_multiset(df):
        cnt = Counter()
        meta = {}
        n_valid_rows = 0
        n_no_term_stop = n_non_acgt = n_int_X = 0
        for sp, acc, scaf, dna, prot, aid in zip(df["species"], df["gff_file"], df["scaffold_name"], df["dna_sequence"], df["prot_sequence"], df["annotation_id"]):
            if not panaroo_valid_check(dna, prot):
                continue
            n_valid_rows += 1
            ps = prot.strip("X")
            if not ps.endswith("*"):
                n_no_term_stop += 1
            if set(dna.upper()) - set("ACGT"):
                n_non_acgt += 1
            if "X" in ps:
                n_int_X += 1
            sig = (sp, acc, scaf, hashlib.sha256(dna.encode()).hexdigest(), hashlib.sha256(prot.encode()).hexdigest())
            cnt[sig] += 1
            if sig not in meta:
                meta[sig] = {"species": sp, "accession": acc, "scaffold": scaf, "annotation_id": aid, "dna_len": len(dna), "prot_len": len(ps)}
        return cnt, meta, n_valid_rows, {"n_no_term_stop": n_no_term_stop, "n_non_acgt_dna": n_non_acgt, "n_internal_X_prot": n_int_X}

    st_cnt, st_meta, n_st_valid, st_scope = sig_multiset(st_df)
    pt_cnt, pt_meta, n_pt_valid, pt_scope = sig_multiset(pt_df)
    shared_cnt = st_cnt & pt_cnt
    stock_only_cnt = st_cnt - pt_cnt
    patched_only_cnt = pt_cnt - st_cnt
    n_st_fail = int(len(st_df) - n_st_valid)
    n_pt_fail = int(len(pt_df) - n_pt_valid)
    assert n_st_valid == 3901 and n_st_fail == 6072, f"Unexpected stock counts: valid={n_st_valid}, fail={n_st_fail}"
    assert n_pt_valid == 3993 and n_pt_fail == 21, f"Unexpected patched counts: valid={n_pt_valid}, fail={n_pt_fail}"

    # 2. Trace ALL 21 residual invalid calls in patched strict!
    inv21 = pt_df[pt_df["panaroo_is_valid_gene"].str.lower() != "true"].copy().reset_index(drop=True)
    assert len(inv21) == 21, f"Expected 21 residual invalid patched calls, got {len(inv21)}"

    # Map each annotation_id -> cluster & node representative protein in WSL out_strict_patched
    trace_rows = []
    gpa_cache = {}
    gd_cache = {}
    for row in inv21.itertuples(index=False):
        sp = row.species
        acc = row.gff_file
        aid = row.annotation_id
        dna = row.dna_sequence.upper()
        emitted_prot = row.prot_sequence

        # Load Panaroo cluster membership & representative non-refound protein from out_strict_patched
        if sp not in gpa_cache:
            gpa = pd.read_csv(os.path.join(WSL_PATCHED, sp, "gene_presence_absence.csv"), dtype=str).fillna("")
            gd = pd.read_csv(os.path.join(WSL_PATCHED, sp, "gene_data.csv"), usecols=["annotation_id", "prot_sequence"], dtype=str).fillna("")
            gpa_cache[sp] = gpa
            gd_cache[sp] = dict(zip(gd["annotation_id"], gd["prot_sequence"]))
        gpa = gpa_cache[sp]
        gd_map = gd_cache[sp]

        cluster_name = ""
        node_rep_prot = ""
        if acc in gpa.columns:
            hit_rows = gpa[gpa[acc].str.contains(re.escape(aid), regex=True)]
            if len(hit_rows) > 0:
                cluster_name = str(hit_rows["Gene"].iloc[0])
                # Grab first non-refound member protein in this cluster as node representative
                for col in gpa.columns[3:]:
                    val = str(hit_rows[col].iloc[0]).strip()
                    if val and "refound" not in val:
                        first_id = val.split(";")[0].strip()
                        if first_id in gd_map and gd_map[first_id]:
                            node_rep_prot = gd_map[first_id]
                            break

        # Evaluate all 6 reading frames on dna_sequence
        dna_rc = revcomp(dna)
        frames = [
            ("+1", translate_t11(dna[0:])),
            ("+2", translate_t11(dna[1:])),
            ("+3", translate_t11(dna[2:])),
            ("-1", translate_t11(dna_rc[0:])),
            ("-2", translate_t11(dna_rc[1:])),
            ("-3", translate_t11(dna_rc[2:])),
        ]
        emitted_ps = emitted_prot.strip("X")
        emitted_frame = ""
        valid_frames = []
        for fid, fprot in frames:
            if fprot == emitted_ps or fprot.rstrip("*") == emitted_ps.rstrip("*"):
                emitted_frame = fid
            if panaroo_valid_check(dna, fprot):
                valid_frames.append((fid, fprot))

        valid_fid = valid_frames[0][0] if valid_frames else ""
        valid_fprot = valid_frames[0][1] if valid_frames else ""
        sim_emit_vs_node, _ = aa_identity_and_cov(emitted_ps.rstrip("*"), node_rep_prot.strip("X").rstrip("*")) if node_rep_prot else (np.nan, np.nan)
        sim_valid_vs_node, _ = aa_identity_and_cov(valid_fprot.rstrip("*"), node_rep_prot.strip("X").rstrip("*")) if (node_rep_prot and valid_fprot) else (np.nan, np.nan)

        trace_rows.append({
            "species": sp,
            "accession": acc,
            "scaffold_name": row.scaffold_name,
            "annotation_id": aid,
            "panaroo_cluster": cluster_name,
            "dna_len": len(dna),
            "dna_len_mod3_ok": (len(dna) % 3 == 0),
            "emitted_frame": emitted_frame,
            "emitted_prot_head25": emitted_ps[:25],
            "emitted_start_M_ok": (len(emitted_ps) > 0 and emitted_ps[0] == "M"),
            "emitted_no_internal_stop": ("*" not in emitted_ps[:-1]) if len(emitted_ps) > 1 else True,
            "valid_alt_frame_exists": len(valid_frames) > 0,
            "n_valid_alt_frames": len(valid_frames),
            "valid_alt_frame_id": valid_fid,
            "valid_alt_frame_prot_head25": valid_fprot[:25],
            "node_rep_prot_len": len(node_rep_prot.strip("X").rstrip("*")) if node_rep_prot else 0,
            "node_rep_prot_head25": node_rep_prot.strip("X")[:25] if node_rep_prot else "",
            "emitted_vs_node_rep_aa_pid": sim_emit_vs_node,
            "valid_alt_vs_node_rep_aa_pid": sim_valid_vs_node,
        })

    df_t21 = pd.DataFrame(trace_rows)
    out_t21 = os.path.join(RES_DIR, "v8_1_patched_strict_residual_21_trace.csv")
    df_t21.to_csv(out_t21, index=False)

    sig_audit = {
        "stock_total_calls": int(len(st_df)),
        "stock_fail_calls": n_st_fail,
        "stock_fail_pct": round(100.0 * n_st_fail / len(st_df), 2),
        "stock_valid_calls": int(n_st_valid),
        "patched_total_calls": int(len(pt_df)),
        "patched_fail_calls": n_pt_fail,
        "patched_fail_pct": round(100.0 * n_pt_fail / len(pt_df), 2),
        "patched_valid_calls": int(n_pt_valid),
        "fail_count_reduction_fold": round(n_st_fail / max(1, n_pt_fail), 2),
        "fail_rate_reduction_fold": round(
            (n_st_fail / len(st_df)) / max(1e-12, n_pt_fail / len(pt_df)), 2
        ),
        "valid_signature_overlap": {
            "exact_shared_calls_multiset": int(sum(shared_cnt.values())),
            "exact_shared_unique_signatures": int(len(shared_cnt)),
            "patched_only_calls_multiset": int(sum(patched_only_cnt.values())),
            "stock_only_calls_multiset": int(sum(stock_only_cnt.values())),
            "net_validator_passing_gain": int(n_pt_valid - n_st_valid),
            "stock_only_details": [st_meta[k] for k in sorted(stock_only_cnt)],
        },
        "patched_valid_3993_validator_scope_caveats": pt_scope,
        "residual_21_trace_summary": {
            "n_residual_invalid": int(len(df_t21)),
            "n_with_valid_alt_frame_on_same_dna": int(df_t21["valid_alt_frame_exists"].sum()),
            "n_with_dna_mod3_ok": int(df_t21["dna_len_mod3_ok"].sum()),
            "n_emitted_non_M_start": int((~df_t21["emitted_start_M_ok"]).sum()),
            "n_emitted_internal_stop": int((~df_t21["emitted_no_internal_stop"]).sum()),
        },
    }
    with open(os.path.join(RES_DIR, "v8_1_patched_strict_signature_audit.json"), "w", encoding="utf-8") as f:
        json.dump(sig_audit, f, indent=2)

    print(f"\n[Strict-Trace] DONE in {time.time()-t0:.1f}s:")
    print(f"  Fail count reduction: {sig_audit['fail_count_reduction_fold']}x ({sig_audit['stock_fail_calls']} -> {sig_audit['patched_fail_calls']})")
    print(f"  Fail rate reduction:  {sig_audit['fail_rate_reduction_fold']}x ({sig_audit['stock_fail_pct']}% -> {sig_audit['patched_fail_pct']}%)")
    print(f"  Valid calls (multiset): {sum(shared_cnt.values())} shared ({len(shared_cnt)} unique), {sum(patched_only_cnt.values())} patched-only, {sum(stock_only_cnt.values())} stock-only (net +{n_pt_valid - n_st_valid})")
    print(f"  Validator-passing caveats (n=3,993): {pt_scope}")
    print(f"  Residual 21 trace: {sig_audit['residual_21_trace_summary']}")
    return sig_audit


if __name__ == "__main__":
    run_class2_direct_69loci_audit()
    run_residual21_and_signature_audit()
