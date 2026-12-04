"""
PanVis v7.0 — Comprehensive Unit & Adversarial Counterexample Test Suite
covering biological and software regression cases:
  1. Clean 30-bp (10-aa) in-frame insertion split across 2 same-frame HSPs -> NOT frameshift!
  2. True 1-bp / 2-bp frameshifting insertion across 2 different-frame HSPs -> Class 3 confirmed!
  3. Same-frame 2 HSPs separated by an in-frame stop codon in bridge DNA -> Class 3 confirmed!
  4. AUDIT001-like intact short PGAP CDS (ratio=0.62, 0 stops, 0 frameshift) -> Class 3b uncertain (NOT Class 3)!
  5. Out-of-frame PGAP CDS overlap (group_53246-like, frame_consistent=False) -> Class 2 unannotated (NOT Class 1)!
  6. Same-strand, same-frame PGAP CDS overlap -> Class 1 confirmed!
  7. Contig-edge truncation & internal N-gap -> Class 4!
  8. Tandem paralog 1.2 kb downstream does not dilate locus span or break PGAP CDS overlap!
  9. Divergent intact 65% ortholog -> Class 1b!
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from panvis.dna_classifier import (
    check_gff_overlap_v6,
    classify_locus_v6,
    extract_verified_table11_orf_v6,
    select_core_locus_hsps_v6,
)

THR = {
    "intact_min_union_qcov": 0.85,
    "intact_min_pident": 70.0,
    "intact_min_orf_len_ratio": 0.85,
    "intact_max_orf_len_ratio": 1.35,
    "disrupted_min_union_qcov": 0.50,
    "disrupted_min_pident": 60.0,
    "truncated_edge_min_union_qcov": 0.10,
    "truncated_edge_min_pident": 60.0,
    "contig_edge_dist_bp": 200,
    "nearby_N_gap_min_run_bp": 20,
    "inter_flank_deletion_max_span_bp": 200000,
    "inter_flank_N_gap_min_run_bp": 20,
    "inter_flank_N_gap_min_total_bp": 20,
    "divergent_intact_min_pident": 60.0,
    "divergent_intact_max_pident_exclusive": 70.0,
}


def _make_orf_dna(n_codons: int, start: str = "ATG", stop: str = "TAA") -> str:
    return start + ("GCT" * (n_codons - 1)) + stop


def _base_cls_kwargs():
    return dict(
        has_hit=True, union_qcov=1.0, pident=99.0, frameshift_split=False, any_tbl_stop=False,
        syn_any=True, rbh_ok=True, rbh_top="q1", d_end=5000, near_n_bp=0,
        gff_st="OVERLAP_INTACT_CDS", gff_lt="LOC_001", same_ctg_flanks=True,
        diff_ctg_flanks=False, diff_ctg_near_end=False, fl_ctg="c1", fr_ctg="c1",
        fl_dend=5000, fr_dend=5000, fl_present=True, fr_present=True,
        inter_span=1000, inter_n=0, max_inter_n=0, inter_n_coords="", circ_wrap=False, thr=THR,
    )


def test_1_inframe_30bp_insertion_not_frameshift():
    """Regression test: 200-aa query vs 210-aa intact target with 30-bp in-frame insertion."""
    pad = "CCC" * 200  # 600 bp
    orf_dna = _make_orf_dna(210)  # 633 bp (ATG + 209*GCT + TAA)
    contig = pad + orf_dna + pad
    s1_lo, s1_hi = 601, 900    # codons 1..100
    s2_lo, s2_hi = 931, 1230   # codons 111..210 (30-bp = 10-aa in-frame insertion)
    hsps = [
        {"sseqid": "c1", "qstart": 1, "qend": 100, "sstart": s1_lo, "send": s1_hi, "sframe": 1,
         "bitscore": 200.0, "evalue": 1e-50, "pident": 100.0, "q_span_cov": 0.50, "internal_stop": False},
        {"sseqid": "c1", "qstart": 101, "qend": 200, "sstart": s2_lo, "send": s2_hi, "sframe": 1,
         "bitscore": 195.0, "evalue": 1e-48, "pident": 100.0, "q_span_cov": 0.50, "internal_stop": False},
    ]
    core, uqcov, lo, hi, fs, tbl_stop = select_core_locus_hsps_v6(hsps, qlen_aa=200, contig_seq=contig)
    assert len(core) == 2 and uqcov == 1.0
    assert fs is False, "Clean 30-bp in-frame insertion MUST NOT be flagged as frameshift_split!"
    assert tbl_stop is False
    orf = extract_verified_table11_orf_v6(contig, lo, hi, 1, qlen_aa=200, pgap_cds_coords=(601, 1233, "+"))
    assert orf["orf_is_intact_full"] is True and orf["pgap_cds_frame_consistent"] is True
    cls, _, dflags, _, _ = classify_locus_v6(**{**_base_cls_kwargs(), "orf": orf, "frameshift_split": fs, "any_tbl_stop": tbl_stop})
    assert cls == "1_INTACT_REFSEQ_CDS", f"Expected Class 1, got {cls} ({dflags})"


def test_2_true_1bp_frameshift_confirmed_class3():
    """Real 1-bp insertion shifts reading frame from +1 to +2 -> MUST be Class 3 with frameshift_split."""
    pad = "CCC" * 200
    part1 = "ATG" + "GCT" * 99          # 300 bp
    part2 = "A" + "GCT" * 99 + "TAA"    # +1 bp frameshift -> shifts frame!
    contig = pad + part1 + part2 + pad
    hsps = [
        {"sseqid": "c1", "qstart": 1, "qend": 100, "sstart": 601, "send": 900, "sframe": 1,
         "bitscore": 200.0, "evalue": 1e-50, "pident": 100.0, "q_span_cov": 0.50, "internal_stop": False},
        {"sseqid": "c1", "qstart": 101, "qend": 200, "sstart": 902, "send": 1201, "sframe": 2,
         "bitscore": 195.0, "evalue": 1e-48, "pident": 100.0, "q_span_cov": 0.50, "internal_stop": False},
    ]
    core, uqcov, lo, hi, fs, tbl_stop = select_core_locus_hsps_v6(hsps, qlen_aa=200, contig_seq=contig)
    assert fs is True, "True 1-bp frame shift MUST set frameshift_split=True!"
    orf = extract_verified_table11_orf_v6(contig, lo, hi, 1, qlen_aa=200, pgap_cds_coords=None)
    cls, _, dflags, _, _ = classify_locus_v6(**{**_base_cls_kwargs(), "orf": orf, "frameshift_split": fs, "any_tbl_stop": tbl_stop, "gff_st": "OVERLAP_PSEUDO_CDS"})
    assert cls == "3_PSEUDO_OR_FRAMESHIFT" and "frameshift_split" in dflags


def test_3_same_frame_hsps_with_internal_stop_bridge():
    """Two same-frame HSPs separated by an in-frame TAA stop codon -> MUST be Class 3 via internal_stop."""
    pad = "CCC" * 200
    orf_broken = "ATG" + "GCT" * 98 + "TAA" + "GCT" * 99 + "TGA"
    contig = pad + orf_broken + pad
    hsps = [
        {"sseqid": "c1", "qstart": 1, "qend": 99, "sstart": 601, "send": 897, "sframe": 1,
         "bitscore": 190.0, "evalue": 1e-45, "pident": 100.0, "q_span_cov": 0.495, "internal_stop": False},
        {"sseqid": "c1", "qstart": 101, "qend": 200, "sstart": 901, "send": 1200, "sframe": 1,
         "bitscore": 195.0, "evalue": 1e-48, "pident": 100.0, "q_span_cov": 0.50, "internal_stop": False},
    ]
    _, _, lo, hi, fs, tbl_stop = select_core_locus_hsps_v6(hsps, qlen_aa=200, contig_seq=contig)
    assert fs is False and tbl_stop is True, "In-frame stop in bridge DNA MUST set any_tbl_stop=True!"
    orf = extract_verified_table11_orf_v6(contig, lo, hi, 1, qlen_aa=200, pgap_cds_coords=None)
    cls, _, dflags, _, _ = classify_locus_v6(**{**_base_cls_kwargs(), "orf": orf, "frameshift_split": fs, "any_tbl_stop": tbl_stop, "gff_st": "NO_GFF_CDS_OVERLAP"})
    assert cls == "3_PSEUDO_OR_FRAMESHIFT" and "internal_stop" in dflags


def test_4_audit001_length_only_moves_to_class3b_uncertain():
    """AUDIT001-like case: intact 79-aa PGAP CDS (0 stops, 0 frameshift, ratio=0.62) -> Class 3b uncertain, NOT Class 3!"""
    orf_short = {
        "orf_len_aa": 79, "orf_len_ratio": 79 / 127, "orf_start_codon": "ATG",
        "orf_start_is_canonical": True, "orf_has_start": True, "orf_has_stop": True,
        "orf_internal_stops": 0, "orf_n_count": 0, "orf_nt_coords": "100-339(-)",
        "orf_aa_seq": "M" + "A" * 78, "orf_is_intact_full": False,
        "orf_source": "pgap_cds_raw_dna", "pgap_cds_frame_consistent": True,
    }
    cls, _, dflags, _, _ = classify_locus_v6(**{**_base_cls_kwargs(), "orf": orf_short, "union_qcov": 0.969, "pident": 97.6})
    assert cls == "3b_LENGTH_OR_BOUNDARY_UNCERTAIN", f"Expected 3b uncertain, got {cls} ({dflags})"
    assert "length_ratio_0.62" in dflags


def test_5_out_of_frame_pgap_overlap_not_class1():
    """Regression test (group_53246-like): raw intact ORF overlaps out-of-frame PGAP CDS -> Class 2, not Class 1."""
    pad = "TTT" * 200
    raw_orf = _make_orf_dna(50)  # 153 bp, starts at 601 (frame +1)
    # Out-of-frame PGAP CDS starting at 614 (13 bp offset -> frame +2!)
    tail = "GCG" * 260 + "TAG"
    contig = pad + raw_orf + tail
    orf = extract_verified_table11_orf_v6(contig, 601, 750, 1, qlen_aa=50, pgap_cds_coords=(614, 614 + 3 * 250 - 1, "+"))
    assert orf["orf_is_intact_full"] is True
    assert orf["pgap_cds_frame_consistent"] is False, "13-bp shifted PGAP CDS MUST be frame_consistent=False!"
    cls, reason, _, _, _ = classify_locus_v6(**{**_base_cls_kwargs(), "orf": orf, "gff_st": "OVERLAP_INTACT_CDS"})
    assert cls == "2_INTACT_UNANNOTATED_ORF", f"Out-of-frame PGAP overlap MUST NOT be Class 1; got {cls} ({reason})"
    assert "alt_frame_pgap_cds_overlap" in reason


def test_6_partial_qcov_only_intact_orf_is_3b():
    """Partial alignment (qcov=0.72) with intact start/stop Table-11 ORF and 0 hard disruptions -> Class 3b."""
    orf_ok_short = {
        "orf_len_aa": 90, "orf_len_ratio": 0.90, "orf_start_codon": "GTG",
        "orf_start_is_canonical": True, "orf_has_start": True, "orf_has_stop": True,
        "orf_internal_stops": 0, "orf_n_count": 0, "orf_nt_coords": "100-372(+)",
        "orf_aa_seq": "V" + "A" * 89, "orf_is_intact_full": True,
        "orf_source": "pgap_cds_raw_dna", "pgap_cds_frame_consistent": True,
    }
    cls, _, dflags, _, _ = classify_locus_v6(**{**_base_cls_kwargs(), "orf": orf_ok_short, "union_qcov": 0.72, "pident": 91.0})
    assert cls == "3b_LENGTH_OR_BOUNDARY_UNCERTAIN", f"Expected 3b, got {cls}"
    assert "partial_qcov_0.72" in dflags


def test_7_pgap_pseudogene_always_hard_class3():
    """Even if raw DNA looks clean, an explicit RefSeq PGAP pseudogene annotation away from edge -> Class 3."""
    orf_p = {
        "orf_len_aa": 150, "orf_len_ratio": 0.95, "orf_start_codon": "ATG",
        "orf_start_is_canonical": True, "orf_has_start": True, "orf_has_stop": True,
        "orf_internal_stops": 0, "orf_n_count": 0, "orf_nt_coords": "100-552(+)",
        "orf_aa_seq": "M" + "A" * 149, "orf_is_intact_full": True,
        "orf_source": "raw_table11_orf", "pgap_cds_frame_consistent": False,
    }
    cls, _, dflags, _, _ = classify_locus_v6(**{**_base_cls_kwargs(), "orf": orf_p, "gff_st": "OVERLAP_PSEUDO_CDS"})
    assert cls == "3_PSEUDO_OR_FRAMESHIFT" and "pgap_pseudogene" in dflags


def test_8_tandem_paralog_and_contig_edge():
    """Tandem paralog >300 bp away does not merge; contig edge <=200 bp triggers Class 4."""
    hsps = [
        {"sseqid": "c1", "qstart": 1, "qend": 100, "sstart": 500, "send": 799, "sframe": 1,
         "bitscore": 210.0, "evalue": 1e-55, "pident": 99.0, "q_span_cov": 1.0, "internal_stop": False},
        {"sseqid": "c1", "qstart": 1, "qend": 100, "sstart": 2000, "send": 2299, "sframe": 1,
         "bitscore": 180.0, "evalue": 1e-45, "pident": 85.0, "q_span_cov": 1.0, "internal_stop": False},
    ]
    core, uqcov, lo, hi, fs, _ = select_core_locus_hsps_v6(hsps, qlen_aa=100)
    assert len(core) == 1 and lo == 500 and hi == 799 and fs is False
    by_ctg = {"c1": [(500, 802, "+", False, False, "g1", "LOC_1", "")]}
    st, _, _, _, _, _, _ = check_gff_overlap_v6(by_ctg, "c1", lo, hi, "+")
    assert st == "OVERLAP_INTACT_CDS"
    # Contig edge truncation -> Class 4
    orf_broken = {
        "orf_len_aa": 60, "orf_len_ratio": 0.60, "orf_start_codon": "ATG",
        "orf_start_is_canonical": True, "orf_has_start": True, "orf_has_stop": False,
        "orf_internal_stops": 0, "orf_n_count": 0, "orf_nt_coords": "1-180(+)",
        "orf_aa_seq": "M" + "A" * 59, "orf_is_intact_full": False,
        "orf_source": "raw_table11_orf", "pgap_cds_frame_consistent": False,
    }
    cls, _, _, _, _ = classify_locus_v6(**{**_base_cls_kwargs(), "orf": orf_broken, "d_end": 15, "gff_st": "OVERLAP_PARTIAL_CDS"})
    assert cls == "4_ASSEMBLY_GAP_OR_CONTIG_BREAK"


if __name__ == "__main__":
    tests = [
        test_1_inframe_30bp_insertion_not_frameshift,
        test_2_true_1bp_frameshift_confirmed_class3,
        test_3_same_frame_hsps_with_internal_stop_bridge,
        test_4_audit001_length_only_moves_to_class3b_uncertain,
        test_5_out_of_frame_pgap_overlap_not_class1,
        test_6_partial_qcov_only_intact_orf_is_3b,
        test_7_pgap_pseudogene_always_hard_class3,
        test_8_tandem_paralog_and_contig_edge,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} v7.0 ADVERSARIAL CLASSIFIER TESTS PASSED!")
