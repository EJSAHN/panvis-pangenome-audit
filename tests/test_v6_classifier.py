"""
PanVis v6.0 — Unit & Regression Tests for Direct-DNA Classifier Fixes.

Explicitly tests:
  1. Synthetic ORF edge cases (opposite-strand PGAP CDS, missing start, missing stop).
  2. Official NCBI Table-11 alternative start codons (CTG/ATT/ATC/ATA) + canonical preference.
  3. Tandem-paralog HSP span dilation fix (1.5 kb adjacent paralog MUST NOT break GFF overlap).
  4. Genuine frameshift-split HSP retention (<=300 bp non-overlapping continuation).
  5. Divergent intact ortholog (60-70% pident, intact ORF) -> Class 1b (NOT Class 3).
  6. Disrupted ortholog (internal stop / missing start / frameshift / PGAP pseudo) -> Class 3 with explicit disruption flags.
"""
import os, sys, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from panvis.dna_classifier import (
    revcomp,
    check_gff_overlap_v6,
    select_core_locus_hsps_v6,
    extract_verified_table11_orf_v6,
    classify_locus_v6,
)

THR = {
    "intact_min_union_qcov": 0.85,
    "intact_min_pident": 70.0,
    "intact_min_orf_len_ratio": 0.85,
    "intact_max_orf_len_ratio": 1.35,
    "divergent_intact_min_pident": 60.0,
    "divergent_intact_max_pident_exclusive": 70.0,
    "disrupted_min_union_qcov": 0.50,
    "disrupted_min_pident": 60.0,
    "truncated_edge_min_union_qcov": 0.10,
    "truncated_edge_min_pident": 60.0,
    "contig_edge_dist_bp": 200,
    "nearby_N_gap_min_run_bp": 20,
    "inter_flank_deletion_max_span_bp": 200000,
    "inter_flank_N_gap_min_run_bp": 20,
    "inter_flank_N_gap_min_total_bp": 20,
}


def test_counterexample_1_opposite_strand_cds_rejected():
    # A clean minus-strand ORF on positions 1..303, but tblastn hit is on PLUS strand (+1)!
    # On plus strand, revcomp("ATG" + "GCT"*99 + "TAA") = "TTA" + "AGC"*99 + "CAT" -> no ATG/stop in frame!
    minus_orf = "ATG" + "GCT" * 99 + "TAA"
    contig = revcomp(minus_orf)  # length 303
    by_ctg = {"ctg1": [(1, 303, "-", False, False, "oppGene", "LOC_OPP", "locus_tag=LOC_OPP")]}

    # 1. check_gff_overlap_v6 MUST reject opposite-strand CDS!
    st, g, lt, cs, ce, cstr, _ = check_gff_overlap_v6(by_ctg, "ctg1", 1, 303, hit_strand="+")
    assert st == "NO_GFF_CDS_OVERLAP", f"Expected NO_GFF_CDS_OVERLAP, got {st}"

    # 2. Even if someone passes opposite-strand pgap_cds_coords directly, extract_verified_table11_orf_v6 MUST reject it!
    orf = extract_verified_table11_orf_v6(contig, 1, 303, sframe=1, qlen_aa=100, pgap_cds_coords=(1, 303, "-"))
    assert orf["orf_is_intact_full"] is False, f"Opposite-strand CDS must NOT pass intact check: {orf}"


def test_counterexample_2_missing_start_codon_rejected():
    # PGAP CDS starting with GCG (NOT a Table-11 start codon!), ending with TAA, surrounded by stop codons upstream
    contig = "TAA" + "GCG" + "GCT" * 99 + "TAA"  # CDS at 4..306(+)
    orf = extract_verified_table11_orf_v6(contig, 4, 306, sframe=1, qlen_aa=100, pgap_cds_coords=(4, 306, "+"))
    assert orf["orf_has_start"] is False
    assert orf["orf_is_intact_full"] is False, f"CDS without Table-11 start must NOT be intact: {orf}"


def test_counterexample_3_missing_stop_codon_rejected():
    # PGAP CDS starting with ATG, NO terminal stop codon, contig ends immediately!
    contig = "ATG" + "GCT" * 99  # 300 bp, no stop codon
    orf = extract_verified_table11_orf_v6(contig, 1, 300, sframe=1, qlen_aa=100, pgap_cds_coords=(1, 300, "+"))
    assert orf["orf_has_stop"] is False
    assert orf["orf_is_intact_full"] is False, f"CDS without terminal stop must NOT be intact: {orf}"


def test_valid_table11_canonical_and_alternative_starts():
    # Canonical ATG
    c_atg = "TTT" + "ATG" + "GCT" * 99 + "TAA" + "GGG"
    o1 = extract_verified_table11_orf_v6(c_atg, 4, 306, sframe=1, qlen_aa=100, pgap_cds_coords=(4, 306, "+"))
    assert o1["orf_is_intact_full"] is True
    assert o1["orf_start_codon"] == "ATG"
    assert o1["orf_start_is_canonical"] is True
    assert o1["orf_source"] == "pgap_cds_raw_dna"

    # Alternative NCBI Table-11 start ATT (e.g., bacterial infC)
    c_att = "TAA" + "ATT" + "GCT" * 99 + "TGA" + "GGG"
    o2 = extract_verified_table11_orf_v6(c_att, 4, 306, sframe=1, qlen_aa=100, pgap_cds_coords=(4, 306, "+"))
    assert o2["orf_is_intact_full"] is True
    assert o2["orf_start_codon"] == "ATT"
    assert o2["orf_start_is_canonical"] is False


def test_tandem_paralog_hsp_span_not_dilated():
    # Primary gene at 1000..1900 (+1, 300 aa), adjacent tandem paralog at 3000..3900 (+1, overlapping query 1..300)
    h1 = {"sseqid": "c1", "pident": 99.0, "qlen": 300, "qstart": 1, "qend": 300, "q_span_cov": 1.0,
          "sstart": 1000, "send": 1900, "evalue": 1e-180, "bitscore": 600.0, "sframe": 1, "internal_stop": False}
    h2 = {"sseqid": "c1", "pident": 78.0, "qlen": 300, "qstart": 1, "qend": 300, "q_span_cov": 1.0,
          "sstart": 3000, "send": 3900, "evalue": 1e-120, "bitscore": 410.0, "sframe": 1, "internal_stop": False}
    core, u_qcov, lo_s, hi_s, fs, _ = select_core_locus_hsps_v6([h1, h2], qlen_aa=300, max_gap_bp=300)
    assert len(core) == 1, "Tandem paralog 1.1 kb away must NOT be merged into core HSP span!"
    assert (lo_s, hi_s) == (1000, 1900)
    assert fs is False

    # And PGAP CDS covering 1000..1902 (+) MUST match cleanly (fixing the 12/20 v5 Class-2 bug!)
    by_ctg = {"c1": [(1000, 1902, "+", False, False, "yfnF", "LOC_YFNF", "")]}
    st, g, lt, *_ = check_gff_overlap_v6(by_ctg, "c1", lo_s, hi_s, hit_strand="+")
    assert st == "OVERLAP_INTACT_CDS" and lt == "LOC_YFNF"


def test_true_frameshift_split_hsps_preserved():
    # Two adjacent non-overlapping halves separated by 1 bp frameshift on same strand
    h1 = {"sseqid": "c1", "pident": 98.0, "qlen": 300, "qstart": 1, "qend": 150, "q_span_cov": 0.50,
          "sstart": 1000, "send": 1449, "evalue": 1e-90, "bitscore": 300.0, "sframe": 1, "internal_stop": False}
    h2 = {"sseqid": "c1", "pident": 98.0, "qlen": 300, "qstart": 151, "qend": 300, "q_span_cov": 0.50,
          "sstart": 1451, "send": 1900, "evalue": 1e-89, "bitscore": 298.0, "sframe": 2, "internal_stop": False}
    core, u_qcov, lo_s, hi_s, fs, _ = select_core_locus_hsps_v6([h1, h2], qlen_aa=300, max_gap_bp=300)
    assert len(core) == 2
    assert u_qcov == 1.0
    assert fs is True


def test_divergent_intact_ortholog_gets_class_1b_not_class_3():
    intact_orf = {
        "orf_len_aa": 212, "orf_len_ratio": 0.986, "orf_start_codon": "ATG",
        "orf_start_is_canonical": True, "orf_has_start": True, "orf_has_stop": True,
        "orf_internal_stops": 0, "orf_n_count": 0, "orf_is_intact_full": True,
    }
    cls, reason, dflags, orth, para = classify_locus_v6(
        has_hit=True, union_qcov=0.99, pident=62.9, orf=intact_orf,
        frameshift_split=False, any_tbl_stop=False, syn_any=True, rbh_ok=True, rbh_top="group_4204",
        d_end=825000, near_n_bp=0, gff_st="OVERLAP_INTACT_CDS", gff_lt="LOC_1",
        same_ctg_flanks=True, diff_ctg_flanks=False, diff_ctg_near_end=False,
        fl_ctg="c1", fr_ctg="c1", fl_dend=820000, fr_dend=820000, fl_present=True, fr_present=True,
        inter_span=2500, inter_n=0, max_inter_n=0, inter_n_coords="", circ_wrap=False, thr=THR,
    )
    assert cls == "1b_DIVERGENT_INTACT_ORTHOLOG", f"Expected 1b_DIVERGENT_INTACT_ORTHOLOG, got {cls}"
    assert dflags == ""

    # Whereas a genuinely disrupted ortholog at 65% pident (with internal stop) MUST get Class 3 with explicit disruption flag!
    broken_orf = {**intact_orf, "orf_internal_stops": 1, "orf_is_intact_full": False}
    cls2, _, dflags2, _, _ = classify_locus_v6(
        has_hit=True, union_qcov=0.99, pident=65.0, orf=broken_orf,
        frameshift_split=False, any_tbl_stop=True, syn_any=True, rbh_ok=True, rbh_top="group_4204",
        d_end=825000, near_n_bp=0, gff_st="OVERLAP_PSEUDO_CDS", gff_lt="LOC_1",
        same_ctg_flanks=True, diff_ctg_flanks=False, diff_ctg_near_end=False,
        fl_ctg="c1", fr_ctg="c1", fl_dend=820000, fr_dend=820000, fl_present=True, fr_present=True,
        inter_span=2500, inter_n=0, max_inter_n=0, inter_n_coords="", circ_wrap=False, thr=THR,
    )
    assert cls2 == "3_PSEUDO_OR_FRAMESHIFT"
    assert "internal_stop" in dflags2 and "pgap_pseudogene" in dflags2


if __name__ == "__main__":
    test_counterexample_1_opposite_strand_cds_rejected()
    test_counterexample_2_missing_start_codon_rejected()
    test_counterexample_3_missing_stop_codon_rejected()
    test_valid_table11_canonical_and_alternative_starts()
    test_tandem_paralog_hsp_span_not_dilated()
    test_true_frameshift_split_hsps_preserved()
    test_divergent_intact_ortholog_gets_class_1b_not_class_3()
    print("ALL 7 v6.0 CLASSIFIER REGRESSION TESTS PASSED!")
