"""
PanVis Classifier Regression Tests (short-HSP frameshift & non-monotonic order):
  1. Synthetic 10%-length terminal +1-bp frameshift (previously missed by 15% gate) -> frameshift_split=True.
  2. Real L. plantarum rarA (5.46% secondary HSP, frame -3 -> -1) -> frameshift_split=True.
  3. Real C. glutamicum group_289 (4.19% secondary HSP, frame -3 -> -2) -> frameshift_split=True.
  4. Clean 30-bp in-frame 3n insertion -> frameshift_split=False (preserved).
  5. Weak spurious <15-aa secondary HSP -> frameshift_split=False (support threshold respected).
  6. Non-monotonic inverted HSP coordinates -> distinguished from literal frameshift.
  7. Class 3 evidence-source tier cleanly splits alignment-confirmed vs PGAP-annotation-only.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from panvis.dna_classifier import (
    select_core_locus_hsps_v6,
    analyze_core_hsp_disruption_v8,
    classify_c3_evidence_tier,
)


def test_short_10pct_terminal_frameshift_caught():
    """Synthetic regression case: +1 bp frameshift in a 10% terminal HSP."""
    grp = [
        {"qstart": 1, "qend": 270, "sstart": 1001, "send": 1810, "sframe": 1, "pident": 99.0, "evalue": 1e-150, "bitscore": 520.0, "qspan_cov": 0.90, "internal_stop": False},
        {"qstart": 271, "qend": 300, "sstart": 1812, "send": 1901, "sframe": 2, "pident": 96.7, "evalue": 1e-10, "bitscore": 60.0, "qspan_cov": 0.10, "internal_stop": False},
    ]
    core, uqcov, lo, hi, fs, stop = select_core_locus_hsps_v6(grp, qlen_aa=300)
    assert len(core) == 2
    assert fs is True, "10% terminal +1 bp frameshift must be detected!"
    assert stop is False


def test_real_lplantarum_rara_5pct_frameshift_caught():
    """Real L. plantarum GCF_001982205.1 rarA counterexample (5.46% gain, frame -3 -> -1)."""
    grp = [
        {"qstart": 1, "qend": 433, "sstart": 3912, "send": 2614, "sframe": -3, "pident": 99.769, "evalue": 0.0, "bitscore": 850.0, "qspan_cov": 433 / 458, "internal_stop": False},
        {"qstart": 434, "qend": 458, "sstart": 2612, "send": 2538, "sframe": -1, "pident": 100.0, "evalue": 1.03e-9, "bitscore": 52.0, "qspan_cov": 25 / 458, "internal_stop": False},
    ]
    core, uqcov, lo, hi, fs, stop = select_core_locus_hsps_v6(grp, qlen_aa=458)
    assert len(core) == 2
    assert fs is True, "Real L. plantarum rarA 1-bp shift must be flagged!"


def test_real_cglutamicum_group289_4pct_frameshift_caught():
    """Real C. glutamicum GCF_001518935.2 group_289 counterexample (4.19% gain, frame -3 -> -2)."""
    grp = [
        {"qstart": 22, "qend": 501, "sstart": 3161307, "send": 3159868, "sframe": -2, "pident": 98.542, "evalue": 0.0, "bitscore": 900.0, "qspan_cov": 480 / 501, "internal_stop": False},
        {"qstart": 1, "qend": 21, "sstart": 3161369, "send": 3161307, "sframe": -3, "pident": 95.238, "evalue": 6.03e-6, "bitscore": 45.0, "qspan_cov": 21 / 501, "internal_stop": False},
    ]
    core, uqcov, lo, hi, fs, stop = select_core_locus_hsps_v6(grp, qlen_aa=501)
    assert len(core) == 2
    assert fs is True, "Real C. glutamicum group_289 N-terminal frameshift must be flagged!"


def test_clean_30bp_inframe_insertion_still_intact():
    """Clean 30-bp in-frame insertion (same frame, 3n phase) must NOT be called frameshift."""
    grp = [
        {"qstart": 1, "qend": 100, "sstart": 1001, "send": 1300, "sframe": 1, "pident": 100.0, "evalue": 1e-60, "bitscore": 200.0, "qspan_cov": 0.50, "internal_stop": False},
        {"qstart": 101, "qend": 200, "sstart": 1331, "send": 1630, "sframe": 1, "pident": 100.0, "evalue": 1e-60, "bitscore": 200.0, "qspan_cov": 0.50, "internal_stop": False},
    ]
    _, _, _, _, fs, stop = select_core_locus_hsps_v6(grp, qlen_aa=200)
    assert fs is False and stop is False


def test_weak_sub15aa_hsp_not_false_frameshift():
    """Tiny weakly supported <15-aa secondary HSP must not trigger false frameshift."""
    grp = [
        {"qstart": 1, "qend": 290, "sstart": 1001, "send": 1870, "sframe": 1, "pident": 99.0, "evalue": 1e-160, "bitscore": 560.0, "qspan_cov": 290 / 300, "internal_stop": False},
        {"qstart": 291, "qend": 300, "sstart": 1872, "send": 1901, "sframe": 2, "pident": 80.0, "evalue": 1e-2, "bitscore": 20.0, "qspan_cov": 10 / 300, "internal_stop": False},
    ]
    _, _, _, _, fs, _ = select_core_locus_hsps_v6(grp, qlen_aa=300)
    assert fs is False, "Weak 10-aa e=1e-2 secondary HSP should not trigger literal frameshift!"


def test_non_monotonic_order_distinguished_from_frameshift():
    """Non-monotonic inverted HSP coordinates must set non_monotonic_order=True, frameshift_split=False."""
    core = [
        {"qstart": 1, "qend": 100, "sstart": 2001, "send": 2300, "sframe": 1, "pident": 95.0, "evalue": 1e-50, "bitscore": 190.0},
        {"qstart": 101, "qend": 200, "sstart": 1501, "send": 1800, "sframe": 1, "pident": 95.0, "evalue": 1e-50, "bitscore": 190.0},
    ]
    fs, non_mono, bstop = analyze_core_hsp_disruption_v8(core, "+")
    assert fs is False and non_mono is True and bstop is False


def test_c3_evidence_tier_separation():
    """Class 3 evidence tier cleanly splits alignment-confirmed vs PGAP-only."""
    assert classify_c3_evidence_tier("frameshift_split;pgap_pseudogene") == "alignment_confirmed_disruption"
    assert classify_c3_evidence_tier("internal_stop") == "alignment_confirmed_disruption"
    assert classify_c3_evidence_tier("pgap_pseudogene;length_ratio_0.65") == "pgap_pseudogene_annotation_only"
    assert classify_c3_evidence_tier("pgap_pseudogene") == "pgap_pseudogene_annotation_only"
    assert classify_c3_evidence_tier("length_ratio_1.95") == ""


if __name__ == "__main__":
    tests = [
        test_short_10pct_terminal_frameshift_caught,
        test_real_lplantarum_rara_5pct_frameshift_caught,
        test_real_cglutamicum_group289_4pct_frameshift_caught,
        test_clean_30bp_inframe_insertion_still_intact,
        test_weak_sub15aa_hsp_not_false_frameshift,
        test_non_monotonic_order_distinguished_from_frameshift,
        test_c3_evidence_tier_separation,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} v8 CLASSIFIER TESTS PASSED!")
