"""
PanVis — Unit & Integration Tests for Unified Breakpoint Localization
and Portable Raw FASTA/GFF3 -> BLAST+ -> Classification Smoke Path.

Verifies unified breakpoint localization and raw-BLAST smoke path invariants:
  1. Clean 30-bp in-frame 3n insertion (HSP1 +1, HSP2 +1, 0 stops) MUST NOT be labeled verified_frameshift_junction.
  2. Non-monotonic HSP coordinate order MUST NOT be labeled verified_frameshift_junction.
  3. PGAP-only multi-HSP with unsupported short noise secondary HSP MUST NOT be labeled verified_frameshift_junction.
  4. Genuine supported monotonic reading-frame shift (+1 -> +2) returns verified_frameshift_junction with exact HSP provenance.
  5. Clean 3n insertion with an in-frame stop inside bridge DNA returns exact_internal_stop (NOT frameshift junction).
  6. Single-HSP internal stop codon returns exact_internal_stop with exact genomic coordinate.
  7. scripts/62_run_v8_1_direct_dna_engine.py MUST exit nonzero (exit != 0) when raw inputs or BLAST+ are missing!
  8. scripts/62_run_v8_1_direct_dna_engine.py --raw-smoke-test executes real FASTA/GFF3 -> tblastn -> HSP -> classification
     when BLAST+ is present (and validates fixture + preflight cleanly if BLAST+ is not installed in an offline CI container).
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from panvis.dna_classifier import (
    analyze_core_hsp_disruption_v8,
    locate_verified_disruption_breakpoint_v8,
)


def test_1_clean_30bp_inframe_insertion_not_junction():
    """Minimal regression case: 30-bp clean in-frame insertion (HSP1 q1-80 s1-240 +1, HSP2 q81-100 s271-330 +1)."""
    hsps = [
        {"qstart": 1, "qend": 80, "sstart": 1, "send": 240, "sframe": 1, "pident": 99.0, "evalue": 1e-40, "qseq": "A" * 80, "sseq": "A" * 80},
        {"qstart": 81, "qend": 100, "sstart": 271, "send": 330, "sframe": 1, "pident": 99.0, "evalue": 1e-10, "qseq": "A" * 20, "sseq": "A" * 20},
    ]
    fs, non_mono, bstop = analyze_core_hsp_disruption_v8(hsps, "+", contig_seq="ATG" + "GCT" * 109)
    assert not fs and not non_mono and not bstop
    bp = locate_verified_disruption_breakpoint_v8(hsps, qlen_aa=100, contig_seq="ATG" + "GCT" * 109)
    assert bp["bp_kind"] != "verified_frameshift_junction", f"Clean 3n insertion mislabeled: {bp}"
    assert not bp["is_localized_bp"]
    assert bp["bp_localization_tier"] == "unlocalized_pgap_pseudogene"


def test_2_non_monotonic_hsps_not_junction():
    """Non-monotonic HSP order must NOT be promoted to verified_frameshift_junction."""
    hsps = [
        {"qstart": 1, "qend": 60, "sstart": 500, "send": 679, "sframe": 1, "pident": 95.0, "evalue": 1e-30, "qseq": "A" * 60, "sseq": "A" * 60},
        {"qstart": 61, "qend": 100, "sstart": 100, "send": 219, "sframe": 2, "pident": 95.0, "evalue": 1e-20, "qseq": "A" * 40, "sseq": "A" * 40},
    ]
    fs, non_mono, _ = analyze_core_hsp_disruption_v8(hsps, "+")
    assert (not fs) and non_mono
    bp = locate_verified_disruption_breakpoint_v8(hsps, qlen_aa=100)
    assert bp["bp_kind"] != "verified_frameshift_junction", f"Non-monotonic HSP mislabeled: {bp}"
    assert not bp["is_localized_bp"]


def test_3_unsupported_short_secondary_hsp_not_junction():
    """PGAP-only multi-HSP with unsupported short (<15 aa) noise secondary HSP must NOT become verified_frameshift_junction."""
    hsps = [
        {"qstart": 1, "qend": 90, "sstart": 1, "send": 270, "sframe": 1, "pident": 98.0, "evalue": 1e-45, "qseq": "A" * 90, "sseq": "A" * 90},
        {"qstart": 92, "qend": 100, "sstart": 275, "send": 301, "sframe": 2, "pident": 90.0, "evalue": 1e-5, "qseq": "A" * 9, "sseq": "A" * 9},
    ]
    fs, non_mono, _ = analyze_core_hsp_disruption_v8(hsps, "+")
    assert not fs and not non_mono
    bp = locate_verified_disruption_breakpoint_v8(hsps, qlen_aa=100)
    assert bp["bp_kind"] != "verified_frameshift_junction", f"Unsupported short HSP mislabeled: {bp}"
    assert not bp["is_localized_bp"]


def test_4_true_supported_frameshift_junction_and_provenance():
    """Genuine supported monotonic reading-frame shift (+1 -> +2) returns verified_frameshift_junction + exact HSP provenance."""
    hsps = [
        {"qstart": 1, "qend": 70, "sstart": 101, "send": 310, "sframe": 1, "pident": 98.0, "evalue": 1e-35, "qseq": "A" * 70, "sseq": "A" * 70},
        {"qstart": 71, "qend": 100, "sstart": 310, "send": 399, "sframe": 3, "pident": 97.0, "evalue": 1e-12, "qseq": "A" * 30, "sseq": "A" * 30},
    ]
    fs, non_mono, _ = analyze_core_hsp_disruption_v8(hsps, "+")
    assert fs and not non_mono
    bp = locate_verified_disruption_breakpoint_v8(hsps, qlen_aa=100)
    assert bp["bp_kind"] == "verified_frameshift_junction"
    assert bp["is_localized_bp"] is True
    assert bp["bp_hsp1_sframe"] == 1 and bp["bp_hsp2_sframe"] == 3
    assert bp["bp_hsp1_qrange"] == "1-70" and bp["bp_hsp2_qrange"] == "71-100"
    assert bp["bp_genomic_pos"] == 310
    assert bp["bp_localization_basis"] == "supported_monotonic_frame_or_phase_shift"


def test_5_clean_3n_insertion_with_bridge_stop_returns_exact_stop():
    """Clean 3n insertion with an in-frame TAA stop inside bridge DNA returns exact_internal_stop, NOT frameshift junction."""
    hsps = [
        {"qstart": 1, "qend": 40, "sstart": 1, "send": 120, "sframe": 1, "pident": 99.0, "evalue": 1e-20, "qseq": "A" * 40, "sseq": "A" * 40},
        {"qstart": 41, "qend": 80, "sstart": 151, "send": 270, "sframe": 1, "pident": 99.0, "evalue": 1e-20, "qseq": "A" * 40, "sseq": "A" * 40},
    ]
    # Bridge codons between nt 121..150 include TAA at nt 130..132
    contig = "ATG" + "GCT" * 42 + "TAA" + "GCT" * 50
    fs, _, bstop = analyze_core_hsp_disruption_v8(hsps, "+", contig_seq=contig)
    assert (not fs) and bstop
    bp = locate_verified_disruption_breakpoint_v8(hsps, qlen_aa=80, contig_seq=contig)
    assert bp["bp_kind"] == "exact_internal_stop"
    assert bp["is_localized_bp"] is True
    assert bp["bp_localization_basis"] == "inframe_3n_bridge_stop_codon"


def test_6_single_hsp_internal_stop_exact_coord():
    """Single-HSP internal stop returns exact_internal_stop with exact 1-based coordinate."""
    hsps = [
        {"qstart": 1, "qend": 50, "sstart": 1001, "send": 1150, "sframe": 2, "pident": 96.0, "evalue": 1e-25,
         "qseq": "A" * 20 + "Q" + "A" * 29, "sseq": "A" * 20 + "*" + "A" * 29},
    ]
    bp = locate_verified_disruption_breakpoint_v8(hsps, qlen_aa=50)
    assert bp["bp_kind"] == "exact_internal_stop"
    assert bp["is_localized_bp"] is True
    assert bp["bp_genomic_pos"] == 1001 + 20 * 3 + 1


def test_7_raw_engine_missing_inputs_exits_nonzero():
    """Verify missing raw data root or missing files return a nonzero exit code."""
    s62 = os.path.join(ROOT, "scripts", "62_run_v8_1_direct_dna_engine.py")
    r1 = subprocess.run(
        [sys.executable, s62, "--project-root", ROOT, "--data-root", "/tmp/panvis_nonexistent_raw_dir_xyz"],
        capture_output=True, text=True,
    )
    assert r1.returncode != 0, f"Expected nonzero exit on missing raw data root, got {r1.returncode}!"

    r2 = subprocess.run(
        [sys.executable, s62, "--project-root", ROOT, "--check-tier2-preflight", "--require-raw-data",
         "--data-root", "/tmp/panvis_nonexistent_raw_dir_xyz"],
        capture_output=True, text=True,
    )
    assert r2.returncode != 0, f"Expected nonzero exit on --require-raw-data with missing dir, got {r2.returncode}!"


def test_8_raw_engine_smoke_test_end_to_end():
    """Live FASTA/GFF3 -> tblastn -> HSP -> classification smoke test."""
    s62 = os.path.join(ROOT, "scripts", "62_run_v8_1_direct_dna_engine.py")
    fx_dir = os.path.join(ROOT, "tests", "fixtures", "raw_smoke_fixture")
    for fn in ["target_genome.fna", "target_genome.gff", "queries.faa", "loci_manifest.json"]:
        assert os.path.isfile(os.path.join(fx_dir, fn)), f"Missing smoke fixture {fn}"

    # Check if BLAST+ is available in this environment
    r_pf = subprocess.run(
        [sys.executable, s62, "--project-root", ROOT, "--check-tier2-preflight"],
        capture_output=True, text=True,
    )
    assert r_pf.returncode == 0, f"Preflight failed: {r_pf.stderr}"
    if '"blast_available": true' in r_pf.stdout.lower():
        out_csv = os.path.join(tempfile.mkdtemp(prefix="panvis_smoke_"), "smoke_out.csv")
        r_sm = subprocess.run(
            [sys.executable, s62, "--project-root", ROOT, "--raw-smoke-test", "--output", out_csv],
            capture_output=True, text=True,
        )
        assert r_sm.returncode == 0, f"Real raw BLAST+ smoke test failed:\n{r_sm.stdout}\n{r_sm.stderr}"
        assert os.path.isfile(out_csv)


if __name__ == "__main__":
    for fn in [
        test_1_clean_30bp_inframe_insertion_not_junction,
        test_2_non_monotonic_hsps_not_junction,
        test_3_unsupported_short_secondary_hsp_not_junction,
        test_4_true_supported_frameshift_junction_and_provenance,
        test_5_clean_3n_insertion_with_bridge_stop_returns_exact_stop,
        test_6_single_hsp_internal_stop_exact_coord,
        test_7_raw_engine_missing_inputs_exits_nonzero,
        test_8_raw_engine_smoke_test_end_to_end,
    ]:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print("ALL 8 v8.1 BREAKPOINT & RAW SMOKE TESTS PASSED!")
