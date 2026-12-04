"""Generate deterministic 4-locus bacterial raw smoke fixture and v8.1 protocol manifest."""
import json
import os
import random
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from panvis.dna_classifier import CODON_TABLE_11, translate_t11

sense_codons = [c for c, aa in CODON_TABLE_11.items() if aa != "*"]


def make_gene_dna(n_aa: int, seed_offset: int = 0) -> str:
    r = random.Random(20261204 + seed_offset)
    body = "".join(r.choice(sense_codons) for _ in range(n_aa - 1))
    return "ATG" + body + "TAA"


def make_spacer(n_bp: int, seed_offset: int = 0) -> str:
    r = random.Random(99000 + seed_offset)
    return "".join(r.choice("ACGT") for _ in range(n_bp))


def main():
    fl1_dna = make_gene_dna(180, 1)
    g1_dna = make_gene_dna(220, 2)
    fl2_dna = make_gene_dna(180, 3)

    g2_query_dna = make_gene_dna(240, 4)
    g2_query_dna = g2_query_dna[:360] + "AAAAAA" + g2_query_dna[366:]
    g2_target_dna = g2_query_dna[:360] + "AAAAA" + g2_query_dna[366:]

    fl3_dna = make_gene_dna(180, 5)
    g3_query_dna = make_gene_dna(200, 6)
    fl4_dna = make_gene_dna(180, 7)

    g4_query_dna = make_gene_dna(220, 8)
    ins30 = "".join(random.Random(777).choice(sense_codons) for _ in range(10))
    g4_target_dna = g4_query_dna[:330] + ins30 + g4_query_dna[330:]
    fl5_dna = make_gene_dna(180, 9)

    parts = [
        ("sp0", make_spacer(600, 10), None),
        ("flank1", fl1_dna, "CDS"),
        ("sp1", make_spacer(400, 11), None),
        ("gene_intact_cds", g1_dna, "CDS"),
        ("sp2", make_spacer(400, 12), None),
        ("flank2", fl2_dna, "CDS"),
        ("sp3", make_spacer(400, 13), None),
        ("gene_fs_disrupted", g2_target_dna, "pseudogene"),
        ("sp4", make_spacer(400, 14), None),
        ("flank3", fl3_dna, "CDS"),
        ("sp5", make_spacer(500, 15), None),
        ("flank4", fl4_dna, "CDS"),
        ("sp6", make_spacer(400, 16), None),
        ("gene_clean_3n_ins", g4_target_dna, "CDS"),
        ("sp7", make_spacer(400, 17), None),
        ("flank5", fl5_dna, "CDS"),
        ("sp8", make_spacer(600, 18), None),
    ]

    contig_seq = []
    gff_lines = ["##gff-version 3"]
    pos = 1
    for name, seq, feat in parts:
        s1 = pos
        e1 = pos + len(seq) - 1
        contig_seq.append(seq)
        if feat == "CDS":
            gff_lines.append(f"CTG_SMOKE_1\tRefSeq\tCDS\t{s1}\t{e1}\t.\t+\t0\tID=cds-{name};locus_tag=SMK_{name};gene={name}")
        elif feat == "pseudogene":
            gff_lines.append(f"CTG_SMOKE_1\tRefSeq\tCDS\t{s1}\t{e1}\t.\t+\t0\tID=cds-{name};locus_tag=SMK_{name};pseudo=true;Note=frameshifted")
        pos = e1 + 1

    full_seq = "".join(contig_seq)
    fx_dir = os.path.join(ROOT, "tests", "fixtures", "raw_smoke_fixture")
    os.makedirs(fx_dir, exist_ok=True)
    with open(os.path.join(fx_dir, "target_genome.fna"), "w", encoding="utf-8") as f:
        f.write(">CTG_SMOKE_1 synthetic_bacterial_contig_smoke_fixture\n")
        for i in range(0, len(full_seq), 80):
            f.write(full_seq[i:i + 80] + "\n")
    with open(os.path.join(fx_dir, "target_genome.gff"), "w", encoding="utf-8") as f:
        f.write("\n".join(gff_lines) + "\n")

    queries = {
        "flank1": translate_t11(fl1_dna).rstrip("*"),
        "gene_intact_cds": translate_t11(g1_dna).rstrip("*"),
        "flank2": translate_t11(fl2_dna).rstrip("*"),
        "gene_fs_disrupted": translate_t11(g2_query_dna).rstrip("*"),
        "flank3": translate_t11(fl3_dna).rstrip("*"),
        "gene_clean_del": translate_t11(g3_query_dna).rstrip("*"),
        "flank4": translate_t11(fl4_dna).rstrip("*"),
        "gene_clean_3n_ins": translate_t11(g4_query_dna).rstrip("*"),
        "flank5": translate_t11(fl5_dna).rstrip("*"),
    }
    with open(os.path.join(fx_dir, "queries.faa"), "w", encoding="utf-8") as f:
        for qid, aa in queries.items():
            f.write(f">{qid}\n{aa}\n")

    manifest = [
        {"gene_id": "gene_intact_cds", "flankL": "flank1", "flankR": "flank2", "expected_class": "1_INTACT_REFSEQ_CDS"},
        {"gene_id": "gene_fs_disrupted", "flankL": "flank2", "flankR": "flank3", "expected_class": "3_PSEUDO_OR_FRAMESHIFT", "expected_bp_kind": "verified_frameshift_junction"},
        {"gene_id": "gene_clean_del", "flankL": "flank3", "flankR": "flank4", "expected_class": "5_CONFIRMED_SYNTENIC_DELETION"},
        {"gene_id": "gene_clean_3n_ins", "flankL": "flank4", "flankR": "flank5", "expected_class": "1_INTACT_REFSEQ_CDS"},
    ]
    with open(os.path.join(fx_dir, "loci_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    p8 = json.load(open(os.path.join(ROOT, "results", "v8_protocol_and_amendments.json"), encoding="utf-8"))
    p8["protocol_version"] = "PanVis_v8.1_DirectDNA_SixPipeline_Hardened"
    p8["version"] = "v8.1"
    p8["protocol_amendment_history"].append({
        "version": "v8.1_unified_breakpoint_class2_and_raw_engine_amendment",
        "timestamp_utc": "2026-12-04T09:10:00Z",
        "scope": (
            "(1) Unified Class 3 breakpoint localization (locate_verified_disruption_breakpoint_v8 in panvis/dna_classifier.py) "
            "sharing exact HSP-support, monotonic-order, and reading-frame/phase-shift criteria with analyze_core_hsp_disruption_v8, "
            "separating verified frameshift junctions from internal-stop coordinates inside frameshift-subtype loci and adding paired McNemar tests; "
            "(2) Added direct contig+strand+frame+evaluated-ORF-AA audit table for all 69 Class 2 loci against RefSeq FASTAs and live PanKB "
            "nucleotide/protein sequences (v8_1_class2_direct_69loci_audit.csv); "
            "(3) Added 21-call residual patched-strict frame-selection trace table (v8_1_patched_strict_residual_21_trace.csv); "
            "(4) Added portable raw FASTA/GFF3 -> BLAST+ tblastn -> classification engine (scripts/62_run_v8_1_direct_dna_engine.py) "
            "with bundled 4-locus smoke fixture and strict nonzero exit on missing inputs."
        ),
    })
    with open(os.path.join(ROOT, "results", "v8_1_protocol_and_amendments.json"), "w", encoding="utf-8") as f:
        json.dump(p8, f, indent=2)
    print(f"Created raw_smoke_fixture ({len(full_seq)} bp) and v8_1_protocol_and_amendments.json!")


if __name__ == "__main__":
    main()
