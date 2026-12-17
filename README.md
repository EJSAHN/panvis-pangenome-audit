# PanVis

## Core genome membership and coding integrity · v2.0.0

**[What does the last missing call tell us about bacterial core-genome conservation?](PanVis_v9_4/README.md)**

Start in [PanVis_v9_4](PanVis_v9_4/) for the analysis of the four complete bacterial panels, the ten-species comparison and the accompanying figures and supplementary tables. The [verification guide](PanVis_v9_4/README.md) describes what can be replayed from the archived tables and which inputs must be obtained separately.

## Earlier analysis · v1.0.1

The files at the repository root support the earlier study. Its original snapshot is available on [GitHub](https://github.com/EJSAHN/panvis-pangenome-audit/tree/v1.0.1) and [Zenodo](https://doi.org/10.5281/zenodo.24843280). For this release we replaced machine-specific paths in the earlier audit log with portable labels and refreshed its checksum and that of this README. The analysis values are unchanged.

**Earlier manuscript** *Direct-DNA verification across six pangenome pipelines exposes cluster over-splitting, long-read frameshift confounding, and an ORF-validation bypass in Panaroo strict refinding*  
**Authors:** Ezekiel Ahn, Insuck Baek, Sookyung Oh, Moon S. Kim, Lyndel W. Meinhardt, Clint Magill

## Two-Tier Reproducibility Architecture

Tier 1 provides complete replay of the archived analytical ledgers and a portable raw single-genome Stage-1 integration fixture. Tier 2 provides research scripts and versioned commands requiring external raw-data staging and additional cohort preparation; this repository is not a turnkey fresh-input 636-genome rebuild. The smoke test validates the raw classification path, not equivalence of the complete cohort workflow.

### Tier 1 — Complete Offline Analytical Replay, Unit/Regression Suite & Raw-BLAST Smoke Test (Zero Network, ~45 seconds)
All derived assembly-level direct-DNA ledgers, bundled presence-absence matrices with full gene identifiers (`results/v8_bundled_matrices/*_clean.npz` containing `Xf`, `gids`, and `gene_ids` for all 10 bacterial species), 100% untruncated pairwise `tblastn` HSP alignment archives (`results/v8_census_per_species/v8_alignments_*.tsv.gz`; `22,051` rows, `0` truncated HSPs), the 606-table PanKB per-genome mechanism ledger (`11,301` Class 1 loci + `results/v8_complete_4species_rare_carriers.csv.gz` covering all 196 genomes of the four complete-species censuses), the **direct assembly-mapped 69-locus Class 2 contig/strand/frame/evaluated-ORF-AA audit** (`results/v8_1_class2_direct_69loci_audit.csv`, using `difflib.SequenceMatcher` matching-block fractions), six-pipeline direct-DNA census and five-way paired recovery tables (`101,020` verified absence events across PanKB, Roary 3.13.0 PGAP, and Panaroo 1.8.1 PGAP refind-off / stock strict / patched strict / default), **unified-locator Class 3 forensics ledgers with full HSP-pair provenance, full-precision single-pass rounding, and paired exact McNemar statistics** (`results/v8_1_class3_homopolymer_tech_recurrence_{pankb,panaroo_off}.csv.gz` and `results/v8_2_class3_forensics_summary.json`; `0` unflagged `verified_frameshift_junction` rows), **raw DNA & protein sequence ledgers for all `9,973` stock and `4,014` patched strict-refound calls plus the complete 21-call residual frame-selection trace with 21/21 N-padded emitted reading frames resolved** (`results/v8_2_patched_strict_residual_21_trace.csv`), the upstream Panaroo GitHub issue report (`manuscript/Panaroo_GitHub_Issue_Draft.md`), four native experimental essentiality datasets (including *Neurospora crassa* 35-WGS evidence), 16-species (`9,008` genomes) NCBI RefSeq metadata, 1,011-isolate *Saccharomyces cerevisiae* metadata, and a **bundled deterministic synthetic 4-locus bacterial regression/integration fixture** (`tests/fixtures/raw_smoke_fixture/`) are packaged directly inside this repository.

Run the strict end-to-end offline verifier (exits with code `1` on any mismatch):

```bash
python verify_all_offline.py
```

*Note on verifier check count:* `verify_all_offline.py` runs all core offline checks regardless of external binaries, and automatically executes `+1` additional live raw-BLAST integration check (`engine_live_blast_smoke_4of4`) whenever NCBI BLAST+ (`makeblastdb`, `tblastn`) is available on `PATH` (yielding `N-1` checks without BLAST+ vs. `N` checks with BLAST+ installed).

Execute the portable raw FASTA/GFF3 -> BLAST+ `tblastn` -> HSP -> classification smoke test on the bundled deterministic synthetic 4-locus bacterial regression/integration fixture (requires NCBI BLAST+ `makeblastdb` & `tblastn` on `PATH` or via `--blast-bin-dir`):

```bash
python scripts/62_run_v8_1_direct_dna_engine.py --raw-smoke-test
```

Regenerate the complete 21/21 residual trace, full-precision forensics summary, master statistics, and publication figures completely offline from the repository root:

```bash
python scripts/69_residual_trace_and_rounding.py
python scripts/69b_v8_2_master_stats.py
python scripts/70_make_figures_v8_2.py
```

**Python dependencies (Tier 1):** `python >= 3.10`, `numpy`, `pandas`, `scipy`, `matplotlib` (optional: `biopython` enables an auxiliary `Bio.Seq.translate` cross-check inside `scripts/69_residual_trace_and_rounding.py`, while core offline verification uses an exact pure-Python IUPAC-aware Panaroo N-padded translator with zero Biopython requirement).

---

### Tier 2 — Raw-Data Research Workflow and External Staging Requirements
Starting from the bundled protocol (`results/v8_1_protocol_and_amendments.json`), locked genome manifest (`results/v5_prespecified_genome_manifest.csv`), and bundled clean `.npz` PAV matrices (`results/v8_bundled_matrices/*_clean.npz`), external raw-data staging and cohort preparation require:
- **NCBI Datasets API v2** (to download the 636 RefSeq FASTA + full unstripped PGAP GFF3 assemblies locked in `results/v5_prespecified_genome_manifest.csv` and sequencing-technology metadata)
- **PanKB per-genome gene table endpoints** (for direct Class 1/2 verification across 606 genome tables)
- **NCBI BLAST+ 2.17.0+** (`makeblastdb`, `tblastn`, `blastp`)
- **Roary 3.13.0** (`-p 4 -g 100000`) and **Panaroo 1.8.1** (MIT License; Zenodo release archive MD5 `953907542076c9bea2c6c02202a4dce6`, commit `dbe596c`; exact SHA-256 digests of stock and patched `panaroo/find_missing.py`, unified diff, and commands archived in `results/v7_pipeline_versions_and_commands.json` and `results/v8_panaroo_strict_vs_patched_audit.json`)

Verify portable raw-engine preflight paths offline (`scripts/62_run_v8_1_direct_dna_engine.py` uses zero hardcoded personal paths and accepts `--project-root`, `--data-root`, and `--blast-bin-dir`; exits with code `2` if `--require-raw-data` is set and raw genomes are absent; cohort-level scripts `scripts/53a_run_wsl_panaroo_strict_patched.py`, `scripts/56_census_v8_six_pipelines.py`, `scripts/63_v8_1_class2_direct_audit_and_residual21_trace.py`, and `scripts/64_v8_1_unified_breakpoint_forensics.py` read environment variables `PANVIS_WORKDIR`, `PANVIS_PANAROO_BIN`, and `PANVIS_RESULTS_DIR` for external cohort staging):

```bash
python scripts/62_run_v8_1_direct_dna_engine.py --check-tier2-preflight
```

Script inventory (`scripts/`):
1. `scripts/62_run_v8_1_direct_dna_engine.py` — Portable raw FASTA/GFF3 -> BLAST+ `tblastn` -> HSP -> Stage-1 classification engine (`--raw-smoke-test`, `--check-tier2-preflight`, or single-genome raw mode)
2. `scripts/53a_run_wsl_panaroo_strict_patched.py` — Isolated patched Panaroo 1.8.1 (`find_missing.py:330` 2-line fix) across all 10 species + raw `9,973` stock & `4,014` patched strict-refound sequence ledgers
3. `scripts/56_census_v8_six_pipelines.py` — Unified six-pipeline direct-DNA census (`101,020` events) & five-way common-mapped paired recovery benchmark
4. `scripts/63_v8_1_class2_direct_audit_and_residual21_trace.py` — Direct assembly-mapped 69-locus Class 2 contig/strand/frame/eval-ORF-AA audit + patched-strict multiset signature & residual-21 trace
5. `scripts/64_v8_1_unified_breakpoint_forensics.py` — Unified breakpoint localization (`locate_verified_disruption_breakpoint_v8`) with full HSP-pair provenance, equal-width + fixed-±10 bp controls, and paired exact McNemar statistics across PanKB (`873`) & Panaroo-off (`8,081`) Class 3 loci
6. `scripts/69_residual_trace_and_rounding.py` — Offline complete 21/21 Panaroo N-padded `emitted_frame` trace & full-precision single-pass forensics summary (`v8_2_patched_strict_residual_21_trace.csv`, `v8_2_class3_forensics_summary.json`)
7. `scripts/69b_v8_2_master_stats.py` — Offline master statistics & Tables 1–4 CSVs (runs 100% offline)
8. `scripts/70_make_figures_v8_2.py` — Regenerate all five 300-DPI PNG + vector PDF publication figures (`figures_v8_2/`)

## Repository Contents
- `figures_v8_2/` — All five 300-DPI PNG & vector PDF publication figures (`Fig1`–`Fig5`)
- `manuscript/` — Upstream Panaroo GitHub issue report (`Panaroo_GitHub_Issue_Draft.md`)
- `panvis/` — Python package (`__init__.py`, `core.py`, `dna_classifier.py`)
- `tests/` — All 40 automated unit, regression & smoke tests (`test_panvis.py`, `test_v6_classifier.py`, `test_v7_classifier.py`, `test_v8_classifier.py`, `test_v8_1_breakpoint_and_smoke.py`) + `tests/fixtures/raw_smoke_fixture/`
- `scripts/` — Offline replay, figure generation, portable raw-BLAST engine, and cohort research workflow scripts
- `results/v8_bundled_matrices/` — Clean compressed `.npz` PAV matrices (`Xf`, `gids`, `gene_ids`) for all 10 audited bacterial species
- `results/v8_census_per_species/` — Full untruncated pairwise `tblastn` HSP archives (`v8_alignments_*.tsv.gz`; `22,051` rows, `0` truncated HSPs)
- `results/` — Reconciled direct-DNA ledgers, direct 69-locus Class 2 audit, raw 9,973 stock & 4,014 patched strict-refound ledgers + complete 21/21 residual trace, unified Class 3 forensics ledgers with HSP-pair provenance & full-precision summary, Tables 1–4 CSVs, protocol manifest, pipeline versions/commands & patch provenance JSONs, *N. crassa* 35-WGS evidence, 16-species RefSeq & *S. cerevisiae* 1,011 metadata, and verified Crossref reference log (`REFERENCE_VERIFICATION_LOG_v7.json`)
- `SHA256_MANIFEST.json` — SHA-256 cryptographic hashes for all repository bundle files
- `verify_all_offline.py` — Strict independent offline verifier (`exit(1)` on any discrepancy)
