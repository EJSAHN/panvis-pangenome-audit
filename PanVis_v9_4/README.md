# PanVis | Core genome membership and coding integrity

Research archive for *What does the last missing call tell us about bacterial core-genome conservation?*

Ezekiel Ahn, Insuck Baek, Sookyung Oh, Moon S. Kim, Lyndel W. Meinhardt and Clint Magill

## Scope

This snapshot contains the v9.4 analysis of gene-family membership, coding integrity and same-strain comparisons. It starts from the archived tables. Family counts, directed comparisons and unordered assembly-pair–family combinations have different denominators.

The four fully sampled panels include 196 assemblies. The other six cohorts contribute catalog comparisons. The external comparison set covers one species. The 95% occupancy split is exploratory. A disruption observed in one or more assemblies does not establish a functional loss.

## Verify the snapshot

Use Python 3.12 in an isolated environment with the packages listed in requirements.txt. The versions record the tested Linux environment. From this directory run

```sh
python -m pip install -r requirements.txt
python verify_archive.py
```

The verifier checks the file manifest, creates a temporary working copy, runs 15 tests, rebuilds the summary tables, workbook and figures, and reruns the tests. Use `python verify_archive.py --hash-only` to check only file integrity. Figure rendering can vary across font and operating system environments. The comparison checks original PNG files byte for byte, PDF text and rasterizations at 180 dpi, workbook values and normalized text files.

## Contents

- `01_design` records the counts entering each analysis.
- `02_results` contains the archived observations and summaries. Source identifiers in S7 resolve within this folder or the supplementary table directory. Files under `legacy_inputs` preserve the inputs to earlier analyses.
- `03_reproduce` contains the reconciliation, test, summary and figure scripts. Names retain the versions that introduced each data product.
- `04_manuscript` holds five figures and supplementary tables S1–S7 as 17 CSV files and one workbook. Within a combined sheet use the table_part field to identify the source section.

## Interpretation and provenance

The comparator analysis counts symmetric sequence-only target disruptions. A single unordered pair can contribute multiple families. S3c reports two distinct subsets with five repeats in nine observations. One restricts four shared pairs to frameshift flags. The other excludes families represented in within-panel comparisons. In S3c, primaryD_families_in_seqD counts distinct families in the specified sequence-only target subset with a primary target disruption.

The v9.2 upstream scripts document the provenance of the archived calls. Machine-specific locations are redacted and are not executable defaults. The offline replay does not run those upstream analyses or retrieve raw assemblies, annotations, sequencing reads or live database records. The tests import selected functions. The family ledger covers all evaluated families, while the detailed cell ledger contains selected observations. Source data identifiers, sample weights and available metadata appear in S6.

## Software and data

The accompanying MIT license is the software license from the PanVis repository. Source datasets and third-party software retain their original terms. Refer to the article and individual source records for attribution.
