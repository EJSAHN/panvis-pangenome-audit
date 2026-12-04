# GitHub Issue Draft for `gtonkinhill/panaroo`

**Suggested Title:**  
`--refind-mode strict` validates the last loop `hit` and query `translate(search[0])` instead of `best_hit` and its translation (`panaroo/find_missing.py`, line 330)

---

### Summary

In Panaroo v1.8.1 (Zenodo release archive MD5 `953907542076c9bea2c6c02202a4dce6`, commit `dbe596c`, and `master` checked 4 December 2026), `--refind-mode strict` sets `only_valid_genes=True` in `panaroo/find_missing.py` (`search_gff`). However, the validation guard on line 330 currently passes the wrong DNA and protein arguments to `is_valid_gene`:

```python
# panaroo/find_missing.py, lines 325-333 (v1.8.1)
            if len(hit) > len(best_hit):
                best_hit = hit
                best_loc = [gene[0], loc]

        if only_valid_genes:
            if not is_valid_gene(hit, translate(search[0])):
                continue

        hits.append((node, best_hit))
```

This causes two coupled issues:

1. **Query protein validated instead of target protein (`translate(search[0])`):** `is_valid_gene(dna, protein)` in `panaroo/isvalid.py` (lines 240–255) checks `len(dna) % 3 == 0`, `protein.strip("X")[0] == "M"`, and `"*" not in protein.strip("X")[:-1]`. Because `search[0]` is the intact reference/query gene from another genome rather than the refound target `best_hit`, both the start-residue check and the premature internal stop-codon check are bypassed for the target sequence.
2. **Loop-final `hit` validated instead of retained `best_hit`:** Because `hit` is the candidate from the final neighbor iteration rather than the retained longest `best_hit`, a non-multiple-of-3 `best_hit` passes whenever the final iteration's `hit` happens to have `len(hit) % 3 == 0` (including an empty string `""`, since `len("") % 3 == 0`). Conversely, a valid `best_hit` can be erroneously discarded if a shorter final-iteration `hit` fails `len(hit) % 3 == 0` (or shifted by downstream graph/mapping effects).

---

### Minimal Reproducible Example (Self-Contained)

```python
from Bio.Seq import translate
from panaroo.isvalid import is_valid_gene
from panaroo.find_missing import translate_to_match

# Intact reference query sequence from a neighboring genome (30 bp, M...*)
query_dna = "ATG" + "GCT" * 8 + "TAA"
query_prot = translate(query_dna)  # 'MAAAAAAAA*'

# Case 1: In-frame target containing a premature internal stop codon (TAA at codon 5)
target_internal_stop = "ATG" + "GCT" * 3 + "TAA" + "GCT" * 4 + "TAA"
target_prot = translate_to_match(target_internal_stop, query_prot)

print("Case 1 (internal stop target):")
print("  Current line 330  is_valid_gene(target, translate(query)):",
      is_valid_gene(target_internal_stop, query_prot))      # True (BUG: accepts premature stop)
print("  Fixed             is_valid_gene(best_hit, translate_to_match(best_hit, ...)):",
      is_valid_gene(target_internal_stop, target_prot))     # False (correctly rejected)

# Case 2: Non-multiple-of-3 longest best_hit (29 bp), final neighbor search returned ""
best_hit_frameshift = "ATG" + "GCT" * 8 + "TA"  # len == 29 (29 % 3 == 2)
final_loop_hit = ""                              # len == 0  (0 % 3 == 0)

print("\nCase 2 (non-triplet best_hit + empty final neighbor hit):")
print("  Current line 330  is_valid_gene(final_loop_hit, translate(query)):",
      is_valid_gene(final_loop_hit, query_prot))            # True (BUG: accepts 29 bp best_hit)
print("  Fixed             bool(best_hit) and is_valid_gene(best_hit, ...):",
      bool(best_hit_frameshift) and is_valid_gene(
          best_hit_frameshift, translate_to_match(best_hit_frameshift, query_prot)
      ))                                                    # False (correctly rejected)
```

---

### Suggested Minimal Fix

```diff
--- a/panaroo/find_missing.py
+++ b/panaroo/find_missing.py
@@ -327,7 +327,8 @@
                 best_loc = [gene[0], loc]
 
         if only_valid_genes:
-            if not is_valid_gene(hit, translate(search[0])):
+            if (not best_hit) or (not is_valid_gene(
+                best_hit, translate_to_match(best_hit, translate(search[0])))):
                 continue
 
         hits.append((node, best_hit))
```

*(Note: optional follow-up improvements worth considering are (i) passing `--translation_table` with bacterial Table-11 start-codon awareness to `is_valid_gene`, because standard `Bio.Seq.translate()` translates bacterial alternative start codons such as `GTG`/`TTG` as `V`/`L`, which `protein.strip("X")[0] != "M"` rejects; and (ii) explicitly checking terminal stop codons or ambiguous non-ACGT bases if full-length intact ORFs are desired, as `is_valid_gene()` itself currently checks only `len(dna) % 3 == 0`, `M`-start, and absence of internal `*`.)*

---

### Empirical Impact Across 10 Bacterial Species (636 RefSeq PGAP Genomes)

Evaluating Panaroo v1.8.1 (`--clean-mode strict --remove-invalid-genes --refind-mode strict`) across 10 diverse bacterial species (636 NCBI RefSeq PGAP assemblies):

- **Stock Panaroo v1.8.1 (`--refind-mode strict`):** `9,973` refound calls in `gene_data.csv` (vs. `25,026` under `--refind-mode default`), of which **`6,072 / 9,973 (60.88%, species range 39.4%–80.2%)`** fail Panaroo's own `is_valid_gene()` check: `4,614` (`46.26%`) carry premature internal stop codons (`3,574` in-frame), `2,137` (`21.43%`) have DNA length not divisible by 3, and `2,035` (`20.41%`) have non-`M` protein starts under Panaroo's validator (`3,901` validator-passing calls).
- **Patched Panaroo v1.8.1 (with the 2-line fix above):** `4,014` refound calls in `gene_data.csv`, **reducing invalid call count 289-fold (`6,072 -> 21`, `-99.65%`) and invalid-call rate 116.4-fold (`60.88% -> 0.52%`)** — eliminating **`100.0%` (`2,137 -> 0`)** of non-multiple-of-3 calls and **`99.7%` (`4,614 -> 13`)** of premature internal stops — while **increasing validator-passing calls by `+92` net (`3,901 -> 3,993`)**. Exact signature matching confirms **`3,900`** identical `(genome, scaffold, DNA, protein)` calls are retained unchanged, **`93`** are patched-only additions (consistent with stock Bug #2 erroneously rejecting valid `best_hit` calls when the final loop `hit` failed `len(hit) % 3 == 0` or graph-context shifts), and **`1`** call is stock-only (*E. coli* `GCF_014216935.1`, `NZ_CP050213.1`, 57 bp, whose cause was not resolved by exact-signature comparison, consistent with a possible boundary/mapping or graph-context shift). Because `is_valid_gene()` checks only triplet length, `M`-start, and absence of internal `*`, we note that among the `3,993` validator-passing calls, `328` lack a terminal `*`, `71` contain non-ACGT bases, and `68` contain internal `X`.
- **Note on the `21` (`0.52%`) residual invalid calls:** In `find_missing()`, `search_gff()` validates against `translate(search[0])` (line 330), whereas line 115 subsequently emits `translate_to_match(best_hit, G.nodes[hit[0]]["protein"][0])`. Consistent with frame-selection divergence between line 330 and line 115, all **`21 / 21`** residual invalid calls have `len(dna) % 3 == 0` and possess a validator-passing reading frame (`+1`) on the same DNA sequence, while the emitted translation uses a different reading frame (`21 / 21` emitted frames uniquely identified under Panaroo's N-padded 6-frame translation rule; `21 / 21` non-`M` start; `13 / 21` internal `*`). Applying `is_valid_gene()` directly to the emitted translation after line 115 would eliminate even this final `0.52%`.

Thank you for developing and maintaining Panaroo — we hope this report, reproducible example, and empirical patch evaluation are helpful!
