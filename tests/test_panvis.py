"""Expanded adversarial unit tests for panvis.core (v5.0 — 10 tests)."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panvis.core import (
    estimate_strain_dropout,
    screen_empty_genomes,
    unsupervised_trim_indices,
    estimate_local_excess_dropout,
    count_phantom_coabsence_pairs,
    singleton_clique_counts,
    core_odds_ratio,
    frequency_matched_null,
    within_clade_spearman,
    loss_sensitivity_envelope,
)


def test_single_empty_genome_screening():
    X = np.ones((100, 20), dtype=int)
    X[:, 19] = 0
    valid, empty = screen_empty_genomes(X)
    assert list(empty) == [19] and len(valid) == 19


def test_multi_empty_genome_before_softcore():
    """Edge case: 2/20 empty genomes drop global occupancy to 90% (<95%)."""
    X = np.ones((100, 20), dtype=int)
    X[:, 18] = 0
    X[:, 19] = 0
    valid, empty = screen_empty_genomes(X)
    assert list(empty) == [18, 19] and len(valid) == 18


def test_degenerate_guard_blocks_trimming():
    """Edge case: all-ones matrix must NOT drop any genome."""
    X = np.ones((100, 20), dtype=int)
    keep, dropped, diag = unsupervised_trim_indices(X, trim_pct=5.0)
    assert diag["degenerate"] is True and diag["trimmed_applied"] is False and len(dropped) == 0 and len(keep) == 20


def test_deterministic_genome_id_tiebreak():
    X = np.ones((100, 20), dtype=int)
    X[0, 0] = 0; X[1, 1] = 0; X[2, 2] = 0
    ids = [f"G_{i:02d}" for i in range(20)]
    _, drop1, diag1 = unsupervised_trim_indices(X, trim_pct=5.0, genome_ids=ids)
    assert ids[drop1[0]] == "G_00" and diag1["n_tied_at_boundary"] == 3
    perm = list(reversed(range(20)))
    _, drop2, _ = unsupervised_trim_indices(X[:, perm], trim_pct=5.0, genome_ids=[ids[i] for i in perm])
    assert [ids[i] for i in perm][drop2[0]] == "G_00"


def test_fmn_strict_common_support():
    """Edge case: unmatched essential stratum must NOT inflate matched ratio."""
    X = np.ones((8, 10), dtype=int)
    ess = np.array([True, True, False, False, True, True, False, False])
    X[0, 0] = 0; X[1, 0] = 0; X[2, 0] = 0; X[3, 5] = 0
    X[4, [0, 1]] = 0; X[5, [0, 1]] = 0
    res = frequency_matched_null(X, ess, np.array([2, 3, 4, 5, 6, 7, 8, 9]))
    assert res["obs_rescued_ess"] == 2 and np.isclose(res["ratio_vs_freq_null"], 2.0) and res["unmatched_ess_rescued"] == 2


def test_undefined_or_guard_and_envelope():
    X = np.zeros((20, 10), dtype=int)
    ess = np.array([True] * 5 + [False] * 15)
    r = core_odds_ratio(X, ess, prevalence=1.0)
    assert r["undefined_raw"] is True and np.isnan(r["or"])
    lb, ub = loss_sensitivity_envelope(0.05, 0.02)
    assert np.isclose(lb, (0.05 - 0.02) / 0.98) and np.isclose(ub, 0.05)


def test_within_clade_spearman_separates_confounding():
    rng = np.random.default_rng(42)
    clades = np.array(["A"] * 50 + ["B"] * 50)
    x_conf = np.concatenate([rng.normal(0, 1, 50), rng.normal(10, 1, 50)])
    y_conf = np.concatenate([rng.normal(10, 1, 50), rng.normal(0, 1, 50)])
    res_conf = within_clade_spearman(x_conf, y_conf, clades, n_perm=400, seed=1)
    assert abs(res_conf["rho_within"]) < 0.3
    y_true = -x_conf + rng.normal(0, 0.5, 100)
    res_true = within_clade_spearman(x_conf, y_true, clades, n_perm=400, seed=1)
    assert res_true["rho_within"] < -0.7 and res_true["p_perm_less"] < 0.01


def test_lineage_deconvolution_protects_divergent_clade_and_catches_outlier():
    """
    Synthetic test: 90 majority-clade genomes, 9 divergent-clade genomes (all missing 4
    shared genes -> biologically divergent clade), plus 1 majority-clade genome with a
    10-gene technical scaffold gap!
    Naive eps_j ranks the 10-gene gap #1, but ALSO flags the divergent clade above normal;
    local-excess delta_ex (k=3) gives divergent clade ~0.0 while isolating the 10-gene gap!
    """
    X = np.ones((200, 100), dtype=int)
    # Accessory clade signature (genes 100..199 present in clade B only -> sharp kNN separation)
    X[100:150, :91] = 0
    X[150:200, 91:] = 0
    # 4 soft-core genes (occ=91%)? Put 2 genes missing in 4 clade-B strains (occ=96%) + 10-gene gap in genome 0
    X[0:10, 0] = 0          # Technical 10-gene N-gap in majority genome 0!
    X[10:15, 91:95] = 0     # 5 genes genuinely absent across 4-strain minority sub-clade (occ = 96% >= 95%!)
    dec = estimate_local_excess_dropout(X, soft_core_thresh=0.95, k=3)
    assert np.allclose(dec["eps_j"], dec["delta_j"] + dec["eps_lin_j"], atol=1e-10)
    # Minority sub-clade genomes 91..94 have high naive eps (0.05) but delta_ex == 0.0!
    assert np.all(dec["eps_j"][91:95] > 0.04)
    assert np.allclose(dec["delta_ex_j"][91:95], 0.0, atol=1e-10)
    # Technical gap genome 0 has the unique maximum delta_ex!
    assert int(np.argmax(dec["delta_ex_j"])) == 0 and dec["delta_ex_j"][0] > 0.09


def test_phantom_coabsence_clique_formula():
    """One genome missing m=10 singleton genes creates exactly m*(m-1)/2 = 45 perfect r=1.0 pairs."""
    X = np.ones((100, 50), dtype=int)
    X[0:10, 7] = 0
    m_j, pairs_j = singleton_clique_counts(X)
    assert m_j[7] == 10 and pairs_j[7] == 45
    assert count_phantom_coabsence_pairs(X, min_occ=0.85, r_thr=0.99) == 45


def test_knn_exact_tiebreak_large_n_and_column_invariance():
    """For N=300 (>250 fast-path), massive exact similarity ties must remain 100% column-order invariant."""
    from panvis.core import compute_knn_neighbors
    rng = np.random.default_rng(7)
    N = 300
    X = np.ones((120, N), dtype=int)
    # Create 40 identical clonal genomes in clade A -> 39-way exact tie for every member!
    X[60:90, :40] = 0
    X[90:120, 40:] = (rng.random((30, N - 40)) > 0.4).astype(int)
    ids = [f"STR_{i:04d}" for i in range(N)]
    knn1 = compute_knn_neighbors(X, k=3, genome_ids=ids)
    # Reverse column order
    perm = np.arange(N - 1, -1, -1)
    knn2 = compute_knn_neighbors(X[:, perm], k=3, genome_ids=[ids[i] for i in perm])
    for j in range(N):
        nbrs1 = [ids[m] for m in knn1[j]]
        j2 = N - 1 - j
        nbrs2 = [ids[perm[m]] for m in knn2[j2]]
        assert nbrs1 == nbrs2, f"Mismatch at {ids[j]}: {nbrs1} vs {nbrs2}"


if __name__ == "__main__":
    for fn in [
        test_single_empty_genome_screening,
        test_multi_empty_genome_before_softcore,
        test_degenerate_guard_blocks_trimming,
        test_deterministic_genome_id_tiebreak,
        test_fmn_strict_common_support,
        test_undefined_or_guard_and_envelope,
        test_within_clade_spearman_separates_confounding,
        test_lineage_deconvolution_protects_divergent_clade_and_catches_outlier,
        test_phantom_coabsence_clique_formula,
        test_knn_exact_tiebreak_large_n_and_column_invariance,
    ]:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print("ALL 10 ADVERSARIAL UNIT TESTS PASSED!")
