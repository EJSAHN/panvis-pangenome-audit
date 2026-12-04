"""
panvis.core (v4.0): Lineage-deconvolved visibility & phantom co-absence diagnostic toolkit
for microbial and eukaryotic pangenome PAV matrices.

Single source of truth imported by all pipelines, figures, and offline verification scripts.

Core capabilities:
  1. Empty-before-softcore genome screening (multi-empty safe).
  2. Unsupervised soft-core dropout (eps_hat_j) with real degeneracy enforcement & deterministic
     genome-ID tie-breaking.
  3. Lineage-deconvolved local-excess dropout (delta_ex_j = eps_hat_j - median(eps_hat[kNN(j)]))
     and additive neighbor-discordant/shared partition (eps_hat_j = delta_j + eps_lineage_j)
     using k-nearest genomic neighbors inferred purely from polymorphic PAV profiles.
  4. Gene-level local phylogenetic presence score P_local(i, j) & P_blend(i, j).
  5. Phantom co-absence network quantification (r >= r_thr among near-core genes) &
     single-genome r = 1.0 singleton clique scanner.
  6. Core prevalence OR (100%, 99%, 95%) with max_absent_allowed & undefined-0/0 guard.
  7. Strict common-support frequency-matched null (FMN).
  8. Within-clade stratified Spearman correlation with exact within-clade permutation P-value.
"""

from __future__ import annotations
import numpy as np
from scipy.stats import rankdata


def estimate_strain_dropout(X_full: np.ndarray, soft_core_thresh: float = 0.95) -> tuple[np.ndarray, np.ndarray, dict]:
    """Estimate per-strain soft-core dropout rate eps_hat_j strictly without functional labels."""
    X_bin = (np.asarray(X_full) > 0).astype(np.float64)
    if X_bin.ndim != 2 or X_bin.shape[0] == 0 or X_bin.shape[1] == 0:
        raise ValueError("X_full must be a non-empty 2D binary matrix (n_genes, n_strains).")
    occ = X_bin.mean(axis=1)
    soft_core_mask = occ >= soft_core_thresh - 1e-12
    n_sc = int(soft_core_mask.sum())
    if n_sc == 0:
        return np.full(X_bin.shape[1], np.nan), soft_core_mask, {
            "n_soft_core": 0, "degenerate": True, "zero_frac": 1.0, "reason": "no_soft_core_genes"
        }
    eps_j = 1.0 - X_bin[soft_core_mask].mean(axis=0)
    zero_frac = float((eps_j == 0.0).mean())
    nonfinite = not bool(np.all(np.isfinite(eps_j)))
    degenerate = nonfinite or (n_sc < 10) or bool(np.allclose(eps_j, 0.0)) or (zero_frac >= 0.95)
    reason = "ok"
    if nonfinite:
        reason = "nonfinite_eps"
    elif n_sc < 10:
        reason = "fewer_than_10_soft_core"
    elif np.allclose(eps_j, 0.0):
        reason = "all_zero_eps"
    elif zero_frac >= 0.95:
        reason = "ge_95pct_zero_ties"
    return eps_j, soft_core_mask, {
        "n_soft_core": n_sc, "degenerate": degenerate, "zero_frac": zero_frac, "reason": reason
    }


def screen_empty_genomes(
    X_full: np.ndarray,
    soft_core_thresh: float = 0.95,
    max_eps: float = 0.5,
    min_gene_frac_of_median: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (valid_indices, empty_indices) flagging empty or catastrophically corrupt genomes.
    Stage 1 removes zero-gene / <5%-median columns BEFORE computing soft-core occupancy.
    Stage 2 flags remaining genomes with soft-core dropout eps_hat_j > max_eps.
    """
    X_bin = (np.asarray(X_full) > 0).astype(np.float64)
    if X_bin.ndim != 2 or X_bin.shape[0] == 0 or X_bin.shape[1] == 0:
        raise ValueError("X_full must be a non-empty 2D binary matrix (n_genes, n_strains).")
    n_strains = X_bin.shape[1]
    col_sums = X_bin.sum(axis=0)
    nonzero_sums = col_sums[col_sums > 0]
    if len(nonzero_sums) == 0:
        return np.array([], dtype=int), np.arange(n_strains, dtype=int)
    med_genes = float(np.median(nonzero_sums))
    stage1_empty = (col_sums == 0) | (col_sums < min_gene_frac_of_median * med_genes)
    survivors = np.where(~stage1_empty)[0]
    if len(survivors) == 0:
        return np.array([], dtype=int), np.arange(n_strains, dtype=int)

    eps_surv, _, diag = estimate_strain_dropout(X_bin[:, survivors], soft_core_thresh=soft_core_thresh)
    if diag["n_soft_core"] == 0 or not np.all(np.isfinite(eps_surv)):
        return survivors, np.where(stage1_empty)[0]

    empty_mask = stage1_empty.copy()
    empty_mask[survivors[eps_surv > max_eps]] = True
    return np.where(~empty_mask)[0], np.where(empty_mask)[0]


def compute_knn_neighbors(
    X_full: np.ndarray,
    k: int = 5,
    genome_ids: list[str] | np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute deterministic k-nearest genomic neighbors per strain using cosine similarity
    on centered polymorphic gene profiles (5% <= occ <= 95%; fallback to all polymorphic genes).
    Ties are broken deterministically by genome_id (or index if None).
    """
    X = (np.asarray(X_full) > 0).astype(np.float64)
    N = X.shape[1]
    k_eff = min(max(1, int(k)), max(1, N - 1))
    occ = X.mean(axis=1)
    poly = (occ >= 0.05) & (occ <= 0.95)
    if int(poly.sum()) < 50:
        poly = (occ > 0.0) & (occ < 1.0)
    if int(poly.sum()) == 0:
        # Completely monomorphic matrix: deterministic fallback
        id_strs = [str(g) for g in genome_ids] if genome_ids is not None else [f"{i:09d}" for i in range(N)]
        knn = np.zeros((N, k_eff), dtype=int)
        for j in range(N):
            others = sorted((m for m in range(N) if m != j), key=lambda m: id_strs[m])[:k_eff]
            knn[j] = others
        return knn

    Xp = X[poly]
    Xc = Xp - Xp.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=0, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    Xn = Xc / norms
    sim = (Xn.T @ Xn).astype(np.float64)
    np.fill_diagonal(sim, -np.inf)

    id_strs = [str(g) for g in genome_ids] if genome_ids is not None else [f"{i:09d}" for i in range(N)]
    knn = np.zeros((N, k_eff), dtype=int)
    for j in range(N):
        row = sim[j]
        if N <= 250:
            order = sorted((m for m in range(N) if m != j), key=lambda m: (-round(float(row[m]), 12), id_strs[m]))
            knn[j] = order[:k_eff]
        else:
            # Exact tie-safe threshold selection: include ALL indices tied with the k-th largest similarity
            kth_val = float(np.partition(row, N - k_eff)[N - k_eff])
            thr = round(kth_val, 12) - 1e-12
            cand = [int(m) for m in np.where(row >= thr)[0] if m != j]
            cand.sort(key=lambda m: (-round(float(row[m]), 12), id_strs[m]))
            knn[j] = cand[:k_eff]
    return knn


def estimate_local_excess_dropout(
    X_full: np.ndarray,
    soft_core_thresh: float = 0.95,
    k: int = 5,
    genome_ids: list[str] | np.ndarray | None = None,
) -> dict:
    """
    Decompose soft-core dropout eps_hat_j into lineage-shared vs neighbor-discordant components
    and compute local-excess dropout delta_ex_j = eps_hat_j - median(eps_hat[kNN(j)]).

    Exact identity: eps_hat_j == delta_j + eps_lineage_j.
    """
    eps_j, sc_mask, diag = estimate_strain_dropout(X_full, soft_core_thresh=soft_core_thresh)
    N = X_full.shape[1]
    if diag["n_soft_core"] == 0 or not np.all(np.isfinite(eps_j)):
        nan_vec = np.full(N, np.nan)
        return {
            "eps_j": eps_j, "delta_j": nan_vec, "eps_lin_j": nan_vec,
            "delta_ex_j": nan_vec, "nbr_med_eps": nan_vec,
            "knn": np.zeros((N, 1), dtype=int), "sc_mask": sc_mask, "diag": diag,
        }
    Xsc = (np.asarray(X_full)[sc_mask] > 0).astype(np.float64)
    knn = compute_knn_neighbors(X_full, k=k, genome_ids=genome_ids)
    delta_j = np.zeros(N, dtype=np.float64)
    eps_lin_j = np.zeros(N, dtype=np.float64)
    nbr_med_eps = np.zeros(N, dtype=np.float64)
    delta_ex_j = np.zeros(N, dtype=np.float64)
    for j in range(N):
        nbrs = knn[j]
        nbr_mean = Xsc[:, nbrs].mean(axis=1)
        absent_j = 1.0 - Xsc[:, j]
        delta_j[j] = float(np.mean(absent_j * nbr_mean))
        eps_lin_j[j] = float(np.mean(absent_j * (1.0 - nbr_mean)))
        nbr_med_eps[j] = float(np.median(eps_j[nbrs]))
        delta_ex_j[j] = float(eps_j[j] - nbr_med_eps[j])

    return {
        "eps_j": eps_j,
        "delta_j": delta_j,
        "eps_lin_j": eps_lin_j,
        "delta_ex_j": delta_ex_j,
        "nbr_med_eps": nbr_med_eps,
        "knn": knn,
        "sc_mask": sc_mask,
        "diag": diag,
    }


def rank_trim_by_score(
    score: np.ndarray,
    trim_pct: float = 5.0,
    genome_ids: list[str] | np.ndarray | None = None,
    degenerate: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Deterministic top-k trimming by arbitrary strain score with real degeneracy enforcement."""
    s = np.asarray(score, dtype=np.float64)
    n_strains = len(s)
    if genome_ids is not None and len(genome_ids) != n_strains:
        raise ValueError("genome_ids length must match score length.")
    if trim_pct <= 0 or degenerate or not np.all(np.isfinite(s)) or np.allclose(s, s[0]):
        return np.arange(n_strains, dtype=int), np.array([], dtype=int), {
            "trimmed_applied": False, "k_dropped": 0, "n_tied_at_boundary": 0, "boundary_score": np.nan
        }
    k = max(1, int(round(n_strains * trim_pct / 100.0)))
    if k >= n_strains:
        raise ValueError("trim_pct removes all strains.")
    if genome_ids is not None:
        id_strs = [str(g) for g in genome_ids]
        order = np.array(sorted(range(n_strains), key=lambda i: (-round(float(s[i]), 12), id_strs[i])), dtype=int)
    else:
        order = np.array(sorted(range(n_strains), key=lambda i: (-round(float(s[i]), 12), i)), dtype=int)
    dropped = order[:k]
    keep = order[k:]
    b_val = float(s[dropped[-1]])
    n_t_drop = int(np.sum(np.isclose(s[dropped], b_val, atol=1e-12, rtol=0.0)))
    n_t_keep = int(np.sum(np.isclose(s[keep], b_val, atol=1e-12, rtol=0.0)))
    return keep, dropped, {
        "trimmed_applied": True,
        "k_dropped": int(k),
        "boundary_score": b_val,
        "n_tied_at_boundary": int(n_t_drop + n_t_keep) if n_t_keep > 0 else 0,
    }


def unsupervised_trim_indices(
    X_full: np.ndarray,
    trim_pct: float = 5.0,
    soft_core_thresh: float = 0.95,
    genome_ids: list[str] | np.ndarray | None = None,
    mode: str = "eps",
    k_nn: int = 5,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Return (keep_indices, dropped_indices, diag) after trimming top `trim_pct`% strains.
    mode='eps' uses global eps_hat_j; mode='delta_ex' uses lineage-deconvolved local excess;
    mode='delta' uses neighbor-discordant dropout delta_j.
    """
    if mode == "eps":
        eps_j, _, diag = estimate_strain_dropout(X_full, soft_core_thresh=soft_core_thresh)
        score = eps_j
    else:
        dec = estimate_local_excess_dropout(X_full, soft_core_thresh=soft_core_thresh, k=k_nn, genome_ids=genome_ids)
        diag = dec["diag"]
        score = dec["delta_ex_j"] if mode == "delta_ex" else dec["delta_j"]
    keep, dropped, tdiag = rank_trim_by_score(score, trim_pct=trim_pct, genome_ids=genome_ids, degenerate=diag["degenerate"])
    return keep, dropped, {**diag, **tdiag, "mode": mode}


def count_phantom_coabsence_pairs(
    X_mat: np.ndarray,
    min_occ: float = 0.85,
    r_thr: float = 0.80,
    max_genes: int = 4000,
) -> int:
    """
    Count pairwise gene-gene Pearson correlation >= r_thr among polymorphic near-core genes
    (min_occ <= occ < 1.0). Single-genome assembly gaps or deletions create m*(m-1)/2
    perfect r=1.0 co-absence cliques that 95% soft-core thresholds cannot address.
    """
    X = (np.asarray(X_mat) > 0).astype(np.float64)
    occ = X.mean(axis=1)
    mask = (occ >= min_occ - 1e-12) & (occ < 1.0 - 1e-12)
    sub = X[mask]
    if sub.shape[0] < 2:
        return 0
    if sub.shape[0] > max_genes:
        idx = np.argsort(-occ[mask], kind="mergesort")[:max_genes]
        sub = sub[idx]
    sub = sub - sub.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    sub = sub[valid] / norms[valid]
    if sub.shape[0] < 2:
        return 0
    C = sub @ sub.T
    iu = np.triu_indices(C.shape[0], k=1)
    return int(np.sum(C[iu] >= r_thr - 1e-12))


def singleton_clique_counts(X_full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    For each genome j, return (m_j, pairs_j) where m_j is the number of genes absent ONLY
    in genome j (occupancy = (N-1)/N), and pairs_j = m_j*(m_j-1)//2 is the exact count of
    perfect r = 1.0 pairwise co-absence edges injected solely by genome j.
    """
    X = (np.asarray(X_full) > 0).astype(np.uint8)
    n_abs = (X == 0).sum(axis=1)
    sing_mask = n_abs == 1
    m_j = (X[sing_mask] == 0).sum(axis=0).astype(int)
    pairs_j = (m_j * (m_j - 1)) // 2
    return m_j, pairs_j


def core_odds_ratio(X_eval: np.ndarray, is_essential: np.ndarray, prevalence: float = 1.0, correction: float = 0.5) -> dict:
    """Compute core-membership OR at prevalence threshold with max_absent_allowed & 0/0 guard."""
    X_bin = (np.asarray(X_eval) > 0).astype(int)
    ess = np.asarray(is_essential, dtype=bool)
    n_strains = X_bin.shape[1]
    occ = X_bin.mean(axis=1)
    core = occ >= prevalence - 1e-12
    min_present_req = int(np.ceil((prevalence - 1e-12) * n_strains))
    max_absent_allowed = int(n_strains - min_present_req)
    a = int((core & ess).sum())
    b = int(((~core) & ess).sum())
    c = int((core & (~ess)).sum())
    d = int(((~core) & (~ess)).sum())
    undefined_raw = (a == 0 and c == 0) or (b == 0 and d == 0)
    or_val = np.nan if undefined_raw else float(((a + correction) * (d + correction)) / ((b + correction) * (c + correction)))
    return {
        "or": or_val, "undefined_raw": undefined_raw,
        "a_core_ess": a, "b_noncore_ess": b, "c_core_non": c, "d_noncore_non": d,
        "max_absent_allowed": max_absent_allowed,
    }


def frequency_matched_null(X_eval: np.ndarray, is_essential: np.ndarray, keep_idx: np.ndarray) -> dict:
    """Gene-level frequency-matched null on STRICT COMMON SUPPORT (both obs & exp)."""
    X_bin = (np.asarray(X_eval) > 0).astype(int)
    ess = np.asarray(is_essential, dtype=bool)
    n_abs = (X_bin == 0).sum(axis=1)
    rescued = (X_bin[:, keep_idx].sum(axis=1) == len(keep_idx)) & (n_abs > 0)
    obs_ess_all = int((rescued & ess).sum())
    obs_matched, exp_matched, matched_ess_total = 0, 0.0, 0
    unmatched_ess_rescued, unmatched_ess_total = 0, 0
    for k in sorted(set(n_abs[(n_abs > 0) & ess])):
        e_mask = (n_abs == k) & ess
        n_mask = (n_abs == k) & (~ess)
        if n_mask.sum() > 0:
            obs_matched += int((rescued & e_mask).sum())
            exp_matched += float(e_mask.sum() * rescued[n_mask].mean())
            matched_ess_total += int(e_mask.sum())
        else:
            unmatched_ess_rescued += int((rescued & e_mask).sum())
            unmatched_ess_total += int(e_mask.sum())
    ratio = float(obs_matched / exp_matched) if exp_matched > 0 else np.nan
    return {
        "obs_rescued_ess": obs_matched,
        "obs_rescued_ess_all": obs_ess_all,
        "exp_rescued_freq_null": exp_matched,
        "ratio_vs_freq_null": ratio,
        "matched_ess_n": matched_ess_total,
        "unmatched_ess_rescued": unmatched_ess_rescued,
        "unmatched_ess_total": unmatched_ess_total,
    }


def within_clade_spearman(
    x: np.ndarray, y: np.ndarray, clades: np.ndarray, n_perm: int = 2000, seed: int = 20261202
) -> dict:
    """Clade-stratified within-clade rank correlation + exact within-clade permutation test."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    c_arr = np.asarray(clades, dtype=object)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr) & np.array([c is not None and str(c) != "nan" and str(c) != "" for c in c_arr])
    x_v, y_v, c_v = x_arr[valid], y_arr[valid], c_arr[valid]
    groups, rx_list, ry_list = [], [], []
    for cl in sorted(set(c_v), key=str):
        idx = np.where(c_v == cl)[0]
        if len(idx) < 2:
            continue
        gx, gy = x_v[idx], y_v[idx]
        if np.std(gx) == 0.0 or np.std(gy) == 0.0:
            continue
        rx = rankdata(gx) - np.mean(rankdata(gx))
        ry = rankdata(gy) - np.mean(rankdata(gy))
        rx_n = rx / np.sqrt(np.sum(rx ** 2)) * np.sqrt(len(idx))
        ry_n = ry / np.sqrt(np.sum(ry ** 2)) * np.sqrt(len(idx))
        groups.append((rx_n, ry_n))
        rx_list.append(rx_n)
        ry_list.append(ry_n)
    if not groups:
        return {"rho_within": np.nan, "p_perm_two_sided": np.nan, "p_perm_less": np.nan, "n_used": 0, "n_clades_used": 0}
    rx_all, ry_all = np.concatenate(rx_list), np.concatenate(ry_list)
    denom = float(np.sqrt(np.sum(rx_all ** 2) * np.sum(ry_all ** 2)))
    rho_obs = float(np.sum(rx_all * ry_all) / denom) if denom > 0 else np.nan
    rng = np.random.default_rng(seed)
    c_ext = c_less = 0
    for _ in range(n_perm):
        num = sum(float(np.sum(rxg * rng.permutation(ryg))) for rxg, ryg in groups)
        rp = num / denom
        if abs(rp) >= abs(rho_obs) - 1e-12:
            c_ext += 1
        if rp <= rho_obs + 1e-12:
            c_less += 1
    return {
        "rho_within": rho_obs,
        "p_perm_two_sided": float((c_ext + 1) / (n_perm + 1)),
        "p_perm_less": float((c_less + 1) / (n_perm + 1)),
        "n_used": int(len(rx_all)),
        "n_clades_used": int(len(groups)),
    }


def bayesian_ranking_score(gene_occ: np.ndarray, eps_j: np.ndarray, eps_bar: float) -> np.ndarray:
    """Uncalibrated Bayesian ranking score combining gene occupancy and strain dropout."""
    p_abs = np.clip(1.0 - np.asarray(gene_occ, dtype=np.float64), 1e-4, 1.0)
    p_loss = np.clip(p_abs - float(eps_bar), 1e-4, 1.0)
    ej = np.clip(np.asarray(eps_j, dtype=np.float64), 1e-5, 1.0)
    num = (1.0 - p_loss) * ej
    return num / (num + p_loss)


def loss_sensitivity_envelope(p_abs: float, eps_upper: float) -> tuple[float, float]:
    """Sensitivity envelope [LB, UB] on true biological loss under fixed eps_upper assumption."""
    if not (0.0 <= p_abs <= 1.0) or not (0.0 <= eps_upper < 1.0):
        raise ValueError("p_abs must be in [0, 1] and eps_upper in [0, 1).")
    return max(0.0, (p_abs - eps_upper) / (1.0 - eps_upper)), float(p_abs)
