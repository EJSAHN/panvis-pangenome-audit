"""
PanVis v6.0 — Deterministic Direct-DNA Ortholog & ORF Verification Engine.

Clean, unit-tested implementation of the eight-class direct-DNA classifier:
  1. Same-strand PGAP CDS matching (rejects opposite-strand CDS overlaps) +
     reading-frame / translated-sequence consistency check.
  2. Top-HSP-anchored locus span (max 300 bp same-strand non-overlapping HSP
     merging) preventing tandem-paralog HSP span dilation from breaking PGAP overlap.
  3. Uniform official NCBI Table-11 start (ATG/GTG/TTG/CTG/ATT/ATC/ATA) and stop
     (TAA/TAG/TGA) enforcement across BOTH PGAP-CDS and raw genomic ORF paths.
  4. Explicit separation of Class 1b (Divergent intact ortholog: 60-70% identity,
     full-length uninterrupted Table-11 ORF, 0 disruption flags) from Class 3
     (Pseudogene or frameshift: strictly requires positive disruption evidence).
"""
from __future__ import annotations
import re
import numpy as np

# Standard NCBI Genetic Code Table 11 (Bacterial, Archaeal and Plant Plastid)
CODON_TABLE_11 = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
START_CODONS_T11_ALL = {"ATG", "GTG", "TTG", "CTG", "ATT", "ATC", "ATA"}
START_CODONS_T11_CANONICAL = {"ATG", "GTG", "TTG"}
STOP_CODONS_T11 = {"TAA", "TAG", "TGA"}
RC_MAP = str.maketrans("ACGTRYKMSWBDHVNacgtrykmswbdhvn", "TGCAYRMKSWVHDBNtgcayrmkswvhdbn")


def revcomp(seq: str) -> str:
    return seq.translate(RC_MAP)[::-1]


def translate_t11(dna: str) -> str:
    aa = []
    n = (len(dna) // 3) * 3
    for i in range(0, n, 3):
        aa.append(CODON_TABLE_11.get(dna[i:i + 3], "X"))
    return "".join(aa)


def read_fasta(path: str) -> dict[str, str]:
    seqs, cur, buf = {}, None, []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                cur = ln[1:].split()[0]
                buf = []
            else:
                buf.append(ln.strip())
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def parse_target_gff_cds(gff_path: str) -> dict[str, list[tuple]]:
    """Index target genome RefSeq CDS/pseudogene features by contig."""
    by_ctg: dict[str, list[tuple]] = {}
    with open(gff_path, encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            p = ln.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] not in ("CDS", "pseudogene"):
                continue
            ad = {}
            for kv in p[8].split(";"):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    ad[k] = v
            is_pseudo = (p[2] == "pseudogene") or (ad.get("pseudo", "") == "true")
            is_partial = ("partial=true" in p[8]) or ("incomplete" in p[8].lower())
            by_ctg.setdefault(p[0], []).append((
                int(p[3]), int(p[4]), p[6], is_pseudo, is_partial,
                ad.get("gene", ""), ad.get("locus_tag", ""), p[8].strip(),
            ))
    return by_ctg


def select_core_locus_hsps_v6(
    grp: list[dict], qlen_aa: int, max_gap_bp: int = 300, contig_seq: str | None = None
) -> tuple[list[dict], float, int, int, bool, bool]:
    """
    Build the single-gene core HSP set anchored on the highest-bitscore HSP in `grp`.

    Only merges additional HSPs that are:
      - on the SAME strand as `top`,
      - mostly non-overlapping in query coordinates (overlap <= 20% of shorter HSP),
      - physically within `max_gap_bp` (default 300 bp) of the current locus span.

    `frameshift_split` strictly requires reading-frame disruption between
    query-ordered adjacent core HSPs (different `sframe`, non-3n genomic phase shift,
    or non-monotonic order). Clean same-frame 3n insertions/deletions with 0 stop
    codons across the bridge DNA are NOT called frameshifts; an in-frame stop codon
    in the bridge DNA sets `any_tbl_stop = True`.
    """
    if not grp:
        return [], 0.0, -1, -1, False, False
    ordered = sorted(grp, key=lambda h: (-h["bitscore"], h["evalue"]))
    top = ordered[0]
    top_strand = "+" if top["sframe"] > 0 else "-"
    core = [top]
    lo_s = min(top["sstart"], top["send"])
    hi_s = max(top["sstart"], top["send"])

    # Iteratively attach qualifying continuation HSPs (e.g., frameshift halves)
    changed = True
    remaining = ordered[1:]
    while changed and remaining:
        changed = False
        next_rem = []
        for h in remaining:
            h_strand = "+" if h["sframe"] > 0 else "-"
            if h_strand != top_strand:
                next_rem.append(h)
                continue
            h_lo, h_hi = min(h["sstart"], h["send"]), max(h["sstart"], h["send"])
            # Physical distance to current core span
            if h_hi < lo_s:
                gap = lo_s - h_hi - 1
            elif h_lo > hi_s:
                gap = h_lo - hi_s - 1
            else:
                gap = 0
            if gap > max_gap_bp:
                next_rem.append(h)
                continue
            # Check query non-overlap against all already-included core HSPs
            h_qlen = max(1, abs(h["qend"] - h["qstart"]) + 1)
            overlaps_query = False
            for ch in core:
                ch_qlen = max(1, abs(ch["qend"] - ch["qstart"]) + 1)
                qov = min(h["qend"], ch["qend"]) - max(h["qstart"], ch["qstart"]) + 1
                if qov > 0 and (qov / min(h_qlen, ch_qlen)) > 0.20:
                    overlaps_query = True
                    break
            if overlaps_query:
                next_rem.append(h)
                continue
            core.append(h)
            lo_s = min(lo_s, h_lo)
            hi_s = max(hi_s, h_hi)
            changed = True
        remaining = next_rem

    cov_m = np.zeros(max(1, qlen_aa), dtype=bool)
    for h in core:
        cov_m[max(0, h["qstart"] - 1):min(qlen_aa, h["qend"])] = True
    union_qcov = float(cov_m.mean())
    top_qcov = float(top["qspan_cov"] if "qspan_cov" in top else top["q_span_cov"])
    any_tbl_stop = any(bool(h.get("internal_stop", False)) for h in core)

    # Decouple secondary-HSP support from frame-change checking
    # (no longer ignoring supported terminal/short-segment frame shifts below 15%
    # coverage gain), and distinguish non-monotonic HSP coordinate order from
    # literal reading-frame shifts.
    frameshift_split, non_monotonic_order, bridge_stop = analyze_core_hsp_disruption_v8(
        core, top_strand, contig_seq=contig_seq
    )
    if bridge_stop:
        any_tbl_stop = True
    return core, union_qcov, int(lo_s), int(hi_s), frameshift_split, any_tbl_stop


def analyze_core_hsp_disruption_v8(
    core: list[dict],
    top_strand: str,
    contig_seq: str = "",
    min_support_aa: int = 15,
    min_support_pident: float = 60.0,
    max_support_evalue: float = 1e-4,
) -> tuple[bool, bool, bool]:
    """
    Evaluate query-ordered adjacent core HSPs for:
      1. `frameshift_split`: monotonic coordinate order with literal reading-frame shift
         (`h1['sframe'] != h2['sframe']` or `((ds - 3 * dq) % 3 != 0)`) between two
         well-supported non-overlapping HSPs (independent of 15% coverage-gain gate!).
      2. `non_monotonic_order`: inverted/non-monotonic genomic order along query progression
         (distinguished from literal frameshift to avoid conflating domain/paralog ambiguity).
      3. `bridge_stop`: in-frame internal stop codon inside bridge DNA for clean 3n insertions.
    """
    if len(core) < 2:
        return False, False, False

    supported = []
    for h in core:
        qlen_h = abs(int(h["qend"]) - int(h["qstart"])) + 1
        pid_h = float(h.get("pident", 100.0))
        ev_h = float(h.get("evalue", 0.0))
        if qlen_h >= min_support_aa and pid_h >= min_support_pident and ev_h <= max_support_evalue:
            supported.append(h)
    if len(supported) < 2:
        return False, False, False

    frameshift_split = False
    non_monotonic_order = False
    bridge_stop = False
    q_ord = sorted(supported, key=lambda h: (h["qstart"], h["qend"]))
    for h1, h2 in zip(q_ord[:-1], q_ord[1:]):
        s1_lo, s1_hi = min(h1["sstart"], h1["send"]), max(h1["sstart"], h1["send"])
        s2_lo, s2_hi = min(h2["sstart"], h2["send"]), max(h2["sstart"], h2["send"])
        dq = int(h2["qstart"]) - int(h1["qstart"])
        if top_strand == "+":
            non_mono = s2_lo < s1_lo
            ds = s2_lo - s1_lo
        else:
            non_mono = s2_hi > s1_hi
            ds = s1_hi - s2_hi
        if non_mono:
            non_monotonic_order = True
            continue
        phase_shift = (ds - 3 * dq) % 3
        if (h1["sframe"] != h2["sframe"]) or (phase_shift != 0):
            frameshift_split = True
            break
        # Same reading frame + monotonic + 3n phase: check bridge DNA for in-frame stops
        if contig_seq:
            b_lo = max(1, min(s1_lo, s2_lo))
            b_hi = min(len(contig_seq), max(s1_hi, s2_hi))
            bridge_dna = contig_seq[b_lo - 1:b_hi]
            if top_strand == "-":
                bridge_dna = revcomp(bridge_dna)
            bridge_aa = translate_t11(bridge_dna)
            if len(bridge_aa) > 1 and ("*" in bridge_aa[:-1]):
                bridge_stop = True
    return frameshift_split, non_monotonic_order, bridge_stop


def locate_verified_disruption_breakpoint_v8(
    core: list[dict],
    qlen_aa: int,
    contig_seq: str = "",
    min_support_aa: int = 15,
    min_support_pident: float = 60.0,
    max_support_evalue: float = 1e-4,
) -> dict:
    """
    Unified v8.1 disruption breakpoint locator sharing the EXACT HSP-support, monotonic-order,
    and reading-frame/phase-shift criteria of `analyze_core_hsp_disruption_v8`.

    Guarantees:
      - NEVER assigns `verified_frameshift_junction` to clean in-frame 3n insertions,
        non-monotonic HSP pairs, or unsupported secondary HSPs.
      - Separates `verified_frameshift_junction` (estimated inter-HSP interval) from
        `exact_internal_stop`, `truncation_edge`, and `unlocalized_pgap_pseudogene`.
      - Returns full HSP-pair provenance (query/subject ranges, strand, sframes, phase_shift,
        interval coordinates, and localization basis) for transparent ledger auditing.
    """
    empty = {
        "bp_kind": "unlocalized_pgap_pseudogene",
        "bp_localization_tier": "unlocalized_pgap_pseudogene",
        "is_localized_bp": False,
        "bp_genomic_pos": -1,
        "bp_win_lo": -1,
        "bp_win_hi": -1,
        "bp_interval_lo": -1,
        "bp_interval_hi": -1,
        "bp_qpos_norm": np.nan,
        "bp_strand": "",
        "bp_phase_shift": np.nan,
        "bp_hsp1_qrange": "",
        "bp_hsp1_srange": "",
        "bp_hsp1_sframe": np.nan,
        "bp_hsp2_qrange": "",
        "bp_hsp2_srange": "",
        "bp_hsp2_sframe": np.nan,
        "bp_localization_basis": "no_core_hsps",
    }
    if not core:
        return empty

    top_strand = "+" if int(core[0]["sframe"]) > 0 else "-"
    supported = []
    for h in core:
        qlen_h = abs(int(h["qend"]) - int(h["qstart"])) + 1
        pid_h = float(h.get("pident", 100.0))
        ev_h = float(h.get("evalue", 0.0))
        if qlen_h >= min_support_aa and pid_h >= min_support_pident and ev_h <= max_support_evalue:
            supported.append(h)

    q_sup = sorted(supported, key=lambda h: (int(h["qstart"]), int(h["qend"])))
    q_all = sorted(core, key=lambda h: (int(h["qstart"]), int(h["qend"])))

    # Priority 1: Verified reading-frame or non-3n phase-shift junction between supported monotonic HSPs
    bridge_stop_rec = None
    for h1, h2 in zip(q_sup[:-1], q_sup[1:]):
        s1_lo, s1_hi = min(int(h1["sstart"]), int(h1["send"])), max(int(h1["sstart"]), int(h1["send"]))
        s2_lo, s2_hi = min(int(h2["sstart"]), int(h2["send"])), max(int(h2["sstart"]), int(h2["send"]))
        dq = int(h2["qstart"]) - int(h1["qstart"])
        if top_strand == "+":
            non_mono = s2_lo < s1_lo
            ds = s2_lo - s1_lo
            e1, s2 = s1_hi, s2_lo
        else:
            non_mono = s2_hi > s1_hi
            ds = s1_hi - s2_hi
            e1, s2 = s1_lo, s2_hi
        if non_mono:
            continue
        phase_shift = (ds - 3 * dq) % 3
        if (int(h1["sframe"]) != int(h2["sframe"])) or (phase_shift != 0):
            lo_j, hi_j = min(e1, s2), max(e1, s2)
            g_pos = (e1 + s2) // 2
            if hi_j - lo_j <= 20:
                wlo, whi = lo_j - 10, hi_j + 10
            else:
                wlo, whi = g_pos - 10, g_pos + 10
            q_pos = (int(h1["qend"]) + int(h2["qstart"])) / (2.0 * max(1, qlen_aa))
            return {
                "bp_kind": "verified_frameshift_junction",
                "bp_localization_tier": "verified_frameshift_junction",
                "is_localized_bp": True,
                "bp_genomic_pos": int(g_pos),
                "bp_win_lo": int(wlo),
                "bp_win_hi": int(whi),
                "bp_interval_lo": int(lo_j),
                "bp_interval_hi": int(hi_j),
                "bp_qpos_norm": round(float(q_pos), 4),
                "bp_strand": top_strand,
                "bp_phase_shift": int(phase_shift),
                "bp_hsp1_qrange": f"{int(h1['qstart'])}-{int(h1['qend'])}",
                "bp_hsp1_srange": f"{s1_lo}-{s1_hi}",
                "bp_hsp1_sframe": int(h1["sframe"]),
                "bp_hsp2_qrange": f"{int(h2['qstart'])}-{int(h2['qend'])}",
                "bp_hsp2_srange": f"{s2_lo}-{s2_hi}",
                "bp_hsp2_sframe": int(h2["sframe"]),
                "bp_localization_basis": "supported_monotonic_frame_or_phase_shift",
            }
        # Clean 3n same-frame bridge: check for in-frame stop codon inside bridge DNA
        if contig_seq and bridge_stop_rec is None:
            b_lo = max(1, min(s1_lo, s2_lo))
            b_hi = min(len(contig_seq), max(s1_hi, s2_hi))
            bridge_dna = contig_seq[b_lo - 1:b_hi]
            if top_strand == "-":
                bridge_dna = revcomp(bridge_dna)
            bridge_aa = translate_t11(bridge_dna)
            if len(bridge_aa) > 1 and ("*" in bridge_aa[:-1]):
                st_idx = bridge_aa[:-1].index("*")
                g_pos = (b_lo + st_idx * 3 + 1) if top_strand == "+" else (b_hi - st_idx * 3 - 1)
                q_pos = (int(h1["qend"]) + int(h2["qstart"])) / (2.0 * max(1, qlen_aa))
                bridge_stop_rec = {
                    "bp_kind": "exact_internal_stop",
                    "bp_localization_tier": "exact_internal_stop",
                    "is_localized_bp": True,
                    "bp_genomic_pos": int(g_pos),
                    "bp_win_lo": int(g_pos - 10),
                    "bp_win_hi": int(g_pos + 10),
                    "bp_interval_lo": int(g_pos - 1),
                    "bp_interval_hi": int(g_pos + 1),
                    "bp_qpos_norm": round(float(q_pos), 4),
                    "bp_strand": top_strand,
                    "bp_phase_shift": 0,
                    "bp_hsp1_qrange": f"{int(h1['qstart'])}-{int(h1['qend'])}",
                    "bp_hsp1_srange": f"{s1_lo}-{s1_hi}",
                    "bp_hsp1_sframe": int(h1["sframe"]),
                    "bp_hsp2_qrange": f"{int(h2['qstart'])}-{int(h2['qend'])}",
                    "bp_hsp2_srange": f"{s2_lo}-{s2_hi}",
                    "bp_hsp2_sframe": int(h2["sframe"]),
                    "bp_localization_basis": "inframe_3n_bridge_stop_codon",
                }

    # Priority 2: Exact internal stop codon inside a supported HSP (or clean 3n bridge DNA)
    for h in (q_sup if q_sup else q_all):
        sseq = str(h.get("sseq", ""))
        qseq = str(h.get("qseq", ""))
        sseq_check = sseq[:-1] if (len(sseq) > 0 and int(h["qend"]) >= qlen_aa) else sseq
        if "*" in sseq_check:
            s_step = q_step = 0
            h_strand = "+" if int(h["sframe"]) > 0 else "-"
            for idx_c, (qc, sc) in enumerate(zip(qseq, sseq)):
                if idx_c >= len(sseq_check):
                    break
                if sc == "*":
                    g_pos = (int(h["sstart"]) + s_step * 3 + 1) if h_strand == "+" else (int(h["sstart"]) - s_step * 3 - 1)
                    q_pos = (int(h["qstart"]) + q_step) / max(1.0, qlen_aa)
                    s_lo, s_hi = min(int(h["sstart"]), int(h["send"])), max(int(h["sstart"]), int(h["send"]))
                    return {
                        "bp_kind": "exact_internal_stop",
                        "bp_localization_tier": "exact_internal_stop",
                        "is_localized_bp": True,
                        "bp_genomic_pos": int(g_pos),
                        "bp_win_lo": int(g_pos - 10),
                        "bp_win_hi": int(g_pos + 10),
                        "bp_interval_lo": int(g_pos - 1),
                        "bp_interval_hi": int(g_pos + 1),
                        "bp_qpos_norm": round(float(q_pos), 4),
                        "bp_strand": h_strand,
                        "bp_phase_shift": np.nan,
                        "bp_hsp1_qrange": f"{int(h['qstart'])}-{int(h['qend'])}",
                        "bp_hsp1_srange": f"{s_lo}-{s_hi}",
                        "bp_hsp1_sframe": int(h["sframe"]),
                        "bp_hsp2_qrange": "",
                        "bp_hsp2_srange": "",
                        "bp_hsp2_sframe": np.nan,
                        "bp_localization_basis": "tblastn_internal_stop_codon",
                    }
                if sc != "-":
                    s_step += 1
                if qc != "-":
                    q_step += 1

    if bridge_stop_rec is not None:
        return bridge_stop_rec

    # Priority 3: Alignment truncation edge (unlocalized relative to frameshift/stop)
    h_first, h_last = q_all[0], q_all[-1]
    s_f_lo, s_f_hi = min(int(h_first["sstart"]), int(h_first["send"])), max(int(h_first["sstart"]), int(h_first["send"]))
    s_l_lo, s_l_hi = min(int(h_last["sstart"]), int(h_last["send"])), max(int(h_last["sstart"]), int(h_last["send"]))
    if int(h_last["qend"]) < qlen_aa - 5:
        g_pos = int(h_last["send"])
        q_pos = int(h_last["qend"]) / max(1.0, qlen_aa)
        return {
            "bp_kind": "c_term_truncation_edge",
            "bp_localization_tier": "truncation_edge",
            "is_localized_bp": False,
            "bp_genomic_pos": g_pos,
            "bp_win_lo": g_pos - 10,
            "bp_win_hi": g_pos + 10,
            "bp_interval_lo": g_pos,
            "bp_interval_hi": g_pos,
            "bp_qpos_norm": round(float(q_pos), 4),
            "bp_strand": top_strand,
            "bp_phase_shift": np.nan,
            "bp_hsp1_qrange": f"{int(h_last['qstart'])}-{int(h_last['qend'])}",
            "bp_hsp1_srange": f"{s_l_lo}-{s_l_hi}",
            "bp_hsp1_sframe": int(h_last["sframe"]),
            "bp_hsp2_qrange": "",
            "bp_hsp2_srange": "",
            "bp_hsp2_sframe": np.nan,
            "bp_localization_basis": "c_term_alignment_edge",
        }
    if int(h_first["qstart"]) > 5:
        g_pos = int(h_first["sstart"])
        q_pos = int(h_first["qstart"]) / max(1.0, qlen_aa)
        return {
            "bp_kind": "n_term_truncation_edge",
            "bp_localization_tier": "truncation_edge",
            "is_localized_bp": False,
            "bp_genomic_pos": g_pos,
            "bp_win_lo": g_pos - 10,
            "bp_win_hi": g_pos + 10,
            "bp_interval_lo": g_pos,
            "bp_interval_hi": g_pos,
            "bp_qpos_norm": round(float(q_pos), 4),
            "bp_strand": top_strand,
            "bp_phase_shift": np.nan,
            "bp_hsp1_qrange": f"{int(h_first['qstart'])}-{int(h_first['qend'])}",
            "bp_hsp1_srange": f"{s_f_lo}-{s_f_hi}",
            "bp_hsp1_sframe": int(h_first["sframe"]),
            "bp_hsp2_qrange": "",
            "bp_hsp2_srange": "",
            "bp_hsp2_sframe": np.nan,
            "bp_localization_basis": "n_term_alignment_edge",
        }

    # Priority 4: Unlocalized PGAP / full-span pseudogene (including clean 3n or non-monotonic multi-HSPs)
    lo = min(s_f_lo, s_l_lo)
    hi = max(s_f_hi, s_l_hi)
    mid = (lo + hi) // 2
    basis = "clean_3n_or_nonmono_multi_hsp_unlocalized" if len(core) >= 2 else "full_span_pgap_pseudogene_unlocalized"
    return {
        "bp_kind": "unlocalized_pgap_pseudogene",
        "bp_localization_tier": "unlocalized_pgap_pseudogene",
        "is_localized_bp": False,
        "bp_genomic_pos": mid,
        "bp_win_lo": mid - 10,
        "bp_win_hi": mid + 10,
        "bp_interval_lo": lo,
        "bp_interval_hi": hi,
        "bp_qpos_norm": 0.50,
        "bp_strand": top_strand,
        "bp_phase_shift": np.nan,
        "bp_hsp1_qrange": f"{int(h_first['qstart'])}-{int(h_first['qend'])}",
        "bp_hsp1_srange": f"{s_f_lo}-{s_f_hi}",
        "bp_hsp1_sframe": int(h_first["sframe"]),
        "bp_hsp2_qrange": "",
        "bp_hsp2_srange": "",
        "bp_hsp2_sframe": np.nan,
        "bp_localization_basis": basis,
    }


def classify_c3_evidence_tier(disruption_flags_str: str) -> str:
    """Separate direct sequence/alignment-confirmed Class 3 disruptions from PGAP-annotation-only."""
    if not disruption_flags_str:
        return ""
    toks = {t.strip() for t in str(disruption_flags_str).split(";") if t.strip()}
    if toks & {"internal_stop", "frameshift_split", "missing_start", "missing_stop"}:
        return "alignment_confirmed_disruption"
    if toks & {"pgap_pseudogene", "pgap_partial"}:
        return "pgap_pseudogene_annotation_only"
    return ""


def check_gff_overlap_v6(
    by_ctg: dict, sseqid: str, lo: int, hi: int, hit_strand: str, min_ov: float = 0.40
) -> tuple[str, str, str, int, int, str, str]:
    """
    Check overlapping RefSeq PGAP CDS/pseudogene strictly on the SAME strand (`hit_strand`).
    Returns (state, gene, locus_tag, cds_start, cds_end, cds_strand, gff_attr_raw).
    """
    hlen = max(1, hi - lo + 1)
    best_score = (-1.0, -1)
    best = ("NO_GFF_CDS_OVERLAP", "", "", -1, -1, "", "")
    for item in by_ctg.get(sseqid, []):
        cs, ce, strand, is_p, is_part, gname, ltag = item[:7]
        raw_attr = item[7] if len(item) > 7 else ""
        # BUG #2 FIX: strictly require same strand!
        if strand != hit_strand:
            continue
        ov = min(hi, ce) - max(lo, cs) + 1
        if ov <= 0:
            continue
        frac = ov / hlen
        if frac >= min_ov:
            if is_p:
                st = "OVERLAP_PSEUDO_CDS"
                prio = 2  # if pseudo overlaps identically with CDS, keep pseudo flag accurate
            elif is_part:
                st = "OVERLAP_PARTIAL_CDS"
                prio = 1
            else:
                st = "OVERLAP_INTACT_CDS"
                prio = 3
            sc = (round(frac, 4), prio)
            if sc > best_score:
                best_score = sc
                best = (st, gname, ltag, cs, ce, strand, raw_attr)
    return best


def _translations_consistent(hit_aa: str, cds_aa: str, lo: int, hi: int, cs: int, ce: int, strand: str) -> bool:
    """Verify the candidate same-strand PGAP CDS actually translates the same protein/frame as the tblastn hit."""
    if not hit_aa or not cds_aa:
        return False
    # Exact reading-frame check when hit lies within (or nearly within) the PGAP CDS
    same_frame = ((lo - cs) % 3 == 0) if strand == "+" else ((ce - hi) % 3 == 0)
    if same_frame and (lo >= cs - 60) and (hi <= ce + 60):
        return True
    # Fallback for hits with small alignment indels: check 5-mer overlap with cds_aa
    h_clean = hit_aa.replace("*", "")
    c_clean = cds_aa.replace("*", "")
    if len(h_clean) < 10:
        return h_clean in c_clean
    k = 5
    h_kmers = {h_clean[i:i + k] for i in range(len(h_clean) - k + 1)}
    if not h_kmers:
        return False
    c_kmers = {c_clean[i:i + k] for i in range(len(c_clean) - k + 1)}
    return (len(h_kmers & c_kmers) / len(h_kmers)) >= 0.40


def extract_verified_table11_orf_v6(
    contig_seq: str, sstart: int, send: int, sframe: int, qlen_aa: int,
    pgap_cds_coords: tuple[int, int, str] | None = None,
    min_len_ratio: float = 0.85, max_len_ratio: float = 1.35,
) -> dict:
    """
    Independently verify a full-length uninterrupted NCBI Table-11 genomic ORF on raw target DNA.

    Strict NCBI Table-11 bacterial ORF validation:
      - Rejects opposite-strand PGAP CDS coordinates (`cstr != strand`).
      - Verifies translated PGAP CDS matches the tblastn hit reading frame / protein sequence.
      - Enforces IDENTICAL official NCBI Table-11 7-start (`ATG/GTG/TTG/CTG/ATT/ATC/ATA`)
        AND terminal stop (`TAA/TAG/TGA`) requirements across BOTH PGAP and raw-ORF paths!
    """
    clen = len(contig_seq)
    if clen == 0:
        return {
            "orf_len_aa": 0, "orf_len_ratio": 0.0, "orf_start_codon": "",
            "orf_start_is_canonical": False, "orf_has_start": False, "orf_has_stop": False,
            "orf_internal_stops": 0, "orf_n_count": 0, "orf_nt_coords": "", "orf_aa_seq": "",
            "orf_is_intact_full": False, "orf_source": "none", "pgap_cds_frame_consistent": False,
        }

    strand = "+" if sframe > 0 else "-"
    lo = min(sstart, send)  # 1-based inclusive
    hi = max(sstart, send)

    hit_dna = contig_seq[max(0, lo - 1):min(clen, hi)]
    if strand == "-":
        hit_dna = revcomp(hit_dna)
    hit_n_count = hit_dna.count("N")
    hit_aa = translate_t11(hit_dna)
    hit_int_stops = hit_aa[:-1].count("*") if len(hit_aa) > 1 else 0

    # Option A: Overlapping intact PGAP CDS on STRICTLY SAME STRAND & consistent translation!
    if pgap_cds_coords is not None:
        cs, ce, cstr = pgap_cds_coords
        if cstr == strand and cs >= 1 and ce <= clen and ce > cs:
            cdna = contig_seq[cs - 1:ce]
            if cstr == "-":
                cdna = revcomp(cdna)
            cn = cdna.count("N")
            caa = translate_t11(cdna)
            c_has_stop = caa.endswith("*")
            caa_body = caa[:-1] if c_has_stop else caa
            c_int_stops = caa_body.count("*")
            c_start_cod = cdna[:3] if len(cdna) >= 3 else ""
            c_has_start = c_start_cod in START_CODONS_T11_ALL
            c_is_canon = c_start_cod in START_CODONS_T11_CANONICAL
            c_len = len(caa_body)
            c_ratio = c_len / max(1, qlen_aa)
            frame_ok = _translations_consistent(hit_aa, caa_body, lo, hi, cs, ce, strand)
            # BUG #3 FIX: strictly require c_has_start AND c_has_stop AND frame_ok AND 0 stops AND 0 Ns!
            pgap_ok = bool(
                frame_ok
                and (len(cdna) % 3 == 0)
                and c_has_start
                and c_has_stop
                and (c_int_stops == 0)
                and (cn == 0)
                and (hit_n_count == 0)
                and (min_len_ratio <= c_ratio <= max_len_ratio)
            )
            if pgap_ok:
                return {
                    "orf_len_aa": int(c_len), "orf_len_ratio": float(c_ratio),
                    "orf_start_codon": c_start_cod, "orf_start_is_canonical": bool(c_is_canon),
                    "orf_has_start": bool(c_has_start), "orf_has_stop": bool(c_has_stop),
                    "orf_internal_stops": int(c_int_stops), "orf_n_count": int(cn),
                    "orf_nt_coords": f"{cs}-{ce}({cstr})", "orf_aa_seq": caa_body,
                    "orf_is_intact_full": True, "orf_source": "pgap_cds_raw_dna",
                    "pgap_cds_frame_consistent": True,
                }
            # If PGAP CDS is frame-consistent but genuinely broken (missing start/stop, internal stop, N, bad ratio),
            # fall through to Option B ONLY if raw genomic DNA has a clean in-frame intact ORF (e.g., PGAP miscalled start);
            # otherwise preserve exact PGAP evidence if raw DNA also fails.
            pgap_fallback = {
                "orf_len_aa": int(c_len), "orf_len_ratio": float(c_ratio),
                "orf_start_codon": c_start_cod, "orf_start_is_canonical": bool(c_is_canon),
                "orf_has_start": bool(c_has_start), "orf_has_stop": bool(c_has_stop),
                "orf_internal_stops": int(c_int_stops), "orf_n_count": int(max(cn, hit_n_count)),
                "orf_nt_coords": f"{cs}-{ce}({cstr})", "orf_aa_seq": caa_body.replace("*", ""),
                "orf_is_intact_full": False, "orf_source": "pgap_cds_raw_dna",
                "pgap_cds_frame_consistent": bool(frame_ok),
            }
        else:
            pgap_fallback = None
    else:
        pgap_fallback = None

    # Option B: Independent raw genomic Table-11 ORF reconstruction anchored in top HSP reading frame!
    def _pick_best_start(seq_buf: str, starts_cand: list[int], end_pos: int) -> int:
        def score_st(p0: int) -> float:
            laa = (end_pos - p0) // 3
            cod = seq_buf[p0:p0 + 3]
            if cod == "ATG":
                pen = 0.0
            elif cod in ("GTG", "TTG"):
                pen = 2.0
            else:
                # Alternative NCBI Table-11 start (CTG/ATT/ATC/ATA)
                pen = 6.0
            return abs(laa - qlen_aa) + pen
        return min(starts_cand, key=score_st)

    if strand == "+":
        anchor0 = lo - 1
        max_up = max(0, anchor0 - max(1200, qlen_aa * 2))
        max_dn = min(clen, hi + max(1200, qlen_aa * 2))
        stop_pos = None
        for p in range(anchor0, max_dn - 2, 3):
            if contig_seq[p:p + 3] in STOP_CODONS_T11:
                stop_pos = p
                break
        up_limit = anchor0
        starts_cand = []
        for p in range(anchor0 + min(45, max(0, hi - lo)), max_up - 1, -3):
            if p < 0 or p + 3 > clen:
                continue
            cod = contig_seq[p:p + 3]
            if p < anchor0 and cod in STOP_CODONS_T11:
                up_limit = p + 3
                break
            if cod in START_CODONS_T11_ALL and (stop_pos is None or p < stop_pos):
                starts_cand.append(p)
        end_nt = stop_pos + 3 if stop_pos is not None else min(clen, hi + ((max_dn - hi) // 3) * 3)
        if starts_cand:
            best_st = _pick_best_start(contig_seq, starts_cand, stop_pos if stop_pos is not None else end_nt)
            start_cod = contig_seq[best_st:best_st + 3]
            has_st = True
        else:
            best_st = up_limit
            start_cod = contig_seq[best_st:best_st + 3] if best_st + 3 <= clen else ""
            has_st = False
        orf_dna = contig_seq[best_st:end_nt]
        nt_coords = f"{best_st + 1}-{end_nt}(+)"
    else:
        pad = max(1200, qlen_aa * 2)
        win_lo = max(0, lo - 1 - pad)
        win_hi = min(clen, hi + pad)
        win_rc = revcomp(contig_seq[win_lo:win_hi])
        anchor0 = win_hi - hi
        hit_end_rc = win_hi - (lo - 1)
        wlen = len(win_rc)
        stop_pos = None
        for p in range(anchor0, wlen - 2, 3):
            if win_rc[p:p + 3] in STOP_CODONS_T11:
                stop_pos = p
                break
        up_limit = anchor0
        starts_cand = []
        for p in range(anchor0 + min(45, max(0, hit_end_rc - anchor0)), -1, -3):
            if p + 3 > wlen:
                continue
            cod = win_rc[p:p + 3]
            if p < anchor0 and cod in STOP_CODONS_T11:
                up_limit = p + 3
                break
            if cod in START_CODONS_T11_ALL and (stop_pos is None or p < stop_pos):
                starts_cand.append(p)
        end_rc = stop_pos + 3 if stop_pos is not None else min(wlen, hit_end_rc)
        if starts_cand:
            best_st = _pick_best_start(win_rc, starts_cand, stop_pos if stop_pos is not None else end_rc)
            start_cod = win_rc[best_st:best_st + 3]
            has_st = True
        else:
            best_st = up_limit
            start_cod = win_rc[best_st:best_st + 3] if best_st + 3 <= wlen else ""
            has_st = False
        orf_dna = win_rc[best_st:end_rc]
        g_hi = win_hi - best_st
        g_lo = win_hi - end_rc + 1
        nt_coords = f"{g_lo}-{g_hi}(-)"

    orf_n = orf_dna.count("N")
    orf_aa_raw = translate_t11(orf_dna)
    has_stop = orf_aa_raw.endswith("*")
    orf_aa = orf_aa_raw[:-1] if has_stop else orf_aa_raw
    int_stops = max(orf_aa.count("*"), hit_int_stops)
    orf_len = len(orf_aa)
    orf_ratio = orf_len / max(1, qlen_aa)
    intact_full = bool(
        (int_stops == 0)
        and (orf_n == 0)
        and (hit_n_count == 0)
        and has_st
        and has_stop
        and (min_len_ratio <= orf_ratio <= max_len_ratio)
    )
    if (not intact_full) and pgap_fallback is not None and pgap_fallback["pgap_cds_frame_consistent"]:
        # Preserve exact broken PGAP CDS diagnostics (e.g. missing start/stop) rather than masking them!
        return pgap_fallback

    seq_for_rbh = orf_aa if len(orf_aa) >= len(hit_aa) else hit_aa.replace("*", "")
    return {
        "orf_len_aa": int(orf_len),
        "orf_len_ratio": float(orf_ratio),
        "orf_start_codon": start_cod if has_st else start_cod,
        "orf_start_is_canonical": bool(start_cod in START_CODONS_T11_CANONICAL) if has_st else False,
        "orf_has_start": bool(has_st),
        "orf_has_stop": bool(has_stop),
        "orf_internal_stops": int(int_stops),
        "orf_n_count": int(max(orf_n, hit_n_count)),
        "orf_nt_coords": nt_coords,
        "orf_aa_seq": seq_for_rbh.replace("*", ""),
        "orf_is_intact_full": intact_full,
        "orf_source": "raw_table11_orf",
        "pgap_cds_frame_consistent": bool(pgap_fallback["pgap_cds_frame_consistent"]) if pgap_fallback else False,
    }


def analyze_inter_flank_region(seqs: dict[str, str], sseqid: str, p1: int, p2: int, max_span: int = 200000):
    """Return (span_bp, total_N_bp, max_N_run_bp, n_coords_str, circular_wrap)."""
    s = seqs.get(sseqid, "")
    clen = len(s)
    if not s:
        return -1, -1, -1, "", False
    lo, hi = min(p1, p2), max(p1, p2)
    span = hi - lo
    circ_wrap = False
    if span <= max_span:
        sub = s[max(0, lo - 1):min(clen, hi)]
        offset = max(0, lo - 1)
    elif clen - span <= max_span:
        span = clen - span
        sub = s[max(0, hi - 1):] + s[:max(0, lo)]
        offset = max(0, hi - 1)
        circ_wrap = True
    else:
        return span, -1, -1, "", False

    tot_n = sub.count("N")
    if tot_n == 0:
        return int(span), 0, 0, "", circ_wrap
    runs = [(m.start(), m.end() - m.start()) for m in re.finditer("N{10,}", sub)]
    if not runs:
        return int(span), int(tot_n), 1, "", circ_wrap
    best_pos, max_run = max(runs, key=lambda x: x[1])
    abs_start = ((offset + best_pos) % clen) + 1
    abs_end = abs_start + max_run - 1
    return int(span), int(tot_n), int(max_run), f"{sseqid}:{abs_start}-{abs_end}({max_run}bp)", circ_wrap


def find_nearby_ngap(seqs: dict[str, str], sseqid: str, lo: int, hi: int, pad: int = 250):
    s = seqs.get(sseqid, "")
    if not s:
        return 0, ""
    w_lo = max(0, lo - 1 - pad)
    w_hi = min(len(s), hi + pad)
    sub = s[w_lo:w_hi]
    runs = [(m.start(), m.end() - m.start()) for m in re.finditer("N{15,}", sub)]
    if not runs:
        return 0, ""
    pos, mlen = max(runs, key=lambda x: x[1])
    return int(mlen), f"{sseqid}:{w_lo + pos + 1}-{w_lo + pos + mlen}({mlen}bp)"


def collect_disruption_flags_split(
    orf: dict, frameshift_split: bool, any_tbl_stop: bool, union_qcov: float, gff_st: str, thr: dict
) -> tuple[list[str], list[str]]:
    """
    Separate hard sequence/annotation disruptions (required for confirmed Class 3)
    from SOFT length/boundary-only differences (assigned to Class 3b when no hard disruption exists).
    """
    hard: list[str] = []
    soft: list[str] = []
    if orf["orf_internal_stops"] > 0 or any_tbl_stop:
        hard.append("internal_stop")
    if frameshift_split:
        hard.append("frameshift_split")
    if not orf["orf_has_start"]:
        hard.append("missing_start")
    if not orf["orf_has_stop"]:
        hard.append("missing_stop")
    if gff_st == "OVERLAP_PSEUDO_CDS":
        hard.append("pgap_pseudogene")
    if gff_st == "OVERLAP_PARTIAL_CDS":
        hard.append("pgap_partial")

    if not (thr["intact_min_orf_len_ratio"] <= orf["orf_len_ratio"] <= thr["intact_max_orf_len_ratio"]):
        soft.append(f"length_ratio_{orf['orf_len_ratio']:.2f}")
    if union_qcov < thr["intact_min_union_qcov"]:
        soft.append(f"partial_qcov_{union_qcov:.2f}")
    return hard, soft


def collect_disruption_flags(
    orf: dict, frameshift_split: bool, any_tbl_stop: bool, union_qcov: float, gff_st: str, thr: dict
) -> list[str]:
    """Combined disruption + boundary/length flags (backward-compatible helper)."""
    hard, soft = collect_disruption_flags_split(orf, frameshift_split, any_tbl_stop, union_qcov, gff_st, thr)
    return hard + soft


def classify_locus_v6(
    *,
    has_hit: bool,
    union_qcov: float,
    pident: float,
    orf: dict,
    frameshift_split: bool,
    any_tbl_stop: bool,
    syn_any: bool,
    rbh_ok: bool,
    rbh_top: str,
    d_end: int,
    near_n_bp: int,
    gff_st: str,
    gff_lt: str,
    same_ctg_flanks: bool,
    diff_ctg_flanks: bool,
    diff_ctg_near_end: bool,
    fl_ctg: str,
    fr_ctg: str,
    fl_dend: int,
    fr_dend: int,
    fl_present: bool,
    fr_present: bool,
    inter_span: int,
    inter_n: int,
    max_inter_n: int,
    inter_n_coords: str,
    circ_wrap: bool,
    thr: dict,
) -> tuple[str, str, str, bool, bool]:
    """
    Deterministic 8-class Stage-1 decision tree:
      - Class 1 strictly requires `pgap_cds_frame_consistent == True`.
      - Class 3 (`3_PSEUDO_OR_FRAMESHIFT`) strictly requires >=1 HARD disruption flag
        (internal_stop, true frameshift_split, missing_start, missing_stop, pgap_pseudogene).
      - Intact Table-11 ORFs with 0 hard disruptions differing ONLY in length_ratio or
        partial_qcov are assigned to `3b_LENGTH_OR_BOUNDARY_UNCERTAIN`.
    Returns (physical_class, verdict_reason, disruption_flags_csv, ortholog_ok, paralog_only).
    """
    ortholog_ok = bool(syn_any or rbh_ok)
    paralog_only = bool(
        has_hit
        and (union_qcov >= thr["disrupted_min_union_qcov"])
        and (pident >= thr["disrupted_min_pident"])
        and (not ortholog_ok)
    )
    no_frame_issue = (not frameshift_split) and (not any_tbl_stop)
    orf_full_ok = bool(orf["orf_is_intact_full"] and no_frame_issue)
    pgap_frame_ok = bool(orf.get("pgap_cds_frame_consistent", False))
    at_edge_or_n = bool(
        (d_end >= 0 and d_end <= thr["contig_edge_dist_bp"])
        or (near_n_bp >= thr["nearby_N_gap_min_run_bp"])
        or (orf["orf_n_count"] > 0)
    )
    orth_tag = f"ortholog({'syn' if syn_any else ''}{'+' if (syn_any and rbh_ok) else ''}{'RBH' if rbh_ok else ''})"
    hard_flags, soft_flags = collect_disruption_flags_split(
        orf, frameshift_split, any_tbl_stop, union_qcov, gff_st, thr
    )
    d_flags_str = ";".join(hard_flags + soft_flags)

    # Branch 1: High-identity (>=70%), high-coverage (>=85%) confirmed ortholog
    if (not paralog_only) and has_hit and union_qcov >= thr["intact_min_union_qcov"] and pident >= thr["intact_min_pident"] and ortholog_ok:
        if orf_full_ok and gff_st == "OVERLAP_INTACT_CDS" and pgap_frame_ok:
            return (
                "1_INTACT_REFSEQ_CDS",
                f"{orth_tag}; intact Table-11 ORF ({orf['orf_len_aa']}aa, start={orf['orf_start_codon']}, ratio={orf['orf_len_ratio']:.2f}, 0 stops); overlaps same-strand frame-consistent PGAP CDS {gff_lt}",
                "", ortholog_ok, paralog_only,
            )
        if orf_full_ok and gff_st not in ("OVERLAP_PSEUDO_CDS", "OVERLAP_PARTIAL_CDS"):
            alt_note = f"alt_frame_pgap_cds_overlap({gff_lt})" if gff_st == "OVERLAP_INTACT_CDS" else gff_st
            return (
                "2_INTACT_UNANNOTATED_ORF",
                f"{orth_tag}; intact Table-11 ORF ({orf['orf_len_aa']}aa, start={orf['orf_start_codon']}, ratio={orf['orf_len_ratio']:.2f}, 0 stops); no frame-consistent PGAP CDS ({alt_note})",
                "", ortholog_ok, paralog_only,
            )
        if at_edge_or_n or gff_st == "OVERLAP_PARTIAL_CDS":
            return (
                "4_ASSEMBLY_GAP_OR_CONTIG_BREAK",
                f"ortholog disrupted at contig boundary/N-gap (d_end={d_end}bp, nearN={near_n_bp}bp, orfN={orf['orf_n_count']}, gff={gff_st})",
                d_flags_str, ortholog_ok, paralog_only,
            )
        if len(hard_flags) > 0:
            return (
                "3_PSEUDO_OR_FRAMESHIFT",
                f"ortholog DNA present (qcov={union_qcov:.2f}, pid={pident:.1f}%) with hard disruption ({d_flags_str})",
                d_flags_str, ortholog_ok, paralog_only,
            )
        return (
            "3b_LENGTH_OR_BOUNDARY_UNCERTAIN",
            f"ortholog DNA present (qcov={union_qcov:.2f}, pid={pident:.1f}%) with intact start/stop Table-11 ORF (0 stops, 0 frameshift) differing only in boundary/length ({d_flags_str})",
            d_flags_str, ortholog_ok, paralog_only,
        )

    # Branch 2: Divergent intact ortholog (60% <= pident < 70%, qcov >= 85%, completely intact Table-11 ORF, 0 disruption flags!)
    if (
        (not paralog_only)
        and has_hit
        and union_qcov >= thr["intact_min_union_qcov"]
        and (thr["divergent_intact_min_pident"] <= pident < thr["divergent_intact_max_pident_exclusive"])
        and ortholog_ok
        and orf_full_ok
        and gff_st not in ("OVERLAP_PSEUDO_CDS", "OVERLAP_PARTIAL_CDS")
    ):
        cds_note = f"same-strand frame-consistent PGAP CDS {gff_lt}" if (gff_st == "OVERLAP_INTACT_CDS" and pgap_frame_ok) else f"unannotated/alt-frame in PGAP ({gff_st})"
        return (
            "1b_DIVERGENT_INTACT_ORTHOLOG",
            f"{orth_tag}; divergent intact Table-11 ORF (pid={pident:.1f}%, qcov={union_qcov:.2f}, {orf['orf_len_aa']}aa, start={orf['orf_start_codon']}, 0 stops); {cds_note}",
            "", ortholog_ok, paralog_only,
        )

    # Branch 3: Disrupted or partial ortholog (qcov >= 50%, pident >= 60%)
    if (not paralog_only) and has_hit and union_qcov >= thr["disrupted_min_union_qcov"] and pident >= thr["disrupted_min_pident"] and ortholog_ok:
        if at_edge_or_n or gff_st == "OVERLAP_PARTIAL_CDS":
            return (
                "4_ASSEMBLY_GAP_OR_CONTIG_BREAK",
                f"partial/disrupted ortholog (qcov={union_qcov:.2f}, pid={pident:.1f}%) at contig edge/N-gap (d_end={d_end}bp, nearN={near_n_bp}bp, orfN={orf['orf_n_count']}, gff={gff_st})",
                d_flags_str, ortholog_ok, paralog_only,
            )
        if len(hard_flags) > 0:
            return (
                "3_PSEUDO_OR_FRAMESHIFT",
                f"disrupted ortholog away from contig edge (qcov={union_qcov:.2f}, pid={pident:.1f}%, hard_flags={d_flags_str})",
                d_flags_str, ortholog_ok, paralog_only,
            )
        return (
            "3b_LENGTH_OR_BOUNDARY_UNCERTAIN",
            f"partial/length-shifted ortholog away from contig edge with 0 hard disruptions (qcov={union_qcov:.2f}, pid={pident:.1f}%, flags={d_flags_str})",
            d_flags_str, ortholog_ok, paralog_only,
        )

    # Branch 4: Short fragment terminating directly at contig edge / N-gap
    if (not paralog_only) and has_hit and union_qcov >= thr["truncated_edge_min_union_qcov"] and pident >= thr["truncated_edge_min_pident"] and at_edge_or_n:
        return (
            "4_ASSEMBLY_GAP_OR_CONTIG_BREAK",
            f"short fragment (qcov={union_qcov:.2f}, pid={pident:.1f}%) terminating at contig edge/N-gap (d_end={d_end}bp, nearN={near_n_bp}bp)",
            d_flags_str, ortholog_ok, paralog_only,
        )

    # Branch 5: No ortholog DNA at locus (or hit was paralog-only elsewhere) -> evaluate flanking synteny!
    p_note = f"paralog_only({rbh_top}); " if paralog_only else ""
    if same_ctg_flanks and (0 <= inter_span <= thr["inter_flank_deletion_max_span_bp"]):
        if max_inter_n >= thr["inter_flank_N_gap_min_run_bp"] or inter_n >= thr["inter_flank_N_gap_min_total_bp"]:
            return (
                "4_ASSEMBLY_GAP_OR_CONTIG_BREAK",
                f"{p_note}flanks on same contig {fl_ctg} (span={inter_span}bp) spanning literal N-gap ({inter_n}bp N, max_run={max_inter_n}bp {inter_n_coords})",
                "", ortholog_ok, paralog_only,
            )
        return (
            "5_CONFIRMED_SYNTENIC_DELETION",
            f"{p_note}no ortholog DNA; both flanks cleanly present on same contig {fl_ctg} (span={inter_span}bp{' wrap' if circ_wrap else ''}) with <20bp N",
            "", ortholog_ok, paralog_only,
        )
    if diff_ctg_near_end:
        return (
            "4_ASSEMBLY_GAP_OR_CONTIG_BREAK",
            f"{p_note}no ortholog DNA; flankL ({fl_ctg}, d_end={fl_dend}bp) and flankR ({fr_ctg}, d_end={fr_dend}bp) split across contigs near boundary",
            "", ortholog_ok, paralog_only,
        )
    dc_note = f"; diff-replicon deep flanks (d_end={fl_dend}/{fr_dend}bp)" if diff_ctg_flanks else ""
    return (
        "6_UNRESOLVED_NO_DNA",
        f"{p_note}no ortholog DNA and flanking synteny unresolved (flankL={'yes' if fl_present else 'no'}, flankR={'yes' if fr_present else 'no'}, span={inter_span}bp{dc_note})",
        "", ortholog_ok, paralog_only,
    )
