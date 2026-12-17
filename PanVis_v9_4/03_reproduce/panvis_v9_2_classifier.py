#!/usr/bin/env python3
"""Shared classification functions for the archived upstream analyses and regression tests."""
import collections
import gzip
import os
import re
import urllib.parse

TABLE11_STARTS = {"ATG", "GTG", "TTG", "ATT", "ATC", "ATA", "CTG"}
TABLE11_STOPS = {"TAA", "TAG", "TGA"}
CODON_T11 = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
COMP_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")
PANAROO_SUFFIX_RE = re.compile(r"(_pseudo|_stop|_len)+$")


def revcomp(s: str) -> str:
    return s.translate(COMP_TABLE)[::-1]


def translate_t11(dna: str) -> str:
    dna = dna.upper()
    n = len(dna) // 3
    return "".join(CODON_T11.get(dna[3 * i : 3 * i + 3], "X") for i in range(n))


def find_n_runs(seq: str, min_len: int = 20):
    runs = []
    for m in re.finditer(r"N{" + str(min_len) + r",}", seq):
        runs.append((m.start() + 1, m.end()))
    return runs


def min_dist_to_n_runs(a: int, b: int, runs) -> int:
    if not runs:
        return 10**9
    best = 10**9
    for ra, rb in runs:
        if rb < a:
            d = a - rb
        elif ra > b:
            d = ra - b
        else:
            return 0
        if d < best:
            best = d
    return best


def read_fasta_dict(path: str):
    seqs = {}
    op = gzip.open if path.endswith(".gz") else open
    cur = None
    chunks = []
    with op(path, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(chunks).upper()
                cur = ln[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(ln.strip())
    if cur is not None:
        seqs[cur] = "".join(chunks).upper()
    return seqs


def load_fasta_from_gff(gff_path: str):
    """Extract FASTA sequences from ##FASTA section of Panaroo-input GFF."""
    seqs = {}
    in_fa = False
    cur = None
    chunks = []
    op = gzip.open if gff_path.endswith(".gz") else open
    with op(gff_path, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if not in_fa:
                if ln.startswith("##FASTA"):
                    in_fa = True
                continue
            if ln.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(chunks).upper()
                cur = ln[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(ln.strip())
    if cur is not None:
        seqs[cur] = "".join(chunks).upper()
    return seqs


def load_genome_full_pgap(base_dir: str, sp: str, acc: str):
    """
    Load FASTA from gffs/<sp>/<acc>.gff and full unstripped RefSeq PGAP annotations from full_gffs/<sp>/<acc>.gff.
    Distinguishes `is_edge_partial` (true contig-edge/gap partial) from `is_internal_partial`
    ("partial in the middle of a contig") so internal truncated pseudogenes are NOT mislabeled as assembly gaps.
    """
    gff_fa = os.path.join(base_dir, "gffs", sp, f"{acc}.gff")
    full_gff = os.path.join(base_dir, "full_gffs", sp, f"{acc}.gff")
    if not os.path.exists(gff_fa):
        raise FileNotFoundError(f"FASTA GFF not found for {sp}/{acc}: {gff_fa}")
    if not os.path.exists(full_gff):
        full_gff = gff_fa

    seqs = load_fasta_from_gff(gff_fa)
    n_runs_by_ctg = {ctg: find_n_runs(s, 20) for ctg, s in seqs.items()}
    raw_cds = collections.defaultdict(list)
    raw_gene = {}

    op = gzip.open if full_gff.endswith(".gz") else open
    with op(full_gff, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if ln.startswith("##FASTA"):
                break
            if ln.startswith("#") or not ln.strip():
                continue
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            ctg, _, ftype, st_s, en_s, _, strand, phase, attrs_s = parts
            if ftype not in ("CDS", "gene", "pseudogene"):
                continue
            attrs = {}
            for kv in attrs_s.split(";"):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    attrs[k] = urllib.parse.unquote(v)
            lt = attrs.get("locus_tag", "")
            if not lt and "Parent" in attrs and attrs["Parent"].startswith("gene-"):
                lt = attrs["Parent"][5:]
            if not lt:
                continue
            note_s = attrs.get("Note", "")
            note_l = note_s.lower()
            raw_partial = (attrs.get("partial", "").lower() == "true") or ("partial" in note_l and "incomplete" in note_l)
            is_internal_partial = raw_partial and ("middle of a contig" in note_l)
            is_edge_partial = raw_partial and (not is_internal_partial)
            rec = {
                "contig": ctg,
                "start": int(st_s),
                "end": int(en_s),
                "strand": strand,
                "phase": phase,
                "ftype": ftype,
                "is_pseudo": (attrs.get("pseudo", "").lower() == "true") or (ftype == "pseudogene"),
                "is_partial": is_edge_partial,
                "is_internal_partial": is_internal_partial,
                "note": note_s,
                "old_locus_tag": attrs.get("old_locus_tag", ""),
                "gene_name": attrs.get("gene", ""),
                "product": attrs.get("product", ""),
            }
            if ftype == "CDS":
                raw_cds[lt].append(rec)
            else:
                raw_gene[lt] = rec

    locus_feats = {}
    contig_feats = collections.defaultdict(list)

    all_lts = set(raw_cds.keys()) | set(raw_gene.keys())
    for lt in all_lts:
        parts_list = raw_cds.get(lt)
        grec = raw_gene.get(lt)
        if parts_list:
            parts_list.sort(key=lambda x: x["start"])
            ctg = parts_list[0]["contig"]
            strand = parts_list[0]["strand"]
            start = min(p["start"] for p in parts_list)
            end = max(p["end"] for p in parts_list)
            is_pseudo = any(p["is_pseudo"] for p in parts_list) or (grec is not None and grec["is_pseudo"])
            notes = "; ".join(sorted({p["note"] for p in parts_list if p["note"]} | ({grec["note"]} if grec and grec["note"] else set())))
            notes_l = notes.lower()
            raw_partial = any(p["is_partial"] or p["is_internal_partial"] for p in parts_list) or (
                grec is not None and (grec["is_partial"] or grec["is_internal_partial"])
            )
            is_internal_partial = raw_partial and ("middle of a contig" in notes_l)
            is_edge_partial = raw_partial and (not is_internal_partial)
            old_lt = (grec["old_locus_tag"] if grec and grec["old_locus_tag"] else parts_list[0]["old_locus_tag"])
            gname = (grec["gene_name"] if grec and grec["gene_name"] else parts_list[0]["gene_name"])
            prod = parts_list[0]["product"]
            n_parts = len(parts_list)
            ctg_seq = seqs.get(ctg, "")
            if strand == "+":
                dna = "".join(ctg_seq[p["start"] - 1 : p["end"]] for p in parts_list)
            else:
                dna = "".join(revcomp(ctg_seq[p["start"] - 1 : p["end"]]) for p in reversed(parts_list))
            ftype = "CDS"
        else:
            ctg = grec["contig"]
            strand = grec["strand"]
            start = grec["start"]
            end = grec["end"]
            is_pseudo = grec["is_pseudo"]
            is_edge_partial = grec["is_partial"]
            is_internal_partial = grec["is_internal_partial"]
            notes = grec["note"]
            old_lt = grec["old_locus_tag"]
            gname = grec["gene_name"]
            prod = grec["product"]
            n_parts = 1
            ctg_seq = seqs.get(ctg, "")
            seg = ctg_seq[start - 1 : end]
            dna = seg if strand == "+" else revcomp(seg)
            ftype = grec["ftype"]

        dna_len = len(dna)
        n_non_acgt = sum(1 for ch in dna if ch not in "ACGT")
        len_mod3 = (dna_len > 0) and (dna_len % 3 == 0)
        prot = translate_t11(dna) if dna_len >= 3 else ""
        has_start = (dna[:3] in TABLE11_STARTS) if dna_len >= 3 else False
        has_term_stop = (dna[-3:] in TABLE11_STOPS) if (len_mod3 and dna_len >= 3) else False
        int_stop_positions = [i + 1 for i, aa in enumerate(prot[:-1]) if aa == "*"] if len(prot) > 1 else []
        n_int_stops = len(int_stop_positions)
        len_aa = max(0, len(prot) - (1 if prot.endswith("*") else 0))
        clen = len(seqs.get(ctg, ""))
        dist_end = min(start - 1, clen - end) if clen > 0 else 0
        dist_n20 = min_dist_to_n_runs(start, end, n_runs_by_ctg.get(ctg, []))

        rec = {
            "locus_tag": lt,
            "old_locus_tag": old_lt,
            "gene_name": gname,
            "product": prod,
            "contig": ctg,
            "start": start,
            "end": end,
            "strand": strand,
            "n_parts": n_parts,
            "is_pseudo": is_pseudo,
            "is_partial": is_edge_partial,
            "is_internal_partial": is_internal_partial,
            "note": notes,
            "ftype": ftype,
            "dna_len": dna_len,
            "len_mod3": len_mod3,
            "len_aa": len_aa,
            "prot": prot,
            "has_start": has_start,
            "has_term_stop": has_term_stop,
            "n_int_stops": n_int_stops,
            "int_stop_positions": int_stop_positions,
            "n_non_acgt": n_non_acgt,
            "dist_end": dist_end,
            "dist_n20": dist_n20,
        }
        locus_feats[lt] = rec
        contig_feats[ctg].append(rec)

    for ctg in contig_feats:
        contig_feats[ctg].sort(key=lambda r: r["start"])

    return seqs, n_runs_by_ctg, locus_feats, contig_feats


def check_hsp_frameshift(locus_hsps, top_strand: str):
    """
    EXACT 1-based inclusive HSP gap arithmetic frameshift detector on same-contig, same-strand HSP clusters.
    Records `fs_hsp_query_overlap` (gap_q < 0), `fs_hsp_subj_overlap` (gap_s < 0), and `fs_gap_sig`
    so overlapping alignment-junction midpoints are explicitly distinguished from exact stop positions.
    """
    if len(locus_hsps) < 2:
        return {
            "is_frameshift": False,
            "old_buggy_frameshift": False,
            "lesion_q_aa": None,
            "phase_mod3": None,
            "n_pairs_checked": 0,
            "fs_hsp_query_overlap": False,
            "fs_hsp_subj_overlap": False,
            "fs_gap_sig": "",
            "detail_str": "",
        }
    ordered = sorted(locus_hsps, key=lambda h: (h["qstart"], h["qend"]))
    fixed_fs = False
    old_buggy_fs = False
    lesion_q_aa = None
    phase_mod3 = None
    q_ov_flag = False
    s_ov_flag = False
    gap_sig = ""
    detail_str = ""
    n_pairs = 0

    for h1, h2 in zip(ordered, ordered[1:]):
        smin1, smax1 = min(h1["sstart"], h1["send"]), max(h1["sstart"], h1["send"])
        smin2, smax2 = min(h2["sstart"], h2["send"]), max(h2["sstart"], h2["send"])
        mono = (smin1 < smin2 and smax1 < smax2) if top_strand == "+" else (smax1 > smax2 and smin1 > smin2)
        if not mono:
            continue
        n_pairs += 1
        gap_q = h2["qstart"] - h1["qend"] - 1
        gap_s = (smin2 - smax1 - 1) if top_strand == "+" else (smin1 - smax2 - 1)
        phase = (gap_s - 3 * gap_q) % 3
        frame_diff = (h1["sframe"] != h2["sframe"])
        is_pair_fs = frame_diff or (phase != 0)

        old_dq = h2["qstart"] - h1["qend"]
        old_ds = (smin2 - smax1) if top_strand == "+" else (smin1 - smax2)
        if frame_diff or ((old_ds - 3 * old_dq) % 3 != 0):
            old_buggy_fs = True

        if is_pair_fs and not fixed_fs:
            fixed_fs = True
            lesion_q_aa = int(round((h1["qend"] + h2["qstart"]) / 2.0))
            phase_mod3 = int(phase)
            q_ov_flag = bool(gap_q < 0)
            s_ov_flag = bool(gap_s < 0)
            gap_sig = f"gap_q={gap_q};gap_s={gap_s};mod3={phase}"
            detail_str = f"q_junc={lesion_q_aa};gap_s={gap_s};gap_q={gap_q};mod3={phase};sf={h1['sframe']}->{h2['sframe']}"

    return {
        "is_frameshift": fixed_fs,
        "old_buggy_frameshift": old_buggy_fs,
        "lesion_q_aa": lesion_q_aa,
        "phase_mod3": phase_mod3,
        "n_pairs_checked": n_pairs,
        "fs_hsp_query_overlap": q_ov_flag,
        "fs_hsp_subj_overlap": s_ov_flag,
        "fs_gap_sig": gap_sig,
        "detail_str": detail_str,
    }


def extract_internal_stop_q_positions(locus_hsps):
    """Extract exact 1-based query amino-acid positions of internal stop codons ('*') across HSPs."""
    positions = []
    for h in locus_hsps:
        sseq = h.get("sseq", "")
        qseq = h.get("qseq", "")
        qlen = h.get("qlen", 0)
        qpos = h["qstart"]
        if qseq and len(qseq) == len(sseq):
            for idx, (qa, sa) in enumerate(zip(qseq, sseq)):
                if sa == "*" and idx < len(sseq) - 1 and (qlen == 0 or qpos < qlen):
                    positions.append(int(qpos))
                if qa != "-":
                    qpos += 1
        else:
            for idx, sa in enumerate(sseq[:-1]):
                if sa == "*":
                    positions.append(int(h["qstart"] + idx))
    return sorted(set(positions))


def extract_best_orf_around_hit(ctg_seq: str, sstart: int, send: int, med_len_aa: float):
    """Extend an HSP in-frame to check whether an uninterrupted, 0-N NCBI Table-11 ORF spans the locus."""
    strand = "+" if sstart <= send else "-"
    a, b = (sstart, send) if strand == "+" else (send, sstart)
    clen = len(ctg_seq)
    if clen == 0 or a < 1 or b > clen:
        return None

    if strand == "+":
        cand_starts = []
        pos = a - 1
        steps = 0
        while pos >= 0 and steps <= 150:
            cod = ctg_seq[pos : pos + 3]
            if len(cod) < 3 or any(ch not in "ACGT" for ch in cod):
                break
            if steps > 0 and cod in TABLE11_STOPS:
                break
            if cod in TABLE11_STARTS:
                cand_starts.append(pos)
            pos -= 3
            steps += 1
        pos = a - 1 + 3
        steps = 1
        while pos + 3 <= b and steps <= 15:
            cod = ctg_seq[pos : pos + 3]
            if len(cod) < 3 or any(ch not in "ACGT" for ch in cod):
                break
            if cod in TABLE11_STOPS:
                break
            if cod in TABLE11_STARTS:
                cand_starts.append(pos)
            pos += 3
            steps += 1
        if not cand_starts:
            return None
        best = None
        for st0 in cand_starts:
            p = st0
            stop_end = None
            has_n = False
            while p + 3 <= clen and (p - st0) <= max(15000, int(med_len_aa * 9)):
                cod = ctg_seq[p : p + 3]
                if any(ch not in "ACGT" for ch in cod):
                    has_n = True
                    break
                if cod in TABLE11_STOPS:
                    stop_end = p + 3
                    break
                p += 3
            if has_n or stop_end is None:
                continue
            ov = min(stop_end, b) - max(st0 + 1, a) + 1
            if ov < 0.80 * (b - a + 1):
                continue
            len_aa = (stop_end - st0) // 3 - 1
            lr = len_aa / med_len_aa if med_len_aa > 0 else 1.0
            score = abs(lr - 1.0)
            if best is None or score < best["score"]:
                best = {
                    "strand": "+",
                    "orf_start": st0 + 1,
                    "orf_end": stop_end,
                    "len_aa": len_aa,
                    "len_ratio": lr,
                    "score": score,
                }
        return best
    else:
        rc_seq = revcomp(ctg_seq)
        ra = clen - b + 1
        rb = clen - a + 1
        res = extract_best_orf_around_hit(rc_seq, ra, rb, med_len_aa)
        if res is None:
            return None
        g_start = clen - res["orf_end"] + 1
        g_end = clen - res["orf_start"] + 1
        return {
            "strand": "-",
            "orf_start": g_start,
            "orf_end": g_end,
            "len_aa": res["len_aa"],
            "len_ratio": res["len_ratio"],
            "score": res["score"],
        }


def evaluate_annotated_copy_v9_2(feat: dict, med_len_aa: float):
    """
    Unified v9.2 sequence-first classification of an annotated PGAP feature.
    - Only true edge/gap partials (`feat['is_partial']` excluding 'middle of a contig') trigger U_gap_or_edge.
    - NEVER calls `D` from a PGAP note string without sequence-level proof.
    - Tags `lesion_source` explicitly (`pgap_cds_internal_stop`, `pgap_cds_frameshift_no_qcoord`, etc.)
      so CDS-relative stop coordinates are NEVER mixed into tblastn query-space coordinate denominators!
    """
    len_ratio = (feat["len_aa"] / med_len_aa) if med_len_aa > 0 else 1.0
    near_edge_or_gap = (feat["dist_end"] <= 200) or (feat["dist_n20"] <= 250)
    has_internal_n = (feat["n_non_acgt"] > 0)
    note_l = feat["note"].lower()
    pgap_edge_incomp = ("incomplete" in note_l or "partial" in note_l) and ("middle of a contig" not in note_l)

    # 1. Internal N or true contig-edge/gap PGAP partial -> U_gap_or_edge
    if has_internal_n or feat["is_partial"]:
        return {
            "state": "U", "subcode": "U_gap_or_edge",
            "detail": f"dist_end={feat['dist_end']};dist_n20={feat['dist_n20']};N={feat['n_non_acgt']};partial={feat['is_partial']}",
            "near_edge_or_gap": True, "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
        }

    # 2. Intact 0-N Table-11 ORF check
    seq_intact = (
        feat["len_mod3"]
        and feat["has_start"]
        and feat["has_term_stop"]
        and feat["n_int_stops"] == 0
        and feat["n_non_acgt"] == 0
    )
    if seq_intact and (0.85 <= len_ratio <= 1.35):
        if feat["is_pseudo"]:
            return {
                "state": "U", "subcode": "U_conflicting_annotation",
                "detail": f"orf_intact_but_pgap_pseudo;len_ratio={len_ratio:.3f};note={feat['note'][:60]}",
                "near_edge_or_gap": near_edge_or_gap, "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
            }
        return {
            "state": "I", "subcode": "I_annotated_intact",
            "detail": f"len_ratio={len_ratio:.3f};near_edge={near_edge_or_gap}",
            "near_edge_or_gap": near_edge_or_gap, "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
        }

    # 3. Non-intact locus near contig edge or N-gap -> U_gap_or_edge (NEVER D)
    if near_edge_or_gap or (pgap_edge_incomp and (feat["dist_end"] <= 500 or feat["dist_n20"] <= 500)):
        return {
            "state": "U", "subcode": "U_gap_or_edge",
            "detail": f"dist_end={feat['dist_end']};dist_n20={feat['dist_n20']};N={feat['n_non_acgt']};partial={feat['is_partial']}",
            "near_edge_or_gap": True, "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
        }

    # 4. Away from edges/gaps: SEQUENCE-CONFIRMED disruption ONLY!
    if feat["n_int_stops"] > 0:
        first_stop = feat["int_stop_positions"][0] if feat.get("int_stop_positions") else None
        return {
            "state": "D", "subcode": "D_seq_confirmed_internal_stop",
            "detail": f"int_stops={feat['n_int_stops']};cds_stop_aa={first_stop};pseudo={feat['is_pseudo']}",
            "near_edge_or_gap": False, "lesion_type": "internal_stop",
            "lesion_source": "pgap_cds_internal_stop", "lesion_q_aa": first_stop,
        }
    if (not feat["len_mod3"]) or (feat["n_parts"] > 1 and feat["is_pseudo"]):
        return {
            "state": "D", "subcode": "D_seq_confirmed_frameshift",
            "detail": f"len_mod3={feat['len_mod3']};parts={feat['n_parts']};pseudo={feat['is_pseudo']}",
            "near_edge_or_gap": False, "lesion_type": "frameshift",
            "lesion_source": "pgap_cds_frameshift_no_qcoord", "lesion_q_aa": None,
        }
    if (not feat["has_start"]) or (not feat["has_term_stop"]):
        return {
            "state": "D", "subcode": "D_seq_confirmed_missing_start_stop",
            "detail": f"start={feat['has_start']};stop={feat['has_term_stop']};internal_partial={feat.get('is_internal_partial', False)}",
            "near_edge_or_gap": False, "lesion_type": "missing_start_stop",
            "lesion_source": "missing_start_stop_no_qcoord", "lesion_q_aa": None,
        }

    # 5. PGAP pseudo annotation WITHOUT sequence-confirmed disruption -> U_annotation_only_pseudo
    if feat["is_pseudo"]:
        return {
            "state": "U", "subcode": "U_annotation_only_pseudo",
            "detail": f"len_ratio={len_ratio:.3f};len_mod3={feat['len_mod3']};parts={feat['n_parts']};note={feat['note'][:60]}",
            "near_edge_or_gap": False, "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
        }

    # 6. Intact ORF with length ratio outside 0.85..1.35 -> U_length_uncertain
    return {
        "state": "U", "subcode": "U_length_uncertain",
        "detail": f"len_ratio={len_ratio:.3f};len_aa={feat['len_aa']};med={med_len_aa:.1f}",
        "near_edge_or_gap": False, "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
    }


def classify_hsp_cluster_v9_2(locus_hsps, ctg: str, ctg_seq: str, n_runs_by_ctg: dict, contig_feats: dict, med_len: float):
    """
    Unified v9.2 sequence-first classification of one tblastn HSP cluster (same contig & strand).
    Fixes BOTH v9.1 bugs:
      - Branch 2A (overlapping intact PGAP CDS) now enforces `(not frameshift_split) and (not has_internal_stop_hsp)`
        symmetrically with Branch 2B; direct contradiction returns `U_conflicting_cds_vs_alignment` (NEVER `I` with `fixed_fs=True`!).
      - Internal truncated PGAP pseudogenes (`partial in the middle of a contig`) do NOT trigger `U_gap_or_edge`.
    """
    top = locus_hsps[0]
    top_strand = "+" if top["sstart"] <= top["send"] else "-"
    loc_a = min(min(h["sstart"], h["send"]) for h in locus_hsps)
    loc_b = max(max(h["sstart"], h["send"]) for h in locus_hsps)
    dist_end = min(loc_a - 1, len(ctg_seq) - loc_b) if ctg_seq else 0
    dist_n20 = min_dist_to_n_runs(loc_a, loc_b, n_runs_by_ctg.get(ctg, []))
    loc_dna = ctg_seq[loc_a - 1 : loc_b] if ctg_seq else ""
    has_internal_n = ("N" in loc_dna) or any(ch not in "ACGT" for ch in loc_dna)
    near_edge_or_gap = (dist_end <= 200) or (dist_n20 <= 250)

    q_cov_pos = set()
    for h in locus_hsps:
        q_cov_pos.update(range(h["qstart"], h["qend"] + 1))
    union_qcov = len(q_cov_pos) / float(top["qlen"]) if top["qlen"] > 0 else 0.0

    # Overlapping same-strand PGAP features (empty dict for strictly FASTA-only mode!)
    ov_feats = []
    for ft in contig_feats.get(ctg, []):
        if ft["strand"] != top_strand:
            continue
        ov = min(ft["end"], loc_b) - max(ft["start"], loc_a) + 1
        if ov > 0 and ov >= 0.40 * (loc_b - loc_a + 1):
            ov_feats.append((ov, ft))
    ov_feats.sort(key=lambda x: -x[0])

    stop_positions = extract_internal_stop_q_positions(locus_hsps)
    has_internal_stop_hsp = len(stop_positions) > 0
    fs_info = check_hsp_frameshift(locus_hsps, top_strand)
    frameshift_split = fs_info["is_frameshift"]
    old_buggy_fs = fs_info["old_buggy_frameshift"]

    coords_str = f"{ctg}:{loc_a}-{loc_b}({top_strand})"
    base_meta = {
        "coords": coords_str,
        "near_edge_or_gap": near_edge_or_gap,
        "pident": round(top["pident"], 2),
        "qcov": round(union_qcov, 4),
        "n_hsps": len(locus_hsps),
        "old_buggy_fs": old_buggy_fs,
        "fixed_fs": frameshift_split,
        "has_internal_stop_hsp": has_internal_stop_hsp,
        "lesion_type": "",
        "lesion_source": "",
        "lesion_q_aa": None,
        "fs_hsp_query_overlap": fs_info["fs_hsp_query_overlap"],
        "fs_hsp_subj_overlap": fs_info["fs_hsp_subj_overlap"],
        "fs_gap_sig": fs_info["fs_gap_sig"],
    }

    # 1. Internal N or true edge/gap PGAP partial (excluding 'middle of a contig') -> U_gap_or_edge
    if has_internal_n or (ov_feats and ov_feats[0][1]["is_partial"]):
        return {**base_meta, "state": "U", "subcode": "U_gap_or_edge", "near_edge_or_gap": True,
                "detail": f"dist_end={dist_end};dist_n20={dist_n20};intN={has_internal_n};qcov={union_qcov:.2f}"}

    # 2A. Intact overlapping PGAP CDS (symmetric alignment guard with 2B!)
    if ov_feats:
        best_ft = ov_feats[0][1]
        ann = evaluate_annotated_copy_v9_2(best_ft, med_len)
        if ann["state"] == "I" and union_qcov >= 0.85 and top["pident"] >= 60.0:
            if (not frameshift_split) and (not has_internal_stop_hsp):
                return {**base_meta, "state": "I", "subcode": "I_annotated_overlap_intact",
                        "near_edge_or_gap": ann["near_edge_or_gap"] or near_edge_or_gap,
                        "detail": f"lt={best_ft['locus_tag']};pident={top['pident']:.1f};qcov={union_qcov:.2f};near_edge={near_edge_or_gap}"}
            # Direct contradiction: intact non-pseudo PGAP CDS overlaps a frameshifted/stop-bearing tblastn hit!
            c_ltype = "frameshift" if frameshift_split else "internal_stop"
            c_lsrc = "tblastn_frameshift_midpoint" if frameshift_split else "tblastn_internal_stop"
            c_lqaa = fs_info["lesion_q_aa"] if frameshift_split else stop_positions[0]
            return {**base_meta, "state": "U", "subcode": "U_conflicting_cds_vs_alignment",
                    "near_edge_or_gap": ann["near_edge_or_gap"] or near_edge_or_gap,
                    "lesion_type": c_ltype, "lesion_source": c_lsrc, "lesion_q_aa": c_lqaa,
                    "detail": f"intact_pgap_cds={best_ft['locus_tag']};conflicts_with={c_ltype};pident={top['pident']:.1f};qcov={union_qcov:.2f};{fs_info['detail_str']}"}

    # 2B. Intact unannotated 0-N Table-11 ORF (symmetric with 2A!)
    orf = extract_best_orf_around_hit(ctg_seq, top["sstart"], top["send"], med_len)
    if (orf is not None) and (0.85 <= orf["len_ratio"] <= 1.35) and (not frameshift_split) and (not has_internal_stop_hsp) and union_qcov >= 0.85 and top["pident"] >= 60.0:
        orf_dist_end = min(orf["orf_start"] - 1, len(ctg_seq) - orf["orf_end"])
        orf_dist_n20 = min_dist_to_n_runs(orf["orf_start"], orf["orf_end"], n_runs_by_ctg.get(ctg, []))
        orf_near_edge = (orf_dist_end <= 200) or (orf_dist_n20 <= 250)
        orf_coords = f"{ctg}:{orf['orf_start']}-{orf['orf_end']}({orf['strand']})"
        if ov_feats and ov_feats[0][1]["is_pseudo"]:
            nt = ov_feats[0][1]["note"]
            return {**base_meta, "coords": orf_coords, "state": "U", "subcode": "U_conflicting_annotation",
                    "near_edge_or_gap": orf_near_edge,
                    "detail": f"orf_ok_but_pgap_pseudo={ov_feats[0][1]['locus_tag']};note={nt[:60]}"}
        return {**base_meta, "coords": orf_coords, "state": "I", "subcode": "I_unannotated_orf_intact",
                "near_edge_or_gap": orf_near_edge,
                "detail": f"pident={top['pident']:.1f};qcov={union_qcov:.2f};ratio={orf['len_ratio']:.2f};near_edge={orf_near_edge}"}

    # 3. Non-intact locus near contig edge or N-gap -> U_gap_or_edge (NEVER D!)
    if near_edge_or_gap:
        return {**base_meta, "state": "U", "subcode": "U_gap_or_edge", "near_edge_or_gap": True,
                "detail": f"dist_end={dist_end};dist_n20={dist_n20};intN={has_internal_n};qcov={union_qcov:.2f}"}

    # 4. Away from edges/gaps: SEQUENCE-CONFIRMED disruption ONLY!
    if union_qcov >= 0.50 and top["pident"] >= 60.0:
        if frameshift_split:
            return {**base_meta, "state": "D", "subcode": "D_seq_confirmed_frameshift",
                    "lesion_type": "frameshift", "lesion_source": "tblastn_frameshift_midpoint",
                    "lesion_q_aa": fs_info["lesion_q_aa"],
                    "detail": f"pident={top['pident']:.1f};qcov={union_qcov:.2f};hsps={len(locus_hsps)};{fs_info['detail_str']}"}
        if has_internal_stop_hsp:
            first_stop = stop_positions[0]
            return {**base_meta, "state": "D", "subcode": "D_seq_confirmed_internal_stop",
                    "lesion_type": "internal_stop", "lesion_source": "tblastn_internal_stop",
                    "lesion_q_aa": first_stop,
                    "detail": f"pident={top['pident']:.1f};qcov={union_qcov:.2f};stop_q_aa={first_stop}"}
        if ov_feats:
            best_ft = ov_feats[0][1]
            ann = evaluate_annotated_copy_v9_2(best_ft, med_len)
            return {**base_meta, "state": ann["state"], "subcode": ann["subcode"],
                    "lesion_type": ann["lesion_type"], "lesion_source": ann["lesion_source"],
                    "lesion_q_aa": ann["lesion_q_aa"],
                    "detail": f"lt={best_ft['locus_tag']};{ann['detail']}"}
        if orf is None:
            return {**base_meta, "state": "D", "subcode": "D_seq_confirmed_missing_start_stop",
                    "lesion_type": "missing_start_stop", "lesion_source": "missing_start_stop_no_qcoord",
                    "lesion_q_aa": None,
                    "detail": f"pident={top['pident']:.1f};qcov={union_qcov:.2f};no_intact_orf"}
        return {**base_meta, "state": "U", "subcode": "U_length_uncertain",
                "detail": f"pident={top['pident']:.1f};qcov={union_qcov:.2f};ratio={orf['len_ratio']:.2f}"}

    # 5. Low coverage (<50% qcov) or low identity (<60%): NEVER call D from annotation notes!
    if ov_feats and ov_feats[0][1]["is_pseudo"]:
        best_ft = ov_feats[0][1]
        return {**base_meta, "state": "U", "subcode": "U_annotation_only_pseudo",
                "detail": f"low_cov_or_id;pident={top['pident']:.1f};qcov={union_qcov:.2f};lt={best_ft['locus_tag']};note={best_ft['note'][:50]}"}
    return {**base_meta, "state": "U", "subcode": "U_partial_or_low_coverage",
            "detail": f"pident={top['pident']:.1f};qcov={union_qcov:.2f}"}


def cluster_hsps_into_loci(hs):
    """Group tblastn HSPs into distinct chromosomal loci (within 300 bp on same contig & strand)."""
    hs_sorted = sorted(hs, key=lambda h: (-h["bitscore"], h["evalue"], h["sseqid"], h["sstart"]))
    loci = []
    used = set()
    for i, top in enumerate(hs_sorted):
        if i in used:
            continue
        used.add(i)
        ctg = top["sseqid"]
        st = "+" if top["sstart"] <= top["send"] else "-"
        ta, tb = min(top["sstart"], top["send"]), max(top["sstart"], top["send"])
        grp = [top]
        for j, h in enumerate(hs_sorted):
            if j in used or h["sseqid"] != ctg:
                continue
            hst = "+" if h["sstart"] <= h["send"] else "-"
            if hst != st:
                continue
            ha, hb = min(h["sstart"], h["send"]), max(h["sstart"], h["send"])
            gap_s = max(0, max(ha, ta) - min(hb, tb))
            q_ov = max(0, min(h["qend"], top["qend"]) - max(h["qstart"], top["qstart"]) + 1)
            if gap_s <= 300 and q_ov <= 15 and h["length"] >= 15 and h["pident"] >= 60.0 and h["evalue"] <= 1e-4:
                grp.append(h)
                used.add(j)
                ta, tb = min(ta, ha), max(tb, hb)
        loci.append((ctg, st, ta, tb, grp))
    return loci


def classify_assembly_locus_seq_only(hlist, contigs: dict, n_runs_by_ctg: dict, med_len: float, rep_prot: str):
    """
    Strictly symmetric FASTA-only sequence classifier (ZERO GFF3 annotations, ZERO synteny flanks).
    Applies the EXACT SAME top-bitscore locus selection and sequence rules to BOTH target and comparator
    assemblies, guaranteeing 0 role disagreements on any identical (species, family, assembly).
    """
    if not hlist:
        if len(rep_prot.rstrip("*")) < 35:
            rp = rep_prot.rstrip("*")
            for ctg in sorted(contigs.keys()):
                cseq = contigs[ctg]
                for strand in ("+", "-"):
                    sdna = cseq if strand == "+" else revcomp(cseq)
                    for fr in range(3):
                        sub_d = sdna[fr:]
                        aa = translate_t11(sub_d)
                        idx = aa.find(rp)
                        if idx >= 0:
                            start_cod = sub_d[3 * idx : 3 * idx + 3]
                            stop_pos = aa.find("*", idx)
                            if start_cod in TABLE11_STARTS and stop_pos >= 0:
                                orf_aa = stop_pos - idx
                                if 0.85 <= (orf_aa / med_len if med_len else 1.0) <= 1.35:
                                    s_off = fr + 3 * idx
                                    e_off = fr + 3 * (stop_pos + 1)
                                    orf_dna = sdna[s_off:e_off]
                                    if any(ch not in "ACGT" for ch in orf_dna):
                                        continue
                                    clen = len(cseq)
                                    if strand == "+":
                                        g_start, g_end = s_off + 1, e_off
                                    else:
                                        g_start, g_end = clen - e_off + 1, clen - s_off
                                    return {
                                        "state": "I", "subcode": "I_short_peptide_6frame_exact",
                                        "coords": f"{ctg}:{g_start}-{g_end}({strand})",
                                        "detail": f"short_peptide_exact;len_aa={orf_aa};0N=True",
                                        "near_edge_or_gap": (min(g_start - 1, clen - g_end) <= 200),
                                        "pident": 100.0, "qcov": 1.0, "n_hsps": 0,
                                        "old_buggy_fs": False, "fixed_fs": False, "has_internal_stop_hsp": False,
                                        "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
                                        "fs_hsp_query_overlap": False, "fs_hsp_subj_overlap": False, "fs_gap_sig": "",
                                    }
        return {
            "state": "U", "subcode": "U_no_tblastn_hit",
            "coords": "NA", "detail": "no_hit_e1e5", "near_edge_or_gap": False,
            "pident": 0.0, "qcov": 0.0, "n_hsps": 0,
            "old_buggy_fs": False, "fixed_fs": False, "has_internal_stop_hsp": False,
            "lesion_type": "", "lesion_source": "", "lesion_q_aa": None,
            "fs_hsp_query_overlap": False, "fs_hsp_subj_overlap": False, "fs_gap_sig": "",
        }

    loci = cluster_hsps_into_loci(hlist)
    ctg, st, ta, tb, grp = loci[0]
    return classify_hsp_cluster_v9_2(grp, ctg, contigs.get(ctg, ""), n_runs_by_ctg, {}, med_len)


def compute_anchor_tier(ctg: str, loc_a: int, loc_b: int, flank_coords: list, window_bp: int = 50000):
    """
    Classify exact synteny anchoring tier of locus (ctg, loc_a..loc_b) against graph-neighbor flank_coords:
      - both_flanks_bracketing: >=1 neighbor upstream AND >=1 downstream within window_bp on same contig
      - two_plus_flanks_50kb:   >=2 neighbors within window_bp on same contig (same side / overlapping)
      - one_flank_50kb:         exactly 1 neighbor within window_bp on same contig
      - no_flank_unanchored:    0 neighbors within window_bp on same contig
    """
    same_ctg_in_win = []
    has_up = False
    has_down = False
    min_d = 10**9
    for (fctg, fs, fe, _) in flank_coords:
        if fctg != ctg:
            continue
        d = max(0, max(loc_a, fs) - min(loc_b, fe))
        if d < min_d:
            min_d = d
        if d <= window_bp:
            same_ctg_in_win.append((fs, fe, d))
            mid_f = 0.5 * (fs + fe)
            mid_l = 0.5 * (loc_a + loc_b)
            if mid_f < mid_l:
                has_up = True
            elif mid_f > mid_l:
                has_down = True
    n_w = len(same_ctg_in_win)
    if n_w >= 2 and has_up and has_down:
        return "both_flanks_bracketing", min_d, n_w
    if n_w >= 2:
        return "two_plus_flanks_50kb", min_d, n_w
    if n_w == 1:
        return "one_flank_50kb", min_d, n_w
    return "no_flank_unanchored", min_d, 0


def scan_short_peptide_6frame(ctg: str, ctg_seq: str, span_a: int, span_b: int, rep_prot: str, med_len: float):
    """Exact 6-frame Table-11 ORF scan inside a 0-N bracketing intergenic span (<= 20 kb) for short peptides (<35 aa)."""
    rp = rep_prot.rstrip("*")
    if len(rp) >= 35 or (span_b - span_a) > 20000 or not ctg_seq:
        return None
    pad_a = max(0, span_a - 150)
    pad_b = min(len(ctg_seq), span_b + 150)
    win_dna = ctg_seq[pad_a:pad_b]
    if any(ch not in "ACGT" for ch in win_dna):
        return None
    wlen = len(win_dna)
    for strand in ("+", "-"):
        sdna = win_dna if strand == "+" else revcomp(win_dna)
        for fr in range(3):
            sub_dna = sdna[fr:]
            n_cod = len(sub_dna) // 3
            aa = "".join(CODON_T11.get(sub_dna[3 * i : 3 * i + 3], "X") for i in range(n_cod))
            idx = aa.find(rp)
            if idx < 0:
                continue
            start_cod = sub_dna[3 * idx : 3 * idx + 3]
            stop_pos = aa.find("*", idx)
            if start_cod in TABLE11_STARTS and stop_pos >= 0:
                orf_aa_len = stop_pos - idx
                lr = orf_aa_len / med_len if med_len > 0 else 1.0
                if 0.85 <= lr <= 1.35:
                    s_off = fr + 3 * idx
                    e_off = fr + 3 * (stop_pos + 1)
                    if strand == "+":
                        g_start = pad_a + s_off + 1
                        g_end = pad_a + e_off
                    else:
                        g_start = pad_a + (wlen - e_off) + 1
                        g_end = pad_a + (wlen - s_off)
                    orf_dna = ctg_seq[g_start - 1 : g_end]
                    if any(ch not in "ACGT" for ch in orf_dna):
                        continue
                    return {
                        "state": "I",
                        "subcode": "I_short_peptide_6frame_exact",
                        "coords": f"{ctg}:{g_start}-{g_end}({strand})",
                        "detail": f"short_peptide_6frame_exact;len_aa={orf_aa_len};span={span_b - span_a};0N=True",
                        "near_edge_or_gap": (min(g_start - 1, len(ctg_seq) - g_end) <= 200),
                    }
    return None
