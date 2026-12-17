#!/usr/bin/env python3
"""Archived same-strain comparison analysis. The offline tests import the original aggregation functions. Local upstream paths are withheld."""
import collections
import csv as _csv
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import panvis_v9_2_classifier as clf

PROJ = "__PROJECT_ROOT__"
RES = os.path.join(PROJ, "PanVis_v9_2_work", "02_results")
DES = os.path.join(PROJ, "PanVis_v9_2_work", "01_design")
EXT_DIR = os.path.join(PROJ, "PanVis_v9_2_work", "03_reproduce", "external_assemblies")
V91_EXT_CACHE = os.path.join(PROJ, "PanVis_v9_1_work", "03_reproduce", "external_assemblies")
WSL_BASE = "__INPUT_DIRECTORY__"
PANAROO_BIN = "__ENVIRONMENT__/bin"
MAKEBLASTDB = os.path.join(PANAROO_BIN, "makeblastdb")
TBLASTN = os.path.join(PANAROO_BIN, "tblastn")

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
HEADERS = {"User-Agent": "PanVis-v9.2-VerifiedAudit/1.0"}

VERIFIED_STRAIN_EQUIVALENCES = {
    "Vibrio_natriegens": [
        {
            "canonical": "ATCC_14048_TYPE",
            "aliases": {"ATCC14048", "DSM759", "NBRC15636", "NBRC15636T", "CCUG70547", "CCUG4980",
                        "CIP103193", "CECT526", "LMG10935", "BCRC10805", "PAYNE111", "BAUMANN111"},
            "provenance": "BacDive:17265; CCUG 70547; ATCC 14048 = DSM 759 = NBRC 15636 (Baumann 111; excludes CCUG 16374 = ATCC 33898 & Vmax)",
        },
        {
            "canonical": "CCUG_16374",
            "aliases": {"CCUG16374", "ATCC33898", "BAUMANN109"},
            "provenance": "CCUG 16374 = ATCC 33898 = Baumann 109 (distinct from type strain ATCC 14048)",
        },
    ],
    "Pseudomonas_E_putida": [
        {
            "canonical": "ATCC_12633_TYPE",
            "aliases": {"ATCC12633", "DSM291", "DSM50202", "NBRC14164", "NCTC10936", "NCIMB9494",
                        "LMG2257", "CIP52191", "CECT324", "JCM13063", "IAM1236", "CCUG12690"},
            "provenance": "ATCC 12633 = DSM 291 = NBRC 14164 = NCTC 10936 = LMG 2257 (Stanier 90 type strain)",
        },
        {"canonical": "KT2440", "aliases": {"KT2440", "DSM6125", "ATCC47054"}, "provenance": "DSMZ/ATCC: P. putida KT2440"},
        {"canonical": "F1", "aliases": {"F1", "ATCC700007"}, "provenance": "ATCC 700007 = P. putida F1"},
        {"canonical": "S12", "aliases": {"S12", "ATCC700801"}, "provenance": "ATCC 700801 = P. putida S12"},
    ],
    "Burkholderia_thailandensis": [
        {
            "canonical": "E264_TYPE",
            "aliases": {"E264", "ATCC700388", "DSM13276", "CIP106301", "LMG20219", "JCM21562", "NCTC13175", "CCUG48851"},
            "provenance": "DSMZ/ATCC: B. thailandensis E264 = ATCC 700388 = DSM 13276 = CCUG 48851",
        },
    ],
    "Corynebacterium_glutamicum": [
        {
            "canonical": "ATCC_13032_TYPE",
            "aliases": {"ATCC13032", "DSM20300", "NBRC12168", "JCM1318", "NCTC10299", "CIP102076", "LMG3730", "NCIMB10025", "BCRC11384"},
            "provenance": "BacDive/DSMZ/ATCC: C. glutamicum ATCC 13032 = DSM 20300 = NBRC 12168 (type strain 534)",
        },
        {
            "canonical": "ATCC_14067",
            "aliases": {"ATCC14067", "DSM20411"},
            "provenance": "BacDive/DSMZ/ATCC: C. glutamicum ATCC 14067 = DSM 20411",
        },
        {
            "canonical": "ATCC_13869",
            "aliases": {"ATCC13869", "DSM1412", "NBRC12169"},
            "provenance": "DSMZ/NBRC: C. glutamicum ATCC 13869 = DSM 1412 (excludes B253)",
        },
    ],
}

SPECIES_QUERY_TERMS = {
    "Vibrio_natriegens": "txid691[Organism:exp]",
    "Pseudomonas_E_putida": "txid303[Organism:exp]",
    "Burkholderia_thailandensis": "txid57975[Organism:exp]",
    "Corynebacterium_glutamicum": "txid1718[Organism:exp]",
}

CENSUS4 = [
    "Vibrio_natriegens",
    "Pseudomonas_E_putida",
    "Burkholderia_thailandensis",
    "Corynebacterium_glutamicum",
]


def normalize_strain_tokens(raw_str: str):
    if not raw_str or str(raw_str).strip().lower() in ("", "na", "nan", "missing", "not applicable", "unknown", "none"):
        return []
    parts = re.split(r"[=;/,|()]+", str(raw_str))
    toks = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        p = re.sub(r"^(strain|isolate|substr\.?|subsp\.?)\s+", "", p, flags=re.I).strip()
        norm = re.sub(r"[^A-Z0-9]", "", p.upper())
        if len(norm) >= 2 and norm not in ("NA", "SP", "TYPE", "WILDTYPE", "WT", "ISOLATE", "STRAIN"):
            toks.append(norm)
    return list(dict.fromkeys(toks))


def canonical_strain_key(sp: str, raw_strain: str):
    raw_u = str(raw_strain or "").upper()
    toks = normalize_strain_tokens(raw_strain)
    if not toks:
        return None, "missing_strain", ""
    if any(k in raw_u for k in ("VMAX", "DELTA", "MUTANT", "KNOCKOUT", "ENGINEERED", "DEL-")):
        return f"EXACT::{toks[0]}", "exact_engineered_isolated", "Isolated engineered/mutant strain string"
    for entry in VERIFIED_STRAIN_EQUIVALENCES.get(sp, []):
        if any(t in entry["aliases"] for t in toks):
            return f"VERIFIED_CC::{entry['canonical']}", "verified_culture_collection", entry["provenance"]
    primary = toks[0]
    if len(primary) < 3:
        return None, "too_short_strain", ""
    return f"EXACT::{primary}", "exact_strain_id", f"Exact NCBI strain identifier match ({raw_strain})"


def http_get(url, as_json=True, retries=3):
    for attempt in range(retries):
        try:
            time.sleep(0.36)
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
                return json.loads(txt) if as_json else txt
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def esearch_ids(db, term, retmax=5000):
    params = urllib.parse.urlencode({"db": db, "term": term, "retmax": retmax, "retmode": "json"})
    data = http_get(f"{EUTILS}/esearch.fcgi?{params}", as_json=True)
    return data.get("esearchresult", {}).get("idlist", [])


def esummary_assembly_batch(uid_list):
    out = []
    for i in range(0, len(uid_list), 80):
        chunk = uid_list[i : i + 80]
        params = urllib.parse.urlencode({"db": "assembly", "id": ",".join(chunk), "retmode": "json"})
        data = http_get(f"{EUTILS}/esummary.fcgi?{params}", as_json=True)
        res = data.get("result", {})
        for uid in chunk:
            doc = res.get(str(uid))
            if not isinstance(doc, dict):
                continue
            acc = doc.get("assemblyaccession", "")
            if not acc:
                continue
            strain = ""
            for bs in doc.get("biosource", {}).get("infraspecieslist", []):
                if bs.get("sub_type", "").lower() in ("strain", "isolate"):
                    strain = bs.get("sub_value", "")
                    break
            if not strain:
                strain = doc.get("biosource", {}).get("isolate", "")
            bp_list = [p.get("bioprojectaccn", "") for p in doc.get("gb_bioprojects", []) if p.get("bioprojectaccn")]
            if not bp_list:
                bp_list = [p.get("bioprojectaccn", "") for p in doc.get("rs_bioprojects", []) if p.get("bioprojectaccn")]
            ftp_path = doc.get("ftppath_refseq", "") or doc.get("ftppath_genbank", "")
            out.append({
                "uid": str(uid), "accession": acc, "acc_core": acc.split(".")[0],
                "paired_acc": doc.get("synonym", {}).get("genbank", "") if acc.startswith("GCF_") else doc.get("synonym", {}).get("refseq", ""),
                "assembly_name": doc.get("assemblyname", ""), "assembly_status": doc.get("assemblystatus", ""),
                "strain": strain, "biosample": doc.get("biosampleaccn", ""),
                "bioproject": ";".join(sorted(set(bp_list))),
                "submitter": doc.get("submitterorganization", ""),
                "release_date": doc.get("seqreleasedate", ""),
                "ftp_path": ftp_path,
                "excl_refseq": ";".join(doc.get("exclfromrefseq", []) or []),
            })
    return out


def fetch_all_sra_runs_for_biosample(biosample_acc: str, cache: dict):
    if not biosample_acc:
        return {"runs": [], "n_runs": 0, "status": "missing_biosample"}
    if biosample_acc in cache:
        return cache[biosample_acc]
    try:
        uids = esearch_ids("sra", f"{biosample_acc}[BioSample]", retmax=2000)
        if not uids:
            res = {"runs": [], "n_runs": 0, "status": "ok_no_runs_linked"}
            cache[biosample_acc] = res
            return res
        runs = set()
        for i in range(0, len(uids), 80):
            chunk = uids[i : i + 80]
            params = urllib.parse.urlencode({"db": "sra", "id": ",".join(chunk), "retmode": "json"})
            data = http_get(f"{EUTILS}/esummary.fcgi?{params}", as_json=True)
            rdict = data.get("result", {})
            for uid in chunk:
                doc = rdict.get(str(uid), {})
                for m in re.finditer(r'acc="([SED]RR\d+)"', str(doc.get("runs", ""))):
                    runs.add(m.group(1))
        s_runs = sorted(runs)
        res = {"runs": s_runs, "n_runs": len(s_runs), "status": "ok_runs_found" if s_runs else "ok_no_runs_linked"}
        cache[biosample_acc] = res
        return res
    except Exception as e:
        res = {"runs": [], "n_runs": 0, "status": f"api_error:{type(e).__name__}"}
        cache[biosample_acc] = res
        return res


def download_or_reuse_fasta(acc: str, ftp_path: str):
    os.makedirs(EXT_DIR, exist_ok=True)
    local_p = os.path.join(EXT_DIR, f"{acc}_genomic.fna.gz")
    v91_p = os.path.join(V91_EXT_CACHE, f"{acc}_genomic.fna.gz")
    if not os.path.exists(local_p) and os.path.exists(v91_p):
        shutil.copy2(v91_p, local_p)
    if not os.path.exists(local_p):
        if not ftp_path:
            raise RuntimeError(f"No FTP path for {acc}")
        https_base = ftp_path.replace("ftp://", "https://")
        bname = os.path.basename(https_base.rstrip("/"))
        url = f"{https_base}/{bname}_genomic.fna.gz"
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=120) as resp, open(local_p, "wb") as out:
            shutil.copyfileobj(resp, out)
    h = hashlib.sha256()
    with open(local_p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return local_p, h.hexdigest()


def verify_loci_seq_only_contigs(contigs: dict, queries: list):
    """
    Strictly symmetric FASTA-only tblastn + `clf.classify_assembly_locus_seq_only` evaluation.
    Identical code path used for BOTH target assemblies and comparator assemblies!
    """
    n_runs_by_ctg = {ctg: clf.find_n_runs(s, 20) for ctg, s in contigs.items()}
    td = tempfile.mkdtemp(prefix="v92_seqonly_")
    try:
        fa_p = os.path.join(td, "asm.fa")
        q_p = os.path.join(td, "q.faa")
        out_p = os.path.join(td, "blast.tsv")
        with open(fa_p, "w") as f:
            for ctg in sorted(contigs.keys()):
                f.write(f">{ctg}\n{contigs[ctg]}\n")
        with open(q_p, "w") as f:
            for q in queries:
                f.write(f">{q['qkey']}\n{q['rep_prot']}\n")

        subprocess.run([MAKEBLASTDB, "-in", fa_p, "-dbtype", "nucl", "-out", fa_p],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run([
            TBLASTN, "-query", q_p, "-db", fa_p,
            "-evalue", "1e-5", "-max_target_seqs", "15",
            "-seg", "yes", "-soft_masking", "true", "-db_gencode", "11",
            "-outfmt", "6 qseqid sseqid pident length qlen qstart qend sstart send evalue bitscore sframe qseq sseq"
        ], stdout=open(out_p, "w"), stderr=subprocess.DEVNULL, check=True)

        hits = collections.defaultdict(list)
        with open(out_p) as f:
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) < 14:
                    continue
                hits[p[0]].append({
                    "sseqid": p[1], "pident": float(p[2]), "length": int(p[3]),
                    "qlen": int(p[4]), "qstart": int(p[5]), "qend": int(p[6]),
                    "sstart": int(p[7]), "send": int(p[8]),
                    "evalue": float(p[9]), "bitscore": float(p[10]),
                    "sframe": int(p[11]), "qseq": p[12], "sseq": p[13],
                })

        out = {}
        for q in queries:
            qk = q["qkey"]
            out[qk] = clf.classify_assembly_locus_seq_only(
                hits.get(qk, []), contigs, n_runs_by_ctg, q["med_len_aa"], q["rep_prot"]
            )
        return out
    finally:
        shutil.rmtree(td, ignore_errors=True)


def evaluate_coord_match(st_a, lt_a, lsrc_a, qa_a, st_b, lt_b, lsrc_b, qa_b):
    """Separate query-coordinate evaluability, exact (delta=0) match, and near (1..5 aa) match."""
    eval_a = (lsrc_a in ("tblastn_internal_stop", "tblastn_frameshift_midpoint")) and (qa_a is not None) and (not pd.isna(qa_a))
    eval_b = (lsrc_b in ("tblastn_internal_stop", "tblastn_frameshift_midpoint")) and (qa_b is not None) and (not pd.isna(qa_b))
    both_d = (st_a == "D") and (st_b == "D")
    if not both_d:
        return eval_a, False, False, np.nan, "not_both_D"
    if not (eval_a and eval_b):
        return eval_a, False, False, np.nan, f"coord_not_evaluable_{lsrc_a}_vs_{lsrc_b}"
    if lt_a != lt_b:
        return eval_a, False, False, np.nan, f"different_subtype_{lt_a}_vs_{lt_b}"
    delta = abs(int(qa_a) - int(qa_b))
    if delta == 0:
        return True, True, False, 0, f"exact_{lt_a}_delta0"
    if delta <= 5:
        return True, False, True, delta, f"near_{lt_a}_delta{delta}"
    return True, False, False, delta, f"different_coord_{lt_a}_delta{delta}"


def canonical_dedup_stratum(df_s: pd.DataFrame, state_col_ext="ext_state", exact_col="seq_exact_coord_match"):
    """
    Order-invariant canonical aggregation to unique undirected (species, src_cid, unordered_pair).
    MUST be called AFTER filtering df_s to the stratum of interest!
    Returns summary dict that is mathematically invariant to input row order.
    """
    if len(df_s) == 0:
        return {
            "n_directed": 0, "n_pair_families": 0, "n_families": 0, "n_lineage_families": 0,
            "n_lineages": 0, "n_directions": 0, "n_unordered_pairs": 0,
            "dir_ext_I": 0, "dir_ext_D": 0, "dir_ext_U": 0, "dir_exact_match": 0,
            "pf_any_D": 0, "pf_both_D": 0, "pf_all_I": 0, "pf_any_U": 0,
            "pf_discordant_bidir": 0, "pf_exact_any": 0,
            "d_families": 0,
        }
    g = df_s.groupby(["species", "src_cid", "unordered_pair"], sort=True)
    pf_any_d = pf_both_d = pf_all_i = pf_any_u = pf_disc = pf_ex_any = 0
    for _, grp in g:
        sts = set(grp[state_col_ext].tolist())
        if len(grp) >= 2 and len(sts) > 1:
            pf_disc += 1
        if "D" in sts:
            pf_any_d += 1
        if sts == {"D"}:
            pf_both_d += 1
        if sts == {"I"}:
            pf_all_i += 1
        if "U" in sts:
            pf_any_u += 1
        if grp[exact_col].any():
            pf_ex_any += 1
    d_sub = df_s[df_s[state_col_ext] == "D"]
    return {
        "n_directed": int(len(df_s)),
        "n_pair_families": int(g.ngroups),
        "n_families": int(df_s[["species", "src_cid"]].drop_duplicates().shape[0]),
        "n_lineage_families": int(df_s[["species", "canonical_lineage", "src_cid"]].drop_duplicates().shape[0]),
        "n_lineages": int(df_s[["species", "canonical_lineage"]].drop_duplicates().shape[0]),
        "n_directions": int(df_s[["species", "target_acc", "ext_acc"]].drop_duplicates().shape[0]),
        "n_unordered_pairs": int(df_s[["species", "unordered_pair"]].drop_duplicates().shape[0]),
        "dir_ext_I": int((df_s[state_col_ext] == "I").sum()),
        "dir_ext_D": int((df_s[state_col_ext] == "D").sum()),
        "dir_ext_U": int((df_s[state_col_ext] == "U").sum()),
        "dir_exact_match": int(df_s[exact_col].sum()),
        "pf_any_D": int(pf_any_d),
        "pf_both_D": int(pf_both_d),
        "pf_all_I": int(pf_all_i),
        "pf_any_U": int(pf_any_u),
        "pf_discordant_bidir": int(pf_disc),
        "pf_exact_any": int(pf_ex_any),
        "d_families": int(d_sub[["species", "src_cid"]].drop_duplicates().shape[0]),
    }


def main():
    os.makedirs(RES, exist_ok=True)
    os.makedirs(DES, exist_ok=True)
    os.makedirs(EXT_DIR, exist_ok=True)

    prov_rows = []
    for sp, entries in VERIFIED_STRAIN_EQUIVALENCES.items():
        for e in entries:
            prov_rows.append({
                "species": sp, "canonical_lineage": e["canonical"],
                "verified_aliases": ";".join(sorted(e["aliases"])),
                "provenance_source": e["provenance"],
            })
    pd.DataFrame(prov_rows).to_csv(os.path.join(DES, "verified_strain_equivalences.csv"), index=False)

    df_fam = pd.read_csv(os.path.join(RES, "v9_2_syntenic_idu_families_census4.csv.gz"))
    df_cell = pd.read_csv(os.path.join(RES, "v9_2_syntenic_idu_cells_census4.csv.gz"))
    tdf = pd.read_csv(os.path.join(PROJ, "results", "v7_ncbi_636_sequencing_tech.csv"))
    tech_map = dict(zip(tdf["accession"], tdf["tech_category"]))

    # Map (species, src_cid) -> set of off_missing_accs and off_n_missing!
    fam_off_missing = {}
    fam_info = {}
    for _, r in df_fam.iterrows():
        k = (r["species"], r["src_cid"])
        mset = set(str(r["off_missing_accs"]).split(";")) if (pd.notna(r["off_missing_accs"]) and str(r["off_missing_accs"]).strip()) else set()
        fam_off_missing[k] = mset
        fam_info[k] = {
            "off_n_missing": int(r["off_n_missing"]),
            "N_genomes": int(r["N_genomes"]),
            "verdict_strict_N": r["verdict_strict_N"],
            "in_stock_strict_G": bool(r["in_stock_strict_G"]),
            "in_patched_strict_G": bool(r["in_patched_strict_G"]),
        }

    cohort_by_sp = {}
    all_196_accs, all_196_cores = set(), set()
    for sp in CENSUS4:
        accs = sorted(fn[:-4] for fn in os.listdir(os.path.join(WSL_BASE, "gffs", sp)) if fn.endswith(".gff"))
        cohort_by_sp[sp] = accs
        all_196_accs.update(accs)
        all_196_cores.update(a.split(".")[0] for a in accs)

    g_new_cells = df_cell[(df_cell["group"] == "G_gained") & (df_cell["is_newly_gained"] == True)].copy()
    target_accs = sorted(g_new_cells["accession"].unique().tolist())
    print(f"Total cohort genomes: {len(all_196_accs)} | Target boundary-deciding genomes: {len(target_accs)}")

    # [1/4] Query NCBI assembly metadata for all 196 cohort genomes
    print("\n[1/4] Querying NCBI db=assembly metadata for all 196 cohort genomes...")
    cohort_meta = {}
    for sp, accs in cohort_by_sp.items():
        for i in range(0, len(accs), 30):
            chunk = accs[i : i + 30]
            uids = esearch_ids("assembly", " OR ".join(f"{a}[Assembly Accession]" for a in chunk), retmax=200)
            for rec in esummary_assembly_batch(uids):
                if rec["accession"] in all_196_accs:
                    rec["species"] = sp
                    cohort_meta[rec["accession"]] = rec
    print(f"  Retrieved NCBI metadata for {len(cohort_meta)}/{len(all_196_accs)} cohort genomes.")

    # [2/4] Scan ALL public NCBI assemblies per species
    print("\n[2/4] Scanning ALL public NCBI assemblies per species...")
    pub_by_sp_strain = collections.defaultdict(list)
    for sp, tax_q in SPECIES_QUERY_TERMS.items():
        uids = esearch_ids("assembly", f"{tax_q} AND latest[filter]", retmax=5000)
        recs = esummary_assembly_batch(uids)
        by_core = {}
        for r in recs:
            if "contaminated" in r["excl_refseq"].lower() or "chimeric" in r["excl_refseq"].lower():
                continue
            core = r["acc_core"]
            ver = int(r["accession"].split(".")[1]) if "." in r["accession"] else 0
            if core not in by_core or ver > by_core[core][0]:
                by_core[core] = (ver, r)
        dedup_recs = [v[1] for v in by_core.values()]
        seen_gcf = {r["accession"] for r in dedup_recs if r["accession"].startswith("GCF_")}
        clean_recs = []
        for r in dedup_recs:
            if r["accession"].startswith("GCA_") and r["paired_acc"] in seen_gcf:
                continue
            ck, basis, prov = canonical_strain_key(sp, r["strain"])
            r["canon_key"] = ck
            r["match_basis"] = basis
            r["provenance"] = prov
            r["in_study_cohort"] = (r["accession"] in all_196_accs) or (r["acc_core"] in all_196_cores)
            clean_recs.append(r)
            if ck:
                pub_by_sp_strain[(sp, ck)].append(r)
        print(f"  {sp}: {len(clean_recs)} latest public assemblies indexed.")

    # [3/4] Match target genomes with strict strain provenance & full untruncated SRA auditing
    print("\n[3/4] Matching target genomes & auditing full SRA runs...")
    sra_cache = {}
    funnel_rows = []
    verified_pairs = []
    lvl_rank = {"Complete Genome": 0, "Chromosome": 1, "Scaffold": 2, "Contig": 3}

    for sp in CENSUS4:
        sp_targets = sorted(g_new_cells.loc[g_new_cells["species"] == sp, "accession"].unique().tolist())
        for tacc in sp_targets:
            tmeta = cohort_meta.get(tacc)
            t_loci = g_new_cells[(g_new_cells["species"] == sp) & (g_new_cells["accession"] == tacc)]
            n_gl = len(t_loci)
            if tmeta is None:
                funnel_rows.append({"species": sp, "target_acc": tacc, "target_strain": "", "canonical_lineage": "",
                                    "match_basis": "no_ncbi_meta", "n_G_loci": n_gl, "status": "excluded_no_ncbi_meta",
                                    "ext_acc": "", "ext_strain": "", "ext_assembly_level": "", "ext_in_cohort": False,
                                    "sra_provenance_tier": "NA", "target_bioproject": "", "ext_bioproject": "",
                                    "target_biosample": "", "ext_biosample": "",
                                    "target_sra_status": "", "target_n_sra": 0, "target_sra_runs": "",
                                    "ext_sra_status": "", "ext_n_sra": 0, "ext_sra_runs": "",
                                    "n_shared_sra_runs": np.nan, "provenance_note": ""})
                continue

            ck, basis, prov = canonical_strain_key(sp, tmeta["strain"])
            if not ck:
                funnel_rows.append({"species": sp, "target_acc": tacc, "target_strain": tmeta["strain"], "canonical_lineage": "",
                                    "match_basis": basis, "n_G_loci": n_gl, "status": f"excluded_{basis}",
                                    "ext_acc": "", "ext_strain": "", "ext_assembly_level": "", "ext_in_cohort": False,
                                    "sra_provenance_tier": "NA", "target_bioproject": tmeta["bioproject"], "ext_bioproject": "",
                                    "target_biosample": tmeta["biosample"], "ext_biosample": "",
                                    "target_sra_status": "", "target_n_sra": 0, "target_sra_runs": "",
                                    "ext_sra_status": "", "ext_n_sra": 0, "ext_sra_runs": "",
                                    "n_shared_sra_runs": np.nan, "provenance_note": prov})
                continue

            t_bps = set(x for x in tmeta["bioproject"].split(";") if x)
            t_bs = tmeta["biosample"]
            t_core = tmeta["acc_core"]
            eligible = []
            for c in pub_by_sp_strain.get((sp, ck), []):
                if c["acc_core"] == t_core or c["accession"] == tacc:
                    continue
                if c["paired_acc"] == tacc or tmeta["paired_acc"] == c["accession"]:
                    continue
                if not c["ftp_path"]:
                    continue
                c_bps = set(x for x in c["bioproject"].split(";") if x)
                if not c["biosample"] or not t_bs or c["biosample"] == t_bs:
                    continue
                if not c_bps or not t_bps or (t_bps & c_bps):
                    continue
                eligible.append(c)

            if not eligible:
                funnel_rows.append({"species": sp, "target_acc": tacc, "target_strain": tmeta["strain"], "canonical_lineage": ck,
                                    "match_basis": basis, "n_G_loci": n_gl, "status": "no_independent_same_strain_assembly",
                                    "ext_acc": "", "ext_strain": "", "ext_assembly_level": "", "ext_in_cohort": False,
                                    "sra_provenance_tier": "NA", "target_bioproject": tmeta["bioproject"], "ext_bioproject": "",
                                    "target_biosample": t_bs, "ext_biosample": "",
                                    "target_sra_status": "", "target_n_sra": 0, "target_sra_runs": "",
                                    "ext_sra_status": "", "ext_n_sra": 0, "ext_sra_runs": "",
                                    "n_shared_sra_runs": np.nan, "provenance_note": prov})
                continue

            t_sra = fetch_all_sra_runs_for_biosample(t_bs, sra_cache)
            scored = []
            for c in eligible:
                c_sra = fetch_all_sra_runs_for_biosample(c["biosample"], sra_cache)
                if t_sra["status"].startswith("api_error") or c_sra["status"].startswith("api_error"):
                    continue
                if set(t_sra["runs"]) & set(c_sra["runs"]):
                    continue
                t_ok = (t_sra["status"] == "ok_runs_found")
                c_ok = (c_sra["status"] == "ok_runs_found")
                tier = "Tier_A_both_SRA_confirmed_0_overlap" if (t_ok and c_ok) else "Tier_B_distinct_project_sample_SRA_incomplete"
                rank_key = (
                    lvl_rank.get(c["assembly_status"], 9),
                    0 if not c["in_study_cohort"] else 1,
                    0 if tier == "Tier_A_both_SRA_confirmed_0_overlap" else 1,
                    -int(re.sub(r"[^0-9]", "", c["release_date"] or "0") or 0),
                    c["accession"],
                )
                scored.append((rank_key, tier, c, c_sra))

            if not scored:
                funnel_rows.append({"species": sp, "target_acc": tacc, "target_strain": tmeta["strain"], "canonical_lineage": ck,
                                    "match_basis": basis, "n_G_loci": n_gl, "status": "excluded_shared_sra_or_api_error",
                                    "ext_acc": "", "ext_strain": "", "ext_assembly_level": "", "ext_in_cohort": False,
                                    "sra_provenance_tier": "NA", "target_bioproject": tmeta["bioproject"], "ext_bioproject": "",
                                    "target_biosample": t_bs, "ext_biosample": "",
                                    "target_sra_status": t_sra["status"], "target_n_sra": t_sra["n_runs"], "target_sra_runs": ";".join(t_sra["runs"]),
                                    "ext_sra_status": "", "ext_n_sra": 0, "ext_sra_runs": "",
                                    "n_shared_sra_runs": np.nan, "provenance_note": prov})
                continue

            scored.sort(key=lambda x: x[0])
            _, best_tier, best_c, best_csra = scored[0]
            n_shared = 0 if best_tier == "Tier_A_both_SRA_confirmed_0_overlap" else np.nan
            rec_row = {
                "species": sp, "target_acc": tacc, "target_strain": tmeta["strain"],
                "target_tech": tech_map.get(tacc, "Unknown"),
                "canonical_lineage": ck, "match_basis": basis, "n_G_loci": n_gl,
                "status": "MATCHED_VERIFIED",
                "ext_acc": best_c["accession"], "ext_strain": best_c["strain"],
                "ext_assembly_level": best_c["assembly_status"], "ext_in_cohort": bool(best_c["in_study_cohort"]),
                "sra_provenance_tier": best_tier,
                "target_bioproject": tmeta["bioproject"], "ext_bioproject": best_c["bioproject"],
                "target_biosample": t_bs, "ext_biosample": best_c["biosample"],
                "target_sra_status": t_sra["status"], "target_n_sra": t_sra["n_runs"], "target_sra_runs": ";".join(t_sra["runs"]),
                "ext_sra_status": best_csra["status"], "ext_n_sra": best_csra["n_runs"], "ext_sra_runs": ";".join(best_csra["runs"]),
                "n_shared_sra_runs": n_shared, "provenance_note": prov,
                "ftp_path": best_c["ftp_path"],
            }
            funnel_rows.append(rec_row)
            verified_pairs.append(rec_row)
            print(f"  MATCH [{sp}] {tacc} -> {best_c['accession']} | in_cohort={best_c['in_study_cohort']} | {best_tier} | n_G={n_gl}")

    pair_set = {(p["target_acc"], p["ext_acc"]) for p in verified_pairs}
    comp_use_cnt = collections.Counter(p["ext_acc"] for p in verified_pairs)
    for r in funnel_rows:
        if r["status"] == "MATCHED_VERIFIED":
            r["unordered_pair"] = " / ".join(sorted([r["target_acc"], r["ext_acc"]]))
            r["is_reciprocal"] = (r["ext_acc"], r["target_acc"]) in pair_set
            r["comparator_reuse_count"] = comp_use_cnt[r["ext_acc"]]
        else:
            r["unordered_pair"] = ""
            r["is_reciprocal"] = False
            r["comparator_reuse_count"] = 0

    df_funnel = pd.DataFrame(funnel_rows)
    df_funnel.drop(columns=["ftp_path"], errors="ignore").to_csv(os.path.join(RES, "v9_2_external_same_strain_matching_funnel.csv"), index=False)

    # [4/4] Run STRICTLY SYMMETRIC seq_only evaluation on BOTH target AND comparator assemblies!
    print(f"\n[4/4] Running symmetric seq_only verification on BOTH targets & comparators across {len(verified_pairs)} directed pairs...")
    rep_prots, med_lens = {}, {}
    common_non_i_lookup = {}
    for _, r in df_cell[df_cell["group"] == "Common"].iterrows():
        common_non_i_lookup[(r["species"], r["src_cid"], r["accession"])] = (r["state"], r["subcode"], bool(r["near_edge_or_gap"]))
    primary_cell_lookup = {}
    for _, r in df_cell.iterrows():
        primary_cell_lookup[(r["species"], r["src_cid"], r["accession"])] = (r["state"], r["subcode"])

    needed_fams_by_sp = collections.defaultdict(set)
    rng = np.random.default_rng(20261216)
    ctrl_fams_by_pair = {}
    for p in verified_pairs:
        sp, tacc = p["species"], p["target_acc"]
        gl = g_new_cells[(g_new_cells["species"] == sp) & (g_new_cells["accession"] == tacc)]
        needed_fams_by_sp[sp].update(gl["src_cid"].unique().tolist())
        sp_common = sorted(df_fam.loc[(df_fam["species"] == sp) & (df_fam["group"] == "Common"), "src_cid"].unique().tolist())
        chosen_ctrl = sorted(rng.choice(sp_common, size=min(30, len(sp_common)), replace=False).tolist())
        ctrl_fams_by_pair[(sp, tacc)] = chosen_ctrl
        needed_fams_by_sp[sp].update(chosen_ctrl)

    for sp, scids in needed_fams_by_sp.items():
        fsub = df_fam[(df_fam["species"] == sp) & (df_fam["src_cid"].isin(scids))]
        sc_to_dc = dict(zip(fsub["src_cid"], fsub["dst_cid"]))
        sc_to_med = dict(zip(fsub["src_cid"], fsub["med_len_aa"]))
        dc_needed = set(sc_to_dc.values())
        with open(os.path.join(WSL_BASE, "out_def", sp, "gene_presence_absence.csv"), encoding="utf-8", newline="") as f:
            rdr = _csv.reader(f)
            hdr = next(rdr)
            gs = hdr[3:]
            dc_toks = {}
            for row in rdr:
                if row and row[0] in dc_needed:
                    dc_toks[row[0]] = {acc: [t.strip() for t in c.split(";") if t.strip()] for acc, c in zip(gs, row[3:]) if c.strip()}
        gfeat_cache = {}
        for sc in scids:
            dc = sc_to_dc[sc]
            med = float(sc_to_med[sc])
            med_lens[(sp, sc)] = med
            best_p, best_d = None, 10**9
            for acc, toks in dc_toks.get(dc, {}).items():
                ann_lts = [clf.PANAROO_SUFFIX_RE.sub("", t) for t in toks if "_refound_" not in t]
                if not ann_lts:
                    continue
                if acc not in gfeat_cache:
                    _, _, lf, _ = clf.load_genome_full_pgap(WSL_BASE, sp, acc)
                    gfeat_cache[acc] = lf
                for lt in ann_lts:
                    ft = gfeat_cache[acc].get(lt)
                    if ft and ft["len_aa"] > 0 and (not ft["is_pseudo"]) and ft["n_int_stops"] == 0 and ft["n_non_acgt"] == 0:
                        d = abs(ft["len_aa"] - med)
                        if d < best_d:
                            best_d = d
                            best_p = ft["prot"].rstrip("*")
                            if d == 0:
                                break
                if best_d == 0:
                    break
            if best_p:
                rep_prots[(sp, sc)] = best_p

    # Cache FASTA contigs per assembly so target & comparator use IDENTICAL contigs whenever an assembly is in cohort!
    # IMPORTANT: for in-cohort assemblies, use the exact local cohort FASTA from gffs/<sp>/<acc>.gff;
    # for out-of-cohort comparators, use the downloaded NCBI FASTA!
    dl_manifest = {}
    contig_cache = {}
    for p in verified_pairs:
        sp, eacc = p["species"], p["ext_acc"]
        if eacc not in dl_manifest:
            fna_p, sha = download_or_reuse_fasta(eacc, p["ftp_path"])
            dl_manifest[eacc] = {
                "ext_acc": eacc, "species": sp, "ext_strain": p["ext_strain"],
                "ext_assembly_level": p["ext_assembly_level"], "ext_in_cohort": p["ext_in_cohort"],
                "ftp_path": p["ftp_path"], "local_file": os.path.basename(fna_p), "sha256": sha,
            }

    def get_assembly_contigs(sp: str, acc: str):
        key = (sp, acc)
        if key in contig_cache:
            return contig_cache[key]
        local_gff = os.path.join(WSL_BASE, "gffs", sp, f"{acc}.gff")
        if os.path.exists(local_gff):
            c = clf.load_fasta_from_gff(local_gff)
        else:
            c = clf.read_fasta_dict(os.path.join(EXT_DIR, f"{acc}_genomic.fna.gz"))
        contig_cache[key] = c
        return c

    # Batch ALL seq_only queries per unique (species, accession) so any assembly evaluated in BOTH target
    # and comparator roles is guaranteed to receive the EXACT SAME seq_only call!
    queries_by_asm = collections.defaultdict(dict)
    for p in verified_pairs:
        sp, tacc, eacc = p["species"], p["target_acc"], p["ext_acc"]
        gl = g_new_cells[(g_new_cells["species"] == sp) & (g_new_cells["accession"] == tacc)]
        for sc in gl["src_cid"].unique():
            rp = rep_prots.get((sp, sc))
            if rp:
                qobj = {"qkey": sc, "rep_prot": rp, "med_len_aa": med_lens[(sp, sc)]}
                queries_by_asm[(sp, tacc)][sc] = qobj
                queries_by_asm[(sp, eacc)][sc] = qobj
        for sc in ctrl_fams_by_pair[(sp, tacc)]:
            rp = rep_prots.get((sp, sc))
            if rp:
                qobj = {"qkey": sc, "rep_prot": rp, "med_len_aa": med_lens[(sp, sc)]}
                queries_by_asm[(sp, tacc)][sc] = qobj
                queries_by_asm[(sp, eacc)][sc] = qobj

    seq_only_results = {}
    for (sp, acc), qmap in sorted(queries_by_asm.items()):
        contigs = get_assembly_contigs(sp, acc)
        seq_only_results[(sp, acc)] = verify_loci_seq_only_contigs(contigs, list(qmap.values()))
    print(f"  Completed symmetric seq_only tblastn across {len(queries_by_asm)} unique assemblies.")

    # Assemble full locus verification table
    locus_rows = []
    for p in verified_pairs:
        sp, tacc, eacc = p["species"], p["target_acc"], p["ext_acc"]
        gl = g_new_cells[(g_new_cells["species"] == sp) & (g_new_cells["accession"] == tacc)].copy()
        ctrls = ctrl_fams_by_pair[(sp, tacc)]
        t_seq_map = seq_only_results[(sp, tacc)]
        e_seq_map = seq_only_results[(sp, eacc)]

        for _, r in gl.iterrows():
            sc = r["src_cid"]
            tr = t_seq_map.get(sc)
            er = e_seq_map.get(sc)
            if tr is None or er is None:
                continue

            # Primary target lesion metadata
            orig_lt = str(r["lesion_type"]) if pd.notna(r["lesion_type"]) else ""
            orig_lsrc = str(r["lesion_source"]) if pd.notna(r["lesion_source"]) else ""
            orig_qa = int(r["lesion_q_aa"]) if pd.notna(r["lesion_q_aa"]) else None

            p_eval, p_exact, p_near, p_delta, p_mstat = evaluate_coord_match(
                r["state"], orig_lt, orig_lsrc, orig_qa,
                er["state"], er["lesion_type"], er["lesion_source"], er["lesion_q_aa"]
            )
            s_eval, s_exact, s_near, s_delta, s_mstat = evaluate_coord_match(
                tr["state"], tr["lesion_type"], tr["lesion_source"], tr["lesion_q_aa"],
                er["state"], er["lesion_type"], er["lesion_source"], er["lesion_q_aa"]
            )
            seq_fs_gap_match = bool(
                s_exact and tr["lesion_type"] == "frameshift" and tr["fs_gap_sig"] and (tr["fs_gap_sig"] == er["fs_gap_sig"])
            )

            # Missing-call context & comparator panel status
            mset = fam_off_missing.get((sp, sc), set())
            off_n_miss = len(mset)
            miss_grp = "one_missing" if off_n_miss == 1 else "multi_missing"
            if not p["ext_in_cohort"]:
                comp_panel_status = "outside_panel"
                comp_in_off = np.nan
            elif eacc in mset:
                comp_panel_status = "in_panel_missing_off"
                comp_in_off = False
            else:
                comp_panel_status = "in_panel_present_off"
                comp_in_off = True
            other_miss = mset - {tacc, eacc}
            other_miss_n = len(other_miss)
            other_miss_grp = "none" if other_miss_n == 0 else "some"

            # Comparator's own primary v9.2 state (explicit if in cell ledger; reconstructed I_annotated_intact ONLY if present in off and omitted from cell ledger!)
            if p["ext_in_cohort"]:
                co = primary_cell_lookup.get((sp, sc, eacc))
                if co is not None:
                    comp_own_st, comp_own_sub, comp_own_explicit = co[0], co[1], True
                else:
                    # Only present-in-off I cells are omitted from v9.2 cell ledger
                    assert eacc not in mset, f"Missing-in-off cell unexpectedly absent from cell ledger: {sp}/{sc}/{eacc}"
                    comp_own_st, comp_own_sub, comp_own_explicit = "I", "I_annotated_intact_omitted_ledger", False
            else:
                comp_own_st, comp_own_sub, comp_own_explicit = "", "", False

            locus_rows.append({
                "species": sp, "locus_role": "G_boundary", "src_cid": sc, "annotation": r["annotation"],
                "target_acc": tacc, "target_strain": p["target_strain"], "target_tech": r["seq_tech"],
                "canonical_lineage": p["canonical_lineage"], "match_basis": p["match_basis"],
                "ext_acc": eacc, "ext_strain": p["ext_strain"], "ext_assembly_level": p["ext_assembly_level"],
                "ext_in_cohort": p["ext_in_cohort"], "sra_provenance_tier": p["sra_provenance_tier"],
                "unordered_pair": p["unordered_pair"], "is_reciprocal": p["is_reciprocal"],
                "off_n_missing": off_n_miss, "missing_call_group": miss_grp,
                "comparator_panel_status": comp_panel_status, "comp_in_off": comp_in_off,
                "other_panel_missing_n": other_miss_n, "other_panel_missing_group": other_miss_grp,
                # Primary target path
                "orig_state": r["state"], "orig_subcode": r["subcode"], "orig_near_edge": bool(r["near_edge_or_gap"]),
                "orig_lesion_type": orig_lt, "orig_lesion_source": orig_lsrc, "orig_lesion_q_aa": orig_qa,
                "orig_fs_hsp_q_ov": bool(r["fs_hsp_query_overlap"]), "orig_fs_gap_sig": str(r["fs_gap_sig"]) if pd.notna(r["fs_gap_sig"]) else "",
                "orig_coords": r["coords"],
                # Strictly symmetric seq_only target path
                "target_seq_state": tr["state"], "target_seq_subcode": "seq_" + tr["subcode"],
                "target_seq_near_edge": bool(tr["near_edge_or_gap"]),
                "target_seq_lesion_type": tr["lesion_type"], "target_seq_lesion_source": tr["lesion_source"],
                "target_seq_lesion_q_aa": tr["lesion_q_aa"],
                "target_seq_fs_hsp_q_ov": bool(tr["fs_hsp_query_overlap"]), "target_seq_fs_gap_sig": tr["fs_gap_sig"],
                "target_seq_coords": tr["coords"], "target_seq_detail": tr["detail"],
                # Strictly symmetric seq_only comparator path
                "ext_state": er["state"], "ext_subcode": "ext_" + er["subcode"],
                "ext_near_edge": bool(er["near_edge_or_gap"]),
                "ext_lesion_type": er["lesion_type"], "ext_lesion_source": er["lesion_source"],
                "ext_lesion_q_aa": er["lesion_q_aa"],
                "ext_fs_hsp_q_ov": bool(er["fs_hsp_query_overlap"]), "ext_fs_gap_sig": er["fs_gap_sig"],
                "ext_pident": er["pident"], "ext_qcov": er["qcov"], "ext_coords": er["coords"], "ext_detail": er["detail"],
                # Coordinate summary matches (both primary-vs-comp and seq_only-vs-comp!)
                "primary_coord_evaluable": p_eval, "primary_exact_coord_match": p_exact,
                "primary_near_coord_match": p_near, "primary_coord_delta_aa": p_delta, "primary_match_status": p_mstat,
                "seq_coord_evaluable": s_eval, "seq_exact_coord_match": s_exact,
                "seq_near_coord_match": s_near, "seq_coord_delta_aa": s_delta, "seq_match_status": s_mstat,
                "seq_fs_gap_sig_match": seq_fs_gap_match,
                "in_stock_strict_G": bool(r["in_stock_strict_G"]), "in_patched_strict_G": bool(r["in_patched_strict_G"]),
                "comp_own_primary_state": comp_own_st, "comp_own_primary_subcode": comp_own_sub,
                "comp_own_primary_explicit": comp_own_explicit,
                "target_primary_vs_seq_disagree": bool(r["state"] != tr["state"]),
                "comp_primary_vs_seq_disagree": bool(p["ext_in_cohort"] and comp_own_st != er["state"]),
            })

        # Common Core controls: BOTH target AND comparator evaluated directly via symmetric seq_only!
        for sc in ctrls:
            tr = t_seq_map.get(sc)
            er = e_seq_map.get(sc)
            if tr is None or er is None:
                continue
            c_info = common_non_i_lookup.get((sp, sc, tacc))
            if c_info is not None:
                orig_st, orig_sub, orig_ne = c_info
            else:
                orig_st, orig_sub, orig_ne = "I", "I_annotated_intact_omitted_ledger", False
            locus_rows.append({
                "species": sp, "locus_role": "Common_control", "src_cid": sc, "annotation": "",
                "target_acc": tacc, "target_strain": p["target_strain"], "target_tech": tech_map.get(tacc, "Unknown"),
                "canonical_lineage": p["canonical_lineage"], "match_basis": p["match_basis"],
                "ext_acc": eacc, "ext_strain": p["ext_strain"], "ext_assembly_level": p["ext_assembly_level"],
                "ext_in_cohort": p["ext_in_cohort"], "sra_provenance_tier": p["sra_provenance_tier"],
                "unordered_pair": p["unordered_pair"], "is_reciprocal": p["is_reciprocal"],
                "off_n_missing": 0, "missing_call_group": "control_common_core",
                "comparator_panel_status": "in_panel_present_off" if p["ext_in_cohort"] else "outside_panel",
                "comp_in_off": True if p["ext_in_cohort"] else np.nan,
                "other_panel_missing_n": 0, "other_panel_missing_group": "none",
                "orig_state": orig_st, "orig_subcode": orig_sub, "orig_near_edge": orig_ne,
                "orig_lesion_type": "", "orig_lesion_source": "", "orig_lesion_q_aa": None,
                "orig_fs_hsp_q_ov": False, "orig_fs_gap_sig": "", "orig_coords": "",
                "target_seq_state": tr["state"], "target_seq_subcode": "seq_" + tr["subcode"],
                "target_seq_near_edge": bool(tr["near_edge_or_gap"]),
                "target_seq_lesion_type": tr["lesion_type"], "target_seq_lesion_source": tr["lesion_source"],
                "target_seq_lesion_q_aa": tr["lesion_q_aa"],
                "target_seq_fs_hsp_q_ov": bool(tr["fs_hsp_query_overlap"]), "target_seq_fs_gap_sig": tr["fs_gap_sig"],
                "target_seq_coords": tr["coords"], "target_seq_detail": tr["detail"],
                "ext_state": er["state"], "ext_subcode": "ext_" + er["subcode"],
                "ext_near_edge": bool(er["near_edge_or_gap"]),
                "ext_lesion_type": er["lesion_type"], "ext_lesion_source": er["lesion_source"],
                "ext_lesion_q_aa": er["lesion_q_aa"],
                "ext_fs_hsp_q_ov": bool(er["fs_hsp_query_overlap"]), "ext_fs_gap_sig": er["fs_gap_sig"],
                "ext_pident": er["pident"], "ext_qcov": er["qcov"], "ext_coords": er["coords"], "ext_detail": er["detail"],
                "primary_coord_evaluable": False, "primary_exact_coord_match": False,
                "primary_near_coord_match": False, "primary_coord_delta_aa": np.nan, "primary_match_status": "control",
                "seq_coord_evaluable": False, "seq_exact_coord_match": False,
                "seq_near_coord_match": False, "seq_coord_delta_aa": np.nan, "seq_match_status": "control",
                "seq_fs_gap_sig_match": False,
                "in_stock_strict_G": False, "in_patched_strict_G": False,
                "comp_own_primary_state": "", "comp_own_primary_subcode": "", "comp_own_primary_explicit": False,
                "target_primary_vs_seq_disagree": bool(orig_st != tr["state"]),
                "comp_primary_vs_seq_disagree": False,
            })

    df_loc = pd.DataFrame(locus_rows)
    df_dl = pd.DataFrame(list(dl_manifest.values()))

    # HARD SYMMETRY ASSERTION: verify 0 seq_only role disagreements on identical (species, src_cid, assembly)!
    g_loc = df_loc[df_loc["locus_role"] == "G_boundary"].copy()
    c_loc = df_loc[df_loc["locus_role"] == "Common_control"].copy()
    t_seq_keys = g_loc.set_index(["species", "src_cid", "target_acc"])["target_seq_state"].to_dict()
    seq_role_conflicts = 0
    for _, r in g_loc.iterrows():
        k = (r["species"], r["src_cid"], r["ext_acc"])
        if k in t_seq_keys and t_seq_keys[k] != r["ext_state"]:
            seq_role_conflicts += 1
    assert seq_role_conflicts == 0, f"FATAL: Found {seq_role_conflicts} seq_only role disagreements!"
    print("  [ASSERT PASS] 0 role disagreements under strictly symmetric seq_only path!")

    # Export full primary-vs-seq_only role disagreement audit table!
    dis_rows = []
    for _, r in g_loc[g_loc["comp_primary_vs_seq_disagree"] | g_loc["target_primary_vs_seq_disagree"]].iterrows():
        dis_rows.append({
            "species": r["species"], "src_cid": r["src_cid"], "target_acc": r["target_acc"], "ext_acc": r["ext_acc"],
            "sra_provenance_tier": r["sra_provenance_tier"], "ext_in_cohort": r["ext_in_cohort"],
            "orig_state": r["orig_state"], "orig_subcode": r["orig_subcode"],
            "target_seq_state": r["target_seq_state"], "target_seq_subcode": r["target_seq_subcode"],
            "comp_own_primary_state": r["comp_own_primary_state"], "comp_own_primary_subcode": r["comp_own_primary_subcode"],
            "ext_state": r["ext_state"], "ext_subcode": r["ext_subcode"],
            "target_disagree": bool(r["target_primary_vs_seq_disagree"]),
            "comp_disagree": bool(r["comp_primary_vs_seq_disagree"]),
        })
    df_role_dis = pd.DataFrame(dis_rows)

    # Save main locus & manifest tables
    df_loc.to_csv(os.path.join(RES, "v9_2_external_same_strain_locus_verification.csv.gz"), index=False, compression="gzip")
    df_dl.to_csv(os.path.join(RES, "v9_2_external_assemblies_download_manifest.csv"), index=False)
    df_role_dis.to_csv(os.path.join(RES, "v9_2_role_disagreements_primary_vs_seq_only.csv"), index=False)

    # Per-pair summary (both primary & seq_only)
    per_pair_rows = []
    for p in verified_pairs:
        sub = g_loc[(g_loc["species"] == p["species"]) & (g_loc["target_acc"] == p["target_acc"])]
        sub_c = c_loc[(c_loc["species"] == p["species"]) & (c_loc["target_acc"] == p["target_acc"])]
        sd_p = sub[sub["orig_state"] == "D"]
        sd_s = sub[sub["target_seq_state"] == "D"]
        su_p = sub[sub["orig_state"] == "U"]
        per_pair_rows.append({
            "species": p["species"], "target_acc": p["target_acc"], "target_strain": p["target_strain"],
            "target_tech": p["target_tech"], "canonical_lineage": p["canonical_lineage"],
            "ext_acc": p["ext_acc"], "ext_strain": p["ext_strain"], "ext_assembly_level": p["ext_assembly_level"],
            "ext_in_cohort": p["ext_in_cohort"], "sra_provenance_tier": p["sra_provenance_tier"],
            "unordered_pair": p["unordered_pair"], "is_reciprocal": p["is_reciprocal"],
            "n_G_loci": len(sub),
            "prim_orig_I": int((sub["orig_state"] == "I").sum()),
            "prim_orig_D": len(sd_p), "prim_orig_U": len(su_p),
            "prim_D_ext_I": int((sd_p["ext_state"] == "I").sum()),
            "prim_D_ext_D": int((sd_p["ext_state"] == "D").sum()),
            "prim_D_exact_coord": int(sd_p["primary_exact_coord_match"].sum()),
            "seq_target_I": int((sub["target_seq_state"] == "I").sum()),
            "seq_target_D": len(sd_s), "seq_target_U": int((sub["target_seq_state"] == "U").sum()),
            "seq_D_ext_I": int((sd_s["ext_state"] == "I").sum()),
            "seq_D_ext_D": int((sd_s["ext_state"] == "D").sum()),
            "seq_D_exact_coord": int(sd_s["seq_exact_coord_match"].sum()),
            "ctrl_n": len(sub_c),
            "ctrl_seq_target_I": int((sub_c["target_seq_state"] == "I").sum()),
            "ctrl_seq_ext_I": int((sub_c["ext_state"] == "I").sum()),
            "ctrl_seq_both_I": int(((sub_c["target_seq_state"] == "I") & (sub_c["ext_state"] == "I")).sum()),
            "ctrl_seq_ext_D": int((sub_c["ext_state"] == "D").sum()),
        })
    df_pp = pd.DataFrame(per_pair_rows)
    df_pp.to_csv(os.path.join(RES, "v9_2_external_per_pair_summary.csv"), index=False)

    # Full summary & sensitivity table for BOTH `primary_target` AND `seq_only_target`!
    summary_rows = []
    def add_sum(mode_lbl, slice_name, df_s, stratum_lbl, exact_col, eval_col, ltype_col, qov_col):
        cd = canonical_dedup_stratum(df_s, state_col_ext="ext_state", exact_col=exact_col)
        n = cd["n_directed"]
        d_rows = df_s[df_s["ext_state"] == "D"]
        eval_n = int(df_s[eval_col].sum()) if eval_col in df_s.columns else 0
        ex_stop = int((df_s[exact_col] & (df_s[ltype_col] == "internal_stop")).sum()) if ltype_col in df_s.columns else 0
        ex_fs = int((df_s[exact_col] & (df_s[ltype_col] == "frameshift")).sum()) if ltype_col in df_s.columns else 0
        ex_fs_ov = int((df_s[exact_col] & (df_s[ltype_col] == "frameshift") & df_s[qov_col]).sum()) if qov_col in df_s.columns else 0
        summary_rows.append({
            "eval_path": mode_lbl, "slice": slice_name, "stratum": stratum_lbl,
            "n_loci": n, "n_pair_families": cd["n_pair_families"], "n_families": cd["n_families"],
            "n_directed_pairs": cd["n_directions"], "n_strain_lineages": cd["n_lineages"],
            "ext_I": cd["dir_ext_I"], "ext_D": cd["dir_ext_D"], "ext_U": cd["dir_ext_U"],
            "coord_evaluable_n": eval_n,
            "exact_coord_match": cd["dir_exact_match"],
            "exact_stop_match": ex_stop, "exact_fs_midpoint_match": ex_fs, "exact_fs_query_overlap": ex_fs_ov,
            "pf_any_D": cd["pf_any_D"], "pf_both_D": cd["pf_both_D"], "pf_all_I": cd["pf_all_I"],
            "pf_discordant_bidir": cd["pf_discordant_bidir"], "d_families": cd["d_families"],
            "pct_ext_I": round(100.0 * cd["dir_ext_I"] / n, 2) if n else np.nan,
            "pct_ext_D": round(100.0 * cd["dir_ext_D"] / n, 2) if n else np.nan,
            "pct_ext_U": round(100.0 * cd["dir_ext_U"] / n, 2) if n else np.nan,
            "pct_pf_any_D": round(100.0 * cd["pf_any_D"] / cd["n_pair_families"], 2) if cd["n_pair_families"] else np.nan,
        })

    for mode_lbl, st_col, sub_col, exact_col, eval_col, ltype_col, qov_col in [
        ("seq_only_symmetric", "target_seq_state", "target_seq_subcode", "seq_exact_coord_match", "seq_coord_evaluable", "target_seq_lesion_type", "target_seq_fs_hsp_q_ov"),
        ("primary_target", "orig_state", "orig_subcode", "primary_exact_coord_match", "primary_coord_evaluable", "orig_lesion_type", "orig_fs_hsp_q_ov"),
    ]:
        pref = "seq_" if mode_lbl == "seq_only_symmetric" else ""
        for sl_name, sub_g, sub_c in [
            ("ALL_VERIFIED", g_loc, c_loc),
            ("TIER_A_BOTH_SRA_ONLY", g_loc[g_loc["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap"],
             c_loc[c_loc["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap"]),
            ("OUT_OF_COHORT_ONLY", g_loc[~g_loc["ext_in_cohort"]], c_loc[~c_loc["ext_in_cohort"]]),
            ("EXCL_GCF_900455645_1_BOTH_ROLES", g_loc[(g_loc["target_acc"] != "GCF_900455645.1") & (g_loc["ext_acc"] != "GCF_900455645.1")],
             c_loc[(c_loc["target_acc"] != "GCF_900455645.1") & (c_loc["ext_acc"] != "GCF_900455645.1")]),
            ("EXCL_DSM759_BOTH_ROLES", g_loc[(g_loc["target_acc"] != "GCF_000438785.2") & (g_loc["ext_acc"] != "GCF_000438785.2")],
             c_loc[(c_loc["target_acc"] != "GCF_000438785.2") & (c_loc["ext_acc"] != "GCF_000438785.2")]),
        ]:
            add_sum(mode_lbl, sl_name, sub_c, "Control_all_common_core", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_c[sub_c[st_col] == "I"], "Control_target_I_only", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_g, "DISJOINT_G_ALL", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_g[sub_g[st_col] == "I"], "DISJOINT_G_target_I", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_g[sub_g[st_col] == "D"], "DISJOINT_G_target_D", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_g[sub_g[st_col] == "U"], "DISJOINT_G_target_U", exact_col, eval_col, ltype_col, qov_col)
            # Missing-call recurrence strata among target D
            sub_gd = sub_g[sub_g[st_col] == "D"]
            add_sum(mode_lbl, sl_name, sub_gd[sub_gd["missing_call_group"] == "one_missing"], "RECURRENCE_D_one_missing", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_gd[sub_gd["missing_call_group"] == "multi_missing"], "RECURRENCE_D_multi_missing", exact_col, eval_col, ltype_col, qov_col)
            # Subgroups
            add_sum(mode_lbl, sl_name, sub_g[sub_g[sub_col] == pref + "U_gap_or_edge"], "SUBGROUP_U_all_gaps", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_g[(sub_g[sub_col] == pref + "U_gap_or_edge") & (sub_g["target_tech"] == "Illumina-only")], "SUBGROUP_U_Illumina_gap", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_g[(sub_g[sub_col] == pref + "D_seq_confirmed_frameshift") & (sub_g["target_tech"] == "PacBio-only")], "SUBGROUP_D_PacBio_frameshift", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_g[(sub_g[sub_col] == pref + "D_seq_confirmed_frameshift") & (sub_g["target_tech"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"]))], "SUBGROUP_D_Illumina_Hybrid_frameshift", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_g[sub_g[sub_col] == pref + "D_seq_confirmed_internal_stop"], "SUBGROUP_D_internal_stop_all_tech", exact_col, eval_col, ltype_col, qov_col)
            add_sum(mode_lbl, sl_name, sub_g[(sub_g[st_col] == "D") & (sub_g["target_tech"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"]))], "SUBGROUP_D_all_Illumina_Hybrid", exact_col, eval_col, ltype_col, qov_col)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(RES, "v9_2_external_summary_and_sensitivity.csv"), index=False)

    # CENTERPIECE TABLE 1: Missing-call recurrence vs comparator-panel context (BOTH primary_orig_D AND seq_only_target_D!)
    rec_rows = []
    for mode_lbl, st_col, exact_col, ltype_col, qov_col in [
        ("seq_only_symmetric", "target_seq_state", "seq_exact_coord_match", "target_seq_lesion_type", "target_seq_fs_hsp_q_ov"),
        ("primary_target", "orig_state", "primary_exact_coord_match", "orig_lesion_type", "orig_fs_hsp_q_ov"),
    ]:
        dsub = g_loc[g_loc[st_col] == "D"].copy()
        slices = [
            ("all", dsub),
            ("all | one_missing", dsub[dsub["missing_call_group"] == "one_missing"]),
            ("all | multi_missing", dsub[dsub["missing_call_group"] == "multi_missing"]),
            ("Tier_A", dsub[dsub["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap"]),
            ("Tier_A | one_missing", dsub[(dsub["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap") & (dsub["missing_call_group"] == "one_missing")]),
            ("Tier_A | multi_missing", dsub[(dsub["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap") & (dsub["missing_call_group"] == "multi_missing")]),
            ("outside_panel", dsub[~dsub["ext_in_cohort"]]),
            ("outside_panel | one_missing", dsub[(~dsub["ext_in_cohort"]) & (dsub["missing_call_group"] == "one_missing")]),
            ("outside_panel | multi_missing", dsub[(~dsub["ext_in_cohort"]) & (dsub["missing_call_group"] == "multi_missing")]),
            ("outside_panel_Tier_A", dsub[(~dsub["ext_in_cohort"]) & (dsub["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap")]),
            ("outside_panel_Tier_A | one_missing", dsub[(~dsub["ext_in_cohort"]) & (dsub["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap") & (dsub["missing_call_group"] == "one_missing")]),
            ("outside_panel_Tier_A | multi_missing", dsub[(~dsub["ext_in_cohort"]) & (dsub["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap") & (dsub["missing_call_group"] == "multi_missing")]),
            ("excl_900455645_both_roles", dsub[(dsub["target_acc"] != "GCF_900455645.1") & (dsub["ext_acc"] != "GCF_900455645.1")]),
            ("excl_900455645_both_roles | one_missing", dsub[(dsub["target_acc"] != "GCF_900455645.1") & (dsub["ext_acc"] != "GCF_900455645.1") & (dsub["missing_call_group"] == "one_missing")]),
            ("excl_900455645_both_roles | multi_missing", dsub[(dsub["target_acc"] != "GCF_900455645.1") & (dsub["ext_acc"] != "GCF_900455645.1") & (dsub["missing_call_group"] == "multi_missing")]),
            ("comp_status | in_panel_present_off", dsub[dsub["comparator_panel_status"] == "in_panel_present_off"]),
            ("comp_status | in_panel_missing_off", dsub[dsub["comparator_panel_status"] == "in_panel_missing_off"]),
            ("comp_status | outside_panel", dsub[dsub["comparator_panel_status"] == "outside_panel"]),
            ("one_missing | in_panel_present_off", dsub[(dsub["missing_call_group"] == "one_missing") & (dsub["comparator_panel_status"] == "in_panel_present_off")]),
            ("one_missing | outside_panel", dsub[(dsub["missing_call_group"] == "one_missing") & (dsub["comparator_panel_status"] == "outside_panel")]),
            ("multi_missing | in_panel_present_off", dsub[(dsub["missing_call_group"] == "multi_missing") & (dsub["comparator_panel_status"] == "in_panel_present_off")]),
            ("multi_missing | in_panel_missing_off", dsub[(dsub["missing_call_group"] == "multi_missing") & (dsub["comparator_panel_status"] == "in_panel_missing_off")]),
            ("multi_missing | outside_panel", dsub[(dsub["missing_call_group"] == "multi_missing") & (dsub["comparator_panel_status"] == "outside_panel")]),
            ("one_missing | frameshift", dsub[(dsub["missing_call_group"] == "one_missing") & (dsub[ltype_col] == "frameshift")]),
            ("one_missing | internal_stop", dsub[(dsub["missing_call_group"] == "one_missing") & (dsub[ltype_col] == "internal_stop")]),
            ("multi_missing | frameshift", dsub[(dsub["missing_call_group"] == "multi_missing") & (dsub[ltype_col] == "frameshift")]),
            ("multi_missing | internal_stop", dsub[(dsub["missing_call_group"] == "multi_missing") & (dsub[ltype_col] == "internal_stop")]),
        ]
        for sp in CENSUS4:
            slices.append((f"one_missing | {sp}", dsub[(dsub["missing_call_group"] == "one_missing") & (dsub["species"] == sp)]))
            slices.append((f"multi_missing | {sp}", dsub[(dsub["missing_call_group"] == "multi_missing") & (dsub["species"] == sp)]))
        for sl_lbl, s in slices:
            cd = canonical_dedup_stratum(s, state_col_ext="ext_state", exact_col=exact_col)
            ex_stop = int((s[exact_col] & (s[ltype_col] == "internal_stop")).sum())
            ex_fs = int((s[exact_col] & (s[ltype_col] == "frameshift")).sum())
            ex_fs_ov = int((s[exact_col] & (s[ltype_col] == "frameshift") & s[qov_col]).sum())
            rec_rows.append({
                "eval_path": mode_lbl, "group": sl_lbl, **cd,
                "exact_stop_match": ex_stop, "exact_fs_midpoint_match": ex_fs, "exact_fs_query_overlap": ex_fs_ov,
            })
    df_rec = pd.DataFrame(rec_rows)
    df_rec.to_csv(os.path.join(RES, "v9_2_recurrence_and_comparator_context.csv"), index=False)

    # CENTERPIECE TABLE 2: Excluding BOTH compared assemblies from missingness count!
    moca_rows = []
    for mode_lbl, st_col, exact_col in [
        ("seq_only_symmetric", "target_seq_state", "seq_exact_coord_match"),
        ("primary_target", "orig_state", "primary_exact_coord_match"),
    ]:
        dsub = g_loc[g_loc[st_col] == "D"].copy()
        for sub_lbl, sbase in [
            ("all", dsub),
            ("tier_A", dsub[dsub["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap"]),
            ("outside_panel", dsub[~dsub["ext_in_cohort"]]),
            ("in_panel_only", dsub[dsub["ext_in_cohort"]]),
        ] + [(sp, dsub[dsub["species"] == sp]) for sp in CENSUS4]:
            for om_grp in ("none", "some"):
                s = sbase[sbase["other_panel_missing_group"] == om_grp]
                cd = canonical_dedup_stratum(s, state_col_ext="ext_state", exact_col=exact_col)
                moca_rows.append({"eval_path": mode_lbl, "subset": sub_lbl, "other_panel_missing": om_grp, **cd})
    df_moca = pd.DataFrame(moca_rows)
    df_moca.to_csv(os.path.join(RES, "v9_2_missing_outside_compared_assemblies.csv"), index=False)

    # ORDER-INVARIANCE PROOF TABLE (verifying original == reversed == 20 random permutations!)
    rng_perm = np.random.default_rng(20261217)
    oi_rows = []
    for mode_lbl, st_col, sub_col, exact_col in [
        ("seq_only_symmetric", "target_seq_state", "target_seq_subcode", "seq_exact_coord_match"),
        ("primary_target", "orig_state", "orig_subcode", "primary_exact_coord_match"),
    ]:
        pref = "seq_" if mode_lbl == "seq_only_symmetric" else ""
        strata_map = [
            ("DISJOINT_G_ALL", g_loc),
            ("DISJOINT_G_target_D", g_loc[g_loc[st_col] == "D"]),
            ("RECURRENCE_D_one_missing", g_loc[(g_loc[st_col] == "D") & (g_loc["missing_call_group"] == "one_missing")]),
            ("RECURRENCE_D_multi_missing", g_loc[(g_loc[st_col] == "D") & (g_loc["missing_call_group"] == "multi_missing")]),
            ("SUBGROUP_D_all_Illumina_Hybrid", g_loc[(g_loc[st_col] == "D") & (g_loc["target_tech"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"]))]),
            ("SUBGROUP_D_internal_stop", g_loc[g_loc[sub_col] == pref + "D_seq_confirmed_internal_stop"]),
            ("SUBGROUP_D_PacBio_frameshift", g_loc[(g_loc[sub_col] == pref + "D_seq_confirmed_frameshift") & (g_loc["target_tech"] == "PacBio-only")]),
            ("SUBGROUP_U_Illumina_gap", g_loc[(g_loc[sub_col] == pref + "U_gap_or_edge") & (g_loc["target_tech"] == "Illumina-only")]),
        ]
        for s_lbl, sdf in strata_map:
            cd_orig = canonical_dedup_stratum(sdf, state_col_ext="ext_state", exact_col=exact_col)
            cd_rev = canonical_dedup_stratum(sdf.iloc[::-1], state_col_ext="ext_state", exact_col=exact_col)
            assert cd_orig == cd_rev, f"Order invariance FAILED on reverse for {mode_lbl}/{s_lbl}!"
            for _ in range(20):
                perm = sdf.iloc[rng_perm.permutation(len(sdf))] if len(sdf) > 1 else sdf
                assert canonical_dedup_stratum(perm, state_col_ext="ext_state", exact_col=exact_col) == cd_orig
            oi_rows.append({"eval_path": mode_lbl, "stratum": s_lbl, **cd_orig, "order_invariant_20_perms": True})
    df_oi = pd.DataFrame(oi_rows)
    df_oi.to_csv(os.path.join(RES, "v9_2_dedup_order_invariance.csv"), index=False)
    print("  [ASSERT PASS] Filter-first canonical deduplication 100% invariant to reverse & 20 random permutations!")

    # FULL BOTH-ROLES LEAVE-ONE-ASSEMBLY-OUT (every assembly appearing as EITHER target OR comparator!)
    all_involved_asms = sorted(set(g_loc["target_acc"]) | set(g_loc["ext_acc"]))
    loa_rows = []
    for mode_lbl, st_col, sub_col in [
        ("seq_only_symmetric", "target_seq_state", "target_seq_subcode"),
        ("primary_target", "orig_state", "orig_subcode"),
    ]:
        pref = "seq_" if mode_lbl == "seq_only_symmetric" else ""
        metric_defs = [
            ("target_D_ext_D", lambda d: d[d[st_col] == "D"], "D"),
            ("internal_stop_ext_D", lambda d: d[d[sub_col] == pref + "D_seq_confirmed_internal_stop"], "D"),
            ("PacBio_FS_ext_I", lambda d: d[(d[sub_col] == pref + "D_seq_confirmed_frameshift") & (d["target_tech"] == "PacBio-only")], "I"),
            ("Illumina_Hybrid_D_ext_D", lambda d: d[(d[st_col] == "D") & (d["target_tech"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"]))], "D"),
            ("all_gaps_ext_I", lambda d: d[d[sub_col] == pref + "U_gap_or_edge"], "I"),
            ("Illumina_gaps_ext_I", lambda d: d[(d[sub_col] == pref + "U_gap_or_edge") & (d["target_tech"] == "Illumina-only")], "I"),
            ("one_missing_D_ext_D", lambda d: d[(d[st_col] == "D") & (d["missing_call_group"] == "one_missing")], "D"),
            ("multi_missing_D_ext_D", lambda d: d[(d[st_col] == "D") & (d["missing_call_group"] == "multi_missing")], "D"),
        ]
        for asm in all_involved_asms:
            sub_drop = g_loc[(g_loc["target_acc"] != asm) & (g_loc["ext_acc"] != asm)]
            for m_lbl, fn, target_ext in metric_defs:
                ms = fn(sub_drop)
                nt = len(ms)
                hit = int((ms["ext_state"] == target_ext).sum())
                loa_rows.append({
                    "eval_path": mode_lbl, "omitted_assembly_both_roles": asm, "metric": m_lbl,
                    "n_remaining": nt, "n_hit": hit,
                    "pct_hit": round(100.0 * hit / nt, 2) if nt else np.nan,
                })
    df_loa = pd.DataFrame(loa_rows)
    df_loa.to_csv(os.path.join(RES, "v9_2_both_roles_leave_one_assembly_out.csv"), index=False)

    # LEAVE-ONE-LINEAGE-OUT across all 12 verified lineages
    all_lineages = sorted(g_loc[["species", "canonical_lineage"]].drop_duplicates().itertuples(index=False, name=None))
    lol_rows = []
    for mode_lbl, st_col, sub_col in [
        ("seq_only_symmetric", "target_seq_state", "target_seq_subcode"),
        ("primary_target", "orig_state", "orig_subcode"),
    ]:
        pref = "seq_" if mode_lbl == "seq_only_symmetric" else ""
        metric_defs = [
            ("target_D_ext_D", lambda d: d[d[st_col] == "D"], "D"),
            ("internal_stop_ext_D", lambda d: d[d[sub_col] == pref + "D_seq_confirmed_internal_stop"], "D"),
            ("PacBio_FS_ext_I", lambda d: d[(d[sub_col] == pref + "D_seq_confirmed_frameshift") & (d["target_tech"] == "PacBio-only")], "I"),
            ("Illumina_Hybrid_D_ext_D", lambda d: d[(d[st_col] == "D") & (d["target_tech"].isin(["Illumina-only", "Hybrid (Illumina + Long-read)"]))], "D"),
            ("all_gaps_ext_I", lambda d: d[d[sub_col] == pref + "U_gap_or_edge"], "I"),
            ("Illumina_gaps_ext_I", lambda d: d[(d[sub_col] == pref + "U_gap_or_edge") & (d["target_tech"] == "Illumina-only")], "I"),
            ("one_missing_D_ext_D", lambda d: d[(d[st_col] == "D") & (d["missing_call_group"] == "one_missing")], "D"),
            ("multi_missing_D_ext_D", lambda d: d[(d[st_col] == "D") & (d["missing_call_group"] == "multi_missing")], "D"),
        ]
        for sp_l, lin in all_lineages:
            sub_drop = g_loc[~((g_loc["species"] == sp_l) & (g_loc["canonical_lineage"] == lin))]
            for m_lbl, fn, target_ext in metric_defs:
                ms = fn(sub_drop)
                nt = len(ms)
                hit = int((ms["ext_state"] == target_ext).sum())
                lol_rows.append({
                    "eval_path": mode_lbl, "omitted_species": sp_l, "omitted_lineage": lin, "metric": m_lbl,
                    "n_remaining": nt, "n_hit": hit,
                    "pct_hit": round(100.0 * hit / nt, 2) if nt else np.nan,
                })
    df_lol = pd.DataFrame(lol_rows)
    df_lol.to_csv(os.path.join(RES, "v9_2_leave_one_lineage_out.csv"), index=False)

    # PATCH-EXCLUDED COMPARATOR COVERAGE TABLE (`default_only`, `stock_lost_after_patch`, `patched`)
    g_common_f = df_fam[(df_fam["group"] == "G_gained") & (df_fam["in_common_4mode"])].copy()
    g_common_f["membership"] = np.where(
        g_common_f["in_patched_strict_G"], "patched",
        np.where(g_common_f["in_stock_strict_G"], "stock_lost_after_patch", "default_only")
    )
    g_non_i_cells = df_cell[(df_cell["group"] == "G_gained") & (df_cell["state"] != "I")]
    noni_by_fam = g_non_i_cells.groupby(["species", "src_cid"])["accession"].apply(set).to_dict()

    pcc_rows = []
    for scope_lbl, gl_sc in [
        ("all", g_loc),
        ("tier_A", g_loc[g_loc["sra_provenance_tier"] == "Tier_A_both_SRA_confirmed_0_overlap"]),
        ("outside_panel", g_loc[~g_loc["ext_in_cohort"]]),
    ]:
        for memb in ("default_only", "stock_lost_after_patch", "patched"):
            for vstat in ("Intact_supported", "Refuted_by_D", "Unresolved_U"):
                fsub = g_common_f[(g_common_f["membership"] == memb) & (g_common_f["verdict_strict_N"] == vstat)]
                if len(fsub) == 0:
                    continue
                fkeys = set(zip(fsub["species"], fsub["src_cid"]))
                lsub = gl_sc[gl_sc.apply(lambda r: (r["species"], r["src_cid"]) in fkeys, axis=1)]
                f_any = lsub[["species", "src_cid"]].drop_duplicates().shape[0]
                ld = lsub[lsub["orig_state"] == "D"]
                f_d_comp = ld[["species", "src_cid"]].drop_duplicates().shape[0]
                f_d_to_d = ld[ld["ext_state"] == "D"][["species", "src_cid"]].drop_duplicates().shape[0]
                f_d_to_i = ld[ld["ext_state"] == "I"][["species", "src_cid"]].drop_duplicates().shape[0]
                # Families where ALL primary non-I cells have comparator coverage
                f_all_du_cov = f_all_du_all_i = 0
                for fk in fkeys:
                    accs_du = noni_by_fam.get(fk, set())
                    if not accs_du:
                        continue
                    lf = lsub[(lsub["species"] == fk[0]) & (lsub["src_cid"] == fk[1]) & (lsub["target_acc"].isin(accs_du))]
                    if set(lf["target_acc"]) == accs_du:
                        f_all_du_cov += 1
                        if (lf["ext_state"] == "I").all():
                            f_all_du_all_i += 1
                pcc_rows.append({
                    "scope": scope_lbl, "membership": memb, "family_verdict": vstat,
                    "n_families": len(fsub), "families_any_comparison": f_any,
                    "families_orig_D_compared": f_d_comp, "families_any_D_to_D": f_d_to_d,
                    "families_any_D_to_I": f_d_to_i,
                    "families_all_DU_covered": f_all_du_cov,
                    "families_all_DU_all_comp_I": f_all_du_all_i,
                    "rows_total": len(lsub),
                    "rows_D_to_I": int((ld["ext_state"] == "I").sum()),
                    "rows_D_to_D": int((ld["ext_state"] == "D").sum()),
                    "rows_D_to_U": int((ld["ext_state"] == "U").sum()),
                    "rows_seq_D_to_D": int(((lsub["target_seq_state"] == "D") & (lsub["ext_state"] == "D")).sum()),
                    "rows_seq_D_to_I": int(((lsub["target_seq_state"] == "D") & (lsub["ext_state"] == "I")).sum()),
                })
    df_pcc = pd.DataFrame(pcc_rows)
    df_pcc.to_csv(os.path.join(RES, "v9_2_patch_comparator_coverage.csv"), index=False)

    print("\n" + "=" * 100)
    print("PANVIS v9.2 SYMMETRIC SAME-STRAIN & RECURRENCE AUDIT SUMMARY")
    print("=" * 100)
    print(f"  Directed pairs: {len(verified_pairs)} | Unordered pairs: {df_pp['unordered_pair'].nunique()} | Comparators: {df_pp['ext_acc'].nunique()} | Lineages: {len(all_lineages)} | Involved assemblies: {len(all_involved_asms)}")
    print(f"  seq_only role conflicts: {seq_role_conflicts} | primary vs seq_only disagreement rows: {len(df_role_dis)}")
    print("\n  [1] ALL_VERIFIED SUMMARY (seq_only_symmetric):")
    print(df_sum[(df_sum["eval_path"] == "seq_only_symmetric") & (df_sum["slice"] == "ALL_VERIFIED")][
        ["stratum", "n_loci", "n_pair_families", "n_families", "ext_I", "ext_D", "ext_U", "exact_stop_match", "exact_fs_midpoint_match", "pf_any_D"]
    ].to_string(index=False))
    print("\n  [2] ALL_VERIFIED SUMMARY (primary_target):")
    print(df_sum[(df_sum["eval_path"] == "primary_target") & (df_sum["slice"] == "ALL_VERIFIED")][
        ["stratum", "n_loci", "n_pair_families", "n_families", "ext_I", "ext_D", "ext_U", "exact_stop_match", "exact_fs_midpoint_match", "pf_any_D"]
    ].to_string(index=False))
    print("\n  [3] RECURRENCE & COMPARATOR CONTEXT (primary_target vs seq_only_symmetric):")
    key_grps = ["all", "all | one_missing", "all | multi_missing", "Tier_A | one_missing", "Tier_A | multi_missing",
                "outside_panel | one_missing", "outside_panel | multi_missing",
                "comp_status | in_panel_present_off", "comp_status | in_panel_missing_off", "comp_status | outside_panel"]
    print(df_rec[df_rec["group"].isin(key_grps)][["eval_path", "group", "n_directed", "n_families", "dir_ext_I", "dir_ext_D", "dir_ext_U", "d_families", "exact_stop_match", "exact_fs_midpoint_match"]].to_string(index=False))
    print("\n  [4] MISSING OUTSIDE COMPARED ASSEMBLIES (all / tier_A / outside_panel):")
    print(df_moca[df_moca["subset"].isin(["all", "tier_A", "outside_panel"])][["eval_path", "subset", "other_panel_missing", "n_directed", "dir_ext_D", "n_pair_families", "pf_any_D", "pf_both_D", "d_families"]].to_string(index=False))
    print("\n  [5] BOTH-ROLES LEAVE-ONE-ASSEMBLY-OUT MIN-MAX RANGES (seq_only_symmetric & primary_target):")
    print(df_loa.groupby(["eval_path", "metric"])["pct_hit"].agg(["min", "max"]).to_string())
    print("\n  [6] PATCH COMPARATOR COVERAGE (scope=all):")
    print(df_pcc[df_pcc["scope"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
