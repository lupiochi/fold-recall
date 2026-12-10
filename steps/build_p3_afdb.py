"""Part 3: build the AlphaFold-database (AFDB) distillation pool with homology removal against validation and test.

    build_p3_afdb.py {download|parse|filter|cluster|finalize} --afdb DIR [--p3 DIR --mmseqs PATH --threads 8]

Subcommands run in order and are resumable. A candidate is removed if any validation or test chain has a counted
relative among the candidates (mmseqs2 E <= 1e-3 and coverage >= 50% of either sequence).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import re
import statistics
import subprocess
import tarfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

SOURCE_URL = "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/swissprot_pdb_v6.tar"
ARCHIVE_NAME = "swissprot_pdb_v6.tar"
MAX_ARCHIVE_GB = 60.0
PLDDT_MIN = 70.0
LEN_MIN, LEN_MAX = 30, 256
E_MAX = 1e-3
COV_MIN = 0.5
SHARD_FILES = 20000
STANDARD3 = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}
NAME_RE = re.compile(r"^AF-([A-Z0-9]+)-F(\d+)-model_v(\d+)\.pdb(\.gz)?$")
M8_FORMAT = "query,target,evalue,qcov,tcov,pident,alnlen,qlen,tlen"


def parse_member_name(name: str):
    """Return (accession, fragment, version) for an AFDB file name, or None if the name does not match."""
    m = NAME_RE.match(os.path.basename(name))
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def mask_plddt(ca, plddt, thr: float = PLDDT_MIN):
    """Copy of the (L,3) C-alpha array with NaN rows where pLDDT < thr."""
    out = np.array(ca, dtype=np.float32, copy=True)
    low = np.asarray(plddt) < thr
    out[low] = np.nan
    return out


def resolved_share(plddt, thr: float = PLDDT_MIN) -> float:
    values = list(plddt)
    return sum(1 for v in values if v >= thr) / len(values) if values else 0.0


def chain_verdict(seq: str, plddt, lo: int = LEN_MIN, hi: int = LEN_MAX, thr: float = PLDDT_MIN) -> str:
    """'kept' or the reason a chain is dropped. Order: length, standard residues, mean pLDDT."""
    if not (lo <= len(seq) <= hi):
        return "length"
    if any(c not in set("ACDEFGHIKLMNPQRSTVWY") for c in seq):
        return "nonstandard"
    if statistics.fmean(plddt) < thr:
        return "mean_plddt"
    return "kept"


def is_counted_relative(
    evalue: float, qcov: float, tcov: float, e_max: float = E_MAX, cov_min: float = COV_MIN
) -> bool:
    """Counted relative: E <= e_max and the alignment covers >= cov_min of the query OR of the target."""
    return evalue <= e_max and (qcov >= cov_min or tcov >= cov_min)


def removed_from_m8(rows):
    """rows: iterable of dicts with query, target, evalue, qcov, tcov, pident, split.
    Returns {target: best row} for every target that is a counted relative of at least one query."""
    best = {}
    for r in rows:
        e, qc, tc = float(r["evalue"]), float(r["qcov"]), float(r["tcov"])
        if not is_counted_relative(e, qc, tc):
            continue
        t = r["target"]
        if t not in best or e < float(best[t]["evalue"]):
            best[t] = r
    return best


def cluster_reps(pairs):
    """pairs: iterable of (representative, member) from mmseqs easy-cluster. Returns {rep: cluster size}."""
    sizes = Counter(rep for rep, _ in pairs)
    return dict(sizes)


def chain_id(i: int) -> str:
    return f"afdb{i:05d}"


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def length_quantiles(lengths):
    vals = sorted(lengths)
    if not vals:
        return {}

    def q(p):
        k = (len(vals) - 1) * p
        lo, hi = math.floor(k), math.ceil(k)
        return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)

    return {
        "n": len(vals),
        "min": vals[0],
        "q25": q(0.25),
        "median": q(0.5),
        "q75": q(0.75),
        "max": vals[-1],
        "mean": round(statistics.fmean(vals), 1),
    }


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_manifest(afdb: Path) -> dict:
    path = afdb / "afdb_manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"source_url": SOURCE_URL, "steps": {}}


def update_manifest(afdb: Path, step: str, payload: dict) -> None:
    man = read_manifest(afdb)
    man.setdefault("steps", {})[step] = payload
    tmp = afdb / "afdb_manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=2, sort_keys=True))
    os.replace(tmp, afdb / "afdb_manifest.json")


def run(cmd: list[str], log: Path) -> None:
    print(" ".join(cmd), flush=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"[{utc_now()}] {' '.join(cmd)}\n")
        fh.flush()
        subprocess.run(cmd, check=True, stdout=fh, stderr=subprocess.STDOUT)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def remote_size_and_headers() -> tuple[int, str]:
    out = subprocess.run(
        ["curl", "-sIL", "-m", "60", SOURCE_URL], capture_output=True, text=True, check=True
    ).stdout
    sizes = [
        int(line.split(":", 1)[1]) for line in out.splitlines() if line.lower().startswith("content-length:")
    ]
    last_mod = [
        line.split(":", 1)[1].strip()
        for line in out.splitlines()
        if line.lower().startswith("last-modified:")
    ]
    if not sizes:
        raise RuntimeError("no Content-Length from the AFDB server")
    return sizes[-1], (last_mod[-1] if last_mod else "")


def cmd_download(args) -> None:
    afdb = Path(args.afdb)
    raw = afdb / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    size, last_mod = remote_size_and_headers()
    if size / 1e9 > MAX_ARCHIVE_GB:
        raise SystemExit(f"archive is {size / 1e9:.1f} GB, above the {MAX_ARCHIVE_GB} GB limit: stop")
    tar = raw / ARCHIVE_NAME
    if not (tar.exists() and tar.stat().st_size == size):
        subprocess.run(
            ["curl", "-fL", "-C", "-", "--retry", "5", "--retry-delay", "30", "-o", str(tar), SOURCE_URL],
            check=True,
        )
    if tar.stat().st_size != size:
        raise SystemExit(f"size mismatch: {tar.stat().st_size} != {size}")
    sha = sha256_file(tar)
    update_manifest(
        afdb,
        "download",
        {
            "source_url": SOURCE_URL,
            "archive": ARCHIVE_NAME,
            "version": "v6 (AFDB latest)",
            "server_last_modified": last_mod,
            "bytes": size,
            "sha256_archive": sha,
            "downloaded_or_checked_utc": utc_now(),
            "licence": "CC-BY-4.0 (per alphafold.ebi.ac.uk, Licence and attributions)",
        },
    )
    print(f"download ok: {tar} {size} bytes sha256 {sha}")


def read_model(text: str):
    """Parse one AFDB PDB text with gemmi. Returns (seq, ca (L,3) float32, plddt (L,)) or a reason string."""
    import gemmi

    st = gemmi.read_pdb_string(text)
    if len(st) == 0:
        return "no_model"
    chains = list(st[0])
    if len(chains) != 1:
        return "multichain"
    seq, ca, pl = [], [], []
    for res in chains[0]:
        if res.name not in STANDARD3:
            return "nonstandard"
        atom = res.find_atom("CA", "*")
        if atom is None:
            return "no_CA"
        info = gemmi.find_tabulated_residue(res.name)
        seq.append(info.one_letter_code.upper())
        ca.append((atom.pos.x, atom.pos.y, atom.pos.z))
        pl.append(atom.b_iso)
    if not seq:
        return "empty"
    return "".join(seq), np.asarray(ca, dtype=np.float32), np.asarray(pl, dtype=np.float32)


def parse_member(item):
    """item = (member name, bytes). Returns (reason, accession, record or None)."""
    name, data = item
    parsed = parse_member_name(name)
    if parsed is None:
        return "bad_name", None, None
    acc, frag, _ = parsed
    if frag != 1:
        return "fragment", acc, None
    if name.endswith(".gz"):
        data = gzip.decompress(data)
    got = read_model(data.decode("utf-8", errors="replace"))
    if isinstance(got, str):
        return got, acc, None
    seq, ca, pl = got
    verdict = chain_verdict(seq, pl)
    if verdict != "kept":
        return verdict, acc, None
    return (
        "kept",
        acc,
        {
            "accession": acc,
            "seq": seq,
            "length": len(seq),
            "mean_plddt": round(float(statistics.fmean(pl)), 2),
            "resolved_share": round(resolved_share(pl), 4),
            "ca": mask_plddt(ca, pl),
        },
    )


def _write_shard(path: Path, payload) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def cmd_parse(args) -> None:
    afdb = Path(args.afdb)
    shards = afdb / "parse_shards"
    shards.mkdir(parents=True, exist_ok=True)
    tar_path = afdb / "raw" / ARCHIVE_NAME
    if not tar_path.exists():
        raise SystemExit(f"missing {tar_path}; run download first")
    t0 = time.time()
    with tarfile.open(tar_path, "r:") as tf, mp.Pool(args.workers) as pool:
        batch, n_files = [], 0

        def flush(batch_items, sid):
            out = shards / f"shard_{sid:05d}.pkl"
            if out.exists():
                return
            results = pool.map(parse_member, batch_items, chunksize=32)
            counts = Counter(r for r, _, _ in results)
            recs = [rec for _, _, rec in results if rec is not None]
            names = [acc for _, acc, _ in results if acc is not None]
            _write_shard(out, {"counts": dict(counts), "records": recs, "accessions": names})
            print(
                f"shard {sid}: {len(batch_items)} files, kept {len(recs)}, {time.time() - t0:.0f}s",
                flush=True,
            )

        for member in tf:
            if not member.isfile():
                continue
            n_files += 1
            sid = (n_files - 1) // SHARD_FILES
            if (shards / f"shard_{sid:05d}.pkl").exists():
                continue  # resume: skip reading the data of finished shards
            batch.append((member.name, tf.extractfile(member).read()))
            if len(batch) == SHARD_FILES:
                flush(batch, sid)
                batch = []
        if batch:
            flush(batch, (n_files - 1) // SHARD_FILES)
    _merge_parse(afdb, shards, n_files)
    print(f"parse done: {n_files} files in {time.time() - t0:.0f}s")


def _merge_parse(afdb: Path, shards: Path, n_files: int) -> None:
    counts: Counter = Counter()
    accessions: list[str] = []
    kept_rows: list[dict] = []
    coords: dict[str, np.ndarray] = {}
    for sp in sorted(shards.glob("shard_*.pkl")):
        with open(sp, "rb") as fh:
            payload = pickle.load(fh)
        counts.update(payload["counts"])
        accessions.extend(payload["accessions"])
        for rec in payload["records"]:
            coords[rec["accession"]] = rec.pop("ca")
            kept_rows.append(rec)
    kept_rows.sort(key=lambda r: r["accession"])
    accessions_txt = "\n".join(sorted(set(accessions))) + "\n"
    (afdb / "accessions_all.txt").write_text(accessions_txt)
    with open(afdb / "candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["accession", "length", "mean_plddt", "resolved_share", "seq"])
        for r in kept_rows:
            w.writerow([r["accession"], r["length"], r["mean_plddt"], r["resolved_share"], r["seq"]])
    np.savez(afdb / "cand_coords.npz", **coords)
    step = {
        "files_in_archive": n_files,
        "fragment_files_skipped": counts.get("fragment", 0),
        "rejections": {k: v for k, v in counts.items() if k not in ("kept", "fragment")},
        "candidates_kept": len(kept_rows),
        "accession_list_sha256": sha256_text(accessions_txt),
        "accessions_all": len(set(accessions)),
        "accessions_A0A_prefix_TrEMBL_style": sum(1 for a in set(accessions) if a.startswith("A0A")),
        "length_distribution": length_quantiles([r["length"] for r in kept_rows]),
        "mean_plddt_distribution": length_quantiles([r["mean_plddt"] for r in kept_rows]),
        "utc": utc_now(),
    }
    update_manifest(afdb, "parse", step)
    print(json.dumps(step, indent=2))


def write_fasta(pairs, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for name, seq in pairs:
            fh.write(f">{name}\n{seq}\n")


def cmd_filter(args) -> None:
    afdb, p3 = Path(args.afdb), Path(args.p3)
    cands = read_csv(afdb / "candidates.csv")
    query = []
    split_of = {}
    for split in ("val", "test"):
        for c in read_csv(p3 / f"chains_{split}.csv"):
            query.append((c["chain_id"], c["seq"]))
            split_of[c["chain_id"]] = split
    write_fasta(query, afdb / "query_valtest.fasta")
    write_fasta([(c["accession"], c["seq"]) for c in cands], afdb / "cand.fasta")
    out = afdb / "homology_m8.tsv"
    tmp = afdb / "tmp_filter"
    cmd = [
        args.mmseqs,
        "easy-search",
        str(afdb / "query_valtest.fasta"),
        str(afdb / "cand.fasta"),
        str(out),
        str(tmp),
        "-s",
        "7.5",
        "-e",
        "10",
        "--max-seqs",
        "1000",
        "--threads",
        str(args.threads),
        "--format-output",
        M8_FORMAT,
    ]
    if not out.exists():
        run(cmd, log=afdb / "logs_filter.txt")
    rows = []
    with open(out, encoding="utf-8") as fh:
        for line in fh:
            q, t, e, qc, tc, pid, al, ql, tl = line.rstrip("\n").split("\t")
            rows.append(
                {
                    "query": q,
                    "target": t,
                    "evalue": e,
                    "qcov": qc,
                    "tcov": tc,
                    "pident": pid,
                    "split": split_of[q],
                }
            )
    best = removed_from_m8(rows)
    with open(afdb / "removed_homology.tsv", "w", encoding="utf-8") as fh:
        fh.write("accession\tquery\tsplit\tevalue\tqcov\ttcov\tpident\n")
        for t in sorted(best):
            r = best[t]
            fh.write(
                f"{t}\t{r['query']}\t{r['split']}\t{r['evalue']}\t{r['qcov']}\t{r['tcov']}\t{r['pident']}\n"
            )
    removed = set(best)
    (afdb / "removed_accessions.txt").write_text("".join(f"{a}\n" for a in sorted(removed)))
    by_split = Counter(best[t]["split"] for t in removed)
    hit_queries = len(
        {
            r["query"]
            for r in rows
            if r["target"] in removed
            and is_counted_relative(float(r["evalue"]), float(r["qcov"]), float(r["tcov"]))
        }
    )
    kept = [c for c in cands if c["accession"] not in removed]
    step = {
        "query_chains": len(query),
        "query_val": sum(1 for s in split_of.values() if s == "val"),
        "query_test": sum(1 for s in split_of.values() if s == "test"),
        "candidates_in": len(cands),
        "m8_rows": len(rows),
        "removed_total": len(removed),
        "removed_by_split_of_best_hit": dict(by_split),
        "validation_or_test_chains_with_a_counted_relative": hit_queries,
        "candidates_kept": len(kept),
        "mmseqs_command": " ".join(cmd),
        "rule": "E <= 1e-3 and (qcov >= 0.5 or tcov >= 0.5), query = val/test chain, target = candidate",
        "utc": utc_now(),
    }
    update_manifest(afdb, "filter", step)
    print(json.dumps(step, indent=2))


def cmd_cluster(args) -> None:
    afdb = Path(args.afdb)
    removed = set((afdb / "removed_accessions.txt").read_text().split())
    cands = read_csv(afdb / "candidates.csv")
    kept = [c for c in cands if c["accession"] not in removed]
    write_fasta([(c["accession"], c["seq"]) for c in kept], afdb / "kept.fasta")
    out_prefix = afdb / "clu"
    cmd = [
        args.mmseqs,
        "easy-cluster",
        str(afdb / "kept.fasta"),
        str(out_prefix),
        str(afdb / "tmp_cluster"),
        "--min-seq-id",
        "0.5",
        "-c",
        "0.8",
        "--cov-mode",
        "0",
        "-s",
        "7.5",
        "--threads",
        str(args.threads),
    ]
    if not (afdb / "clu_cluster.tsv").exists():
        run(cmd, log=afdb / "logs_cluster.txt")
    pairs = []
    with open(afdb / "clu_cluster.tsv", encoding="utf-8") as fh:
        for line in fh:
            rep, mem = line.rstrip("\n").split("\t")
            pairs.append((rep, mem))
    sizes = cluster_reps(pairs)
    with open(afdb / "reps.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["accession", "c50"])
        for rep in sorted(sizes):
            w.writerow([rep, sizes[rep]])
    step = {
        "candidates_before_cluster": len(kept),
        "clusters_50pct": len(sizes),
        "cluster_size_distribution": length_quantiles(list(sizes.values())),
        "mmseqs_command": " ".join(cmd),
        "utc": utc_now(),
    }
    update_manifest(afdb, "cluster", step)
    print(json.dumps(step, indent=2))


def cmd_finalize(args) -> None:
    afdb = Path(args.afdb)
    cands = {c["accession"]: c for c in read_csv(afdb / "candidates.csv")}
    reps = read_csv(afdb / "reps.csv")
    coords_npz = np.load(afdb / "cand_coords.npz")
    out_csv = afdb / "chains_afdb.csv"
    rows, arrays = [], {}
    for i, r in enumerate(reps):
        acc = r["accession"]
        c = cands[acc]
        cid = chain_id(i)
        rows.append([cid, acc, c["length"], c["mean_plddt"], c["resolved_share"], r["c50"], c["seq"]])
        arrays[cid] = np.asarray(coords_npz[acc], dtype=np.float32)
        assert arrays[cid].shape == (int(c["length"]), 3)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["chain_id", "uniprot", "length", "mean_plddt", "resolved_share", "c50", "seq"])
        w.writerows(rows)
    np.savez(afdb / "coords_afdb.npz", **arrays)
    # leakage audit: the final pool must contain no counted relative of a validation or test chain
    removed = set((afdb / "removed_accessions.txt").read_text().split())
    final_accs = {r[1] for r in rows}
    assert not (final_accs & removed), "removed accession in final pool"
    nan_share = float(np.mean([np.isnan(a[:, 0]).mean() for a in arrays.values()])) if arrays else 0.0
    lengths = [int(r[2]) for r in rows]
    step = {
        "chains": len(rows),
        "length_distribution": length_quantiles(lengths),
        "c50_distribution": length_quantiles([int(r[5]) for r in rows]),
        "mean_plddt_distribution": length_quantiles([float(r[3]) for r in rows]),
        "mean_resolved_share": round(statistics.fmean(float(r[4]) for r in rows), 4) if rows else 0.0,
        "mean_nan_residue_share": round(nan_share, 4),
        "sha256_chains_csv": sha256_file(out_csv),
        "accession_list_sha256": sha256_file(afdb / "accessions_all.txt"),
        "sha256_coords_npz": sha256_file(afdb / "coords_afdb.npz"),
        "removed_accessions_sha256": sha256_file(afdb / "removed_accessions.txt"),
        "utc": utc_now(),
    }
    update_manifest(afdb, "finalize", step)
    print(json.dumps(step, indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--afdb", required=True, help="output folder, e.g. $E/fold-recall/p3/afdb")
    p = sub.add_parser("download", parents=[common])
    p.set_defaults(fn=cmd_download)
    p = sub.add_parser("parse", parents=[common])
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(fn=cmd_parse)
    p = sub.add_parser("filter", parents=[common])
    p.add_argument("--p3", required=True, help="folder with chains_val.csv and chains_test.csv")
    p.add_argument("--mmseqs", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.set_defaults(fn=cmd_filter)
    p = sub.add_parser("cluster", parents=[common])
    p.add_argument("--mmseqs", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.set_defaults(fn=cmd_cluster)
    p = sub.add_parser("finalize", parents=[common])
    p.add_argument("--p3", required=True)
    p.set_defaults(fn=cmd_finalize)
    args = ap.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
