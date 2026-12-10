"""Backbone coordinates (N, CA, C) for the chains of the part-3 data, with the same chains and the same rules.

    python scripts/p4_build_backbone.py {pdb|afdb|verify} --p3 DIR --out DIR [--workers N]
        [--afdb-dir afdb_big]

Chains are re-read with the rules of build_p3_data.parse_entry / build_p3_afdb.read_model (AFDB pLDDT < 70 is
NaN; a residue without CA is NaN in all three atoms). verify requires the CA slice to equal the existing
C-alpha array (1e-3 A, NaN where NaN) and exits 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
LENGTH = (30, 256)
MIN_RESOLVED = 0.90
AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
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
PLDDT_MIN = 70.0
TOL = 1e-3
MAX_WORKERS = 16
NAME_RE = re.compile(r"^AF-([A-Z0-9]+)-F(\d+)-model_v(\d+)\.pdb(\.gz)?$")
ARCHIVE = "swissprot_pdb_v6.tar"


class ChainRejected(ValueError):
    """A chain that the part-3 rules would not have kept. Raised, never guessed around."""


# pure functions (tested)


def pos(atom) -> tuple[float, float, float]:
    return (atom.pos.x, atom.pos.y, atom.pos.z)


def atom_of_pdb(residue, name: str):
    """No altloc, else altloc A: the rule of build_p3_data.parse_entry."""
    atom = residue.find_atom(name, "\0")
    if atom is None:
        atom = residue.find_atom(name, "A")
    return atom


def backbone_of_chain(chain, seq: str) -> tuple[np.ndarray, int]:
    """(L,3,3) float32 array of N, CA, C per residue for one gemmi polymer chain, and the orphan count.

    Indexing, altloc rule and the microheterogeneity rule are those of build_p3_data.parse_entry.
    """
    coords = np.full((len(seq), 3, 3), np.nan, dtype=np.float32)
    orphans = 0
    for residue in chain.get_polymer():
        if residue.seqid.num is None or residue.label_seq is None:
            continue
        index = residue.label_seq - 1
        if not 0 <= index < len(seq):
            continue
        ca = atom_of_pdb(residue, "CA")
        if ca is None:
            if atom_of_pdb(residue, "N") is not None or atom_of_pdb(residue, "C") is not None:
                orphans += 1
            continue
        if np.isfinite(coords[index, 1, 0]):  # two residues on one sequence position (microheterogeneity)
            raise ChainRejected("microheterogeneity")
        coords[index, 1] = pos(ca)
        for slot, name in ((0, "N"), (2, "C")):
            atom = atom_of_pdb(residue, name)
            if atom is not None:
                coords[index, slot] = pos(atom)
    return coords, orphans


def afdb_model(text: str) -> tuple[str, np.ndarray]:
    """Sequence, (L,3,3) float32 N/CA/C and pLDDT (L,) of one AFDB PDB text, with the rules of build_p3_afdb.read_model.

    Residues with pLDDT < 70 are NaN in all three atoms (the mask of build_p3_afdb.mask_plddt, applied to N and C too).
    """
    import gemmi

    structure = gemmi.read_pdb_string(text)
    if len(structure) == 0:
        raise ChainRejected("no_model")
    chains = list(structure[0])
    if len(chains) != 1:
        raise ChainRejected("multichain")
    seq, rows, plddt = [], [], []
    for residue in chains[0]:
        if residue.name not in STANDARD3:
            raise ChainRejected("nonstandard")
        ca = residue.find_atom("CA", "*")
        if ca is None:
            raise ChainRejected("no_CA")
        info = gemmi.find_tabulated_residue(residue.name)
        seq.append(info.one_letter_code.upper())
        row = np.full((3, 3), np.nan, dtype=np.float32)
        row[1] = pos(ca)
        for slot, name in ((0, "N"), (2, "C")):
            atom = residue.find_atom(name, "*")
            if atom is not None:
                row[slot] = pos(atom)
        rows.append(row)
        plddt.append(ca.b_iso)
    if not seq:
        raise ChainRejected("empty")
    backbone = np.asarray(rows, dtype=np.float32)
    values = np.asarray(plddt, dtype=np.float32)
    backbone[values < PLDDT_MIN] = np.nan
    return "".join(seq), backbone, values


def parse_member_name(name: str) -> tuple[str, int, int] | None:
    """(accession, fragment, version) of an AFDB member name, or None."""
    match = NAME_RE.match(os.path.basename(name))
    if not match:
        return None
    return match.group(1), int(match.group(2)), int(match.group(3))


def summary(arrays: dict[str, np.ndarray]) -> dict:
    """Residue counts over a set of (L,3,3) arrays."""
    total = ca_ok = n_missing = c_missing = ca_no_nc = nan_ca_with_nc = partial = 0
    for a in arrays.values():
        finite = np.isfinite(a)
        n_ok = finite[:, 0].all(axis=1)
        ca = finite[:, 1].all(axis=1)
        c_ok = finite[:, 2].all(axis=1)
        total += a.shape[0]
        ca_ok += int(ca.sum())
        n_missing += int((ca & ~n_ok).sum())
        c_missing += int((ca & ~c_ok).sum())
        ca_no_nc += int((ca & ~(n_ok & c_ok)).sum())
        nan_ca_with_nc += int((~ca & (n_ok | c_ok)).sum())
        partial += int((finite.any(axis=(1, 2)) & ~finite.all(axis=(1, 2))).sum())
    return {
        "chains": len(arrays),
        "residues": total,
        "residues_with_CA": ca_ok,
        "residues_without_CA": total - ca_ok,
        "CA_without_N": n_missing,
        "CA_without_C": c_missing,
        "CA_without_N_or_C": ca_no_nc,
        "NC_present_without_CA": nan_ca_with_nc,
        "partially_finite_residues": partial,
    }


def compare_ca(old: np.ndarray, new: np.ndarray) -> dict:
    """Compare an existing (L,3) C-alpha array with the CA slice of a new (L,3,3) array."""
    if old.shape[0] != new.shape[0] or new.shape[1:] != (3, 3) or old.shape[1] != 3:
        return {
            "shape_mismatch": 1,
            "nan_mismatch": 0,
            "value_mismatch": 0,
            "max_abs_diff": float("nan"),
            "compared": 0,
        }
    ca = new[:, 1, :]
    old_fin, new_fin = np.isfinite(old), np.isfinite(ca)
    nan_mismatch = int(np.count_nonzero(old_fin != new_fin))
    both = old_fin & new_fin
    if both.any():
        diff = np.abs(old[both].astype(np.float64) - ca[both].astype(np.float64))
        max_diff = float(diff.max())
        value_mismatch = int(np.count_nonzero(diff >= TOL))
    else:
        max_diff, value_mismatch = 0.0, 0
    return {
        "shape_mismatch": 0,
        "nan_mismatch": nan_mismatch,
        "value_mismatch": value_mismatch,
        "max_abs_diff": max_diff,
        "compared": int(both.sum()),
    }


# helpers


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def afdb_outputs(afdb_dir: str) -> tuple[str, str]:
    """(backbone file, manifest file) written for an AFDB pool folder. The default pool keeps coords_bb_afdb.npz and manifest.json."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", afdb_dir):
        raise SystemExit(f"--afdb-dir must be a folder name inside --p3, not {afdb_dir!r}")
    if afdb_dir == "afdb":
        return "coords_bb_afdb.npz", "manifest.json"
    return f"coords_bb_{afdb_dir}.npz", f"manifest_{afdb_dir}.json"


def update_manifest(out: Path, step: str, payload: dict, name: str = "manifest.json") -> None:
    path = out / name
    manifest = json.loads(path.read_text()) if path.exists() else {"steps": {}}
    manifest.setdefault("steps", {})[step] = payload
    tmp = out / f"{name}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    os.replace(tmp, path)


def workers_arg(value: str) -> int:
    number = int(value)
    if not 1 <= number <= MAX_WORKERS:
        raise argparse.ArgumentTypeError(f"--workers must be between 1 and {MAX_WORKERS} (shared node)")
    return number


# pdb


def read_pdb_entry(path: Path) -> tuple[str, np.ndarray, int]:
    """(sequence, (L,3,3) backbone, orphan count) of the one protein chain of an mmCIF entry, as parse_entry selects it."""
    import gemmi

    with gzip.open(path, "rt") as fh:
        doc = gemmi.cif.read_string(fh.read())
    structure = gemmi.make_structure_from_block(doc.sole_block())
    structure.setup_entities()
    if len(structure) < 1:
        raise ChainRejected("no model")
    polymers = [ch for ch in structure[0] if len(ch.get_polymer()) > 0]
    if len(polymers) != 1:
        raise ChainRejected("not one polymer chain")
    chain = polymers[0]
    entity = structure.get_entity_of(chain.get_polymer())
    if entity is None or not entity.full_sequence:
        raise ChainRejected("no entity sequence")
    letters = []
    for name in entity.full_sequence:
        info = gemmi.find_tabulated_residue(name)
        letters.append(info.one_letter_code.upper() if info and info.one_letter_code != " " else "X")
    seq = "".join(letters)
    if not (LENGTH[0] <= len(seq) <= LENGTH[1]) or set(seq) - AA20:
        raise ChainRejected("length or non-standard residue")
    coords, orphans = backbone_of_chain(chain, seq)
    resolved = int(np.isfinite(coords[:, 1, 0]).sum())
    if resolved < LENGTH[0] or resolved < MIN_RESOLVED * len(seq):
        raise ChainRejected("too few resolved residues")
    return seq, coords, orphans


def pdb_task(task: tuple[str, str]):
    pdb_id, path = task
    try:
        seq, coords, orphans = read_pdb_entry(Path(path))
        return ("ok", seq, coords, orphans)
    except Exception as error:  # reported and the split is not written
        return ("error", f"{type(error).__name__}: {error}")


def cmd_pdb(args: argparse.Namespace) -> int:
    p3, out = Path(args.p3), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = False
    for split in SPLITS:
        rows = read_csv(p3 / f"chains_{split}.csv")
        tasks = [(row["pdb_id"], str(p3 / "raw" / f"{row['pdb_id']}.cif.gz")) for row in rows]
        with mp.Pool(args.workers) as pool:
            results = pool.map(pdb_task, tasks, chunksize=32)
        arrays: dict[str, np.ndarray] = {}
        errors, mismatches, length_bad, orphans = [], [], [], 0
        for row, result in zip(rows, results, strict=True):
            if result[0] != "ok":
                errors.append((row["chain_id"], row["pdb_id"], result[1]))
                continue
            _, seq, coords, n_orphan = result
            if seq != row["seq"]:
                mismatches.append(row["chain_id"])
                continue
            if coords.shape[0] != int(row["length"]):
                length_bad.append(row["chain_id"])
                continue
            arrays[row["chain_id"]] = coords
            orphans += n_orphan
        counts = {
            "csv_chains": len(rows),
            "errors": len(errors),
            "sequence_mismatch": len(mismatches),
            "length_mismatch": len(length_bad),
        }
        print(f"{split}: {counts}", flush=True)
        for item in errors[:20]:
            print(f"  error {item}", flush=True)
        if errors or mismatches or length_bad:
            failed = True
            continue
        np.savez_compressed(out / f"coords_bb_{split}.npz", **arrays)
        stats = summary(arrays)
        update_manifest(
            out,
            f"pdb_{split}",
            {
                **counts,
                **stats,
                "orphan_residues_read": orphans,
                "source": "raw/<pdb_id>.cif.gz via build_p3_data.parse_entry rules",
                "utc": utc_now(),
            },
        )
    return 1 if failed else 0


# afdb


def afdb_task(item: tuple[str, str, bytes]):
    accession, name, data = item
    try:
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        seq, backbone, plddt = afdb_model(data.decode("utf-8", errors="replace"))
        return ("ok", accession, seq, backbone)
    except Exception as error:
        return ("error", accession, f"{type(error).__name__}: {error}")


def afdb_members(tar_path: Path, wanted: set[str]):
    """Yield (accession, member name, bytes) for the fragment-1 member of every wanted accession."""
    with tarfile.open(tar_path, "r:") as tf:
        for member in tf:
            if not member.isfile():
                continue
            parsed = parse_member_name(member.name)
            if parsed is None or parsed[1] != 1 or parsed[0] not in wanted:
                continue
            yield parsed[0], member.name, tf.extractfile(member).read()


def cmd_afdb(args: argparse.Namespace) -> int:
    p3, out = Path(args.p3), Path(args.out)
    afdb = p3 / args.afdb_dir
    bb_name, manifest_name = afdb_outputs(args.afdb_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(afdb / "chains_afdb.csv")
    by_acc = {row["uniprot"]: row for row in rows}
    if len(by_acc) != len(rows):
        raise SystemExit("duplicate uniprot accession in chains_afdb.csv")
    tar_path = afdb / "raw" / ARCHIVE
    arrays: dict[str, np.ndarray] = {}
    seen: set[str] = set()
    errors, mismatches = [], []
    with mp.Pool(args.workers) as pool:
        for status, accession, *rest in pool.imap(
            afdb_task, afdb_members(tar_path, set(by_acc)), chunksize=16
        ):
            seen.add(accession)
            if status != "ok":
                errors.append((accession, rest[0]))
                continue
            seq, backbone = rest
            row = by_acc[accession]
            if seq != row["seq"] or backbone.shape[0] != int(row["length"]):
                mismatches.append(accession)
                continue
            arrays[row["chain_id"]] = backbone
    missing = sorted(set(by_acc) - seen)
    counts = {
        "csv_chains": len(rows),
        "found": len(seen),
        "missing_members": len(missing),
        "errors": len(errors),
        "sequence_or_length_mismatch": len(mismatches),
    }
    print(f"afdb: {counts}", flush=True)
    for item in errors[:20]:
        print(f"  error {item}", flush=True)
    if missing or errors or mismatches or len(arrays) != len(rows):
        print(f"stop: {missing[:10]}", flush=True)
        return 1
    np.savez_compressed(out / bb_name, **arrays)
    update_manifest(
        out,
        "afdb",
        {
            **counts,
            **summary(arrays),
            "source": f"{args.afdb_dir}/raw/{ARCHIVE} fragment F1, pLDDT<70 masked",
            "utc": utc_now(),
        },
        manifest_name,
    )
    return 0


# verify


def cmd_verify(args: argparse.Namespace) -> int:
    p3, out = Path(args.p3), Path(args.out)
    bb_name, manifest_name = afdb_outputs(args.afdb_dir)
    jobs = (
        []
        if args.afdb_dir != "afdb"
        else [
            (split, p3 / f"coords_{split}.npz", out / f"coords_bb_{split}.npz", p3 / f"chains_{split}.csv")
            for split in SPLITS
        ]
    )
    jobs.append(
        (
            "afdb",
            p3 / args.afdb_dir / "coords_afdb.npz",
            out / bb_name,
            p3 / args.afdb_dir / "chains_afdb.csv",
        )
    )
    total_mismatch = 0
    report: dict[str, dict] = {}
    for name, old_path, new_path, csv_path in jobs:
        chain_ids = {row["chain_id"] for row in read_csv(csv_path)}
        totals = {
            "chains": 0,
            "residues": 0,
            "nan_mismatch": 0,
            "value_mismatch": 0,
            "shape_mismatch": 0,
            "max_abs_diff": 0.0,
            "compared_values": 0,
        }
        with np.load(old_path) as old_npz, np.load(new_path) as new_npz:
            if set(old_npz.files) != chain_ids or set(new_npz.files) != chain_ids:
                totals["key_mismatch"] = 1
            for key in new_npz.files:
                new = new_npz[key]
                old = old_npz[key] if key in old_npz.files else np.empty((0, 3), dtype=np.float32)
                result = compare_ca(old, new)
                totals["chains"] += 1
                totals["residues"] += int(new.shape[0])
                totals["nan_mismatch"] += result["nan_mismatch"]
                totals["value_mismatch"] += result["value_mismatch"]
                totals["shape_mismatch"] += result["shape_mismatch"]
                totals["max_abs_diff"] = max(totals["max_abs_diff"], result["max_abs_diff"])
                totals["compared_values"] += result["compared"]
                if new.dtype != np.float32:
                    totals["shape_mismatch"] += 1
        mismatch = (
            totals["nan_mismatch"]
            + totals["value_mismatch"]
            + totals["shape_mismatch"]
            + totals.get("key_mismatch", 0)
        )
        total_mismatch += mismatch
        totals["mismatches"] = mismatch
        totals["file_bytes"] = new_path.stat().st_size
        totals["sha256"] = sha256_file(new_path)
        report[name] = totals
        print(f"{name}: {totals}", flush=True)
    update_manifest(
        out,
        "verify",
        {
            "result": report,
            "total_mismatches": total_mismatch,
            "tolerance_A": TOL,
            "rule": "CA equals the existing C-alpha where finite, NaN where NaN",
            "utc": utc_now(),
        },
        manifest_name,
    )
    print(f"total mismatches: {total_mismatch}", flush=True)
    return 0 if total_mismatch == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn, default_workers in (
        ("pdb", cmd_pdb, 12),
        ("afdb", cmd_afdb, 8),
        ("verify", cmd_verify, None),
    ):
        p = sub.add_parser(name)
        p.add_argument("--p3", required=True, help="part-3 folder")
        p.add_argument("--out", required=True, help="output folder, e.g. p3/bb")
        if default_workers is not None:
            p.add_argument("--workers", type=workers_arg, default=default_workers)
        if name in ("afdb", "verify"):
            p.add_argument(
                "--afdb-dir",
                default="afdb",
                help="AFDB pool folder inside --p3 (default afdb; e.g. afdb_big)",
            )
        p.set_defaults(run=fn)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
