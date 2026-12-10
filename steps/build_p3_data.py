"""Build the structure data of arm S (PROTOCOL.md, part 3): RCSB entries to chain tables and C-alpha arrays.

    python scripts/build_p3_data.py {ids|fetch|parse|finalize} --out-dir <dir> [--workers 8]

Run the subcommands in order; fetch is resumable. Writes `chains_<split>.csv` and `coords_<split>.npz`.
The test split is built once and only its chains are listed; no choice is made on it.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

WINDOWS = {
    "train": ("1990-01-01", "2023-12-31"),
    "val": ("2024-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2026-12-31"),
}
LENGTH = (30, 256)
RESOLUTION = 3.0
MIN_RESOLVED = 0.90
AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL = "https://data.rcsb.org/graphql"
CIF = "https://files.rcsb.org/download/{}.cif.gz"
CLUSTER = "https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-{}.txt"


def post(url: str, body: dict, retries: int = 4) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as response:
                return json.load(response)
        except Exception:  # network hiccup: wait and retry, then fail loudly
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def text_node(attribute: str, operator: str, value) -> dict:
    return {
        "type": "terminal",
        "service": "text",
        "parameters": {"attribute": attribute, "operator": operator, "value": value},
    }


def search_ids(date_from: str, date_to: str) -> list[str]:
    nodes = [
        text_node("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
        text_node("rcsb_entry_info.polymer_entity_count", "equals", 1),
        text_node("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 1),
        text_node(
            "rcsb_entry_info.deposited_polymer_monomer_count",
            "range",
            {"from": LENGTH[0], "to": LENGTH[1], "include_lower": True, "include_upper": True},
        ),
        text_node("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        text_node("rcsb_entry_info.resolution_combined", "less_or_equal", RESOLUTION),
        text_node(
            "rcsb_accession_info.initial_release_date",
            "range",
            {"from": date_from, "to": date_to, "include_lower": True, "include_upper": True},
        ),
    ]
    ids: list[str] = []
    start = 0
    while True:
        body = {
            "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
            "return_type": "entry",
            "request_options": {
                "paginate": {"start": start, "rows": 5000},
                "results_verbosity": "compact",
                "sort": [{"sort_by": "rcsb_accession_info.initial_release_date", "direction": "asc"}],
            },
        }
        result = post(SEARCH, body)
        page = result.get("result_set", [])
        ids += [str(item) for item in page]
        start += len(page)
        if not page or start >= result["total_count"]:
            return ids


def entry_info(ids: list[str]) -> list[dict]:
    query = (
        "query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id rcsb_entry_info{resolution_combined "
        "deposited_polymer_monomer_count} rcsb_accession_info{initial_release_date}}}"
    )
    out = []
    for i in range(0, len(ids), 400):
        for entry in post(GRAPHQL, {"query": query, "variables": {"ids": ids[i : i + 400]}})["data"][
            "entries"
        ]:
            if entry is None:
                continue
            res = entry["rcsb_entry_info"]["resolution_combined"]
            out.append(
                {
                    "id": entry["rcsb_id"],
                    "resolution": min(res) if res else float("nan"),
                    "release": entry["rcsb_accession_info"]["initial_release_date"][:10],
                    "length": entry["rcsb_entry_info"]["deposited_polymer_monomer_count"],
                }
            )
    return out


def cmd_ids(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, (lo, hi) in WINDOWS.items():
        ids = search_ids(lo, hi)
        info = entry_info(ids)
        with open(out / f"ids_{split}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "resolution", "release", "length"])
            writer.writeheader()
            writer.writerows(info)
        print(
            f"{split}: {len(ids)} entries from the search, {len(info)} with data-API records "
            f"({lo} to {hi}); queried {time.strftime('%F %T')}"
        )
    return 0


def fetch_one(entry_id: str, raw: Path) -> str:
    target = raw / f"{entry_id}.cif.gz"
    if target.exists() and target.stat().st_size > 0:
        return "kept"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(CIF.format(entry_id), timeout=120) as response:
                payload = response.read()
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(payload)
            tmp.rename(target)
            return "fetched"
        except Exception:
            time.sleep(2 * (attempt + 1))
    return "failed"


def cmd_fetch(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    ids = []
    for split in WINDOWS:
        with open(out / f"ids_{split}.csv", newline="", encoding="utf-8") as handle:
            ids += [row["id"] for row in csv.DictReader(handle)]
    counts = {"kept": 0, "fetched": 0, "failed": 0}
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for done, status in enumerate(pool.map(lambda i: fetch_one(i, raw), ids), start=1):
            counts[status] += 1
            if done % 1000 == 0:
                print(f"{time.strftime('%T')} {done}/{len(ids)} {counts}", flush=True)
    print(f"done {counts}")
    return 0 if not counts["failed"] else 1


def parse_entry(path: Path) -> dict | None:
    """sequence and C-alpha coordinates of the one protein chain of an entry, or None with a reason in `.reason`."""
    import gemmi

    doc = gemmi.cif.read_string(gzip.open(path, "rt").read())
    block = doc.sole_block()
    structure = gemmi.make_structure_from_block(block)
    structure.setup_entities()
    if len(structure) < 1:
        return {"reason": "no model"}
    polymers = [
        ch for ch in structure[0] if len(ch.get_polymer()) > 0
    ]  # ligands and waters may sit in other chains
    if len(polymers) != 1:
        return {"reason": "not one polymer chain"}
    chain = polymers[0]
    entity = structure.get_entity_of(chain.get_polymer())
    if entity is None or not entity.full_sequence:
        return {"reason": "no entity sequence"}
    # full sequence as one-letter codes from the three-letter names of the entity
    letters = []
    for name in entity.full_sequence:
        info = gemmi.find_tabulated_residue(name)
        letters.append(info.one_letter_code.upper() if info and info.one_letter_code != " " else "X")
    seq = "".join(letters)
    if not (LENGTH[0] <= len(seq) <= LENGTH[1]) or set(seq) - AA20:
        return {"reason": "length or non-standard residue"}
    coords = np.full((len(seq), 3), np.nan, dtype=np.float32)
    for residue in chain.get_polymer():
        if residue.seqid.num is None or residue.label_seq is None:
            continue
        index = residue.label_seq - 1
        if not 0 <= index < len(seq):
            continue
        atom = residue.find_atom("CA", "\0") or residue.find_atom(
            "CA", "A"
        )  # no altloc, else altloc A (as registered)
        if atom is None:
            continue
        if np.isfinite(coords[index, 0]):  # two residues on one sequence position (microheterogeneity)
            return {"reason": "microheterogeneity"}
        coords[index] = (atom.pos.x, atom.pos.y, atom.pos.z)
    resolved = int(np.isfinite(coords[:, 0]).sum())
    if resolved < LENGTH[0] or resolved < MIN_RESOLVED * len(seq):
        return {"reason": "too few resolved residues"}
    return {"seq": seq, "coords": coords}


def parse_row(task: tuple[str, str]) -> dict:
    entry_id, raw = task
    try:
        return parse_entry(Path(raw) / f"{entry_id}.cif.gz")
    except Exception as error:  # a file that cannot be read is dropped and counted, never guessed at
        return {"reason": f"unreadable: {type(error).__name__}"}


def cmd_parse(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    for split in WINDOWS:
        with open(out / f"ids_{split}.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        with cf.ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(parse_row, [(row["id"], str(out / "raw")) for row in rows], chunksize=50))
        kept, reasons = [], {}
        for row, result in zip(rows, results, strict=True):
            if "reason" in result:
                reasons[result["reason"]] = reasons.get(result["reason"], 0) + 1
                continue
            kept.append({**row, "seq": result["seq"], "coords": result["coords"]})
        np.save(out / f"parsed_{split}.npy", np.array(kept, dtype=object), allow_pickle=True)
        print(f"{split}: {len(rows)} entries, {len(kept)} chains kept; dropped {reasons}", flush=True)
    return 0


def read_clusters(identity: int, cache: Path) -> dict[str, int]:
    """entity id (e.g. '1ABC_1') -> cluster number, from the RCSB file for this identity level."""
    target = cache / f"clusters-by-entity-{identity}.txt"
    if not target.exists():
        with urllib.request.urlopen(CLUSTER.format(identity), timeout=300) as response:
            target.write_bytes(response.read())
    mapping: dict[str, int] = {}
    for number, line in enumerate(io.StringIO(target.read_text()), start=1):
        for member in line.split():
            mapping[member.upper()] = number
    return mapping


def cmd_finalize(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    c95, c30 = read_clusters(95, out), read_clusters(30, out)
    for split in WINDOWS:
        chains = list(np.load(out / f"parsed_{split}.npy", allow_pickle=True))
        for chain in chains:
            entity = f"{chain['id'].upper()}_1"
            chain["c95"], chain["c30"] = c95.get(entity, -1), c30.get(entity, -1)
        missing = sum(1 for chain in chains if chain["c95"] < 0 or chain["c30"] < 0)
        if split != "test":  # one chain per 95% cluster, the best resolution
            best: dict[int, dict] = {}
            for chain in chains:
                key = chain["c95"] if chain["c95"] >= 0 else f"alone-{chain['id']}"
                if key not in best or float(chain["resolution"]) < float(best[key]["resolution"]):
                    best[key] = chain
            chains = sorted(best.values(), key=lambda c: c["id"])
        for number, chain in enumerate(chains):
            chain["chain_id"] = f"{split}{number:05d}"
        with open(out / f"chains_{split}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["chain_id", "pdb_id", "release", "resolution", "length", "resolved", "c95", "c30", "seq"]
            )
            for chain in chains:
                writer.writerow(
                    [
                        chain["chain_id"],
                        chain["id"],
                        chain["release"],
                        f"{float(chain['resolution']):.2f}",
                        len(chain["seq"]),
                        int(np.isfinite(chain["coords"][:, 0]).sum()),
                        chain["c95"],
                        chain["c30"],
                        chain["seq"],
                    ]
                )
        np.savez_compressed(out / f"coords_{split}.npz", **{c["chain_id"]: c["coords"] for c in chains})
        print(f"{split}: {len(chains)} chains ({missing} had no RCSB cluster id before the reduction)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in (
        ("ids", cmd_ids),
        ("fetch", cmd_fetch),
        ("parse", cmd_parse),
        ("finalize", cmd_finalize),
    ):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", required=True)
        if name in ("fetch", "parse"):
            p.add_argument("--workers", type=int, default=8 if name == "fetch" else 16)
        p.set_defaults(run=fn)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
