"""Calibrate the corpus search: how often it finds sequences that are certainly on the web, and shuffles that cannot be.

Usage:
  calibrate_corpus_search.py --out DIR [--index v4_olmo-mix-1124_llama] [--windows 8,12,16,24] [--stride 12]
                             [--max-requests 1200] [--no-verify] [--yes]

A window length is usable when its hit rate on shuffles is close to zero; the hit rate on positives is then
a LOWER bound on sensitivity. Only public sequences are sent, and nothing is sent without --yes.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from foldrecall import corpus_search as cs

SEED = 20261208
UNIPROT = "https://rest.uniprot.org/uniprotkb/{acc}.fasta"
EXAMPLES = (("ubiquitin", 12, 24), ("gfp", 12, 24))  # (control, window, start) whose tokens are printed


@dataclass(frozen=True)
class Control:
    name: str
    accession: str
    first: int  # 1-based, inclusive, UniProt canonical numbering
    last: int
    note: str
    canonical: str  # the full UniProt canonical sequence

    @property
    def segment(self) -> str:
        return self.canonical[self.first - 1 : self.last]


CONTROLS = (
    Control(
        "ubiquitin",
        "P0CG47",
        1,
        76,
        "UBB_HUMAN polyubiquitin-B, first ubiquitin unit (mature ubiquitin)",
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGMQIFVKTLTGKTITLEVEPSD"
        "TIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRL"
        "IFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGC",
    ),
    Control(
        "insulin_b",
        "P01308",
        25,
        54,
        "INS_HUMAN insulin B chain",
        "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSI"
        "CSLYQLENYCN",
    ),
    Control(
        "gfp",
        "P42212",
        1,
        64,
        "GFP_AEQVI green fluorescent protein, residues 1-64",
        "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTI"
        "FFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLP"
        "DNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK",
    ),
    Control(
        "lysozyme",
        "P00698",
        19,
        82,
        "LYSC_CHICK hen egg-white lysozyme, mature chain residues 19-82",
        "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIP"
        "CSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
    ),
    Control(
        "hb_alpha",
        "P69905",
        2,
        65,
        "HBA_HUMAN haemoglobin alpha, mature chain residues 2-65",
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVN"
        "FKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR",
    ),
    Control(
        "bpti",
        "P00974",
        36,
        93,
        "BPT1_BOVIN aprotinin (BPTI), mature chain",
        "MKMSRLCLSVALLVLLGTLAASTPGCDTSNQAKAQRPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKRNNFKSAEDCMRTCGGAIGPW"
        "ENL",
    ),
    Control(
        "myoglobin",
        "P02185",
        2,
        65,
        "MYG_PHYMC sperm whale myoglobin, residues 2-65",
        "MVLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASEDLKKHGVTVLTALGAILKKKGHHEAELKPLAQSHATK"
        "HKIPIKYLEFISEAIIHVLHSRHPGDFGADAQGAMNKALELFRKDIAAKYKELGYQG",
    ),
    Control(
        "b2m",
        "P61769",
        21,
        84,
        "B2MG_HUMAN beta-2-microglobulin, mature chain residues 21-84",
        "MSRSVALAVLALLSLSGLEAIQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEY"
        "ACRVNHVTLSQPKIVKWDRDM",
    ),
)


def shuffled(seq: str, seed: int) -> str:
    """A composition-preserving shuffle; reshuffled (same generator) in the unlikely case it equals seq."""
    rng = random.Random(seed)
    letters = list(seq)
    while True:
        rng.shuffle(letters)
        out = "".join(letters)
        if out != seq:
            return out


def control_sequences() -> list[dict]:
    rows = []
    for number, control in enumerate(CONTROLS):
        if set(control.canonical) - cs.AA20 or not 1 <= control.first < control.last <= len(
            control.canonical
        ):
            raise ValueError(f"control {control.name} is malformed")
        rows.append(
            {
                "id": control.name,
                "kind": "positive",
                "accession": control.accession,
                "range": f"{control.first}-{control.last}",
                "note": control.note,
                "seq": control.segment,
            }
        )
        rows.append(
            {
                "id": f"{control.name}_shuf",
                "kind": "shuffle",
                "accession": control.accession,
                "range": f"{control.first}-{control.last}",
                "note": f"shuffle, seed {SEED + number}",
                "seq": shuffled(control.segment, SEED + number),
            }
        )
    return rows


def verify_uniprot() -> None:
    """Fetch each canonical sequence again and stop on any difference (UniProt entries are versioned)."""
    with httpx.Client(timeout=30, headers={"User-Agent": cs.USER_AGENT}) as client:
        for control in CONTROLS:
            response = client.get(UNIPROT.format(acc=control.accession))
            response.raise_for_status()
            lines = response.text.strip().splitlines()
            if "".join(lines[1:]) != control.canonical:
                raise SystemExit(
                    f"UniProt {control.accession} differs from the sequence fixed in this script"
                )
            print(f"uniprot {control.accession} matches ({lines[0][:70]})")


def table(summaries: list[dict], kinds: dict[str, str]) -> list[dict]:
    """Per form and window length: window hit rate and sequence detection, for positives and shuffles."""
    out = []
    keys = sorted({(row["form"], row["w"]) for row in summaries}, key=lambda k: (cs.FORMS.index(k[0]), k[1]))
    for form, w in keys:
        row: dict = {"form": form, "w": w}
        for kind in ("positive", "shuffle"):
            group = [r for r in summaries if (r["form"], r["w"]) == (form, w) and kinds[r["id"]] == kind]
            counted = sum(r["n_counted"] for r in group)
            hits = sum(r["n_nonzero"] for r in group)
            maxima = [r["max_count"] for r in group if r["max_count"] is not None]
            row.update(
                {
                    f"{kind}_n_seq": len(group),
                    f"{kind}_windows": counted,
                    f"{kind}_window_hit_rate": round(hits / counted, 3) if counted else None,
                    f"{kind}_seq_detected": sum(r["n_nonzero"] > 0 for r in group),
                    f"{kind}_median_longest_covered": statistics.median(r["longest_covered"] for r in group)
                    if group
                    else None,
                    f"{kind}_max_count": max(maxima) if maxima else None,
                    f"{kind}_errors": sum(r["n_error"] for r in group),
                    f"{kind}_skipped": sum(r["n_skipped"] for r in group),
                }
            )
        out.append(row)
    return out


def print_table(rows: list[dict]) -> None:
    head = (
        f"{'form':8} {'w':>3} | {'pos win-hit':>11} {'pos seq':>8} {'pos cover':>9} | "
        f"{'shuf win-hit':>12} {'shuf seq':>8} {'shuf max':>8} | {'err':>3} {'skip':>4}"
    )
    print(head)
    print("-" * len(head))

    def rate(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    for r in rows:
        print(
            f"{r['form']:8} {r['w']:>3} | {rate(r['positive_window_hit_rate']):>11} "
            f"{r['positive_seq_detected']:>3}/{r['positive_n_seq']:<4} {str(r['positive_median_longest_covered']):>9} | "
            f"{rate(r['shuffle_window_hit_rate']):>12} {r['shuffle_seq_detected']:>3}/{r['shuffle_n_seq']:<4} "
            f"{str(r['shuffle_max_count']):>8} | {r['positive_errors'] + r['shuffle_errors']:>3} "
            f"{r['positive_skipped'] + r['shuffle_skipped']:>4}"
        )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--index", default=cs.DEFAULT_INDEX)
    parser.add_argument("--windows", default=",".join(map(str, cs.WINDOWS)))
    parser.add_argument("--forms", default=",".join(cs.FORMS))
    parser.add_argument("--stride", type=int, default=12, help="letters between window starts (budget)")
    parser.add_argument("--max-requests", type=int, default=1200)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", help="JSONL cache (default: the output folder's parent/cache.jsonl)")
    parser.add_argument("--rate", type=float, default=cs.DEFAULT_RATE, help="requests per second")
    parser.add_argument("--no-verify", action="store_true", help="skip the UniProt comparison")
    parser.add_argument("--yes", action="store_true", help="really send; without it only the plan is printed")
    args = parser.parse_args(argv)
    windows = [int(w) for w in args.windows.split(",")]
    forms = [f for f in args.forms.split(",") if f]
    controls = control_sequences()
    kinds = {row["id"]: row["kind"] for row in controls}
    out = Path(args.out).expanduser()
    cache = Path(args.cache).expanduser() if args.cache else out.parent / "cache.jsonl"
    per_form = sum(len(cs.letter_windows(len(r["seq"]), w, args.stride)) for r in controls for w in windows)
    bound = 2 * len(controls) + per_form * len(forms)
    print(
        f"{len(controls)} sequences ({len(CONTROLS)} positives + shuffles) | index {args.index} | "
        f"windows {windows} | forms {forms} | stride {args.stride}"
    )
    print(f"at most {bound} requests before the cache; cap {args.max_requests}; cache {cache}")
    for row in controls:
        print(f"  {row['id']:16} {row['accession']} {row['range']:>6} {len(row['seq']):>3}  {row['seq']}")
    if not args.yes:
        print("PLAN ONLY: nothing was sent. Add --yes to run.")
        return 0
    if not args.no_verify:
        verify_uniprot()

    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    sequences, summaries, status = [], [], "complete"
    found_by_id: dict[str, cs.SequenceSearch] = {}
    with (
        cs.InfiniGramClient(cache, rate=args.rate, max_requests=args.max_requests) as client,
        (out / "windows.jsonl").open("w", encoding="utf-8") as handle,
    ):
        try:
            for row in controls:
                found = cs.search_sequence(
                    client, args.index, row["seq"], windows=windows, forms=forms, stride=args.stride
                )
                found_by_id[row["id"]] = found
                sequences.append({**cs.sequence_record(row["id"], found), "kind": row["kind"]})
                for record in cs.window_records(row["id"], found):
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                summaries.extend({"id": row["id"], **s} for s in cs.summarise(found.windows))
                print(
                    f"{row['id']:16} sent {client.requests_sent:>4} cached {client.cache_hits:>4} | whole: "
                    f"text {found.full_text.count} newline {found.full_newline.count}",
                    flush=True,
                )
        except (cs.BudgetExceeded, cs.ServiceRefused) as exc:
            status = f"stopped: {type(exc).__name__}: {exc}"
            print(status)
        sent, hits, records = client.requests_sent, client.cache_hits, dict(client.cache)
        print(
            f"cache: {len(client.cache)} reusable answers loaded or added, "
            f"{client.ignored_cache_errors} old error records ignored"
        )

    rows = table(summaries, kinds)
    write_csv(out / "controls.csv", controls)
    write_csv(out / "sequences.csv", sequences)
    write_csv(out / "per_sequence_summary.csv", summaries)
    write_csv(out / "calibration_table.csv", rows)
    manifest = {
        "script": "calibrate_corpus_search.py",
        "api_url": cs.API_URL,
        "index": args.index,
        "started": started,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": status,
        "parameters": {
            "windows": windows,
            "forms": forms,
            "stride": args.stride,
            "margin": 1,
            "min_tokens": 2,
            "rate": args.rate,
            "seed": SEED,
            "user_agent": cs.USER_AGENT,
        },
        "requests_sent": sent,
        "cache_hits": hits,
        "cache": str(cache),
        "controls": [{k: r[k] for k in ("id", "kind", "accession", "range")} for r in controls],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n== whole sequences (count of the full segment as one string)")
    for s in sequences:
        print(
            f"  {s['id']:16} {s['kind']:8} len {s['length']:>3} tokens {s['n_tokens']}  "
            f"text {s['full_text_count']}  newline {s['full_newline_count']}"
            + (
                f"  ERRORS {s['full_text_error']} {s['full_newline_error']}"
                if s["full_text_error"] or s["full_newline_error"]
                else ""
            )
        )
    print("\n== calibration: windows with a nonzero count (win-hit), sequences with at least one (seq),")
    print(
        "   median longest stretch covered by matched windows in letters (cover), largest count on a shuffle"
    )
    print_table(rows)
    print("\n== how the service tokenises two windows")
    for name, w, start in EXAMPLES:
        found = found_by_id.get(name)
        if found is None:
            continue
        for result in found.windows:
            if (result.w, result.start) != (w, start) or result.key is None:
                continue
            record = records.get(result.key, {})
            shown = found.seq[result.q_start : result.q_end]
            print(
                f"  {name} [{result.start},{result.end}) {result.form:8} letters {shown!r:30} "
                f"count {result.count} tokens {record.get('tokens')}"
            )
    print(f"\n{status}; {sent} requests sent, {hits} cache hits; outputs in {out}")
    return 0 if status == "complete" else 3


if __name__ == "__main__":
    sys.exit(main())
