"""Spend ledger: requests, failures and cost per API run, and what is left of the credit.

Usage: spend_report.py <runs_api_dir> [--credit 100]

Reads `responses.jsonl` of every run folder under <runs_api_dir>. Costs are those recorded at collection time
(Batch API prices, tokens actually billed); live runs are recorded at standard prices.
"""

import argparse
import collections
import json
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("api_dir")
ap.add_argument("--credit", type=float, default=100.0)
args = ap.parse_args()

total = 0.0
print(f"{'run':18s} {'requests':>8s} {'succeeded':>9s} {'refused':>7s} {'truncated':>9s} {'cost_usd':>9s}")
for d in sorted(pathlib.Path(args.api_dir).iterdir()):
    f = d / "responses.jsonl"
    if not f.exists():
        continue
    n, c, cost = 0, collections.Counter(), 0.0
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        n += 1
        c["ok"] += r.get("result_type") == "succeeded"
        c["refused"] += bool(r.get("refused"))
        c["truncated"] += bool(r.get("truncated"))
        cost += r.get("cost_usd") or 0.0
    total += cost
    print(f"{d.name:18s} {n:8d} {c['ok']:9d} {c['refused']:7d} {c['truncated']:9d} {cost:9.2f}")
print(f"{'total':18s} {'':8s} {'':9s} {'':7s} {'':9s} {total:9.2f}")
print(
    f"credit {args.credit:.2f}, left {args.credit - total:.2f}, 15% reserve {0.15 * args.credit:.2f}, "
    f"spendable beyond the reserve {args.credit - total - 0.15 * args.credit:.2f}"
)
