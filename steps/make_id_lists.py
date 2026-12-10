"""Id lists for the registered arms (PROTOCOL.md section 3). Reads the private file, writes ids only.

Usage: make_id_lists.py <items_folder> Writes test_ids.csv (arms M, L), test_wt_ids.csv (arm P),
retest_ids.csv (arm R: domains with sha256("retest|"+domain) ending in a hex digit 0-7), tool_ids.csv (arm T:
the 20 test domains with the smallest sha256("tool|"+domain), an outcome-blind subset) and tool_smoke_ids.csv.
"""

import hashlib
import os
import pathlib
import sys

import pandas as pd

R = pathlib.Path(os.environ["FOLDRECALL_RUNS"]) / sys.argv[1]
it = pd.read_csv(R / "items_private.csv")
test = it[it["split"] == "test"]


def in_retest(domain: str) -> bool:
    return hashlib.sha256(f"retest|{domain}".encode()).hexdigest()[-1] in "01234567"


TOOL_ARM_DOMAINS = 20
variants = test[test["kind"].isin(["broken", "tolerated"])]
tool_domains = sorted(
    variants["domain"].unique(), key=lambda d: hashlib.sha256(f"tool|{d}".encode()).hexdigest()
)
tool_domains = set(tool_domains[:TOOL_ARM_DOMAINS])
dev_pair = it[(it["split"] == "dev") & it["kind"].isin(["broken", "tolerated"])].sort_values(
    ["domain", "pair", "kind"]
)
dev_pair = dev_pair[
    (dev_pair["domain"] == dev_pair.iloc[0]["domain"]) & (dev_pair["pair"] == dev_pair.iloc[0]["pair"])
]
lists = {
    "test_ids.csv": test,
    "test_wt_ids.csv": test[test["kind"] == "wt"],
    "retest_ids.csv": test[test["domain"].map(in_retest)],
    "tool_ids.csv": variants[variants["domain"].isin(tool_domains)],
    "tool_smoke_ids.csv": dev_pair,
}
for name, df in lists.items():
    df[["item_id"]].to_csv(R / name, index=False)
    print(name, len(df), "items,", df["domain"].nunique(), "domains")
tt = lists["tool_ids.csv"]
print("tool arm by stratum:", tt.groupby("stratum")["domain"].nunique().to_dict())
rt = lists["retest_ids.csv"]
print("retest by stratum:", rt[rt["kind"] == "wt"].groupby("stratum").size().to_dict())
