"""Turn per-item scores into pair accuracy with unit-level statistics (protocol section 5 and 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats


def pair_table(items: pd.DataFrame) -> pd.DataFrame:
    """One row per pair: the item ids of its tolerated and broken variants, plus unit and stratum."""
    pr = items[items["kind"].isin(["broken", "tolerated"])]
    wide = pr.pivot(index=["domain", "pair"], columns="kind", values="item_id")
    meta = pr.drop_duplicates(["domain", "pair"]).set_index(["domain", "pair"])[["unit", "stratum", "split"]]
    out = wide.join(meta).reset_index().rename(columns={"tolerated": "id_tol", "broken": "id_brk"})
    out["pair_id"] = out["domain"] + "#" + out["pair"].astype(str)
    return out.sort_values("pair_id").reset_index(drop=True)


def score_pairs(pairs: pd.DataFrame, score_by_item: pd.Series) -> np.ndarray:
    """Pair scores 1 / 0.5 / 0. A pair with a missing score for either variant scores 0.5 (no information),
    as registered; the number of such pairs is returned by `n_missing`."""
    t = pairs["id_tol"].map(score_by_item).to_numpy(dtype=float)
    b = pairs["id_brk"].map(score_by_item).to_numpy(dtype=float)
    missing = ~(np.isfinite(t) & np.isfinite(b))
    s = np.full(len(pairs), 0.5)
    ok = ~missing
    s[ok] = stats.pair_scores(t[ok], b[ok])
    return s


def n_missing(pairs: pd.DataFrame, score_by_item: pd.Series) -> int:
    t = pairs["id_tol"].map(score_by_item).to_numpy(dtype=float)
    b = pairs["id_brk"].map(score_by_item).to_numpy(dtype=float)
    return int((~(np.isfinite(t) & np.isfinite(b))).sum())


def accuracy_row(pairs: pd.DataFrame, scores: np.ndarray, seed: int = 0) -> dict:
    """n, unit-weighted accuracy, unit-bootstrap interval, unit distribution, and the exact test vs chance."""
    row = stats.summary_row(scores, pairs["unit"].to_numpy(), seed=seed)
    per_unit, _ = stats.unit_means(scores, pairs["unit"].to_numpy())
    sf = stats.sign_flip_test(per_unit - 0.5, seed=seed)
    row.update({"p_vs_chance": sf.p, "p_method": sf.method, "ties": int((scores == 0.5).sum())})
    return row


def p_text(p: float, method: str, n_mc: int = 200000) -> str:
    """A p-value as it may be printed. A Monte Carlo sign-flip p cannot go below 1 / (1 + n_mc) (the +1
    correction), so a value at that floor is a bound, not an estimate: it reads '<=5e-6' for 200,000 draws."""
    if p is None or not np.isfinite(p):
        return "not tested"
    if method == "monte_carlo":
        floor = 1.0 / (1 + n_mc)
        if p <= floor * (1 + 1e-9):
            return "<=" + f"{floor:.0e}".replace("e-0", "e-")
    return f"{p:.2g}" if p < 0.01 else f"{p:.3f}"


def load_responses(jsonl_path: str, lengths: dict[str, int]) -> pd.DataFrame:
    """One row per API response: who answered which item, how the call ended, what it cost, and the
    parsed answer. Failures (refusal, truncation, error, bad format) are rows, never dropped.

    A truncated answer (stop reason max_tokens or context window) is not parsed: PROTOCOL.md section 6 lists
    truncation as a missing output, so it gets no p_fold even if a p_fold line came out before the cut.

    `lengths` maps item_id to sequence length (the parser needs n to check the secondary-structure string)."""
    import json

    from . import llm, prompts

    rows = []
    with open(jsonl_path, encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            key = llm.parse_custom_id(rec["custom_id"])
            usage = rec.get("usage") or {}
            row = {
                "item_id": key.item_id,
                "model": key.model,
                "replicate": key.replicate,
                "kind": key.kind,
                "result_type": rec.get("result_type"),
                "stop_reason": rec.get("stop_reason"),
                "refused": bool(rec.get("refused")),
                "truncated": bool(rec.get("truncated")),
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "thinking_tokens": usage.get("thinking_tokens"),
                "cost_usd": rec.get("cost_usd"),
                "text": rec.get("text") or "",
            }
            answered = (
                row["result_type"] == "succeeded"
                and not row["refused"]
                and not row["truncated"]
                and row["text"].strip()
            )
            if key.kind == "main":
                p = prompts.parse(row["text"], lengths[key.item_id]) if answered else None
                row.update(
                    {
                        "answered": bool(answered),
                        "ok": bool(p and p.ok),
                        "p_ok": bool(p and p.p_ok),
                        "ss_ok": bool(p and p.ss_ok),
                        "contacts_ok": bool(p and p.contacts_ok),
                        "p_fold": p.p_fold if p and p.p_ok else float("nan"),
                        "ss": p.ss if p and p.ss_ok else None,
                        # `contacts` holds the valid long-range contacts the parser kept; invalid ones were
                        # dropped and are listed in `problems` (protocol: discarded and counted as violations).
                        "contacts": p.contacts if p else [],
                        "problems": "; ".join(p.problems) if p else "",
                    }
                )
            else:
                q = prompts.parse_probe(row["text"]) if answered else None
                row.update({"answered": bool(answered), "probe": q})
            rows.append(row)
    return pd.DataFrame(rows)
