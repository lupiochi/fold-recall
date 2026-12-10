"""Export the backbones that the structure videos draw (rendering only; nothing here enters a table).

Usage (GPU, training venv):
    python export_epochs.py --root <fold-recall root> --code-dir <copy of the frozen code> --out <root>/p4/viz

Copies the saved test and experimental backbones into <out>/saved.npz and re-predicts the validation picks
after epochs 1..6. Gate: the epoch-6 TM must equal the saved pred_<arm>_real_val.csv value within 0.005, else
exit 3."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("P4-LLM", "P4-LLM-R")
TOL = 0.005


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--feature-cache", default="")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    root, code, out = Path(a.root), Path(a.code_dir), Path(a.out)
    sys.path[:0] = [str(code / "src"), str(code / "steps"), str(Path(__file__).resolve().parent)]
    import select_chains as sc

    out.mkdir(parents=True, exist_ok=True)
    sel = sc.select(root)
    (out / "selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    picks = {**sel["val"], **sel["test"]}
    print(
        "picks:",
        {
            k: (v["chain_id"], v["length"], round(v["tm_full"], 4), v["rank"], v["n"])
            for k, v in picks.items()
        },
        flush=True,
    )

    # saved arrays (no inference)
    p3, pred = root / "p3", root / "p4" / "pred" / "P4-LLM"
    arrays: dict[str, np.ndarray] = {}
    for p in picks.values():
        with np.load(p3 / "bb" / f"coords_bb_{p['split']}.npz") as z:
            arrays[f"ref|{p['chain_id']}"] = z[p["chain_id"]].astype(np.float32)
    t = picks["t75"]
    for mode in ("real", "shufseq"):
        with np.load(pred / f"predbb_P4-LLM_{mode}_test.npz") as z:
            arrays[f"saved_{mode}|{t['chain_id']}"] = z[t["chain_id"]].astype(np.float32)
    shuf_row = next(
        r
        for r in csv.DictReader(open(pred / "pred_P4-LLM_shufseq_test.csv", encoding="utf-8"))
        if r["chain_id"] == t["chain_id"]
    )
    real_row = next(
        r
        for r in csv.DictReader(open(pred / "pred_P4-LLM_real_test.csv", encoding="utf-8"))
        if r["chain_id"] == t["chain_id"]
    )
    from foldrecall import fold3
    from foldrecall import fold3_llm as fl

    test_chain = next(c for c in fl.load_chains(p3, "test") if c["chain_id"] == t["chain_id"])
    shuf_seq_note = "shuffled with np.random.default_rng([seed 0, index in the test split]).permutation (p4_predict.shuffled_copy)"
    tm_check = {
        "real_csv": float(real_row["tm_full"]),
        "shuf_csv": float(shuf_row["tm_full"]),
        "shuf_vs_own_csv": shuf_row.get("tm_full_vs_own", ""),
        "real_recomputed": fold3.tm_score(
            arrays[f"saved_real|{t['chain_id']}"][:, 1], test_chain["coords"], norm="full"
        ),
        "shuf_recomputed": fold3.tm_score(
            arrays[f"saved_shufseq|{t['chain_id']}"][:, 1], test_chain["coords"], norm="full"
        ),
    }
    print("saved test TMs:", tm_check, flush=True)
    sequences = {}

    # re-predict after every epoch
    import p4_predict as pp
    import torch
    from p4_train import predict_ca, prepare_features

    data = p3
    val = {c["chain_id"]: c for c in fl.load_chains(data, "val")}
    ids = [picks[k]["chain_id"] for k in ("q25", "q50", "q75")]
    subset = [val[i] for i in ids]
    for i in ids:
        sequences[i] = val[i]["seq"]
    sequences[t["chain_id"]] = test_chain["seq"]
    cache = Path(a.feature_cache or root / "p4" / "feats") / "esm2_t33_650M"
    summary0 = json.loads(
        (root / "p4" / "runs" / "P4-LLM" / "training_summary.json").read_text(encoding="utf-8")
    )
    source = prepare_features(subset, summary0["esm_id"], cache, a.device)
    tms: dict[str, dict] = {}
    repro = {"tolerance": TOL, "rows": [], "pass": True}
    for arm in ARMS:
        run_dir = root / "p4" / "runs" / arm
        summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
        assert summary.get("status") == "done"
        trunk = None
        for ep in range(1, 7):
            ep_dir = run_dir / f"epoch_{ep:02d}"
            assert (ep_dir / "DONE").exists(), ep_dir
            if trunk is None:
                trunk = pp.load_trained(summary, ep_dir, a.device)
            else:
                trunk.load_trainable_state(
                    torch.load(ep_dir / "trainable.pt", map_location="cpu", weights_only=False)
                )
                trunk.eval()
            res = predict_ca(trunk, source, subset, a.device, 8)
            for c in subset:
                bb = res[c["chain_id"]].astype(np.float32)
                arrays[f"{arm}|{c['chain_id']}|{ep}"] = bb
                tm = float(fold3.tm_score(bb[:, 1], c["coords"], norm="full"))
                tms.setdefault(arm, {}).setdefault(c["chain_id"], {})[str(ep)] = tm
            print(arm, "epoch", ep, {k: round(v[str(ep)], 4) for k, v in tms[arm].items()}, flush=True)
        del trunk
        torch.cuda.empty_cache()
        csv_rows = {
            r["chain_id"]: r
            for r in csv.DictReader(
                open(root / "p4" / "pred" / arm / f"pred_{arm}_real_val.csv", encoding="utf-8")
            )
        }
        with np.load(root / "p4" / "pred" / arm / f"predbb_{arm}_real_val.npz") as z:
            for c in subset:
                cid = c["chain_id"]
                tm6, saved = tms[arm][cid]["6"], float(csv_rows[cid]["tm_full"])
                dmax = float(np.abs(arrays[f"{arm}|{cid}|6"] - z[cid]).max())
                ok = abs(tm6 - saved) <= TOL
                repro["pass"] &= ok
                repro["rows"].append(
                    {
                        "arm": arm,
                        "chain": cid,
                        "tm_epoch6_here": tm6,
                        "tm_saved": saved,
                        "abs_diff": abs(tm6 - saved),
                        "max_abs_coord_diff_A": dmax,
                        "ok": ok,
                    }
                )
    (out / "repro.json").write_text(json.dumps(repro, indent=1), encoding="utf-8")
    (out / "tm_epochs.json").write_text(
        json.dumps(
            {"epochs": tms, "saved_test": tm_check, "sequences": sequences, "shuffle_note": shuf_seq_note},
            indent=1,
        ),
        encoding="utf-8",
    )
    np.savez_compressed(out / "saved.npz", **arrays)
    print("REPRO", json.dumps(repro), flush=True)
    if not repro["pass"]:
        print("REPRO_FAILED: do not render", flush=True)
        return 3
    print("EXPORT_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
