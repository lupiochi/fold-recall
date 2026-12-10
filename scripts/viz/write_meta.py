"""Write learn.json, shuffle.json and gallery.json next to the media, from the plans and the export files.

python write_meta.py --viz <root>/p4/viz
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--viz", required=True)
    v = Path(ap.parse_args().viz)
    sel = json.loads((v / "selection.json").read_text())
    tme = json.loads((v / "tm_epochs.json").read_text())
    n_all = sel["n_val_le30_all_lengths"]  # noqa: F841  (kept: fails early if the key is missing)

    def rule(split: str, p: dict, pct: str) -> str:
        what, n_all_s = (
            ("validation", sel["n_val_le30_all_lengths"])
            if split == "val"
            else ("test", sel["n_test_le30_all_lengths"])
        )
        return (
            f"Fixed in advance, not picked by eye: of the {n_all_s} {what} chains with no relative above 30% identity in the "
            f"training pool, the {p['n']} that are 60 to 150 residues long were sorted by the TM-score of P4-LLM (epoch 6); "
            f"this is the {pct} percentile (rank {p['rank'] + 1} of {p['n']}, nearest rank)."
        )

    q75 = sel["val"]["q75"]
    plan = json.loads((v / "work" / "learn.plan.json").read_text())
    fps = plan["fps"]
    dur = len(plan["timeline"]) / fps
    epochs = []
    for e in plan["epoch_frames"]:
        k = str(e["epoch"])
        epochs.append(
            {
                "epoch": e["epoch"],
                "t_hold_start": round(e["start"] / fps, 3),
                "t_hold_end": round(e["end"] / fps, 3),
                "tm": {a: round(tme["epochs"][a][q75["chain_id"]][k], 4) for a in ("P4-LLM", "P4-LLM-R")},
            }
        )
    learn = {
        "chain": q75["chain_id"],
        "length": q75["length"],
        "rule": rule("val", q75, "75th"),
        "fps": fps,
        "duration": round(dur, 3),
        "panels": ["experimental", "P4-LLM", "P4-LLM-R"],
        "epochs": epochs,
        "sequence": tme["sequences"][q75["chain_id"]],
        "note": "epochs are re-predictions of the saved checkpoints; epoch-6 TM matches the saved prediction files within 0.005",
        "morph_seconds": 0.6,
        "loop": "rock period = duration; the loop jumps from epoch 6 back to epoch 1",
    }
    (v / "learn.json").write_text(json.dumps(learn, indent=1))

    t75 = sel["test"]["t75"]
    sp = json.loads((v / "work" / "shuffle.plan.json").read_text())
    st = tme["saved_test"]
    shuffle = {
        "chain": t75["chain_id"],
        "length": t75["length"],
        "rule": rule("test", t75, "75th"),
        "panels": ["experimental", "P4-LLM, real sequence", "P4-LLM, residues shuffled"],
        "tm": {"real": round(st["real_csv"], 4), "shuffled": round(st["shuf_csv"], 4)},
        "tm_shuffled_vs_own_prediction": round(float(st["shuf_vs_own_csv"]), 4),
        "duration": round(len(sp["timeline"]) / sp["fps"], 3),
        "fps": sp["fps"],
        "sequence": tme["sequences"][t75["chain_id"]],
        "note": "both predictions are the saved test predictions (no new inference); the shuffled panel is superposed by residue index",
    }
    (v / "shuffle.json").write_text(json.dumps(shuffle, indent=1))

    items = []
    for q, pct in (("q25", "25th"), ("q50", "50th"), ("q75", "75th")):
        p = sel["val"][q]
        items.append(
            {
                "name": q,
                "image": f"gallery_{q}.png",
                "chain": p["chain_id"],
                "length": p["length"],
                "tm": round(tme["epochs"]["P4-LLM"][p["chain_id"]]["6"], 4),
                "tm_saved_csv": round(p["tm_full"], 4),
                "rank": p["rank"] + 1,
                "rank_index_0based": p["rank"],
                "n": p["n"],
                "percentile": pct,
                "rule": rule("val", p, pct),
            }
        )
    (v / "gallery.json").write_text(
        json.dumps(
            {"panels": ["experimental", "P4-LLM epoch 6"], "split": "validation", "items": items}, indent=1
        )
    )
    print("meta written")


if __name__ == "__main__":
    main()
