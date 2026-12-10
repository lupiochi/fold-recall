"""Part 4: the registered tests P1-P3 and the readings of Amendment 6 / 6b (LMFold), plus the descriptive tables.

    python scripts/p4_analyze.py --pred-root <p4>/pred --tables <p3>/results --out <folder> [--scr-lr 3e-4] [--p3-pred <p3>/pred]

Reads the per-chain CSVs of `p4_predict.py` (<pred-root>/<run>/pred_<arm>_<mode>_test.csv; runs P4-LLM, P4-LLM-R and the
validation-chosen P4-SCR-lr<lr>) and `per_chain_test.csv` of `p3_score.py` (ESMFold and the template-only model). Full-length TM
is primary; unit = 30% cluster; bootstrap 10,000, sign-flip 200,000. Amendment 6b (written before any test prediction): the
PRIMARY subset is "le30", the test chains whose 30% unit has no relative in the training pool above 30% identity (unit stratum
"novel" or "<30%" of `per_chain_test.csv`); ONE Holm family over P1-P3 per subset ("le30" primary, "all" secondary). The
readings are those of the primary subset. Everything else (strata, ESMFold, the part-3 no-template ESM-2 head) is reported with
intervals and is NOT a test.

Additions of 10 Dec 2026 (nothing of P1-P3 or of the readings changed): the strict-30% table of Amendment 6b rule 2 (the same
analysis on the units of `strict30_<split>.csv` whose every member has no relative above 30%); the ONE planned comparison of
Amendment 6a, P4-LLM-B minus P4-LLM on le30 (own family, alpha 0.05, not in the Holm family); an explicit folder and epoch per arm
(`--arm KEY=FOLDER[:EPOCH]`), with the epoch of every analysed file read from its meta.json and checked against
`selected_epoch_<run>.json` (the analysis refuses on a mismatch); `--split val` runs the same code on the validation split
(a dry run: it reads no test file); and the cost table (seconds per chain, peak GPU memory).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foldrecall import stats  # noqa: E402

MIN_PRETRAINING_GAIN = 0.02      # P1 reading: the difference must be at least this many TM
LE30_STRATA = ("novel", "<30%")  # unit strata of the primary subset (no relative above 30% identity in the training pool)
SHUFFLE_MARGIN = 0.05            # P3 reading: lower bound of the loss when the residues are shuffled
ARM_FILE_PREFIX = {"P4-LLM": "P4-LLM", "P4-LLM-R": "P4-LLM-R", "P4-SCR": "P4-SCR", "P4-LLM-B": "P4-LLM"}   # B is the P4-LLM arm
ARM_KEYS = tuple(ARM_FILE_PREFIX)


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_run(folder: Path, arm: str, mode: str, split: str = "test") -> dict[str, dict] | None:
    path = folder / f"pred_{arm}_{mode}_{split}.csv"
    return {r["chain_id"]: r for r in read_rows(path)} if path.exists() else None


def _truth(value) -> bool:
    return str(value).strip().lower() in ("true", "1")


def strict_members(rows: list[dict]) -> list[str]:
    """Chains of the strict subset of Amendment 6b rule 2: a unit (30% cluster) passes only if EVERY member chain passes
    (`le30_strict`). The result is checked against the file's own `unit_le30_strict` column and refused on any difference."""
    by_unit: dict[str, list[bool]] = {}
    for r in rows:
        by_unit.setdefault(r["c30"], []).append(_truth(r["le30_strict"]))
    passes = {u: all(v) for u, v in by_unit.items()}
    members = [r["chain_id"] for r in rows if passes[r["c30"]]]
    column_members = [r["chain_id"] for r in rows if _truth(r["unit_le30_strict"])]
    if set(members) != set(column_members):
        raise ValueError(f"the every-member rule and the file's unit_le30_strict column disagree on "
                         f"{len(set(members) ^ set(column_members))} chains")
    return members


def selection_file(select_dir: Path, run: str, arm: str) -> Path | None:
    """selected_epoch_<run>.json in <select_dir>/<run>/ (the P4-SCR rate runs of d022 named theirs after the arm)."""
    for name in (f"selected_epoch_{run}.json", f"selected_epoch_{arm}.json"):
        path = select_dir / run / name
        if path.exists():
            return path
    return None


def check_epoch(folder: Path, key: str, mode: str, split: str, run: str, select_dir: Path | None, declared: int | None) -> dict:
    """The epoch an analysed prediction file was made at, read from its meta.json, against the epoch selected on validation
    (selected_epoch_<run>.json) and the one declared on the command line. Refuses on any mismatch."""
    prefix = ARM_FILE_PREFIX[key]
    meta_path = folder / f"pred_{prefix}_{mode}_{split}.meta.json"
    if not meta_path.exists():
        raise SystemExit(f"epoch check: {meta_path} is missing")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    epoch, made_from = int(meta["epoch"]), Path(meta["run_dir"]).name
    row = {"arm": key, "mode": mode, "split": split, "folder": str(folder), "run_dir_name": made_from, "epoch_of_files": epoch,
           "epoch_declared": "" if declared is None else declared, "epoch_selected": "", "checked": select_dir is not None}
    problems = []
    if made_from != run:
        problems.append(f"the files were made from run {made_from}, expected {run}")
    if declared is not None and declared != epoch:
        problems.append(f"declared epoch {declared} but the files are at epoch {epoch}")
    if select_dir is not None:
        path = selection_file(select_dir, run, prefix)
        if path is None:
            problems.append(f"no selected_epoch json for {run} under {select_dir}")
        else:
            chosen = json.loads(path.read_text(encoding="utf-8"))
            row["epoch_selected"] = int(chosen["selected_epoch"])
            if Path(chosen["run_dir"]).name != run:
                problems.append(f"{path.name} belongs to run {Path(chosen['run_dir']).name}")
            if int(chosen["selected_epoch"]) != epoch:
                problems.append(f"{prefix}/{mode}/{split} is at epoch {epoch} but the selected epoch of {run} is {chosen['selected_epoch']}")
    if problems:
        raise SystemExit("EPOCH MISMATCH, analysis refused: " + "; ".join(problems))
    return row


def column(run: dict[str, dict] | None, ids: list[str], name: str = "tm_full") -> np.ndarray | None:
    if run is None or any(i not in run or run[i].get(name, "") == "" for i in ids):
        return None
    return np.array([float(run[i][name]) for i in ids])


def write(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0])
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def analyze(pred_root: Path, tables: Path, out: Path, scr_lr: str | None, p3_pred: Path | None = None, *,
            split: str = "test", folders: dict[str, Path] | None = None, declared_epochs: dict[str, int] | None = None,
            select_dir: Path | None = None, strict30_csv: Path | None = None,
            require_inputs: bool = False) -> list[tuple[str, object]]:
    """The analysis of Amendments 6, 6a and 6b. `folders` points an arm key (P4-LLM, P4-LLM-R, P4-SCR, P4-LLM-B) at its
    prediction folder (default: <pred_root>/<run>); `declared_epochs` and `select_dir` switch on the epoch checks;
    `strict30_csv` adds the strict subset; `require_inputs` refuses instead of writing "not computed" when a file is missing
    or does not hold exactly the chains of the split. `split="val"` is the dry run on the validation split."""
    out.mkdir(parents=True, exist_ok=True)
    base = {r["chain_id"]: r for r in read_rows(tables / f"per_chain_{split}.csv")}
    ids = sorted(base)
    c30 = [base[i]["c30"] for i in ids]
    stratum = {i: base[i]["stratum"] for i in ids}

    runs = {"P4-LLM": "P4-LLM", "P4-LLM-R": "P4-LLM-R", "P4-SCR": f"P4-SCR-lr{scr_lr}" if scr_lr else None, "P4-LLM-B": "P4-LLM-B"}
    where = {k: Path(folders[k]) if folders and k in folders else (pred_root / runs[k] if runs[k] else None) for k in ARM_KEYS}
    if where["P4-LLM-B"] is not None and not (folders and "P4-LLM-B" in folders) and not where["P4-LLM-B"].exists():
        where["P4-LLM-B"] = pred_root / "P4-LLM-B_sel"
    modes = {"P4-LLM": ("real", "shufseq"), "P4-LLM-R": ("real",), "P4-SCR": ("real",), "P4-LLM-B": ("real",)}
    if split != "test":
        modes["P4-LLM"] = ("real",)                      # P3 reads the shuffled test predictions only
    loaded: dict[tuple[str, str], dict[str, dict] | None] = {}
    epoch_rows, missing = [], []
    for key in ARM_KEYS:
        for mode in modes[key]:
            run = load_run(where[key], ARM_FILE_PREFIX[key], mode, split) if where[key] else None
            if run is not None and require_inputs and set(run) != set(ids):
                raise SystemExit(f"{key}/{mode}/{split}: {len(run)} chains in the file, {len(ids)} in per_chain_{split}.csv, "
                                 f"or other ids; analysis refused")
            loaded[(key, mode)] = run
            if run is None:
                missing.append(f"{key}/{mode}")
            elif select_dir is not None or declared_epochs:
                epoch_rows.append(check_epoch(where[key], key, mode, split, runs[key], select_dir, (declared_epochs or {}).get(key)))
    if missing and require_inputs:
        raise SystemExit("inputs missing, analysis refused: " + ", ".join(missing))
    if epoch_rows:
        write(out / "p4_epochs.csv", epoch_rows)
    llm, rnd, scr, llm_b = (loaded[(k, "real")] for k in ("P4-LLM", "P4-LLM-R", "P4-SCR", "P4-LLM-B"))
    shuf = loaded.get(("P4-LLM", "shufseq"))

    unit_stratum = {i: base[i].get("unit_stratum", base[i]["stratum"]) for i in ids}
    subsets = {"le30": [i for i in ids if unit_stratum[i] in LE30_STRATA], "all": ids}
    if strict30_csv is not None:
        strict_rows = read_rows(strict30_csv)
        if {r["chain_id"] for r in strict_rows} != set(ids):
            raise SystemExit(f"{strict30_csv.name} and per_chain_{split}.csv do not hold the same chains")
        if any(r["c30"] != base[r["chain_id"]]["c30"] for r in strict_rows):
            raise SystemExit(f"{strict30_csv.name}: a chain's 30% unit differs from per_chain_{split}.csv")
        keep = set(strict_members(strict_rows))
        subsets["strict30"] = [i for i in ids if i in keep]
    rows: list[dict] = []
    for sub, members in subsets.items():
        if len(members) < 4:
            continue
        units = [base[i]["c30"] for i in members]
        a_llm, a_rnd, a_scr, a_shuf = (column(r, members) for r in (llm, rnd, scr, shuf))
        tests = [("P1 text pretraining: P4-LLM - P4-LLM-R", a_llm, a_rnd),
                 ("P2 LLM trunk vs from-scratch trunk: P4-LLM - P4-SCR", a_llm, a_scr),
                 ("P3 the order is read: P4-LLM real - residue-shuffled", a_llm, a_shuf)]
        fam = [(label, stats.paired_difference(a, b, units, ids_a=members, ids_b=members))
               for label, a, b in tests if a is not None and b is not None]
        if fam:
            adj = stats.holm([r.p for _, r in fam])
            for (label, r), p_adj in zip(fam, adj, strict=True):
                rows.append({"subset": sub, "test": label, "n_chains": r.n_pairs, "n_units": r.n_units, "mean_a": r.mean_a,
                             "mean_b": r.mean_b, "diff": r.diff, "ci_low": r.ci_low, "ci_high": r.ci_high, "p": r.p,
                             "p_holm": float(p_adj)})
    write(out / "p4_tests.csv", rows)

    def get(prefix: str, sub: str = "le30"):
        return next((r for r in rows if r["test"].startswith(prefix) and r["subset"] == sub), None)

    def yes(r) -> bool:
        return r is not None and r["diff"] > 0 and r["ci_low"] > 0 and r["p_holm"] < 0.05

    def readings_of(sub: str, label: str) -> list[tuple[str, object]]:
        p1, p2, p3 = get("P1", sub), get("P2", sub), get("P3", sub)
        return [
            (f"[{label}] Text pretraining helps (P1 lower bound > 0, Holm p < 0.05, difference >= {MIN_PRETRAINING_GAIN} TM)",
             (yes(p1) and p1["diff"] >= MIN_PRETRAINING_GAIN) if p1 else "not computed"),
            (f"[{label}] The LLM trunk beats a trunk trained from scratch on the same vectors (P2 lower bound > 0, Holm p < 0.05)",
             yes(p2) if p2 else "not computed"),
            (f"[{label}] The model reads the sequence order (P3 lower bound >= {SHUFFLE_MARGIN})",
             (p3["ci_low"] >= SHUFFLE_MARGIN) if p3 else "not computed"),
        ]

    readings = readings_of("le30", "<=30% subset")
    all_readings = [{"subset": "le30", "reading": a, "holds": b} for a, b in readings]
    if "strict30" in subsets:        # Amendment 6b rule 2: the second table; the text states both if they differ
        all_readings += [{"subset": "strict30", "reading": a, "holds": b} for a, b in readings_of("strict30", "strict 30% subset")]
    write(out / "p4_readings.csv", all_readings)

    a_llm, a_rnd, a_scr, a_b = (column(r, ids) for r in (llm, rnd, scr, llm_b))
    models: dict[str, np.ndarray | None] = {"P4-LLM": a_llm, "P4-LLM-R": a_rnd, f"P4-SCR-lr{scr_lr}": a_scr, "P4-LLM-B": a_b,
                                            "ESMFold": np.array([float(base[i]["tm_full_engine"]) for i in ids]),
                                            "template-only": np.array([float(base[i]["tm_full_template"]) for i in ids])}
    if p3_pred is not None:
        for tag in ("S-ESM-T_pdb+afdb_off", "S-ESM-T_pdb_off"):
            run = load_run(p3_pred / tag, "S-ESM", "off", split)   # the part-3 files are pred_S-ESM_off_<split>.csv
            if run is not None:
                models[f"part-3 head S-ESM-T off ({tag.split('_', 1)[1].rsplit('_', 1)[0]})"] = column(run, ids)

    # descriptive, not tested: every model on all chains, on le30, on the strict subset and on every relatedness stratum
    desc = []
    sets = {"le30 (primary)": subsets["le30"], **({"strict30": subsets["strict30"]} if "strict30" in subsets else {}), "all": ids,
            **{f"stratum {s}": [i for i in ids if stratum[i] == s] for s in sorted(set(stratum.values()))}}
    index = {i: k for k, i in enumerate(ids)}
    for sub, members in sets.items():
        if len(members) < 2:
            continue
        pos = [index[i] for i in members]
        units = [c30[k] for k in pos]
        for name, vec in models.items():
            if vec is not None:
                desc.append({"subset": sub, "model": name, "metric": "tm_full", **stats.summary_row(vec[pos], units),
                             "n_chains": len(members)})
        for name in ("P4-LLM", "P4-LLM-R", "P4-LLM-B"):
            vec = models[name]
            if vec is not None:
                d = stats.paired_difference(vec[pos], models["ESMFold"][pos], units, ids_a=members, ids_b=members)
                desc.append({"subset": sub, "model": f"{name} minus ESMFold (reported, not tested)", "metric": "tm_full",
                             "mean": d.diff, "ci_low": d.ci_low, "ci_high": d.ci_high, "n_chains": len(members)})
    write(out / "p4_summary.csv", desc)

    # Amendment 6a: the ONE planned comparison, P4-LLM-B minus P4-LLM on le30 (own family, alpha 0.05, not in the Holm family);
    # the same difference on all chains, the strict subset and every stratum is descriptive (no p-value written)
    lm_rows = []
    if a_b is not None and a_llm is not None:
        for sub, members in sets.items():
            if len(members) < 2:
                continue
            pos = [index[i] for i in members]
            units = [c30[k] for k in pos]
            d = stats.paired_difference(a_b[pos], a_llm[pos], units, ids_a=members, ids_b=members)
            row = {"subset": sub, "test": "P4-LLM-B - P4-LLM", "n_chains": d.n_pairs, "n_units": d.n_units, "mean_a": d.mean_a,
                   "mean_b": d.mean_b, "diff": d.diff, "ci_low": d.ci_low, "ci_high": d.ci_high}
            if sub == "le30 (primary)":
                row.update({"role": "PLANNED (family of one, alpha 0.05, two-sided sign-flip over units)", "p": d.p, "alpha": 0.05,
                            "p_below_alpha": bool(d.p < 0.05)})
            else:
                row["role"] = "descriptive (reported, not tested)"
            lm_rows.append(row)
    write(out / "p4_lmfold_b_vs_llm.csv", lm_rows)

    # reported, not tested: seconds per chain and peak GPU memory of prediction (the real-sequence files of the analysed split)
    cost = []
    for key in ARM_KEYS:
        run = loaded.get((key, "real"))
        if run is None:
            continue
        meta_path = where[key] / f"pred_{ARM_FILE_PREFIX[key]}_real_{split}.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        secs = [float(r["seconds"]) for r in run.values() if r.get("seconds", "") != ""]
        cost.append({"arm": key, "split": split, "n_chains": len(run), "seconds_per_chain": float(np.mean(secs)) if secs else "",
                     "peak_gpu_bytes": meta.get("peak_gpu_bytes", ""), "epoch": meta.get("epoch", "")})
    write(out / "p4_cost.csv", cost)
    return readings


def parse_arm(items: list[str]) -> tuple[dict[str, Path], dict[str, int]]:
    folders, epochs = {}, {}
    for item in items:
        key, _, rest = item.partition("=")
        if key not in ARM_KEYS or not rest:
            raise SystemExit(f"--arm {item!r}: expected KEY=FOLDER[:EPOCH] with KEY in {ARM_KEYS}")
        folder, sep, epoch = rest.rpartition(":")
        if sep and epoch.isdigit():
            folders[key], epochs[key] = Path(folder), int(epoch)
        else:
            folders[key] = Path(rest)
    return folders, epochs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred-root", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scr-lr", default=None, help="the validation-chosen P4-SCR rate (default: read P4-SCR_chosen_lr.txt next to runs/)")
    ap.add_argument("--p3-pred", default=None)
    ap.add_argument("--split", default="test", choices=["test", "val"], help="val: dry run on the validation split")
    ap.add_argument("--arm", action="append", default=[], metavar="KEY=FOLDER[:EPOCH]",
                    help="prediction folder (and the epoch the analyst expects) of an arm: P4-LLM, P4-LLM-R, P4-SCR, P4-LLM-B")
    ap.add_argument("--select-dir", default=None, help="<p4>/eval/epoch_selection: every analysed epoch is checked against "
                    "selected_epoch_<run>.json and the analysis refuses on a mismatch (required unless --no-epoch-check)")
    ap.add_argument("--no-epoch-check", action="store_true", help="skip the epoch check (synthetic tests only)")
    ap.add_argument("--strict30", default=None, help="strict30_<split>.csv of p4_strict30.py: adds the strict-30%% subset")
    ap.add_argument("--allow-missing", action="store_true", help="write 'not computed' for a missing input instead of refusing")
    args = ap.parse_args(argv)
    if args.select_dir is None and not args.no_epoch_check:
        ap.error("--select-dir is required (or --no-epoch-check)")
    lr = args.scr_lr
    if lr is None:
        chosen = Path(args.pred_root).parent / "runs" / "P4-SCR_chosen_lr.txt"
        lr = chosen.read_text().strip() if chosen.exists() else None
    folders, epochs = parse_arm(args.arm)
    readings = analyze(Path(args.pred_root), Path(args.tables), Path(args.out), lr, Path(args.p3_pred) if args.p3_pred else None,
                       split=args.split, folders=folders, declared_epochs=epochs,
                       select_dir=Path(args.select_dir) if args.select_dir else None,
                       strict30_csv=Path(args.strict30) if args.strict30 else None, require_inputs=not args.allow_missing)
    for a, b in readings:
        print(f"{b!s:14s} {a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
