"""Arm S: do structure-prediction engines read a single substitution?

Pure functions only: item construction, readouts of one predicted structure, pair outcomes, tests and reading
rules (design: docs/p3/WP4_variants.md). Every readout is oriented so that higher = more tolerated. Masked
items get local pLDDT only (the mask hides a residue, so a displacement would measure the mask); shuffles get
whole-chain pLDDT only."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from foldrecall import baselines, fold3, part2, stats
from foldrecall import finetune as ft

SITE_HALF_WINDOW = 8  # local readouts: residues site-8 .. site+8 (17 residues, clipped at the ends)
CONTACT_RADIUS = 12.0  # distance-map change: WT pairs within 12 A of the site
MASK_CHAR = ft.MASK_CHAR  # "X": the unknown residue token of ESMFold's vocabulary (id 21, NOT a mask)
MASK_TOKEN_CHOICES = ("X", "<mask>")  # ESMFold: "X" = residue 21; "<mask>" = the MLM mask token (id 23)
N_CONTROL_MASKS = (
    ft.N_CONTROLS
)  # three control masks per variant, at least MIN_CONTROL_DISTANCE from the site
MIN_CONTROL_DISTANCE = ft.MIN_CONTROL_DISTANCE
N_SHUFFLES = ft.N_SHUFFLES
COMPOSITION_MARGIN = part2.COMPOSITION_MARGIN
ALPHA = 0.05
N_BOOT = 10000
SEED = 0  # bootstrap and sign-flip seed of this arm (the part-2 seed is not reused)
N_MC = 200000
DISP_DECIMALS = (
    4  # displacements in A are rounded to 1e-4 A: float noise of superposition must not decide a pair
)
N_FLOOR_WT = 20  # wild types folded again under other engine settings (noise floor)
FLOOR_SETTINGS = (
    "fp16_esm",
    "repeat",
    "padded",
)  # the noise-floor settings of ESMFold
PRIMARY = ("esmfold_local_plddt", "esmfold_wt_response", "cfef2_local_plddt", "cfef2_wt_response")
SECONDARY_READOUTS = ("mean_plddt", "global_rmsd", "tm", "lddt", "dmap_change")  # intervals only, no test
VERDICTS = ("engines read the substitution", "engines do not", "composition only", "not decided")

BASE_CONTROLS = ("variant", "wt")
MASK_CONTROLS = ("mask_site", "mask_control")
ALL_CONTROLS = (*BASE_CONTROLS, *MASK_CONTROLS, "shuffle")


class StructError(Exception):
    """An input that would make a number wrong; reported in one line."""


def build_items(base: pd.DataFrame, wild: Mapping[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The engine input file and its private key, from the test variants and wild types.

    `base` has one row per wild type (kind "wt") and per variant (kind "broken" or "tolerated"); `wild` maps domain ->
    wild-type sequence. Returns (public, private): public is item_id, control, seq (the only file an engine reads);
    private adds the keys (domain, unit, kind, pair, mutation, position, masked_at, wt_item_id, ...).
    Each variant is checked to be the wild type with exactly its stated substitution. Masks and shuffles come from the
    part-2 generators (`finetune.masked_variants`, `finetune.shuffled_variants`), so the controls are the same objects.
    """
    need = {
        "item_id",
        "domain",
        "unit",
        "unit_corrected",
        "provenance",
        "pair_id",
        "kind",
        "pair",
        "seq",
        "mutation",
    }
    missing = need - set(base.columns)
    if missing:
        raise StructError(f"base table lacks {sorted(missing)}")
    if not base["item_id"].is_unique:
        raise StructError("item_id is not unique")
    wt_item = {}
    for row in base[base["kind"] == "wt"].itertuples(index=False):
        if row.domain in wt_item:
            raise StructError(f"two wild types for {row.domain}")
        wt_item[row.domain] = row.item_id
        if wild.get(row.domain) != row.seq:
            raise StructError(f"{row.domain}: wild-type row differs from the wild-type table")
    public_rows: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []

    def add(
        item_id: str,
        control: str,
        seq: str,
        which: str,
        row: Any,
        position: float,
        base_id: str,
        masked_at: float = math.nan,
    ) -> None:
        public_rows.append({"item_id": item_id, "control": control, "seq": seq})
        private_rows.append(
            {
                "item_id": item_id,
                "base_item_id": base_id,
                "control": control,
                "which": which,
                "domain": row.domain,
                "unit": row.unit,
                "unit_corrected": row.unit_corrected,
                "provenance": row.provenance,
                "kind": row.kind,
                "pair": row.pair,
                "pair_id": row.pair_id,
                "mutation": row.mutation,
                "position": position,
                "masked_at": masked_at,
                "wt_item_id": wt_item.get(row.domain),
            }
        )

    for row in base.itertuples(index=False):
        if row.domain not in wild:
            raise StructError(f"{row.item_id}: no wild type for {row.domain}")
        if row.kind == "wt":
            add(row.item_id, "wt", row.seq, "wt", row, math.nan, row.item_id)
            continue
        if row.kind not in ("broken", "tolerated"):
            raise StructError(f"{row.item_id}: unknown kind {row.kind!r}")
        mut = baselines.parse_mutation(row.mutation)
        if baselines.apply_mutation(wild[row.domain], mut) != row.seq:
            raise StructError(f"{row.item_id}: not the wild type plus {row.mutation}")
        pos = mut.pos - 1
        add(row.item_id, "variant", row.seq, "variant", row, float(pos), row.item_id)
        masked = ft.masked_variants(row.item_id, row.seq, pos)
        controls = ft.control_positions(row.item_id, len(row.seq), pos)
        where = {"p": pos, **{f"q{k}": q for k, q in enumerate(controls, start=1)}}
        for which, seq in masked.items():
            control = "mask_site" if which == "p" else "mask_control"
            if seq[where[which]] != ft.MASK_CHAR or seq.count(ft.MASK_CHAR) != 1:
                raise StructError(f"{row.item_id}-mask-{which}: the X is not where the mask says")
            add(
                f"{row.item_id}-mask-{which}",
                control,
                seq,
                which,
                row,
                float(pos),
                row.item_id,
                masked_at=float(where[which]),
            )
        for which, seq in ft.shuffled_variants(row.item_id, row.seq).items():
            if sorted(seq) != sorted(row.seq):
                raise StructError(f"{row.item_id}-{which}: not a permutation of the variant")
            add(f"{row.item_id}-shuf-{which}", "shuffle", seq, which, row, math.nan, row.item_id)
    public = pd.DataFrame(public_rows)
    private = pd.DataFrame(private_rows)
    if not public["item_id"].is_unique:
        raise StructError("engine item ids collide")
    return public, private


def control_counts(public: pd.DataFrame) -> dict[str, int]:
    """Number of engine inputs per control type, for the note and the cost estimate."""
    counts = public["control"].value_counts().to_dict()
    return {c: int(counts.get(c, 0)) for c in ALL_CONTROLS}


def floor_domains(wt_domains: Sequence[str], n: int = N_FLOOR_WT, seed: int = SEED) -> list[str]:
    """The wild types folded again under other engine settings: a fixed, seeded draw of `n` domains (sorted first, so the
    draw does not depend on file order)."""
    domains = sorted(set(wt_domains))
    if len(domains) < n:
        raise StructError(f"only {len(domains)} wild types for a floor of {n}")
    digest = hashlib.sha256(f"{seed}|floor".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    return sorted(domains[i] for i in rng.choice(len(domains), size=n, replace=False))


def null_outcomes(private_pairs: pd.DataFrame) -> np.ndarray:
    """The no-effect null: `mut_identity` (depends only on the NEW residue) scored on every pair. It must tie at 0.5 on
    every pair, which holds only if the broken and tolerated variants of a pair carry the same new residue. Raises if not,
    so a pairing that does not tie is reported as a failed check, not as a verdict."""
    out = []
    for tol, brk in zip(private_pairs["mut_tol"], private_pairs["mut_brk"], strict=True):
        t = baselines.mut_identity(baselines.parse_mutation(tol))
        b = baselines.mut_identity(baselines.parse_mutation(brk))
        out.append(float(stats.pair_scores([t], [b])[0]))
    arr = np.asarray(out)
    if not np.all(arr == 0.5):
        raise StructError(f"the no-effect null does not tie on {int(np.sum(arr != 0.5))} pairs")
    return arr


def _window(site: int, length: int, half: int = SITE_HALF_WINDOW) -> slice:
    return slice(max(0, site - half), min(length, site + half + 1))


def _check_pred(ca: np.ndarray, plddt: np.ndarray, length: int) -> None:
    """Shapes, and finite coordinates. pLDDT may be NaN for a residue with no atoms (an X residue): it is then left out of the
    means, and a window with no finite pLDDT is an error."""
    if ca.shape != (length, 3) or plddt.shape != (length,):
        raise StructError(f"prediction shapes {ca.shape} and {plddt.shape} for a sequence of {length}")
    if not np.isfinite(ca).all():
        raise StructError("prediction has non-finite coordinates")


def variant_readouts(
    ca: np.ndarray, plddt: np.ndarray, site: int | None, masked: int | None = None
) -> dict[str, float]:
    """Readouts that need only the prediction itself (variant-only group). `site` is 0-based, or None for a shuffle.
    `masked` is the index of an X residue of a masked item: it is left out of every mean, whatever pLDDT the engine gives
    it (ESMFold returns none, cf-ef2 returns one), so that the engines are read on the same residues."""
    length = len(plddt)
    keep = np.ones(length, dtype=bool)
    if masked is not None:
        keep[int(masked)] = False
    out = {"mean_plddt": _finite_mean(plddt[keep])}
    if site is not None:
        win = _window(site, length)
        sel = np.zeros(length, dtype=bool)
        sel[win] = True
        out["local_plddt"] = _finite_mean(plddt[sel & keep])
    return out


def _finite_mean(values: np.ndarray) -> float:
    """Mean over the finite values; an all-missing slice is an error, never a silent NaN in a pair."""
    v = np.asarray(values, dtype=float)
    finite = v[np.isfinite(v)]
    if not finite.size:
        raise StructError("no finite pLDDT in the slice")
    return float(finite.mean())


def wt_relative_readouts(ca: np.ndarray, wt_ca: np.ndarray, site: int) -> dict[str, float]:
    """Readouts of a variant prediction against the WT prediction of the same engine. Both are (L, 3) C-alpha arrays of the
    same length (a substitution keeps the length). Superposition is global (Kabsch on all C-alpha of the variant onto the
    WT); the local displacement is then read within +-8 residues of the site."""
    if ca.shape != wt_ca.shape:
        raise StructError(f"variant and WT predictions differ in shape: {ca.shape} vs {wt_ca.shape}")
    length = len(ca)
    rot, mu_m, mu_f = fold3.kabsch(ca, wt_ca)
    sup = (ca - mu_m) @ rot + mu_f
    disp = np.linalg.norm(sup - wt_ca, axis=1)
    win = _window(site, length)
    d_var = np.linalg.norm(ca[site] - ca, axis=1)
    d_wt = np.linalg.norm(wt_ca[site] - wt_ca, axis=1)
    near = (d_wt <= CONTACT_RADIUS) & (np.arange(length) != site)
    return {
        "local_disp": round(float(disp[win].mean()), DISP_DECIMALS),
        "global_rmsd": float(math.sqrt(float((disp**2).mean()))),
        "tm": float(fold3.tm_score(ca, wt_ca, norm="full")),
        "lddt": float(fold3.lddt_ca(ca, wt_ca)),
        "dmap_change": float(np.abs(d_var - d_wt)[near].mean()) if near.any() else math.nan,
    }


def wt_response_score(readouts: Mapping[str, float]) -> float:
    """The registered WT-relative primary, oriented so that higher = tolerated: minus the local displacement."""
    return -float(readouts["local_disp"])


def pair_table(private: pd.DataFrame) -> pd.DataFrame:
    """One row per pair: the item ids and mutations of its tolerated and broken variants, and the unit columns."""
    var = private[private["control"] == "variant"]
    wide = var.pivot(index="pair_id", columns="kind", values="item_id")
    muts = var.pivot(index="pair_id", columns="kind", values="mutation")
    if set(wide.columns) != {"broken", "tolerated"} or wide.isna().any().any():
        raise StructError("a pair does not have exactly one broken and one tolerated variant")
    meta = var.drop_duplicates("pair_id").set_index("pair_id")[
        ["domain", "unit", "unit_corrected", "provenance"]
    ]
    out = meta.join(wide).join(muts, rsuffix="_mut")
    out = out.rename(
        columns={
            "tolerated": "id_tol",
            "broken": "id_brk",
            "tolerated_mut": "mut_tol",
            "broken_mut": "mut_brk",
        }
    )
    return out.reset_index()


def pair_outcomes(pairs: pd.DataFrame, score: Mapping[str, float]) -> pd.DataFrame:
    """Pair outcome 1 / 0.5 / 0 (stats.pair_scores) for one score per variant item id. A missing score is an error."""
    t = pairs["id_tol"].map(score).astype(float).to_numpy()
    b = pairs["id_brk"].map(score).astype(float).to_numpy()
    if not (np.isfinite(t).all() and np.isfinite(b).all()):
        raise StructError("a pair has no finite score for one of its variants")
    out = pairs[["pair_id", "domain", "unit", "unit_corrected", "provenance"]].copy()
    out["outcome"] = stats.pair_scores(t, b)
    return out


def accuracy_row(
    outcomes: pd.DataFrame,
    units: str,
    label: Mapping[str, Any],
    n_boot: int = N_BOOT,
    seed: int = SEED,
    n_mc: int = N_MC,
) -> dict[str, Any]:
    """Unit-weighted pair accuracy with a unit bootstrap interval, and a sign-flip test of the unit accuracies against 0.5."""
    row = dict(label)
    values = outcomes["outcome"].to_numpy(dtype=float)
    unit_labels = outcomes[units].to_numpy()
    per_unit, grand = stats.unit_means(values, unit_labels)
    lo, hi = stats.unit_bootstrap_ci(values, unit_labels, n_boot=n_boot, seed=seed)
    res = stats.sign_flip_test(per_unit - 0.5, n_mc=n_mc, seed=seed)
    row.update(
        units=units,
        n_pairs=int(len(values)),
        n_units=int(len(per_unit)),
        accuracy=float(grand),
        ci_low=lo,
        ci_high=hi,
        p=res.p,
        p_method=res.method,
        ties=int((values == 0.5).sum()),
    )
    return row


def paired_row(
    a: pd.DataFrame,
    b: pd.DataFrame,
    label: Mapping[str, Any],
    units: str,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    n_mc: int = N_MC,
) -> dict[str, Any]:
    """a minus b on the same pairs (pair_id must match row by row): per-unit difference, unit bootstrap interval,
    sign-flip p against 0. Interval only is what the registered reading uses for the paired contrast."""
    if not np.array_equal(a["pair_id"].to_numpy(), b["pair_id"].to_numpy()):
        raise StructError("the two outcome tables are not aligned on pair_id")
    pd_res = stats.paired_difference(
        a["outcome"].to_numpy(dtype=float),
        b["outcome"].to_numpy(dtype=float),
        a[units].to_numpy(),
        ids_a=a["pair_id"].to_numpy(),
        ids_b=b["pair_id"].to_numpy(),
        n_boot=n_boot,
        seed=seed,
        n_mc=n_mc,
    )
    row = dict(label)
    row.update(
        units=units,
        n_pairs=pd_res.n_pairs,
        n_units=pd_res.n_units,
        diff=pd_res.diff,
        ci_low=pd_res.ci_low,
        ci_high=pd_res.ci_high,
        p=pd_res.p,
        p_method=pd_res.p_method,
    )
    return row


def holm_column(rows: list[dict[str, Any]], names: Sequence[str]) -> list[dict[str, Any]]:
    """Adds `p_holm` to the rows whose `name` is in `names`, Holm over exactly those rows (the registered family)."""
    picked = [r for r in rows if r["name"] in names]
    if len(picked) != len(names):
        raise StructError(f"expected one row for each of {list(names)}, found {len(picked)}")
    adj = stats.holm([r["p"] for r in picked])
    for row, value in zip(picked, adj, strict=True):
        row["p_holm"] = float(value)
    return rows


def masking_table(mask_private: pd.DataFrame, scores: Mapping[str, float]) -> pd.DataFrame:
    """D per variant on the local pLDDT: score with the site masked minus the mean of three control masks (part2.masking_table).
    `mask_private` is the private table restricted to the mask rows (its item_id column is the mask id)."""
    return part2.masking_table(
        mask_private.rename(columns={"item_id": "mask_id"}), pd.Series(scores, dtype=float)
    )


def masking_row(table: pd.DataFrame, unit_of: Mapping[str, str], n_boot: int = N_BOOT) -> dict[str, Any]:
    """The masking contrast over units: mean over units of [mean D broken - mean D tolerated], with its interval and a
    sign-flip p against 0 (part2.masking_test, with the corrected units)."""
    return part2.masking_test(
        table, unit_of, {"name": "masking_local_plddt", "units": "corrected"}, tested=True
    )


def shuffle_scores(shuf_private: pd.DataFrame, scores: Mapping[str, float]) -> pd.DataFrame:
    """Mean score of the three shuffles of each variant (part2.shuffle_scores; the names s1..s3 are the same)."""
    shuf = shuf_private.rename(columns={"item_id": "shuf_id"})
    return part2.shuffle_scores(shuf, pd.Series(scores, dtype=float))


def shuffle_rows(
    pairs: pd.DataFrame,
    shuf_means: pd.DataFrame,
    real: Mapping[str, float],
    label: Mapping[str, Any],
    units: str = "unit_corrected",
    n_boot: int = N_BOOT,
    seed: int = SEED,
    n_mc: int = N_MC,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """(accuracy on shuffles, change from the real variants, registered reading) for one readout.

    The shuffle outcome uses the mean of the shuffle scores of each member of the pair; the real outcome uses the real
    variants on the same readout. The change is the shuffled accuracy minus the real accuracy, per unit."""
    tol = shuf_means["s_mean"].reindex(pairs["id_tol"]).to_numpy(dtype=float)
    brk = shuf_means["s_mean"].reindex(pairs["id_brk"]).to_numpy(dtype=float)
    if not (np.isfinite(tol).all() and np.isfinite(brk).all()):
        raise StructError("a pair has no complete set of shuffle scores")
    out_s = pairs[["pair_id", "domain", units]].copy()
    out_s["outcome"] = stats.pair_scores(tol, brk)
    real_out = pair_outcomes(pairs, real)
    a_shuf = accuracy_row(out_s, units, dict(label, measure="shuffled"), n_boot, seed, n_mc)
    a_real = accuracy_row(real_out, units, dict(label, measure="real"), n_boot, seed, n_mc)
    delta_per_unit = per_unit_difference(out_s, real_out, units)
    lo, hi = stats.unit_bootstrap_ci(delta_per_unit, np.arange(len(delta_per_unit)), n_boot=n_boot, seed=seed)
    sf = stats.sign_flip_test(delta_per_unit, n_mc=n_mc, seed=seed)
    delta = dict(
        label,
        measure="shuffled minus real",
        accuracy=float(delta_per_unit.mean()),
        ci_low=lo,
        ci_high=hi,
        p=sf.p,
        p_method=sf.method,
        n_units=int(len(delta_per_unit)),
        units=units,
    )
    return a_shuf, a_real, delta


def per_unit_difference(a: pd.DataFrame, b: pd.DataFrame, units: str) -> np.ndarray:
    """Per-unit mean of (a outcome minus b outcome), with both tables aligned on pair_id."""
    if not np.array_equal(a["pair_id"].to_numpy(), b["pair_id"].to_numpy()):
        raise StructError("outcome tables are not aligned")
    per_a, _ = stats.unit_means(a["outcome"].to_numpy(dtype=float), a[units].to_numpy())
    per_b, _ = stats.unit_means(b["outcome"].to_numpy(dtype=float), b[units].to_numpy())
    return per_a - per_b


def composition_reading(
    a_shuf: Mapping[str, Any], delta: Mapping[str, Any], margin: float = COMPOSITION_MARGIN
) -> str:
    """The registered part-2 reading applied to the shuffles: 'composition suffices', 'order is needed', 'part of it'
    or 'not decided' (part2.composition_reading; the interval ends are those of the shuffled accuracy and of its change)."""
    return part2.composition_reading(a_shuf, delta, margin)["verdict"]


def floor_row(effect: np.ndarray, floor: np.ndarray, label: Mapping[str, Any]) -> dict[str, Any]:
    """A readout's effect against the noise floor: median effect, the 95th percentile of the floor, and 'resolved' when the
    median effect is above that percentile. Below it the readout is reported as 'not resolved' (WP4 section 1)."""
    e = np.asarray(effect, dtype=float)
    f = np.asarray(floor, dtype=float)
    if not (np.isfinite(e).all() and np.isfinite(f).all()) or not len(e) or not len(f):
        raise StructError("floor comparison needs finite, non-empty arrays")
    p95 = float(np.quantile(f, 0.95))
    med = float(np.median(e))
    return dict(
        label,
        n_effect=int(len(e)),
        n_floor=int(len(f)),
        median_effect=med,
        floor_p95=p95,
        floor_max=float(f.max()),
        reading="resolved" if med > p95 else "not resolved",
    )


def reading(
    primary: Mapping[str, Any],
    variant_only: Mapping[str, Any],
    paired_diff: Mapping[str, Any],
    shuffle_delta: Mapping[str, Any],
    shuffle_reading: str,
    masking: Mapping[str, Any],
    alpha: float = ALPHA,
    margin: float = COMPOSITION_MARGIN,
) -> str:
    """The registered reading, one of VERDICTS, from rows with the fields used below.

    1. "engines read the substitution": WT-relative primary interval above 0.5, Holm p < alpha, and the paired
       difference to the variant-only local pLDDT above 0. (`shuffle_delta` is accepted but unused: shuffles exist only
       for whole-chain mean pLDDT, which is not the primary.)
    2. "engines do not": the primary interval includes 0.5, or lies entirely below the variant-only readout's interval.
    3. "composition only": shuffles stay within the margin and above chance (part-2 reading) and the masking interval
       includes 0.
    4. otherwise "not decided".
    """
    p_lo, p_hi = float(primary["ci_low"]), float(primary["ci_high"])
    if p_lo > 0.5 and float(primary["p_holm"]) < alpha and float(paired_diff["ci_low"]) > 0:
        return VERDICTS[0]
    if (p_lo <= 0.5 <= p_hi) or p_hi < float(variant_only["ci_low"]):
        return VERDICTS[1]
    m_lo, m_hi = float(masking["ci_low"]), float(masking["ci_high"])
    if shuffle_reading == "composition suffices" and m_lo <= 0.0 <= m_hi:
        return VERDICTS[2]
    return VERDICTS[3]


def parse_pdb_ca(text: str, length: int) -> tuple[np.ndarray, np.ndarray]:
    """C-alpha coordinates and per-residue pLDDT from a PDB file whose B-factors hold pLDDT (cf-ef2 output). The scale is
    measured as in baselines.plddt_factor: 0-1 values are multiplied by 100, and a value outside both ranges is an error.
    Residues are taken in file order and must be exactly `length`, one CA each, with no alternate locations."""
    ca, raw = [], []
    for line in text.splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        if line[16:17].strip():
            raise StructError("alternate locations in the PDB output")
        ca.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        raw.append(float(line[60:66]))
    if len(ca) != length:
        raise StructError(f"PDB has {len(ca)} C-alpha atoms for a sequence of {length}")
    raw_arr = np.asarray(raw, dtype=float)
    factor = baselines.plddt_factor(float(raw_arr.max()))
    return np.asarray(ca, dtype=np.float32), (raw_arr * factor).astype(np.float32)


def check_consecutive_ca(ca: np.ndarray) -> float:
    """Median C-alpha to C-alpha distance of consecutive residues; the runners refuse a prediction whose median is not
    about 3.8 A (a wrong atom slot or a broken fold), as steps/p3_esmfold.py does."""
    step = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    med = float(np.median(step))
    if not np.isfinite(ca).all() or not 3.5 < med < 4.1:
        raise StructError(f"consecutive C-alpha distances have median {med:.2f} A")
    return med


Preds = Mapping[str, tuple[np.ndarray, np.ndarray]]  # item_id -> (C-alpha (L, 3), per-residue pLDDT)
MASK_KINDS = ("mask_site", "mask_control")
SECONDARY_SIGN = {"mean_plddt": 1.0, "global_rmsd": -1.0, "tm": 1.0, "lddt": 1.0, "dmap_change": -1.0}


def readout_maps(private: pd.DataFrame, preds: Preds) -> dict[str, dict[str, float]]:
    """Raw readouts per item id, for the items an engine has folded. The kinds that carry each readout are fixed in the
    module docstring. `local_disp` is the displacement (higher = more moved); `wt_response` is its negative (higher =
    tolerated); the others are raw WT-relative values, signed later."""
    names = (
        "mean_plddt",
        "local_plddt",
        "local_disp",
        "wt_response",
        "global_rmsd",
        "tm",
        "lddt",
        "dmap_change",
    )
    maps: dict[str, dict[str, float]] = {k: {} for k in names}
    for row in private.itertuples(index=False):
        cid, control = row.item_id, row.control
        if cid not in preds or control not in (*BASE_CONTROLS, *MASK_KINDS, "shuffle"):
            continue
        ca, plddt = preds[cid]
        _check_pred(ca, plddt, len(plddt))
        site = None if (control == "shuffle" or not np.isfinite(row.position)) else int(row.position)
        masked = int(row.masked_at) if np.isfinite(row.masked_at) else None
        if control == "variant":
            maps["mean_plddt"][cid] = variant_readouts(ca, plddt, None)["mean_plddt"]
        if control == "shuffle":
            maps["mean_plddt"][cid] = variant_readouts(ca, plddt, None)["mean_plddt"]
        if site is not None:
            maps["local_plddt"][cid] = variant_readouts(ca, plddt, site, masked)["local_plddt"]
        if control == "variant" and row.wt_item_id in preds:
            w = wt_relative_readouts(ca, preds[row.wt_item_id][0], site)
            maps["local_disp"][cid] = w["local_disp"]
            maps["wt_response"][cid] = wt_response_score(w)
            for k in ("global_rmsd", "tm", "lddt", "dmap_change"):
                maps[k][cid] = w[k]
    return maps


def _has_controls(private: pd.DataFrame, maps: Mapping[str, Mapping[str, float]]) -> bool:
    """True when every masked item and every shuffle of this engine has its readout."""
    masks = private.loc[private["control"].isin(MASK_KINDS), "item_id"]
    shuffles = private.loc[private["control"] == "shuffle", "item_id"]
    if masks.empty or shuffles.empty:
        return False
    return bool(
        all(i in maps["local_plddt"] for i in masks) and all(i in maps["mean_plddt"] for i in shuffles)
    )


def _floor_rows(
    private: pd.DataFrame, default: Preds, floor: Mapping[str, Preds], maps: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Noise floor (WP4 section 1): how far a wild type moves under another ESMFold setting, at the sites of its variants,
    against the effect of the substitutions (median over variants). Empty when no floor predictions are given."""
    rows: list[dict[str, Any]] = []
    if not floor:
        return rows
    variants = private[private["control"] == "variant"]
    for config, preds in floor.items():
        floor_disp, floor_plddt, obs_disp, obs_plddt = [], [], [], []
        for row in variants.itertuples(index=False):
            wt, site = row.wt_item_id, int(row.position)
            if wt not in preds or wt not in default or row.item_id not in maps["local_disp"]:
                continue
            win = _window(site, len(default[wt][1]))
            floor_disp.append(wt_relative_readouts(preds[wt][0], default[wt][0], site)["local_disp"])
            floor_plddt.append(abs(_finite_mean(preds[wt][1][win]) - _finite_mean(default[wt][1][win])))
            obs_disp.append(maps["local_disp"][row.item_id])
            obs_plddt.append(abs(maps["local_plddt"][row.item_id] - _finite_mean(default[wt][1][win])))
        if not floor_disp:
            continue
        rows.append(
            floor_row(
                np.asarray(obs_disp),
                np.asarray(floor_disp),
                {
                    "config": config,
                    "readout": "local_disp",
                    "effect": "variant minus WT displacement, median over variants",
                },
            )
        )
        rows.append(
            floor_row(
                np.asarray(obs_plddt),
                np.asarray(floor_plddt),
                {"config": config, "readout": "local_plddt", "effect": "|variant minus WT| local pLDDT"},
            )
        )
    return rows


def analyse(
    private: pd.DataFrame,
    preds_by_engine: Mapping[str, Preds],
    floor: Mapping[str, Preds] | None = None,
    n_boot: int = N_BOOT,
    n_mc: int = N_MC,
) -> dict[str, pd.DataFrame]:
    """Every registered test and table of WP4 (sections 4 and 7).

    `private` is items_struct_private.csv; `preds_by_engine` maps "esmfold" and/or "cfef2" to the default-setting
    predictions; `floor` maps a noise-floor setting (FLOOR_SETTINGS) to ESMFold's predictions of the wild types.
    Primary family (Holm, corrected units): local pLDDT and WT-relative response per engine. Second family (Holm over
    two, per engine with controls): masking contrast and shuffled accuracy. An engine without controls is "not decided".
    """
    pairs = pair_table(private)
    variant_ids = set(pairs["id_tol"]) | set(pairs["id_brk"])
    acc: list[dict[str, Any]] = []
    paired: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    outcomes: list[pd.DataFrame] = []
    state: dict[str, dict[str, Any]] = {}
    for engine, preds in preds_by_engine.items():
        maps = readout_maps(private, preds)
        for readout in ("local_plddt", "wt_response"):
            missing = variant_ids - set(maps[readout])
            if missing:
                raise StructError(f"{engine}: {readout} is missing for {len(missing)} variants")
        loc_out = pair_outcomes(pairs, maps["local_plddt"])
        wt_out = pair_outcomes(pairs, maps["wt_response"])
        for readout, out_df in (("local_plddt", loc_out), ("wt_response", wt_out)):
            outcomes.append(out_df.assign(engine=engine, readout=readout))
            for units in ("unit_corrected", "unit"):
                label = {
                    "name": f"{engine}_{readout}|{units}",
                    "engine": engine,
                    "readout": readout,
                    "family": "primary",
                }
                acc.append(accuracy_row(out_df, units, label, n_boot, SEED, n_mc))
        for units in ("unit_corrected", "unit"):
            label = {
                "name": f"{engine}_wt_minus_local|{units}",
                "engine": engine,
                "contrast": "wt_response minus local_plddt",
            }
            paired.append(paired_row(wt_out, loc_out, label, units, n_boot, SEED, n_mc))
        for readout, sign in SECONDARY_SIGN.items():
            values = {k: sign * v for k, v in maps[readout].items() if k in variant_ids}
            if len(values) < len(variant_ids):
                continue
            row = accuracy_row(
                pair_outcomes(pairs, values),
                "unit_corrected",
                {
                    "name": f"{engine}_{readout}|unit_corrected",
                    "engine": engine,
                    "readout": readout,
                    "family": "secondary",
                },
                n_boot,
                SEED,
                n_mc,
            )
            row.update(p=math.nan, p_method="descriptive, no test")
            acc.append(row)
        state[engine] = {"maps": maps}
        if not _has_controls(private, maps):
            continue
        table = masking_table(private[private["control"].isin(MASK_KINDS)].copy(), maps["local_plddt"])
        unit_of = dict(zip(private["domain"], private["unit_corrected"], strict=True))
        m_row = masking_row(table, unit_of, n_boot)
        shuf_means = shuffle_scores(private[private["control"] == "shuffle"].copy(), maps["mean_plddt"])
        real = {k: maps["mean_plddt"][k] for k in variant_ids}
        a_shuf, _a_real, delta = shuffle_rows(
            pairs, shuf_means, real, {"engine": engine}, "unit_corrected", n_boot, SEED, n_mc
        )
        s_reading = composition_reading(a_shuf, delta)
        state[engine].update(controls=(m_row, a_shuf, delta), s_reading=s_reading)
        for name, test, src in (
            (f"{engine}_masking|unit_corrected", "masking", m_row),
            (f"{engine}_shuffle_accuracy|unit_corrected", "shuffle accuracy", a_shuf),
            (f"{engine}_shuffle_minus_real|unit_corrected", "shuffle change", delta),
        ):
            controls.append(
                {
                    "name": name,
                    "engine": engine,
                    "test": test,
                    "diff": src.get("diff", src.get("accuracy")),
                    "ci_low": src["ci_low"],
                    "ci_high": src["ci_high"],
                    "p": src["p"],
                    "p_method": src["p_method"],
                    "n_units": src["n_units"],
                }
            )

    # primary family: one Holm over the corrected-unit primaries present
    primary = [r for r in acc if r.get("family") == "primary" and r["units"] == "unit_corrected"]
    for row, value in zip(primary, stats.holm([r["p"] for r in primary]), strict=True):
        row["p_holm"] = float(value)
    # second family, per engine: masking and shuffle accuracy, Holm over those two
    for engine in state:
        fam2 = [c for c in controls if c["engine"] == engine and c["test"] in ("masking", "shuffle accuracy")]
        for c, value in zip(fam2, stats.holm([c["p"] for c in fam2]), strict=True):
            c["p_holm"] = float(value)

    by_name = {r["name"]: r for r in acc}
    verdicts: list[dict[str, Any]] = []
    for engine in preds_by_engine:
        if "controls" not in state.get(engine, {}):
            verdicts.append(
                {
                    "engine": engine,
                    "verdict": VERDICTS[3],
                    "reason": "controls (masks, shuffles) not run on this engine",
                }
            )
            continue
        m_row, a_shuf, delta = state[engine]["controls"]
        wt_row = by_name[f"{engine}_wt_response|unit_corrected"]
        loc_row = by_name[f"{engine}_local_plddt|unit_corrected"]
        pd_row = next(p for p in paired if p["name"] == f"{engine}_wt_minus_local|unit_corrected")
        verdict = reading(wt_row, loc_row, pd_row, delta, state[engine]["s_reading"], m_row)
        verdicts.append(
            {
                "engine": engine,
                "verdict": verdict,
                "shuffle_reading": state[engine]["s_reading"],
                "wt_response_p_holm": wt_row["p_holm"],
            }
        )

    floor_rows = (
        _floor_rows(
            private,
            preds_by_engine.get("esmfold", {}),
            floor or {},
            state.get("esmfold", {"maps": {"local_disp": {}, "local_plddt": {}}})["maps"],
        )
        if "esmfold" in preds_by_engine
        else []
    )
    null_ties = int(np.sum(null_outcomes(pairs) == 0.5))
    counts = []
    for engine, preds in preds_by_engine.items():
        present = private[private["item_id"].isin(list(preds.keys()))]
        for control, n in present["control"].value_counts().items():
            counts.append({"engine": engine, "control": control, "n_folded": int(n)})
    return {
        "struct_accuracy": pd.DataFrame(acc),
        "struct_paired": pd.DataFrame(paired),
        "struct_controls": pd.DataFrame(controls),
        "struct_verdict": pd.DataFrame(verdicts),
        "struct_floor": pd.DataFrame(floor_rows),
        "struct_null": pd.DataFrame(
            [{"test": "no-effect null (mut_identity)", "n_pairs": len(pairs), "n_ties_at_0.5": null_ties}]
        ),
        "struct_counts": pd.DataFrame(counts),
        "struct_pairs": pd.concat(outcomes, ignore_index=True) if outcomes else pd.DataFrame(),
    }
