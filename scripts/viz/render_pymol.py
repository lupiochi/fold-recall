"""Draw the structure videos and gallery images with PyMOL (rendering only; no score is computed or changed).

    python scripts/viz/render_pymol.py prep   --job <job> --viz <root>/p4/viz   numpy only: superpose, camera, plan
    python scripts/viz/render_pymol.py frames --job <job> --viz <root>/p4/viz [--part P --of N]   PyMOL: ray-trace PNGs
Jobs: learn | shuffle | gallery_q25 | gallery_q50 | gallery_q75. Panels are always separate (no overlay, no
transparency); residues without experimental coordinates are left out of the experimental panel.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

W, H = 480, 480
FPS = 30
ROCK_DEG = 25.0
FOV = 20.0
FILL = 0.83  # the widest point of the rocking reaches this share of the panel's half-size
PAD = 0.0  # A added to every CA extent (the ribbon adds about 0.5 A by itself)
THREE = dict(
    zip(
        "ACDEFGHIKLMNPQRSTVWY",
        "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
        strict=True,
    )
)


def add_oxygen(bb: np.ndarray) -> np.ndarray:
    """(L,3,3) N,CA,C -> (L,4,3) N,CA,C,O; O in the peptide plane, 1.23 A from C, opposite the next N (last residue: opposite N)."""
    n, ca, c = bb[:, 0], bb[:, 1], bb[:, 2]
    nxt = np.vstack([n[1:], n[-1:]])
    u1 = ca - c
    u2 = nxt - c
    u2[-1] = n[-1] - c[-1]
    u1 /= np.linalg.norm(u1, axis=1, keepdims=True) + 1e-9
    u2 /= np.linalg.norm(u2, axis=1, keepdims=True) + 1e-9
    d = -(u1 + u2)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return np.concatenate([bb, (c + 1.231 * d)[:, None, :]], axis=1)


def _wkabsch(p: np.ndarray, q: np.ndarray, w: np.ndarray):
    """R, t with q ~ p @ R + t (weighted)."""
    w = w / w.sum()
    mp, mq = (p * w[:, None]).sum(0), (q * w[:, None]).sum(0)
    h = ((p - mp) * w[:, None]).T @ (q - mq)
    u, _, vt = np.linalg.svd(h)
    s = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ s @ vt
    return r, mq - mp @ r


def superpose(mob: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Transform all atoms of `mob` (L,3,3) onto `ref` (L,3,3): index-matched CA, plain Kabsch first, then a few
    TM-weighted refinements (weights 1/(1+(d/d0)^2)) so that a well-predicted part decides the orientation."""
    ok = np.isfinite(ref[:, 1, 0]) & np.isfinite(mob[:, 1, 0])
    p, q = mob[ok, 1].astype(float), ref[ok, 1].astype(float)
    n = len(ref)
    d0 = max(1.24 * max(n - 15, 1) ** (1 / 3) - 1.8, 0.5)
    r, t = _wkabsch(p, q, np.ones(len(p)))
    for _ in range(30):
        d = np.linalg.norm(p @ r + t - q, axis=1)
        r, t = _wkabsch(p, q, 1.0 / (1.0 + (d / d0) ** 2))
    return (mob.astype(float) @ r + t).astype(np.float32)


def pca_frame(ca: np.ndarray):
    """Centre and rotation (rows = principal axes, longest first) of the experimental CA atoms."""
    pts = ca[np.isfinite(ca[:, 0])]
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt[2] *= -1
    return c, vt


def smooth(a: float) -> float:
    return a * a * (3 - 2 * a)


def timeline(job: str):
    """Returns (list of [state_a, state_b, alpha, ss_state, angle_deg], meta)."""
    if job == "learn":
        hold, morph, last = round(1.6 * FPS), round(0.6 * FPS), round((1.6 + 2.5) * FPS)
        seq, meta = [], []
        for e in range(6):
            nh = hold if e < 5 else last
            start = len(seq)
            seq += [[e, e, 0.0, e] for _ in range(nh)]
            meta.append({"epoch": e + 1, "start": start, "end": start + nh})
            if e < 5:
                seq += [[e, e + 1, smooth((i + 1) / (morph + 1)), e + 1] for i in range(morph)]
    elif job == "shuffle":
        seq, meta = [[0, 0, 0.0, 0] for _ in range(round(8.0 * FPS))], []
    else:
        seq, meta = [[0, 0, 0.0, 0]], []
    n = len(seq)
    for i, row in enumerate(seq):
        row.append(ROCK_DEG * math.sin(2 * math.pi * i / n) if n > 1 else 0.0)
    return seq, meta


def fit_distance(pts: np.ndarray, fov: float, fill: float, pad: float, w: int, h: int, rock: float) -> float:
    """Camera distance at which the union of `pts` (camera frame, origin on the rock axis) fills `fill` of the panel's
    smaller half-size at the worst rocking angle, perspective included (points nearer the camera are magnified)."""
    t = math.tan(math.radians(fov / 2))
    half_w, half_h = (t, t * h / w) if w >= h else (t * w / h, t)  # half-size of the view per unit distance
    lo, hi = float(np.linalg.norm(pts, axis=1).max()) + pad + 1.0, 5000.0
    angs = np.radians(np.linspace(-rock, rock, 101))
    rx = [
        (
            pts[:, 0] * math.cos(a) + pts[:, 2] * math.sin(a),
            -pts[:, 0] * math.sin(a) + pts[:, 2] * math.cos(a),
        )
        for a in angs
    ]

    def need(d: float) -> float:  # worst projected half-extent / distance
        worst = 0.0
        for x, z in rx:
            m = d / (d - z)
            worst = max(
                worst,
                float(((np.abs(x) + pad) * m).max()) / (d * half_w),
                float(((np.abs(pts[:, 1]) + pad) * m).max()) / (d * half_h),
            )
        return worst

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if need(mid) > fill:
            lo = mid
        else:
            hi = mid
    return hi


def prep(job: str, saved: Path, sel: dict, work: Path, seqs: dict) -> None:
    z = np.load(saved)
    if job == "learn":
        cid = sel["val"]["q75"]["chain_id"]
        ref = z[f"ref|{cid}"]
        panels = [
            ("experimental", [ref] * 6),
            ("P4-LLM", [z[f"P4-LLM|{cid}|{e}"] for e in range(1, 7)]),
            ("P4-LLM-R", [z[f"P4-LLM-R|{cid}|{e}"] for e in range(1, 7)]),
        ]
    elif job == "shuffle":
        cid = sel["test"]["t75"]["chain_id"]
        ref = z[f"ref|{cid}"]
        panels = [
            ("experimental", [ref]),
            ("P4-LLM real", [z[f"saved_real|{cid}"]]),
            ("P4-LLM shuffled", [z[f"saved_shufseq|{cid}"]]),
        ]
    else:
        q = job.split("_")[1]
        cid = sel["val"][q]["chain_id"]
        ref = z[f"ref|{cid}"]
        panels = [("experimental", [ref]), ("P4-LLM epoch 6", [z[f"P4-LLM|{cid}|6"]])]
    S, P, L = len(panels[0][1]), len(panels), len(ref)
    c, rot = pca_frame(ref[:, 1])
    states = np.zeros((S, P, L, 4, 3), np.float32)
    for pi, (_, lst) in enumerate(panels):
        for s, bb in enumerate(lst):
            moved = bb if pi == 0 else superpose(bb, ref)
            full = add_oxygen(np.where(np.isfinite(moved), moved, 0.0).astype(np.float32))
            full = (full - c) @ rot.T  # camera frame, experimental centroid at the origin
            full[~np.isfinite(moved[:, 1, 0])] = np.nan
            states[s, pi] = full
    mask = np.ones((P, L), bool)
    mask[0] = np.isfinite(ref[:, 1, 0])
    # camera: fixed for the whole video, ONE zoom for all panels (union of every superposed structure in every frame);
    # vertical = principal axis 2, rocking about it
    ca_all = states[:, :, :, 1, :][np.broadcast_to(mask[None, :, :], (S, P, L))]
    ca_all = ca_all[np.isfinite(ca_all[:, 0])]
    mid = 0.5 * (ca_all.min(0) + ca_all.max(0))  # rock about the centre of the union's bounding box
    states -= mid.astype(np.float32)
    ca_all -= mid
    half_h = float(np.abs(ca_all[:, 1]).max())
    rad_xz = float(np.sqrt(ca_all[:, 0] ** 2 + ca_all[:, 2] ** 2).max())
    dist = fit_distance(ca_all, FOV, FILL, PAD, W, H, 0.0 if job.startswith("gallery") else ROCK_DEG)
    rad3 = float(np.linalg.norm(ca_all, axis=1).max()) + PAD + 5.0
    tl, meta = timeline(job)
    plan = {
        "job": job,
        "chain": cid,
        "length": L,
        "seq": seqs[cid],
        "panels": [p[0] for p in panels],
        "n_states": S,
        "timeline": tl,
        "epoch_frames": meta,
        "fps": FPS,
        "dist": dist,
        "clip": [dist - rad3, dist + rad3],
        "fov": FOV,
        "rad3": rad3,
        "extent": {"half_h": half_h, "rad_xz": rad_xz},
        "size": [W, H],
    }
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(work / f"{job}.plan.npz", states=states, mask=mask)
    (work / f"{job}.plan.json").write_text(json.dumps(plan), encoding="utf-8")
    print(
        job,
        cid,
        L,
        "frames",
        len(tl),
        "dist",
        round(dist, 1),
        "half_h",
        round(half_h, 1),
        "rad_xz",
        round(rad_xz, 1),
        flush=True,
    )


def write_pdb(path: Path, seq: str, atoms: np.ndarray, mask: np.ndarray) -> None:
    names = ("N", "CA", "C", "O")
    lines, conect, k, first = [], [], 0, {}
    for i, aa in enumerate(seq):
        if not mask[i]:
            continue
        first[i] = k + 1
        for a in range(4):
            x, y, zc = atoms[i, a]
            k += 1
            lines.append(
                f"ATOM  {k:5d} {names[a]:^4s} {THREE.get(aa, 'ALA')} A{i + 1:4d}    {x:8.3f}{y:8.3f}{zc:8.3f}  1.00{i + 1:6.2f}           {names[a][0]}"
            )
    for (
        i,
        f,
    ) in first.items():  # explicit bonds: a predicted backbone is not always within PyMOL's distance cut
        conect += [(f, f + 1), (f + 1, f + 2), (f + 2, f + 3)]
        if i + 1 in first:
            conect.append((f + 2, first[i + 1]))
    lines += [f"CONECT{a:5d}{b:5d}" for a, b in conect]
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def frames(job: str, work: Path, part: int, of: int, outdir: Path) -> None:
    import pymol
    from pymol import cmd

    pymol.finish_launching(["pymol", "-cq"])
    plan = json.loads((work / f"{job}.plan.json").read_text(encoding="utf-8"))
    z = np.load(work / f"{job}.plan.npz")
    states, mask = z["states"], z["mask"]
    S, P, L = states.shape[:3]
    outdir.mkdir(parents=True, exist_ok=True)
    cmd.reinitialize()
    for key, val in dict(
        ray_opaque_background=1,
        ray_shadow=0,
        antialias=2,
        ambient=0.45,
        direct=0.55,
        reflect=0.45,
        specular=0.15,
        shininess=20,
        depth_cue=0,
        ray_trace_fog=0,
        cartoon_fancy_helices=1,
        cartoon_fancy_sheets=1,
        cartoon_smooth_loops=1,
        cartoon_sampling=14,
        cartoon_loop_radius=0.28,
        cartoon_tube_radius=0.28,
        cartoon_oval_length=1.25,
        cartoon_rect_length=1.4,
        cartoon_rect_width=0.35,
        field_of_view=plan["fov"],
        ray_trace_mode=0,
        orthoscopic=0,
        ray_max_passes=25,
    ).items():
        cmd.set(key, val)
    cmd.bg_color("white")
    # secondary structure per (state, panel): dss on a scratch object, once
    ss = {}
    for s in range(S):
        for p in range(P):
            tmp = work / f"{job}_s{s}_p{p}_part{part}.pdb"
            write_pdb(tmp, plan["seq"], states[s, p], mask[p])
            cmd.load(str(tmp), "tmp")
            cmd.dss("tmp")
            got: list = []
            cmd.iterate("tmp and name CA", "got.append((resv, ss))", space={"got": got})
            ss[(s, p)] = {r: (c if c in "HS" else "L") for r, c in got}
            cmd.delete("tmp")
            tmp.unlink()
    # one object per panel, loaded from state 0; coordinates replaced per frame
    for p in range(P):
        tmp = work / f"{job}_obj{p}_part{part}.pdb"
        write_pdb(tmp, plan["seq"], states[0, p], mask[p])
        cmd.load(str(tmp), f"p{p}")
        tmp.unlink()
        cmd.hide("everything", f"p{p}")
        cmd.show("cartoon", f"p{p}")
        cmd.spectrum("b", "rainbow", f"p{p}", minimum=1, maximum=L)
    dist, (cf, cb) = plan["dist"], plan["clip"]
    view = (1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -dist, 0, 0, 0, cf, cb, 0)
    w, h = plan["size"]
    last_ss = [None] * P
    for fi, (sa, sb, alpha, sss, ang) in enumerate(plan["timeline"]):
        if fi % of != part:
            continue
        for p in range(P):
            xyz = (1 - alpha) * states[sa, p] + alpha * states[sb, p]
            cmd.load_coords(
                np.ascontiguousarray(xyz[mask[p]].reshape(-1, 3), dtype=np.float32), f"p{p}", state=1
            )
            if last_ss[p] != sss:
                cmd.alter(f"p{p}", "ss=m.get(resv, 'L')", space={"m": ss[(sss, p)]})
                last_ss[p] = sss
            cmd.rebuild(f"p{p}")
        for p in range(P):
            cmd.disable("all")
            cmd.enable(f"p{p}")
            cmd.set_view(view)
            cmd.turn("y", ang)
            cmd.png(str(outdir / f"{job}_p{p}_{fi:04d}.png"), w, h, dpi=-1, ray=1)
    print(f"{job} part {part}/{of} done", flush=True)


def measure(job: str, viz: Path, target: float, tol: float) -> int:
    """Closed loop on the zoom: the largest extent (width or height of the non-white pixels, over every frame and panel) as a share
    of the panel's smaller side. If it is not within `tol` of `target`, rescale the camera distance in the plan and return 10
    (the caller re-renders); the perspective model of fit_distance only starts the loop."""
    import subprocess

    plan_path = viz / "work" / f"{job}.plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    w, h = plan["size"]
    fill = 0.0
    for p in range(len(plan["panels"])):
        raw = subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-framerate",
                "30",
                "-i",
                str(viz / "frames" / job / f"{job}_p{p}_%04d.png"),
                "-vf",
                "format=gray",
                "-f",
                "rawvideo",
                "-",
            ],
            capture_output=True,
            check=True,
        ).stdout
        for f in np.frombuffer(raw, np.uint8).reshape(-1, h, w):
            ys, xs = np.where(f < 250)
            fill = max(fill, (xs.max() - xs.min() + 1) / min(w, h), (ys.max() - ys.min() + 1) / min(w, h))
    plan["measured_fill"] = round(float(fill), 4)
    code = 0
    if abs(fill - target) > tol:
        plan["dist"] *= fill / target
        plan["clip"] = [plan["dist"] - plan["rad3"], plan["dist"] + plan["rad3"]]
        code = 10
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    print(
        f"{job} measured max extent {fill:.3f} of the panel (target {target}), dist now {plan['dist']:.1f}",
        flush=True,
    )
    return code


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "frames", "measure"])
    ap.add_argument("--job", required=True)
    ap.add_argument(
        "--viz",
        required=True,
        help="<root>/p4/viz (saved.npz, selection.json, tm_epochs.json); work and frames go below it",
    )
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    viz = Path(a.viz)
    work = viz / "work"
    if a.cmd == "prep":
        sel = json.loads((viz / "selection.json").read_text(encoding="utf-8"))
        seqs = json.loads((viz / "tm_epochs.json").read_text(encoding="utf-8"))["sequences"]
        prep(a.job, viz / "saved.npz", sel, work, seqs)
    elif a.cmd == "measure":
        raise SystemExit(measure(a.job, viz, 0.83, 0.02))
    else:
        frames(a.job, work, a.part, a.of, viz / "frames" / a.job)
