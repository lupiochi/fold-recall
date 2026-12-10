# Structure videos and gallery (rendering only)

No training and no new score: the pictures show backbones that the registered models predict. Nothing here enters a table.

## Which chains (fixed in advance, `select_chains.py`)

* le30 = chains whose unit stratum (`unit_stratum` of `per_chain_<split>.csv`, the `LE30_STRATA` of `steps/p4_analyze.py`) is
  `novel` or `<30%`.
* Length 60 to 150 residues. Sorted ascending by the P4-LLM epoch-6 TM-full of `pred_P4-LLM_real_<split>.csv` (ties by chain id).
* Nearest rank: index `round(p * (n - 1))`.
  * validation (n = 32 chains of the 82 le30 chains have that length): q25, q50, q75 (gallery; q75 is the hero of `learn.mp4`)
  * test (n = 182): t75 (`shuffle.mp4`, drawn from the saved test predictions, no new inference)

## Commands

Run on a GPU node of the cluster (`ROOT` is the data root that contains `p3/` and `p4/`; `CODE` is a writable copy of the frozen code
folder with this `scripts/viz/` copied into it; `OUT` is a new folder, e.g. `$ROOT/p4/viz`).

```bash
python scripts/viz/export_epochs.py --root $ROOT --code-dir $CODE --out $OUT    # choose chains, re-predict epochs 1..6 of P4-LLM and P4-LLM-R, check epoch 6
bash scripts/viz/run_all.sh $OUT 16                # ray-trace with 16 PyMOL processes, hstack, encode (needs conda env `pymol`, ffmpeg)
bash scripts/viz/run_all.sh $OUT 16   # (above)
python scripts/viz/write_meta.py --viz $OUT        # learn.json, shuffle.json, gallery.json (conda env `pymol` python is fine)
```

`export_epochs.py` loads every epoch checkpoint with `p4_predict.load_trained` (the loader of the registered prediction), predicts with
`p4_train.predict_ca`, and scores with `fold3.tm_score(..., norm="full")`. **Gate:** its epoch-6 TM must equal the saved
`pred_<arm>_real_val.csv` value within 0.005 (exit code 3, nothing rendered, otherwise). The maximum coordinate difference to the saved
`predbb_*_real_val.npz` is written to `repro.json` too.

`render_pymol.py` (`prep`, then `frames`):

* every predicted structure is superposed on the experimental one (index-matched CA; Kabsch, then TM-weighted refinement), then all
  are rotated into the principal axes of the experimental CA, so all panels share one orientation;
* N, CA, C come from the file, the carbonyl O is rebuilt (peptide plane, 1.231 A from C), the same for the experimental panel;
  PyMOL `dss` assigns the secondary structure per structure; during a morph the target epoch's assignment is used (no flicker);
* residues without experimental coordinates are omitted from the experimental panel (the ribbon breaks there); colour is the rainbow over
  residue number 1..L (`spectrum b`, fixed range, so a gap does not shift the colours);
* one fixed camera per video, ONE zoom shared by its panels (perspective, 20 degrees; panels are 480x480): the starting distance comes from the
  union of all superposed structures in all frames at the worst rocking angle (`fit_distance`), then `make_media.sh` closes the loop on the
  real pictures: it renders, measures the largest width or height of the non-white pixels over every frame and panel, and rescales the
  camera distance until that is 0.83 of the panel side (+-0.02), so nothing is clipped at the widest point; rocking is +-25 degrees
  about the vertical axis through the centre of the union, the period equal to the video, so the loop is seamless in rotation;
* ray-traced, white background, no shadows, no text; panels 480x480 are stacked left to right with ffmpeg (H.264, yuv420p, faststart, 30 fps).

Panels never overlay two structures.
