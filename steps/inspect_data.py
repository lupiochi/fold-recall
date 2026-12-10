"""Unpack the stability tables and the AlphaFold model PDBs (once) so the other scripts can read them.

FOLDRECALL_DATA=<data dir> python scripts/inspect_data.py
"""

import os
import pathlib
import zipfile

D = pathlib.Path(os.environ["FOLDRECALL_DATA"])
want = [
    "Processed_K50_dG_datasets/Tsuboyama2023_Dataset2_Dataset3_20230416.csv",
    "Processed_K50_dG_datasets/Single_DMS_list.csv",
]
with zipfile.ZipFile(D / "Processed_K50_dG_datasets.zip") as f:
    for w in want:
        out = D / pathlib.Path(w).name
        if not out.exists():
            with f.open(w) as src, open(out, "wb") as dst:
                while chunk := src.read(1 << 24):
                    dst.write(chunk)
af = D / "AlphaFold_model_PDBs"
if not af.exists():
    with zipfile.ZipFile(D / "AlphaFold_model_PDBs.zip") as f:
        f.extractall(af)
print("unpacked:", sorted(p.name for p in D.iterdir()))
