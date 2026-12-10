"""One-off: DSSP on synthetic geometry (helix, strand, two-strand sheet over a range of spacings)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_structure import antiparallel_pair, build_backbone  # noqa: E402

from foldrecall import structure as st  # noqa: E402

h = build_backbone([-57.0] * 20, [-47.0] * 20)
e = st.hbond_energies(h)
print("helix dssp8", st.dssp8(h), "3-state", st.secondary_structure(h))
print("helix E(i+4->i)", np.round([e[i + 4, i] for i in range(16)], 2))
print("helix E(i+3->i)", np.round([e[i + 3, i] for i in range(17)], 2))
s = build_backbone([-139.0] * 12, [135.0] * 12)
print("strand", st.dssp8(s))
for phi, psi in [(-139.0, 135.0), (-120.0, 130.0), (-140.0, 130.0)]:
    for d in np.arange(4.0, 6.81, 0.2):
        bb = antiparallel_pair(9, d, phi, psi)
        ss = st.dssp8(bb)
        en = st.hbond_energies(bb)
        print(
            f"phi {phi} psi {psi} d {d:.1f} {ss[:9]}|{ss[9:]} E(4->13) {en[4, 13]:.2f} E(13->4) {en[13, 4]:.2f}"
            f" CA4-CA13 {np.linalg.norm(bb.CA[4] - bb.CA[13]):.2f}"
        )
