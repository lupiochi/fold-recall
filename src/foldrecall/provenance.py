"""Where each benchmark domain comes from: an analysis-side label, reported beside the registered stratum.

`provenance(domain)` returns natural | natural_construct | design_pdb | design (the registered `stratum` in
data.py is a name pattern and misfiles v2 constructs and bare-PDB-id designs); an unknown name is an error,
never a guess. `merged_units` gives the corrected unit: the numeric cluster whatever the stratum, then
same-protein pairs merged."""

from __future__ import annotations

import re
from collections.abc import Iterable

PROVENANCE_CLASSES = ("natural", "natural_construct", "design_pdb", "design")
_CLUSTER_LABEL = re.compile(r"c\d+")

BARE_PDB = re.compile(r"^([0-9][A-Za-z0-9]{3})\.pdb$")  # the registered rule (data.PDB_ID)
V2_CONSTRUCT = re.compile(r"^v2[^_]*_([0-9][A-Za-z0-9]{3})\.pdb$")  # v2_2HDZ, v2R14S|R16S_2L3X, v2K43S_2KVV
DESIGN_FAMILIES = {
    "rocklin": re.compile(r"^(HHH|EHEE|HEEH|EEHEE)_rd\d+_\d+\.pdb$"),
    "rocklin_kt": re.compile(r"^(HHH|EHEE|HEEH|EEHEE)_KT_rd\d+_\d+\.pdb$"),
    "hallucination": re.compile(r"^r\d+_\d+_TrROS_Hall\.pdb$"),
    "run_design": re.compile(r"^[A-Z]{2}\|run\d+_\d+_\d+\.pdb$"),
}

# Bare PDB ids that are de novo designs (RCSB keyword DE NOVO PROTEIN; titles in PDB_TITLES).
DESIGN_PDB = {
    "5UP5": "NMR structure of the Rocklin design EHEE_rd1_0284",
    "5UYO": "NMR structure of the Rocklin design HEEH_rd4_0097 (also a test domain under its design name)",
    "7BPM": "NF2, a de novo designed protein with a novel fold",
}
# Bare PDB ids whose deposited protein is an engineered variant of a natural protein (more than one point
# mutation, a permutation or a library-selected binder). A single point mutant (2MWA, 2RJV, 1YRF) stays natural.
ENGINEERED_PDB = {
    "5UBS": "NERD-S, a pentamutant of the protein G B1 domain (RCSB keyword DE NOVO PROTEIN)",
    "1TUD": "circular permutant of the alpha-spectrin SH3 domain",
    "2B88": "affibody, a library-selected variant of the protein A Z domain",
}
# De novo designs (by name) that have a PDB entry of their own (Rocklin et al. 2017 NMR structures).
DESIGN_ENTRY = {
    "HHH_rd1_0142.pdb": "5UOI",
    "EHEE_rd1_0284.pdb": "5UP5",
    "EEHEE_rd3_1049.pdb": "5UP1",
    "HEEH_rd4_0097.pdb": "5UYO",
}
ROCKLIN_DESIGN_ENTRIES = frozenset(DESIGN_ENTRY.values())

# Same protein under two names, from sequence identity over the shorter sequence (free end gaps, BLOSUM62) among
# the 108 dev and test wild types; every pair at >= 0.9 is listed. (a, b, note).
SAME_PROTEIN_CROSS_STRATA = (
    (
        "5UYO.pdb",
        "HEEH_rd4_0097.pdb",
        "identity 1.00: 5UYO (41 aa) is the first 41 residues of the design (43 aa)",
    ),
)
SAME_PROTEIN_WITHIN_STRATUM = (
    (
        "2RJV.pdb",
        "1YRF.pdb",
        "identity 0.97: both chicken villin headpiece (HP35 N68H inside HP67 H41Y); "
        "source-table clusters 139 and 97",
    ),
)
SAME_PROTEIN = SAME_PROTEIN_CROSS_STRATA + SAME_PROTEIN_WITHIN_STRATUM

# RCSB entry records (data.rcsb.org): title | keywords | source organism. Titles cut with "..." are shortened.
PDB_TITLES = {
    # dev, registered natural
    "2B88": "Structural basis for molecular recognition in an affibody:affibody complex | PROTEIN BINDING | "
    "Staphylococcus aureus",
    "2JZ2": "Solution NMR structure of Ssl0352 protein from Synechocystis sp. PCC 6803 ... | STRUCTURAL GENOMICS, "
    "UNKNOWN FUNCTION | Synechocystis sp. PCC 6803",
    "1R69": "Structure of the amino-terminal domain of phage 434 repressor at 2.0 angstroms resolution | GENE "
    "REGULATING PROTEIN | Phage 434",
    "2M2L": "Solution structure of Entamoeba histolytica HP1 chromodomain | NUCLEAR PROTEIN | Entamoeba histolytica",
    # parents of the v2 constructs
    "2HDZ": "Crystal Structure Analysis of the UBF HMG box5 | PROTEIN BINDING | Homo sapiens",
    "2LC2": "Solution structure of the RXLR effector P. capsici AVR3a4 | PROTEIN BINDING | Phytophthora capsici",
    "2LXE": "S4wyild | TRANSFERASE | Arabidopsis thaliana",
    "2M5A": "Protein A binding by an engineered Affibody molecule | PROTEIN BINDING | synthetic construct; "
    "Staphylococcus aureus",
    "2L3X": "villin head piece domain of human ABLIM2 | PROTEIN BINDING | Homo sapiens",
    "2N5D": "NMR structure of PKS domains | PROTEIN BINDING | Streptomyces virginiae",
    "2KVV": "Solution NMR of Putative excisionase from Klebsiella pneumoniae, NESG target KpR49 | HYDROLASE | "
    "Klebsiella pneumoniae",
    "4UZX": "High-resolution NMR structures of the domains of Saccharomyces cerevisiae Tho1 | RNA BINDING PROTEIN | "
    "Saccharomyces cerevisiae",
    # Rocklin et al. 2017 design entries not in the benchmark under a PDB name
    "5UOI": "Solution structure of the de novo mini protein HHH_rd1_0142 | DE NOVO PROTEIN | Escherichia coli",
    "5UP1": "Solution structure of the de novo mini protein EEHEE_rd3_1049 | DE NOVO PROTEIN | Escherichia coli",
    # test, registered natural
    "2JWT": "Solution structure of Engrailed homeodomain WT | TRANSCRIPTION | Drosophila melanogaster",
    "2L6Q": "New high resolution NMR structure of gpW (W protein of bacteriophage lambda) at neutral pH | VIRAL "
    "PROTEIN | Lambdavirus lambda",
    "2OP7": "WW4 | LIGASE | Homo sapiens",
    "1TG0": "0.97-A structure of the SH3 domain of bbc1 | CONTRACTILE PROTEIN | Saccharomyces cerevisiae",
    "2BTT": "NMR Structure of MYO3-SH3 domain from Myosin-typeI from S. cerevisiae | CONTRACTILE PROTEIN | "
    "Saccharomyces cerevisiae",
    "1ZLM": "Crystal structure of the SH3 domain of human osteoclast stimulating factor | SIGNALING PROTEIN | "
    "Homo sapiens",
    "2KWH": "Ral binding domain of RLIP76 (RalBP1) | TRANSPORT PROTEIN | Homo sapiens",
    "2LO1": "NMR structure of the protein BC008182, a DNAJ-like domain from Homo sapiens | CHAPERONE | Homo sapiens",
    "2BTH": "Peripheral-subunit binding domains from mesophilic, thermophilic, and hyperthermophilic bacteria fold "
    "by ultrafast, apparently two-state transitions | TRANSFERASE | Escherichia coli",
    "2QFF": "Crystal structure of Staphylococcal Complement Inhibitor | Hydrolase Inhibitor | Staphylococcus aureus",
    "2O2W": "Extending powder diffraction to proteins: structure solution of the second SH3 domain from ponsin | "
    "SIGNALING PROTEIN | Homo sapiens",
    "2JT1": "Solution NMR structure of PefI (Plasmid-Encoded Fimbriae Regulatory) protein from Salmonella "
    "typhimurium ... | TRANSCRIPTION | Salmonella enterica",
    "2MWA": "NMR structure of FBP28 WW2 mutant Y446L | TRANSCRIPTION | Homo sapiens",
    "1URF": "HR1b domain from PRK1 | TRANSFERASE | Homo sapiens",
    "6EWS": "Solution Structure of Rhabdopeptide NRPS Docking Domain Kj12A-NDD | PEPTIDE BINDING PROTEIN | "
    "Xenorhabdus stockiae",
    "2WNM": "Solution structure of Gp2 | HYDROLASE | Escherichia phage T7",
    "7BPM": "Solution NMR structure of NF2; de novo designed protein with a novel fold | DE NOVO PROTEIN | "
    "synthetic construct",
    "5UBS": "Solution NMR Structure of NERD-S, a natively folded pentamutant of the B1 domain of streptococcal "
    "protein G (GB1) with a solvent-exposed Trp43 | DE NOVO PROTEIN | Streptococcus sp. GX7805",
    "5LXJ": "Solution NMR structure of the X domain of Peste des Petits Ruminants phosphoprotein | VIRAL PROTEIN | "
    "Morbillivirus caprinae",
    "2KFV": "Structure of the amino-terminal domain of human FK506-binding protein 3 ... | ISOMERASE | Homo sapiens",
    "1UFM": "Solution structure of the PCI domain | SIGNALING PROTEIN | Mus musculus",
    "2RJV": "Crystal structure of the H41Y mutant of villin headpiece, P 21 21 21 space group | STRUCTURAL PROTEIN | "
    "Gallus gallus",
    "2JVD": "Solution NMR structure of the folded N-terminal fragment of UPF0291 protein ynzC from Bacillus "
    "subtilis ... | STRUCTURAL GENOMICS, UNKNOWN FUNCTION | Bacillus subtilis",
    "5UP5": "Solution structure of the de novo mini protein EHEE_rd1_0284 | DE NOVO PROTEIN | Escherichia coli",
    "6ACV": "the solution NMR structure of MBD domain | DNA BINDING PROTEIN | Arabidopsis thaliana",
    "5UYO": "Solution NMR structure of the de novo mini protein HEEH_rd4_0097 | DE NOVO PROTEIN | Escherichia coli",
    "3DKM": "Crystal structure of the HECTD1 CPH domain | LIGASE | Homo sapiens",
    "1YRF": "Chicken villin subdomain HP-35, N68H, pH6.7 | STRUCTURAL PROTEIN | Gallus gallus",
    "2N88": "Chromodomain 3 (CD3) of cpSRP43 | PROTEIN BINDING | Arabidopsis thaliana",
    "2K28": "Solution NMR structure of the chromo domain of the chromobox protein homolog 4 | TRANSCRIPTION | "
    "Homo sapiens",
    "2JTV": "Solution Structure of protein RPA3401, NESG target RpT7 ... | STRUCTURAL GENOMICS | "
    "Rhodopseudomonas palustris",
    "1UZC": "The structure of an FF domain from human HYPA/FBP11 | NUCLEAR PROTEIN | Homo sapiens",
    "2RRU": "Solution structure of the UBA omain of p62 and its interaction with ubiquitin | PROTEIN BINDING | "
    "Mus musculus",
    "4UZW": "High-resolution NMR structures of the domains of Saccharomyces cerevisiae Tho1 | RNA BINDING PROTEIN | "
    "Saccharomyces cerevisiae",
    "1A32": "Ribosomal protein S15 from Bacillus stearothermophilus | RIBOSOMAL PROTEIN | "
    "Geobacillus stearothermophilus",
    "1TUD": "Alpha-spectrin Src homology 3 domain, circular permutant, cut at N47-D48 | CYTOSKELETON | Gallus gallus",
    "2M2J": "Solution NMR structure of the N-terminal domain of STM1478 from Salmonella typhimurium LT2 ... | "
    "STRUCTURAL GENOMICS, UNKNOWN FUNCTION | Salmonella enterica",
    "3ZGK": "NMR solution structure of the RXLR effector AVR3a11 from Phytophthora Capsici | PROTEIN BINDING | "
    "Phytophthora capsici",
    "2MI6": "Solution structure of the carboxy terminal domain of NusG from Mycobacterium tuberculosis | "
    "TRANSCRIPTION | Mycobacterium tuberculosis",
    "1JIC": "Solution NMR structure of recombinant Sso7d with RNase activity, minimized average structure | DNA "
    "BINDING PROTEIN | Saccharolobus solfataricus",
    "2K5N": "Solution NMR Structure of the N-Terminal Domain of Protein ECA1580 from Erwinia carotovora ... | "
    "structural genomics, unknown function | Pectobacterium atrosepticum",
    "2MYX": "Structure of the CUE domain of yeast Cue1 | UBIQUITIN-BINDING PROTEIN | Saccharomyces cerevisiae",
    "3L1X": "Crystal Structure of U-box Domain of Human E4B Ubiquitin Ligase | LIGASE | Homo sapiens",
    "2MCH": "Backbone 1H, 13C, and 15N Chemical Shift Assignments for murine norovirus NS1/2 CW3 WT | HYDROLASE | "
    "Murine norovirus 1",
    "1PV0": "Structure of the Sda antikinase | SIGNALING PROTEIN | Bacillus subtilis",
    "2AMI": "Solution Structure Of The Calcium-loaded N-Terminal Sensor Domain Of Centrin | CELL CYCLE | "
    "Chlamydomonas reinhardtii",
    "2MA4": "Solution NMR Structure of yahO protein from Salmonella typhimurium ... | MEMBRANE PROTEIN | "
    "Salmonella enterica",
    "2LVN": "Structure of the gp78 CUE domain | LIGASE | Homo sapiens",
    "2JN4": "Solution NMR Structure of Protein RP4601 from Rhodopseudomonas palustris ... | STRUCTURAL GENOMICS, "
    "UNKNOWN FUNCTION | Rhodopseudomonas palustris",
    "2MKY": "Structure of the PrgK first periplasmic domain | CELL INVASION | Salmonella enterica",
}


def design_family(domain: str) -> str | None:
    """The design family a name belongs to, or None."""
    for family, pattern in DESIGN_FAMILIES.items():
        if pattern.match(domain):
            return family
    return None


def provenance(domain: str) -> str:
    """One of PROVENANCE_CLASSES. Raises ValueError for a name that fits no known family."""
    m = BARE_PDB.match(domain)
    if m:
        code = m.group(1).upper()
        if code in DESIGN_PDB:
            return "design_pdb"
        if code in ENGINEERED_PDB:
            return "natural_construct"
        return "natural"
    if V2_CONSTRUCT.match(domain):
        return "natural_construct"
    if design_family(domain) is not None:
        return "design"
    raise ValueError(f"unknown provenance for domain name {domain!r}: add it to provenance.py with evidence")


def pdb_entry(domain: str) -> str | None:
    """The PDB entry a model could name for this domain: its own entry for a bare id, the parent entry for a v2
    construct, the deposited structure of a design that has one; None for a design without an entry."""
    m = BARE_PDB.match(domain)
    if m:
        return m.group(1).upper()
    m = V2_CONSTRUCT.match(domain)
    if m:
        return m.group(1).upper()
    if design_family(domain) is None:
        raise ValueError(f"unknown provenance for domain name {domain!r}")
    return DESIGN_ENTRY.get(domain)


def evidence(domain: str) -> tuple[str, bool]:
    """A short statement of why the domain has its class, and whether it was checked against the PDB record."""
    cls = provenance(domain)
    entry = pdb_entry(domain)
    if BARE_PDB.match(domain):
        title = PDB_TITLES.get(entry or "")
        note = DESIGN_PDB.get(entry or "") or ENGINEERED_PDB.get(entry or "")
        text = f"RCSB {entry}: {title}" if title else f"bare PDB id {entry}; RCSB record not checked"
        return (f"{note}. {text}" if note else text), title is not None
    if cls == "natural_construct":
        title = PDB_TITLES.get(entry or "")
        text = f"v2 construct of PDB {entry}" + (
            f"; RCSB {entry}: {title}" if title else "; parent not checked"
        )
        return text, title is not None
    text = f"de novo design, family {design_family(domain)} (source-table WT_cluster is a topology label)"
    if entry:
        title = PDB_TITLES.get(entry)
        return f"{text}; own PDB entry {entry}: {title}", title is not None
    return f"{text}; no PDB entry to check", False


def merged_units(
    domains: Iterable[str], clusters: Iterable[str], same_protein: Iterable[tuple] = SAME_PROTEIN
) -> dict[str, str]:
    """Corrected unit per domain. A numeric source-table cluster is the unit whatever the registered stratum
    ("c" + cluster, the registered label form); a domain without one is its own unit; then the two units of
    every same-protein pair present in `domains` are merged (transitively). A merged unit keeps a cluster label
    if it contains one (the smallest), otherwise the smallest domain name, so the labels are deterministic."""
    doms = list(domains)
    cl = [str(c) for c in clusters]
    if len(doms) != len(cl):
        raise ValueError("domains and clusters differ in length")
    base = {d: (f"c{c}" if c.isdigit() else d) for d, c in zip(doms, cl, strict=True)}
    parent = {u: u for u in base.values()}

    def rank(label: str) -> tuple[int, str]:
        return (0 if _CLUSTER_LABEL.fullmatch(label) else 1, label)

    def find(u: str) -> str:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for pair in same_protein:
        a, b = pair[0], pair[1]
        if a in base and b in base:
            ra, rb = find(base[a]), find(base[b])
            if ra != rb:
                keep, drop = sorted((ra, rb), key=rank)
                parent[drop] = keep
    return {d: find(u) for d, u in base.items()}
