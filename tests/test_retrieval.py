"""Retrieval stages on hand-made cases and a toy corpus: offline, no GPU, MMseqs2 only when it is installed.

The toy corpus has 30 proteins: the parent of the query (the query's domain with one residue different,
inside flanks), three homologs made from the same domain at known substitution rates (20 %, 30 %, and 60 %
with conservative replacements), and random decoys. Every key sequence is written out or derived by a fixed
rule, so the expected identities are known without running anything.
"""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import math
import os
import pathlib
import random
import shutil

import numpy as np
import pytest

from foldrecall import retrieval as R

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "steps"

# ---- hand-made alignment cases: a query of 35 residues in three parts
LEFT, MIDDLE, RIGHT = "MKHVTFIDLLEW", "PGT", "CQNAYERRFKDMGEEHFKGW"
QUERY = LEFT + MIDDLE + RIGHT

# ---- toy corpus
DOMAIN = "MSPEELKKLAEEAGFDVTVHRSNGKWYEVTIKGLSPEDAERLAREIAKKYNAKVEVRWDG"  # 60 residues
SITE = 30
TOY_QUERY = DOMAIN[:SITE] + "D" + DOMAIN[SITE + 1 :]  # the domain with I31D
CONSERVATIVE = dict(zip("ACDEFGHIKLMNPQRSTVWY", "SSEDYANVRMLDAEKTSIFF", strict=True))
PARENT, HOM20, HOM30, HOM40 = "PAR001", "HOM020", "HOM030", "HOM040"


def shifted(residue: str) -> str:
    """A different amino acid, by a fixed rule (seven places on in the alphabet)."""
    return R.AA[(R.AA.index(residue) + 7) % 20]


def toy_entries() -> list[R.Entry]:
    rng = random.Random(11)
    hom20 = "".join(shifted(a) if i % 5 == 2 else a for i, a in enumerate(DOMAIN))  # 12 of 60
    hom30 = "".join(shifted(a) if i % 10 in (1, 4, 8) else a for i, a in enumerate(DOMAIN))  # 18 of 60
    hom40 = "".join(CONSERVATIVE[a] if i % 5 in (0, 1, 3) else a for i, a in enumerate(DOMAIN))  # 36 of 60
    named = [
        (PARENT, "TTGNQPCSWH" + DOMAIN + "PNCHQSTGMW"),
        (HOM20, hom20),
        (HOM30, "GSHM" + hom30),
        (HOM40, hom40 + "LEHH"),
    ]
    for i in range(25):
        named.append((f"DEC{i + 1:03d}", "".join(rng.choice(R.AA) for _ in range(rng.randint(50, 120)))))
    named.append(("ODD001", "MKUXAB" + "".join(rng.choice(R.AA) for _ in range(40))))
    return [R.Entry(acc, f"{acc}_TEST", f"Toy protein {acc}", "Testus toyus", seq) for acc, seq in named]


def toy_fasta(path: pathlib.Path) -> pathlib.Path:
    R.write_fasta(
        path,
        (
            (f"sp|{e.accession}|{e.entry_name} {e.protein_name} OS={e.organism} OX=1 PE=1 SV=1", e.sequence)
            for e in toy_entries()
        ),
    )
    return path


@pytest.fixture(scope="module")
def corpus() -> R.Corpus:
    return R.Corpus(toy_entries())


def fake_embedder(sequences):
    """Per-residue one-hot of the dipeptide that starts at the residue (the last residue pairs with the
    first): deterministic, and two sequences that share dipeptides get similar mean vectors."""
    out = []
    for s in sequences:
        codes = [max(R.AA.find(a), 0) for a in s]
        states = np.zeros((len(s), 400), dtype=np.float32)
        for i, a in enumerate(codes):
            states[i, a * 20 + codes[(i + 1) % len(codes)]] = 1.0
        out.append(states)
    return out


def hit_for(query: str, target: str) -> R.Hit:
    hit = R.align_hit(
        query, R.Entry("T1", "T1_TEST", "name", "organism", target), n_residues=1000, max_evalue=None
    )
    assert hit is not None
    return hit


# ------------------------------------------------------------------------------------------- corpus


def test_parse_header_reads_the_uniprot_fields():
    header = (
        ">sp|P12345|AATM_RABIT Aspartate aminotransferase, mitochondrial OS=Oryctolagus cuniculus "
        "OX=9986 GN=GOT2 PE=1 SV=2"
    )
    assert R.parse_header(header) == (
        "P12345",
        "AATM_RABIT",
        "Aspartate aminotransferase, mitochondrial",
        "Oryctolagus cuniculus",
    )
    strain = "sp|P0A7Y4|RNH_ECOLI Ribonuclease HI OS=Escherichia coli (strain K12) OX=83333 GN=rnhA PE=1 SV=1"
    assert R.parse_header(strain)[2:] == ("Ribonuclease HI", "Escherichia coli (strain K12)")


def test_parse_header_refuses_other_formats():
    with pytest.raises(ValueError):
        R.parse_header(">some_protein with a free description")


def test_corpus_from_fasta_plain_and_gzip(tmp_path):
    plain = toy_fasta(tmp_path / "toy.fasta")
    packed = tmp_path / "toy.fasta.gz"
    with open(plain, "rb") as src, gzip.open(packed, "wb") as dst:
        shutil.copyfileobj(src, dst)
    a, b = R.Corpus.from_fasta(plain), R.Corpus.from_fasta(packed)
    assert len(a) == len(b) == 30
    assert a.sequences == b.sequences == [e.sequence for e in toy_entries()]
    assert a[PARENT].protein_name == f"Toy protein {PARENT}" and a[PARENT].organism == "Testus toyus"
    stats = a.stats()
    assert stats["n_entries"] == 30 and stats["n_residues"] == sum(len(s) for s in a.sequences)
    assert stats["n_nonstandard_residues"] == 3  # the U, X and B of ODD001


def test_corpus_refuses_a_repeated_accession():
    e = toy_entries()[0]
    with pytest.raises(ValueError):
        R.Corpus([e, e])


# ----------------------------------------------------------------------------------------- stage 1


def test_top_scored_orders_ties_by_index_also_at_the_cut():
    scores = np.array([0.5, 0.0, 0.9, 0.5, 0.1, 0.5])
    assert R.top_scored(scores, 3) == [(2, 0.9), (0, 0.5), (3, 0.5)]
    assert R.top_scored(scores, 2) == [(2, 0.9), (0, 0.5)]
    assert [i for i, _ in R.top_scored(scores, 10)] == [2, 0, 3, 5, 4]  # the zero is not a match


def test_parse_m8_keeps_the_best_line_per_target():
    text = "q0\tsp|P1|A_B\t50\t1e-5\nq0\tP2\t60\t1e-7\nq1\tsp|P1|A_B\t30\t0.1\nq0\tsp|P1|A_B\t55\t1e-6\n"
    assert R.parse_m8(text, 3, 10) == [[("P2", 60.0), ("P1", 55.0)], [("P1", 30.0)], []]
    assert R.parse_m8(text, 3, 1)[0] == [("P2", 60.0)]
    with pytest.raises(ValueError):
        R.parse_m8("q0\tP1\t50\n", 1, 10)


def test_mmseqs_command_carries_the_registered_settings():
    cmd = R.MmseqsRetriever("mmseqs", "db.fasta", threads=8).command("q.fasta", "out.m8", "tmp", 300)
    assert cmd[:6] == ["mmseqs", "easy-search", "q.fasta", "db.fasta", "out.m8", "tmp"]
    for flag, value in (
        ("-s", "7.5"),
        ("-e", "10"),
        ("--max-seqs", "300"),
        ("--threads", "8"),
        ("--format-output", "query,target,bits,evalue"),
    ):
        assert cmd[cmd.index(flag) + 1] == value
    exhaustive = R.MmseqsRetriever("mmseqs", "db.fasta", exhaustive=True).command("q", "o", "t", 300)
    assert exhaustive[-len(R.MMSEQS_EXHAUSTIVE_FLAGS) :] == list(R.MMSEQS_EXHAUSTIVE_FLAGS)


def test_kmer_counts_on_a_hand_example():
    counts = R.kmer_counts(["AAAA", "AAAC", "AAXAA", "AA", "AC"]).toarray()
    assert counts.shape == (5, 8000)
    assert counts[0, 0] == 2 and counts[0].sum() == 2  # AAA twice
    assert counts[1, 0] == 1 and counts[1, 1] == 1  # AAA, AAC
    assert counts[2].sum() == 0  # every 3-mer holds the X
    assert counts[3].sum() == 0 and counts[4].sum() == 0  # no 3-mer spans two sequences


def test_tfidf_weights_and_unit_rows():
    counts = R.kmer_counts(["AAAA", "AAAC"])
    df = np.bincount(counts.indices, minlength=R.N_KMERS)
    idf = R.kmer_idf(df, 2)
    assert idf[0] == pytest.approx(1.0) and idf[1] == pytest.approx(math.log(1.5) + 1.0)
    weights = R.tfidf(counts, idf).toarray()
    assert weights[0, 0] == pytest.approx(1.0)  # one 3-mer: the row is that unit vector
    norm = math.hypot(1.0, math.log(1.5) + 1.0)
    assert weights[1, 0] == pytest.approx(1.0 / norm, rel=1e-5)
    assert weights[1, 1] == pytest.approx((math.log(1.5) + 1.0) / norm, rel=1e-5)


def test_kmer_retriever_finds_the_parent_and_itself(corpus):
    retriever = R.KmerRetriever.build(corpus.sequences, corpus.accessions, block=7)
    ranking, own = retriever.search([TOY_QUERY, corpus[HOM20].sequence], top_k=5)
    assert ranking[0][0] == PARENT
    assert own[0][0] == HOM20 and own[0][1] == pytest.approx(1.0, abs=1e-5)
    assert len(ranking) <= 5 and len({acc for acc, _ in ranking}) == len(ranking)
    assert [s for _, s in ranking] == sorted((s for _, s in ranking), reverse=True)


def test_chunk_spans():
    assert R.chunk_spans(10) == [(0, 10)]
    assert R.chunk_spans(64) == [(0, 64)]
    assert R.chunk_spans(96) == [(0, 64), (32, 96)]
    assert R.chunk_spans(100) == [(0, 64), (32, 96), (36, 100)]  # the last window is flush with the end
    for length in (1, 63, 65, 127, 128, 500, 1022):
        spans = R.chunk_spans(length)
        covered = set().union(*(range(a, b) for a, b in spans))
        assert covered == set(range(length))
        assert all(b - a == min(length, 64) for a, b in spans)


def test_pool_chunks_gives_unit_window_means():
    states = fake_embedder([DOMAIN + DOMAIN])[0]  # 120 residues
    spans = R.chunk_spans(len(states))
    pooled = R.pool_chunks(states, spans)
    assert pooled.shape == (len(spans), 400)
    assert np.allclose(np.linalg.norm(pooled, axis=1), 1.0, atol=1e-6)
    mean = states[32:96].mean(axis=0)
    assert np.allclose(pooled[1], mean / np.linalg.norm(mean), atol=1e-6)


def test_embed_corpus_writes_float16_shards_and_resumes(tmp_path, corpus):
    out = tmp_path / "dense"
    first = R.embed_corpus(
        corpus.sequences, fake_embedder, out, {"model": "fake"}, shard_size=7, batch_residues=300
    )
    assert first["n_shards"] == 5 and first["shards_written"] == 5
    shard = np.load(out / "shard_00000.npz")
    assert shard["vectors"].dtype == np.float16 and shard["protein"].dtype == np.int32
    assert sorted(set(shard["protein"].tolist())) == list(range(7))
    again = R.embed_corpus(corpus.sequences, fake_embedder, out, {"model": "fake"}, shard_size=7)
    assert again["shards_written"] == 0 and again["shards_skipped"] == 5
    os.remove(out / "shard_00002.npz")  # an interrupted run: one shard missing
    resumed = R.embed_corpus(corpus.sequences, fake_embedder, out, {"model": "fake"}, shard_size=7)
    assert resumed["shards_written"] == 1 and resumed["shards_skipped"] == 4
    index = R.DenseIndex.load(out, corpus.accessions)
    n_chunks = sum(len(R.chunk_spans(len(s))) for s in corpus.sequences)
    assert index.vectors.shape == (n_chunks, 400) and index.info["model"] == "fake"
    # batching by length must not change which vector belongs to which protein
    parent_at = corpus.index[PARENT]
    direct = R.pool_chunks(fake_embedder([corpus[PARENT].sequence])[0], R.chunk_spans(80))
    assert np.allclose(index.vectors[index.protein == parent_at].astype(np.float32), direct, atol=2e-3)


def test_dense_index_refuses_an_unfinished_folder(tmp_path, corpus):
    with pytest.raises(ValueError):
        R.DenseIndex.load(tmp_path, corpus.accessions)


def test_dense_search_is_the_exact_maximum_over_chunks(tmp_path, corpus):
    pytest.importorskip("torch")
    R.embed_corpus(corpus.sequences, fake_embedder, tmp_path / "dense", {}, shard_size=11)
    index = R.DenseIndex.load(tmp_path / "dense", corpus.accessions)
    queries = [TOY_QUERY, corpus[HOM20].sequence]
    rankings = R.DenseRetriever(index, fake_embedder).search(queries, top_k=30)
    vectors = R.embed_queries(queries, fake_embedder)
    sims = vectors @ index.vectors.astype(np.float32).T
    for q, ranking in enumerate(rankings):
        brute = {acc: float(sims[q, index.protein == i].max()) for i, acc in enumerate(corpus.accessions)}
        assert len(ranking) == 30 and [s for _, s in ranking] == sorted((s for _, s in ranking), reverse=True)
        for acc, score in ranking:
            assert score == pytest.approx(brute[acc], abs=1e-5)
    assert PARENT in [acc for acc, _ in rankings[0][:2]]
    assert rankings[1][0][0] == HOM20 and rankings[1][0][1] == pytest.approx(1.0, abs=2e-3)


def test_rrf_on_a_hand_example():
    fused = R.rrf({"a": [("x", 9.0), ("y", 5.0), ("z", 1.0)], "b": [("y", 0.9), ("x", 0.8), ("w", 0.1)]})
    assert [acc for acc, _ in fused] == ["x", "y", "w", "z"]  # equal scores: by accession
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62) and fused[1][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[2][1] == pytest.approx(1 / 63) and fused[3][1] == pytest.approx(1 / 63)
    assert R.rrf({"a": [("x", 1.0)]}, k=1) == [("x", 0.5)]
    with pytest.raises(ValueError):
        R.rrf({"a": [("x", 1.0), ("x", 0.5)]})


# ----------------------------------------------------------------------------------------- stage 2


def test_anchored_row_by_hand():
    # query positions 2-4, 7-8 and 9-10 are aligned; 5-6 face a gap in the hit; the hit inserts "GH"
    row = R.anchored_row(12, [(2, 5), (7, 9), (9, 11)], [(0, 3), (3, 5), (7, 9)], "ACDEFGHIKL")
    assert row == "..ACD--EFIK."


def test_row_with_a_gap_in_the_hit():
    hit = hit_for(QUERY, "GGGG" + LEFT + RIGHT + "GGGG")
    assert hit.row == LEFT + "---" + RIGHT and len(hit.row) == len(QUERY)
    assert hit.identity == 1.0 and hit.coverage == 1.0


def test_row_drops_what_the_hit_inserts():
    hit = hit_for(QUERY, "GG" + LEFT + MIDDLE + RIGHT[:8] + "SNS" + RIGHT[8:] + "GG")
    assert hit.row == QUERY and hit.identity == 1.0 and hit.coverage == 1.0


def test_row_with_a_gap_and_an_insertion():
    hit = hit_for(QUERY, "GG" + LEFT + RIGHT[:8] + "SNS" + RIGHT[8:] + "GG")
    assert hit.row == LEFT + "---" + RIGHT and len(hit.row) == len(QUERY)
    assert hit.identity == 1.0 and hit.coverage == 1.0


def test_partial_alignment_is_dotted_outside_and_coverage_counts_it():
    hit = hit_for(QUERY, "GGGG" + QUERY[10:30] + "GGGG")
    assert hit.row == "." * 10 + QUERY[10:30] + "." * 5
    assert hit.identity == 1.0 and hit.coverage == pytest.approx(20 / 35)


def test_identity_counts_identical_pairs_over_aligned_pairs():
    changes = {5: "Y", 12: "A", 18: "S", 24: "R", 30: "N"}  # five conservative substitutions
    target = "".join(changes.get(i, a) for i, a in enumerate(QUERY))
    hit = hit_for(QUERY, target)
    assert hit.row == target and hit.identity == pytest.approx(30 / 35) and hit.coverage == 1.0
    assert R.row_identity("ACDE", "A-.E") == 1.0 and R.row_identity("ACDE", "AC.F") == pytest.approx(2 / 3)
    assert R.row_identity("ACDE", "....") == 0.0
    assert R.row_coverage("..A-C.") == pytest.approx(3 / 6)


def test_letters_outside_the_matrix_are_scored_and_shown():
    target = QUERY[:20] + "U" + QUERY[21:]
    hit = hit_for(QUERY, target)
    assert hit.row == target and hit.identity == pytest.approx(34 / 35)


def test_bit_score_and_evalue_formulas():
    assert R.bit_score(100.0) == pytest.approx((0.267 * 100 - math.log(0.041)) / math.log(2))
    assert R.bit_score(100.0) == pytest.approx(43.13, abs=0.01)
    assert R.evalue(10.0, 50, 1000) == pytest.approx(50 * 1000 / 1024)


def test_evalue_falls_as_the_score_rises():
    values = [R.evalue(R.bit_score(raw), 50, 200_000_000) for raw in range(20, 200, 5)]
    assert all(a > b for a, b in zip(values, values[1:], strict=False))
    assert R.evalue(R.bit_score(60.0), 50, 10**6) < R.evalue(R.bit_score(60.0), 50, 10**9)


def test_the_gap_costs_are_blast_11_1():
    # a gap of three residues must cost 11 + 3 = 14: the full score minus the middle part and the gap
    whole, left, right = R.local_score(QUERY, QUERY), R.local_score(LEFT, LEFT), R.local_score(RIGHT, RIGHT)
    assert R.local_score(QUERY, LEFT + RIGHT) == left + right - 14
    assert whole == left + right + R.local_score(MIDDLE, MIDDLE)


def test_rerank_keeps_significant_hits_best_first(corpus):
    hits = R.rerank(TOY_QUERY, corpus.accessions + [PARENT], corpus)
    names = [h.accession for h in hits]
    assert names[0] == PARENT and {HOM20, HOM30, HOM40} <= set(names)
    assert len(names) == len(set(names))  # a candidate listed twice is one hit
    assert not any(n.startswith(("DEC", "ODD")) for n in names)  # decoys are not significant
    assert [h.bits for h in hits] == sorted((h.bits for h in hits), reverse=True)
    assert all(len(h.row) == len(TOY_QUERY) and h.evalue <= R.MAX_EVALUE for h in hits)
    by = {h.accession: h for h in hits}
    assert by[PARENT].identity == pytest.approx(59 / 60) and by[PARENT].coverage == 1.0
    assert by[PARENT].row == DOMAIN  # the flanks have no query position
    assert 0.70 <= by[HOM20].identity <= 0.85 and 0.60 <= by[HOM30].identity <= 0.75
    assert by[HOM40].identity <= 0.50
    assert set(by[PARENT].as_dict()) == set(R.HIT_FIELDS)


def test_rerank_search_space_decides_significance(corpus):
    weak = R.Entry("W1", "W1_TEST", "weak", "o", "GGGG" + TOY_QUERY[:12] + "GGGG")
    small = R.Corpus([weak])
    assert [h.accession for h in R.rerank(TOY_QUERY, ["W1"], small)] == ["W1"]
    assert R.rerank(TOY_QUERY, ["W1"], small, n_residues=200_000_000) == []


# ------------------------------------------------------------------------------- stages 3 and 4


def test_cap_ladder_removes_the_parent_at_090_and_keeps_it_at_100(corpus):
    hits = R.rerank(TOY_QUERY, corpus.accessions, corpus)
    parent = next(h for h in hits if h.accession == PARENT)
    assert R.is_parent_like(parent)
    assert not any(R.is_parent_like(h) for h in hits if h.accession != PARENT)
    at = {cap: [h.accession for h in R.context_hits(hits, cap)] for cap in R.IDENTITY_CAPS}
    assert R.IDENTITY_CAPS == (1.00, 0.90, 0.50)
    assert PARENT in at[1.00] and at[1.00][0] == PARENT
    assert PARENT not in at[0.90] and {HOM20, HOM30, HOM40} <= set(at[0.90])
    assert at[0.50] == [HOM40]
    for cap in R.IDENTITY_CAPS:
        assert all(h.identity <= cap for h in R.context_hits(hits, cap))
    assert [h.accession for h in R.context_hits(hits, 1.00, max_rows=2)] == [h.accession for h in hits[:2]]
    with pytest.raises(ValueError):
        R.apply_cap(hits, 1.5)


# ----------------------------------------------------------------------------------------- metrics


def test_parent_recovery_on_a_hand_example():
    rankings = [[("a", 3.0), ("b", 2.0)], [("c", 1.0), ("d", 0.5)], [("e", 1.0)]]
    out = R.parent_recovery(rankings, [{"b"}, {"x"}, set()])
    assert out["n_queries"] == 2  # the third query has no parent
    assert out["hit@1"] == 0.0 and out["hit@10"] == 0.5 and out["hit@100"] == 0.5
    assert out["mrr"] == pytest.approx(0.25)
    assert math.isnan(R.parent_recovery(rankings, [set(), set(), set()])["mrr"])


def test_recall_at_k_on_a_hand_example():
    rankings = [[("a", 3.0), ("b", 2.0)], [("c", 1.0), ("d", 0.5)], [("e", 1.0)]]
    out = R.recall_at_k(rankings, [{"a", "b"}, {"d", "z"}, set()], ks=(1, 10))
    assert out["n_queries"] == 2 and out["n_gold"] == 4
    assert out["macro@1"] == pytest.approx(0.25) and out["micro@1"] == pytest.approx(0.25)
    assert out["macro@10"] == pytest.approx(0.75) and out["micro@10"] == pytest.approx(0.75)


# ----------------------------------------------------------------------------------------- MMseqs2


def mmseqs_binary() -> str | None:
    return os.environ.get("FOLDRECALL_MMSEQS") or shutil.which("mmseqs")


@pytest.mark.skipif(mmseqs_binary() is None, reason="MMseqs2 is not installed")
@pytest.mark.parametrize("exhaustive", [False, True])
def test_mmseqs_finds_the_planted_parent(tmp_path, exhaustive):
    fasta = toy_fasta(tmp_path / "toy.fasta")
    retriever = R.MmseqsRetriever(
        mmseqs_binary(), fasta, threads=2, exhaustive=exhaustive, tmp_root=str(tmp_path), timeout_s=300
    )
    ranking, other = retriever.search([TOY_QUERY, toy_entries()[4].sequence], top_k=10)
    assert ranking[0][0] == PARENT and HOM20 in [acc for acc, _ in ranking]
    assert other[0][0] == "DEC001"
    assert R.mmseqs_version(mmseqs_binary())


# ------------------------------------------------------------------------------- the run script


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_items(path: pathlib.Path, rows: list[dict[str, str]]) -> pathlib.Path:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def toy_items() -> list[dict[str, str]]:
    seqs = [TOY_QUERY, DOMAIN, toy_entries()[5].sequence, toy_entries()[6].sequence]
    return [{"item_id": f"it{i:04d}", "seq": s, "length": str(len(s))} for i, s in enumerate(seqs)]


def test_the_item_reader_never_sees_labels(tmp_path, capsys):
    script = load_script("run_retrieval")
    public = write_items(tmp_path / "public.csv", toy_items())
    assert script.llm_run.read_items(str(public)) == [(r["item_id"], r["seq"]) for r in toy_items()]
    labelled = [{**r, "label": "1", "mutation": "I31D"} for r in toy_items()]
    private = write_items(tmp_path / "private.csv", labelled)
    with pytest.raises(script.UsageError):
        script.llm_run.read_items(str(private))
    code = script.main(
        ["--items", str(private), "--corpus-dir", str(tmp_path), "--out-dir", str(tmp_path / "o")]
    )
    assert code == 2 and "private" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()  # refused before anything is written


def test_run_retrieval_end_to_end_on_the_toy_corpus(tmp_path):
    script = load_script("run_retrieval")
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    fasta = toy_fasta(corpus_dir / R.CORPUS_FASTA)
    (corpus_dir / R.CORPUS_MANIFEST).write_text(
        json.dumps({"fasta": {"sha256": R.sha256_file(fasta)}, "release": "toy"})
    )
    items = write_items(tmp_path / "items.csv", toy_items())
    out = tmp_path / "out"
    assert (
        script.main(
            [
                "--items",
                str(items),
                "--corpus-dir",
                str(corpus_dir),
                "--out-dir",
                str(out),
                "--retrievers",
                "kmer",
                "--n-candidates",
                "10",
            ]
        )
        == 0
    )

    records = [json.loads(line) for line in (out / "retrieval.jsonl").read_text().splitlines()]
    assert [(r["item_id"], r["retriever"]) for r in records] == [(i["item_id"], "kmer") for i in toy_items()]
    allowed = {"item_id", "retriever", "candidates", "hits", "parent_like", "n_hits_by_cap"}
    assert all(set(r) == allowed for r in records)
    first = records[0]
    assert first["parent_like"] is True and first["hits"][0]["accession"] == PARENT
    assert set(first["hits"][0]) == set(R.HIT_FIELDS) and len(first["hits"][0]["row"]) == len(TOY_QUERY)
    assert first["n_hits_by_cap"]["1.00"] > first["n_hits_by_cap"]["0.90"] >= first["n_hits_by_cap"]["0.50"]
    assert len(first["candidates"]) <= 10

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["n_items"] == 4 and metrics["retrievers"]["kmer"]["parent_recovery"]["hit@1"] == 1.0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["corpus"]["manifest"]["fasta"]["sha256"] == R.sha256_file(fasta)
    assert manifest["parameters"]["rerank"]["open_gap_score"] == -12 and manifest["retrievers"] == ["kmer"]
    contexts = [json.loads(line) for line in (out / "contexts.jsonl").read_text().splitlines()]
    assert len(contexts) == 4 * len(R.IDENTITY_CAPS)
    capped = next(c for c in contexts if c["item_id"] == "it0000" and c["cap"] == 0.9)
    assert PARENT not in [r["accession"] for r in capped["rag"]] and capped["profile_loglik"] is not None

    # nothing that could be a label, a mutation or a wild type is written anywhere
    written = ("retrieval.jsonl", "contexts.jsonl", "metrics.json", "manifest.json", "retrieval_cache.json")
    for name in written:
        text = (out / name).read_text()
        assert "label" not in text and "mutation" not in text and "wild" not in text and "I31D" not in text


def test_run_retrieval_refuses_a_corpus_that_is_not_the_manifest_one(tmp_path, capsys):
    script = load_script("run_retrieval")
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    toy_fasta(corpus_dir / R.CORPUS_FASTA)
    (corpus_dir / R.CORPUS_MANIFEST).write_text(json.dumps({"fasta": {"sha256": "0" * 64}}))
    items = write_items(tmp_path / "items.csv", toy_items())
    code = script.main(
        [
            "--items",
            str(items),
            "--corpus-dir",
            str(corpus_dir),
            "--out-dir",
            str(tmp_path / "o"),
            "--retrievers",
            "kmer",
        ]
    )
    assert code == 2 and "sha256" in capsys.readouterr().err
