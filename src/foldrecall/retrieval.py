"""Sequence retrieval over UniProtKB/Swiss-Prot for the retrieval arm: candidates, one re-alignment, a cap.

Entry points: MmseqsRetriever / KmerRetriever / DenseRetriever (candidates, fused by rrf), rerank (one aligner
for every candidate, hits with E <= 1e-3), context_hits (identity cap, then at most 8 rows). All are pure
functions of the query sequence and the corpus. The cap ladder (1.00, 0.90, 0.50) is the leakage control: a
variant is one substitution from its parent, so the 0.90 and 0.50 caps remove the parent.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import tempfile
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy import sparse

AA = "ACDEFGHIKLMNPQRSTVWY"

# The corpus folder ($FOLDRECALL_DATA/swissprot) as steps/build_retrieval_corpus.py leaves it
CORPUS_DIR_DEFAULT = "swissprot"
CORPUS_GZ = "uniprot_sprot.fasta.gz"
CORPUS_FASTA = "uniprot_sprot.fasta"
CORPUS_RELDATE = "reldate.txt"
CORPUS_MANIFEST = "corpus_manifest.json"
DENSE_DIR_DEFAULT = "esm2_t30_150M_chunks"

# Stage 1: candidate generation
N_CANDIDATES = 300  # candidates kept per query and retriever (the MMseqs2 --max-seqs)
MMSEQS_SENSITIVITY = 7.5
MMSEQS_EVALUE = 10.0
MMSEQS_FORMAT = "query,target,bits,evalue"
# Exhaustive gold search: no k-mer prefilter, every target is aligned ("--prefilter-mode 2: nofilter" in
# `mmseqs easy-search -h`).
MMSEQS_EXHAUSTIVE_FLAGS = ("--prefilter-mode", "2")
KMER = 3
N_KMERS = len(AA) ** KMER  # 8000 columns
RRF_K = 60
ESM2_NAME = "facebook/esm2_t30_150M_UR50D"
DENSE_WINDOW, DENSE_STRIDE = 64, 32
DENSE_MAX_RESIDUES = 1022  # ESM-2 has 1024 positions, two of them for the start and end tokens

# Stage 2: one aligner for every candidate
MATRIX_NAME = "BLOSUM62"
GAP_EXISTENCE, GAP_EXTENSION = 11, 1  # BLAST convention: a gap of k residues costs 11 + 1 * k
KA_LAMBDA, KA_K = 0.267, 0.041  # gapped Karlin-Altschul constants for BLOSUM62 11/1
MAX_EVALUE = 1e-3

# Stage 3: identity caps, and what counts as the query's own parent
IDENTITY_CAPS = (1.00, 0.90, 0.50)
PARENT_MIN_IDENTITY, PARENT_MIN_COVERAGE = 0.95, 0.90

# Stage 4: context size
MAX_ROWS = 8

Ranking = list[tuple[str, float]]
HIT_FIELDS = ("accession", "name", "organism", "bits", "evalue", "identity", "coverage", "row")


# corpus


@dataclass(frozen=True)
class Entry:
    """One Swiss-Prot protein: what the FASTA header says and the sequence."""

    accession: str
    entry_name: str
    protein_name: str
    organism: str
    sequence: str


_UNIPROT_ID = re.compile(r"^(?:sp|tr)\|(?P<acc>[^|\s]+)\|(?P<entry>\S+)(?P<rest>.*)$")
_FIRST_FIELD = re.compile(r"\s(?:OS|OX|GN|PE|SV)=")
_ORGANISM = re.compile(r"\sOS=(.*?)(?=\s(?:OX|GN|PE|SV)=|$)")


def parse_header(header: str) -> tuple[str, str, str, str]:
    """(accession, entry name, protein name, organism) from a UniProtKB FASTA header line.

    The format is '>sp|ACCESSION|ENTRY_NAME Protein name OS=Organism OX=taxid [GN=gene] PE=n SV=n'. Anything
    else is refused: a silently mis-parsed header would put the wrong name beside a sequence in a prompt.
    """
    text = header[1:] if header.startswith(">") else header
    match = _UNIPROT_ID.match(text.strip())
    if match is None:
        raise ValueError(f"not a UniProtKB FASTA header: {text[:60]!r}")
    rest = match["rest"]
    first = _FIRST_FIELD.search(rest)
    name = (rest[: first.start()] if first else rest).strip()
    organism = _ORGANISM.search(rest)
    return match["acc"], match["entry"], name, (organism.group(1).strip() if organism else "")


def read_fasta(path: str | os.PathLike[str]) -> Iterator[tuple[str, str]]:
    """(header line without '>', sequence) for each record; a .gz file is read through gzip."""
    opener = gzip.open if str(path).endswith(".gz") else open
    header: str | None = None
    parts: list[str] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header, parts = line[1:], []
            elif line:
                if header is None:
                    raise ValueError(f"{path}: sequence text before the first header")
                parts.append(line.strip())
    if header is not None:
        yield header, "".join(parts)


class Corpus:
    """The proteins that can be retrieved, in file order, with lookup by accession."""

    def __init__(self, entries: Sequence[Entry]):
        self.entries = list(entries)
        self.index = {entry.accession: i for i, entry in enumerate(self.entries)}
        if len(self.index) != len(self.entries):
            raise ValueError("an accession appears more than once in the corpus")
        if any(not entry.sequence for entry in self.entries):
            raise ValueError("a corpus entry has an empty sequence")
        self.n_residues = sum(len(entry.sequence) for entry in self.entries)

    @classmethod
    def from_fasta(cls, path: str | os.PathLike[str]) -> Corpus:
        return cls([Entry(*parse_header(header), sequence) for header, sequence in read_fasta(path)])

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, accession: str) -> Entry:
        return self.entries[self.index[accession]]

    @property
    def accessions(self) -> list[str]:
        return [entry.accession for entry in self.entries]

    @property
    def sequences(self) -> list[str]:
        return [entry.sequence for entry in self.entries]

    def stats(self) -> dict[str, Any]:
        """Counts for the manifest: entries, residues, length range, residues outside the 20 standard."""
        lengths = np.array([len(entry.sequence) for entry in self.entries])
        standard = AA.encode("ascii")  # bytes.translate drops them in C: one call per protein
        odd = sum(len(entry.sequence.encode("ascii").translate(None, standard)) for entry in self.entries)
        return {
            "n_entries": len(self.entries),
            "n_residues": int(self.n_residues),
            "length_min": int(lengths.min()),
            "length_median": float(np.median(lengths)),
            "length_max": int(lengths.max()),
            "n_nonstandard_residues": int(odd),
            "n_longer_than_dense_limit": int((lengths > DENSE_MAX_RESIDUES).sum()),
        }


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


# interface


class Retriever(Protocol):
    """A candidate generator. `search` returns, per query, (accession, score) best first, at most top_k,
    each accession once. Scores are comparable within one retriever only."""

    name: str

    def search(self, queries: Sequence[str], top_k: int = N_CANDIDATES) -> list[Ranking]: ...


def top_scored(scores: np.ndarray, k: int, minimum: float = 0.0) -> list[tuple[int, float]]:
    """(index, score) of the k largest scores strictly above `minimum`, best first; equal scores are
    ordered by index, also at the cut, so the result depends on the numbers only."""
    keep = np.flatnonzero(scores > minimum)
    if len(keep) > k:
        kth = np.partition(scores[keep], len(keep) - k)[len(keep) - k]  # the k-th largest score
        keep = keep[scores[keep] >= kth]  # ties at the cut stay for now
    order = np.lexsort((keep, -scores[keep]))[:k]
    return [(int(i), float(scores[i])) for i in keep[order]]


# MMseqs2


def write_fasta(path: str | os.PathLike[str], records: Iterable[tuple[str, str]]) -> None:
    with open(path, "w", encoding="ascii") as handle:
        for name, sequence in records:
            handle.write(f">{name}\n{sequence}\n")


def mmseqs_version(binary: str) -> str:
    """What `mmseqs version` prints (the release hash), for the manifest."""
    done = subprocess.run([binary, "version"], capture_output=True, text=True, timeout=60, check=True)
    return done.stdout.strip()


def parse_m8(text: str, n_queries: int, top_k: int) -> list[Ranking]:
    """Rankings from MMseqs2 output with the columns of MMSEQS_FORMAT, queries named q<index>.

    A target can appear on several lines (several local alignments): its best bit score is kept. Targets
    are named by accession; a UniProt-style 'sp|ACC|NAME' identifier is reduced to ACC.
    """
    best: list[dict[str, float]] = [{} for _ in range(n_queries)]
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 4 or not re.fullmatch(r"q\d+", fields[0]):
            raise ValueError(f"unexpected MMseqs2 output line: {line[:80]!r}")
        target = fields[1].split("|")[1] if fields[1].count("|") >= 2 else fields[1]
        bits = float(fields[2])
        row = best[int(fields[0][1:])]
        if bits > row.get(target, -math.inf):
            row[target] = bits
    return [sorted(row.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k] for row in best]


class MmseqsRetriever:
    """MMseqs2 easy-search of the queries against a target FASTA, through a subprocess.

    `exhaustive` switches the k-mer prefilter off, so every target is aligned: slow, used only to build the
    gold set that the candidate generators are measured against.
    """

    def __init__(
        self,
        binary: str,
        target: str | os.PathLike[str],
        threads: int = 8,
        sensitivity: float = MMSEQS_SENSITIVITY,
        evalue: float = MMSEQS_EVALUE,
        exhaustive: bool = False,
        tmp_root: str | None = None,
        timeout_s: float | None = None,
    ):
        self.binary, self.target, self.threads = binary, str(target), threads
        self.sensitivity, self.evalue, self.exhaustive = sensitivity, evalue, exhaustive
        self.tmp_root, self.timeout_s = tmp_root, timeout_s
        self.name = "mmseqs_exhaustive" if exhaustive else "mmseqs"
        self.last_command: list[str] = []

    def command(self, query: str, out: str, tmp: str, top_k: int) -> list[str]:
        cmd = [
            self.binary,
            "easy-search",
            query,
            self.target,
            out,
            tmp,
            "-s",
            f"{self.sensitivity:g}",
            "-e",
            f"{self.evalue:g}",
            "--max-seqs",
            str(top_k),
            "--threads",
            str(self.threads),
            "--format-output",
            MMSEQS_FORMAT,
            "-v",
            "2",
        ]
        return cmd + list(MMSEQS_EXHAUSTIVE_FLAGS) if self.exhaustive else cmd

    def search(self, queries: Sequence[str], top_k: int = N_CANDIDATES) -> list[Ranking]:
        with tempfile.TemporaryDirectory(prefix="foldrecall_mmseqs_", dir=self.tmp_root) as work:
            query, out = os.path.join(work, "queries.fasta"), os.path.join(work, "hits.m8")
            write_fasta(query, ((f"q{i}", seq) for i, seq in enumerate(queries)))
            self.last_command = self.command(query, out, os.path.join(work, "tmp"), top_k)
            # easy-search is a chain of child processes. They get their own process group so that a
            # timeout (or any failure here) can stop all of them: none may be left running.
            # The group stays in the caller's session, so whoever started the run still sees them.
            proc = subprocess.Popen(
                self.last_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                process_group=0,
            )
            try:
                output, _ = proc.communicate(timeout=self.timeout_s)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(f"mmseqs easy-search failed ({proc.returncode}): {output[-2000:]}")
            with open(out, encoding="ascii") as handle:
                return parse_m8(handle.read(), len(queries), top_k)


# 3-mer TF-IDF cosine

_CODE = np.full(256, 255, dtype=np.uint8)
for _i, _a in enumerate(AA):
    _CODE[ord(_a)] = _i


def kmer_counts(sequences: Sequence[str]) -> sparse.csr_matrix:
    """(n sequences, 8000) float32 counts of overlapping 3-mers over the 20 standard amino acids.

    A 3-mer that holds any other letter (X, B, Z, U, O) is not counted. All sequences are encoded in one
    vectorised pass: a 3-mer is valid when its three letters are standard and belong to the same sequence.
    """
    n = len(sequences)
    lengths = np.fromiter((len(s) for s in sequences), dtype=np.int64, count=n)
    codes = _CODE[np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)].astype(np.int32)
    if len(codes) < KMER:
        return sparse.csr_matrix((n, N_KMERS), dtype=np.float32)
    owner = np.repeat(np.arange(n, dtype=np.int32), lengths)
    a, b, c = codes[:-2], codes[1:-1], codes[2:]
    ok = (a < 20) & (b < 20) & (c < 20) & (owner[:-2] == owner[2:])
    cols = (a * 400 + b * 20 + c)[ok]
    rows = owner[:-2][ok]
    ones = np.ones(len(cols), dtype=np.float32)
    counts = sparse.coo_matrix((ones, (rows, cols)), shape=(n, N_KMERS)).tocsr()  # repeats are summed
    counts.sum_duplicates()
    return counts


def kmer_idf(document_frequency: np.ndarray, n_documents: int) -> np.ndarray:
    """Smoothed inverse document frequency: idf(t) = ln((1 + N) / (1 + df(t))) + 1, never zero."""
    return (np.log((1.0 + n_documents) / (1.0 + document_frequency)) + 1.0).astype(np.float32)


def tfidf(counts: sparse.csr_matrix, idf: np.ndarray) -> sparse.csr_matrix:
    """Weights w(t, d) = (1 + ln count(t, d)) * idf(t), each row scaled to unit L2 norm.

    The sublinear term frequency keeps a repeat from dominating a vector; with unit rows the dot product of
    two vectors is their cosine. A row without any valid 3-mer stays empty.
    """
    out = counts.astype(np.float32, copy=True)
    out.data = (1.0 + np.log(out.data)) * idf[out.indices]
    norms = np.sqrt(np.asarray(out.multiply(out).sum(axis=1)).ravel())
    out.data /= np.repeat(np.where(norms > 0, norms, 1.0), np.diff(out.indptr)).astype(np.float32)
    return out


class KmerRetriever:
    """Sparse lexical baseline: cosine between 3-mer TF-IDF vectors (see kmer_idf and tfidf).

    The corpus is held as an inverted index, a (8000, n proteins) float32 CSR matrix: one row per 3-mer
    listing the proteins that contain it. A query touches only the rows of its own 3-mers, so a search
    costs the length of those lists, not the size of the corpus matrix. For Swiss-Prot (about 570 000
    proteins, about 2e8 non-zeros) the index takes about 1.6 GB; building it peaks at about three times that.

    A known limit, kept because this is the baseline: the cosine divides by the norm of the whole protein,
    so a short domain inside a long protein scores low.
    """

    name = "kmer"

    def __init__(self, postings: sparse.csr_matrix, idf: np.ndarray, accessions: Sequence[str]):
        if postings.shape != (N_KMERS, len(accessions)) or idf.shape != (N_KMERS,):
            raise ValueError(f"index of shape {postings.shape} for {len(accessions)} accessions")
        self.postings, self.idf, self.accessions = postings, idf, list(accessions)

    @classmethod
    def build(cls, sequences: Sequence[str], accessions: Sequence[str], block: int = 20000) -> KmerRetriever:
        """Count in blocks (bounded memory), then weight with the document frequencies of the whole corpus."""
        blocks = [kmer_counts(sequences[i : i + block]) for i in range(0, len(sequences), block)]
        df = np.zeros(N_KMERS, dtype=np.int64)
        for counts in blocks:
            df += np.bincount(counts.indices, minlength=N_KMERS)
        idf = kmer_idf(df, len(sequences))
        for i, counts in enumerate(blocks):
            blocks[i] = tfidf(counts, idf)
        if not blocks:
            raise ValueError("empty corpus")
        return cls(sparse.vstack(blocks, format="csr").T.tocsr(), idf, accessions)

    def search(self, queries: Sequence[str], top_k: int = N_CANDIDATES, batch: int = 32) -> list[Ranking]:
        vectors = tfidf(kmer_counts(queries), self.idf)
        out: list[Ranking] = []
        for start in range(0, len(queries), batch):
            scores = (vectors[start : start + batch] @ self.postings).toarray()
            for row in scores:
                out.append([(self.accessions[i], s) for i, s in top_scored(row, top_k)])
        return out


# dense: ESM-2 with late chunking

Embedder = Callable[[Sequence[str]], list[np.ndarray]]  # sequences -> one (length, d) array each


def chunk_spans(length: int, window: int = DENSE_WINDOW, stride: int = DENSE_STRIDE) -> list[tuple[int, int]]:
    """[start, end) windows of `window` residues every `stride`; one span for a protein shorter than the
    window. When the stride leaves the C-terminal residues uncovered, a last window flush with the end is
    added, so every residue is in at least one chunk."""
    if length < 1:
        raise ValueError("a protein needs at least one residue")
    if length <= window:
        return [(0, length)]
    spans = [(start, start + window) for start in range(0, length - window + 1, stride)]
    if spans[-1][1] < length:
        spans.append((length - window, length))
    return spans


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Rows scaled to unit L2 norm (float32); a zero row stays zero."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1.0)


def pool_chunks(per_residue: np.ndarray, spans: Sequence[tuple[int, int]]) -> np.ndarray:
    """Late chunking: the protein was embedded whole, so each residue vector has seen the full context;
    a chunk is the mean of its residues' vectors, L2-normalised. Returns (n spans, d) float32."""
    return unit_rows(np.stack([per_residue[start:end].mean(axis=0) for start, end in spans]))


def embed_queries(queries: Sequence[str], embedder: Embedder) -> np.ndarray:
    """One vector per query: the mean over all its residues, L2-normalised (a query is one short domain)."""
    return unit_rows(np.stack([x.mean(axis=0) for x in embedder([q[:DENSE_MAX_RESIDUES] for q in queries])]))


def _length_batches(sequences: Sequence[str], batch_residues: int) -> Iterator[list[int]]:
    """Indices grouped longest first so that padded batches hold at most batch_residues residues."""
    order = sorted(range(len(sequences)), key=lambda i: (-len(sequences[i]), i))
    batch: list[int] = []
    for i in order:
        longest = len(sequences[batch[0]]) if batch else len(sequences[i])
        if batch and (len(batch) + 1) * longest > batch_residues:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def embed_block(
    sequences: Sequence[str],
    first_index: int,
    embedder: Embedder,
    window: int,
    stride: int,
    max_residues: int,
    batch_residues: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(chunk vectors float16, protein index int32, chunk start int32) for one block of proteins, in
    corpus order whatever the batching was. Proteins longer than max_residues are cut at max_residues."""
    cut = [s[:max_residues] for s in sequences]
    pooled: dict[int, np.ndarray] = {}
    starts: dict[int, list[int]] = {}
    for batch in _length_batches(cut, batch_residues):
        for i, states in zip(batch, embedder([cut[i] for i in batch]), strict=True):
            if states.shape[0] != len(cut[i]):
                raise RuntimeError(f"embedder returned {states.shape[0]} rows for {len(cut[i])} residues")
            spans = chunk_spans(len(cut[i]), window, stride)
            pooled[i] = pool_chunks(states, spans)
            starts[i] = [start for start, _ in spans]
    order = range(len(cut))
    vectors = np.concatenate([pooled[i] for i in order]).astype(np.float16)
    protein = np.concatenate([np.full(len(starts[i]), first_index + i) for i in order]).astype(np.int32)
    return vectors, protein, np.concatenate([starts[i] for i in order]).astype(np.int32)


def embed_corpus(
    sequences: Sequence[str],
    embedder: Embedder,
    out_dir: str | os.PathLike[str],
    info: Mapping[str, Any],
    shard_size: int = 20000,
    window: int = DENSE_WINDOW,
    stride: int = DENSE_STRIDE,
    max_residues: int = DENSE_MAX_RESIDUES,
    batch_residues: int = 40000,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Embed the corpus into float16 shards, shard_size proteins each; resumable.

    A shard is written under a temporary name and renamed, so a file with a shard's name is always
    complete and a rerun skips it. index.json is written last and only when every shard exists: a folder
    without it is an unfinished embedding and DenseIndex.load refuses it.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_shards = math.ceil(len(sequences) / shard_size)
    written = 0
    for shard in range(n_shards):
        path = out / f"shard_{shard:05d}.npz"
        if path.exists():
            continue
        lo = shard * shard_size
        vectors, protein, start = embed_block(
            sequences[lo : lo + shard_size], lo, embedder, window, stride, max_residues, batch_residues
        )
        tmp = out / f"shard_{shard:05d}.tmp.npz"
        np.savez(tmp, vectors=vectors, protein=protein, start=start)
        os.replace(tmp, path)
        written += 1
        if log is not None:
            log(f"shard {shard + 1}/{n_shards}: {len(vectors)} chunks")
    index = {
        **dict(info),
        "n_proteins": len(sequences),
        "n_shards": n_shards,
        "shard_size": shard_size,
        "window": window,
        "stride": stride,
        "max_residues": max_residues,
        "dtype": "float16",
    }
    (out / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True))
    return {**index, "shards_written": written, "shards_skipped": n_shards - written}


class DenseIndex:
    """Chunk vectors of the whole corpus in memory, with the protein each chunk belongs to."""

    def __init__(
        self,
        vectors: np.ndarray,
        protein: np.ndarray,
        accessions: Sequence[str],
        info: Mapping[str, Any] | None = None,
    ):
        if vectors.ndim != 2 or len(vectors) != len(protein):
            raise ValueError(f"{vectors.shape} vectors for {len(protein)} chunk owners")
        if len(protein) and not 0 <= int(protein.min()) <= int(protein.max()) < len(accessions):
            raise ValueError("a chunk points outside the corpus")
        if len(protein) > 1 and bool((np.diff(protein) < 0).any()):
            raise ValueError("chunks are not grouped by protein")
        self.vectors, self.protein, self.accessions = vectors, protein, list(accessions)
        self.info = dict(info or {})
        # position of each chunk within its protein (0 for the first): see search
        first = np.flatnonzero(np.r_[True, protein[1:] != protein[:-1]]) if len(protein) else np.zeros(0, int)
        counts = np.diff(np.r_[first, len(protein)])
        self.rank = (np.arange(len(protein)) - np.repeat(first, counts)).astype(np.int32)

    @classmethod
    def load(cls, folder: str | os.PathLike[str], accessions: Sequence[str]) -> DenseIndex:
        root = Path(folder)
        if not (root / "index.json").exists():
            raise ValueError(f"{root} has no index.json: the embedding is unfinished")
        info = json.loads((root / "index.json").read_text())
        if info["n_proteins"] != len(accessions):
            raise ValueError(f"index built for {info['n_proteins']} proteins, corpus has {len(accessions)}")
        shards = [np.load(root / f"shard_{i:05d}.npz") for i in range(info["n_shards"])]
        return cls(
            np.concatenate([s["vectors"] for s in shards]),
            np.concatenate([s["protein"] for s in shards]),
            accessions,
            info,
        )

    def search(
        self, queries: np.ndarray, top_k: int = N_CANDIDATES, device: str = "cpu", block: int = 262144
    ) -> list[Ranking]:
        """Exact search: score(query, protein) = the largest inner product between the query vector and
        any chunk of the protein. Every chunk is compared (torch matmul in blocks); no approximate index.

        The maximum per protein is taken one chunk position at a time: among the first chunks of all
        proteins each protein appears once, so a plain indexed maximum is exact (and needs no beta API).
        """
        import torch

        q = torch.from_numpy(np.asarray(queries, dtype=np.float32)).to(device)
        best = torch.full((q.shape[0], len(self.accessions)), -torch.inf, device=device)
        for start in range(0, len(self.vectors), block):
            sims = q @ torch.from_numpy(self.vectors[start : start + block].astype(np.float32)).to(device).T
            owner, rank = (
                self.protein[start : start + block].astype(np.int64),
                self.rank[start : start + block],
            )
            for position in range(int(rank.max()) + 1):
                columns = np.flatnonzero(rank == position)
                own = torch.from_numpy(owner[columns]).to(device)
                at = torch.from_numpy(columns).to(device)
                best[:, own] = torch.maximum(best[:, own], sims[:, at])
        scores = best.cpu().numpy()
        return [
            [(self.accessions[i], s) for i, s in top_scored(row, top_k, minimum=-math.inf)] for row in scores
        ]


class DenseRetriever:
    """ESM-2 embeddings: a query vector against the chunk vectors of every protein (DenseIndex.search)."""

    name = "dense"

    def __init__(self, index: DenseIndex, embedder: Embedder, device: str = "cpu"):
        self.index, self.embedder, self.device = index, embedder, device

    def search(self, queries: Sequence[str], top_k: int = N_CANDIDATES) -> list[Ranking]:
        return self.index.search(embed_queries(queries, self.embedder), top_k, self.device)


class Esm2Embedder:
    """Per-residue last-layer states of ESM-2 through transformers (fp32, eval mode), loaded as
    baselines.load_esm2 loads the 650M model but without the language-model head. Needs a GPU in practice."""

    def __init__(self, name: str = ESM2_NAME, device: str = "cuda"):
        import torch
        from transformers import AutoTokenizer, EsmModel

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        model = EsmModel.from_pretrained(name, add_pooling_layer=False, torch_dtype=torch.float32)
        self.model = model.eval().to(device)
        self.meta = {
            "name": name,
            "commit": getattr(model.config, "_commit_hash", None),
            "dtype": str(next(model.parameters()).dtype),
            "layer": "last hidden state",
            "hidden_size": int(model.config.hidden_size),
        }

    def __call__(self, sequences: Sequence[str]) -> list[np.ndarray]:
        import torch

        enc = self.tokenizer(list(sequences), return_tensors="pt", padding=True)
        ids, mask = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
        if ids.shape[1] != max(len(s) for s in sequences) + 2:
            raise RuntimeError("the tokenizer did not give one token per residue")
        with torch.inference_mode():
            states = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        return [states[i, 1 : len(s) + 1].float().cpu().numpy() for i, s in enumerate(sequences)]


# fusion


def rrf(rankings: Mapping[str, Sequence[tuple[str, float]]], k: int = RRF_K) -> Ranking:
    """Reciprocal-rank fusion: score(d) = sum over retrievers of 1 / (k + rank of d), ranks from 1; a
    retriever that did not return d adds nothing. Only ranks are used, so retrievers with incomparable
    scores can be fused. Equal fused scores are ordered by accession."""
    total: dict[str, float] = {}
    for name in sorted(rankings):
        seen: set[str] = set()
        for rank, (accession, _) in enumerate(rankings[name], start=1):
            if accession in seen:
                raise ValueError(f"retriever {name!r} lists {accession} twice")
            seen.add(accession)
            total[accession] = total.get(accession, 0.0) + 1.0 / (k + rank)
    return sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))


# stage 2: rerank


@dataclass(frozen=True)
class Hit:
    """One corpus protein re-aligned to the query. `row` has exactly len(query) characters."""

    accession: str
    name: str
    organism: str
    score: float
    bits: float
    evalue: float
    identity: float
    coverage: float
    row: str

    def as_dict(self) -> dict[str, Any]:
        """The fields that are written to files (the raw score is bits by another name and is left out)."""
        full = asdict(self)
        return {name: full[name] for name in HIT_FIELDS}


@functools.cache
def _aligner() -> Any:
    """The one aligner of stage 2: BLOSUM62, local, gap of k residues costs 11 + k as in BLAST.

    Biopython's open_gap_score is the cost of a gap of length ONE, so open is -12 and extend -1 (open -11 would
    be BLAST's 10/1); the constants lambda 0.267, K 0.041 are those fitted for 11/1.
    """
    from Bio import Align
    from Bio.Align import substitution_matrices

    aligner = Align.PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load(MATRIX_NAME)
    aligner.open_gap_score = -float(GAP_EXISTENCE + GAP_EXTENSION)
    aligner.extend_gap_score = -float(GAP_EXTENSION)
    return aligner


@functools.cache
def _to_matrix_alphabet() -> dict[int, int]:
    """Letters the matrix does not know (U, O, J) are scored as X; the row still shows the real letter."""
    from Bio.Align import substitution_matrices

    known = set(substitution_matrices.load(MATRIX_NAME).alphabet)
    return {ord(c): ord("X") for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in known}


def local_score(query: str, target: str) -> float:
    """Best local alignment score (no traceback)."""
    table = _to_matrix_alphabet()
    return float(_aligner().score(query.translate(table), target.translate(table)))


def bit_score(raw: float) -> float:
    """Bit score S' = (lambda * S - ln K) / ln 2."""
    return (KA_LAMBDA * raw - math.log(KA_K)) / math.log(2.0)


def evalue(bits: float, query_length: int, n_residues: int) -> float:
    """E = m * n * 2^-bits: expected number of chance alignments this good in the whole corpus.

    No effective-length or composition correction, so E is somewhat too large and fewer hits are kept.
    """
    return query_length * n_residues * 2.0 ** (-bits)


def local_blocks(query: str, target: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Gap-free aligned blocks of the first optimal local alignment, as [start, end) on query and target."""
    table = _to_matrix_alphabet()
    alignment = _aligner().align(query.translate(table), target.translate(table))[0]
    q_blocks, t_blocks = alignment.aligned
    return [(int(a), int(b)) for a, b in q_blocks], [(int(a), int(b)) for a, b in t_blocks]


def anchored_row(
    query_length: int, q_blocks: Sequence[tuple[int, int]], t_blocks: Sequence[tuple[int, int]], target: str
) -> str:
    """The hit written on the query's coordinates: one character per query position.

    The hit's residue where the position is aligned, '-' where the hit has a gap (a query position inside
    the alignment with no partner), '.' outside the local alignment. Residues the hit inserts between two
    query positions have no column and are dropped.
    """
    row = ["."] * query_length
    if q_blocks:
        for i in range(q_blocks[0][0], q_blocks[-1][1]):
            row[i] = "-"
    for (qs, qe), (ts, te) in zip(q_blocks, t_blocks, strict=True):
        if qe - qs != te - ts:
            raise ValueError("an aligned block has different lengths on query and target")
        row[qs:qe] = target[ts:te]
    return "".join(row)


def row_identity(query: str, row: str) -> float:
    """Identical aligned pairs / aligned pairs (columns with a gap or outside the alignment do not count)."""
    pairs = [(q, r) for q, r in zip(query, row, strict=True) if r not in ".-"]
    return sum(q == r for q, r in pairs) / len(pairs) if pairs else 0.0


def row_coverage(row: str) -> float:
    """Share of the query inside the local alignment, from its first to its last aligned position (gap
    positions in between count, as in BLAST's query coverage)."""
    return sum(c != "." for c in row) / len(row)


def align_hit(query: str, entry: Entry, n_residues: int, max_evalue: float | None = MAX_EVALUE) -> Hit | None:
    """Re-align one corpus protein to the query. The score is computed first and the traceback only for a
    hit that passes max_evalue (None: always), because most candidates of a loose first stage do not."""
    raw = local_score(query, entry.sequence)
    bits = bit_score(raw)
    e = evalue(bits, len(query), n_residues)
    if raw <= 0 or (max_evalue is not None and e > max_evalue):
        return None
    row = anchored_row(len(query), *local_blocks(query, entry.sequence), entry.sequence)
    return Hit(
        entry.accession,
        entry.protein_name,
        entry.organism,
        raw,
        bits,
        e,
        row_identity(query, row),
        row_coverage(row),
        row,
    )


def sort_hits(hits: Iterable[Hit]) -> list[Hit]:
    """Best bit score first; equal scores by accession."""
    return sorted(hits, key=lambda h: (-h.bits, h.accession))


def rerank(
    query: str,
    accessions: Iterable[str],
    corpus: Corpus,
    max_evalue: float | None = MAX_EVALUE,
    n_residues: int | None = None,
) -> list[Hit]:
    """Stage 2 for one query: every candidate re-aligned, significant hits kept, best bit score first.
    n_residues is the search-space size of the E-value (default: the corpus itself)."""
    n = corpus.n_residues if n_residues is None else n_residues
    hits = (align_hit(query, corpus[accession], n, max_evalue) for accession in dict.fromkeys(accessions))
    return sort_hits(h for h in hits if h is not None)


# stage 3 and 4: cap, context


def is_parent_like(hit: Hit) -> bool:
    """Near-identical over nearly the whole query: the query's own parent (or the query itself)."""
    return hit.identity >= PARENT_MIN_IDENTITY and hit.coverage >= PARENT_MIN_COVERAGE


def apply_cap(hits: Iterable[Hit], cap: float) -> list[Hit]:
    """Hits whose identity to the query is at most `cap`, order kept."""
    if not 0.0 < cap <= 1.0:
        raise ValueError("an identity cap is a fraction in (0, 1]")
    return [h for h in hits if h.identity <= cap]


def context_hits(hits: Iterable[Hit], cap: float, max_rows: int = MAX_ROWS) -> list[Hit]:
    """Stage 3 then stage 4: the cap, then the max_rows best bit scores."""
    return sort_hits(apply_cap(hits, cap))[:max_rows]


# metrics


def first_rank(ranking: Sequence[tuple[str, float]], wanted: Collection[str]) -> int | None:
    """1-based rank of the first candidate that is in `wanted`, or None."""
    return next((rank for rank, (acc, _) in enumerate(ranking, start=1) if acc in wanted), None)


def parent_recovery(
    rankings: Sequence[Sequence[tuple[str, float]]],
    parents: Sequence[Collection[str]],
    ks: Sequence[int] = (1, 10, 100),
) -> dict[str, Any]:
    """Over the queries that have a parent-like protein: the share with one in the top k, and the mean
    reciprocal rank of the first one (0 when the retriever did not return any)."""
    ranks = [first_rank(r, p) for r, p in zip(rankings, parents, strict=True) if p]
    out: dict[str, Any] = {"n_queries": len(ranks)}
    for k in ks:
        out[f"hit@{k}"] = float(np.mean([r is not None and r <= k for r in ranks])) if ranks else math.nan
    out["mrr"] = float(np.mean([0.0 if r is None else 1.0 / r for r in ranks])) if ranks else math.nan
    return out


def recall_at_k(
    rankings: Sequence[Sequence[tuple[str, float]]],
    gold: Sequence[Collection[str]],
    ks: Sequence[int] = (1, 10, 100, 300),
) -> dict[str, Any]:
    """Recall of the gold homologs within the top k candidates, over the queries that have any gold
    homolog: `macro` averages the per-query recall, `micro` pools the homologs of all queries. A query with
    more than k gold homologs cannot reach 1 at that k; both numbers are reported as they are."""
    pairs = [(r, set(g)) for r, g in zip(rankings, gold, strict=True) if g]
    out: dict[str, Any] = {"n_queries": len(pairs), "n_gold": sum(len(g) for _, g in pairs)}
    for k in ks:
        found = [len({acc for acc, _ in r[:k]} & g) for r, g in pairs]
        out[f"macro@{k}"] = (
            float(np.mean([f / len(g) for f, (_, g) in zip(found, pairs, strict=True)]))
            if pairs
            else math.nan
        )
        out[f"micro@{k}"] = sum(found) / out["n_gold"] if pairs else math.nan
    return out
