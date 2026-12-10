#!/usr/bin/env python
"""Retrieval for every public item: candidates, one re-alignment, the identity caps, label-free metrics.

    python scripts/run_retrieval.py --items items_public.csv --retrievers mmseqs,kmer --mmseqs /path/mmseqs

Reads only the public item file, through the reader of scripts/llm_run.py, which refuses any other column.
Writes retrieval.jsonl, retrieval_cache.json, contexts.jsonl, metrics.json, manifest.json to --out-dir
(default $FOLDRECALL_RUNS/retrieval_v2)."""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import importlib.util
import json
import math
import os
import pathlib
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from types import ModuleType
from typing import Any

import numpy as np

from foldrecall import rag, tools
from foldrecall import retrieval as R

HERE = pathlib.Path(__file__).resolve().parent
RETRIEVERS = ("mmseqs", "kmer", "dense")
HYBRID = "hybrid"
GOLD_MODES = ("mmseqs_exhaustive", "union")
GOLD_MAX_SEQS = 5000  # rows kept per query by the exhaustive search (it is the reranker that decides)
GOLD_TIMEOUT_S = 1500.0


def _llm_run() -> ModuleType:
    """scripts/llm_run.py, loaded by path: its item reader is the one place that knows what the public
    file may contain, and a second copy here could drift from it."""
    spec = importlib.util.spec_from_file_location("llm_run", HERE / "llm_run.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("scripts/llm_run.py could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


llm_run = _llm_run()
UsageError = llm_run.UsageError


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    data, runs = os.environ.get("FOLDRECALL_DATA"), os.environ.get("FOLDRECALL_RUNS")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--items", required=True, help="the PUBLIC item file (item_id, seq, length)")
    p.add_argument(
        "--corpus-dir",
        default=os.path.join(data, R.CORPUS_DIR_DEFAULT) if data else None,
        help="folder written by build_retrieval_corpus.py (default $FOLDRECALL_DATA/swissprot)",
    )
    p.add_argument("--out-dir", default=os.path.join(runs, rag.RUN_DIR_DEFAULT) if runs else None)
    p.add_argument("--retrievers", default="mmseqs,kmer", help=f"comma-separated, from {RETRIEVERS}")
    p.add_argument("--mmseqs", default=os.environ.get("FOLDRECALL_MMSEQS", "mmseqs"), help="MMseqs2 binary")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--n-candidates", type=int, default=R.N_CANDIDATES)
    p.add_argument(
        "--gold",
        choices=GOLD_MODES,
        default="union",
        help="what the recall of the candidate generators is measured against",
    )
    p.add_argument(
        "--gold-timeout", type=float, default=GOLD_TIMEOUT_S, help="seconds allowed for the exhaustive search"
    )
    p.add_argument(
        "--dense-dir", default=None, help=f"chunk embeddings (default <corpus-dir>/{R.DENSE_DIR_DEFAULT})"
    )
    p.add_argument("--device", default="cpu", help="device of the dense retriever")
    p.add_argument(
        "--tmp-dir", default=None, help="where MMseqs2 works (default: the system temporary folder)"
    )
    p.add_argument("--max-items", type=int, default=None, help="only the first N items (for a trial run)")
    args = p.parse_args(argv)
    if not args.corpus_dir or not args.out_dir:
        p.error("--corpus-dir and --out-dir are needed when FOLDRECALL_DATA / FOLDRECALL_RUNS are not set")
    return args


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "biopython", "pydantic", "torch", "transformers"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def parameters(args: argparse.Namespace) -> dict[str, Any]:
    """Every number that shapes the result, in one place for the manifest."""
    return {
        "n_candidates": args.n_candidates,
        "threads": args.threads,
        "mmseqs": {
            "sensitivity": R.MMSEQS_SENSITIVITY,
            "evalue": R.MMSEQS_EVALUE,
            "format": R.MMSEQS_FORMAT,
            "exhaustive_flags": list(R.MMSEQS_EXHAUSTIVE_FLAGS),
            "gold_max_seqs": GOLD_MAX_SEQS,
            "gold_timeout_s": args.gold_timeout,
        },
        "kmer": {
            "k": R.KMER,
            "tf": "1 + ln(count)",
            "idf": "ln((1 + N) / (1 + df)) + 1",
            "norm": "L2 per sequence",
            "score": "cosine",
        },
        "dense": {
            "model": R.ESM2_NAME,
            "window": R.DENSE_WINDOW,
            "stride": R.DENSE_STRIDE,
            "max_residues": R.DENSE_MAX_RESIDUES,
            "score": "max inner product over chunks",
        },
        "fusion": {"method": "reciprocal rank fusion", "k": R.RRF_K},
        "rerank": {
            "aligner": "Bio.Align.PairwiseAligner",
            "mode": "local",
            "matrix": R.MATRIX_NAME,
            "gap_existence": R.GAP_EXISTENCE,
            "gap_extension": R.GAP_EXTENSION,
            "open_gap_score": -(R.GAP_EXISTENCE + R.GAP_EXTENSION),
            "extend_gap_score": -R.GAP_EXTENSION,
            "lambda": R.KA_LAMBDA,
            "K": R.KA_K,
            "evalue": "m * n * 2^-bits",
            "max_evalue": R.MAX_EVALUE,
        },
        "identity_caps": list(R.IDENTITY_CAPS),
        "parent_like": {"min_identity": R.PARENT_MIN_IDENTITY, "min_coverage": R.PARENT_MIN_COVERAGE},
        "max_rows": R.MAX_ROWS,
        "distractor": {"seed": rag.DISTRACTOR_SEED, "min_evalue": rag.DISTRACTOR_MIN_EVALUE},
        "profile": {"pseudocount": rag.PROFILE_PSEUDOCOUNT, "background": "uniform 1/20"},
    }


def load_corpus(corpus_dir: pathlib.Path) -> tuple[R.Corpus, pathlib.Path, dict[str, Any]]:
    """The corpus and its manifest; the FASTA must be the file the manifest describes."""
    fasta, manifest_path = corpus_dir / R.CORPUS_FASTA, corpus_dir / R.CORPUS_MANIFEST
    if not fasta.exists() or not manifest_path.exists():
        raise UsageError(
            f"{corpus_dir} has no {R.CORPUS_FASTA} / {R.CORPUS_MANIFEST}: run "
            "build_retrieval_corpus.py download first"
        )
    manifest = json.loads(manifest_path.read_text())
    digest = R.sha256_file(fasta)
    if digest != manifest["fasta"]["sha256"]:
        raise UsageError(f"{fasta} is not the file of the corpus manifest (sha256 differs)")
    return R.Corpus.from_fasta(fasta), fasta, manifest


def build_retriever(
    name: str, args: argparse.Namespace, corpus: R.Corpus, fasta: pathlib.Path
) -> R.Retriever:
    if name == "mmseqs":
        return R.MmseqsRetriever(args.mmseqs, fasta, threads=args.threads, tmp_root=args.tmp_dir)
    if name == "kmer":
        return R.KmerRetriever.build(corpus.sequences, corpus.accessions)
    if name == "dense":
        folder = args.dense_dir or str(pathlib.Path(args.corpus_dir) / R.DENSE_DIR_DEFAULT)
        index = R.DenseIndex.load(folder, corpus.accessions)
        return R.DenseRetriever(index, R.Esm2Embedder(device=args.device), args.device)
    raise UsageError(f"unknown retriever {name!r}; expected some of {RETRIEVERS}")


def quartiles(values: Sequence[float]) -> dict[str, float]:
    """n and the five-number summary: a count per item is never reported as a mean alone."""
    if not values:
        return {"n": 0}
    q = np.percentile(np.asarray(values, dtype=float), [0, 25, 50, 75, 100])
    return {
        "n": len(values),
        "min": float(q[0]),
        "q1": float(q[1]),
        "median": float(q[2]),
        "q3": float(q[3]),
        "max": float(q[4]),
    }


def row_dicts(rows: Sequence[rag.ContextRow]) -> list[dict[str, Any]]:
    return [
        {
            "accession": r.accession,
            "name": r.name,
            "organism": r.organism,
            "identity": r.identity,
            "row": r.row,
        }
        for r in rows
    ]


def finite(value: Any) -> Any:
    """The same document with null where a number is undefined (NaN is not JSON)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [finite(v) for v in value]
    return value


def write_json(path: pathlib.Path, document: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(finite(document), indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def run(args: argparse.Namespace) -> int:
    items = llm_run.read_items(args.items)
    if args.max_items is not None:
        items = items[: args.max_items]
    names = [n for n in args.retrievers.split(",") if n]
    if not names or len(set(names)) != len(names) or set(names) - set(RETRIEVERS):
        raise UsageError(f"--retrievers must be distinct names from {RETRIEVERS}")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    tick = time.time()
    corpus, fasta, corpus_manifest = load_corpus(pathlib.Path(args.corpus_dir))
    timings["load_corpus"] = time.time() - tick
    sequences = list(dict.fromkeys(seq for _, seq in items))
    where = {seq: i for i, seq in enumerate(sequences)}
    say(
        f"{len(items)} items, {len(sequences)} distinct sequences; corpus {len(corpus)} proteins, "
        f"{corpus.n_residues} residues"
    )

    # Stage 1: candidates
    rankings: dict[str, list[R.Ranking]] = {}
    mmseqs_info: dict[str, Any] = {}
    for name in names:
        tick = time.time()
        retriever = build_retriever(name, args, corpus, fasta)
        rankings[name] = retriever.search(sequences, args.n_candidates)
        timings[f"search_{name}"] = time.time() - tick
        if isinstance(retriever, R.MmseqsRetriever):
            mmseqs_info = {
                "binary": args.mmseqs,
                "version": R.mmseqs_version(args.mmseqs),
                "command": retriever.last_command,
            }
        say(f"{name}: searched in {timings[f'search_{name}']:.0f} s")
        del retriever
    if len(names) > 1:
        rankings[HYBRID] = [
            R.rrf({n: rankings[n][i] for n in names})[: args.n_candidates] for i in range(len(sequences))
        ]
    context_name = HYBRID if HYBRID in rankings else names[0]

    # The gold set: everything that could be a hit, re-aligned once
    gold_candidates: list[R.Ranking] = [[] for _ in sequences]
    gold = {"source": "reranked union of all retrievers", "note": ""}
    if args.gold == "mmseqs_exhaustive":
        tick = time.time()
        try:
            exhaustive = R.MmseqsRetriever(
                args.mmseqs,
                fasta,
                threads=args.threads,
                exhaustive=True,
                tmp_root=args.tmp_dir,
                timeout_s=args.gold_timeout,
            )
            gold_candidates = exhaustive.search(sequences, GOLD_MAX_SEQS)
            # how many rows the exhaustive search returned per sequence: at GOLD_MAX_SEQS it was cut
            gold = {
                "source": "MMseqs2 exhaustive search plus the union of all retrievers, reranked",
                "note": "",
                "command": exhaustive.last_command,
                "n_exhaustive_per_sequence": quartiles([len(g) for g in gold_candidates]),
            }
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            reason = f"{type(e).__name__}: {str(e)[:300]}"
            gold["note"] = f"the exhaustive MMseqs2 search did not finish ({reason})"
            say(gold["note"])
        timings["search_mmseqs_exhaustive"] = time.time() - tick

    # Stage 2: one aligner for the union of every sequence's candidates
    tick = time.time()
    hits: dict[str, list[R.Hit]] = {}
    for i, seq in enumerate(sequences):
        union = [acc for name in rankings for acc, _ in rankings[name][i]]
        union += [acc for acc, _ in gold_candidates[i]]
        hits[seq] = R.rerank(seq, union, corpus)
        if (i + 1) % 100 == 0:
            say(f"reranked {i + 1}/{len(sequences)} sequences")
    timings["rerank"] = time.time() - tick

    def own_hits(name: str, seq: str) -> list[R.Hit]:
        """The reranked hits that this retriever itself proposed."""
        proposed = {acc for acc, _ in rankings[name][where[seq]]}
        return [h for h in hits[seq] if h.accession in proposed]

    # retrieval.jsonl
    with open(out_dir / "retrieval.jsonl", "w", encoding="utf-8") as handle:
        for item_id, seq in items:
            for name in rankings:
                mine = own_hits(name, seq)
                by_cap = {f"{cap:.2f}": len(R.apply_cap(mine, cap)) for cap in R.IDENTITY_CAPS}
                record = {
                    "item_id": item_id,
                    "retriever": name,
                    "candidates": [[acc, float(score)] for acc, score in rankings[name][where[seq]]],
                    "hits": [h.as_dict() for h in mine],
                    "parent_like": any(R.is_parent_like(h) for h in mine),
                    "n_hits_by_cap": by_cap,
                }
                handle.write(json.dumps(record, allow_nan=False) + "\n")

    # Metrics: per item, against what the one aligner found in the whole union
    gold_sets = [{h.accession for h in hits[seq]} for _, seq in items]
    parents = [{h.accession for h in hits[seq] if R.is_parent_like(h)} for _, seq in items]
    metrics: dict[str, Any] = {
        "n_items": len(items),
        "n_distinct_sequences": len(sequences),
        "n_items_with_parent_like": sum(bool(p) for p in parents),
        "n_items_with_gold_hit": sum(bool(g) for g in gold_sets),
        "gold": gold,
        "retrievers": {},
    }
    for name in rankings:
        per_item = [rankings[name][where[seq]] for _, seq in items]
        metrics["retrievers"][name] = {
            "parent_recovery": R.parent_recovery(per_item, parents),
            "recall": R.recall_at_k(per_item, gold_sets),
            "n_hits_per_item": {
                f"{cap:.2f}": quartiles([len(R.apply_cap(own_hits(name, seq), cap)) for _, seq in items])
                for cap in R.IDENTITY_CAPS
            },
        }

    # Contexts of the context retriever at every cap, with the distractor and the reference rule
    tick = time.time()
    shown = {seq: own_hits(context_name, seq) for seq in sequences}
    context_summary: dict[str, Any] = {}
    with open(out_dir / "contexts.jsonl", "w", encoding="utf-8") as handle:
        for cap in R.IDENTITY_CAPS:
            ctx = rag.contexts(sequences, shown, cap, corpus.n_residues)
            n_rows, n_short = [], 0
            for item_id, seq in items:
                rows, distractor = ctx[seq]["rag"], ctx[seq]["distractor"]
                score = rag.profile_loglik(seq, [r.row for r in rows])
                donor = None if distractor.donor is None else tools.cache_key(distractor.donor)
                record = {
                    "item_id": item_id,
                    "cap": cap,
                    "retriever": context_name,
                    "rag": row_dicts(rows),
                    "distractor": row_dicts(distractor.rows),
                    "distractor_donor_sha256": donor,
                    "distractor_short": distractor.short,
                    "profile_loglik": None if math.isnan(score) else score,
                }
                handle.write(json.dumps(record, allow_nan=False) + "\n")
                n_rows.append(len(rows))
                n_short += distractor.short
            context_summary[f"{cap:.2f}"] = {
                "rows_per_item": quartiles(n_rows),
                "n_items_with_rows": sum(n > 0 for n in n_rows),
                "n_items_distractor_short": n_short,
            }
    metrics["contexts"] = {"retriever": context_name, "by_cap": context_summary}
    timings["contexts"] = time.time() - tick
    write_json(out_dir / "metrics.json", metrics)

    # The cache behind the tool (sequences outside the tool's length range cannot be served)
    servable, skipped = {}, 0
    for seq in sequences:
        try:
            tools.validate_sequence(seq)
        except tools.ToolError:
            skipped += 1
            continue
        servable[seq] = [h.as_dict() for h in shown[seq]]
    info = {
        "retriever": context_name,
        "corpus_sha256": corpus_manifest["fasta"]["sha256"],
        "corpus_release": corpus_manifest.get("release", ""),
        "max_evalue": R.MAX_EVALUE,
    }
    write_json(out_dir / rag.CACHE_FILE, rag.make_cache_document(servable, info))

    write_json(
        out_dir / "manifest.json",
        {
            "script": "scripts/run_retrieval.py",
            "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "items": {
                "path": str(args.items),
                "sha256": R.sha256_file(args.items),
                "n_items": len(items),
                "n_distinct_sequences": len(sequences),
                "max_items": args.max_items,
            },
            "corpus": {
                "dir": str(args.corpus_dir),
                "manifest": corpus_manifest,
                "n_entries": len(corpus),
                "n_residues": corpus.n_residues,
            },
            "retrievers": names,
            "hybrid_members": names if HYBRID in rankings else [],
            "context_retriever": context_name,
            "parameters": parameters(args),
            "mmseqs": mmseqs_info,
            "gold": gold,
            "versions": versions(),
            "prompt": {
                "version": rag.RAG_PROMPT_VERSION,
                "rag_template_sha256": rag.template_sha256("rag"),
                "none_template_sha256": rag.template_sha256("none"),
            },
            "cache": {"file": rag.CACHE_FILE, "n_sequences": len(servable), "n_not_servable": skipped},
            "timings_s": {k: round(v, 1) for k, v in timings.items()},
            "outputs": ["retrieval.jsonl", "contexts.jsonl", "metrics.json", rag.CACHE_FILE, "manifest.json"],
        },
    )
    say(f"done: {out_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
