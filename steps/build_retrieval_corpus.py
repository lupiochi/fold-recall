#!/usr/bin/env python
"""The retrieval corpus: download UniProtKB/Swiss-Prot once, describe it, and (on a GPU) embed it.

    python scripts/build_retrieval_corpus.py download     # CPU, network; about 90 MB compressed
    python scripts/build_retrieval_corpus.py embed        # GPU; resumable; float16 shards for the dense arm

The download writes a manifest that run_retrieval.py checks the FASTA against; the folder (default
$FOLDRECALL_DATA/swissprot) must be new or hold only what this script wrote.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import os
import pathlib
import shutil
import sys
import time
import urllib.request
from collections.abc import Sequence
from typing import Any

from foldrecall import retrieval as R

UNIPROT_DIR = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/"
SPROT_URL = UNIPROT_DIR + R.CORPUS_GZ
RELDATE_URL = UNIPROT_DIR + R.CORPUS_RELDATE
USER_AGENT = "sequence-retrieval-script/1.0 (python urllib)"  # generic on purpose: no name, no address
TIMEOUT_S = 120
HEADER_FIELDS = ["accession", "entry_name", "protein_name", "organism"]


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def fetch(url: str, path: pathlib.Path) -> dict[str, str]:
    """Download to a temporary name, then rename: a file with the final name is always complete.
    Returns the response headers that date the file."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response, open(tmp, "wb") as handle:
        shutil.copyfileobj(response, handle, length=1 << 22)
        headers = {k: response.headers.get(k, "") for k in ("Last-Modified", "Content-Length", "ETag")}
    expected = headers["Content-Length"]
    if expected and int(expected) != tmp.stat().st_size:
        raise RuntimeError(f"{url}: got {tmp.stat().st_size} bytes, the server announced {expected}")
    os.replace(tmp, path)
    return headers


def gunzip(source: pathlib.Path, target: pathlib.Path) -> None:
    """The plain FASTA beside the archive: MMseqs2 and the readers use the same uncompressed file."""
    tmp = target.with_suffix(target.suffix + ".part")
    with gzip.open(source, "rb") as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, length=1 << 22)
    os.replace(tmp, target)


def describe(path: pathlib.Path) -> dict[str, Any]:
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": R.sha256_file(path)}


def corpus_manifest(folder: pathlib.Path, release: str, http: dict[str, Any]) -> dict[str, Any]:
    """Parse the FASTA (every header must be a UniProtKB header) and describe what was downloaded."""
    corpus = R.Corpus.from_fasta(folder / R.CORPUS_FASTA)
    manifest: dict[str, Any] = {
        "source": "UniProtKB/Swiss-Prot (reviewed), complete FASTA",
        "url": SPROT_URL,
        "reldate_url": RELDATE_URL,
        "release": release,
        "http": http,
        "downloaded_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "fasta": describe(folder / R.CORPUS_FASTA),
        "header_fields": HEADER_FIELDS,
        **corpus.stats(),
    }
    if (folder / R.CORPUS_GZ).exists():
        manifest["gz"] = describe(folder / R.CORPUS_GZ)
    return manifest


def download(args: argparse.Namespace) -> int:
    folder = pathlib.Path(args.corpus_dir)
    manifest_path = folder / R.CORPUS_MANIFEST
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        same = R.sha256_file(folder / R.CORPUS_FASTA) == manifest["fasta"]["sha256"]
        say(f"{folder} already holds a corpus ({manifest['n_entries']} entries); FASTA matches: {same}")
        return 0 if same else 1
    if folder.exists() and any(folder.iterdir()):
        print(f"error: {folder} exists, is not empty and has no manifest; give a new folder", file=sys.stderr)
        return 2
    folder.mkdir(parents=True, exist_ok=True)
    say(f"downloading {RELDATE_URL}")
    fetch(RELDATE_URL, folder / R.CORPUS_RELDATE)
    say(f"downloading {SPROT_URL}")
    http = fetch(SPROT_URL, folder / R.CORPUS_GZ)
    say("decompressing")
    gunzip(folder / R.CORPUS_GZ, folder / R.CORPUS_FASTA)
    say("parsing")
    release = (folder / R.CORPUS_RELDATE).read_text(encoding="utf-8", errors="replace").strip()
    manifest = corpus_manifest(folder, release, http)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    # reldate.txt names the release of each part of UniProtKB on a line of its own: show the Swiss-Prot one
    lines = [line for line in release.splitlines() if "Swiss-Prot" in line] or release.splitlines()[:1]
    say(
        f"{manifest['n_entries']} entries, {manifest['n_residues']} residues, "
        f"sha256 {manifest['fasta']['sha256'][:16]}..., release: {lines[0] if lines else '?'}"
    )
    return 0


def embed(args: argparse.Namespace) -> int:
    """Chunk embeddings of the whole corpus (ESM-2, late chunking). Stop and restart at will: finished
    shards are skipped. About 570 000 proteins; needs a GPU."""
    folder = pathlib.Path(args.corpus_dir)
    manifest = json.loads((folder / R.CORPUS_MANIFEST).read_text())
    if R.sha256_file(folder / R.CORPUS_FASTA) != manifest["fasta"]["sha256"]:
        print("error: the FASTA is not the file of the corpus manifest", file=sys.stderr)
        return 2
    corpus = R.Corpus.from_fasta(folder / R.CORPUS_FASTA)
    embedder = R.Esm2Embedder(R.ESM2_NAME, device=args.device)
    info = {
        "model": embedder.meta,
        "corpus_sha256": manifest["fasta"]["sha256"],
        "corpus_release": manifest.get("release", ""),
    }
    out = pathlib.Path(args.out_dir) if args.out_dir else folder / R.DENSE_DIR_DEFAULT
    done = R.embed_corpus(
        corpus.sequences,
        embedder,
        out,
        info,
        shard_size=args.shard_size,
        batch_residues=args.batch_residues,
        log=say,
    )
    say(
        f"{done['n_shards']} shards in {out}: {done['shards_written']} written, "
        f"{done['shards_skipped']} already there"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    data = os.environ.get("FOLDRECALL_DATA")
    default_dir = os.path.join(data, R.CORPUS_DIR_DEFAULT) if data else None
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (("download", "download and describe Swiss-Prot"), ("embed", "embed the corpus (GPU)")):
        s = sub.add_parser(name, help=text)
        s.add_argument("--corpus-dir", default=default_dir, help="default $FOLDRECALL_DATA/swissprot")
        if name == "embed":
            s.add_argument("--out-dir", default=None, help=f"default <corpus-dir>/{R.DENSE_DIR_DEFAULT}")
            s.add_argument("--device", default="cuda")
            s.add_argument("--shard-size", type=int, default=20000, help="proteins per shard")
            s.add_argument("--batch-residues", type=int, default=40000, help="padded residues per batch")
    args = p.parse_args(argv)
    if not args.corpus_dir:
        p.error("--corpus-dir is needed when FOLDRECALL_DATA is not set")
    return download(args) if args.command == "download" else embed(args)


if __name__ == "__main__":
    raise SystemExit(main())
