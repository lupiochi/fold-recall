"""Counts how often a protein sequence occurs verbatim in an open language model's training corpus.

Queries go to the public infini-gram service over the OLMo 2 corpora; main entry points are InfiniGramClient
and the window/summary helpers. The unit is the token, not the letter ("ids" form: a span of token ids from
the sequence's own tokenisation). Every count is a LOWER bound, so zero means "not found in this form"; the
client is slow by design (one request per 4 s) and never turns a failed request into a zero."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

import httpx

API_URL = "https://api.infini-gram.io/"
DEFAULT_INDEX = "v4_olmo-mix-1124_llama"  # the OLMo 2 pretraining mix (Llama-2 tokenizer)
USER_AGENT = "corpus-exposure-count/0.1 (python-httpx)"
MAX_RATE = 2.0  # requests per second, a hard ceiling; a free public service
# Far below the ceiling: the service answered HTTP 403 after a burst at 2 per second. No limit is documented;
# one request every 4 s is a guess at a rate it tolerates.
DEFAULT_RATE = 0.25
MAX_CONSECUTIVE_ERRORS = 5
WINDOWS = (8, 12, 16, 24)
FORMS = ("ids", "text", "newline")
NEWLINE_TOKEN = "<0x0A>"
AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")


class BudgetExceeded(RuntimeError):
    """Raised before a request that would go over the request budget, so a run can never overspend silently."""


class ServiceRefused(RuntimeError):
    """Raised when the service refuses us (401/403) or fails several times in a row: the run must stop rather
    than keep sending requests that cannot succeed. Nothing about the refused request is cached."""


@dataclass(frozen=True)
class Query:
    """One count request. Exactly one of text and ids is set; the cache key is the request body itself."""

    index: str
    text: str | None = None
    ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.index:
            raise ValueError("index is empty")
        if (self.text is None) == (self.ids is None):
            raise ValueError("give exactly one of text and ids")
        # the service answers an empty query with the corpus size; refuse it so it never passes for a count
        if self.text is not None and not self.text.strip():
            raise ValueError("empty text query (the service would return the corpus size)")
        if self.ids is not None and (len(self.ids) == 0 or not all(isinstance(i, int) for i in self.ids)):
            raise ValueError("ids must be a non-empty sequence of integers")

    def payload(self) -> dict:
        body: dict = {"index": self.index, "query_type": "count"}
        if self.text is not None:
            body["query"] = self.text
        else:
            body["query_ids"] = list(self.ids or ())
        return body

    @property
    def key(self) -> str:
        return hashlib.sha256(json.dumps(self.payload(), sort_keys=True).encode("utf-8")).hexdigest()


@dataclass
class Outcome:
    """What one request produced. count is None exactly when error is set; transient errors are not cached."""

    key: str
    index: str
    query: str | None
    query_ids: list[int] | None
    count: int | None
    approx: bool | None
    tokens: list[str] | None
    token_ids: list[int] | None
    error: str | None
    transient: bool
    status: int | None
    attempts: int
    latency_ms: float | None
    at: str
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None

    def record(self) -> dict:
        out = asdict(self)
        out.pop("cached")
        return out


_OUTCOME_FIELDS = {f.name for f in fields(Outcome)} - {"cached"}


def reusable(record: dict) -> bool:
    """Whether a cached answer may stand in for a new request: a count, or the service's own error message
    (HTTP 400, e.g. an unknown index), which asking again cannot change. Anything else is asked again."""
    return record["error"] is None or (record["status"] == 400 and not record["transient"])


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


class InfiniGramClient:
    """Paced, retrying, caching client for the infini-gram count query.

    clock and sleep are injectable so the pacing and backoff can be tested without waiting.
    """

    def __init__(
        self,
        cache_path: str | Path | None,
        *,
        base_url: str = API_URL,
        transport: httpx.BaseTransport | None = None,
        rate: float = DEFAULT_RATE,
        max_retries: int = 4,
        max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS,
        backoff_s: float = 2.0,
        max_backoff_s: float = 60.0,
        timeout_s: float = 30.0,
        max_requests: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not 0 < rate <= MAX_RATE:
            raise ValueError(f"rate must be in (0, {MAX_RATE}] requests per second")
        if max_retries < 0 or backoff_s < 0 or max_consecutive_errors < 1:
            raise ValueError(
                "max_retries and backoff_s must not be negative, max_consecutive_errors positive"
            )
        self.base_url = base_url
        self.rate = rate
        self.max_retries = max_retries
        self.max_consecutive_errors = max_consecutive_errors
        self.consecutive_errors = 0
        self.backoff_s = backoff_s
        self.max_backoff_s = max_backoff_s
        self.max_requests = max_requests
        self.clock = clock
        self.sleep = sleep
        self.requests_sent = 0
        self.cache_hits = 0
        self._last_start: float | None = None
        self._http = httpx.Client(
            base_url=base_url, transport=transport, timeout=timeout_s, headers={"User-Agent": USER_AGENT}
        )
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.cache: dict[str, dict] = {}
        self.bad_cache_lines = 0
        self.ignored_cache_errors = 0
        self._needs_newline = False
        if self.cache_path is not None and self.cache_path.exists():
            self._load_cache()

    def _load_cache(self) -> None:
        assert self.cache_path is not None
        text = self.cache_path.read_text(encoding="utf-8")
        # a run killed mid-write leaves a line without its newline; the next record must not be glued onto it
        self._needs_newline = bool(text) and not text.endswith("\n")
        for line in text.splitlines():
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or set(record) != _OUTCOME_FIELDS:
                    raise ValueError("unexpected fields")
            except ValueError:
                # a line cut short by a killed run; the request is simply asked again
                self.bad_cache_lines += 1
                continue
            if not reusable(record):
                # e.g. cached 403 refusals; kept on disk, not reused
                self.ignored_cache_errors += 1
                continue
            self.cache[record["key"]] = record

    def _store(self, outcome: Outcome) -> None:
        record = outcome.record()
        self.cache[outcome.key] = record
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as handle:
                if self._needs_newline:
                    handle.write("\n")
                    self._needs_newline = False
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                handle.flush()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> InfiniGramClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _pace(self) -> None:
        if self._last_start is not None:
            wait = self._last_start + 1.0 / self.rate - self.clock()
            if wait > 0:
                self.sleep(wait)
        self._last_start = self.clock()

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        delay = self.backoff_s * 2 ** (attempt - 1)
        if retry_after is not None:
            delay = max(delay, retry_after)
        return min(delay, self.max_backoff_s)

    def _outcome(
        self,
        query: Query,
        *,
        attempts: int,
        status: int | None,
        error: str | None = None,
        transient: bool = False,
        body: dict | None = None,
    ) -> Outcome:
        body = body or {}
        count = None
        if error is None:
            count = body.get("count", body.get("cnt"))
        return Outcome(
            key=query.key,
            index=query.index,
            query=query.text,
            query_ids=list(query.ids) if query.ids is not None else None,
            count=count,
            approx=bool(body["approx"]) if "approx" in body else None,
            tokens=body.get("tokens"),
            token_ids=body.get("token_ids"),
            error=error,
            transient=transient,
            status=status,
            attempts=attempts,
            latency_ms=body.get("latency"),
            at=_now(),
        )

    def _parse(
        self, query: Query, response: httpx.Response, attempt: int
    ) -> tuple[Outcome | None, float | None, str]:
        """An outcome, or (None, retry-after, reason) when the request should be tried again."""
        status = response.status_code
        if status in (401, 403):
            # a refusal (a block after a burst): stop the run, do not retry, do not cache
            raise ServiceRefused(f"http {status}: {response.text[:200]}")
        if status == 429 or status >= 500:
            return None, _retry_after(response), f"http {status}: {response.text[:120]}"
        try:
            body = response.json()
        except ValueError:
            if status == 200:
                return None, None, "http 200 with a body that is not JSON"
            return (
                self._outcome(
                    query,
                    attempts=attempt,
                    status=status,
                    transient=True,
                    error=f"http {status}: {response.text[:200]}",
                ),
                None,
                "",
            )
        if not isinstance(body, dict):
            return (
                self._outcome(
                    query,
                    attempts=attempt,
                    status=status,
                    transient=True,
                    error=f"http {status}: response is not a JSON object",
                ),
                None,
                "",
            )
        if "error" in body:
            # the service's own message (HTTP 400 for a bad index or query type): cached, asking again is futile
            return (
                self._outcome(
                    query, attempts=attempt, status=status, body=body, error=f"http {status}: {body['error']}"
                ),
                None,
                "",
            )
        if status != 200:
            return (
                self._outcome(
                    query,
                    attempts=attempt,
                    status=status,
                    transient=True,
                    error=f"http {status}: {response.text[:200]}",
                ),
                None,
                "",
            )
        count = body.get("count", body.get("cnt"))
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            # not cached: a later run asks again rather than keeping a malformed answer forever
            return (
                self._outcome(
                    query,
                    attempts=attempt,
                    status=status,
                    transient=True,
                    error=f"malformed response, no count: {json.dumps(body)[:200]}",
                ),
                None,
                "",
            )
        return self._outcome(query, attempts=attempt, status=status, body=body), None, ""

    def count(self, query: Query) -> Outcome:
        """The count for one query, from the cache when it was asked before."""
        hit = self.cache.get(query.key)
        if hit is not None:
            self.cache_hits += 1
            return Outcome(**hit, cached=True)
        outcome = self._fetch(query)
        if reusable(outcome.record()):
            self._store(outcome)
        self.consecutive_errors = 0 if outcome.ok else self.consecutive_errors + 1
        if self.consecutive_errors >= self.max_consecutive_errors:
            raise ServiceRefused(f"{self.consecutive_errors} queries in a row failed; last: {outcome.error}")
        return outcome

    def _fetch(self, query: Query) -> Outcome:
        reason, status = "", None
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            if self.max_requests is not None and self.requests_sent >= self.max_requests:
                raise BudgetExceeded(f"request budget of {self.max_requests} reached")
            self._pace()
            self.requests_sent += 1
            retry_after = None
            try:
                response = self._http.post("", json=query.payload())
            except httpx.TransportError as exc:  # connect/read errors and timeouts
                status, reason = None, f"network {type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                outcome, retry_after, reason = self._parse(query, response, attempt)
                if outcome is not None:
                    return outcome
            if attempt < attempts:
                self.sleep(self._delay(attempt, retry_after))
        return self._outcome(
            query,
            attempts=attempts,
            status=status,
            transient=True,
            error=f"gave up after {attempts} attempts: {reason}",
        )


def letter_windows(length: int, w: int, stride: int = 1) -> list[tuple[int, int]]:
    """[start, end) letter windows of width w every `stride` letters; the last window always ends at `length`."""
    if w < 1 or stride < 1:
        raise ValueError("w and stride must be at least 1")
    if length < w:
        return []
    starts = list(range(0, length - w + 1, stride))
    if starts[-1] != length - w:
        starts.append(length - w)
    return [(start, start + w) for start in starts]


def surface(window: str, form: str) -> str:
    """The query string for a letter window. "text" gets the service's word-start marker; "newline" a line start."""
    if form == "text":
        return window
    if form == "newline":
        return "\n" + window
    raise ValueError(f"no string surface for form {form!r}")


def token_letter_spans(tokens: Sequence[str]) -> list[tuple[int, int]]:
    """[start, end) letter offsets of each token of a run of plain letters (no word marker, no byte tokens)."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for token in tokens:
        if not token or "▁" in token or token.startswith("<0x"):
            raise ValueError(f"token {token!r} is not plain letters")
        spans.append((pos, pos + len(token)))
        pos += len(token)
    return spans


def run_tokenisation(seq: str, outcome: Outcome) -> tuple[list[int], list[tuple[int, int]]]:
    """Token ids and letter spans of seq as a run of letters, from the service's answer to "\\n" + seq.

    The newline form is used because it is the only surface the service leaves without a word-start marker on
    the first letter, which is how a sequence's interior looks inside any longer run of text.
    """
    if not outcome.ok or outcome.tokens is None or outcome.token_ids is None:
        raise ValueError(f"no tokenisation: {outcome.error or 'tokens missing from the response'}")
    tokens, ids = list(outcome.tokens), list(outcome.token_ids)
    if len(tokens) != len(ids) or not tokens or tokens[0] != NEWLINE_TOKEN:
        raise ValueError(f"unexpected tokenisation of the newline form: {tokens[:3]}")
    tokens, ids = tokens[1:], ids[1:]
    spans = token_letter_spans(tokens)
    if "".join(tokens) != seq:
        raise ValueError("the tokens do not spell the sequence")
    return ids, spans


def interior_span(
    ids: Sequence[int],
    spans: Sequence[tuple[int, int]],
    start: int,
    end: int,
    *,
    margin: int = 1,
    min_tokens: int = 2,
) -> tuple[tuple[int, ...], int, int] | None:
    """The token ids lying wholly inside letters [start, end), leaving out `margin` tokens at each end of the run.

    Returns (ids, first letter, end letter) of the span, or None when fewer than min_tokens remain: one or two
    single-letter tokens are counted everywhere and say nothing about the sequence.
    """
    keep = [
        i for i, (a, b) in enumerate(spans) if margin <= i < len(spans) - margin and a >= start and b <= end
    ]
    if len(keep) < min_tokens:
        return None
    return tuple(ids[i] for i in keep), spans[keep[0]][0], spans[keep[-1]][1]


@dataclass
class WindowResult:
    """One letter window in one form. [q_start, q_end) are the letters the query really covers."""

    form: str
    w: int
    start: int
    end: int
    q_start: int
    q_end: int
    key: str | None
    count: int | None
    error: str | None
    skipped: str | None = None

    @property
    def hit(self) -> bool:
        return self.count is not None and self.count > 0


@dataclass
class SequenceSearch:
    """Everything asked about one sequence: the two whole-sequence counts and every window."""

    seq: str
    index: str
    full_text: Outcome
    full_newline: Outcome
    windows: list[WindowResult]
    tokenisation_error: str | None = None


def search_sequence(
    client: InfiniGramClient,
    index: str,
    seq: str,
    *,
    windows: Iterable[int] = WINDOWS,
    forms: Iterable[str] = FORMS,
    stride: int = 1,
    margin: int = 1,
    min_tokens: int = 2,
) -> SequenceSearch:
    """Count every window of seq in every form. Two whole-sequence requests come first; the newline one also
    supplies the tokenisation that the "ids" form slices."""
    if not seq or set(seq) - AA20:
        raise ValueError("sequence is empty or has letters outside the 20 amino acids")
    forms = list(forms)
    unknown = set(forms) - set(FORMS)
    if unknown:
        raise ValueError(f"unknown forms {sorted(unknown)}; known: {FORMS}")
    full_text = client.count(Query(index, text=seq))
    full_newline = client.count(Query(index, text="\n" + seq))
    run: tuple[list[int], list[tuple[int, int]]] | None = None
    tok_error = None
    if "ids" in forms:
        try:
            run = run_tokenisation(seq, full_newline)
        except ValueError as exc:
            tok_error = str(exc)
    results: list[WindowResult] = []
    for w in windows:
        for start, end in letter_windows(len(seq), w, stride):
            for form in forms:
                if form == "ids":
                    if run is None:
                        results.append(
                            WindowResult(
                                form,
                                w,
                                start,
                                end,
                                start,
                                end,
                                None,
                                None,
                                f"tokenisation failed: {tok_error}",
                            )
                        )
                        continue
                    span = interior_span(run[0], run[1], start, end, margin=margin, min_tokens=min_tokens)
                    if span is None:
                        results.append(
                            WindowResult(
                                form,
                                w,
                                start,
                                end,
                                start,
                                end,
                                None,
                                None,
                                None,
                                skipped=f"fewer than {min_tokens} interior tokens",
                            )
                        )
                        continue
                    query = Query(index, ids=span[0])
                    q_start, q_end = span[1], span[2]
                else:
                    query = Query(index, text=surface(seq[start:end], form))
                    q_start, q_end = start, end
                outcome = client.count(query)
                results.append(
                    WindowResult(form, w, start, end, q_start, q_end, query.key, outcome.count, outcome.error)
                )
    return SequenceSearch(seq, index, full_text, full_newline, results, tok_error)


def window_records(label: str, found: SequenceSearch) -> list[dict]:
    """One flat record per window, for a JSONL file."""
    return [{"id": label, **asdict(result)} for result in found.windows]


def sequence_record(label: str, found: SequenceSearch) -> dict:
    """The whole-sequence counts of one sequence. A count of None always comes with an error beside it."""
    tokens = found.full_newline.tokens
    return {
        "id": label,
        "length": len(found.seq),
        "index": found.index,
        "full_text_count": found.full_text.count,
        "full_text_error": found.full_text.error,
        "full_newline_count": found.full_newline.count,
        "full_newline_error": found.full_newline.error,
        "n_tokens": len(tokens) - 1 if tokens else None,
        "tokenisation_error": found.tokenisation_error,
    }


def longest_covered(intervals: Iterable[tuple[int, int]]) -> int:
    """Length of the longest stretch covered by the union of [start, end) intervals (touching ones join)."""
    best, cur_start, cur_end = 0, None, None
    for start, end in sorted(intervals):
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                best = max(best, cur_end - cur_start)
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        best = max(best, cur_end - cur_start)
    return best


def summarise(results: Iterable[WindowResult]) -> list[dict]:
    """Per (form, w): windows asked, errors, skips, fraction with a nonzero count, max and median count, and the
    longest stretch covered by matched windows. Errors and skips are excluded from the fraction, never zeros."""
    groups: dict[tuple[str, int], list[WindowResult]] = {}
    for result in results:
        groups.setdefault((result.form, result.w), []).append(result)
    rows = []
    for (form, w), group in sorted(groups.items()):
        counted = [r for r in group if r.error is None and r.skipped is None]
        counts = [r.count for r in counted if r.count is not None]
        hits = [r for r in counted if r.hit]
        rows.append(
            {
                "form": form,
                "w": w,
                "n_windows": len(group),
                "n_counted": len(counted),
                "n_error": sum(r.error is not None for r in group),
                "n_skipped": sum(r.skipped is not None for r in group),
                "n_nonzero": len(hits),
                "frac_nonzero": len(hits) / len(counted) if counted else None,
                "max_count": max(counts) if counts else None,
                "median_count": statistics.median(counts) if counts else None,
                "longest_covered": longest_covered((r.q_start, r.q_end) for r in hits),
            }
        )
    return rows
