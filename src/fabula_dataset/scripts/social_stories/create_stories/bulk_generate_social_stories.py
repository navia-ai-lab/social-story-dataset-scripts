"""Bulk social story generation for very large runs (millions of stories).

Same stories as generate_social_stories (same prompt, perspective/opening choice, checks, retries
with feedback and output records), built for thousands of concurrent LLM calls:
  - learners are split into --shards by learner_id % shards; each shard runs in its own process
    with an asyncio loop keeping up to --concurrency calls in flight over one shared HTTP client
    (total in flight = shards x concurrency)
  - each shard appends to its own file, out-dir/shard-KKK-of-NNN.jsonl, with a log of rejections
    and errors next to it
  - finished stories are tracked in a bitmap (one bit per learner/scenario pair), so resuming a
    run of ~92M stories costs a few MB of memory. Re-running the same command resumes, and also
    retries stories that failed all attempts.
  - progress across all shards is printed every --report-every seconds

Only the Fanar gateway model is supported. The run's settings are saved in out-dir/run.json and
checked on resume: --shards, the learner and scenario ids and --third-person-share cannot change
for an existing out-dir. To spread a run over several machines, give every machine the same
--shards and a different --only-shards.

Example:
  python -m fabula_dataset.scripts.social_stories.create_stories.bulk_generate_social_stories \\
      output/SET-B-Learner-Profiles.jsonl --scenarios output/SET-B-Scenarios.jsonl \\
      --out-dir output/SET-B-stories --shards 8 --concurrency 500
"""

import argparse
import asyncio
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import resource
import signal
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TextIO

from openai import (
    APIConnectionError,
    AuthenticationError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from fabula_dataset.scripts.social_stories.create_scenarios.generate_scenarios import (
    drop_partial_last_line,
)
from fabula_dataset.scripts.social_stories.create_scenarios.types import Scenario
from fabula_dataset.scripts.social_stories.create_stories.generate_social_stories import (
    ATTEMPTS,
    DEFAULT_THIRD_PERSON_SHARE,
    SCENARIOS_PATH,
    Job,
    MultiStoryResponse,
    Story,
    StoryResponse,
    build_multi_prompt,
    load_learners,
    make_story,
    prepare,
    problems,
    rejection_feedback,
)
from fabula_dataset.types import LearnerRecord
from fabula_dataset.utils import load_jsonl
from fabula_dataset.wrapper import (
    FANAR_BASE_URL,
    FANAR_MODEL,
    acall_fanar_gateway,
    make_async_fanar_client,
)

DEFAULT_SHARDS = 8
DEFAULT_CONCURRENCY = 500
DEFAULT_TIMEOUT = 600
DEFAULT_REPORT_EVERY = 30
CONNECTIONS_PER_CLIENT = 50
DEFAULT_STORIES_PER_CALL = 5
# Transient API errors are retried with backoff without using up one of the ATTEMPTS (those are
# for bad or rejected stories), up to this many times per story.
MAX_API_RETRIES = 8
BACKOFF_BASE_SECONDS = 2
BACKOFF_MAX_SECONDS = 120
TRANSIENT_ERRORS = (APIConnectionError, RateLimitError, InternalServerError)  # incl. timeouts, 5xx
FATAL_ERRORS = (AuthenticationError, PermissionDeniedError, NotFoundError)  # bad key / model
MODEL_NAME = f"fanar-gemini ({FANAR_MODEL})"

# Shared counters, one row per shard: written by that shard's process, read by the parent.
FIELDS = [
    "to_go",  # stories this run will attempt
    "done_before",  # already in the shard file when the run started
    "ok",
    "failed",
    "calls",
    "call_seconds",
    "in_flight",
    "api_errors",
    "bad_responses",  # invalid JSON / schema, empty responses
    "answers",  # stories returned by the model and checked
    "rejected",  # failed the story checks (then retried with feedback)
    "finished",  # 1 when the shard process is done, -1 on a fatal error
]
F = {name: i for i, name in enumerate(FIELDS)}


class FatalAPIError(Exception):
    pass


# ----------------------------------------------------------------------------- shards


def shard_path(out_dir: Path, shard: int, shards: int, suffix: str) -> Path:
    return out_dir / f"shard-{shard:03d}-of-{shards:03d}.{suffix}"


def ids_digest(ids: list) -> str:
    return hashlib.sha1("\n".join(map(str, ids)).encode()).hexdigest()


# Stories are written by pydantic with id, learner_id, learner_name first, so resuming only needs
# a regex over the start of each line instead of parsing millions of JSON objects.
LINE_PREFIX_RE = re.compile(
    r'\{"id":"STORY-L(?P<lid>\d+)-(?P<sid>[^"]+)","learner_id":\d+,'
    r'"learner_name":"(?P<name>(?:[^"\\]|\\.)*)"'
)


class Done:
    """Bitmap of finished (learner, scenario) pairs for one shard."""

    def __init__(self, learner_ids: list[int], scenario_ids: list[str]):
        self.lidx = {lid: i for i, lid in enumerate(learner_ids)}
        self.sidx = {sid: j for j, sid in enumerate(scenario_ids)}
        self.m = len(scenario_ids)
        self.bits = bytearray((len(learner_ids) * self.m + 7) // 8)

    def _pos(self, i: int, j: int) -> int:
        return i * self.m + j

    def add(self, learner_id: int, scenario_id: str) -> bool:
        i, j = self.lidx.get(learner_id), self.sidx.get(scenario_id)
        if i is None or j is None:
            return False
        pos = self._pos(i, j)
        self.bits[pos >> 3] |= 1 << (pos & 7)
        return True

    def has(self, i: int, j: int) -> bool:
        pos = self._pos(i, j)
        return bool(self.bits[pos >> 3] & (1 << (pos & 7)))

    def count(self) -> int:
        return int.from_bytes(self.bits, "little").bit_count()


def read_done(path: Path, done: Done, names: dict[int, str]) -> None:
    """Mark stories already in a shard file. Exits if they belong to different learners."""
    if not path.exists():
        return
    drop_partial_last_line(path)
    foreign = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            m = LINE_PREFIX_RE.match(line)
            if m:
                lid, sid, name = int(m["lid"]), m["sid"], json.loads(f'"{m["name"]}"')
            else:  # unexpected layout: fall back to a full parse
                try:
                    row = json.loads(line)
                    lid, sid, name = row["learner_id"], row["scenario_id"], row["learner_name"]
                except (json.JSONDecodeError, KeyError):
                    continue
            if lid in names and names[lid] != name:
                sys.exit(
                    f"{path}: story for learner_id {lid} was written for {name!r}, but the "
                    f"learners file has {names[lid]!r}. Use the original learners file."
                )
            if not done.add(lid, sid):
                foreign += 1
    if foreign:
        print(f"{path.name}: ignoring {foreign} stories for learners/scenarios not in this run")


# ----------------------------------------------------------------------------- generation


@dataclass
class ShardConfig:
    shard: int
    shards: int
    learners_path: Path
    scenarios_path: Path
    out_dir: Path
    concurrency: int
    timeout: float
    third_person_share: float
    limit: int | None
    base_url: str
    shard_row: int
    stories_per_call: int = 1  # this shard's row in the shared stats array


class Stats:
    def __init__(self, array, shard_row: int):
        self.a, self.base = array, shard_row * len(FIELDS)

    def add(self, field: str, value: float = 1) -> None:
        self.a[self.base + F[field]] += value

    def set(self, field: str, value: float) -> None:
        self.a[self.base + F[field]] = value


async def agenerate(job: Job, client, stats: Stats, log: TextIO) -> Story | None:
    targets, voice, prompt = prepare(job)
    feedback = ""
    attempt = api_failures = 0
    while attempt < ATTEMPTS:
        start = time.monotonic()
        stats.add("in_flight")
        try:
            response = await acall_fanar_gateway(client, prompt + feedback, StoryResponse)
        except FATAL_ERRORS as e:
            raise FatalAPIError(f"{type(e).__name__}: {e}") from e
        except TRANSIENT_ERRORS as e:
            api_failures += 1
            stats.add("api_errors")
            log.write(f"{job.story_id} api error {api_failures}: {type(e).__name__}: {e}\n")
            if api_failures > MAX_API_RETRIES:
                return None
            wait = min(BACKOFF_BASE_SECONDS * 2 ** (api_failures - 1), BACKOFF_MAX_SECONDS)
            await asyncio.sleep(wait * random.uniform(0.5, 1.5))  # jitter spreads retries out
            continue
        except Exception as e:  # invalid JSON / schema, other 4xx
            attempt += 1
            stats.add("bad_responses")
            log.write(f"{job.story_id} attempt {attempt}: {type(e).__name__}: {str(e)[:300]}\n")
            continue
        finally:
            stats.add("in_flight", -1)
            stats.add("calls")
            stats.add("call_seconds", time.monotonic() - start)

        attempt += 1
        if not isinstance(response, StoryResponse):
            stats.add("bad_responses")
            continue
        stats.add("answers")
        issues = problems(response, targets, voice)
        if not issues:
            return make_story(job, response, targets, voice, MODEL_NAME, attempt)
        stats.add("rejected")
        log.write(f"{job.story_id} attempt {attempt} rejected: {'; '.join(issues)}\n")
        feedback = rejection_feedback(issues)
    return None


async def agenerate_group(
    jobs: list[Job], client, stats: Stats, log: TextIO
) -> list[Story | None]:
    """Several stories for one learner per call; returns one result per job, in order.

    Each story gets up to ATTEMPTS answers. After every call, stories that passed are kept and
    the rest are asked for again together in the next call, each with its own rejection reasons.
    """
    if len(jobs) == 1:
        return [await agenerate(jobs[0], client, stats, log)]

    prepared = [prepare(job) for job in jobs]  # (targets, voice, single-story prompt)
    targets = prepared[0][0]  # readability depends only on the learner
    results: list[Story | None] = [None] * len(jobs)
    attempts = [0] * len(jobs)
    issues: list[list[str]] = [[] for _ in jobs]
    api_failures = 0

    while pending := [
        i for i in range(len(jobs)) if results[i] is None and attempts[i] < ATTEMPTS
    ]:
        prompt = build_multi_prompt(
            jobs[0].profile,
            targets,
            [(jobs[i].scenario, prepared[i][1], issues[i]) for i in pending],
        )
        label = f"{jobs[pending[0]].story_id} (+{len(pending) - 1})"
        start = time.monotonic()
        stats.add("in_flight")
        try:
            response = await acall_fanar_gateway(client, prompt, MultiStoryResponse)
        except FATAL_ERRORS as e:
            raise FatalAPIError(f"{type(e).__name__}: {e}") from e
        except TRANSIENT_ERRORS as e:
            api_failures += 1
            stats.add("api_errors")
            log.write(f"{label} api error {api_failures}: {type(e).__name__}: {e}\n")
            if api_failures > MAX_API_RETRIES:
                break
            wait = min(BACKOFF_BASE_SECONDS * 2 ** (api_failures - 1), BACKOFF_MAX_SECONDS)
            await asyncio.sleep(wait * random.uniform(0.5, 1.5))
            continue
        except Exception as e:  # invalid JSON / schema: an attempt for every story in the call
            for i in pending:
                attempts[i] += 1
                issues[i] = []
            stats.add("bad_responses")
            log.write(f"{label} bad response: {type(e).__name__}: {str(e)[:300]}\n")
            continue
        finally:
            stats.add("in_flight", -1)
            stats.add("calls")
            stats.add("call_seconds", time.monotonic() - start)

        by_number = {s.situation: s for s in response.stories} if response else {}
        for number, i in enumerate(pending, start=1):
            attempts[i] += 1
            stats.add("answers")
            story = by_number.get(number)
            targets_i, voice_i, _ = prepared[i]
            if story is None:
                found = [f"The story for situation {number} was missing from the response."]
            else:
                found = problems(story, targets_i, voice_i)
            if found:
                issues[i] = found
                stats.add("rejected")
                log.write(f"{jobs[i].story_id} attempt {attempts[i]} rejected: {'; '.join(found)}\n")
            else:
                results[i] = make_story(
                    jobs[i], story, targets_i, voice_i, MODEL_NAME, attempts[i], len(pending)
                )
    return results


def raise_open_file_limit(needed: int) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < needed:
        new = needed if hard == resource.RLIM_INFINITY else min(needed, hard)
        resource.setrlimit(resource.RLIMIT_NOFILE, (new, hard))
        if new < needed:
            print(
                f"warning: open file limit is {new} (hard limit), below the {needed} needed for "
                "this concurrency; raise it with `ulimit -n` or lower --concurrency",
                file=sys.stderr,
            )


class ShardLocked(Exception):
    pass


def lock_shard(out_dir: Path, shard: int, shards: int) -> TextIO:
    """Hold an exclusive lock for this shard while it runs (two writers would duplicate stories).

    The lock is released automatically when the process exits, even if it is killed.
    """
    handle = shard_path(out_dir, shard, shards, "lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise ShardLocked(
            f"shard {shard} in {out_dir} is already being generated by another process"
        ) from None
    return handle


async def run_shard_async(cfg: ShardConfig, stats: Stats) -> None:
    lock = lock_shard(cfg.out_dir, cfg.shard, cfg.shards)  # noqa: F841  (held until exit)
    learners = [
        r for r in load_learners(cfg.learners_path) if r.learner_id % cfg.shards == cfg.shard
    ]
    learners.sort(key=lambda r: r.learner_id)
    scenarios = load_jsonl(cfg.scenarios_path, Scenario)
    done = Done([r.learner_id for r in learners], [s.id for s in scenarios])
    out_path = shard_path(cfg.out_dir, cfg.shard, cfg.shards, "jsonl")
    read_done(out_path, done, {r.learner_id: r.name for r in learners})

    done_before = done.count()
    to_go = len(learners) * len(scenarios) - done_before
    if cfg.limit is not None:
        to_go = min(to_go, cfg.limit)
    stats.set("done_before", done_before)
    stats.set("to_go", to_go)

    def jobs() -> Iterator[Job]:
        # Learner-major order; ids and voices are the same as in generate_social_stories.
        for i, profile in enumerate(learners):
            for j, scenario in enumerate(scenarios):
                if not done.has(i, j):
                    yield Job(profile, scenario, cfg.third_person_share)

    raise_open_file_limit(cfg.concurrency + 256)
    # httpx's connection pool scans all of its connections on every request, so one client with
    # thousands of connections burns CPU quadratically. Many small clients avoid that: each of
    # the `concurrency` workers below is tied to one client, so no pool ever has more requests
    # than connections.
    n_clients = -(-cfg.concurrency // CONNECTIONS_PER_CLIENT)
    clients = [
        make_async_fanar_client(CONNECTIONS_PER_CLIENT, cfg.timeout, cfg.base_url)
        for _ in range(n_clients)
    ]
    def groups(stream: Iterator[Job]) -> Iterator[list[Job]]:
        """Up to stories_per_call consecutive jobs of the same learner."""
        group: list[Job] = []
        for job in stream:
            if group and (
                len(group) == cfg.stories_per_call or job.learner_id != group[0].learner_id
            ):
                yield group
                group = []
            group.append(job)
        if group:
            yield group

    queue = groups(jobs() if cfg.limit is None else islice(jobs(), cfg.limit))
    fatal: list[BaseException] = []

    with (
        out_path.open("a", encoding="utf-8") as out,
        shard_path(cfg.out_dir, cfg.shard, cfg.shards, "log").open("a", encoding="utf-8") as log,
    ):

        async def worker(client) -> None:
            # next() on the shared generator is safe: the event loop is single-threaded.
            for group in queue:
                if fatal:
                    return
                try:
                    stories = await agenerate_group(group, client, stats, log)
                except FatalAPIError as e:
                    fatal.append(e)
                    return
                except Exception as e:  # a bug, not an API problem: log it and keep going
                    log.write(f"{group[0].story_id} unexpected {type(e).__name__}: {e}\n")
                    stories = [None] * len(group)
                for story in stories:
                    if story is None:
                        stats.add("failed")
                    else:
                        # Single-threaded event loop: lines never interleave.
                        out.write(story.model_dump_json() + "\n")
                        stats.add("ok")
                out.flush()

        # SIGINT (Ctrl-C reaches every process in the group) or SIGTERM (from the parent, or
        # kill/systemd): stop at once. Calls in flight are dropped; their stories were never
        # written, so the next run generates them.
        all_workers = asyncio.gather(
            *(worker(clients[w % n_clients]) for w in range(cfg.concurrency))
        )
        loop = asyncio.get_running_loop()
        stopped = False

        def stop() -> None:
            nonlocal stopped
            stopped = True
            all_workers.cancel()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop)
        try:
            await all_workers
        except asyncio.CancelledError:
            if not stopped:
                raise
        finally:
            stats.set("in_flight", 0)
            await asyncio.gather(*(c.close() for c in clients), return_exceptions=True)

    if fatal:
        raise fatal[0]


def run_shard(cfg: ShardConfig, array) -> None:
    """Entry point of a shard process."""
    stats = Stats(array, cfg.shard_row)
    try:
        asyncio.run(run_shard_async(cfg, stats))
    except KeyboardInterrupt:
        pass  # interrupted before the loop's handlers were installed; nothing to save yet
    except ShardLocked as e:
        print(f"shard {cfg.shard}: {e}", file=sys.stderr)
        stats.set("finished", -1)
        sys.exit(3)
    except FatalAPIError as e:
        print(f"shard {cfg.shard}: fatal API error, stopping: {e}", file=sys.stderr)
        stats.set("finished", -1)
        sys.exit(2)
    stats.set("finished", 1)


# ----------------------------------------------------------------------------- parent


def parse_shards(spec: str | None, shards: int) -> list[int]:
    if not spec:
        return list(range(shards))
    selected: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        selected.update(range(int(lo), int(hi or lo) + 1))
    if bad := [s for s in selected if not 0 <= s < shards]:
        raise ValueError(f"shard numbers must be 0-{shards - 1}, got {sorted(bad)}")
    return sorted(selected)


def check_manifest(out_dir: Path, manifest: dict) -> None:
    path = out_dir / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        keys = ["shards", "learner_ids_sha1", "scenario_ids_sha1", "third_person_share"]
        if diff := [k for k in keys if old.get(k) != manifest[k]]:
            sys.exit(
                f"{out_dir} was started with different settings ({', '.join(diff)}): "
                + "; ".join(f"{k}: {old.get(k)} -> {manifest[k]}" for k in diff)
                + ". Use the original settings or a new --out-dir."
            )
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2) + "\n")


def format_duration(seconds: float) -> str:
    if seconds == float("inf"):
        return "?"
    days, rest = divmod(int(seconds), 86400)
    hours, rest = divmod(rest, 3600)
    return (f"{days}d " if days else "") + f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"


def report(array, rows: list[int], started: float, last: dict) -> str:
    def total(field: str) -> float:
        return sum(array[r * len(FIELDS) + F[field]] for r in rows)

    ok, failed, to_go = total("ok"), total("failed"), total("to_go")
    calls, seconds = total("calls"), total("call_seconds")
    now = time.monotonic()
    rate = (ok - last.get("ok", 0)) / max(now - last.get("time", started), 1e-9)
    last.update(ok=ok, time=now)
    remaining = to_go - ok - failed
    eta = remaining / rate if rate > 0 else float("inf")
    return (
        f"[{format_duration(now - started)}] {int(ok):,} ok + {int(failed):,} failed "
        f"/ {int(to_go):,} ({(ok + failed) / max(to_go, 1):.1%}) | {rate:,.1f} stories/s | "
        f"in flight {int(total('in_flight')):,} | avg call {seconds / max(calls, 1):.1f}s | "
        f"rejected {total('rejected') / max(total('answers'), 1):.1%} of answers, "
        f"bad responses {int(total('bad_responses')):,}, api errors {int(total('api_errors')):,} "
        f"| ETA {format_duration(eta)}"
    )


def main():
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("learners", type=Path, help="Learner profiles JSONL (with learner_id)")
    parser.add_argument("--scenarios", type=Path, default=SCENARIOS_PATH)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--shards",
        type=int,
        default=DEFAULT_SHARDS,
        help=f"number of shards = processes on one machine (default: {DEFAULT_SHARDS}); "
        "fixed for the lifetime of an out-dir",
    )
    parser.add_argument(
        "--only-shards",
        help='run only these shards, e.g. "0-3" or "4,5,6,7" (to split a run across machines)',
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"LLM calls in flight per shard process (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"seconds before a single call is abandoned and retried (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--third-person-share", type=float, default=DEFAULT_THIRD_PERSON_SHARE
    )
    parser.add_argument(
        "--limit-per-shard",
        type=int,
        help="stop each shard after this many stories (for trial runs and ramp-up)",
    )
    parser.add_argument(
        "--stories-per-call",
        type=int,
        default=DEFAULT_STORIES_PER_CALL,
        help="stories for the same learner generated in one LLM call (default: "
        f"{DEFAULT_STORIES_PER_CALL}; 1 uses the single-story prompt). Can change between runs.",
    )
    parser.add_argument("--report-every", type=float, default=DEFAULT_REPORT_EVERY)
    parser.add_argument("--base-url", default=FANAR_BASE_URL, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.shards < 1 or args.concurrency < 1 or args.stories_per_call < 1:
        parser.error("--shards, --concurrency and --stories-per-call must be at least 1")
    if not 0 <= args.third_person_share <= 1:
        parser.error("--third-person-share must be between 0 and 1")
    try:
        selected = parse_shards(args.only_shards, args.shards)
    except ValueError as e:
        parser.error(str(e))

    learners: list[LearnerRecord] = load_learners(args.learners)
    scenarios = load_jsonl(args.scenarios, Scenario)
    check_manifest(
        args.out_dir,
        {
            "shards": args.shards,
            "learners": str(args.learners),
            "scenarios": str(args.scenarios),
            "learner_count": len(learners),
            "scenario_count": len(scenarios),
            "learner_ids_sha1": ids_digest(sorted(r.learner_id for r in learners)),
            "scenario_ids_sha1": ids_digest([s.id for s in scenarios]),
            "third_person_share": args.third_person_share,
            "model": MODEL_NAME,
        },
    )
    del learners, scenarios  # each shard process loads its own copy

    print(
        f"shards {selected} of {args.shards}, {args.concurrency} calls in flight each, "
        f"{args.stories_per_call} stories per call "
        f"(up to {len(selected) * args.concurrency:,} total) -> {args.out_dir}",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    array = ctx.Array("d", len(selected) * len(FIELDS), lock=False)
    processes = []
    for row, shard in enumerate(selected):
        cfg = ShardConfig(
            shard,
            args.shards,
            args.learners,
            args.scenarios,
            args.out_dir,
            args.concurrency,
            args.timeout,
            args.third_person_share,
            args.limit_per_shard,
            args.base_url,
            shard_row=row,
            stories_per_call=args.stories_per_call,
        )
        p = ctx.Process(target=run_shard, args=(cfg, array), name=f"shard-{shard}")
        p.start()
        processes.append(p)

    rows = list(range(len(selected)))
    started, last = time.monotonic(), {}
    stopping = False

    def request_stop(signum, frame) -> None:
        nonlocal stopping
        if not stopping:
            print(
                f"\n{signal.Signals(signum).name}: stopping shards (everything finished so far "
                "is saved; re-run the same command to continue)...",
                flush=True,
            )
        stopping = True
        for p in processes:  # Ctrl-C reaches them anyway; kill/systemd may only signal us
            if p.is_alive() and p.pid:
                os.kill(p.pid, signal.SIGTERM)

    # Installed explicitly: processes started in the background by a script ignore SIGINT.
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    while any(p.is_alive() for p in processes):
        deadline = time.monotonic() + args.report_every
        while time.monotonic() < deadline and any(p.is_alive() for p in processes):
            time.sleep(0.5)
        print(report(array, rows, started, last), flush=True)
    for p in processes:
        p.join()

    failed_shards = [s for s, p in zip(selected, processes) if p.exitcode not in (0, None)]
    print(report(array, rows, started, {}).replace("stories/s", "stories/s overall"))
    total_failed = int(sum(array[r * len(FIELDS) + F["failed"]] for r in rows))
    if failed_shards:
        sys.exit(f"shards {failed_shards} stopped with an error; see the messages above")
    if total_failed:
        print(f"{total_failed:,} stories failed all attempts; re-run the same command to retry them")


if __name__ == "__main__":
    main()
