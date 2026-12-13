"""Training-only mixed trajectories. Keep unfiltered action logs offline for independent teacher replay."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

from catan_ai.engine import BACKEND
from catan_ai.experiments import source_files
from catan_ai.hybrid_serving import PRIMARY, RELEASES, make_hybrid
from catan_ai.local_checkpoint import CYTHON_PARAMETER_CHECKPOINT, select_parameter_checkpoint
from catan_ai.tiles_value import use_tiles_dtype
from scripts.artifact_guard import publish, sha256
from scripts.joint_field import healthy, reader, timed_driver
from scripts.openhex_build import verify
from scripts.trace_hash import float32_identity
from tools.openhex import arena, catanrl, client
from tools.openhex.fast_state_copy import fast_engine_type

SPEC = Path(__file__).resolve().parents[1] / "experiments/joint-172-mixed-capture.json"
VARIANT = "openhex-v2-tight-batch"
GREEDY = "plugin:tools.openhex.catanrl:make:" + VARIANT
HYBRID = "plugin:scripts.joint_mixed_capture:driver"
PRECISION = dict(tiles_dtype="float32", setup_dtype="float32", tiles_kernel="accelerate", setup_kernel="accelerate")
PLAN = dict(
    role="train-qualification-only",
    seeds=[15840000, 64],
    rotations=4,
    blocks=[["HGGG", 32], ["HHGG", 8], ["HGHG", 8], ["HHHG", 8], ["GGGG", 8]],
    hybrid="planner_hybrid_158k",
    greedy=VARIANT,
    max_actions=5000,
)


def schedule():
    if json.loads(SPEC.read_bytes()) != PLAN or PRIMARY != PLAN["hybrid"]:
        raise ValueError("changed pilot")
    patterns = [pattern for pattern, n in PLAN["blocks"] for _ in range(n)]
    return [(PLAN["seeds"][0] + i, r, pattern) for i, pattern in enumerate(patterns) for r in range(4)]


def driver(*, client, color, seed, arg):
    # Invert the arena participant seed for any slot on this non-wrapping block.
    game_id = f"arena-{seed // 16}-r{seed // 4 % 4}-{color}"
    history = reader(client, game_id, dice=True)

    def factory(derived_seed):
        select_parameter_checkpoint()
        with use_tiles_dtype("float32"):
            bot = make_hybrid(PRIMARY, random.Random(derived_seed), lambda: history()[1])
        if bot.load_error or bot.joint_sha256 != RELEASES[PRIMARY][1] or float32_identity(bot) != PRECISION:
            raise ValueError("wrong hybrid runtime")
        return bot

    seat = timed_driver(client, color, seed, game_id, factory)
    seat.bridge.policy_for(game_id)
    return seat


class TypedTable(client.LocalTable):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.engine = fast_engine_type()(rng=self.engine.rng)


def validate(row, specs, rotation):
    expected = arena.seat_assignment(specs, rotation)
    if (
        not healthy(row)
        or row["seats"] != expected
        or row["rotation"] != rotation
        or row["winner_spec"] != expected[row["winner_position"]]
    ):
        raise ValueError("unhealthy or mismatched game")
    plugins = row["plugin_diagnostics"]
    if set(plugins) != {str(i) for i, p in enumerate(expected) if p == GREEDY}:
        raise ValueError("missing Greedy diagnostics")
    for x in plugins.values():
        if any(x[k] for k in ("errors", "native_fallbacks", "replay_mismatches")) or x["actions"] < 1:
            raise ValueError("Greedy fallback or drift")
    for i, p in enumerate(expected):
        if p == HYBRID and not any("candidate_ms" in x for x in row["diagnostics"][i]):
            raise ValueError("missing hybrid decisions")


def replay(row, log):
    table = client.LocalTable(row["seed"])
    if len(log) != row["actions"] or table.colors != row["turn_order"]:
        raise ValueError("wrong action count or turn order")
    ends = []
    for i, (color, action) in enumerate(log):
        if action["type"] == "endTurn":
            ends.append((i, table.colors.index(color)))
        if not table.submit(color, action)["success"]:
            raise ValueError("reference rejection")
    digest = hashlib.sha256(json.dumps(table.log, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (
        not ends
        or not table.state.winner
        or table.state.winner.value != table.colors[row["winner_position"]]
        or digest != row["action_trace_sha256"]
        or table.state.turn_number != row["turns"]
    ):
        raise ValueError("reference trace mismatch")
    return ends


def write(path, data):
    publish(path, lambda p: p.write_text(json.dumps(data, allow_nan=False, separators=(",", ":"))))
    return sha256(path)


def capture(job):
    folder, seed, rotation, pattern, identity = job
    specs = [HYBRID if k == "H" else GREEDY for k in pattern]
    log = []

    def save(table):
        log.extend((r["color"], r["action"]) for r in table.log)

    # The stock arena imports LocalTable inside play_game. Scope the override
    # to one single-threaded child and restore it before reference replay.
    runtime = catanrl.runtime(VARIANT)
    if runtime.identity != identity:
        raise ValueError("wrong Greedy runtime")
    with patch.object(client, "LocalTable", TypedTable):
        row, _ = arena.play_game(seed, rotation, specs, PLAN["max_actions"], capture_replay=save)
    validate(row, specs, rotation)
    if row["seed"] != seed or runtime is not catanrl.runtime(VARIANT):
        raise ValueError("worker changed")
    ends = replay(row, log)
    path = folder / f"{seed}-{rotation}.json"
    digest = write(
        path, dict(pattern=pattern, game=row, log=log, ends=ends, precision=PRECISION if "H" in pattern else None)
    )
    return path.name, digest, len(ends), path.stat().st_size


def run(folder, workers):
    start = time.monotonic()
    entries = schedule()
    rev = arena.source_revision()
    select_parameter_checkpoint()
    flags = {
        k: os.getenv(k)
        for k in (
            "CATAN_TILES_ACCEL",
            "VECLIB_MAXIMUM_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
    }
    if (
        BACKEND != "cython"
        or rev["dirty"]
        or workers < 1
        or set(flags.values()) != {"1"}
        or os.getenv("PYTHONHASHSEED") != "0"
        or Path(os.environ["CATAN_PARAMETER_MODEL"]).resolve() != CYTHON_PARAMETER_CHECKPOINT.resolve()
    ):
        raise ValueError("requires clean Cython and single-thread Accelerate")

    def identity():
        return dict(
            plan=PLAN,
            source=arena.source_revision(),
            workers=workers,
            backend=BACKEND,
            declaration=sha256(SPEC),
            flags=flags,
            precision=PRECISION,
            release=RELEASES[PRIMARY],
            parameters=sha256(CYTHON_PARAMETER_CHECKPOINT),
            files=source_files(),
            openhex=verify(),
            greedy=catanrl.identity(catanrl.ROOT / "runs/external/catanrl", VARIANT),
        )

    meta = identity()
    if meta["source"] != rev:
        raise ValueError("source changed")
    folder.mkdir(mode=0o700)
    pin = write(folder / "start.json", meta)
    files = {}
    ends = size = 0
    jobs = [(folder, *entry, meta["greedy"]) for entry in entries]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for (seed, r, _), (name, digest, n, b) in zip(entries, pool.map(capture, jobs), strict=True):
            if name != f"{seed}-{r}.json" or name in files:
                raise ValueError("wrong rotation")
            files[name] = digest
            ends += n
            size += b
            print(len(files), ends, size, time.monotonic() - start, flush=True)
    if (
        len(files) != 256
        or meta != identity()
        or sha256(folder / "start.json") != pin
        or any(sha256(folder / k) != v for k, v in files.items())
    ):
        raise ValueError("incomplete or changed run")
    print(
        write(
            folder / "DONE.json",
            dict(start=pin, files=files, ends=ends, bytes=size, truncated=0, elapsed=time.monotonic() - start),
        )
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
