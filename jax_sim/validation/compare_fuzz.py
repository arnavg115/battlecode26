"""Replay a fuzzplayer engine match through bcjax and compare every robot after every turn.

    CL=$PWD/jax_sim/validation/classes
    ./gradlew headless -PteamA=fuzzplayer -PteamB=fuzzplayer -PclassLocationA=$CL -PclassLocationB=$CL \
        -Pmaps=DefaultSmall -Preplay=jax_sim/validation/fuzz_DefaultSmall.bc26 -PoutputVerbose=true \
        > jax_sim/validation/fuzz_DefaultSmall.log
    jax_sim/.venv/bin/python jax_sim/validation/compare_fuzz.py DefaultSmall \
        jax_sim/validation/fuzz_DefaultSmall.bc26 jax_sim/validation/fuzz_DefaultSmall.log
"""
import gzip
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import jax.numpy as jnp
import numpy as np

from bcjax import constants as C
from bcjax.env import Sim, legacy_to_steps
from bcjax.maps import load_map
from battlecode.schema.Action import Action
from battlecode.schema.Event import Event
from battlecode.schema.GameWrapper import GameWrapper
from battlecode.schema.Round import Round
from battlecode.schema.SpawnAction import SpawnAction

FIELDS = ("x", "y", "hp", "dir", "rcheese", "cd_move", "cd_act", "cd_turn")


def read_replay(path):
    gw = GameWrapper.GetRootAs(gzip.open(path, "rb").read(), 0)
    rounds, spawned, team_stats = [], [], []
    for i in range(gw.EventsLength()):
        ev = gw.Events(i)
        if ev.EType() != Event.Round:
            continue
        r = Round()
        tab = ev.E()
        r.Init(tab.Bytes, tab.Pos)
        turns = []  # every record in order; carriers/throwers also emit records for the robot they move
        for j in range(r.TurnsLength()):
            t = r.Turns(j)
            rec = (t.X(), t.Y(), t.Health(), int(C.FLAT_TO_DIR[t.Dir()]), t.Cheese(), t.MoveCooldown(),
                   t.ActionCooldown(), t.TurningCooldown())
            turns.append((t.RobotId(), rec))
            for a in range(t.ActionsLength()):
                if t.ActionsType(a) == Action.SpawnAction:
                    sa = SpawnAction()
                    u = t.Actions(a)
                    sa.Init(u.Bytes, u.Pos)
                    spawned.append(int(sa.Id()))
        # TeamAliveRatKings actually holds kings + 10 * team cheese (GameWorld.processEndOfRound)
        stats = {r.TeamIds(j): (r.TeamAliveBabyRats(j), r.TeamAliveRatKings(j), r.TeamDirtAmounts(j),
                                r.TeamRatTrapCount(j), r.TeamCatTrapCount(j), r.TeamCheeseTransferred(j),
                                r.TeamCatDamage(j))
                 for j in range(r.TeamIdsLength())}
        rounds.append((r.RoundId(), turns))
        team_stats.append(stats)
    return rounds, spawned, team_stats


def parse_log(log):
    """{(round, engine id): [[op, arg, val], ...]} from any of the three bot log formats:
    ACT (fuzzplayer, legacy 6-vector), STEPS (stepfuzzplayer, one line per turn),
    STEP (rushlog, one line per call, in call order)."""
    act_pat = re.compile(r"ACT (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)")
    steps_pat = re.compile(r"STEPS (\d+) (\d+)((?: -?\d+ -?\d+ -?\d+)+)")
    step_pat = re.compile(r"STEP (\d+) (\d+) (-?\d+) (-?\d+) (-?\d+)")
    out = {}
    for line in open(log):
        m = act_pat.search(line)
        if m:
            rnd, eid, *a = map(int, m.groups())
            out[(rnd, eid)] = [list(r) for r in np.asarray(legacy_to_steps(np.array(a), 3)).tolist()]
            continue
        m = steps_pat.search(line)
        if m:
            vals = list(map(int, m.group(3).split()))
            out[(int(m.group(1)), int(m.group(2)))] = [vals[i:i + 3] for i in range(0, len(vals), 3)]
            continue
        m = step_pat.search(line)
        if m:
            rnd, eid, op, arg, val = map(int, m.groups())
            out.setdefault((rnd, eid), []).append([op, arg, val])
    return out


def main(map_name, replay, log, pad=None):
    """pad: another map name; plays through a two-map Sim (grid padded to the larger map, batched
    Static) to check that multi-map batching changes nothing."""
    md = load_map(map_name)
    rounds, spawned, team_stats = read_replay(replay)
    # engine id -> bcjax uid: initial bodies in id order, then spawns in replay order
    eid_to_uid = {b.id: i for i, b in enumerate(md.bodies)}
    for e in spawned:
        eid_to_uid.setdefault(e, len(eid_to_uid))
    uid_to_eid = {u: e for e, u in eid_to_uid.items()}
    T = len(rounds)
    turns_log = parse_log(log)
    K = max([4] + [len(v) for v in turns_log.values()])  # enough steps for the longest logged turn
    A = np.zeros((T + 2, len(eid_to_uid) + 1, K, C.STEP_SIZE), np.int32)
    n_act = 0
    for (rnd, eid), steps in turns_log.items():
        if eid in eid_to_uid and rnd <= T:
            A[rnd, eid_to_uid[eid], :len(steps)] = steps
            n_act += 1
    ops = Counter(int(t) for t in A[..., C.S_OP].ravel() if t)
    print(f"{n_act} logged turns over {T} rounds; ops used: {dict(sorted(ops.items()))}")

    # a big inbox so a full queue can't hide a squeak mismatch (the engine's queue is unbounded)
    sim = Sim([md] + ([load_map(pad)] if pad else []), max_robots=128, max_steps=K, inbox=256)
    if pad:
        print(f"multi-map Sim: grid {sim.W}x{sim.H} for a {md.width}x{md.height} map")
    st = sim.static_batch([0])
    S = jax.vmap(lambda st_: sim.reset(jax.random.PRNGKey(0), st=st_), in_axes=(sim.static_axes,))(st)
    Aj = jnp.asarray(A)

    def body1(st, S):
        S, snaps = sim.step_fn(st, S, lambda S_, k: Aj[S_.round, jnp.clip(S_.uid[k], 0, Aj.shape[1] - 1)],
                               snapshot=True)
        stats = jnp.stack([S.n_baby[:2], S.n_king[:2] + 10 * S.gcheese[:2], S.dirt_count[:2], S.trap_count[:2, 0],
                           S.trap_count[:2, 1], S.transferred[:2], S.cat_damage[:2]], axis=1)
        return S, (snaps, stats, S.winner, S.round)

    def body(S, _):
        S, out = jax.vmap(body1, in_axes=(sim.static_axes, 0))(st, S)
        return S, out

    S, (snaps, stats, win, rnd) = jax.jit(lambda S: jax.lax.scan(body, S, None, length=T))(S)
    snaps = {k: np.asarray(v)[:, 0] for k, v in snaps.items()}
    stats = np.asarray(stats)[:, 0]
    win, rnd = np.asarray(win)[:, 0], np.asarray(rnd)[:, 0]

    checked, first_bad = 0, None
    for t, (rid, turns) in enumerate(rounds):
        # The replay is a flat list of endTurn snapshots: besides each robot's own end of turn, a thrower
        # writes one for itself mid-throw and one for the thrown rat, and a carrier writes one for the rat
        # it carries.  A robot-turn passes if bcjax's after-turn state equals one of that robot's records.
        recs = {}
        for eid, rec in turns:
            recs.setdefault(eid, []).append(rec)
        for slot in range(sim.R):
            u = int(snaps["uid"][t, slot])
            eid = uid_to_eid.get(u)
            if u < 0 or eid not in recs:
                continue
            ours = tuple(int(snaps[f][t, slot]) for f in FIELDS)
            if ours[2] <= 0:  # died during its own turn; the engine wrote its record before destroying it
                continue
            checked += 1
            if ours not in recs[eid] and first_bad is None:
                first_bad = (rid, eid, dict(zip(FIELDS, ours)), [dict(zip(FIELDS, r)) for r in recs[eid]])
        # team stats: engine A has team id 1, B has 2
        eng_stats = [team_stats[t].get(1), team_stats[t].get(2)]
        for tm in (0, 1):
            if eng_stats[tm] is not None and tuple(int(v) for v in stats[t, tm]) != tuple(eng_stats[tm]) \
                    and first_bad is None:
                first_bad = (rid, f"team {'AB'[tm]} (babies, kings+10*cheese, dirt, rat traps, cat traps, transferred, cat dmg)",
                             tuple(int(v) for v in stats[t, tm]), eng_stats[tm])
    win = np.asarray(win)
    end = int(np.asarray(rnd)[np.argmax(win >= 0)]) if (win >= 0).any() else None
    print(f"engine game length {rounds[-1][0]}, bcjax ended at {end} winner {'AB'[int(win[-1])] if end else None}")
    print(f"compared {checked} robot-turns field by field ({', '.join(FIELDS)}) plus team stats each round")
    print("ALL MATCH" if first_bad is None else f"first mismatch at round {first_bad[0]} robot {first_bad[1]}:\n"
          f"  bcjax : {first_bad[2]}\n  engine: {first_bad[3]}")


if __name__ == "__main__":
    args = sys.argv[1:]
    pad = None
    if "--pad" in args:
        i = args.index("--pad")
        pad = args[i + 1]
        del args[i:i + 2]
    main(*args[:3], pad=pad)
