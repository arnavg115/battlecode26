"""Compare bcjax against a Java-engine replay of idle-vs-idle bots (cats + economy only).

    ./gradlew headless -PteamA=idleplayer -PteamB=idleplayer \
        -PclassLocationA=$PWD/jax_sim/validation/classes -PclassLocationB=$PWD/jax_sim/validation/classes \
        -Pmaps=DefaultSmall -Preplay=jax_sim/validation/idle_DefaultSmall.bc26
    jax_sim/.venv/bin/python jax_sim/validation/compare_replay.py DefaultSmall jax_sim/validation/idle_DefaultSmall.bc26
"""
import gzip
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import jax.numpy as jnp
import numpy as np

from bcjax import constants as C
from bcjax.env import Sim
from bcjax.maps import load_map
from battlecode.schema.Action import Action
from battlecode.schema.CheeseSpawn import CheeseSpawn
from battlecode.schema.Event import Event
from battlecode.schema.GameWrapper import GameWrapper
from battlecode.schema.Round import Round


def read_replay(path):
    buf = gzip.open(path, "rb").read()
    gw = GameWrapper.GetRootAs(buf, 0)
    rounds = []
    for i in range(gw.EventsLength()):
        ev = gw.Events(i)
        if ev.EType() != Event.Round:
            continue
        r = Round()
        tab = ev.E()
        r.Init(tab.Bytes, tab.Pos)
        turns, spawns = {}, set()
        for j in range(r.TurnsLength()):
            t = r.Turns(j)
            turns[t.RobotId()] = (t.X(), t.Y(), t.Health(), int(C.FLAT_TO_DIR[t.Dir()]))
            for a in range(t.ActionsLength()):
                if t.ActionsType(a) == Action.CheeseSpawn:
                    tab = t.Actions(a)
                    cs = CheeseSpawn()
                    cs.Init(tab.Bytes, tab.Pos)
                    spawns.add(int(cs.Loc()))
        rounds.append((r.RoundId(), turns, spawns))
    return rounds


def main(map_name, replay):
    md = load_map(map_name)
    sim = Sim(md, max_robots=16)
    S = sim.reset(jax.random.PRNGKey(0))
    acts = jnp.zeros((sim.R, C.ACTION_SIZE), jnp.int32)
    rounds = read_replay(replay)
    T = len(rounds)

    def body(S, _):
        S = sim.step(sim.static, S, acts)
        return S, (S.x, S.y, S.hp, S.dir, S.alive, S.uid, S.round, S.winner, S.win_reason, S.cheese)

    S, (xs, ys, hps, dirs, alive, uids, rnd, win, reason, cheese) = jax.jit(
        lambda S: jax.lax.scan(body, S, None, length=T + 5))(S)
    xs, ys, hps, dirs, alive, uids = map(np.asarray, (xs, ys, hps, dirs, alive, uids))
    uid_to_mapid = {i: b.id for i, b in enumerate(md.bodies)}
    cats = [b.id for b in md.bodies if b.type == C.CAT]

    first_bad = {}
    matched = {c: 0 for c in cats}
    cheese = np.asarray(cheese)
    prev = np.asarray(md.cheese)
    spawn_bad = None
    for t, (rid, turns, spawns) in enumerate(rounds):
        ours_sp = set(np.nonzero(cheese[t] > prev)[0].tolist())
        prev = cheese[t]
        if ours_sp != spawns and spawn_bad is None:
            spawn_bad = (rid, sorted(ours_sp), sorted(spawns))
        for slot in range(sim.R):
            if not alive[t, slot]:
                continue
            mid = uid_to_mapid.get(int(uids[t, slot]))
            if mid not in turns:
                continue
            ex, ey, ehp, ed = turns[mid]
            ours = (int(xs[t, slot]), int(ys[t, slot]), int(hps[t, slot]), int(dirs[t, slot]))
            if ours != (ex, ey, ehp, ed):
                first_bad.setdefault(mid, (rid, ours, (ex, ey, ehp, ed)))
            elif mid in matched and mid not in first_bad:
                matched[mid] += 1
    end_round = int(np.asarray(rnd)[np.argmax(np.asarray(win) >= 0)]) if (np.asarray(win) >= 0).any() else None
    print(f"engine rounds: {rounds[-1][0]}   bcjax game ended at round: {end_round} "
          f"(reason {int(np.asarray(reason)[-1])})")
    for c in cats:
        print(f"cat {c}: matched (x, y, hp, dir) for {matched[c]} rounds"
              + (f"; first mismatch at round {first_bad[c][0]}: ours={first_bad[c][1]} engine={first_bad[c][2]}"
                 if c in first_bad else " (all rounds)"))
    others = {k: v for k, v in first_bad.items() if k not in cats}
    n_sp = sum(len(r[2]) for r in rounds)
    print(f"cheese spawns ({n_sp} tiles):", "all rounds match" if spawn_bad is None else f"first mismatch {spawn_bad}")
    print("kings:", "all rounds match" if not others else others)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
