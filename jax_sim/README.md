# bcjax: Battlecode 2026 in JAX

A port of the Battlecode 2026 game rules (rats, rat kings, cats, cheese, dirt, traps, carrying and
throwing) to pure JAX functions. You can `jit` it, `vmap` it over thousands of games, and run it on a
GPU. It is meant for training learned policies (RL or self-play) against the real rules. It does
**not** run Java bots: a team's "player code" is a policy that outputs one small action vector per
robot per turn.

## Setup

```bash
/usr/bin/python3 -m venv jax_sim/.venv      # on Apple Silicon use an arm64 Python (not x86 Anaconda)
jax_sim/.venv/bin/pip install -r jax_sim/requirements.txt          # add jax[cuda12] for NVIDIA GPUs
```

Maps load straight from `maps/*.map26` using the repo's generated flatbuffer schema (`schema/python`).
Each map's cat pathing table is built once by `bcjax/BfsTable.java` (needs `java` on PATH) and
cached in `jax_sim/.cache/`.

## Quick start

```python
import jax, jax.numpy as jnp
from bcjax.env import Sim
from bcjax.maps import load_map
from bcjax import policies as P

sim = Sim(load_map("DefaultSmall"), max_robots=64)            # one Sim per map (static shapes)
reset = jax.jit(jax.vmap(lambda k: sim.reset(k, randomize_rng=True)))
step = jax.jit(jax.vmap(sim.step, in_axes=(None, 0, 0)))       # map data shared, games batched

S = reset(jax.random.split(jax.random.PRNGKey(0), 1024))       # 1024 games
def policy(S, key):                                            # per game -> int32[R, 6]
    ka, kb = jax.random.split(key)
    return P.combine(S, P.greedy_policy(sim, S, ka), P.random_policy(sim, S, kb))
for _ in range(100):
    acts = jax.vmap(policy)(S, jax.random.split(jax.random.PRNGKey(_), 1024))
    S = step(sim.static, S, acts)                              # one full round per call
print(S.winner, S.done)                                        # -1 while running, else 0 (A) / 1 (B)
```

`P.observe(sim, sim.static, S, team)` returns a full-information image (14 channels × H × W) plus
a small global vector. `bench.py` shows a whole `lax.scan` rollout under one `jit`.

### Action vector (`int32[R, 6]`, one row per robot slot; cats and dead slots are ignored)

| index | meaning |
|---|---|
| 0 `turn` | 0 = none, 1–8 = face direction `N, NE, E, SE, S, SW, W, NW` |
| 1 `move` | 0 = none, 1–8 = move in that direction |
| 2 `type` | 0 none, 1 attack (bite), 2 pick up cheese, 3 transfer cheese to king, 4 place dirt, 5 remove dirt, 6 place rat trap, 7 place cat trap, 8 build rat (kings), 9 carry rat, 10 throw (facing direction), 11 drop, 12 become rat king, 13 remove rat trap, 14 remove cat trap |
| 3 `target` | tile in the 5×5 window around the robot: `(dy+2)*5 + (dx+2)`; 12 = own tile |
| 4 `order` | 0 = move then act, 1 = act then move (the turn always happens first) |
| 5 `cheese` | attack: extra cheese to spend (bite damage + ceil(sqrt)); transfer: amount (0 = all) |

Each action is checked with the engine's own `canX` rules at the moment it runs. Invalid actions do
nothing, just like a caught `GameActionException`. The target is relative to the robot's position
*when the action runs*, so with `order=0` it is measured after the move. `step()` takes actions chosen
at the start of the round. `step_fn(static, S, action_fn)` instead calls `action_fn(S, slot)` at each
robot's own turn, so it sees everything that already happened that round, like a real bot does.

## How close is it to the real engine?

The turn structure follows `GameWorld.runRound`: robots act one at a time in spawn order, each doing
begin-of-turn (carry and throw handling, cooldowns), then the policy's actions, then end-of-turn (king
upkeep, cat AI). Rules were ported from `GameWorld`, `InternalRobot` and `RobotControllerImpl`,
engine quirks included: the cooldown multiplier for carrying is `(int)1.5 == 1`; a baby rat that
becomes a king still counts toward `n_baby`; cats chase a kept target at its old location; points
are truncated with `(int)` when breaking ties. Both `java.util.Random` streams are reproduced bit for
bit: the map-seeded one for cheese mines and the static `Random(1092)` for cat turns.

Checked against the Java engine (`validation/`):

* **Idle bots on 7 maps** (DefaultSmall/Medium/Large, Hike, Excavation, Meow, FreeTheCheese).
  Every cat's position, HP and facing, every cheese spawn, both kings, and the final round and
  reason match on every round (up to 1310 rounds each; this includes cat digging and pouncing).
* **Fuzz bots on 5 maps.** `validation/bots/fuzzplayer` takes random but plausible actions
  through the real `RobotController` API and logs them. Replaying the log in bcjax matches about
  59,000 robot-turns: position, HP, facing, carried cheese and all three cooldowns, plus team cheese,
  dirt, trap counts, transferred cheese and cat damage every round, and the winner and final round.
  The games include building, carrying and throwing, dirt, placing and triggering traps, bites,
  cheese pickup and transfer, and becoming a rat king.

`pytest jax_sim/tests` runs both comparisons on the DefaultSmall fixtures, plus invariant tests.

### Not modelled / differences

See [limitations.md](limitations.md) for the full list, including what validation hasn't covered.
In short:

* **Communication:** squeaks, the shared array, messages and `resign` are not in the action space.
  Cats therefore never turn toward squeaks (in the engine they do in attack mode).
* Partial cheese pickup (`pickUpCheese(loc, amount)`) is not supported; pickup takes all cheese on the tile.
* There are no bytecode limits or exceptions: a policy can see the whole state. Use `observe` or
  build your own masked observation if you want the fog of war.
* A full robot table (`max_robots`) silently blocks new spawns. 64–128 slots are plenty for most games.
* The final coin-flip tiebreak uses JAX's RNG (the engine uses `Math.random()`). The engine also
  carries its static cat RNG across matches in one JVM, so exact cat matching only applies to the
  first game of an engine run. Use `reset(key, randomize_rng=True)` for varied training games.
* `nextInt(origin, bound)`'s rejection loop (probability ~4e-9 per draw) is not modelled.

## Performance

Measured on an Apple M1 Pro **CPU** (DefaultSmall, greedy vs random, ~50 robots per game):
roughly 600–700 game-rounds/s whether 1 or 128 games are batched, so about 3 s per 2000-round
game. That is not faster than the Java engine. The first compile takes 50–100 s.

The design targets accelerators. Each round is a sequential loop over robots, but every step is one
fused set of array ops for the whole batch. So on a GPU the cost per round should stay roughly flat
as the batch grows into the thousands. **This has not been measured on a GPU yet.** Run
`jax_sim/bench.py --batch 256 1024 4096` on one before relying on it.

## Regenerating the validation data

```bash
./gradlew :engine:build -x test -x javadoc
javac -cp engine/build/libs/engine.jar -d jax_sim/validation/classes jax_sim/validation/bots/*/RobotPlayer.java
CL=$PWD/jax_sim/validation/classes
./gradlew headless -x :engine:build -x :example-bots:build -PteamA=fuzzplayer -PteamB=fuzzplayer \
  -PclassLocationA=$CL -PclassLocationB=$CL -Pmaps=Hike -Preplay=jax_sim/validation/fuzz_Hike.bc26 \
  -PoutputVerbose=true > jax_sim/validation/fuzz_Hike.log
jax_sim/.venv/bin/python jax_sim/validation/compare_fuzz.py Hike jax_sim/validation/fuzz_Hike.bc26 jax_sim/validation/fuzz_Hike.log
```

For the cats-and-economy check, use `idleplayer` and `compare_replay.py <map> <replay>`.

## Layout

```
bcjax/constants.py   game constants and action encoding
bcjax/maps.py        .map26 loader, cat BFS table (BfsTable.java, with a JAX fallback)
bcjax/jrandom.py     bit-exact java.util.Random
bcjax/env.py         State / Static pytrees and all the rules (Sim)
bcjax/policies.py    observe(), noop/random/greedy example policies
bench.py             batched throughput benchmark
validation/          idle/fuzz Java bots and engine-replay comparison scripts
tests/               pytest suite
```
