# bcjax: Battlecode 2026 in JAX

A port of the Battlecode 2026 game rules (rats, rat kings, cats, cheese, dirt, traps, carrying and
throwing) to pure JAX functions. You can `jit` it, `vmap` it over thousands of games, and run it on a
GPU. It is meant for training learned policies (RL or self-play) against the real rules. It does
**not** run Java bots: a team's "player code" is a policy that outputs a short list of steps per
robot per turn (turns, moves, actions, squeaks, shared-array writes).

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

sim = Sim(load_map("DefaultSmall"), max_robots=64, max_steps=4)  # one Sim per map (static shapes)
reset = jax.jit(jax.vmap(lambda k: sim.reset(k, randomize_rng=True)))
step = jax.jit(jax.vmap(sim.step, in_axes=(None, 0, 0)))       # map data shared, games batched

S = reset(jax.random.split(jax.random.PRNGKey(0), 1024))       # 1024 games
def policy(S, key):                                            # per game -> int32[R, K, 3]
    ka, kb = jax.random.split(key)
    return P.combine(S, P.greedy_policy(sim, S, ka), P.random_policy(sim, S, kb))
for _ in range(100):
    acts = jax.vmap(policy)(S, jax.random.split(jax.random.PRNGKey(_), 1024))
    S = step(sim.static, S, acts)                              # one full round per call
print(S.winner, S.done)                                        # -1 while running, else 0 (A) / 1 (B)
```

`P.observe(sim, sim.static, S, team)` returns a full-information image (14 channels × H × W) plus
a small global vector. `bench.py` shows a whole `lax.scan` rollout under one `jit`.

### Different maps in one batch

Give `Sim` a list of maps and every game in a batch can play a different one. All maps share one
grid the size of the largest (smaller maps are padded with walls), so the batch compiles once:

```python
sim = Sim([load_map(m) for m in ["DefaultSmall", "Meow", "DefaultMedium"]], max_robots=64)
ids = np.arange(1024) % 3                       # map index of each game
st = sim.static_batch(ids)                      # per-game map data; cat BFS tables stay shared
reset = jax.jit(jax.vmap(lambda st, k: sim.reset(k, randomize_rng=True, st=st), in_axes=(sim.static_axes, 0)))
step = jax.jit(jax.vmap(sim.step, in_axes=(sim.static_axes, 0, 0)))
S = reset(st, jax.random.split(jax.random.PRNGKey(0), 1024))
S = step(st, S, acts)
```

Positions keep their real coordinates; tile arrays (`S.cheese`, `S.dirt`, ...) use the padded grid,
index `x + sim.W * y`. Inside `step_fn`'s `action_fn`, `sim.current_static` is the game's own map,
and `sim.mw` / `sim.mh` are its real width and height. To call other `Sim` methods yourself on a
multi-map Sim, wrap them in `with sim.bind(st):`. Every game pays for the largest map, so group maps of
similar size. Memory for the cat tables is `2 × N²` bytes per map on the padded grid (26 MB each at
60×60). `bench.py --map A,B,C` spreads games over several maps.

### Actions: step lists (`int32[R, K, 3]`, one row per robot slot; cats and dead slots are ignored)

Each robot gets up to `K = max_steps` steps per turn, run in order. Each step is `[op, arg, val]`:

| op | step | arg | val |
|---|---|---|---|
| 0 | none | | |
| 1 | attack (bite) | target | extra cheese to spend (damage + ceil(sqrt)) |
| 2 | pick up cheese | target | amount (0 = all) |
| 3 | transfer cheese to a king | target | amount (0 = all raw cheese) |
| 4 / 5 | place / remove dirt | target | |
| 6 / 7 | place rat / cat trap | target | |
| 8 | build rat (kings) | target | |
| 9 / 10 / 11 | carry / throw (facing direction) / drop rat | target (drop: adjacent tile) | |
| 12 | become rat king | | |
| 13 / 14 | remove rat / cat trap | target | |
| 15 | turn | direction 0–7 = `N, NE, E, SE, S, SW, W, NW` | |
| 16 | move | direction 0–7 | |
| 17 | squeak | | message content |
| 18 | write shared array (kings) | index 0–63 | value 0–1023 |

`target` is a tile in the 5×5 window around the robot, `(dy+2)*5 + (dx+2)` (12 = own tile),
measured from where the robot is *when that step runs*. Each step is checked with the engine's own
`canX` rules at that moment, and invalid steps do nothing, just like a caught
`GameActionException`. So anything a Java bot could do in one turn is expressible, as long as it fits
in K steps: for example pick up two piles and then bite, or act, then turn, then move without the
strafe penalty. Cooldowns still limit a robot to one move, one turn and one cooldown action per turn.

Squeaks follow `GameWorld.squeak`: one per robot per turn, delivered to ground robots within r²=16
that are teammates or cats. Each robot's inbox is `S.msg_*` (`[R, inbox]`: content, round, sender
location and uid), and messages expire after 5 rounds. Cats in attack mode turn toward the oldest
squeak, as in the engine. Team shared arrays are `S.shared[team]`.

`step()` takes actions chosen at the start of the round. `step_fn(static, S, action_fn)` instead
calls `action_fn(S, slot)` at each robot's own turn, so it sees everything that already happened that
round, like a real bot does.
It runs after the robot's begin-of-turn processing (cooldowns ticked, carried rats dropped), like
bot code in the engine. For scripted bots that remember things between turns, pass `mem=` (any
pytree, e.g. per-robot arrays). `action_fn(S, slot, mem)` then returns `(steps, mem)`, and the
memory is threaded through every turn. The engine's validity checks are exposed as pure
functions (`sim.can_attack`, `can_move`, `can_build`, `can_carry`, `can_place_trap`, …), so a
policy can dry-run "if `canX`, do X" logic on a copy of the state. The older 6-number format `[turn, move, type, target, order, cheese]`
(`order`: 0 = move then act, 1 = act then move) is still accepted and converted by
`bcjax.env.legacy_to_steps`.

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
* **Multi-step fuzz bots on 2 maps** (DefaultSmall, Meow). `validation/bots/stepfuzzplayer` takes
  1–4 steps per turn, including squeaks (about 4,000), shared-array writes and partial pickups and
  transfers. About 20,500 robot-turns match. Replaying the same log with squeaks removed breaks the
  match at round 120, so squeaks really steered the cats in these games.

* **Multi-map batches.** `compare_fuzz.py ... --pad DefaultLarge` replays a log through a two-map Sim
  (60×60 grid, batched map data). DefaultSmall, Meow (multi-step) and Hike still match exactly.

`pytest jax_sim/tests` runs both comparisons on the DefaultSmall fixtures, plus invariant tests and a
check that a mixed DefaultSmall/Meow batch plays each game exactly like a single-map Sim.

### Not modelled / differences

See [limitations.md](limitations.md) for the full list, including what validation hasn't covered.
In short:

* `resign()`, `disintegrate()` and the persistent array aren't in the action space. The engine
  never initialises the persistent array, so writing to it throws anyway.
* A robot's squeak inbox holds `inbox` messages (default 16). When it is full, new squeaks are
  dropped; the engine's queue is unbounded.
* At most `max_steps` steps per turn.
* There are no bytecode limits or exceptions: a policy can see the whole state. Use `observe` or
  build your own masked observation if you want the fog of war.
* A full robot table (`max_robots`) silently blocks new spawns. 64–128 slots are plenty for most games.
* The final coin-flip tiebreak uses JAX's RNG (the engine uses `Math.random()`). The engine also
  carries its static cat RNG across matches in one JVM, so exact cat matching only applies to the
  first game of an engine run. Use `reset(key, randomize_rng=True)` for varied training games.
* `nextInt(origin, bound)`'s rejection loop (probability ~4e-9 per draw) is not modelled.

## Performance

Measured on an Apple M1 Pro **CPU** (DefaultSmall, greedy vs random, ~64 robots per game,
`max_steps=4`): roughly 170–220 game-rounds/s whether 1 or 32 games are batched, so about 10 s per
2000-round game. That is not faster than the Java engine. The first compile takes 50–100 s.
Under `vmap` every rule is evaluated for every step, so cost grows with `max_steps`. Before
multi-step turns (one action per turn) the same setup ran at about 600–700 game-rounds/s.
Use the smallest `max_steps` your policy needs; the legacy format needs 3.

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

For the cats-and-economy check, use `idleplayer` and `compare_replay.py <map> <replay>`. For
multi-step turns and squeaks, use `stepfuzzplayer` with the same `compare_fuzz.py`.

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
