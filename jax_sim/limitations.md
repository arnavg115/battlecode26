# bcjax limitations

Gaps between bcjax and the real Battlecode 2026 engine, and what is still untested. The README covers
how to use bcjax; this file is what to keep in mind before trusting results from it.

## What a policy can and can't do

- **At most `max_steps` steps per turn** (default 4). A Java bot can make as many calls as its
  cooldowns and bytecode allow. Most turns need 3 or fewer (turn, move, one cooldown action), but
  bots that pick up many piles or remove many traps in one turn need a larger `max_steps`, which
  slows every step (see Performance).
- **Squeak inbox is capped** at `inbox` messages per robot (default 16). When it is full, newer
  squeaks are dropped. The engine's queue is unbounded, so a robot surrounded by many squeaking
  teammates within 5 rounds can see a different inbox. Cats react to the *oldest* message, which
  dropping the newest preserves, unless more than `inbox` messages arrived within the 5-round window.
- **Missing calls:** `resign()`, `disintegrate()` and the persistent array (the engine never
  initialises it, so writing to it throws anyway).
- **No bytecode limit, no exceptions, no fog of war.** Policies see the whole `State`. Code that
  would be too slow, or that crashes a Java bot, has no equivalent here. If you train in bcjax, the
  resulting bot still has to fit in 17,500 bytecodes per turn in Java. `observe()` is fully
  observable; restrict it yourself if you want vision cones.
- **`step()` decides at round start.** Actions passed to `step()` are chosen before the round
  begins, so a robot can't react to what earlier robots did that round. Use `step_fn()` with an
  `action_fn` for real per-turn decisions; it's slower if the policy is a network.

## Simulation limits

- **Robot cap.** Each game has `max_robots` slots (default 64–128, including cats). When they're
  full, new rats silently fail to spawn.
- **Mixed-map batches cost the largest map's price.** A `Sim` built from several maps pads them all to
  the largest width × height, so a 30×30 game in a batch with a 60×60 map costs as much as a 60×60
  game. Maps not in the `Sim`'s list need a new `Sim` and a new compile.
- **Engine bugs are copied on purpose,** to match the engine exactly:
  - the carrying cooldown multiplier is `(int)1.5 == 1`, so carrying never slows you;
  - a baby rat that becomes a king still counts in `n_baby`, which raises rat build cost and
    affects the robots-alive tiebreak;
  - cats chase a kept target at the location where they first saw it.

  If the engine fixes any of these, bcjax has to be updated.
- **Stats not tracked:** damage suffered, accumulated points and indicator strings. None of them
  affect the outcome.
- **No replay output.** bcjax can't write `.bc26` files, so you can't watch its games in the client.

## Randomness

- The final coin-flip tiebreak uses JAX's RNG; the engine uses `Math.random()`, which can't be
  reproduced.
- The engine's cat RNG (`static Random(1092)`) carries on across matches in the same JVM. bcjax
  restarts it every game, so exact cat behaviour only matches the first match of an engine run.
- `nextInt(origin, bound)`'s rejection loop isn't modelled. It affects a cheese spawn offset with
  probability about 4e-9 per draw.
- `reset(key, randomize_rng=True)` gives varied games but deliberately stops matching the engine.

## How far the validation goes

What was checked against the Java engine (details in the README):

- **Idle bots on 7 maps, up to 1310 rounds.** Cats, cheese spawns, king starvation and the
  end-of-game result match exactly.
- **Fuzz bots on 5 maps.** About 59,000 robot-turns match field by field, plus team stats every round.
- **Multi-step fuzz bots on 2 maps.** About 20,500 robot-turns with up to 4 steps per turn, squeaks
  and shared-array writes match. Squeak delivery is only observable through cats, so rats' inbox
  contents and shared-array values are covered by unit tests, not engine comparison.

What has **not** been checked:

- **Late-game rules with active players.** The fuzz games ended between rounds 198 and 290, so
  these were never exercised against the engine: the round-1200 rat-king cap, the timeout at round
  2000 with the points / cheese / robots tiebreak, and the 100-round cat-trap window after a
  backstab.
- **Rare interactions.** Some actions succeeded only a handful of times across all fuzz games:
  6 bites, 5 trap triggers, 2 rat-king upgrades, 5 dirt placements. Rules that rarely fire, such
  as several traps triggering at once or a carrier dying while a carried rat lands on a trap, may
  still hide differences. Fuzz games against smarter opponents would cover more.
- **Most maps were never compared.** `maps/` has 74 maps; validation used only 7 (DefaultSmall,
  DefaultMedium, DefaultLarge, Hike, Excavation, Meow, FreeTheCheese). Maps with unusual layouts
  (dense dirt, lattices, many cats, very small boards) could hit rules the others didn't. All 74
  load without errors, but only the 7 above have been simulated.
- **The replay comparison has one blind spot.** Replays don't mark which record is a robot's own
  turn (throws and carries add extra records), so a robot-turn passes if it equals *any* of that
  robot's records in the round. That could hide a bug only if bcjax ended a turn in exactly the
  state of one of the robot's mid-turn records. Team totals and later rounds would still catch most
  of those cases.

## Performance and environment

- **Not faster than Java on CPU.** It does about 170–220 game-rounds/s on an M1 Pro with
  `max_steps=4` (about 600–700 with one action per turn), and batching doesn't help on CPU. Inside
  each game, robots take turns one after another, and under `vmap` every rule runs for every step.
- **GPU speed hasn't been measured.** `colab_benchmark.ipynb` exists to find out.
- **Slow compiles:** 50–100 s per map and batch size on CPU.
- **Java is needed for exact cats.** `BfsTable.java` builds the cat pathfinding table. Without
  Java, a JAX fallback breaks ties differently, so cats can pick different (equally short) paths
  and the exact-match tests fail.
- **Memory:** the cat pathfinding table is `2 × N²` bytes per map on the (padded) grid, about 26 MB
  for 60×60. Each map's table is shared by every game on that map, but a 20-map Sim holds 20 of them.
- **Tested setup:** only Python 3.9 with JAX 0.4.30 on macOS arm64 CPU. Vision-cone checks use
  float32 math, so results on other hardware should be confirmed with the test suite (the notebook
  does this).
