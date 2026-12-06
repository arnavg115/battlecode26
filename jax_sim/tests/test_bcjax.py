import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)

from bcjax import constants as C  # noqa: E402
from bcjax import jrandom as J  # noqa: E402
from bcjax import policies as P  # noqa: E402
from bcjax.env import Sim  # noqa: E402
from bcjax.maps import load_map  # noqa: E402


def test_java_random_matches_java():
    # expected values printed by real java.util.Random
    s = jnp.asarray(J.seed_limbs(1092))
    out = []
    for _ in range(20):
        s, v = J.next_int_bound_pow2(s, 8)
        out.append(int(v))
    assert out == [5, 4, 3, 3, 3, 3, 6, 6, 6, 3, 1, 0, 0, 3, 6, 6, 1, 4, 3, 7]
    s = jnp.asarray(J.seed_limbs(158))
    got = []
    for _ in range(3):
        s, f = J.next_float_bits(s)
        s, g = J.next_float_bits(s)
        s, n = J.next_int_range(s, -4, 5)
        got.append((int(int(f) < 0.3 * 2 ** 24), int(g), int(n)))
    assert got == [(0, 13105083, -4), (1, 3650100, 4), (0, 8517490, -1)]
    s = J.seed_limbs_jax(jnp.int32(-5))
    s, a = J.next_int_bound_pow2(s, 8)
    s, b = J.next_int_bound_pow2(s, 8)
    assert (int(a), int(b)) == (2, 2)


@pytest.fixture(scope="module")
def played():
    sim = Sim(load_map("DefaultSmall"), max_robots=48)

    def body(S, _):
        key, ka, kb = jax.random.split(S.key, 3)
        S = S._replace(key=key)
        acts = P.combine(S, P.greedy_policy(sim, S, ka), P.random_policy(sim, S, kb))
        return sim.step(sim.static, S, acts), None

    S = sim.reset(jax.random.PRNGKey(3), randomize_rng=True)
    S, _ = jax.jit(lambda S: jax.lax.scan(body, S, None, length=150))(S)
    return sim, jax.tree_util.tree_map(np.asarray, S)


def test_grid_consistency(played):
    sim, S = played
    expect = np.full(sim.N, -1)
    expect_fly = np.full(sim.N, -1)
    FDX, FDY, FM = map(np.asarray, (sim.FDX, sim.FDY, sim.FM))
    for k in range(sim.R):
        if not S.alive[k] or S.carried_by[k] >= 0:
            continue
        if S.throw_dir[k] >= 0:
            expect_fly[S.x[k] + sim.W * S.y[k]] = k
            continue
        t, c = S.rtype[k], S.chir[k]
        for dx, dy, m in zip(FDX[t, c], FDY[t, c], FM[t, c]):
            if m:
                expect[S.x[k] + dx + sim.W * (S.y[k] + dy)] = k
    assert (S.grid == expect).all()
    assert (S.fly == expect_fly).all()


def test_counts_and_links(played):
    sim, S = played
    for tm in (0, 1):
        kings = (S.alive & (S.team == tm) & (S.rtype == C.KING)).sum()
        assert S.n_king[tm] == kings
    assert S.num_cats == (S.alive & (S.rtype == C.CAT)).sum()
    for k in range(sim.R):
        if S.alive[k] and S.carrying[k] >= 0:
            c = S.carrying[k]
            assert S.alive[c] and S.carried_by[c] == k and (S.x[c], S.y[c]) == (S.x[k], S.y[k])
    assert (S.hp[S.alive] > 0).all()
    assert S.round == 150 and (S.gcheese[:2] >= 0).all()
    # greedy team actually played: built rats and banked cheese
    assert S.transferred[0] > 0 and S.n_baby[0] > 0


def test_observe_shapes(played):
    sim, S = played
    img, vec = P.observe(sim, sim.static, jax.tree_util.tree_map(jnp.asarray, S), 0)
    assert img.shape == (len(P.OBS_CHANNELS), sim.H, sim.W) and vec.shape == (8,)
    assert np.isfinite(np.asarray(img)).all()


def _run(script, *args):
    out = subprocess.run([sys.executable, os.path.join(ROOT, "validation", script), *args], cwd=REPO,
                         capture_output=True, text=True, timeout=1800)
    assert out.returncode == 0, out.stderr
    return out.stdout


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "validation", "idle_DefaultSmall.bc26")),
                    reason="engine replay fixture missing")
def test_matches_engine_idle_replay():
    out = _run("compare_replay.py", "DefaultSmall", "jax_sim/validation/idle_DefaultSmall.bc26")
    assert "mismatch" not in out, out
    assert "kings: all rounds match" in out and "cheese spawns" in out


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "validation", "fuzz_DefaultSmall.log")),
                    reason="engine fuzz fixture missing")
def test_matches_engine_fuzz_replay():
    out = _run("compare_fuzz.py", "DefaultSmall", "jax_sim/validation/fuzz_DefaultSmall.bc26",
               "jax_sim/validation/fuzz_DefaultSmall.log")
    assert "ALL MATCH" in out, out


def _steps(sim, rows):
    """{slot: [[op, arg, val], ...]} -> int32[R, K, 3]."""
    a = np.zeros((sim.R, sim.K, 3), np.int32)
    for slot, steps in rows.items():
        a[slot, :len(steps)] = steps
    return jnp.asarray(a)


def test_multi_action_squeaks_shared_array():
    sim = Sim(load_map("DefaultSmall"), max_robots=16, max_steps=4, inbox=4)
    step = jax.jit(sim.step)
    S = sim.reset(jax.random.PRNGKey(0))
    king = int(np.nonzero(np.asarray((S.rtype == C.KING) & (S.team == C.TEAM_A)))[0][0])
    kx, ky = int(S.x[king]), int(S.y[king])
    # round 1: the king builds a rat two tiles east and writes two shared-array slots in one turn
    S = step(sim.static, S, _steps(sim, {king: [[C.ACT_BUILD_RAT, 14, 0], [C.OP_WRITE_SHARED, 3, 77],
                                                [C.OP_WRITE_SHARED, 5, 1023], [C.OP_WRITE_SHARED, 6, 1024]]}))
    assert list(np.asarray(S.shared[0, [3, 5, 6]])) == [77, 1023, 0]  # 1024 is out of range
    baby = int(np.nonzero(np.asarray(S.alive & (S.rtype == C.BABY)))[0][0])
    assert (int(S.x[baby]), int(S.y[baby])) == (kx + 2, ky)
    # round 2: the baby picks up 10 of the 30 cheese on its tile, then the rest, then squeaks twice
    S = S._replace(cheese=S.cheese.at[sim.idx(S.x[baby], S.y[baby])].set(30))
    S = step(sim.static, S, _steps(sim, {baby: [[C.ACT_PICKUP, C.TARGET_SELF, 10], [C.ACT_PICKUP, C.TARGET_SELF, 0],
                                                [C.OP_SQUEAK, 0, 42], [C.OP_SQUEAK, 0, 43]]}))
    assert int(S.rcheese[baby]) == 30 and int(S.cheese[sim.idx(S.x[baby], S.y[baby])]) == 0
    inbox = np.asarray(S.msg_valid[king])
    assert inbox.sum() == 1  # second squeak in the same turn is rejected
    j = int(np.argmax(inbox))
    assert int(S.msg_val[king, j]) == 42 and (int(S.msg_x[king, j]), int(S.msg_y[king, j])) == (kx + 2, ky)
    assert not np.asarray(S.msg_valid[baby]).any()  # no message to self
    # messages expire after MESSAGE_ROUND_DURATION rounds
    idle = _steps(sim, {})
    for _ in range(C.MESSAGE_ROUND_DURATION - 1):
        S = step(sim.static, S, idle)
    assert np.asarray(S.msg_valid[king]).sum() == 1
    S = step(sim.static, S, idle)
    assert np.asarray(S.msg_valid[king]).sum() == 0


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "validation", "stepfuzz_DefaultSmall.log")),
                    reason="engine step-fuzz fixture missing")
def test_matches_engine_stepfuzz_replay():
    out = _run("compare_fuzz.py", "DefaultSmall", "jax_sim/validation/stepfuzz_DefaultSmall.bc26",
               "jax_sim/validation/stepfuzz_DefaultSmall.log")
    assert "ALL MATCH" in out, out


def test_multi_map_batch_matches_single_map():
    # one batch over two maps of different sizes (grid padded to the larger) must play each game exactly
    # like a single-map Sim: cats (BFS tables, symmetry), cheese mines and the engine RNG streams
    names = ["DefaultSmall", "Meow"]
    maps = [load_map(n) for n in names]
    multi = Sim(maps, max_robots=24)
    T = 120

    def run(sim, st, axes):
        def play(st):
            S = sim.reset(jax.random.PRNGKey(0), st=st)
            acts = jnp.zeros((sim.R, sim.K, 3), jnp.int32)

            def body(S, _):
                S = sim.step(st, S, acts)
                return S, (S.x, S.y, S.hp, S.dir, S.alive, S.cheese.sum(), S.gcheese, S.winner)

            return jax.lax.scan(body, S, None, length=T)[1]

        return jax.tree_util.tree_map(np.asarray, jax.jit(jax.vmap(play, in_axes=(axes,)))(st))

    got = run(multi, multi.static_batch([1, 0, 1]), multi.static_axes)
    for g, mi in enumerate([1, 0, 1]):
        single = Sim(maps[mi], max_robots=24)
        want = run(single, single.static_batch([0]), single.static_axes)
        for a, b in zip(got, want):
            np.testing.assert_array_equal(a[g], b[0])
