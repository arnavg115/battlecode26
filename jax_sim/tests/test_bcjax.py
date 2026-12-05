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
