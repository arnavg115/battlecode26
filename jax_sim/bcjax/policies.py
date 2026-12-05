"""Observations and example policies.  Everything here is vmappable over a batch of games.

A policy is any function (sim, S, key) -> int32[R, sim.K, 3] giving each robot slot a list of steps
[op, arg, val] (see README).  Rows for cats, dead slots and the other team are ignored / overwritten.
"""
import jax
import jax.numpy as jnp

from . import constants as C
from .env import legacy_to_steps

OBS_CHANNELS = ("wall", "dirt", "cheese", "mine", "own_baby", "own_king", "enemy_baby", "enemy_king", "cat",
                "own_rat_trap", "own_cat_trap", "flying", "own_hp", "enemy_hp")


def observe(sim, st, S, team):
    """Full-information image observation for `team`: float32[len(OBS_CHANNELS), H, W] plus a
    float32[8] vector (round, own/enemy cheese, own/enemy kings, own/enemy babies, cooperation)."""
    N = sim.N
    g = S.grid
    occ = g >= 0
    gs = jnp.maximum(g, 0)
    rt, tm, hp = S.rtype[gs], S.team[gs], S.hp[gs]
    own, enemy = occ & (tm == team), occ & (tm == 1 - team)
    planes = [
        st.walls, S.dirt, jnp.log1p(S.cheese.astype(jnp.float32)) / 4.0, st.mine_mask,
        own & (rt == C.BABY), own & (rt == C.KING), enemy & (rt == C.BABY), enemy & (rt == C.KING),
        occ & (rt == C.CAT), S.trap[team] == C.TRAP_RAT, S.trap[team] == C.TRAP_CAT, S.fly >= 0,
        jnp.where(own, hp / C.HEALTH[C.KING], 0.0), jnp.where(enemy, hp / C.HEALTH[C.KING], 0.0),
    ]
    img = jnp.stack([p.astype(jnp.float32).reshape(N) for p in planes]).reshape(-1, sim.H, sim.W)
    o, e = team, 1 - team
    vec = jnp.array([S.round / C.MAX_ROUNDS, S.gcheese[o] / 1000.0, S.gcheese[e] / 1000.0, S.n_king[o] / 5.0,
                     S.n_king[e] / 5.0, S.n_baby[o] / 50.0, S.n_baby[e] / 50.0, S.coop], jnp.float32)
    return img, vec


def noop_policy(sim, S, key):
    return jnp.zeros((sim.R, sim.K, C.STEP_SIZE), jnp.int32)


def random_policy(sim, S, key):
    """K uniformly random steps per robot (mostly no-ops once validity is checked, but exercises every rule)."""
    k1, k2, k3 = jax.random.split(key, 3)
    shape = (sim.R, sim.K)
    op = jax.random.randint(k1, shape, 0, C.OP_DISINTEGRATE)  # every op except self-destruct
    arg = jax.random.randint(k2, shape, 0, C.NUM_TARGETS)
    val = jnp.where(op == C.OP_SQUEAK, jax.random.randint(k3, shape, 0, 1 << 20), 0)
    return jnp.stack([op, arg, val], axis=-1)


def _offset_index(dx, dy):
    inside = (jnp.abs(dx) <= 2) & (jnp.abs(dy) <= 2)
    return jnp.where(inside, (dy + 2) * 5 + (dx + 2), C.TARGET_SELF), inside


def greedy_policy(sim, S, key, reserve: int = 300):
    """A simple economy bot, as a baseline opponent (one turn + move + action per turn):
      * baby rats bite adjacent enemies, otherwise collect the nearest cheese and bring it to the
        nearest own king once carrying >= 20 (always facing where they walk, acting before moving);
      * kings bite enemies in range and spawn a rat on a random neighbouring tile while team cheese
        exceeds the rat cost plus `reserve`.
    No pathfinding: rats walk straight at their goal with 25% random steps to get unstuck.
    """
    R, W = sim.R, sim.W
    k_dir, k_rand, k_build = jax.random.split(key, 3)
    xs, ys = S.x, S.y
    alive_ground = S.alive & (S.carried_by < 0) & (S.throw_dir < 0)
    # nearest cheese tile per robot
    tiles = jnp.arange(sim.N)
    tx, ty = tiles % W, tiles // W
    d_cheese = (xs[:, None] - tx[None]) ** 2 + (ys[:, None] - ty[None]) ** 2
    d_cheese = jnp.where(S.cheese[None] > 0, d_cheese, 1 << 28)
    ci = jnp.argmin(d_cheese, axis=1)
    has_cheese_target = d_cheese[jnp.arange(R), ci] < (1 << 28)
    cx, cy = tx[ci], ty[ci]
    # nearest own king and nearest enemy per robot
    pair_d = (xs[:, None] - xs[None]) ** 2 + (ys[:, None] - ys[None]) ** 2
    same = S.team[:, None] == S.team[None]
    king_ok = alive_ground[None] & (S.rtype[None] == C.KING) & same
    kd = jnp.where(king_ok, pair_d, 1 << 28)
    ki = jnp.argmin(kd, axis=1)
    kx, ky = xs[ki], ys[ki]
    enemy_ok = alive_ground[None] & ~same & (S.team[None] < 2) & (S.rtype[None] != C.CAT)
    ed = jnp.where(enemy_ok, pair_d, 1 << 28)
    ei = jnp.argmin(ed, axis=1)
    e_d2 = ed[jnp.arange(R), ei]
    ex, ey = xs[ei], ys[ei]

    is_king = S.rtype == C.KING
    returning = (S.rcheese >= 20) | (~has_cheese_target & (S.rcheese > 0))
    gx = jnp.where(returning, kx, cx)
    gy = jnp.where(returning, ky, cy)
    goal_d2 = (gx - xs) ** 2 + (gy - ys) ** 2
    heading = sim.direction_to(xs, ys, gx, gy)
    rand_dir = jax.random.randint(k_dir, (R,), 0, 8)
    jitter = jax.random.uniform(k_rand, (R,)) < 0.25
    mdir = jnp.where(jitter, rand_dir, heading)
    move = jnp.where(is_king | (heading == C.CENTER), 0, mdir + 1)
    turn = jnp.where(is_king | (heading == C.CENTER), 0, heading + 1)

    # action selection
    attack_r2 = jnp.where(is_king, C.RAT_KING_ATTACK_DISTANCE_SQUARED, C.ATTACK_DISTANCE_SQUARED)
    atk_off, atk_in = _offset_index(ex - xs, ey - ys)
    can_bite = atk_in & (e_d2 <= attack_r2) & (e_d2 > 0)
    goal_off, goal_in = _offset_index(gx - xs, gy - ys)
    transfer = ~is_king & returning & goal_in & (goal_d2 <= C.CHEESE_TRANSFER_RADIUS_SQUARED)
    pickup = ~is_king & ~returning & goal_in & (goal_d2 <= C.CHEESE_PICK_UP_RADIUS_SQUARED)
    tm = jnp.minimum(S.team, 1)
    cost = C.BUILD_ROBOT_BASE_COST + C.BUILD_ROBOT_COST_INCREASE * (S.n_baby[tm] // C.NUM_ROBOTS_FOR_COST_INCREASE)
    build = is_king & (S.gcheese[tm] > cost + reserve)
    bdir = jax.random.randint(k_build, (R,), 0, 8)
    build_off, _ = _offset_index(sim.DX[bdir] * 2, sim.DY[bdir] * 2)

    typ = jnp.where(can_bite, C.ACT_ATTACK,
                    jnp.where(transfer, C.ACT_TRANSFER,
                              jnp.where(pickup, C.ACT_PICKUP, jnp.where(build, C.ACT_BUILD_RAT, C.ACT_NONE))))
    tgt = jnp.where(can_bite, atk_off, jnp.where(transfer | pickup, goal_off, build_off))
    order = jnp.ones((R,), jnp.int32)  # act, then move
    # stay put next to the king while handing over / next to cheese while picking up
    move = jnp.where(transfer | pickup | can_bite, 0, move)
    legacy = jnp.stack([turn, move, typ, tgt, order, jnp.zeros((R,), jnp.int32)], axis=1).astype(jnp.int32)
    return legacy_to_steps(legacy, sim.K)


def combine(S, actions_a, actions_b):
    """Team A's policy output for team A rats, team B's for team B rats."""
    mask = (S.team == C.TEAM_A).reshape((-1,) + (1,) * (actions_a.ndim - 1))
    return jnp.where(mask, actions_a, actions_b)
