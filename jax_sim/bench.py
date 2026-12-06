"""Throughput benchmark: B games in parallel (vmap), T rounds each (lax.scan), one jit.

    jax_sim/.venv/bin/python jax_sim/bench.py --map DefaultSmall --batch 1 64 256 --rounds 200
    jax_sim/.venv/bin/python jax_sim/bench.py --map DefaultSmall,Meow,DefaultMedium   # games spread over maps
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import jax
import jax.numpy as jnp
import numpy as np

from bcjax import policies as P
from bcjax.env import Sim
from bcjax.maps import load_map

POLICIES = {"greedy": P.greedy_policy, "random": P.random_policy, "noop": P.noop_policy}


def make_runner(sim, pol_a, pol_b, rounds):
    def play(st, S):
        def body(S, _):
            key, ka, kb = jax.random.split(S.key, 3)
            S = S._replace(key=key)
            with sim.bind(st):
                acts = P.combine(S, pol_a(sim, S, ka), pol_b(sim, S, kb))
            S = sim.step(st, S, acts)
            return S, None

        S, _ = jax.lax.scan(body, S, None, length=rounds)
        return S

    return jax.jit(jax.vmap(play, in_axes=(sim.static_axes, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="DefaultSmall", help="map name, or several comma-separated")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 64, 256])
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--max-robots", type=int, default=64)
    ap.add_argument("--a", default="greedy", choices=POLICIES)
    ap.add_argument("--b", default="random", choices=POLICIES)
    args = ap.parse_args()

    names = args.map.split(",")
    sim = Sim([load_map(m) for m in names], max_robots=args.max_robots)
    reset = jax.jit(jax.vmap(lambda st, k: sim.reset(k, randomize_rng=True, st=st), in_axes=(sim.static_axes, 0)))
    run = make_runner(sim, POLICIES[args.a], POLICIES[args.b], args.rounds)
    print(f"{args.map} (grid {sim.W}x{sim.H}), max_robots={sim.R}, {args.a} vs {args.b}, {args.rounds} rounds/run, "
          f"device={jax.devices()[0].platform}")
    for B in args.batch:
        st = sim.static_batch(np.arange(B) % len(names))
        S = reset(st, jax.random.split(jax.random.PRNGKey(B), B))
        t0 = time.time()
        jax.block_until_ready(run(st, S))
        t_compile = time.time() - t0
        t0 = time.time()
        out = jax.block_until_ready(run(st, S))
        dt = time.time() - t0
        turns = int(np.asarray(out.alive).sum())  # rough: robots alive at the end
        print(f"  B={B:5d}: compile {t_compile:6.1f}s | {B * args.rounds / dt:9.0f} game-rounds/s "
              f"({dt:.2f}s) | ~{turns / B:.0f} robots alive per game at end | "
              f"finished games {int(np.asarray(out.done).sum())}/{B}")


if __name__ == "__main__":
    main()
