"""Bit-exact java.util.Random in JAX (no x64 needed): 48-bit LCG state as three 16-bit limbs in uint32[3].

The engine uses two of these: `new Random(mapSeed)` in GameWorld (cheese mines) and the static
`new Random(1092)` in InternalRobot (cat random turns).  Reproducing them lets cat movement and
cheese spawns match the Java engine exactly.
"""
import jax.numpy as jnp
import numpy as np

_MULT = 0x5DEECE66D
_MASK = (1 << 48) - 1
_M0, _M1, _M2 = np.uint32(_MULT & 0xFFFF), np.uint32((_MULT >> 16) & 0xFFFF), np.uint32(_MULT >> 32)
_U16 = np.uint32(0xFFFF)


def seed_limbs(seed: int) -> np.ndarray:
    """java.util.Random(seed) initial scramble."""
    s = (seed ^ _MULT) & _MASK
    return np.array([s & 0xFFFF, (s >> 16) & 0xFFFF, s >> 32], dtype=np.uint32)


def seed_limbs_jax(seed) -> jnp.ndarray:
    """Same as seed_limbs for a traced int32 seed (sign-extended to 64 bits like Java's long)."""
    lo = seed.astype(jnp.uint32)
    hi16 = jnp.where(seed < 0, jnp.uint32(0xFFFF), jnp.uint32(0))
    a0 = (lo & _U16) ^ _M0
    a1 = (lo >> 16) ^ _M1
    a2 = (hi16 ^ _M2) & _U16
    return jnp.stack([a0, a1, a2])


def _advance(s):
    a0, a1, a2 = s[0], s[1], s[2]
    p00 = a0 * _M0 + np.uint32(0xB)
    r0 = p00 & _U16
    c0 = p00 >> 16
    p01, p10 = a0 * _M1, a1 * _M0
    t = (p01 & _U16) + (p10 & _U16) + c0
    r1 = t & _U16
    c1 = (t >> 16) + (p01 >> 16) + (p10 >> 16)
    r2 = (a0 * _M2 + a1 * _M1 + a2 * _M0 + c1) & _U16
    return jnp.stack([r0, r1, r2])


def next_bits(s, bits: int):
    """Random.next(bits) -> (new_state, uint32 value)."""
    s = _advance(s)
    top32 = (s[2] << 16) | s[1]  # seed >>> 16
    return s, top32 >> (32 - bits)


def next_int_bound_pow2(s, bound: int):
    """Random.nextInt(bound) for a power-of-two bound."""
    s, r = next_bits(s, 31)
    shift = 31 - (bound.bit_length() - 1)
    return s, (r >> shift).astype(jnp.int32)


def next_int_range(s, origin: int, bound: int):
    """RandomGenerator.nextInt(origin, bound) for Python-int bounds (see next_int_range_dyn for traced ones)."""
    return _next_int_range(s, origin, bound)


def next_int_range_dyn(s, origin, bound):
    """nextInt(origin, bound) where bound may be a traced value (e.g. map width)."""
    n = (bound - origin).astype(jnp.uint32)
    s, r = next_bits(s, 32)
    pow2 = (n & (n - 1)) == 0
    v = jnp.where(pow2, r & (n - 1), (r >> 1) % jnp.maximum(n, 1))
    return s, v.astype(jnp.int32) + origin


def _next_int_range(s, origin: int, bound: int):
    """RandomGenerator.nextInt(origin, bound) (Java 17+ default, used by GameWorld.spawnCheese).

    The rejection loop only fires for u > 2^31 - n (probability ~n / 2^31) and is not modelled.
    """
    n = bound - origin
    s, r = next_bits(s, 32)
    if n & (n - 1) == 0:  # power of two: low bits of nextInt()
        return s, (r & np.uint32(n - 1)).astype(jnp.int32) + origin
    u = r >> 1
    return s, (u % np.uint32(n)).astype(jnp.int32) + origin


def next_float_bits(s):
    """Random.nextFloat() as its 24-bit integer numerator (value = result / 2**24)."""
    s, r = next_bits(s, 24)
    return s, r.astype(jnp.int32)
