"""Load .map26 files and precompute the cat BFS tables (GameWorld.bfsFromTarget)."""
import hashlib
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from . import constants as C

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(_REPO, "schema", "python"))
from battlecode.schema.GameMap import GameMap  # noqa: E402

MAPS_DIR = os.path.join(_REPO, "maps")
CACHE_DIR = os.path.join(_REPO, "jax_sim", ".cache")


@dataclass
class Body:
    id: int
    type: int  # C.BABY / C.KING / C.CAT
    team: int  # C.TEAM_A / C.TEAM_B / C.NEUTRAL
    x: int
    y: int
    dir: int  # engine Direction ordinal
    chirality: int


@dataclass
class MapData:
    name: str
    width: int
    height: int
    symmetry: int
    seed: int
    walls: np.ndarray  # bool[N], N = width*height, index = x + width*y
    dirt: np.ndarray  # bool[N]
    cheese: np.ndarray  # int32[N]
    mines: np.ndarray  # int32[M] tile index of each cheese mine, in engine iteration order
    mine_pair: np.ndarray  # int32[M] index (into `mines`) of the symmetric partner
    bodies: List[Body]
    cat_waypoints: Dict[int, List[int]] = field(default_factory=dict)  # cat id -> waypoint tile indices

    @property
    def num_tiles(self):
        return self.width * self.height


def map_path(name_or_path: str) -> str:
    if os.path.exists(name_or_path):
        return name_or_path
    return os.path.join(MAPS_DIR, name_or_path + ".map26")


def load_map(name_or_path: str) -> MapData:
    """Mirror of GameMapIO.Serial.deserialize (teamsReversed=false)."""
    path = map_path(name_or_path)
    buf = open(path, "rb").read()
    m = GameMap.GetRootAs(buf, 0)
    w, h = int(m.Size().X()), int(m.Size().Y())
    n = w * h
    walls = np.array([m.Walls(i) for i in range(n)], dtype=bool)
    dirt = np.array([m.Dirt(i) for i in range(n)], dtype=bool)
    cheese = np.array([m.Cheese(i) for i in range(n)], dtype=np.int32)

    mine_tbl = m.CheeseMines()
    mine_mask = np.zeros(n, dtype=bool)
    for i in range(mine_tbl.XsLength()):
        mine_mask[mine_tbl.Xs(i) + w * mine_tbl.Ys(i)] = True
    mines = np.nonzero(mine_mask)[0].astype(np.int32)  # GameWorld iterates tiles in index order

    sym = int(m.Symmetry())

    def sym_xy(x, y):
        sx = x if sym == C.SYM_HORIZONTAL else w - 1 - x
        sy = y if sym == C.SYM_VERTICAL else h - 1 - y
        return sx, sy

    pos = {int(t): j for j, t in enumerate(mines)}
    pair = []
    for t in mines:
        sx, sy = sym_xy(int(t) % w, int(t) // w)
        pair.append(pos[sx + w * sy])
    mine_pair = np.array(pair, dtype=np.int32)

    cat_wps = {}
    for i in range(m.CatWaypointVecsLength()):
        tbl = m.CatWaypointVecs(i)
        cat_wps[int(m.CatWaypointIds(i))] = [tbl.Xs(j) + w * tbl.Ys(j) for j in range(tbl.XsLength())]

    bodies = []
    tbl = m.InitialBodies()
    for i in range(tbl.SpawnActionsLength()):
        sa = tbl.SpawnActions(i)
        rtype = {1: C.BABY, 2: C.KING, 3: C.CAT}[sa.RobotType()]
        team = {0: C.NEUTRAL, 1: C.TEAM_A, 2: C.TEAM_B}[sa.Team()]
        if rtype == C.CAT:
            team = C.NEUTRAL
        bodies.append(Body(int(sa.Id()), rtype, team, int(sa.X()), int(sa.Y()),
                           int(C.FLAT_TO_DIR[sa.Dir()]), int(sa.Chirality())))
    bodies.sort(key=lambda b: b.id)  # LiveMap keeps initial bodies sorted by id (= initial turn order)

    return MapData(m.Name().decode() if isinstance(m.Name(), bytes) else m.Name(), w, h, sym,
                   int(m.RandomSeed()), walls, dirt, cheese, mines, mine_pair, bodies, cat_wps)


def flip_dir(d: int, sym: int) -> int:
    """GameWorld.flipDirBySymmetry."""
    dx, dy = int(C.DX[d]), int(C.DY[d])
    if sym == C.SYM_HORIZONTAL:
        dy = -dy
    elif sym == C.SYM_VERTICAL:
        dx = -dx
    else:
        dx, dy = -dx, -dy
    for k in range(9):
        if C.DX[k] == dx and C.DY[k] == dy:
            return k
    raise ValueError


def cat_part_offsets(sym: int, chirality: int) -> List[Tuple[int, int]]:
    """InternalRobot.getAllCatLocationsByChirality, as offsets from the cat's location (in engine order)."""
    if chirality == 0:
        return [(0, 0), (0, 1), (1, 1), (1, 0)]
    if sym == C.SYM_VERTICAL:
        return [(1, 0), (1, 1), (0, 1), (0, 0)]
    if sym == C.SYM_HORIZONTAL:
        return [(0, 1), (0, 0), (1, 0), (1, 1)]
    return [(1, 1), (0, 1), (0, 0), (1, 0)]


def compute_bfs(md: MapData, use_java: bool = True) -> np.ndarray:
    """Cat pathing table bfs[chirality, target, source] -> direction to step (int8, -1 = unreachable).

    Preferred path runs BfsTable.java, a line-for-line copy of GameWorld.bfsFromTarget, so ties
    between equally short paths break exactly like the engine.  Without Java it falls back to a
    vectorised JAX BFS that breaks ties by direction order (cats may then pick a different but
    equally short step).  Cached on disk per map.
    """
    key = hashlib.sha1(md.walls.tobytes() + bytes([md.width, md.height, md.symmetry])).hexdigest()[:16]
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"bfs_{md.name}_{key}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    out = _bfs_java(md) if use_java else None
    if out is None:
        out = _bfs_jax(md)
    np.save(cache, out)
    return out


def _bfs_java(md: MapData):
    import shutil
    import subprocess
    import tempfile

    if shutil.which("java") is None:
        return None
    src = os.path.join(os.path.dirname(__file__), "BfsTable.java")
    with tempfile.TemporaryDirectory() as tmp:
        inp, outp = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.bin")
        with open(inp, "wb") as f:
            f.write(np.array([md.width, md.height, md.symmetry], dtype="<i4").tobytes())
            f.write(md.walls.astype(np.uint8).tobytes())
        try:
            subprocess.run(["java", src, inp, outp], check=True, capture_output=True)
        except (subprocess.CalledProcessError, OSError) as e:
            print(f"BfsTable.java failed ({e}); falling back to approximate JAX BFS", file=sys.stderr)
            return None
        n = md.num_tiles
        return np.fromfile(outp, dtype=np.int8).reshape(2, n, n)


def _bfs_jax(md: MapData) -> np.ndarray:
    import jax
    import jax.numpy as jnp

    w, h, n = md.width, md.height, md.num_tiles
    walls = md.walls.reshape(h, w)  # [y, x]
    order = [C.N, C.E, C.S, C.W, C.NE, C.SE, C.SW, C.NW]
    out = np.full((2, n, n), -1, dtype=np.int8)

    def shift(a, dx, dy):
        # result[y, x] = a[y - dy, x - dx] (zero outside)
        a = jnp.roll(a, (dy, dx), axis=(-2, -1))
        if dy > 0:
            a = a.at[..., :dy, :].set(False)
        elif dy < 0:
            a = a.at[..., dy:, :].set(False)
        if dx > 0:
            a = a.at[..., :, :dx].set(False)
        elif dx < 0:
            a = a.at[..., :, dx:].set(False)
        return a

    for chir in (0, 1):
        corners = [C.CENTER, C.N, C.NE, C.E] if chir == 0 else [flip_dir(d, md.symmetry) if d != C.CENTER
                                                               else C.CENTER for d in (C.CENTER, C.N, C.NE, C.E)]
        valid = np.ones((h, w), dtype=bool)
        for d in corners:
            ddx, ddy = int(C.DX[d]), int(C.DY[d])
            for y in range(h):
                for x in range(w):
                    cx, cy = x + ddx, y + ddy
                    if not (0 <= cx < w and 0 <= cy < h) or walls[cy, cx]:
                        valid[y, x] = False
        use_dirs = [d if chir == 0 else flip_dir(d, md.symmetry) for d in order]
        valid_j = jnp.asarray(valid)

        @jax.jit
        def run(valid_j):
            start = jnp.eye(n, dtype=bool).reshape(n, h, w)
            dirs = jnp.where(start, jnp.int8(C.CENTER), jnp.int8(-1))

            def cond(c):
                return c[1].any()

            def body(c):
                reached, frontier, dirs = c
                new_front = jnp.zeros_like(frontier)
                for d in use_dirs:
                    cand = shift(frontier, int(C.DX[d]), int(C.DY[d])) & valid_j[None] & ~reached
                    dirs = jnp.where(cand, jnp.int8((d + 4) % 8), dirs)
                    reached = reached | cand
                    new_front = new_front | cand
                return reached, new_front, dirs

            _, _, dirs = jax.lax.while_loop(cond, body, (start, start, dirs))
            return dirs

        out[chir] = np.asarray(run(valid_j)).reshape(n, n)
    return out


def compute_rat_dist(md: MapData) -> np.ndarray:
    """dist[target, source] = fewest 8-connected moves for a 1x1 rat around walls (int16, -1 = unreachable).
    Used by scripted policies (e.g. the Rush translation) as a stand-in for the bots' own pathfinding."""
    import jax
    import jax.numpy as jnp

    key = hashlib.sha1(md.walls.tobytes() + bytes([md.width, md.height])).hexdigest()[:16]
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"ratdist_{md.name}_{key}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    w, h, n = md.width, md.height, md.num_tiles
    free = jnp.asarray(~md.walls.reshape(h, w))

    def shift(a, dx, dy):
        a = jnp.roll(a, (dy, dx), axis=(-2, -1))
        if dy > 0:
            a = a.at[..., :dy, :].set(False)
        elif dy < 0:
            a = a.at[..., dy:, :].set(False)
        if dx > 0:
            a = a.at[..., :, :dx].set(False)
        elif dx < 0:
            a = a.at[..., :, dx:].set(False)
        return a

    @jax.jit
    def run(free):
        start = jnp.eye(n, dtype=bool).reshape(n, h, w)
        dist = jnp.where(start, jnp.int16(0), jnp.int16(-1))

        def body(c):
            reached, frontier, dist, d = c
            nf = jnp.zeros_like(frontier)
            for k in range(8):
                nf = nf | shift(frontier, int(C.DX[k]), int(C.DY[k]))
            nf = nf & free[None] & ~reached
            return reached | nf, nf, jnp.where(nf, (d + 1).astype(jnp.int16), dist), d + 1

        _, _, dist, _ = jax.lax.while_loop(lambda c: c[1].any(), body, (start, start, dist, jnp.int32(0)))
        return dist

    out = np.asarray(run(free)).reshape(n, n)
    np.save(cache, out)
    return out
