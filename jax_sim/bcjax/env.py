"""Battlecode 2026 game rules as pure JAX functions.

One `Sim` per map or set of maps (shapes are static).  All functions take a `Static` pytree (map data)
and a `State` pytree (one game).  One map for the whole batch:
`jax.vmap(sim.step, in_axes=(None, 0, 0))(sim.static, S, A)`.  A different map per game (Sim built
from a list of maps, all padded to the largest):
`jax.vmap(sim.step, in_axes=(sim.static_axes, 0, 0))(sim.static_batch(map_ids), S, A)`.

Turn structure follows GameWorld.runRound: robots act one at a time in spawn order, each turn
being processBeginningOfTurn -> player code -> processEndOfTurn.  Player code is replaced by a
fixed-size action vector per robot (see README / constants.A_*).
"""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import constants as C
from . import jrandom as J
from .maps import MapData, cat_part_offsets, compute_bfs

i32 = jnp.int32
BIG = jnp.int32(2 ** 30)


class Static(NamedTuple):
    """Map data.  Every array is laid out on the Sim's grid (index = x + Sim.W * y); maps smaller than
    the grid are padded with walls.  bfs holds every map of the Sim and map_id picks this game's."""
    walls: jnp.ndarray  # bool[N]
    mines: jnp.ndarray  # int32[M] (padded; the first n_mines are real)
    mine_pair: jnp.ndarray  # int32[M]
    mine_mask: jnp.ndarray  # bool[N]
    bfs: jnp.ndarray  # int8[num_maps, 2, N, N]  (map, chirality, target, source) -- shared, not batched
    cat_wps: jnp.ndarray  # int32[num_cat_paths, max_wps]
    cat_wp_len: jnp.ndarray  # int32[num_cat_paths]
    mine_thresh: jnp.ndarray  # int32[MAX_ROUNDS+1] nextFloat()*2^24 must be below this to spawn -- shared
    map_id: jnp.ndarray  # int32
    w: jnp.ndarray  # int32 real map width
    h: jnp.ndarray  # int32 real map height
    sym: jnp.ndarray  # int32
    n_mines: jnp.ndarray  # int32
    jr_seed: jnp.ndarray  # uint32[3] java.util.Random(mapSeed) initial state
    dirt0: jnp.ndarray  # bool[N] initial dirt
    cheese0: jnp.ndarray  # int32[N] initial cheese
    b_type: jnp.ndarray  # int32[NB] initial bodies (padded, b_valid marks real ones), sorted by id
    b_team: jnp.ndarray
    b_x: jnp.ndarray
    b_y: jnp.ndarray
    b_dir: jnp.ndarray
    b_chir: jnp.ndarray
    b_path: jnp.ndarray
    b_valid: jnp.ndarray


class State(NamedTuple):
    # --- global ---
    key: jnp.ndarray
    jr_map: jnp.ndarray  # uint32[3] java.util.Random(mapSeed) of GameWorld (cheese mines)
    jr_cat: jnp.ndarray  # uint32[3] static java.util.Random(1092) of InternalRobot (cats)
    round: jnp.ndarray
    dirt: jnp.ndarray  # bool[N]
    cheese: jnp.ndarray  # int32[N] cheese lying on each tile
    trap: jnp.ndarray  # int8[2, N] per owning team: TRAP_NONE / TRAP_RAT / TRAP_CAT
    trap_count: jnp.ndarray  # int32[2, 2] (team, kind-1)
    mine_last: jnp.ndarray  # int32[M] last spawn round of each mine
    grid: jnp.ndarray  # int32[N] slot of the ground robot on each tile, -1 if none
    fly: jnp.ndarray  # int32[N] slot of the flying (thrown) robot on each tile, -1 if none
    # --- team info (index 2 = neutral/cats, unused) ---
    gcheese: jnp.ndarray  # int32[3] team ("global") cheese
    dirt_count: jnp.ndarray  # int32[3] dirt held by the team
    transferred: jnp.ndarray  # int32[3] cheese transferred to kings (scoring)
    cat_damage: jnp.ndarray  # int32[3] damage dealt to cats (scoring)
    collected: jnp.ndarray  # int32[3]
    n_baby: jnp.ndarray  # int32[3]
    n_king: jnp.ndarray  # int32[3]
    num_cats: jnp.ndarray
    coop: jnp.ndarray  # bool, still in cooperation mode
    backstab_round: jnp.ndarray
    backstabber: jnp.ndarray
    winner: jnp.ndarray  # -1 while running, else team index
    win_reason: jnp.ndarray
    done: jnp.ndarray
    next_order: jnp.ndarray
    next_uid: jnp.ndarray
    # --- robots, int32[R] unless noted ---
    alive: jnp.ndarray  # bool
    rtype: jnp.ndarray
    team: jnp.ndarray
    x: jnp.ndarray
    y: jnp.ndarray
    dir: jnp.ndarray
    hp: jnp.ndarray
    rcheese: jnp.ndarray  # raw cheese carried by a baby rat
    cd_act: jnp.ndarray
    cd_move: jnp.ndarray
    cd_turn: jnp.ndarray
    chir: jnp.ndarray
    order: jnp.ndarray  # spawn sequence number = execution order
    uid: jnp.ndarray  # never reused (slots are)
    carrying: jnp.ndarray  # slot being carried, -1
    carried_by: jnp.ndarray  # slot carrying this robot, -1
    carry_rem: jnp.ndarray
    throw_dir: jnp.ndarray  # -1 unless in flight
    throw_rem: jnp.ndarray
    tsince: jnp.ndarray  # turns since thrown/dropped
    last_grabber: jnp.ndarray  # uid
    traveled: jnp.ndarray  # bool, already flew this round
    rounds_alive: jnp.ndarray
    cat_path: jnp.ndarray  # row of Static.cat_wps
    cat_state: jnp.ndarray  # 0 explore, 1 attack
    cat_wp: jnp.ndarray
    cat_prev_wp: jnp.ndarray
    cat_turns: jnp.ndarray
    cat_stuck: jnp.ndarray
    cat_target: jnp.ndarray  # uid of targeted rat, -1
    cat_tx: jnp.ndarray  # target location as seen when the target was first picked (engine keeps the stale RobotInfo)
    cat_ty: jnp.ndarray
    sleep: jnp.ndarray
    # --- communication ---
    shared: jnp.ndarray  # int32[2, 64] team shared arrays (kings write, everyone reads)
    msg_valid: jnp.ndarray  # bool[R, Q] squeak inbox (engine keeps an unbounded queue; Q = Sim.inbox)
    msg_val: jnp.ndarray  # int32[R, Q] content
    msg_round: jnp.ndarray  # int32[R, Q] round sent
    msg_x: jnp.ndarray  # int32[R, Q] sender location when it squeaked
    msg_y: jnp.ndarray
    msg_sender: jnp.ndarray  # int32[R, Q] sender uid
    msg_seq: jnp.ndarray  # int32[R, Q] arrival order (smallest valid = front of the queue)
    next_msg_seq: jnp.ndarray


def mset(a, i, v, m):
    """a[i] = v where m (scalar index)."""
    return a.at[i].set(jnp.where(m, v, a[i]))


def rset(S: State, k, m, **kw) -> State:
    return S._replace(**{f: mset(getattr(S, f), k, v, m) for f, v in kw.items()})


class Sim:
    def __init__(self, md, max_robots: int = 128, bfs: np.ndarray = None, max_steps: int = 4,
                 inbox: int = 16):
        """md: a MapData, or a list of them to run different maps in one batch (see static_batch).
        max_steps: actions (turn/move/act/squeak/...) a robot may take per turn.
        inbox: squeak inbox slots per robot; when full, newer squeaks are dropped (keeps the oldest,
        which is what cats react to)."""
        maps = list(md) if isinstance(md, (list, tuple)) else [md]
        assert maps, "need at least one map"
        self.maps = maps
        self.md = maps[0]
        self.K = max_steps
        self.Q = inbox
        self.R = max_robots
        # one grid for every map: the largest width x height; smaller maps are padded with walls
        self.W, self.H = max(m.width for m in maps), max(m.height for m in maps)
        self.N = self.W * self.H
        self.M = max(len(m.mines) for m in maps)
        # with one map every dimension is a Python constant; with several they come from the Static
        self.multi = len(maps) > 1
        self._bound = None  # Static of the game being traced (multi-map only), see bind()
        p = 1.0 - np.power(1.0 - np.float64(np.float32(0.01)), np.arange(C.MAX_ROUNDS + 1, dtype=np.float64))
        thresh = jnp.asarray(np.ceil(p * 2.0 ** 24).astype(np.int32))  # CheeseMine.generationProbability
        n_paths = max(max(len(m.cat_waypoints) for m in maps), 1)
        n_wps = max([len(v) for m in maps for v in m.cat_waypoints.values()], default=1)
        n_bodies = max(len(m.bodies) for m in maps)
        if bfs is not None:
            assert len(maps) == 1, "bfs= is only for single-map Sims"
        per_map = [self._layout(i, m, n_paths, n_wps, n_bodies, bfs) for i, m in enumerate(maps)]
        bfs_all = jnp.asarray(np.stack([pm.pop("bfs") for pm in per_map]))
        fields = {f: jnp.asarray(np.stack([pm[f] for pm in per_map])) for f in per_map[0]}
        # all maps stacked on a leading axis (bfs and mine_thresh are shared by every game)
        self.statics = Static(bfs=bfs_all, mine_thresh=thresh, **fields)
        self.static_axes = Static(**{f: (None if f in ("bfs", "mine_thresh") else 0) for f in Static._fields})
        self.static = self.static_for(0)
        self.NONCENTER = jnp.asarray(np.array([C.W, C.NW, C.N, C.NE, C.E, C.SE, C.S, C.SW], np.int32))

        # footprint tables [symmetry, type, chirality, 9] (InternalRobot.getAllPartLocations)
        fdx = np.zeros((3, 3, 2, 9), np.int32)
        fdy = np.zeros((3, 3, 2, 9), np.int32)
        fm = np.zeros((3, 3, 2, 9), bool)
        corner = np.zeros((3, 2, 2), np.int32)
        for sym in range(3):
            for c in (0, 1):
                fm[sym, C.BABY, c, 0] = True
                k = 0
                for i in (-1, 0, 1):
                    for j in (-1, 0, 1):
                        fdx[sym, C.KING, c, k], fdy[sym, C.KING, c, k], fm[sym, C.KING, c, k] = i, -j, True
                        k += 1
                for k, (ox, oy) in enumerate(cat_part_offsets(sym, c)):
                    fdx[sym, C.CAT, c, k], fdy[sym, C.CAT, c, k], fm[sym, C.CAT, c, k] = ox, oy, True
                corner[sym, c] = cat_part_offsets(sym, c)[0]
        self._FDX, self._FDY, self._FM = jnp.asarray(fdx), jnp.asarray(fdy), jnp.asarray(fm)
        self._CAT_CORNER = jnp.asarray(corner)
        # 5x5 window used for trap triggering
        self.WDX = jnp.asarray(np.repeat(np.arange(-2, 3), 5).astype(np.int32))
        self.WDY = jnp.asarray(np.tile(np.arange(-2, 3), 5).astype(np.int32))

        self.DX, self.DY = jnp.asarray(C.DX), jnp.asarray(C.DY)
        self.TDX, self.TDY = jnp.asarray(C.TARGET_DX), jnp.asarray(C.TARGET_DY)
        self.HEALTH = jnp.asarray(C.HEALTH)
        self.VIS_R2 = jnp.asarray(C.VISION_R2)
        self.COS_HALF = jnp.asarray(C.COS_HALF)
        self.ACTION_CD = jnp.asarray(C.ACTION_CD)
        self.MOVE_CD = jnp.asarray(C.MOVE_CD)

    def _layout(self, map_id, md, n_paths, n_wps, n_bodies, bfs=None):
        """One map's Static fields as numpy arrays on the shared W x H grid."""
        W, N, M = self.W, self.N, self.M
        own = np.arange(md.num_tiles)
        pos = (own % md.width) + W * (own // md.width)  # map tile -> grid tile

        def grid(a, fill):
            out = np.full(N, fill, a.dtype)
            out[pos] = a
            return out

        if bfs is None:
            bfs = compute_bfs(md)
        bfs_g = np.full((2, N, N), -1, np.int8)
        for c in (0, 1):
            bfs_g[c][np.ix_(pos, pos)] = bfs[c]
        mines = np.zeros(M, np.int32)
        mines[:len(md.mines)] = pos[md.mines]
        pair = np.zeros(M, np.int32)
        pair[:len(md.mines)] = md.mine_pair
        mine_mask = np.zeros(N, bool)
        mine_mask[mines[:len(md.mines)]] = True
        paths = sorted(md.cat_waypoints.keys())
        path_index = {cid: i for i, cid in enumerate(paths)}
        wps = np.zeros((n_paths, n_wps), np.int32)
        lens = np.ones(n_paths, np.int32)
        for i, c in enumerate(paths):
            wps[i, :len(md.cat_waypoints[c])] = pos[np.asarray(md.cat_waypoints[c], np.int64)]
            lens[i] = len(md.cat_waypoints[c])
        body = {f: np.zeros(n_bodies, np.int32) for f in ("b_type", "b_team", "b_x", "b_y", "b_dir", "b_chir", "b_path")}
        valid = np.zeros(n_bodies, bool)
        for i, b in enumerate(md.bodies):
            for f, v in zip(body, (b.type, b.team, b.x, b.y, b.dir, b.chirality, path_index.get(b.id, 0))):
                body[f][i] = v
            valid[i] = True
        return dict(walls=grid(md.walls, True), mines=mines, mine_pair=pair, mine_mask=mine_mask, bfs=bfs_g,
                    cat_wps=wps, cat_wp_len=lens, map_id=np.int32(map_id),
                    w=np.int32(md.width), h=np.int32(md.height), sym=np.int32(md.symmetry),
                    n_mines=np.int32(len(md.mines)), jr_seed=J.seed_limbs(md.seed), dirt0=grid(md.dirt, False),
                    cheese0=grid(md.cheese.astype(np.int32), 0), b_valid=valid, **body)

    # ------------------------------------------------------------------ maps
    def static_for(self, map_id: int) -> Static:
        """Static of one map (unbatched), e.g. sim.static_for(2) for the third map."""
        return Static(**{f: (v if self.static_axes[i] is None else v[map_id])
                         for i, (f, v) in enumerate(zip(Static._fields, self.statics))})

    def static_batch(self, map_ids) -> Static:
        """Per-game Static for a batch: map_ids int[B] (indices into the Sim's map list).  Use with
        in_axes=sim.static_axes, e.g.
            jax.vmap(sim.step, in_axes=(sim.static_axes, 0, 0))(sim.static_batch(ids), S, actions)
        Only small per-map arrays are copied per game; the cat BFS tables stay shared."""
        ids = jnp.asarray(map_ids, i32)
        return Static(**{f: (v if self.static_axes[i] is None else v[ids])
                         for i, (f, v) in enumerate(zip(Static._fields, self.statics))})

    def bind(self, st: Static):
        """Context manager making map dimensions/symmetry come from `st` while tracing.  step, step_fn
        and reset do this themselves; only needed to call other Sim methods directly on a multi-map Sim."""
        sim = self

        class _Bind:
            def __enter__(self_):
                self_.prev = sim._bound
                if sim.multi:
                    sim._bound = st
                return st

            def __exit__(self_, *exc):
                sim._bound = self_.prev

        return _Bind()

    def _dyn(self, field, const):
        if not self.multi:
            return const
        if self._bound is None:
            raise RuntimeError("multi-map Sim: call this inside sim.step/step_fn/reset or `with sim.bind(st):`")
        return getattr(self._bound, field)

    @property
    def current_static(self) -> Static:
        """Static of the game being traced (for policies running inside step_fn); sim.static otherwise."""
        return self._bound if self._bound is not None else self.static

    @property
    def mw(self):
        """Real width of the current map (Python int for single-map Sims, traced for multi-map ones)."""
        return self._dyn("w", self.md.width)

    @property
    def mh(self):
        return self._dyn("h", self.md.height)

    @property
    def sym(self):
        return self._dyn("sym", self.md.symmetry)

    @property
    def FDX(self):
        return self._FDX[self.sym]

    @property
    def FDY(self):
        return self._FDY[self.sym]

    @property
    def FM(self):
        return self._FM[self.sym]

    @property
    def CAT_CORNER(self):
        return self._CAT_CORNER[self.sym]

    # ------------------------------------------------------------------ geometry
    def on_map(self, x, y):
        return (x >= 0) & (x < self.mw) & (y >= 0) & (y < self.mh)

    def idx(self, x, y):
        return jnp.clip(x, 0, self.mw - 1) + self.W * jnp.clip(y, 0, self.mh - 1)

    def robot_at(self, S, x, y):
        return jnp.where(self.on_map(x, y), S.grid[self.idx(x, y)], -1)

    def fly_at(self, S, x, y):
        return jnp.where(self.on_map(x, y), S.fly[self.idx(x, y)], -1)

    def passable(self, st, S, x, y):
        i = self.idx(x, y)
        return self.on_map(x, y) & ~st.walls[i] & ~S.dirt[i] & (S.fly[i] < 0)

    def footprint(self, S, k):
        t, c = S.rtype[k], S.chir[k]
        return S.x[k] + self.FDX[t, c], S.y[k] + self.FDY[t, c], self.FM[t, c]

    def direction_to(self, x0, y0, x1, y1):
        """MapLocation.directionTo."""
        dx = (x1 - x0).astype(jnp.float32)
        dy = (y1 - y0).astype(jnp.float32)
        adx, ady = jnp.abs(dx), jnp.abs(dy)
        horiz = adx >= 2.414 * ady
        vert = ady >= 2.414 * adx
        diag = jnp.where(dy > 0, jnp.where(dx > 0, C.NE, C.NW), jnp.where(dx > 0, C.SE, C.SW))
        return jnp.where(horiz, jnp.where(dx > 0, C.E, jnp.where(dx < 0, C.W, C.CENTER)),
                         jnp.where(vert, jnp.where(dy > 0, C.N, C.S), diag)).astype(i32)

    def can_sense(self, S, k, tx, ty):
        """InternalRobot.canSenseLocation (vision cone; cats measure from their 2x2 centre)."""
        t, d = S.rtype[k], S.dir[k]
        x, y = S.x[k], S.y[k]
        off = jnp.where(t == C.CAT, 0.5, 0.0)
        dx = tx.astype(jnp.float32) - (x + off)
        dy = ty.astype(jnp.float32) - (y + off)
        d2 = dx * dx + dy * dy
        fdx, fdy = self.DX[d].astype(jnp.float32), self.DY[d].astype(jnp.float32)
        dot = fdx * dx + fdy * dy
        norm = jnp.sqrt(d2 * (fdx * fdx + fdy * fdy))
        ok_angle = (d == C.CENTER) | (dot >= self.COS_HALF[t] * norm)
        same = (tx == x) & (ty == y)
        return self.on_map(tx, ty) & (same | ((d2 <= self.VIS_R2[t]) & ok_angle))

    def act_dist2(self, S, k, tx, ty):
        off = jnp.where(S.rtype[k] == C.CAT, 0.5, 0.0)
        dx = S.x[k] + off - tx
        dy = S.y[k] + off - ty
        return dx * dx + dy * dy

    def can_act_loc(self, S, k, tx, ty, r2):
        """RobotControllerImpl.assertCanActLocation."""
        return self.can_sense(S, k, tx, ty) & (self.act_dist2(S, k, tx, ty) <= r2)

    # ------------------------------------------------------------------ robot helpers
    def act_ready(self, S, k):
        return (S.cd_act[k] < C.COOLDOWN_LIMIT) & (S.throw_dir[k] < 0) & (S.carried_by[k] < 0)

    def move_ready(self, S, k):
        return (S.cd_move[k] < C.COOLDOWN_LIMIT) & (S.throw_dir[k] < 0) & (S.carried_by[k] < 0)

    def turn_ready(self, S, k):
        return (S.cd_turn[k] < C.COOLDOWN_LIMIT) & (S.throw_dir[k] < 0) & (S.carried_by[k] < 0)

    def scaled(self, S, k, base):
        """Baby rats carrying cheese get slower: (int)(base * (1 + 0.01 * cheese))."""
        base = jnp.asarray(base, i32)
        return jnp.where(S.rtype[k] == C.BABY, (base * (100 + S.rcheese[k])) // 100, base)

    def tteam(self, S, k):
        return jnp.minimum(S.team[k], 2)

    def all_cheese(self, S, k):
        return S.rcheese[k] + jnp.where(S.team[k] < 2, S.gcheese[self.tteam(S, k)], 0)

    def add_cheese(self, S, k, amount, m):
        """InternalRobot.addCheese: kings bank into team cheese; babies spend raw cheese first."""
        tm = self.tteam(S, k)
        is_king = S.rtype[k] == C.KING
        raw = S.rcheese[k] + amount
        to_team = jnp.where(is_king, amount, jnp.where(raw >= 0, 0, raw))
        new_raw = jnp.where(is_king, S.rcheese[k], jnp.maximum(raw, 0))
        S = rset(S, k, m, rcheese=new_raw)
        return S._replace(gcheese=mset(S.gcheese, tm, S.gcheese[tm] + to_team, m))

    def add_hp(self, S, k, amount, m):
        """InternalRobot.addHealth without the immediate destroy (deaths are handled by `reap`)."""
        m = m & (k >= 0)
        k = jnp.maximum(k, 0)
        return rset(S, k, m, hp=jnp.minimum(S.hp[k] + amount, self.HEALTH[S.rtype[k]]))

    def backstab(self, S, team, m):
        m = m & S.coop
        return S._replace(coop=jnp.where(m, False, S.coop),
                          backstab_round=jnp.where(m, S.round, S.backstab_round),
                          backstabber=jnp.where(m, team, S.backstabber))

    def cat_traps_allowed(self, S, team):
        return S.coop | (((S.round - S.backstab_round) <= C.CAT_TRAP_ROUNDS_AFTER_BACKSTAB) &
                         (S.backstabber != team))

    def set_ground(self, S, k, m):
        """Put a single-tile robot on the ground grid at its location."""
        return S._replace(grid=mset(S.grid, self.idx(S.x[k], S.y[k]), k, m))

    # ------------------------------------------------------------------ traps
    def process_traps(self, st, S, k, entered, m):
        """RobotControllerImpl.processTrapsAtLocation for every footprint tile flagged in `entered`."""
        fx, fy, _ = self.footprint(S, k)
        wx, wy = S.x[k] + self.WDX, S.y[k] + self.WDY  # 25 candidate trap tiles
        near = ((jnp.abs(wx[:, None] - fx[None]) <= 1) & (jnp.abs(wy[:, None] - fy[None]) <= 1)
                & entered[None]).any(axis=1)
        near = near & self.on_map(wx, wy)
        wi = self.idx(wx, wy)
        want = jnp.where(S.rtype[k] == C.CAT, C.TRAP_CAT, C.TRAP_RAT)
        owners = jnp.arange(2)
        kinds = S.trap[:, wi]  # [2, 25]
        trig = (m & S.alive[k]) & near[None] & (kinds == want) & (owners[:, None] != S.team[k])
        n_trig = trig.sum()
        any_trig = n_trig > 0
        kind_i = want - 1
        dmg_each = jnp.asarray(C.TRAP_DAMAGE)[kind_i]
        stun = jnp.asarray(C.TRAP_STUN)[kind_i]
        S = rset(S, k, any_trig, cd_move=stun)
        # cat traps score damage dealt to the cat for the trap owner
        is_cat = S.rtype[k] == C.CAT
        per_owner = trig.sum(axis=1)  # [2]
        hp0 = jnp.maximum(S.hp[k], 0)
        first = jnp.minimum(per_owner[0] * dmg_each, hp0)
        second = jnp.minimum(per_owner[1] * dmg_each, hp0 - first)
        S = S._replace(cat_damage=S.cat_damage.at[:2].add(jnp.where(is_cat, jnp.stack([first, second]), 0)))
        # rat traps flip the game out of cooperation, attributed to the trap owner
        S = self.backstab(S, 1 - jnp.minimum(S.team[k], 1), any_trig & ~is_cat)
        new_trap = S.trap.at[owners[:, None], jnp.where(trig, wi[None], self.N)].set(jnp.int8(C.TRAP_NONE),
                                                                                      mode="drop")
        S = S._replace(trap=new_trap,
                       trap_count=S.trap_count.at[:, kind_i].add(-per_owner))
        return self.add_hp(S, k, -n_trig * dmg_each, any_trig)

    # ------------------------------------------------------------------ deaths / winning
    def tiebreak(self, S):
        """GameWorld.setWinnerIfMorePoints -> MoreCheese -> MoreRatsAlive -> arbitrary."""
        cat_w = jnp.where(S.coop, 0.5, 0.3)
        king_w = jnp.where(S.coop, 0.3, 0.5)
        tr_w = 0.2

        def prop(a):
            tot = a[0] + a[1]
            return jnp.where(tot != 0, a[:2].astype(jnp.float32) / jnp.maximum(tot, 1), 0.0)

        pts = (cat_w * 100 * prop(S.cat_damage) + king_w * 100 * prop(S.n_king)
               + tr_w * 100 * prop(S.transferred)).astype(i32)
        alive_rats = S.n_baby[:2] + S.n_king[:2]
        key, sub = jax.random.split(S.key)
        coin = jax.random.bernoulli(sub).astype(i32)
        w = jnp.where(pts[0] != pts[1], jnp.where(pts[0] > pts[1], 0, 1),
                      jnp.where(S.gcheese[0] != S.gcheese[1], jnp.where(S.gcheese[0] > S.gcheese[1], 0, 1),
                                jnp.where(alive_rats[0] != alive_rats[1],
                                          jnp.where(alive_rats[0] > alive_rats[1], 0, 1), coin)))
        r = jnp.where(pts[0] != pts[1], C.WIN_POINTS,
                      jnp.where(S.gcheese[0] != S.gcheese[1], C.WIN_CHEESE,
                                jnp.where(alive_rats[0] != alive_rats[1], C.WIN_ROBOTS, C.WIN_ARBITRARY)))
        return S._replace(key=key), w.astype(i32), r.astype(i32)

    def reap(self, st, S):
        """GameWorld.destroyRobot for every robot whose health dropped to <= 0."""

        def cond(S):
            return (S.alive & (S.hp <= 0)).any()

        def body(S):
            D = S.alive & (S.hp <= 0)
            t = S.team
            for tm in (0, 1):
                S = S._replace(
                    n_baby=S.n_baby.at[tm].add(-(D & (S.rtype == C.BABY) & (t == tm)).sum()),
                    n_king=S.n_king.at[tm].add(-(D & (S.rtype == C.KING) & (t == tm)).sum()))
            king_died = (D & (S.rtype == C.KING)).any()
            cat_died = (D & (S.rtype == C.CAT)).any()
            S = S._replace(num_cats=S.num_cats - (D & (S.rtype == C.CAT)).sum())
            gdead = (S.grid >= 0) & D[jnp.maximum(S.grid, 0)]
            fdead = (S.fly >= 0) & D[jnp.maximum(S.fly, 0)]
            S = S._replace(grid=jnp.where(gdead, -1, S.grid), fly=jnp.where(fdead, -1, S.fly))
            # dropped cheese
            drop = D & (S.rcheese > 0)
            S = S._replace(cheese=S.cheese.at[self.idx(S.x, S.y)].add(jnp.where(drop, S.rcheese, 0)))
            # a dead carried robot frees its carrier
            dc = D & (S.carried_by >= 0)
            S = S._replace(carrying=S.carrying.at[jnp.where(dc, S.carried_by, self.R)].set(-1, mode="drop"))
            # a dead carrier drops what it carried onto its own tile
            pend = D & (S.carrying >= 0)
            pend = pend & S.alive[jnp.maximum(S.carrying, 0)] & ~D[jnp.maximum(S.carrying, 0)]
            S = S._replace(alive=S.alive & ~D, rcheese=jnp.where(D, 0, S.rcheese))

            def dcond(c):
                return c[1].any()

            def dbody(c):
                S, pend = c
                j = jnp.argmax(pend)
                cc = S.carrying[j]
                S = rset(S, cc, True, tsince=0, carried_by=-1, carry_rem=0, x=S.x[j], y=S.y[j])
                S = self.set_ground(S, cc, S.hp[cc] > 0)
                S = self.process_traps(st, S, cc, self.FM[C.BABY, 0], True)
                return S, pend.at[j].set(False)

            S, _ = jax.lax.while_loop(dcond, dbody, (S, pend))
            S = S._replace(carrying=jnp.where(D, -1, S.carrying), carried_by=jnp.where(D, -1, S.carried_by),
                           throw_dir=jnp.where(D, -1, S.throw_dir))
            # win checks (GameWorld.checkWin)
            no_win = S.winner < 0
            a0, b0 = S.n_king[0] == 0, S.n_king[1] == 0
            kill_win = king_died & no_win & (a0 | b0)
            S = S._replace(winner=jnp.where(kill_win, jnp.where(a0, 1, 0), S.winner),
                           win_reason=jnp.where(kill_win, C.WIN_KILL_KINGS, S.win_reason))
            both_dead = king_died & ~no_win & (S.win_reason == C.WIN_KILL_KINGS) & a0 & b0
            cats_gone = cat_died & (S.winner < 0) & S.coop & (S.num_cats == 0)
            S2, w, r = self.tiebreak(S)
            tb = both_dead | cats_gone
            S = S2._replace(winner=jnp.where(tb, w, S.winner), win_reason=jnp.where(tb, r, S.win_reason))
            return S

        return jax.lax.while_loop(cond, body, S)

    # ------------------------------------------------------------------ spawning
    def spawn(self, S, rtype, team, x, y, d, chir, m, cat_path=0):
        free = ~S.alive
        k = jnp.argmax(free)
        ok = m & free.any()
        d = jnp.where(d == C.CENTER,
                      self.direction_to(x, y, jnp.int32((self.mw - 1) // 2), jnp.int32((self.mh - 1) // 2)), d)
        S = rset(S, k, ok, alive=True, rtype=rtype, team=team, x=x, y=y, dir=d, hp=self.HEALTH[rtype],
                 rcheese=0, cd_act=C.COOLDOWN_LIMIT, cd_move=C.COOLDOWN_LIMIT, cd_turn=C.COOLDOWN_LIMIT,
                 chir=chir, order=S.next_order, uid=S.next_uid, carrying=-1, carried_by=-1, carry_rem=0,
                 throw_dir=-1, throw_rem=0, tsince=C.MAX_ROUNDS, last_grabber=-1, traveled=False,
                 rounds_alive=0, cat_path=cat_path, cat_state=0, cat_wp=0, cat_prev_wp=0, cat_turns=0,
                 cat_stuck=0, cat_target=-1, cat_tx=0, cat_ty=0, sleep=0)
        S = S._replace(msg_valid=S.msg_valid.at[k].set(jnp.where(ok, False, S.msg_valid[k])))
        fx, fy, fm = self.footprint(S, k)
        S = S._replace(grid=S.grid.at[jnp.where(fm & ok, self.idx(fx, fy), self.N)].set(k, mode="drop"),
                       next_order=S.next_order + ok, next_uid=S.next_uid + ok)
        tm = jnp.minimum(team, 2)
        S = S._replace(n_baby=S.n_baby.at[tm].add((ok & (rtype == C.BABY)).astype(i32)),
                       n_king=S.n_king.at[tm].add((ok & (rtype == C.KING)).astype(i32)),
                       num_cats=S.num_cats + (ok & (rtype == C.CAT)))
        return S, ok

    def reset(self, key, randomize_rng: bool = False, st: Static = None) -> State:
        """New game.  By default the two java.util.Random streams are seeded like the engine
        (map seed, 1092) so cats and cheese spawns reproduce a fresh engine run exactly;
        randomize_rng=True seeds them from `key` instead (for diverse training games).
        st: the map to play (default sim.static, the first map); in a batch pass sim.static_batch(ids)
        with in_axes=sim.static_axes."""
        st = self.static if st is None else st
        with self.bind(st):
            return self._reset(key, randomize_rng, st)

    def _reset(self, key, randomize_rng, st):
        R, N = self.R, self.N
        zi = jnp.zeros((R,), i32)
        if randomize_rng:
            key, k1, k2 = jax.random.split(key, 3)
            jr_map = J.seed_limbs_jax(jax.random.randint(k1, (), -2 ** 31, 2 ** 31 - 1))
            jr_cat = J.seed_limbs_jax(jax.random.randint(k2, (), -2 ** 31, 2 ** 31 - 1))
        else:
            jr_map, jr_cat = st.jr_seed, jnp.asarray(J.seed_limbs(1092))
        S = State(
            key=key, jr_map=jr_map, jr_cat=jr_cat, round=i32(0), dirt=st.dirt0, cheese=st.cheese0,
            trap=jnp.zeros((2, N), jnp.int8), trap_count=jnp.zeros((2, 2), i32),
            mine_last=jnp.zeros((self.M,), i32), grid=jnp.full((N,), -1, i32), fly=jnp.full((N,), -1, i32),
            gcheese=jnp.array([C.INITIAL_TEAM_CHEESE, C.INITIAL_TEAM_CHEESE, 0], i32),
            dirt_count=jnp.zeros((3,), i32), transferred=jnp.zeros((3,), i32), cat_damage=jnp.zeros((3,), i32),
            collected=jnp.zeros((3,), i32), n_baby=jnp.zeros((3,), i32), n_king=jnp.zeros((3,), i32),
            num_cats=i32(0), coop=jnp.bool_(True), backstab_round=i32(-1), backstabber=i32(-1),
            winner=i32(-1), win_reason=i32(C.WIN_NONE), done=jnp.bool_(False), next_order=i32(0), next_uid=i32(0),
            alive=jnp.zeros((R,), bool), rtype=zi, team=zi, x=zi, y=zi, dir=zi, hp=zi, rcheese=zi, cd_act=zi,
            cd_move=zi, cd_turn=zi, chir=zi, order=jnp.full((R,), BIG), uid=zi - 1, carrying=zi - 1,
            carried_by=zi - 1, carry_rem=zi, throw_dir=zi - 1, throw_rem=zi, tsince=zi, last_grabber=zi - 1,
            traveled=jnp.zeros((R,), bool), rounds_alive=zi, cat_path=zi, cat_state=zi, cat_wp=zi,
            cat_prev_wp=zi, cat_turns=zi, cat_stuck=zi, cat_target=zi - 1, cat_tx=zi, cat_ty=zi, sleep=zi,
            shared=jnp.zeros((2, C.SHARED_ARRAY_SIZE), i32), msg_valid=jnp.zeros((R, self.Q), bool),
            msg_val=jnp.zeros((R, self.Q), i32), msg_round=jnp.zeros((R, self.Q), i32),
            msg_x=jnp.zeros((R, self.Q), i32), msg_y=jnp.zeros((R, self.Q), i32),
            msg_sender=jnp.zeros((R, self.Q), i32), msg_seq=jnp.zeros((R, self.Q), i32), next_msg_seq=i32(0))
        for i in range(st.b_valid.shape[-1]):
            S, _ = self.spawn(S, st.b_type[i], st.b_team[i], st.b_x[i], st.b_y[i], st.b_dir[i], st.b_chir[i],
                              st.b_valid[i], cat_path=st.b_path[i])
        return S

    # ------------------------------------------------------------------ movement
    def can_move(self, st, S, k, d):
        """RobotControllerImpl.assertCanMove (cats may walk onto baby rats, crushing them)."""
        fx, fy, fm = self.footprint(S, k)
        nx, ny = fx + self.DX[d], fy + self.DY[d]
        occ = jnp.where(self.on_map(nx, ny), S.grid[self.idx(nx, ny)], -1)
        crushable = (S.rtype[jnp.maximum(occ, 0)] == C.BABY) & (S.rtype[k] == C.CAT)
        tile_ok = self.on_map(nx, ny) & ((occ < 0) | (occ == k) | crushable) & self.passable(st, S, nx, ny)
        return self.move_ready(S, k) & (d >= 0) & (d < 8) & (tile_ok | ~fm).all()

    def translate(self, S, k, dx, dy, m):
        fx, fy, fm = self.footprint(S, k)
        oi = self.idx(fx, fy)
        clear = fm & m & (S.grid[oi] == k)
        grid = S.grid.at[jnp.where(clear, oi, self.N)].set(-1, mode="drop")
        ni = self.idx(fx + dx, fy + dy)
        grid = grid.at[jnp.where(fm & m, ni, self.N)].set(k, mode="drop")
        S = S._replace(grid=grid)
        S = rset(S, k, m, x=S.x[k] + dx, y=S.y[k] + dy)
        c = S.carrying[k]
        cm = m & (c >= 0)
        return rset(S, jnp.maximum(c, 0), cm, x=S.x[k], y=S.y[k])

    def crush(self, S, k, xs, ys, mask):
        """Kill baby rats (and whatever they carry) under the given tiles (cat move / pounce)."""
        occ = jnp.where(mask & self.on_map(xs, ys), S.grid[self.idx(xs, ys)], -1)
        hit = (occ >= 0) & (occ != k)
        tgt = jnp.where(hit, occ, self.R)
        carried = jnp.where(hit, S.carrying[jnp.maximum(occ, 0)], -1)
        hp = S.hp.at[tgt].set(0, mode="drop")
        hp = hp.at[jnp.where(carried >= 0, carried, self.R)].set(0, mode="drop")
        return S._replace(hp=hp)

    def move(self, st, S, k, d, m):
        ok = m & S.alive[k] & self.can_move(st, S, k, d)
        d = jnp.clip(d, 0, 7)
        fx, fy, fm = self.footprint(S, k)
        S = self.crush(S, k, fx + self.DX[d], fy + self.DY[d], fm & ok & (S.rtype[k] == C.CAT))
        S = self.translate(S, k, self.DX[d], self.DY[d], ok)
        S = self.process_traps(st, S, k, fm, ok)
        base = jnp.where((S.rtype[k] == C.BABY) & (S.dir[k] != d), C.MOVE_STRAFE_COOLDOWN, self.MOVE_CD[S.rtype[k]])
        S = rset(S, k, ok, cd_move=S.cd_move[k] + self.scaled(S, k, base))
        return self.reap(st, S), ok

    def turn(self, S, k, d, m):
        ok = m & S.alive[k] & self.turn_ready(S, k) & (d >= 0) & (d < 8)
        return rset(S, k, ok, dir=d, cd_turn=S.cd_turn[k] + C.TURNING_COOLDOWN), ok

    # ------------------------------------------------------------------ pure validity checks (canX)
    def can_attack(self, st, S, k, tx, ty, spend=0):
        spend = jnp.asarray(spend, i32)
        t = self.robot_at(S, tx, ty)
        tt = jnp.maximum(t, 0)
        is_king = S.rtype[k] == C.KING
        d2 = (S.x[k] - tx) ** 2 + (S.y[k] - ty) ** 2
        return (self.act_ready(S, k) & (S.rtype[k] != C.CAT)
                & self.can_act_loc(S, k, tx, ty, self.VIS_R2[S.rtype[k]])
                & (d2 > 0) & (d2 <= jnp.where(is_king, C.RAT_KING_ATTACK_DISTANCE_SQUARED, C.ATTACK_DISTANCE_SQUARED))
                & self.passable(st, S, tx, ty) & (self.all_cheese(S, k) >= spend) & (spend >= 0)
                & (t >= 0) & (S.team[tt] != S.team[k]))

    def can_pickup(self, S, k, tx, ty):
        return ((S.rtype[k] != C.CAT) & self.can_act_loc(S, k, tx, ty, C.CHEESE_PICK_UP_RADIUS_SQUARED)
                & (S.cheese[self.idx(tx, ty)] > 0) & (S.throw_dir[k] < 0))

    def can_transfer(self, S, k, tx, ty, amount=0):
        t = self.robot_at(S, tx, ty)
        tt = jnp.maximum(t, 0)
        amt = jnp.where(amount > 0, amount, S.rcheese[k])
        return (self.can_act_loc(S, k, tx, ty, C.CHEESE_TRANSFER_RADIUS_SQUARED) & self.act_ready(S, k)
                & (t >= 0) & (t != k) & (amt > 0) & (amt <= S.rcheese[k]) & (S.team[tt] == S.team[k])
                & (S.rtype[k] == C.BABY) & (S.rtype[tt] == C.KING))

    def can_place_dirt(self, st, S, k, tx, ty):
        i = self.idx(tx, ty)
        tm = self.tteam(S, k)
        return (self.act_ready(S, k) & self.can_act_loc(S, k, tx, ty, self.build_r2(S, k))
                & (S.dirt_count[tm] > 0) & (self.all_cheese(S, k) >= C.PLACE_DIRT_CHEESE_COST) & ~st.walls[i]
                & (self.robot_at(S, tx, ty) < 0) & ~S.dirt[i] & ~st.mine_mask[i])

    def can_place_trap(self, st, S, k, tx, ty, kind):
        kind = jnp.asarray(kind, i32)
        i = self.idx(tx, ty)
        tm = self.tteam(S, k)
        ki = kind - 1
        r2 = jnp.where(S.rtype[k] == C.KING, C.RAT_KING_BUILD_DISTANCE_SQUARED, C.BUILD_DISTANCE_SQUARED)
        return (self.act_ready(S, k) & (S.rtype[k] != C.CAT) & self.can_act_loc(S, k, tx, ty, r2)
                & ((kind != C.TRAP_CAT) | self.cat_traps_allowed(S, S.team[k])) & self.passable(st, S, tx, ty)
                & (self.robot_at(S, tx, ty) < 0) & (S.trap[tm % 2, i] == C.TRAP_NONE)
                & (S.trap_count[tm % 2, ki] < jnp.asarray(C.TRAP_MAX)[ki])
                & (self.all_cheese(S, k) >= jnp.asarray(C.TRAP_COST)[ki]) & ~st.mine_mask[i])

    def rat_cost(self, S, team):
        return C.BUILD_ROBOT_BASE_COST + C.BUILD_ROBOT_COST_INCREASE * (S.n_baby[team] // C.NUM_ROBOTS_FOR_COST_INCREASE)

    def can_build(self, st, S, k, tx, ty):
        tm = self.tteam(S, k)
        return ((S.rtype[k] == C.KING) & self.can_act_loc(S, k, tx, ty, C.BUILD_ROBOT_RADIUS_SQUARED)
                & self.act_ready(S, k) & (S.gcheese[tm] >= self.rat_cost(S, tm)) & (self.robot_at(S, tx, ty) < 0)
                & self.passable(st, S, tx, ty) & (~S.alive).any())

    def can_carry(self, S, k, tx, ty):
        t = self.robot_at(S, tx, ty)
        tt = jnp.maximum(t, 0)
        enemy = S.team[tt] != S.team[k]
        recent = enemy & (S.last_grabber[tt] == S.uid[k]) & (S.tsince[tt] < C.SAME_ROBOT_CARRY_COOLDOWN_TURNS)
        grabbable = ~self.can_sense(S, tt, S.x[k], S.y[k]) | ~enemy | (S.hp[tt] + C.HEALTH_GRAB_THRESHOLD < S.hp[k])
        return (self.can_act_loc(S, k, tx, ty, 2) & self.act_ready(S, k) & (S.rtype[k] == C.BABY)
                & (S.carrying[k] < 0) & (jnp.abs(tx - S.x[k]) <= 1) & (jnp.abs(ty - S.y[k]) <= 1)
                & (t >= 0) & (S.rtype[tt] == C.BABY) & (S.throw_dir[tt] < 0) & (t != k) & ~recent & grabbable)

    def can_throw(self, st, S, k):
        d = S.dir[k]
        nx, ny = S.x[k] + self.DX[d], S.y[k] + self.DY[d]
        return (self.act_ready(S, k) & (S.rtype[k] == C.BABY) & (S.carrying[k] >= 0) & self.passable(st, S, nx, ny)
                & (self.robot_at(S, nx, ny) < 0))

    def can_drop(self, st, S, k, d):
        nx, ny = S.x[k] + self.DX[d], S.y[k] + self.DY[d]
        return (self.act_ready(S, k) & (S.rtype[k] == C.BABY) & (S.carrying[k] >= 0) & (d >= 0) & (d < 8)
                & self.passable(st, S, nx, ny) & (self.robot_at(S, nx, ny) < 0))

    def attack(self, st, S, k, tx, ty, spend, m):
        t = self.robot_at(S, tx, ty)
        tt = jnp.maximum(t, 0)
        ok = m & self.can_attack(st, S, k, tx, ty, spend)
        S = rset(S, k, ok, cd_act=S.cd_act[k] + self.scaled(S, k, self.ACTION_CD[S.rtype[k]]))
        S = self.add_cheese(S, k, -spend, ok & (spend > 0))
        dmg = C.RAT_BITE_DAMAGE + jnp.where(spend > 0, jnp.ceil(jnp.sqrt(spend.astype(jnp.float32))).astype(i32), 0)
        tcat = S.rtype[tt] == C.CAT
        tm = self.tteam(S, k)
        S = S._replace(cat_damage=mset(S.cat_damage, tm, S.cat_damage[tm] + jnp.minimum(dmg, S.hp[tt]), ok & tcat))
        S = self.add_hp(S, tt, -dmg, ok)
        S = self.backstab(S, S.team[k], ok & ~tcat)
        return self.reap(st, S)

    def pickup(self, st, S, k, tx, ty, amount, m):
        """pickUpCheese(loc) when amount == 0, else pickUpCheese(loc, amount)."""
        i = self.idx(tx, ty)
        avail = S.cheese[i]
        amt = jnp.where(amount == 0, avail, jnp.clip(amount, 0, avail))
        is_king = S.rtype[k] == C.KING
        ok = m & self.can_pickup(S, k, tx, ty)
        S = S._replace(cheese=mset(S.cheese, i, avail - amt, ok))
        S = self.add_cheese(S, k, amt, ok)
        tm = self.tteam(S, k)
        S = S._replace(collected=mset(S.collected, tm, S.collected[tm] + amt, ok),
                       transferred=mset(S.transferred, tm, S.transferred[tm] + amt, ok & is_king))
        return S

    def transfer(self, st, S, k, tx, ty, amount, m):
        t = self.robot_at(S, tx, ty)
        tt = jnp.maximum(t, 0)
        amt = jnp.where(amount > 0, amount, S.rcheese[k])
        ok = m & self.can_transfer(S, k, tx, ty, amount)
        S = rset(S, k, ok, rcheese=S.rcheese[k] - amt)
        tm = self.tteam(S, k)
        S = S._replace(gcheese=mset(S.gcheese, tm, S.gcheese[tm] + amt, ok),
                       transferred=mset(S.transferred, tm, S.transferred[tm] + amt, ok))
        return rset(S, k, ok, cd_act=S.cd_act[k] + self.scaled(S, k, C.CHEESE_TRANSFER_COOLDOWN))

    def build_r2(self, S, k):
        return jnp.where(S.rtype[k] == C.KING, C.RAT_KING_BUILD_DISTANCE_SQUARED,
                         jnp.where(S.rtype[k] == C.CAT, C.CAT_BUILD_DISTANCE_SQUARED, C.BUILD_DISTANCE_SQUARED))

    def place_dirt(self, st, S, k, tx, ty, m):
        i = self.idx(tx, ty)
        tm = self.tteam(S, k)
        ok = m & self.can_place_dirt(st, S, k, tx, ty)
        S = S._replace(dirt=mset(S.dirt, i, True, ok), dirt_count=mset(S.dirt_count, tm, S.dirt_count[tm] - 1, ok))
        return rset(S, k, ok, cd_act=S.cd_act[k] + self.scaled(S, k, C.DIG_COOLDOWN))

    def can_remove_dirt(self, S, k, tx, ty):
        i = self.idx(tx, ty)
        rat = S.rtype[k] != C.CAT
        return (self.act_ready(S, k) & self.can_act_loc(S, k, tx, ty, self.build_r2(S, k))
                & ~(rat & (self.all_cheese(S, k) < C.DIG_DIRT_CHEESE_COST)) & S.dirt[i])

    def remove_dirt(self, st, S, k, tx, ty, m):
        i = self.idx(tx, ty)
        ok = m & self.can_remove_dirt(S, k, tx, ty)
        rat = S.rtype[k] != C.CAT
        tm = self.tteam(S, k)
        S = S._replace(dirt=mset(S.dirt, i, False, ok),
                       dirt_count=mset(S.dirt_count, tm, S.dirt_count[tm] + 1, ok & rat))
        S = self.add_cheese(S, k, -C.DIG_DIRT_CHEESE_COST, ok & rat)
        cd = self.scaled(S, k, C.DIG_COOLDOWN) + jnp.where(rat, 0, C.CAT_DIG_ADDITIONAL_COOLDOWN)
        return rset(S, k, ok, cd_act=S.cd_act[k] + cd), ok

    def place_trap(self, st, S, k, tx, ty, kind, m):
        i = self.idx(tx, ty)
        tm = self.tteam(S, k)
        ki = kind - 1
        cost = jnp.asarray(C.TRAP_COST)[ki]
        ok = m & self.can_place_trap(st, S, k, tx, ty, kind)
        S = rset(S, k, ok, cd_act=S.cd_act[k] + self.scaled(S, k, jnp.asarray(C.TRAP_ACTION_CD)[ki]))
        S = self.add_cheese(S, k, -cost, ok)
        return S._replace(trap=S.trap.at[tm % 2, i].set(jnp.where(ok, kind.astype(jnp.int8), S.trap[tm % 2, i])),
                          trap_count=S.trap_count.at[tm % 2, ki].add(ok.astype(i32)))

    def remove_trap(self, st, S, k, tx, ty, kind, m):
        i = self.idx(tx, ty)
        tm = self.tteam(S, k) % 2
        r2 = jnp.where(S.rtype[k] == C.KING, C.RAT_KING_BUILD_DISTANCE_SQUARED, C.BUILD_DISTANCE_SQUARED)
        ok = (m & (S.rtype[k] != C.CAT) & self.can_act_loc(S, k, tx, ty, r2) & (S.trap[tm, i] == kind))
        return S._replace(trap=S.trap.at[tm, i].set(jnp.where(ok, jnp.int8(C.TRAP_NONE), S.trap[tm, i])),
                          trap_count=S.trap_count.at[tm, kind - 1].add(-ok.astype(i32)))

    def build_rat(self, st, S, k, tx, ty, m):
        tm = self.tteam(S, k)
        cost = self.rat_cost(S, tm)
        ok = m & self.can_build(st, S, k, tx, ty)
        S = self.add_cheese(S, k, -cost, ok)
        S = rset(S, k, ok, cd_act=S.cd_act[k] + C.BUILD_ROBOT_COOLDOWN)
        S, _ = self.spawn(S, i32(C.BABY), S.team[k], tx, ty, S.dir[k], S.chir[k], ok)
        return S

    def drop_carried(self, st, S, k, c, x, y, m):
        """InternalRobot.getDropped for robot c landing on (x, y)."""
        c = jnp.maximum(c, 0)
        S = rset(S, c, m, tsince=0, carried_by=-1, carry_rem=0, x=x, y=y)
        S = self.set_ground(S, c, m & (S.hp[c] > 0))
        return self.process_traps(st, S, c, self.FM[C.BABY, 0], m & (S.hp[c] > 0))

    def carry(self, st, S, k, tx, ty, m):
        t = self.robot_at(S, tx, ty)
        tt = jnp.maximum(t, 0)
        enemy = S.team[tt] != S.team[k]
        ok = m & self.can_carry(S, k, tx, ty)
        ti = self.idx(S.x[tt], S.y[tt])
        S = rset(S, k, ok, carrying=tt)
        S = rset(S, tt, ok, tsince=0, carried_by=k, last_grabber=S.uid[k])
        S = S._replace(grid=mset(S.grid, ti, -1, ok & (S.grid[ti] == tt)))
        c2 = S.carrying[tt]
        S = self.drop_carried(st, S, tt, c2, S.x[tt], S.y[tt], ok & (c2 >= 0))
        S = rset(S, tt, ok, carrying=-1, x=S.x[k], y=S.y[k], carry_rem=C.MAX_CARRY_DURATION)
        S = self.backstab(S, S.team[k], ok & enemy)
        S = rset(S, k, ok, cd_act=S.cd_act[k] + self.scaled(S, k, C.THROW_RAT_COOLDOWN))
        return self.reap(st, S)

    def drop(self, st, S, k, d, m):
        nx, ny = S.x[k] + self.DX[d], S.y[k] + self.DY[d]
        c = S.carrying[k]
        ok = m & self.can_drop(st, S, k, d)
        S = self.drop_carried(st, S, k, c, nx, ny, ok)
        S = rset(S, k, ok, carrying=-1)
        S = rset(S, k, ok, cd_act=S.cd_act[k] + self.scaled(S, k, C.THROW_RAT_COOLDOWN))
        return self.reap(st, S)

    # --- flight (InternalRobot.travelFlying / hitGround / hitTarget) ---
    def land(self, st, S, k, cd, m):
        i = self.idx(S.x[k], S.y[k])
        S = S._replace(fly=mset(S.fly, i, -1, m & (S.fly[i] == k)))
        up = m & (S.hp[k] > 0)
        S = self.set_ground(S, k, up)
        S = self.process_traps(st, S, k, self.FM[C.BABY, 0], up)
        return rset(S, k, m, cd_move=S.cd_move[k] + cd, cd_act=S.cd_act[k] + cd, cd_turn=S.cd_turn[k] + cd)

    def hit_ground(self, st, S, k, m):
        S = rset(S, k, m, tsince=0, throw_dir=-1, throw_rem=0)
        S = self.add_hp(S, k, -C.THROW_DAMAGE, m)
        return self.land(st, S, k, C.HIT_GROUND_COOLDOWN, m)

    def hit_target(self, st, S, k, second, m):
        d = jnp.maximum(S.throw_dir[k], 0)
        dmg = C.THROW_DAMAGE + C.THROW_DAMAGE_PER_TILE * (C.TILES_FLOWN_PER_TURN * S.throw_rem[k] + (0 if second else 1))
        nx, ny = S.x[k] + self.DX[d], S.y[k] + self.DY[d]
        g = self.robot_at(S, nx, ny)
        f = self.fly_at(S, nx, ny)
        S = self.add_hp(S, g, -dmg, m & (g >= 0))
        S = rset(S, jnp.maximum(f, 0), m & (g < 0) & (f >= 0), throw_rem=1)
        S = rset(S, k, m, throw_dir=-1, throw_rem=0)
        S = self.add_hp(S, k, -dmg, m)
        return self.land(st, S, k, C.HIT_TARGET_COOLDOWN, m)

    def travel(self, st, S, k, second, m):
        go = m & (S.throw_dir[k] >= 0) & (S.hp[k] > 0) & S.alive[k]
        d = jnp.maximum(S.throw_dir[k], 0)
        nx, ny = S.x[k] + self.DX[d], S.y[k] + self.DY[d]
        on = self.on_map(nx, ny)
        S = self.hit_ground(st, S, k, go & ~on)
        g = self.robot_at(S, nx, ny)
        gg = jnp.maximum(g, 0)
        cat_hit = go & on & (g >= 0) & (S.rtype[gg] == C.CAT)
        i = self.idx(S.x[k], S.y[k])
        S = S._replace(fly=mset(S.fly, i, -1, cat_hit & (S.fly[i] == k)))
        S = rset(S, k, cat_hit, hp=0)
        S = rset(S, gg, cat_hit, sleep=C.CAT_SLEEP_TIME)
        blocked = go & on & ~cat_hit & ((g >= 0) | ~self.passable(st, S, nx, ny))
        S = self.hit_target(st, S, k, second, blocked)
        free = go & on & ~cat_hit & ~blocked
        ni = self.idx(nx, ny)
        S = S._replace(fly=mset(S.fly, i, -1, free & (S.fly[i] == k)))
        S = S._replace(fly=mset(S.fly, ni, k, free))
        return rset(S, k, free, x=nx, y=ny)

    def throw(self, st, S, k, m):
        d = S.dir[k]
        nx, ny = S.x[k] + self.DX[d], S.y[k] + self.DY[d]
        c = S.carrying[k]
        cc = jnp.maximum(c, 0)
        ok = m & self.can_throw(st, S, k)
        S = rset(S, k, ok, cd_act=S.cd_act[k] + self.scaled(S, k, C.THROW_RAT_COOLDOWN))
        S = rset(S, cc, ok, tsince=0, carried_by=-1, carry_rem=0, throw_dir=d, throw_rem=C.THROW_DURATION,
                 x=S.x[k], y=S.y[k])
        S = self.travel(st, S, cc, False, ok)
        S = self.travel(st, S, cc, True, ok)
        S = rset(S, cc, ok, traveled=True)
        S = rset(S, k, ok, carrying=-1)
        return self.reap(st, S)

    def become_king(self, st, S, k, m):
        tm = self.tteam(S, k)
        nk = S.n_king[tm]
        xs, ys = S.x[k] + self.DX, S.y[k] + self.DY  # 9 tiles incl. centre
        occ = jnp.where(self.on_map(xs, ys), S.grid[self.idx(xs, ys)], -1)
        oc = jnp.maximum(occ, 0)
        has = occ >= 0
        ally_baby = has & (S.team[oc] == S.team[k]) & (S.rtype[oc] == C.BABY)
        ok = (m & self.act_ready(S, k) & (S.team[k] < 2) & (S.gcheese[tm] >= C.RAT_KING_UPGRADE_CHEESE_COST)
              & (nk < C.MAX_RAT_KINGS) & ~((nk >= C.MAX_RAT_KINGS_AFTER_CUTOFF) & (S.round > C.RAT_KING_CUTOFF_ROUND))
              & self.on_map(xs, ys).all() & ~(has & (S.rtype[oc] != C.BABY)).any()
              & self.passable(st, S, xs, ys).all() & (ally_baby.sum() >= 7))
        health = jnp.where(has & (S.team[oc] == S.team[k]), S.hp[oc], 0).sum()
        nb = has & (oc != k) & ok
        car = jnp.where(nb, S.carrying[oc], -1)
        absorbed = jnp.where(nb, S.rcheese[oc], 0).sum() + jnp.where(car >= 0, S.rcheese[jnp.maximum(car, 0)], 0).sum()
        rc = S.rcheese.at[jnp.where(nb, oc, self.R)].set(0, mode="drop")
        rc = rc.at[jnp.where(car >= 0, car, self.R)].set(0, mode="drop")
        hp = S.hp.at[jnp.where(nb, oc, self.R)].set(0, mode="drop")
        hp = hp.at[jnp.where(car >= 0, car, self.R)].set(0, mode="drop")
        own_c = S.carrying[k]
        hp = hp.at[jnp.where(ok & (own_c >= 0), own_c, self.R)].set(0, mode="drop")
        S = S._replace(rcheese=rc, hp=hp,
                       grid=S.grid.at[jnp.where(ok, self.idx(xs, ys), self.N)].set(k, mode="drop"))
        gain = absorbed - C.RAT_KING_UPGRADE_CHEESE_COST + S.rcheese[k]
        S = S._replace(gcheese=mset(S.gcheese, tm, S.gcheese[tm] + gain, ok),
                       n_king=mset(S.n_king, tm, nk + 1, ok))  # n_baby is not decremented (engine behaviour)
        S = rset(S, k, ok, rcheese=0, rtype=C.KING, hp=jnp.minimum(health, C.HEALTH[C.KING]))
        entered = self.FM[C.KING, 0].at[4].set(False)  # all but the centre tile
        S = self.process_traps(st, S, k, entered, ok)
        return self.reap(st, S)

    def do_action(self, st, S, k, typ, tgt, spend, m):
        tgt = jnp.clip(tgt, 0, C.NUM_TARGETS - 1)
        tx, ty = S.x[k] + self.TDX[tgt], S.y[k] + self.TDY[tgt]
        m = m & S.alive[k] & (typ >= 1) & (typ < C.NUM_ACT_TYPES)
        drop_dir = jnp.where((jnp.abs(self.TDX[tgt]) <= 1) & (jnp.abs(self.TDY[tgt]) <= 1),
                             self.direction_to(i32(0), i32(0), self.TDX[tgt], self.TDY[tgt]), -1)
        S = self.attack(st, S, k, tx, ty, spend, m & (typ == C.ACT_ATTACK))
        S = self.pickup(st, S, k, tx, ty, spend, m & (typ == C.ACT_PICKUP))
        S = self.transfer(st, S, k, tx, ty, spend, m & (typ == C.ACT_TRANSFER))
        S = self.place_dirt(st, S, k, tx, ty, m & (typ == C.ACT_PLACE_DIRT))
        S, _ = self.remove_dirt(st, S, k, tx, ty, m & (typ == C.ACT_REMOVE_DIRT))
        S = self.place_trap(st, S, k, tx, ty, i32(C.TRAP_RAT), m & (typ == C.ACT_PLACE_RAT_TRAP))
        S = self.place_trap(st, S, k, tx, ty, i32(C.TRAP_CAT), m & (typ == C.ACT_PLACE_CAT_TRAP))
        S = self.build_rat(st, S, k, tx, ty, m & (typ == C.ACT_BUILD_RAT))
        S = self.carry(st, S, k, tx, ty, m & (typ == C.ACT_CARRY))
        S = self.throw(st, S, k, m & (typ == C.ACT_THROW))
        S = self.drop(st, S, k, drop_dir, m & (typ == C.ACT_DROP))
        S = self.become_king(st, S, k, m & (typ == C.ACT_BECOME_KING))
        S = self.remove_trap(st, S, k, tx, ty, i32(C.TRAP_RAT), m & (typ == C.ACT_REMOVE_RAT_TRAP))
        S = self.remove_trap(st, S, k, tx, ty, i32(C.TRAP_CAT), m & (typ == C.ACT_REMOVE_CAT_TRAP))
        return S

    # ------------------------------------------------------------------ cats (scripted, InternalRobot.processEndOfTurn)
    def cat_corner(self, S, k):
        c = self.CAT_CORNER[S.chir[k]]
        return S.x[k] + c[0], S.y[k] + c[1]

    def cat_rand_dir(self, S, m):
        """nonCenterDirections[rand.nextInt(8)] on the shared static cat RNG, drawn only where m."""
        js, v = J.next_int_bound_pow2(S.jr_cat, 8)
        return S._replace(jr_cat=jnp.where(m, js, S.jr_cat)), self.NONCENTER[v]

    def bfs_dir(self, st, S, k, tx, ty, m):
        cx, cy = self.cat_corner(S, k)
        d = st.bfs[st.map_id, S.chir[k], self.idx(tx, ty), self.idx(cx, cy)].astype(i32)
        fb = self.direction_to(cx, cy, tx, ty)
        d = jnp.where((d < 0) | (d == C.CENTER), fb, d)
        S, r = self.cat_rand_dir(S, m & (d == C.CENTER))
        return S, jnp.where(d == C.CENTER, r, d)

    def can_attack_cat(self, st, S, k, tx, ty):
        t = self.robot_at(S, tx, ty)
        return (self.act_ready(S, k) & self.can_act_loc(S, k, tx, ty, self.VIS_R2[C.CAT])
                & self.passable(st, S, tx, ty) & (t >= 0) & (S.team[jnp.maximum(t, 0)] != S.team[k]))

    def scratch(self, st, S, k, tx, ty, m):
        t = self.robot_at(S, tx, ty)
        S = rset(S, k, m, cd_act=S.cd_act[k] + C.ACTION_CD[C.CAT])
        S = self.add_hp(S, t, -C.CAT_SCRATCH_DAMAGE, m)
        return self.reap(st, S)

    def can_pounce(self, st, S, k, tx, ty):
        """InternalRobot.canPounce -> (ok, dx, dy)."""
        x, y = S.x[k], S.y[k]
        bl = (x + 0.5 - tx) ** 2 + (y + 0.5 - ty) ** 2
        base = (self.move_ready(S, k) & (bl <= C.CAT_POUNCE_MAX_DISTANCE_SQUARED) & self.passable(st, S, tx, ty))
        fx, fy, fm = self.footprint(S, k)
        offx, offy = (fx - x)[:4], (fy - y)[:4]
        dxs = -offx + (tx - x)  # translation putting part p on the target
        dys = -offy + (ty - y)
        lx = fx[None, :4] + dxs[:, None]  # [candidate, part]
        ly = fy[None, :4] + dys[:, None]
        occ = jnp.where(self.on_map(lx, ly), S.grid[self.idx(lx, ly)], -1)
        ot = S.rtype[jnp.maximum(occ, 0)]
        bad = (occ >= 0) & ((ot == C.CAT) | (ot == C.KING))
        valid = (self.on_map(lx, ly) & self.passable(st, S, lx, ly) & ~bad).all(axis=1)
        j = jnp.argmax(valid)
        return base & valid.any(), dxs[j], dys[j]

    def pounce(self, st, S, k, dx, dy, m):
        fx, fy, fm = self.footprint(S, k)
        S = self.crush(S, k, fx + dx, fy + dy, fm & m)
        S = self.translate(S, k, dx, dy, m)
        S = self.process_traps(st, S, k, fm, m)
        S = rset(S, k, m, cd_move=S.cd_move[k] + 2 * C.MOVE_CD[C.CAT])
        return self.reap(st, S)

    def cat_dig_or_attack(self, st, S, k, d, m, attack_too):
        """Try each footprint part in order: remove dirt in front of it, else (explore) attack it."""
        fx, fy, _ = self.footprint(S, k)
        acted = jnp.bool_(False)
        for p in range(4):
            nx, ny = fx[p] + self.DX[d], fy[p] + self.DY[d]
            try_dig = m & ~acted & self.can_remove_dirt(S, k, nx, ny)
            S, dug = self.remove_dirt(st, S, k, nx, ny, try_dig)
            if attack_too:
                try_atk = m & ~acted & ~try_dig & self.can_attack_cat(st, S, k, nx, ny)
                S = self.scratch(st, S, k, nx, ny, try_atk)
                acted = acted | dug | try_atk
            else:
                acted = acted | dug
        return S, acted

    def cat_turn(self, st, S, k, key, m):
        sleeping = S.sleep[k] > 0
        S = rset(S, k, m & sleeping, sleep=S.sleep[k] - 1)
        act = m & ~sleeping & S.alive[k]
        need = act & (S.dir[k] == C.CENTER)
        S, r = self.cat_rand_dir(S, need)
        S = rset(S, k, need, dir=r)

        # ---------------- EXPLORE
        explore = act & (S.cat_state[k] == 0)
        spin_rand = explore & (S.cat_stuck[k] >= 4)
        S, r = self.cat_rand_dir(S, spin_rand)
        S, _ = self.turn(S, k, r, spin_rand)
        plan = explore & (S.cat_stuck[k] == 0)
        path = S.cat_path[k]
        L = st.cat_wp_len[path]
        cur, prev = S.cat_wp[k], S.cat_prev_wp[k]
        cx, cy = self.cat_corner(S, k)
        wp = st.cat_wps[path, cur]
        at_wp = (cx == wp % self.W) & (cy == wp // self.W)
        advance = plan & at_wp & (cur == prev)
        to_attack = plan & at_wp & (cur != prev)
        S = rset(S, k, advance, cat_wp=(cur + 1) % L)
        S = rset(S, k, to_attack, cat_prev_wp=cur, cat_state=1)
        go = explore & ~to_attack
        tgt = st.cat_wps[path, S.cat_wp[k]]
        S, nd = self.bfs_dir(st, S, k, tgt % self.W, tgt // self.W, plan & ~to_attack)
        S = rset(S, k, plan & ~to_attack, dir=nd)
        d = S.dir[k]
        S, moved = self.move(st, S, k, d, go & self.can_move(st, S, k, d))
        S = rset(S, k, moved, cat_stuck=0)
        blocked = go & ~moved
        S, acted = self.cat_dig_or_attack(st, S, k, d, blocked, attack_too=True)
        cx, cy = self.cat_corner(S, k)
        pok, pdx, pdy = self.can_pounce(st, S, k, cx + 2 * self.DX[d], cy + 2 * self.DY[d])
        do_p = blocked & ~acted & pok
        S = self.pounce(st, S, k, pdx, pdy, do_p)
        stuck = blocked & ~acted & ~do_p
        S = rset(S, k, blocked, cat_stuck=jnp.where(stuck, S.cat_stuck[k] + 1, 0))

        # ---------------- ATTACK
        attack = act & (S.cat_state[k] == 1) & ~to_attack
        S = rset(S, k, attack, cat_turns=S.cat_turns[k] + 1)
        leave = attack & (S.cat_turns[k] > 8)
        S = rset(S, k, leave, cat_turns=0, cat_state=0)
        hunt = attack & ~leave
        # oldest squeak in the inbox, then the inbox is cleared (the cat turns toward it after sensing)
        has_msg, mx, my = self.front_message(S, k)
        S = S._replace(msg_valid=S.msg_valid.at[k].set(jnp.where(hunt, False, S.msg_valid[k])))
        # senseNearbyRobots: robots with a footprint tile within r^2 17 of the cat and inside its cone
        rx = S.x[:, None] + self.FDX[S.rtype, S.chir]
        ry = S.y[:, None] + self.FDY[S.rtype, S.chir]
        rm = self.FM[S.rtype, S.chir]
        in_circle = ((rx - S.x[k]) ** 2 + (ry - S.y[k]) ** 2 <= C.VISION_R2[C.CAT]) & rm
        sensed = (in_circle & jax.vmap(jax.vmap(lambda a, b: self.can_sense(S, k, a, b)))(rx, ry)).any(axis=1)
        sq_dir = self.direction_to(S.x[k], S.y[k], mx, my)
        S = rset(S, k, hunt & has_msg & (sq_dir != C.CENTER), dir=sq_dir)
        on_ground = S.alive & (S.carried_by < 0) & (S.throw_dir < 0)
        rat = (S.rtype != C.CAT) & on_ground & sensed
        # iteration order of GameWorld.getAllLocationsWithinRadiusSquared (x-major, flipped for chirality 1)
        flip_x = (S.chir[k] == 1) & (self.sym != C.SYM_HORIZONTAL)
        flip_y = (S.chir[k] == 1) & (self.sym != C.SYM_VERTICAL)
        kx = jnp.where(flip_x, -rx, rx)
        ky = jnp.where(flip_y, -ry, ry)
        tile_key = jnp.where(in_circle, kx * 1000 + ky, BIG)
        robot_key = tile_key.min(axis=1)
        keep = rat & (S.uid == S.cat_target[k]) & (S.cat_target[k] >= 0)
        kept = keep.any()
        last = jnp.argmax(jnp.where(rat, robot_key, -BIG))
        found = kept | rat.any()
        tslot = jnp.where(kept, jnp.argmax(keep), last)
        # a kept target is tracked through the RobotInfo captured when it was picked, i.e. its old location
        S = rset(S, k, hunt & ~kept, cat_tx=S.x[tslot], cat_ty=S.y[tslot])
        S = rset(S, k, hunt, cat_target=jnp.where(found, S.uid[tslot], -1))
        tx, ty = S.cat_tx[k], S.cat_ty[k]
        has_t = hunt & found
        can_atk = has_t & self.can_attack_cat(st, S, k, tx, ty)
        S = self.scratch(st, S, k, tx, ty, can_atk)
        pok, pdx, pdy = self.can_pounce(st, S, k, tx, ty)
        do_p = has_t & ~can_atk & pok
        S = self.pounce(st, S, k, pdx, pdy, do_p)
        chase = has_t & ~can_atk & ~do_p
        S, nd = self.bfs_dir(st, S, k, tx, ty, chase)
        S = rset(S, k, chase, dir=nd)
        d = S.dir[k]
        S, moved = self.move(st, S, k, d, chase & self.can_move(st, S, k, d))
        S = rset(S, k, moved, cat_stuck=0)
        S, _ = self.cat_dig_or_attack(st, S, k, d, chase & ~moved, attack_too=False)
        spin = hunt & ~can_atk & ~do_p & ~moved
        nd = jnp.where(S.chir[k] == 0, (S.dir[k] + 1) % 8, (S.dir[k] + 7) % 8)
        S, _ = self.turn(S, k, nd, spin)
        return S

    # ------------------------------------------------------------------ turns and rounds
    def begin_turn(self, st, S, k, m):
        is_baby = S.rtype[k] == C.BABY
        # being carried
        cb = m & is_baby & (S.carried_by[k] >= 0)
        g = jnp.maximum(S.carried_by[k], 0)
        expire = cb & (S.carry_rem[k] == 0)
        dx, dy = S.x[g] + self.DX[S.dir[k]], S.y[g] + self.DY[S.dir[k]]
        free = self.passable(st, S, dx, dy) & (self.robot_at(S, dx, dy) < 0)
        S = rset(S, g, expire & free, carrying=-1)
        S = self.drop_carried(st, S, k, k, dx, dy, expire & free)
        swap = expire & ~free
        gi = self.idx(S.x[g], S.y[g])
        S = rset(S, k, swap, carrying=g, carried_by=-1, x=S.x[g], y=S.y[g])
        S = rset(S, g, swap, carried_by=k, carrying=-1, carry_rem=C.MAX_CARRY_DURATION)
        S = S._replace(grid=mset(S.grid, gi, k, swap))
        follow = cb & (S.carry_rem[k] > 0)
        S = rset(S, k, follow, x=S.x[g], y=S.y[g], carry_rem=S.carry_rem[k] - 1)
        S = self.reap(st, S)
        # in flight
        th = m & S.alive[k] & is_baby & (S.throw_dir[k] >= 0)
        S = rset(S, k, th, throw_rem=S.throw_rem[k] - 1)
        S = self.hit_ground(st, S, k, th & (S.throw_rem[k] == 0))
        fl = th & (S.throw_rem[k] > 0)
        S = self.travel(st, S, k, False, fl & ~S.traveled[k])
        S = self.travel(st, S, k, True, fl & ~S.traveled[k])
        S = self.hit_ground(st, S, k, fl & S.alive[k] & (S.throw_dir[k] >= 0) & (S.throw_rem[k] == 1))
        S = self.reap(st, S)
        # cooldowns
        sleeping_cat = (S.rtype[k] == C.CAT) & (S.sleep[k] > 0)
        cool = m & S.alive[k] & (S.carried_by[k] < 0) & (S.throw_dir[k] < 0) & ~sleeping_cat
        return rset(S, k, cool, cd_act=jnp.maximum(S.cd_act[k] - C.COOLDOWNS_PER_TURN, 0),
                    cd_turn=jnp.maximum(S.cd_turn[k] - C.COOLDOWNS_PER_TURN, 0),
                    cd_move=jnp.maximum(S.cd_move[k] - C.COOLDOWNS_PER_TURN, 0))

    # ------------------------------------------------------------------ communication
    def squeak(self, S, k, content, m):
        """GameWorld.squeak: deliver to ground robots within r^2 16 that are cats or teammates."""
        x, y = S.x[k], S.y[k]
        wx = x + jnp.repeat(jnp.arange(-4, 5), 9)
        wy = y + jnp.tile(jnp.arange(-4, 5), 9)
        inside = self.on_map(wx, wy) & ((wx - x) ** 2 + (wy - y) ** 2 <= C.SQUEAK_RADIUS_SQUARED)
        occ = jnp.where(inside, S.grid[self.idx(wx, wy)], -1)
        oc = jnp.maximum(occ, 0)
        ok_r = m & (occ >= 0) & (occ != k) & ((S.rtype[oc] == C.CAT) | (S.team[oc] == S.team[k]))
        rcv = jnp.zeros((self.R,), bool).at[jnp.where(ok_r, occ, self.R)].set(True, mode="drop")
        pos = jnp.argmin(S.msg_valid, axis=1)  # first free slot
        put = rcv & ~S.msg_valid.all(axis=1)
        rows = jnp.arange(self.R)

        def w(a, v):
            return a.at[rows, pos].set(jnp.where(put, v, a[rows, pos]))

        return S._replace(msg_valid=w(S.msg_valid, True), msg_val=w(S.msg_val, content),
                          msg_round=w(S.msg_round, S.round), msg_x=w(S.msg_x, x), msg_y=w(S.msg_y, y),
                          msg_sender=w(S.msg_sender, S.uid[k]), msg_seq=w(S.msg_seq, S.next_msg_seq),
                          next_msg_seq=S.next_msg_seq + m)

    def write_shared(self, S, k, index, value, m):
        ok = (m & (S.rtype[k] == C.KING) & (index >= 0) & (index < C.SHARED_ARRAY_SIZE) & (value >= 0)
              & (value <= C.COMM_ARRAY_MAX_VALUE) & (S.team[k] < 2))
        tm = jnp.minimum(S.team[k], 1)
        ix = jnp.clip(index, 0, C.SHARED_ARRAY_SIZE - 1)
        return S._replace(shared=S.shared.at[tm, ix].set(jnp.where(ok, value, S.shared[tm, ix])))

    def front_message(self, S, k):
        """Oldest unexpired squeak in robot k's inbox -> (exists, x, y)."""
        v = S.msg_valid[k]
        j = jnp.argmin(jnp.where(v, S.msg_seq[k], BIG))
        return v.any(), S.msg_x[k, j], S.msg_y[k, j]

    def player_turn(self, st, S, k, steps, m):
        """Run up to K steps [op, arg, val] in order, each checked like the engine's canX at that moment."""
        m = m & S.alive[k] & (S.team[k] < 2)

        def body(i, c):
            S, sent, quit = c
            op, arg, val = steps[i, C.S_OP], steps[i, C.S_ARG], steps[i, C.S_VAL]
            live = m & S.alive[k] & ~quit
            S, _ = self.turn(S, k, arg, live & (op == C.OP_TURN))
            S, _ = self.move(st, S, k, arg, live & (op == C.OP_MOVE))
            S = self.do_action(st, S, k, op, arg, val, live)
            sq = live & (op == C.OP_SQUEAK) & (sent < C.MAX_MESSAGES_SENT_ROBOT)
            S = self.squeak(S, k, val, sq)
            S = self.write_shared(S, k, arg, val, live & (op == C.OP_WRITE_SHARED))
            return S, sent + sq, quit | (live & (op == C.OP_DISINTEGRATE))

        # only loop up to the last non-empty step (under vmap: the longest list in the batch)
        used = steps[:, C.S_OP] != C.OP_NONE
        n = jnp.where(used.any(), steps.shape[0] - jnp.argmax(used[::-1]), 0)
        S, _, quit = jax.lax.fori_loop(0, jnp.where(m, n, 0), body, (S, i32(0), jnp.bool_(False)))
        return S, quit

    def end_turn(self, st, S, k, key, m):
        m = m & S.alive[k]
        S = rset(S, k, m & (S.carried_by[k] < 0) & (S.throw_dir[k] < 0), tsince=S.tsince[k] + 1)
        tm = self.tteam(S, k)
        king = m & (S.rtype[k] == C.KING) & (S.n_king[tm] > 0)
        starving = S.gcheese[tm] < C.RAT_KING_CHEESE_CONSUMPTION
        S = self.add_hp(S, k, -C.RAT_KING_HEALTH_LOSS, king & starving)
        S = S._replace(gcheese=mset(S.gcheese, tm, S.gcheese[tm] - C.RAT_KING_CHEESE_CONSUMPTION, king & ~starving))
        S = self.reap(st, S)
        S = self.cat_turn(st, S, k, key, m & (S.rtype[k] == C.CAT))
        return rset(S, k, m & S.alive[k], rounds_alive=S.rounds_alive[k] + 1)

    def spawn_cheese(self, st, S):
        """GameWorld.spawnCheese for every mine (run once per round)."""
        if self.M == 0:
            return S

        def body(j, S):
            mi, pj = st.mines[j], st.mine_pair[j]
            pi = st.mines[pj]
            real = j < st.n_mines  # padding mines (multi-map Sims) draw nothing
            js, f = J.next_float_bits(S.jr_map)
            spawn = real & (f < st.mine_thresh[jnp.clip(S.round - S.mine_last[j], 0, C.MAX_ROUNDS)])
            r = C.SQ_CHEESE_SPAWN_RADIUS
            js2, dx = J.next_int_range(js, -r, r + 1)
            js2, dy = J.next_int_range(js2, -r, r + 1)
            S = S._replace(jr_map=jnp.where(real, jnp.where(spawn, js2, js), S.jr_map))
            pdx = jnp.where(self.sym == C.SYM_HORIZONTAL, dx, -dx)
            pdy = jnp.where(self.sym == C.SYM_VERTICAL, dy, -dy)
            mx, my = mi % self.W, mi // self.W
            px, py = pi % self.W, pi // self.W
            ok = (self.on_map(mx + dx, my + dy) & self.on_map(px + pdx, py + pdy)
                  & ~st.walls[self.idx(mx + dx, my + dy)] & ~st.walls[self.idx(px + pdx, py + pdy)])
            a = jnp.where(ok, self.idx(mx + dx, my + dy), mi)
            b = jnp.where(ok, self.idx(px + pdx, py + pdy), pi)
            last = S.mine_last.at[j].set(jnp.where(spawn, S.round, S.mine_last[j]))
            last = last.at[pj].set(jnp.where(spawn, S.round, last[pj]))
            add = jnp.where(spawn, C.CHEESE_SPAWN_AMOUNT, 0)
            return S._replace(mine_last=last, cheese=S.cheese.at[a].add(add).at[b].add(add))

        return jax.lax.fori_loop(0, self.M, body, S)

    def robot_turn(self, st, S, k, a, key, m):
        S = self.begin_turn(st, S, k, m)
        return self.finish_turn(st, S, k, a, key, m)

    def finish_turn(self, st, S, k, a, key, m):
        """Player actions and end-of-turn processing (begin_turn must already have run)."""
        if a.ndim == 1:  # legacy [6] action vector
            a = legacy_to_steps(a, self.K)
        S, quit = self.player_turn(st, S, k, a, m)
        S = self.end_turn(st, S, k, key, m)
        # disintegrate(): GameWorld.updateRobot destroys a terminated robot after processEndOfTurn
        S = rset(S, k, quit & S.alive[k], hp=0)
        return self.reap(st, S)

    SNAP_FIELDS = ("x", "y", "hp", "dir", "rcheese", "cd_move", "cd_act", "cd_turn", "rtype", "uid", "order")

    def step_fn(self, st: Static, S: State, action_fn: Callable, snapshot: bool = False, mem=None):
        """Play one round. action_fn(S, slot) -> int32[K, 3] steps (or a legacy int32[6]) is evaluated at each robot's turn.

        With snapshot=True also returns {field: int32[R]} holding each robot's state right after its
        own turn this round (what the engine writes to replays); -1 for robots that did not act.

        With mem (any pytree, e.g. per-robot policy memory), action_fn is called as
        action_fn(S, slot, mem) -> (steps, mem) and mem is threaded through every robot's turn;
        the result then also includes the updated mem: (S, mem) or (S, snaps, mem).

        On a multi-map Sim, st is the game's own map (sim.static_batch(ids) under vmap with
        in_axes=sim.static_axes); inside action_fn, sim.current_static is that same Static.
        """
        with self.bind(st):
            return self._step_fn(st, S, action_fn, snapshot, mem)

    def _step_fn(self, st, S, action_fn, snapshot, mem):
        S0 = S
        S = S._replace(round=S.round + 1)
        S = S._replace(msg_valid=S.msg_valid & (S.msg_round > S.round - C.MESSAGE_ROUND_DURATION))
        S = self.spawn_cheese(st, S)
        limit = S.next_order
        perm = jnp.argsort(jnp.where(S.alive, S.order, BIG))
        n_run = (S.alive & (S.order < limit)).sum()
        key, rkey = jax.random.split(S.key)
        S = S._replace(key=key)

        snaps = {f: jnp.full((self.R,), -1, i32) for f in self.SNAP_FIELDS}

        def body(i, c):
            S, snaps, mem = c
            k = perm[i]
            run = S.alive[k] & (S.order[k] < limit)
            # player code runs after processBeginningOfTurn (cooldowns ticked, carried rats dropped, ...)
            S = self.begin_turn(st, S, k, run)
            if mem is None:
                a = action_fn(S, k)
            else:
                a, new_mem = action_fn(S, k, mem)
                mem = jax.tree_util.tree_map(lambda n, o: jnp.where(run, n, o), new_mem, mem)
            S = self.finish_turn(st, S, k, a, jax.random.fold_in(rkey, i), run)
            if snapshot:
                snaps = {f: mset(v, k, getattr(S, f)[k], run) for f, v in snaps.items()}
            return S, snaps, mem

        S, snaps, mem = jax.lax.fori_loop(0, n_run, body, (S, snaps, mem))
        S = S._replace(traveled=jnp.zeros_like(S.traveled))
        timeout = (S.round >= C.MAX_ROUNDS) & (S.winner < 0)
        S2, w, r = self.tiebreak(S)
        S = S2._replace(winner=jnp.where(timeout, w, S.winner), win_reason=jnp.where(timeout, r, S.win_reason))
        S = S._replace(done=S.winner >= 0)
        # finished games stay frozen
        S = jax.tree_util.tree_map(lambda a, b: jnp.where(S0.done, a, b), S0, S)
        out = (S, snaps) if snapshot else (S,)
        if mem is not None:
            out = out + (mem,)
        return out if len(out) > 1 else out[0]

    def step(self, st: Static, S: State, actions) -> State:
        """Play one round with pre-chosen actions int32[R, K, 3] (step lists, indexed by robot slot).
        The legacy int32[R, 6] format is converted automatically."""
        if actions.ndim == 2:
            actions = legacy_to_steps(actions, self.K)
        return self.step_fn(st, S, lambda S_, k: actions[k])


def legacy_to_steps(a, K: int = 4):
    """Convert legacy action vectors [..., 6] = [turn, move, type, target, order, cheese] to step lists
    [..., K, 3]: turn first, then move/act or act/move depending on `order`."""
    a = jnp.asarray(a, i32)
    z = jnp.zeros_like(a[..., 0])
    turn = jnp.stack([jnp.where(a[..., C.A_TURN] > 0, C.OP_TURN, 0), a[..., C.A_TURN] - 1, z], -1)
    move = jnp.stack([jnp.where(a[..., C.A_MOVE] > 0, C.OP_MOVE, 0), a[..., C.A_MOVE] - 1, z], -1)
    act = jnp.stack([a[..., C.A_TYPE], a[..., C.A_TARGET], a[..., C.A_CHEESE]], -1)
    first = a[..., C.A_ORDER][..., None] == 1
    s1 = jnp.where(first, act, move)
    s2 = jnp.where(first, move, act)
    steps = jnp.stack([turn, s1, s2], -2)
    assert K >= 3, "legacy actions need max_steps >= 3"
    pad = jnp.zeros(steps.shape[:-2] + (K - 3, 3), i32)
    return jnp.concatenate([steps, pad], -2)
