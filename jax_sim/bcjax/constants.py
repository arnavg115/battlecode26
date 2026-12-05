"""Game constants mirrored from engine/src/main/battlecode/common/{GameConstants,UnitType,TrapType}.java."""
import math

import numpy as np

# --- unit types (index into the per-type tables below) ---
BABY, KING, CAT = 0, 1, 2
NUM_TYPES = 3

# --- teams ---
TEAM_A, TEAM_B, NEUTRAL = 0, 1, 2

# --- trap kinds stored on the per-team trap grids ---
TRAP_NONE, TRAP_RAT, TRAP_CAT = 0, 1, 2

# --- map symmetry (battlecode.world.MapSymmetry ordinal) ---
SYM_ROTATIONAL, SYM_HORIZONTAL, SYM_VERTICAL = 0, 1, 2

# --- directions (battlecode.common.Direction ordinal) ---
N, NE, E, SE, S, SW, W, NW, CENTER = range(9)
DX = np.array([0, 1, 1, 1, 0, -1, -1, -1, 0], dtype=np.int32)
DY = np.array([1, 1, 0, -1, -1, -1, 0, 1, 0], dtype=np.int32)
# Flatbuffer direction ordinal -> engine Direction ordinal (FlatHelpers.getDirectionFromOrdinal)
FLAT_TO_DIR = np.array([CENTER, W, SW, S, SE, E, NE, N, NW], dtype=np.int32)

# --- per-type stats: BABY_RAT, RAT_KING, CAT ---
HEALTH = np.array([100, 600, 4000], dtype=np.int32)
VISION_R2 = np.array([20, 25, 17], dtype=np.float32)
VISION_ANGLE = np.array([90, 360, 180], dtype=np.float32)
ACTION_CD = np.array([10, 10, 30], dtype=np.int32)
MOVE_CD = np.array([10, 40, 20], dtype=np.int32)
# cos(theta/2 + 1e-3 deg): a target is inside the cone iff cos(angle) >= this (MapLocation.isWithinDistanceSquared)
COS_HALF = np.array([math.cos(math.radians(a / 2 + 1e-3)) if a < 360 else -2.0 for a in VISION_ANGLE],
                    dtype=np.float32)

# --- game parameters ---
MAX_ROUNDS = 2000
INITIAL_TEAM_CHEESE = 2500
CAT_TRAP_ROUNDS_AFTER_BACKSTAB = 100
MAX_RAT_KINGS = 5
MAX_RAT_KINGS_AFTER_CUTOFF = 2
RAT_KING_CUTOFF_ROUND = 1200

MOVE_STRAFE_COOLDOWN = 18
RAT_KING_CHEESE_CONSUMPTION = 2
RAT_KING_HEALTH_LOSS = 10
CHEESE_MINE_SPAWN_PROBABILITY = float(np.float32(0.01))
SQ_CHEESE_SPAWN_RADIUS = 4
CHEESE_SPAWN_AMOUNT = 20
CHEESE_TRANSFER_RADIUS_SQUARED = 9
CHEESE_PICK_UP_RADIUS_SQUARED = 2
BUILD_ROBOT_RADIUS_SQUARED = 8
BUILD_ROBOT_BASE_COST = 10
BUILD_ROBOT_COST_INCREASE = 10
NUM_ROBOTS_FOR_COST_INCREASE = 4
BUILD_DISTANCE_SQUARED = 2
CAT_BUILD_DISTANCE_SQUARED = 4.5
RAT_KING_BUILD_DISTANCE_SQUARED = 8
ATTACK_DISTANCE_SQUARED = 2
RAT_KING_ATTACK_DISTANCE_SQUARED = 8
THROW_DAMAGE = 10
THROW_DAMAGE_PER_TILE = 4
TILES_FLOWN_PER_TURN = 2
RAT_BITE_DAMAGE = 10
CAT_SCRATCH_DAMAGE = 20
CAT_POUNCE_MAX_DISTANCE_SQUARED = 13
CAT_DIG_ADDITIONAL_COOLDOWN = 5
HEALTH_GRAB_THRESHOLD = 0
RAT_KING_UPGRADE_CHEESE_COST = 50
DIG_DIRT_CHEESE_COST = 5
PLACE_DIRT_CHEESE_COST = 0

COOLDOWN_LIMIT = 10
COOLDOWNS_PER_TURN = 10
TURNING_COOLDOWN = 10
BUILD_ROBOT_COOLDOWN = 10
CHEESE_TRANSFER_COOLDOWN = 10
DIG_COOLDOWN = 25
MAX_CARRY_DURATION = 10
SAME_ROBOT_CARRY_COOLDOWN_TURNS = 2
THROW_DURATION = 4
THROW_RAT_COOLDOWN = 20
HIT_GROUND_COOLDOWN = 10
HIT_TARGET_COOLDOWN = 20
CAT_SLEEP_TIME = 2

# --- traps: RAT_TRAP, CAT_TRAP (index = kind - 1) ---
TRAP_COST = np.array([20, 10], dtype=np.int32)
TRAP_DAMAGE = np.array([50, 100], dtype=np.int32)
TRAP_STUN = np.array([30, 20], dtype=np.int32)
TRAP_ACTION_CD = np.array([15, 10], dtype=np.int32)
TRAP_MAX = np.array([25, 10], dtype=np.int32)

# --- win reasons (battlecode.world.DominationFactor) ---
WIN_NONE, WIN_KILL_KINGS, WIN_POINTS, WIN_ROBOTS, WIN_CHEESE, WIN_ARBITRARY = -1, 0, 1, 2, 3, 4

# --- policy action encoding (see README) ---
ACT_NONE = 0
ACT_ATTACK = 1
ACT_PICKUP = 2
ACT_TRANSFER = 3
ACT_PLACE_DIRT = 4
ACT_REMOVE_DIRT = 5
ACT_PLACE_RAT_TRAP = 6
ACT_PLACE_CAT_TRAP = 7
ACT_BUILD_RAT = 8
ACT_CARRY = 9
ACT_THROW = 10
ACT_DROP = 11
ACT_BECOME_KING = 12
ACT_REMOVE_RAT_TRAP = 13
ACT_REMOVE_CAT_TRAP = 14
NUM_ACT_TYPES = 15

# --- step-list actions (current format): int32[R, max_steps, 3], each step = [op, arg, val] ---
# op 1..14 = the ACT_* action above (arg = target index, val = cheese / amount, 0 = default)
OP_NONE = 0
OP_TURN = 15  # arg = direction 0..7
OP_MOVE = 16  # arg = direction 0..7
OP_SQUEAK = 17  # val = message content (one squeak per robot per turn)
OP_WRITE_SHARED = 18  # kings only: arg = index 0..63, val = value 0..1023
OP_DISINTEGRATE = 19  # ends the turn; the robot is destroyed after its end-of-turn processing
NUM_OPS = 20
S_OP, S_ARG, S_VAL = range(3)
STEP_SIZE = 3

# --- messages / shared array ---
SQUEAK_RADIUS_SQUARED = 16
MESSAGE_ROUND_DURATION = 5
MAX_MESSAGES_SENT_ROBOT = 1
SHARED_ARRAY_SIZE = 64
COMM_ARRAY_MAX_VALUE = 1023

# legacy action vector layout (still accepted): [turn, move, act_type, target, order, cheese]
A_TURN, A_MOVE, A_TYPE, A_TARGET, A_ORDER, A_CHEESE = range(6)
ACTION_SIZE = 6
# Target offsets: 5x5 window around the acting robot, index = (dy + 2) * 5 + (dx + 2)
TARGET_DX = np.array([dx for dy in range(-2, 3) for dx in range(-2, 3)], dtype=np.int32)
TARGET_DY = np.array([dy for dy in range(-2, 3) for dx in range(-2, 3)], dtype=np.int32)
NUM_TARGETS = 25
TARGET_SELF = 12
