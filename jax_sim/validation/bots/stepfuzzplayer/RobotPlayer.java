package stepfuzzplayer;

import battlecode.common.*;
import java.util.Random;

/**
 * Like fuzzplayer, but takes up to 4 steps per turn (turns, moves, any action, squeaks, shared-array
 * writes, partial pickups/transfers) and logs them in the bcjax step-list encoding:
 *   STEPS <round> <id> <op> <arg> <val> [<op> <arg> <val> ...]
 */
public class RobotPlayer {
    static final Direction[] DIRS = Direction.values(); // N NE E SE S SW W NW CENTER
    static final int OP_TURN = 15, OP_MOVE = 16, OP_SQUEAK = 17, OP_WRITE_SHARED = 18;

    static int off(int dx, int dy) { return (dy + 2) * 5 + (dx + 2); }

    public static void run(RobotController rc) throws GameActionException {
        while (true) {
            try {
                takeTurn(rc);
            } catch (Exception e) {
            }
            Clock.yield();
        }
    }

    static int pickAct(Random r, boolean king) {
        int roll = r.nextInt(100);
        if (king) return roll < 55 ? 8 : roll < 70 ? 1 : roll < 80 ? 2 : roll < 85 ? 6 : roll < 90 ? 7 : roll < 95 ? 4 : 5;
        int[] cum = {20, 38, 48, 58, 65, 70, 74, 80, 85, 89, 93, 96, 100};
        int[] typ = {1, 2, 3, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14};
        for (int i = 0; i < cum.length; i++) if (roll < cum[i]) return typ[i];
        return 0;
    }

    static void takeTurn(RobotController rc) throws GameActionException {
        Random r = new Random(rc.getID() * 1000003L + rc.getRoundNum() * 7L + 1);
        boolean king = rc.getType() == UnitType.RAT_KING;
        int n = 1 + r.nextInt(4);
        StringBuilder log = new StringBuilder("STEPS " + rc.getRoundNum() + " " + rc.getID());
        for (int s = 0; s < n; s++) {
            int op, arg = 0, val = 0;
            int roll = r.nextInt(100);
            if (roll < 15) { op = OP_TURN; arg = r.nextInt(8); }
            else if (roll < 37) { op = OP_MOVE; arg = r.nextInt(8); }
            else if (roll < 45) { op = OP_SQUEAK; val = r.nextInt(1 << 20); }
            else if (roll < 50) { op = OP_WRITE_SHARED; arg = r.nextInt(70); val = r.nextInt(1100); }
            else {
                op = pickAct(r, king);
                arg = r.nextInt(25);
                MapLocation me = rc.getLocation();
                if (r.nextInt(2) == 0 && (op == 1 || op == 9 || op == 3)) {
                    for (RobotInfo ri : rc.senseNearbyRobots(8)) {
                        int dx = ri.location.x - me.x, dy = ri.location.y - me.y;
                        boolean want = op == 1 ? ri.team != rc.getTeam()
                                : op == 3 ? ri.type == UnitType.RAT_KING && ri.team == rc.getTeam() : true;
                        if (want && Math.abs(dx) <= 2 && Math.abs(dy) <= 2) { arg = off(dx, dy); break; }
                    }
                } else if (op == 2 && r.nextInt(2) == 0) {
                    for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) {
                        MapLocation l = me.translate(dx, dy);
                        if (rc.canSenseLocation(l) && rc.senseMapInfo(l).getCheeseAmount() > 0) arg = off(dx, dy);
                    }
                }
                if (op == 1 && r.nextInt(5) == 0) val = 1 + r.nextInt(20);
                if ((op == 2 || op == 3) && r.nextInt(2) == 0) val = 1 + r.nextInt(30);
            }
            log.append(' ').append(op).append(' ').append(arg).append(' ').append(val);
            exec(rc, op, arg, val);
        }
        System.out.println(log);
    }

    static void exec(RobotController rc, int op, int arg, int val) {
        try {
            if (op == OP_TURN) { rc.turn(DIRS[arg]); return; }
            if (op == OP_MOVE) { rc.move(DIRS[arg]); return; }
            if (op == OP_SQUEAK) { rc.squeak(val); return; }
            if (op == OP_WRITE_SHARED) { rc.writeSharedArray(arg, val); return; }
            int dx = arg % 5 - 2, dy = arg / 5 - 2;
            MapLocation t = rc.getLocation().translate(dx, dy);
            switch (op) {
                case 1: if (val > 0) rc.attack(t, val); else rc.attack(t); break;
                case 2: if (val > 0) rc.pickUpCheese(t, val); else rc.pickUpCheese(t); break;
                case 3: rc.transferCheese(t, val > 0 ? val : rc.getRawCheese()); break;
                case 4: rc.placeDirt(t); break;
                case 5: rc.removeDirt(t); break;
                case 6: rc.placeRatTrap(t); break;
                case 7: rc.placeCatTrap(t); break;
                case 8: rc.buildRat(t); break;
                case 9: rc.carryRat(t); break;
                case 10: rc.throwRat(); break;
                case 11:
                    if (Math.abs(dx) <= 1 && Math.abs(dy) <= 1 && (dx != 0 || dy != 0))
                        rc.dropRat(rc.getLocation().directionTo(t));
                    break;
                case 12: rc.becomeRatKing(); break;
                case 13: rc.removeRatTrap(t); break;
                case 14: rc.removeCatTrap(t); break;
                default: break;
            }
        } catch (GameActionException e) {
        }
    }
}
