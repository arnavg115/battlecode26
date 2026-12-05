package fuzzplayer;

import battlecode.common.*;
import java.util.Random;

/**
 * Takes random-but-plausible actions through the real RobotController API and logs each decision as
 *   ACT <round> <id> <turn> <move> <type> <target> <order> <cheese>
 * using the bcjax action encoding, so the same decisions can be replayed in the JAX simulator.
 */
public class RobotPlayer {
    static final Direction[] DIRS = Direction.values(); // N NE E SE S SW W NW CENTER

    static int off(int dx, int dy) { return (dy + 2) * 5 + (dx + 2); }

    public static void run(RobotController rc) throws GameActionException {
        while (true) {
            try {
                takeTurn(rc);
            } catch (Exception e) {
                // keep going; bcjax treats invalid actions as no-ops too
            }
            Clock.yield();
        }
    }

    static void takeTurn(RobotController rc) throws GameActionException {
        Random r = new Random(rc.getID() * 1000003L + rc.getRoundNum());
        boolean king = rc.getType() == UnitType.RAT_KING;
        int turn = r.nextInt(3) == 0 ? 1 + r.nextInt(8) : 0;
        int move = r.nextInt(5) < 3 ? 1 + r.nextInt(8) : 0;
        int order = r.nextInt(2);
        int type;
        int roll = r.nextInt(100);
        if (king) {
            type = roll < 50 ? 8 : roll < 65 ? 1 : roll < 75 ? 2 : roll < 80 ? 6 : roll < 85 ? 7 : roll < 90 ? 4 : roll < 95 ? 5 : 0;
        } else {
            int[] cum = {20, 35, 45, 55, 63, 68, 72, 78, 83, 87, 90, 93, 95};
            int[] typ = {1, 2, 3, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14};
            type = 0;
            for (int i = 0; i < cum.length; i++) if (roll < cum[i]) { type = typ[i]; break; }
        }
        MapLocation me = rc.getLocation();
        int target = r.nextInt(25);
        if (r.nextInt(2) == 0) { // aim at something useful
            if (type == 1 || type == 9 || type == 3) {
                for (RobotInfo ri : rc.senseNearbyRobots(8)) {
                    int dx = ri.location.x - me.x, dy = ri.location.y - me.y;
                    boolean want = type == 1 ? ri.team != rc.getTeam() : type == 3 ? ri.type == UnitType.RAT_KING && ri.team == rc.getTeam() : true;
                    if (want && Math.abs(dx) <= 2 && Math.abs(dy) <= 2) { target = off(dx, dy); break; }
                }
            } else if (type == 2) {
                for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) {
                    MapLocation l = me.translate(dx, dy);
                    if (rc.canSenseLocation(l) && rc.senseMapInfo(l).getCheeseAmount() > 0) target = off(dx, dy);
                }
            }
        }
        int cheese = (type == 1 && r.nextInt(5) == 0) ? 1 + r.nextInt(20) : 0;
        System.out.println("ACT " + rc.getRoundNum() + " " + rc.getID() + " " + turn + " " + move + " " + type + " "
                + target + " " + order + " " + cheese);

        if (turn > 0) try { rc.turn(DIRS[turn - 1]); } catch (GameActionException e) {}
        if (order == 0) doMove(rc, move);
        doAct(rc, type, target, cheese);
        if (order == 1) doMove(rc, move);
    }

    static void doMove(RobotController rc, int move) {
        if (move > 0) try { rc.move(DIRS[move - 1]); } catch (GameActionException e) {}
    }

    static void doAct(RobotController rc, int type, int target, int cheese) {
        int dx = target % 5 - 2, dy = target / 5 - 2;
        MapLocation t = rc.getLocation().translate(dx, dy);
        try {
            switch (type) {
                case 1: if (cheese > 0) rc.attack(t, cheese); else rc.attack(t); break;
                case 2: rc.pickUpCheese(t); break;
                case 3: rc.transferCheese(t, rc.getRawCheese()); break;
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
        } catch (GameActionException e) {}
    }
}
