package idleplayer;

import battlecode.common.*;

/** Does nothing; used to compare cat AI and economy between the Java engine and bcjax. */
public strictfp class RobotPlayer {
    public static void run(RobotController rc) throws GameActionException {
        while (true) {
            Clock.yield();
        }
    }
}
