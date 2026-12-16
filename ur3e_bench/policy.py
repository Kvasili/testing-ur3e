"""
    @Description: Scripted pick-and-place policy built from primitives (the baseline, and
                  the "expert" the learned policy imitates in spirit).
                  It only uses the Robot interface (robot.py), so the exact same code
                  runs on MujocoRobot (simulation) or URRobot (real UR3e).
"""

import numpy as np

APPROACH_HEIGHT = 0.20  # m above the table for moving around
GRASP_DEPTH = 0.0       # m, TCP height offset from the block centre when grasping
PLACE_CLEARANCE = 0.005 # m, release the block this far above resting height
FAST, SLOW = 0.20, 0.06 # m/s


def grasp_yaw(object_yaw: float) -> float:
    """A cube is 90-degree symmetric: pick the equivalent yaw closest to zero."""
    return (object_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4


def pick_and_place(robot, obj: str, place_xy, block_half: float, table_z: float = 0.0,
                   log=print) -> bool:
    """Pick `obj` and put it down centred on place_xy. Returns False if a step failed.
    table_z is the height of the table top in the work frame."""
    pos, yaw = robot.get_object_pose(obj)
    g_yaw = grasp_yaw(yaw)
    above_pick = [pos[0], pos[1], table_z + APPROACH_HEIGHT]
    grasp = [pos[0], pos[1], pos[2] + GRASP_DEPTH]
    above_place = [place_xy[0], place_xy[1], table_z + APPROACH_HEIGHT]
    release = [place_xy[0], place_xy[1], table_z + block_half + PLACE_CLEARANCE]

    log(f"  object at {np.round(pos, 3)}, yaw {np.degrees(yaw):.1f} deg")
    robot.open_gripper()
    steps = [
        ("approach", lambda: robot.move_to(above_pick, g_yaw, FAST)),
        ("descend",  lambda: robot.move_to(grasp, g_yaw, SLOW)),
        ("grasp",    robot.close_gripper),
        ("lift",     lambda: robot.move_to(above_pick, g_yaw, SLOW)),
        ("carry",    lambda: robot.move_to(above_place, 0.0, FAST)),
        ("lower",    lambda: robot.move_to(release, 0.0, SLOW)),
        ("release",  lambda: (robot.open_gripper(), True)[1]),
        ("retreat",  lambda: robot.move_to(above_place, 0.0, FAST)),
    ]
    for name, action in steps:
        ok = action()
        log(f"    {name:<8} {'ok' if ok else 'FAILED'}")
        if not ok:
            return False
    return True
