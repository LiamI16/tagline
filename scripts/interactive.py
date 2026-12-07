"""Drive the boom crane from the keyboard and watch the payload swing.

Run: .venv/bin/mjpython scripts/interactive.py   (macOS needs mjpython for launch_passive)

  Left / Right   slew target -/+ 10 deg
  Up / Down      luff target +/- 5 deg
  Enter          scripted move: slew 90 deg + luff 15 deg with a smooth (quintic) profile; alternates direction
  Space          pause / resume
  - / =          slow motion / faster (1/16x to 1x)
  Backspace      reset
  mouse          double-click the payload, then Ctrl + right-drag to push it   (F1 lists viewer controls)

Arrow keys move a target angle that the crane drives toward at its rate limit with no acceleration
limit, so starts and stops kick the payload; the scripted move has zero velocity and acceleration at
both ends. The green dot is where the target puts the boom tip. No sway damping, so swing persists.
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root, for sim/
from sim import crane

NUDGE = np.radians([10, 5])           # slew, luff target change per key press [rad]
MOVE = np.radians([90, 15])           # scripted move size (slew, luff) [rad]
MOVE_TIME = 7.0                       # scripted move duration [s], long enough to stay under the rate limits
FRAME = 1 / 60                        # render period [s]; physics steps at the model timestep in between

# GLFW key codes
SPACE, MINUS, EQUAL, ENTER, BACKSPACE = 32, 45, 61, 257, 259
RIGHT, LEFT, DOWN, UP = 262, 263, 264, 265


def smoothstep(t, t0, t1):
    """0 -> 1 between t0 and t1 with zero velocity and acceleration at both ends (quintic)."""
    s = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s**2)


def scripted_target(t, start, end):
    """Slew over 0-MOVE_TIME s, luff over 2-MOVE_TIME s, both quintic."""
    return start + (end - start) * np.array([smoothstep(t, 0.0, MOVE_TIME), smoothstep(t, 2.0, MOVE_TIME)])


def main():
    model = crane.load()
    data = mujoco.MjData(model)
    tip, load = model.site("tip").id, model.site("load").id
    _, _, L = crane.geometry(model)
    luff_range = model.jnt_range[model.joint("luff").id]
    max_rate = model.actuator_ctrlrange[:, 1]
    dt = model.opt.timestep
    keys = []

    def reset():
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        return data.act.copy()                # target angles start where the setpoints are

    target = reset()                          # joint angles (slew, luff) the crane is driving toward
    script = None                             # (start time, start angles) during a scripted move; ends at target
    direction = 1                             # sign of the next scripted move
    paused, speed, budget = False, 1.0, 0.0   # budget: sim time owed to real time, for slow motion

    with mujoco.viewer.launch_passive(model, data, key_callback=keys.append) as viewer:
        viewer.cam.lookat[:] = [2.0, 0.0, 2.5]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 13.0, 135, -20
        while viewer.is_running():
            start = time.time()
            with viewer.lock():
                for key in keys:
                    arrow = {RIGHT: [1, 0], LEFT: [-1, 0], UP: [0, 1], DOWN: [0, -1]}.get(key)
                    if arrow is not None:
                        script = None
                        target = target + NUDGE * np.array(arrow)
                        target[1] = np.clip(target[1], *luff_range)
                    elif key == ENTER:
                        end = data.act + direction * MOVE
                        end[1] = np.clip(end[1], *luff_range)
                        script, target, direction = (data.time, data.act.copy()), end, -direction
                    elif key == SPACE:
                        paused = not paused
                    elif key == MINUS:
                        speed = max(speed / 2, 1 / 16)
                    elif key == EQUAL:
                        speed = min(speed * 2, 1.0)
                    elif key == BACKSPACE:
                        target, script = reset(), None
                keys.clear()

                budget = 0.0 if paused else budget + FRAME * speed
                while budget >= dt:
                    goal = target
                    if script is not None:
                        t0, script_start = script
                        goal = scripted_target(data.time + dt - t0, script_start, target)
                        if data.time - t0 >= MOVE_TIME:
                            script = None
                    data.ctrl[:] = np.clip((goal - data.act) / dt, -max_rate, max_rate)
                    mujoco.mj_step(model, data)
                    budget -= dt

                cable = data.site_xpos[load] - data.site_xpos[tip]
                swing = np.degrees(np.arccos(np.clip(-cable[2] / np.linalg.norm(cable), -1, 1)))
                velocity = np.zeros((2, 6))   # [angular, linear] of tip and load sites, world frame
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, tip, velocity[0], 0)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, load, velocity[1], 0)
                swing_rate = np.degrees(np.linalg.norm(velocity[1, 3:] - velocity[0, 3:]) / L)   # |q_dot|

                viewer.user_scn.ngeom = 0
                mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, [0.08, 0, 0],
                                    crane.tip_position(model, *target), np.eye(3).ravel(),
                                    np.array([0.1, 0.9, 0.2, 1], dtype=np.float32))
                viewer.user_scn.ngeom = 1

                angle, rate = np.degrees(data.qpos[:2]), np.degrees(data.qvel[:2])
                mode = "paused" if paused else "scripted move" if script is not None else "arrow keys"
                setpoint, command = np.degrees(data.act), np.degrees(data.ctrl)
                status = (f"{mode}\n{speed:g}x\n{data.time:.1f} s\n"
                          f"{command[0]:6.1f} deg/s cmd   {setpoint[0]:6.1f} setpoint   {angle[0]:6.1f} deg   {rate[0]:6.1f} deg/s\n"
                          f"{command[1]:6.1f} deg/s cmd   {setpoint[1]:6.1f} setpoint   {angle[1]:6.1f} deg   {rate[1]:6.1f} deg/s\n"
                          f"{swing:6.1f} deg   {swing_rate:6.1f} deg/s")
            # set_texts takes the viewer lock itself, so calling it inside the lock above deadlocks.
            viewer.set_texts([
                (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "mode\nspeed\nsim time\nslew\nluff\nswing", status),
                (None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 "arrows\nEnter\nSpace\n- / =\nBackspace",
                 "slew / luff target\nscripted move\npause\nslower / faster\nreset"),
            ])
            viewer.sync()
            time.sleep(max(0.0, FRAME - (time.time() - start)))   # real time


if __name__ == "__main__":
    main()
