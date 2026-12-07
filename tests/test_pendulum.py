import mujoco
import numpy as np

from sim import crane


def test_small_angle_period():
    """Boom held still, payload released at 3°: period should be 2π√(L/g)."""
    model = crane.load()
    _, _, L = crane.geometry(model)
    g = -model.opt.gravity[2]
    # Make the boom effectively rigid: the servo-held boom gives ~0.7 mm at the tip, which acts
    # like a longer cable and lengthens the period by ~0.2%.
    model.dof_armature[model.joint("slew").dofadr[0]] = 1e9
    model.dof_armature[model.joint("luff").dofadr[0]] = 1e9
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    angle = np.radians(3)
    data.qpos[model.joint("swing_x").qposadr[0]] = angle   # tilt about x

    tip, load = model.site("tip").id, model.site("load").id
    y, t = [], []
    while data.time < 30.0:
        mujoco.mj_step(model, data)
        y.append(data.site_xpos[load, 1] - data.site_xpos[tip, 1])
        t.append(data.time)
    y, t = np.array(y), np.array(t)

    upward = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]           # one crossing per period
    crossings = t[upward] - y[upward] * (t[upward + 1] - t[upward]) / (y[upward + 1] - y[upward])
    period = np.mean(np.diff(crossings))
    assert abs(period / (2 * np.pi * np.sqrt(L / g)) - 1) < 1e-3
