"""Compare MuJoCo's payload swing with the S^2 pendulum driven by the same tip motion; plots go to runs/."""
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root, for sim/
from sim import crane

_model = crane.load()
_, _, L = crane.geometry(_model)       # cable length [m]
g = _model.opt.gravity.copy()          # [m/s²], world frame
T = 15.0                               # simulated time [s]
SUBSTEPS = 10                          # RK4 substeps per MuJoCo step for the analytical model
SETTLE = 5.0                           # time [s] the crane settles under the load's weight before the move
LIGHT = 10.0                           # load mass [kg] for the light coupling case (the model default)
HEAVY = 300.0                          # load mass [kg] for the heavy coupling case


def smoothstep(t, t0, t1):
    """0 -> 1 between t0 and t1 with zero velocity and acceleration at both ends (quintic)."""
    s = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s**2)


def reference(t):
    """Joint angles [rad]: slew 0 -> 90° over 0-7 s, luff (= boom elevation) 20° -> 35° over 2-7 s,
    then hold."""
    slew = np.radians(90) * smoothstep(t, 0.0, 7.0)
    luff = np.radians(20) + np.radians(15) * smoothstep(t, 2.0, 7.0)
    return np.array([slew, luff])


def rate_command(model, t, timestep):
    """Joint-rate ctrl [rad/s] whose integrated setpoints (data.act) follow reference exactly; asserts
    instead of letting MuJoCo clip silently."""
    ctrl = (reference(t + timestep) - reference(t)) / timestep
    assert np.all(np.abs(ctrl) <= model.actuator_ctrlrange[:, 1]), "reference exceeds rate limit"
    return ctrl


def settle(model, data, timestep):
    """Hold the joints (ctrl = 0) for SETTLE seconds, then zero velocities and restart the clock."""
    data.ctrl[:] = 0.0
    for _ in range(int(round(SETTLE / timestep))):
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    data.time = 0.0


def run_mujoco(integrator, timestep, mass=None):
    """Simulate the move from static equilibrium.

    Returns t (n,) [s], unit cable direction q (n, 3), and tip acceleration r_ddot (n-1, 3) [m/s²]
    averaged over each step, world frame. mass overrides the payload after compiling, so the servo
    gains (kv from dampratio, set for 10 kg) stay fixed, like a real crane's.
    """
    model = crane.load()
    model.opt.integrator = integrator
    model.opt.timestep = timestep
    if mass is not None:
        model.body("payload").mass[0] = mass
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)   # setpoints start at reference(0)
    tip, load = model.site("tip").id, model.site("load").id

    # Start from static equilibrium: the boom sags under the load's weight (the servos have finite
    # stiffness), so let it settle with the swing critically damped (2 m L² ω), then remove the damping.
    swing = [model.joint(name).dofadr[0] for name in ("swing_x", "swing_y")]
    model.dof_damping[swing] = 2 * model.body("payload").mass[0] * L**2 * np.sqrt(-g[2] / L)
    settle(model, data, timestep)
    model.dof_damping[swing] = 0.0

    n = int(round(T / timestep)) + 1
    t, q, r_dot = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3))
    vel = np.zeros(6)
    for k in range(n):
        mujoco.mj_forward(model, data)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, tip, vel, 0)   # world frame (rot, lin)

        cable = data.site_xpos[load] - data.site_xpos[tip]
        assert abs(np.linalg.norm(cable) - L) < 1e-6, "cable length drifted"
        t[k] = data.time
        q[k] = cable / L
        r_dot[k] = vel[3:]

        data.ctrl[:] = rate_command(model, data.time, timestep)
        mujoco.mj_step(model, data)
    # Step average, not a start-of-step sample (biased by O(dt)): it is what the integrator applied.
    r_ddot = np.diff(r_dot, axis=0) / timestep   # r_ddot[k] acts over [t[k], t[k+1]]
    return t, q, r_ddot


def unloaded_r_ddot(t):
    """Tip acceleration of the crane with the payload removed, following reference(t) through the
    same servos; (len(t)-1, 3) [m/s²], step-averaged like run_mujoco's."""
    model = crane.load(remove_payload=True)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    timestep = t[1] - t[0]
    model.opt.timestep = timestep
    tip = model.site("tip").id

    # Settle under the boom's own weight first, like run_mujoco; otherwise the initial sag
    # is a tip acceleration at t = 0 that kicks the analytical pendulum before the move starts.
    settle(model, data, timestep)

    r_dot, vel = np.zeros((len(t), 3)), np.zeros(6)
    for k in range(len(t)):
        mujoco.mj_forward(model, data)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, tip, vel, 0)
        r_dot[k] = vel[3:]
        data.ctrl[:] = rate_command(model, data.time, timestep)
        mujoco.mj_step(model, data)
    return np.diff(r_dot, axis=0) / timestep


def q_ddot(q, q_dot, r_ddot):
    """Payload on S² driven by pivot acceleration. handoff §3.2"""
    P = np.eye(3) - np.outer(q, q)     # projection onto the tangent plane at q
    return P @ (g - r_ddot) / L - (q_dot @ q_dot) * q


def run_analytic(t, r_ddot, q0, q_dot0):
    """RK4 on (q, q_dot), holding r_ddot[k] constant over each MuJoCo step."""
    def f(x, r_ddot_k):
        q, q_dot = x[:3], x[3:]
        return np.concatenate([q_dot, q_ddot(q, q_dot, r_ddot_k)])

    x = np.concatenate([q0, q_dot0])
    q = np.zeros((len(t), 3))
    q[0] = q0
    for k in range(len(t) - 1):
        h = (t[k + 1] - t[k]) / SUBSTEPS
        for _ in range(SUBSTEPS):
            k1 = f(x, r_ddot[k])
            k2 = f(x + h / 2 * k1, r_ddot[k])
            k3 = f(x + h / 2 * k2, r_ddot[k])
            k4 = f(x + h * k3, r_ddot[k])
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        # Project back onto the constraint |q| = 1, q . q_dot = 0 to remove RK4 drift.
        x[:3] /= np.linalg.norm(x[:3])
        x[3:] -= (x[3:] @ x[:3]) * x[:3]
        q[k + 1] = x[:3]
    return q


def angle_between(a, b):
    """Angle [deg] between rows of two arrays of unit vectors."""
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0)))


def swing_angle(q):
    """Angle [deg] of the cable from vertical."""
    return np.degrees(np.arccos(np.clip(-q[:, 2], -1.0, 1.0)))


def plot_swing(t, swing_mj, swing_an, labels, title, path, ylim=None):
    """Joint commands on top, MuJoCo vs analytical swing angle [deg] below."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    ax1.plot(t, np.degrees(reference(t)).T, label=["slew command", "luff command"])
    ax1.set_ylabel("joint angle [deg]")
    ax1.legend()
    ax2.plot(t, swing_mj, label=labels[0])
    ax2.plot(t, swing_an, "--", label=labels[1])
    ax2.set_ylim(ylim)
    ax2.set_ylabel("swing angle [deg]")
    ax2.set_xlabel("time [s]")
    ax2.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    out = Path("runs") / f"mujoco_vs_analytic_{commit}{'-dirty' if dirty else ''}"
    out.mkdir(parents=True, exist_ok=True)

    # 1. One run at the model's defaults: overlay swing angles and plot the gap.
    t, q_mj, r_ddot = run_mujoco(mujoco.mjtIntegrator.mjINT_IMPLICITFAST, 0.002)
    q_an = run_analytic(t, r_ddot, q_mj[0], np.zeros(3))   # starts hanging at rest
    error = angle_between(q_mj, q_an)
    print(f"default (implicitfast, dt=0.002): peak swing {swing_angle(q_mj).max():.2f} deg, "
          f"max error {error.max():.2e} deg")

    plot_swing(t, swing_angle(q_mj), swing_angle(q_an), ("MuJoCo", "analytical"),
               "MuJoCo vs analytical payload model", out / "trajectory.png")

    # 2. Sweep integrator x timestep: does the gap shrink like a numerical error should?
    integrators = {"Euler": mujoco.mjtIntegrator.mjINT_EULER,
                   "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
                   "RK4": mujoco.mjtIntegrator.mjINT_RK4}
    timesteps = [0.008, 0.004, 0.002, 0.001, 0.0005]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, integrator in integrators.items():
        max_errors = []
        for dt in timesteps:
            t, q_mj, r_ddot = run_mujoco(integrator, dt)
            q_an = run_analytic(t, r_ddot, q_mj[0], np.zeros(3))
            max_errors.append(angle_between(q_mj, q_an).max())
            print(f"{name:13s} dt={dt:.4f}: max error {max_errors[-1]:.2e} deg")
        ax.loglog(timesteps, max_errors, "o--" if name == "Euler" else "o-", label=name)
    ax.set_xticks(timesteps, [f"{dt:g}" for dt in timesteps])
    ax.minorticks_off()
    ax.set_xlabel("MuJoCo timestep [s]")
    ax.set_ylabel(f"max angle between q's over {T:.0f} s [deg]")
    ax.set_title("Gap shrinks with timestep → numerical, not physics")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "timestep_sweep.png", dpi=150)

    # 3. Light vs heavy load, analytical model driven by the unloaded crane's tip motion (one-way
    # coupling). Same swing axis on both plots so they compare side by side.
    runs = {}
    for mass in (LIGHT, HEAVY):
        t, q_mj, _ = run_mujoco(mujoco.mjtIntegrator.mjINT_IMPLICITFAST, 0.002, mass)
        q_an = run_analytic(t, unloaded_r_ddot(t), q_mj[0], np.zeros(3))
        print(f"{mass:g} kg load, one-way coupling: peak swing {swing_angle(q_mj).max():.2f} deg, "
              f"max error {angle_between(q_mj, q_an).max():.2f} deg")
        runs[mass] = t, swing_angle(q_mj), swing_angle(q_an)
    swing_max = 1.05 * max(max(mj.max(), an.max()) for _, mj, an in runs.values())

    for mass, name in ((LIGHT, "coupling_light.png"), (HEAVY, "coupling.png")):
        t, swing_mj, swing_an = runs[mass]
        plot_swing(t, swing_mj, swing_an, ("MuJoCo (load acts on crane)", "analytical (crane ignores load)"),
                   f"{mass:g} kg load: MuJoCo vs one-way analytical model", out / name, ylim=(0, swing_max))
    print(f"saved plots to {out}/")


if __name__ == "__main__":
    main()
