# tagline

## Environment

- Python 3.13 venv at `.venv` (`source .venv/bin/activate`): `mujoco`, `numpy`, `gymnasium`, `matplotlib`, `pytest`. Dependencies not yet pinned.
- `mujoco.viewer.launch_passive` needs `.venv/bin/mjpython` on macOS.
- Experiment outputs go in `runs/` (gitignored).

## Crane model (`sim/crane.xml`)

- Load it with `sim.crane.load(boom=..., cable=...)` and read lengths back with `sim.crane.geometry(model)`; don't hard-code them in scripts.
- Reset with `mujoco.mj_resetDataKeyframe(model, data, 0)`, not `mj_resetData`: the actuator setpoints (`data.act`) must start at the initial joint angles.
- `ctrl` is a joint rate [rad/s], clipped silently to `ctrlrange`; luff is the boom elevation. XML angles are in degrees, while `qpos`, `ctrl`, `ctrlrange` and `actrange` are in radians.