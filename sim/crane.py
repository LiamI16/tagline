"""Load the boom crane with chosen boom and cable lengths, and read its geometry back from the model.
"""
from pathlib import Path
import mujoco
import numpy as np

XML = Path(__file__).parent / "crane.xml"

def load(
    boom: float | None = None,
    cable: float | None = None,
    remove_payload: bool = False,
) -> mujoco.MjModel:
    """Compile crane.xml with optional boom (ell [m]) and cable (L [m]) overrides.

    Updates all XML geoms, sites, and body frames tied to each length together.
    If remove_payload is True, deletes the payload body and ignores cable.
    """
    spec = mujoco.MjSpec.from_file(str(XML))
    if boom is not None:
        spec.geom("boom").fromto = [0, 0, 0, boom, 0, 0]
        spec.site("tip").pos = [boom, 0, 0]
        spec.body("payload").pos = [boom, 0, 0]
    if cable is not None:
        spec.body("payload").ipos = [0, 0, -cable]
        spec.geom("cable").fromto = [0, 0, 0, 0, 0, -cable]
        spec.geom("load").pos = [0, 0, -cable]
        spec.site("load").pos = [0, 0, -cable]
    if remove_payload:
        spec.delete(spec.body("payload"))
    return spec.compile()


def geometry(model):
    """(pivot, ell, L): luff pivot in world frame [m], boom length [m], cable length [m]."""
    pivot = model.body("slew").pos.copy()            # slew body is a child of the world
    ell = model.site("tip").pos[0]
    L = -model.site("load").pos[2]
    assert np.isclose(-model.body("payload").ipos[2], L), "payload mass not at the end of the cable"
    return pivot, ell, L


def tip_position(model, slew, luff):
    """Boom tip in world frame; luff is the boom elevation (ref="20" in crane.xml)."""
    pivot, ell = model.body("slew").pos, model.site("tip").pos[0]   # works without the payload too
    return pivot + ell * np.array([np.cos(luff) * np.cos(slew), np.cos(luff) * np.sin(slew), np.sin(luff)])
