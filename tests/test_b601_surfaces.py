"""Every visual mesh of the B601's URDF gets a surface finish from thesis.envs.b601.SURFACES."""

import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("genesis")
pytest.importorskip("lerobot")


def test_every_visual_mesh_has_a_surface():
    from thesis.envs.b601 import SURFACES, URDF, surface_of

    meshes = [m.get("filename") for v in ET.parse(URDF).iter("visual") for m in v.iter("mesh")]
    assert meshes
    for path in meshes:
        assert surface_of(path) in SURFACES.values()
