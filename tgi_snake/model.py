"""Lossless source MJCF plus generated corridor scene."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .timing import DEFAULT_PHYSICS_HZ, physics_substeps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "description/mjcf/snake_robot_tracks.xml"
JOINTS = ("front_joint1", "front_joint2", "back_joint1", "back_joint2")
BODIES = ("base_link", "front_link", "front_track", "back_link", "back_track")


def source_geometry():
    root = ET.parse(SOURCE).getroot()
    geoms = []
    for body in root.findall(".//body"):
        if body.get("name") not in BODIES:
            continue
        for g in body.findall("geom"):
            if g.get("name") and g.get("type") != "mesh":
                geoms.append((body.get("name"), g))
    return geoms


def write_scene(corridor, path, physics_hz=DEFAULT_PHYSICS_HZ):
    physics_substeps(physics_hz)
    xml = ET.parse(SOURCE).getroot()
    xml.find("option").set("timestep", format(1.0 / physics_hz, ".12g"))
    for mesh in xml.findall("./asset/mesh"):
        mesh.set("file", str((SOURCE.parent / mesh.get("file")).resolve()))
    # Surface speed is assigned at runtime per GPU world, not by the importer.
    for g in xml.iter("geom"):
        g.attrib.pop("surfacevel", None)
    # No built-in motor control: external controller writes generalized torque.
    xml.remove(xml.find("actuator"))
    world = xml.find("worldbody")
    base = world.find("body")
    base.set("pos", f"{corridor.spawn[0]} {corridor.spawn[1]} 0.46")
    yaw = corridor.spawn_heading + np.pi  # robot forward is local -X
    base.set("quat", f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}")
    ET.SubElement(world,"geom",name="floor",type="plane",size="50 50 0.1",
                  contype="3",conaffinity="3",friction="1 0.005 0.0001",rgba="0.54 0.58 0.61 1")
    for box in corridor.boxes:
        q = (np.cos(box.yaw/2),0,0,np.sin(box.yaw/2))
        ET.SubElement(world,"geom",name=box.name,type="box",pos=f"{box.xy[0]} {box.xy[1]} {box.height/2}",
                      size=f"{box.half[0]} {box.half[1]} {box.height/2}",quat=" ".join(map(str,q)),
                      contype="3",conaffinity="3",friction="1 0.005 0.0001",
                      rgba="0.46 0.50 0.55 1" if box.name.startswith("wall") else "0.78 0.45 0.15 1")
    ET.ElementTree(xml).write(path,encoding="utf-8",xml_declaration=True)
