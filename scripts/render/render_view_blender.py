#!/usr/bin/env python3
"""Renders the visible particles of one exported time step as an image, runs inside Blender.

usage: blender -b -P render_view_blender.py -- <scene.json> <visible.npz> <image.png> <speedMax>
"""

import json
import sys
from math import radians
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


# --- [ look ] -------------------------------------------------------------------------

# water color at rest, at speedMax
SLOW_COLOR = (0.01, 0.05, 0.13)
FAST_COLOR = (0.9, 0.95, 1.0)

# palette of the rank colors in sRGB
RANK_COLORS = [
    "D4E8FA", "7DB9E8", "3A8ECE", "1A6DB0", "154F85", "1C474D", "10662D", "1C751E",
    "478D34", "80AB55", "D6D895", "E8C385", "DB9563", "C26448", "973624", "730200"]

RIGID_COLOR = (0.22, 0.23, 0.24)
BOUNDARY_COLOR = (0.45, 0.45, 0.46)
FLOOR_COLOR = (0.3, 0.27, 0.24)

SKY_COLOR = (0.55, 0.7, 0.9, 1.0)
SKY_STRENGTH = 0.8
SUN_DIRECTION = (-0.4, -1.0, -0.3)
SUN_STRENGTH = 4.0

# rays per pixel
SAMPLES = 128

# rank of rigid particles in the cull output
RIGID_RANK = 0xFFFF

# smallest visible depth in the cull output
NEAR_DEPTH = 0.05

MODEL_DIR = Path(__file__).resolve().parents[2] / "assets" / "models"


# --- [ particles ] --------------------------------------------------------------------

# water colors from slow to fast
def speed_colors(speed, speedMax):
    t = np.clip(speed / speedMax, 0, 1)[:, None]
    return (1 - t) * np.array(SLOW_COLOR) + t * np.array(FAST_COLOR)


# water colors by MPI rank
def rank_colors(rank):
    stops = np.array([list(bytes.fromhex(color)) for color in RANK_COLORS]) / 255
    stops = np.where(stops <= 0.04045, stops / 12.92, ((stops + 0.055) / 1.055) ** 2.4)

    t = rank * 0.6180339887 % 1 * (len(stops) - 1)
    return np.stack([np.interp(t, np.arange(len(stops)), stops[:, i]) for i in range(3)], axis=1)


# surface with a fixed color or with the particle colors
def make_material(name, roughness, color=None):
    material = bpy.data.materials.new(name)
    nodes = material.node_tree.nodes
    shader = nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = roughness
    if color:
        shader.inputs["Base Color"].default_value = (*color, 1)
    else:
        attribute = nodes.new("ShaderNodeAttribute")
        attribute.attribute_name = "particleColor"
        material.node_tree.links.new(attribute.outputs["Color"], shader.inputs["Base Color"])
    return material


# places a mesh or point cloud in the scene
def add_object(name, data, material):
    data.materials.append(material)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)


# draws each particle as a sphere
def add_particles(name, pos, radius, material, colors=None):
    cloud = bpy.data.pointclouds.new(name)
    cloud.resize(len(pos))
    cloud.points.foreach_set("co", pos.ravel())
    cloud.points.foreach_set("radius", radius)
    if colors is not None:
        attribute = cloud.attributes.new("particleColor", "FLOAT_VECTOR", "POINT")
        attribute.data.foreach_set("vector", colors.astype(np.float32).ravel())
    add_object(name, cloud, material)


# --- [ boundary ] ---------------------------------------------------------------------

# places one boundary model as in the simulation
def add_boundary_mesh(body, model, material):
    pose = body["boundaryMesh"]
    if "centerOfPosition" not in pose or "sourceToCanonical" in model:
        raise SystemExit(f"Placement of boundary model {body['model']} is not supported yet")

    bpy.ops.wm.obj_import(filepath=str(MODEL_DIR / "boundary_meshes" / model["file"]), forward_axis="Y", up_axis="Z")
    obj = bpy.context.object
    obj.data.materials.clear()
    obj.data.materials.append(material)

    boundsCenter = (Vector(obj.bound_box[0]) + Vector(obj.bound_box[6])) / 2
    rotation = (Matrix.Rotation(radians(pose["yawDeg"]), 4, "Y")
        @ Matrix.Rotation(radians(pose["pitchDeg"]), 4, "Z")
        @ Matrix.Rotation(radians(pose["rollDeg"]), 4, "X"))
    scale = body["modelTargetExtent"] / max(obj.dimensions)
    obj.matrix_world = (Matrix.Translation(pose["centerOfPosition"]) @ rotation
        @ Matrix.Scale(scale, 4) @ Matrix.Translation(-boundsCenter))


# places a rectangle under the whole simulation domain
def add_floor(container, material):
    corner = Vector(container["origin"])
    u = Vector(container["uDir"]) * container["uLen"]
    w = Vector(container["wDir"]) * container["wLen"]
    floor = bpy.data.meshes.new("floor")
    floor.from_pydata([corner, corner + w, corner + u + w, corner + u], [], [[0, 1, 2, 3]])
    add_object("floor", floor, material)


# places all boundary models of the scenario with a floor below
def add_boundary(runDir):
    meta = json.loads((runDir / "run_meta.json").read_text())
    scenarioType = meta["paramsConfig"]["json"]["scenarioType"]
    scenario = meta["scenariosConfig"]["json"]["scenarios"][scenarioType]
    models = json.loads((MODEL_DIR / "boundary_models.json").read_text())["models"]

    material = make_material("boundary", 0.8, BOUNDARY_COLOR)
    for body in scenario.get("boundaryBodies", []):
        add_boundary_mesh(body, models[body["model"]], material)
    add_floor(scenario["container"], make_material("floor", 0.9, FLOOR_COLOR))


# --- [ camera, light, render ] --------------------------------------------------------

# places the camera at the eye position, facing the target
def add_camera(view):
    eye = Vector(view["eye"])
    backward = (eye - Vector(view["target"])).normalized()
    right = Vector((0, 1, 0)).cross(backward).normalized()
    up = backward.cross(right)

    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.angle = radians(view["fovDeg"])
    camera.data.clip_start = NEAR_DEPTH
    camera.data.clip_end = 10000
    camera.matrix_world = Matrix.Translation(eye) @ Matrix((right, up, backward)).transposed().to_4x4()
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera


# adds the sky with a sun
def add_light():
    world = bpy.data.worlds.new("sky")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = SKY_COLOR
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = SKY_STRENGTH
    bpy.context.scene.world = world

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = SUN_STRENGTH
    sun.matrix_world = Vector(SUN_DIRECTION).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    bpy.context.scene.collection.objects.link(sun)


# renders the scene on the GPU as an image file
def render(resolution, imagePath):
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "OPTIX"
    preferences.get_devices()
    for device in preferences.devices:
        device.use = device.type == "OPTIX"

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = True
    scene.cycles.denoising_use_gpu = True
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.filepath = str(Path(imagePath).resolve())
    bpy.ops.render.render(write_still=True)


# builds the scene of one time step for a single image
def main(scenePath, visiblePath, imagePath, speedMax):
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = json.loads(Path(scenePath).read_text())
    visible = np.load(visiblePath)
    pos, radius, speed, rank = (visible[name] for name in ("pos", "radius", "speed", "rank"))
    isRigid = rank == RIGID_RANK
    isFluid = ~isRigid

    if scene["color"] == "speed":
        colors = speed_colors(speed[isFluid], float(speedMax))
        waterMaterial = make_material("water", 0.1)
    else:
        colors = rank_colors(rank[isFluid])
        waterMaterial = make_material("water", 0.35)

    add_particles("water", pos[isFluid], radius[isFluid], waterMaterial, colors)
    add_particles("rigid", pos[isRigid], radius[isRigid], make_material("rigid", 0.35, RIGID_COLOR))
    add_boundary(Path(scene["runDir"]))
    add_camera(scene["camera"])
    add_light()
    render(scene["resolution"], imagePath)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    if len(args) != 4:
        raise SystemExit(__doc__)
    main(*args)
