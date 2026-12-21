#!/usr/bin/env python3
"""Writes a BoundaryRigidMeshes profile of one load balance tile, 8 m at scale 1.

A cylindrical center column and four corner columns of different heights collapse into a
dry floor with a different obstacle on each side. A rigid body rests on top of every corner column.
Every length grows with the scale, the time step shrinks with 1/sqrt(scale), the viscosities
grow with scale^1.5 and the step count grows with the scale.
"""

import argparse
import json
import math
import struct

from make_tile_basin import CONFIG_DIR, make_box, meters, write_scenarios


BASE_PROFILE = "horeka2/SS"
PROFILE_PREFIX = "horeka2/LB"

# steps at scale 1, growing with the scale
MAX_STEPS = 4000

# snapshots per run at every scale
EXPORTS = 20

# exported surface layer, a larger ratio flags more fluid particles as near the surface
SURFACE_NBR_COUNT_RATIO = 0.67


# --------------------------------------------------------------------------------------
# --- [ tile layout at scale 1 in millimeters, u east, w north, v up ] -----------------
# --------------------------------------------------------------------------------------

TILE = 8000
BASIN_HEIGHT = 4800

# A center column as a fluid cylinder along v
CENTER_U = 4000
CENTER_W = 4000
CENTER_RADIUS = 1600
CENTER_HEIGHT = 2700

# corner columns as (u0, u1, w0, w1, height)
CORNER_BLOCKS = [
    (0, 2000, 6000, 8000, 2000),        # B NW
    (7000, 8000, 7000, 8000, 1000),     # C NE
    (6500, 8000, 0, 1500, 1500),        # D SE
    (0, 2000, 0, 2000, 1500),           # E SW
]

# boundary obstacles as (model, extent, (u, v, w) bounding box center, yaw)
OBSTACLES = [
    ("TileSlope", 1.995, (1122.5, 500, 4000), 180.0),       # F W ramp rising toward the wall, back 0.5 m off it
    ("TileGateWall", 1.6, (6650, 250, 2750), 0.0),          # G E gate, south wall
    ("TileGateWall", 1.6, (6650, 250, 5250), 0.0),          # G E gate, north wall
    ("TilePillar", 1.6, (3000, 800, 6400), 0.0),            # H N pillar field
    ("TilePillar", 1.6, (4000, 800, 6600), 0.0),
    ("TilePillar", 1.6, (5000, 800, 6400), 0.0),
    ("TilePillar", 1.6, (3500, 800, 7300), 0.0),
    ("TilePillar", 1.6, (4500, 800, 7300), 0.0),
    ("TileDeflector", 1.4, (4000, 500, 1400), 0.0),         # I S deflector, tip at w 1.8 m
]

# rigid body gap above its column top, 1.6 particle widths
BODY_GAP = 16

# rigid bodies as (model, extent, density, yaw, (u, w) column center, column height,
# volume centroid over the mesh bottom, plan bounding box center minus centroid in u and w),
# offsets measured from the OBJs at the given extent and yaw
BODIES = [
    ("AirbusA350900", 1.5, 300.0, 225.0, (1000, 7000), 2000, 98.403, (-140.431, 140.431)),           # J on B
    ("TugBoat", 0.75, 500.0, 135.0, (7500, 7500), 1000, 90.516, (38.356, 37.805)),                   # K on C
    ("IceFloeV5", 1.0, 900.0, 0.0, (7250, 750), 1500, 47.791, (4.550, -9.906)),                      # L on D
    ("Rosatomflot50LetPobedy", 1.5, 500.0, 315.0, (1000, 1000), 1500, 140.003, (-15.517, -15.551)),  # M on E
]


# --------------------------------------------------------------------------------------
# --- [ placement ] --------------------------------------------------------------------
# --------------------------------------------------------------------------------------

def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def cylinder_count(scale):
    # float32 replay of the engine's filtered lattice for the cylinder, without fused multiply-adds
    size = f32(0.01)
    radius = f32(size * f32(0.5))
    length = f32(meters(2 * CENTER_RADIUS * scale))
    inner = f32(length - f32(2.0 * radius))
    n = int(math.floor(f32(inner / size))) + 1
    offset = f32(radius + f32(f32(0.5) * max(0.0, f32(inner - f32(f32(n - 1) * size)))))
    ring = f32(f32(0.5) * length)
    effRadius = f32(max(0.0, f32(ring - f32(size * f32(0.5)))))
    effRadiusSqu = f32(effRadius * effRadius)
    squares = []
    for i in range(n):
        d = f32(min(max(f32(offset + f32(f32(i) * size)), radius), f32(length - radius)) - ring)
        squares.append(f32(d * d))
    kept = sum(1 for a in squares for b in squares if f32(a + b) <= effRadiusSqu)
    height = f32(meters(CENTER_HEIGHT * scale))
    return kept * (int(math.floor(f32(f32(height - f32(2.0 * radius)) / size))) + 1)


def build_scenario(scale):
    k = scale
    fluid = [make_box(k * u0, k * u1, 0, k * height, k * w0, k * w1) for u0, u1, w0, w1, height in CORNER_BLOCKS]
    fluidCylinders = [make_box(k * (CENTER_U - CENTER_RADIUS), k * (CENTER_U + CENTER_RADIUS), 0, k * CENTER_HEIGHT,
                               k * (CENTER_W - CENTER_RADIUS), k * (CENTER_W + CENTER_RADIUS))]

    boundaryBodies = []
    for model, extent, (u, v, w), yaw in OBSTACLES:
        boundaryBodies.append({
            "model": model,
            "modelTargetExtent": round(k * extent, 6),
            "boundaryMesh": {
                "centerOfPosition": [round(meters(k * u), 6), round(meters(k * v), 6), round(meters(k * w), 6)],
                "yawDeg": yaw,
                "pitchDeg": 0.0,
                "rollDeg": 0.0,
            },
        })

    rigidBodies = []
    for model, extent, density, yaw, (u, w), height, overBottom, (midU, midW) in BODIES:
        rigidBodies.append({
            "model": model,
            "modelTargetExtent": round(k * extent, 6),
            "rigidBody": {
                "centerOfPosition": [round(meters(k * (u - midU)), 6),
                                     round(meters(k * (height + overBottom) + BODY_GAP), 6),
                                     round(meters(k * (w - midW)), 6)],
                "yawDeg": yaw,
                "pitchDeg": 0.0,
                "rollDeg": 0.0,
            },
            "rigidDensity": density,
            "rigidInitVel": [0.0, 0.0, 0.0],
            "rigidInitOmega": [0.0, 0.0, 0.0],
        })

    return {
        "type": "BoundaryRigidMeshes",
        "container": make_box(0, k * TILE, 0, k * BASIN_HEIGHT, 0, k * TILE),
        "fluid": fluid,
        "fluidCylinders": fluidCylinders,
        "boundaryBodies": boundaryBodies,
        "rigidBodies": rigidBodies,
    }


# --------------------------------------------------------------------------------------
# --- [ output ] -----------------------------------------------------------------------
# --------------------------------------------------------------------------------------

def write_params(path, scale):
    params = json.loads((CONFIG_DIR / BASE_PROFILE / "params.json").read_text(encoding="utf-8"))
    params["scenarioType"] = "BoundaryRigidMeshes"
    params["timeStep"] = round(params["timeStep"] / math.sqrt(scale), 9)
    params["viscosityF"] = round(params["viscosityF"] * scale ** 1.5, 9)
    params["viscosityB"] = round(params["viscosityB"] * scale ** 1.5, 9)
    params["maxSteps"] = MAX_STEPS * scale
    params["exportEnabled"] = True
    params["exportInterval"] = MAX_STEPS * scale // EXPORTS
    params["surfaceNbrCountRatio"] = SURFACE_NBR_COUNT_RATIO
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(params, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, required=True, help="linear scale, e.g. 1 to 5")
    parser.add_argument("--profile", help="profile directory below configs/, letters, digits and '_' only, default horeka2/LB<scale>, e.g. horeka2/LB03")
    args = parser.parse_args()
    if args.scale < 1:
        raise SystemExit(f"--scale must be at least 1, got {args.scale}")

    profile = args.profile or f"{PROFILE_PREFIX}{args.scale:02d}"
    profileDir = CONFIG_DIR / profile
    profileDir.mkdir(parents=True, exist_ok=True)
    write_scenarios(profileDir / "scenarios.json", build_scenario(args.scale))
    write_params(profileDir / "params.json", args.scale)

    k = args.scale
    N_F = cylinder_count(k) + sum(k * (u1 - u0) // 10 * (k * (w1 - w0) // 10) * (k * height // 10)
                                  for u0, u1, w0, w1, height in CORNER_BLOCKS)
    print(f"profile {profile}: scale {k}, basin {k * TILE // 1000} x {k * TILE // 1000} m, "
          f"{N_F} fluid particles, {len(OBSTACLES)} obstacles, {len(BODIES)} rigid bodies")


if __name__ == "__main__":
    main()
