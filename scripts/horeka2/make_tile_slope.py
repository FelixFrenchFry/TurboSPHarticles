#!/usr/bin/env python3
"""Writes a BoundaryRigidMeshes profile of 10 m strong scaling tiles laid out in one open basin.

The tiles form an n x n grid. Tile (i, j) is turned by ((i + 2j) mod 4) x 90 degrees. Every
tile holds one ship resting just above the sea next to its column.
"""

import argparse
import json
import math

from make_tile_basin import CONFIG_DIR, index_hash, make_box, meters, write_scenarios


BASE_PROFILE = "horeka2/SS"


# --------------------------------------------------------------------------------------
# --- [ tile layout in millimeters, u and w in tile coordinates, v up ] ----------------
# --------------------------------------------------------------------------------------

TILE = 10000
BASIN_HEIGHT = 4000

# fluid blocks as (u0, u1, w0, w1, height), 125,000,000 fluid particles at particle size 0.01
FLUID_BLOCKS = [
    (0, 2500, 0, 10000, 3000),        # column
    (2500, 5000, 0, 10000, 1250),     # sea
    (5000, 7500, 4000, 6000, 1250),   # hole through the slope
    (7500, 10000, 0, 10000, 500),     # right basin
]

# slope wedge centers on both sides of the hole, each wedge rising along +u to a vertical back
SLOPE_CENTERS = [(6250, 1000, 2000), (6250, 1000, 8000)]
SLOPE_MODEL = "TileSlope"
SLOPE_EXTENT = 3.99

# ship lengthwise along w with its bounding box 1.6 particle widths off the nearest fluid faces
SHIP_MODEL = "EverGiven"
SHIP_EXTENT = 4.0
SHIP_DENSITY = 500.0
SHIP_BOX_U = 2516
SHIP_BOX_V = 1266
SHIP_W_MIN = 2100
SHIP_W_MAX = 7900

# volume centroid offsets of the ship mesh at SHIP_EXTENT, measured from its OBJ
SHIP_CENTROID_OVER_BEAM_MIN = 299.854
SHIP_CENTROID_OVER_KEEL = 269.271
SHIP_BOX_MID_OVER_CENTROID = 121.136


# --------------------------------------------------------------------------------------
# --- [ placement ] --------------------------------------------------------------------
# --------------------------------------------------------------------------------------

def rotate(u, w, quarterTurns):
    # quarter turns about the tile center, (u, w) -> (10 m - w, u) per turn
    for _ in range(quarterTurns):
        u, w = TILE - w, u
    return u, w


def build_scenario(n):
    fluid = []
    boundaryBodies = []
    rigidBodies = []
    for i in range(n):
        for j in range(n):
            turns = (i + 2 * j) % 4
            tileU = i * TILE
            tileW = j * TILE

            for u0, u1, w0, w1, height in FLUID_BLOCKS:
                ua, wa = rotate(u0, w0, turns)
                ub, wb = rotate(u1, w1, turns)
                fluid.append(make_box(
                    tileU + min(ua, ub), tileU + max(ua, ub), 0, height,
                    tileW + min(wa, wb), tileW + max(wa, wb)))

            for slopeU, slopeV, slopeW in SLOPE_CENTERS:
                u, w = rotate(slopeU, slopeW, turns)
                boundaryBodies.append({
                    "model": SLOPE_MODEL,
                    "modelTargetExtent": SLOPE_EXTENT,
                    "boundaryMesh": {
                        "centerOfPosition": [meters(tileU + u), meters(slopeV), meters(tileW + w)],
                        "yawDeg": float(-90 * turns % 360),
                        "pitchDeg": 0.0,
                        "rollDeg": 0.0,
                    },
                })

            # yaw 90 points the ship's length along -w, its beam along +u
            shipW = SHIP_W_MIN + 10 * (index_hash(i, j, 0) % ((SHIP_W_MAX - SHIP_W_MIN) // 10 + 1))
            u, w = rotate(SHIP_BOX_U + SHIP_CENTROID_OVER_BEAM_MIN, shipW + SHIP_BOX_MID_OVER_CENTROID, turns)
            rigidBodies.append({
                "model": SHIP_MODEL,
                "modelTargetExtent": SHIP_EXTENT,
                "rigidBody": {
                    "centerOfPosition": [round(meters(tileU + u), 6),
                                         round(meters(SHIP_BOX_V + SHIP_CENTROID_OVER_KEEL), 6),
                                         round(meters(tileW + w), 6)],
                    "yawDeg": float((90 - 90 * turns) % 360),
                    "pitchDeg": 0.0,
                    "rollDeg": 0.0,
                },
                "rigidDensity": SHIP_DENSITY,
                "rigidInitVel": [0.0, 0.0, 0.0],
                "rigidInitOmega": [0.0, 0.0, 0.0],
            })

    return {
        "type": "BoundaryRigidMeshes",
        "container": make_box(0, n * TILE, 0, BASIN_HEIGHT, 0, n * TILE),
        "fluid": fluid,
        "boundaryBodies": boundaryBodies,
        "rigidBodies": rigidBodies,
    }


# --------------------------------------------------------------------------------------
# --- [ output ] -----------------------------------------------------------------------
# --------------------------------------------------------------------------------------

def write_params(path):
    params = json.loads((CONFIG_DIR / BASE_PROFILE / "params.json").read_text(encoding="utf-8"))
    params["scenarioType"] = "BoundaryRigidMeshes"
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(params, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=int, required=True, help="a square number, e.g. 1, 4, 16, 64, 256")
    parser.add_argument("--profile", required=True, help="profile directory below configs/, letters, digits and '_' only, e.g. horeka2/SS/tiles/T016")
    args = parser.parse_args()

    n = math.isqrt(args.tiles)
    if args.tiles < 1 or n * n != args.tiles:
        raise SystemExit(f"--tiles must be a square number, got {args.tiles}")

    profileDir = CONFIG_DIR / args.profile
    profileDir.mkdir(parents=True, exist_ok=True)
    write_scenarios(profileDir / "scenarios.json", build_scenario(n))
    write_params(profileDir / "params.json")

    N_F = n * n * sum((u1 - u0) // 10 * (w1 - w0) // 10 * height // 10 for u0, u1, w0, w1, height in FLUID_BLOCKS)
    print(f"profile {args.profile}: {n} x {n} tiles, basin {n * TILE // 1000} x {n * TILE // 1000} m, "
          f"{N_F} fluid particles, {2 * n * n} slopes, {n * n} ships")


if __name__ == "__main__":
    main()
