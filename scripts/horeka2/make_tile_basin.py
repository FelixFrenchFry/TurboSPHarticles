#!/usr/bin/env python3
"""Writes a BoundaryRigidMeshes profile of 3 m benchmark tiles laid out in one open basin.

The rank grid is 2^ceil(k/2) x 2^floor(k/2) for 2^k ranks with a square block of tiles
per rank. Tile (i, j) is turned by ((i + 2j) mod 4) x 90 degrees. Every rank block holds
one rigid cube in a hashed tile.
"""

import argparse
import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
BASE_PROFILE = "horeka2/WS"


# --------------------------------------------------------------------------------------
# --- [ tile layout in millimeters, u and w in tile coordinates, v up ] ----------------
# --------------------------------------------------------------------------------------

TILE = 3000
BASIN_HEIGHT = 3000

# fluid blocks as (u0, u1, w0, w1, height), 4,000,000 fluid particles at particle size 0.01
FLUID_BLOCKS = [
    (0, 600, 0, 3000, 1000),      # A column
    (600, 1000, 0, 3000, 200),    # B layer
    (1800, 3000, 0, 3000, 500),   # D layer
    (1000, 1800, 0, 500, 200),    # E strip
    (1000, 1800, 2500, 3000, 200),  # F strip
]

# C wall center, 5 mm smaller than its 0.8 x 2.0 m slot on every wetted side
WALL_CENTER = (1400, 300, 1500)
WALL_MODEL = "TileWall"
WALL_EXTENT = 1.99

# G cube resting 5 mm above the D water line in one tile per rank block, w center hashed on a 1 cm grid
CUBE_U = 2400
CUBE_V = 755
CUBE_W_MIN = 500
CUBE_W_MAX = 2500
CUBE_SEED = 1
CUBE_MODEL = "UnitCube"
CUBE_EXTENT = 0.5
CUBE_DENSITY = 500.0


# --------------------------------------------------------------------------------------
# --- [ placement ] --------------------------------------------------------------------
# --------------------------------------------------------------------------------------

def rank_grid(ranks):
    k = ranks.bit_length() - 1
    if ranks < 1 or ranks != 1 << k:
        raise SystemExit(f"--ranks must be a power of two, got {ranks}")
    return 1 << ((k + 1) // 2), 1 << (k // 2)


def rotate(u, w, quarterTurns):
    # quarter turns about the tile center, (u, w) -> (3 m - w, u) per turn
    for _ in range(quarterTurns):
        u, w = TILE - w, u
    return u, w


def index_hash(i, j, salt):
    # integer mix of a grid index, identical on every platform and Python version
    h = ((i * 73856093) ^ (j * 19349663) ^ (CUBE_SEED * 83492791) ^ (salt * 2654435761)) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return h ^ (h >> 16)


def meters(mm):
    return mm / 1000.0


def make_box(u0, u1, v0, v1, w0, w1):
    return {
        "origin": [meters(u0), meters(v0), meters(w0)],
        "uDir": [1.0, 0.0, 0.0],
        "vDir": [0.0, 1.0, 0.0],
        "wDir": [0.0, 0.0, 1.0],
        "uLen": meters(u1 - u0),
        "vLen": meters(v1 - v0),
        "wLen": meters(w1 - w0),
    }


def build_scenario(nU, nW, side):
    fluid = []
    boundaryBodies = []
    rigidBodies = []
    for i in range(nU):
        for j in range(nW):
            turns = (i + 2 * j) % 4
            tileU = i * TILE
            tileW = j * TILE

            for u0, u1, w0, w1, height in FLUID_BLOCKS:
                ua, wa = rotate(u0, w0, turns)
                ub, wb = rotate(u1, w1, turns)
                fluid.append(make_box(
                    tileU + min(ua, ub), tileU + max(ua, ub), 0, height,
                    tileW + min(wa, wb), tileW + max(wa, wb)))

            wallU, wallW = rotate(WALL_CENTER[0], WALL_CENTER[2], turns)
            boundaryBodies.append({
                "model": WALL_MODEL,
                "modelTargetExtent": WALL_EXTENT,
                "boundaryMesh": {
                    "centerOfPosition": [meters(tileU + wallU), meters(WALL_CENTER[1]), meters(tileW + wallW)],
                    "yawDeg": 90.0 * (turns % 2),
                    "pitchDeg": 0.0,
                    "rollDeg": 0.0,
                },
            })

            # the cube goes into the hashed tile of the side x side rank block holding this tile
            cubeTile = index_hash(i // side, j // side, 1) % (side * side)
            if (i % side) + side * (j % side) != cubeTile:
                continue

            cubeW = CUBE_W_MIN + 10 * (index_hash(i, j, 0) % ((CUBE_W_MAX - CUBE_W_MIN) // 10 + 1))
            u, w = rotate(CUBE_U, cubeW, turns)
            rigidBodies.append({
                "model": CUBE_MODEL,
                "modelTargetExtent": CUBE_EXTENT,
                "rigidBody": {
                    "centerOfPosition": [meters(tileU + u), meters(CUBE_V), meters(tileW + w)],
                    "yawDeg": 0.0,
                    "pitchDeg": 0.0,
                    "rollDeg": 0.0,
                },
                "rigidDensity": CUBE_DENSITY,
                "rigidInitVel": [0.0, 0.0, 0.0],
                "rigidInitOmega": [0.0, 0.0, 0.0],
            })

    return {
        "type": "BoundaryRigidMeshes",
        "container": make_box(0, nU * TILE, 0, BASIN_HEIGHT, 0, nW * TILE),
        "fluid": fluid,
        "boundaryBodies": boundaryBodies,
        "rigidBodies": rigidBodies,
    }


# --------------------------------------------------------------------------------------
# --- [ output ] -----------------------------------------------------------------------
# --------------------------------------------------------------------------------------

def write_list(out, key, entries, last):
    out.write(f'      "{key}": [\n')
    for n, entry in enumerate(entries):
        comma = "," if n + 1 < len(entries) else ""
        out.write("        " + json.dumps(entry, separators=(", ", ": ")) + comma + "\n")
    out.write("      ]" + ("" if last else ",") + "\n")


def write_scenarios(path, scenario):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write('{\n  "scenarios": {\n    "BoundaryRigidMeshes": {\n')
        out.write(f'      "type": {json.dumps(scenario["type"])},\n')
        out.write(f'      "container": {json.dumps(scenario["container"], separators=(", ", ": "))},\n')
        write_list(out, "fluid", scenario["fluid"], False)
        if "fluidCylinders" in scenario:
            write_list(out, "fluidCylinders", scenario["fluidCylinders"], False)
        write_list(out, "boundaryBodies", scenario["boundaryBodies"], False)
        write_list(out, "rigidBodies", scenario["rigidBodies"], True)
        out.write("    }\n  }\n}\n")


def write_params(path):
    params = json.loads((CONFIG_DIR / BASE_PROFILE / "params.json").read_text(encoding="utf-8"))
    params["scenarioType"] = "BoundaryRigidMeshes"
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(params, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, required=True, help="rank count, a power of two")
    parser.add_argument("--tiles-per-rank", type=int, required=True, help="a square number, e.g. 1, 4, 16")
    parser.add_argument("--profile", required=True, help="profile directory below configs/, letters, digits and '_' only, e.g. horeka2/WS/tiles/R0008_T04")
    args = parser.parse_args()

    side = math.isqrt(args.tiles_per_rank)
    if args.tiles_per_rank < 1 or side * side != args.tiles_per_rank:
        raise SystemExit(f"--tiles-per-rank must be a square number, got {args.tiles_per_rank}")
    rankU, rankW = rank_grid(args.ranks)
    nU, nW = rankU * side, rankW * side

    profileDir = CONFIG_DIR / args.profile
    profileDir.mkdir(parents=True, exist_ok=True)
    write_scenarios(profileDir / "scenarios.json", build_scenario(nU, nW, side))
    write_params(profileDir / "params.json")

    N_F = nU * nW * sum((u1 - u0) // 10 * (w1 - w0) // 10 * height // 10 for u0, u1, w0, w1, height in FLUID_BLOCKS)
    print(f"profile {args.profile}: {args.ranks} ranks as {rankU} x {rankW}, {nU} x {nW} tiles, "
          f"basin {nU * TILE // 1000} x {nW * TILE // 1000} m, {N_F} fluid particles, "
          f"{nU * nW} walls, {rankU * rankW} rigid bodies")


if __name__ == "__main__":
    main()
