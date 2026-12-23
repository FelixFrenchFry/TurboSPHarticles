#!/usr/bin/env python3
"""Writes all of the particles of one exported time step that the scene camera can see.

usage: python cull_view_gpu.py <scene.json> <step> <out.npz>
"""

import json
import sys
from pathlib import Path

import cupy as cp
import numpy as np


# --- [ cull settings ] ----------------------------------------------------------------

# grid cells across the image, one particle each
GRID_WIDTH = 7680

# drawn radius per particle size
RADIUS_RATIO = 0.6

# rank of rigid particles (legacy, because rigid particles now also export rank IDs)
RIGID_RANK = 0xFFFF

# smallest visible depth
NEAR_DEPTH = 0.05

# num particles per GPU upload (~ 3-4GB VRAM)
CHUNK_SIZE = 16_000_000


# --- [ particle export ] --------------------------------------------------------------

HEADER_BYTES = 80


# maps the particle fields of an export file without loading them
def open_export(path):
    if np.fromfile(path, np.uint32, 1, offset=12)[0] != HEADER_BYTES:
        raise SystemExit(f"{path} is not a supported particle export")
    N_F, N_B, N_R, N_rankF, N_rankR, N_RB = np.fromfile(path, np.uint64, 6, offset=32).tolist()

    posF = np.memmap(path, np.float32, "r", HEADER_BYTES, (N_F, 3))
    speedF = np.memmap(path, np.float32, "r", HEADER_BYTES + 12 * N_F, N_F)
    rankF = np.memmap(path, np.uint16, "r", HEADER_BYTES + 16 * N_F, N_rankF)
    posR = np.memmap(path, np.float32, "r", HEADER_BYTES + 16 * N_F + 2 * N_rankF, (N_R, 3))

    if N_rankF == 0:
        rankF = np.zeros(N_F, np.uint16)
    return posF, speedF, rankF, posR


# --- [ visibility ] -------------------------------------------------------------------

# right, up, forward direction of the camera as matrix columns
def camera_axes(eye, target):
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.stack([right, up, forward], axis=1).astype(np.float32)


# index, grid cell, depth of each particle in view
def project(pos, camera, grid):
    eye, axes, tanX = camera
    height, width = grid.shape
    x, y, depth = ((cp.asarray(pos) - eye) @ axes).T

    cellsPerSlope = width / (2 * tanX)
    column = cp.floor(width / 2 + x / depth * cellsPerSlope)
    row = cp.floor(height / 2 - y / depth * cellsPerSlope)

    inView = (depth > NEAR_DEPTH) & (column >= 0) & (column < width) & (row >= 0) & (row < height)
    index = cp.nonzero(inView)[0]
    cell = (row[index].astype(cp.int32), column[index].astype(cp.int32))
    return index, cell, depth[index]


# lowers each grid cell to the depth of its nearest particle
def add_depths(pos, camera, nearestDepth):
    for start in range(0, len(pos), CHUNK_SIZE):
        _, cell, depth = project(pos[start:start + CHUNK_SIZE], camera, nearestDepth)
        cp.minimum.at(nearestDepth, cell, depth)


# indices of the particles that are the nearest in their grid cell
def find_visible(pos, camera, nearestDepth):
    visible = [np.empty(0, np.int64)]
    for start in range(0, len(pos), CHUNK_SIZE):
        index, cell, depth = project(pos[start:start + CHUNK_SIZE], camera, nearestDepth)
        visible.append(start + index[depth == nearestDepth[cell]].get())
    return np.concatenate(visible)


# writes the visible particles of one time step to a file
def cull(scene, step, outPath):
    runDir = Path(scene["runDir"])
    posF, speedF, rankF, posR = open_export(runDir / f"particle_data_step_{step:09d}.bin")
    particleSize = json.loads((runDir / "run_meta.json").read_text())["simParams"]["particleSizeF"]

    width, height = scene["resolution"]
    eye = np.array(scene["camera"]["eye"], np.float32)
    axes = camera_axes(eye, np.array(scene["camera"]["target"], np.float32))
    tanX = np.tan(np.radians(scene["camera"]["fovDeg"] / 2))
    camera = (cp.asarray(eye), cp.asarray(axes), tanX)

    # depth of the nearest particle in each grid cell
    nearestDepth = cp.full((GRID_WIDTH * height // width, GRID_WIDTH), cp.inf, cp.float32)
    add_depths(posF, camera, nearestDepth)
    add_depths(posR, camera, nearestDepth)
    visibleF = find_visible(posF, camera, nearestDepth)
    visibleR = find_visible(posR, camera, nearestDepth)

    pos = np.concatenate([posF[visibleF], posR[visibleR]])
    speed = np.concatenate([speedF[visibleF], np.zeros(len(visibleR), np.float32)])
    rank = np.concatenate([rankF[visibleF], np.full(len(visibleR), RIGID_RANK, np.uint16)])

    # drawn at least as large as one grid cell
    cellSize = 2 * tanX / GRID_WIDTH * ((pos - eye) @ axes[:, 2])
    radius = np.maximum(RADIUS_RATIO * particleSize, cellSize).astype(np.float32)

    np.savez(outPath, pos=pos, radius=radius, speed=speed, rank=rank)
    print(f"step {step}, {len(visibleF):,} fluid and {len(visibleR):,} rigid particles visible")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    cull(json.loads(Path(sys.argv[1]).read_text()), int(sys.argv[2]), sys.argv[3])
