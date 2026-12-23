#!/usr/bin/env python3
"""Renders a video of the exported time steps of a run, frames that already exist are kept.

usage: python make_video_ffmpeg.py <scene.json>
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from cull_view_gpu import open_export


# --- [ video settings ] ---------------------------------------------------------------

BLENDER = "blender"
SCRIPT_DIR = Path(__file__).resolve().parent
FRAME_RATE = 24

# AV1 quantizer from 0 to 255, lower is better quality
VIDEO_QP = 25

# speedMax is the speed below which 95 % of the moving water stays
MOVING_SPEED = 0.4
SPEED_PERCENTILE = 95

# speeds read per time step, in blocks spread over all particles
SAMPLE_BLOCKS = 100
SAMPLE_BLOCK_SIZE = 2000


# --- [ time steps ] -------------------------------------------------------------------

# time step of each export file in the step range of the scene
def find_steps(runDir, scene):
    firstStep, lastStep = scene.get("stepRange", [0, math.inf])
    steps = sorted(int(path.stem.split("_")[-1]) for path in runDir.glob("particle_data_step_*.bin"))
    return [step for step in steps if firstStep <= step <= lastStep]


# upper end of the speed colors, the same for all frames of a video (MOVING_SPEED if no water moves)
def measure_speed_max(runDir, steps):
    moving = []
    for step in steps:
        _, speedF, _, _ = open_export(runDir / f"particle_data_step_{step:09d}.bin")
        for start in np.linspace(0, max(len(speedF) - SAMPLE_BLOCK_SIZE, 0), SAMPLE_BLOCKS, dtype=int):
            speed = speedF[start:start + SAMPLE_BLOCK_SIZE]
            moving.append(speed[speed > MOVING_SPEED])
    moving = np.concatenate(moving)
    return float(np.percentile(moving, SPEED_PERCENTILE)) if len(moving) else MOVING_SPEED


# --- [ frames, video ] ----------------------------------------------------------------

# culls the particles of one time step, then renders them
def make_frame(scenePath, step, speedMax, framePath):
    visiblePath = framePath.with_name("visible.npz")
    unfinishedPath = framePath.with_name("unfinished.png")
    subprocess.run([sys.executable, SCRIPT_DIR / "cull_view_gpu.py", scenePath, str(step), visiblePath],
        check=True, stdout=subprocess.DEVNULL)
    subprocess.run([BLENDER, "-b", "--python-exit-code", "1", "-P", SCRIPT_DIR / "render_view_blender.py", "--",
        scenePath, visiblePath, unfinishedPath, str(speedMax)], check=True, stdout=subprocess.DEVNULL)
    visiblePath.unlink()
    unfinishedPath.replace(framePath)


# stops if the existing frames show another version of the scene, any step range is fine
def check_scene(scene, frameDir):
    savedPath = frameDir / "scene.json"
    look = {key: value for key, value in scene.items() if key != "stepRange"}
    if savedPath.exists() and json.loads(savedPath.read_text()) != look:
        raise SystemExit(f"The scene changed since the frames in {frameDir} were rendered, delete that folder first")
    savedPath.write_text(json.dumps(look, indent=2))


# joins the frames into one AV1 video
def encode(framePaths, videoPath):
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FRAME_RATE),
        "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709",
        "-c:v", "av1_nvenc", "-preset", "p7", "-rc", "constqp", "-qp", str(VIDEO_QP), "-pix_fmt", "p010le", videoPath],
        stdin=subprocess.PIPE)
    for framePath in framePaths:
        ffmpeg.stdin.write(framePath.read_bytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise SystemExit("ffmpeg failed")


# renders the missing frames of a scene, then the video
def main(scenePath):
    scene = json.loads(scenePath.read_text())
    runDir = Path(scene["runDir"])
    steps = find_steps(runDir, scene)
    if not steps:
        raise SystemExit(f"No exported time steps of the scene found in {runDir}")
    frameDir = runDir / "videos" / scenePath.stem
    frameDir.mkdir(parents=True, exist_ok=True)
    check_scene(scene, frameDir)

    speedMaxPath = frameDir / "speedMax.txt"
    if scene["color"] != "speed":
        speedMax = 0.0
    elif "speedMax" in scene:
        speedMax = scene["speedMax"]
    elif speedMaxPath.exists():
        speedMax = float(speedMaxPath.read_text())
    else:
        speedMax = measure_speed_max(runDir, steps)
        speedMaxPath.write_text(str(speedMax))
    print(f"{len(steps)} time steps" + (f", speedMax {speedMax:.2f} m/s" if speedMax else ""))

    framePaths = [frameDir / f"frame_{step:09d}.png" for step in steps]
    for i, (step, framePath) in enumerate(zip(steps, framePaths)):
        if not framePath.exists():
            make_frame(scenePath, step, speedMax, framePath)
            print(f"frame {i + 1} of {len(steps)} rendered, step {step}", flush=True)

    videoPath = frameDir.with_name(f"{frameDir.name}.mp4")
    encode(framePaths, videoPath)
    print(f"{videoPath} written")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve())
