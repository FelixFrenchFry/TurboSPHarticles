#!/bin/bash -l
#NHR-NORD Emmy P3 login node (glogin11 or glogin12)

# build: distributed CPU binary for the medium96s job scripts (x86_64, same modules as the runs)
# usage: bash -l scripts/emmy/build_medium96s.sh [preset]
set -e
preset="${1:-Linux-x64-Release-Headless-CPU-MPI}"

# modules
module purge
module load gcc/14.2.0
module load openmpi/5.0.6
module load cmake/3.30.5
module load ninja/1.12.1

# toolchain vars
unset CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS LDFLAGS
export CC=gcc
export CXX=g++

# configure and build
cd "$(dirname "$0")/../.."
cmake --preset "$preset"
cmake --build --preset "$preset" --parallel 16
ls -l "out/build/$preset/bin/TSP_Distributed"
