#!/bin/bash -l
#PC2 Otus login node

# build: distributed CPU binaries for the normal job scripts (x86_64, AVX512 and AVX256, same modules as the runs)
# usage: bash -l scripts/otus/build_normal.sh
set -e
preset="Linux-x64-Release-Headless-CPU-MPI"

# modules
module purge
module load mpi/OpenMPI/5.0.10-GCC-15.2.0
module load devel/CMake/3.31.11-GCCcore-15.2.0
module load tools/Ninja/1.13.2-GCCcore-15.2.0
module load tools/UnZip/6.0-GCCcore-15.2.0

# vcpkg uses the zip of GCCcore 14.3.0
export PATH="$PATH:/opt/software/pc2/EB-SW/software/Zip/3.0-GCCcore-14.3.0/bin"

# toolchain vars
unset CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS LDFLAGS
export CC=gcc
export CXX=g++

# configure and build
cd "$(dirname "$0")/../.."
cmake --preset "$preset" -DTSP_CPU_SIMD_ARCH=AVX512
cmake --build "out/build/$preset" --parallel 32
cmake --preset "$preset" -B "out/build/$preset-AVX256" -DTSP_CPU_SIMD_ARCH=AVX256
cmake --build "out/build/$preset-AVX256" --parallel 32
ls -l "out/build/$preset/bin/TSP_Distributed" "out/build/$preset-AVX256/bin/TSP_Distributed"
