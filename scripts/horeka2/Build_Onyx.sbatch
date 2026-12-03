#!/bin/bash -x
#HoreKa-2 Onyx
#SBATCH --job-name=Build_Onyx
#SBATCH --partition=dev-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# build: distributed CPU binary for the Onyx job scripts (x86_64, same modules as the runs)
preset="Linux-x64-Release-Headless-CPU-MPI"

# modules
module purge
module load GCC/15.2.0
module load OpenMPI/5.0.10-GCC-15.2.0
module load CMake/3.31.11-GCCcore-15.2.0
module load Ninja/1.13.2-GCCcore-15.2.0

# toolchain vars
unset CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS LDFLAGS
export CC=gcc
export CXX=g++

# build location (submit from the repo root)
cd "$SLURM_SUBMIT_DIR"

binary="./out/build/$preset/bin/TSP_Distributed"

# diagnostics
echo "--- [ slurm job information ] --------------------------------------------------"
echo "job id               = $SLURM_JOB_ID ($SLURM_JOB_NAME)"
echo "partition            = $SLURM_JOB_PARTITION"
echo "allocated nodes      = $SLURM_JOB_NODELIST ($SLURM_NNODES nodes)"
echo "build cpus           = $SLURM_CPUS_PER_TASK"
echo "preset               = $preset"
echo "start time           = $(date '+%Y-%m-%d %H:%M:%S')"
echo "working directory    = $(pwd)"
echo ""
echo "--- [ loaded modules ] ---------------------------------------------------------"
module list
echo ""
echo "--- [ build tools ] ------------------------------------------------------------"
for tool in cmake ninja git gcc mpicxx; do
	if ! command -v "$tool" > /dev/null; then
		echo "missing build tool: $tool"
		exit 1
	fi
	echo "$tool = $(command -v "$tool")"
done
cmake --version | head -n 1
ninja --version
if [ ! -f external/vcpkg/scripts/buildsystems/vcpkg.cmake ]; then
	echo "missing vcpkg submodule, run: git submodule update --init external/vcpkg"
	exit 1
fi
echo ""

# configure and build
echo "--- [ configure $preset ] ---"
cmake --preset "$preset"
rc=$?
if [ "$rc" -eq 0 ]; then
	echo "--- [ build $preset: $SLURM_CPUS_PER_TASK jobs ] ---"
	cmake --build --preset "$preset" --parallel "$SLURM_CPUS_PER_TASK"
	rc=$?
fi
if [ "$rc" -eq 0 ] && [ ! -x "$binary" ]; then
	echo "missing binary: $binary"
	rc=1
fi
if [ "$rc" -eq 0 ]; then
	ls -l "$binary"
	ldd "$binary" | grep -i -E "mpi|tbb"
fi
echo ""

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rc"
exit $rc
