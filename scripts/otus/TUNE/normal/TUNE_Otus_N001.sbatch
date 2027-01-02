#!/bin/bash -x
#PC2 Otus normal
#SBATCH --job-name=TUNE_Otus_N001
#SBATCH --account=hpc-prf-stwrbc
#SBATCH --partition=normal
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=24
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# node layout tuning runs one 10 m SS tile of 125M F with ~7.3M B and one ship of ~0.7M R per rank layout, SIMD build and iteration count
profile="TUNE"
maxSteps=200
reps=2
halo=0

# ranks per node (cores per node split evenly), SIMD build, fixed solver iterations
runs=(
	"4 AVX512 10"
	"6 AVX512 10"
	"8 AVX512 10"
	"12 AVX512 10"
	"16 AVX512 10"
	"24 AVX512 10"
	"8 AVX512 5"
	"8 AVX512 15"
	"8 AVX256 5"
	"8 AVX256 10"
	"8 AVX256 15"
)
coresPerNode=192

# binaries per SIMD build
declare -A binaries=(
	[AVX512]="./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed"
	[AVX256]="./out/build/Linux-x64-Release-Headless-CPU-MPI-AVX256/bin/TSP_Distributed"
)

# modules
module purge
module load mpi/OpenMPI/5.0.10-GCC-15.2.0

# toolchain vars
unset CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS LDFLAGS
export CC=gcc
export CXX=g++

# job steps inherit the loaded modules
export SLURM_EXPORT_ENV=ALL

# build location (submit from the repo root)
cd "$SLURM_SUBMIT_DIR"

# diagnostics
echo "--- [ slurm job information ] --------------------------------------------------"
echo "job id               = $SLURM_JOB_ID ($SLURM_JOB_NAME)"
echo "partition            = $SLURM_JOB_PARTITION"
echo "allocated nodes      = $SLURM_JOB_NODELIST ($SLURM_NNODES nodes)"
echo "cores per node       = $coresPerNode"
echo "runs                 = ${#runs[@]} ($reps repetitions)"
echo "config profile       = $profile"
echo "scene                = one SS tile, $maxSteps steps, halo mode $halo"
echo "start time           = $(date '+%Y-%m-%d %H:%M:%S')"
echo "working directory    = $(pwd)"
echo ""
echo "--- [ loaded modules ] ---------------------------------------------------------"
module list
echo ""
echo "--- [ node hardware snapshot ] -------------------------------------------------"
lscpu | grep -E "Model name|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|NUMA node\(s\)|L3"
numactl --hardware
free -h
echo ""
echo "--- [ mpi transport snapshot ] -------------------------------------------------"
ompi_info | grep "Open MPI:"
ucx_info -v | grep -i "version"
ucx_info -d | grep -E "Transport|Device"
echo ""
echo "--- [ run environment snapshot ] -----------------------------------------------"
git log -1 --format="%h %cd %s" --date=iso
git --no-optional-locks status --porcelain --untracked-files=no | head -20
ls -l --time-style=full-iso "${binaries[@]}"
env | grep -E "^(OMP_|TBB_|UCX_|OMPI_MCA_|PMIX_MCA_|I_MPI_)" | sort
grep -H . /sys/class/infiniband/*/ports/*/{state,rate,link_layer}
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
cat /sys/kernel/mm/transparent_hugepage/enabled
uptime
ulimit -l -s -n
echo ""

# run (repetitions outermost)
rcAll=0
for rep in $(seq 1 "$reps"); do
	for run in "${runs[@]}"; do
		read -r ranksPerNode simdArch fixedIters <<< "$run"
		N_ranks=$(( SLURM_NNODES * ranksPerNode ))
		coresPerRank=$(( coresPerNode / ranksPerNode ))
		exportDir=$(printf "TUNE_Otus_N%03d_R%03d_%s_I%02d_rep%d" "$SLURM_NNODES" "$N_ranks" "$simdArch" "$fixedIters" "$rep")

		echo "--- [ run $exportDir: $ranksPerNode ranks/node x $coresPerRank cores, $simdArch, $fixedIters solver iterations ] ---"
		echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
		srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$coresPerRank" \
			--distribution=block:block --cpu-bind=verbose,cores --mpi=pmix --time=15 \
			"${binaries[$simdArch]}" \
			-p "$profile" \
			--sim maxSteps="$maxSteps" \
			--sim fixedIters="$fixedIters" \
			--sim maxThreadsSim="$coresPerRank" \
			--sim distHaloMode="$halo" \
			--sim exportDir="$exportDir" \
			"$@"
		rc=$?
		echo "run exit code        = $rc"
		echo ""
		if [ "$rc" -ne 0 ]; then rcAll=$rc; fi
	done
done

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rcAll"
exit $rcAll
