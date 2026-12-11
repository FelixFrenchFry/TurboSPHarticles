#!/bin/bash -x
#HoreKa-2 Onyx
#SBATCH --job-name=TUNE_Onyx_N001
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# node layout tuning runs one fixed dam break scene per rank layout x run mode, fluid length x height x length in particles
profile="horeka2/SS"
sceneLength=1000
sceneHeight=250
maxSteps=200
halo=0

# rank layouts split the cores per node evenly
ranksPerNodeList=(8 12 16 24 32 48)
coresPerNode=192

# cores binds both hardware threads of each core to one sim thread, threads binds one hardware thread per core, smt runs one sim thread per hardware thread
runModes=(cores threads smt)

# modules
module purge
module load GCC/15.2.0
module load OpenMPI/5.0.10-GCC-15.2.0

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
echo "ranks per node       = ${ranksPerNodeList[*]} ($coresPerNode cores per node)"
echo "run modes            = ${runModes[*]}"
echo "config profile       = $profile"
echo "scene                = length $sceneLength, height $sceneHeight, $maxSteps steps, halo mode $halo"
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
ls -l --time-style=full-iso ./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed
env | grep -E "^(OMP_|TBB_|UCX_|OMPI_MCA_|PMIX_MCA_|I_MPI_)" | sort
grep -H . /sys/class/infiniband/*/ports/*/{state,rate,link_layer}
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
cat /sys/kernel/mm/transparent_hugepage/enabled
uptime
ulimit -l -s -n
echo ""

n=$sceneLength
h=$sceneHeight
length=$(awk -v n="$n" 'BEGIN { printf "%.2f", n * 0.01 }')
height=$(awk -v h="$h" 'BEGIN { printf "%.2f", h * 0.01 }')
tankLength=$(awk -v n="$n" 'BEGIN { printf "%.2f", 2 * n * 0.01 }')
tankHeight=$(awk -v h="$h" 'BEGIN { printf "%.2f", 2 * h * 0.01 }')
origin="[$(awk -v n="$n" 'BEGIN { printf "%.2f", -n * 0.01 }'),0.0,$(awk -v n="$n" 'BEGIN { printf "%.2f", -0.5 * n * 0.01 }')]"

# run (rank layouts outermost, run modes innermost)
rcAll=0
for ranksPerNode in "${ranksPerNodeList[@]}"; do
	N_ranks=$(( SLURM_NNODES * ranksPerNode ))
	coresPerRank=$(( coresPerNode / ranksPerNode ))

	for runMode in "${runModes[@]}"; do
		case "$runMode" in
			cores) threadsPerCore=1; cpuBind=cores ;;
			threads) threadsPerCore=1; cpuBind=threads ;;
			smt) threadsPerCore=2; cpuBind=threads ;;
		esac
		cpusPerRank=$(( coresPerRank * threadsPerCore ))
		exportDir=$(printf "TUNE_Onyx_N%03d_R%03d_%s" "$SLURM_NNODES" "$N_ranks" "$runMode")

		echo "--- [ run $exportDir: $ranksPerNode ranks/node x $coresPerRank cores x $threadsPerCore threads, cpu binding $cpuBind, fluid $length x $height x $length m, tank $tankLength x $tankHeight x $length m ] ---"
		echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
		srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
			--threads-per-core="$threadsPerCore" --distribution=block:block --cpu-bind=verbose,"$cpuBind" --mpi=pmix --time=30 \
			./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed \
			-p "$profile" \
			--sim maxSteps="$maxSteps" \
			--sim maxThreadsSim="$cpusPerRank" \
			--sim distHaloMode="$halo" \
			--sim exportDir="$exportDir" \
			--scene BreakingDam.fluid.origin="$origin" \
			--scene BreakingDam.fluid.uLen="$length" \
			--scene BreakingDam.fluid.vLen="$height" \
			--scene BreakingDam.fluid.wLen="$length" \
			--scene BreakingDam.container.origin="$origin" \
			--scene BreakingDam.container.uLen="$tankLength" \
			--scene BreakingDam.container.vLen="$tankHeight" \
			--scene BreakingDam.container.wLen="$length" \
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
