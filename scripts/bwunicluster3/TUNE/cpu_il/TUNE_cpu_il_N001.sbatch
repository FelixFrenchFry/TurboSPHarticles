#!/bin/bash -x
#bwUniCluster 3.0 cpu_il
#SBATCH --job-name=TUNE_cpu_il_N001
#SBATCH --partition=cpu_il
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --mem=249600mb
#SBATCH --time=04:00:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# node layout tuning runs one 10 m SS tile of 125M F with ~7.3M B and one ship of ~0.7M R per rank layout x run mode
profile="TUNE"
maxSteps=200
halo=0

# rank layouts split the cores per node evenly
ranksPerNodeList=(2 4 8 16 32)
coresPerNode=64

# cores binds both hardware threads of each core to one sim thread, threads binds one hardware thread per core, smt runs one sim thread per hardware thread
runModes=(cores threads smt)

# modules
module purge
module load compiler/gnu/15.2
module load mpi/openmpi/5.0.8-gnu-15.2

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
		exportDir=$(printf "TUNE_cpu_il_N%03d_R%03d_%s" "$SLURM_NNODES" "$N_ranks" "$runMode")

		echo "--- [ run $exportDir: $ranksPerNode ranks/node x $coresPerRank cores x $threadsPerCore threads, cpu binding $cpuBind ] ---"
		echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
		srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
			--threads-per-core="$threadsPerCore" --distribution=block:block --cpu-bind=verbose,"$cpuBind" --mpi=pmix --time=30 \
			./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed \
			-p "$profile" \
			--sim maxSteps="$maxSteps" \
			--sim maxThreadsSim="$cpusPerRank" \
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
