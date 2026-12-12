#!/bin/bash -x
#bwUniCluster 3.0 cpu_il
#SBATCH --job-name=HR09_cpu_il_N030
#SBATCH --partition=cpu_il
#SBATCH --nodes=30
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --mem=249600mb
#SBATCH --time=72:00:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# HR showcase: profile HR09 (steps, time step, exports and load balance interval set by the profile)
profile="horeka2/HR09"

# rank layout: 16 cores per rank
ranksPerNode=4
coresPerRank=16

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

N_ranks=$(( SLURM_NNODES * ranksPerNode ))
exportDir=$(printf "HR09_cpu_il_N%03d_R%03d" "$SLURM_NNODES" "$N_ranks")

# diagnostics
echo "--- [ slurm job information ] --------------------------------------------------"
echo "job id               = $SLURM_JOB_ID ($SLURM_JOB_NAME)"
echo "partition            = $SLURM_JOB_PARTITION"
echo "allocated nodes      = $SLURM_JOB_NODELIST ($SLURM_NNODES nodes)"
echo "ranks per node       = $ranksPerNode ($coresPerRank cores per rank)"
echo "config profile       = $profile"
echo "export dir           = $exportDir"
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

# run
echo "--- [ run $exportDir: $N_ranks ranks, $ranksPerNode ranks/node x $coresPerRank cores x 1 threads, cpu binding threads ] ---"
echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$coresPerRank" \
	--threads-per-core=1 --distribution=block:block --cpu-bind=verbose,threads --mpi=pmix \
	./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed \
	-p "$profile" \
	--sim backendType=CPU \
	--sim maxThreadsSim="$coresPerRank" \
	--sim exportDir="$exportDir" \
	"$@"
rc=$?
echo "run exit code        = $rc"
echo ""

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rc"
exit $rc
