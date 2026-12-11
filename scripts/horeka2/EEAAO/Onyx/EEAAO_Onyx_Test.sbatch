#!/bin/bash -x
#HoreKa-2 Onyx
#SBATCH --job-name=EEAAO_Onyx_Test
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=24
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# EEAAO test: profile EEAAO04 on 2 nodes for a short run (CPU step rate, export path)
profile="horeka2/EEAAO04"
exportDir="EEAAO_Onyx_Test"

# rank layout: 24 cores per rank (one NUMA domain)
ranksPerNode=8
coresPerRank=24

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

N_ranks=$(( SLURM_NNODES * ranksPerNode ))
cpusPerRank=$coresPerRank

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

# run
echo "--- [ run $exportDir: $N_ranks ranks, $ranksPerNode ranks/node x $cpusPerRank cpus ] ---"
echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
	--threads-per-core=1 --distribution=block:block --cpu-bind=verbose,threads --mpi=pmix \
	./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed \
	-p "$profile" \
	--sim maxThreadsSim="$cpusPerRank" \
	--sim exportDir="$exportDir" \
	--sim maxSteps=1000 \
	--sim exportInterval=250 \
	"$@"
rc=$?
echo "run exit code        = $rc"
echo ""

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rc"
exit $rc
