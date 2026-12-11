#!/bin/bash -x
#HoreKa-2 Jade
#SBATCH --job-name=WP_Jade_Test
#SBATCH --partition=gpu-b200
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=36
#SBATCH --gres=gpu:4
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# wading pool test: profile WP04 on 2 nodes for a short run (inter-node exchange, B200 step rate, export path)
profile="horeka2/WP04"

# rank layout: one rank per GPU
ranksPerNode=4
coresPerGpu=36

# modules
module purge
module load NVHPC/26.9-CUDA-13.3.0

# same UCX setting as the HPC-X env.sh wrapper
export UCX_CUDA_IPC_ENABLE_MNNVL=no

# toolchain vars
unset CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS LDFLAGS
export CC=gcc
export CXX=g++

# job steps inherit the loaded modules
export SLURM_EXPORT_ENV=ALL

# build location (submit from the repo root)
cd "$SLURM_SUBMIT_DIR"

N_ranks=$(( SLURM_NNODES * ranksPerNode ))
cpusPerRank=$coresPerGpu
exportDir="WP_Jade_Test"

# diagnostics
echo "--- [ slurm job information ] --------------------------------------------------"
echo "job id               = $SLURM_JOB_ID ($SLURM_JOB_NAME)"
echo "partition            = $SLURM_JOB_PARTITION"
echo "allocated nodes      = $SLURM_JOB_NODELIST ($SLURM_NNODES nodes)"
echo "ranks per node       = $ranksPerNode ($coresPerGpu cores per rank)"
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
nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id --format=csv
nvidia-smi topo -m
# HPC-X tools (not on PATH), found next to the MPI library
ompiDir=$(dirname "$(mpicxx --showme:libdirs | awk '{print $1}')")
"$ompiDir/bin/ompi_info" --parsable --all | grep -E "mpi_built_with_cuda_support|accelerator"
"$ompiDir/../ucx/bin/ucx_info" -v
"$ompiDir/../ucx/bin/ucx_info" -d | grep -i -E "transport:.*(cuda|gdr)"
echo ""
echo "--- [ run environment snapshot ] -----------------------------------------------"
git log -1 --format="%h %cd %s" --date=iso
git --no-optional-locks status --porcelain --untracked-files=no | head -20
ls -l --time-style=full-iso ./out/build/Linux-arm64-Release-Headless-CUDA-MPI/bin/TSP_Distributed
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
	--threads-per-core=1 --distribution=block:block --cpu-bind=verbose,cores --mpi=pmix \
	./out/build/Linux-arm64-Release-Headless-CUDA-MPI/bin/TSP_Distributed \
	-p "$profile" \
	--sim backendType=GPU \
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
