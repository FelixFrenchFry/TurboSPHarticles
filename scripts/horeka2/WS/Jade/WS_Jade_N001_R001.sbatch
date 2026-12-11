#!/bin/bash -x
#HoreKa-2 Jade
#SBATCH --job-name=WS_Jade_N001_R001
#SBATCH --partition=gpu-b200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=36
#SBATCH --gres=gpu:4
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# weak scaling: one baseline block per rank, placed side by side along w
profile="horeka2/WS"
blockEdges=(200 400 600 800)
reps=2

# distHaloMode: 0 single halo (2h), 1 double halo (4h)
haloModes=(0 1)

# rank layouts: each run as its own job step on the same nodes (one rank per GPU)
ranksPerNodeList=(1)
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

# diagnostics
echo "--- [ slurm job information ] --------------------------------------------------"
echo "job id               = $SLURM_JOB_ID ($SLURM_JOB_NAME)"
echo "partition            = $SLURM_JOB_PARTITION"
echo "allocated nodes      = $SLURM_JOB_NODELIST ($SLURM_NNODES nodes)"
echo "ranks per node       = ${ranksPerNodeList[*]} ($coresPerGpu cores per rank)"
echo "config profile       = $profile"
echo "block edges          = ${blockEdges[*]} (one block per rank, $reps repetitions)"
echo "halo modes           = ${haloModes[*]}"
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

# run (rank layouts outermost, repetitions interleaved over the block sizes, halo modes innermost)
rcAll=0
for ranksPerNode in "${ranksPerNodeList[@]}"; do
	N_ranks=$(( SLURM_NNODES * ranksPerNode ))
	cpusPerRank=$coresPerGpu
	N_blocks=$N_ranks

	for rep in $(seq 1 "$reps"); do
		for n in "${blockEdges[@]}"; do
			edge=$(awk -v n="$n" 'BEGIN { printf "%.2f", n * 0.01 }')
			tank=$(awk -v n="$n" 'BEGIN { printf "%.2f", 2 * n * 0.01 }')
			width=$(awk -v n="$n" -v b="$N_blocks" 'BEGIN { printf "%.2f", b * n * 0.01 }')
			origin="[0.0,0.0,$(awk -v n="$n" -v b="$N_blocks" 'BEGIN { printf "%.2f", -0.5 * b * n * 0.01 }')]"

			for halo in "${haloModes[@]}"; do
				exportDir=$(printf "WS_Jade_N%03d_R%03d_B%d_H%d_rep%d" "$SLURM_NNODES" "$N_ranks" "$n" "$halo" "$rep")

				echo "--- [ run $exportDir: $ranksPerNode ranks/node x $cpusPerRank cpus, halo mode $halo, fluid $edge x $edge x $width m, tank $tank x $tank x $width m ] ---"
				echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
				srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
					--threads-per-core=1 --distribution=block:block --cpu-bind=verbose,cores --mpi=pmix --time=45 \
					./out/build/Linux-arm64-Release-Headless-CUDA-MPI/bin/TSP_Distributed \
					-p "$profile" \
					--sim backendType=GPU \
					--sim maxThreadsSim="$cpusPerRank" \
					--sim distHaloMode="$halo" \
					--sim exportDir="$exportDir" \
					--scene BreakingDam.fluid.origin="$origin" \
					--scene BreakingDam.fluid.uLen="$edge" \
					--scene BreakingDam.fluid.vLen="$edge" \
					--scene BreakingDam.fluid.wLen="$width" \
					--scene BreakingDam.container.origin="$origin" \
					--scene BreakingDam.container.uLen="$tank" \
					--scene BreakingDam.container.vLen="$tank" \
					--scene BreakingDam.container.wLen="$width" \
					"$@"
				rc=$?
				echo "run exit code        = $rc"
				echo ""
				if [ "$rc" -ne 0 ]; then rcAll=$rc; fi
			done
		done
	done
done

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rcAll"
exit $rcAll
