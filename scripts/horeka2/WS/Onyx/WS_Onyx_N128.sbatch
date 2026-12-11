#!/bin/bash -x
#HoreKa-2 Onyx
#SBATCH --job-name=WS_Onyx_N128
#SBATCH --partition=cpu
#SBATCH --nodes=128
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=24
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# weak scaling: one baseline block per rank, placed side by side along w
profile="horeka2/WS"
blockEdges=(100 200 400)
reps=2

# distHaloMode: 0 single halo (2h), 1 double halo (4h)
halo=0

# loadBalanceWeightModel: MemoryWeighted (estimated memory per particle type), ComputeTimeCalibrated (scaled by the measured compute time per rank)
weightModels=(MemoryWeighted ComputeTimeCalibrated)

# rank layouts: each run as its own job step on the same nodes (cores per node split evenly)
ranksPerNodeList=(8)
coresPerNode=192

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
echo "config profile       = $profile"
echo "block edges          = ${blockEdges[*]} (one block per rank, $reps repetitions)"
echo "halo mode            = $halo"
echo "weight models        = ${weightModels[*]}"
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

# run (rank layouts outermost, repetitions interleaved over the block sizes, weight models innermost)
rcAll=0
for ranksPerNode in "${ranksPerNodeList[@]}"; do
	N_ranks=$(( SLURM_NNODES * ranksPerNode ))
	cpusPerRank=$(( coresPerNode / ranksPerNode ))
	N_blocks=$N_ranks

	for rep in $(seq 1 "$reps"); do
		for n in "${blockEdges[@]}"; do
			edge=$(awk -v n="$n" 'BEGIN { printf "%.2f", n * 0.01 }')
			tank=$(awk -v n="$n" 'BEGIN { printf "%.2f", 2 * n * 0.01 }')
			width=$(awk -v n="$n" -v b="$N_blocks" 'BEGIN { printf "%.2f", b * n * 0.01 }')
			origin="[0.0,0.0,$(awk -v n="$n" -v b="$N_blocks" 'BEGIN { printf "%.2f", -0.5 * b * n * 0.01 }')]"

			for weightModel in "${weightModels[@]}"; do
				exportDir=$(printf "WS_Onyx_N%03d_R%03d_B%d_H%d_%s_rep%d" "$SLURM_NNODES" "$N_ranks" "$n" "$halo" "$weightModel" "$rep")

				echo "--- [ run $exportDir: $ranksPerNode ranks/node x $cpusPerRank cpus, halo mode $halo, weight model $weightModel, fluid $edge x $edge x $width m, tank $tank x $tank x $width m ] ---"
				echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
				srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
					--threads-per-core=1 --distribution=block:block --cpu-bind=verbose,threads --mpi=pmix --time=30 \
					./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed \
					-p "$profile" \
					--sim maxThreadsSim="$cpusPerRank" \
					--sim distHaloMode="$halo" \
					--sim loadBalanceWeightModel="$weightModel" \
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
