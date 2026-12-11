#!/bin/bash -x
#HoreKa-2 Onyx
#SBATCH --job-name=SS_Onyx_N128
#SBATCH --partition=cpu
#SBATCH --nodes=128
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=24
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# strong scaling: fixed dam break scenes, fluid length x height x length in particles
profile="horeka2/SS"
sceneNames=(small medium big huge)
sceneLengths=(1000 2000 4000 8000)
sceneHeight=500
reps=1

# scenes above this fluid particle count per node are skipped
maxParticlesPerNode=2400000000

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
echo "scenes               = ${sceneNames[*]} (lengths ${sceneLengths[*]}, height $sceneHeight, $reps repetitions)"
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

# run (rank layouts outermost, repetitions interleaved over the scenes, weight models innermost)
rcAll=0
for ranksPerNode in "${ranksPerNodeList[@]}"; do
	N_ranks=$(( SLURM_NNODES * ranksPerNode ))
	cpusPerRank=$(( coresPerNode / ranksPerNode ))

	for rep in $(seq 1 "$reps"); do
		for i in "${!sceneNames[@]}"; do
			scene=${sceneNames[$i]}
			n=${sceneLengths[$i]}
			h=$sceneHeight

			N_particlesPerNode=$(( n * n * h / SLURM_NNODES ))
			if [ "$N_particlesPerNode" -gt "$maxParticlesPerNode" ]; then
				echo "--- [ skip $scene: $N_particlesPerNode fluid particles per node exceed $maxParticlesPerNode ] ---"
				echo ""
				continue
			fi

			length=$(awk -v n="$n" 'BEGIN { printf "%.2f", n * 0.01 }')
			height=$(awk -v h="$h" 'BEGIN { printf "%.2f", h * 0.01 }')
			tankLength=$(awk -v n="$n" 'BEGIN { printf "%.2f", 2 * n * 0.01 }')
			tankHeight=$(awk -v h="$h" 'BEGIN { printf "%.2f", 2 * h * 0.01 }')
			origin="[$(awk -v n="$n" 'BEGIN { printf "%.2f", -n * 0.01 }'),0.0,$(awk -v n="$n" 'BEGIN { printf "%.2f", -0.5 * n * 0.01 }')]"

			for weightModel in "${weightModels[@]}"; do
				exportDir=$(printf "SS_Onyx_N%03d_R%03d_%s_H%d_%s_rep%d" "$SLURM_NNODES" "$N_ranks" "$scene" "$halo" "$weightModel" "$rep")

				echo "--- [ run $exportDir: $ranksPerNode ranks/node x $cpusPerRank cpus, halo mode $halo, weight model $weightModel, fluid $length x $height x $length m, tank $tankLength x $tankHeight x $length m ] ---"
				echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
				srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
					--threads-per-core=1 --distribution=block:block --cpu-bind=verbose,threads --mpi=pmix --time=90 \
					./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed \
					-p "$profile" \
					--sim maxThreadsSim="$cpusPerRank" \
					--sim distHaloMode="$halo" \
					--sim loadBalanceWeightModel="$weightModel" \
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
	done
done

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rcAll"
exit $rcAll
