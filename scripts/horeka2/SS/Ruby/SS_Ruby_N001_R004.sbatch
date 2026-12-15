#!/bin/bash -x
#HoreKa-2 Ruby
#SBATCH --job-name=SS_Ruby_N001_R004
#SBATCH --partition=gpu-h200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:4
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# strong scaling, fixed grids of 10 m tiles, each tile holds 125M F with ~5.5M B, one ship of ~1M R
profile="horeka2/SS"
sceneNames=(tiny small medium big huge)
sceneTiles=(1 4 16 64 256)
reps=1

# scenes above this fluid particle count per GPU (a quarter of the per node count) are skipped
maxParticlesPerNode=1800000000
gpusPerNode=4
maxParticlesPerRank=$(( maxParticlesPerNode / gpusPerNode ))

# distHaloMode: 0 single halo (2h), 1 double halo (4h)
haloModes=(0 1)

# loadBalanceWeightModel: MemoryHeur (estimated memory per particle type), ComputeHeur (estimated compute cost per particle type)
weightModels=(ComputeHeur)

# loadBalanceTrigger: Periodic (every loadBalanceIntervalSteps), Imbalance (relative imbalance above loadBalanceThreshold)
triggers=(Periodic Imbalance)

# rank layouts: each run as its own job step on the same nodes (one rank per GPU)
ranksPerNodeList=(4)
coresPerGpu=24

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
echo "scenes               = ${sceneNames[*]} (${sceneTiles[*]} tiles of 125M fluid particles, $reps repetitions)"
echo "halo modes           = ${haloModes[*]}"
echo "weight models        = ${weightModels[*]}"
echo "triggers             = ${triggers[*]}"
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
ls -l --time-style=full-iso ./out/build/Linux-x64-Release-Headless-CUDA-MPI/bin/TSP_Distributed
env | grep -E "^(OMP_|TBB_|UCX_|OMPI_MCA_|PMIX_MCA_|I_MPI_)" | sort
grep -H . /sys/class/infiniband/*/ports/*/{state,rate,link_layer}
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
cat /sys/kernel/mm/transparent_hugepage/enabled
uptime
ulimit -l -s -n
echo ""

# run (rank layouts outermost, repetitions interleaved over the scenes, halo modes inside weight models inside triggers innermost)
rcAll=0
for ranksPerNode in "${ranksPerNodeList[@]}"; do
	N_ranks=$(( SLURM_NNODES * ranksPerNode ))
	cpusPerRank=$coresPerGpu

	for rep in $(seq 1 "$reps"); do
		for i in "${!sceneNames[@]}"; do
			scene=${sceneNames[$i]}
			tiles=${sceneTiles[$i]}

			N_particlesPerRank=$(( tiles * 125000000 / N_ranks ))
			if [ "$N_particlesPerRank" -gt "$maxParticlesPerRank" ]; then
				echo "--- [ skip $scene: $N_particlesPerRank fluid particles per rank exceed $maxParticlesPerRank ] ---"
				echo ""
				continue
			fi

			# generated tile profile per job, tile count
			tileProfile=$(printf "%s/tiles/J%s_T%03d" "$profile" "$SLURM_JOB_ID" "$tiles")
			if [ ! -f "configs/$tileProfile/params.json" ]; then
				python3 scripts/horeka2/make_tile_slope.py --tiles "$tiles" --profile "$tileProfile" || { rcAll=1; continue; }
			fi

			for trigger in "${triggers[@]}"; do
				for weightModel in "${weightModels[@]}"; do
					for halo in "${haloModes[@]}"; do
						exportDir=$(printf "SS_Ruby_N%03d_R%03d_%s_H%d_%s_%s_rep%d" "$SLURM_NNODES" "$N_ranks" "$scene" "$halo" "$trigger" "$weightModel" "$rep")

						echo "--- [ run $exportDir: $ranksPerNode ranks/node x $cpusPerRank cpus, halo mode $halo, trigger $trigger, weight model $weightModel, $tiles tiles ] ---"
						echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
						srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
							--threads-per-core=1 --distribution=block:block --cpu-bind=verbose,cores --mpi=pmix --time=45 \
							./out/build/Linux-x64-Release-Headless-CUDA-MPI/bin/TSP_Distributed \
							-p "$tileProfile" \
							--sim backendType=GPU \
							--sim maxThreadsSim="$cpusPerRank" \
							--sim distHaloMode="$halo" \
							--sim loadBalanceTrigger="$trigger" \
							--sim loadBalanceWeightModel="$weightModel" \
							--sim exportDir="$exportDir" \
							"$@"
						rc=$?
						echo "run exit code        = $rc"
						echo ""
						if [ "$rc" -ne 0 ]; then rcAll=$rc; fi
					done
				done
			done
		done
	done
done

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rcAll"
exit $rcAll
