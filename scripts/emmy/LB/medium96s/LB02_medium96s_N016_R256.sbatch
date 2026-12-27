#!/bin/bash -x
#NHR-NORD Emmy P3 medium96s
#SBATCH --job-name=LB02_medium96s_N016_R256
#SBATCH --partition=medium96s
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=12
#SBATCH --threads-per-core=2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=03:30:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# load balance, one center collapse tile at scale 2 (16 m), 320M F with ~25M B, four bodies of ~0.47M R
profile="horeka2/LB02"
reps=1

# distHaloMode: 0 single halo (2h), 1 double halo (4h)
halo=0

# loadBalanceWeightModel: ComputeHeur (estimated compute cost per particle type)
weightModels=(ComputeHeur)

# loadBalanceTrigger: Periodic (every loadBalanceIntervalSteps), Imbalance (relative imbalance above loadBalanceThreshold)
triggers=(Periodic Imbalance)

# rank layouts: each run as its own job step on the same nodes (cores per node split evenly)
ranksPerNodeList=(16)
coresPerNode=96
threadsPerCore=2

# modules
module purge
module load gcc/14.2.0
module load openmpi/5.0.6

# PSM2 retransmit timer of 10 to 40 ms (default 160 to 640 ms)
export PSM2_ERRCHK_TIMEOUT=10:40:2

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
echo "repetitions          = $reps"
echo "halo mode            = $halo"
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
echo ""
echo "--- [ mpi transport snapshot ] -------------------------------------------------"
ompi_info | grep "Open MPI:"
ompi_info | grep -E "MCA (pml|mtl):"
srun --mpi=list
echo ""
echo "--- [ run environment snapshot ] -----------------------------------------------"
git log -1 --format="%h %cd %s" --date=iso
git --no-optional-locks status --porcelain --untracked-files=no | head -20
ls -l --time-style=full-iso ./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed
env | grep -E "^(OMP_|TBB_|UCX_|OMPI_MCA_|PMIX_MCA_|PSM2_|I_MPI_)" | sort
grep -H . /sys/class/infiniband/*/ports/*/{state,rate,link_layer}
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
cat /sys/kernel/mm/transparent_hugepage/enabled
uptime
ulimit -l -s -n
echo ""

# run (rank layouts outermost, repetitions next, weight models inside triggers innermost)
rcAll=0
for ranksPerNode in "${ranksPerNodeList[@]}"; do
	N_ranks=$(( SLURM_NNODES * ranksPerNode ))
	cpusPerRank=$(( coresPerNode / ranksPerNode * threadsPerCore ))

	for rep in $(seq 1 "$reps"); do
		for trigger in "${triggers[@]}"; do
			for weightModel in "${weightModels[@]}"; do
				exportDir=$(printf "LB02_medium96s_N%03d_R%03d_H%d_%s_%s_rep%d" "$SLURM_NNODES" "$N_ranks" "$halo" "$trigger" "$weightModel" "$rep")

				echo "--- [ run $exportDir: $ranksPerNode ranks/node x $cpusPerRank cpus, halo mode $halo, trigger $trigger, weight model $weightModel ] ---"
				echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
				srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
					--threads-per-core="$threadsPerCore" --distribution=block:block --cpu-bind=verbose,threads --mpi=pmix --time=105 \
					./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed \
					-p "$profile" \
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

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rcAll"
exit $rcAll
