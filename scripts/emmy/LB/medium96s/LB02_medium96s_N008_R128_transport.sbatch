#!/bin/bash -x
#NHR-NORD Emmy P3 medium96s
#SBATCH --job-name=LB02P_medium96s_N008_R128
#SBATCH --partition=medium96s
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=12
#SBATCH --threads-per-core=2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:50:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# PSM2 variants of the LB02 redistribution stalls, 500 steps per variant without exports
profile="horeka2/LB02"
maxSteps=500
halo=0
trigger=Periodic
weightModel=ComputeHeur

# variants on pml cm + mtl psm2: control (defaults), errchk (10 ms retransmit timer), notid (no expected-receive DMA), threads11 (one free hardware thread per rank)
variants=(control errchk notid threads11)

ranksPerNode=16
coresPerNode=96
threadsPerCore=2

# hfi1 counters of receive overflows, TID exhaustion, link-level drops and replays
hfiCounters="RcvOverflow RxTIDFullEr RxTIDInvalid RxCtxEgrS DcDroppedPkt DcRxReplay DcTxReplay"

# modules
module purge
module load gcc/14.2.0
module load openmpi/5.0.6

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
echo "ranks per node       = $ranksPerNode ($coresPerNode cores per node)"
echo "config profile       = $profile"
echo "max steps            = $maxSteps"
echo "halo mode            = $halo"
echo "trigger              = $trigger"
echo "weight model         = $weightModel"
echo "variants             = ${variants[*]}"
echo "start time           = $(date '+%Y-%m-%d %H:%M:%S')"
echo "working directory    = $(pwd)"
echo ""
echo "--- [ loaded modules ] ---------------------------------------------------------"
module list
echo ""
echo "--- [ mpi transport snapshot ] -------------------------------------------------"
ompi_info | grep "Open MPI:"
ompi_info | grep -E "MCA (pml|mtl|btl):"
srun --mpi=list
echo ""
echo "--- [ run environment snapshot ] -----------------------------------------------"
git log -1 --format="%h %cd %s" --date=iso
git --no-optional-locks status --porcelain --untracked-files=no | head -20
ls -l --time-style=full-iso ./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed
env | grep -E "^(OMP_|TBB_|UCX_|OMPI_MCA_|PMIX_MCA_|FI_|PSM2_)" | sort
grep -H . /sys/class/infiniband/*/ports/*/{state,rate,link_layer}
grep -H . /sys/module/hfi1/parameters/{krcvqs,rcvhdrcnt,eager_buffer_size,num_sdma,num_user_contexts} 2>/dev/null
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
cat /sys/kernel/mm/transparent_hugepage/enabled
uptime
ulimit -l -s -n
echo ""

# prints the hfi1 counters of every node, one line per node and counter
PrintHfiCounters()
{
	srun --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=1 --time=2 bash -c '
		for c in '"$hfiCounters"'; do
			f=/sys/class/infiniband/hfi1_0/hw_counters/$c
			if [ -r "$f" ]; then echo "hfi $(hostname -s) $c $(cat "$f")"; else echo "hfi $(hostname -s) $c unreadable"; fi
		done' | sort
}

# run
N_ranks=$(( SLURM_NNODES * ranksPerNode ))
cpusPerRank=$(( coresPerNode / ranksPerNode * threadsPerCore ))
rcAll=0
for variant in "${variants[@]}"; do
	unset PSM2_ERRCHK_TIMEOUT PSM2_TID
	export OMPI_MCA_pml=cm
	export OMPI_MCA_mtl=psm2
	threadsSim="$cpusPerRank"
	case "$variant" in
		control)
			;;
		errchk)
			export PSM2_ERRCHK_TIMEOUT=10:40:2
			;;
		notid)
			export PSM2_TID=0
			;;
		threads11)
			threadsSim=$(( cpusPerRank - 1 ))
			;;
	esac

	exportDir=$(printf "LB02P_medium96s_N%03d_R%03d_H%d_%s_%s_%s" "$SLURM_NNODES" "$N_ranks" "$halo" "$trigger" "$weightModel" "$variant")

	echo "--- [ run $exportDir: $ranksPerNode ranks/node x $cpusPerRank cpus, $threadsSim sim threads, variant $variant ] ---"
	env | grep -E "^(OMPI_MCA_|FI_|PSM2_)" | sort
	echo "--- [ hfi1 counters before $variant ] ---"
	PrintHfiCounters
	echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
	srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
		--threads-per-core="$threadsPerCore" --distribution=block:block --cpu-bind=verbose,threads --mpi=pmix --time=15 \
		./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed \
		-p "$profile" \
		--sim maxThreadsSim="$threadsSim" \
		--sim distHaloMode="$halo" \
		--sim loadBalanceTrigger="$trigger" \
		--sim loadBalanceWeightModel="$weightModel" \
		--sim maxSteps="$maxSteps" \
		--sim exportEnabled=false \
		--sim exportDir="$exportDir" \
		"$@"
	rc=$?
	echo "run exit code        = $rc"
	echo "--- [ hfi1 counters after $variant ] ---"
	PrintHfiCounters
	echo ""
	if [ "$rc" -ne 0 ]; then rcAll=$rc; fi
done

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rcAll"
exit $rcAll
