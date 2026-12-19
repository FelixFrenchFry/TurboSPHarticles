#!/bin/bash -x
#NHR-NORD Emmy P3 medium96s
#SBATCH --job-name=LB02T_medium96s_N008_R128
#SBATCH --partition=medium96s
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=12
#SBATCH --threads-per-core=2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --export=NONE

# MPI transport A/B of the LB02 redistribution stalls, 500 steps per transport without exports
profile="horeka2/LB02"
maxSteps=500
halo=0
trigger=Periodic
weightModel=ComputeHeur

# transports: psm2 (pml cm + mtl psm2), ofi (pml cm + mtl ofi on the libfabric psm2 provider), tcp (pml ob1 + btl tcp over ib0)
transports=(psm2 ofi tcp)

ranksPerNode=16
coresPerNode=96
threadsPerCore=2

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
echo "transports           = ${transports[*]}"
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
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
cat /sys/kernel/mm/transparent_hugepage/enabled
uptime
ulimit -l -s -n
echo ""

# the module environment without transport overrides
baseMtl="$OMPI_MCA_mtl"
baseBtl="$OMPI_MCA_btl"
baseBtlTcpIf="$OMPI_MCA_btl_tcp_if_include"

# run
N_ranks=$(( SLURM_NNODES * ranksPerNode ))
cpusPerRank=$(( coresPerNode / ranksPerNode * threadsPerCore ))
rcAll=0
for transport in "${transports[@]}"; do
	unset OMPI_MCA_pml FI_PROVIDER
	export OMPI_MCA_mtl="$baseMtl"
	export OMPI_MCA_btl="$baseBtl"
	export OMPI_MCA_btl_tcp_if_include="$baseBtlTcpIf"
	case "$transport" in
		psm2)
			export OMPI_MCA_pml=cm
			export OMPI_MCA_mtl=psm2
			runMinutes=20
			;;
		ofi)
			export OMPI_MCA_pml=cm
			export OMPI_MCA_mtl=ofi
			export FI_PROVIDER=psm2
			runMinutes=20
			;;
		tcp)
			export OMPI_MCA_pml=ob1
			export OMPI_MCA_btl=self,sm,tcp
			export OMPI_MCA_btl_tcp_if_include=ib0
			runMinutes=45
			;;
	esac

	exportDir=$(printf "LB02T_medium96s_N%03d_R%03d_H%d_%s_%s_%s" "$SLURM_NNODES" "$N_ranks" "$halo" "$trigger" "$weightModel" "$transport")

	echo "--- [ run $exportDir: $ranksPerNode ranks/node x $cpusPerRank cpus, transport $transport ] ---"
	env | grep -E "^(OMPI_MCA_|FI_)" | sort
	echo "run start time       = $(date '+%Y-%m-%d %H:%M:%S')"
	srun --nodes="$SLURM_NNODES" --ntasks="$N_ranks" --ntasks-per-node="$ranksPerNode" --cpus-per-task="$cpusPerRank" \
		--threads-per-core="$threadsPerCore" --distribution=block:block --cpu-bind=verbose,threads --mpi=pmix --time="$runMinutes" \
		./out/build/Linux-x64-Release-Headless-CPU-MPI/bin/TSP_Distributed \
		-p "$profile" \
		--sim maxThreadsSim="$cpusPerRank" \
		--sim distHaloMode="$halo" \
		--sim loadBalanceTrigger="$trigger" \
		--sim loadBalanceWeightModel="$weightModel" \
		--sim maxSteps="$maxSteps" \
		--sim exportEnabled=false \
		--sim exportDir="$exportDir" \
		"$@"
	rc=$?
	echo "run exit code        = $rc"
	echo ""
	if [ "$rc" -ne 0 ]; then rcAll=$rc; fi
done

echo "--- [ job completion ] ---------------------------------------------------------"
echo "finish time          = $(date '+%Y-%m-%d %H:%M:%S')"
echo "exit code            = $rcAll"
exit $rcAll
