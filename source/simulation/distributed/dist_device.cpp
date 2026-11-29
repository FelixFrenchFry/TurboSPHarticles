// dist_device.cpp

#if defined(TURBOSPHARTICLES_WITH_CUDA)

// external
#include <array>
#include <cuda_runtime.h>
#include <mpi.h>
#if defined(OPEN_MPI) && OPEN_MPI
	#include <mpi-ext.h>
#endif
#include <spdlog/spdlog.h>
#include <string>
#if defined(__linux__)
	#include <sched.h>
#endif

// internal
#include "dist_device.h"
#include "mpi_context.h"



using namespace Dist;

namespace
{
	// CPU set of this process as compact ranges, e.g. "0-15,32-47" (empty where unsupported)
	std::string DescribeProcessCpuSet()
	{
		#if defined(__linux__)
		cpu_set_t cpuSet;
		CPU_ZERO(&cpuSet);
		if (sched_getaffinity(0, sizeof(cpuSet), &cpuSet) != 0) { return {}; }

		std::string ranges;
		for (int cpu = 0; cpu < CPU_SETSIZE; cpu++)
		{
			if (!CPU_ISSET(cpu, &cpuSet)) { continue; }

			int lastCpu = cpu;
			while (lastCpu + 1 < CPU_SETSIZE && CPU_ISSET(lastCpu + 1, &cpuSet)) { lastCpu++; }
			if (!ranges.empty()) { ranges += ','; }
			ranges += std::to_string(cpu);
			if (lastCpu > cpu) { ranges += '-' + std::to_string(lastCpu); }
			cpu = lastCpu;
		}

		return ranges;
		#else
		return {};
		#endif
	}

} // namespace anonymous

bool Dist::SelectNodeLocalCudaDevice(const MpiContext& mpiContext)
{
	int N_devices = 0;
	const cudaError_t countError = cudaGetDeviceCount(&N_devices);
	if (countError != cudaSuccess || N_devices <= 0)
	{
		SPDLOG_ERROR("[rank {}/{}] No CUDA device is visible on host {}: {}",
			mpiContext.Rank(), mpiContext.Size(), mpiContext.ProcessorName(),
			countError != cudaSuccess ? cudaGetErrorString(countError) : "device count is 0");
		return false;
	}

	const int device = mpiContext.LocalRank() % N_devices;
	const cudaError_t setError = cudaSetDevice(device);
	if (setError != cudaSuccess)
	{
		SPDLOG_ERROR("[rank {}/{}] Failed to select CUDA device {} on host {}: {}",
			mpiContext.Rank(), mpiContext.Size(), device, mpiContext.ProcessorName(),
			cudaGetErrorString(setError));
		return false;
	}

	// PCI bus ID only labels the placement log
	std::array<char, 32> pciBusId{};
	const bool pciBusIdValid =
		cudaDeviceGetPCIBusId(pciBusId.data(), static_cast<int>(pciBusId.size()), device) == cudaSuccess;

	const std::string cpus = DescribeProcessCpuSet();
	SPDLOG_INFO("[rank {}/{}] host {}, node-local rank {}/{}, CUDA device {} ({}), cpus {}",
		mpiContext.Rank(), mpiContext.Size(), mpiContext.ProcessorName(),
		mpiContext.LocalRank(), mpiContext.LocalSize(), device,
		pciBusIdValid ? pciBusId.data() : "unknown",
		cpus.empty() ? "unknown" : cpus);

	return true;
}

bool Dist::MpiAcceptsCudaDeviceMemory()
{
	#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
	return MPIX_Query_cuda_support() == 1;
	#else
	return false;
	#endif
}

#endif
