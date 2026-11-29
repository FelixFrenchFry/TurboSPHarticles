// dist_device.h
#pragma once



namespace Dist
{
	class MpiContext;

	#if defined(TURBOSPHARTICLES_WITH_CUDA)
	// selects one CUDA device per node-local rank and logs the placement of this rank
	// (more ranks than devices on a node share devices, which is only meant for testing)
	bool SelectNodeLocalCudaDevice(const MpiContext& mpiContext);

	// whether MPI point-to-point messages accept CUDA device memory (CUDA-aware MPI)
	// (only Open MPI reports it, other MPI implementations are treated as not CUDA-aware)
	bool MpiAcceptsCudaDeviceMemory();
	#endif

} // namespace Dist
