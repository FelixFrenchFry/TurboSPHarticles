// dist_device.h
#pragma once



namespace Dist
{
	class MpiContext;

	#if defined(TURBOSPHARTICLES_WITH_CUDA)
	// selects one CUDA device per node-local rank and logs the placement of this rank
	// (more ranks than devices on a node share devices, which is only meant for testing)
	bool SelectNodeLocalCudaDevice(const MpiContext& mpiContext);
	#endif

} // namespace Dist
