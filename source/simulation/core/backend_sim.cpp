// backend_sim.cpp

// external
#include <memory>
#include <stdexcept>

// internal
#include "backend_sim.h"
#include "source/simulation/cpu_simd/backend/cpu_simd_backend.h"
#ifdef TURBOSPHARTICLES_WITH_CUDA
	#include "source/simulation/gpu_cuda/backend/gpu_cuda_backend.h"
#endif



namespace Sim
{
	std::unique_ptr<I_SimBackend> MakeSimBackend(Base::BackendType backendType,
												 Bench::BenchmarksTracker& benchmarksTracker)
	{
		switch (backendType)
		{
		case Base::BackendType::CPU_SIMD:
			{
				return std::make_unique<SimBackend_CPU_SIMD>(benchmarksTracker);
			}
		case Base::BackendType::GPU_CUDA:
			{
			#ifdef TURBOSPHARTICLES_WITH_CUDA
				return std::make_unique<SimBackend_GPU_CUDA>(benchmarksTracker);
			#else
				throw std::runtime_error("GPU sim backend requested, but CUDA support is disabled.");
			#endif
			}
		}

		throw std::runtime_error("Unsupported sim backend type requested.");
	}

} // namespace Sim
