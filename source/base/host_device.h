// host_device.h
#pragma once

// external
#include <cmath>



// functions compiled for the host, plus for the device under nvcc
#if defined(__CUDACC__)
	#define TSP_HOST_DEVICE __host__ __device__
#else
	#define TSP_HOST_DEVICE
#endif

namespace Base
{
	// std::isfinite on the host, the CUDA function on the device
	TSP_HOST_DEVICE inline bool IsFinite(const float value)
	{
	#if defined(__CUDA_ARCH__)
		return isfinite(value);
	#else
		return std::isfinite(value);
	#endif
	}

	// std::floor on the host, the CUDA function on the device
	TSP_HOST_DEVICE inline float Floor(const float value)
	{
	#if defined(__CUDA_ARCH__)
		return floorf(value);
	#else
		return std::floor(value);
	#endif
	}

	// std::sqrt on the host, the CUDA function on the device
	TSP_HOST_DEVICE inline float Sqrt(const float value)
	{
	#if defined(__CUDA_ARCH__)
		return sqrtf(value);
	#else
		return std::sqrt(value);
	#endif
	}

	// std::clamp usable on the device, NaN goes to the lower bound
	template <typename T>
	TSP_HOST_DEVICE inline T Clamp(const T value, const T lower, const T upper)
	{
		return value > lower ? (value < upper ? value : upper) : lower;
	}

	// std::min usable on the device
	template <typename T>
	TSP_HOST_DEVICE inline T Min(const T a, const T b)
	{
		return b < a ? b : a;
	}

} // namespace Base
