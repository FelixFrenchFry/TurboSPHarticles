// simd_avx256.h
#pragma once

// external
#include <cstdint>
#include <immintrin.h>
#include <xsimd/xsimd.hpp>



namespace CPU
{
	constexpr uint32_t N_SIMD_WIDTH = 8u;
	constexpr uint32_t N_SIMD_ALIGNMENT = 32u;

	// 8-wide CPU SIMD types
	using SimdArch = xsimd::fma3<xsimd::avx2>;
	using Float32xSIMD = xsimd::batch<float, SimdArch>;
	using Int32xSIMD = xsimd::batch<int32_t, SimdArch>;
	using UInt32xSIMD = xsimd::batch<uint32_t, SimdArch>;
	using UInt8xSIMD = xsimd::batch<uint8_t, SimdArch>;
	using Mask32xSIMD = xsimd::batch_bool<float, SimdArch>;
	using UIntMask32xSIMD = xsimd::batch_bool<uint32_t, SimdArch>;

	// compute the square root of each float lane
	inline Float32xSIMD SqrtFloat32xSIMD(
		const Float32xSIMD v) noexcept
	{
		return xsimd::sqrt(v);
	}

} // namespace CPU
