// simd.h
#pragma once

// external
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <xsimd/xsimd.hpp>

// internal
#if defined(TSP_CPU_SIMD_ARCH_NEON64)
#include "source/simulation/cpu_simd/simd_neon64.h"
#elif defined(TSP_CPU_SIMD_ARCH_AVX256)
#include "source/simulation/cpu_simd/simd_avx256.h"
#elif defined(TSP_CPU_SIMD_ARCH_AVX512)
#include "source/simulation/cpu_simd/simd_avx512.h"
#elif !defined(TSP_CPU_SIMD_WIDTH)
#include "source/simulation/cpu_simd/simd_avx256.h"
#else
#error "Unsupported CPU SIMD architecture. Expected NEON64, AVX256 or AVX512."
#endif



namespace CPU
{
	constexpr float ZERO_EQU_LIM_F = 1e-7f;
	constexpr float KERNEL_GRADIENT_MIN_DIST_SQU_F = 1e-14f;

	static_assert(Float32xSIMD::size == N_SIMD_WIDTH);
	static_assert(Int32xSIMD::size == N_SIMD_WIDTH);
	static_assert(UInt32xSIMD::size == N_SIMD_WIDTH);

#if defined(TSP_CPU_SIMD_WIDTH)
	static_assert(TSP_CPU_SIMD_WIDTH == N_SIMD_WIDTH);
#endif

	// treat denormal floats as zero on the calling thread and on the TBB workers of its later parallel work
	// NOTE: has to run before the first TBB call of the thread, ARM keeps its denormals
	inline void FlushDenormalsToZero() noexcept
	{
#if !defined(TSP_CPU_SIMD_ARCH_NEON64)
		_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
		_MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
	}

	// broadcast one scalar float to all SIMD lanes
	inline Float32xSIMD SetFloat32xSIMD(
		const float v) noexcept
	{
		return xsimd::broadcast<float, SimdArch>(v);
	}

	// broadcast one scalar uint32 to all SIMD lanes
	inline UInt32xSIMD SetUInt32xSIMD(
		const uint32_t v) noexcept
	{
		return xsimd::broadcast<uint32_t, SimdArch>(v);
	}

	// create a float SIMD vector with all lanes set to zero
	inline Float32xSIMD ZeroFloat32xSIMD() noexcept
	{
		return xsimd::broadcast<float, SimdArch>(0.0f);
	}

	// load contiguous float values from unaligned memory
	inline Float32xSIMD LoadFloat32xSIMD(
		const float* p) noexcept
	{
		return xsimd::load_unaligned<SimdArch>(p);
	}

	// load contiguous uint32 values from unaligned memory
	inline UInt32xSIMD LoadUInt32xSIMD(
		const uint32_t* p) noexcept
	{
		return xsimd::load_unaligned<SimdArch>(p);
	}

	// gather scattered float values by particle index
	inline Float32xSIMD GatherFloat32xSIMD(
		const float* p,
		const UInt32xSIMD idx) noexcept
	{
		return Float32xSIMD::gather(p, idx);
	}

	// load a full SIMD chunk or only the valid lanes of the final partial chunk
	inline Float32xSIMD LoadFloat32xSIMDPartial(
		const float* p,
		const uint32_t begin,
		const uint32_t end) noexcept
	{
		if (end - begin == N_SIMD_WIDTH)
		{
			return LoadFloat32xSIMD(p + begin);
		}

		alignas(N_SIMD_ALIGNMENT) float tmp[N_SIMD_WIDTH]{};
		const uint32_t last = end - 1u;

		for (uint32_t lane = 0; lane < N_SIMD_WIDTH; lane++)
		{
			tmp[lane] = p[std::min(begin + lane, last)];
		}

		return LoadFloat32xSIMD(tmp);
	}

	// load a full SIMD chunk or only the valid lanes of the final partial chunk
	inline UInt32xSIMD LoadUInt32xSIMDPartial(
		const uint32_t* p,
		const uint32_t begin,
		const uint32_t end) noexcept
	{
		if (end - begin == N_SIMD_WIDTH)
		{
			return LoadUInt32xSIMD(p + begin);
		}

		alignas(N_SIMD_ALIGNMENT) uint32_t tmp[N_SIMD_WIDTH]{};
		const uint32_t last = end - 1u;

		for (uint32_t lane = 0; lane < N_SIMD_WIDTH; lane++)
		{
			tmp[lane] = p[std::min(begin + lane, last)];
		}

		return LoadUInt32xSIMD(tmp);
	}

	// fused multiply-add for hot inner-loop arithmetic
	inline Float32xSIMD FmaFloat32xSIMD(
		const Float32xSIMD a,
		const Float32xSIMD b,
		const Float32xSIMD c) noexcept
	{
		return xsimd::fma(a, b, c);
	}

	// cast a uint32 lane mask to a float lane mask for float select operations
	inline Mask32xSIMD SelectMask32xSIMD(
		const UIntMask32xSIMD mask) noexcept
	{
		return xsimd::batch_bool_cast<float>(mask);
	}

	// return the valid lanes for neighbor-column k in a SELL chunk
	inline Mask32xSIMD MaskKLessThanCounts32xSIMD(
		const uint32_t k,
		const UInt32xSIMD countV) noexcept
	{
		return SelectMask32xSIMD(countV > SetUInt32xSIMD(k));
	}

	// return the valid lanes for neighbor-column k in a SELL chunk
	inline Mask32xSIMD MaskKLessThanCounts32xSIMD(
		const uint32_t k,
		const uint32_t* counts) noexcept
	{
		return MaskKLessThanCounts32xSIMD(k, LoadUInt32xSIMD(counts));
	}

	// return the lanes a partial chunk covers, so its padding lanes can be masked in registers
	inline Mask32xSIMD ValidLaneMask32xSIMD(
		const uint32_t begin,
		const uint32_t end) noexcept
	{
		alignas(N_SIMD_ALIGNMENT) uint32_t lanes[N_SIMD_WIDTH]{};

		for (uint32_t lane = 0; lane < N_SIMD_WIDTH; lane++)
		{
			lanes[lane] = lane;
		}

		return SelectMask32xSIMD(LoadUInt32xSIMD(lanes) < SetUInt32xSIMD(end - begin));
	}

	// return selected particle lanes for one full or partial SIMD chunk
	inline Mask32xSIMD ParticleFlagsMask32xSIMD(
		const uint8_t* particleFlags,
		const uint32_t begin,
		const uint32_t end) noexcept
	{
		if (!particleFlags) { return ValidLaneMask32xSIMD(begin, end); }

		alignas(N_SIMD_ALIGNMENT) uint32_t flags[N_SIMD_WIDTH]{};

		for (uint32_t lane = 0; lane < end - begin; lane++)
		{
			flags[lane] = particleFlags[begin + lane];
		}

		return SelectMask32xSIMD(LoadUInt32xSIMD(flags) > SetUInt32xSIMD(0u));
	}

	// select per lane between two float SIMD vectors
	inline Float32xSIMD SelectFloat32xSIMD(
		const Mask32xSIMD mask,
		const Float32xSIMD a,
		const Float32xSIMD b) noexcept
	{
		return xsimd::select(mask, a, b);
	}

	// broadcast one scalar float to the lanes of a lane mask, keeping the other lanes
	XSIMD_INLINE Float32xSIMD SetMaskedFloat32xSIMD(
		const Float32xSIMD v,
		const uint32_t laneMask,
		const float x) noexcept
	{
		return SelectFloat32xSIMD(Mask32xSIMD::from_mask(laneMask), SetFloat32xSIMD(x), v);
	}

	// keep only lanes selected by a float SIMD mask
	inline Float32xSIMD AndMaskedFloat32xSIMD(
		const Float32xSIMD v,
		const Mask32xSIMD mask) noexcept
	{
		return SelectFloat32xSIMD(mask, v, ZeroFloat32xSIMD());
	}

	// keep valid lanes and set masked-out lanes to zero
	inline Float32xSIMD ZeroMaskedFloat32xSIMD(
		const Float32xSIMD v,
		const Mask32xSIMD mask) noexcept
	{
		return AndMaskedFloat32xSIMD(v, mask);
	}

	// add one to every uint32 lane selected by a float lane mask, keeping counters in registers
	inline UInt32xSIMD AddMaskedOneUInt32xSIMD(
		const UInt32xSIMD v,
		const Mask32xSIMD mask) noexcept
	{
		const UIntMask32xSIMD maskU = xsimd::batch_bool_cast<uint32_t>(mask);

		return v + xsimd::select(maskU, SetUInt32xSIMD(1u), SetUInt32xSIMD(0u));
	}

	// take the absolute value by clearing the sign bit
	inline Float32xSIMD AbsBitwiseFloat32xSIMD(
		const Float32xSIMD v) noexcept
	{
		return xsimd::abs(v);
	}

	// take the absolute value of all float lanes
	inline Float32xSIMD AbsFloat32xSIMD(
		const Float32xSIMD v) noexcept
	{
		return AbsBitwiseFloat32xSIMD(v);
	}

	// return the low lane bits of a float SIMD mask
	inline uint32_t MaskBits32xSIMD(
		const Mask32xSIMD mask) noexcept
	{
		return static_cast<uint32_t>(mask.mask());
	}

	// store a full SIMD chunk or only the valid lanes of the final partial chunk
	inline void StoreFloat32xSIMDPartial(
		float* dst,
		const uint32_t begin,
		const uint32_t end,
		const Float32xSIMD v) noexcept
	{
		if (end - begin == N_SIMD_WIDTH)
		{
			v.store_unaligned(dst + begin);
			return;
		}

		alignas(N_SIMD_ALIGNMENT) float tmp[N_SIMD_WIDTH]{};
		v.store_aligned(tmp);

		for (uint32_t i = begin; i < end; i++)
		{
			dst[i] = tmp[i - begin];
		}
	}

	// store only selected particle lanes, keeping the full-store fast path for dense chunks
	inline void StoreFloat32xSIMDPartialSelected(
		float* dst,
		const uint32_t begin,
		const uint32_t end,
		const Float32xSIMD v,
		const uint8_t* particleFlags) noexcept
	{
		if (!particleFlags)
		{
			StoreFloat32xSIMDPartial(dst, begin, end, v);
			return;
		}

		bool allSelected = true;
		for (uint32_t i = begin; i < end; i++)
		{
			allSelected = allSelected && particleFlags[i] != 0;
		}
		if (allSelected)
		{
			StoreFloat32xSIMDPartial(dst, begin, end, v);
			return;
		}

		alignas(N_SIMD_ALIGNMENT) float tmp[N_SIMD_WIDTH]{};
		v.store_aligned(tmp);
		for (uint32_t i = begin; i < end; i++)
		{
			if (particleFlags[i] != 0) { dst[i] = tmp[i - begin]; }
		}
	}

	// compute cubic-spline kernel weights for SIMD particle-pair offsets
	inline Float32xSIMD KernelWeight_CubicSpline_SIMD(
		const Float32xSIMD dx,
		const Float32xSIMD dy,
		const Float32xSIMD dz,
		const float particleSizeInv,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha) noexcept
	{
		const Float32xSIMD zero = xsimd::broadcast<float, SimdArch>(0.0f);
		const Float32xSIMD one = xsimd::broadcast<float, SimdArch>(1.0f);
		const Float32xSIMD two = xsimd::broadcast<float, SimdArch>(2.0f);
		const Float32xSIMD four = xsimd::broadcast<float, SimdArch>(4.0f);
		const Float32xSIMD sizeInv = xsimd::broadcast<float, SimdArch>(particleSizeInv);
		const Float32xSIMD radiusSqu = xsimd::broadcast<float, SimdArch>(kernelRadiusSqu);
		const Float32xSIMD alpha = xsimd::broadcast<float, SimdArch>(cubicSplineAlpha);

		const Float32xSIMD distSqu = xsimd::fma(dx, dx, xsimd::fma(dy, dy, dz * dz));
		const Mask32xSIMD inside = distSqu < radiusSqu;
		const Float32xSIMD dist = SqrtFloat32xSIMD(distSqu);
		const Float32xSIMD distNorm = dist * sizeInv;

		const Float32xSIMD t1 = xsimd::max(one - distNorm, zero);
		const Float32xSIMD t2 = xsimd::max(two - distNorm, zero);
		const Float32xSIMD t1_2 = t1 * t1;
		const Float32xSIMD t2_2 = t2 * t2;
		const Float32xSIMD t1_3 = t1_2 * t1;
		const Float32xSIMD t2_3 = t2_2 * t2;
		const Float32xSIMD kw = alpha * xsimd::fma(-four, t1_3, t2_3);

		return ZeroMaskedFloat32xSIMD(kw, inside);
	}

	inline void KernelGradient_CubicSpline_Scalar(
		const float dx, const float dy, const float dz,
		const float particleSizeInv,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		float& xkg, float& ykg, float& zkg)
	{
		const float distSqu = std::fmaf(dx, dx, std::fmaf(dy, dy, dz * dz));
		if (distSqu >= kernelRadiusSqu)
		{
			xkg = 0.0f;
			ykg = 0.0f;
			zkg = 0.0f;
			return;
		}

		const float dist = std::sqrt(distSqu);
		const float distNorm = dist * particleSizeInv;
		float commonFac = 0.0f;
		if (distNorm < 1.0f)
		{
			// factor q * (9q - 12) and cancel q / dist to avoid cancellation near zero
			commonFac = cubicSplineAlpha * particleSizeInv * particleSizeInv
				* std::fmaf(9.0f, distNorm, -12.0f);
		}
		else
		{
			const float t2 = std::max(2.0f - distNorm, 0.0f);
			commonFac = cubicSplineAlpha
				* (-3.0f * t2 * t2)
				* (particleSizeInv / dist);
		}

		xkg = commonFac * dx;
		ykg = commonFac * dy;
		zkg = commonFac * dz;
	}

	// cubic-spline gradient coefficients per unit distance, broadcast once per kernel
	struct KernelConstants_CubicSpline_SIMD
	{
		Float32xSIMD size;
		Float32xSIMD twoSize;
		Float32xSIMD innerSlope;
		Float32xSIMD innerOffset;
		Float32xSIMD outerScale;
	};

	inline KernelConstants_CubicSpline_SIMD BuildKernelConstants_CubicSpline_SIMD(
		const float particleSizeInv,
		const float cubicSplineAlpha) noexcept
	{
		return KernelConstants_CubicSpline_SIMD {
			xsimd::broadcast<float, SimdArch>(1.0f / particleSizeInv),
			xsimd::broadcast<float, SimdArch>(2.0f / particleSizeInv),
			xsimd::broadcast<float, SimdArch>(9.0f * cubicSplineAlpha * particleSizeInv * particleSizeInv * particleSizeInv),
			xsimd::broadcast<float, SimdArch>(-12.0f * cubicSplineAlpha * particleSizeInv * particleSizeInv),
			xsimd::broadcast<float, SimdArch>(-3.0f * cubicSplineAlpha * particleSizeInv * particleSizeInv * particleSizeInv)
		};
	}

	// compute the cubic-spline kernel gradient factor of SIMD particle pairs without the min-dist guard
	// (finite at zero distance, for sums that multiply it by a term vanishing there)
	XSIMD_INLINE Float32xSIMD KernelGradientFactorNoMinDist_CubicSpline_SIMD(
		const Float32xSIMD distSqu,
		const KernelConstants_CubicSpline_SIMD& kernelConstants) noexcept
	{
		const Float32xSIMD zero = xsimd::broadcast<float, SimdArch>(0.0f);

		const Float32xSIMD dist = SqrtFloat32xSIMD(distSqu);

		// factor q * (9q - 12) and cancel q / dist to avoid cancellation near zero
		const Float32xSIMD innerFac = xsimd::fma(kernelConstants.innerSlope, dist, kernelConstants.innerOffset);
		const Float32xSIMD t2 = xsimd::max(kernelConstants.twoSize - dist, zero);
		const Float32xSIMD outerFac = (t2 * t2) * (kernelConstants.outerScale / dist);

		return SelectFloat32xSIMD(dist < kernelConstants.size, innerFac, outerFac);
	}

	// compute the unscaled cubic-spline kernel weight of SIMD particle pairs in distance units
	// (zero at and beyond the kernel radius, sums take the alpha / size^3 factor once)
	XSIMD_INLINE Float32xSIMD KernelWeightUnscaled_CubicSpline_SIMD(
		const Float32xSIMD distSqu,
		const KernelConstants_CubicSpline_SIMD& kernelConstants) noexcept
	{
		const Float32xSIMD zero = xsimd::broadcast<float, SimdArch>(0.0f);
		const Float32xSIMD minusFour = xsimd::broadcast<float, SimdArch>(-4.0f);

		const Float32xSIMD dist = SqrtFloat32xSIMD(distSqu);
		const Float32xSIMD t1 = xsimd::max(kernelConstants.size - dist, zero);
		const Float32xSIMD t2 = xsimd::max(kernelConstants.twoSize - dist, zero);

		return xsimd::fma(minusFour, t1 * t1 * t1, t2 * t2 * t2);
	}

	// compute the cubic-spline kernel gradient factor of SIMD particle pairs
	// (the gradient is factor * (dx, dy, dz))
	XSIMD_INLINE Float32xSIMD KernelGradientFactor_CubicSpline_SIMD(
		const Float32xSIMD distSqu,
		const KernelConstants_CubicSpline_SIMD& kernelConstants) noexcept
	{
		const Float32xSIMD eps = xsimd::broadcast<float, SimdArch>(KERNEL_GRADIENT_MIN_DIST_SQU_F);

		return ZeroMaskedFloat32xSIMD(
			KernelGradientFactorNoMinDist_CubicSpline_SIMD(distSqu, kernelConstants), distSqu > eps);
	}

	// compute cubic-spline kernel gradients for SIMD particle-pair offsets
	XSIMD_INLINE void KernelGradient_CubicSpline_SIMD(
		const Float32xSIMD dx,
		const Float32xSIMD dy,
		const Float32xSIMD dz,
		const KernelConstants_CubicSpline_SIMD& kernelConstants,
		// destinations
		Float32xSIMD& xkg,
		Float32xSIMD& ykg,
		Float32xSIMD& zkg) noexcept
	{
		const Float32xSIMD commonFac = KernelGradientFactorNoMinDist_CubicSpline_SIMD(
			xsimd::fma(dx, dx, xsimd::fma(dy, dy, dz * dz)), kernelConstants);

		xkg = commonFac * dx;
		ykg = commonFac * dy;
		zkg = commonFac * dz;
	}

} // namespace CPU
