// sph_kernels.cu

// external
#include <algorithm>
#include <array>
#include <cfloat>
#include <cstring>
#include <utility>
#include <cuda_runtime.h>

// internal
#include "source/simulation/core/solver_constants.h"
#include "source/simulation/gpu_cuda/gpu_utils.h"
#include "sph_kernels.cuh"




namespace GPU
{
	// cubic-spline gradient coefficients per unit distance
	struct KernelConstants_CubicSpline
	{
		float size;
		float twoSize;
		float innerSlope;
		float innerOffset;
		float outerScale;
	};

	struct SPHConstants
	{
		float timeStep;
		float sizeB;
		float restDensity;
		float restDensitySquInv;
		float massF;
		float pressGamma;
		float jacobiOmega;
		float jacobiWarmStart;
		float viscosityF;
		float viscosityB;
		float xGravity;
		float yGravity;
		float zGravity;
		float sizeSquEps;
		float weightScale;
		KernelConstants_CubicSpline kernelConstants;
	};
	__constant__ SPHConstants c_sph;

	void ReloadConstants(const Sim::SimParams& params, cudaStream_t stream)
	{
		const Sim::SolverConstants solverConstants = Sim::BuildSolverConstants(params.particleSizeF, params.restDensity);
		const float sizeInvF = solverConstants.sizeInvF;
		const float cubicSplineAlpha = solverConstants.cubicSplineAlpha;
		const float restDensitySquInv = solverConstants.restDensitySquInv;
		const float sizeSquEps = 0.01f * solverConstants.sizeSquF;
		const float weightScale = cubicSplineAlpha * sizeInvF * sizeInvF * sizeInvF;

		SPHConstants next{};
		next.timeStep = params.timeStep;
		next.sizeB = params.particleSizeB;
		next.restDensity = params.restDensity;
		next.restDensitySquInv = restDensitySquInv;
		next.massF = params.massF;
		next.pressGamma = params.pressGamma;
		next.jacobiOmega = params.jacobiOmega;
		next.jacobiWarmStart = params.jacobiWarmStart;
		next.viscosityF = params.viscosityF;
		next.viscosityB = params.viscosityB;
		next.xGravity = params.gravity.x;
		next.yGravity = params.gravity.y;
		next.zGravity = params.gravity.z;
		next.sizeSquEps = sizeSquEps;
		next.weightScale = weightScale;
		next.kernelConstants = KernelConstants_CubicSpline{
			1.0f / sizeInvF,
			2.0f / sizeInvF,
			9.0f * cubicSplineAlpha * sizeInvF * sizeInvF * sizeInvF,
			-12.0f * cubicSplineAlpha * sizeInvF * sizeInvF,
			-3.0f * cubicSplineAlpha * sizeInvF * sizeInvF * sizeInvF };

		// skip upload when the last upload on this device and stream already holds these values
		static int s_cachedDevice = -1;
		static cudaStream_t s_cachedStream = nullptr;
		static bool s_cachedValid = false;
		static SPHConstants s_cached{};

		int curDevice = 0;
		GPU::Check(cudaGetDevice(&curDevice), "cudaGetDevice()");
		if (s_cachedValid && s_cachedDevice == curDevice && s_cachedStream == stream &&
			std::memcmp(&s_cached, &next, sizeof(SPHConstants)) == 0)
		{
			return;
		}

		s_cachedValid = false;
		s_cached = next;
		s_cachedDevice = curDevice;
		s_cachedStream = stream;

		// upload as a single asynchronous constant-memory copy ordered on the active stream
		GPU::Check(
			cudaMemcpyToSymbolAsync(
				c_sph, &s_cached, sizeof(SPHConstants), 0,
				cudaMemcpyHostToDevice, stream),
			"cudaMemcpyToSymbolAsync(c_sph)");
		s_cachedValid = true;
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ helpers ] --------------------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	// unscaled cubic-spline kernel weight in distance units
	// (zero at and beyond the kernel radius, sums take the alpha / size^3 factor once)
	__device__ __forceinline__
	float KernelWeightUnscaled_CubicSpline(const float distSqu)
	{
		// (clamped rsqrt, exact zero distance at the self pair)
		const float dist = distSqu * rsqrtf(fmaxf(distSqu, FLT_MIN));
		const float t1 = fmaxf(c_sph.kernelConstants.size - dist, 0.0f);
		const float t2 = fmaxf(c_sph.kernelConstants.twoSize - dist, 0.0f);

		return fmaf(-4.0f, (t1 * t1) * t1, (t2 * t2) * t2);
	}

	// cubic-spline kernel gradient factor without the min-dist guard, the gradient is factor * (dx, dy, dz)
	// (finite at zero distance, for sums that multiply it by a term vanishing there)
	__device__ __forceinline__
	float KernelGradientFactorNoMinDist_CubicSpline(const float distSqu)
	{
		// (clamped rsqrt, exact zero distance at the self pair)
		const float distInv = rsqrtf(fmaxf(distSqu, FLT_MIN));
		const float dist = distSqu * distInv;

		// factor q * (9q - 12) and cancel q / dist to avoid cancellation near zero
		const float innerFac = fmaf(c_sph.kernelConstants.innerSlope, dist, c_sph.kernelConstants.innerOffset);
		const float t2 = fmaxf(c_sph.kernelConstants.twoSize - dist, 0.0f);
		const float outerFac = (t2 * t2) * (c_sph.kernelConstants.outerScale * distInv);

		return (dist < c_sph.kernelConstants.size) ? innerFac : outerFac;
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ kernels launched by host ] ---------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	// SM wave schedule of serial solver blocks, the blocks resident on one SM compute adjacent tiles
	// (per wave, each SM takes as many adjacent tiles as blocks of the kernel fit on it)
	// (all scheduled launches share the tile counters and have to run one after another on one stream)
	enum class SMWaveKernel : uint32_t
	{
		None = 0,
		NonPressureAcceleration,
		SourceTermAndDiagonalElement,
		PressureRelaxedJacobi,
		Count
	};
	static constexpr uint32_t N_MAX_SM_IDS = 256u;
	__device__ uint32_t d_smWaveTileCounters[N_MAX_SM_IDS];
	__device__ uint8_t d_smWaveSlotBySMId[N_MAX_SM_IDS];
	__constant__ uint32_t c_N_smWaveSlots;
	__constant__ uint32_t c_smWaveTilesPerSM[static_cast<uint32_t>(SMWaveKernel::Count)];

	__device__ __forceinline__
	uint32_t SMId()
	{
		uint32_t smId;
		asm volatile("mov.u32 %0, %%smid;" : "=r"(smId));
		return smId;
	}

	__global__
	void K_MarkSMIds(uint8_t* __restrict__ smIdUsed)
	{
		const uint32_t smId = SMId();
		if (threadIdx.x == 0u && smId < N_MAX_SM_IDS) { smIdUsed[smId] = 1u; }
	}

	// tile (block of fluid particles) this block computes, the next one of its SM, or of another SM once those run out
	// (as many tiles as blocks, each block takes exactly one)
	__device__ __forceinline__
	uint32_t SMWaveTileIdx(const uint32_t tilesPerSM)
	{
		__shared__ uint32_t s_tile;
		if (threadIdx.x == 0u)
		{
			const uint32_t smId = SMId();
			const uint32_t N_slots = c_N_smWaveSlots;
			const uint32_t slot0 = (smId < N_MAX_SM_IDS) ? d_smWaveSlotBySMId[smId] : smId % N_slots;
			const uint32_t N_waveTiles = N_slots * tilesPerSM;

			const uint32_t noTile = 0xffffffffu;
			uint32_t tile = noTile;
			for (uint32_t k = 0; k < N_slots && tile == noTile; k++)
			{
				const uint32_t slot = (slot0 + k) % N_slots;
				const uint32_t n = atomicAdd(&d_smWaveTileCounters[slot], 1u);
				const uint64_t t = static_cast<uint64_t>(n / tilesPerSM) * N_waveTiles
								 + slot * tilesPerSM + n % tilesPerSM;
				if (t < gridDim.x) { tile = static_cast<uint32_t>(t); }
			}
			s_tile = tile;
		}
		__syncthreads();

		return s_tile;
	}

	// local index of the fluid particle a solver thread computes, N_F or above for threads without one
	// (null chunk indices cover the first N_F particles, otherwise only the listed SELL32 chunks, one warp each)
	// (kernels on the SM wave schedule take their tile from it, SMWaveKernel::None keeps the block order)
	__device__ __forceinline__
	uint32_t SolverParticleIdx(
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs, const uint32_t N_F, const SMWaveKernel smWaveKernel)
	{
		if (chunkIdxs == nullptr)
		{
			const uint32_t tile = (smWaveKernel == SMWaveKernel::None)
				? blockIdx.x
				: SMWaveTileIdx(c_smWaveTilesPerSM[static_cast<uint32_t>(smWaveKernel)]);
			return tile * blockDim.x + threadIdx.x;
		}

		const uint32_t thread = blockIdx.x * blockDim.x + threadIdx.x;

		const uint32_t listIdx = thread / N_SELL_WIDTH;
		if (listIdx >= N_chunkIdxs) { return N_F; }

		return chunkIdxs[listIdx] * N_SELL_WIDTH + thread % N_SELL_WIDTH;
	}

	// runs func(fields of a neighbor, whether the lane needs it) for the fluid neighbors of a chunk
	// (each lane loads one neighbor of a block for the lanes that need it, all 32 have to take part)
	template <uint32_t N_fields, typename F>
	__device__ __forceinline__
	void ComputeForEachNeighbor_FluidBlocks(
		const uint64_t chunkBase,
		const uint32_t chunkBaseIdx,
		const uint32_t chunkBaseIdx2,
		const uint8_t chunkFormat,
		const uint32_t lane,
		const uint32_t blockCount,
		const uint16_t* __restrict__ nbrListDelta16,
		const uint32_t* __restrict__ nbrListAbs32,
		const float* const (&fields)[N_fields],
		F&& func)
	{
		const FluidNbrBlocks nbrBlocks{
			chunkBase, chunkBaseIdx, chunkBaseIdx2, chunkFormat, nbrListDelta16, nbrListAbs32 };
		for (uint32_t block = 0; block < blockCount; block++)
		{
			uint32_t mask = nbrBlocks.NbrMask(block, lane);
			const uint32_t j = nbrBlocks.NbrIdx(block, lane);
			float loaded[N_fields];
			for (uint32_t f = 0; f < N_fields; f++) { loaded[f] = fields[f][j]; }

			// lanes without neighbors left repeat the exchange until all are done
			while (__any_sync(0xffffffffu, mask != 0u))
			{
				const bool isNbr = mask != 0u;
				// (shuffles only use the low 5 bits of src, which is 0xffffffff for an empty mask)
				const uint32_t src = 31u - static_cast<uint32_t>(__clz(mask));
				mask &= ~(1u << (src % N_SELL_WIDTH));

				float nbr[N_fields];
				for (uint32_t f = 0; f < N_fields; f++) { nbr[f] = __shfl_sync(0xffffffffu, loaded[f], src); }
				func(nbr, isNbr);
			}
		}
	}

	__global__
	void K_Density(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ psiB,
		const float* __restrict__ psiR,
		const uint16_t* __restrict__ nbrChunkBlockCountFF,
		const uint16_t* __restrict__ nbrCountFB,
		const uint16_t* __restrict__ nbrCountFR,
		const uint64_t* __restrict__ nbrChunkOffsetsFF,
		const uint64_t* __restrict__ nbrChunkOffsetsFB,
		const uint64_t* __restrict__ nbrChunkOffsetsFR,
		const uint32_t* __restrict__ nbrChunkBaseIdxFF,
		const uint32_t* __restrict__ nbrChunkBaseIdxFB,
		const uint32_t* __restrict__ nbrChunkBaseIdxFR,
		const uint32_t* __restrict__ nbrChunkBaseIdx2FF,
		const uint8_t* __restrict__ nbrChunkFormatFF,
		const uint8_t* __restrict__ nbrChunkFormatFB,
		const uint8_t* __restrict__ nbrChunkFormatFR,
		const uint16_t* __restrict__ nbrListDelta16FF,
		const uint16_t* __restrict__ nbrListDelta16FB,
		const uint16_t* __restrict__ nbrListDelta16FR,
		const uint32_t* __restrict__ nbrListAbs32FF,
		const uint32_t* __restrict__ nbrListAbs32FB,
		const uint32_t* __restrict__ nbrListAbs32FR,
		const uint32_t N_F,
		const uint32_t* __restrict__ chunkIdxs,
		const uint32_t N_chunkIdxs,
		// destinations
		float* __restrict__ densityF)
	{
		uint32_t i = SolverParticleIdx(chunkIdxs, N_chunkIdxs, N_F, SMWaveKernel::None);
		const bool active = i < N_F;
		if (!__any_sync(0xffffffffu, active)) { return; }

		// inactive threads of a chunk only load neighbors for the others
		if (i >= N_F) { i = N_F - 1; }

		// particle i data
		const float xi = xPosF[i];
		const float yi = yPosF[i];
		const float zi = zPosF[i];

		float weightSumFF = 0.0f;

		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = threadIdx.x % N_SELL_WIDTH;
		const uint64_t baseFF = nbrChunkOffsetsFF[chunk];
		const uint64_t baseFB = nbrChunkOffsetsFB[chunk];
		const uint64_t baseFR = nbrChunkOffsetsFR[chunk];
		const uint32_t baseIdxFF = nbrChunkBaseIdxFF[chunk];
		const uint32_t baseIdxFB = nbrChunkBaseIdxFB[chunk];
		const uint32_t baseIdxFR = nbrChunkBaseIdxFR[chunk];
		const uint8_t formatFF = nbrChunkFormatFF[chunk];
		const uint8_t formatFB = nbrChunkFormatFB[chunk];
		const uint8_t formatFR = nbrChunkFormatFR[chunk];
		const uint32_t baseIdx2FF = nbrChunkBaseIdx2FF[chunk];
		const uint32_t blockCountFF = static_cast<uint32_t>(nbrChunkBlockCountFF[chunk]);
		const uint32_t countFB = static_cast<uint32_t>(nbrCountFB[i]);
		const uint32_t countFR = static_cast<uint32_t>(nbrCountFR[i]);

		// FF density contribution
		ComputeForEachNeighbor_FluidBlocks(
			baseFF, baseIdxFF, baseIdx2FF, formatFF, lane, blockCountFF,
			nbrListDelta16FF, nbrListAbs32FF,
			{ xPosF, yPosF, zPosF },
			[&](const float (&nbr)[3u], const bool isNbr)
			{
				const float dx = xi - nbr[0];
				const float dy = yi - nbr[1];
				const float dz = zi - nbr[2];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				weightSumFF += isNbr ? KernelWeightUnscaled_CubicSpline(distSqu) : 0.0f;
			});
		if (!active) { return; }

		// mass scales the whole FF sum
		float tmp_density = weightSumFF * c_sph.massF;

		// FB density contribution
		ComputeForEachNeighbor_SELL32(
			baseFB, baseIdxFB, formatFB, lane, countFB,
			nbrListDelta16FB, nbrListAbs32FB,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosB[j];
				const float dy = yi - yPosB[j];
				const float dz = zi - zPosB[j];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				tmp_density = fmaf(psiB[j], KernelWeightUnscaled_CubicSpline(distSqu), tmp_density);
			});

		// FR density contribution
		ComputeForEachNeighbor_SELL32(
			baseFR, baseIdxFR, formatFR, lane, countFR,
			nbrListDelta16FR, nbrListAbs32FR,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosR[j];
				const float dy = yi - yPosR[j];
				const float dz = zi - zPosR[j];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				tmp_density = fmaf(psiR[j], KernelWeightUnscaled_CubicSpline(distSqu), tmp_density);
			});

		// alpha and 1 / size^3 scale the whole sum
		densityF[i] = tmp_density * c_sph.weightScale;
	}

	__global__
	void K_NonPressureAcceleration(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ xVelF,
		const float* __restrict__ yVelF,
		const float* __restrict__ zVelF,
		const float* __restrict__ xVelR,
		const float* __restrict__ yVelR,
		const float* __restrict__ zVelR,
		const float* __restrict__ densityF,
		const float* __restrict__ volB,
		const float* __restrict__ volR,
		const uint16_t* __restrict__ nbrChunkBlockCountFF,
		const uint16_t* __restrict__ nbrCountFB,
		const uint16_t* __restrict__ nbrCountFR,
		const uint64_t* __restrict__ nbrChunkOffsetsFF,
		const uint64_t* __restrict__ nbrChunkOffsetsFB,
		const uint64_t* __restrict__ nbrChunkOffsetsFR,
		const uint32_t* __restrict__ nbrChunkBaseIdxFF,
		const uint32_t* __restrict__ nbrChunkBaseIdxFB,
		const uint32_t* __restrict__ nbrChunkBaseIdxFR,
		const uint32_t* __restrict__ nbrChunkBaseIdx2FF,
		const uint8_t* __restrict__ nbrChunkFormatFF,
		const uint8_t* __restrict__ nbrChunkFormatFB,
		const uint8_t* __restrict__ nbrChunkFormatFR,
		const uint16_t* __restrict__ nbrListDelta16FF,
		const uint16_t* __restrict__ nbrListDelta16FB,
		const uint16_t* __restrict__ nbrListDelta16FR,
		const uint32_t* __restrict__ nbrListAbs32FF,
		const uint32_t* __restrict__ nbrListAbs32FB,
		const uint32_t* __restrict__ nbrListAbs32FR,
		const uint32_t N_F,
		const uint32_t* __restrict__ chunkIdxs,
		const uint32_t N_chunkIdxs,
		// destinations
		float* __restrict__ xVelPredF,
		float* __restrict__ yVelPredF,
		float* __restrict__ zVelPredF)
	{
		uint32_t i = SolverParticleIdx(chunkIdxs, N_chunkIdxs, N_F, SMWaveKernel::NonPressureAcceleration);
		const bool active = i < N_F;
		if (!__any_sync(0xffffffffu, active)) { return; }

		// inactive threads of a chunk only load neighbors for the others
		if (i >= N_F) { i = N_F - 1; }

		// particle i data
		const float xi = xPosF[i];
		const float yi = yPosF[i];
		const float zi = zPosF[i];
		const float vxi = xVelF[i];
		const float vyi = yVelF[i];
		const float vzi = zVelF[i];

		// temp accumulation variables
		float tmp_xAccViscF = 0.0f;
		float tmp_yAccViscF = 0.0f;
		float tmp_zAccViscF = 0.0f;

		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = threadIdx.x % N_SELL_WIDTH;
		const uint64_t baseFF = nbrChunkOffsetsFF[chunk];
		const uint64_t baseFB = nbrChunkOffsetsFB[chunk];
		const uint64_t baseFR = nbrChunkOffsetsFR[chunk];
		const uint32_t baseIdxFF = nbrChunkBaseIdxFF[chunk];
		const uint32_t baseIdxFB = nbrChunkBaseIdxFB[chunk];
		const uint32_t baseIdxFR = nbrChunkBaseIdxFR[chunk];
		const uint8_t formatFF = nbrChunkFormatFF[chunk];
		const uint8_t formatFB = nbrChunkFormatFB[chunk];
		const uint8_t formatFR = nbrChunkFormatFR[chunk];
		const uint32_t baseIdx2FF = nbrChunkBaseIdx2FF[chunk];
		const uint32_t blockCountFF = static_cast<uint32_t>(nbrChunkBlockCountFF[chunk]);
		const uint32_t countFB = static_cast<uint32_t>(nbrCountFB[i]);
		const uint32_t countFR = static_cast<uint32_t>(nbrCountFR[i]);

		// FF viscosity acceleration
		ComputeForEachNeighbor_FluidBlocks(
			baseFF, baseIdxFF, baseIdx2FF, formatFF, lane, blockCountFF,
			nbrListDelta16FF, nbrListAbs32FF,
			{ xPosF, yPosF, zPosF, xVelF, yVelF, zVelF, densityF },
			[&](const float (&nbr)[7u], const bool isNbr)
			{
				const float dx = xi - nbr[0];
				const float dy = yi - nbr[1];
				const float dz = zi - nbr[2];

				const float dvx = vxi - nbr[3];
				const float dvy = vyi - nbr[4];
				const float dvz = vzi - nbr[5];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFac = isNbr ? KernelGradientFactorNoMinDist_CubicSpline(distSqu) : 0.0f;

				const float dot = fmaf(dvx, dx, fmaf(dvy, dy, dvz * dz));
				const float accViscCoeff = dot
										 / (fmaxf(nbr[6], 1e-7f) * (distSqu + c_sph.sizeSquEps))
										 * kgFac;

				tmp_xAccViscF = fmaf(accViscCoeff, dx, tmp_xAccViscF);
				tmp_yAccViscF = fmaf(accViscCoeff, dy, tmp_yAccViscF);
				tmp_zAccViscF = fmaf(accViscCoeff, dz, tmp_zAccViscF);
			});
		if (!active) { return; }

		// temp accumulation variables
		float tmp_xAccViscB = 0.0f;
		float tmp_yAccViscB = 0.0f;
		float tmp_zAccViscB = 0.0f;

		// FB viscosity acceleration
		ComputeForEachNeighbor_SELL32(
			baseFB, baseIdxFB, formatFB, lane, countFB,
			nbrListDelta16FB, nbrListAbs32FB,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosB[j];
				const float dy = yi - yPosB[j];
				const float dz = zi - zPosB[j];
				const float dvx = vxi;
				const float dvy = vyi;
				const float dvz = vzi;

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFac = KernelGradientFactorNoMinDist_CubicSpline(distSqu);

				const float dot = fmaf(dvx, dx, fmaf(dvy, dy, dvz * dz));
				const float accViscCoeff = (volB[j] * dot) / (distSqu + c_sph.sizeSquEps) * kgFac;

				tmp_xAccViscB = fmaf(accViscCoeff, dx, tmp_xAccViscB);
				tmp_yAccViscB = fmaf(accViscCoeff, dy, tmp_yAccViscB);
				tmp_zAccViscB = fmaf(accViscCoeff, dz, tmp_zAccViscB);
			});

		// FR viscosity acceleration
		ComputeForEachNeighbor_SELL32(
			baseFR, baseIdxFR, formatFR, lane, countFR,
			nbrListDelta16FR, nbrListAbs32FR,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosR[j];
				const float dy = yi - yPosR[j];
				const float dz = zi - zPosR[j];
				const float dvx = vxi - xVelR[j];
				const float dvy = vyi - yVelR[j];
				const float dvz = vzi - zVelR[j];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFac = KernelGradientFactorNoMinDist_CubicSpline(distSqu);

				const float dot = fmaf(dvx, dx, fmaf(dvy, dy, dvz * dz));
				const float accViscCoeff = (volR[j] * dot) / (distSqu + c_sph.sizeSquEps) * kgFac;

				tmp_xAccViscB = fmaf(accViscCoeff, dx, tmp_xAccViscB);
				tmp_yAccViscB = fmaf(accViscCoeff, dy, tmp_yAccViscB);
				tmp_zAccViscB = fmaf(accViscCoeff, dz, tmp_zAccViscB);
			});

		// finalize accelerations, mass scales the whole FF sum
		// (3D -> factor 2 * (dim + 2))
		tmp_xAccViscF *= c_sph.massF * (2.0f * (3 + 2) * c_sph.viscosityF);
		tmp_yAccViscF *= c_sph.massF * (2.0f * (3 + 2) * c_sph.viscosityF);
		tmp_zAccViscF *= c_sph.massF * (2.0f * (3 + 2) * c_sph.viscosityF);
		tmp_xAccViscB *= 2.0f * (3 + 2) * c_sph.viscosityB;
		tmp_yAccViscB *= 2.0f * (3 + 2) * c_sph.viscosityB;
		tmp_zAccViscB *= 2.0f * (3 + 2) * c_sph.viscosityB;

		// TODO: add surface tension acc contribution
		const float xAccNonPressF = tmp_xAccViscF + tmp_xAccViscB + c_sph.xGravity;
		const float yAccNonPressF = tmp_yAccViscF + tmp_yAccViscB + c_sph.yGravity;
		const float zAccNonPressF = tmp_zAccViscF + tmp_zAccViscB + c_sph.zGravity;

		// compute predicted velocity from non-pressure accelerations
		xVelPredF[i] = fmaf(c_sph.timeStep, xAccNonPressF, xVelF[i]);
		yVelPredF[i] = fmaf(c_sph.timeStep, yAccNonPressF, yVelF[i]);
		zVelPredF[i] = fmaf(c_sph.timeStep, zAccNonPressF, zVelF[i]);
	}

	__global__
	void K_SourceTermAndDiagonalElementAndPressureJacobiInit(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ xVelPredF,
		const float* __restrict__ yVelPredF,
		const float* __restrict__ zVelPredF,
		const float* __restrict__ xVelR,
		const float* __restrict__ yVelR,
		const float* __restrict__ zVelR,
		const float* __restrict__ densityF,
		const float* __restrict__ psiB,
		const float* __restrict__ psiR,
		const uint16_t* __restrict__ nbrChunkBlockCountFF,
		const uint16_t* __restrict__ nbrCountFB,
		const uint16_t* __restrict__ nbrCountFR,
		const uint64_t* __restrict__ nbrChunkOffsetsFF,
		const uint64_t* __restrict__ nbrChunkOffsetsFB,
		const uint64_t* __restrict__ nbrChunkOffsetsFR,
		const uint32_t* __restrict__ nbrChunkBaseIdxFF,
		const uint32_t* __restrict__ nbrChunkBaseIdxFB,
		const uint32_t* __restrict__ nbrChunkBaseIdxFR,
		const uint32_t* __restrict__ nbrChunkBaseIdx2FF,
		const uint8_t* __restrict__ nbrChunkFormatFF,
		const uint8_t* __restrict__ nbrChunkFormatFB,
		const uint8_t* __restrict__ nbrChunkFormatFR,
		const uint16_t* __restrict__ nbrListDelta16FF,
		const uint16_t* __restrict__ nbrListDelta16FB,
		const uint16_t* __restrict__ nbrListDelta16FR,
		const uint32_t* __restrict__ nbrListAbs32FF,
		const uint32_t* __restrict__ nbrListAbs32FB,
		const uint32_t* __restrict__ nbrListAbs32FR,
		const uint32_t N_F,
		const uint32_t* __restrict__ chunkIdxs,
		const uint32_t N_chunkIdxs,
		// destinations
		float* __restrict__ sourceTermF,
		float* __restrict__ diagElemF,
		float* __restrict__ pressureF)
	{
		uint32_t i = SolverParticleIdx(chunkIdxs, N_chunkIdxs, N_F, SMWaveKernel::SourceTermAndDiagonalElement);
		const bool active = i < N_F;
		if (!__any_sync(0xffffffffu, active)) { return; }

		// inactive threads of a chunk only load neighbors for the others
		if (i >= N_F) { i = N_F - 1; }

		// particle i data
		const float xi = xPosF[i];
		const float yi = yPosF[i];
		const float zi = zPosF[i];
		const float vpxi = xVelPredF[i];
		const float vpyi = yVelPredF[i];
		const float vpzi = zVelPredF[i];

		// temp accumulation variables for fluid
		float tmp_sourceTermF = 0.0f;
		float xCTermF = 0.0f;
		float yCTermF = 0.0f;
		float zCTermF = 0.0f;
		float gradSquSumF = 0.0f;
		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = threadIdx.x % N_SELL_WIDTH;
		const uint64_t baseFF = nbrChunkOffsetsFF[chunk];
		const uint64_t baseFB = nbrChunkOffsetsFB[chunk];
		const uint64_t baseFR = nbrChunkOffsetsFR[chunk];
		const uint32_t baseIdxFF = nbrChunkBaseIdxFF[chunk];
		const uint32_t baseIdxFB = nbrChunkBaseIdxFB[chunk];
		const uint32_t baseIdxFR = nbrChunkBaseIdxFR[chunk];
		const uint8_t formatFF = nbrChunkFormatFF[chunk];
		const uint8_t formatFB = nbrChunkFormatFB[chunk];
		const uint8_t formatFR = nbrChunkFormatFR[chunk];
		const uint32_t baseIdx2FF = nbrChunkBaseIdx2FF[chunk];
		const uint32_t blockCountFF = static_cast<uint32_t>(nbrChunkBlockCountFF[chunk]);
		const uint32_t countFB = static_cast<uint32_t>(nbrCountFB[i]);
		const uint32_t countFR = static_cast<uint32_t>(nbrCountFR[i]);

		// FF pressure source term and diagonal
		ComputeForEachNeighbor_FluidBlocks(
			baseFF, baseIdxFF, baseIdx2FF, formatFF, lane, blockCountFF,
			nbrListDelta16FF, nbrListAbs32FF,
			{ xPosF, yPosF, zPosF, xVelPredF, yVelPredF, zVelPredF },
			[&](const float (&nbr)[6u], const bool isNbr)
			{
				const float dx = xi - nbr[0];
				const float dy = yi - nbr[1];
				const float dz = zi - nbr[2];

				const float dvpx = vpxi - nbr[3];
				const float dvpy = vpyi - nbr[4];
				const float dvpz = vpzi - nbr[5];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFac = isNbr ? KernelGradientFactorNoMinDist_CubicSpline(distSqu) : 0.0f;

				const float sourceTerm = fmaf(dvpx, dx, fmaf(dvpy, dy, dvpz * dz));
				tmp_sourceTermF = fmaf(kgFac, sourceTerm, tmp_sourceTermF);

				xCTermF = fmaf(kgFac, dx, xCTermF);
				yCTermF = fmaf(kgFac, dy, yCTermF);
				zCTermF = fmaf(kgFac, dz, zCTermF);

				// (kgFac * distSqu first keeps the self pair exactly zero)
				gradSquSumF = fmaf(kgFac, kgFac * distSqu, gradSquSumF);
			});
		if (!active) { return; }
		tmp_sourceTermF *= c_sph.massF;

		// temp accumulation variables for boundary
		float tmp_sourceTermB = 0.0f;
		float xCTermB = 0.0f;
		float yCTermB = 0.0f;
		float zCTermB = 0.0f;

		// FB pressure source term and diagonal
		ComputeForEachNeighbor_SELL32(
			baseFB, baseIdxFB, formatFB, lane, countFB,
			nbrListDelta16FB, nbrListAbs32FB,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosB[j];
				const float dy = yi - yPosB[j];
				const float dz = zi - zPosB[j];
				const float dvpx = vpxi;
				const float dvpy = vpyi;
				const float dvpz = vpzi;

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFacWeighted = psiB[j] * KernelGradientFactorNoMinDist_CubicSpline(distSqu);

				const float sourceTerm = fmaf(dvpx, dx, fmaf(dvpy, dy, dvpz * dz));
				tmp_sourceTermB = fmaf(kgFacWeighted, sourceTerm, tmp_sourceTermB);

				xCTermB = fmaf(kgFacWeighted, dx, xCTermB);
				yCTermB = fmaf(kgFacWeighted, dy, yCTermB);
				zCTermB = fmaf(kgFacWeighted, dz, zCTermB);
			});

		// FR pressure source term and diagonal
		ComputeForEachNeighbor_SELL32(
			baseFR, baseIdxFR, formatFR, lane, countFR,
			nbrListDelta16FR, nbrListAbs32FR,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosR[j];
				const float dy = yi - yPosR[j];
				const float dz = zi - zPosR[j];
				const float dvpx = vpxi - xVelR[j];
				const float dvpy = vpyi - yVelR[j];
				const float dvpz = vpzi - zVelR[j];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFacWeighted = psiR[j] * KernelGradientFactorNoMinDist_CubicSpline(distSqu);

				const float sourceTerm = fmaf(dvpx, dx, fmaf(dvpy, dy, dvpz * dz));
				tmp_sourceTermB = fmaf(kgFacWeighted, sourceTerm, tmp_sourceTermB);

				xCTermB = fmaf(kgFacWeighted, dx, xCTermB);
				yCTermB = fmaf(kgFacWeighted, dy, yCTermB);
				zCTermB = fmaf(kgFacWeighted, dz, zCTermB);
			});

		// finalize source term
		const float fin_sourceTermF = c_sph.restDensity - densityF[i] - c_sph.timeStep
									* (tmp_sourceTermF + tmp_sourceTermB);

		// finalize c-term
		const float xCTerm = -1.0f * (xCTermF * c_sph.restDensitySquInv * c_sph.massF)
			- 2.0f * c_sph.pressGamma * (xCTermB * c_sph.restDensitySquInv);
		const float yCTerm = -1.0f * (yCTermF * c_sph.restDensitySquInv * c_sph.massF)
			- 2.0f * c_sph.pressGamma * (yCTermB * c_sph.restDensitySquInv);
		const float zCTerm = -1.0f * (zCTermF * c_sph.restDensitySquInv * c_sph.massF)
			- 2.0f * c_sph.pressGamma * (zCTermB * c_sph.restDensitySquInv);

		// part A of diagonal element
		const float tmp_diagElemA = c_sph.massF *
			fmaf(xCTerm, xCTermF, fmaf(yCTerm, yCTermF, zCTerm * zCTermF));
		// part B of diagonal element
		const float tmp_diagElemB =
			-c_sph.massF * c_sph.massF * c_sph.restDensitySquInv * gradSquSumF;
		// part C of diagonal element
		const float tmp_diagElemC =
			fmaf(xCTerm, xCTermB, fmaf(yCTerm, yCTermB, zCTerm * zCTermB));

		// finalize diagonal element
		const float fin_diagElemF = c_sph.timeStep * c_sph.timeStep
								  * (tmp_diagElemA + tmp_diagElemB + tmp_diagElemC);

		float tmp_pressureF = 0.0f;

		// only update pressure if particle has neighbors
		// (warm start from the scaled previous pressure if any, otherwise one Jacobi step from zero)
		if (!(fabsf(fin_diagElemF) <= 1e-7f))
		{
			const float pressurePrev = (c_sph.jacobiWarmStart > 0.0f) ? pressureF[i] : 0.0f;
			tmp_pressureF = (pressurePrev > 0.0f)
				? c_sph.jacobiWarmStart * pressurePrev
				: c_sph.jacobiOmega * (fin_sourceTermF / fin_diagElemF);
		}

		// finalize pressure value by clamping to non-negative
		pressureF[i] = fmaxf(tmp_pressureF, 0.0f);
		sourceTermF[i] = fin_sourceTermF;
		diagElemF[i] = fin_diagElemF;
	}

	__global__
	void K_PressureAcceleration(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ pressureF,
		const float* __restrict__ psiB,
		const float* __restrict__ psiR,
		const uint16_t* __restrict__ nbrChunkBlockCountFF,
		const uint16_t* __restrict__ nbrCountFB,
		const uint16_t* __restrict__ nbrCountFR,
		const uint64_t* __restrict__ nbrChunkOffsetsFF,
		const uint64_t* __restrict__ nbrChunkOffsetsFB,
		const uint64_t* __restrict__ nbrChunkOffsetsFR,
		const uint32_t* __restrict__ nbrChunkBaseIdxFF,
		const uint32_t* __restrict__ nbrChunkBaseIdxFB,
		const uint32_t* __restrict__ nbrChunkBaseIdxFR,
		const uint32_t* __restrict__ nbrChunkBaseIdx2FF,
		const uint8_t* __restrict__ nbrChunkFormatFF,
		const uint8_t* __restrict__ nbrChunkFormatFB,
		const uint8_t* __restrict__ nbrChunkFormatFR,
		const uint16_t* __restrict__ nbrListDelta16FF,
		const uint16_t* __restrict__ nbrListDelta16FB,
		const uint16_t* __restrict__ nbrListDelta16FR,
		const uint32_t* __restrict__ nbrListAbs32FF,
		const uint32_t* __restrict__ nbrListAbs32FB,
		const uint32_t* __restrict__ nbrListAbs32FR,
		const uint32_t N_F,
		const uint32_t* __restrict__ chunkIdxs,
		const uint32_t N_chunkIdxs,
		const uint8_t* __restrict__ particleFlags,
		// destinations
		float* __restrict__ xAccPressF,
		float* __restrict__ yAccPressF,
		float* __restrict__ zAccPressF)
	{
		uint32_t i = SolverParticleIdx(chunkIdxs, N_chunkIdxs, N_F, SMWaveKernel::None);
		const bool active = i < N_F && (particleFlags == nullptr || particleFlags[i] != 0u);
		if (!__any_sync(0xffffffffu, active)) { return; }

		// inactive threads of a chunk only load neighbors for the others
		if (i >= N_F) { i = N_F - 1; }

		// particle i data
		const float xi = xPosF[i];
		const float yi = yPosF[i];
		const float zi = zPosF[i];
		const float presi = pressureF[i];
		const float accCoeffB_i = 2.0f * c_sph.pressGamma * c_sph.restDensitySquInv * presi;

		// temp accumulation variables
		float tmp_xAccPressF = 0.0f;
		float tmp_yAccPressF = 0.0f;
		float tmp_zAccPressF = 0.0f;
		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = threadIdx.x % N_SELL_WIDTH;
		const uint64_t baseFF = nbrChunkOffsetsFF[chunk];
		const uint64_t baseFB = nbrChunkOffsetsFB[chunk];
		const uint64_t baseFR = nbrChunkOffsetsFR[chunk];
		const uint32_t baseIdxFF = nbrChunkBaseIdxFF[chunk];
		const uint32_t baseIdxFB = nbrChunkBaseIdxFB[chunk];
		const uint32_t baseIdxFR = nbrChunkBaseIdxFR[chunk];
		const uint8_t formatFF = nbrChunkFormatFF[chunk];
		const uint8_t formatFB = nbrChunkFormatFB[chunk];
		const uint8_t formatFR = nbrChunkFormatFR[chunk];
		const uint32_t baseIdx2FF = nbrChunkBaseIdx2FF[chunk];
		const uint32_t blockCountFF = static_cast<uint32_t>(nbrChunkBlockCountFF[chunk]);
		const uint32_t countFB = static_cast<uint32_t>(nbrCountFB[i]);
		const uint32_t countFR = static_cast<uint32_t>(nbrCountFR[i]);

		// FF pressure acceleration
		ComputeForEachNeighbor_FluidBlocks(
			baseFF, baseIdxFF, baseIdx2FF, formatFF, lane, blockCountFF,
			nbrListDelta16FF, nbrListAbs32FF,
			{ xPosF, yPosF, zPosF, pressureF },
			[&](const float (&nbr)[4u], const bool isNbr)
			{
				const float dx = xi - nbr[0];
				const float dy = yi - nbr[1];
				const float dz = zi - nbr[2];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFac = isNbr ? KernelGradientFactorNoMinDist_CubicSpline(distSqu) : 0.0f;

				const float accCoeffF = (presi + nbr[3]) * kgFac;

				tmp_xAccPressF = fmaf(accCoeffF, dx, tmp_xAccPressF);
				tmp_yAccPressF = fmaf(accCoeffF, dy, tmp_yAccPressF);
				tmp_zAccPressF = fmaf(accCoeffF, dz, tmp_zAccPressF);
			});
		if (!active) { return; }

		// scale the FF sum by massF / restDensity^2, shared by all FF terms
		tmp_xAccPressF *= c_sph.massF * c_sph.restDensitySquInv;
		tmp_yAccPressF *= c_sph.massF * c_sph.restDensitySquInv;
		tmp_zAccPressF *= c_sph.massF * c_sph.restDensitySquInv;

		// FB pressure acceleration
		ComputeForEachNeighbor_SELL32(
			baseFB, baseIdxFB, formatFB, lane, countFB,
			nbrListDelta16FB, nbrListAbs32FB,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosB[j];
				const float dy = yi - yPosB[j];
				const float dz = zi - zPosB[j];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFac = KernelGradientFactorNoMinDist_CubicSpline(distSqu);

				const float accCoeffB = accCoeffB_i * psiB[j] * kgFac;

				tmp_xAccPressF = fmaf(accCoeffB, dx, tmp_xAccPressF);
				tmp_yAccPressF = fmaf(accCoeffB, dy, tmp_yAccPressF);
				tmp_zAccPressF = fmaf(accCoeffB, dz, tmp_zAccPressF);
			});

		// FR pressure acceleration
		ComputeForEachNeighbor_SELL32(
			baseFR, baseIdxFR, formatFR, lane, countFR,
			nbrListDelta16FR, nbrListAbs32FR,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosR[j];
				const float dy = yi - yPosR[j];
				const float dz = zi - zPosR[j];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFac = KernelGradientFactorNoMinDist_CubicSpline(distSqu);

				const float accCoeffB = accCoeffB_i * psiR[j] * kgFac;

				tmp_xAccPressF = fmaf(accCoeffB, dx, tmp_xAccPressF);
				tmp_yAccPressF = fmaf(accCoeffB, dy, tmp_yAccPressF);
				tmp_zAccPressF = fmaf(accCoeffB, dz, tmp_zAccPressF);
			});

		// finalize pressure acceleration
		tmp_xAccPressF *= -1.0f;
		tmp_yAccPressF *= -1.0f;
		tmp_zAccPressF *= -1.0f;

		xAccPressF[i] = tmp_xAccPressF;
		yAccPressF[i] = tmp_yAccPressF;
		zAccPressF[i] = tmp_zAccPressF;
	}

	__global__
	void K_PressureRelaxedJacobiSolver(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ xAccPressF,
		const float* __restrict__ yAccPressF,
		const float* __restrict__ zAccPressF,
		const float* __restrict__ xAccPressR,
		const float* __restrict__ yAccPressR,
		const float* __restrict__ zAccPressR,
		const float* __restrict__ sourceTermF,
		const float* __restrict__ diagElemF,
		const float* __restrict__ psiB,
		const float* __restrict__ psiR,
		const uint16_t* __restrict__ nbrChunkBlockCountFF,
		const uint16_t* __restrict__ nbrCountFB,
		const uint16_t* __restrict__ nbrCountFR,
		const uint64_t* __restrict__ nbrChunkOffsetsFF,
		const uint64_t* __restrict__ nbrChunkOffsetsFB,
		const uint64_t* __restrict__ nbrChunkOffsetsFR,
		const uint32_t* __restrict__ nbrChunkBaseIdxFF,
		const uint32_t* __restrict__ nbrChunkBaseIdxFB,
		const uint32_t* __restrict__ nbrChunkBaseIdxFR,
		const uint32_t* __restrict__ nbrChunkBaseIdx2FF,
		const uint8_t* __restrict__ nbrChunkFormatFF,
		const uint8_t* __restrict__ nbrChunkFormatFB,
		const uint8_t* __restrict__ nbrChunkFormatFR,
		const uint16_t* __restrict__ nbrListDelta16FF,
		const uint16_t* __restrict__ nbrListDelta16FB,
		const uint16_t* __restrict__ nbrListDelta16FR,
		const uint32_t* __restrict__ nbrListAbs32FF,
		const uint32_t* __restrict__ nbrListAbs32FB,
		const uint32_t* __restrict__ nbrListAbs32FR,
		const uint32_t N_F,
		const uint32_t* __restrict__ chunkIdxs,
		const uint32_t N_chunkIdxs,
		// destinations
		float* __restrict__ pressureF,
		Sim::PressureSolveErrorSums* __restrict__ partialErrorSums,
		const bool computeErrors)
	{
		uint32_t i = SolverParticleIdx(chunkIdxs, N_chunkIdxs, N_F, SMWaveKernel::PressureRelaxedJacobi);
		// block partials are stored per tile
		const uint32_t partialIdx = (chunkIdxs == nullptr) ? i / blockDim.x : blockIdx.x;
		const bool active = i < N_F;
		if (!__any_sync(0xffffffffu, active) && !computeErrors) { return; }

		// out-of-range threads redo the last particle without writing,
		// to load neighbors for the others and reach the reduction barrier
		if (!active) { i = N_F - 1; }

		// particle i data
		const float xi = xPosF[i];
		const float yi = yPosF[i];
		const float zi = zPosF[i];
		const float axi = xAccPressF[i];
		const float ayi = yAccPressF[i];
		const float azi = zAccPressF[i];
		// rigid particles without a pressure acceleration are at rest
		const bool hasAccPressR = xAccPressR != nullptr;

		// temp accumulation variables
		float tmp_sysVecElem = 0.0f;
		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = threadIdx.x % N_SELL_WIDTH;
		const uint64_t baseFF = nbrChunkOffsetsFF[chunk];
		const uint64_t baseFB = nbrChunkOffsetsFB[chunk];
		const uint64_t baseFR = nbrChunkOffsetsFR[chunk];
		const uint32_t baseIdxFF = nbrChunkBaseIdxFF[chunk];
		const uint32_t baseIdxFB = nbrChunkBaseIdxFB[chunk];
		const uint32_t baseIdxFR = nbrChunkBaseIdxFR[chunk];
		const uint8_t formatFF = nbrChunkFormatFF[chunk];
		const uint8_t formatFB = nbrChunkFormatFB[chunk];
		const uint8_t formatFR = nbrChunkFormatFR[chunk];
		const uint32_t baseIdx2FF = nbrChunkBaseIdx2FF[chunk];
		const uint32_t blockCountFF = static_cast<uint32_t>(nbrChunkBlockCountFF[chunk]);
		const uint32_t countFB = active ? static_cast<uint32_t>(nbrCountFB[i]) : 0u;
		const uint32_t countFR = active ? static_cast<uint32_t>(nbrCountFR[i]) : 0u;

		// FF pressure system vector element
		ComputeForEachNeighbor_FluidBlocks(
			baseFF, baseIdxFF, baseIdx2FF, formatFF, lane, blockCountFF,
			nbrListDelta16FF, nbrListAbs32FF,
			{ xPosF, yPosF, zPosF, xAccPressF, yAccPressF, zAccPressF },
			[&](const float (&nbr)[6u], const bool isNbr)
			{
				const float dx = xi - nbr[0];
				const float dy = yi - nbr[1];
				const float dz = zi - nbr[2];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFac = isNbr ? KernelGradientFactorNoMinDist_CubicSpline(distSqu) : 0.0f;

				const float dotAccF = fmaf(axi - nbr[3], dx,
									  fmaf(ayi - nbr[4], dy,
										  (azi - nbr[5]) * dz));
				tmp_sysVecElem = fmaf(kgFac, dotAccF, tmp_sysVecElem);
			});

		// mass scales the whole FF sum
		tmp_sysVecElem *= c_sph.massF;

		// FB pressure system vector element
		ComputeForEachNeighbor_SELL32(
			baseFB, baseIdxFB, formatFB, lane, countFB,
			nbrListDelta16FB, nbrListAbs32FB,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosB[j];
				const float dy = yi - yPosB[j];
				const float dz = zi - zPosB[j];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFacWeighted = psiB[j] * KernelGradientFactorNoMinDist_CubicSpline(distSqu);

				const float dotAccB = fmaf(axi, dx, fmaf(ayi, dy, azi * dz));
				tmp_sysVecElem = fmaf(kgFacWeighted, dotAccB, tmp_sysVecElem);
			});

		// FR pressure system vector element
		ComputeForEachNeighbor_SELL32(
			baseFR, baseIdxFR, formatFR, lane, countFR,
			nbrListDelta16FR, nbrListAbs32FR,
			[&](const uint32_t j)
			{
				const float dx = xi - xPosR[j];
				const float dy = yi - yPosR[j];
				const float dz = zi - zPosR[j];

				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float kgFacWeighted = psiR[j] * KernelGradientFactorNoMinDist_CubicSpline(distSqu);

				float dapx = axi;
				float dapy = ayi;
				float dapz = azi;
				if (hasAccPressR)
				{
					dapx -= xAccPressR[j];
					dapy -= yAccPressR[j];
					dapz -= zAccPressR[j];
				}
				const float dotAccR = fmaf(dapx, dx, fmaf(dapy, dy, dapz * dz));
				tmp_sysVecElem = fmaf(kgFacWeighted, dotAccR, tmp_sysVecElem);
			});

		float tmp_pressureF = 0.0f;

		// only update pressure if particle has neighbors
		if (!(fabsf(diagElemF[i]) <= 1e-7f))
		{
			tmp_pressureF = pressureF[i] + c_sph.jacobiOmega
						  * ((sourceTermF[i] - (c_sph.timeStep * c_sph.timeStep * tmp_sysVecElem))
						  / diagElemF[i]);
		}

		// finalize pressure value by clamping to non-negative
		if (active) { pressureF[i] = fmaxf(tmp_pressureF, 0.0f); }

		// (uniform across the launch, so every thread of the block reaches the barrier)
		if (!computeErrors) { return; }

		// relative density error of particle i, zero for out-of-range threads and particles without neighbors
		float relErr = 0.0f;
		if (active && !(fabsf(diagElemF[i]) <= 1e-7f))
		{
			const float predDensityError = c_sph.timeStep * c_sph.timeStep * tmp_sysVecElem - sourceTermF[i];
			relErr = predDensityError / c_sph.restDensity;
		}

		double sumRaw = static_cast<double>(relErr);
		double sumPos = fmax(0.0, sumRaw);
		double sumAbs = fabs(sumRaw);

		// reduce within each warp, then over the warps of the block in a fixed order
		for (uint32_t offset = 16u; offset > 0u; offset >>= 1u)
		{
			sumRaw += __shfl_down_sync(0xffffffffu, sumRaw, offset);
			sumPos += __shfl_down_sync(0xffffffffu, sumPos, offset);
			sumAbs += __shfl_down_sync(0xffffffffu, sumAbs, offset);
		}

		__shared__ double sRaw[N_DEFAULT_BLOCK_SIZE / 32u];
		__shared__ double sPos[N_DEFAULT_BLOCK_SIZE / 32u];
		__shared__ double sAbs[N_DEFAULT_BLOCK_SIZE / 32u];
		const uint32_t warpIdx = threadIdx.x / 32u;
		if (threadIdx.x % 32u == 0u)
		{
			sRaw[warpIdx] = sumRaw;
			sPos[warpIdx] = sumPos;
			sAbs[warpIdx] = sumAbs;
		}
		__syncthreads();

		if (threadIdx.x == 0u)
		{
			Sim::PressureSolveErrorSums out{};
			for (uint32_t w = 0; w < blockDim.x / 32u; w++)
			{
				out.raw += sRaw[w];
				out.pos += sPos[w];
				out.abs += sAbs[w];
			}

			if (partialIdx < gridDim.x) { partialErrorSums[partialIdx] = out; }
		}
	}

	__global__
	void K_FinalizePressureSolveErrorSums(
		const Sim::PressureSolveErrorSums* __restrict__ partialErrorSums,
		const uint32_t N_partials,
		Sim::PressureSolveErrorSums* __restrict__ errorSums)
	{
		const uint32_t tid = threadIdx.x;

		// each thread sums a fixed strided subset of the block partials
		double sumRaw = 0.0;
		double sumPos = 0.0;
		double sumAbs = 0.0;
		for (uint32_t partialIdx = tid; partialIdx < N_partials; partialIdx += blockDim.x)
		{
			sumRaw += partialErrorSums[partialIdx].raw;
			sumPos += partialErrorSums[partialIdx].pos;
			sumAbs += partialErrorSums[partialIdx].abs;
		}

		// reduce within each warp, then over the warps of the block in a fixed order
		for (uint32_t offset = 16u; offset > 0u; offset >>= 1u)
		{
			sumRaw += __shfl_down_sync(0xffffffffu, sumRaw, offset);
			sumPos += __shfl_down_sync(0xffffffffu, sumPos, offset);
			sumAbs += __shfl_down_sync(0xffffffffu, sumAbs, offset);
		}

		__shared__ double sRaw[N_DEFAULT_BLOCK_SIZE / 32u];
		__shared__ double sPos[N_DEFAULT_BLOCK_SIZE / 32u];
		__shared__ double sAbs[N_DEFAULT_BLOCK_SIZE / 32u];
		const uint32_t warpIdx = tid / 32u;
		if (tid % 32u == 0u)
		{
			sRaw[warpIdx] = sumRaw;
			sPos[warpIdx] = sumPos;
			sAbs[warpIdx] = sumAbs;
		}
		__syncthreads();

		if (tid == 0u)
		{
			Sim::PressureSolveErrorSums out{};
			for (uint32_t w = 0; w < blockDim.x / 32u; w++)
			{
				out.raw += sRaw[w];
				out.pos += sPos[w];
				out.abs += sAbs[w];
			}

			*errorSums = out;
		}
	}

	__global__
	void K_Integration(
		const float* __restrict__ xVelPredF,
		const float* __restrict__ yVelPredF,
		const float* __restrict__ zVelPredF,
		const float* __restrict__ xAccPressF,
		const float* __restrict__ yAccPressF,
		const float* __restrict__ zAccPressF,
		const uint32_t N_F,
		// destinations
		float* __restrict__ xPosF,
		float* __restrict__ yPosF,
		float* __restrict__ zPosF,
		float* __restrict__ xVelF,
		float* __restrict__ yVelF,
		float* __restrict__ zVelF)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_F) { return; }

		// explicit Euler integration for velocity
		// (now only refining predicted velocity with pressure acc)
		xVelF[i] = fmaf(c_sph.timeStep, xAccPressF[i], xVelPredF[i]);
		yVelF[i] = fmaf(c_sph.timeStep, yAccPressF[i], yVelPredF[i]);
		zVelF[i] = fmaf(c_sph.timeStep, zAccPressF[i], zVelPredF[i]);

		// semi-implicit Euler integration
		// (using updated velocity for position update)
		xPosF[i] = fmaf(c_sph.timeStep, xVelF[i], xPosF[i]);
		yPosF[i] = fmaf(c_sph.timeStep, yVelF[i], yPosF[i]);
		zPosF[i] = fmaf(c_sph.timeStep, zVelF[i], zPosF[i]);
	}

} // namespace GPU

// -------------------------------------------------------------------------------------------------
// --- [ kernel launchers ] ------------------------------------------------------------------------
// -------------------------------------------------------------------------------------------------

namespace GPU
{
	// SM wave schedule of serial solver launches, set up once per device, its tile counters cleared before each launch
	static void PrepareSMWaveLaunch(const uint32_t* chunkIdxs, cudaStream_t stream)
	{
		if (chunkIdxs != nullptr) { return; }

		static int s_device = -1;
		static uint32_t* s_d_tileCounters = nullptr;
		static uint32_t s_N_slots = 0;

		int device = 0;
		GPU::Check(cudaGetDevice(&device), "cudaGetDevice()");
		if (device != s_device)
		{
			// one slot per SM id that runs blocks, in id order
			uint8_t* d_smIdUsed = nullptr;
			GPU::Check(cudaMalloc(&d_smIdUsed, N_MAX_SM_IDS), "cudaMalloc(smIdUsed)");
			GPU::Check(cudaMemsetAsync(d_smIdUsed, 0, N_MAX_SM_IDS, stream), "cudaMemsetAsync(smIdUsed)");
			K_MarkSMIds<<<16384, 32, 0, stream>>>(d_smIdUsed);
			GPU::CheckLastKernel("K_MarkSMIds()");

			std::array<uint8_t, N_MAX_SM_IDS> smIdUsed{};
			GPU::Check(cudaMemcpyAsync(smIdUsed.data(), d_smIdUsed, N_MAX_SM_IDS, cudaMemcpyDeviceToHost, stream),
				"cudaMemcpyAsync(smIdUsed)");
			GPU::StreamSync(stream);
			GPU::Check(cudaFree(d_smIdUsed), "cudaFree(smIdUsed)");

			std::array<uint8_t, N_MAX_SM_IDS> slotBySMId{};
			uint32_t N_slots = 0;
			for (uint32_t smId = 0; smId < N_MAX_SM_IDS; smId++)
			{
				if (smIdUsed[smId] != 0u) { slotBySMId[smId] = static_cast<uint8_t>(N_slots++); }
			}
			N_slots = std::max(N_slots, 1u);

			GPU::Check(cudaMemcpyToSymbol(d_smWaveSlotBySMId, slotBySMId.data(), N_MAX_SM_IDS),
				"cudaMemcpyToSymbol(d_smWaveSlotBySMId)");
			GPU::Check(cudaMemcpyToSymbol(c_N_smWaveSlots, &N_slots, sizeof(uint32_t)),
				"cudaMemcpyToSymbol(c_N_smWaveSlots)");
			GPU::Check(cudaGetSymbolAddress(reinterpret_cast<void**>(&s_d_tileCounters), d_smWaveTileCounters),
				"cudaGetSymbolAddress(d_smWaveTileCounters)");

			// largest L1 for the scheduled kernels, and as many tiles per SM and wave as their blocks fit on one SM
			const std::array<std::pair<SMWaveKernel, const void*>, 3> scheduledKernels{ {
				{ SMWaveKernel::NonPressureAcceleration, reinterpret_cast<const void*>(K_NonPressureAcceleration) },
				{ SMWaveKernel::SourceTermAndDiagonalElement, reinterpret_cast<const void*>(K_SourceTermAndDiagonalElementAndPressureJacobiInit) },
				{ SMWaveKernel::PressureRelaxedJacobi, reinterpret_cast<const void*>(K_PressureRelaxedJacobiSolver) } } };
			std::array<uint32_t, static_cast<uint32_t>(SMWaveKernel::Count)> tilesPerSM{};
			tilesPerSM.fill(1u);
			for (const auto& [smWaveKernel, kernel] : scheduledKernels)
			{
				GPU::Check(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
					cudaSharedmemCarveoutMaxL1), "cudaFuncSetAttribute(carveout)");

				int N_blocksPerSM = 0;
				GPU::Check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
					&N_blocksPerSM, kernel, static_cast<int>(N_DEFAULT_BLOCK_SIZE), 0),
					"cudaOccupancyMaxActiveBlocksPerMultiprocessor()");
				tilesPerSM[static_cast<uint32_t>(smWaveKernel)] = static_cast<uint32_t>(std::max(N_blocksPerSM, 1));
			}
			GPU::Check(cudaMemcpyToSymbol(c_smWaveTilesPerSM, tilesPerSM.data(), sizeof(tilesPerSM)),
				"cudaMemcpyToSymbol(c_smWaveTilesPerSM)");

			s_N_slots = N_slots;
			s_device = device;
		}

		GPU::Check(cudaMemsetAsync(s_d_tileCounters, 0, s_N_slots * sizeof(uint32_t), stream),
			"cudaMemsetAsync(smWaveTileCounters)");
	}

	void Launch_Density(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* psiB, const float* psiR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		cudaStream_t stream,
		// destinations
		float* densityF)
	{
		const uint32_t N_threads = SolverThreadCount(chunkIdxs, N_chunkIdxs, N_F);
		if (N_threads == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_threads + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_Density<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR, psiB, psiR,
			nbrChunkBlockCountFF, nbrCountFB, nbrCountFR,
			nbrChunkOffsetsFF, nbrChunkOffsetsFB, nbrChunkOffsetsFR,
			nbrChunkBaseIdxFF, nbrChunkBaseIdxFB, nbrChunkBaseIdxFR,
			nbrChunkBaseIdx2FF,
			nbrChunkFormatFF, nbrChunkFormatFB, nbrChunkFormatFR,
			nbrListDelta16FF, nbrListDelta16FB, nbrListDelta16FR,
			nbrListAbs32FF, nbrListAbs32FB, nbrListAbs32FR, N_F, chunkIdxs, N_chunkIdxs, densityF);
		GPU::CheckLastKernel("K_Density()");
	}

	void Launch_NonPressureAcceleration(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const float* xVelR, const float* yVelR, const float* zVelR,
		const float* densityF,
		const float* volB, const float* volR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		cudaStream_t stream,
		// destinations
		float* xVelPredF, float* yVelPredF, float* zVelPredF)
	{
		const uint32_t N_threads = SolverThreadCount(chunkIdxs, N_chunkIdxs, N_F);
		if (N_threads == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_threads + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		PrepareSMWaveLaunch(chunkIdxs, stream);
		K_NonPressureAcceleration<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR,
			xVelF, yVelF, zVelF, xVelR, yVelR, zVelR, densityF, volB, volR,
			nbrChunkBlockCountFF, nbrCountFB, nbrCountFR,
			nbrChunkOffsetsFF, nbrChunkOffsetsFB, nbrChunkOffsetsFR,
			nbrChunkBaseIdxFF, nbrChunkBaseIdxFB, nbrChunkBaseIdxFR,
			nbrChunkBaseIdx2FF,
			nbrChunkFormatFF, nbrChunkFormatFB, nbrChunkFormatFR,
			nbrListDelta16FF, nbrListDelta16FB, nbrListDelta16FR,
			nbrListAbs32FF, nbrListAbs32FB, nbrListAbs32FR,
			N_F, chunkIdxs, N_chunkIdxs, xVelPredF, yVelPredF, zVelPredF);
		GPU::CheckLastKernel("K_NonPressureAcceleration()");
	}

	void Launch_SourceTermAndDiagonalElementAndPressureJacobiInit(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xVelPredF, const float* yVelPredF, const float* zVelPredF,
		const float* xVelR, const float* yVelR, const float* zVelR,
		const float* densityF,
		const float* psiB, const float* psiR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		cudaStream_t stream,
		// destinations
		float* sourceTermF,
		float* diagElemF,
		float* pressureF)
	{
		const uint32_t N_threads = SolverThreadCount(chunkIdxs, N_chunkIdxs, N_F);
		if (N_threads == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_threads + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		PrepareSMWaveLaunch(chunkIdxs, stream);
		K_SourceTermAndDiagonalElementAndPressureJacobiInit<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR,
			xVelPredF, yVelPredF, zVelPredF, xVelR, yVelR, zVelR, densityF, psiB, psiR,
			nbrChunkBlockCountFF, nbrCountFB, nbrCountFR,
			nbrChunkOffsetsFF, nbrChunkOffsetsFB, nbrChunkOffsetsFR,
			nbrChunkBaseIdxFF, nbrChunkBaseIdxFB, nbrChunkBaseIdxFR,
			nbrChunkBaseIdx2FF,
			nbrChunkFormatFF, nbrChunkFormatFB, nbrChunkFormatFR,
			nbrListDelta16FF, nbrListDelta16FB, nbrListDelta16FR,
			nbrListAbs32FF, nbrListAbs32FB, nbrListAbs32FR,
			N_F, chunkIdxs, N_chunkIdxs, sourceTermF, diagElemF, pressureF);
		GPU::CheckLastKernel("K_SourceTermAndDiagonalElementAndPressureJacobiInit()");
	}

	void Launch_PressureAcceleration(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* pressureF,
		const float* psiB, const float* psiR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		const uint8_t* particleFlags,
		cudaStream_t stream,
		// destinations
		float* xAccPressF,
		float* yAccPressF,
		float* zAccPressF)
	{
		const uint32_t N_threads = SolverThreadCount(chunkIdxs, N_chunkIdxs, N_F);
		if (N_threads == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_threads + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_PressureAcceleration<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR, pressureF, psiB, psiR,
			nbrChunkBlockCountFF, nbrCountFB, nbrCountFR,
			nbrChunkOffsetsFF, nbrChunkOffsetsFB, nbrChunkOffsetsFR,
			nbrChunkBaseIdxFF, nbrChunkBaseIdxFB, nbrChunkBaseIdxFR,
			nbrChunkBaseIdx2FF,
			nbrChunkFormatFF, nbrChunkFormatFB, nbrChunkFormatFR,
			nbrListDelta16FF, nbrListDelta16FB, nbrListDelta16FR,
			nbrListAbs32FF, nbrListAbs32FB, nbrListAbs32FR,
			N_F, chunkIdxs, N_chunkIdxs, particleFlags, xAccPressF, yAccPressF, zAccPressF);
		GPU::CheckLastKernel("K_PressureAcceleration()");
	}

	void Launch_PressureRelaxedJacobiSolver(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xAccPressF, const float* yAccPressF, const float* zAccPressF,
		const float* xAccPressR, const float* yAccPressR, const float* zAccPressR,
		const float* sourceTermF,
		const float* diagElemF,
		const float* psiB, const float* psiR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		cudaStream_t stream,
		// destinations
		float* pressureF,
		Sim::PressureSolveErrorSums* partialErrorSums,
		Sim::PressureSolveErrorSums* errorSums,
		const bool computeErrors)
	{
		// (ranks or chunk lists without fluid particles still contribute zero error sums)
		const uint32_t N_threads = SolverThreadCount(chunkIdxs, N_chunkIdxs, N_F);
		if (N_threads == 0)
		{
			if (computeErrors) { GPU::MemsetZero(errorSums, 1, stream); }
			return;
		}

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = PressureSolveErrorPartialCount(N_threads);

		PrepareSMWaveLaunch(chunkIdxs, stream);
		K_PressureRelaxedJacobiSolver<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR,
			xAccPressF, yAccPressF, zAccPressF, xAccPressR, yAccPressR, zAccPressR,
			sourceTermF, diagElemF, psiB, psiR,
			nbrChunkBlockCountFF, nbrCountFB, nbrCountFR,
			nbrChunkOffsetsFF, nbrChunkOffsetsFB, nbrChunkOffsetsFR,
			nbrChunkBaseIdxFF, nbrChunkBaseIdxFB, nbrChunkBaseIdxFR,
			nbrChunkBaseIdx2FF,
			nbrChunkFormatFF, nbrChunkFormatFB, nbrChunkFormatFR,
			nbrListDelta16FF, nbrListDelta16FB, nbrListDelta16FR,
			nbrListAbs32FF, nbrListAbs32FB, nbrListAbs32FR, N_F, chunkIdxs, N_chunkIdxs, pressureF, partialErrorSums, computeErrors);
		GPU::CheckLastKernel("K_PressureRelaxedJacobiSolver()");

		if (!computeErrors) { return; }

		// reduce the block partials on device and leave only the final sums for the host
		K_FinalizePressureSolveErrorSums<<<1, N_BLOCK_SIZE, 0, stream>>>(
			partialErrorSums, N_GRID_SIZE, errorSums);
		GPU::CheckLastKernel("K_FinalizePressureSolveErrorSums()");
	}

	void Launch_Integration(
		const float* xVelPredF, const float* yVelPredF, const float* zVelPredF,
		const float* xAccPressF, const float* yAccPressF, const float* zAccPressF,
		const uint32_t N_F, const uint32_t N_B,
		cudaStream_t stream,
		// destinations
		float* xPosF, float* yPosF, float* zPosF,
		float* xVelF, float* yVelF, float* zVelF)
	{
		if (N_F == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_Integration<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xVelPredF, yVelPredF, zVelPredF, xAccPressF, yAccPressF, zAccPressF,
			N_F, xPosF, yPosF, zPosF, xVelF, yVelF, zVelF);
		GPU::CheckLastKernel("K_Integration()");
	}

} // namespace GPU
