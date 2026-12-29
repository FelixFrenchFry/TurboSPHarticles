// snapshot_kernels.cu

// external
#include <cuda_runtime.h>
#include <cmath>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>

// internal
#include "source/base/host_device.h"
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/gpu_cuda/gpu_utils.h"
#include "common.cuh"
#include "snapshot_kernels.cuh"



namespace GPU
{
	namespace
	{
		__global__
		void K_PackFluidVisualSamples(
			const float* __restrict__ xPos,
			const float* __restrict__ yPos,
			const float* __restrict__ zPos,
			const float* __restrict__ xVel,
			const float* __restrict__ yVel,
			const float* __restrict__ zVel,
			const float* __restrict__ density,
			const float* __restrict__ pressure,
			const Base::ColorCodingMode scalarMode,
			const uint32_t N,
			Sync::VisualParticleSample* __restrict__ dst)
		{
			const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
			if (i >= N) { return; }

			// compute scalar value used for fluid color coding
			float scalar = 0.0f;
			switch (scalarMode)
			{
			case Base::ColorCodingMode::VelocityMag:
				{
					const float vx = xVel[i];
					const float vy = yVel[i];
					const float vz = zVel[i];
					scalar = sqrtf(vx * vx + vy * vy + vz * vz);
					break;
				}
			case Base::ColorCodingMode::Density:
				scalar = density[i];
				break;
			case Base::ColorCodingMode::Pressure:
				scalar = pressure[i];
				break;
			case Base::ColorCodingMode::None:
			default:
				break;
			}

			// pack fluid particle into visual sample
			dst[i] = Sync::VisualParticleSample{ xPos[i], yPos[i], zPos[i], scalar };
		}

		__global__
		void K_PackRigidVisualSamples(
			const float* __restrict__ xPos,
			const float* __restrict__ yPos,
			const float* __restrict__ zPos,
			const float* __restrict__ volume,
			const uint32_t N,
			Sync::VisualParticleSample* __restrict__ dst)
		{
			const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
			if (i >= N) { return; }

			// pack rigid particle into visual sample
			dst[i] = Sync::VisualParticleSample{ xPos[i], yPos[i], zPos[i], volume[i] };
		}

		// reads the k-th fluid neighbor of one particle from its compressed SELL32 chunk
		struct FluidNbrIdxReader
		{
			uint32_t lane;
			uint64_t chunkBase;
			uint32_t chunkBaseIdx;
			uint32_t chunkBaseIdx2;
			uint8_t chunkFormat;
			const uint16_t* nbrListDelta16;
			const uint32_t* nbrListAbs32;

			__host__ __device__ uint32_t operator()(const uint32_t k) const
			{
				const uint64_t entryIdx = chunkBase + SellEntryIdx(k, lane);
				if (chunkFormat == static_cast<uint8_t>(NbrChunkFormat::Delta16x2))
				{
					// the top bit selects the second base index
					const uint32_t delta = nbrListDelta16[entryIdx];
					return ((delta & 0x8000u) ? chunkBaseIdx2 : chunkBaseIdx) + (delta & 0x7fffu);
				}
				return nbrListAbs32[entryIdx];
			}
		};

		__global__
		void K_FillFluidParticleNearSurfaceFlags(
			const float* __restrict__ xPosF,
			const float* __restrict__ yPosF,
			const float* __restrict__ zPosF,
			const uint16_t* __restrict__ nbrCountFF,
			const uint16_t* __restrict__ nbrCountFB,
			const uint16_t* __restrict__ nbrCountFR,
			const uint64_t* __restrict__ nbrChunkOffsetsFF,
			const uint32_t* __restrict__ nbrChunkBaseIdxFF,
			const uint32_t* __restrict__ nbrChunkBaseIdx2FF,
			const uint8_t* __restrict__ nbrChunkFormatFF,
			const uint16_t* __restrict__ nbrListDelta16FF,
			const uint32_t* __restrict__ nbrListAbs32FF,
			const uint32_t nbrCountThreshold,
			const uint32_t N_F,
			// destinations
			uint8_t* __restrict__ nearSurfaceFlags)
		{
			const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
			if (i >= N_F) { return; }

			const uint32_t chunk = i / N_SELL_WIDTH;
			const uint8_t formatFF = nbrChunkFormatFF[chunk];
			const uint32_t baseIdx2FF = (formatFF == static_cast<uint8_t>(NbrChunkFormat::Delta16x2))
				? nbrChunkBaseIdx2FF[chunk] : 0u;
			const FluidNbrIdxReader nbrIdxFF{
				i % N_SELL_WIDTH, nbrChunkOffsetsFF[chunk],
				nbrChunkBaseIdxFF[chunk], baseIdx2FF, formatFF,
				nbrListDelta16FF, nbrListAbs32FF };
			nearSurfaceFlags[i] = static_cast<uint8_t>(Sim::IsNearSurfaceFluidParticle(
				i, nbrCountFF[i], nbrCountFB[i], nbrCountFR[i], nbrCountThreshold,
				xPosF, yPosF, zPosF, nbrIdxFF));
		}

		// each packed particle checks itself and its fluid neighbors for a near-surface particle
		// (distributed halo particles carry near-surface flags, but no neighbor lists to mark from)
		__global__
		void K_ClassifyExportSurfaceParticles(
			const float* __restrict__ xPosF,
			const float* __restrict__ yPosF,
			const float* __restrict__ zPosF,
			const uint16_t* __restrict__ nbrCountFF,
			const uint64_t* __restrict__ nbrChunkOffsetsFF,
			const uint32_t* __restrict__ nbrChunkBaseIdxFF,
			const uint32_t* __restrict__ nbrChunkBaseIdx2FF,
			const uint8_t* __restrict__ nbrChunkFormatFF,
			const uint16_t* __restrict__ nbrListDelta16FF,
			const uint32_t* __restrict__ nbrListAbs32FF,
			const uint8_t* __restrict__ nearSurfaceFlags,
			const float wideningRadiusSqu,
			const uint32_t N_packF,
			// destinations
			uint8_t* __restrict__ surfaceFlags)
		{
			const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
			if (i >= N_packF) { return; }

			const uint32_t chunk = i / N_SELL_WIDTH;
			const uint8_t formatFF = nbrChunkFormatFF[chunk];
			const uint32_t baseIdx2FF = (formatFF == static_cast<uint8_t>(NbrChunkFormat::Delta16x2))
				? nbrChunkBaseIdx2FF[chunk] : 0u;
			const FluidNbrIdxReader nbrIdxFF{
				i % N_SELL_WIDTH, nbrChunkOffsetsFF[chunk],
				nbrChunkBaseIdxFF[chunk], baseIdx2FF, formatFF,
				nbrListDelta16FF, nbrListAbs32FF };
			surfaceFlags[i] = static_cast<uint8_t>(Sim::IsExportSurfaceFluidParticle(
				i, nbrCountFF[i], nearSurfaceFlags, wideningRadiusSqu,
				xPosF, yPosF, zPosF, nbrIdxFF));
		}

		struct IsSurfaceParticle
		{
			__host__ __device__ bool operator()(const uint8_t surfaceFlag) const { return surfaceFlag != 0u; }
		};

		struct VelocityMagnitude
		{
			__host__ __device__ float operator()(const thrust::tuple<float, float, float>& vel) const
			{
				const float vx = thrust::get<0>(vel);
				const float vy = thrust::get<1>(vel);
				const float vz = thrust::get<2>(vel);
				return Base::Sqrt(vx * vx + vy * vy + vz * vz);
			}
		};

	} // namespace anonymous

	void Launch_PackVisualSnapshotCUDA(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const float* densityF, const float* pressureF,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* volR,
		const Base::ColorCodingMode scalarMode,
		const uint32_t N_F, const uint32_t N_R,
		cudaStream_t stream,
		// destinations
		Sync::VisualParticleSample* dstF,
		Sync::VisualParticleSample* dstR)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;

		// pack fluid particles into visual samples
		if (N_F > 0)
		{
			const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
			K_PackFluidVisualSamples<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				xPosF, yPosF, zPosF, xVelF, yVelF, zVelF, densityF, pressureF,
				scalarMode, N_F, dstF);
			GPU::CheckLastKernel("K_PackFluidVisualSamples()");
		}

		// pack rigid particles into visual samples
		if (N_R > 0)
		{
			const uint32_t N_GRID_SIZE = (N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
			K_PackRigidVisualSamples<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				xPosR, yPosR, zPosR, volR, N_R, dstR);
			GPU::CheckLastKernel("K_PackRigidVisualSamples()");
		}
	}

	void Launch_FillFluidParticleNearSurfaceFlags(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint16_t* nbrCountFF, const uint16_t* nbrCountFB, const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint32_t* nbrChunkBaseIdxFF, const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint16_t* nbrListDelta16FF, const uint32_t* nbrListAbs32FF,
		const uint32_t nbrCountThreshold,
		const uint32_t N_F,
		cudaStream_t stream,
		// destinations
		uint8_t* nearSurfaceFlags)
	{
		if (N_F == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_FillFluidParticleNearSurfaceFlags<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, nbrCountFF, nbrCountFB, nbrCountFR,
			nbrChunkOffsetsFF, nbrChunkBaseIdxFF, nbrChunkBaseIdx2FF, nbrChunkFormatFF,
			nbrListDelta16FF, nbrListAbs32FF, nbrCountThreshold, N_F, nearSurfaceFlags);
		GPU::CheckLastKernel("K_FillFluidParticleNearSurfaceFlags()");
	}

	void Launch_ClassifyExportSurfaceParticles(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint16_t* nbrCountFF,
		const uint64_t* nbrChunkOffsetsFF,
		const uint32_t* nbrChunkBaseIdxFF, const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint16_t* nbrListDelta16FF, const uint32_t* nbrListAbs32FF,
		const uint8_t* nearSurfaceFlags,
		const float wideningRadiusSqu,
		const uint32_t N_packF,
		cudaStream_t stream,
		// destinations
		uint8_t* surfaceFlags)
	{
		if (N_packF == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_packF + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_ClassifyExportSurfaceParticles<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, nbrCountFF,
			nbrChunkOffsetsFF, nbrChunkBaseIdxFF, nbrChunkBaseIdx2FF, nbrChunkFormatFF,
			nbrListDelta16FF, nbrListAbs32FF, nearSurfaceFlags, wideningRadiusSqu, N_packF, surfaceFlags);
		GPU::CheckLastKernel("K_ClassifyExportSurfaceParticles()");
	}

	void Launch_PackExportFluidParticles(
		const uint8_t* surfaceFlags,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const uint32_t N_packF,
		cudaStream_t stream,
		// destinations
		float* xPosPackedF, float* yPosPackedF, float* zPosPackedF, float* velMagPackedF,
		uint32_t& N_surface)
	{
		N_surface = 0;
		if (N_packF == 0) { return; }

		const auto beginVelMag = thrust::make_transform_iterator(
			thrust::make_zip_iterator(thrust::make_tuple(xVelF, yVelF, zVelF)), VelocityMagnitude{});
		const auto beginSrc = thrust::make_zip_iterator(thrust::make_tuple(xPosF, yPosF, zPosF, beginVelMag));
		const auto beginDst = thrust::make_zip_iterator(thrust::make_tuple(xPosPackedF, yPosPackedF, zPosPackedF, velMagPackedF));
		N_surface = static_cast<uint32_t>(thrust::copy_if(
			thrust::cuda::par.on(stream),
			beginSrc, beginSrc + N_packF, surfaceFlags, beginDst, IsSurfaceParticle{}) - beginDst);
	}

} // namespace GPU
