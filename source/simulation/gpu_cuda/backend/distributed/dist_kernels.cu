// dist_kernels.cu

// external
#include <stdexcept>
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/tuple.h>

// internal
#include "source/simulation/distributed/domain_decomp_host_device.h"
#include "source/simulation/distributed/layouts/sfc_hilbert_cells.h"
#include "source/simulation/gpu_cuda/backend/common.cuh"
#include "source/simulation/gpu_cuda/gpu_utils.h"
#include "dist_kernels.cuh"



namespace GPU
{
	// (moves read only the old tail above the retained prefix and write only holes inside it)
	__global__
	void K_CompactFluidParticles(
		const Sync::ParticleCompactionMove* __restrict__ compactionMoves,
		const uint32_t N_moves,
		// destinations (compacted in place)
		uint64_t* __restrict__ idF,
		float* __restrict__ xPosF,
		float* __restrict__ yPosF,
		float* __restrict__ zPosF,
		float* __restrict__ xVelF,
		float* __restrict__ yVelF,
		float* __restrict__ zVelF,
		float* __restrict__ xVelPredF,
		float* __restrict__ yVelPredF,
		float* __restrict__ zVelPredF,
		float* __restrict__ xAccPressF,
		float* __restrict__ yAccPressF,
		float* __restrict__ zAccPressF,
		float* __restrict__ sourceTermF,
		float* __restrict__ diagElemF,
		float* __restrict__ pressureF,
		float* __restrict__ densityF)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_moves) { return; }

		const uint32_t oldLocalIdx = compactionMoves[i].oldLocalIdx;
		const uint32_t newLocalIdx = compactionMoves[i].newLocalIdx;

		idF[newLocalIdx] = idF[oldLocalIdx];
		xPosF[newLocalIdx] = xPosF[oldLocalIdx];
		yPosF[newLocalIdx] = yPosF[oldLocalIdx];
		zPosF[newLocalIdx] = zPosF[oldLocalIdx];
		xVelF[newLocalIdx] = xVelF[oldLocalIdx];
		yVelF[newLocalIdx] = yVelF[oldLocalIdx];
		zVelF[newLocalIdx] = zVelF[oldLocalIdx];
		xVelPredF[newLocalIdx] = xVelPredF[oldLocalIdx];
		yVelPredF[newLocalIdx] = yVelPredF[oldLocalIdx];
		zVelPredF[newLocalIdx] = zVelPredF[oldLocalIdx];
		xAccPressF[newLocalIdx] = xAccPressF[oldLocalIdx];
		yAccPressF[newLocalIdx] = yAccPressF[oldLocalIdx];
		zAccPressF[newLocalIdx] = zAccPressF[oldLocalIdx];
		sourceTermF[newLocalIdx] = sourceTermF[oldLocalIdx];
		diagElemF[newLocalIdx] = diagElemF[oldLocalIdx];
		pressureF[newLocalIdx] = pressureF[oldLocalIdx];
		densityF[newLocalIdx] = densityF[oldLocalIdx];
	}

	__global__
	void K_CompactBoundaryParticles(
		const Sync::ParticleCompactionMove* __restrict__ compactionMoves,
		const uint32_t N_moves,
		// destinations (compacted in place)
		uint64_t* __restrict__ idB,
		float* __restrict__ xPosB,
		float* __restrict__ yPosB,
		float* __restrict__ zPosB,
		float* __restrict__ volB,
		float* __restrict__ psiB)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_moves) { return; }

		const uint32_t oldLocalIdx = compactionMoves[i].oldLocalIdx;
		const uint32_t newLocalIdx = compactionMoves[i].newLocalIdx;

		idB[newLocalIdx] = idB[oldLocalIdx];
		xPosB[newLocalIdx] = xPosB[oldLocalIdx];
		yPosB[newLocalIdx] = yPosB[oldLocalIdx];
		zPosB[newLocalIdx] = zPosB[oldLocalIdx];
		volB[newLocalIdx] = volB[oldLocalIdx];
		psiB[newLocalIdx] = psiB[oldLocalIdx];
	}

	__global__
	void K_CompactRigidParticles(
		const Sync::ParticleCompactionMove* __restrict__ compactionMoves,
		const uint32_t N_moves,
		// destinations (compacted in place)
		uint64_t* __restrict__ idR,
		uint32_t* __restrict__ bodyIdR,
		float* __restrict__ xPosRelR,
		float* __restrict__ yPosRelR,
		float* __restrict__ zPosRelR,
		float* __restrict__ volR,
		float* __restrict__ psiR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_moves) { return; }

		const uint32_t oldLocalIdx = compactionMoves[i].oldLocalIdx;
		const uint32_t newLocalIdx = compactionMoves[i].newLocalIdx;

		idR[newLocalIdx] = idR[oldLocalIdx];
		bodyIdR[newLocalIdx] = bodyIdR[oldLocalIdx];
		xPosRelR[newLocalIdx] = xPosRelR[oldLocalIdx];
		yPosRelR[newLocalIdx] = yPosRelR[oldLocalIdx];
		zPosRelR[newLocalIdx] = zPosRelR[oldLocalIdx];
		volR[newLocalIdx] = volR[oldLocalIdx];
		psiR[newLocalIdx] = psiR[oldLocalIdx];
	}

	__global__
	void K_InvertFluidParticleReOrder(
		const uint32_t* __restrict__ oldLocalIdx_FromNewLocalIdx,
		const uint32_t N_F,
		// destinations
		uint32_t* __restrict__ newLocalIdx_FromOldLocalIdx)
	{
		const uint32_t newLocalIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (newLocalIdx >= N_F) { return; }

		newLocalIdx_FromOldLocalIdx[oldLocalIdx_FromNewLocalIdx[newLocalIdx]] = newLocalIdx;
	}

	__global__
	void K_RemapFluidParticleLocalIdxs(
		const uint32_t* __restrict__ newLocalIdx_FromOldLocalIdx,
		const uint32_t N_localIdxs,
		// destinations (remapped in place)
		uint32_t* __restrict__ localIdxs)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_localIdxs) { return; }

		localIdxs[i] = newLocalIdx_FromOldLocalIdx[localIdxs[i]];
	}

	// fields are interleaved per particle, so every peer slice stays one contiguous range
	__global__
	void K_PackFluidSyncPayload(
		const uint32_t* __restrict__ sendLocalIdxs,
		const uint32_t N_sendLocalIdxs,
		const float* __restrict__ field0, const float* __restrict__ field1, const float* __restrict__ field2,
		const uint32_t N_fields,
		// destinations
		float* __restrict__ sendPayload)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_sendLocalIdxs) { return; }

		const uint32_t localIdx = sendLocalIdxs[i];
		const uint64_t payloadIdx = static_cast<uint64_t>(N_fields) * i;
		sendPayload[payloadIdx] = field0[localIdx];
		if (N_fields > 1u) { sendPayload[payloadIdx + 1] = field1[localIdx]; }
		if (N_fields > 2u) { sendPayload[payloadIdx + 2] = field2[localIdx]; }
	}

	// every halo slot is owned by exactly one peer, so the writes are disjoint
	__global__
	void K_UnpackFluidSyncPayload(
		const uint32_t* __restrict__ recvLocalIdxs,
		const uint32_t N_recvLocalIdxs,
		const float* __restrict__ recvPayload,
		const uint32_t N_fields,
		// destinations
		float* __restrict__ field0, float* __restrict__ field1, float* __restrict__ field2)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_recvLocalIdxs) { return; }

		const uint32_t localIdx = recvLocalIdxs[i];
		const uint64_t payloadIdx = static_cast<uint64_t>(N_fields) * i;
		field0[localIdx] = recvPayload[payloadIdx];
		if (N_fields > 1u) { field1[localIdx] = recvPayload[payloadIdx + 1]; }
		if (N_fields > 2u) { field2[localIdx] = recvPayload[payloadIdx + 2]; }
	}

	__global__
	void K_MarkFluidParticleChunks(
		const uint32_t* __restrict__ localIdxs,
		const uint32_t N_localIdxs,
		// destinations
		uint8_t* __restrict__ chunkFlags)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_localIdxs) { return; }

		chunkFlags[localIdxs[i] / N_CHUNK_WIDTH] = 1u;
	}

	__global__
	void K_MarkFluidParticlesAndChunks(
		const uint32_t* __restrict__ localIdxs,
		const uint32_t N_localIdxs,
		// destinations
		uint8_t* __restrict__ particleFlags,
		uint8_t* __restrict__ chunkFlags)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_localIdxs) { return; }

		const uint32_t localIdx = localIdxs[i];
		particleFlags[localIdx] = 1u;
		chunkFlags[localIdx / N_CHUNK_WIDTH] = 1u;
	}

	struct IsMarkedChunk
	{
		__host__ __device__ bool operator()(const uint8_t chunkFlag) const { return chunkFlag != 0u; }
	};

	struct IsUnmarkedChunk
	{
		__host__ __device__ bool operator()(const uint8_t chunkFlag) const { return chunkFlag == 0u; }
	};

	// ------------------------------------------------------------------------------------------------
	// --- [ domain decomp lookups ] ------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	// owner lookups, SFC key math, profile bins shared with the host live in domain_decomp_host_device.h

	// mirrors SfcCellOwnerRank
	__device__ __forceinline__
	int SfcCellOwnerRank(
		const DomainDecompLookupDevice& domainDecomp,
		const uint32_t cellX, const uint32_t cellY, const uint32_t cellZ)
	{
		return Dist::SfcOwnerOfKey(
			domainDecomp.sfcFirstKey_ByRank, domainDecomp.N_ranks,
			Dist::SfcHilbertKey(cellX, cellY, cellZ, domainDecomp.sfcKeyBits));
	}

	// mirrors SfcOwnerRank
	__device__
	int SfcOwnerRank(const DomainDecompLookupDevice& domainDecomp, const float x, const float y, const float z)
	{
		if (!isfinite(x) || !isfinite(y) || !isfinite(z)) { return -1; }

		return SfcCellOwnerRank(domainDecomp,
			Dist::SfcCellCoordinate(x,
				domainDecomp.sfcOrigin[0], domainDecomp.sfcCellLengthInv, domainDecomp.N_sfcCells_ByAxis[0]),
			Dist::SfcCellCoordinate(y,
				domainDecomp.sfcOrigin[1], domainDecomp.sfcCellLengthInv, domainDecomp.N_sfcCells_ByAxis[1]),
			Dist::SfcCellCoordinate(z,
				domainDecomp.sfcOrigin[2], domainDecomp.sfcCellLengthInv, domainDecomp.N_sfcCells_ByAxis[2]));
	}

	// mirrors SfcBoxCells
	__device__ __forceinline__
	void SfcBoxCells(
		const DomainDecompLookupDevice& domainDecomp,
		const float x, const float y, const float z,
		const float radius,
		uint32_t lowerCells[3],
		uint32_t upperCells[3])
	{
		const float position[3] = { x, y, z };
		for (int axis = 0; axis < 3; axis++)
		{
			lowerCells[axis] = Dist::SfcCellCoordinate(position[axis] - radius,
				domainDecomp.sfcOrigin[axis], domainDecomp.sfcCellLengthInv, domainDecomp.N_sfcCells_ByAxis[axis]);
			upperCells[axis] = Dist::SfcCellCoordinate(position[axis] + radius,
				domainDecomp.sfcOrigin[axis], domainDecomp.sfcCellLengthInv, domainDecomp.N_sfcCells_ByAxis[axis]);
		}
	}

	// mirrors SfcNearRanks
	__device__
	uint32_t SfcNearRanks(
		const DomainDecompLookupDevice& domainDecomp,
		const float x, const float y, const float z,
		const int ownerRank,
		const float singleHaloRadius,
		int nearRanks[Dist::SFC_HILBERT_MAX_NEAR_RANKS],
		bool isSingleNear[Dist::SFC_HILBERT_MAX_NEAR_RANKS])
	{
		uint32_t lower[3];
		uint32_t upper[3];
		uint32_t singleLower[3];
		uint32_t singleUpper[3];
		SfcBoxCells(domainDecomp, x, y, z, domainDecomp.sfcStoredHaloRadius, lower, upper);
		SfcBoxCells(domainDecomp, x, y, z, singleHaloRadius, singleLower, singleUpper);

		uint32_t N_near = 0;
		for (uint32_t cellX = lower[0]; cellX <= upper[0]; cellX++)
		{
			for (uint32_t cellY = lower[1]; cellY <= upper[1]; cellY++)
			{
				for (uint32_t cellZ = lower[2]; cellZ <= upper[2]; cellZ++)
				{
					const int rank = SfcCellOwnerRank(domainDecomp, cellX, cellY, cellZ);
					if (rank == ownerRank) { continue; }

					const bool isSingle =
						cellX >= singleLower[0] && cellX <= singleUpper[0] &&
						cellY >= singleLower[1] && cellY <= singleUpper[1] &&
						cellZ >= singleLower[2] && cellZ <= singleUpper[2];
					uint32_t nearIdx = 0;
					while (nearIdx != N_near && nearRanks[nearIdx] != rank) { nearIdx++; }
					if (nearIdx == N_near)
					{
						nearRanks[N_near] = rank;
						isSingleNear[N_near] = isSingle;
						N_near++;
					}
					else
					{
						isSingleNear[nearIdx] = isSingleNear[nearIdx] || isSingle;
					}
				}
			}
		}
		return N_near;
	}

	// mirrors SfcTouchesRank
	__device__
	bool SfcTouchesRank(
		const DomainDecompLookupDevice& domainDecomp,
		const float x, const float y, const float z,
		const float radius,
		const int rank)
	{
		uint32_t lower[3];
		uint32_t upper[3];
		SfcBoxCells(domainDecomp, x, y, z, radius, lower, upper);
		for (uint32_t cellX = lower[0]; cellX <= upper[0]; cellX++)
		{
			for (uint32_t cellY = lower[1]; cellY <= upper[1]; cellY++)
			{
				for (uint32_t cellZ = lower[2]; cellZ <= upper[2]; cellZ++)
				{
					if (SfcCellOwnerRank(domainDecomp, cellX, cellY, cellZ) == rank) { return true; }
				}
			}
		}
		return false;
	}

	__device__
	int DomainDecompOwnerRank(const DomainDecompLookupDevice& domainDecomp, const float x, const float y, const float z)
	{
		switch (domainDecomp.method)
		{
		case Base::DomainDecompMethod::AABB_Slabs:
			return Dist::SlabOwnerRank(
				domainDecomp.splitPositions, domainDecomp.N_splitPositions,
				Dist::AxisCoordinate(x, y, z, domainDecomp.splitAxis));
		case Base::DomainDecompMethod::AABB_Orb:
			if (domainDecomp.N_ranks == 0) { return -1; }
			return Dist::OrbOwnerRank(domainDecomp.orbNodes, x, y, z);
		case Base::DomainDecompMethod::SFC_Hilbert:
			return SfcOwnerRank(domainDecomp, x, y, z);
		}
		return -1;
	}

	// mirrors AABB::Contains on bounds stored as 6 floats
	__device__ __forceinline__
	bool BoundsContain(const float* bounds, const float x, const float y, const float z)
	{
		return x >= bounds[0] && x <= bounds[3]
			&& y >= bounds[1] && y <= bounds[4]
			&& z >= bounds[2] && z <= bounds[5];
	}

	// mirrors AABB::ContainsStrictly on bounds stored as 6 floats
	__device__ __forceinline__
	bool BoundsContainStrictly(const float* bounds, const float x, const float y, const float z)
	{
		return x > bounds[0] && x < bounds[3]
			&& y > bounds[1] && y < bounds[4]
			&& z > bounds[2] && z < bounds[5];
	}

	// mirrors AABB::ContainsHalfOpen on bounds stored as 6 floats
	__device__ __forceinline__
	bool BoundsContainHalfOpen(const float* bounds, const float x, const float y, const float z)
	{
		return x >= bounds[0] && x < bounds[3]
			&& y >= bounds[1] && y < bounds[4]
			&& z >= bounds[2] && z < bounds[5];
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ particle routing ] -----------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	__global__
	void K_ClassifyOwnedParticleRoutes(
		const DomainDecompLookupDevice domainDecomp,
		const float* __restrict__ xPos,
		const float* __restrict__ yPos,
		const float* __restrict__ zPos,
		const uint32_t N_owned,
		const int rank,
		const float ownedMinX, const float ownedMinY, const float ownedMinZ,
		const float ownedMaxX, const float ownedMaxY, const float ownedMaxZ,
		const float innerMinX, const float innerMinY, const float innerMinZ,
		const float innerMaxX, const float innerMaxY, const float innerMaxZ,
		// destinations
		int* __restrict__ ownerRank_ByOwnedIdx,
		uint32_t* __restrict__ haloDstCount_ByOwnedIdx)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_owned) { return; }

		const float x = xPos[i];
		const float y = yPos[i];
		const float z = zPos[i];

		// particles strictly inside the inner box stay on this rank without halo destinations
		const float innerBounds[6] = { innerMinX, innerMinY, innerMinZ, innerMaxX, innerMaxY, innerMaxZ };
		if (BoundsContainStrictly(innerBounds, x, y, z))
		{
			ownerRank_ByOwnedIdx[i] = rank;
			haloDstCount_ByOwnedIdx[i] = 0;
			return;
		}

		// particles inside the own box keep this rank without an owner lookup
		const float ownedBounds[6] = { ownedMinX, ownedMinY, ownedMinZ, ownedMaxX, ownedMaxY, ownedMaxZ };
		int ownerRank = BoundsContainHalfOpen(ownedBounds, x, y, z)
			? rank
			: DomainDecompOwnerRank(domainDecomp, x, y, z);
		uint32_t N_haloDsts = 0;
		if (ownerRank >= 0 && ownerRank < domainDecomp.N_ranks &&
			domainDecomp.method == Base::DomainDecompMethod::SFC_Hilbert)
		{
			// cell regions replace the halo boxes
			int nearRanks[Dist::SFC_HILBERT_MAX_NEAR_RANKS];
			bool isSingleNear[Dist::SFC_HILBERT_MAX_NEAR_RANKS];
			N_haloDsts = SfcNearRanks(
				domainDecomp, x, y, z, ownerRank, domainDecomp.sfcStoredHaloRadius, nearRanks, isSingleNear);
		}
		else if (ownerRank >= 0 && ownerRank < domainDecomp.N_ranks)
		{
			// testing every neighbor halo of the owner directly, like the host routing
			const uint32_t neighborBegin = domainDecomp.neighborRankOffsets_ByRank[ownerRank];
			const uint32_t neighborEnd = domainDecomp.neighborRankOffsets_ByRank[ownerRank + 1];
			for (uint32_t neighborIdx = neighborBegin; neighborIdx != neighborEnd; neighborIdx++)
			{
				const int haloRank = domainDecomp.neighborRanks[neighborIdx];
				if (BoundsContain(domainDecomp.haloExtentBounds_ByRank + 6 * haloRank, x, y, z))
				{
					N_haloDsts++;
				}
			}
		}
		else
		{
			ownerRank = -1;
		}

		ownerRank_ByOwnedIdx[i] = ownerRank;
		haloDstCount_ByOwnedIdx[i] = N_haloDsts;
	}

	// (the outer particle at outerIdx owns the halo route range ending at haloRouteEnd_ByOuterIdx[outerIdx])
	__global__
	void K_FillOwnedParticleHaloRoutes(
		const DomainDecompLookupDevice domainDecomp,
		const float* __restrict__ xPos,
		const float* __restrict__ yPos,
		const float* __restrict__ zPos,
		const int* __restrict__ ownerRank_ByOwnedIdx,
		const uint32_t* __restrict__ outerLocalIdxs,
		const uint32_t N_outer,
		const uint32_t* __restrict__ haloRouteEnd_ByOuterIdx,
		// destinations
		int* __restrict__ haloDstRanks,
		uint32_t* __restrict__ haloLocalIdxs)
	{
		const uint32_t outerIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (outerIdx >= N_outer) { return; }

		const uint32_t localIdx = outerLocalIdxs[outerIdx];
		const int ownerRank = ownerRank_ByOwnedIdx[localIdx];
		const float x = xPos[localIdx];
		const float y = yPos[localIdx];
		const float z = zPos[localIdx];

		// halo destinations in the neighbor order of the owner, like the host routing
		uint32_t routeIdx = outerIdx == 0 ? 0u : haloRouteEnd_ByOuterIdx[outerIdx - 1];
		if (domainDecomp.method == Base::DomainDecompMethod::SFC_Hilbert)
		{
			int nearRanks[Dist::SFC_HILBERT_MAX_NEAR_RANKS];
			bool isSingleNear[Dist::SFC_HILBERT_MAX_NEAR_RANKS];
			const uint32_t N_near = SfcNearRanks(
				domainDecomp, x, y, z, ownerRank, domainDecomp.sfcStoredHaloRadius, nearRanks, isSingleNear);
			for (uint32_t nearIdx = 0; nearIdx != N_near; nearIdx++)
			{
				haloDstRanks[routeIdx] = nearRanks[nearIdx];
				haloLocalIdxs[routeIdx] = localIdx;
				routeIdx++;
			}
			return;
		}
		const uint32_t neighborBegin = domainDecomp.neighborRankOffsets_ByRank[ownerRank];
		const uint32_t neighborEnd = domainDecomp.neighborRankOffsets_ByRank[ownerRank + 1];
		for (uint32_t neighborIdx = neighborBegin; neighborIdx != neighborEnd; neighborIdx++)
		{
			const int haloRank = domainDecomp.neighborRanks[neighborIdx];
			if (!BoundsContain(domainDecomp.haloExtentBounds_ByRank + 6 * haloRank, x, y, z)) { continue; }

			haloDstRanks[routeIdx] = haloRank;
			haloLocalIdxs[routeIdx] = localIdx;
			routeIdx++;
		}
	}

	// segment key of every route, departing to 2 * ownerRank, halos to 2 * dstRank + 1, local halos to 2 * N_ranks
	__global__
	void K_BuildRouteSegmentKeys(
		const uint32_t* __restrict__ departingLocalIdxs,
		const int* __restrict__ departingOwnerRanks,
		const uint32_t N_departing,
		const uint32_t* __restrict__ haloLocalIdxs,
		const int* __restrict__ haloDstRanks,
		const uint32_t N_haloRoutes,
		const int rank,
		const int N_ranks,
		// destinations
		uint32_t* __restrict__ segmentKeys,
		uint32_t* __restrict__ segmentLocalIdxs)
	{
		const uint32_t routeIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (routeIdx >= N_departing + N_haloRoutes) { return; }

		if (routeIdx < N_departing)
		{
			segmentKeys[routeIdx] = 2u * static_cast<uint32_t>(departingOwnerRanks[routeIdx]);
			segmentLocalIdxs[routeIdx] = departingLocalIdxs[routeIdx];
			return;
		}
		const uint32_t haloRouteIdx = routeIdx - N_departing;
		const int haloRank = haloDstRanks[haloRouteIdx];
		segmentKeys[routeIdx] = haloRank == rank
			? 2u * static_cast<uint32_t>(N_ranks)
			: 2u * static_cast<uint32_t>(haloRank) + 1u;
		segmentLocalIdxs[routeIdx] = haloLocalIdxs[haloRouteIdx];
	}

	// holes in order take the retained particles of the old tail from the top down, skipping its departing particles
	// (the holes lead the ascending departing local indices, the last hole writes the move count)
	__global__
	void K_BuildCompactionMoves(
		const uint32_t* __restrict__ departingLocalIdxs,
		const uint32_t N_departing,
		const uint32_t N_retained,
		const uint32_t N_oldOwned,
		// destinations
		Sync::ParticleCompactionMove* __restrict__ compactionMoves,
		uint32_t* __restrict__ N_compactionMoves)
	{
		const uint32_t departingIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (departingIdx >= N_departing) { return; }

		const bool isHole = departingLocalIdxs[departingIdx] < N_retained;
		if (departingIdx == 0 && !isHole) { *N_compactionMoves = 0; }
		if (!isHole) { return; }
		if (departingIdx + 1 == N_departing || departingLocalIdxs[departingIdx + 1] >= N_retained) { *N_compactionMoves = departingIdx + 1; }
		const uint32_t holeIdx = departingIdx;

		// departing tail particles above the retained particle of this hole, a run at the top of the list found by binary search
		// (departing index d is above it while departingLocalIdxs[d] + holeIdx >= N_retained + d)
		uint32_t N_departingAbove = 0;
		uint32_t N_departingAboveMax = N_departing - 1 - holeIdx;
		while (N_departingAbove < N_departingAboveMax)
		{
			const uint32_t mid = (N_departingAbove + N_departingAboveMax) / 2;
			const uint32_t candidateIdx = N_departing - 1 - mid;
			if (departingLocalIdxs[candidateIdx] + holeIdx >= N_retained + candidateIdx) { N_departingAbove = mid + 1; }
			else { N_departingAboveMax = mid; }
		}

		Sync::ParticleCompactionMove& move = compactionMoves[holeIdx];
		move.newLocalIdx = departingLocalIdxs[holeIdx];
		move.oldLocalIdx = N_oldOwned - 1 - holeIdx - N_departingAbove;
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ repartition profile ] --------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	__global__
	void K_AccumulateRepartitionProfile(
		const float* __restrict__ xPos,
		const float* __restrict__ yPos,
		const float* __restrict__ zPos,
		const uint32_t N,
		const Dist::ParticleWeightView weights,
		const float minX, const float minY, const float minZ,
		const float extentX, const float extentY, const float extentZ,
		const uint32_t binCountX, const uint32_t binCountY, const uint32_t binCountZ,
		const bool isPerAxisHistogram,
		const bool isCellGrid,
		const float cellLengthInv,
		const uint32_t N_cellsX, const uint32_t N_cellsY, const uint32_t N_cellsZ,
		const uint32_t cellBlockBits,
		// destinations
		unsigned long long* __restrict__ profileByUnit)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N) { return; }

		const uint32_t binX = isCellGrid
			? Dist::ProfileCellBinAtPosition(xPos[i], minX, cellLengthInv, N_cellsX, cellBlockBits)
			: Dist::ProfileBinAtPosition(xPos[i], minX, extentX, binCountX);
		const uint32_t binY = isCellGrid
			? Dist::ProfileCellBinAtPosition(yPos[i], minY, cellLengthInv, N_cellsY, cellBlockBits)
			: Dist::ProfileBinAtPosition(yPos[i], minY, extentY, binCountY);
		const uint32_t binZ = isCellGrid
			? Dist::ProfileCellBinAtPosition(zPos[i], minZ, cellLengthInv, N_cellsZ, cellBlockBits)
			: Dist::ProfileBinAtPosition(zPos[i], minZ, extentZ, binCountZ);
		const unsigned long long particleWeight = static_cast<unsigned long long>(weights.WeightOf(i));
		if (isPerAxisHistogram)
		{
			atomicAdd(&profileByUnit[binX], particleWeight);
			atomicAdd(&profileByUnit[static_cast<uint64_t>(binCountX) + binY], particleWeight);
			atomicAdd(&profileByUnit[static_cast<uint64_t>(binCountX) + binCountY + binZ], particleWeight);
			return;
		}
		atomicAdd(&profileByUnit[(static_cast<uint64_t>(binX) * binCountY + binY) * binCountZ + binZ], particleWeight);
	}

	__global__
	void K_AccumulateOrbLevelProfile(
		const float* __restrict__ xPos,
		const float* __restrict__ yPos,
		const float* __restrict__ zPos,
		const uint32_t N,
		const Dist::DomainDecompLookupOrbNode* __restrict__ nodes,
		const uint8_t* __restrict__ depth_ByNode,
		const uint32_t level,
		const int32_t* __restrict__ slot_ByNode,
		const float* __restrict__ binMin_BySlotAxis,
		const float* __restrict__ binWidthInv_BySlotAxis,
		const uint32_t N_binsPerAxis,
		const Dist::ParticleWeightView weights,
		// destinations
		unsigned long long* __restrict__ weightBySlotAxisBin)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N) { return; }

		const float coordinates[3] = { xPos[i], yPos[i], zPos[i] };
		const int nodeIdx = Dist::OrbLevelNodeAtPosition(
			nodes, depth_ByNode, level, coordinates[0], coordinates[1], coordinates[2]);
		if (nodeIdx < 0) { return; }
		const int32_t slot = slot_ByNode[nodeIdx];
		if (slot < 0) { return; }

		const unsigned long long particleWeight = static_cast<unsigned long long>(weights.WeightOf(i));
		for (uint32_t axis = 0; axis < 3; axis++)
		{
			const uint32_t slotAxis = 3u * static_cast<uint32_t>(slot) + axis;
			const uint32_t bin = Dist::OrbLevelBinAtCoordinate(
				coordinates[axis], binMin_BySlotAxis[slotAxis], binWidthInv_BySlotAxis[slotAxis], N_binsPerAxis);
			atomicAdd(&weightBySlotAxisBin[static_cast<uint64_t>(slotAxis) * N_binsPerAxis + bin], particleWeight);
		}
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ redistribution payloads ] ----------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	// segment of a buffer index, the last one beginning at or before it
	__device__ __forceinline__
	uint32_t PayloadSegmentIdxAt(const uint32_t* segmentBegins, const uint32_t N_segments, const uint32_t bufferIdx)
	{
		int first = 0;
		int count = static_cast<int>(N_segments);
		while (count > 0)
		{
			const int step = count / 2;
			if (segmentBegins[first + step] <= bufferIdx)
			{
				first += step + 1;
				count -= step + 1;
			}
			else
			{
				count = step;
			}
		}
		return static_cast<uint32_t>(first - 1);
	}

	__global__
	void K_PackFluidPayloadSegments(
		const uint32_t* __restrict__ localIdxs,
		const uint32_t N_localIdxs,
		const uint32_t* __restrict__ segmentBegins,
		const uint32_t N_segments,
		const uint64_t* __restrict__ idF,
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xVelF,
		const float* __restrict__ yVelF,
		const float* __restrict__ zVelF,
		const float* __restrict__ pressureF,
		// destinations
		uint64_t* __restrict__ ids,
		float* __restrict__ fieldValues)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_localIdxs) { return; }

		const uint32_t segmentIdx = PayloadSegmentIdxAt(segmentBegins, N_segments, i);
		const uint64_t segmentBegin = segmentBegins[segmentIdx];
		const uint64_t N = segmentBegins[segmentIdx + 1] - segmentBegin;
		const uint64_t bufferIdx = i - segmentBegin;
		float* const fields = fieldValues + Sim::N_FLUID_PAYLOAD_FIELDS * segmentBegin;

		const uint32_t localIdx = localIdxs[i];
		ids[i] = idF[localIdx];
		fields[0 * N + bufferIdx] = xPosF[localIdx];
		fields[1 * N + bufferIdx] = yPosF[localIdx];
		fields[2 * N + bufferIdx] = zPosF[localIdx];
		fields[3 * N + bufferIdx] = xVelF[localIdx];
		fields[4 * N + bufferIdx] = yVelF[localIdx];
		fields[5 * N + bufferIdx] = zVelF[localIdx];
		fields[6 * N + bufferIdx] = pressureF[localIdx];
	}

	__global__
	void K_AppendFluidPayloadSegment(
		const uint64_t* __restrict__ ids,
		const float* __restrict__ fieldValues,
		const uint64_t N,
		const uint32_t appendBegin,
		// destinations
		uint64_t* __restrict__ idF,
		float* __restrict__ xPosF,
		float* __restrict__ yPosF,
		float* __restrict__ zPosF,
		float* __restrict__ xVelF,
		float* __restrict__ yVelF,
		float* __restrict__ zVelF,
		float* __restrict__ pressureF)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N) { return; }

		const uint32_t localIdx = appendBegin + i;
		idF[localIdx] = ids[i];
		xPosF[localIdx] = fieldValues[0 * N + i];
		yPosF[localIdx] = fieldValues[1 * N + i];
		zPosF[localIdx] = fieldValues[2 * N + i];
		xVelF[localIdx] = fieldValues[3 * N + i];
		yVelF[localIdx] = fieldValues[4 * N + i];
		zVelF[localIdx] = fieldValues[5 * N + i];
		pressureF[localIdx] = fieldValues[6 * N + i];
	}

	__global__
	void K_PackBoundaryPayloadSegments(
		const uint32_t* __restrict__ localIdxs,
		const uint32_t N_localIdxs,
		const uint32_t* __restrict__ segmentBegins,
		const uint32_t N_segments,
		const uint64_t* __restrict__ idB,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ volB,
		const float* __restrict__ psiB,
		// destinations
		uint64_t* __restrict__ ids,
		float* __restrict__ fieldValues)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_localIdxs) { return; }

		const uint32_t segmentIdx = PayloadSegmentIdxAt(segmentBegins, N_segments, i);
		const uint64_t segmentBegin = segmentBegins[segmentIdx];
		const uint64_t N = segmentBegins[segmentIdx + 1] - segmentBegin;
		const uint64_t bufferIdx = i - segmentBegin;
		float* const fields = fieldValues + Sim::N_BOUNDARY_PAYLOAD_FIELDS * segmentBegin;

		const uint32_t localIdx = localIdxs[i];
		ids[i] = idB[localIdx];
		fields[0 * N + bufferIdx] = xPosB[localIdx];
		fields[1 * N + bufferIdx] = yPosB[localIdx];
		fields[2 * N + bufferIdx] = zPosB[localIdx];
		fields[3 * N + bufferIdx] = volB[localIdx];
		fields[4 * N + bufferIdx] = psiB[localIdx];
	}

	__global__
	void K_AppendBoundaryPayloadSegment(
		const uint64_t* __restrict__ ids,
		const float* __restrict__ fieldValues,
		const uint64_t N,
		const uint32_t appendBegin,
		// destinations
		uint64_t* __restrict__ idB,
		float* __restrict__ xPosB,
		float* __restrict__ yPosB,
		float* __restrict__ zPosB,
		float* __restrict__ volB,
		float* __restrict__ psiB)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N) { return; }

		const uint32_t localIdx = appendBegin + i;
		idB[localIdx] = ids[i];
		xPosB[localIdx] = fieldValues[0 * N + i];
		yPosB[localIdx] = fieldValues[1 * N + i];
		zPosB[localIdx] = fieldValues[2 * N + i];
		volB[localIdx] = fieldValues[3 * N + i];
		psiB[localIdx] = fieldValues[4 * N + i];
	}

	__global__
	void K_PackRigidPayloadSegments(
		const uint32_t* __restrict__ localIdxs,
		const uint32_t N_localIdxs,
		const uint32_t* __restrict__ segmentBegins,
		const uint32_t N_segments,
		const uint64_t* __restrict__ idR,
		const uint32_t* __restrict__ bodyIdR,
		const float* __restrict__ xPosRelR,
		const float* __restrict__ yPosRelR,
		const float* __restrict__ zPosRelR,
		const float* __restrict__ volR,
		const float* __restrict__ psiR,
		// destinations
		uint64_t* __restrict__ ids,
		float* __restrict__ fieldValues)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_localIdxs) { return; }

		const uint32_t segmentIdx = PayloadSegmentIdxAt(segmentBegins, N_segments, i);
		const uint64_t segmentBegin = segmentBegins[segmentIdx];
		const uint64_t N = segmentBegins[segmentIdx + 1] - segmentBegin;
		const uint64_t bufferIdx = i - segmentBegin;
		float* const fields = fieldValues + Sim::N_RIGID_PAYLOAD_FIELDS * segmentBegin;

		const uint32_t localIdx = localIdxs[i];
		ids[i] = idR[localIdx];
		fields[0 * N + bufferIdx] = __uint_as_float(bodyIdR[localIdx]);
		fields[1 * N + bufferIdx] = xPosRelR[localIdx];
		fields[2 * N + bufferIdx] = yPosRelR[localIdx];
		fields[3 * N + bufferIdx] = zPosRelR[localIdx];
		fields[4 * N + bufferIdx] = volR[localIdx];
		fields[5 * N + bufferIdx] = psiR[localIdx];
	}

	__global__
	void K_AppendRigidPayloadSegment(
		const uint64_t* __restrict__ ids,
		const float* __restrict__ fieldValues,
		const uint64_t N,
		const uint32_t appendBegin,
		// destinations
		uint64_t* __restrict__ idR,
		uint32_t* __restrict__ bodyIdR,
		float* __restrict__ xPosRelR,
		float* __restrict__ yPosRelR,
		float* __restrict__ zPosRelR,
		float* __restrict__ volR,
		float* __restrict__ psiR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N) { return; }

		const uint32_t localIdx = appendBegin + i;
		idR[localIdx] = ids[i];
		bodyIdR[localIdx] = __float_as_uint(fieldValues[0 * N + i]);
		xPosRelR[localIdx] = fieldValues[1 * N + i];
		yPosRelR[localIdx] = fieldValues[2 * N + i];
		zPosRelR[localIdx] = fieldValues[3 * N + i];
		volR[localIdx] = fieldValues[4 * N + i];
		psiR[localIdx] = fieldValues[5 * N + i];
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ solver sync lists ] ----------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	__global__
	void K_CountFluidSyncSendEntries(
		const FluidSolverSyncListDevice syncList,
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const uint32_t N_ownedF,
		// destinations
		uint32_t* __restrict__ sendEntryCount_ByOwnedIdx)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_ownedF) { return; }

		const float x = xPosF[i];
		const float y = yPosF[i];
		const float z = zPosF[i];

		uint32_t N_entries = 0;
		if (syncList.domainDecomp.method == Base::DomainDecompMethod::SFC_Hilbert)
		{
			// cell regions replace the send boxes
			// (destinations outside the peers are skipped)
			int nearRanks[Dist::SFC_HILBERT_MAX_NEAR_RANKS];
			bool isSingleNear[Dist::SFC_HILBERT_MAX_NEAR_RANKS];
			const uint32_t N_near = SfcNearRanks(
				syncList.domainDecomp, x, y, z, syncList.rank, syncList.singleHaloRadius, nearRanks, isSingleNear);
			for (uint32_t nearIdx = 0; nearIdx != N_near; nearIdx++)
			{
				if (syncList.peerIdx_ByRank[nearRanks[nearIdx]] < 0) { continue; }
				if (isSingleNear[nearIdx]) { N_entries++; }
				if (syncList.useDoubleHalo) { N_entries++; }
			}
			sendEntryCount_ByOwnedIdx[i] = N_entries;
			return;
		}
		for (uint32_t peerIdx = 0; peerIdx != syncList.N_peers; peerIdx++)
		{
			if (BoundsContain(syncList.sendSingleBounds_ByPeer + 6 * peerIdx, x, y, z)) { N_entries++; }
			if (syncList.useDoubleHalo &&
				BoundsContain(syncList.sendDoubleBounds_ByPeer + 6 * peerIdx, x, y, z)) { N_entries++; }
		}
		sendEntryCount_ByOwnedIdx[i] = N_entries;
	}

	// (the outer particle at outerIdx owns the entry range ending at entryEnd_ByOuterIdx[outerIdx])
	__global__
	void K_FillFluidSyncSendEntries(
		const FluidSolverSyncListDevice syncList,
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const uint64_t* __restrict__ idF,
		const uint32_t* __restrict__ outerLocalIdxs,
		const uint32_t N_outerF,
		const uint32_t* __restrict__ entryEnd_ByOuterIdx,
		// destinations
		uint32_t* __restrict__ entryBuckets,
		uint64_t* __restrict__ entryIds,
		uint32_t* __restrict__ entryLocalIdxs)
	{
		const uint32_t outerIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (outerIdx >= N_outerF) { return; }

		const uint32_t localIdx = outerLocalIdxs[outerIdx];
		const uint64_t particleId = idF[localIdx];
		const float x = xPosF[localIdx];
		const float y = yPosF[localIdx];
		const float z = zPosF[localIdx];

		uint32_t entryIdx = outerIdx == 0 ? 0u : entryEnd_ByOuterIdx[outerIdx - 1];
		if (syncList.domainDecomp.method == Base::DomainDecompMethod::SFC_Hilbert)
		{
			int nearRanks[Dist::SFC_HILBERT_MAX_NEAR_RANKS];
			bool isSingleNear[Dist::SFC_HILBERT_MAX_NEAR_RANKS];
			const uint32_t N_near = SfcNearRanks(
				syncList.domainDecomp, x, y, z, syncList.rank, syncList.singleHaloRadius, nearRanks, isSingleNear);
			for (uint32_t nearIdx = 0; nearIdx != N_near; nearIdx++)
			{
				const int peerIdx = syncList.peerIdx_ByRank[nearRanks[nearIdx]];
				if (peerIdx < 0) { continue; }

				if (isSingleNear[nearIdx])
				{
					entryBuckets[entryIdx] = static_cast<uint32_t>(peerIdx);
					entryIds[entryIdx] = particleId;
					entryLocalIdxs[entryIdx] = localIdx;
					entryIdx++;
				}
				if (syncList.useDoubleHalo)
				{
					entryBuckets[entryIdx] = syncList.N_peers + static_cast<uint32_t>(peerIdx);
					entryIds[entryIdx] = particleId;
					entryLocalIdxs[entryIdx] = localIdx;
					entryIdx++;
				}
			}
			return;
		}
		for (uint32_t peerIdx = 0; peerIdx != syncList.N_peers; peerIdx++)
		{
			if (BoundsContain(syncList.sendSingleBounds_ByPeer + 6 * peerIdx, x, y, z))
			{
				entryBuckets[entryIdx] = peerIdx;
				entryIds[entryIdx] = particleId;
				entryLocalIdxs[entryIdx] = localIdx;
				entryIdx++;
			}
			if (syncList.useDoubleHalo &&
				BoundsContain(syncList.sendDoubleBounds_ByPeer + 6 * peerIdx, x, y, z))
			{
				entryBuckets[entryIdx] = syncList.N_peers + peerIdx;
				entryIds[entryIdx] = particleId;
				entryLocalIdxs[entryIdx] = localIdx;
				entryIdx++;
			}
		}
	}

	// (single-halo entries are listed in both modes, double-halo entries cover every halo particle in DoubleHalo mode)
	__global__
	void K_CountFluidSyncRecvEntries(
		const FluidSolverSyncListDevice syncList,
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const uint32_t N_ownedF,
		const uint32_t N_haloF,
		// destinations
		uint32_t* __restrict__ recvEntryCount_ByHaloIdx,
		uint32_t* __restrict__ failFlags)
	{
		const uint32_t haloIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (haloIdx >= N_haloF) { return; }

		const uint32_t localIdx = N_ownedF + haloIdx;
		const float x = xPosF[localIdx];
		const float y = yPosF[localIdx];
		const float z = zPosF[localIdx];

		const int ownerRank = DomainDecompOwnerRank(syncList.domainDecomp, x, y, z);
		const int peerIdx = (ownerRank >= 0 && static_cast<uint32_t>(ownerRank) < syncList.N_peerIdx_ByRank)
			? syncList.peerIdx_ByRank[ownerRank] : -1;
		const bool isSingleHalo = syncList.domainDecomp.method == Base::DomainDecompMethod::SFC_Hilbert
			? SfcTouchesRank(syncList.domainDecomp, x, y, z, syncList.singleHaloRadius, syncList.rank)
			: BoundsContain(syncList.recvSingleBounds, x, y, z);
		uint32_t N_entries = 0;
		if (peerIdx < 0)
		{
			atomicOr(failFlags, FLUID_SYNC_FAIL_NOT_NEIGHBOR);
		}
		else if (isSingleHalo)
		{
			N_entries = syncList.useDoubleHalo ? 2u : 1u;
		}
		else if (syncList.useDoubleHalo)
		{
			N_entries = 1u;
		}
		else
		{
			atomicOr(failFlags, FLUID_SYNC_FAIL_OUTSIDE_SINGLE_HALO);
		}
		recvEntryCount_ByHaloIdx[haloIdx] = N_entries;
	}

	__global__
	void K_FillFluidSyncRecvEntries(
		const FluidSolverSyncListDevice syncList,
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const uint64_t* __restrict__ idF,
		const uint32_t N_ownedF,
		const uint32_t N_haloF,
		const uint32_t* __restrict__ entryEnd_ByHaloIdx,
		// destinations
		uint32_t* __restrict__ entryBuckets,
		uint64_t* __restrict__ entryIds,
		uint32_t* __restrict__ entryLocalIdxs)
	{
		const uint32_t haloIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (haloIdx >= N_haloF) { return; }

		uint32_t entryIdx = haloIdx == 0 ? 0u : entryEnd_ByHaloIdx[haloIdx - 1];
		if (entryIdx == entryEnd_ByHaloIdx[haloIdx]) { return; }

		const uint32_t localIdx = N_ownedF + haloIdx;
		const uint64_t particleId = idF[localIdx];
		const float x = xPosF[localIdx];
		const float y = yPosF[localIdx];
		const float z = zPosF[localIdx];
		const int ownerRank = DomainDecompOwnerRank(syncList.domainDecomp, x, y, z);
		const uint32_t peerIdx = static_cast<uint32_t>(syncList.peerIdx_ByRank[ownerRank]);
		const bool isSingleHalo = syncList.domainDecomp.method == Base::DomainDecompMethod::SFC_Hilbert
			? SfcTouchesRank(syncList.domainDecomp, x, y, z, syncList.singleHaloRadius, syncList.rank)
			: BoundsContain(syncList.recvSingleBounds, x, y, z);

		if (isSingleHalo)
		{
			entryBuckets[entryIdx] = peerIdx;
			entryIds[entryIdx] = particleId;
			entryLocalIdxs[entryIdx] = localIdx;
			entryIdx++;
		}
		if (syncList.useDoubleHalo)
		{
			entryBuckets[entryIdx] = syncList.N_peers + peerIdx;
			entryIds[entryIdx] = particleId;
			entryLocalIdxs[entryIdx] = localIdx;
		}
	}

	// (the slot after the last bucket counts the duplicate IDs within a bucket)
	__global__
	void K_CountSortedEntryBuckets(
		const uint32_t* __restrict__ entryBuckets,
		const uint64_t* __restrict__ entryIds,
		const uint32_t N_entries,
		const uint32_t N_buckets,
		// destinations
		uint32_t* __restrict__ bucketCounts)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_entries) { return; }

		const uint32_t bucket = entryBuckets[i];
		atomicAdd(&bucketCounts[bucket], 1u);
		if (i > 0 && entryBuckets[i - 1] == bucket && entryIds[i - 1] == entryIds[i])
		{
			atomicAdd(&bucketCounts[N_buckets], 1u);
		}
	}

	struct IsNonzeroCount
	{
		__host__ __device__ bool operator()(const uint32_t count) const { return count != 0u; }
	};

	struct IsOtherRank
	{
		int rank;
		__host__ __device__ bool operator()(const int ownerRank) const { return ownerRank != rank; }
	};

	struct IsUnroutableRank
	{
		__host__ __device__ bool operator()(const int ownerRank) const { return ownerRank < 0; }
	};

	struct ToUInt64
	{
		__host__ __device__ uint64_t operator()(const uint16_t count) const { return static_cast<uint64_t>(count); }
	};

	struct HasNonFinitePosition
	{
		const float* xPos;
		const float* yPos;
		const float* zPos;
		__device__ bool operator()(const uint32_t idx) const
		{
			return !isfinite(xPos[idx]) || !isfinite(yPos[idx]) || !isfinite(zPos[idx]);
		}
	};

	struct IsInvalidBodyIdx
	{
		uint32_t N_bodies;
		__host__ __device__ bool operator()(const uint32_t bodyIdx) const { return bodyIdx >= N_bodies; }
	};

	// ------------------------------------------------------------------------------------------------
	// --- [ kernel launchers ] -----------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	void Launch_CompactFluidParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		const uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idF,
		float* xPosF, float* yPosF, float* zPosF,
		float* xVelF, float* yVelF, float* zVelF,
		float* xVelPredF, float* yVelPredF, float* zVelPredF,
		float* xAccPressF, float* yAccPressF, float* zAccPressF,
		float* sourceTermF,
		float* diagElemF,
		float* pressureF,
		float* densityF)
	{
		if (N_moves == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_moves + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CompactFluidParticles<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			compactionMoves, N_moves,
			idF, xPosF, yPosF, zPosF, xVelF, yVelF, zVelF,
			xVelPredF, yVelPredF, zVelPredF, xAccPressF, yAccPressF, zAccPressF,
			sourceTermF, diagElemF, pressureF, densityF);

		GPU::CheckLastKernel("K_CompactFluidParticles()");
	}

	void Launch_CompactBoundaryParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		const uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idB,
		float* xPosB, float* yPosB, float* zPosB,
		float* volB,
		float* psiB)
	{
		if (N_moves == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_moves + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CompactBoundaryParticles<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			compactionMoves, N_moves,
			idB, xPosB, yPosB, zPosB, volB, psiB);

		GPU::CheckLastKernel("K_CompactBoundaryParticles()");
	}

	void Launch_CompactRigidParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		const uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idR,
		uint32_t* bodyIdR,
		float* xPosRelR, float* yPosRelR, float* zPosRelR,
		float* volR,
		float* psiR)
	{
		if (N_moves == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_moves + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CompactRigidParticles<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			compactionMoves, N_moves,
			idR, bodyIdR, xPosRelR, yPosRelR, zPosRelR, volR, psiR);

		GPU::CheckLastKernel("K_CompactRigidParticles()");
	}

	void Launch_InvertFluidParticleReOrder(
		const uint32_t* oldLocalIdx_FromNewLocalIdx,
		const uint32_t N_F,
		cudaStream_t stream,
		// destinations
		uint32_t* newLocalIdx_FromOldLocalIdx)
	{
		if (N_F == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_InvertFluidParticleReOrder<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			oldLocalIdx_FromNewLocalIdx, N_F, newLocalIdx_FromOldLocalIdx);

		GPU::CheckLastKernel("K_InvertFluidParticleReOrder()");
	}

	void Launch_RemapFluidParticleLocalIdxs(
		const uint32_t* newLocalIdx_FromOldLocalIdx,
		const uint32_t N_localIdxs,
		cudaStream_t stream,
		// destinations (remapped in place)
		uint32_t* localIdxs)
	{
		if (N_localIdxs == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_localIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_RemapFluidParticleLocalIdxs<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			newLocalIdx_FromOldLocalIdx, N_localIdxs, localIdxs);

		GPU::CheckLastKernel("K_RemapFluidParticleLocalIdxs()");
	}

	void Launch_PackFluidSyncPayload(
		const uint32_t* sendLocalIdxs,
		const uint32_t N_sendLocalIdxs,
		const float* field0, const float* field1, const float* field2,
		const uint32_t N_fields,
		cudaStream_t stream,
		// destinations
		float* sendPayload)
	{
		if (N_sendLocalIdxs == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_sendLocalIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_PackFluidSyncPayload<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			sendLocalIdxs, N_sendLocalIdxs, field0, field1, field2, N_fields, sendPayload);

		GPU::CheckLastKernel("K_PackFluidSyncPayload()");
	}

	void Launch_UnpackFluidSyncPayload(
		const uint32_t* recvLocalIdxs,
		const uint32_t N_recvLocalIdxs,
		const float* recvPayload,
		const uint32_t N_fields,
		cudaStream_t stream,
		// destinations
		float* field0, float* field1, float* field2)
	{
		if (N_recvLocalIdxs == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_recvLocalIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_UnpackFluidSyncPayload<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			recvLocalIdxs, N_recvLocalIdxs, recvPayload, N_fields, field0, field1, field2);

		GPU::CheckLastKernel("K_UnpackFluidSyncPayload()");
	}

	void Launch_PackFluidSyncFlags(
		const uint32_t* sendLocalIdxs,
		const uint32_t N_sendLocalIdxs,
		const uint8_t* flags,
		cudaStream_t stream,
		// destinations
		uint8_t* sendFlags)
	{
		thrust::gather(
			thrust::cuda::par_nosync.on(stream),
			sendLocalIdxs, sendLocalIdxs + N_sendLocalIdxs, flags, sendFlags);
	}

	void Launch_UnpackFluidSyncFlags(
		const uint32_t* recvLocalIdxs,
		const uint32_t N_recvLocalIdxs,
		const uint8_t* recvFlags,
		cudaStream_t stream,
		// destinations
		uint8_t* flags)
	{
		thrust::scatter(
			thrust::cuda::par_nosync.on(stream),
			recvFlags, recvFlags + N_recvLocalIdxs, recvLocalIdxs, flags);
	}

	void Launch_BuildPressureAccelerationChunkIdxs(
		const uint32_t* haloLocalIdxs,
		const uint32_t N_haloLocalIdxs,
		const uint32_t N_ownedF,
		const uint32_t N_F,
		cudaStream_t stream,
		// scratch
		uint8_t* chunkFlags,
		// destinations
		uint8_t* particleFlags,
		uint32_t* chunkIdxs,
		uint32_t& N_chunkIdxs)
	{
		const uint32_t N_chunks = (N_F + N_CHUNK_WIDTH - 1) / N_CHUNK_WIDTH;
		const uint32_t N_ownedChunks = (N_ownedF + N_CHUNK_WIDTH - 1) / N_CHUNK_WIDTH;
		N_chunkIdxs = 0;
		if (N_chunks == 0) { return; }

		// marking chunks that hold at least one of the particles yields the chunk indices in ascending order
		GPU::MemsetBytes(particleFlags, 1, N_ownedF, stream);
		GPU::MemsetZero(particleFlags + N_ownedF, N_F - N_ownedF, stream);
		GPU::MemsetBytes(chunkFlags, 1, N_ownedChunks, stream);
		GPU::MemsetZero(chunkFlags + N_ownedChunks, N_chunks - N_ownedChunks, stream);
		if (N_haloLocalIdxs > 0)
		{
			const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
			const uint32_t N_GRID_SIZE = (N_haloLocalIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
			K_MarkFluidParticlesAndChunks<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				haloLocalIdxs, N_haloLocalIdxs, particleFlags, chunkFlags);
			GPU::CheckLastKernel("K_MarkFluidParticlesAndChunks()");
		}

		const thrust::counting_iterator<uint32_t> beginChunkIdx(0u);
		const thrust::device_ptr<const uint8_t> beginChunkFlags = thrust::device_pointer_cast(
			static_cast<const uint8_t*>(chunkFlags));
		const thrust::device_ptr<uint32_t> beginChunkIdxs = thrust::device_pointer_cast(chunkIdxs);
		N_chunkIdxs = static_cast<uint32_t>(thrust::copy_if(
			thrust::cuda::par.on(stream),
			beginChunkIdx, beginChunkIdx + N_chunks, beginChunkFlags,
			beginChunkIdxs, IsMarkedChunk{}) - beginChunkIdxs);
	}

	void Launch_BuildDistributedSolverChunkIdxs(
		const uint32_t* outerLocalIdxs,
		const uint32_t N_outerLocalIdxs,
		const uint32_t N_ownedF,
		cudaStream_t stream,
		// scratch
		uint8_t* chunkFlags,
		// destinations
		uint32_t* outerChunkIdxs,
		uint32_t* innerChunkIdxs,
		uint32_t& N_outerChunkIdxs,
		uint32_t& N_innerChunkIdxs)
	{
		const uint32_t N_ownedChunks = (N_ownedF + N_CHUNK_WIDTH - 1) / N_CHUNK_WIDTH;
		N_outerChunkIdxs = 0;
		N_innerChunkIdxs = 0;
		if (N_ownedChunks == 0) { return; }

		// marking chunks that hold at least one outer particle yields both chunk lists in ascending order
		GPU::MemsetZero(chunkFlags, N_ownedChunks, stream);
		if (N_outerLocalIdxs > 0)
		{
			const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
			const uint32_t N_GRID_SIZE = (N_outerLocalIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
			K_MarkFluidParticleChunks<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				outerLocalIdxs, N_outerLocalIdxs, chunkFlags);
			GPU::CheckLastKernel("K_MarkFluidParticleChunks()");
		}

		const thrust::counting_iterator<uint32_t> beginChunkIdx(0u);
		const thrust::device_ptr<const uint8_t> beginChunkFlags = thrust::device_pointer_cast(
			static_cast<const uint8_t*>(chunkFlags));
		const thrust::device_ptr<uint32_t> beginOuter = thrust::device_pointer_cast(outerChunkIdxs);
		const thrust::device_ptr<uint32_t> beginInner = thrust::device_pointer_cast(innerChunkIdxs);
		N_outerChunkIdxs = static_cast<uint32_t>(thrust::copy_if(
			thrust::cuda::par.on(stream),
			beginChunkIdx, beginChunkIdx + N_ownedChunks, beginChunkFlags,
			beginOuter, IsMarkedChunk{}) - beginOuter);
		N_innerChunkIdxs = static_cast<uint32_t>(thrust::copy_if(
			thrust::cuda::par.on(stream),
			beginChunkIdx, beginChunkIdx + N_ownedChunks, beginChunkFlags,
			beginInner, IsUnmarkedChunk{}) - beginInner);
	}

	void Launch_ClassifyOwnedParticleRoutes(
		const DomainDecompLookupDevice& domainDecomp,
		const float* xPos, const float* yPos, const float* zPos,
		const uint32_t N_owned,
		const int rank,
		const Dist::AABB& ownedExtentAABB,
		const Dist::AABB& innerExtentAABB,
		cudaStream_t stream,
		// destinations
		int* ownerRank_ByOwnedIdx,
		uint32_t* haloDstCount_ByOwnedIdx)
	{
		if (N_owned == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_owned + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_ClassifyOwnedParticleRoutes<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			domainDecomp, xPos, yPos, zPos, N_owned,
			rank,
			ownedExtentAABB.min.x, ownedExtentAABB.min.y, ownedExtentAABB.min.z,
			ownedExtentAABB.max.x, ownedExtentAABB.max.y, ownedExtentAABB.max.z,
			innerExtentAABB.min.x, innerExtentAABB.min.y, innerExtentAABB.min.z,
			innerExtentAABB.max.x, innerExtentAABB.max.y, innerExtentAABB.max.z,
			ownerRank_ByOwnedIdx, haloDstCount_ByOwnedIdx);

		GPU::CheckLastKernel("K_ClassifyOwnedParticleRoutes()");
	}

	void Launch_CountOwnedParticleRoutes(
		const int* ownerRank_ByOwnedIdx,
		const uint32_t* haloDstCount_ByOwnedIdx,
		const uint32_t N_owned,
		const int rank,
		cudaStream_t stream,
		// destinations
		uint32_t& N_departing,
		uint32_t& N_outer,
		uint32_t& N_unroutable)
	{
		N_departing = 0;
		N_outer = 0;
		N_unroutable = 0;
		if (N_owned == 0) { return; }

		const thrust::device_ptr<const int> beginOwnerRank = thrust::device_pointer_cast(ownerRank_ByOwnedIdx);
		const thrust::device_ptr<const uint32_t> beginHaloDstCount = thrust::device_pointer_cast(haloDstCount_ByOwnedIdx);
		N_unroutable = static_cast<uint32_t>(thrust::count_if(
			thrust::cuda::par.on(stream),
			beginOwnerRank, beginOwnerRank + N_owned, IsUnroutableRank{}));
		N_departing = static_cast<uint32_t>(thrust::count_if(
			thrust::cuda::par.on(stream),
			beginOwnerRank, beginOwnerRank + N_owned, IsOtherRank{ rank }));
		N_outer = static_cast<uint32_t>(thrust::count_if(
			thrust::cuda::par.on(stream),
			beginHaloDstCount, beginHaloDstCount + N_owned, IsNonzeroCount{}));
	}

	uint32_t Launch_CountNonFinitePositions(
		const float* xPos, const float* yPos, const float* zPos,
		const uint32_t N,
		cudaStream_t stream)
	{
		if (N == 0) { return 0; }

		return static_cast<uint32_t>(thrust::count_if(
			thrust::cuda::par.on(stream),
			thrust::counting_iterator<uint32_t>(0), thrust::counting_iterator<uint32_t>(N),
			HasNonFinitePosition{ xPos, yPos, zPos }));
	}

	void Launch_AccumulateRepartitionProfile(
		const float* xPos, const float* yPos, const float* zPos,
		const uint32_t N,
		const Dist::ParticleWeightView& weights,
		const Dist::DomainDecompProfileBinning& binning,
		cudaStream_t stream,
		// destinations
		uint64_t* profileByUnit)
	{
		if (N == 0) { return; }

		const glm::vec3 globalMin = binning.globalBounds.min;
		const glm::vec3 extents = binning.globalBounds.max - binning.globalBounds.min;
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_AccumulateRepartitionProfile<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPos, yPos, zPos, N, weights,
			globalMin.x, globalMin.y, globalMin.z,
			extents.x, extents.y, extents.z,
			binning.binCountByAxis[0], binning.binCountByAxis[1], binning.binCountByAxis[2],
			binning.isPerAxisHistogram,
			binning.isCellGrid,
			binning.cellLengthInv,
			binning.N_cells_ByAxis[0], binning.N_cells_ByAxis[1], binning.N_cells_ByAxis[2],
			binning.cellBlockBits,
			reinterpret_cast<unsigned long long*>(profileByUnit));

		GPU::CheckLastKernel("K_AccumulateRepartitionProfile()");
	}

	void Launch_AccumulateOrbLevelProfile(
		const float* xPos, const float* yPos, const float* zPos,
		const uint32_t N,
		const Dist::DomainDecompLookupOrbNode* nodes,
		const uint8_t* depth_ByNode,
		const uint32_t level,
		const int32_t* slot_ByNode,
		const float* binMin_BySlotAxis,
		const float* binWidthInv_BySlotAxis,
		const uint32_t N_binsPerAxis,
		const Dist::ParticleWeightView& weights,
		cudaStream_t stream,
		// destinations
		uint64_t* weightBySlotAxisBin)
	{
		if (N == 0 || weights.IsZero()) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_AccumulateOrbLevelProfile<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPos, yPos, zPos, N,
			nodes, depth_ByNode, level, slot_ByNode,
			binMin_BySlotAxis, binWidthInv_BySlotAxis, N_binsPerAxis,
			weights,
			reinterpret_cast<unsigned long long*>(weightBySlotAxisBin));

		GPU::CheckLastKernel("K_AccumulateOrbLevelProfile()");
	}

	uint64_t Launch_SumNeighborCounts(
		const uint16_t* nbrCounts,
		const uint32_t N,
		cudaStream_t stream)
	{
		if (N == 0) { return 0; }

		const thrust::device_ptr<const uint16_t> beginNbrCounts = thrust::device_pointer_cast(nbrCounts);
		return thrust::transform_reduce(
			thrust::cuda::par.on(stream),
			beginNbrCounts, beginNbrCounts + N,
			ToUInt64{}, uint64_t{ 0 }, thrust::plus<uint64_t>());
	}

	void Launch_CollectOwnedParticleRoutes(
		const int* ownerRank_ByOwnedIdx,
		const uint32_t* haloDstCount_ByOwnedIdx,
		const uint32_t N_owned,
		const int rank,
		cudaStream_t stream,
		// destinations
		uint32_t* departingLocalIdxs,
		int* departingOwnerRanks,
		uint32_t* outerLocalIdxs)
	{
		if (N_owned == 0) { return; }

		const thrust::counting_iterator<uint32_t> beginLocalIdx(0u);
		const thrust::device_ptr<const int> beginOwnerRank = thrust::device_pointer_cast(ownerRank_ByOwnedIdx);
		const thrust::device_ptr<const uint32_t> beginHaloDstCount = thrust::device_pointer_cast(haloDstCount_ByOwnedIdx);

		// local indices and new owner ranks of the departing particles together
		const auto beginDeparting = thrust::make_zip_iterator(thrust::make_tuple(beginLocalIdx, beginOwnerRank));
		thrust::copy_if(
			thrust::cuda::par.on(stream),
			beginDeparting, beginDeparting + N_owned, beginOwnerRank,
			thrust::make_zip_iterator(thrust::make_tuple(
				thrust::device_pointer_cast(departingLocalIdxs),
				thrust::device_pointer_cast(departingOwnerRanks))),
			IsOtherRank{ rank });

		thrust::copy_if(
			thrust::cuda::par.on(stream),
			beginLocalIdx, beginLocalIdx + N_owned, beginHaloDstCount,
			thrust::device_pointer_cast(outerLocalIdxs),
			IsNonzeroCount{});
	}

	void Launch_ScanCountsAtLocalIdxs(
		const uint32_t* counts_ByLocalIdx,
		const uint32_t* localIdxs,
		const uint32_t N_localIdxs,
		cudaStream_t stream,
		// destinations
		uint32_t* countEnds,
		uint32_t& N_total)
	{
		N_total = 0;
		if (N_localIdxs == 0) { return; }

		const auto beginCount = thrust::make_permutation_iterator(
			thrust::device_pointer_cast(counts_ByLocalIdx),
			thrust::device_pointer_cast(localIdxs));
		thrust::inclusive_scan(
			thrust::cuda::par_nosync.on(stream),
			beginCount, beginCount + N_localIdxs,
			thrust::device_pointer_cast(countEnds));

		GPU::Copy_DeviceToHost(&N_total, countEnds + (N_localIdxs - 1), 1, stream);
		GPU::StreamSync(stream);
	}

	void Launch_FillOwnedParticleHaloRoutes(
		const DomainDecompLookupDevice& domainDecomp,
		const float* xPos, const float* yPos, const float* zPos,
		const int* ownerRank_ByOwnedIdx,
		const uint32_t* outerLocalIdxs,
		const uint32_t N_outer,
		const uint32_t* haloRouteEnd_ByOuterIdx,
		cudaStream_t stream,
		// destinations
		int* haloDstRanks,
		uint32_t* haloLocalIdxs)
	{
		if (N_outer == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_outer + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_FillOwnedParticleHaloRoutes<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			domainDecomp, xPos, yPos, zPos, ownerRank_ByOwnedIdx,
			outerLocalIdxs, N_outer, haloRouteEnd_ByOuterIdx,
			haloDstRanks, haloLocalIdxs);

		GPU::CheckLastKernel("K_FillOwnedParticleHaloRoutes()");
	}

	// key bits holding keys up to maxKey, at least one
	inline uint32_t SortKeyBitCount(const uint32_t maxKey)
	{
		uint32_t N_bits = 1;
		while (N_bits < 32u && (maxKey >> N_bits) != 0u) { N_bits++; }
		return N_bits;
	}

	// scratch of a uint32 pair sort, the alternate key/value buffers, then the CUB temp storage
	inline uint64_t SortPairsU32ScratchBytes(const uint32_t N, const uint32_t maxKey)
	{
		if (N <= 1u) { return 0; }

		cub::DoubleBuffer<uint32_t> keys;
		cub::DoubleBuffer<uint32_t> values;
		size_t tempBytes = 0;
		GPU::Check(cub::DeviceRadixSort::SortPairs(
			nullptr, tempBytes, keys, values,
			static_cast<int>(N), 0, static_cast<int>(SortKeyBitCount(maxKey))));

		return 2ull * N * sizeof(uint32_t) + tempBytes;
	}

	// stable radix sort of uint32 key/value pairs in place, over the key bits holding keys up to maxKey
	// (the scratch holds the alternate buffers, then the CUB temp storage)
	inline void SortPairsU32(
		uint32_t* const keys, uint32_t* const values,
		const uint32_t N, const uint32_t maxKey,
		void* const scratch, const uint64_t scratchBytes,
		cudaStream_t stream)
	{
		if (N <= 1u) { return; }

		const uint64_t tempBegin = 2ull * N * sizeof(uint32_t);
		if (scratchBytes < tempBegin)
		{
			throw std::length_error("Radix sort scratch is too small.");
		}
		uint32_t* const altKeys = static_cast<uint32_t*>(scratch);
		uint32_t* const altValues = altKeys + N;
		size_t tempBytes = static_cast<size_t>(scratchBytes - tempBegin);

		cub::DoubleBuffer<uint32_t> keyBuffers(keys, altKeys);
		cub::DoubleBuffer<uint32_t> valueBuffers(values, altValues);
		GPU::Check(cub::DeviceRadixSort::SortPairs(
			static_cast<uint8_t*>(scratch) + tempBegin, tempBytes, keyBuffers, valueBuffers,
			static_cast<int>(N), 0, static_cast<int>(SortKeyBitCount(maxKey)), stream));

		// an odd pass count leaves both results in the alternate buffers
		if (keyBuffers.Current() != keys)
		{
			GPU::Check(cudaMemcpyAsync(
				keys, altKeys, static_cast<size_t>(N) * sizeof(uint32_t),
				cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync() D to D");
			GPU::Check(cudaMemcpyAsync(
				values, altValues, static_cast<size_t>(N) * sizeof(uint32_t),
				cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync() D to D");
		}
	}

	uint64_t QueryGroupOwnedParticleRoutesScratchBytes(const uint32_t N_routes, const int N_ranks)
	{
		return static_cast<uint64_t>(N_routes) * sizeof(uint32_t) +
			SortPairsU32ScratchBytes(N_routes, 2u * static_cast<uint32_t>(N_ranks));
	}

	void Launch_GroupOwnedParticleRoutesBySegment(
		const uint32_t* departingLocalIdxs, const int* departingOwnerRanks, const uint32_t N_departing,
		const uint32_t* haloLocalIdxs, const int* haloDstRanks, const uint32_t N_haloRoutes,
		const int rank, const int N_ranks,
		cudaStream_t stream,
		// scratch
		void* scratch,
		uint64_t scratchBytes,
		// destinations
		uint32_t* segmentLocalIdxs,
		uint32_t* segmentBegins)
	{
		const uint32_t N_routes = N_departing + N_haloRoutes;
		if (scratchBytes < QueryGroupOwnedParticleRoutesScratchBytes(N_routes, N_ranks))
		{
			throw std::length_error("Route grouping scratch is too small.");
		}

		// the segment keys lead the scratch, the sort scratch follows them
		uint32_t* const segmentKeys = static_cast<uint32_t*>(scratch);
		const uint64_t sortScratchBegin = static_cast<uint64_t>(N_routes) * sizeof(uint32_t);
		if (N_routes > 0)
		{
			const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
			const uint32_t N_GRID_SIZE = (N_routes + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
			K_BuildRouteSegmentKeys<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				departingLocalIdxs, departingOwnerRanks, N_departing,
				haloLocalIdxs, haloDstRanks, N_haloRoutes,
				rank, N_ranks,
				segmentKeys, segmentLocalIdxs);
			GPU::CheckLastKernel("K_BuildRouteSegmentKeys()");

			// stable, so every segment keeps the owned index order of its routes
			SortPairsU32(
				segmentKeys, segmentLocalIdxs, N_routes, 2u * static_cast<uint32_t>(N_ranks),
				static_cast<uint8_t*>(scratch) + sortScratchBegin, scratchBytes - sortScratchBegin, stream);
		}

		// every segment begins at the first route of its key
		const uint32_t N_segments = 2u * static_cast<uint32_t>(N_ranks) + 1u;
		thrust::lower_bound(
			thrust::cuda::par_nosync.on(stream),
			thrust::device_pointer_cast(segmentKeys),
			thrust::device_pointer_cast(segmentKeys) + N_routes,
			thrust::counting_iterator<uint32_t>(0u),
			thrust::counting_iterator<uint32_t>(N_segments + 1u),
			thrust::device_pointer_cast(segmentBegins));
	}

	void Launch_BuildCompactionMoves(
		const uint32_t* departingLocalIdxs, const uint32_t N_departing, const uint32_t N_oldOwned,
		cudaStream_t stream,
		// destinations
		Sync::ParticleCompactionMove* compactionMoves,
		uint32_t* N_compactionMoves)
	{
		if (N_departing == 0)
		{
			GPU::MemsetZero(N_compactionMoves, 1, stream);
			return;
		}

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		K_BuildCompactionMoves<<<(N_departing + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			departingLocalIdxs, N_departing, N_oldOwned - N_departing, N_oldOwned,
			compactionMoves, N_compactionMoves);
		GPU::CheckLastKernel("K_BuildCompactionMoves()");
	}

	void Launch_CountFluidSyncSendEntries(
		const FluidSolverSyncListDevice& syncList,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint32_t N_ownedF,
		cudaStream_t stream,
		// destinations
		uint32_t* sendEntryCount_ByOwnedIdx)
	{
		if (N_ownedF == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_ownedF + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CountFluidSyncSendEntries<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			syncList, xPosF, yPosF, zPosF, N_ownedF, sendEntryCount_ByOwnedIdx);

		GPU::CheckLastKernel("K_CountFluidSyncSendEntries()");
	}

	void Launch_CountOuterFluidParticles(
		const uint32_t* sendEntryCount_ByOwnedIdx,
		const uint32_t N_ownedF,
		cudaStream_t stream,
		// destinations
		uint32_t& N_outerF)
	{
		N_outerF = 0;
		if (N_ownedF == 0) { return; }

		const thrust::device_ptr<const uint32_t> beginCount = thrust::device_pointer_cast(sendEntryCount_ByOwnedIdx);
		N_outerF = static_cast<uint32_t>(thrust::count_if(
			thrust::cuda::par.on(stream),
			beginCount, beginCount + N_ownedF, IsNonzeroCount{}));
	}

	void Launch_CollectOuterFluidParticles(
		const uint32_t* sendEntryCount_ByOwnedIdx,
		const uint32_t N_ownedF,
		cudaStream_t stream,
		// destinations
		uint32_t* outerLocalIdxs)
	{
		if (N_ownedF == 0) { return; }

		const thrust::counting_iterator<uint32_t> beginLocalIdx(0u);
		thrust::copy_if(
			thrust::cuda::par.on(stream),
			beginLocalIdx, beginLocalIdx + N_ownedF,
			thrust::device_pointer_cast(sendEntryCount_ByOwnedIdx),
			thrust::device_pointer_cast(outerLocalIdxs),
			IsNonzeroCount{});
	}

	void Launch_FillFluidSyncSendEntries(
		const FluidSolverSyncListDevice& syncList,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint64_t* idF,
		const uint32_t* outerLocalIdxs,
		const uint32_t N_outerF,
		const uint32_t* entryEnd_ByOuterIdx,
		cudaStream_t stream,
		// destinations
		uint32_t* entryBuckets,
		uint64_t* entryIds,
		uint32_t* entryLocalIdxs)
	{
		if (N_outerF == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_outerF + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_FillFluidSyncSendEntries<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			syncList, xPosF, yPosF, zPosF, idF, outerLocalIdxs, N_outerF, entryEnd_ByOuterIdx,
			entryBuckets, entryIds, entryLocalIdxs);

		GPU::CheckLastKernel("K_FillFluidSyncSendEntries()");
	}

	void Launch_CountFluidSyncRecvEntries(
		const FluidSolverSyncListDevice& syncList,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint32_t N_ownedF,
		const uint32_t N_haloF,
		cudaStream_t stream,
		// destinations
		uint32_t* recvEntryCount_ByHaloIdx,
		uint32_t* failFlags)
	{
		GPU::MemsetZero(failFlags, 1, stream);
		if (N_haloF == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_haloF + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CountFluidSyncRecvEntries<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			syncList, xPosF, yPosF, zPosF, N_ownedF, N_haloF, recvEntryCount_ByHaloIdx, failFlags);

		GPU::CheckLastKernel("K_CountFluidSyncRecvEntries()");
	}

	void Launch_ScanCounts(
		const uint32_t* counts,
		const uint32_t N_counts,
		cudaStream_t stream,
		// destinations
		uint32_t* countEnds,
		uint32_t& N_total)
	{
		N_total = 0;
		if (N_counts == 0) { return; }

		thrust::inclusive_scan(
			thrust::cuda::par_nosync.on(stream),
			thrust::device_pointer_cast(counts),
			thrust::device_pointer_cast(counts) + N_counts,
			thrust::device_pointer_cast(countEnds));

		GPU::Copy_DeviceToHost(&N_total, countEnds + (N_counts - 1), 1, stream);
		GPU::StreamSync(stream);
	}

	void Launch_FillFluidSyncRecvEntries(
		const FluidSolverSyncListDevice& syncList,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint64_t* idF,
		const uint32_t N_ownedF,
		const uint32_t N_haloF,
		const uint32_t* entryEnd_ByHaloIdx,
		cudaStream_t stream,
		// destinations
		uint32_t* entryBuckets,
		uint64_t* entryIds,
		uint32_t* entryLocalIdxs)
	{
		if (N_haloF == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_haloF + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_FillFluidSyncRecvEntries<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			syncList, xPosF, yPosF, zPosF, idF, N_ownedF, N_haloF, entryEnd_ByHaloIdx,
			entryBuckets, entryIds, entryLocalIdxs);

		GPU::CheckLastKernel("K_FillFluidSyncRecvEntries()");
	}

	void Launch_SortFluidSyncEntries(
		const uint32_t N_entries,
		const uint32_t N_buckets,
		cudaStream_t stream,
		// sorted in place
		uint32_t* entryBuckets,
		uint64_t* entryIds,
		uint32_t* entryLocalIdxs,
		// destinations
		uint32_t* bucketCounts)
	{
		GPU::MemsetZero(bucketCounts, N_buckets + 1, stream);
		if (N_entries == 0) { return; }

		const auto beginKeys = thrust::make_zip_iterator(thrust::make_tuple(
			thrust::device_pointer_cast(entryBuckets), thrust::device_pointer_cast(entryIds)));
		thrust::sort_by_key(
			thrust::cuda::par.on(stream),
			beginKeys, beginKeys + N_entries,
			thrust::device_pointer_cast(entryLocalIdxs));

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_entries + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CountSortedEntryBuckets<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			entryBuckets, entryIds, N_entries, N_buckets, bucketCounts);

		GPU::CheckLastKernel("K_CountSortedEntryBuckets()");
	}

	void Launch_PackFluidPayloadSegments(
		const uint32_t* localIdxs,
		const uint32_t N_localIdxs,
		const uint32_t* segmentBegins,
		const uint32_t N_segments,
		const uint64_t* idF,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const float* pressureF,
		cudaStream_t stream,
		// destinations
		uint64_t* ids,
		float* fieldValues)
	{
		if (N_localIdxs == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_localIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_PackFluidPayloadSegments<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			localIdxs, N_localIdxs, segmentBegins, N_segments,
			idF, xPosF, yPosF, zPosF, xVelF, yVelF, zVelF, pressureF,
			ids, fieldValues);

		GPU::CheckLastKernel("K_PackFluidPayloadSegments()");
	}

	void Launch_AppendFluidPayloadSegment(
		const uint64_t* ids,
		const float* fieldValues,
		const uint32_t N,
		const uint32_t appendBegin,
		cudaStream_t stream,
		// destinations
		uint64_t* idF,
		float* xPosF, float* yPosF, float* zPosF,
		float* xVelF, float* yVelF, float* zVelF,
		float* pressureF)
	{
		if (N == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_AppendFluidPayloadSegment<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			ids, fieldValues, N, appendBegin,
			idF, xPosF, yPosF, zPosF, xVelF, yVelF, zVelF, pressureF);

		GPU::CheckLastKernel("K_AppendFluidPayloadSegment()");
	}

	void Launch_PackBoundaryPayloadSegments(
		const uint32_t* localIdxs,
		const uint32_t N_localIdxs,
		const uint32_t* segmentBegins,
		const uint32_t N_segments,
		const uint64_t* idB,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volB,
		const float* psiB,
		cudaStream_t stream,
		// destinations
		uint64_t* ids,
		float* fieldValues)
	{
		if (N_localIdxs == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_localIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_PackBoundaryPayloadSegments<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			localIdxs, N_localIdxs, segmentBegins, N_segments,
			idB, xPosB, yPosB, zPosB, volB, psiB,
			ids, fieldValues);

		GPU::CheckLastKernel("K_PackBoundaryPayloadSegments()");
	}

	void Launch_AppendBoundaryPayloadSegment(
		const uint64_t* ids,
		const float* fieldValues,
		const uint32_t N,
		const uint32_t appendBegin,
		cudaStream_t stream,
		// destinations
		uint64_t* idB,
		float* xPosB, float* yPosB, float* zPosB,
		float* volB,
		float* psiB)
	{
		if (N == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_AppendBoundaryPayloadSegment<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			ids, fieldValues, N, appendBegin,
			idB, xPosB, yPosB, zPosB, volB, psiB);

		GPU::CheckLastKernel("K_AppendBoundaryPayloadSegment()");
	}

	void Launch_PackRigidPayloadSegments(
		const uint32_t* localIdxs,
		const uint32_t N_localIdxs,
		const uint32_t* segmentBegins,
		const uint32_t N_segments,
		const uint64_t* idR,
		const uint32_t* bodyIdR,
		const float* xPosRelR, const float* yPosRelR, const float* zPosRelR,
		const float* volR,
		const float* psiR,
		cudaStream_t stream,
		// destinations
		uint64_t* ids,
		float* fieldValues)
	{
		if (N_localIdxs == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_localIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_PackRigidPayloadSegments<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			localIdxs, N_localIdxs, segmentBegins, N_segments,
			idR, bodyIdR, xPosRelR, yPosRelR, zPosRelR, volR, psiR,
			ids, fieldValues);

		GPU::CheckLastKernel("K_PackRigidPayloadSegments()");
	}

	void Launch_AppendRigidPayloadSegment(
		const uint64_t* ids,
		const float* fieldValues,
		const uint32_t N,
		const uint32_t appendBegin,
		cudaStream_t stream,
		// destinations
		uint64_t* idR,
		uint32_t* bodyIdR,
		float* xPosRelR, float* yPosRelR, float* zPosRelR,
		float* volR,
		float* psiR)
	{
		if (N == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_AppendRigidPayloadSegment<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			ids, fieldValues, N, appendBegin,
			idR, bodyIdR, xPosRelR, yPosRelR, zPosRelR, volR, psiR);

		GPU::CheckLastKernel("K_AppendRigidPayloadSegment()");
	}

	uint32_t Launch_CountInvalidRigidBodyAttachments(
		const uint32_t* bodyIdR,
		const uint32_t N,
		const uint32_t N_bodies,
		cudaStream_t stream)
	{
		if (N == 0) { return 0; }

		const thrust::device_ptr<const uint32_t> beginBodyIdx = thrust::device_pointer_cast(bodyIdR);
		return static_cast<uint32_t>(thrust::count_if(
			thrust::cuda::par.on(stream),
			beginBodyIdx, beginBodyIdx + N, IsInvalidBodyIdx{ N_bodies }));
	}

	uint64_t QueryBuildRigidParticleIndicesByBodyScratchBytes(const uint32_t N, const uint32_t N_bodies)
	{
		return static_cast<uint64_t>(N) * sizeof(uint32_t) +
			SortPairsU32ScratchBytes(N, N_bodies > 0u ? N_bodies - 1u : 0u);
	}

	void Launch_BuildRigidParticleIndicesByBody(
		const uint32_t* bodyIdR,
		const uint32_t N,
		const uint32_t N_bodies,
		cudaStream_t stream,
		// scratch
		void* scratch,
		uint64_t scratchBytes,
		// destinations
		uint32_t* particleOffsetsR_ByBody,
		uint32_t* particleLocalIdxsR_ByBody)
	{
		if (N == 0)
		{
			GPU::MemsetZero(particleOffsetsR_ByBody, static_cast<size_t>(N_bodies) + 1, stream);
			return;
		}
		if (scratchBytes < QueryBuildRigidParticleIndicesByBodyScratchBytes(N, N_bodies))
		{
			throw std::length_error("Rigid body membership scratch is too small.");
		}

		// the sorted body indices lead the scratch, the sort scratch follows them
		uint32_t* const sortedBodyIdScratch = static_cast<uint32_t*>(scratch);
		const uint64_t sortScratchBegin = static_cast<uint64_t>(N) * sizeof(uint32_t);

		// a stable sort keeps the local indices of each body ascending
		const thrust::device_ptr<uint32_t> beginSortedBodyIdx = thrust::device_pointer_cast(sortedBodyIdScratch);
		const thrust::device_ptr<uint32_t> beginLocalIdx = thrust::device_pointer_cast(particleLocalIdxsR_ByBody);
		thrust::copy(
			thrust::cuda::par_nosync.on(stream),
			thrust::device_pointer_cast(bodyIdR), thrust::device_pointer_cast(bodyIdR) + N,
			beginSortedBodyIdx);
		thrust::sequence(
			thrust::cuda::par_nosync.on(stream),
			beginLocalIdx, beginLocalIdx + N, 0u);
		SortPairsU32(
			sortedBodyIdScratch, particleLocalIdxsR_ByBody, N, N_bodies > 0u ? N_bodies - 1u : 0u,
			static_cast<uint8_t*>(scratch) + sortScratchBegin, scratchBytes - sortScratchBegin, stream);

		// the particles of body b start at the first sorted body index not below b
		const thrust::counting_iterator<uint32_t> beginBodyIdx(0u);
		thrust::lower_bound(
			thrust::cuda::par_nosync.on(stream),
			beginSortedBodyIdx, beginSortedBodyIdx + N,
			beginBodyIdx, beginBodyIdx + N_bodies + 1,
			thrust::device_pointer_cast(particleOffsetsR_ByBody));
	}

} // namespace GPU
