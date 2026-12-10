// particle_routing.h
#pragma once

// external
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include <glm/vec3.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

// internal
#include "source/base/helpers.h"
#include "source/simulation/core/particle_types.h"
#include "source/simulation/distributed/domain_decomp.h"
#include "source/simulation/distributed/parallel_utils.h"
#include "source/simulation/distributed/particle_routing.h"



namespace Dist
{
	// TODO: rework this to follow the GPU-backend's approach?

	// owned particles routed per chunk, so workers fill disjoint output ranges
	// TODO: fine-tune chunk size by trying out 1024, 2048, 4096, 8192, 16384, 32768?
	inline constexpr uint32_t PARTICLE_ROUTING_CHUNK_SIZE = 4096;

	// reusable scratch for parallel owned-particle routing
	struct ParticleRoutingWorkBuffers
	{
		// per chunk bucket counts and write offsets, indexed by [chunkIdx * N_buckets + bucketIdx]
		std::vector<uint32_t> routeCounts_ByChunkBucket;
		std::vector<uint32_t> routeWriteOffsets_ByChunkBucket;
		std::vector<uint32_t> routeTotals;

		// destinations decided by the counting pass, indexed by position in the owned index list
		std::vector<uint16_t> ownerRank_ByOwnedIdx;

		// set when any neighbor needs the particle as halo data, indexed by local particle index
		// (only owned entries carry a value)
		std::vector<uint8_t> isOuterOwned_ByLocalIdx;

		// rank halo bounds re-read by the halo destination test of every routed particle
		std::vector<AABB> haloExtentAABB_ByRank;

		// owned particles strictly inside skip the owner lookup and the halo destination tests
		AABB innerExtentAABB;
	};

	template <bool CheckFinitePosition, typename PositionAtLocalIdx>
	bool RouteOwnedParticleIndices_Parallel(
		const uint32_t N_owned,
		const uint32_t N_local,
		const PositionAtLocalIdx& positionAtLocalIdx,
		const ParticleRouteOutputs& outputs,
		ParticleRoutingWorkBuffers& workBuffers,
		const IDomainDecomp& domainDecomp,
		const int rank, const int N_ranks,
		const float extraAllocCapacityPct,
		const char* const particleTypeName,
		std::string* failMsg)
	{
		if (N_ranks - 1 > std::numeric_limits<uint16_t>::max())
		{
			if (failMsg) { *failMsg = std::string(particleTypeName) + " particle owner rank exceeds uint16_t."; }
			return false;
		}
		if (workBuffers.haloExtentAABB_ByRank.size() != static_cast<uint64_t>(N_ranks))
		{
			if (failMsg) { *failMsg = std::string(particleTypeName) + " particle routing halo bounds do not match the rank count."; }
			return false;
		}
		if (outputs.ownedLocalIdxs_ByDstRank.size() != static_cast<uint64_t>(N_ranks) ||
			outputs.haloLocalIdxs_ByDstRank.size() != static_cast<uint64_t>(N_ranks))
		{
			if (failMsg) { *failMsg = std::string(particleTypeName) + " particle routes do not match the rank count."; }
			return false;
		}

		const uint32_t N_ranks_U32 = static_cast<uint32_t>(N_ranks);
		const uint32_t N_buckets = 2 * N_ranks_U32;
		const uint32_t N_chunks = N_owned > 0
			? 1 + (N_owned - 1) / PARTICLE_ROUTING_CHUNK_SIZE
			: 0;
		const uint64_t N_chunkBuckets = static_cast<uint64_t>(N_chunks) * N_buckets;
		// self-rank buckets are stored in the retained and local-halo routes
		outputs.ownedLocalIdxs_ByDstRank[rank].clear();
		outputs.haloLocalIdxs_ByDstRank[rank].clear();

		Base::ResizeGrowScratchVector(
			workBuffers.routeCounts_ByChunkBucket,
			N_chunkBuckets,
			extraAllocCapacityPct);
		Base::ResizeGrowScratchVector(
			workBuffers.routeWriteOffsets_ByChunkBucket,
			N_chunkBuckets,
			extraAllocCapacityPct);
		Base::ResizeGrowScratchVector(
			workBuffers.routeTotals,
			N_buckets,
			extraAllocCapacityPct);
		Base::ResizeGrowScratchVector(
			workBuffers.ownerRank_ByOwnedIdx,
			N_owned,
			extraAllocCapacityPct);

		// used to skip halo checks for inner particles in the scatter pass
		auto& isOuterOwned_ByLocalIdx = workBuffers.isOuterOwned_ByLocalIdx;
		Base::ResizeGrowScratchVector(
			isOuterOwned_ByLocalIdx,
			N_local,
			extraAllocCapacityPct);

		// filled when the domain decomp is set
		const std::vector<AABB>& haloExtentAABB_ByRank =
			workBuffers.haloExtentAABB_ByRank;
		const AABB& innerExtentAABB = workBuffers.innerExtentAABB;

		// cell regions replace the halo boxes
		const SfcHilbertCells* const sfcCells = domainDecomp.SfcHilbertCellLookup();

		// particles inside the own box keep this rank without an owner lookup
		const AABB ownedExtentAABB = sfcCells ? AABB{} : domainDecomp.OwnedExtentAABB(rank);

		// first failure seen by the counting pass, reported once it completes
		std::atomic<const char*> routeFailMsg{ nullptr };

		// decide every destination and count each bucket per chunk
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_chunks),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t chunkIdx = range.begin(); chunkIdx != range.end(); chunkIdx++)
			{
				const uint32_t beginOwnedIdx = chunkIdx * PARTICLE_ROUTING_CHUNK_SIZE;
				const uint32_t endOwnedIdx =
					beginOwnedIdx + std::min(
						PARTICLE_ROUTING_CHUNK_SIZE,
						N_owned - beginOwnedIdx);
				uint32_t* const chunkCounts =
					workBuffers.routeCounts_ByChunkBucket.data() +
					static_cast<uint64_t>(chunkIdx) * N_buckets;
				std::fill(chunkCounts, chunkCounts + N_buckets, uint32_t{ 0 });
				SfcCellOwnerCache sfcCache;

				for (uint32_t ownedIdx = beginOwnedIdx; ownedIdx != endOwnedIdx; ownedIdx++)
				{
					const uint32_t localIdx = ownedIdx;

					const glm::vec3 position = positionAtLocalIdx(localIdx);
					// particles strictly inside the inner box stay on this rank without halo destinations
					if (innerExtentAABB.ContainsStrictly(position))
					{
						workBuffers.ownerRank_ByOwnedIdx[ownedIdx] = static_cast<uint16_t>(rank);
						chunkCounts[static_cast<uint32_t>(rank)]++;
						isOuterOwned_ByLocalIdx[localIdx] = 0;
						continue;
					}
					if constexpr (CheckFinitePosition)
					{
						if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z))
						{
							routeFailMsg.store(" particle position is not finite.", std::memory_order_relaxed);
							continue;
						}
					}
					int ownerRank = rank;
					if (!ownedExtentAABB.ContainsHalfOpen(position))
					{
						ownerRank = sfcCells
							? SfcOwnerRank(*sfcCells, position, sfcCache)
							: domainDecomp.OwnerRank(position);
					}
					if (ownerRank < 0 || ownerRank >= N_ranks)
					{
						routeFailMsg.store(
							" particle owner rank is out of range.", std::memory_order_relaxed);
						continue;
					}

					workBuffers.ownerRank_ByOwnedIdx[ownedIdx] = static_cast<uint16_t>(ownerRank);
					chunkCounts[static_cast<uint32_t>(ownerRank)]++;

					// testing every neighbor halo directly, so inclusive halo boundaries stay
					// symmetric with the distributed solver exchange plan
					uint8_t isOuterOwned = 0;
					if (sfcCells)
					{
						std::array<int, SFC_HILBERT_MAX_NEAR_RANKS> nearRanks{};
						std::array<bool, SFC_HILBERT_MAX_NEAR_RANKS> isSingleNear{};
						const uint32_t N_near = SfcNearRanks(
							*sfcCells, position, ownerRank, sfcCells->grid.storedHaloRadius,
							sfcCache, nearRanks, isSingleNear);
						for (uint32_t nearIdx = 0; nearIdx != N_near; nearIdx++)
						{
							isOuterOwned = 1;
							chunkCounts[N_ranks_U32 + static_cast<uint32_t>(nearRanks[nearIdx])]++;
						}
						isOuterOwned_ByLocalIdx[localIdx] = isOuterOwned;
						continue;
					}
					for (const int haloRank : domainDecomp.NeighborRanks(ownerRank))
					{
						#if defined(_DEBUG)
						if (haloRank < 0 || haloRank >= N_ranks || haloRank == ownerRank)
						{
							routeFailMsg.store(
								" halo destination rank is invalid.", std::memory_order_relaxed);
							continue;
						}
						#endif

						if (!haloExtentAABB_ByRank[haloRank].Contains(position)) { continue; }

						isOuterOwned = 1;
						chunkCounts[N_ranks_U32 + static_cast<uint32_t>(haloRank)]++;
					}

					isOuterOwned_ByLocalIdx[localIdx] = isOuterOwned;
				}
			}
		});

		if (const char* const routeFail = routeFailMsg.load(std::memory_order_relaxed))
		{
			if (failMsg) { *failMsg = std::string(particleTypeName) + routeFail; }
			return false;
		}

		PrefixCountsByChunkAndBucket_ParallelScan(
			workBuffers.routeCounts_ByChunkBucket,
			workBuffers.routeWriteOffsets_ByChunkBucket,
			workBuffers.routeTotals,
			N_chunks,
			N_buckets);

		outputs.N_keptOwned = workBuffers.routeTotals[static_cast<uint32_t>(rank)];
		Base::ResizeScratchVector(
			outputs.localHaloLocalIdxs,
			workBuffers.routeTotals[N_ranks_U32 + static_cast<uint32_t>(rank)],
			extraAllocCapacityPct);

		for (int dstRank = 0; dstRank != N_ranks; dstRank++)
		{
			if (dstRank == rank) { continue; }

			Base::ResizeScratchVector(
				outputs.ownedLocalIdxs_ByDstRank[dstRank],
				workBuffers.routeTotals[static_cast<uint32_t>(dstRank)],
				extraAllocCapacityPct);
			Base::ResizeScratchVector(
				outputs.haloLocalIdxs_ByDstRank[dstRank],
				workBuffers.routeTotals[N_ranks_U32 + static_cast<uint32_t>(dstRank)],
				extraAllocCapacityPct);
		}

		uint32_t* const localHaloDst = outputs.localHaloLocalIdxs.data();
		const uint32_t rank_U32 = static_cast<uint32_t>(rank);

		// scatter into the reserved ranges, preserving owned index order within every bucket
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_chunks),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t chunkIdx = range.begin(); chunkIdx != range.end(); chunkIdx++)
			{
				const uint32_t beginOwnedIdx = chunkIdx * PARTICLE_ROUTING_CHUNK_SIZE;
				const uint32_t endOwnedIdx =
					beginOwnedIdx + std::min(
						PARTICLE_ROUTING_CHUNK_SIZE,
						N_owned - beginOwnedIdx);

				// each chunk owns its offset row and advances it in place while writing
				uint32_t* const chunkWriteIdxs =
					workBuffers.routeWriteOffsets_ByChunkBucket.data() +
					static_cast<uint64_t>(chunkIdx) * N_buckets;
				SfcCellOwnerCache sfcCache;

				for (uint32_t ownedIdx = beginOwnedIdx; ownedIdx != endOwnedIdx; ownedIdx++)
				{
					const int ownerRank = workBuffers.ownerRank_ByOwnedIdx[ownedIdx];
					const uint32_t localIdx = ownedIdx;

					if (ownerRank != rank) [[unlikely]]
					{
						outputs.ownedLocalIdxs_ByDstRank[ownerRank][
							chunkWriteIdxs[static_cast<uint32_t>(ownerRank)]++] = localIdx;
					}

					if (isOuterOwned_ByLocalIdx[localIdx] == 0) { continue; }

					// halo destinations are re-tested on the outer subset
					const glm::vec3 position = positionAtLocalIdx(localIdx);
					if (sfcCells)
					{
						std::array<int, SFC_HILBERT_MAX_NEAR_RANKS> nearRanks{};
						std::array<bool, SFC_HILBERT_MAX_NEAR_RANKS> isSingleNear{};
						const uint32_t N_near = SfcNearRanks(
							*sfcCells, position, ownerRank, sfcCells->grid.storedHaloRadius,
							sfcCache, nearRanks, isSingleNear);
						for (uint32_t nearIdx = 0; nearIdx != N_near; nearIdx++)
						{
							const int haloRank = nearRanks[nearIdx];
							if (haloRank == rank)
							{
								localHaloDst[chunkWriteIdxs[N_ranks_U32 + rank_U32]++] = localIdx;
							}
							else
							{
								outputs.haloLocalIdxs_ByDstRank[haloRank][
									chunkWriteIdxs[N_ranks_U32 + static_cast<uint32_t>(haloRank)]++] = localIdx;
							}
						}
						continue;
					}
					for (const int haloRank : domainDecomp.NeighborRanks(ownerRank))
					{
						if (!haloExtentAABB_ByRank[haloRank].Contains(position)) { continue; }

						if (haloRank == rank)
						{
							localHaloDst[chunkWriteIdxs[N_ranks_U32 + rank_U32]++] = localIdx;
						}
						else
						{
							outputs.haloLocalIdxs_ByDstRank[haloRank][
								chunkWriteIdxs[N_ranks_U32 + static_cast<uint32_t>(haloRank)]++] = localIdx;
						}
					}
				}
			}
		});

		return true;
	}

} // namespace Dist
