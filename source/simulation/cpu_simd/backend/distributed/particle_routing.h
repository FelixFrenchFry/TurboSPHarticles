// particle_routing.h
#pragma once

// external
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <glm/vec3.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

// internal
#include "source/base/helpers.h"
#include "source/base/parallel_checks.h"
#include "source/simulation/core/particle_types.h"
#include "source/simulation/distributed/domain_decomp.h"
#include "source/simulation/distributed/parallel_utils.h"
#include "source/simulation/distributed/particle_routing.h"
#include "source/simulation/sync/state_sim.h"



namespace Dist
{
	// owned particles routed per chunk, so workers fill disjoint output ranges
	// TODO: fine-tune chunk size by trying out 1024, 2048, 4096, 8192, 16384, 32768?
	inline constexpr uint32_t PARTICLE_ROUTING_CHUNK_SIZE = 4096;

	// route kinds counted per chunk, departing owned particles then halo routes
	inline constexpr uint32_t ROUTE_KIND_DEPARTING = 0;
	inline constexpr uint32_t ROUTE_KIND_HALO = 1;
	inline constexpr uint32_t N_ROUTE_KINDS = 2;

	// route flags of one owned particle, set by the counting pass
	inline constexpr uint8_t ROUTE_FLAG_DEPARTING = 1;
	inline constexpr uint8_t ROUTE_FLAG_OUTER = 2;

	// routes of the owned particles of one species, as local indices grouped into send segments in owned index order
	// (segment 2 * dstRank owned, 2 * dstRank + 1 halo, both empty for this rank, then the local halos)
	struct ParticleRoutes
	{
		std::vector<uint32_t> packLocalIdxs;
		std::vector<uint32_t> sendSegmentBegins; // one begin per segment, then the route count
		std::vector<uint32_t> departingLocalIdxs; // ascending
		uint32_t N_keptOwned = 0;
	};

	// reusable scratch for parallel owned-particle routing
	struct ParticleRoutingWorkBuffers
	{
		// per chunk route kind counts and write offsets, indexed by [chunkIdx * N_ROUTE_KINDS + routeKind]
		std::vector<uint32_t> routeCounts_ByChunkKind;
		std::vector<uint32_t> routeWriteOffsets_ByChunkKind;
		std::vector<uint32_t> routeTotals_ByKind;

		// route flags of the counting pass, indexed by owned index
		std::vector<uint8_t> routeFlags_ByOwnedIdx;

		// owner ranks of the departing particles, then the halo routes, all in owned index order
		std::vector<int> departingOwnerRanks;
		std::vector<int> haloDstRanks;
		std::vector<uint32_t> haloLocalIdxs;

		// write positions of the send segments while grouping the routes
		std::vector<uint32_t> sendSegmentWriteIdxs;

		// rank halo bounds re-read by the halo destination test of every routed particle
		std::vector<AABB> haloExtentAABB_ByRank;

		// owned particles strictly inside skip the owner lookup and the halo destination tests
		AABB innerExtentAABB;
	};

	template <bool CheckFinitePosition, typename PositionAtLocalIdx>
	bool RouteOwnedParticleIndices_Parallel(
		const uint32_t N_owned,
		const PositionAtLocalIdx& positionAtLocalIdx,
		ParticleRoutes& outputs,
		ParticleRoutingWorkBuffers& workBuffers,
		const IDomainDecomp& domainDecomp,
		const int rank, const int N_ranks,
		const float extraAllocCapacityPct,
		const char* const particleTypeName,
		std::string* failMsg)
	{
		if (workBuffers.haloExtentAABB_ByRank.size() != static_cast<uint64_t>(N_ranks))
		{
			if (failMsg) { *failMsg = std::string(particleTypeName) + " particle routing halo bounds do not match the rank count."; }
			return false;
		}

		const uint32_t N_chunks = N_owned > 0
			? 1 + (N_owned - 1) / PARTICLE_ROUTING_CHUNK_SIZE
			: 0;
		const uint64_t N_chunkKinds = static_cast<uint64_t>(N_chunks) * N_ROUTE_KINDS;

		Base::ResizeGrowScratchVector(
			workBuffers.routeCounts_ByChunkKind,
			N_chunkKinds,
			extraAllocCapacityPct);
		Base::ResizeGrowScratchVector(
			workBuffers.routeWriteOffsets_ByChunkKind,
			N_chunkKinds,
			extraAllocCapacityPct);
		Base::ResizeGrowScratchVector(
			workBuffers.routeTotals_ByKind,
			N_ROUTE_KINDS,
			extraAllocCapacityPct);
		Base::ResizeGrowScratchVector(
			workBuffers.routeFlags_ByOwnedIdx,
			N_owned,
			extraAllocCapacityPct);

		// filled when the domain decomp is set
		const std::vector<AABB>& haloExtentAABB_ByRank =
			workBuffers.haloExtentAABB_ByRank;
		const AABB& innerExtentAABB = workBuffers.innerExtentAABB;

		// cell regions replace the halo boxes
		const SfcHilbertCells* const sfcCells = domainDecomp.SfcHilbertCellLookup();

		// particles inside the own box keep this rank without an owner lookup
		const AABB ownedExtentAABB = sfcCells ? AABB{} : domainDecomp.OwnedExtentAABB(rank);
		const auto OwnerRankAt = [&](const glm::vec3& position, SfcCellOwnerCache& sfcCache)
		{
			if (ownedExtentAABB.ContainsHalfOpen(position)) { return rank; }
			return sfcCells
				? SfcOwnerRank(*sfcCells, position, sfcCache)
				: domainDecomp.OwnerRank(position);
		};

		// every neighbor halo of the owner holding the position, boundaries inclusive like the solver exchange plan
		const auto ForEachHaloRank = [&](
			const glm::vec3& position, const int ownerRank, SfcCellOwnerCache& sfcCache, const auto& onHaloRank)
		{
			if (sfcCells)
			{
				std::array<int, SFC_HILBERT_MAX_NEAR_RANKS> nearRanks{};
				std::array<bool, SFC_HILBERT_MAX_NEAR_RANKS> isSingleNear{};
				const uint32_t N_near = SfcNearRanks(
					*sfcCells, position, ownerRank, sfcCells->grid.storedHaloRadius,
					sfcCache, nearRanks, isSingleNear);
				for (uint32_t nearIdx = 0; nearIdx != N_near; nearIdx++) { onHaloRank(nearRanks[nearIdx]); }
				return;
			}
			for (const int haloRank : domainDecomp.NeighborRanks(ownerRank))
			{
				if (!haloExtentAABB_ByRank[haloRank].Contains(position)) { continue; }
				onHaloRank(haloRank);
			}
		};

		// first failure seen by the counting pass, reported once it completes
		std::atomic<const char*> routeFailMsg{ nullptr };

		// decide the new owner and the halo destinations of every owned particle
		// (counted per chunk, flagged per particle, the owner of a flagged particle found again by the listing)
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
					workBuffers.routeCounts_ByChunkKind.data() +
					static_cast<uint64_t>(chunkIdx) * N_ROUTE_KINDS;
				std::fill(chunkCounts, chunkCounts + N_ROUTE_KINDS, uint32_t{ 0 });
				SfcCellOwnerCache sfcCache;

				for (uint32_t ownedIdx = beginOwnedIdx; ownedIdx != endOwnedIdx; ownedIdx++)
				{
					const glm::vec3 position = positionAtLocalIdx(ownedIdx);
					// particles strictly inside the inner box stay on this rank without halo destinations
					if (innerExtentAABB.ContainsStrictly(position))
					{
						workBuffers.routeFlags_ByOwnedIdx[ownedIdx] = 0;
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
					const int ownerRank = OwnerRankAt(position, sfcCache);
					if (ownerRank < 0 || ownerRank >= N_ranks)
					{
						routeFailMsg.store(
							" particle owner rank is out of range.", std::memory_order_relaxed);
						continue;
					}

					uint8_t routeFlags = 0;
					if (ownerRank != rank)
					{
						routeFlags |= ROUTE_FLAG_DEPARTING;
						chunkCounts[ROUTE_KIND_DEPARTING]++;
					}
					ForEachHaloRank(position, ownerRank, sfcCache, [&]([[maybe_unused]] const int haloRank)
					{
						#if defined(_DEBUG)
						if (haloRank < 0 || haloRank >= N_ranks || haloRank == ownerRank)
						{
							routeFailMsg.store(
								" halo destination rank is invalid.", std::memory_order_relaxed);
							return;
						}
						#endif

						routeFlags |= ROUTE_FLAG_OUTER;
						chunkCounts[ROUTE_KIND_HALO]++;
					});
					workBuffers.routeFlags_ByOwnedIdx[ownedIdx] = routeFlags;
				}
			}
		});

		if (const char* const routeFail = routeFailMsg.load(std::memory_order_relaxed))
		{
			if (failMsg) { *failMsg = std::string(particleTypeName) + routeFail; }
			return false;
		}

		PrefixCountsByChunkAndBucket_ParallelScan(
			workBuffers.routeCounts_ByChunkKind,
			workBuffers.routeWriteOffsets_ByChunkKind,
			workBuffers.routeTotals_ByKind,
			N_chunks,
			N_ROUTE_KINDS);

		const uint32_t N_departing = workBuffers.routeTotals_ByKind[ROUTE_KIND_DEPARTING];
		const uint32_t N_haloRoutes = workBuffers.routeTotals_ByKind[ROUTE_KIND_HALO];
		Base::ResizeScratchVector(outputs.departingLocalIdxs, N_departing, extraAllocCapacityPct);
		Base::ResizeScratchVector(workBuffers.departingOwnerRanks, N_departing, extraAllocCapacityPct);
		Base::ResizeScratchVector(workBuffers.haloDstRanks, N_haloRoutes, extraAllocCapacityPct);
		Base::ResizeScratchVector(workBuffers.haloLocalIdxs, N_haloRoutes, extraAllocCapacityPct);

		// list the departing particles, then the halo routes of the outer ones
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
					workBuffers.routeWriteOffsets_ByChunkKind.data() +
					static_cast<uint64_t>(chunkIdx) * N_ROUTE_KINDS;
				SfcCellOwnerCache sfcCache;

				for (uint32_t ownedIdx = beginOwnedIdx; ownedIdx != endOwnedIdx; ownedIdx++)
				{
					const uint8_t routeFlags = workBuffers.routeFlags_ByOwnedIdx[ownedIdx];
					if (routeFlags == 0) { continue; }

					const glm::vec3 position = positionAtLocalIdx(ownedIdx);
					const int ownerRank = OwnerRankAt(position, sfcCache);
					if (routeFlags & ROUTE_FLAG_DEPARTING)
					{
						const uint32_t departingIdx = chunkWriteIdxs[ROUTE_KIND_DEPARTING]++;
						outputs.departingLocalIdxs[departingIdx] = ownedIdx;
						workBuffers.departingOwnerRanks[departingIdx] = ownerRank;
					}
					if (!(routeFlags & ROUTE_FLAG_OUTER)) { continue; }

					ForEachHaloRank(position, ownerRank, sfcCache, [&](const int haloRank)
					{
						const uint32_t haloRouteIdx = chunkWriteIdxs[ROUTE_KIND_HALO]++;
						workBuffers.haloDstRanks[haloRouteIdx] = haloRank;
						workBuffers.haloLocalIdxs[haloRouteIdx] = ownedIdx;
					});
				}
			}
		});

		// group the routes into the send segments, per destination rank owned then halo, then the local halos
		// (a stable counting sort, which keeps the owned index order within each segment)
		const uint64_t N_segments = 2 * static_cast<uint64_t>(N_ranks) + 1;
		const uint64_t localHaloSegment = N_segments - 1;
		const auto HaloSegment = [&](const int haloRank)
		{
			return haloRank == rank ? localHaloSegment : 2 * static_cast<uint64_t>(haloRank) + 1;
		};
		std::vector<uint32_t>& sendSegmentBegins = outputs.sendSegmentBegins;
		Base::ResizeScratchVector(sendSegmentBegins, N_segments + 1, extraAllocCapacityPct);
		std::fill(sendSegmentBegins.begin(), sendSegmentBegins.end(), uint32_t{ 0 });
		for (uint32_t departingIdx = 0; departingIdx != N_departing; departingIdx++)
		{
			sendSegmentBegins[2 * static_cast<uint64_t>(workBuffers.departingOwnerRanks[departingIdx]) + 1]++;
		}
		for (uint32_t haloRouteIdx = 0; haloRouteIdx != N_haloRoutes; haloRouteIdx++)
		{
			sendSegmentBegins[HaloSegment(workBuffers.haloDstRanks[haloRouteIdx]) + 1]++;
		}
		for (uint64_t segmentIdx = 0; segmentIdx != N_segments; segmentIdx++)
		{
			sendSegmentBegins[segmentIdx + 1] += sendSegmentBegins[segmentIdx];
		}

		Base::ResizeScratchVector(outputs.packLocalIdxs, sendSegmentBegins.back(), extraAllocCapacityPct);
		Base::ResizeGrowScratchVector(workBuffers.sendSegmentWriteIdxs, N_segments, extraAllocCapacityPct);
		std::copy(sendSegmentBegins.begin(), sendSegmentBegins.begin() + N_segments, workBuffers.sendSegmentWriteIdxs.begin());
		for (uint32_t departingIdx = 0; departingIdx != N_departing; departingIdx++)
		{
			const uint64_t segmentIdx = 2 * static_cast<uint64_t>(workBuffers.departingOwnerRanks[departingIdx]);
			outputs.packLocalIdxs[workBuffers.sendSegmentWriteIdxs[segmentIdx]++] = outputs.departingLocalIdxs[departingIdx];
		}
		for (uint32_t haloRouteIdx = 0; haloRouteIdx != N_haloRoutes; haloRouteIdx++)
		{
			const uint64_t segmentIdx = HaloSegment(workBuffers.haloDstRanks[haloRouteIdx]);
			outputs.packLocalIdxs[workBuffers.sendSegmentWriteIdxs[segmentIdx]++] = workBuffers.haloLocalIdxs[haloRouteIdx];
		}
		outputs.N_keptOwned = N_owned - N_departing;

		return true;
	}

	// sparse compaction construction, filling the slots of departing owned particles
	// inside the retained prefix with the retained particles above it
	inline bool BuildCompactionMoves(
		const uint32_t N_oldOwned,
		const uint32_t N_oldLocal,
		const uint32_t N_retained,
		const std::vector<uint32_t>& departingOldLocalIdxs,
		std::vector<Sync::ParticleCompactionMove>& compactionMoves,
		const float extraAllocCapacityPct,
		std::string* failMsg)
	{
		if (N_oldOwned > N_oldLocal || N_retained > N_oldOwned)
		{
			if (failMsg) { *failMsg = "Retained particle count exceeds old local particle count."; }
			return false;
		}

		// the departing owned particles come in ascending old local index order
		if (static_cast<uint64_t>(N_retained) + departingOldLocalIdxs.size() != N_oldOwned)
		{
			if (failMsg) { *failMsg = "Retained and departing particle counts do not cover the old owned particles."; }
			return false;
		}
		const uint32_t N_departing = static_cast<uint32_t>(departingOldLocalIdxs.size());

		if (N_departing > 0 && departingOldLocalIdxs.back() >= N_oldOwned)
		{
			if (failMsg) { *failMsg = "Departing particle local index is invalid or duplicated."; }
			return false;
		}

		#if defined(_DEBUG)
		// exhaustively validate that no particle departs twice
		if (Check::CountAdjacentViolations(
			0,
			N_departing,
			[&](const uint32_t previousIdx, const uint32_t currentIdx)
			{
				return departingOldLocalIdxs[previousIdx] >= departingOldLocalIdxs[currentIdx];
			}) != 0)
		{
			if (failMsg) { *failMsg = "Departing particle local index is invalid or duplicated."; }
			return false;
		}
		#endif

		// departing particles inside the retained prefix leave the holes, which precede the departing tail
		const uint32_t N_holes = static_cast<uint32_t>(
			std::lower_bound(
				departingOldLocalIdxs.begin(),
				departingOldLocalIdxs.end(),
				N_retained) - departingOldLocalIdxs.begin());

		ResizeVectorWithExtraCapacity(
			compactionMoves,
			N_holes,
			extraAllocCapacityPct);

		// holes in order take the retained particles of the old tail from the top down, skipping its departing particles
		uint32_t sourceOldLocalIdx = N_oldOwned;
		uint32_t departingIdx = N_departing;
		for (uint32_t holeIdx = 0; holeIdx != N_holes; holeIdx++)
		{
			sourceOldLocalIdx--;
			while (departingIdx > N_holes &&
				departingOldLocalIdxs[departingIdx - 1] == sourceOldLocalIdx)
			{
				departingIdx--;
				sourceOldLocalIdx--;
			}

			compactionMoves[holeIdx] = {
				.newLocalIdx = departingOldLocalIdxs[holeIdx],
				.oldLocalIdx = sourceOldLocalIdx };
		}

		return true;
	}

} // namespace Dist
