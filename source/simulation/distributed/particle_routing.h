// particle_routing.h
#pragma once

// external
#include <cstdint>
#include <vector>

// internal
#include "source/base/helpers.h"
#include "source/simulation/core/particle_types.h"
#include "domain_decomp.h"



namespace Dist
{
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
	};

	struct ParticleRouteOutputs
	{
		std::vector<std::vector<uint32_t>>& ownedLocalIdxs_ByDstRank;
		std::vector<std::vector<uint32_t>>& haloLocalIdxs_ByDstRank;
		uint32_t& N_keptOwned;
		std::vector<uint32_t>& localHaloLocalIdxs;
	};

	template <typename T>
	void EnsureVectorCapacityWithExtra(
		std::vector<T>& values,
		const uint64_t N_elements,
		const float extraAllocCapacityPct)
	{
		if (static_cast<uint64_t>(values.capacity()) >= N_elements) { return; }

		const uint64_t capacityTarget = Sim::CheckedCapacityWithSlack(
			N_elements,
			Base::ExtraPercent(N_elements, extraAllocCapacityPct),
			values.max_size(),
			"Redistribution scratch reserve");
		values.reserve(static_cast<size_t>(capacityTarget));
	}

	template <typename T>
	void ResizeVectorWithExtraCapacity(
		std::vector<T>& values,
		const uint64_t N_elements,
		const float extraAllocCapacityPct)
	{
		EnsureVectorCapacityWithExtra(values, N_elements, extraAllocCapacityPct);
		values.resize(N_elements);
	}

} // namespace Dist
