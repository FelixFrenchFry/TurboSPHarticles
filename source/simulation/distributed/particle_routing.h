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
	// owned extent of the rank with the halo extent of every neighbor clipped off along the axis that removes the least
	// (owned particles strictly inside stay on the rank without halo destinations, empty for the cell regions of the SFC decomp)
	inline AABB InnerExtentAABB(const IDomainDecomp& domainDecomp, const int rank)
	{
		if (domainDecomp.SfcHilbertCellLookup()) { return AABB{}; }

		AABB innerExtentAABB = domainDecomp.OwnedExtentAABB(rank);
		for (const int haloRank : domainDecomp.NeighborRanks(rank))
		{
			innerExtentAABB = innerExtentAABB.ClippedOff(domainDecomp.HaloExtentAABB(haloRank));
		}
		return innerExtentAABB;
	}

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
