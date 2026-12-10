// particle_routing.h
#pragma once

// external
#include <cstdint>
#include <vector>

// internal
#include "source/base/helpers.h"
#include "source/simulation/core/particle_types.h"



namespace Dist
{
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
