// orb_level_profile_accumulation.h
#pragma once

// external
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <tbb/blocked_range.h>
#include <tbb/combinable.h>
#include <tbb/parallel_for.h>

// internal
#include "source/simulation/distributed/domain_decomp.h"
#include "source/simulation/distributed/domain_decomp_host_device.h"



namespace Dist
{
	// node of an ORB tree level holding every position inside a box, -1 when it ends in a leaf above the level, -2 when a cut splits it
	inline int OrbLevelNodeOfBox(
		const OrbLevelProfileQuery& query,
		const float (&boxMin)[3],
		const float (&boxMax)[3])
	{
		int nodeIdx = 0;
		while (query.depth_ByNode[nodeIdx] < query.level)
		{
			const DomainDecompLookupOrbNode& node = query.nodes[nodeIdx];
			if (node.lowerNode < 0) { return -1; }

			if (boxMax[node.splitAxis] < node.splitPosition) { nodeIdx = node.lowerNode; }
			else if (!(boxMin[node.splitAxis] < node.splitPosition)) { nodeIdx = node.upperNode; }
			else { return -2; }
		}
		return nodeIdx;
	}

	// adds the weights of the particles of one particle type to the node histograms of an ORB level query, in parallel
	// (each worker keeps histograms only for the nodes it meets, merged into the level bins at the end)
	inline void AccumulateOrbLevelProfile(
		const OrbLevelProfileQuery& query,
		const std::span<const float> x,
		const std::span<const float> y,
		const std::span<const float> z,
		const ParticleWeightView& weights,
		std::vector<uint64_t>& weightBySlotAxisBin,
		const char* particleTypeName)
	{
		if (weights.IsZero() || x.empty()) { return; }

		// set by the binning loop at the root level, reported once it completes
		const bool isRootLevel = query.level == 0;
		std::atomic<bool> hasInvalidPosition{ false };

		const uint64_t N_slotBins = 3ull * query.N_binsPerAxis;
		struct WorkerBins
		{
			std::vector<std::pair<int32_t, std::vector<uint64_t>>> bins_BySlot;
		};
		tbb::combinable<WorkerBins> workers;

		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, x.size(), 4096),
			[&](const tbb::blocked_range<uint64_t>& range)
		{
			WorkerBins& worker = workers.local();
			int32_t cachedSlot = -1;
			uint64_t* cachedBins = nullptr;

			// a range inside one node skips the tree walk per particle
			float boxMin[3] = { x[range.begin()], y[range.begin()], z[range.begin()] };
			float boxMax[3] = { boxMin[0], boxMin[1], boxMin[2] };
			for (uint64_t i = range.begin(); i != range.end(); i++)
			{
				if (isRootLevel && (!std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i])))
				{
					hasInvalidPosition.store(true, std::memory_order_relaxed);
				}
				boxMin[0] = std::min(boxMin[0], x[i]);
				boxMax[0] = std::max(boxMax[0], x[i]);
				boxMin[1] = std::min(boxMin[1], y[i]);
				boxMax[1] = std::max(boxMax[1], y[i]);
				boxMin[2] = std::min(boxMin[2], z[i]);
				boxMax[2] = std::max(boxMax[2], z[i]);
			}
			const int rangeNodeIdx = OrbLevelNodeOfBox(query, boxMin, boxMax);
			if (rangeNodeIdx == -1) { return; }

			for (uint64_t i = range.begin(); i != range.end(); i++)
			{
				const int nodeIdx = rangeNodeIdx >= 0
					? rangeNodeIdx
					: OrbLevelNodeAtPosition(query.nodes.data(), query.depth_ByNode.data(), query.level, x[i], y[i], z[i]);
				if (nodeIdx < 0) { continue; }
				const int32_t slot = query.slot_ByNode[nodeIdx];
				if (slot < 0) { continue; }

				if (slot != cachedSlot)
				{
					cachedSlot = slot;
					cachedBins = nullptr;
					for (auto& [workerSlot, bins] : worker.bins_BySlot)
					{
						if (workerSlot == slot) { cachedBins = bins.data(); break; }
					}
					if (!cachedBins)
					{
						worker.bins_BySlot.emplace_back(slot, std::vector<uint64_t>(N_slotBins, 0));
						cachedBins = worker.bins_BySlot.back().second.data();
					}
				}

				const float coordinates[3] = { x[i], y[i], z[i] };
				const uint64_t particleWeight = weights.WeightOf(i);
				for (uint32_t axis = 0; axis < 3; axis++)
				{
					const uint32_t slotAxis = 3u * static_cast<uint32_t>(slot) + axis;
					const uint32_t bin = OrbLevelBinAtCoordinate(
						coordinates[axis],
						query.binMin_BySlotAxis[slotAxis],
						query.binWidthInv_BySlotAxis[slotAxis],
						query.N_binsPerAxis);
					cachedBins[axis * query.N_binsPerAxis + bin] += particleWeight;
				}
			}
		});

		if (hasInvalidPosition.load(std::memory_order_relaxed))
		{
			throw std::runtime_error(
				std::string("Cannot build an ORB level profile from an invalid ") +
				particleTypeName + " particle position.");
		}

		workers.combine_each([&](const WorkerBins& worker)
		{
			for (const auto& [slot, bins] : worker.bins_BySlot)
			{
				uint64_t* const slotBins = weightBySlotAxisBin.data() + static_cast<uint64_t>(slot) * N_slotBins;
				for (uint64_t bin = 0; bin != N_slotBins; bin++) { slotBins[bin] += bins[bin]; }
			}
		});
	}

} // namespace Dist
