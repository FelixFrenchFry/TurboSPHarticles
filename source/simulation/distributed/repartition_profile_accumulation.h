// repartition_profile_accumulation.h
#pragma once

// external
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <glm/vec3.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

// internal
#include "repartition_profile.h"



namespace Dist
{
	// adds the weights of the particles of one particle type to its profile bins in parallel
	inline void AccumulateRepartitionProfile(
		const DomainDecompParticlePositionView& particles,
		const ParticleWeightView& weights,
		const DomainDecompProfileBinning& binning,
		std::vector<uint64_t>& profileByUnit,
		const char* particleTypeName)
	{
		ValidateProfileBinning(binning);
		if (particles.x.size() != particles.y.size() || particles.x.size() != particles.z.size())
		{
			throw std::runtime_error(
				std::string("Cannot build a repartition profile with inconsistent ") +
				particleTypeName + " particle positions.");
		}

		const glm::vec3 globalMin = binning.globalBounds.min;
		const glm::vec3 extents = binning.globalBounds.max - binning.globalBounds.min;
		const std::array<uint32_t, 3>& binCounts = binning.binCountByAxis;
		const float cellLengthInv = binning.cellLengthInv;
		const std::array<uint32_t, 3>& N_cells = binning.N_cells_ByAxis;
		const uint32_t cellBlockBits = binning.cellBlockBits;

		// set by the binning loop, reported once it completes
		std::atomic<bool> hasInvalidPosition{ false };

		// bins shared across threads take atomic adds
		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, particles.x.size()),
			[&](const tbb::blocked_range<uint64_t>& range)
		{
			for (uint64_t localIdx = range.begin(); localIdx != range.end(); localIdx++)
			{
				const float xCoordinate = particles.x[localIdx];
				const float yCoordinate = particles.y[localIdx];
				const float zCoordinate = particles.z[localIdx];
				if (!std::isfinite(xCoordinate) || !std::isfinite(yCoordinate) || !std::isfinite(zCoordinate))
				{
					hasInvalidPosition.store(true, std::memory_order_relaxed);
					continue;
				}

				const uint32_t binX = binning.isCellGrid
					? ProfileCellBinAtPosition(xCoordinate, globalMin.x, cellLengthInv, N_cells[0], cellBlockBits)
					: ProfileBinAtPosition(xCoordinate, globalMin.x, extents.x, binCounts[0]);
				const uint32_t binY = binning.isCellGrid
					? ProfileCellBinAtPosition(yCoordinate, globalMin.y, cellLengthInv, N_cells[1], cellBlockBits)
					: ProfileBinAtPosition(yCoordinate, globalMin.y, extents.y, binCounts[1]);
				const uint32_t binZ = binning.isCellGrid
					? ProfileCellBinAtPosition(zCoordinate, globalMin.z, cellLengthInv, N_cells[2], cellBlockBits)
					: ProfileBinAtPosition(zCoordinate, globalMin.z, extents.z, binCounts[2]);
				const uint64_t particleWeight = weights.WeightOf(localIdx);
				if (binning.isPerAxisHistogram)
				{
					std::atomic_ref<uint64_t>{ profileByUnit[binX] }.fetch_add(particleWeight, std::memory_order_relaxed);
					std::atomic_ref<uint64_t>{ profileByUnit[static_cast<uint64_t>(binCounts[0]) + binY] }
						.fetch_add(particleWeight, std::memory_order_relaxed);
					std::atomic_ref<uint64_t>{ profileByUnit[static_cast<uint64_t>(binCounts[0]) + binCounts[1] + binZ] }
						.fetch_add(particleWeight, std::memory_order_relaxed);
					continue;
				}
				std::atomic_ref<uint64_t>{ profileByUnit[(static_cast<uint64_t>(binX) * binCounts[1] + binY) * binCounts[2] + binZ] }
					.fetch_add(particleWeight, std::memory_order_relaxed);
			}
		});

		if (hasInvalidPosition.load(std::memory_order_relaxed))
		{
			throw std::runtime_error(
				std::string("Cannot build a repartition profile from an invalid ") +
				particleTypeName + " particle position.");
		}
	}

} // namespace Dist
