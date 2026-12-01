// repartition_profile.h
#pragma once

// external
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// internal
#include "domain_geometry.h"



namespace Dist
{
	// positions of the owned particles used to build repartition profiles
	struct DomainDecompParticlePositionView
	{
		std::span<const float> x;
		std::span<const float> y;
		std::span<const float> z;
	};

	// local strategy-defined spatial weights split by owned particle type
	struct DomainDecompRepartitionProfile
	{
		std::vector<uint64_t> ownedFluidByUnit;
		std::vector<uint64_t> ownedBoundaryByUnit;
		std::vector<uint64_t> ownedRigidByUnit;
	};

	// fixed-resolution profile bins over the global domain, row-major over x, y, z
	// (an axis with one bin is not split by the strategy)
	struct DomainDecompProfileBinning
	{
		AABB globalBounds;
		std::array<uint32_t, 3> binCountByAxis{ 1, 1, 1 };

		// one 1D histogram per axis instead of the grid, the x bins, then the y bins, then the z bins
		bool isPerAxisHistogram = false;

		uint64_t BinCount() const
		{
			if (isPerAxisHistogram)
			{
				return static_cast<uint64_t>(binCountByAxis[0]) + binCountByAxis[1] + binCountByAxis[2];
			}
			return static_cast<uint64_t>(binCountByAxis[0]) * binCountByAxis[1] * binCountByAxis[2];
		}
	};

	// profile bin containing the coordinate on one axis
	inline uint32_t ProfileBinAtPosition(
		const float position,
		const float axisMin,
		const float axisExtent,
		const uint32_t binCountPerAxis)
	{
		// positions outside the global domain fall into the nearest bin
		const double normalizedCoordinate = std::clamp(
			static_cast<double>(position - axisMin) / static_cast<double>(axisExtent),
			0.0, 1.0);

		return std::min(
			static_cast<uint32_t>(normalizedCoordinate * binCountPerAxis),
			binCountPerAxis - 1);
	}

	inline void ValidateProfileBinning(const DomainDecompProfileBinning& binning)
	{
		const glm::vec3 extents = binning.globalBounds.max - binning.globalBounds.min;
		for (int axis = 0; axis < 3; axis++)
		{
			if (!std::isfinite(extents[axis]) || extents[axis] <= 0.0f)
			{
				throw std::runtime_error("Cannot build a repartition profile from an invalid global extent.");
			}
		}
	}

	// zeroes the profile of every particle type at the size of the binning
	inline void ResetRepartitionProfile(
		const DomainDecompProfileBinning& binning,
		DomainDecompRepartitionProfile& profile)
	{
		const uint64_t N_bins = binning.BinCount();
		profile.ownedFluidByUnit.assign(N_bins, 0);
		profile.ownedBoundaryByUnit.assign(N_bins, 0);
		profile.ownedRigidByUnit.assign(N_bins, 0);
	}

	// adds the particles of one particle type to its profile bins
	inline void AccumulateRepartitionProfile(
		const DomainDecompParticlePositionView& particles,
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
		for (uint64_t localIdx = 0; localIdx != particles.x.size(); localIdx++)
		{
			const float xCoordinate = particles.x[localIdx];
			const float yCoordinate = particles.y[localIdx];
			const float zCoordinate = particles.z[localIdx];
			if (!std::isfinite(xCoordinate) || !std::isfinite(yCoordinate) || !std::isfinite(zCoordinate))
			{
				throw std::runtime_error(
					std::string("Cannot build a repartition profile from an invalid ") +
					particleTypeName + " particle position.");
			}

			const uint32_t binX = ProfileBinAtPosition(xCoordinate, globalMin.x, extents.x, binCounts[0]);
			const uint32_t binY = ProfileBinAtPosition(yCoordinate, globalMin.y, extents.y, binCounts[1]);
			const uint32_t binZ = ProfileBinAtPosition(zCoordinate, globalMin.z, extents.z, binCounts[2]);
			if (binning.isPerAxisHistogram)
			{
				profileByUnit[binX] += 1;
				profileByUnit[static_cast<uint64_t>(binCounts[0]) + binY] += 1;
				profileByUnit[static_cast<uint64_t>(binCounts[0]) + binCounts[1] + binZ] += 1;
				continue;
			}
			profileByUnit[(static_cast<uint64_t>(binX) * binCounts[1] + binY) * binCounts[2] + binZ] += 1;
		}
	}

	// span from the first occupied bin of a 1D histogram to the last
	inline float WeightedAxisExtent(const std::vector<uint64_t>& axisWeightByBin, const float binLength)
	{
		const auto first = std::find_if(axisWeightByBin.begin(), axisWeightByBin.end(),
			[](const uint64_t binWeight) { return binWeight > 0; });
		if (first == axisWeightByBin.end()) { return 0.0f; }

		const auto last = std::find_if(axisWeightByBin.rbegin(), axisWeightByBin.rend(),
			[](const uint64_t binWeight) { return binWeight > 0; });
		const int64_t N_weightedBins = (axisWeightByBin.rend() - last) - (first - axisWeightByBin.begin());

		return static_cast<float>(N_weightedBins) * binLength;
	}

} // namespace Dist
