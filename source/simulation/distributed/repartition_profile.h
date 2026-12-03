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
#include "source/base/enum_hub.h"
#include "domain_geometry.h"
#include "layouts/sfc_hilbert_cells.h"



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

		// bins of 2^cellBlockBits cells per axis of the cube cell grid at globalBounds.min,
		// instead of equal parts of globalBounds
		bool isCellGrid = false;
		float cellLengthInv = 0.0f;
		std::array<uint32_t, 3> N_cells_ByAxis{ 1, 1, 1 };
		uint32_t cellBlockBits = 0;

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
			static_cast<double>(position - axisMin) / static_cast<double>(axisExtent), 0.0, 1.0);

		return std::min(
			static_cast<uint32_t>(normalizedCoordinate * binCountPerAxis),
			binCountPerAxis - 1);
	}

	// profile bin of the cell grid containing the coordinate on one axis
	// (the block of the cell from SfcCellCoordinate)
	inline uint32_t ProfileCellBinAtPosition(
		const float position,
		const float axisMin,
		const float cellLengthInv,
		const uint32_t N_cells,
		const uint32_t cellBlockBits)
	{
		return SfcCellCoordinate(position, axisMin, cellLengthInv, N_cells) >> cellBlockBits;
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
		const float cellLengthInv = binning.cellLengthInv;
		const std::array<uint32_t, 3>& N_cells = binning.N_cells_ByAxis;
		const uint32_t cellBlockBits = binning.cellBlockBits;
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

			const uint32_t binX = binning.isCellGrid
				? ProfileCellBinAtPosition(xCoordinate, globalMin.x, cellLengthInv, N_cells[0], cellBlockBits)
				: ProfileBinAtPosition(xCoordinate, globalMin.x, extents.x, binCounts[0]);
			const uint32_t binY = binning.isCellGrid
				? ProfileCellBinAtPosition(yCoordinate, globalMin.y, cellLengthInv, N_cells[1], cellBlockBits)
				: ProfileBinAtPosition(yCoordinate, globalMin.y, extents.y, binCounts[1]);
			const uint32_t binZ = binning.isCellGrid
				? ProfileCellBinAtPosition(zCoordinate, globalMin.z, cellLengthInv, N_cells[2], cellBlockBits)
				: ProfileBinAtPosition(zCoordinate, globalMin.z, extents.z, binCounts[2]);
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

	// per-particle weights of the particle types under one load balance weight model
	struct ParticleTypeWeights
	{
		uint64_t weightF = 0;
		uint64_t weightB = 0;
		uint64_t weightR = 0;
	};

	// estimated relative memory usage per particle
	inline constexpr ParticleTypeWeights MEMORY_PARTICLE_WEIGHTS{ .weightF = 100, .weightB = 20, .weightR = 100 };

	// estimated relative compute cost per particle
	inline constexpr ParticleTypeWeights COMPUTE_PARTICLE_WEIGHTS{ .weightF = 100, .weightB = 5, .weightR = 25 };

	// the disabled model keeps the memory weights for the startup decomp, time measured uses the compute weights
	inline ParticleTypeWeights ParticleTypeWeightsOf(const Base::LoadBalanceWeightModel weightModel)
	{
		return weightModel == Base::LoadBalanceWeightModel::ComputeWeighted ||
			weightModel == Base::LoadBalanceWeightModel::ComputeTimeCalibrated
			? COMPUTE_PARTICLE_WEIGHTS
			: MEMORY_PARTICLE_WEIGHTS;
	}

	// weight of every profile bin, the weighted sum of its fluid, boundary, and rigid particles
	inline std::vector<uint64_t> WeightedProfileBins(
		const DomainDecompRepartitionProfile& profile,
		const ParticleTypeWeights& weights)
	{
		const uint64_t N_bins = profile.ownedFluidByUnit.size();
		if (profile.ownedBoundaryByUnit.size() != N_bins || profile.ownedRigidByUnit.size() != N_bins)
		{
			throw std::runtime_error("Cannot weight a repartition profile with inconsistent particle type bins.");
		}

		std::vector<uint64_t> weightByBin(N_bins);
		for (uint64_t binIdx = 0; binIdx != N_bins; binIdx++)
		{
			weightByBin[binIdx] =
				weights.weightF * profile.ownedFluidByUnit[binIdx] +
				weights.weightB * profile.ownedBoundaryByUnit[binIdx] +
				weights.weightR * profile.ownedRigidByUnit[binIdx];
		}
		return weightByBin;
	}

	// percentage of a 1D histogram's weight left out at each end by the weighted axis spread
	inline constexpr uint64_t PROFILE_SPREAD_TAIL_PERCENT = 1;

	// span between the bins where PROFILE_SPREAD_TAIL_PERCENT and 100 - PROFILE_SPREAD_TAIL_PERCENT
	// percent of a 1D histogram's weight is reached
	inline float WeightedAxisSpread(const std::vector<uint64_t>& axisWeightByBin, const float binLength)
	{
		uint64_t totalWeight = 0;
		for (const uint64_t binWeight : axisWeightByBin) { totalWeight += binWeight; }
		if (totalWeight == 0) { return 0.0f; }

		const uint64_t tailWeight = totalWeight / 100 * PROFILE_SPREAD_TAIL_PERCENT;
		const uint64_t N_bins = axisWeightByBin.size();
		uint64_t firstBin = 0;
		for (uint64_t cumulativeWeight = 0; firstBin != N_bins; firstBin++)
		{
			cumulativeWeight += axisWeightByBin[firstBin];
			if (cumulativeWeight > tailWeight) { break; }
		}
		uint64_t lastBin = N_bins - 1;
		for (uint64_t cumulativeWeight = 0; lastBin != 0; lastBin--)
		{
			cumulativeWeight += axisWeightByBin[lastBin];
			if (cumulativeWeight > tailWeight) { break; }
		}

		return static_cast<float>(lastBin >= firstBin ? lastBin - firstBin + 1 : 1) * binLength;
	}

} // namespace Dist
