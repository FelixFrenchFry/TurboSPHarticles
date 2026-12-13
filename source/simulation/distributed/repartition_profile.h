// repartition_profile.h
#pragma once

// external
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

// internal
#include "source/base/enum_hub.h"
#include "domain_decomp_host_device.h"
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

	// per-particle weights of the particle types under one load balance weight model, identical on every rank
	struct ParticleTypeWeights
	{
		uint64_t weightF = 0;
		uint64_t weightB = 0;
		uint64_t weightR = 0;
	};

	// estimated memory per particle in bytes, neighbor lists of bulk particles included
	// NOTE: weights must be adjusted when the per-particle storage of the backends changes
	inline constexpr ParticleTypeWeights MEMORY_PARTICLE_WEIGHTS_CPU
	{
		// fields, search, counts, chunk headers, FF dicts, FB + FR lists
		.weightF = 72 + 24 + 6 + 8 + 35 + 5, // = 150
		// fields, search
		.weightB = 28 + 12, // = 40
		// fields, search, counts, chunk headers, body index, RF + RB + RR lists
		.weightR = 80 + 12 + 6 + 6 + 4 + 4 * 22 // = 196
	};
	inline constexpr ParticleTypeWeights MEMORY_PARTICLE_WEIGHTS_GPU
	{
		// fields, counts, chunk metadata, sorted index, search arena, cells, FF lists, FB + FR lists
		.weightF = 72 + 6 + 2 + 4 + 20 + 5 + 73 + 8, // = 190
		// fields, cells
		.weightB = 28 + 2, // = 30
		// fields, counts, chunk metadata, sorted index, body index, search arena, RF + RB + RR lists
		.weightR = 68 + 6 + 2 + 4 + 4 + 27 + 4 * 22 // = 199
	};

	// estimated relative compute cost per particle
	// NOTE: weights must be adjusted when the per-particle operations of the backends change
	inline constexpr ParticleTypeWeights COMPUTE_PARTICLE_WEIGHTS_CPU
	{
		.weightF = 100,
		.weightB = 5,
		.weightR = 150
	};
	inline constexpr ParticleTypeWeights COMPUTE_PARTICLE_WEIGHTS_GPU
	{
		.weightF = 100,
		.weightB = 5,
		.weightR = 150
	};

	// default weights of the weight model on the backend
	inline ParticleTypeWeights ParticleTypeWeightsOf(
		const Base::LoadBalanceWeightModel weightModel,
		const Base::BackendType backendType)
	{
		const bool isCompute = weightModel == Base::LoadBalanceWeightModel::ComputeHeur;
		if (backendType == Base::BackendType::GPU)
		{
			return isCompute ? COMPUTE_PARTICLE_WEIGHTS_GPU : MEMORY_PARTICLE_WEIGHTS_GPU;
		}
		else // CPU
		{
			return isCompute ? COMPUTE_PARTICLE_WEIGHTS_CPU : MEMORY_PARTICLE_WEIGHTS_CPU;
		}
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
