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
		std::vector<uint64_t> ownedWeightByUnitF;
		std::vector<uint64_t> ownedWeightByUnitB;
		std::vector<uint64_t> ownedWeightByUnitR;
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
		profile.ownedWeightByUnitF.assign(N_bins, 0);
		profile.ownedWeightByUnitB.assign(N_bins, 0);
		profile.ownedWeightByUnitR.assign(N_bins, 0);
	}

	// per-particle weights of the particle types under one load balance weight model, identical on every rank
	// (each type has a base weight plus one weight per neighbor of each type, B particles own no neighbor lists)
	struct ParticleTypeWeights
	{
		uint64_t weightF = 0;
		uint64_t weightFF = 0;
		uint64_t weightFB = 0;
		uint64_t weightFR = 0;
		uint64_t weightB = 0;
		uint64_t weightBF = 0;
		uint64_t weightBB = 0;
		uint64_t weightBR = 0;
		uint64_t weightR = 0;
		uint64_t weightRF = 0;
		uint64_t weightRB = 0;
		uint64_t weightRR = 0;
	};

	// true while the B particles carry no neighbor weights
	constexpr bool HasNoNeighborWeightsBoundary(const ParticleTypeWeights& weights)
	{
		return weights.weightBF == 0 && weights.weightBB == 0 && weights.weightBR == 0;
	}

	// memory weights count tenths of a byte
	inline constexpr uint64_t MEMORY_WEIGHT_UNITS_PER_BYTE = 10;

	// estimated memory per particle plus per neighbor list entry
	// NOTE: weights must be adjusted when the per-particle storage of the backends changes
	inline constexpr ParticleTypeWeights MEMORY_PARTICLE_WEIGHTS_CPU
	{
		// fields, search, counts + chunk headers of the FF, FB, FR lists
		.weightF = (72 + 30 + 10) * MEMORY_WEIGHT_UNITS_PER_BYTE, // = 112 B
		.weightFF = 11, // 1.1 B
		.weightFB = 64, // 6.4 B
		.weightFR = 64, // 6.4 B
		// fields, search
		.weightB = (28 + 14) * MEMORY_WEIGHT_UNITS_PER_BYTE, // = 42 B
		.weightBF = 0,
		.weightBB = 0,
		.weightBR = 0,
		// fields, search, counts + chunk headers of the RF, RB, RR lists, contact solver fields
		.weightR = (80 + 13 + 9 + 48) * MEMORY_WEIGHT_UNITS_PER_BYTE, // = 150 B
		.weightRF = 25, // 2.5 B
		.weightRB = 23, // 2.3 B
		.weightRR = 64 // 6.4 B
	};
	inline constexpr ParticleTypeWeights MEMORY_PARTICLE_WEIGHTS_GPU
	{
		// fields, search, counts + chunk metadata of the FF, FB, FR lists
		.weightF = (72 + 27 + 8) * MEMORY_WEIGHT_UNITS_PER_BYTE, // = 107 B
		.weightFF = 24, // 2.4 B
		.weightFB = 72, // 7.2 B
		.weightFR = 72, // 7.2 B
		// fields, cells
		.weightB = (28 + 2) * MEMORY_WEIGHT_UNITS_PER_BYTE, // = 30 B
		.weightBF = 0,
		.weightBB = 0,
		.weightBR = 0,
		// fields, search, counts + chunk metadata of the RF, RB, RR lists, contact solver fields
		.weightR = (80 + 5 + 8 + 60) * MEMORY_WEIGHT_UNITS_PER_BYTE, // = 153 B
		.weightRF = 70, // 7.0 B
		.weightRB = 25, // 2.5 B
		.weightRR = 72 // 7.2 B
	};

	// estimated relative compute cost per particle plus per neighbor list entry, an FF neighbor costs 1
	// NOTE: weights must be adjusted when the per-particle operations of the backends change
	inline constexpr ParticleTypeWeights COMPUTE_PARTICLE_WEIGHTS_CPU
	{
		.weightF = 20,
		.weightFF = 1,
		.weightFB = 6,
		.weightFR = 6,
		.weightB = 6,
		.weightBF = 0,
		.weightBB = 0,
		.weightBR = 0,
		.weightR = 40,
		.weightRF = 3,
		.weightRB = 3,
		.weightRR = 3
	};
	inline constexpr ParticleTypeWeights COMPUTE_PARTICLE_WEIGHTS_GPU
	{
		.weightF = 30,
		.weightFF = 1,
		.weightFB = 3,
		.weightFR = 3,
		.weightB = 5,
		.weightBF = 0,
		.weightBB = 0,
		.weightBR = 0,
		.weightR = 125,
		.weightRF = 2,
		.weightRB = 1,
		.weightRR = 3
	};
	static_assert(HasNoNeighborWeightsBoundary(MEMORY_PARTICLE_WEIGHTS_CPU) && HasNoNeighborWeightsBoundary(MEMORY_PARTICLE_WEIGHTS_GPU) &&
		HasNoNeighborWeightsBoundary(COMPUTE_PARTICLE_WEIGHTS_CPU) && HasNoNeighborWeightsBoundary(COMPUTE_PARTICLE_WEIGHTS_GPU),
		"B particles own no neighbor lists, their neighbor weights have to stay 0.");

	// default weights of the weight model on the backend (ComputeFit starts from the compute weights)
	inline ParticleTypeWeights ParticleTypeWeightsOf(
		const Base::LoadBalanceWeightModel weightModel,
		const Base::BackendType backendType)
	{
		const bool isCompute = weightModel != Base::LoadBalanceWeightModel::MemoryHeur;
		if (backendType == Base::BackendType::GPU)
		{
			return isCompute ? COMPUTE_PARTICLE_WEIGHTS_GPU : MEMORY_PARTICLE_WEIGHTS_GPU;
		}
		else // CPU
		{
			return isCompute ? COMPUTE_PARTICLE_WEIGHTS_CPU : MEMORY_PARTICLE_WEIGHTS_CPU;
		}
	}

	// weights of the F particles from their FF, FB, FR neighbor counts
	// (nullptr counts, or counts of a zero neighbor weight, leave out their neighbor term)
	inline ParticleWeightView ParticleWeightsFluid(
		const ParticleTypeWeights& weights,
		const uint16_t* nbrCountFF, const uint16_t* nbrCountFB, const uint16_t* nbrCountFR)
	{
		return ParticleWeightView
		{
			.weight = weights.weightF,
			.weightPerNbrF = weights.weightFF,
			.weightPerNbrB = weights.weightFB,
			.weightPerNbrR = weights.weightFR,
			.nbrCountF = weights.weightFF != 0 ? nbrCountFF : nullptr,
			.nbrCountB = weights.weightFB != 0 ? nbrCountFB : nullptr,
			.nbrCountR = weights.weightFR != 0 ? nbrCountFR : nullptr
		};
	}

	// weights of the B particles, which own no neighbor lists
	inline ParticleWeightView ParticleWeightsBoundary(const ParticleTypeWeights& weights)
	{
		return ParticleWeightView{ .weight = weights.weightB };
	}

	// weights of the R particles from their RF, RB, RR neighbor counts
	// (nullptr counts, or counts of a zero neighbor weight, leave out their neighbor term)
	inline ParticleWeightView ParticleWeightsRigid(
		const ParticleTypeWeights& weights,
		const uint16_t* nbrCountRF, const uint16_t* nbrCountRB, const uint16_t* nbrCountRR)
	{
		return ParticleWeightView
		{
			.weight = weights.weightR,
			.weightPerNbrF = weights.weightRF,
			.weightPerNbrB = weights.weightRB,
			.weightPerNbrR = weights.weightRR,
			.nbrCountF = weights.weightRF != 0 ? nbrCountRF : nullptr,
			.nbrCountB = weights.weightRB != 0 ? nbrCountRB : nullptr,
			.nbrCountR = weights.weightRR != 0 ? nbrCountRR : nullptr
		};
	}

	// neighbor counts of the owned particles of a rank, summed per neighbor list
	struct OwnedNeighborCountSums
	{
		uint64_t N_nbrsFF = 0;
		uint64_t N_nbrsFB = 0;
		uint64_t N_nbrsFR = 0;
		uint64_t N_nbrsRF = 0;
		uint64_t N_nbrsRB = 0;
		uint64_t N_nbrsRR = 0;
	};

	// summed weight of the owned particles of a rank, the same sum the repartition profile bins hold
	inline double OwnedParticleWeight(
		const ParticleTypeWeights& weights,
		const uint32_t N_ownedF, const uint32_t N_ownedB, const uint32_t N_ownedR,
		const OwnedNeighborCountSums& ownedNbrCounts)
	{
		return
			static_cast<double>(weights.weightF) * N_ownedF +
			static_cast<double>(weights.weightFF) * static_cast<double>(ownedNbrCounts.N_nbrsFF) +
			static_cast<double>(weights.weightFB) * static_cast<double>(ownedNbrCounts.N_nbrsFB) +
			static_cast<double>(weights.weightFR) * static_cast<double>(ownedNbrCounts.N_nbrsFR) +
			static_cast<double>(weights.weightB) * N_ownedB +
			static_cast<double>(weights.weightR) * N_ownedR +
			static_cast<double>(weights.weightRF) * static_cast<double>(ownedNbrCounts.N_nbrsRF) +
			static_cast<double>(weights.weightRB) * static_cast<double>(ownedNbrCounts.N_nbrsRB) +
			static_cast<double>(weights.weightRR) * static_cast<double>(ownedNbrCounts.N_nbrsRR);
	}

	// weight of every profile bin, the summed weights of its fluid, boundary, and rigid particles
	inline std::vector<uint64_t> WeightedProfileBins(const DomainDecompRepartitionProfile& profile)
	{
		const uint64_t N_bins = profile.ownedWeightByUnitF.size();
		if (profile.ownedWeightByUnitB.size() != N_bins || profile.ownedWeightByUnitR.size() != N_bins)
		{
			throw std::runtime_error("Cannot weight a repartition profile with inconsistent particle type bins.");
		}

		std::vector<uint64_t> weightByBin(N_bins);
		for (uint64_t binIdx = 0; binIdx != N_bins; binIdx++)
		{
			weightByBin[binIdx] =
				profile.ownedWeightByUnitF[binIdx] +
				profile.ownedWeightByUnitB[binIdx] +
				profile.ownedWeightByUnitR[binIdx];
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
