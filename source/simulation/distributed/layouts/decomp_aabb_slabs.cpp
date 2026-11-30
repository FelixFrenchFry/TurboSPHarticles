// decomp_aabb_slabs.cpp

// external
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

// internal
#include "decomp_aabb_slabs.h"



using namespace Dist;

void Decomp_AABB_Slabs::Build(const DomainDecompInput& input)
{
	if (!input.globalBounds.IsValid())
	{
		throw std::runtime_error(
			"Cannot build Decomp_AABB_Slabs with invalid global domain bounds.");
	}
	if (input.haloRadius <= 0.0f)
	{
		throw std::runtime_error(
			"Cannot build Decomp_AABB_Slabs with a non-positive halo radius.");
	}
	if (input.N_ranks <= 0)
	{
		throw std::runtime_error(
			"Cannot build Decomp_AABB_Slabs for non-positive rank count.");
	}

	// initially built uniformly sized AABB slabs (one per rank)
	slabLayout_.Build(
		input.globalBounds,
		input.haloRadius,
		input.N_ranks,
		SPLIT_AXIS,
		MakeUniformSlabSplitPositions(
			input.globalBounds, input.N_ranks, SPLIT_AXIS));
}

const AABB& Decomp_AABB_Slabs::GlobalExtentAABB() const
{
	return slabLayout_.GlobalExtentAABB();
}

int Decomp_AABB_Slabs::OwnerRank(const glm::vec3& position) const
{
	return slabLayout_.OwnerRank(position);
}

const std::vector<int>& Decomp_AABB_Slabs::NeighborRanks(const int rank) const
{
	return slabLayout_.NeighborRanks(rank);
}

AABB Decomp_AABB_Slabs::OwnedExtentAABB(const int rank) const
{
	return slabLayout_.OwnedExtentAABB(rank);
}

AABB Decomp_AABB_Slabs::HaloExtentAABB(const int rank) const
{
	return slabLayout_.HaloExtentAABB(rank);
}

bool Decomp_AABB_Slabs::IsValidForRankCount(const int N_ranks) const
{
	return slabLayout_.IsValidForRankCount(N_ranks);
}

void Decomp_AABB_Slabs::FillProfileBinning(DomainDecompProfileBinning& binning) const
{
	// one fixed-resolution histogram along the split axis over the global domain
	binning = {};
	binning.globalBounds = slabLayout_.GlobalExtentAABB();
	binning.binCountByAxis[SPLIT_AXIS] = PROFILE_BIN_COUNT;
}

void Decomp_AABB_Slabs::Repartition(
	const DomainDecompRepartitionProfile& profile,
	const std::span<const double> loadByRank,
	const Base::LoadBalanceWeightModel weightModel)
{
	if (weightModel != Base::LoadBalanceWeightModel::OwnedParticleCount)
	{
		throw std::runtime_error(
			"Decomp_AABB_Slabs does not support the requested repartition weight model.");
	}

	// validate rank loads against the current slab layout
	const int N_ranks = static_cast<int>(loadByRank.size());
	if (!slabLayout_.IsValidForRankCount(N_ranks))
	{
		throw std::runtime_error(
			"Cannot repartition Decomp_AABB_Slabs with a rank load count that "
			"does not match the current layout.");
	}

	// validate rank loads supplied to the trigger
	for (const double load : loadByRank)
	{
		if (!std::isfinite(load) || load < 0.0)
		{
			throw std::runtime_error(
				"Cannot repartition Decomp_AABB_Slabs with invalid rank loads.");
		}
	}

	if (profile.ownedFluidByUnit.size() != PROFILE_BIN_COUNT ||
		profile.ownedBoundaryByUnit.size() != PROFILE_BIN_COUNT ||
		profile.ownedRigidByUnit.size() != PROFILE_BIN_COUNT)
	{
		throw std::runtime_error(
			"Cannot repartition Decomp_AABB_Slabs with an invalid particle weight profile.");
	}

	const AABB globalBounds = slabLayout_.GlobalExtentAABB();

	// TODO: restore a boundary-particle weight when boundary work is modeled?
	const std::span<const uint64_t> weightByBin = profile.ownedFluidByUnit;

	// an empty profile carries no balancing information, so the current layout is kept
	uint64_t totalWeight = 0;
	for (const uint64_t binWeight : weightByBin) { totalWeight += binWeight; }
	if (totalWeight == 0) { return; }

	// place the global walls from the profile, which is already binned along the split axis
	const std::vector<uint64_t> axisWeightByBin(weightByBin.begin(), weightByBin.end());
	const std::vector<float> splitPositions = MakeBalancedSlabSplitPositions(
		axisWeightByBin, globalBounds, N_ranks, SPLIT_AXIS);

	// rebuild owned and halo extents from new walls
	slabLayout_.Rebuild(splitPositions);
}

void Decomp_AABB_Slabs::FillLookupData(DomainDecompLookupData& data) const
{
	data = {};
	data.method = Base::DomainDecompMethod::AABB_Slabs;
	slabLayout_.FillOwnerLookupData(data);
	FillHaloLookupData(*this, slabLayout_.RankCount(), data);
}
