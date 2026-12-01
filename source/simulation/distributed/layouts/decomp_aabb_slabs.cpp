// decomp_aabb_slabs.cpp

// external
#include <array>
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
		INITIAL_SPLIT_AXIS,
		MakeUniformSlabSplitPositions(
			input.globalBounds, input.N_ranks, INITIAL_SPLIT_AXIS));
	hasChosenSplitAxis_ = false;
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
	// one fixed-resolution histogram per axis over the global domain, so the split axis can be chosen
	binning = {};
	binning.globalBounds = slabLayout_.GlobalExtentAABB();
	binning.binCountByAxis = { PROFILE_BIN_COUNT, PROFILE_BIN_COUNT, PROFILE_BIN_COUNT };
	binning.isPerAxisHistogram = true;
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

	constexpr uint64_t N_profileBins = 3ull * PROFILE_BIN_COUNT;
	if (profile.ownedFluidByUnit.size() != N_profileBins ||
		profile.ownedBoundaryByUnit.size() != N_profileBins ||
		profile.ownedRigidByUnit.size() != N_profileBins)
	{
		throw std::runtime_error(
			"Cannot repartition Decomp_AABB_Slabs with an invalid particle weight profile.");
	}

	const AABB globalBounds = slabLayout_.GlobalExtentAABB();
	const glm::vec3 extents = globalBounds.Extents();

	// TODO: restore a boundary-particle weight when boundary work is modeled?
	// (one histogram per axis, every particle is counted once on each axis)
	std::array<std::vector<uint64_t>, 3> axisWeightByBin{};
	for (int axis = 0; axis < 3; axis++)
	{
		const auto axisBegin = profile.ownedFluidByUnit.begin() + static_cast<int64_t>(axis) * PROFILE_BIN_COUNT;
		axisWeightByBin[axis].assign(axisBegin, axisBegin + PROFILE_BIN_COUNT);
	}

	// an empty profile carries no balancing information, so the current layout is kept
	uint64_t totalWeight = 0;
	for (const uint64_t binWeight : axisWeightByBin[0]) { totalWeight += binWeight; }
	if (totalWeight == 0) { return; }

	// axes too short for one slab per rank at the halo radius cannot hold the slabs, unless no axis can
	std::array<float, 3> weightedExtents{};
	std::array<bool, 3> splittableAxes{};
	for (int axis = 0; axis < 3; axis++)
	{
		weightedExtents[axis] = WeightedAxisExtent(
			axisWeightByBin[axis],
			extents[axis] / static_cast<float>(PROFILE_BIN_COUNT));
		splittableAxes[axis] = extents[axis] >= static_cast<float>(N_ranks) * slabLayout_.HaloRadius();
	}
	if (!splittableAxes[0] && !splittableAxes[1] && !splittableAxes[2]) { splittableAxes = { true, true, true }; }

	int widestAxis = -1;
	for (int axis = 0; axis < 3; axis++)
	{
		if (splittableAxes[axis] && (widestAxis < 0 || weightedExtents[axis] > weightedExtents[widestAxis]))
		{
			widestAxis = axis;
		}
	}

	// the first repartition takes the widest axis, later ones keep the current axis to limit particle migration
	int splitAxis = slabLayout_.SplitAxis();
	if (!hasChosenSplitAxis_ || !splittableAxes[splitAxis] ||
		weightedExtents[widestAxis] > SPLIT_AXIS_SWITCH_RATIO * weightedExtents[splitAxis])
	{
		splitAxis = widestAxis;
	}

	// place the global walls from the histogram of the split axis
	const std::vector<float> splitPositions = MakeBalancedSlabSplitPositions(
		axisWeightByBin[splitAxis], globalBounds, N_ranks, splitAxis);

	// rebuild owned and halo extents from new walls, along a new axis when it changed
	if (splitAxis == slabLayout_.SplitAxis())
	{
		slabLayout_.Rebuild(splitPositions);
	}
	else
	{
		slabLayout_.Build(globalBounds, slabLayout_.HaloRadius(), N_ranks, splitAxis, splitPositions);
	}
	hasChosenSplitAxis_ = true;
}

void Decomp_AABB_Slabs::FillLookupData(DomainDecompLookupData& data) const
{
	data = {};
	data.method = Base::DomainDecompMethod::AABB_Slabs;
	slabLayout_.FillOwnerLookupData(data);
	FillHaloLookupData(*this, slabLayout_.RankCount(), data);
}
