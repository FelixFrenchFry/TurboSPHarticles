// decomp_aabb_orb.cpp

// external
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// internal
#include "decomp_aabb_orb.h"



using namespace Dist;

namespace
{
	// half-open bin ranges for one node
	struct ProfileBinRegion
	{
		std::array<uint32_t, 3> beginBins{};
		std::array<uint32_t, 3> endBins{};
	};

	uint64_t ProfileBinIdx(
		const uint32_t binX,
		const uint32_t binY,
		const uint32_t binZ,
		const uint32_t binCountPerAxis)
	{
		return (static_cast<uint64_t>(binX) * binCountPerAxis + binY) * binCountPerAxis + binZ;
	}

	// half-open bin range for one axis of a node
	void SetProfileBinRange(
		const float minPosition,
		const float maxPosition,
		const float axisMin,
		const float axisMax,
		const uint32_t binCountPerAxis,
		uint32_t& beginBin,
		uint32_t& endBin)
	{
		const float axisExtent = axisMax - axisMin;
		beginBin = ProfileBinAtPosition(minPosition, axisMin, axisExtent, binCountPerAxis);

		// include the partly covered bin at the upper edge
		endBin = ProfileBinAtPosition(maxPosition, axisMin, axisExtent, binCountPerAxis) + 1;
	}

	// share of each bin of the region inside the node, per axis
	void FillBinCoverage(
		const AABB& bounds,
		const AABB& globalBounds,
		const uint32_t binCountPerAxis,
		const ProfileBinRegion& region,
		std::array<std::vector<double>, 3>& coverageByBin)
	{
		for (int axis = 0; axis < 3; axis++)
		{
			const double binLength =
				static_cast<double>(globalBounds.max[axis] - globalBounds.min[axis]) / binCountPerAxis;
			coverageByBin[axis].assign(binCountPerAxis, 0.0);
			for (uint32_t bin = region.beginBins[axis]; bin != region.endBins[axis]; bin++)
			{
				const double binMin = static_cast<double>(globalBounds.min[axis]) + bin * binLength;
				const double coveredMin = std::max(binMin, static_cast<double>(bounds.min[axis]));
				const double coveredMax = std::min(binMin + binLength, static_cast<double>(bounds.max[axis]));
				coverageByBin[axis][bin] = std::clamp((coveredMax - coveredMin) / binLength, 0.0, 1.0);
			}
		}
	}

	// sum the region's weights into one histogram per axis, each bin scaled by its share inside the node
	void AccumulateAxisWeights(
		const std::span<const uint64_t> weightByBin,
		const uint32_t binCountPerAxis,
		const ProfileBinRegion& region,
		const std::array<std::vector<double>, 3>& coverageByBin,
		std::array<std::vector<uint64_t>, 3>& axisWeightByBin)
	{
		std::array<std::vector<double>, 3> coveredWeightByBin{};
		for (std::vector<double>& weights : coveredWeightByBin) { weights.assign(binCountPerAxis, 0.0); }

		for (uint32_t binX = region.beginBins[0]; binX != region.endBins[0]; binX++)
		{
			for (uint32_t binY = region.beginBins[1]; binY != region.endBins[1]; binY++)
			{
				const double coverageXY = coverageByBin[0][binX] * coverageByBin[1][binY];
				for (uint32_t binZ = region.beginBins[2]; binZ != region.endBins[2]; binZ++)
				{
					const double binWeight = coverageXY * coverageByBin[2][binZ] *
						static_cast<double>(weightByBin[ProfileBinIdx(binX, binY, binZ, binCountPerAxis)]);

					coveredWeightByBin[0][binX] += binWeight;
					coveredWeightByBin[1][binY] += binWeight;
					coveredWeightByBin[2][binZ] += binWeight;
				}
			}
		}

		for (int axis = 0; axis < 3; axis++)
		{
			axisWeightByBin[axis].assign(binCountPerAxis, 0);
			for (uint32_t bin = 0; bin != binCountPerAxis; bin++)
			{
				axisWeightByBin[axis][bin] = static_cast<uint64_t>(std::llround(coveredWeightByBin[axis][bin]));
			}
		}
	}


	// weight within the halo radius of a cut plane, the halo particles the cut creates
	double CutHaloWeight(
		const std::vector<uint64_t>& axisWeightByBin,
		const float axisMin,
		const float axisMax,
		const float minPosition,
		const float maxPosition,
		const float cutPosition,
		const float haloRadius)
	{
		const double binLength =
			(static_cast<double>(axisMax) - static_cast<double>(axisMin)) / static_cast<double>(axisWeightByBin.size());
		const double lower = static_cast<double>(cutPosition) - haloRadius;
		const double upper = static_cast<double>(cutPosition) + haloRadius;
		double weight = 0.0;
		for (uint64_t bin = 0; bin != axisWeightByBin.size(); bin++)
		{
			// the weight of a bin lies in its part inside the node
			const double binMin = static_cast<double>(axisMin) + static_cast<double>(bin) * binLength;
			const double coveredMin = std::max(binMin, static_cast<double>(minPosition));
			const double coveredMax = std::min(binMin + binLength, static_cast<double>(maxPosition));
			const double overlap = std::min(coveredMax, upper) - std::max(coveredMin, lower);
			if (overlap > 0.0) { weight += static_cast<double>(axisWeightByBin[bin]) * overlap / (coveredMax - coveredMin); }
		}
		return weight;
	}

} // namespace anonymous

void Decomp_AABB_Orb::Build(const DomainDecompInput& input)
{
	if (!input.globalBounds.IsValid())
	{
		throw std::runtime_error(
			"Cannot build Decomp_AABB_Orb with invalid global domain bounds.");
	}
	if (input.haloRadius <= 0.0f)
	{
		throw std::runtime_error(
			"Cannot build Decomp_AABB_Orb with a non-positive halo radius.");
	}
	if (input.N_ranks <= 0)
	{
		throw std::runtime_error(
			"Cannot build Decomp_AABB_Orb for non-positive rank count.");
	}

	// derive the same equal-volume partition on every rank
	AABBOrbLayout orbLayout{};
	orbLayout.Build(
		input.globalBounds,
		input.haloRadius,
		MakeUniformOrbNodes(input.globalBounds, input.N_ranks));

	// split boxes thinner than the halo radius reach past their direct neighbors
	const glm::vec3 globalExtents = input.globalBounds.Extents();
	for (int rank = 0; rank < input.N_ranks; rank++)
	{
		const glm::vec3 ownedExtents = orbLayout.OwnedExtentAABB(rank).Extents();
		for (int axis = 0; axis < 3; axis++)
		{
			if (ownedExtents[axis] < globalExtents[axis] && ownedExtents[axis] < input.haloRadius)
			{
				throw std::runtime_error(
					"Cannot build Decomp_AABB_Orb with boxes thinner than the halo radius.");
			}
		}
	}

	orbLayout_ = std::move(orbLayout);
}

const AABB& Decomp_AABB_Orb::GlobalExtentAABB() const
{
	return orbLayout_.GlobalExtentAABB();
}

int Decomp_AABB_Orb::OwnerRank(const glm::vec3& position) const
{
	return orbLayout_.OwnerRank(position);
}

const std::vector<int>& Decomp_AABB_Orb::NeighborRanks(const int rank) const
{
	return orbLayout_.NeighborRanks(rank);
}

AABB Decomp_AABB_Orb::OwnedExtentAABB(const int rank) const
{
	return orbLayout_.OwnedExtentAABB(rank);
}

AABB Decomp_AABB_Orb::HaloExtentAABB(const int rank) const
{
	return orbLayout_.HaloExtentAABB(rank);
}

bool Decomp_AABB_Orb::IsValidForRankCount(const int N_ranks) const
{
	return orbLayout_.IsValidForRankCount(N_ranks);
}

void Decomp_AABB_Orb::FillProfileBinning(DomainDecompProfileBinning& binning) const
{
	// one fixed-resolution histogram over the global domain
	binning = {};
	binning.globalBounds = orbLayout_.GlobalExtentAABB();
	binning.binCountByAxis = { PROFILE_BIN_COUNT_PER_AXIS, PROFILE_BIN_COUNT_PER_AXIS, PROFILE_BIN_COUNT_PER_AXIS };
}

void Decomp_AABB_Orb::Repartition(
	const DomainDecompRepartitionProfile& profile,
	const std::span<const double> loadByRank,
	const Base::LoadBalanceWeightModel weightModel)
{
	// validate rank loads against the current box layout
	const int N_ranks = static_cast<int>(loadByRank.size());
	if (!orbLayout_.IsValidForRankCount(N_ranks))
	{
		throw std::runtime_error(
			"Cannot repartition Decomp_AABB_Orb with a rank load count that "
			"does not match the current layout.");
	}

	// validate rank loads supplied to the trigger
	for (const double load : loadByRank)
	{
		if (!std::isfinite(load) || load < 0.0)
		{
			throw std::runtime_error(
				"Cannot repartition Decomp_AABB_Orb with invalid rank loads.");
		}
	}

	if (profile.ownedFluidByUnit.size() != PROFILE_BIN_COUNT ||
		profile.ownedBoundaryByUnit.size() != PROFILE_BIN_COUNT ||
		profile.ownedRigidByUnit.size() != PROFILE_BIN_COUNT)
	{
		throw std::runtime_error(
			"Cannot repartition Decomp_AABB_Orb with an invalid particle weight profile.");
	}

	const AABB globalBounds = orbLayout_.GlobalExtentAABB();
	const glm::vec3 extents = globalBounds.Extents();
	const float minSectionExtent = orbLayout_.HaloRadius();

	// fluid, boundary, and rigid particles weighted by the load balance weight model
	const std::vector<uint64_t> weightByBin = WeightedProfileBins(profile, ParticleTypeWeightsOf(weightModel));

	// keep the current layout when the profile has no fluid weight to balance
	uint64_t totalWeight = 0;
	for (const uint64_t binWeight : weightByBin) { totalWeight += binWeight; }
	if (totalWeight == 0) { return; }

	// reuse the tree topology
	std::vector<AABBOrbNode> nodes = orbLayout_.Nodes();
	std::vector<AABB> nodeBounds(nodes.size());
	nodeBounds.front() = globalBounds;
	std::array<std::vector<double>, 3> coverageByBin{};
	std::array<std::vector<uint64_t>, 3> axisWeightByBin{};

	// place the splits top-down
	for (uint64_t nodeIdx = 0; nodeIdx != nodes.size(); nodeIdx++)
	{
		AABBOrbNode& node = nodes[nodeIdx];
		if (node.lowerNode < 0) { continue; }

		const AABB bounds = nodeBounds[nodeIdx];
		ProfileBinRegion nodeRegion{};
		for (int axis = 0; axis < 3; axis++)
		{
			SetProfileBinRange(
				bounds.min[axis], bounds.max[axis],
				globalBounds.min[axis], globalBounds.max[axis],
				PROFILE_BIN_COUNT_PER_AXIS,
				nodeRegion.beginBins[axis], nodeRegion.endBins[axis]);
		}
		FillBinCoverage(bounds, globalBounds, PROFILE_BIN_COUNT_PER_AXIS, nodeRegion, coverageByBin);
		AccumulateAxisWeights(weightByBin, PROFILE_BIN_COUNT_PER_AXIS, nodeRegion, coverageByBin, axisWeightByBin);

		// axes too short for two sections at the minimum extent cannot be split
		std::array<float, 3> weightedExtents{};
		std::array<bool, 3> splittableAxes{};
		std::array<float, 3> splitPositions{};
		std::array<double, 3> cutHaloWeights{};
		int widestAxis = -1;
		for (int axis = 0; axis < 3; axis++)
		{
			weightedExtents[axis] = WeightedAxisSpread(
				axisWeightByBin[axis],
				extents[axis] / static_cast<float>(PROFILE_BIN_COUNT_PER_AXIS));
			const float lowerLimit = bounds.min[axis] + minSectionExtent;
			const float upperLimit = bounds.max[axis] - minSectionExtent;
			splittableAxes[axis] = lowerLimit <= upperLimit;
			if (!splittableAxes[axis]) { continue; }

			// balanced cut along this axis and the halo weight it creates
			splitPositions[axis] = MakeBalancedOrbSplitPosition(
				axisWeightByBin[axis],
				globalBounds.min[axis], globalBounds.max[axis],
				bounds.min[axis], bounds.max[axis],
				nodes[node.lowerNode].rankEnd - node.rankBegin,
				node.rankEnd - node.rankBegin,
				minSectionExtent);
			cutHaloWeights[axis] = CutHaloWeight(
				axisWeightByBin[axis],
				globalBounds.min[axis], globalBounds.max[axis],
				bounds.min[axis], bounds.max[axis],
				splitPositions[axis],
				orbLayout_.HaloRadius());

			if (widestAxis < 0 || weightedExtents[axis] > weightedExtents[widestAxis])
			{
				widestAxis = axis;
			}
		}
		// keep the current layout if a candidate node has no room for its split
		if (widestAxis < 0) { return; }

		// the cut with the least halo weight, ties go to the widest weighted spread
		int cheapestAxis = widestAxis;
		for (int axis = 0; axis < 3; axis++)
		{
			if (!splittableAxes[axis]) { continue; }

			if (cutHaloWeights[axis] < cutHaloWeights[cheapestAxis] ||
				(cutHaloWeights[axis] == cutHaloWeights[cheapestAxis] &&
					weightedExtents[axis] > weightedExtents[cheapestAxis]))
			{
				cheapestAxis = axis;
			}
		}

		// prefer the current axis to limit particle migration
		int splitAxis = node.splitAxis;
		if (!splittableAxes[splitAxis] ||
			SPLIT_AXIS_SWITCH_RATIO * cutHaloWeights[cheapestAxis] < cutHaloWeights[splitAxis])
		{
			splitAxis = cheapestAxis;
		}

		node.splitAxis = splitAxis;
		node.splitPosition = splitPositions[splitAxis];

		// the minimum extent can round away when added to a node boundary
		if (!(node.splitPosition > bounds.min[splitAxis] &&
			node.splitPosition < bounds.max[splitAxis]))
		{
			return;
		}

		nodeBounds[node.lowerNode] = bounds;
		nodeBounds[node.lowerNode].max[splitAxis] = node.splitPosition;
		nodeBounds[node.upperNode] = bounds;
		nodeBounds[node.upperNode].min[splitAxis] = node.splitPosition;
	}

	// rebuild owned and halo extents from new splits
	orbLayout_.Rebuild(nodes);
}

void Decomp_AABB_Orb::FillLookupData(DomainDecompLookupData& data) const
{
	data = {};
	data.method = Base::DomainDecompMethod::AABB_Orb;
	orbLayout_.FillOwnerLookupData(data);
	FillHaloLookupData(*this, orbLayout_.RankCount(), data);
}
