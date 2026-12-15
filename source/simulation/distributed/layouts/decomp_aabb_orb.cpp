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

	// split axis plus position of one node from its per-axis weight histograms, axis a binned over [ axisMin[a], axisMax[a] ),
	// false when no axis has room for two sections of the minimum extent next to the split
	bool ChooseOrbSplit(
		const std::array<std::vector<uint64_t>, 3>& axisWeightByBin,
		const std::array<float, 3>& axisMin,
		const std::array<float, 3>& axisMax,
		const AABB& bounds,
		const int currentAxis,
		const int N_lowerRanks,
		const int N_nodeRanks,
		const float minSectionExtent,
		const float haloRadius,
		const float splitAxisSwitchRatio,
		const double lowerShareScale,
		int& splitAxis,
		float& splitPosition)
	{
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
				(axisMax[axis] - axisMin[axis]) / static_cast<float>(axisWeightByBin[axis].size()));
			const float lowerLimit = bounds.min[axis] + minSectionExtent;
			const float upperLimit = bounds.max[axis] - minSectionExtent;
			splittableAxes[axis] = lowerLimit <= upperLimit;
			if (!splittableAxes[axis]) { continue; }

			// balanced cut along this axis and the halo weight it creates
			splitPositions[axis] = MakeBalancedOrbSplitPosition(
				axisWeightByBin[axis],
				axisMin[axis], axisMax[axis],
				bounds.min[axis], bounds.max[axis],
				N_lowerRanks,
				N_nodeRanks,
				minSectionExtent,
				lowerShareScale);
			cutHaloWeights[axis] = CutHaloWeight(
				axisWeightByBin[axis],
				axisMin[axis], axisMax[axis],
				bounds.min[axis], bounds.max[axis],
				splitPositions[axis],
				haloRadius);

			if (widestAxis < 0 || weightedExtents[axis] > weightedExtents[widestAxis])
			{
				widestAxis = axis;
			}
		}
		if (widestAxis < 0) { return false; }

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

		// prefer the current axis to limit particle migration, a cut with a share correction keeps it
		splitAxis = currentAxis;
		if (!splittableAxes[splitAxis] ||
			(lowerShareScale == 1.0 && splitAxisSwitchRatio * cutHaloWeights[cheapestAxis] < cutHaloWeights[splitAxis]))
		{
			splitAxis = cheapestAxis;
		}
		splitPosition = splitPositions[splitAxis];
		return true;
	}

	// bisection steps of the lowest passing share
	constexpr int SHARE_BISECTION_STEPS = 50;

	// lowest share in [0, 1] whose test passes, for a test that passes from some share on
	template <typename Test>
	double LowestPassingShare(const Test& passes)
	{
		if (passes(0.0)) { return 0.0; }
		double failing = 0.0, passing = 1.0;
		for (int i = 0; i != SHARE_BISECTION_STEPS; i++)
		{
			const double mid = 0.5 * (failing + passing);
			if (passes(mid)) { passing = mid; }
			else { failing = mid; }
		}
		return passing;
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
		MakeUniformOrbNodes(input.globalBounds, input.N_ranks, input.computeNodeBeginRanks),
		input.computeNodeBeginRanks);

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

	// reset the share corrections of the cuts
	lowerShareScale_ByNode_.clear();
	shareStep_ByNode_.clear();
	lastGapSign_ByNode_.clear();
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
	const std::span<const double> loadByRank)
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

	if (profile.ownedWeightByUnitF.size() != PROFILE_BIN_COUNT ||
		profile.ownedWeightByUnitB.size() != PROFILE_BIN_COUNT ||
		profile.ownedWeightByUnitR.size() != PROFILE_BIN_COUNT)
	{
		throw std::runtime_error(
			"Cannot repartition Decomp_AABB_Orb with an invalid particle weight profile.");
	}

	const AABB globalBounds = orbLayout_.GlobalExtentAABB();
	const float minSectionExtent = orbLayout_.HaloRadius();

	// fluid, boundary, and rigid particles weighted by the load balance weight model
	const std::vector<uint64_t> weightByBin = WeightedProfileBins(profile);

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

		// keep the current layout if a candidate node has no room for its split
		int splitAxis = 0;
		float splitPosition = 0.0f;
		if (!ChooseOrbSplit(
			axisWeightByBin,
			{ globalBounds.min.x, globalBounds.min.y, globalBounds.min.z },
			{ globalBounds.max.x, globalBounds.max.y, globalBounds.max.z },
			bounds,
			node.splitAxis,
			nodes[node.lowerNode].rankEnd - node.rankBegin,
			node.rankEnd - node.rankBegin,
			minSectionExtent,
			orbLayout_.HaloRadius(),
			SPLIT_AXIS_SWITCH_RATIO,
			1.0,
			splitAxis,
			splitPosition))
		{
			return;
		}

		node.splitAxis = splitAxis;
		node.splitPosition = splitPosition;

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

bool Decomp_AABB_Orb::RepartitionByLevels(
	const LevelProfileFn& levelProfile,
	const std::span<const double> computeTimeNs_ByRank,
	const std::span<const double> computeTimeErrorNs_ByRank,
	const std::span<const RankMemorySample> memory_ByRank)
{
	if (orbLayout_.RankCount() == 0)
	{
		throw std::runtime_error(
			"Cannot repartition Decomp_AABB_Orb before it was built.");
	}

	const AABB globalBounds = orbLayout_.GlobalExtentAABB();
	const float minSectionExtent = orbLayout_.HaloRadius();

	// reuse the tree topology, children always follow their parent
	std::vector<AABBOrbNode> nodes = orbLayout_.Nodes();
	const uint64_t N_nodes = nodes.size();
	std::vector<uint8_t> depth_ByNode(N_nodes, 0);
	uint32_t N_levels = 0;
	for (uint64_t nodeIdx = 0; nodeIdx != N_nodes; nodeIdx++)
	{
		const AABBOrbNode& node = nodes[nodeIdx];
		if (node.lowerNode < 0) { continue; }
		depth_ByNode[node.lowerNode] = static_cast<uint8_t>(depth_ByNode[nodeIdx] + 1);
		depth_ByNode[node.upperNode] = static_cast<uint8_t>(depth_ByNode[nodeIdx] + 1);
		N_levels = std::max(N_levels, static_cast<uint32_t>(depth_ByNode[nodeIdx]) + 1);
	}

	std::vector<DomainDecompLookupOrbNode> lookupNodes(N_nodes);
	for (uint64_t nodeIdx = 0; nodeIdx != N_nodes; nodeIdx++)
	{
		const AABBOrbNode& node = nodes[nodeIdx];
		lookupNodes[nodeIdx] = { node.rankBegin, node.lowerNode, node.upperNode, node.splitAxis, node.splitPosition };
	}
	std::vector<AABB> nodeBounds(N_nodes);
	nodeBounds.front() = globalBounds;

	// share corrections of the cuts, committed only with the new layout
	if (lowerShareScale_ByNode_.size() != N_nodes)
	{
		lowerShareScale_ByNode_.assign(N_nodes, 1.0);
		shareStep_ByNode_.assign(N_nodes, CUT_SHARE_STEP_MAX);
		lastGapSign_ByNode_.assign(N_nodes, 0);
	}
	std::vector<double> lowerShareScale_ByNode = lowerShareScale_ByNode_;
	std::vector<double> shareStep_ByNode = shareStep_ByNode_;
	std::vector<int8_t> lastGapSign_ByNode = lastGapSign_ByNode_;

	// each cut moves its lower weight share toward the one that equalizes the mean compute time per rank of its sides
	if (computeTimeNs_ByRank.size() == static_cast<uint64_t>(orbLayout_.RankCount()))
	{
		const bool hasErrors = computeTimeErrorNs_ByRank.size() == computeTimeNs_ByRank.size();
		for (uint64_t nodeIdx = 0; nodeIdx != N_nodes; nodeIdx++)
		{
			const AABBOrbNode& node = nodes[nodeIdx];
			if (node.lowerNode < 0) { continue; }
			const int rankMid = nodes[node.lowerNode].rankEnd;
			const int N_lowerRanks = rankMid - node.rankBegin;
			const int N_upperRanks = node.rankEnd - rankMid;
			double lowerTime = 0.0, upperTime = 0.0, lowerVariance = 0.0, upperVariance = 0.0;
			for (int rank = node.rankBegin; rank != rankMid; rank++)
			{
				const double error = hasErrors ? computeTimeErrorNs_ByRank[rank] : 0.0;
				lowerTime += computeTimeNs_ByRank[rank];
				lowerVariance += error * error;
			}
			for (int rank = rankMid; rank != node.rankEnd; rank++)
			{
				const double error = hasErrors ? computeTimeErrorNs_ByRank[rank] : 0.0;
				upperTime += computeTimeNs_ByRank[rank];
				upperVariance += error * error;
			}
			lowerTime /= N_lowerRanks;
			upperTime /= N_upperRanks;
			if (!(lowerTime > 0.0) || !(upperTime > 0.0)) { continue; }

			// share of the time gap in the gap plus the noise of both side means
			const double gap = lowerTime - upperTime;
			const double gapVariance =
				lowerVariance / (static_cast<double>(N_lowerRanks) * N_lowerRanks) +
				upperVariance / (static_cast<double>(N_upperRanks) * N_upperRanks);
			const double certainty = gap * gap + gapVariance > 0.0 ? gap * gap / (gap * gap + gapVariance) : 0.0;
			const int8_t gapSign = gap > 0.0 ? 1 : (gap < 0.0 ? -1 : 0);
			if (gapSign != 0 && lastGapSign_ByNode[nodeIdx] != 0)
			{
				shareStep_ByNode[nodeIdx] = gapSign != lastGapSign_ByNode[nodeIdx]
					? std::max(shareStep_ByNode[nodeIdx] * CUT_SHARE_STEP_SHRINK, CUT_SHARE_STEP_MIN)
					: std::min(shareStep_ByNode[nodeIdx] * CUT_SHARE_STEP_GROW, CUT_SHARE_STEP_MAX);
			}
			if (gapSign != 0) { lastGapSign_ByNode[nodeIdx] = gapSign; }

			// each side keeps at least a tenth of its rank share
			const double rankShare = static_cast<double>(N_lowerRanks) / (N_lowerRanks + N_upperRanks);
			const double share = rankShare * lowerShareScale_ByNode[nodeIdx];
			const double balancedShare = share * upperTime / (share * upperTime + (1.0 - share) * lowerTime);
			const double movedShare = std::clamp(
				share + shareStep_ByNode[nodeIdx] * certainty * (balancedShare - share),
				CUT_SIDE_SHARE_MIN * rankShare, 1.0 - CUT_SIDE_SHARE_MIN * (1.0 - rankShare));
			lowerShareScale_ByNode[nodeIdx] = movedShare / rankShare;
		}
	}

	// each cut between whole memory pools keeps the predicted memory of both sides within their budgets
	// (weight moving across a cut carries the memory per weight of the side it leaves)
	std::vector<double> splitShareScale_ByNode = lowerShareScale_ByNode;
	if (memory_ByRank.size() == static_cast<uint64_t>(orbLayout_.RankCount()))
	{
		const int N_ranks = orbLayout_.RankCount();
		const auto IsPoolEdge = [&](const int rank)
		{
			return rank == 0 || rank == N_ranks || memory_ByRank[rank - 1].poolId != memory_ByRank[rank].poolId;
		};
		const auto SumSide = [&](const int rankBegin, const int rankEnd, double& load, double& memory, double& budget)
		{
			for (int rank = rankBegin; rank != rankEnd; rank++)
			{
				load += memory_ByRank[rank].load;
				memory += memory_ByRank[rank].memoryBytes;
				if (IsPoolEdge(rank)) { budget += memory_ByRank[rank].poolBudgetBytes; }
			}
		};

		// scales from the cuts above a subtree on its current load sum, likewise on its memory sum
		std::vector<double> loadScale_ByNode(N_nodes, 1.0);
		std::vector<double> memoryScale_ByNode(N_nodes, 1.0);
		for (uint64_t nodeIdx = 0; nodeIdx != N_nodes; nodeIdx++)
		{
			const AABBOrbNode& node = nodes[nodeIdx];
			if (node.lowerNode < 0) { continue; }

			// children of a skipped cut keep the scales of their parent
			loadScale_ByNode[node.lowerNode] = loadScale_ByNode[nodeIdx];
			loadScale_ByNode[node.upperNode] = loadScale_ByNode[nodeIdx];
			memoryScale_ByNode[node.lowerNode] = memoryScale_ByNode[nodeIdx];
			memoryScale_ByNode[node.upperNode] = memoryScale_ByNode[nodeIdx];

			const int rankMid = nodes[node.lowerNode].rankEnd;
			if (!IsPoolEdge(node.rankBegin) || !IsPoolEdge(rankMid) || !IsPoolEdge(node.rankEnd)) { continue; }

			double lowerLoad = 0.0, lowerMemory = 0.0, lowerBudget = 0.0;
			double upperLoad = 0.0, upperMemory = 0.0, upperBudget = 0.0;
			SumSide(node.rankBegin, rankMid, lowerLoad, lowerMemory, lowerBudget);
			SumSide(rankMid, node.rankEnd, upperLoad, upperMemory, upperBudget);
			lowerLoad *= loadScale_ByNode[nodeIdx];
			upperLoad *= loadScale_ByNode[nodeIdx];
			lowerMemory *= memoryScale_ByNode[nodeIdx];
			upperMemory *= memoryScale_ByNode[nodeIdx];
			if (!(lowerLoad > 0.0) || !(upperLoad > 0.0) || !(lowerMemory > 0.0) || !(upperMemory > 0.0) ||
				!(lowerBudget > 0.0) || !(upperBudget > 0.0))
			{
				continue;
			}

			// predicted memory of each side for a weight share of the lower side, from the current share
			const double currentShare = lowerLoad / (lowerLoad + upperLoad);
			const auto LowerMemory = [&](const double share)
			{
				return share <= currentShare
					? lowerMemory * share / currentShare
					: lowerMemory + upperMemory * (share - currentShare) / (1.0 - currentShare);
			};
			const auto UpperMemory = [&](const double share)
			{
				return share >= currentShare
					? upperMemory * (1.0 - share) / (1.0 - currentShare)
					: upperMemory + lowerMemory * (currentShare - share) / currentShare;
			};

			// shares where both sides fit, else the one that fills both budgets equally
			const double minShare = LowestPassingShare([&](const double share) { return UpperMemory(share) <= upperBudget; });
			const double maxShare = 1.0 - LowestPassingShare(
				[&](const double share) { return LowerMemory(1.0 - share) <= lowerBudget; });
			const double rankShare = static_cast<double>(rankMid - node.rankBegin) / (node.rankEnd - node.rankBegin);
			const double targetShare = rankShare * splitShareScale_ByNode[nodeIdx];
			const double fittingShare = minShare <= maxShare
				? std::clamp(targetShare, minShare, maxShare)
				: LowestPassingShare(
					[&](const double share) { return LowerMemory(share) / lowerBudget >= UpperMemory(share) / upperBudget; });
			if (fittingShare != targetShare) { splitShareScale_ByNode[nodeIdx] = fittingShare / rankShare; }

			// both children get the scales that this cut predicts for them
			loadScale_ByNode[node.lowerNode] *= fittingShare / currentShare;
			loadScale_ByNode[node.upperNode] *= (1.0 - fittingShare) / (1.0 - currentShare);
			memoryScale_ByNode[node.lowerNode] *= LowerMemory(fittingShare) / lowerMemory;
			memoryScale_ByNode[node.upperNode] *= UpperMemory(fittingShare) / upperMemory;
		}

		// a cut held back by memory keeps that share as its correction
		if (computeTimeNs_ByRank.size() == static_cast<uint64_t>(N_ranks)) { lowerShareScale_ByNode = splitShareScale_ByNode; }
	}

	std::vector<int32_t> slot_ByNode(N_nodes, -1);
	std::vector<uint64_t> activeNodes;
	std::vector<float> binMin_BySlotAxis;
	std::vector<float> binWidthInv_BySlotAxis;
	std::vector<uint64_t> weightBySlotAxisBin;
	std::array<std::vector<uint64_t>, 3> axisWeightByBin{};

	// cut of every active node of the current level
	struct LevelSplit
	{
		int axis = 0;
		float position = 0.0f;
	};
	std::vector<LevelSplit> splits;

	for (uint32_t level = 0; level < N_levels; level++)
	{
		// the internal nodes of this level, whose bounds follow from the cuts above
		for (const uint64_t nodeIdx : activeNodes) { slot_ByNode[nodeIdx] = -1; }
		activeNodes.clear();
		for (uint64_t nodeIdx = 0; nodeIdx != N_nodes; nodeIdx++)
		{
			if (depth_ByNode[nodeIdx] == level && nodes[nodeIdx].lowerNode >= 0) { activeNodes.push_back(nodeIdx); }
		}
		if (activeNodes.empty()) { continue; }

		const uint32_t N_slots = static_cast<uint32_t>(activeNodes.size());
		uint32_t N_bins = LEVEL_BINS_PER_AXIS_MAX;
		while (N_bins > LEVEL_BINS_PER_AXIS_MIN && 3ull * N_slots * N_bins > LEVEL_BIN_BUDGET) { N_bins /= 2; }

		binMin_BySlotAxis.assign(3ull * N_slots, 0.0f);
		binWidthInv_BySlotAxis.assign(3ull * N_slots, 0.0f);
		for (uint32_t slot = 0; slot != N_slots; slot++)
		{
			const uint64_t nodeIdx = activeNodes[slot];
			slot_ByNode[nodeIdx] = static_cast<int32_t>(slot);
			for (int axis = 0; axis < 3; axis++)
			{
				const AABB& bounds = nodeBounds[nodeIdx];
				binMin_BySlotAxis[3ull * slot + axis] = bounds.min[axis];
				binWidthInv_BySlotAxis[3ull * slot + axis] =
					static_cast<float>(N_bins) / (bounds.max[axis] - bounds.min[axis]);
			}
		}

		OrbLevelProfileQuery query{};
		query.nodes = lookupNodes;
		query.depth_ByNode = depth_ByNode;
		query.level = level;
		query.slot_ByNode = slot_ByNode;
		query.N_slots = N_slots;
		query.N_binsPerAxis = N_bins;
		query.binMin_BySlotAxis = binMin_BySlotAxis;
		query.binWidthInv_BySlotAxis = binWidthInv_BySlotAxis;
		weightBySlotAxisBin.assign(3ull * N_slots * N_bins, 0);
		levelProfile(query, weightBySlotAxisBin);

		// keep the current layout when the profile has no weight to balance
		if (level == 0)
		{
			uint64_t totalWeight = 0;
			for (uint32_t bin = 0; bin != N_bins; bin++) { totalWeight += weightBySlotAxisBin[bin]; }
			if (totalWeight == 0) { return true; }
		}

		// cut of every active node from its histograms
		splits.assign(N_slots, LevelSplit{});
		for (uint32_t slot = 0; slot != N_slots; slot++)
		{
			const uint64_t nodeIdx = activeNodes[slot];
			const AABBOrbNode& node = nodes[nodeIdx];
			const AABB& bounds = nodeBounds[nodeIdx];
			for (int axis = 0; axis < 3; axis++)
			{
				const auto first = weightBySlotAxisBin.begin() + static_cast<int64_t>((3ull * slot + axis) * N_bins);
				axisWeightByBin[axis].assign(first, first + N_bins);
			}

			// keep the current layout if a node has no room for its split
			LevelSplit& split = splits[slot];
			if (!ChooseOrbSplit(
				axisWeightByBin,
				{ bounds.min.x, bounds.min.y, bounds.min.z },
				{ bounds.max.x, bounds.max.y, bounds.max.z },
				bounds,
				node.splitAxis,
				nodes[node.lowerNode].rankEnd - node.rankBegin,
				node.rankEnd - node.rankBegin,
				minSectionExtent,
				orbLayout_.HaloRadius(),
				SPLIT_AXIS_SWITCH_RATIO,
				splitShareScale_ByNode[nodeIdx],
				split.axis,
				split.position))
			{
				return true;
			}
		}

		// commit the cuts of this level, which the next level's histograms route through
		for (uint32_t slot = 0; slot != N_slots; slot++)
		{
			const uint64_t nodeIdx = activeNodes[slot];
			AABBOrbNode& node = nodes[nodeIdx];
			const LevelSplit& split = splits[slot];
			const AABB bounds = nodeBounds[nodeIdx];

			// the minimum extent can round away when added to a node boundary
			if (!(split.position > bounds.min[split.axis] && split.position < bounds.max[split.axis])) { return true; }

			node.splitAxis = split.axis;
			node.splitPosition = split.position;
			lookupNodes[nodeIdx].splitAxis = split.axis;
			lookupNodes[nodeIdx].splitPosition = split.position;
			nodeBounds[node.lowerNode] = bounds;
			nodeBounds[node.lowerNode].max[split.axis] = split.position;
			nodeBounds[node.upperNode] = bounds;
			nodeBounds[node.upperNode].min[split.axis] = split.position;
		}
	}

	// rebuild owned and halo extents from new splits
	orbLayout_.Rebuild(nodes);
	lowerShareScale_ByNode_ = std::move(lowerShareScale_ByNode);
	shareStep_ByNode_ = std::move(shareStep_ByNode);
	lastGapSign_ByNode_ = std::move(lastGapSign_ByNode);
	return true;
}

void Decomp_AABB_Orb::FillLookupData(DomainDecompLookupData& data) const
{
	data = {};
	data.method = Base::DomainDecompMethod::AABB_Orb;
	orbLayout_.FillOwnerLookupData(data);
	FillHaloLookupData(*this, orbLayout_.RankCount(), data);
}
