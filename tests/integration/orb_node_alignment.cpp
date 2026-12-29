// orb_node_alignment.cpp

// external
#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <vector>

// internal
#include "source/simulation/cpu_simd/backend/distributed/orb_level_profile_accumulation.h"
#include "source/simulation/distributed/domain_decomp.h"
#include "source/simulation/distributed/layouts/aabb_orb_layout.h"



namespace
{
	const Dist::AABB BOUNDS{ { 0.0f, 0.0f, 0.0f }, { 4.0f, 1.0f, 1.0f } };

	// first rank of every compute node after the first, from the rank count of every node
	std::vector<int> NodeBeginRanks(const std::vector<int>& N_ranks_ByNode)
	{
		std::vector<int> computeNodeBeginRanks;
		int rank = 0;
		for (uint64_t computeNode = 0; computeNode + 1 < N_ranks_ByNode.size(); computeNode++)
		{
			rank += N_ranks_ByNode[computeNode];
			computeNodeBeginRanks.push_back(rank);
		}
		return computeNodeBeginRanks;
	}

	// true if every tree node's rank range holds whole compute nodes or lies within one
	bool IsNodeAligned(const std::vector<Dist::AABBOrbNode>& nodes, const std::vector<int>& computeNodeBeginRanks)
	{
		const auto ComputeNodeOf = [&](const int rank)
		{
			const auto nextBegin = std::upper_bound(computeNodeBeginRanks.begin(), computeNodeBeginRanks.end(), rank);
			return static_cast<int>(nextBegin - computeNodeBeginRanks.begin());
		};
		const auto IsComputeNodeBegin = [&](const int rank)
		{
			return rank == 0 || std::binary_search(computeNodeBeginRanks.begin(), computeNodeBeginRanks.end(), rank);
		};
		const int N_ranks = nodes.front().rankEnd;
		for (const Dist::AABBOrbNode& node : nodes)
		{
			const bool wholeNodes =
				IsComputeNodeBegin(node.rankBegin) && (node.rankEnd == N_ranks || IsComputeNodeBegin(node.rankEnd));
			const bool withinNode = ComputeNodeOf(node.rankBegin) == ComputeNodeOf(node.rankEnd - 1);
			if (!wholeNodes && !withinNode) { return false; }
		}
		return true;
	}

	bool SameRankRanges(const std::vector<Dist::AABBOrbNode>& a, const std::vector<Dist::AABBOrbNode>& b)
	{
		if (a.size() != b.size()) { return false; }
		for (uint64_t i = 0; i != a.size(); i++)
		{
			if (a[i].rankBegin != b[i].rankBegin || a[i].rankEnd != b[i].rankEnd) { return false; }
		}
		return true;
	}

} // namespace anonymous

TEST(OrbNodeAlignmentTests, NodeBeginRanksFollowTheNodeOfEveryRank)
{
	const std::vector<int> uneven{ 0, 0, 0, 3, 3, 5, 5, 5, 5 };
	EXPECT_EQ(Dist::NodeBeginRanksOf(uneven), (std::vector<int>{ 3, 5 }));

	const std::vector<int> oneNode{ 0, 0, 0, 0 };
	EXPECT_TRUE(Dist::NodeBeginRanksOf(oneNode).empty());

	// a node whose ranks are not contiguous gives no boundaries
	const std::vector<int> interleaved{ 0, 1, 0, 1 };
	EXPECT_TRUE(Dist::NodeBeginRanksOf(interleaved).empty());
}

TEST(OrbNodeAlignmentTests, SubtreesHoldWholeNodesOrPartsOfOne)
{
	const std::vector<std::vector<int>> layouts{
		{ 4, 4, 4 }, { 3, 3, 3, 3, 3 }, { 4, 4, 4, 4, 4, 4 }, { 5, 3, 4 }, { 8, 8, 8, 8, 8, 8, 8 } };
	for (const std::vector<int>& N_ranks_ByNode : layouts)
	{
		const std::vector<int> computeNodeBeginRanks = NodeBeginRanks(N_ranks_ByNode);
		int N_ranks = 0;
		for (const int n : N_ranks_ByNode) { N_ranks += n; }

		const std::vector<Dist::AABBOrbNode> nodes = Dist::MakeUniformOrbNodes(BOUNDS, N_ranks, computeNodeBeginRanks);
		EXPECT_TRUE(IsNodeAligned(nodes, computeNodeBeginRanks)) << "ranks " << N_ranks;
		EXPECT_FALSE(IsNodeAligned(Dist::MakeUniformOrbNodes(BOUNDS, N_ranks), computeNodeBeginRanks)) << "ranks " << N_ranks;
	}
}

TEST(OrbNodeAlignmentTests, PowerOfTwoNodesKeepTheHalvingTree)
{
	// equal nodes in a power of two count already split at node boundaries, so the tree stays the same
	for (const std::vector<int>& N_ranks_ByNode : std::vector<std::vector<int>>{ { 4, 4 }, { 8, 8, 8, 8 }, { 1, 1, 1, 1, 1 } })
	{
		int N_ranks = 0;
		for (const int n : N_ranks_ByNode) { N_ranks += n; }
		EXPECT_TRUE(SameRankRanges(
			Dist::MakeUniformOrbNodes(BOUNDS, N_ranks, NodeBeginRanks(N_ranks_ByNode)),
			Dist::MakeUniformOrbNodes(BOUNDS, N_ranks))) << "ranks " << N_ranks;
	}
}

TEST(OrbNodeAlignmentTests, AlignedDecompRepartitionsEvenly)
{
	// 3 nodes of 4 ranks, the root cut gives one node a third of the particles
	std::vector<float> x, y, z;
	for (int i = 0; i < 1200; i++)
	{
		for (int j = 0; j < 10; j++)
		{
			x.push_back((i + 0.5f) * (4.0f / 1200.0f));
			y.push_back((j + 0.5f) * 0.1f);
			z.push_back(0.5f);
		}
	}
	auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Orb);
	decomp->Build({ .globalBounds = BOUNDS, .haloRadius = 0.05f, .N_ranks = 12, .computeNodeBeginRanks = { 4, 8 } });
	ASSERT_TRUE(decomp->IsValidForRankCount(12));
	ASSERT_TRUE(decomp->RepartitionByLevels(
		[&](const Dist::OrbLevelProfileQuery& query, std::vector<uint64_t>& weightBySlotAxisBin)
	{
		Dist::AccumulateOrbLevelProfile(query, x, y, z, Dist::ParticleWeightView{ .weight = 1 }, weightBySlotAxisBin, "fluid");
	}, {}, {}, {}));
	ASSERT_TRUE(decomp->IsValidForRankCount(12));

	std::vector<double> counts(12, 0.0);
	for (uint64_t i = 0; i != x.size(); i++) { counts[decomp->OwnerRank({ x[i], y[i], z[i] })] += 1.0; }
	const double maxOverMean = *std::max_element(counts.begin(), counts.end()) / (static_cast<double>(x.size()) / 12.0);
	EXPECT_LT(maxOverMean, 1.05);
}
