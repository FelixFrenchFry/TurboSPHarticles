// mesh_sampling_split.cpp

// external
#include <algorithm>
#include <cstdint>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <vector>

// internal
#include "source/simulation/scene/geometry/mesh_sampling_split.h"



namespace
{
	// sampling cost each rank takes over all meshes of a plan
	std::vector<double> RankCosts(const std::vector<double>& meshCosts, const int N_ranks, const double minPieceShare)
	{
		std::vector<double> rankCosts(N_ranks, 0.0);
		for (size_t meshIdx = 0; meshIdx < meshCosts.size(); meshIdx++)
		{
			for (const Scene::MeshSamplingPiece& piece : Scene::PlanMeshSamplingPieces(meshCosts, meshIdx, N_ranks, minPieceShare))
			{
				rankCosts[piece.rank] += (piece.costEnd - piece.costBegin) * meshCosts[meshIdx];
			}
		}
		return rankCosts;
	}

	// meshes lie end to end on the cost line and every rank takes an equal share
	TEST(MeshSamplingSplitTests, SplitsTheCostLineIntoEqualRankShares)
	{
		const std::vector<double> meshCosts = { 10.0, 1.5, 1.5, 7.0 };

		const auto first = Scene::PlanMeshSamplingPieces(meshCosts, 0, 4, 0.25);
		ASSERT_EQ(first.size(), 2u);
		EXPECT_EQ(first[0].rank, 0);
		EXPECT_DOUBLE_EQ(first[0].costBegin, 0.0);
		EXPECT_DOUBLE_EQ(first[0].costEnd, 0.5);
		EXPECT_EQ(first[1].rank, 1);
		EXPECT_DOUBLE_EQ(first[1].costBegin, 0.5);
		EXPECT_DOUBLE_EQ(first[1].costEnd, 1.0);

		const auto last = Scene::PlanMeshSamplingPieces(meshCosts, 3, 4, 0.25);
		ASSERT_EQ(last.size(), 2u);
		EXPECT_EQ(last[0].rank, 2);
		EXPECT_DOUBLE_EQ(last[0].costEnd, 2.0 / 7.0);
		EXPECT_EQ(last[1].rank, 3);
		EXPECT_DOUBLE_EQ(last[1].costEnd, 1.0);

		for (const double rankCost : RankCosts(meshCosts, 4, 0.25)) { EXPECT_NEAR(rankCost, 5.0, 1e-12); }
	}

	// a small mesh across a rank boundary stays whole and a small end piece joins its neighbor
	TEST(MeshSamplingSplitTests, KeepsSmallPiecesWhole)
	{
		const std::vector<double> meshCosts = { 4.5, 1.0, 4.5 };

		const auto small = Scene::PlanMeshSamplingPieces(meshCosts, 1, 2, 0.25);
		ASSERT_EQ(small.size(), 1u);
		EXPECT_EQ(small[0].rank, 1);
		EXPECT_DOUBLE_EQ(small[0].costBegin, 0.0);
		EXPECT_DOUBLE_EQ(small[0].costEnd, 1.0);

		// the large mesh ends 0.2 past the first share, below a quarter share
		const auto large = Scene::PlanMeshSamplingPieces({ 5.2, 4.8 }, 0, 2, 0.25);
		ASSERT_EQ(large.size(), 1u);
		EXPECT_EQ(large[0].rank, 0);

		// every cost unit still belongs to exactly one rank
		const std::vector<double> rankCosts = RankCosts(meshCosts, 2, 0.25);
		EXPECT_NEAR(rankCosts[0] + rankCosts[1], 10.0, 1e-12);
	}

	// every mesh gets an owner when the costs are zero
	TEST(MeshSamplingSplitTests, GivesZeroCostMeshesToTheFirstRank)
	{
		const auto pieces = Scene::PlanMeshSamplingPieces({ 0.0, 0.0 }, 1, 3, 0.25);
		ASSERT_EQ(pieces.size(), 1u);
		EXPECT_EQ(pieces[0].rank, 0);
		EXPECT_DOUBLE_EQ(pieces[0].costEnd, 1.0);
	}

	// deterministic pseudo-random triangle centroids and weights on a curved sheet
	void MakeTriangles(const size_t N, std::vector<glm::vec3>& centroids, std::vector<double>& weights)
	{
		uint64_t state = 12345;
		const auto next = [&state]()
			{
				state = state * 6364136223846793005ull + 1442695040888963407ull;
				return static_cast<double>(state >> 11) / static_cast<double>(1ull << 53);
			};
		centroids.resize(N);
		weights.resize(N);
		for (size_t i = 0; i < N; i++)
		{
			const float u = static_cast<float>(next() * 8.0);
			const float w = static_cast<float>(next() * 2.0);
			centroids[i] = { u, 0.1f * u * u, w };
			weights[i] = 0.1 + next();
		}
		// a few duplicate positions exercise the index tie break
		centroids[1] = centroids[0];
		centroids[2] = centroids[0];
	}

	// pieces cover every triangle exactly once and match their weight fractions
	TEST(MeshSamplingSplitTests, SplitsTrianglesIntoBalancedPieces)
	{
		std::vector<glm::vec3> centroids;
		std::vector<double> weights;
		MakeTriangles(20000, centroids, weights);
		const std::vector<double> pieceCuts = { 0.0, 0.05, 0.3, 0.31, 0.6, 0.8, 1.0 };

		double weightTotal = 0.0;
		for (const double weight : weights) { weightTotal += weight; }
		const double weightMax = *std::max_element(weights.begin(), weights.end());

		std::vector<int> owners(centroids.size(), -1);
		for (size_t pieceIdx = 0; pieceIdx + 1 < pieceCuts.size(); pieceIdx++)
		{
			const std::vector<uint32_t> piece = Scene::SelectTrianglePiece(centroids, weights, pieceCuts, pieceIdx);
			EXPECT_TRUE(std::is_sorted(piece.begin(), piece.end()));
			double pieceWeight = 0.0;
			for (const uint32_t triangleIdx : piece)
			{
				EXPECT_EQ(owners[triangleIdx], -1);
				owners[triangleIdx] = static_cast<int>(pieceIdx);
				pieceWeight += weights[triangleIdx];
			}

			// each bisection level may miss its target by half a triangle weight
			const double target = (pieceCuts[pieceIdx + 1] - pieceCuts[pieceIdx]) * weightTotal;
			EXPECT_NEAR(pieceWeight, target, 3.0 * weightMax);

			// the same inputs give the same piece
			EXPECT_EQ(Scene::SelectTrianglePiece(centroids, weights, pieceCuts, pieceIdx), piece);
		}
		EXPECT_EQ(std::count(owners.begin(), owners.end(), -1), 0);
	}

	// a single piece returns every triangle in order
	TEST(MeshSamplingSplitTests, ReturnsAllTrianglesForOnePiece)
	{
		std::vector<glm::vec3> centroids;
		std::vector<double> weights;
		MakeTriangles(100, centroids, weights);

		const std::vector<uint32_t> piece = Scene::SelectTrianglePiece(centroids, weights, { 0.0, 1.0 }, 0);

		ASSERT_EQ(piece.size(), 100u);
		for (uint32_t i = 0; i < 100; i++) { EXPECT_EQ(piece[i], i); }
	}

} // namespace
