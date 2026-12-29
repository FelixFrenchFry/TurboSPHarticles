// orb_memory_limit.cpp

// external
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <vector>

// internal
#include "source/simulation/cpu_simd/backend/distributed/orb_level_profile_accumulation.h"
#include "source/simulation/distributed/domain_decomp.h"



namespace
{
	// lattice of equal weight particles over a long box, so the first cut is along x
	struct Lattice
	{
		std::vector<float> x, y, z;
	};

	Lattice MakeLattice()
	{
		Lattice lattice;
		for (int i = 0; i < 400; i++)
		{
			for (int j = 0; j < 10; j++)
			{
				for (int k = 0; k < 10; k++)
				{
					lattice.x.push_back((i + 0.5f) * 0.01f);
					lattice.y.push_back((j + 0.5f) * 0.1f);
					lattice.z.push_back((k + 0.5f) * 0.1f);
				}
			}
		}
		return lattice;
	}

	std::unique_ptr<Dist::IDomainDecomp> MakeOrb(const int N_ranks)
	{
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Orb);
		decomp->Build({
			.globalBounds = { { 0.0f, 0.0f, 0.0f }, { 4.0f, 1.0f, 1.0f } },
			.haloRadius = 0.05f,
			.N_ranks = N_ranks });
		return decomp;
	}

	void Repartition(
		Dist::IDomainDecomp& decomp,
		const Lattice& lattice,
		const std::span<const Dist::RankMemorySample> memory = {})
	{
		const bool repartitioned = decomp.RepartitionByLevels(
			[&](const Dist::OrbLevelProfileQuery& query, std::vector<uint64_t>& weightBySlotAxisBin)
		{
			Dist::AccumulateOrbLevelProfile(
				query, lattice.x, lattice.y, lattice.z, Dist::ParticleWeightView{ .weight = 1 }, weightBySlotAxisBin, "fluid");
		}, {}, {}, memory);
		ASSERT_TRUE(repartitioned);
	}

	std::vector<double> OwnedCounts(const Dist::IDomainDecomp& decomp, const Lattice& lattice, const int N_ranks)
	{
		std::vector<double> counts(N_ranks, 0.0);
		for (uint64_t i = 0; i != lattice.x.size(); i++)
		{
			counts[decomp.OwnerRank({ lattice.x[i], lattice.y[i], lattice.z[i] })] += 1.0;
		}
		return counts;
	}

	// two ranks of equal load, each its own pool
	std::vector<Dist::RankMemorySample> TwoPools(
		const double memory0,
		const double budget0,
		const double memory1,
		const double budget1)
	{
		return {
			{ .memoryBytes = memory0, .load = 1.0, .poolId = 0, .poolBudgetBytes = budget0 },
			{ .memoryBytes = memory1, .load = 1.0, .poolId = 1, .poolBudgetBytes = budget1 } };
	}

} // namespace anonymous

TEST(OrbMemoryLimitTests, FittingMemoryKeepsTheLayout)
{
	const Lattice lattice = MakeLattice();
	auto reference = MakeOrb(4);
	auto limited = MakeOrb(4);
	Repartition(*reference, lattice);
	Repartition(*limited, lattice);

	// two nodes of two ranks, far below their budgets
	const std::vector<Dist::RankMemorySample> memory{
		{ .memoryBytes = 10.0, .load = 1.0, .poolId = 0, .poolBudgetBytes = 1000.0 },
		{ .memoryBytes = 30.0, .load = 1.0, .poolId = 0, .poolBudgetBytes = 1000.0 },
		{ .memoryBytes = 20.0, .load = 1.0, .poolId = 2, .poolBudgetBytes = 1000.0 },
		{ .memoryBytes = 20.0, .load = 1.0, .poolId = 2, .poolBudgetBytes = 1000.0 } };
	Repartition(*reference, lattice);
	Repartition(*limited, lattice, memory);
	EXPECT_EQ(OwnedCounts(*reference, lattice, 4), OwnedCounts(*limited, lattice, 4));
}

TEST(OrbMemoryLimitTests, FullSideGetsLessWeight)
{
	const Lattice lattice = MakeLattice();
	auto decomp = MakeOrb(2);
	Repartition(*decomp, lattice);

	// rank 0 holds 100 at half the weight, so a budget of 80 allows it 2/5 of the weight
	Repartition(*decomp, lattice, TwoPools(100.0, 80.0, 50.0, 1000.0));
	const std::vector<double> counts = OwnedCounts(*decomp, lattice, 2);
	EXPECT_NEAR(counts[0] / (counts[0] + counts[1]), 0.4, 0.01);
}

TEST(OrbMemoryLimitTests, CutsWithinAPoolHaveNoLimit)
{
	const Lattice lattice = MakeLattice();
	auto reference = MakeOrb(2);
	auto limited = MakeOrb(2);
	Repartition(*reference, lattice);
	Repartition(*limited, lattice);

	// both ranks share one pool, the cut between them cannot change its total
	const std::vector<Dist::RankMemorySample> memory{
		{ .memoryBytes = 100.0, .load = 1.0, .poolId = 0, .poolBudgetBytes = 10.0 },
		{ .memoryBytes = 50.0, .load = 1.0, .poolId = 0, .poolBudgetBytes = 10.0 } };
	Repartition(*reference, lattice);
	Repartition(*limited, lattice, memory);
	EXPECT_EQ(OwnedCounts(*reference, lattice, 2), OwnedCounts(*limited, lattice, 2));
}

TEST(OrbMemoryLimitTests, TooLittleMemoryFillsBothBudgetsEqually)
{
	const Lattice lattice = MakeLattice();
	auto decomp = MakeOrb(2);
	Repartition(*decomp, lattice);

	// neither share fits both budgets of 60, equal filling needs 200 s = 150 - 200 s
	Repartition(*decomp, lattice, TwoPools(100.0, 60.0, 50.0, 60.0));
	const std::vector<double> counts = OwnedCounts(*decomp, lattice, 2);
	EXPECT_NEAR(counts[0] / (counts[0] + counts[1]), 0.375, 0.01);
}
