// orb_cut_feedback.cpp

// external
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/vec3.hpp>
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
		decomp->Build({ .globalBounds = { { 0.0f, 0.0f, 0.0f }, { 4.0f, 1.0f, 1.0f } }, .haloRadius = 0.05f, .N_ranks = N_ranks });
		return decomp;
	}

	void Repartition(
		Dist::IDomainDecomp& decomp, const Lattice& lattice,
		const std::span<const double> times = {}, const std::span<const double> errors = {})
	{
		const bool repartitioned = decomp.RepartitionByLevels(
			[&](const Dist::OrbLevelProfileQuery& query, std::vector<uint64_t>& weightBySlotAxisBin)
		{
			Dist::AccumulateOrbLevelProfile(
				query, lattice.x, lattice.y, lattice.z, Dist::ParticleWeightView{ .weight = 1 }, weightBySlotAxisBin, "fluid");
		}, times, errors, {});
		ASSERT_TRUE(repartitioned);
	}

	// owned particles per rank, plus the work time per rank when particles left of x = 2 cost twice as much
	std::vector<double> OwnedCounts(const Dist::IDomainDecomp& decomp, const Lattice& lattice, const int N_ranks, std::vector<double>* times = nullptr)
	{
		std::vector<double> counts(N_ranks, 0.0);
		if (times) { times->assign(N_ranks, 0.0); }
		for (uint64_t i = 0; i != lattice.x.size(); i++)
		{
			const int owner = decomp.OwnerRank({ lattice.x[i], lattice.y[i], lattice.z[i] });
			counts[owner] += 1.0;
			if (times) { (*times)[owner] += lattice.x[i] < 2.0f ? 2.0 : 1.0; }
		}
		return counts;
	}
}

TEST(OrbCutFeedbackTests, EqualTimesKeepTheLayout)
{
	const Lattice lattice = MakeLattice();
	auto reference = MakeOrb(4);
	auto corrected = MakeOrb(4);
	Repartition(*reference, lattice);
	Repartition(*corrected, lattice);

	const std::vector<double> times(4, 1.0);
	Repartition(*corrected, lattice, times);
	EXPECT_EQ(OwnedCounts(*reference, lattice, 4), OwnedCounts(*corrected, lattice, 4));
}

TEST(OrbCutFeedbackTests, SlowerSideGetsLessWeight)
{
	const Lattice lattice = MakeLattice();
	auto decomp = MakeOrb(2);
	Repartition(*decomp, lattice);

	// rank 0 twice as slow: the balanced share is 1/3, half the way from 1/2 is 5/12
	const std::vector<double> times{ 2.0, 1.0 };
	Repartition(*decomp, lattice, times);
	const std::vector<double> counts = OwnedCounts(*decomp, lattice, 2);
	EXPECT_NEAR(counts[0] / (counts[0] + counts[1]), 5.0 / 12.0, 0.01);
}

TEST(OrbCutFeedbackTests, NoisyGapMovesLess)
{
	const Lattice lattice = MakeLattice();
	auto exact = MakeOrb(2);
	auto noisy = MakeOrb(2);
	Repartition(*exact, lattice);
	Repartition(*noisy, lattice);

	// a 10 % gap with standard errors of 10 % moves the cut a third as far as the exact gap does
	const std::vector<double> times{ 1.1, 1.0 };
	const std::vector<double> errors{ 0.1, 0.1 };
	Repartition(*exact, lattice, times);
	Repartition(*noisy, lattice, times, errors);
	const double exactMove = 0.5 - OwnedCounts(*exact, lattice, 2)[0] / 40000.0;
	const double noisyMove = 0.5 - OwnedCounts(*noisy, lattice, 2)[0] / 40000.0;
	EXPECT_GT(exactMove, 0.0);
	EXPECT_NEAR(noisyMove, exactMove / 3.0, 0.003);
}

TEST(OrbCutFeedbackTests, RepeatedTimesBalanceUnequalCosts)
{
	const Lattice lattice = MakeLattice();
	auto decomp = MakeOrb(4);
	Repartition(*decomp, lattice);

	// equal particle weights but particles left of x = 2 cost twice as much, measured times fix the layout
	std::vector<double> times;
	OwnedCounts(*decomp, lattice, 4, &times);
	const double initialMaxOverMean = *std::max_element(times.begin(), times.end()) / (40000.0 * 1.5 / 4);
	for (int rebalance = 0; rebalance != 12; rebalance++)
	{
		Repartition(*decomp, lattice, times);
		OwnedCounts(*decomp, lattice, 4, &times);
	}
	const double maxOverMean = *std::max_element(times.begin(), times.end()) / (40000.0 * 1.5 / 4);
	EXPECT_GT(initialMaxOverMean, 1.25);
	EXPECT_LT(maxOverMean, 1.02);
}
