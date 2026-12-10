// decomp_aabb_orb.h
#pragma once

// external
#include <vector>

// internal
#include "source/simulation/distributed/domain_decomp.h"
#include "aabb_orb_layout.h"



namespace Dist
{
	// dynamically sized AABB boxes, split by orthogonal recursive bisection
	class Decomp_AABB_Orb final : public IDomainDecomp
	{
	public:

		const char* Name() const override { return "Decomp_AABB_Orb"; }

		void Build(const DomainDecompInput& input) override;
		const AABB& GlobalExtentAABB() const override;

		int OwnerRank(const glm::vec3& position) const override;

		const std::vector<int>& NeighborRanks(int rank) const override;
		AABB OwnedExtentAABB(int rank) const override;
		AABB HaloExtentAABB(int rank) const override;

		bool IsValidForRankCount(int N_ranks) const override;
		void FillProfileBinning(DomainDecompProfileBinning& binning) const override;
		void Repartition(
			const DomainDecompRepartitionProfile& profile,
			std::span<const double> loadByRank,
			Base::LoadBalanceWeightModel weightModel) override;
		bool RepartitionByLevels(const LevelProfileFn& levelProfile) override;
		void FillLookupData(DomainDecompLookupData& data) const override;

	private:

		// fixed-resolution X/Y/Z histogram over the global domain
		static constexpr uint32_t PROFILE_BIN_COUNT_PER_AXIS = 128;
		static constexpr uint32_t PROFILE_BIN_COUNT =
			PROFILE_BIN_COUNT_PER_AXIS * PROFILE_BIN_COUNT_PER_AXIS * PROFILE_BIN_COUNT_PER_AXIS;

		// cut halo weight ratio required to switch between viable split axes
		static constexpr float SPLIT_AXIS_SWITCH_RATIO = 1.25f;

		// bins per node axis of the level repartition histograms, halved while a level's bins exceed the budget
		static constexpr uint32_t LEVEL_BINS_PER_AXIS_MAX = 256;
		static constexpr uint32_t LEVEL_BINS_PER_AXIS_MIN = 16;
		static constexpr uint64_t LEVEL_BIN_BUDGET = 3ull * 256ull * 4096ull;

		AABBOrbLayout orbLayout_;
	};

} // namespace Dist
