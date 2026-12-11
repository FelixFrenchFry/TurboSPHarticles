// decomp_aabb_slabs.h
#pragma once

// external
#include <vector>

// internal
#include "source/simulation/distributed/domain_decomp.h"
#include "aabb_slab_layout.h"



namespace Dist
{
	// dynamically sized AABB slabs, split along the axis the weighted particles spread the widest along
	class Decomp_AABB_Slabs final : public IDomainDecomp
	{
	public:

		const char* Name() const override { return "Decomp_AABB_Slabs"; }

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
		void FillLookupData(DomainDecompLookupData& data) const override;

	private:

		// placeholder axis of the uniform build, the first repartition chooses the axis
		static constexpr int INITIAL_SPLIT_AXIS = 2;
		static constexpr uint32_t PROFILE_BIN_COUNT_MIN = 256;
		static constexpr uint32_t PROFILE_BIN_COUNT_MAX = 65536;
		static constexpr uint32_t PROFILE_BINS_PER_RANK = 16;
		static constexpr float SPLIT_AXIS_SWITCH_RATIO = 1.25f;

		// bins per axis histogram, at least PROFILE_BINS_PER_RANK per slab on average
		uint32_t ProfileBinCount() const;

		AABBSlabLayout slabLayout_;
		bool hasChosenSplitAxis_ = false;
	};

} // namespace Dist
