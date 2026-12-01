// decomp_sfc_hilbert.h
#pragma once

// external
#include <array>
#include <cstdint>
#include <vector>

// internal
#include "source/simulation/distributed/domain_decomp.h"
#include "sfc_hilbert_layout.h"



namespace Dist
{
	// dynamically sized key ranges of a Hilbert curve over cube cells
	class Decomp_SFC_Hilbert final : public IDomainDecomp
	{
	public:

		const char* Name() const override { return "Decomp_SFC_Hilbert"; }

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

		const SfcHilbertCells* SfcHilbertCellLookup() const override { return &sfcLayout_.Cells(); }

	private:

		// at most as many profile blocks as the ORB profile has bins
		static constexpr uint64_t PROFILE_BLOCK_COUNT_MAX = 128ull * 128ull * 128ull;

		// profile blocks of 2^blockBits cells per axis, in curve order
		uint32_t blockBits_ = 0;
		std::array<uint32_t, 3> N_blocks_ByAxis_{ 1, 1, 1 };
		std::vector<uint32_t> blockIdx_ByCurveIdx_;
		std::vector<uint64_t> blockKey_ByCurveIdx_;

		SfcHilbertLayout sfcLayout_;
	};

} // namespace Dist
