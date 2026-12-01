// sfc_hilbert_layout.h
#pragma once

// external
#include <cstdint>
#include <vector>

// internal
#include "source/simulation/distributed/domain_decomp_lookup.h"
#include "source/simulation/distributed/domain_geometry.h"
#include "sfc_hilbert_cells.h"



namespace Dist
{
	// cube cells of two stored halo radii over the global domain
	SfcHilbertGrid MakeSfcHilbertGrid(const AABB& globalBounds, float haloRadius);

	// cell regions from the key ranges of a Hilbert curve
	class SfcHilbertLayout final
	{
	public:

		void Build(
			const AABB& globalBounds,
			float haloRadius,
			const std::vector<uint64_t>& firstKey_ByRank);

		// reuse the stored global bounds and cell grid
		void Rebuild(const std::vector<uint64_t>& firstKey_ByRank);

		const AABB& GlobalExtentAABB() const;

		int OwnerRank(const glm::vec3& position) const;

		// copies the data OwnerRank reads
		void FillOwnerLookupData(DomainDecompLookupData& data) const;

		const std::vector<int>& NeighborRanks(int rank) const;
		AABB OwnedExtentAABB(int rank) const;
		AABB HaloExtentAABB(int rank) const;
		int RankCount() const { return static_cast<int>(firstKey_ByRank_.size()); }
		const SfcHilbertCells& Cells() const { return cells_; }

		bool IsValidForRankCount(int N_ranks) const;

	private:

		AABB globalBounds_;
		std::vector<uint64_t> firstKey_ByRank_;
		SfcHilbertCells cells_;
		std::vector<AABB> ownedExtent_ByRank_; // bounding box of the rank's cells inside the grid
		std::vector<std::vector<int>> neighborRanks_ByRank_; // owners of cells next to the rank's cells, in either direction
	};

} // namespace Dist
