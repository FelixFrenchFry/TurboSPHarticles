// aabb_slab_layout.h
#pragma once

// external
#include <cstdint>
#include <vector>

// internal
#include "source/simulation/distributed/domain_decomp_lookup.h"
#include "source/simulation/distributed/domain_geometry.h"



namespace Dist
{
	// create uniformly spaced split positions for an AABB slab layout
	std::vector<float> MakeUniformSlabSplitPositions(
		const AABB& globalBounds,
		int N_ranks,
		int splitAxis);

	// create split positions placing equal cumulative weight into every slab
	std::vector<float> MakeBalancedSlabSplitPositions(
		const std::vector<uint64_t>& weightByBin,
		const AABB& globalBounds,
		int N_ranks,
		int splitAxis);

	// reusable AABB slab geometry built from ordered split positions
	class AABBSlabLayout final
	{
	public:

		void Build(
			const AABB& globalBounds,
			float haloRadius,
			int N_ranks,
			int splitAxis,
			const std::vector<float>& splitPositions);

		// re-derives the layout from new walls, keeping the state the last build was based on
		void Rebuild(const std::vector<float>& splitPositions);

		const AABB& GlobalExtentAABB() const;
		int SplitAxis() const { return splitAxis_; }
		float HaloRadius() const { return haloRadius_; }

		int OwnerRank(const glm::vec3& position) const;

		// copies the data OwnerRank reads
		void FillOwnerLookupData(DomainDecompLookupData& data) const;

		const std::vector<int>& NeighborRanks(int rank) const;
		AABB OwnedExtentAABB(int rank) const;
		AABB HaloExtentAABB(int rank) const;
		int RankCount() const { return static_cast<int>(rankSubdomains_.size()); }

		bool IsValidForRankCount(int N_ranks) const;

	private:

		struct AABBRankSubdomain
		{
			int rank = 0;
			AABB ownedBounds; // domain bounds owned by this rank
			AABB haloBounds; // particle halo, unbounded past outer global faces
			std::vector<int> neighborRanks; // ranks with halo overlap in either direction
		};

		const AABBRankSubdomain& Subdomain(int rank) const;

		std::vector<AABBRankSubdomain> BuildSlabSubdomains(
			const AABB& globalBounds,
			float haloRadius,
			int N_ranks,
			int splitAxis,
			const std::vector<float>& splitPositions) const;

		int splitAxis_ = 0;
		AABB globalBounds_;
		std::vector<AABBRankSubdomain> rankSubdomains_;
		std::vector<float> splitPositions_;
		float haloRadius_ = 0.0f;
	};

} // namespace Dist
