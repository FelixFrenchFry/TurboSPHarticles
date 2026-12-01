// domain_decomp_lookup.h
#pragma once

// external
#include <cstdint>
#include <vector>

// internal
#include "source/base/enum_hub.h"
#include "domain_geometry.h"
#include "layouts/sfc_hilbert_cells.h"



namespace Dist
{
	// bisection tree node of an ORB owner lookup
	struct DomainDecompLookupOrbNode
	{
		int rankBegin = 0; // owner rank at leaves
		int lowerNode = -1; // child node indices, -1 at leaves
		int upperNode = -1;
		int splitAxis = 0;
		float splitPosition = 0.0f;
	};

	// plain-data copy of a domain decomp for owner and halo queries outside the decomp classes
	struct DomainDecompLookupData
	{
		Base::DomainDecompMethod method = Base::DomainDecompMethod::AABB_Slabs;
		int N_ranks = 0;

		// slabs: walls along the split axis
		int splitAxis = 0;
		std::vector<float> splitPositions;

		// columns: X walls, then one row of Z walls per X section
		int N_sectionsX = 0;
		int N_sectionsZ = 0;
		std::vector<float> xSplitPositions;
		std::vector<float> zSplitPositions;

		// ORB: bisection tree, root first
		std::vector<DomainDecompLookupOrbNode> orbNodes;

		// SFC: cube cell grid and the first Hilbert key of every rank
		SfcHilbertGrid sfcGrid;
		std::vector<uint64_t> sfcFirstKey_ByRank;

		// halo extent and neighbor ranks of every rank
		// (neighbor ranks of a rank lie in [ neighborRankOffsets_ByRank[rank], neighborRankOffsets_ByRank[rank + 1] ))
		std::vector<AABB> haloExtentAABB_ByRank;
		std::vector<uint32_t> neighborRankOffsets_ByRank;
		std::vector<int> neighborRanks;
	};

} // namespace Dist
