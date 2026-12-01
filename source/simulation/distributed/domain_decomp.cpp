// domain_decomp.cpp

// external
#include <memory>
#include <stdexcept>

// internal
#include "domain_decomp.h"
#include "layouts/decomp_aabb_columns.h"
#include "layouts/decomp_aabb_orb.h"
#include "layouts/decomp_aabb_slabs.h"
#include "layouts/decomp_sfc_hilbert.h"



namespace Dist
{
	std::unique_ptr<IDomainDecomp> MakeDomainDecomp(const Base::DomainDecompMethod method)
	{
		switch (method)
		{
			case Base::DomainDecompMethod::AABB_Slabs:
			{
				return std::make_unique<Decomp_AABB_Slabs>();
			}
			case Base::DomainDecompMethod::AABB_Columns:
			{
				return std::make_unique<Decomp_AABB_Columns>();
			}
			case Base::DomainDecompMethod::AABB_Orb:
			{
				return std::make_unique<Decomp_AABB_Orb>();
			}
			case Base::DomainDecompMethod::SFC_Hilbert:
			{
				return std::make_unique<Decomp_SFC_Hilbert>();
			}
		}

		throw std::runtime_error("Unsupported domain decomp method requested.");
	}

	void FillHaloLookupData(
		const IDomainDecomp& domainDecomp,
		const int N_ranks,
		DomainDecompLookupData& data)
	{
		data.N_ranks = N_ranks;
		data.haloExtentAABB_ByRank.resize(static_cast<uint64_t>(N_ranks));
		data.neighborRankOffsets_ByRank.assign(1, 0);
		data.neighborRanks.clear();
		for (int rank = 0; rank < N_ranks; rank++)
		{
			const std::vector<int>& neighborRanks = domainDecomp.NeighborRanks(rank);
			data.haloExtentAABB_ByRank[rank] = domainDecomp.HaloExtentAABB(rank);
			data.neighborRanks.insert(data.neighborRanks.end(), neighborRanks.begin(), neighborRanks.end());
			data.neighborRankOffsets_ByRank.push_back(static_cast<uint32_t>(data.neighborRanks.size()));
		}
	}

} // namespace Dist
