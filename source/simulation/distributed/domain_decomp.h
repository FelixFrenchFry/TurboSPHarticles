// domain_decomp.h
#pragma once

// external
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// internal
#include "source/base/enum_hub.h"
#include "domain_decomp_lookup.h"
#include "domain_geometry.h"
#include "repartition_profile.h"
#include "layouts/sfc_hilbert_cells.h"



namespace Dist
{
	// input used to build a domain decomp
	struct DomainDecompInput
	{
		AABB globalBounds;
		float haloRadius = 0.0f; // complete stored halo extent
		int N_ranks = 1;
	};

	// interface for domain decomp strategies
	class IDomainDecomp
	{
	public:

		virtual ~IDomainDecomp() = default;

		virtual const char* Name() const = 0;
		virtual void Build(const DomainDecompInput& input) = 0;
		virtual const AABB& GlobalExtentAABB() const = 0;

		// owner query used for migration and local classification
		virtual int OwnerRank(const glm::vec3& position) const = 0;

		virtual const std::vector<int>& NeighborRanks(int rank) const = 0;

		// bounded rank extents for diagnostics, particle halos extend past outer global faces
		virtual AABB OwnedExtentAABB(int rank) const = 0;
		virtual AABB HaloExtentAABB(int rank) const = 0;

		virtual bool IsValidForRankCount(int N_ranks) const = 0;

		// describes the bins of the strategy-defined spatial weight profile
		virtual void FillProfileBinning(DomainDecompProfileBinning& binning) const = 0;

		// re-derives the rank subdomains from the globally reduced weight profile
		virtual void Repartition(
			const DomainDecompRepartitionProfile& profile,
			std::span<const double> loadByRank,
			Base::LoadBalanceWeightModel weightModel) = 0;

		// copies the owner lookup, halo extents, and neighbor ranks into plain arrays
		virtual void FillLookupData(DomainDecompLookupData& data) const = 0;

		// cell lookup of decomps whose rank regions are cell sets instead of boxes
		// (nullptr for the AABB decomps)
		virtual const SfcHilbertCells* SfcHilbertCellLookup() const { return nullptr; }
	};

	// domain decomp factory
	std::unique_ptr<IDomainDecomp> MakeDomainDecomp(Base::DomainDecompMethod method);

	// fills the halo extents and neighbor ranks of every rank, shared by all decomp strategies
	void FillHaloLookupData(
		const IDomainDecomp& domainDecomp,
		int N_ranks,
		DomainDecompLookupData& data);

} // namespace Dist
