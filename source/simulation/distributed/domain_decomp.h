// domain_decomp.h
#pragma once

// external
#include <algorithm>
#include <cstdint>
#include <functional>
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
		std::vector<int> computeNodeBeginRanks{}; // first rank of every compute node after the first, empty for one node
	};

	// a rank's resident memory, its load in the current weights, plus the memory pool it draws from
	struct RankMemorySample
	{
		double memoryBytes = 0.0;
		double load = 0.0;
		int poolId = 0;               // the ranks of a pool are numbered contiguously
		double poolBudgetBytes = 0.0; // memory the whole pool may use (0 if unknown)
	};

	// first rank of every compute node after the first, from the node of every rank
	// (empty if the ranks of some node are not numbered contiguously)
	inline std::vector<int> NodeBeginRanksOf(const std::span<const int> nodeId_ByRank)
	{
		std::vector<int> computeNodeBeginRanks;
		std::vector<int> seenNodeIds;
		const int N_ranks = static_cast<int>(nodeId_ByRank.size());
		for (int rank = 0; rank < N_ranks; rank++)
		{
			if (rank != 0 && nodeId_ByRank[rank] == nodeId_ByRank[rank - 1]) { continue; }
			seenNodeIds.push_back(nodeId_ByRank[rank]);
			if (rank != 0) { computeNodeBeginRanks.push_back(rank); }
		}
		std::sort(seenNodeIds.begin(), seenNodeIds.end());
		if (std::adjacent_find(seenNodeIds.begin(), seenNodeIds.end()) != seenNodeIds.end()) { return {}; }
		return computeNodeBeginRanks;
	}

	// one tree level of a recursive bisection repartition, the owned particles that reach an active node of the level
	// add their weight to that node's per-axis histograms at [ (slot * 3 + axis) * N_binsPerAxis + bin ]
	struct OrbLevelProfileQuery
	{
		// bisection tree whose cuts above the level are final, root first
		std::span<const DomainDecompLookupOrbNode> nodes;
		std::span<const uint8_t> depth_ByNode;
		uint32_t level = 0;

		// histogram slot of every active node of the level, -1 for every other node
		std::span<const int32_t> slot_ByNode;
		uint32_t N_slots = 0;
		uint32_t N_binsPerAxis = 0;

		// first bin position plus inverse bin width of every slot axis, indexed by [ slot * 3 + axis ]
		std::span<const float> binMin_BySlotAxis;
		std::span<const float> binWidthInv_BySlotAxis;

		// particle weights of the weight model
		ParticleTypeWeights weights{};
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
			std::span<const double> loadByRank) = 0;

		// fills the globally reduced histograms of one level query, the same on every rank
		using LevelProfileFn = std::function<void(const OrbLevelProfileQuery& query, std::vector<uint64_t>& weightBySlotAxisBin)>;

		// re-derives the rank subdomains by recursive bisection one tree level at a time, placing each cut
		// on histograms over its own node (false for strategies without levels, which take the profile instead)
		// (optional compute times move each cut's share toward its slower side, optional memory samples then hold it in budget)
		virtual bool RepartitionByLevels(
			const LevelProfileFn& levelProfile,
			std::span<const double> computeTimeNs_ByRank,
			std::span<const double> computeTimeErrorNs_ByRank,
			std::span<const RankMemorySample> memory_ByRank)
		{
			(void)levelProfile;
			(void)computeTimeNs_ByRank;
			(void)computeTimeErrorNs_ByRank;
			(void)memory_ByRank;
			return false;
		}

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
