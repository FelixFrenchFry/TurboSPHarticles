// neighbor_search.cuh
#pragma once

// external
#include <cstdint>

// internal
#include "common.cuh"
#include "gpu_cuda_backend.h"
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/core/cell_frame.h"



namespace Sim
{
	class NeighborSearch_CellLinkedList_Compact_GPU_CUDA
	{
	public:

		explicit NeighborSearch_CellLinkedList_Compact_GPU_CUDA(SimBackend_GPU_CUDA& backend)
			: be_{ backend } {}

		void Init();

		// requires fluid, boundary, rigid particles in cell order from a preceding DataReOrder()
		void Construct(const SimParams& params);

		void Query_Count(const SimParams& params);

		void Query_Fill(const SimParams& params);

		void DataReOrder(const SimParams& params);

		// re-orders particle fields ahead of a full solver step, which re-initializes some of them,
		// so permutations of those fields are skipped (TODO: update if solver step behavior changes)
		// (currently omitted are velPred, accPress, sourceTerm, diagElem, density, and pressure without warm start)
		void DataReOrder_SolverStep(const SimParams& params);

		Mem::ParticleClassMemUsage GetMemUsage() const;

		// the cell IDs kept in the shared scratch for the next construction are about to be overwritten
		void InvalidateReusableCellIds() { cellIdsAvailableForReuse_ = false; }

		// boundary particles were replaced since the last re-order
		void InvalidateStaticBoundary()
		{
			staticBoundarySorted_ = false;
			staticBoundaryCellListBuilt_ = false;
		}

	private:

		// leading cell ID bits that bucket the merged cell IDs for the stencil cell lookups
		static constexpr uint32_t N_CELL_PREFIX_BITS = 20;
		static constexpr uint32_t N_CELL_PREFIX_BUCKETS = 1u << N_CELL_PREFIX_BITS;

		SimBackend_GPU_CUDA& be_;

		// grid metadata
		float cellSize_ = 0.0f;
		float cellSizeInv_ = 0.0f;
		uint32_t cellQueryReach_ = 1;
		CellCoordFrame cellFrame_ = {};
		uint32_t N_nonEmptyCellsF_ = 0;
		uint32_t N_nonEmptyCellsB_ = 0;
		uint32_t N_nonEmptyCellsR_ = 0;
		uint32_t N_nonEmptyCellsAny_ = 0;
		uint32_t N_queryCellSlots_ = 0;
		uint32_t cellPrefixShift_ = 0; // cell ID right shift to the prefix bucket
		uint32_t N_cellPrefixBuckets_ = N_CELL_PREFIX_BUCKETS; // prefix buckets the in-frame cell IDs reach
		bool particlesMatchCurrentCellOrder_ = false;
		bool cellIdsAvailableForReuse_ = false;

		// boundary particles stay sorted with a valid cell list until replaced or the cell frame changes
		// (serial layout only)
		bool staticBoundarySorted_ = false;
		bool staticBoundaryCellListBuilt_ = false;
		CellCoordFrame staticBoundaryCellFrame_ = {};
		float staticBoundaryCellSize_ = 0.0f;

		// data structures
		DeviceBuffer<uint64_t> d_uniqueCellIdF_; // unique cell IDs of non-empty cells
		DeviceBuffer<uint32_t> d_cellStartIdxF_; // per-cell start index in the re-ordered particle arrays
		DeviceBuffer<uint32_t> d_sortedParticleIdxF_; // fluid particle permutation / per-particle compact cell index

		DeviceBuffer<uint64_t> d_uniqueCellIdB_;
		DeviceBuffer<uint32_t> d_cellStartIdxB_;

		DeviceBuffer<uint64_t> d_uniqueCellIdR_;
		DeviceBuffer<uint32_t> d_cellStartIdxR_;
		DeviceBuffer<uint32_t> d_sortedParticleIdxR_; // rigid particle permutation / per-particle compact cell index

		DeviceBuffer<uint64_t> d_uniqueCellIdAny_; // unique cell IDs of all non-empty fluid/boundary/rigid cells
		DeviceBuffer<uint32_t> d_cellPrefixStartIdxAny_; // per-bucket start index into one sorted occupied-cell table, bucketed by the top cell ID bits
		DeviceBuffer<uint32_t> d_cellPrefixStartIdxHaloAny_; // the same for the halo cells of the distributed layout
		DeviceBuffer<GPU::CellRangeByAny> d_cellRangeByAny_; // merged-cell to fluid/boundary particle ranges
		DeviceBuffer<GPU::CellRange> d_cellRangeRByAny_; // merged-cell to rigid particle ranges

		// helpers
		void EnsureStorageAllocation();
		void UpdateCellFrame();
		void UpdateStaticBoundaryState();
		void ReOrderParticleData(const SimParams& params, bool permuteSolverFields);
		void BuildCompactCellList(
			DeviceBuffer<uint64_t>& d_uniqueCellId,
			DeviceBuffer<uint32_t>& d_cellStartIdx,
			uint32_t* d_markerScanScratch,
			const uint64_t* d_cellIdSorted,
			uint32_t N, uint32_t& N_nonEmptyCells);

		void BuildMergedCompactCellRanges();
		void BuildCellPrefixStartIdx();
		void BuildQueryCellRefCache();
		void QueryFluidNeighborBlocks(uint32_t N_ownedF, const uint8_t* particleFlagsF);
	};

} // namespace Sim
