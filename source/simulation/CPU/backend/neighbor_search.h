// neighbor_search.h
#pragma once

// external
#include <array>
#include <bit>
#include <boost/container/small_vector.hpp>
#include <cstdint>
#include <span>
#include <tbb/enumerable_thread_specific.h>
#include <vector>

// internal
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/core/cell_frame.h"



namespace Sim
{
	// forward declarations
	class SimBackend_CPU;

	// ---------------------------------------------------------------------------------------------
	// --- [ cell linked list compact implementation ] ---------------------------------------------
	// ---------------------------------------------------------------------------------------------

	class NeighborSearch_CellLinkedList_Compact_CPU
	{
	public:

		explicit NeighborSearch_CellLinkedList_Compact_CPU(SimBackend_CPU& backend)
			: be_{ backend } {}

		void Init();

		void Construct(const SimParams& params);

		void Query_Count(const SimParams& params);

		void Query_Fill(const SimParams& params);

		void DataReOrder(const SimParams& params);

		// re-orders particle fields ahead of a full solver step, which re-initializes some of them,
		// so permutations of those fields are skipped (TODO: update if solver step behavior changes)
		// (currently omitted are velPred, accPress, sourceTerm, diagElem, density, and pressure without warm start)
		void DataReOrder_SolverStep(const SimParams& params);

		// provides views onto the latest local re-order permutation
		// (non-owning, valid until the next re-order or construction)
		bool TryGetLastParticleReOrder(
			std::span<const uint32_t>& oldFluidLocalIdx_FromNewLocalIdx,
			std::span<const uint32_t>& oldBoundaryLocalIdx_FromNewLocalIdx) const;

		Mem::ParticleClassMemUsage GetMemUsage() const;

	private:

		SimBackend_CPU& be_;

		// grid metadata
		float cellSize_ = 0.0f;
		float cellSizeInv_ = 0.0f;
		uint32_t cellQueryReach_ = 1; // query range in cells around each particle
		static constexpr uint32_t N_CELL_FRAME_REBUILD_MARGIN = 8; // hysteresis buffer
		static constexpr uint32_t N_CELL_PREFIX_BITS = 20;
		static constexpr uint32_t N_CELL_PREFIX_BUCKETS = 1u << N_CELL_PREFIX_BITS;
		static constexpr uint32_t N_QUERY_CELL_INLINE = 96;
		static constexpr uint32_t N_QUERY_LOOKUP_CACHE = 16384;
		static constexpr uint32_t N_CELL_RUN_ORDER_INTERVAL = 16; // fluid re-orders per ordering of the cell runs along the curve
		static_assert(std::has_single_bit(N_QUERY_LOOKUP_CACHE),
			"Query lookup cache size must be a power of two.");

		// local grid frame in cell coordinates
		CellCoordFrame cellFrame_ = {};
		bool cellFrameValid_ = false;

		// also marks the cell frame as current, and only holds until a particle moves
		bool cellIdsMatchCurrentParticleOrder_ = false;

		// half-open particle index range of one occupied cell
		struct CellRange
		{
			uint32_t begin = 0;
			uint32_t end = 0;
		};

		// resolved cell ranges, shared by every query work until the next cell directory build
		struct CellRangeCache
		{
			struct Entry
			{
				uint64_t cellId = EMPTY_64;
				uint32_t generation = 0;
				CellRange rangeF = {};
				CellRange haloRangeF = {};
				CellRange rangeB = {};
				CellRange haloRangeB = {};
				CellRange rangeR = {};
			};

			std::array<Entry, N_QUERY_LOOKUP_CACHE> entries{};

			Entry* Find(const uint64_t cellId, const uint32_t generation) noexcept
			{
				const uint32_t cacheSlot = static_cast<uint32_t>(cellId ^ (cellId >> 32))
					& (N_QUERY_LOOKUP_CACHE - 1u);
				Entry& entry = entries[cacheSlot];
				if (entry.cellId != cellId || entry.generation != generation)
				{
					return nullptr;
				}

				return &entry;
			}

			Entry& Insert(const uint64_t cellId, const uint32_t generation) noexcept
			{
				const uint32_t cacheSlot = static_cast<uint32_t>(cellId ^ (cellId >> 32))
					& (N_QUERY_LOOKUP_CACHE - 1u);
				Entry& entry = entries[cacheSlot];
				entry = {};
				entry.cellId = cellId;
				entry.generation = generation;
				return entry;
			}
		};

		// per-thread query scratch, reused by every query work a thread runs
		struct QueryMetaScratch
		{
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE> rangesF;
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE> rangesB;
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE> rangesR;
			CellRangeCache cellRangeCache;
		};
		mutable tbb::enumerable_thread_specific<QueryMetaScratch> queryMetaScratch_;

		// stamped onto the cached cell ranges and advanced by every cell directory build
		// (never reset, because the thread-local caches outlive an Init())
		uint32_t cellDirectoryGeneration_ = 0;

		// scratch buffers shared by the serial compact-cell sorting and directory-build phases
		// (radix sorting uses all three buffers, directory building reuses chunkData afterward)
		struct CompactCellBuildScratch
		{
			std::vector<uint64_t> cellIds;
			std::vector<uint32_t> particleOrder;
			std::vector<uint32_t> chunkData;
		};

		// per-bucket start index into one sorted occupied-cell table, bucketed by the top cell ID bits
		using CellPrefixStartIdx = std::array<uint32_t, N_CELL_PREFIX_BUCKETS + 1>;

		// data structures
		std::vector<uint64_t> cellIdF_; // per-particle cell ID (Hilbert index, B and R use Morton codes)
		std::vector<uint32_t> cellStartIdxF_; // per-cell start index into the re-ordered particle SoAs
		std::vector<uint32_t> particleOrderF_; // re-order scratch permutation for fluid particles
		std::vector<uint64_t> uniqueCellIdF_; // per-cell IDs of sorted non-empty cells
		CellPrefixStartIdx cellPrefixStartIdxF_{};
		std::vector<uint32_t> cellStartIdxHaloF_;
		std::vector<uint64_t> uniqueCellIdHaloF_;
		CellPrefixStartIdx cellPrefixStartIdxHaloF_{};

		std::vector<uint64_t> cellIdB_;
		std::vector<uint32_t> cellStartIdxB_;
		std::vector<uint32_t> particleOrderB_;
		std::vector<uint64_t> uniqueCellIdB_;
		CellPrefixStartIdx cellPrefixStartIdxB_{};
		std::vector<uint32_t> cellStartIdxHaloB_;
		std::vector<uint64_t> uniqueCellIdHaloB_;
		CellPrefixStartIdx cellPrefixStartIdxHaloB_{};

		std::vector<uint64_t> cellIdR_;
		std::vector<uint32_t> cellStartIdxR_;
		std::vector<uint32_t> particleOrderR_;
		std::vector<uint64_t> uniqueCellIdR_;
		CellPrefixStartIdx cellPrefixStartIdxR_{};

		uint32_t cellPrefixShift_ = 0; // cell ID right shift to the prefix bucket
		uint32_t N_cellPrefixBuckets_ = N_CELL_PREFIX_BUCKETS; // prefix buckets the in-frame cell IDs reach
		uint32_t cellPrefixShiftF_ = 0; // the same for the Hilbert cell IDs of F particles
		uint32_t N_cellPrefixBucketsF_ = N_CELL_PREFIX_BUCKETS;
		uint32_t N_solverReOrdersF_ = 0; // fluid solver-step re-orders since Init()

		CompactCellBuildScratch compactCellBuildScratch_;

		// helpers
		void UpdateCellFrame();
		void ReOrderParticleData(const SimParams& params, bool permuteSolverFields);
		const CellRangeCache::Entry& ResolveCellQueryRanges(
			uint64_t cellId, uint32_t lx, uint32_t ly, uint32_t lz,
			CellRangeCache& cellRangeCache) const noexcept;
		void OrderFluidCellRunsAlongCurve(
			std::span<const uint64_t> cellIdsF, std::span<const uint32_t> particleOrderF,
			std::span<uint32_t> orderedParticleOrderF) const;

		// appends the non-empty cell ranges of an inclusive cell-coordinate box,
		// using cached binary searches over the sorted occupied-cell IDs
		void GatherBoxQueryRanges(
			int cxBegin, int cxEnd, int cyBegin, int cyEnd, int czBegin, int czEnd,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesF,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesB,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesR) const;
		void GatherCellQueryRanges(
			int cx, int cy, int cz,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesF,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesB,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesR) const;
		void GatherChunkQueryRanges(
			uint32_t begin, uint32_t end,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesF,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesB,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesR) const;

		static void BuildCellPrefixStartIdx(
			std::span<const uint64_t> uniqueCellIds, uint32_t cellPrefixShift, uint32_t N_cellPrefixBuckets,
			CellPrefixStartIdx& cellPrefixStartIdx) noexcept;
		// finds the compact cell index of an in-frame cell ID within its prefix bucket
		static uint32_t FindCompactCellIdx(
			const std::vector<uint64_t>& uniqueCellIds, uint64_t cellId,
			const CellPrefixStartIdx& cellPrefixStartIdx, uint32_t cellPrefixShift) noexcept;

		inline bool IsInsideSimDomain(float x, float y, float z) const noexcept;
		inline bool IsInsideCellFrame(int cx, int cy, int cz) const noexcept;
		inline uint64_t MapToCellId_Morton(int cx, int cy, int cz) const noexcept;
		inline uint64_t MapToCellId_Hilbert(int cx, int cy, int cz) const noexcept;
		inline uint64_t MapLocalToCellId_Hilbert(uint32_t lx, uint32_t ly, uint32_t lz) const noexcept;
		static inline uint64_t SpreadBitsWithGaps_20to60(uint32_t v) noexcept;
	};

} // namespace Sim
