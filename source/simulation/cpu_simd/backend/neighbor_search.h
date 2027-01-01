// neighbor_search.h
#pragma once

// external
#include <boost/container/small_vector.hpp>
#include <cstdint>
#include <span>
#include <tbb/enumerable_thread_specific.h>
#include <vector>

// internal
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/core/cell_frame.h"
#include "source/simulation/cpu_simd/simd.h"



namespace Sim
{
	// forward declarations
	class SimBackend_CPU_SIMD;
	struct ChunkedDictNeighborResult;

	class NeighborSearch_CellLinkedList_Compact_CPU_SIMD
	{
	public:

		explicit NeighborSearch_CellLinkedList_Compact_CPU_SIMD(SimBackend_CPU_SIMD& backend)
			: be_{ backend } {}

		void Init();

		// requires fluid, boundary, rigid particles in cell order from a preceding DataReOrder()
		void Construct(const SimParams& params);

		void Query(const SimParams& params);

		void DataReOrder(const SimParams& params);

		// re-orders particle fields ahead of a full solver step, which re-initializes some of them,
		// so permutations of those fields are skipped (TODO: update if solver step behavior changes)
		// (currently omitted are velPred, accPress, sourceTerm, diagElem, density, and pressure without warm start)
		void DataReOrder_SolverStep(const SimParams& params);

		// reserves the sort's cell ID scratch, which swaps with the fluid particle IDs on every re-order
		void ReserveFluidParticleIdScratch(uint32_t N_reservedF);

		// provides views onto the latest local re-order permutation
		// (non-owning, valid until the next re-order or construction)
		bool TryGetLastParticleReOrder(
			std::span<const uint32_t>& oldFluidLocalIdx_FromNewLocalIdx,
			std::span<const uint32_t>& oldBoundaryLocalIdx_FromNewLocalIdx) const;

		Mem::ParticleClassMemUsage GetMemUsage() const;

	private:

		SimBackend_CPU_SIMD& be_;

		// grid metadata
		float cellSize_ = 0.0f;
		float cellSizeInv_ = 0.0f;
		uint32_t cellQueryReach_ = 1; // query range in cells around each particle
		static constexpr uint32_t N_CELL_FRAME_REBUILD_MARGIN = 8; // hysteresis buffer
		static constexpr uint32_t N_CELL_BLOCK_BITS = 2; // log2 of the cells per block axis
		static constexpr uint32_t N_BLOCK_CELLS = 1u << (3 * N_CELL_BLOCK_BITS);
		static constexpr uint32_t N_QUERY_CELL_INLINE = 96;
		static constexpr uint32_t N_CELL_RUN_ORDER_INTERVAL = 16; // fluid re-orders per ordering of the cell runs along the curve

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

		// compact cell index of one grid cell in each cell table, EMPTY_32 where the cell is empty
		struct CellRecord
		{
			uint32_t cellIdxF = EMPTY_32;
			uint32_t haloCellIdxF = EMPTY_32;
			uint32_t cellIdxB = EMPTY_32;
			uint32_t haloCellIdxB = EMPTY_32;
			uint32_t cellIdxR = EMPTY_32;
			uint32_t haloCellIdxR = EMPTY_32;
		};

		// occupancy bits of 64 consecutive blocks, with the number of occupied blocks before them
		struct BlockWord
		{
			uint64_t occupiedBits = 0;
			uint32_t slotBase = 0;
		};

		// per-thread scratch for the neighbors of one chunk, listing each distinct one with its lanes
		struct ChunkNeighborScratch
		{
			std::vector<uint32_t> distinct;
			std::vector<uint32_t> distinctLaneMasks;
			uint32_t counts[CPU::N_SIMD_WIDTH]{}; // neighbors of each lane
		};

		// per-thread query scratch, reused by every query work a thread runs
		struct QueryMetaScratch
		{
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE> rangesF;
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE> rangesB;
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE> rangesR;
			ChunkNeighborScratch nbrsF;
			ChunkNeighborScratch nbrsB;
			ChunkNeighborScratch nbrsR;
		};
		mutable tbb::enumerable_thread_specific<QueryMetaScratch> queryMetaScratch_;

		// scratch buffers shared by the serial compact-cell sorting and directory-build phases
		// (radix sorting uses all three buffers, directory building reuses chunkData, the block grid build cellIds)
		struct CompactCellBuildScratch
		{
			std::vector<uint64_t> cellIds;
			std::vector<uint32_t> particleOrder;
			std::vector<uint32_t> chunkData;
		};

		// data structures
		std::vector<uint64_t> cellIdF_; // per-particle cell ID (Hilbert index)
		std::vector<uint32_t> cellStartIdxF_; // per-cell start index into the re-ordered particle SoAs
		std::vector<uint32_t> particleOrderF_; // re-order scratch permutation for fluid particles
		std::vector<uint64_t> uniqueCellIdF_; // per-cell IDs of sorted non-empty cells
		std::vector<uint32_t> cellStartIdxHaloF_;
		std::vector<uint64_t> uniqueCellIdHaloF_;

		std::vector<uint64_t> cellIdB_;
		std::vector<uint32_t> cellStartIdxB_;
		std::vector<uint32_t> particleOrderB_;
		std::vector<uint64_t> uniqueCellIdB_;
		std::vector<uint32_t> cellStartIdxHaloB_;
		std::vector<uint64_t> uniqueCellIdHaloB_;

		std::vector<uint64_t> cellIdR_;
		std::vector<uint32_t> cellStartIdxR_;
		std::vector<uint32_t> particleOrderR_;
		std::vector<uint64_t> uniqueCellIdR_;
		std::vector<uint32_t> cellStartIdxHaloR_;
		std::vector<uint64_t> uniqueCellIdHaloR_;

		// two-level grid over the cell frame, blocks of N_BLOCK_CELLS cells
		uint32_t N_blocksX_ = 0;
		uint32_t N_blocksY_ = 0;
		uint32_t N_blocksZ_ = 0;
		std::vector<BlockWord> blockWords_; // one per 64 blocks, a block's slot in blockCells_ is its rank among the occupied ones
		std::vector<CellRecord> blockCells_; // N_BLOCK_CELLS records per occupied block, x fastest

		uint32_t N_solverReOrdersF_ = 0; // fluid solver-step re-orders since Init()

		CompactCellBuildScratch compactCellBuildScratch_;

		// helpers
		void UpdateCellFrame();
		void ReOrderParticleData(const SimParams& params, bool permuteSolverFields);
		void BuildCellBlockGrid();
		// slot of a block in blockCells_, EMPTY_32 for an empty block
		inline uint32_t FindBlockSlot(uint64_t block) const noexcept;
		void OrderFluidCellRunsAlongCurve(
			std::span<const uint64_t> cellIdsF, std::span<const uint32_t> particleOrderF,
			std::span<uint32_t> orderedParticleOrderF) const;

		// appends the non-empty cell ranges of an inclusive cell-coordinate box from the block grid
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
		// query cell ranges of a chunk, from the cell IDs and positions of its source particles
		void GatherChunkQueryRanges(
			uint32_t begin, uint32_t end,
			std::span<const uint64_t> cellIds, const float* xPos, const float* yPos, const float* zPos,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesF,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesB,
			boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesR) const;

		// lists the distinct neighbors of a chunk in the query cell ranges with their lanes
		// (the body IDs are only read to exclude neighbors of the own body)
		template <bool EXCLUDE_OWN_BODY>
		static ChunkedDictNeighborResult ListChunkNeighbors(
			CPU::Float32xSIMD xi, CPU::Float32xSIMD yi, CPU::Float32xSIMD zi, CPU::UInt32xSIMD bodyIdi,
			const float* xPosJ, const float* yPosJ, const float* zPosJ, const uint32_t* bodyIdR,
			float kernelRadiusSqu,
			const boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& ranges,
			ChunkNeighborScratch& scratch);

		inline bool IsInsideSimDomain(float x, float y, float z) const noexcept;
		inline bool IsInsideCellFrame(int cx, int cy, int cz) const noexcept;
		inline uint64_t MapToCellId_Hilbert(int cx, int cy, int cz) const noexcept;
		inline uint64_t MapLocalToCellId_Hilbert(uint32_t lx, uint32_t ly, uint32_t lz) const noexcept;
		inline void MapCellIdToLocal_Hilbert(uint64_t cellId, uint32_t& lx, uint32_t& ly, uint32_t& lz) const noexcept;
		static inline uint64_t SpreadBitsWithGaps_20to60(uint32_t v) noexcept;
		static inline uint32_t CompactBitsWithGaps_60to20(uint64_t x) noexcept;
	};

} // namespace Sim
