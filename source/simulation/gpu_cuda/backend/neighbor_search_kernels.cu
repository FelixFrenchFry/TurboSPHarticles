// neighbor_search_kernels.cu

// external
#include <cfloat>
#include <cstring>
#include <cuda_runtime.h>
#include <cmath>

// internal
#include "source/simulation/gpu_cuda/gpu_utils.h"
#include "neighbor_search_kernels.cuh"
#include "neighbor_search.cuh"



namespace GPU
{
	struct CellIdKeyFormat
	{
		uint32_t N_spatialBits;
		uint32_t N_partitions;
	};

	struct NSConstants
	{
		uint32_t N_F;
		uint32_t N_B;
		uint32_t N_R;
		float kernelRadius;
		float kernelRadiusSqu;
		float cellSize;
		float cellSizeInv;
		uint32_t cellQueryReach;
		float xBoxOrig;
		float yBoxOrig;
		float zBoxOrig;
		int32_t cellOrigX;
		int32_t cellOrigY;
		int32_t cellOrigZ;
		uint32_t N_dimX;
		uint32_t N_dimY;
		uint32_t N_dimZ;
		uint32_t N_cells;
		uint32_t EMPTY;
		CellIdKeyFormat cellIdKeyFormat;
	};
	__constant__ NSConstants c_ns;

	static_assert(N_MAX_CHUNK_CELLS * N_MAX_CHUNK_CELL_PARTICLES <= 65536u,
		"FF query candidates store the cell slot and the particle in the cell in 16 bits.");
	static_assert(2u * N_MAX_CHUNK_NBRS <= N_MAX_CHUNK_CANDIDATES,
		"FF query block entries are stored behind the distinct neighbors in the candidate list.");

	// shared memory of one chunk in the FF query
	struct ChunkQueryScratch
	{
		uint32_t cellBegins[N_MAX_CHUNK_CELLS]; // occupied stencil cells of all lanes
		union
		{
			uint32_t cellSizes[N_MAX_CHUNK_CELLS]; // only used until the candidates are listed
			uint32_t distinctLaneMasks[N_MAX_CHUNK_NBRS]; // the lanes of each distinct neighbor
		};
		uint16_t candidates[N_MAX_CHUNK_CANDIDATES]; // cell slot (7 bits) and particle in the cell (9 bits)

		// distinct neighbor of each block entry, stored behind the distinct neighbors in the candidate list
		__device__ __forceinline__
		uint16_t& BlockNbr(const uint32_t blockEntry)
		{
			return candidates[N_MAX_CHUNK_NBRS + blockEntry];
		}

		__device__ __forceinline__
		uint32_t ParticleIdx(const uint32_t candidate) const
		{
			return cellBegins[candidate / N_MAX_CHUNK_CELL_PARTICLES] + candidate % N_MAX_CHUNK_CELL_PARTICLES;
		}
	};

	// particle of one lane of the chunk in the FF query
	struct ChunkQueryLane
	{
		uint32_t lane;
		bool hasNeighborList;
		uint32_t compactCellIdx;
		float x, y, z;
		int cx, cy, cz;
	};

	void NeighborSearch_ReloadConstants(
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const float kernelRadius, const float cellSize, const uint32_t cellQueryReach,
		const float xBoxOrig, const float yBoxOrig, const float zBoxOrig,
		const Sim::CellCoordFrame& cellFrame,
		const uint32_t N_cells, const uint32_t EMPTY,
		const uint32_t N_spatialCellIdBits, const uint32_t N_cellIdPartitions,
		cudaStream_t stream)
	{
		NSConstants next{};
		next.N_F = N_F;
		next.N_B = N_B;
		next.N_R = N_R;
		next.kernelRadius = kernelRadius;
		next.kernelRadiusSqu = kernelRadius * kernelRadius;
		next.cellSize = cellSize;
		next.cellSizeInv = (cellSize == 0.0f) ? 0.0f : (1.0f / cellSize);
		next.cellQueryReach = cellQueryReach;
		next.xBoxOrig = xBoxOrig;
		next.yBoxOrig = yBoxOrig;
		next.zBoxOrig = zBoxOrig;
		next.cellOrigX = cellFrame.cellOrigX;
		next.cellOrigY = cellFrame.cellOrigY;
		next.cellOrigZ = cellFrame.cellOrigZ;
		next.N_dimX = cellFrame.N_dimX;
		next.N_dimY = cellFrame.N_dimY;
		next.N_dimZ = cellFrame.N_dimZ;
		next.N_cells = N_cells;
		next.EMPTY = EMPTY;
		next.cellIdKeyFormat = CellIdKeyFormat{ N_spatialCellIdBits, N_cellIdPartitions };

		// skip upload when the last upload on this device and stream already holds these values
		static int s_cachedDevice = -1;
		static cudaStream_t s_cachedStream = nullptr;
		static bool s_cachedValid = false;
		static NSConstants s_cached{};

		int curDevice = 0;
		GPU::Check(cudaGetDevice(&curDevice), "cudaGetDevice()");
		if (s_cachedValid && s_cachedDevice == curDevice && s_cachedStream == stream &&
			std::memcmp(&s_cached, &next, sizeof(NSConstants)) == 0)
		{
			return;
		}

		s_cachedValid = false;
		s_cached = next;
		s_cachedDevice = curDevice;
		s_cachedStream = stream;

		// upload as a single asynchronous constant-memory copy ordered on the active stream
		GPU::Check(
			cudaMemcpyToSymbolAsync(
				c_ns, &s_cached, sizeof(NSConstants), 0,
				cudaMemcpyHostToDevice, stream),
			"cudaMemcpyToSymbolAsync(c_ns)");
		s_cachedValid = true;
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ helpers ] --------------------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	__device__ __forceinline__
	int FloorToInt(float v)
	{
		return static_cast<int>(floorf(v));
	}

	static_assert(N_SELL_WIDTH == 32u,
		"Chunked SELL32 chunk meta reduction assumes one chunk per warp.");

	// smallest value of each group of N_lanes lanes, all lanes of the warp have to take part
	template <typename T>
	__device__ __forceinline__
	T WarpMin(T value, const uint32_t N_lanes = N_SELL_WIDTH)
	{
		for (uint32_t offset = N_lanes / 2u; offset != 0u; offset >>= 1u)
		{
			const T other = __shfl_xor_sync(0xffffffffu, value, offset);
			value = (other < value) ? other : value;
		}
		return value;
	}

	// largest value of each group of N_lanes lanes, all lanes of the warp have to take part
	template <typename T>
	__device__ __forceinline__
	T WarpMax(T value, const uint32_t N_lanes = N_SELL_WIDTH)
	{
		for (uint32_t offset = N_lanes / 2u; offset != 0u; offset >>= 1u)
		{
			const T other = __shfl_xor_sync(0xffffffffu, value, offset);
			value = (other > value) ? other : value;
		}
		return value;
	}

	// every lane of the warp has to reach this, the shuffles span the full chunk
	__device__ __forceinline__
	void CommitChunkCompressionMeta(
		const uint32_t chunk,
		const bool isChunkOwner,
		uint32_t pitch,
		uint32_t minRef,
		uint32_t maxRef,
		uint16_t* __restrict__ chunkMaxCount,
		uint32_t* __restrict__ chunkBaseIdx,
		uint8_t* __restrict__ chunkFormat)
	{
		// match per-particle counts before reducing the chunk pitch
		pitch = static_cast<uint16_t>(pitch);

		pitch = WarpMax(pitch);
		minRef = WarpMin(minRef);
		maxRef = WarpMax(maxRef);

		if (!isChunkOwner) { return; }

		chunkMaxCount[chunk] = static_cast<uint16_t>(pitch);

		if (pitch == 0u)
		{
			chunkBaseIdx[chunk] = 0u;
			chunkFormat[chunk] = static_cast<uint8_t>(NbrChunkFormat::Abs32);
			return;
		}

		const uint32_t span = (maxRef >= minRef) ? (maxRef - minRef) : 0xffffffffu;
		const bool canUseDelta16 =
			(maxRef >= minRef) && (span <= 0xffffu);

		if (canUseDelta16)
		{
			chunkBaseIdx[chunk] = minRef;
			chunkFormat[chunk] = static_cast<uint8_t>(NbrChunkFormat::Delta16);
			return;
		}

		chunkBaseIdx[chunk] = minRef;
		chunkFormat[chunk] = static_cast<uint8_t>(NbrChunkFormat::Abs32);
	}

	static_assert(N_SELL_ROW_GROUP_SIZE == 4u,
		"Chunked SELL32 neighbor stores assume four Delta16 rows or two Abs32 rows per 64-bit word.");

	// the rows of the lane are collected in a register and stored as one 64-bit word
	// (Delta16: the four rows of a row group, Abs32: two of them)
	__device__ __forceinline__
	void StoreNeighbor_CompressedSell32(
		const uint64_t chunkBase,
		const uint32_t chunkPitch,
		const uint32_t lane,
		uint32_t& wr,
		uint64_t& rowGroup,
		const uint32_t j,
		const uint32_t chunkBaseIdx,
		const uint8_t chunkFormat,
		uint16_t* __restrict__ nbrListDelta16,
		uint32_t* __restrict__ nbrListAbs32,
		uint32_t* __restrict__ overflowFlag)
	{
		if (wr < chunkPitch)
		{
			if (chunkFormat == static_cast<uint8_t>(NbrChunkFormat::Delta16))
			{
				#if defined(_DEBUG)
				if (j < chunkBaseIdx || j - chunkBaseIdx > 0xffffu)
				{
					atomicOr(overflowFlag, NbrListError_DeltaRangeOverflow);
					return;
				}
				#endif

				rowGroup |= static_cast<uint64_t>(j - chunkBaseIdx) << (16u * (wr % 4u));
				if (wr % 4u == 3u)
				{
					reinterpret_cast<uint64_t*>(nbrListDelta16)[
						chunkBase / 4u + static_cast<uint64_t>(wr / 4u) * N_SELL_WIDTH + lane] = rowGroup;
					rowGroup = 0u;
				}
			}
			else
			{
				#if defined(_DEBUG)
				if (chunkFormat != static_cast<uint8_t>(NbrChunkFormat::Abs32))
				{
					atomicOr(overflowFlag, NbrListError_InvalidChunkFormat);
					return;
				}
				#endif

				rowGroup |= static_cast<uint64_t>(j) << (32u * (wr % 2u));
				if (wr % 2u == 1u)
				{
					reinterpret_cast<uint64_t*>(nbrListAbs32)[
						chunkBase / 2u + static_cast<uint64_t>(wr / 4u) * (2u * N_SELL_WIDTH)
						+ lane * 2u + (wr / 2u) % 2u] = rowGroup;
					rowGroup = 0u;
				}
			}

			wr++;
		}
		else
		{
			atomicOr(overflowFlag, NbrListError_FillOverflow);
		}
	}

	// stores the rows left in the register after the last neighbor of the lane
	__device__ __forceinline__
	void StoreOpenRowGroup_CompressedSell32(
		const uint64_t chunkBase,
		const uint32_t lane,
		const uint32_t wr,
		const uint64_t rowGroup,
		const uint8_t chunkFormat,
		uint16_t* __restrict__ nbrListDelta16,
		uint32_t* __restrict__ nbrListAbs32)
	{
		if (chunkFormat == static_cast<uint8_t>(NbrChunkFormat::Delta16))
		{
			if (wr % 4u != 0u)
			{
				reinterpret_cast<uint64_t*>(nbrListDelta16)[
					chunkBase / 4u + static_cast<uint64_t>(wr / 4u) * N_SELL_WIDTH + lane] = rowGroup;
			}
		}
		else if (wr % 2u != 0u)
		{
			reinterpret_cast<uint64_t*>(nbrListAbs32)[
				chunkBase / 2u + static_cast<uint64_t>(wr / 4u) * (2u * N_SELL_WIDTH)
				+ lane * 2u + (wr / 2u) % 2u] = rowGroup;
		}
	}

} // namespace GPU

namespace GPU
{
	__device__ __forceinline__
	uint64_t SpreadBitsWithGaps_20to60(uint32_t v)
	{
		uint64_t x = static_cast<uint64_t>(v & (Sim::N_MAX_CELL_FRAME_AXIS_CELLS - 1u)); // lower 20 bits

		x = (x | (x << 32)) & 0x1f00000000ffffULL;
		x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
		x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
		x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
		x = (x | (x << 2)) & 0x1249249249249249ULL;

		return x;
	}

	// cell index along the 3D Hilbert curve over the cube around the frame
	__device__ __forceinline__
	uint64_t MapLocalToCellId_Hilbert(
		const uint32_t lx, const uint32_t ly, const uint32_t lz)
	{
		// transposed index words, one bit per grid level each
		uint32_t word0 = lx;
		uint32_t word1 = ly;
		uint32_t word2 = lz;
		const int N_levels = static_cast<int>(c_ns.cellIdKeyFormat.N_spatialBits / 3u);

		// invert and exchange steps acting on the lower levels
		for (int level = N_levels - 1; level > 0; level--)
		{
			const uint32_t levelBit = 1u << level;
			const uint32_t lowerBits = levelBit - 1u;
			if (word0 & levelBit) { word0 ^= lowerBits; }
			if (word1 & levelBit) { word0 ^= lowerBits; }
			else
			{
				const uint32_t exchangeBits = (word0 ^ word1) & lowerBits;
				word0 ^= exchangeBits;
				word1 ^= exchangeBits;
			}
			if (word2 & levelBit) { word0 ^= lowerBits; }
			else
			{
				const uint32_t exchangeBits = (word0 ^ word2) & lowerBits;
				word0 ^= exchangeBits;
				word2 ^= exchangeBits;
			}
		}

		// decode of the transposed index
		word1 ^= word0;
		word2 ^= word1;
		uint32_t grayMask = word2 >> 1;
		grayMask ^= grayMask >> 1;
		grayMask ^= grayMask >> 2;
		grayMask ^= grayMask >> 4;
		grayMask ^= grayMask >> 8;
		grayMask ^= grayMask >> 16;
		word0 ^= grayMask;
		word1 ^= grayMask;
		word2 ^= grayMask;

		// interleave the words, word0 holds the top bit of each level
		return (SpreadBitsWithGaps_20to60(word0) << 2)
			| (SpreadBitsWithGaps_20to60(word1) << 1)
			| SpreadBitsWithGaps_20to60(word2);
	}

	__device__ __forceinline__
	uint64_t MapToCellId(
		const int cx, const int cy, const int cz)
	{
		// shift to local cell frame
		const int lx = cx - c_ns.cellOrigX;
		const int ly = cy - c_ns.cellOrigY;
		const int lz = cz - c_ns.cellOrigZ;

		// particles outside the frame left the domain and stay out of the grid
		if (lx < 0 || static_cast<uint32_t>(lx) >= c_ns.N_dimX ||
			ly < 0 || static_cast<uint32_t>(ly) >= c_ns.N_dimY ||
			lz < 0 || static_cast<uint32_t>(lz) >= c_ns.N_dimZ)
		{
			return Sim::CELL_ID_OUT_OF_FRAME;
		}

		// F, B and R cells are keyed by Hilbert index
		return MapLocalToCellId_Hilbert(
			static_cast<uint32_t>(lx),
			static_cast<uint32_t>(ly),
			static_cast<uint32_t>(lz));
	}

	// restore the fixed flag positions when writing the compact cell IDs
	__device__ __forceinline__
	uint64_t CellIdFromSortKey(const uint64_t sortKey)
	{
		const uint32_t N_spatialBits = c_ns.cellIdKeyFormat.N_spatialBits;
		const uint64_t spatialMask = (1ull << N_spatialBits) - 1ull;
		return (sortKey & spatialMask) | ((sortKey >> N_spatialBits) << Sim::N_CELL_ID_BITS);
	}

	__device__
	uint32_t LowerBoundUniqueCellId(
		const uint64_t* uniqueCellId,
		uint32_t N_nonEmptyCells, uint64_t cid)
	{
		uint32_t lo = 0;
		uint32_t hi = N_nonEmptyCells;

		while (lo < hi)
		{
			const uint32_t mid = lo + ((hi - lo) >> 1u);
			if (uniqueCellId[mid] < cid)
			{
				lo = mid + 1u;
			}
			else
			{
				hi = mid;
			}
		}

		return lo;
	}

	__device__
	uint32_t BinarySearchUniqueCellId(
		const uint64_t* uniqueCellId,
		uint32_t lo, uint32_t hi, uint64_t cid)
	{
		while (lo < hi)
		{
			const uint32_t mid = lo + ((hi - lo) >> 1u);
			const uint64_t midVal = uniqueCellId[mid];

			if (midVal < cid)
			{
				lo = mid + 1u;
			}
			else if (midVal > cid)
			{
				hi = mid;
			}
			else
			{
				return mid;
			}
		}

		return Sim::EMPTY_32;
	}

	// finds the compact cell index of an in-frame cell ID within its prefix bucket
	// (halo cell IDs keep their halo bit and are searched in the halo table)
	__device__ __forceinline__
	uint32_t FindCompactCellIdx(
		const uint64_t* uniqueCellIdAny,
		const uint64_t cellId,
		const uint32_t* cellPrefixStartIdx,
		const uint32_t cellPrefixShift)
	{
		const uint64_t p = (cellId & (Sim::CELL_ID_OUT_OF_FRAME - 1u)) >> cellPrefixShift;

		return BinarySearchUniqueCellId(
			uniqueCellIdAny, cellPrefixStartIdx[p], cellPrefixStartIdx[p + 1u], cellId);
	}

	__global__
	void K_MarkCellStarts(
		const uint64_t* __restrict__ cellIdSorted,
		const uint32_t N,
		// destinations
		uint32_t* __restrict__ cellStartMarker)
	{
		uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N) { return; }

		if (i == 0) // first element has to be marked
		{
			cellStartMarker[0] = (N > 0) ? 1 : 0;
		}
		else
		{
			uint64_t prev = cellIdSorted[i - 1];
			uint64_t curr = cellIdSorted[i];
			cellStartMarker[i] = (curr != prev) ? 1 : 0;
		}
	}

	__global__
	void K_FillUniqueCellIdAndCellStartIdx(
		const uint64_t* __restrict__ cellIdSorted,
		const uint32_t* __restrict__ cellStartScan,
		const uint32_t N,
		const uint32_t N_nonEmptyCells,
		// destinations
		uint64_t* __restrict__ uniqueCellId,
		uint32_t* __restrict__ cellStartIdx)
	{
		uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N) { return; }

		// inclusive scan value at element i
		const uint32_t s = cellStartScan[i];
		const uint32_t ci = s - 1;

		if (i == 0)
		{
			// first element always defines cell 0
			uniqueCellId[0] = CellIdFromSortKey(cellIdSorted[0]);
			cellStartIdx[0] = 0;
		}
		else
		{
			uint32_t ci_prev = cellStartScan[i - 1];

			if (s != ci_prev)
			{
				// first element of a new cell cluster
				uniqueCellId[ci] = CellIdFromSortKey(cellIdSorted[i]);
				cellStartIdx[ci] = i;
			}
		}

		// one thread also writes the sentinel
		if (i == N - 1)
		{
			cellStartIdx[N_nonEmptyCells] = N;
		}
	}

	__global__
	void K_FillMergedCompactCellRanges(
		const uint64_t* __restrict__ uniqueCellIdAny,
		const uint32_t N_nonEmptyCellsAny,
		const uint64_t* __restrict__ uniqueCellIdF,
		const uint64_t* __restrict__ uniqueCellIdB,
		const uint64_t* __restrict__ uniqueCellIdR,
		const uint32_t* __restrict__ cellStartIdxF,
		const uint32_t* __restrict__ cellStartIdxB,
		const uint32_t* __restrict__ cellStartIdxR,
		const uint32_t N_nonEmptyCellsF,
		const uint32_t N_nonEmptyCellsB,
		const uint32_t N_nonEmptyCellsR,
		// destinations
		CellRangeByAny* __restrict__ cellRangeByAny,
		CellRange* __restrict__ cellRangeRByAny)
	{
		const uint32_t cAny = blockIdx.x * blockDim.x + threadIdx.x;
		if (cAny >= N_nonEmptyCellsAny) { return; }

		const uint64_t cid = uniqueCellIdAny[cAny];
		const uint32_t cF = BinarySearchUniqueCellId(uniqueCellIdF, 0u, N_nonEmptyCellsF, cid);
		const uint32_t cB = BinarySearchUniqueCellId(uniqueCellIdB, 0u, N_nonEmptyCellsB, cid);

		CellRangeByAny cellRange{};
		if (cF != Sim::EMPTY_32) { cellRange.rangeF = { cellStartIdxF[cF], cellStartIdxF[cF + 1] }; }
		if (cB != Sim::EMPTY_32) { cellRange.rangeB = { cellStartIdxB[cB], cellStartIdxB[cB + 1] }; }

		cellRangeByAny[cAny] = cellRange;

		// (rigid ranges are only stored when rigid cells exist)
		if (N_nonEmptyCellsR == 0) { return; }

		const uint32_t cR = BinarySearchUniqueCellId(uniqueCellIdR, 0u, N_nonEmptyCellsR, cid);

		CellRange cellRangeR{};
		if (cR != Sim::EMPTY_32) { cellRangeR = { cellStartIdxR[cR], cellStartIdxR[cR + 1] }; }

		cellRangeRByAny[cAny] = cellRangeR;
	}

	// first merged cell of every prefix bucket, one more entry closes the last bucket
	// (the closing entry ends at the first cell ID above the frame, the flags select the owned or the halo cells)
	__global__
	void K_FillCellPrefixStartIdx(
		const uint64_t* __restrict__ uniqueCellIdAny,
		const uint32_t N_nonEmptyCellsAny,
		const uint32_t cellPrefixShift,
		const uint32_t N_cellPrefixBuckets,
		const uint64_t cellIdFlags,
		// destinations
		uint32_t* __restrict__ cellPrefixStartIdx)
	{
		const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
		if (p > N_cellPrefixBuckets) { return; }

		const uint64_t cellIdBegin = static_cast<uint64_t>(p) << cellPrefixShift;
		cellPrefixStartIdx[p] = LowerBoundUniqueCellId(
			uniqueCellIdAny, N_nonEmptyCellsAny, cellIdBegin | cellIdFlags);
	}

	__global__
	void K_FillQueryCellRefsByCell(
		const float* __restrict__ xPos,
		const float* __restrict__ yPos,
		const float* __restrict__ zPos,
		const uint32_t* __restrict__ cellStartIdx,
		const uint64_t* __restrict__ uniqueCellIdAny,
		const uint32_t* __restrict__ cellPrefixStartIdxAny,
		const uint32_t* __restrict__ cellPrefixStartIdxHaloAny,
		const uint32_t cellPrefixShift,
		const uint32_t N_nonEmptyCells,
		const uint32_t N_queryCellSlots,
		// destinations
		uint32_t* __restrict__ compactCellIdxByParticle,
		uint32_t* __restrict__ queryCellRefAnyByCell)
	{
		const uint32_t cSrc = blockIdx.x * blockDim.x + threadIdx.x;
		if (cSrc >= N_nonEmptyCells) { return; }

		const uint32_t srcBegin = cellStartIdx[cSrc];
		const uint32_t srcEnd = cellStartIdx[cSrc + 1];
		for (uint32_t i = srcBegin; i < srcEnd; i++)
		{
			compactCellIdxByParticle[i] = cSrc;
		}
		const uint64_t slotBase =
			static_cast<uint64_t>(cSrc) * static_cast<uint64_t>(N_queryCellSlots);

		if (srcBegin >= srcEnd)
		{
			for (uint32_t s = 0; s < N_queryCellSlots; s++)
			{
				queryCellRefAnyByCell[slotBase + s] = Sim::EMPTY_32;
			}
			return;
		}

		const float x0 = xPos[srcBegin];
		const float y0 = yPos[srcBegin];
		const float z0 = zPos[srcBegin];

		const int cx = FloorToInt(x0 * c_ns.cellSizeInv);
		const int cy = FloorToInt(y0 * c_ns.cellSizeInv);
		const int cz = FloorToInt(z0 * c_ns.cellSizeInv);

		// particles that left the domain query no cells, the frame cannot address them
		if (MapToCellId(cx, cy, cz) == Sim::CELL_ID_OUT_OF_FRAME)
		{
			for (uint32_t s = 0; s < N_queryCellSlots; s++)
			{
				queryCellRefAnyByCell[slotBase + s] = Sim::EMPTY_32;
			}
			return;
		}

		const int cellQueryReach = static_cast<int>(c_ns.cellQueryReach);

		uint32_t s = 0;
		for (int rz = -cellQueryReach; rz <= cellQueryReach; rz++)
		{
			const int cz_nbr = cz + rz;

			for (int ry = -cellQueryReach; ry <= cellQueryReach; ry++)
			{
				const int cy_nbr = cy + ry;

				for (int rx = -cellQueryReach; rx <= cellQueryReach; rx++)
				{
					const int cx_nbr = cx + rx;
					uint32_t cAny_nbr = Sim::EMPTY_32;

					// stencil cells outside the frame hold no particles
					const uint64_t cid_nbr = MapToCellId(cx_nbr, cy_nbr, cz_nbr);
					if (cid_nbr != Sim::CELL_ID_OUT_OF_FRAME)
					{
						cAny_nbr = FindCompactCellIdx(
							uniqueCellIdAny, cid_nbr, cellPrefixStartIdxAny, cellPrefixShift);
					}

					if (s < N_queryCellSlots)
					{
						queryCellRefAnyByCell[slotBase + s] = cAny_nbr;
					}
					s++;
				}
			}
		}

		// halo particles of the same stencil cells follow in their own cells, marked by the halo bit
		if (c_ns.cellIdKeyFormat.N_partitions > 1u)
		{
			for (int rz = -cellQueryReach; rz <= cellQueryReach; rz++)
			{
				for (int ry = -cellQueryReach; ry <= cellQueryReach; ry++)
				{
					for (int rx = -cellQueryReach; rx <= cellQueryReach; rx++)
					{
						const uint64_t cid_nbr = MapToCellId(cx + rx, cy + ry, cz + rz);
						const uint32_t cAny_nbr = (cid_nbr == Sim::CELL_ID_OUT_OF_FRAME)
							? Sim::EMPTY_32
							: FindCompactCellIdx(
								uniqueCellIdAny, cid_nbr | Sim::CELL_ID_HALO, cellPrefixStartIdxHaloAny, cellPrefixShift);

						if (s < N_queryCellSlots)
						{
							queryCellRefAnyByCell[slotBase + s] = cAny_nbr;
						}
						s++;
					}
				}
			}
		}

		for (; s < N_queryCellSlots; s++)
		{
			queryCellRefAnyByCell[slotBase + s] = Sim::EMPTY_32;
		}
	}

	__global__
	void K_FillCellIdAndInitParticleIdx(
		const float* __restrict__ xPos,
		const float* __restrict__ yPos,
		const float* __restrict__ zPos,
		const uint32_t N,
		const uint32_t N_owned,
		// destinations
		uint64_t* cellId,
		uint32_t* sortedParticleIdx)
	{
		uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N) { return; }

		// particle i data
		const float x = xPos[i];
		const float y = yPos[i];
		const float z = zPos[i];

		// compute cell coordinates
		const int cx = FloorToInt(x * c_ns.cellSizeInv);
		const int cy = FloorToInt(y * c_ns.cellSizeInv);
		const int cz = FloorToInt(z * c_ns.cellSizeInv);

		// shift the flags down to the bits reached by this frame for radix sorting
		// (the halo bit keeps every halo particle behind the owned ones)
		const uint64_t cid = MapToCellId(cx, cy, cz);
		const uint64_t flags = (cid & Sim::CELL_ID_OUT_OF_FRAME) | ((i >= N_owned) ? Sim::CELL_ID_HALO : 0u);
		const uint32_t flagShift = Sim::N_CELL_ID_BITS - c_ns.cellIdKeyFormat.N_spatialBits;
		cellId[i] = (cid & (Sim::CELL_ID_OUT_OF_FRAME - 1u)) | (flags >> flagShift);
		sortedParticleIdx[i] = i;
	}

	// whether fluid particle i gets a neighbor list, owned particles always do, others only when flagged
	__device__ __forceinline__
	bool HasNeighborList(const uint32_t i, const uint32_t N_ownedF, const uint8_t* particleFlags)
	{
		return i < N_ownedF || (particleFlags != nullptr && particleFlags[i] != 0u);
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ fluid-source kernels ] -------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	// runs func(particle range, lanes with a range) for the occupied stencil cells of the chunk, one cell per lane
	// (cells in the stencils of several lanes are only passed once)
	template <typename F>
	__device__ __forceinline__
	void ForEachStencilCellRow(
		const ChunkQueryLane& own,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const uint32_t* __restrict__ queryCellRefAnyByCellF,
		const uint32_t N_queryCellSlots,
		F&& func)
	{
		const int cellQueryReach = static_cast<int>(c_ns.cellQueryReach);
		const uint32_t N_queryWidth = 2u * c_ns.cellQueryReach + 1u;
		const uint32_t N_stencilCells = N_queryWidth * N_queryWidth * N_queryWidth;

		// the first of successive lanes in the same cell stands for that cell
		const uint32_t cellIdx = own.hasNeighborList ? own.compactCellIdx : Sim::EMPTY_32;
		const uint32_t prevCellIdx = __shfl_up_sync(0xffffffffu, cellIdx, 1u);
		const uint32_t cellLanes = __ballot_sync(
			0xffffffffu, own.hasNeighborList && (own.lane == 0u || prevCellIdx != cellIdx));

		for (uint32_t open = cellLanes; open != 0u; open &= open - 1u)
		{
			const uint32_t src = static_cast<uint32_t>(__ffs(open) - 1);
			const uint32_t cF_src = __shfl_sync(0xffffffffu, own.compactCellIdx, src);
			const int cx = __shfl_sync(0xffffffffu, own.cx, src);
			const int cy = __shfl_sync(0xffffffffu, own.cy, src);
			const int cz = __shfl_sync(0xffffffffu, own.cz, src);

			for (uint32_t firstSlot = 0; firstSlot < N_queryCellSlots; firstSlot += N_SELL_WIDTH)
			{
				// halo cells follow the owned ones in the same stencil order
				const uint32_t s = firstSlot + own.lane;
				const uint32_t stencilIdx = s % N_stencilCells;
				const int cx_nbr = cx + static_cast<int>(stencilIdx % N_queryWidth) - cellQueryReach;
				const int cy_nbr = cy + static_cast<int>(stencilIdx / N_queryWidth % N_queryWidth) - cellQueryReach;
				const int cz_nbr = cz + static_cast<int>(stencilIdx / (N_queryWidth * N_queryWidth)) - cellQueryReach;

				// skip cells in the stencil of an earlier lane
				bool isNew = s < N_queryCellSlots;
				for (uint32_t done = cellLanes & ((1u << src) - 1u); done != 0u; done &= done - 1u)
				{
					const uint32_t prev = static_cast<uint32_t>(__ffs(done) - 1);
					const int cx_prev = __shfl_sync(0xffffffffu, own.cx, prev);
					const int cy_prev = __shfl_sync(0xffffffffu, own.cy, prev);
					const int cz_prev = __shfl_sync(0xffffffffu, own.cz, prev);
					isNew = isNew && (abs(cx_nbr - cx_prev) > cellQueryReach ||
						abs(cy_nbr - cy_prev) > cellQueryReach || abs(cz_nbr - cz_prev) > cellQueryReach);
				}

				CellRange cellRangeF{};
				if (isNew)
				{
					const uint32_t cellAny =
						queryCellRefAnyByCellF[static_cast<uint64_t>(cF_src) * N_queryCellSlots + s];
					if (cellAny != Sim::EMPTY_32) { cellRangeF = cellRangeByAny[cellAny].rangeF; }
				}

				func(cellRangeF, static_cast<uint32_t>(
					__ballot_sync(0xffffffffu, cellRangeF.begin < cellRangeF.end)));
			}
		}
	}

	// lists the distinct neighbors of the chunk with their lanes in shared memory
	// (returns their number, or above N_MAX_CHUNK_NBRS if the chunk exceeds a shared memory limit)
	__device__ __forceinline__
	uint32_t ListChunkNeighbors(
		const ChunkQueryLane& own,
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const uint32_t* __restrict__ queryCellRefAnyByCellF,
		const uint32_t N_queryCellSlots,
		ChunkQueryScratch& scratch)
	{
		constexpr uint32_t EXCEEDS_LIMIT = N_MAX_CHUNK_NBRS + 1u;
		const uint32_t lane = own.lane;
		const uint32_t lowerLanes = (1u << lane) - 1u;

		// collect the stencil cells
		uint32_t N_cells = 0;
		ForEachStencilCellRow(own, cellRangeByAny, queryCellRefAnyByCellF, N_queryCellSlots,
			[&](const CellRange& cellRangeF, const uint32_t occupied)
			{
				const uint32_t c = N_cells + static_cast<uint32_t>(__popc(occupied & lowerLanes));
				if (cellRangeF.begin < cellRangeF.end && c < N_MAX_CHUNK_CELLS)
				{
					scratch.cellBegins[c] = cellRangeF.begin;
					scratch.cellSizes[c] = cellRangeF.end - cellRangeF.begin;
				}
				N_cells += static_cast<uint32_t>(__popc(occupied));
			});
		if (N_cells > N_MAX_CHUNK_CELLS) { return EXCEEDS_LIMIT; }
		__syncwarp();

		// write out the particles of the cells, one cell per lane
		uint32_t N_candidates = 0;
		for (uint32_t firstCell = 0; firstCell < N_cells; firstCell += N_SELL_WIDTH)
		{
			const uint32_t c = firstCell + lane;
			const uint32_t N_particles = (c < N_cells) ? scratch.cellSizes[c] : 0u;
			if (__any_sync(0xffffffffu, N_particles > N_MAX_CHUNK_CELL_PARTICLES)) { return EXCEEDS_LIMIT; }

			uint32_t rowEnd = N_particles;
			for (uint32_t offset = 1u; offset < N_SELL_WIDTH; offset <<= 1u)
			{
				const uint32_t lowerEnd = __shfl_up_sync(0xffffffffu, rowEnd, offset);
				if (lane >= offset) { rowEnd += lowerEnd; }
			}

			const uint32_t firstCandidate = N_candidates + rowEnd - N_particles;
			N_candidates += __shfl_sync(0xffffffffu, rowEnd, N_SELL_WIDTH - 1u);
			if (N_candidates > N_MAX_CHUNK_CANDIDATES) { return EXCEEDS_LIMIT; }
			for (uint32_t k = 0; k < N_particles; k++)
			{
				scratch.candidates[firstCandidate + k] = static_cast<uint16_t>(c * N_MAX_CHUNK_CELL_PARTICLES + k);
			}
		}
		__syncwarp();

		// bounding boxes of the lower and upper 16 lanes, the own half first
		const uint32_t half = N_SELL_WIDTH / 2u;
		const float xMin = WarpMin(own.hasNeighborList ? own.x : FLT_MAX, half);
		const float yMin = WarpMin(own.hasNeighborList ? own.y : FLT_MAX, half);
		const float zMin = WarpMin(own.hasNeighborList ? own.z : FLT_MAX, half);
		const float xMax = WarpMax(own.hasNeighborList ? own.x : -FLT_MAX, half);
		const float yMax = WarpMax(own.hasNeighborList ? own.y : -FLT_MAX, half);
		const float zMax = WarpMax(own.hasNeighborList ? own.z : -FLT_MAX, half);
		const float xMin2 = __shfl_xor_sync(0xffffffffu, xMin, half);
		const float yMin2 = __shfl_xor_sync(0xffffffffu, yMin, half);
		const float zMin2 = __shfl_xor_sync(0xffffffffu, zMin, half);
		const float xMax2 = __shfl_xor_sync(0xffffffffu, xMax, half);
		const float yMax2 = __shfl_xor_sync(0xffffffffu, yMax, half);
		const float zMax2 = __shfl_xor_sync(0xffffffffu, zMax, half);

		// check the candidates against all lanes, one candidate per lane
		uint32_t N_distinct = 0;
		for (uint32_t firstCandidate = 0; firstCandidate < N_candidates; firstCandidate += N_SELL_WIDTH)
		{
			const bool isCandidate = firstCandidate + lane < N_candidates;
			const uint32_t candidate = scratch.candidates[isCandidate ? firstCandidate + lane : 0u];
			const uint32_t j = scratch.ParticleIdx(candidate);
			const float xj = xPosF[j];
			const float yj = yPosF[j];
			const float zj = zPosF[j];

			// skip candidates out of reach of both bounding boxes
			const float dx1 = fmaxf(fmaxf(xMin - xj, xj - xMax), 0.0f), dx2 = fmaxf(fmaxf(xMin2 - xj, xj - xMax2), 0.0f);
			const float dy1 = fmaxf(fmaxf(yMin - yj, yj - yMax), 0.0f), dy2 = fmaxf(fmaxf(yMin2 - yj, yj - yMax2), 0.0f);
			const float dz1 = fmaxf(fmaxf(zMin - zj, zj - zMax), 0.0f), dz2 = fmaxf(fmaxf(zMin2 - zj, zj - zMax2), 0.0f);
			const float boxDistSqu = fminf(
				fmaf(dx1, dx1, fmaf(dy1, dy1, dz1 * dz1)), fmaf(dx2, dx2, fmaf(dy2, dy2, dz2 * dz2)));

			uint32_t laneMask = 0;
			for (uint32_t open = __ballot_sync(0xffffffffu, isCandidate && boxDistSqu <= c_ns.kernelRadiusSqu);
				open != 0u; open &= open - 1u)
			{
				const uint32_t src = static_cast<uint32_t>(__ffs(open) - 1);
				const float dx = own.x - __shfl_sync(0xffffffffu, xj, src);
				const float dy = own.y - __shfl_sync(0xffffffffu, yj, src);
				const float dz = own.z - __shfl_sync(0xffffffffu, zj, src);
				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const uint32_t hitLanes = __ballot_sync(
					0xffffffffu, own.hasNeighborList && distSqu <= c_ns.kernelRadiusSqu);
				if (lane == src) { laneMask = hitLanes; }
			}

			// neighbors move to the front, over candidates that every lane has read already
			const uint32_t found = __ballot_sync(0xffffffffu, laneMask != 0u);
			const uint32_t n = N_distinct + static_cast<uint32_t>(__popc(found & lowerLanes));
			N_distinct += static_cast<uint32_t>(__popc(found));
			if (N_distinct > N_MAX_CHUNK_NBRS) { return EXCEEDS_LIMIT; }
			__syncwarp();
			if (laneMask != 0u)
			{
				scratch.candidates[n] = static_cast<uint16_t>(candidate);
				scratch.distinctLaneMasks[n] = laneMask;
			}
			__syncwarp();
		}

		return N_distinct;
	}

	// chooses the format of the chunk with its two base indices
	__device__ __forceinline__
	uint8_t ChooseFluidChunkFormat(
		const uint32_t lane, const uint32_t N_distinct, const ChunkQueryScratch& scratch,
		uint32_t& baseIdx, uint32_t& baseIdx2)
	{
		// all neighbors within 15-bit reach of the lowest one form the first group
		uint32_t minRef = 0xffffffffu;
		uint32_t maxRef = 0u;
		for (uint32_t n = lane; n < N_distinct; n += N_SELL_WIDTH)
		{
			const uint32_t j = scratch.ParticleIdx(scratch.candidates[n]);
			minRef = (j < minRef) ? j : minRef;
			maxRef = (j > maxRef) ? j : maxRef;
		}
		baseIdx = WarpMin(minRef);
		maxRef = WarpMax(maxRef);

		// the rest form the second group, which needs to be within 15-bit reach of its own lowest one
		uint32_t minRef2 = 0xffffffffu;
		for (uint32_t n = lane; n < N_distinct; n += N_SELL_WIDTH)
		{
			const uint32_t j = scratch.ParticleIdx(scratch.candidates[n]);
			if (j - baseIdx > 0x7fffu) { minRef2 = (j < minRef2) ? j : minRef2; }
		}
		baseIdx2 = WarpMin(minRef2);

		const bool canUseDelta16 = baseIdx2 == 0xffffffffu || maxRef - baseIdx2 <= 0x7fffu;
		return static_cast<uint8_t>(canUseDelta16 ? NbrChunkFormat::Delta16 : NbrChunkFormat::Abs32);
	}

	// distributes the distinct neighbors of the chunk over its blocks, one per block and round
	// (blocks swap new neighbors to lower the most any lane has in a block, the step count of the solver kernels)
	__device__ __forceinline__
	void DistributeNeighborsOverBlocks(
		const uint32_t lane, const uint32_t N_distinct, const uint32_t N_blocks, ChunkQueryScratch& scratch)
	{
		// lane b works on block b, neighbors per lane in that block are counted in bit planes
		const bool isBlock = lane < N_blocks;
		uint32_t countBit0 = 0, countBit1 = 0, countBit2 = 0;
		const auto Cost = [&](const uint32_t laneMask)
		{
			return __popc(countBit0 & laneMask) + 2 * __popc(countBit1 & laneMask) + 4 * __popc(countBit2 & laneMask);
		};

		for (uint32_t round = 0; round < N_SELL_WIDTH; round++)
		{
			uint32_t n = round * N_blocks + lane;
			uint32_t laneMask = (isBlock && n < N_distinct) ? scratch.distinctLaneMasks[n] : 0u;
			int cost = Cost(laneMask);
			for (uint32_t offset = 1u; offset <= 2u; offset <<= 1u)
			{
				const uint32_t otherN = __shfl_xor_sync(0xffffffffu, n, offset);
				const uint32_t otherLaneMask = __shfl_xor_sync(0xffffffffu, laneMask, offset);
				const int otherCost = Cost(otherLaneMask);
				const int costChange = otherCost - cost;
				const int costChangeSum = costChange + __shfl_xor_sync(0xffffffffu, costChange, offset);
				if (costChangeSum < 0 && isBlock && (lane ^ offset) < N_blocks)
				{
					n = otherN;
					laneMask = otherLaneMask;
					cost = otherCost;
				}
			}

			const uint32_t carry0 = countBit0 & laneMask;
			const uint32_t carry1 = countBit1 & carry0;
			countBit0 ^= laneMask;
			countBit1 ^= carry0;
			countBit2 |= carry1;

			// unused entries store N_distinct, which only a full set of blocks cannot represent
			if (isBlock)
			{
				scratch.BlockNbr(lane * N_SELL_WIDTH + round) = static_cast<uint16_t>((n < N_distinct) ? n : N_distinct);
			}
		}
		__syncwarp();
	}

	// turns the lane masks of 32 neighbors into the neighbor masks of 32 lanes, a 32x32 bit transpose
	__device__ __forceinline__
	uint32_t TransposeLaneMasks(uint32_t mask, const uint32_t lane)
	{
		uint32_t keep = 0x0000ffffu;
		for (uint32_t offset = N_SELL_WIDTH / 2u; offset != 0u; offset >>= 1u, keep ^= keep << offset)
		{
			const uint32_t other = __shfl_xor_sync(0xffffffffu, mask, offset);
			mask = (lane & offset)
				? ((mask & ~keep) | ((other >> offset) & keep))
				: ((mask & keep) | ((other << offset) & ~keep));
		}
		return mask;
	}

	// runs func(j, whether j is a neighbor of the own particle) for all distinct neighbors of the chunk
	// (one after another without shared memory, for any number of them)
	template <typename F>
	__device__ __forceinline__
	void ForEachChunkNeighbor_Streamed(
		const ChunkQueryLane& own,
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const uint32_t* __restrict__ queryCellRefAnyByCellF,
		const uint32_t N_queryCellSlots,
		F&& func)
	{
		ForEachStencilCellRow(own, cellRangeByAny, queryCellRefAnyByCellF, N_queryCellSlots,
			[&](const CellRange& cellRangeF, const uint32_t occupied)
			{
				for (uint32_t openCells = occupied; openCells != 0u; openCells &= openCells - 1u)
				{
					const uint32_t cellLane = static_cast<uint32_t>(__ffs(openCells) - 1);
					const uint32_t begin = __shfl_sync(0xffffffffu, cellRangeF.begin, cellLane);
					const uint32_t end = __shfl_sync(0xffffffffu, cellRangeF.end, cellLane);
					for (uint32_t j = begin; j < end; j++)
					{
						const float dx = own.x - xPosF[j];
						const float dy = own.y - yPosF[j];
						const float dz = own.z - zPosF[j];
						const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
						const bool isNbr = own.hasNeighborList && distSqu <= c_ns.kernelRadiusSqu;
						if (__any_sync(0xffffffffu, isNbr)) { func(j, isNbr); }
					}
				}
			});
	}

	// builds the FF neighbor blocks of one chunk per warp in a single pass
	// (space is handed out in order of arrival, lists beyond the capacity are only counted)
	__global__
	void K_CellLinkedList_Compact_Query_FF(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const uint32_t* __restrict__ compactCellIdxByParticleF,
		const uint32_t* __restrict__ queryCellRefAnyByCellF,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F,
		const uint32_t N_ownedF,
		const uint8_t* __restrict__ particleFlags,
		const uint64_t capacityDelta16,
		const uint64_t capacityAbs32,
		// destinations
		uint64_t* __restrict__ listEntriesFF,
		uint16_t* __restrict__ nbrCountFF,
		uint16_t* __restrict__ nbrChunkBlockCountFF,
		uint32_t* __restrict__ nbrChunkBaseIdxFF,
		uint32_t* __restrict__ nbrChunkBaseIdx2FF,
		uint8_t* __restrict__ nbrChunkFormatFF,
		uint64_t* __restrict__ nbrChunkOffsetsFF,
		uint16_t* __restrict__ nbrListDelta16FF,
		uint32_t* __restrict__ nbrListAbs32FF)
	{
		__shared__ ChunkQueryScratch s_scratch[N_QUERY_BLOCK_CHUNKS];
		ChunkQueryScratch& scratch = s_scratch[threadIdx.x / N_SELL_WIDTH];

		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = i % N_SELL_WIDTH;
		if (chunk * N_SELL_WIDTH >= N_F) { return; }

		// lanes above N_F take part without a neighbor list
		const uint32_t iClamped = (i < N_F) ? i : N_F - 1u;
		ChunkQueryLane own;
		own.lane = lane;
		own.x = xPosF[iClamped];
		own.y = yPosF[iClamped];
		own.z = zPosF[iClamped];
		own.cx = FloorToInt(own.x * c_ns.cellSizeInv);
		own.cy = FloorToInt(own.y * c_ns.cellSizeInv);
		own.cz = FloorToInt(own.z * c_ns.cellSizeInv);
		own.compactCellIdx = compactCellIdxByParticleF[iClamped];
		// (particles that left the domain query no cells, the frame cannot address them)
		own.hasNeighborList = i < N_F && HasNeighborList(i, N_ownedF, particleFlags) &&
			MapToCellId(own.cx, own.cy, own.cz) != Sim::CELL_ID_OUT_OF_FRAME;

		uint32_t N_distinct = ListChunkNeighbors(
			own, xPosF, yPosF, zPosF, cellRangeByAny, queryCellRefAnyByCellF, N_queryCellSlots, scratch);
		const bool isStreamed = N_distinct > N_MAX_CHUNK_NBRS;

		uint32_t baseIdx = 0u;
		uint32_t baseIdx2 = 0u;
		uint8_t format = static_cast<uint8_t>(NbrChunkFormat::Abs32);
		if (isStreamed)
		{
			N_distinct = 0u;
			ForEachChunkNeighbor_Streamed(
				own, xPosF, yPosF, zPosF, cellRangeByAny, queryCellRefAnyByCellF, N_queryCellSlots,
				[&](const uint32_t, const bool) { N_distinct++; });
		}
		else { format = ChooseFluidChunkFormat(lane, N_distinct, scratch, baseIdx, baseIdx2); }

		// reserve space for the blocks
		const uint32_t N_blocks = (N_distinct + N_SELL_WIDTH - 1u) / N_SELL_WIDTH;
		const uint32_t N_blockEntries = FluidNbrBlockEntryNum(format);
		const uint64_t N_entries = static_cast<uint64_t>(N_blocks) * N_blockEntries;
		uint64_t chunkBase = 0u;
		if (lane == 0u)
		{
			chunkBase = atomicAdd(
				reinterpret_cast<unsigned long long*>(&listEntriesFF[format]), static_cast<unsigned long long>(N_entries));
			nbrChunkBlockCountFF[chunk] = static_cast<uint16_t>(N_blocks);
			nbrChunkBaseIdxFF[chunk] = baseIdx;
			nbrChunkBaseIdx2FF[chunk] = baseIdx2;
			nbrChunkFormatFF[chunk] = format;
			nbrChunkOffsetsFF[chunk] = chunkBase;
		}
		chunkBase = __shfl_sync(0xffffffffu, chunkBase, 0u);
		const bool isDelta16 = format == static_cast<uint8_t>(NbrChunkFormat::Delta16);
		const bool hasSpace = chunkBase + N_entries <= (isDelta16 ? capacityDelta16 : capacityAbs32);

		uint32_t cntFF = 0;
		const auto StoreNbrMask = [&](const uint32_t block, const uint32_t mask)
		{
			cntFF += static_cast<uint32_t>(__popc(mask));
			if (!hasSpace) { return; }

			const uint64_t blockBase = chunkBase + static_cast<uint64_t>(block) * N_blockEntries;
			if (isDelta16) { reinterpret_cast<uint32_t*>(nbrListDelta16FF + blockBase)[lane] = mask; }
			else { nbrListAbs32FF[blockBase + lane] = mask; }
		};
		const auto StoreNbrIdx = [&](const uint32_t block, const uint32_t entry, const uint32_t j)
		{
			if (!hasSpace) { return; }

			const uint64_t blockBase = chunkBase + static_cast<uint64_t>(block) * N_blockEntries;
			if (isDelta16)
			{
				// neighbors outside the first group set the top bit and use the second base index
				const bool isFirstGroup = (j - baseIdx <= 0x7fffu);
				nbrListDelta16FF[blockBase + 2u * N_SELL_WIDTH + entry] = isFirstGroup
					? static_cast<uint16_t>(j - baseIdx)
					: static_cast<uint16_t>(0x8000u | (j - baseIdx2));
			}
			else { nbrListAbs32FF[blockBase + N_SELL_WIDTH + entry] = j; }
		};

		// (unused entries hold a valid index too, the solver kernels load every entry of a block)
		if (isStreamed)
		{
			uint32_t n = 0u;
			uint32_t mask = 0u;
			ForEachChunkNeighbor_Streamed(
				own, xPosF, yPosF, zPosF, cellRangeByAny, queryCellRefAnyByCellF, N_queryCellSlots,
				[&](const uint32_t j, const bool isNbr)
				{
					const uint32_t block = n / N_SELL_WIDTH;
					const uint32_t entry = n % N_SELL_WIDTH;
					if (lane == entry) { StoreNbrIdx(block, entry, j); }
					if (isNbr) { mask |= 1u << entry; }
					n++;
					if (n % N_SELL_WIDTH == 0u)
					{
						StoreNbrMask(block, mask);
						mask = 0u;
					}
				});
			if (n % N_SELL_WIDTH != 0u)
			{
				if (lane >= n % N_SELL_WIDTH) { StoreNbrIdx(n / N_SELL_WIDTH, lane, 0u); }
				StoreNbrMask(n / N_SELL_WIDTH, mask);
			}
		}
		else if (N_distinct > 0u)
		{
			DistributeNeighborsOverBlocks(lane, N_distinct, N_blocks, scratch);
			for (uint32_t block = 0; block < N_blocks; block++)
			{
				const uint32_t n = scratch.BlockNbr(block * N_SELL_WIDTH + lane);
				const bool isUsed = n < N_distinct;
				StoreNbrIdx(block, lane, scratch.ParticleIdx(scratch.candidates[isUsed ? n : 0u]));
				StoreNbrMask(block, TransposeLaneMasks(isUsed ? scratch.distinctLaneMasks[n] : 0u, lane));
			}
		}

		if (i < N_F) { nbrCountFF[i] = static_cast<uint16_t>(cntFF); }
	}

	__global__
	void K_CellLinkedList_Compact_Query_Count_FB_FR(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const uint32_t* __restrict__ compactCellIdxByParticleF,
		const uint32_t* __restrict__ queryCellRefAnyByCellF,
		const uint32_t N_queryCellSlots,
		const CellRange* __restrict__ cellRangeRByAny,
		const uint32_t N_F,
		const uint32_t N_ownedF,
		const uint8_t* __restrict__ particleFlags,
		// destinations
		uint16_t* __restrict__ nbrCountFB,
		uint16_t* __restrict__ nbrCountFR,
		uint16_t* __restrict__ nbrChunkMaxCountFB,
		uint16_t* __restrict__ nbrChunkMaxCountFR,
		uint32_t* __restrict__ nbrChunkBaseIdxFB,
		uint32_t* __restrict__ nbrChunkBaseIdxFR,
		uint8_t* __restrict__ nbrChunkFormatFB,
		uint8_t* __restrict__ nbrChunkFormatFR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		const uint32_t chunk = i / N_SELL_WIDTH;
		// one chunk per warp, only lane 0 writes the metadata after the reduction
		// (lanes 1-31 only feed the reduction that produces it, but do not write)
		const bool isChunkOwner = (i < N_F) && ((threadIdx.x % N_SELL_WIDTH) == 0u);

		uint32_t cntFB = 0;
		uint32_t cntFR = 0;
		uint32_t minRefFB = 0xffffffffu;
		uint32_t maxRefFB = 0u;
		uint32_t minRefFR = 0xffffffffu;
		uint32_t maxRefFR = 0u;

		if (i < N_F && HasNeighborList(i, N_ownedF, particleFlags))
		{
			// particle i data
			const float x = xPosF[i];
			const float y = yPosF[i];
			const float z = zPosF[i];
			const uint32_t cF_src = compactCellIdxByParticleF[i];
			const uint64_t querySlotBase =
				static_cast<uint64_t>(cF_src) * static_cast<uint64_t>(N_queryCellSlots);

			// check all particles j in the cached neighboring grid cells
			for (uint32_t s = 0; s < N_queryCellSlots; s++)
			{
				const uint32_t cellAny = queryCellRefAnyByCellF[querySlotBase + s];
				if (cellAny == Sim::EMPTY_32) { continue; }

				// range of all boundary particles in the neighbor cell
				const CellRange cellRangeB = cellRangeByAny[cellAny].rangeB;

				// FB count neighbors
				for (uint32_t j = cellRangeB.begin; j < cellRangeB.end; j++)
				{
					const float dx = x - xPosB[j];
					const float dy = y - yPosB[j];
					const float dz = z - zPosB[j];
					const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

					if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
					{
						cntFB++;
						minRefFB = (j < minRefFB) ? j : minRefFB;
						maxRefFB = (j > maxRefFB) ? j : maxRefFB;
					}
				}
			}

			// FR count neighbors
			if (c_ns.N_R > 0u)
			{
				for (uint32_t s = 0; s < N_queryCellSlots; s++)
				{
					const uint32_t cellAny = queryCellRefAnyByCellF[querySlotBase + s];
					if (cellAny == Sim::EMPTY_32) { continue; }

					// range of all rigid particles in the neighbor cell
					const CellRange cellRangeR = cellRangeRByAny[cellAny];
					for (uint32_t j = cellRangeR.begin; j < cellRangeR.end; j++)
					{
						const float dx = x - xPosR[j];
						const float dy = y - yPosR[j];
						const float dz = z - zPosR[j];
						const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

						if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
						{
							cntFR++;
							minRefFR = (j < minRefFR) ? j : minRefFR;
							maxRefFR = (j > maxRefFR) ? j : maxRefFR;
						}
					}
				}
			}

			// update neighbor counts
			nbrCountFB[i] = static_cast<uint16_t>(cntFB);
			nbrCountFR[i] = static_cast<uint16_t>(cntFR);
		}
		else if (i < N_F)
		{
			// particles without a neighbor list in this step keep empty lists
			nbrCountFB[i] = 0u;
			nbrCountFR[i] = 0u;
		}

		CommitChunkCompressionMeta(
			chunk, isChunkOwner, cntFB, minRefFB, maxRefFB,
			nbrChunkMaxCountFB, nbrChunkBaseIdxFB, nbrChunkFormatFB);
		CommitChunkCompressionMeta(
			chunk, isChunkOwner, cntFR, minRefFR, maxRefFR,
			nbrChunkMaxCountFR, nbrChunkBaseIdxFR, nbrChunkFormatFR);
	}

	__global__
	void K_CellLinkedList_Compact_Query_Fill_FB_FR(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const uint32_t* __restrict__ compactCellIdxByParticleF,
		const uint32_t* __restrict__ queryCellRefAnyByCellF,
		const uint32_t N_queryCellSlots,
		const CellRange* __restrict__ cellRangeRByAny,
		const uint16_t* __restrict__ nbrChunkMaxCountFB,
		const uint16_t* __restrict__ nbrChunkMaxCountFR,
		const uint64_t* __restrict__ nbrChunkOffsetsFB,
		const uint64_t* __restrict__ nbrChunkOffsetsFR,
		const uint32_t* __restrict__ nbrChunkBaseIdxFB,
		const uint32_t* __restrict__ nbrChunkBaseIdxFR,
		const uint8_t* __restrict__ nbrChunkFormatFB,
		const uint8_t* __restrict__ nbrChunkFormatFR,
		const uint32_t N_F,
		const uint32_t N_ownedF,
		const uint8_t* __restrict__ particleFlags,
		// destinations
		uint16_t* __restrict__ nbrListDelta16FB,
		uint16_t* __restrict__ nbrListDelta16FR,
		uint32_t* __restrict__ nbrListAbs32FB,
		uint32_t* __restrict__ nbrListAbs32FR,
		uint32_t* __restrict__ overflowFlag)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_F) { return; }
		if (!HasNeighborList(i, N_ownedF, particleFlags)) { return; }

		// particle i data
		const float x = xPosF[i];
		const float y = yPosF[i];
		const float z = zPosF[i];
		const uint32_t cF_src = compactCellIdxByParticleF[i];
		const uint64_t querySlotBase =
			static_cast<uint64_t>(cF_src) * static_cast<uint64_t>(N_queryCellSlots);

		// write ranges of packed SELL32 neighbor lists
		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = i % N_SELL_WIDTH;
		const uint64_t baseFB = nbrChunkOffsetsFB[chunk];
		const uint64_t baseFR = nbrChunkOffsetsFR[chunk];
		const uint32_t pitchFB = static_cast<uint32_t>(nbrChunkMaxCountFB[chunk]);
		const uint32_t pitchFR = static_cast<uint32_t>(nbrChunkMaxCountFR[chunk]);
		const uint32_t baseIdxFB = nbrChunkBaseIdxFB[chunk];
		const uint32_t baseIdxFR = nbrChunkBaseIdxFR[chunk];
		const uint8_t formatFB = nbrChunkFormatFB[chunk];
		const uint8_t formatFR = nbrChunkFormatFR[chunk];
		uint32_t wrFB = 0;
		uint32_t wrFR = 0;
		uint64_t rowGroupFB = 0;
		uint64_t rowGroupFR = 0;

		// store all particles j in the cached neighboring grid cells
		for (uint32_t s = 0; s < N_queryCellSlots; s++)
		{
			const uint32_t cellAny = queryCellRefAnyByCellF[querySlotBase + s];
			if (cellAny == Sim::EMPTY_32) { continue; }

			// range of all boundary particles in the neighbor cell
			const CellRange cellRangeB = cellRangeByAny[cellAny].rangeB;

			// FB fill neighbor list
			for (uint32_t j = cellRangeB.begin; j < cellRangeB.end; j++)
			{
				const float dx = x - xPosB[j];
				const float dy = y - yPosB[j];
				const float dz = z - zPosB[j];
				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

				if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
				{
					// add boundary neighbor to the list
					StoreNeighbor_CompressedSell32(
						baseFB, pitchFB, lane, wrFB, rowGroupFB, j,
						baseIdxFB, formatFB,
						nbrListDelta16FB, nbrListAbs32FB,
						overflowFlag);
				}
			}
		}

		// store the last boundary neighbors of the list
		StoreOpenRowGroup_CompressedSell32(
			baseFB, lane, wrFB, rowGroupFB, formatFB, nbrListDelta16FB, nbrListAbs32FB);

		// FR fill neighbor list
		if (c_ns.N_R > 0u)
		{
			for (uint32_t s = 0; s < N_queryCellSlots; s++)
			{
				const uint32_t cellAny = queryCellRefAnyByCellF[querySlotBase + s];
				if (cellAny == Sim::EMPTY_32) { continue; }

				// range of all rigid particles in the neighbor cell
				const CellRange cellRangeR = cellRangeRByAny[cellAny];
				for (uint32_t j = cellRangeR.begin; j < cellRangeR.end; j++)
				{
					const float dx = x - xPosR[j];
					const float dy = y - yPosR[j];
					const float dz = z - zPosR[j];
					const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

					if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
					{
						// add rigid neighbor to the list
						StoreNeighbor_CompressedSell32(
							baseFR, pitchFR, lane, wrFR, rowGroupFR, j,
							baseIdxFR, formatFR,
							nbrListDelta16FR, nbrListAbs32FR,
							overflowFlag);
					}
				}
			}

			// store the last rigid neighbors of the list
			StoreOpenRowGroup_CompressedSell32(
				baseFR, lane, wrFR, rowGroupFR, formatFR, nbrListDelta16FR, nbrListAbs32FR);
		}
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ rigid-source kernels ] -------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	__global__
	void K_CellLinkedList_Compact_Query_Count_RF_RB_RR(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const uint32_t* __restrict__ bodyIdR,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const uint32_t* __restrict__ compactCellIdxByParticleR,
		const uint32_t* __restrict__ queryCellRefAnyByCellR,
		const uint32_t N_queryCellSlots,
		const CellRange* __restrict__ cellRangeRByAny,
		const uint32_t N_ownedR,
		// destinations
		uint16_t* __restrict__ nbrCountRF,
		uint16_t* __restrict__ nbrCountRB,
		uint16_t* __restrict__ nbrCountRR,
		uint16_t* __restrict__ nbrChunkMaxCountRF,
		uint16_t* __restrict__ nbrChunkMaxCountRB,
		uint16_t* __restrict__ nbrChunkMaxCountRR,
		uint32_t* __restrict__ nbrChunkBaseIdxRF,
		uint32_t* __restrict__ nbrChunkBaseIdxRB,
		uint32_t* __restrict__ nbrChunkBaseIdxRR,
		uint8_t* __restrict__ nbrChunkFormatRF,
		uint8_t* __restrict__ nbrChunkFormatRB,
		uint8_t* __restrict__ nbrChunkFormatRR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		const uint32_t chunk = i / N_SELL_WIDTH;
		// one chunk per warp, only lane 0 writes the metadata after the reduction
		// (lanes 1-31 only feed the reduction that produces it, but do not write)
		const bool isChunkOwner = (i < c_ns.N_R) && ((threadIdx.x % N_SELL_WIDTH) == 0u);

		uint32_t cntRF = 0;
		uint32_t cntRB = 0;
		uint32_t cntRR = 0;
		uint32_t minRefRF = 0xffffffffu;
		uint32_t maxRefRF = 0u;
		uint32_t minRefRB = 0xffffffffu;
		uint32_t maxRefRB = 0u;
		uint32_t minRefRR = 0xffffffffu;
		uint32_t maxRefRR = 0u;

		if (i < c_ns.N_R && i < N_ownedR)
		{
			// particle i data
			const float x = xPosR[i];
			const float y = yPosR[i];
			const float z = zPosR[i];
			const uint32_t cR_src = compactCellIdxByParticleR[i];
			const uint64_t querySlotBase =
				static_cast<uint64_t>(cR_src) * static_cast<uint64_t>(N_queryCellSlots);

			// check all particles j in the cached neighboring grid cells
			for (uint32_t s = 0; s < N_queryCellSlots; s++)
			{
				const uint32_t cellAny = queryCellRefAnyByCellR[querySlotBase + s];
				if (cellAny == Sim::EMPTY_32) { continue; }

				// particle ranges of the neighbor cell, an absent species has an empty range
				const CellRangeByAny cellRange = cellRangeByAny[cellAny];

				// RF count neighbors
				for (uint32_t j = cellRange.rangeF.begin; j < cellRange.rangeF.end; j++)
				{
					const float dx = x - xPosF[j];
					const float dy = y - yPosF[j];
					const float dz = z - zPosF[j];
					const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

					if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
					{
						cntRF++;
						minRefRF = (j < minRefRF) ? j : minRefRF;
						maxRefRF = (j > maxRefRF) ? j : maxRefRF;
					}
				}

				// RB count neighbors
				for (uint32_t j = cellRange.rangeB.begin; j < cellRange.rangeB.end; j++)
				{
					const float dx = x - xPosB[j];
					const float dy = y - yPosB[j];
					const float dz = z - zPosB[j];
					const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

					if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
					{
						cntRB++;
						minRefRB = (j < minRefRB) ? j : minRefRB;
						maxRefRB = (j > maxRefRB) ? j : maxRefRB;
					}
				}

				// RR count neighbors from other bodies
				const CellRange cellRangeR = cellRangeRByAny[cellAny];
				for (uint32_t j = cellRangeR.begin; j < cellRangeR.end; j++)
				{
					if (j == i || bodyIdR[j] == bodyIdR[i]) { continue; }
					const float dx = x - xPosR[j];
					const float dy = y - yPosR[j];
					const float dz = z - zPosR[j];
					const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

					if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
					{
						cntRR++;
						minRefRR = (j < minRefRR) ? j : minRefRR;
						maxRefRR = (j > maxRefRR) ? j : maxRefRR;
					}
				}
			}

			// update neighbor counts
			nbrCountRF[i] = static_cast<uint16_t>(cntRF);
			nbrCountRB[i] = static_cast<uint16_t>(cntRB);
			nbrCountRR[i] = static_cast<uint16_t>(cntRR);
		}
		else if (i < c_ns.N_R)
		{
			// halo rigid particles keep empty lists
			nbrCountRF[i] = 0u;
			nbrCountRB[i] = 0u;
			nbrCountRR[i] = 0u;
		}

		CommitChunkCompressionMeta(
			chunk, isChunkOwner, cntRF, minRefRF, maxRefRF,
			nbrChunkMaxCountRF, nbrChunkBaseIdxRF, nbrChunkFormatRF);
		CommitChunkCompressionMeta(
			chunk, isChunkOwner, cntRB, minRefRB, maxRefRB,
			nbrChunkMaxCountRB, nbrChunkBaseIdxRB, nbrChunkFormatRB);
		CommitChunkCompressionMeta(
			chunk, isChunkOwner, cntRR, minRefRR, maxRefRR,
			nbrChunkMaxCountRR, nbrChunkBaseIdxRR, nbrChunkFormatRR);
	}

	__global__
	void K_CellLinkedList_Compact_Query_Fill_RF_RB_RR(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const uint32_t* __restrict__ bodyIdR,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const uint32_t* __restrict__ compactCellIdxByParticleR,
		const uint32_t* __restrict__ queryCellRefAnyByCellR,
		const uint32_t N_queryCellSlots,
		const CellRange* __restrict__ cellRangeRByAny,
		const uint32_t N_ownedR,
		const uint16_t* __restrict__ nbrChunkMaxCountRF,
		const uint16_t* __restrict__ nbrChunkMaxCountRB,
		const uint16_t* __restrict__ nbrChunkMaxCountRR,
		const uint64_t* __restrict__ nbrChunkOffsetsRF,
		const uint64_t* __restrict__ nbrChunkOffsetsRB,
		const uint64_t* __restrict__ nbrChunkOffsetsRR,
		const uint32_t* __restrict__ nbrChunkBaseIdxRF,
		const uint32_t* __restrict__ nbrChunkBaseIdxRB,
		const uint32_t* __restrict__ nbrChunkBaseIdxRR,
		const uint8_t* __restrict__ nbrChunkFormatRF,
		const uint8_t* __restrict__ nbrChunkFormatRB,
		const uint8_t* __restrict__ nbrChunkFormatRR,
		// destinations
		uint16_t* __restrict__ nbrListDelta16RF,
		uint16_t* __restrict__ nbrListDelta16RB,
		uint16_t* __restrict__ nbrListDelta16RR,
		uint32_t* __restrict__ nbrListAbs32RF,
		uint32_t* __restrict__ nbrListAbs32RB,
		uint32_t* __restrict__ nbrListAbs32RR,
		uint32_t* __restrict__ overflowFlag)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= c_ns.N_R || i >= N_ownedR) { return; }

		// particle i data
		const float x = xPosR[i];
		const float y = yPosR[i];
		const float z = zPosR[i];
		const uint32_t cR_src = compactCellIdxByParticleR[i];
		const uint64_t querySlotBase =
			static_cast<uint64_t>(cR_src) * static_cast<uint64_t>(N_queryCellSlots);

		// write ranges of packed SELL32 neighbor lists
		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = i % N_SELL_WIDTH;
		const uint64_t baseRF = nbrChunkOffsetsRF[chunk];
		const uint64_t baseRB = nbrChunkOffsetsRB[chunk];
		const uint64_t baseRR = nbrChunkOffsetsRR[chunk];
		const uint32_t pitchRF = static_cast<uint32_t>(nbrChunkMaxCountRF[chunk]);
		const uint32_t pitchRB = static_cast<uint32_t>(nbrChunkMaxCountRB[chunk]);
		const uint32_t pitchRR = static_cast<uint32_t>(nbrChunkMaxCountRR[chunk]);
		const uint32_t baseIdxRF = nbrChunkBaseIdxRF[chunk];
		const uint32_t baseIdxRB = nbrChunkBaseIdxRB[chunk];
		const uint32_t baseIdxRR = nbrChunkBaseIdxRR[chunk];
		const uint8_t formatRF = nbrChunkFormatRF[chunk];
		const uint8_t formatRB = nbrChunkFormatRB[chunk];
		const uint8_t formatRR = nbrChunkFormatRR[chunk];
		uint32_t wrRF = 0;
		uint32_t wrRB = 0;
		uint32_t wrRR = 0;
		uint64_t rowGroupRF = 0;
		uint64_t rowGroupRB = 0;
		uint64_t rowGroupRR = 0;

		// store all particles j in the cached neighboring grid cells
		for (uint32_t s = 0; s < N_queryCellSlots; s++)
		{
			const uint32_t cellAny = queryCellRefAnyByCellR[querySlotBase + s];
			if (cellAny == Sim::EMPTY_32) { continue; }

			// particle ranges of the neighbor cell, an absent species has an empty range
			const CellRangeByAny cellRange = cellRangeByAny[cellAny];

			// RF fill neighbor list
			for (uint32_t j = cellRange.rangeF.begin; j < cellRange.rangeF.end; j++)
			{
				const float dx = x - xPosF[j];
				const float dy = y - yPosF[j];
				const float dz = z - zPosF[j];
				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

				if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
				{
					// add fluid neighbor to the list
					StoreNeighbor_CompressedSell32(
						baseRF, pitchRF, lane, wrRF, rowGroupRF, j,
						baseIdxRF, formatRF,
						nbrListDelta16RF, nbrListAbs32RF,
						overflowFlag);
				}
			}

			// RB fill neighbor list
			for (uint32_t j = cellRange.rangeB.begin; j < cellRange.rangeB.end; j++)
			{
				const float dx = x - xPosB[j];
				const float dy = y - yPosB[j];
				const float dz = z - zPosB[j];
				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

				if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
				{
					// add boundary neighbor to the list
					StoreNeighbor_CompressedSell32(
						baseRB, pitchRB, lane, wrRB, rowGroupRB, j,
						baseIdxRB, formatRB,
						nbrListDelta16RB, nbrListAbs32RB,
						overflowFlag);
				}
			}

			// RR fill neighbor list from other bodies
			const CellRange cellRangeR = cellRangeRByAny[cellAny];
			for (uint32_t j = cellRangeR.begin; j < cellRangeR.end; j++)
			{
				if (j == i || bodyIdR[j] == bodyIdR[i]) { continue; }
				const float dx = x - xPosR[j];
				const float dy = y - yPosR[j];
				const float dz = z - zPosR[j];
				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

				if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
				{
					// add rigid neighbor to the list
					StoreNeighbor_CompressedSell32(
						baseRR, pitchRR, lane, wrRR, rowGroupRR, j,
						baseIdxRR, formatRR,
						nbrListDelta16RR, nbrListAbs32RR,
						overflowFlag);
				}
			}
		}

		// store the last neighbors of the lists
		StoreOpenRowGroup_CompressedSell32(
			baseRF, lane, wrRF, rowGroupRF, formatRF, nbrListDelta16RF, nbrListAbs32RF);
		StoreOpenRowGroup_CompressedSell32(
			baseRB, lane, wrRB, rowGroupRB, formatRB, nbrListDelta16RB, nbrListAbs32RB);
		StoreOpenRowGroup_CompressedSell32(
			baseRR, lane, wrRR, rowGroupRR, formatRR, nbrListDelta16RR, nbrListAbs32RR);
	}

} // namespace GPU

// -------------------------------------------------------------------------------------------------
// --- [ kernel launchers ] ------------------------------------------------------------------------
// -------------------------------------------------------------------------------------------------

namespace GPU
{
	void Launch_MarkCellStarts(
		const uint64_t* cellIdSorted,
		const uint32_t N,
		cudaStream_t stream,
		// destinations
		uint32_t* cellStartMarker)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_MarkCellStarts<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			cellIdSorted, N, cellStartMarker);

		GPU::CheckLastKernel("K_MarkCellStarts()");
	}

	void Launch_FillUniqueCellIdAndCellStartIdx(
		const uint64_t* cellIdSorted,
		const uint32_t* cellStartScan,
		const uint32_t N,
		const uint32_t N_nonEmptyCells,
		cudaStream_t stream,
		// destinations
		uint64_t* uniqueCellId,
		uint32_t* cellStartIdx)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_FillUniqueCellIdAndCellStartIdx<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			cellIdSorted, cellStartScan, N, N_nonEmptyCells, uniqueCellId, cellStartIdx);

		GPU::CheckLastKernel("K_FillUniqueCellIdAndCellStartIdx()");
	}

	void Launch_FillMergedCompactCellRanges(
		const uint64_t* uniqueCellIdAny,
		const uint32_t N_nonEmptyCellsAny,
		const uint64_t* uniqueCellIdF,
		const uint64_t* uniqueCellIdB,
		const uint64_t* uniqueCellIdR,
		const uint32_t* cellStartIdxF,
		const uint32_t* cellStartIdxB,
		const uint32_t* cellStartIdxR,
		const uint32_t N_nonEmptyCellsF,
		const uint32_t N_nonEmptyCellsB,
		const uint32_t N_nonEmptyCellsR,
		cudaStream_t stream,
		// destinations
		CellRangeByAny* cellRangeByAny,
		CellRange* cellRangeRByAny)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = N_nonEmptyCellsAny == 0
			? 0
			: 1u + (N_nonEmptyCellsAny - 1u) / N_BLOCK_SIZE;
		if (N_GRID_SIZE == 0) { return; }

		K_FillMergedCompactCellRanges<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			uniqueCellIdAny, N_nonEmptyCellsAny,
			uniqueCellIdF, uniqueCellIdB, uniqueCellIdR,
			cellStartIdxF, cellStartIdxB, cellStartIdxR,
			N_nonEmptyCellsF, N_nonEmptyCellsB, N_nonEmptyCellsR,
			cellRangeByAny, cellRangeRByAny);

		GPU::CheckLastKernel("K_FillMergedCompactCellRanges()");
	}

	void Launch_FillCellPrefixStartIdx(
		const uint64_t* uniqueCellIdAny,
		const uint32_t N_nonEmptyCellsAny,
		const uint32_t cellPrefixShift,
		const uint32_t N_cellPrefixBuckets,
		const uint64_t cellIdFlags,
		cudaStream_t stream,
		// destinations
		uint32_t* cellPrefixStartIdx)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_cellPrefixBuckets + 1u + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_FillCellPrefixStartIdx<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			uniqueCellIdAny, N_nonEmptyCellsAny, cellPrefixShift, N_cellPrefixBuckets, cellIdFlags,
			cellPrefixStartIdx);

		GPU::CheckLastKernel("K_FillCellPrefixStartIdx()");
	}

	void Launch_FillQueryCellRefsByCell(
		const float* xPos, const float* yPos, const float* zPos,
		const uint32_t* cellStartIdx,
		const uint64_t* uniqueCellIdAny,
		const uint32_t* cellPrefixStartIdxAny,
		const uint32_t* cellPrefixStartIdxHaloAny,
		const uint32_t cellPrefixShift,
		const uint32_t N_nonEmptyCells,
		const uint32_t N_queryCellSlots,
		cudaStream_t stream,
		// destinations
		uint32_t* compactCellIdxByParticle,
		uint32_t* queryCellRefAnyByCell)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_nonEmptyCells + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_FillQueryCellRefsByCell<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPos, yPos, zPos,
			cellStartIdx, uniqueCellIdAny,
			cellPrefixStartIdxAny, cellPrefixStartIdxHaloAny, cellPrefixShift,
			N_nonEmptyCells, N_queryCellSlots,
			compactCellIdxByParticle, queryCellRefAnyByCell);

		GPU::CheckLastKernel("K_FillQueryCellRefsByCell()");
	}

	void Launch_FillCellIdAndInitParticleIdx(
		const float* xPos, const float* yPos, const float* zPos,
		const uint32_t N,
		const uint32_t N_owned,
		cudaStream_t stream,
		// destinations
		uint64_t* cellId, uint32_t* sortedParticleIdx)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_FillCellIdAndInitParticleIdx<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPos, yPos, zPos, N, N_owned, cellId, sortedParticleIdx);

		GPU::CheckLastKernel("K_FillCellIdAndInitParticleIdx()");
	}

	void Launch_CellLinkedList_Compact_Query_FF(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleF,
		const uint32_t* queryCellRefAnyByCellF,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_ownedF, const uint8_t* particleFlags,
		const uint64_t capacityDelta16, const uint64_t capacityAbs32,
		cudaStream_t stream,
		// destinations
		uint64_t* listEntriesFF,
		uint16_t* nbrCountFF,
		uint16_t* nbrChunkBlockCountFF,
		uint32_t* nbrChunkBaseIdxFF,
		uint32_t* nbrChunkBaseIdx2FF,
		uint8_t* nbrChunkFormatFF,
		uint64_t* nbrChunkOffsetsFF,
		uint16_t* nbrListDelta16FF,
		uint32_t* nbrListAbs32FF)
	{
		const uint32_t N_BLOCK_SIZE = N_QUERY_BLOCK_CHUNKS * N_SELL_WIDTH;
		const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_CellLinkedList_Compact_Query_FF<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF,
			cellRangeByAny,
			compactCellIdxByParticleF,
			queryCellRefAnyByCellF, N_queryCellSlots,
			N_F, N_ownedF, particleFlags,
			capacityDelta16, capacityAbs32,
			listEntriesFF, nbrCountFF,
			nbrChunkBlockCountFF, nbrChunkBaseIdxFF, nbrChunkBaseIdx2FF, nbrChunkFormatFF, nbrChunkOffsetsFF,
			nbrListDelta16FF, nbrListAbs32FF);

		GPU::CheckLastKernel("K_CellLinkedList_Compact_Query_FF()");
	}

	void Launch_CellLinkedList_Compact_Query_Count_FB_FR(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleF,
		const uint32_t* queryCellRefAnyByCellF,
		const CellRange* cellRangeRByAny,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t N_ownedF, const uint8_t* particleFlags,
		cudaStream_t stream,
		// destinations
		uint16_t* nbrCountFB,
		uint16_t* nbrCountFR,
		uint16_t* nbrChunkMaxCountFB,
		uint16_t* nbrChunkMaxCountFR,
		uint32_t* nbrChunkBaseIdxFB,
		uint32_t* nbrChunkBaseIdxFR,
		uint8_t* nbrChunkFormatFB,
		uint8_t* nbrChunkFormatFR)
	{
		(void)N_B;
		(void)N_R;

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_CellLinkedList_Compact_Query_Count_FB_FR<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR,
			cellRangeByAny,
			compactCellIdxByParticleF,
			queryCellRefAnyByCellF, N_queryCellSlots,
			cellRangeRByAny,
			N_F, N_ownedF, particleFlags,
			nbrCountFB, nbrCountFR,
			nbrChunkMaxCountFB, nbrChunkMaxCountFR,
			nbrChunkBaseIdxFB, nbrChunkBaseIdxFR,
			nbrChunkFormatFB, nbrChunkFormatFR);

		GPU::CheckLastKernel("K_CellLinkedList_Compact_Query_Count_FB_FR()");
	}

	void Launch_CellLinkedList_Compact_Query_Fill_FB_FR(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleF,
		const uint32_t* queryCellRefAnyByCellF,
		const CellRange* cellRangeRByAny,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t N_ownedF, const uint8_t* particleFlags,
		cudaStream_t stream,
		const uint16_t* nbrChunkMaxCountFB,
		const uint16_t* nbrChunkMaxCountFR,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		// destinations
		uint16_t* nbrListDelta16FB,
		uint16_t* nbrListDelta16FR,
		uint32_t* nbrListAbs32FB,
		uint32_t* nbrListAbs32FR,
		uint32_t* overflowFlag)
	{
		(void)N_B;
		(void)N_R;

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_CellLinkedList_Compact_Query_Fill_FB_FR<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR,
			cellRangeByAny,
			compactCellIdxByParticleF,
			queryCellRefAnyByCellF, N_queryCellSlots,
			cellRangeRByAny,
			nbrChunkMaxCountFB, nbrChunkMaxCountFR,
			nbrChunkOffsetsFB, nbrChunkOffsetsFR,
			nbrChunkBaseIdxFB, nbrChunkBaseIdxFR,
			nbrChunkFormatFB, nbrChunkFormatFR,
			N_F, N_ownedF, particleFlags,
			nbrListDelta16FB, nbrListDelta16FR,
			nbrListAbs32FB, nbrListAbs32FR,
			overflowFlag);

		GPU::CheckLastKernel("K_CellLinkedList_Compact_Query_Fill_FB_FR()");
	}

	void Launch_CellLinkedList_Compact_Query_Count_RF_RB_RR(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const uint32_t* bodyIdR,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleR,
		const uint32_t* queryCellRefAnyByCellR,
		const CellRange* cellRangeRByAny,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t N_ownedR,
		cudaStream_t stream,
		// destinations
		uint16_t* nbrCountRF,
		uint16_t* nbrCountRB,
		uint16_t* nbrCountRR,
		uint16_t* nbrChunkMaxCountRF,
		uint16_t* nbrChunkMaxCountRB,
		uint16_t* nbrChunkMaxCountRR,
		uint32_t* nbrChunkBaseIdxRF,
		uint32_t* nbrChunkBaseIdxRB,
		uint32_t* nbrChunkBaseIdxRR,
		uint8_t* nbrChunkFormatRF,
		uint8_t* nbrChunkFormatRB,
		uint8_t* nbrChunkFormatRR)
	{
		(void)N_F;
		(void)N_B;

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		if (N_R > 0)
		{
			K_CellLinkedList_Compact_Query_Count_RF_RB_RR<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR, bodyIdR,
				cellRangeByAny,
				compactCellIdxByParticleR,
				queryCellRefAnyByCellR, N_queryCellSlots,
				cellRangeRByAny,
				N_ownedR,
				nbrCountRF, nbrCountRB, nbrCountRR,
				nbrChunkMaxCountRF, nbrChunkMaxCountRB, nbrChunkMaxCountRR,
				nbrChunkBaseIdxRF, nbrChunkBaseIdxRB, nbrChunkBaseIdxRR,
				nbrChunkFormatRF, nbrChunkFormatRB, nbrChunkFormatRR);
			GPU::CheckLastKernel("K_CellLinkedList_Compact_Query_Count_RF_RB_RR()");
		}
	}

	void Launch_CellLinkedList_Compact_Query_Fill_RF_RB_RR(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const uint32_t* bodyIdR,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleR,
		const uint32_t* queryCellRefAnyByCellR,
		const CellRange* cellRangeRByAny,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t N_ownedR,
		cudaStream_t stream,
		const uint16_t* nbrChunkMaxCountRF,
		const uint16_t* nbrChunkMaxCountRB,
		const uint16_t* nbrChunkMaxCountRR,
		const uint64_t* nbrChunkOffsetsRF,
		const uint64_t* nbrChunkOffsetsRB,
		const uint64_t* nbrChunkOffsetsRR,
		const uint32_t* nbrChunkBaseIdxRF,
		const uint32_t* nbrChunkBaseIdxRB,
		const uint32_t* nbrChunkBaseIdxRR,
		const uint8_t* nbrChunkFormatRF,
		const uint8_t* nbrChunkFormatRB,
		const uint8_t* nbrChunkFormatRR,
		// destinations
		uint16_t* nbrListDelta16RF,
		uint16_t* nbrListDelta16RB,
		uint16_t* nbrListDelta16RR,
		uint32_t* nbrListAbs32RF,
		uint32_t* nbrListAbs32RB,
		uint32_t* nbrListAbs32RR,
		uint32_t* overflowFlag)
	{
		(void)N_F;
		(void)N_B;

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		if (N_R > 0)
		{
			K_CellLinkedList_Compact_Query_Fill_RF_RB_RR<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR,
				bodyIdR,
				cellRangeByAny,
				compactCellIdxByParticleR,
				queryCellRefAnyByCellR, N_queryCellSlots,
				cellRangeRByAny,
				N_ownedR,
				nbrChunkMaxCountRF, nbrChunkMaxCountRB, nbrChunkMaxCountRR,
				nbrChunkOffsetsRF, nbrChunkOffsetsRB, nbrChunkOffsetsRR,
				nbrChunkBaseIdxRF, nbrChunkBaseIdxRB, nbrChunkBaseIdxRR,
				nbrChunkFormatRF, nbrChunkFormatRB, nbrChunkFormatRR,
				nbrListDelta16RF, nbrListDelta16RB, nbrListDelta16RR,
				nbrListAbs32RF, nbrListAbs32RB, nbrListAbs32RR,
				overflowFlag);
			GPU::CheckLastKernel("K_CellLinkedList_Compact_Query_Fill_RF_RB_RR()");
		}
	}

} // namespace GPU
