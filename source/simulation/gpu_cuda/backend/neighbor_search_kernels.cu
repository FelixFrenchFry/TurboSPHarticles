// neighbor_search_kernels.cu

// external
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

	// window of the Delta16x2 home group, 15 bits wide around the particles of the chunk
	__device__ __forceinline__
	void Delta16x2HomeWindow(
		const uint32_t chunk,
		uint32_t& homeLoRef,
		uint32_t& homeHiRef)
	{
		constexpr uint32_t homeReach = (0x8000u - N_SELL_WIDTH) / 2u;
		constexpr uint32_t homeHiOffset = N_SELL_WIDTH - 1u + homeReach;
		const uint32_t chunkBegin = chunk * N_SELL_WIDTH;

		homeLoRef = (chunkBegin > homeReach) ? (chunkBegin - homeReach) : 0u;
		homeHiRef = (chunkBegin < 0xffffffffu - homeHiOffset) ? (chunkBegin + homeHiOffset) : 0xffffffffu;
	}

	// every lane of the warp has to reach this, the shuffles span the full chunk
	// (the Delta16x2 groups are only reduced and committed with a second base index destination)
	__device__ __forceinline__
	void CommitChunkCompressionMeta(
		const uint32_t chunk,
		const bool isChunkOwner,
		uint32_t pitch,
		uint32_t minRef,
		uint32_t maxRef,
		uint16_t* __restrict__ chunkMaxCount,
		uint32_t* __restrict__ chunkBaseIdx,
		uint8_t* __restrict__ chunkFormat,
		uint32_t homeMinRef = 0xffffffffu,
		uint32_t farLoMaxRef = 0u,
		uint32_t farHiMinRef = 0xffffffffu,
		uint32_t* __restrict__ chunkBaseIdx2 = nullptr)
	{
		// match per-particle counts before reducing the chunk pitch
		pitch = static_cast<uint16_t>(pitch);

		for (uint32_t offset = N_SELL_WIDTH / 2u; offset != 0u; offset >>= 1u)
		{
			const uint32_t otherPitch = __shfl_down_sync(0xffffffffu, pitch, offset);
			const uint32_t otherMinRef = __shfl_down_sync(0xffffffffu, minRef, offset);
			const uint32_t otherMaxRef = __shfl_down_sync(0xffffffffu, maxRef, offset);
			pitch = (otherPitch > pitch) ? otherPitch : pitch;
			minRef = (otherMinRef < minRef) ? otherMinRef : minRef;
			maxRef = (otherMaxRef > maxRef) ? otherMaxRef : maxRef;
		}

		if (chunkBaseIdx2 != nullptr)
		{
			for (uint32_t offset = N_SELL_WIDTH / 2u; offset != 0u; offset >>= 1u)
			{
				const uint32_t otherHomeMinRef = __shfl_down_sync(0xffffffffu, homeMinRef, offset);
				const uint32_t otherFarLoMaxRef = __shfl_down_sync(0xffffffffu, farLoMaxRef, offset);
				const uint32_t otherFarHiMinRef = __shfl_down_sync(0xffffffffu, farHiMinRef, offset);
				homeMinRef = (otherHomeMinRef < homeMinRef) ? otherHomeMinRef : homeMinRef;
				farLoMaxRef = (otherFarLoMaxRef > farLoMaxRef) ? otherFarLoMaxRef : farLoMaxRef;
				farHiMinRef = (otherFarHiMinRef < farHiMinRef) ? otherFarHiMinRef : farHiMinRef;
			}
		}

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

		// one 16-bit window, split into two adjacent 15-bit groups
		// (without a second base index destination, the reader derives it from the first)
		if (canUseDelta16)
		{
			chunkBaseIdx[chunk] = minRef;
			if (chunkBaseIdx2 != nullptr) { chunkBaseIdx2[chunk] = minRef + 0x8000u; }
			chunkFormat[chunk] = static_cast<uint8_t>(NbrChunkFormat::Delta16x2);
			return;
		}

		// two 15-bit groups, the home group around the chunk and one far group below or above it
		if (chunkBaseIdx2 != nullptr)
		{
			uint32_t homeLoRef = 0u;
			uint32_t homeHiRef = 0u;
			Delta16x2HomeWindow(chunk, homeLoRef, homeHiRef);

			const bool hasFarLo = minRef < homeLoRef;
			const bool hasFarHi = maxRef > homeHiRef;
			const uint32_t farMinRef = hasFarLo ? minRef : farHiMinRef;
			const uint32_t farMaxRef = hasFarLo ? farLoMaxRef : maxRef;

			// (an empty home group keeps its minimum above the window)
			if (hasFarLo != hasFarHi && homeMinRef <= homeHiRef && farMaxRef - farMinRef <= 0x7fffu)
			{
				chunkBaseIdx[chunk] = homeMinRef;
				chunkBaseIdx2[chunk] = farMinRef;
				chunkFormat[chunk] = static_cast<uint8_t>(NbrChunkFormat::Delta16x2);
				return;
			}
		}

		chunkBaseIdx[chunk] = minRef;
		chunkFormat[chunk] = static_cast<uint8_t>(NbrChunkFormat::Abs32);
	}

	static_assert(N_SELL_ROW_GROUP_SIZE == 4u,
		"Chunked SELL32 neighbor stores assume four Delta16x2 rows or two Abs32 rows per 64-bit word.");

	// the rows of the lane are collected in a register and stored as one 64-bit word
	// (Delta16x2: the four rows of a row group, Abs32: two of them)
	__device__ __forceinline__
	void StoreNeighbor_CompressedSell32(
		const uint64_t chunkBase,
		const uint32_t chunkPitch,
		const uint32_t lane,
		uint32_t& wr,
		uint64_t& rowGroup,
		const uint32_t j,
		const uint32_t chunkBaseIdx,
		const uint32_t chunkBaseIdx2,
		const uint8_t chunkFormat,
		uint16_t* __restrict__ nbrListDelta16,
		uint32_t* __restrict__ nbrListAbs32,
		uint32_t* __restrict__ overflowFlag)
	{
		if (wr < chunkPitch)
		{
			if (chunkFormat == static_cast<uint8_t>(NbrChunkFormat::Delta16x2))
			{
				// neighbors outside the first group set the top bit and use the second base index
				const bool isFirstGroup = (j >= chunkBaseIdx) && (j - chunkBaseIdx <= 0x7fffu);

				#if defined(_DEBUG)
				if (!isFirstGroup && (j < chunkBaseIdx2 || j - chunkBaseIdx2 > 0x7fffu))
				{
					atomicOr(overflowFlag, NbrListError_DeltaRangeOverflow);
					return;
				}
				#endif

				const uint16_t delta = isFirstGroup
					? static_cast<uint16_t>(j - chunkBaseIdx)
					: static_cast<uint16_t>(0x8000u | (j - chunkBaseIdx2));

				rowGroup |= static_cast<uint64_t>(delta) << (16u * (wr % 4u));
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
		if (chunkFormat == static_cast<uint8_t>(NbrChunkFormat::Delta16x2))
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

	// cell index along the 3D Hilbert curve over the cube around the frame (as many bits as the Morton IDs)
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
		return (sortKey & spatialMask) | ((sortKey >> N_spatialBits) << Sim::N_MORTON_CELL_ID_BITS);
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
		const uint32_t flagShift = Sim::N_MORTON_CELL_ID_BITS - c_ns.cellIdKeyFormat.N_spatialBits;
		cellId[i] = (cid & (Sim::CELL_ID_OUT_OF_FRAME - 1u)) | (flags >> flagShift);
		sortedParticleIdx[i] = i;
	}

	// whether fluid particle i gets a neighbor list, owned particles always do, others only when flagged
	__device__ __forceinline__
	bool HasNeighborList(const uint32_t i, const uint32_t N_ownedF, const uint8_t* particleFlags)
	{
		return i < N_ownedF || (particleFlags != nullptr && particleFlags[i] != 0u);
	}

	__global__
	void K_CellLinkedList_Compact_Query_Count(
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
		uint16_t* __restrict__ nbrCountFF,
		uint16_t* __restrict__ nbrCountFB,
		uint16_t* __restrict__ nbrCountFR,
		uint16_t* __restrict__ nbrChunkMaxCountFF,
		uint16_t* __restrict__ nbrChunkMaxCountFB,
		uint16_t* __restrict__ nbrChunkMaxCountFR,
		uint32_t* __restrict__ nbrChunkBaseIdxFF,
		uint32_t* __restrict__ nbrChunkBaseIdxFB,
		uint32_t* __restrict__ nbrChunkBaseIdxFR,
		uint32_t* __restrict__ nbrChunkBaseIdx2FF,
		uint8_t* __restrict__ nbrChunkFormatFF,
		uint8_t* __restrict__ nbrChunkFormatFB,
		uint8_t* __restrict__ nbrChunkFormatFR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		const uint32_t chunk = i / N_SELL_WIDTH;
		// one chunk per warp, only lane 0 writes the metadata after the reduction
		// (lanes 1-31 only feed the reduction that produces it, but do not write)
		const bool isChunkOwner = (i < N_F) && ((threadIdx.x % N_SELL_WIDTH) == 0u);

		uint32_t cntFF = 0;
		uint32_t cntFB = 0;
		uint32_t cntFR = 0;
		uint32_t minRefFF = 0xffffffffu;
		uint32_t maxRefFF = 0u;
		uint32_t homeMinRefFF = 0xffffffffu;
		uint32_t farLoMaxRefFF = 0u;
		uint32_t farHiMinRefFF = 0xffffffffu;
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

			// FF neighbors inside this window form the Delta16x2 home group, the others a far group
			uint32_t homeLoRefFF = 0u;
			uint32_t homeHiRefFF = 0u;
			Delta16x2HomeWindow(chunk, homeLoRefFF, homeHiRefFF);

			// check all particles j in the cached neighboring grid cells
			for (uint32_t s = 0; s < N_queryCellSlots; s++)
			{
				const uint32_t cellAny = queryCellRefAnyByCellF[querySlotBase + s];
				if (cellAny == Sim::EMPTY_32) { continue; }

				// particle ranges of the neighbor cell, an absent species has an empty range
				const CellRangeByAny cellRange = cellRangeByAny[cellAny];

				// FF count neighbors
				for (uint32_t j = cellRange.rangeF.begin; j < cellRange.rangeF.end; j++)
				{
					const float dx = x - xPosF[j];
					const float dy = y - yPosF[j];
					const float dz = z - zPosF[j];
					const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

					if (distSqu <= c_ns.kernelRadiusSqu) // neighbor found
					{
						cntFF++;
						minRefFF = (j < minRefFF) ? j : minRefFF;
						maxRefFF = (j > maxRefFF) ? j : maxRefFF;

						if (j < homeLoRefFF)
						{
							farLoMaxRefFF = (j > farLoMaxRefFF) ? j : farLoMaxRefFF;
						}
						else if (j > homeHiRefFF)
						{
							farHiMinRefFF = (j < farHiMinRefFF) ? j : farHiMinRefFF;
						}
						else
						{
							homeMinRefFF = (j < homeMinRefFF) ? j : homeMinRefFF;
						}
					}
				}

				// FB count neighbors
				for (uint32_t j = cellRange.rangeB.begin; j < cellRange.rangeB.end; j++)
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
			nbrCountFF[i] = static_cast<uint16_t>(cntFF);
			nbrCountFB[i] = static_cast<uint16_t>(cntFB);
			nbrCountFR[i] = static_cast<uint16_t>(cntFR);
		}
		else if (i < N_F)
		{
			// particles without a neighbor list in this step keep empty lists
			nbrCountFF[i] = 0u;
			nbrCountFB[i] = 0u;
			nbrCountFR[i] = 0u;
		}

		CommitChunkCompressionMeta(
			chunk, isChunkOwner, cntFF, minRefFF, maxRefFF,
			nbrChunkMaxCountFF, nbrChunkBaseIdxFF, nbrChunkFormatFF,
			homeMinRefFF, farLoMaxRefFF, farHiMinRefFF, nbrChunkBaseIdx2FF);
		CommitChunkCompressionMeta(
			chunk, isChunkOwner, cntFB, minRefFB, maxRefFB,
			nbrChunkMaxCountFB, nbrChunkBaseIdxFB, nbrChunkFormatFB);
		CommitChunkCompressionMeta(
			chunk, isChunkOwner, cntFR, minRefFR, maxRefFR,
			nbrChunkMaxCountFR, nbrChunkBaseIdxFR, nbrChunkFormatFR);
	}

	__global__
	void K_CellLinkedList_Compact_Query_Fill(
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
		const uint16_t* __restrict__ nbrChunkMaxCountFF,
		const uint16_t* __restrict__ nbrChunkMaxCountFB,
		const uint16_t* __restrict__ nbrChunkMaxCountFR,
		const uint64_t* __restrict__ nbrChunkOffsetsFF,
		const uint64_t* __restrict__ nbrChunkOffsetsFB,
		const uint64_t* __restrict__ nbrChunkOffsetsFR,
		const uint32_t* __restrict__ nbrChunkBaseIdxFF,
		const uint32_t* __restrict__ nbrChunkBaseIdxFB,
		const uint32_t* __restrict__ nbrChunkBaseIdxFR,
		const uint32_t* __restrict__ nbrChunkBaseIdx2FF,
		const uint8_t* __restrict__ nbrChunkFormatFF,
		const uint8_t* __restrict__ nbrChunkFormatFB,
		const uint8_t* __restrict__ nbrChunkFormatFR,
		const uint32_t N_F,
		const uint32_t N_ownedF,
		const uint8_t* __restrict__ particleFlags,
		// destinations
		uint16_t* __restrict__ nbrListDelta16FF,
		uint16_t* __restrict__ nbrListDelta16FB,
		uint16_t* __restrict__ nbrListDelta16FR,
		uint32_t* __restrict__ nbrListAbs32FF,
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
		const uint64_t baseFF = nbrChunkOffsetsFF[chunk];
		const uint64_t baseFB = nbrChunkOffsetsFB[chunk];
		const uint64_t baseFR = nbrChunkOffsetsFR[chunk];
		const uint32_t pitchFF = static_cast<uint32_t>(nbrChunkMaxCountFF[chunk]);
		const uint32_t pitchFB = static_cast<uint32_t>(nbrChunkMaxCountFB[chunk]);
		const uint32_t pitchFR = static_cast<uint32_t>(nbrChunkMaxCountFR[chunk]);
		const uint32_t baseIdxFF = nbrChunkBaseIdxFF[chunk];
		const uint32_t baseIdxFB = nbrChunkBaseIdxFB[chunk];
		const uint32_t baseIdxFR = nbrChunkBaseIdxFR[chunk];
		const uint8_t formatFF = nbrChunkFormatFF[chunk];
		const uint8_t formatFB = nbrChunkFormatFB[chunk];
		const uint8_t formatFR = nbrChunkFormatFR[chunk];
		const uint32_t baseIdx2FF = (formatFF == static_cast<uint8_t>(NbrChunkFormat::Delta16x2))
			? nbrChunkBaseIdx2FF[chunk] : 0u;
		// FB and FR chunks never split, their second base index sits 0x8000 above the first
		const uint32_t baseIdx2FB = baseIdxFB + 0x8000u;
		const uint32_t baseIdx2FR = baseIdxFR + 0x8000u;
		uint32_t wrFF = 0;
		uint32_t wrFB = 0;
		uint32_t wrFR = 0;
		uint64_t rowGroupFF = 0;
		uint64_t rowGroupFB = 0;
		uint64_t rowGroupFR = 0;

		// store all particles j in the cached neighboring grid cells
		for (uint32_t s = 0; s < N_queryCellSlots; s++)
		{
			const uint32_t cellAny = queryCellRefAnyByCellF[querySlotBase + s];
			if (cellAny == Sim::EMPTY_32) { continue; }

			// particle ranges of the neighbor cell, an absent species has an empty range
			const CellRangeByAny cellRange = cellRangeByAny[cellAny];

			// FF fill neighbor list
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
						baseFF, pitchFF, lane, wrFF, rowGroupFF, j,
						baseIdxFF, baseIdx2FF, formatFF,
						nbrListDelta16FF, nbrListAbs32FF,
						overflowFlag);
				}
			}

			// FB fill neighbor list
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
						baseFB, pitchFB, lane, wrFB, rowGroupFB, j,
						baseIdxFB, baseIdx2FB, formatFB,
						nbrListDelta16FB, nbrListAbs32FB,
						overflowFlag);
				}
			}
		}

		// store the last fluid and boundary neighbors of the lists
		StoreOpenRowGroup_CompressedSell32(
			baseFF, lane, wrFF, rowGroupFF, formatFF, nbrListDelta16FF, nbrListAbs32FF);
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
							baseIdxFR, baseIdx2FR, formatFR,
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
		// rigid source chunks never split, their second base index sits 0x8000 above the first
		const uint32_t baseIdx2RF = baseIdxRF + 0x8000u;
		const uint32_t baseIdx2RB = baseIdxRB + 0x8000u;
		const uint32_t baseIdx2RR = baseIdxRR + 0x8000u;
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
						baseIdxRF, baseIdx2RF, formatRF,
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
						baseIdxRB, baseIdx2RB, formatRB,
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
						baseIdxRR, baseIdx2RR, formatRR,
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

	void Launch_CellLinkedList_Compact_Query_Count(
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
		uint16_t* nbrCountFF,
		uint16_t* nbrCountFB,
		uint16_t* nbrCountFR,
		uint16_t* nbrChunkMaxCountFF,
		uint16_t* nbrChunkMaxCountFB,
		uint16_t* nbrChunkMaxCountFR,
		uint32_t* nbrChunkBaseIdxFF,
		uint32_t* nbrChunkBaseIdxFB,
		uint32_t* nbrChunkBaseIdxFR,
		uint32_t* nbrChunkBaseIdx2FF,
		uint8_t* nbrChunkFormatFF,
		uint8_t* nbrChunkFormatFB,
		uint8_t* nbrChunkFormatFR)
	{
		(void)N_B;
		(void)N_R;

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_CellLinkedList_Compact_Query_Count<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR,
			cellRangeByAny,
			compactCellIdxByParticleF,
			queryCellRefAnyByCellF, N_queryCellSlots,
			cellRangeRByAny,
			N_F, N_ownedF, particleFlags,
			nbrCountFF, nbrCountFB, nbrCountFR,
			nbrChunkMaxCountFF, nbrChunkMaxCountFB, nbrChunkMaxCountFR,
			nbrChunkBaseIdxFF, nbrChunkBaseIdxFB, nbrChunkBaseIdxFR,
			nbrChunkBaseIdx2FF,
			nbrChunkFormatFF, nbrChunkFormatFB, nbrChunkFormatFR);

		GPU::CheckLastKernel("K_CellLinkedList_Compact_Query_Count()");
	}

	void Launch_CellLinkedList_Compact_Query_Fill(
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
		const uint16_t* nbrChunkMaxCountFF,
		const uint16_t* nbrChunkMaxCountFB,
		const uint16_t* nbrChunkMaxCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		// destinations
		uint16_t* nbrListDelta16FF,
		uint16_t* nbrListDelta16FB,
		uint16_t* nbrListDelta16FR,
		uint32_t* nbrListAbs32FF,
		uint32_t* nbrListAbs32FB,
		uint32_t* nbrListAbs32FR,
		uint32_t* overflowFlag)
	{
		(void)N_B;
		(void)N_R;

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_CellLinkedList_Compact_Query_Fill<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosB, yPosB, zPosB, xPosR, yPosR, zPosR,
			cellRangeByAny,
			compactCellIdxByParticleF,
			queryCellRefAnyByCellF, N_queryCellSlots,
			cellRangeRByAny,
			nbrChunkMaxCountFF, nbrChunkMaxCountFB, nbrChunkMaxCountFR,
			nbrChunkOffsetsFF, nbrChunkOffsetsFB, nbrChunkOffsetsFR,
			nbrChunkBaseIdxFF, nbrChunkBaseIdxFB, nbrChunkBaseIdxFR,
			nbrChunkBaseIdx2FF,
			nbrChunkFormatFF, nbrChunkFormatFB, nbrChunkFormatFR,
			N_F, N_ownedF, particleFlags,
			nbrListDelta16FF, nbrListDelta16FB, nbrListDelta16FR,
			nbrListAbs32FF, nbrListAbs32FB, nbrListAbs32FR,
			overflowFlag);

		GPU::CheckLastKernel("K_CellLinkedList_Compact_Query_Fill()");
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
