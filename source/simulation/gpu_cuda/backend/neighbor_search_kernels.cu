// neighbor_search_kernels.cu

// external
#include <cfloat>
#include <cstring>
#include <cuda_runtime.h>
#include <cmath>

// internal
#include "source/base/enum_hub.h"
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
		"Neighbor query candidates store the cell slot and the particle in the cell in 16 bits.");
	static_assert(2u * N_MAX_CHUNK_NBRS <= N_MAX_CHUNK_CANDIDATES,
		"Neighbor query block entries are stored behind the distinct neighbors in the candidate list.");

	// shared memory of one chunk in the neighbor query
	struct ChunkQueryScratch
	{
		uint32_t cellAnysBR[N_MAX_CHUNK_CELLS]; // stencil cells of all lanes with boundary or rigid particles
		uint32_t cellBegins[N_MAX_CHUNK_CELLS]; // stencil cells of all lanes with particles of the neighbor species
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

	// particle of one lane of the chunk in the neighbor query
	struct ChunkQueryLane
	{
		uint32_t lane;
		bool hasNeighborList;
		uint32_t compactCellIdx;
		uint32_t bodyId; // (only set for rigid particles)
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

	static_assert(N_CHUNK_WIDTH == 32u,
		"Neighbor queries and solver kernels assume one chunk per warp.");

	// smallest value of each group of N_lanes lanes, all lanes of the warp have to take part
	template <typename T>
	__device__ __forceinline__
	T WarpMin(T value, const uint32_t N_lanes = N_CHUNK_WIDTH)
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
	T WarpMax(T value, const uint32_t N_lanes = N_CHUNK_WIDTH)
	{
		for (uint32_t offset = N_lanes / 2u; offset != 0u; offset >>= 1u)
		{
			const T other = __shfl_xor_sync(0xffffffffu, value, offset);
			value = (other > value) ? other : value;
		}
		return value;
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

	// whether particle i gets neighbor lists, owned particles always do, others only when flagged
	__device__ __forceinline__
	bool HasNeighborList(const uint32_t i, const uint32_t N_ownedI, const uint8_t* particleFlags)
	{
		return i < N_ownedI || (particleFlags != nullptr && particleFlags[i] != 0u);
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ neighbor query kernels ] -----------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	// particle range of one species in a merged cell
	template <Base::ParticleType TYPE_J>
	__device__ __forceinline__
	CellRange CellRangeOfType(
		const uint32_t cellAny,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const CellRange* __restrict__ cellRangeRByAny)
	{
		if constexpr (TYPE_J == Base::ParticleType::Fluid) { return cellRangeByAny[cellAny].rangeF; }
		else if constexpr (TYPE_J == Base::ParticleType::Boundary) { return cellRangeByAny[cellAny].rangeB; }
		else { return cellRangeRByAny[cellAny]; }
	}

	// runs func(merged cell index or empty) for the occupied stencil cells of the chunk, one cell per lane
	// (cells in the stencils of several lanes are only passed once)
	template <typename F>
	__device__ __forceinline__
	void ForEachStencilCellRow(
		const ChunkQueryLane& own,
		const uint32_t* __restrict__ queryCellRefAnyByCellI,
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
			const uint32_t cI_src = __shfl_sync(0xffffffffu, own.compactCellIdx, src);
			const int cx = __shfl_sync(0xffffffffu, own.cx, src);
			const int cy = __shfl_sync(0xffffffffu, own.cy, src);
			const int cz = __shfl_sync(0xffffffffu, own.cz, src);

			for (uint32_t firstSlot = 0; firstSlot < N_queryCellSlots; firstSlot += N_CHUNK_WIDTH)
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

				func(isNew
					? queryCellRefAnyByCellI[static_cast<uint64_t>(cI_src) * N_queryCellSlots + s]
					: Sim::EMPTY_32);
			}
		}
	}

	// lists the distinct neighbors of the chunk with their lanes in shared memory
	// (returns their number, or above N_MAX_CHUNK_NBRS if the chunk exceeds a shared memory limit)
	template <Base::ParticleType TYPE_J, bool EXCLUDE_OWN_BODY>
	__device__ __forceinline__
	uint32_t ListChunkNeighbors(
		const ChunkQueryLane& own,
		const NbrQueryList& list,
		const uint32_t* __restrict__ bodyIdR,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const CellRange* __restrict__ cellRangeRByAny,
		const uint32_t N_cellsF,
		const uint32_t N_cellsBR,
		ChunkQueryScratch& scratch)
	{
		constexpr uint32_t EXCEEDS_LIMIT = N_MAX_CHUNK_NBRS + 1u;
		const uint32_t lane = own.lane;
		const uint32_t lowerLanes = (1u << lane) - 1u;

		// collect the stencil cells, the fluid ranges are stored already
		uint32_t N_cells = N_cellsF;
		if constexpr (TYPE_J != Base::ParticleType::Fluid)
		{
			if (N_cellsBR > N_MAX_CHUNK_CELLS) { return EXCEEDS_LIMIT; }

			N_cells = 0;
			for (uint32_t firstCell = 0; firstCell < N_cellsBR; firstCell += N_CHUNK_WIDTH)
			{
				CellRange cellRangeJ{};
				if (firstCell + lane < N_cellsBR)
				{
					cellRangeJ = CellRangeOfType<TYPE_J>(
						scratch.cellAnysBR[firstCell + lane], cellRangeByAny, cellRangeRByAny);
				}
				const bool isOccupied = cellRangeJ.begin < cellRangeJ.end;
				const uint32_t occupied = __ballot_sync(0xffffffffu, isOccupied);
				if (isOccupied)
				{
					const uint32_t c = N_cells + static_cast<uint32_t>(__popc(occupied & lowerLanes));
					scratch.cellBegins[c] = cellRangeJ.begin;
					scratch.cellSizes[c] = cellRangeJ.end - cellRangeJ.begin;
				}
				N_cells += static_cast<uint32_t>(__popc(occupied));
			}
		}
		if (N_cells == 0u) { return 0u; }
		if (N_cells > N_MAX_CHUNK_CELLS) { return EXCEEDS_LIMIT; }
		__syncwarp();

		// chunks with a single rigid body leave out its particles up front
		uint32_t chunkBodyId = 0u;
		bool skipChunkBody = false;
		if constexpr (EXCLUDE_OWN_BODY)
		{
			chunkBodyId = __shfl_sync(0xffffffffu, own.bodyId, 0u);
			skipChunkBody = __all_sync(0xffffffffu, own.bodyId == chunkBodyId);
		}

		// write out the particles of the cells, one cell per lane
		uint32_t N_candidates = 0;
		for (uint32_t firstCell = 0; firstCell < N_cells; firstCell += N_CHUNK_WIDTH)
		{
			const uint32_t c = firstCell + lane;
			const uint32_t N_particles = (c < N_cells) ? scratch.cellSizes[c] : 0u;
			if (__any_sync(0xffffffffu, N_particles > N_MAX_CHUNK_CELL_PARTICLES)) { return EXCEEDS_LIMIT; }

			uint32_t N_cellCandidates = N_particles;
			if (skipChunkBody)
			{
				N_cellCandidates = 0;
				for (uint32_t k = 0; k < N_particles; k++)
				{
					if (bodyIdR[scratch.cellBegins[c] + k] != chunkBodyId) { N_cellCandidates++; }
				}
			}

			uint32_t rowEnd = N_cellCandidates;
			for (uint32_t offset = 1u; offset < N_CHUNK_WIDTH; offset <<= 1u)
			{
				const uint32_t lowerEnd = __shfl_up_sync(0xffffffffu, rowEnd, offset);
				if (lane >= offset) { rowEnd += lowerEnd; }
			}

			uint32_t candidate = N_candidates + rowEnd - N_cellCandidates;
			N_candidates += __shfl_sync(0xffffffffu, rowEnd, N_CHUNK_WIDTH - 1u);
			if (N_candidates > N_MAX_CHUNK_CANDIDATES) { return EXCEEDS_LIMIT; }
			for (uint32_t k = 0; k < N_particles; k++)
			{
				if (skipChunkBody && bodyIdR[scratch.cellBegins[c] + k] == chunkBodyId) { continue; }
				scratch.candidates[candidate++] = static_cast<uint16_t>(c * N_MAX_CHUNK_CELL_PARTICLES + k);
			}
		}
		__syncwarp();

		// bounding boxes of the lower and upper 16 lanes, the own half first
		const uint32_t half = N_CHUNK_WIDTH / 2u;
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
		for (uint32_t firstCandidate = 0; firstCandidate < N_candidates; firstCandidate += N_CHUNK_WIDTH)
		{
			const bool isCandidate = firstCandidate + lane < N_candidates;
			const uint32_t candidate = scratch.candidates[isCandidate ? firstCandidate + lane : 0u];
			const uint32_t j = scratch.ParticleIdx(candidate);
			const float xj = list.xPosJ[j];
			const float yj = list.yPosJ[j];
			const float zj = list.zPosJ[j];
			const uint32_t bodyIdj = EXCLUDE_OWN_BODY ? bodyIdR[j] : 0u;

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
				const bool isOwnBody = EXCLUDE_OWN_BODY && __shfl_sync(0xffffffffu, bodyIdj, src) == own.bodyId;
				const uint32_t hitLanes = __ballot_sync(
					0xffffffffu, own.hasNeighborList && !isOwnBody && distSqu <= c_ns.kernelRadiusSqu);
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
	uint8_t ChooseChunkFormat(
		const uint32_t lane, const uint32_t N_distinct, const ChunkQueryScratch& scratch,
		uint32_t& baseIdx, uint32_t& baseIdx2)
	{
		// all neighbors within 15-bit reach of the lowest one form the first group
		uint32_t minRef = 0xffffffffu;
		uint32_t maxRef = 0u;
		for (uint32_t n = lane; n < N_distinct; n += N_CHUNK_WIDTH)
		{
			const uint32_t j = scratch.ParticleIdx(scratch.candidates[n]);
			minRef = (j < minRef) ? j : minRef;
			maxRef = (j > maxRef) ? j : maxRef;
		}
		baseIdx = WarpMin(minRef);
		maxRef = WarpMax(maxRef);

		// the rest form the second group, which needs to be within 15-bit reach of its own lowest one
		uint32_t minRef2 = 0xffffffffu;
		for (uint32_t n = lane; n < N_distinct; n += N_CHUNK_WIDTH)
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
		// a single block takes them in order
		if (N_blocks == 1u)
		{
			scratch.BlockNbr(lane) = static_cast<uint16_t>((lane < N_distinct) ? lane : N_distinct);
			__syncwarp();
			return;
		}

		// lane b works on block b, neighbors per lane in that block are counted in bit planes up to 7
		const bool isBlock = lane < N_blocks;
		uint32_t countBit0 = 0, countBit1 = 0, countBit2 = 0;
		const auto Cost = [&](const uint32_t laneMask)
		{
			return __popc(countBit0 & laneMask) + 2 * __popc(countBit1 & laneMask) + 4 * __popc(countBit2 & laneMask);
		};

		for (uint32_t round = 0; round < N_CHUNK_WIDTH; round++)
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
			const uint32_t carry2 = countBit2 & carry1;
			countBit0 = (countBit0 ^ laneMask) | carry2;
			countBit1 = (countBit1 ^ carry0) | carry2;
			countBit2 |= carry1;

			// unused entries store N_distinct, which only a full set of blocks cannot represent
			if (isBlock)
			{
				scratch.BlockNbr(lane * N_CHUNK_WIDTH + round) = static_cast<uint16_t>((n < N_distinct) ? n : N_distinct);
			}
		}
		__syncwarp();
	}

	// turns the lane masks of 32 neighbors into the neighbor masks of 32 lanes, a 32x32 bit transpose
	__device__ __forceinline__
	uint32_t TransposeLaneMasks(uint32_t mask, const uint32_t lane)
	{
		uint32_t keep = 0x0000ffffu;
		for (uint32_t offset = N_CHUNK_WIDTH / 2u; offset != 0u; offset >>= 1u, keep ^= keep << offset)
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
	template <Base::ParticleType TYPE_J, bool EXCLUDE_OWN_BODY, typename F>
	__device__ __forceinline__
	void ForEachChunkNeighbor_Streamed(
		const ChunkQueryLane& own,
		const NbrQueryList& list,
		const uint32_t* __restrict__ bodyIdR,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const CellRange* __restrict__ cellRangeRByAny,
		const uint32_t* __restrict__ queryCellRefAnyByCellI,
		const uint32_t N_queryCellSlots,
		F&& func)
	{
		ForEachStencilCellRow(own, queryCellRefAnyByCellI, N_queryCellSlots,
			[&](const uint32_t cellAny)
			{
				CellRange cellRangeJ{};
				if (cellAny != Sim::EMPTY_32)
				{
					cellRangeJ = CellRangeOfType<TYPE_J>(cellAny, cellRangeByAny, cellRangeRByAny);
				}
				for (uint32_t openCells = __ballot_sync(0xffffffffu, cellRangeJ.begin < cellRangeJ.end);
					openCells != 0u; openCells &= openCells - 1u)
				{
					const uint32_t cellLane = static_cast<uint32_t>(__ffs(openCells) - 1);
					const uint32_t begin = __shfl_sync(0xffffffffu, cellRangeJ.begin, cellLane);
					const uint32_t end = __shfl_sync(0xffffffffu, cellRangeJ.end, cellLane);
					for (uint32_t j = begin; j < end; j++)
					{
						const float dx = own.x - list.xPosJ[j];
						const float dy = own.y - list.yPosJ[j];
						const float dz = own.z - list.zPosJ[j];
						const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
						const bool isOwnBody = EXCLUDE_OWN_BODY && bodyIdR[j] == own.bodyId;
						const bool isNbr = own.hasNeighborList && !isOwnBody && distSqu <= c_ns.kernelRadiusSqu;
						if (__any_sync(0xffffffffu, isNbr)) { func(j, isNbr); }
					}
				}
			});
	}

	// builds the neighbor blocks of the chunk for one neighbor species
	// (space is handed out in order of arrival, lists beyond the capacity are only counted)
	template <Base::ParticleType TYPE_J, bool EXCLUDE_OWN_BODY>
	__device__ __forceinline__
	void BuildChunkNeighborBlocks(
		const ChunkQueryLane& own,
		const NbrQueryList& list,
		const uint32_t* __restrict__ bodyIdR,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const CellRange* __restrict__ cellRangeRByAny,
		const uint32_t* __restrict__ queryCellRefAnyByCellI,
		const uint32_t N_queryCellSlots,
		const uint32_t i,
		const uint32_t N_I,
		const uint32_t N_cellsF,
		const uint32_t N_cellsBR,
		ChunkQueryScratch& scratch)
	{
		if (!list.isActive) { return; }

		const uint32_t chunk = i / N_CHUNK_WIDTH;
		const uint32_t lane = own.lane;

		uint32_t N_distinct = ListChunkNeighbors<TYPE_J, EXCLUDE_OWN_BODY>(
			own, list, bodyIdR, cellRangeByAny, cellRangeRByAny, N_cellsF, N_cellsBR, scratch);
		if (N_distinct == 0u)
		{
			if (lane == 0u) { list.nbrChunks[chunk] = NbrChunk{}; }
			if (i < N_I) { list.nbrCount[i] = 0u; }
			return;
		}
		const bool isStreamed = N_distinct > N_MAX_CHUNK_NBRS;

		NbrChunk nbrChunk{};
		if (isStreamed)
		{
			N_distinct = 0u;
			ForEachChunkNeighbor_Streamed<TYPE_J, EXCLUDE_OWN_BODY>(
				own, list, bodyIdR, cellRangeByAny, cellRangeRByAny, queryCellRefAnyByCellI, N_queryCellSlots,
				[&](const uint32_t, const bool) { N_distinct++; });
		}
		else { nbrChunk.format = ChooseChunkFormat(lane, N_distinct, scratch, nbrChunk.baseIdx, nbrChunk.baseIdx2); }

		// reserve space for the blocks
		const uint32_t N_blocks = (N_distinct + N_CHUNK_WIDTH - 1u) / N_CHUNK_WIDTH;
		nbrChunk.N_blocks = static_cast<uint16_t>(N_blocks);
		const uint64_t N_entries = static_cast<uint64_t>(N_blocks) * nbrChunk.BlockEntryNum();
		if (lane == 0u)
		{
			nbrChunk.base = static_cast<uint32_t>(atomicAdd(
				reinterpret_cast<unsigned long long*>(&list.listEntries[nbrChunk.format]),
				static_cast<unsigned long long>(N_entries)) / N_CHUNK_WIDTH);
			list.nbrChunks[chunk] = nbrChunk;
		}
		nbrChunk.base = __shfl_sync(0xffffffffu, nbrChunk.base, 0u);
		const bool isDelta16 = nbrChunk.IsDelta16();
		const bool hasSpace =
			nbrChunk.BlockBase(0u) + N_entries <= (isDelta16 ? list.capacityDelta16 : list.capacityAbs32);

		uint32_t cnt = 0;
		const auto StoreNbrMask = [&](const uint32_t block, const uint32_t mask)
		{
			cnt += static_cast<uint32_t>(__popc(mask));
			if (!hasSpace) { return; }

			const uint64_t blockBase = nbrChunk.BlockBase(block);
			if (isDelta16) { reinterpret_cast<uint32_t*>(list.nbrListDelta16 + blockBase)[lane] = mask; }
			else { list.nbrListAbs32[blockBase + lane] = mask; }
		};
		const auto StoreNbrIdx = [&](const uint32_t block, const uint32_t entry, const uint32_t j)
		{
			if (!hasSpace) { return; }

			const uint64_t blockBase = nbrChunk.BlockBase(block);
			if (isDelta16)
			{
				// neighbors outside the first group set the top bit and use the second base index
				const bool isFirstGroup = (j - nbrChunk.baseIdx <= 0x7fffu);
				list.nbrListDelta16[blockBase + 2u * N_CHUNK_WIDTH + entry] = isFirstGroup
					? static_cast<uint16_t>(j - nbrChunk.baseIdx)
					: static_cast<uint16_t>(0x8000u | (j - nbrChunk.baseIdx2));
			}
			else { list.nbrListAbs32[blockBase + N_CHUNK_WIDTH + entry] = j; }
		};

		// (unused entries hold a valid index too, the solver kernels load every entry of a block)
		if (isStreamed)
		{
			for (uint32_t block = 0; block < N_blocks; block++)
			{
				StoreNbrIdx(block, lane, 0u);
				StoreNbrMask(block, 0u);
			}

			// successive neighbors go to different blocks, each lane adds them to its own masks
			uint32_t n = 0u;
			ForEachChunkNeighbor_Streamed<TYPE_J, EXCLUDE_OWN_BODY>(
				own, list, bodyIdR, cellRangeByAny, cellRangeRByAny, queryCellRefAnyByCellI, N_queryCellSlots,
				[&](const uint32_t j, const bool isNbr)
				{
					const uint32_t block = n % N_blocks;
					const uint32_t entry = n / N_blocks;
					if (lane == entry) { StoreNbrIdx(block, entry, j); }
					if (isNbr)
					{
						cnt++;
						if (hasSpace) { list.nbrListAbs32[nbrChunk.BlockBase(block) + lane] |= 1u << entry; }
					}
					n++;
				});
		}
		else
		{
			DistributeNeighborsOverBlocks(lane, N_distinct, N_blocks, scratch);
			for (uint32_t block = 0; block < N_blocks; block++)
			{
				const uint32_t n = scratch.BlockNbr(block * N_CHUNK_WIDTH + lane);
				const bool isUsed = n < N_distinct;
				StoreNbrIdx(block, lane, scratch.ParticleIdx(scratch.candidates[isUsed ? n : 0u]));
				StoreNbrMask(block, TransposeLaneMasks(isUsed ? scratch.distinctLaneMasks[n] : 0u, lane));
			}
			__syncwarp();
		}

		if (i < N_I) { list.nbrCount[i] = static_cast<uint16_t>(cnt); }
	}

	// builds the F, B and R neighbor lists of one chunk of fluid or rigid particles per warp
	template <bool IS_RIGID_I>
	__global__
	void K_CellLinkedList_Compact_Query(
		const float* __restrict__ xPosI,
		const float* __restrict__ yPosI,
		const float* __restrict__ zPosI,
		const uint32_t* __restrict__ bodyIdR,
		const CellRangeByAny* __restrict__ cellRangeByAny,
		const CellRange* __restrict__ cellRangeRByAny,
		const uint32_t* __restrict__ compactCellIdxByParticleI,
		const uint32_t* __restrict__ queryCellRefAnyByCellI,
		const uint32_t N_queryCellSlots,
		const uint32_t N_I,
		const uint32_t N_ownedI,
		const uint8_t* __restrict__ particleFlags,
		// destinations
		const NbrQueryList listF,
		const NbrQueryList listB,
		const NbrQueryList listR)
	{
		__shared__ ChunkQueryScratch s_scratch[N_QUERY_BLOCK_CHUNKS];
		ChunkQueryScratch& scratch = s_scratch[threadIdx.x / N_CHUNK_WIDTH];

		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		const uint32_t lane = i % N_CHUNK_WIDTH;
		if (i - lane >= N_I) { return; }

		// lanes above N_I take part without a neighbor list
		const uint32_t iClamped = (i < N_I) ? i : N_I - 1u;
		ChunkQueryLane own;
		own.lane = lane;
		own.x = xPosI[iClamped];
		own.y = yPosI[iClamped];
		own.z = zPosI[iClamped];
		own.cx = FloorToInt(own.x * c_ns.cellSizeInv);
		own.cy = FloorToInt(own.y * c_ns.cellSizeInv);
		own.cz = FloorToInt(own.z * c_ns.cellSizeInv);
		own.compactCellIdx = compactCellIdxByParticleI[iClamped];
		own.bodyId = IS_RIGID_I ? bodyIdR[iClamped] : 0u;
		// (particles that left the domain query no cells, the frame cannot address them)
		own.hasNeighborList = i < N_I && HasNeighborList(i, N_ownedI, particleFlags) &&
			MapToCellId(own.cx, own.cy, own.cz) != Sim::CELL_ID_OUT_OF_FRAME;

		// collect the fluid ranges of the stencil cells, and the cells with boundary or rigid particles
		const uint32_t lowerLanes = (1u << lane) - 1u;
		uint32_t N_cellsF = 0;
		uint32_t N_cellsBR = 0;
		ForEachStencilCellRow(own, queryCellRefAnyByCellI, N_queryCellSlots,
			[&](const uint32_t cellAny)
			{
				CellRangeByAny cellRange{};
				CellRange cellRangeR{};
				if (cellAny != Sim::EMPTY_32)
				{
					cellRange = cellRangeByAny[cellAny];
					if (cellRangeRByAny != nullptr) { cellRangeR = cellRangeRByAny[cellAny]; }
				}

				const bool hasF = cellRange.rangeF.begin < cellRange.rangeF.end;
				const uint32_t occupiedF = __ballot_sync(0xffffffffu, hasF);
				const uint32_t cF = N_cellsF + static_cast<uint32_t>(__popc(occupiedF & lowerLanes));
				if (hasF && cF < N_MAX_CHUNK_CELLS)
				{
					scratch.cellBegins[cF] = cellRange.rangeF.begin;
					scratch.cellSizes[cF] = cellRange.rangeF.end - cellRange.rangeF.begin;
				}
				N_cellsF += static_cast<uint32_t>(__popc(occupiedF));

				const bool hasBR = cellRange.rangeB.begin < cellRange.rangeB.end || cellRangeR.begin < cellRangeR.end;
				const uint32_t occupiedBR = __ballot_sync(0xffffffffu, hasBR);
				const uint32_t cBR = N_cellsBR + static_cast<uint32_t>(__popc(occupiedBR & lowerLanes));
				if (hasBR && cBR < N_MAX_CHUNK_CELLS) { scratch.cellAnysBR[cBR] = cellAny; }
				N_cellsBR += static_cast<uint32_t>(__popc(occupiedBR));
			});
		__syncwarp();

		// (the fluid list comes first, the others overwrite its cell ranges)
		BuildChunkNeighborBlocks<Base::ParticleType::Fluid, false>(
			own, listF, bodyIdR, cellRangeByAny, cellRangeRByAny, queryCellRefAnyByCellI, N_queryCellSlots,
			i, N_I, N_cellsF, N_cellsBR, scratch);
		BuildChunkNeighborBlocks<Base::ParticleType::Boundary, false>(
			own, listB, bodyIdR, cellRangeByAny, cellRangeRByAny, queryCellRefAnyByCellI, N_queryCellSlots,
			i, N_I, N_cellsF, N_cellsBR, scratch);
		BuildChunkNeighborBlocks<Base::ParticleType::Rigid, IS_RIGID_I>(
			own, listR, bodyIdR, cellRangeByAny, cellRangeRByAny, queryCellRefAnyByCellI, N_queryCellSlots,
			i, N_I, N_cellsF, N_cellsBR, scratch);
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

	void Launch_CellLinkedList_Compact_Query(
		const float* xPosI, const float* yPosI, const float* zPosI,
		const uint32_t* bodyIdR,
		const CellRangeByAny* cellRangeByAny,
		const CellRange* cellRangeRByAny,
		const uint32_t* compactCellIdxByParticleI,
		const uint32_t* queryCellRefAnyByCellI,
		const uint32_t N_queryCellSlots,
		const uint32_t N_I, const uint32_t N_ownedI, const uint8_t* particleFlags,
		cudaStream_t stream,
		// destinations
		const NbrQueryList& listF, const NbrQueryList& listB, const NbrQueryList& listR)
	{
		const uint32_t N_BLOCK_SIZE = N_QUERY_BLOCK_CHUNKS * N_CHUNK_WIDTH;
		const uint32_t N_GRID_SIZE = (N_I + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		const auto launch = [&](const auto kernel)
		{
			kernel<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				xPosI, yPosI, zPosI, bodyIdR,
				cellRangeByAny, cellRangeRByAny,
				compactCellIdxByParticleI,
				queryCellRefAnyByCellI, N_queryCellSlots,
				N_I, N_ownedI, particleFlags,
				listF, listB, listR);
		};
		if (bodyIdR == nullptr) { launch(K_CellLinkedList_Compact_Query<false>); }
		else { launch(K_CellLinkedList_Compact_Query<true>); }

		GPU::CheckLastKernel("K_CellLinkedList_Compact_Query()");
	}

} // namespace GPU
