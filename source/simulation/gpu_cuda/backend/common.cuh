// common.cuh
#pragma once

// external
#include <cstdint>
#include <cuda_runtime.h>



namespace GPU
{
	static constexpr uint32_t N_CHUNK_WIDTH = 32u;

	// chunks holding the given number of particles
	__host__ __device__ inline uint32_t ChunkNumTotal(const uint32_t N) noexcept
	{
		return (N == 0u) ? 0u : ((N - 1u) / N_CHUNK_WIDTH) + 1u;
	}

	// threads per block for kernels without a tuned block size
	static constexpr uint32_t N_DEFAULT_BLOCK_SIZE = 256u;

	// chunks per thread block of the neighbor query
	static constexpr uint32_t N_QUERY_BLOCK_CHUNKS = 2u;

	// shared memory limits of one chunk in the neighbor query, chunks above them stream their candidates
	static constexpr uint32_t N_MAX_CHUNK_CELLS = 128u;
	static constexpr uint32_t N_MAX_CHUNK_CELL_PARTICLES = 512u;
	static constexpr uint32_t N_MAX_CHUNK_CANDIDATES = 768u;
	static constexpr uint32_t N_MAX_CHUNK_NBRS = 320u;

	enum class NbrChunkFormat : uint8_t
	{
		Delta16 = 0u, // 15-bit offsets from one of two base indices, selected by the top bit
		Abs32 = 1u
	};

	// distinct neighbors shared by the 32 particles of a chunk, stored in blocks of 32 neighbors
	// (one mask per lane marks the neighbors its particle needs, the 32 neighbor indices follow the masks)
	struct alignas(16) NbrChunk
	{
		uint32_t base = 0u; // first list entry of the chunk, in units of 32 entries
		uint32_t baseIdx = 0u;
		uint32_t baseIdx2 = 0u;
		uint16_t N_blocks = 0u;
		uint8_t format = static_cast<uint8_t>(NbrChunkFormat::Abs32);

		__host__ __device__ bool IsDelta16() const
		{
			return format == static_cast<uint8_t>(NbrChunkFormat::Delta16);
		}

		// list entries of a block, 32-bit neighbor masks included
		__host__ __device__ uint32_t BlockEntryNum() const
		{
			return IsDelta16() ? 3u * N_CHUNK_WIDTH : 2u * N_CHUNK_WIDTH;
		}

		__host__ __device__ uint64_t BlockBase(const uint32_t block) const
		{
			return static_cast<uint64_t>(base) * N_CHUNK_WIDTH + static_cast<uint64_t>(block) * BlockEntryNum();
		}

		__host__ __device__ uint32_t NbrMask(
			const uint32_t block, const uint32_t lane,
			const uint16_t* nbrListDelta16, const uint32_t* nbrListAbs32) const
		{
			return IsDelta16()
				? reinterpret_cast<const uint32_t*>(nbrListDelta16 + BlockBase(block))[lane]
				: nbrListAbs32[BlockBase(block) + lane];
		}

		__host__ __device__ uint32_t NbrIdx(
			const uint32_t block, const uint32_t entry,
			const uint16_t* nbrListDelta16, const uint32_t* nbrListAbs32) const
		{
			if (IsDelta16())
			{
				const uint32_t delta = nbrListDelta16[BlockBase(block) + 2u * N_CHUNK_WIDTH + entry];
				return ((delta & 0x8000u) ? baseIdx2 : baseIdx) + (delta & 0x7fffu);
			}
			return nbrListAbs32[BlockBase(block) + N_CHUNK_WIDTH + entry];
		}
	};
	static_assert(sizeof(NbrChunk) == 16u,
		"Neighbor chunks must stay one vectorized load wide.");

	// neighbor lists of the particles of one species with neighbors of another one
	enum class NbrList : uint8_t
	{
		FF = 0u,
		FB = 1u,
		FR = 2u,
		RF = 3u,
		RB = 4u,
		RR = 5u
	};
	static constexpr uint32_t N_NBR_LISTS = 6u;

	// half-open particle index range of one occupied cell
	struct alignas(8) CellRange
	{
		uint32_t begin = 0;
		uint32_t end = 0;
	};

	// fluid/boundary particle index ranges of one merged non-empty cell
	// (a particle class absent from the cell is encoded as begin == end)
	struct alignas(16) CellRangeByAny
	{
		CellRange rangeF = {};
		CellRange rangeB = {};
	};
	static_assert(sizeof(CellRangeByAny) == 16u,
		"Merged cell ranges must stay one vectorized load wide.");

	#if defined(__CUDACC__)
	// runs func(j) for the neighbors of one lane, without the other lanes of the chunk
	template <typename F>
	__device__ __forceinline__
	void ComputeForEachNeighbor_Lane(
		const NbrChunk nbrChunk,
		const uint32_t lane,
		const uint16_t* __restrict__ nbrListDelta16,
		const uint32_t* __restrict__ nbrListAbs32,
		F&& func)
	{
		// (a list without neighbors can have no storage to point into)
		if (nbrChunk.N_blocks == 0u) { return; }

		if (nbrChunk.IsDelta16())
		{
			const uint16_t* blockNbrs = nbrListDelta16 + nbrChunk.BlockBase(0u) + 2u * N_CHUNK_WIDTH;
			for (uint32_t block = 0; block < nbrChunk.N_blocks; block++, blockNbrs += 3u * N_CHUNK_WIDTH)
			{
				uint32_t mask = reinterpret_cast<const uint32_t*>(blockNbrs - 2u * N_CHUNK_WIDTH)[lane];
				while (mask != 0u)
				{
					const uint32_t entry = 31u - static_cast<uint32_t>(__clz(mask));
					mask ^= 1u << entry;
					const uint32_t delta = blockNbrs[entry];
					func(((delta & 0x8000u) ? nbrChunk.baseIdx2 : nbrChunk.baseIdx) + (delta & 0x7fffu));
				}
			}
		}
		else
		{
			const uint32_t* blockNbrs = nbrListAbs32 + nbrChunk.BlockBase(0u) + N_CHUNK_WIDTH;
			for (uint32_t block = 0; block < nbrChunk.N_blocks; block++, blockNbrs += 2u * N_CHUNK_WIDTH)
			{
				uint32_t mask = (blockNbrs - N_CHUNK_WIDTH)[lane];
				while (mask != 0u)
				{
					const uint32_t entry = 31u - static_cast<uint32_t>(__clz(mask));
					mask ^= 1u << entry;
					func(blockNbrs[entry]);
				}
			}
		}
	}

	// runs func(fields of a neighbor, whether the lane needs it) for the neighbors of a chunk
	// (each lane loads one neighbor of a block for the lanes that need it, all 32 have to take part)
	template <uint32_t N_fields, typename F>
	__device__ __forceinline__
	void ComputeForEachNeighbor_Blocks(
		const NbrChunk nbrChunk,
		const uint32_t lane,
		const uint16_t* __restrict__ nbrListDelta16,
		const uint32_t* __restrict__ nbrListAbs32,
		const float* const (&fields)[N_fields],
		F&& func)
	{
		for (uint32_t block = 0; block < nbrChunk.N_blocks; block++)
		{
			uint32_t mask = nbrChunk.NbrMask(block, lane, nbrListDelta16, nbrListAbs32);
			const uint32_t j = nbrChunk.NbrIdx(block, lane, nbrListDelta16, nbrListAbs32);
			float loaded[N_fields];
			for (uint32_t f = 0; f < N_fields; f++) { loaded[f] = fields[f][j]; }

			// lanes without neighbors left repeat the exchange until all are done
			while (__any_sync(0xffffffffu, mask != 0u))
			{
				const bool isNbr = mask != 0u;
				// (shuffles only use the low 5 bits of src, which is 0xffffffff for an empty mask)
				const uint32_t src = 31u - static_cast<uint32_t>(__clz(mask));
				mask &= ~(1u << (src % N_CHUNK_WIDTH));

				float nbr[N_fields];
				for (uint32_t f = 0; f < N_fields; f++) { nbr[f] = __shfl_sync(0xffffffffu, loaded[f], src); }
				func(nbr, isNbr);
			}
		}
	}
	#endif

} // namespace GPU
