// common.cuh
#pragma once

// external
#include <cstdint>
#include <cuda_runtime.h>



namespace GPU
{
	static constexpr uint32_t N_SELL_WIDTH = 32u;

	// SELL32 chunks holding the given number of fluid particles
	__host__ __device__ inline uint32_t SellChunkNumTotal(const uint32_t N_F) noexcept
	{
		return (N_F == 0u) ? 0u : ((N_F - 1u) / N_SELL_WIDTH) + 1u;
	}

	// rows of a lane stored next to each other in a SELL32 chunk
	static constexpr uint32_t N_SELL_ROW_GROUP_SIZE = 4u;

	// rows stored for a SELL32 chunk, its pitch rounded up to whole row groups
	__host__ __device__ inline uint32_t SellChunkStoredPitch(const uint32_t pitch) noexcept
	{
		return (pitch + N_SELL_ROW_GROUP_SIZE - 1u) / N_SELL_ROW_GROUP_SIZE * N_SELL_ROW_GROUP_SIZE;
	}

	// index of neighbor k of a lane inside its SELL32 chunk
	// (the first row group of every lane, lane after lane, then the second row group of every lane)
	__host__ __device__ inline uint64_t SellEntryIdx(const uint32_t k, const uint32_t lane) noexcept
	{
		return static_cast<uint64_t>(k / N_SELL_ROW_GROUP_SIZE) * (N_SELL_ROW_GROUP_SIZE * N_SELL_WIDTH)
			+ lane * N_SELL_ROW_GROUP_SIZE + k % N_SELL_ROW_GROUP_SIZE;
	}

	// threads per block for kernels without a tuned block size
	static constexpr uint32_t N_DEFAULT_BLOCK_SIZE = 256u;

	// (a single 16-bit window is a Delta16x2 chunk with the second base index 0x8000 above the first)
	enum class NbrChunkFormat : uint8_t
	{
		Delta16x2 = 0u, // 15-bit offsets from one of two base indices, the top bit selects the second
		Abs32 = 1u
	};

	// bit-mask written by chunked SELL32 neighbor-list safety checks
	static constexpr uint32_t NbrListError_FillOverflow = 1u << 0u;
	static constexpr uint32_t NbrListError_InvalidChunkFormat = 1u << 1u;
	static constexpr uint32_t NbrListError_DeltaRangeOverflow = 1u << 2u;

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

	static_assert(N_SELL_ROW_GROUP_SIZE == 4u,
		"Chunked SELL32 neighbor loop assumes four Delta16x2 rows or two Abs32 rows per 64-bit word.");

	template <typename F>
	__device__ __forceinline__
	void ComputeForEachNeighbor_SELL32(
		const uint64_t chunkBase,
		const uint32_t chunkBaseIdx,
		const uint32_t chunkBaseIdx2,
		const uint8_t chunkFormat,
		const uint32_t lane,
		const uint32_t count,
		const uint16_t* __restrict__ nbrListDelta16,
		const uint32_t* __restrict__ nbrListAbs32,
		F&& func)
	{
		// (a list without neighbors can have no storage to point into)
		if (count == 0u) { return; }

		if (chunkFormat == static_cast<uint8_t>(NbrChunkFormat::Delta16x2))
		{
			// one 64-bit word holds the four rows of a row group
			const uint64_t* const rowGroups =
				reinterpret_cast<const uint64_t*>(nbrListDelta16) + chunkBase / 4u + lane;
			uint64_t rowGroup = 0u;
			for (uint32_t k = 0; k < count; k++)
			{
				if (k % 4u == 0u) { rowGroup = rowGroups[static_cast<uint64_t>(k / 4u) * N_SELL_WIDTH]; }

				// the top bit selects the second base index
				const uint32_t delta = static_cast<uint32_t>(rowGroup) & 0xffffu;
				rowGroup >>= 16u;
				const uint32_t j = ((delta & 0x8000u) ? chunkBaseIdx2 : chunkBaseIdx) + (delta & 0x7fffu);
				func(j);
			}
		}
		else
		{
			// one 64-bit word holds two of the four rows of a row group
			const uint64_t* const rowPairs =
				reinterpret_cast<const uint64_t*>(nbrListAbs32) + chunkBase / 2u + lane * 2u;
			uint64_t rowPair = 0u;
			for (uint32_t k = 0; k < count; k++)
			{
				if (k % 2u == 0u)
				{
					rowPair = rowPairs[static_cast<uint64_t>(k / 4u) * (2u * N_SELL_WIDTH) + (k / 2u) % 2u];
				}

				const uint32_t j = static_cast<uint32_t>(rowPair);
				rowPair >>= 32u;
				func(j);
			}
		}
	}

} // namespace GPU
