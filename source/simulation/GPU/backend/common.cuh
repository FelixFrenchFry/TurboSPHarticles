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

} // namespace GPU
