// common.cuh
#pragma once

// external
#include <cstdint>



namespace GPU
{
	static constexpr uint32_t N_SELL_WIDTH = 32u;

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
	struct alignas(8) ActiveCellRange
	{
		uint32_t begin = 0;
		uint32_t end = 0;
	};

	// fluid/boundary particle index ranges of one merged non-empty cell
	// (a particle class absent from the cell is encoded as begin == end)
	struct alignas(16) CellRangeByAny
	{
		ActiveCellRange fluid = {};
		ActiveCellRange boundary = {};
	};
	static_assert(sizeof(CellRangeByAny) == 16u,
		"Merged cell ranges must stay one vectorized load wide.");

} // namespace GPU
