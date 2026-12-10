#pragma once

// external
#include <algorithm>
#include <cstdint>
#include <vector>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>



namespace Dist
{
	// chunks per block of the chunk-bucket prefix, one worker takes a block in each pass
	inline constexpr uint32_t PREFIX_SCAN_CHUNKS_PER_BLOCK = 64;

	// prefixes each bucket over the chunks in two passes over blocks of chunk rows
	// (every pass walks the row-major counts contiguously)
	inline void PrefixCountsByChunkAndBucket_ParallelScan(
		const std::vector<uint32_t>& counts_ByChunkBucket,
		std::vector<uint32_t>& writeOffsets_ByChunkBucket,
		std::vector<uint32_t>& totals,
		const uint32_t N_chunks,
		const uint32_t N_buckets)
	{
		std::fill(totals.begin(), totals.begin() + N_buckets, uint32_t{ 0 });
		if (N_chunks == 0u || N_buckets == 0u) { return; }

		const uint32_t N_blocks = (N_chunks - 1u) / PREFIX_SCAN_CHUNKS_PER_BLOCK + 1u;
		std::vector<uint32_t> blockOffsets_ByBlockBucket(static_cast<uint64_t>(N_blocks) * N_buckets, 0u);

		// sum the counts of every block per bucket
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_blocks),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t blockIdx = range.begin(); blockIdx != range.end(); blockIdx++)
			{
				uint32_t* const blockSums =
					blockOffsets_ByBlockBucket.data() + static_cast<uint64_t>(blockIdx) * N_buckets;
				const uint32_t beginChunkIdx = blockIdx * PREFIX_SCAN_CHUNKS_PER_BLOCK;
				const uint32_t endChunkIdx = std::min(beginChunkIdx + PREFIX_SCAN_CHUNKS_PER_BLOCK, N_chunks);
				for (uint32_t chunkIdx = beginChunkIdx; chunkIdx != endChunkIdx; chunkIdx++)
				{
					const uint32_t* const chunkCounts =
						counts_ByChunkBucket.data() + static_cast<uint64_t>(chunkIdx) * N_buckets;
					for (uint32_t bucketIdx = 0; bucketIdx != N_buckets; bucketIdx++)
					{
						blockSums[bucketIdx] += chunkCounts[bucketIdx];
					}
				}
			}
		});

		// turn the block sums into exclusive block offsets, accumulating the bucket totals
		for (uint32_t blockIdx = 0; blockIdx != N_blocks; blockIdx++)
		{
			uint32_t* const blockOffsets =
				blockOffsets_ByBlockBucket.data() + static_cast<uint64_t>(blockIdx) * N_buckets;
			for (uint32_t bucketIdx = 0; bucketIdx != N_buckets; bucketIdx++)
			{
				const uint32_t blockSum = blockOffsets[bucketIdx];
				blockOffsets[bucketIdx] = totals[bucketIdx];
				totals[bucketIdx] += blockSum;
			}
		}

		// write the chunk offsets of every block, starting from its block offsets
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_blocks),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t blockIdx = range.begin(); blockIdx != range.end(); blockIdx++)
			{
				uint32_t* const runningOffsets =
					blockOffsets_ByBlockBucket.data() + static_cast<uint64_t>(blockIdx) * N_buckets;
				const uint32_t beginChunkIdx = blockIdx * PREFIX_SCAN_CHUNKS_PER_BLOCK;
				const uint32_t endChunkIdx = std::min(beginChunkIdx + PREFIX_SCAN_CHUNKS_PER_BLOCK, N_chunks);
				for (uint32_t chunkIdx = beginChunkIdx; chunkIdx != endChunkIdx; chunkIdx++)
				{
					const uint64_t chunkRowBegin = static_cast<uint64_t>(chunkIdx) * N_buckets;
					for (uint32_t bucketIdx = 0; bucketIdx != N_buckets; bucketIdx++)
					{
						writeOffsets_ByChunkBucket[chunkRowBegin + bucketIdx] = runningOffsets[bucketIdx];
						runningOffsets[bucketIdx] += counts_ByChunkBucket[chunkRowBegin + bucketIdx];
					}
				}
			}
		});
	}

} // namespace Dist
