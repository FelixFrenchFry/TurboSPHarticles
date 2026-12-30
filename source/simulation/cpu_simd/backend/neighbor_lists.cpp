// neighbor_lists.cpp

// external
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tbb/parallel_for.h>
#include <tbb/parallel_scan.h>
#include <tbb/partitioner.h>

// internal
#include "neighbor_lists.h"



using namespace Sim;

namespace
{
	SELLNeighborCount NarrowNeighborCount_Debug(
		const uint32_t N_nbrs,
		const char* overflowMsg)
	{
		#if defined(_DEBUG)
		if (N_nbrs > std::numeric_limits<SELLNeighborCount>::max()) [[unlikely]]
		{
			throw std::runtime_error(overflowMsg);
		}
		#else
		(void)overflowMsg;
		#endif

		return static_cast<SELLNeighborCount>(N_nbrs);
	}

	SELLNeighborCount CommitChunkNeighborCounts(
		const uint32_t begin,
		const uint32_t* counts,
		std::vector<SELLNeighborCount>& nbrCounts,
		const char* overflowMsg)
	{
		SELLNeighborCount N_maxNbrs = 0;

		// query scratch includes zeroed inactive and tail lanes
		for (uint32_t lane = 0; lane != CPU::N_SIMD_WIDTH; lane++)
		{
			const SELLNeighborCount N_nbrs = NarrowNeighborCount_Debug(
				counts[lane], overflowMsg);
			nbrCounts[begin + lane] = N_nbrs;
			N_maxNbrs = std::max(N_maxNbrs, N_nbrs);
		}

		return N_maxNbrs;
	}

	void ClearFluidChunkCounts_Parallel(
		std::vector<SELLNeighborCount>& nbrCountFF,
		std::vector<SELLNeighborCount>& nbrCountFB,
		std::vector<SELLNeighborCount>& nbrCountFR,
		std::vector<SELLNeighborCount>& nbrChunkMaxCountFF,
		std::vector<SELLNeighborCount>& nbrChunkMaxCountFB,
		std::vector<SELLNeighborCount>& nbrChunkMaxCountFR)
	{
		const uint32_t N_chunks = static_cast<uint32_t>(nbrChunkMaxCountFF.size());
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_chunks),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t chunk = r.begin(); chunk != r.end(); chunk++)
				{
					const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
					for (uint32_t lane = 0; lane != CPU::N_SIMD_WIDTH; lane++)
					{
						nbrCountFF[begin + lane] = 0;
						nbrCountFB[begin + lane] = 0;
						nbrCountFR[begin + lane] = 0;
					}
					nbrChunkMaxCountFF[chunk] = 0;
					nbrChunkMaxCountFB[chunk] = 0;
					nbrChunkMaxCountFR[chunk] = 0;
				}
			},
			tbb::auto_partitioner{}
		);
	}

	void ClearFluidChunkFormats_Parallel(
		std::vector<SELLChunkFormat>& nbrChunkFormatFF,
		std::vector<SELLChunkFormat>& nbrChunkFormatFB,
		std::vector<SELLChunkFormat>& nbrChunkFormatFR,
		std::vector<uint32_t>& nbrChunkBaseIdxFF,
		std::vector<uint32_t>& nbrChunkBaseIdxFB,
		std::vector<uint32_t>& nbrChunkBaseIdxFR,
		std::vector<uint16_t>& nbrChunkDictSizeFF)
	{
		const uint32_t N_chunks = static_cast<uint32_t>(nbrChunkFormatFF.size());
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_chunks),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t chunk = r.begin(); chunk != r.end(); chunk++)
				{
					nbrChunkFormatFF[chunk] = SELLChunkFormat::Abs32;
					nbrChunkFormatFB[chunk] = SELLChunkFormat::Abs32;
					nbrChunkFormatFR[chunk] = SELLChunkFormat::Abs32;
					nbrChunkBaseIdxFF[chunk] = 0;
					nbrChunkBaseIdxFB[chunk] = 0;
					nbrChunkBaseIdxFR[chunk] = 0;
					nbrChunkDictSizeFF[chunk] = 0;
				}
			},
			tbb::auto_partitioner{}
		);
	}

	struct ChunkStorageTotals
	{
		uint64_t N_entries16 = 0;
		uint64_t N_entries32 = 0;
	};

} // namespace anonymous

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::Resize(
	const uint32_t N_F, const uint32_t N_B, const uint32_t N_R)
{
	N_F_ = N_F;
	N_B_ = N_B;
	N_R_ = N_R;

	const uint32_t N_chunks = ChunkNumTotal(N_F_);
	const uint32_t N_padded = Sim::CheckedPaddedLocalCount(
		N_F_, chunkWidth, "Compressed SELL particle count");

	// count arrays are padded, tail chunk still has a full SIMD width
	Base::ResizeScratchVector(nbrCountFF_, N_padded);
	Base::ResizeScratchVector(nbrCountFB_, N_padded);
	Base::ResizeScratchVector(nbrCountFR_, N_padded);
	Base::ResizeScratchVector(nbrChunkMaxCountFF_, N_chunks);
	Base::ResizeScratchVector(nbrChunkMaxCountFB_, N_chunks);
	Base::ResizeScratchVector(nbrChunkMaxCountFR_, N_chunks);
	nbrChunkBaseIdxFF_.resize(N_chunks);
	nbrChunkBaseIdxFB_.resize(N_chunks);
	nbrChunkBaseIdxFR_.resize(N_chunks);
	nbrChunkFormatFF_.resize(N_chunks);
	nbrChunkFormatFB_.resize(N_chunks);
	nbrChunkFormatFR_.resize(N_chunks);
	nbrChunkOffsetsFF_.resize(static_cast<uint64_t>(N_chunks) + 1ull);
	nbrChunkOffsetsFB_.resize(static_cast<uint64_t>(N_chunks) + 1ull);
	nbrChunkOffsetsFR_.resize(static_cast<uint64_t>(N_chunks) + 1ull);
	nbrChunkDictSizeFF_.resize(N_chunks);
	nbrChunkDictFormatFF_.resize(N_chunks);
	nbrChunkBaseIdx2FF_.resize(N_chunks);
	nbrChunkDictFF_.resize(N_chunks);

	const uint32_t N_chunksR = ChunkNumTotal(N_R_);
	const uint32_t N_paddedR = Sim::CheckedPaddedLocalCount(
		N_R_, chunkWidth, "Compressed SELL rigid particle count");

	// count arrays are padded, tail chunk still has a full SIMD width
	Base::ResizeScratchVector(nbrCountRF_, N_paddedR);
	Base::ResizeScratchVector(nbrCountRB_, N_paddedR);
	Base::ResizeScratchVector(nbrCountRR_, N_paddedR);
	Base::ResizeScratchVector(nbrChunkMaxCountRF_, N_chunksR);
	Base::ResizeScratchVector(nbrChunkMaxCountRB_, N_chunksR);
	Base::ResizeScratchVector(nbrChunkMaxCountRR_, N_chunksR);
	nbrChunkBaseIdxRF_.resize(N_chunksR);
	nbrChunkBaseIdxRB_.resize(N_chunksR);
	nbrChunkBaseIdxRR_.resize(N_chunksR);
	nbrChunkFormatRF_.resize(N_chunksR);
	nbrChunkFormatRB_.resize(N_chunksR);
	nbrChunkFormatRR_.resize(N_chunksR);
	nbrChunkOffsetsRF_.resize(static_cast<uint64_t>(N_chunksR) + 1ull);
	nbrChunkOffsetsRB_.resize(static_cast<uint64_t>(N_chunksR) + 1ull);
	nbrChunkOffsetsRR_.resize(static_cast<uint64_t>(N_chunksR) + 1ull);
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::Finalize_Count()
{
	// chunk formats and pitches are fixed by the count-query
	FinalizeChunkStorage(N_F_,
		nbrChunkMaxCountFF_, nbrChunkFormatFF_, &nbrChunkDictSizeFF_, nbrChunkOffsetsFF_,
		nbrList16FF_, nbrList32FF_);
	FinalizeChunkStorage(N_F_,
		nbrChunkMaxCountFB_, nbrChunkFormatFB_, nullptr, nbrChunkOffsetsFB_,
		nbrList16FB_, nbrList32FB_);
	FinalizeChunkStorage(N_F_,
		nbrChunkMaxCountFR_, nbrChunkFormatFR_, nullptr, nbrChunkOffsetsFR_,
		nbrList16FR_, nbrList32FR_);
	FinalizeChunkStorage(N_R_,
		nbrChunkMaxCountRF_, nbrChunkFormatRF_, nullptr, nbrChunkOffsetsRF_,
		nbrList16RF_, nbrList32RF_);
	FinalizeChunkStorage(N_R_,
		nbrChunkMaxCountRB_, nbrChunkFormatRB_, nullptr, nbrChunkOffsetsRB_,
		nbrList16RB_, nbrList32RB_);
	FinalizeChunkStorage(N_R_,
		nbrChunkMaxCountRR_, nbrChunkFormatRR_, nullptr, nbrChunkOffsetsRR_,
		nbrList16RR_, nbrList32RR_);
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::PrepareFluidCountWrite(
	const bool allChunksWillBeWritten)
{
	// the dictionaries are dead until the count-query takes write blocks from the front of the dict pages again
	// (every N_DICT_PAGE_FREE_INTERVAL count-queries, the pages none of them used are freed)
	const uint64_t N_usedPages = (N_dictBlockBytesFF_ + N_DICT_PAGE_BYTES - 1u) / N_DICT_PAGE_BYTES;
	N_dictPagesUsedMaxFF_ = std::max(N_dictPagesUsedMaxFF_, N_usedPages);
	if (++N_countQueriesSinceDictPageFreeFF_ >= N_DICT_PAGE_FREE_INTERVAL)
	{
		nbrDictPagesFF_.resize(std::min<uint64_t>(nbrDictPagesFF_.size(), N_dictPagesUsedMaxFF_));
		N_dictPagesUsedMaxFF_ = 0;
		N_countQueriesSinceDictPageFreeFF_ = 0;
	}
	N_dictBlockBytesFF_ = 0;
	dictWriteBlocksFF_.clear();

	if (allChunksWillBeWritten) { return; }
	ClearFluidChunkCounts_Parallel(
		nbrCountFF_, nbrCountFB_, nbrCountFR_,
		nbrChunkMaxCountFF_, nbrChunkMaxCountFB_, nbrChunkMaxCountFR_);
	// the count-query only writes the formats of the chunks it visits
	ClearFluidChunkFormats_Parallel(
		nbrChunkFormatFF_, nbrChunkFormatFB_, nbrChunkFormatFR_,
		nbrChunkBaseIdxFF_, nbrChunkBaseIdxFB_, nbrChunkBaseIdxFR_,
		nbrChunkDictSizeFF_);
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CommitFluidChunkCounts(
	const uint32_t chunk,
	const ChunkedSELLNeighborCountResult& countsFF,
	const ChunkedSELLNeighborCountResult& countsFB,
	const ChunkedSELLNeighborCountResult& countsFR)
{
	const uint32_t begin = ChunkBegin(chunk);
	nbrChunkMaxCountFF_[chunk] = CommitChunkNeighborCounts(
		begin, countsFF.counts, nbrCountFF_,
		"Compressed chunked SELL FF neighbor count exceeds uint16 count storage.");
	nbrChunkMaxCountFB_[chunk] = CommitChunkNeighborCounts(
		begin, countsFB.counts, nbrCountFB_,
		"Compressed chunked SELL FB neighbor count exceeds uint16 count storage.");
	nbrChunkMaxCountFR_[chunk] = CommitChunkNeighborCounts(
		begin, countsFR.counts, nbrCountFR_,
		"Compressed chunked SELL FR neighbor count exceeds uint16 count storage.");

	// the chunk pitch and neighbor index range are complete here
	// (FF chunks with few distinct neighbors store them once in a dictionary)
	const bool isDictFF = countsFF.distinct
		&& countsFF.N_distinct > 0u
		&& countsFF.N_distinct <= N_SELL_DICT_SIZE_MAX;
	uint32_t baseIdx2FF = 0;
	const bool isDictDelta16x2FF = isDictFF && SplitDictDelta16x2(countsFF, baseIdx2FF);
	const SELLChunkFormat formatFF = ChooseChunkFormat(
		nbrChunkMaxCountFF_[chunk], countsFF.minRef, countsFF.maxRef);
	const SELLChunkFormat formatFB = ChooseChunkFormat(
		nbrChunkMaxCountFB_[chunk], countsFB.minRef, countsFB.maxRef);
	const SELLChunkFormat formatFR = ChooseChunkFormat(
		nbrChunkMaxCountFR_[chunk], countsFR.minRef, countsFR.maxRef);
	nbrChunkFormatFF_[chunk] = formatFF;
	nbrChunkFormatFB_[chunk] = formatFB;
	nbrChunkFormatFR_[chunk] = formatFR;
	nbrChunkBaseIdxFF_[chunk] = (formatFF == SELLChunkFormat::Abs32 && !isDictDelta16x2FF) ? 0u : countsFF.minRef;
	nbrChunkBaseIdxFB_[chunk] = (formatFB == SELLChunkFormat::Abs32) ? 0u : countsFB.minRef;
	nbrChunkBaseIdxFR_[chunk] = (formatFR == SELLChunkFormat::Abs32) ? 0u : countsFR.minRef;
	nbrChunkDictSizeFF_[chunk] = isDictFF ? static_cast<uint16_t>(countsFF.N_distinct) : 0u;
	nbrChunkDictFormatFF_[chunk] = isDictDelta16x2FF
		? SELLDictChunkFormat::DictDelta16x2
		: SELLDictChunkFormat::DictAbs32;
	nbrChunkBaseIdx2FF_[chunk] = baseIdx2FF;

	// dict chunks are written here, the fill-query only writes normal chunks
	if (!isDictFF) { return; }
	assert(countsFF.distinctLaneMasks);
	if constexpr (N_SELL_DICT_PASS_NEIGHBORS > 1)
	{
		WriteDictPassesFF(chunk, countsFF);
	}
	else
	{
		nbrChunkDictFF_[chunk] = AllocateDictFF(SELLDictBytes(nbrChunkDictFormatFF_[chunk], countsFF.N_distinct));
		ChunkedSELLNeighborSpan_Write chunkFF = MakeWriteSpanFF(chunk);
		for (uint32_t n = 0; n < countsFF.N_distinct; n++)
		{
			chunkFF.RegisterNeighbor(countsFF.distinct[n]);
		}
	}
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CommitRigidChunkCounts(
	const uint32_t chunk,
	const ChunkedSELLNeighborCountResult& countsRF,
	const ChunkedSELLNeighborCountResult& countsRB,
	const ChunkedSELLNeighborCountResult& countsRR)
{
	const uint32_t begin = ChunkBegin(chunk);
	nbrChunkMaxCountRF_[chunk] = CommitChunkNeighborCounts(
		begin, countsRF.counts, nbrCountRF_,
		"Compressed chunked SELL RF neighbor count exceeds uint16 count storage.");
	nbrChunkMaxCountRB_[chunk] = CommitChunkNeighborCounts(
		begin, countsRB.counts, nbrCountRB_,
		"Compressed chunked SELL RB neighbor count exceeds uint16 count storage.");
	nbrChunkMaxCountRR_[chunk] = CommitChunkNeighborCounts(
		begin, countsRR.counts, nbrCountRR_,
		"Compressed chunked SELL RR neighbor count exceeds uint16 count storage.");

	// the chunk pitch and neighbor index range are complete here
	const SELLChunkFormat formatRF = ChooseChunkFormat(
		nbrChunkMaxCountRF_[chunk], countsRF.minRef, countsRF.maxRef);
	const SELLChunkFormat formatRB = ChooseChunkFormat(
		nbrChunkMaxCountRB_[chunk], countsRB.minRef, countsRB.maxRef);
	const SELLChunkFormat formatRR = ChooseChunkFormat(
		nbrChunkMaxCountRR_[chunk], countsRR.minRef, countsRR.maxRef);
	nbrChunkFormatRF_[chunk] = formatRF;
	nbrChunkFormatRB_[chunk] = formatRB;
	nbrChunkFormatRR_[chunk] = formatRR;
	nbrChunkBaseIdxRF_[chunk] = (formatRF == SELLChunkFormat::Abs32) ? 0u : countsRF.minRef;
	nbrChunkBaseIdxRB_[chunk] = (formatRB == SELLChunkFormat::Abs32) ? 0u : countsRB.minRef;
	nbrChunkBaseIdxRR_[chunk] = (formatRR == SELLChunkFormat::Abs32) ? 0u : countsRR.minRef;
}

uint8_t* NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::AllocateDictFF(const uint32_t N_bytes)
{
	static_assert(N_DICT_WRITE_BLOCK_BYTES >= N_SELL_DICT_SIZE_MAX * N_SELL_DICT_PASS_NEIGHBORS
		* (sizeof(uint32_t) + sizeof(uint16_t)),
		"A dict write block must fit the largest dictionary.");
	static_assert(N_DICT_PAGE_BYTES % N_DICT_WRITE_BLOCK_BYTES == 0u,
		"Dict write blocks must tile the dict pages.");

	// the thread takes the next write block once its current one is full, adding a page once all pages are taken
	DictWriteBlock& block = dictWriteBlocksFF_.local();
	if (static_cast<uint64_t>(block.end - block.cursor) < N_bytes)
	{
		const std::lock_guard<std::mutex> lock(dictPagesMutexFF_);
		const uint64_t page = N_dictBlockBytesFF_ / N_DICT_PAGE_BYTES;
		// (pages are not value-initialized, the writing threads touch their blocks first)
		if (page == nbrDictPagesFF_.size())
		{
			nbrDictPagesFF_.push_back(std::make_unique_for_overwrite<uint8_t[]>(N_DICT_PAGE_BYTES));
		}
		uint8_t* blockBegin = nbrDictPagesFF_[page].get() + N_dictBlockBytesFF_ % N_DICT_PAGE_BYTES;
		block = { blockBegin, blockBegin + N_DICT_WRITE_BLOCK_BYTES };
		N_dictBlockBytesFF_ += N_DICT_WRITE_BLOCK_BYTES;
	}

	uint8_t* dict = block.cursor;
	block.cursor += N_bytes;
	return dict;
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::PackDictPasses(
	const ChunkedSELLNeighborCountResult& counts, uint32_t* nbrIdxs, uint32_t* laneMasks) noexcept
{
	// neighbors of many lanes are packed first (stable counting sort by descending lane count)
	uint32_t order[N_SELL_DICT_SIZE_MAX];
	uint32_t orderOffsets[CPU::N_SIMD_WIDTH + 2]{};
	for (uint32_t n = 0; n < counts.N_distinct; n++)
	{
		assert(counts.distinctLaneMasks[n] != 0u && counts.distinctLaneMasks[n] < (1u << CPU::N_SIMD_WIDTH));
		orderOffsets[CPU::N_SIMD_WIDTH - std::popcount(counts.distinctLaneMasks[n]) + 1]++;
	}
	for (uint32_t k = 1; k < CPU::N_SIMD_WIDTH + 2; k++) { orderOffsets[k] += orderOffsets[k - 1]; }
	for (uint32_t n = 0; n < counts.N_distinct; n++)
	{
		order[orderOffsets[CPU::N_SIMD_WIDTH - std::popcount(counts.distinctLaneMasks[n])]++] = n;
	}

	// each neighbor joins the first pass that has all of its lanes free
	// (branch-free over one block of passes, neighbors that fit none of them stay for the next block)
	constexpr uint32_t N_blockPasses = CPU::UInt8xSIMD::size;
	static_assert(N_SELL_DICT_SIZE_MAX % N_blockPasses == 0u,
		"The maximum dictionary size must be a multiple of the passes per block.");
	const CPU::UInt8xSIMD zeroU8(uint8_t{ 0 });
	uint32_t N_passes = 0;
	uint32_t N_left = counts.N_distinct;
	while (N_left > 0u)
	{
		// used lanes of the passes, one byte per pass for the lower and one for the upper 8 lanes
		CPU::UInt8xSIMD usedLanesLow = zeroU8;
		CPU::UInt8xSIMD usedLanesHigh = zeroU8;
		uint64_t openPasses = 0;
		uint64_t fullPasses = 0;
		uint8_t N_passNbrs[N_blockPasses]{};
		uint32_t* blockNbrIdxs = nbrIdxs + N_passes * N_SELL_DICT_PASS_NEIGHBORS;
		uint32_t* blockLaneMasks = laneMasks + N_passes * N_SELL_DICT_PASS_NEIGHBORS;
		std::fill_n(blockLaneMasks, N_blockPasses * N_SELL_DICT_PASS_NEIGHBORS, 0u);

		uint32_t N_next = 0;
		for (uint32_t k = 0; k < N_left; k++)
		{
			const uint32_t laneMask = counts.distinctLaneMasks[order[k]];
			const CPU::UInt8xSIMD laneMaskLow(static_cast<uint8_t>(laneMask & 0xffu));
			const CPU::UInt8xSIMD laneMaskHigh(static_cast<uint8_t>(laneMask >> 8));
			const uint64_t freePasses = ~fullPasses & (((usedLanesLow & laneMaskLow) == zeroU8)
				& ((usedLanesHigh & laneMaskHigh) == zeroU8)).mask();
			if (freePasses == 0u) [[unlikely]]
			{
				order[N_next++] = order[k];
				continue;
			}

			// lowest set bit is the first free pass, passes without neighbors are always free
			const uint32_t pass = static_cast<uint32_t>(std::countr_zero(freePasses));
			const uint64_t passBit = freePasses & (~freePasses + 1u);
			const auto isPass = CPU::UInt8xSIMD::batch_bool_type::from_mask(passBit);
			usedLanesLow = usedLanesLow | xsimd::select(isPass, laneMaskLow, zeroU8);
			usedLanesHigh = usedLanesHigh | xsimd::select(isPass, laneMaskHigh, zeroU8);

			const uint32_t dictIdx = pass * N_SELL_DICT_PASS_NEIGHBORS + N_passNbrs[pass]++;
			blockNbrIdxs[dictIdx] = counts.distinct[order[k]];
			blockLaneMasks[dictIdx] = laneMask;
			openPasses |= passBit;
			fullPasses |= static_cast<uint64_t>(N_passNbrs[pass] == N_SELL_DICT_PASS_NEIGHBORS) << pass;
		}
		N_passes += static_cast<uint32_t>(std::popcount(openPasses));
		N_left = N_next;
	}

	// unused entries repeat the first neighbor of their pass
	for (uint32_t pass = 0; pass < N_passes; pass++)
	{
		const uint32_t firstDictIdx = pass * N_SELL_DICT_PASS_NEIGHBORS;
		for (uint32_t dictIdx = firstDictIdx + 1u; dictIdx < firstDictIdx + N_SELL_DICT_PASS_NEIGHBORS; dictIdx++)
		{
			if (laneMasks[dictIdx] == 0u) { nbrIdxs[dictIdx] = nbrIdxs[firstDictIdx]; }
		}
	}

	return N_passes;
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::WriteDictPassesFF(
	const uint32_t chunk, const ChunkedSELLNeighborCountResult& counts)
{
	uint32_t nbrIdxs[N_SELL_DICT_SIZE_MAX * N_SELL_DICT_PASS_NEIGHBORS];
	uint32_t laneMasks[N_SELL_DICT_SIZE_MAX * N_SELL_DICT_PASS_NEIGHBORS];
	const uint32_t N_passes = PackDictPasses(counts, nbrIdxs, laneMasks);
	const uint32_t N_entries = N_passes * N_SELL_DICT_PASS_NEIGHBORS;

	nbrChunkDictSizeFF_[chunk] = static_cast<uint16_t>(N_entries);
	nbrChunkDictFF_[chunk] = AllocateDictFF(SELLDictBytes(nbrChunkDictFormatFF_[chunk], N_entries));
	ChunkedSELLNeighborSpan_Write chunkFF = MakeWriteSpanFF(chunk);
	chunkFF.StoreDictPasses(nbrIdxs, laneMasks, N_passes);
}

NeighborSpan NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FF(
	const uint32_t i,
	const float* xPosF, const float* yPosF, const float* zPosF,
	const float kernelRadiusSqu) const
{
	const uint32_t N_nbrs = nbrCountFF_[i];
	if (N_nbrs == 0) [[unlikely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchFF_.local();
	const uint32_t chunk = ChunkOfParticle(i);
	const uint32_t lane = LaneOfParticle(i);
	const ChunkedSELLNeighborSpan_Read chunkFF = FFChunk(chunk);

	// reconstruct fluid neighbor list of one particle from compressed SELL storage
	// (dict chunks list the dict entries within the kernel radius, in dictionary order)
	if (chunkFF.dict)
	{
		out.resize(chunkFF.N_dict, boost::container::default_init);

		uint32_t k = 0;
		for (uint32_t dictIdx = 0; dictIdx < chunkFF.N_dict; dictIdx++)
		{
			const uint32_t j = chunkFF.ReadDictNeighborIdx(dictIdx);
			const float dx = xPosF[i] - xPosF[j];
			const float dy = yPosF[i] - yPosF[j];
			const float dz = zPosF[i] - zPosF[j];

			// same distance test as in the count-query
			// (branch-free, every entry is written to the next slot and only a neighbor keeps it)
			const float distSqu = std::fmaf(dx, dx, std::fmaf(dy, dy, dz * dz));
			const bool isUsed = chunkFF.IsDictEntryUsed(dictIdx);
			out[k] = j;
			k += (distSqu <= kernelRadiusSqu && isUsed) ? 1u : 0u;
		}
		return NeighborSpan{ out.data(), k };
	}

	out.resize(N_nbrs, boost::container::default_init);
	for (uint32_t k = 0; k < N_nbrs; k++)
	{
		out[k] = chunkFF.ReadNeighborIdx(lane, k);
	}

	return NeighborSpan{ out.data(), N_nbrs };
}

NeighborSpan NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FB(
	const uint32_t i) const
{
	const uint32_t N_nbrs = nbrCountFB_[i];
	if (N_nbrs == 0) [[likely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchFB_.local();
	out.resize(N_nbrs, boost::container::default_init);

	const uint32_t chunk = ChunkOfParticle(i);
	const uint32_t lane = LaneOfParticle(i);
	const ChunkedSELLNeighborSpan_Read chunkFB = FBChunk(chunk);

	// reconstruct boundary neighbor list of one particle from compressed SELL storage
	for (uint32_t k = 0; k < N_nbrs; k++)
	{
		out[k] = chunkFB.ReadNeighborIdx(lane, k);
	}

	return NeighborSpan{ out.data(), N_nbrs };
}

NeighborSpan NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FR(
	const uint32_t i) const
{
	const uint32_t N_nbrs = nbrCountFR_[i];
	if (N_nbrs == 0) [[likely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchFR_.local();
	out.resize(N_nbrs, boost::container::default_init);

	const uint32_t chunk = ChunkOfParticle(i);
	const uint32_t lane = LaneOfParticle(i);
	const ChunkedSELLNeighborSpan_Read chunkFR = FRChunk(chunk);

	// reconstruct rigid neighbor list of one particle from compressed SELL storage
	for (uint32_t k = 0; k < N_nbrs; k++)
	{
		out[k] = chunkFR.ReadNeighborIdx(lane, k);
	}

	return NeighborSpan{ out.data(), N_nbrs };
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountFF(
	const uint32_t i) const
{
	return nbrCountFF_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountFB(
	const uint32_t i) const
{
	return nbrCountFB_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountFR(
	const uint32_t i) const
{
	return nbrCountFR_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountRF(
	const uint32_t i) const
{
	return nbrCountRF_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountRB(
	const uint32_t i) const
{
	return nbrCountRB_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountRR(
	const uint32_t i) const
{
	return nbrCountRR_[i];
}

const SELLNeighborCount* NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountsFF() const noexcept
{
	return nbrCountFF_.data();
}

const SELLNeighborCount* NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountsFB() const noexcept
{
	return nbrCountFB_.data();
}

const SELLNeighborCount* NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountsFR() const noexcept
{
	return nbrCountFR_.data();
}

const SELLNeighborCount* NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountsRF() const noexcept
{
	return nbrCountRF_.data();
}

const SELLNeighborCount* NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountsRB() const noexcept
{
	return nbrCountRB_.data();
}

const SELLNeighborCount* NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::CountsRR() const noexcept
{
	return nbrCountRR_.data();
}

Mem::ParticleClassMemUsage
NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::GetMemUsage() const
{
	Mem::MemUsage usageF{};
	Mem::MemUsage usageB{};
	Mem::MemUsage usageR{};

	// FF neighbor list memory usage
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrCountFF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrChunkMaxCountFF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrChunkBaseIdxFF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrChunkFormatFF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrChunkOffsetsFF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrChunkDictSizeFF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrChunkDictFormatFF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrChunkBaseIdx2FF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrChunkDictFF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrDictPagesFF_));
	Mem::Add(usageF, Mem::MemUsage{
		std::min<uint64_t>(N_dictBlockBytesFF_, nbrDictPagesFF_.size() * N_DICT_PAGE_BYTES),
		nbrDictPagesFF_.size() * N_DICT_PAGE_BYTES });
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrList16FF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrList32FF_));

	// FB neighbor list memory usage
	Mem::Add(usageB, Mem::MemUsageOf_Vector(nbrCountFB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(nbrChunkMaxCountFB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(nbrChunkBaseIdxFB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(nbrChunkFormatFB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(nbrChunkOffsetsFB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(nbrList16FB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(nbrList32FB_));

	// FR neighbor list memory usage
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrCountFR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkMaxCountFR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkBaseIdxFR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkFormatFR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkOffsetsFR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrList16FR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrList32FR_));

	// RF neighbor list memory usage
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrCountRF_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkMaxCountRF_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkBaseIdxRF_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkFormatRF_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkOffsetsRF_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrList16RF_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrList32RF_));

	// RB neighbor list memory usage
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrCountRB_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkMaxCountRB_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkBaseIdxRB_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkFormatRB_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkOffsetsRB_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrList16RB_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrList32RB_));

	// RR neighbor list memory usage
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrCountRR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkMaxCountRR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkBaseIdxRR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkFormatRR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunkOffsetsRR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrList16RR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrList32RR_));

	return { usageF, usageB, usageR };
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::ChunkNumTotal() const noexcept
{
	return ChunkNumTotal(N_F_);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FFChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpanFF(chunk);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FBChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpan(chunk, N_F_,
		nbrCountFB_, nbrChunkMaxCountFB_, nbrChunkBaseIdxFB_, nbrChunkFormatFB_,
		nbrChunkOffsetsFB_, nbrList16FB_, nbrList32FB_);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FRChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpan(chunk, N_F_,
		nbrCountFR_, nbrChunkMaxCountFR_, nbrChunkBaseIdxFR_, nbrChunkFormatFR_,
		nbrChunkOffsetsFR_, nbrList16FR_, nbrList32FR_);
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::ChunkNumTotalRigid() const noexcept
{
	return ChunkNumTotal(N_R_);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::RFChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpan(chunk, N_R_,
		nbrCountRF_, nbrChunkMaxCountRF_, nbrChunkBaseIdxRF_, nbrChunkFormatRF_,
		nbrChunkOffsetsRF_, nbrList16RF_, nbrList32RF_);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::RBChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpan(chunk, N_R_,
		nbrCountRB_, nbrChunkMaxCountRB_, nbrChunkBaseIdxRB_, nbrChunkFormatRB_,
		nbrChunkOffsetsRB_, nbrList16RB_, nbrList32RB_);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::RRChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpan(chunk, N_R_,
		nbrCountRR_, nbrChunkMaxCountRR_, nbrChunkBaseIdxRR_, nbrChunkFormatRR_,
		nbrChunkOffsetsRR_, nbrList16RR_, nbrList32RR_);
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FinishFFChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_F_);
	ChunkedSELLNeighborSpan_Write chunkFF = FFChunkWrite(chunk);
	assert(!chunkFF.dict);

	// the chunk fill already wrote the real neighbors
	for (uint32_t i = begin; i < end; i++)
	{
		const uint32_t lane = LaneOfParticle(i);
		const uint32_t N_written = writtenCounts[lane];

		#if defined(_DEBUG)
		if (nbrCountFF_[i] != N_written) [[unlikely]]
		{
			throw std::runtime_error(
				"Count and fill query mismatch in compressed chunked SELL FF neighbor storage.");
		}
		#endif

		// padding entries are valid indices so SIMD gathers never touch invalid memory
		const uint32_t safePaddingFluidIdx = (chunkFF.format == SELLChunkFormat::Delta16)
			? chunkFF.baseIdx
			: i;
		for (uint32_t k = N_written; k < chunkFF.pitch; k++)
		{
			chunkFF.StoreNeighbor(lane, k, safePaddingFluidIdx);
		}
	}

	// tail lanes of the final partial chunk still get loaded by SIMD gathers
	const uint32_t safeTailFluidIdx = (chunkFF.format == SELLChunkFormat::Delta16)
		? chunkFF.baseIdx
		: 0;
	for (uint32_t lane = end - begin; lane < chunkWidth; lane++)
	{
		for (uint32_t k = 0; k < chunkFF.pitch; k++)
		{
			chunkFF.StoreNeighbor(lane, k, safeTailFluidIdx);
		}
	}
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FinishFBChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	FinishChunkWrite(FBChunkWrite(chunk), writtenCounts,
		"Count and fill query mismatch in compressed chunked SELL FB neighbor storage.");
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FinishFRChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	FinishChunkWrite(FRChunkWrite(chunk), writtenCounts,
		"Count and fill query mismatch in compressed chunked SELL FR neighbor storage.");
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FinishRFChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	FinishChunkWrite(RFChunkWrite(chunk), writtenCounts,
		"Count and fill query mismatch in compressed chunked SELL RF neighbor storage.");
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FinishRBChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	FinishChunkWrite(RBChunkWrite(chunk), writtenCounts,
		"Count and fill query mismatch in compressed chunked SELL RB neighbor storage.");
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FinishRRChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	FinishChunkWrite(RRChunkWrite(chunk), writtenCounts,
		"Count and fill query mismatch in compressed chunked SELL RR neighbor storage.");
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FinishChunkWrite(
	ChunkedSELLNeighborSpan_Write chunkSpan, const uint32_t* writtenCounts,
	[[maybe_unused]] const char* mismatchMsg)
{
	// padding entries are valid indices so SIMD gathers never touch invalid memory
	const uint32_t safeIdx = (chunkSpan.format == SELLChunkFormat::Delta16) ? chunkSpan.baseIdx : 0u;

	// the chunk fill already wrote the real neighbors
	for (uint32_t i = chunkSpan.begin; i < chunkSpan.end; i++)
	{
		const uint32_t lane = LaneOfParticle(i);
		const uint32_t N_written = writtenCounts[lane];

		#if defined(_DEBUG)
		if (chunkSpan.counts[i] != N_written) [[unlikely]]
		{
			throw std::runtime_error(mismatchMsg);
		}
		#endif

		for (uint32_t k = N_written; k < chunkSpan.pitch; k++)
		{
			chunkSpan.StoreNeighbor(lane, k, safeIdx);
		}
	}

	// tail lanes of the final partial chunk still get loaded by SIMD gathers
	for (uint32_t lane = chunkSpan.end - chunkSpan.begin; lane < chunkWidth; lane++)
	{
		for (uint32_t k = 0; k < chunkSpan.pitch; k++)
		{
			chunkSpan.StoreNeighbor(lane, k, safeIdx);
		}
	}
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::ChunkOfParticle(
	const uint32_t i) noexcept
{
	return i / chunkWidth;
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::LaneOfParticle(
	const uint32_t i) noexcept
{
	return i % chunkWidth;
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::ChunkNumTotal(
	const uint32_t N_sources) noexcept
{
	return (N_sources == 0u) ? 0u : ((N_sources - 1u) / chunkWidth) + 1u;
}

SELLChunkFormat NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::ChooseChunkFormat(
	const uint32_t pitch, const uint32_t minRef, const uint32_t maxRef) noexcept
{
	if (pitch == 0u || minRef == std::numeric_limits<uint32_t>::max() || maxRef < minRef)
	{
		return SELLChunkFormat::Abs32;
	}

	const uint32_t span = maxRef - minRef;
	if (span <= 0xffffu) { return SELLChunkFormat::Delta16; }
	return SELLChunkFormat::Abs32;
}

bool NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::SplitDictDelta16x2(
	const ChunkedSELLNeighborCountResult& counts, uint32_t& baseIdx2) noexcept
{
	// all neighbors within 15-bit reach of the lowest one form the first group
	baseIdx2 = counts.minRef;
	if (counts.maxRef - counts.minRef <= 0x7fffu) { return true; }

	// the rest form the second group, which needs to be within 15-bit reach of its own lowest one
	baseIdx2 = std::numeric_limits<uint32_t>::max();
	for (uint32_t n = 0; n < counts.N_distinct; n++)
	{
		const uint32_t j = counts.distinct[n];
		if (j - counts.minRef > 0x7fffu) { baseIdx2 = std::min(baseIdx2, j); }
	}

	return counts.maxRef - baseIdx2 <= 0x7fffu;
}

uint64_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::ChunkStorageSize(
	const uint32_t pitch) noexcept
{
	return static_cast<uint64_t>(pitch) * chunkWidth;
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::MakeWriteSpanFF(
	const uint32_t chunk) noexcept
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_F_);
	const uint64_t offset = nbrChunkOffsetsFF_[chunk];
	const SELLChunkFormat format = nbrChunkFormatFF_[chunk];
	const bool isDict = nbrChunkDictSizeFF_[chunk] > 0u;

	return ChunkedSELLNeighborSpan_Write
	{
		.data32 = !isDict && format == SELLChunkFormat::Abs32 && !nbrList32FF_.empty()
			? nbrList32FF_.data() + offset : nullptr,
		.data16 = !isDict && format == SELLChunkFormat::Delta16 && !nbrList16FF_.empty()
			? nbrList16FF_.data() + offset : nullptr,
		.counts = nbrCountFF_.empty() ? nullptr : nbrCountFF_.data(),
		.baseIdx = nbrChunkBaseIdxFF_[chunk],
		.baseIdx2 = nbrChunkBaseIdx2FF_[chunk],
		.chunk = chunk, .begin = begin, .end = end,
		.pitch = nbrChunkMaxCountFF_[chunk],
		.format = format,
		.dict = isDict ? nbrChunkDictFF_[chunk] : nullptr,
		.dictFormat = nbrChunkDictFormatFF_[chunk],
		.N_dictMax = nbrChunkDictSizeFF_[chunk],
		.dictLaneMasks = isDict
			? nbrChunkDictFF_[chunk]
				+ SELLDictEntryBytes(nbrChunkDictFormatFF_[chunk]) * nbrChunkDictSizeFF_[chunk]
			: nullptr
	};
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::MakeWriteSpan(
	const uint32_t chunk, const uint32_t N_sources,
	const std::vector<SELLNeighborCount>& nbrCount,
	const std::vector<SELLNeighborCount>& nbrChunkMaxCount,
	const std::vector<uint32_t>& nbrChunkBaseIdx,
	const std::vector<SELLChunkFormat>& nbrChunkFormat,
	const std::vector<uint64_t>& nbrChunkOffsets,
	std::vector<uint16_t>& nbrList16,
	std::vector<uint32_t>& nbrList32) noexcept
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_sources);
	const uint64_t offset = nbrChunkOffsets[chunk];
	const SELLChunkFormat format = nbrChunkFormat[chunk];

	return ChunkedSELLNeighborSpan_Write
	{
		.data32 = format == SELLChunkFormat::Abs32 && !nbrList32.empty()
			? nbrList32.data() + offset : nullptr,
		.data16 = format == SELLChunkFormat::Delta16 && !nbrList16.empty()
			? nbrList16.data() + offset : nullptr,
		.counts = nbrCount.empty() ? nullptr : nbrCount.data(),
		.baseIdx = nbrChunkBaseIdx[chunk],
		.chunk = chunk, .begin = begin, .end = end,
		.pitch = nbrChunkMaxCount[chunk],
		.format = format
	};
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FinalizeChunkStorage(
	const uint32_t N_sources,
	const std::vector<SELLNeighborCount>& nbrChunkMaxCount,
	const std::vector<SELLChunkFormat>& nbrChunkFormat,
	const std::vector<uint16_t>* nbrChunkDictSize,
	std::vector<uint64_t>& nbrChunkOffsets,
	std::vector<uint16_t>& nbrList16,
	std::vector<uint32_t>& nbrList32) const
{
	const uint32_t N_chunks = ChunkNumTotal(N_sources);
	nbrChunkOffsets.resize(static_cast<uint64_t>(N_chunks) + 1ull);
	nbrChunkOffsets[N_chunks] = 0;

	ChunkStorageTotals totals{};
	if (N_chunks > 0u)
	{
		totals = tbb::parallel_scan(
			tbb::blocked_range<uint32_t>(0, N_chunks),
			ChunkStorageTotals{},
			[&](const tbb::blocked_range<uint32_t>& r,
				const ChunkStorageTotals& prefix,
				const bool isFinalScan)
			{
				ChunkStorageTotals running = prefix;
				for (uint32_t chunk = r.begin(); chunk != r.end(); chunk++)
				{
					const uint32_t pitch = nbrChunkMaxCount[chunk];
					const uint64_t chunkStorage = ChunkStorageSize(pitch);
					const SELLChunkFormat format = nbrChunkFormat[chunk];

					// (dict chunks keep their neighbors in the dictionary, without per-lane storage)
					if (nbrChunkDictSize && (*nbrChunkDictSize)[chunk] > 0u)
					{
						if (isFinalScan)
						{
							nbrChunkOffsets[chunk] = 0;
						}
					}
					else if (format == SELLChunkFormat::Delta16)
					{
						if (isFinalScan)
						{
							nbrChunkOffsets[chunk] = running.N_entries16;
						}
						running.N_entries16 += chunkStorage;
					}
					else
					{
						if (isFinalScan)
						{
							nbrChunkOffsets[chunk] = running.N_entries32;
						}
						running.N_entries32 += chunkStorage;
					}
				}
				return running;
			},
			[](const ChunkStorageTotals& lhs, const ChunkStorageTotals& rhs)
			{
				return ChunkStorageTotals
				{
					lhs.N_entries16 + rhs.N_entries16,
					lhs.N_entries32 + rhs.N_entries32
				};
			},
			tbb::auto_partitioner{}
		);
	}

	Base::ResizeScratchVector(nbrList16, totals.N_entries16, extraAllocCapacityPct_);
	Base::ResizeScratchVector(nbrList32, totals.N_entries32, extraAllocCapacityPct_);
}
