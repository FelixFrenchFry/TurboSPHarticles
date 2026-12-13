// neighbor_lists.cpp

// external
#include <algorithm>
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

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::Resize(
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
	nbrChunkDictLowFF_.resize(N_chunks);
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

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::Finalize_Count()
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

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::PrepareFluidCountWrite(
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

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::CommitFluidChunkCounts(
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
	// (FF chunks with few distinct neighbors store them once in a dictionary, with the lanes of each)
	const bool isDictFF = countsFF.distinctLaneMasks
		&& countsFF.N_distinct > 0u
		&& countsFF.N_distinct <= N_SELL_DICT_SIZE_MAX;
	uint32_t N_dictLowFF = 0;
	uint32_t baseIdx2FF = 0;
	const bool isDictDelta16x2FF = isDictFF && SplitDictDelta16x2(countsFF, N_dictLowFF, baseIdx2FF);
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
	nbrChunkDictLowFF_[chunk] = static_cast<uint16_t>(N_dictLowFF);
	nbrChunkBaseIdx2FF_[chunk] = baseIdx2FF;

	// dict chunks are written here, the fill-query only writes normal chunks
	if (!isDictFF) { return; }
	nbrChunkDictFF_[chunk] = AllocateDictFF(SELLDictBytes(nbrChunkDictFormatFF_[chunk], countsFF.N_distinct));
	ChunkedSELLNeighborSpan_Write chunkFF = MakeWriteSpanFF(chunk);
	for (uint32_t n = 0; n < countsFF.N_distinct; n++)
	{
		chunkFF.StoreDictLaneMask(chunkFF.RegisterNeighbor(countsFF.distinct[n]), countsFF.distinctLaneMasks[n]);
	}
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::CommitRigidChunkCounts(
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

uint8_t* NeighborLists_ChunkedSELL_AdaptCompress_CPU::AllocateDictFF(const uint32_t N_bytes)
{
	static_assert(N_DICT_WRITE_BLOCK_BYTES >= N_SELL_DICT_SIZE_MAX * (sizeof(uint32_t) + sizeof(SELLLaneMask)),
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

NeighborSpan NeighborLists_ChunkedSELL_AdaptCompress_CPU::FF(
	const uint32_t i) const
{
	const uint32_t N_nbrs = nbrCountFF_[i];
	if (N_nbrs == 0) [[unlikely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchFF_.local();
	out.resize(N_nbrs, boost::container::default_init);

	const uint32_t chunk = ChunkOfParticle(i);
	const uint32_t lane = LaneOfParticle(i);
	const ChunkedSELLNeighborSpan_Read chunkFF = FFChunk(chunk);

	// reconstruct fluid neighbor list of one particle from compressed SELL storage
	// (dict chunks list the dict entries whose lane mask has the particle's lane, in dictionary order)
	if (chunkFF.dict)
	{
		uint32_t k = 0;
		for (uint32_t dictIdx = 0; dictIdx < chunkFF.N_dict && k < N_nbrs; dictIdx++)
		{
			if ((chunkFF.ReadDictLaneMask(dictIdx) >> lane) & 1u)
			{
				out[k++] = chunkFF.ReadDictNeighborIdx(dictIdx);
			}
		}
		assert(k == N_nbrs);
		return NeighborSpan{ out.data(), N_nbrs };
	}

	for (uint32_t k = 0; k < N_nbrs; k++)
	{
		out[k] = chunkFF.ReadNeighborIdx(lane, k);
	}

	return NeighborSpan{ out.data(), N_nbrs };
}

NeighborSpan NeighborLists_ChunkedSELL_AdaptCompress_CPU::FB(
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

NeighborSpan NeighborLists_ChunkedSELL_AdaptCompress_CPU::FR(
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

NeighborSpan NeighborLists_ChunkedSELL_AdaptCompress_CPU::RF(
	const uint32_t i) const
{
	const uint32_t N_nbrs = nbrCountRF_[i];
	if (N_nbrs == 0) [[likely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchRF_.local();
	out.resize(N_nbrs, boost::container::default_init);

	const uint32_t chunk = ChunkOfParticle(i);
	const uint32_t lane = LaneOfParticle(i);
	const ChunkedSELLNeighborSpan_Read chunkRF = RFChunk(chunk);

	// reconstruct fluid neighbor list of one rigid particle from compressed SELL storage
	for (uint32_t k = 0; k < N_nbrs; k++)
	{
		out[k] = chunkRF.ReadNeighborIdx(lane, k);
	}

	return NeighborSpan{ out.data(), N_nbrs };
}

NeighborSpan NeighborLists_ChunkedSELL_AdaptCompress_CPU::RB(
	const uint32_t i) const
{
	const uint32_t N_nbrs = nbrCountRB_[i];
	if (N_nbrs == 0) [[likely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchRB_.local();
	out.resize(N_nbrs, boost::container::default_init);

	const uint32_t chunk = ChunkOfParticle(i);
	const uint32_t lane = LaneOfParticle(i);
	const ChunkedSELLNeighborSpan_Read chunkRB = RBChunk(chunk);

	// reconstruct boundary neighbor list of one rigid particle from compressed SELL storage
	for (uint32_t k = 0; k < N_nbrs; k++)
	{
		out[k] = chunkRB.ReadNeighborIdx(lane, k);
	}

	return NeighborSpan{ out.data(), N_nbrs };
}

NeighborSpan NeighborLists_ChunkedSELL_AdaptCompress_CPU::RR(
	const uint32_t i) const
{
	const uint32_t N_nbrs = nbrCountRR_[i];
	if (N_nbrs == 0) [[likely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchRR_.local();
	out.resize(N_nbrs, boost::container::default_init);

	const uint32_t chunk = ChunkOfParticle(i);
	const uint32_t lane = LaneOfParticle(i);
	const ChunkedSELLNeighborSpan_Read chunkRR = RRChunk(chunk);

	// reconstruct rigid neighbor list of one rigid particle from compressed SELL storage
	for (uint32_t k = 0; k < N_nbrs; k++)
	{
		out[k] = chunkRR.ReadNeighborIdx(lane, k);
	}

	return NeighborSpan{ out.data(), N_nbrs };
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::CountFF(
	const uint32_t i) const
{
	return nbrCountFF_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::CountFB(
	const uint32_t i) const
{
	return nbrCountFB_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::CountFR(
	const uint32_t i) const
{
	return nbrCountFR_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::CountRF(
	const uint32_t i) const
{
	return nbrCountRF_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::CountRB(
	const uint32_t i) const
{
	return nbrCountRB_[i];
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::CountRR(
	const uint32_t i) const
{
	return nbrCountRR_[i];
}

Mem::ParticleClassMemUsage
NeighborLists_ChunkedSELL_AdaptCompress_CPU::GetMemUsage() const
{
	Mem::MemUsage usageFF{};
	Mem::MemUsage usageFB{};
	Mem::MemUsage usageFR{};

	// FF neighbor list memory usage
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrCountFF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrChunkMaxCountFF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrChunkBaseIdxFF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrChunkFormatFF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrChunkOffsetsFF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrChunkDictSizeFF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrChunkDictFormatFF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrChunkDictLowFF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrChunkBaseIdx2FF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrChunkDictFF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrDictPagesFF_));
	Mem::Add(usageFF, Mem::MemUsage{
		std::min<uint64_t>(N_dictBlockBytesFF_, nbrDictPagesFF_.size() * N_DICT_PAGE_BYTES),
		nbrDictPagesFF_.size() * N_DICT_PAGE_BYTES });
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrList16FF_));
	Mem::Add(usageFF, Mem::MemUsageOf_Vector(nbrList32FF_));

	// FB neighbor list memory usage
	Mem::Add(usageFB, Mem::MemUsageOf_Vector(nbrCountFB_));
	Mem::Add(usageFB, Mem::MemUsageOf_Vector(nbrChunkMaxCountFB_));
	Mem::Add(usageFB, Mem::MemUsageOf_Vector(nbrChunkBaseIdxFB_));
	Mem::Add(usageFB, Mem::MemUsageOf_Vector(nbrChunkFormatFB_));
	Mem::Add(usageFB, Mem::MemUsageOf_Vector(nbrChunkOffsetsFB_));
	Mem::Add(usageFB, Mem::MemUsageOf_Vector(nbrList16FB_));
	Mem::Add(usageFB, Mem::MemUsageOf_Vector(nbrList32FB_));

	// FR neighbor list memory usage
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrCountFR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkMaxCountFR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkBaseIdxFR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkFormatFR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkOffsetsFR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrList16FR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrList32FR_));

	// RF neighbor list memory usage
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrCountRF_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkMaxCountRF_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkBaseIdxRF_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkFormatRF_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkOffsetsRF_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrList16RF_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrList32RF_));

	// RB neighbor list memory usage
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrCountRB_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkMaxCountRB_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkBaseIdxRB_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkFormatRB_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkOffsetsRB_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrList16RB_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrList32RB_));

	// RR neighbor list memory usage
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrCountRR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkMaxCountRR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkBaseIdxRR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkFormatRR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrChunkOffsetsRR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrList16RR_));
	Mem::Add(usageFR, Mem::MemUsageOf_Vector(nbrList32RR_));

	return { usageFF, usageFB, usageFR };
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::ChunkNumTotal() const noexcept
{
	return ChunkNumTotal(N_F_);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::FFChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpanFF(chunk);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::FBChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpanFB(chunk);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::FRChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpanFR(chunk);
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::ChunkNumTotalRigid() const noexcept
{
	return ChunkNumTotal(N_R_);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::RFChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpanRF(chunk);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::RBChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpanRB(chunk);
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::RRChunkWrite(
	const uint32_t chunk) noexcept
{
	return MakeWriteSpanRR(chunk);
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::FinishFFChunkWrite(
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

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::FinishFBChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_F_);
	const uint32_t safeBoundaryIdx = 0;
	ChunkedSELLNeighborSpan_Write chunkFB = FBChunkWrite(chunk);

	// the chunk fill already wrote the real neighbors
	for (uint32_t i = begin; i < end; i++)
	{
		const uint32_t lane = LaneOfParticle(i);
		const uint32_t N_written = writtenCounts[lane];

		#if defined(_DEBUG)
		if (nbrCountFB_[i] != N_written) [[unlikely]]
		{
			throw std::runtime_error(
				"Count and fill query mismatch in compressed chunked SELL FB neighbor storage.");
		}
		#endif

		// padding entries are valid indices so SIMD gathers never touch invalid memory
		const uint32_t safePaddingBoundaryIdx = (chunkFB.format == SELLChunkFormat::Delta16)
			? chunkFB.baseIdx
			: safeBoundaryIdx;
		for (uint32_t k = N_written; k < chunkFB.pitch; k++)
		{
			chunkFB.StoreNeighbor(lane, k, safePaddingBoundaryIdx);
		}
	}

	// tail lanes of the final partial chunk still get loaded by SIMD gathers
	const uint32_t safeTailBoundaryIdx = (chunkFB.format == SELLChunkFormat::Delta16)
		? chunkFB.baseIdx
		: safeBoundaryIdx;
	for (uint32_t lane = end - begin; lane < chunkWidth; lane++)
	{
		for (uint32_t k = 0; k < chunkFB.pitch; k++)
		{
			chunkFB.StoreNeighbor(lane, k, safeTailBoundaryIdx);
		}
	}
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::FinishFRChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_F_);
	const uint32_t safeRigidIdx = 0;
	ChunkedSELLNeighborSpan_Write chunkFR = FRChunkWrite(chunk);

	// the chunk fill already wrote the real neighbors
	for (uint32_t i = begin; i < end; i++)
	{
		const uint32_t lane = LaneOfParticle(i);
		const uint32_t N_written = writtenCounts[lane];

		#if defined(_DEBUG)
		if (nbrCountFR_[i] != N_written) [[unlikely]]
		{
			throw std::runtime_error(
				"Count and fill query mismatch in compressed chunked SELL FR neighbor storage.");
		}
		#endif

		// padding entries are valid indices so SIMD gathers never touch invalid memory
		const uint32_t safePaddingRigidIdx = (chunkFR.format == SELLChunkFormat::Delta16)
			? chunkFR.baseIdx
			: safeRigidIdx;
		for (uint32_t k = N_written; k < chunkFR.pitch; k++)
		{
			chunkFR.StoreNeighbor(lane, k, safePaddingRigidIdx);
		}
	}

	// tail lanes of the final partial chunk still get loaded by SIMD gathers
	const uint32_t safeTailRigidIdx = (chunkFR.format == SELLChunkFormat::Delta16)
		? chunkFR.baseIdx
		: safeRigidIdx;
	for (uint32_t lane = end - begin; lane < chunkWidth; lane++)
	{
		for (uint32_t k = 0; k < chunkFR.pitch; k++)
		{
			chunkFR.StoreNeighbor(lane, k, safeTailRigidIdx);
		}
	}
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::FinishRFChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_R_);
	const uint32_t safeFluidIdx = 0;
	ChunkedSELLNeighborSpan_Write chunkRF = RFChunkWrite(chunk);

	// the chunk fill already wrote the real neighbors
	for (uint32_t i = begin; i < end; i++)
	{
		const uint32_t lane = LaneOfParticle(i);
		const uint32_t N_written = writtenCounts[lane];

		#if defined(_DEBUG)
		if (nbrCountRF_[i] != N_written) [[unlikely]]
		{
			throw std::runtime_error(
				"Count and fill query mismatch in compressed chunked SELL RF neighbor storage.");
		}
		#endif

		// padding entries are valid indices so SIMD gathers never touch invalid memory
		const uint32_t safePaddingFluidIdx = (chunkRF.format == SELLChunkFormat::Delta16)
			? chunkRF.baseIdx
			: safeFluidIdx;
		for (uint32_t k = N_written; k < chunkRF.pitch; k++)
		{
			chunkRF.StoreNeighbor(lane, k, safePaddingFluidIdx);
		}
	}

	// tail lanes of the final partial chunk still get loaded by SIMD gathers
	const uint32_t safeTailFluidIdx = (chunkRF.format == SELLChunkFormat::Delta16)
		? chunkRF.baseIdx
		: safeFluidIdx;
	for (uint32_t lane = end - begin; lane < chunkWidth; lane++)
	{
		for (uint32_t k = 0; k < chunkRF.pitch; k++)
		{
			chunkRF.StoreNeighbor(lane, k, safeTailFluidIdx);
		}
	}
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::FinishRBChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_R_);
	const uint32_t safeBoundaryIdx = 0;
	ChunkedSELLNeighborSpan_Write chunkRB = RBChunkWrite(chunk);

	// the chunk fill already wrote the real neighbors
	for (uint32_t i = begin; i < end; i++)
	{
		const uint32_t lane = LaneOfParticle(i);
		const uint32_t N_written = writtenCounts[lane];

		#if defined(_DEBUG)
		if (nbrCountRB_[i] != N_written) [[unlikely]]
		{
			throw std::runtime_error(
				"Count and fill query mismatch in compressed chunked SELL RB neighbor storage.");
		}
		#endif

		// padding entries are valid indices so SIMD gathers never touch invalid memory
		const uint32_t safePaddingBoundaryIdx = (chunkRB.format == SELLChunkFormat::Delta16)
			? chunkRB.baseIdx
			: safeBoundaryIdx;
		for (uint32_t k = N_written; k < chunkRB.pitch; k++)
		{
			chunkRB.StoreNeighbor(lane, k, safePaddingBoundaryIdx);
		}
	}

	// tail lanes of the final partial chunk still get loaded by SIMD gathers
	const uint32_t safeTailBoundaryIdx = (chunkRB.format == SELLChunkFormat::Delta16)
		? chunkRB.baseIdx
		: safeBoundaryIdx;
	for (uint32_t lane = end - begin; lane < chunkWidth; lane++)
	{
		for (uint32_t k = 0; k < chunkRB.pitch; k++)
		{
			chunkRB.StoreNeighbor(lane, k, safeTailBoundaryIdx);
		}
	}
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::FinishRRChunkWrite(
	const uint32_t chunk, const uint32_t* writtenCounts)
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_R_);
	const uint32_t safeRigidIdx = 0;
	ChunkedSELLNeighborSpan_Write chunkRR = RRChunkWrite(chunk);

	// the chunk fill already wrote the real neighbors
	for (uint32_t i = begin; i < end; i++)
	{
		const uint32_t lane = LaneOfParticle(i);
		const uint32_t N_written = writtenCounts[lane];

		#if defined(_DEBUG)
		if (nbrCountRR_[i] != N_written) [[unlikely]]
		{
			throw std::runtime_error(
				"Count and fill query mismatch in compressed chunked SELL RR neighbor storage.");
		}
		#endif

		// padding entries are valid indices so SIMD gathers never touch invalid memory
		const uint32_t safePaddingRigidIdx = (chunkRR.format == SELLChunkFormat::Delta16)
			? chunkRR.baseIdx
			: safeRigidIdx;
		for (uint32_t k = N_written; k < chunkRR.pitch; k++)
		{
			chunkRR.StoreNeighbor(lane, k, safePaddingRigidIdx);
		}
	}

	// tail lanes of the final partial chunk still get loaded by SIMD gathers
	const uint32_t safeTailRigidIdx = (chunkRR.format == SELLChunkFormat::Delta16)
		? chunkRR.baseIdx
		: safeRigidIdx;
	for (uint32_t lane = end - begin; lane < chunkWidth; lane++)
	{
		for (uint32_t k = 0; k < chunkRR.pitch; k++)
		{
			chunkRR.StoreNeighbor(lane, k, safeTailRigidIdx);
		}
	}
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::ChunkOfParticle(
	const uint32_t i) noexcept
{
	return i / chunkWidth;
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::LaneOfParticle(
	const uint32_t i) noexcept
{
	return i % chunkWidth;
}

uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::ChunkNumTotal(
	const uint32_t N_sources) noexcept
{
	return (N_sources == 0u) ? 0u : ((N_sources - 1u) / chunkWidth) + 1u;
}

SELLChunkFormat NeighborLists_ChunkedSELL_AdaptCompress_CPU::ChooseChunkFormat(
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

bool NeighborLists_ChunkedSELL_AdaptCompress_CPU::SplitDictDelta16x2(
	const ChunkedSELLNeighborCountResult& counts, uint32_t& N_dictLow, uint32_t& baseIdx2) noexcept
{
	// all neighbors within uint16 reach of the lowest one form the low group
	N_dictLow = counts.N_distinct;
	baseIdx2 = counts.minRef;
	if (counts.maxRef - counts.minRef <= 0xffffu) { return true; }
	if (!counts.distinct) { return false; }

	// the rest form the high group, which needs to be within uint16 reach of its own lowest one
	N_dictLow = 0;
	baseIdx2 = std::numeric_limits<uint32_t>::max();
	for (uint32_t n = 0; n < counts.N_distinct; n++)
	{
		const uint32_t j = counts.distinct[n];
		if (j - counts.minRef <= 0xffffu) { N_dictLow++; }
		else { baseIdx2 = std::min(baseIdx2, j); }
	}

	return counts.maxRef - baseIdx2 <= 0xffffu;
}

uint64_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::ChunkStorageSize(
	const uint32_t pitch) noexcept
{
	return static_cast<uint64_t>(pitch) * chunkWidth;
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeWriteSpanFF(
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

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeWriteSpanFB(
	const uint32_t chunk) noexcept
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_F_);
	const uint64_t offset = nbrChunkOffsetsFB_[chunk];
	const SELLChunkFormat format = nbrChunkFormatFB_[chunk];

	return ChunkedSELLNeighborSpan_Write
	{
		.data32 = format == SELLChunkFormat::Abs32 && !nbrList32FB_.empty()
			? nbrList32FB_.data() + offset : nullptr,
		.data16 = format == SELLChunkFormat::Delta16 && !nbrList16FB_.empty()
			? nbrList16FB_.data() + offset : nullptr,
		.counts = nbrCountFB_.empty() ? nullptr : nbrCountFB_.data(),
		.baseIdx = nbrChunkBaseIdxFB_[chunk],
		.chunk = chunk, .begin = begin, .end = end,
		.pitch = nbrChunkMaxCountFB_[chunk],
		.format = format
	};
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeWriteSpanFR(
	const uint32_t chunk) noexcept
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_F_);
	const uint64_t offset = nbrChunkOffsetsFR_[chunk];
	const SELLChunkFormat format = nbrChunkFormatFR_[chunk];

	return ChunkedSELLNeighborSpan_Write
	{
		.data32 = format == SELLChunkFormat::Abs32 && !nbrList32FR_.empty()
			? nbrList32FR_.data() + offset : nullptr,
		.data16 = format == SELLChunkFormat::Delta16 && !nbrList16FR_.empty()
			? nbrList16FR_.data() + offset : nullptr,
		.counts = nbrCountFR_.empty() ? nullptr : nbrCountFR_.data(),
		.baseIdx = nbrChunkBaseIdxFR_[chunk],
		.chunk = chunk, .begin = begin, .end = end,
		.pitch = nbrChunkMaxCountFR_[chunk],
		.format = format
	};
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeWriteSpanRF(
	const uint32_t chunk) noexcept
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_R_);
	const uint64_t offset = nbrChunkOffsetsRF_[chunk];
	const SELLChunkFormat format = nbrChunkFormatRF_[chunk];

	return ChunkedSELLNeighborSpan_Write
	{
		.data32 = format == SELLChunkFormat::Abs32 && !nbrList32RF_.empty()
			? nbrList32RF_.data() + offset : nullptr,
		.data16 = format == SELLChunkFormat::Delta16 && !nbrList16RF_.empty()
			? nbrList16RF_.data() + offset : nullptr,
		.counts = nbrCountRF_.empty() ? nullptr : nbrCountRF_.data(),
		.baseIdx = nbrChunkBaseIdxRF_[chunk],
		.chunk = chunk, .begin = begin, .end = end,
		.pitch = nbrChunkMaxCountRF_[chunk],
		.format = format
	};
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeWriteSpanRB(
	const uint32_t chunk) noexcept
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_R_);
	const uint64_t offset = nbrChunkOffsetsRB_[chunk];
	const SELLChunkFormat format = nbrChunkFormatRB_[chunk];

	return ChunkedSELLNeighborSpan_Write
	{
		.data32 = format == SELLChunkFormat::Abs32 && !nbrList32RB_.empty()
			? nbrList32RB_.data() + offset : nullptr,
		.data16 = format == SELLChunkFormat::Delta16 && !nbrList16RB_.empty()
			? nbrList16RB_.data() + offset : nullptr,
		.counts = nbrCountRB_.empty() ? nullptr : nbrCountRB_.data(),
		.baseIdx = nbrChunkBaseIdxRB_[chunk],
		.chunk = chunk, .begin = begin, .end = end,
		.pitch = nbrChunkMaxCountRB_[chunk],
		.format = format
	};
}

ChunkedSELLNeighborSpan_Write NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeWriteSpanRR(
	const uint32_t chunk) noexcept
{
	const uint32_t begin = ChunkBegin(chunk);
	const uint32_t end = ChunkEnd(chunk, N_R_);
	const uint64_t offset = nbrChunkOffsetsRR_[chunk];
	const SELLChunkFormat format = nbrChunkFormatRR_[chunk];

	return ChunkedSELLNeighborSpan_Write
	{
		.data32 = format == SELLChunkFormat::Abs32 && !nbrList32RR_.empty()
			? nbrList32RR_.data() + offset : nullptr,
		.data16 = format == SELLChunkFormat::Delta16 && !nbrList16RR_.empty()
			? nbrList16RR_.data() + offset : nullptr,
		.counts = nbrCountRR_.empty() ? nullptr : nbrCountRR_.data(),
		.baseIdx = nbrChunkBaseIdxRR_[chunk],
		.chunk = chunk, .begin = begin, .end = end,
		.pitch = nbrChunkMaxCountRR_[chunk],
		.format = format
	};
}

void NeighborLists_ChunkedSELL_AdaptCompress_CPU::FinalizeChunkStorage(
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

					// (dict chunks keep their neighbors and lane masks in the dictionary, without per-lane storage)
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
