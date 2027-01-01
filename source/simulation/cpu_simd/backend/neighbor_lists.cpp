// neighbor_lists.cpp

// external
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tbb/parallel_for.h>
#include <tbb/partitioner.h>

// internal
#include "neighbor_lists.h"



using namespace Sim;

namespace
{
	void WriteChunkNeighborCounts(
		const uint32_t begin,
		const uint32_t* counts,
		std::vector<NeighborCount>& nbrCounts)
	{
		// query scratch includes zeroed inactive and tail lanes
		for (uint32_t lane = 0; lane != CPU::N_SIMD_WIDTH; lane++)
		{
			nbrCounts[begin + lane] = static_cast<NeighborCount>(counts[lane]);
		}
	}

	void ClearFluidChunks_Parallel(
		std::vector<NeighborCount>& nbrCountFF,
		std::vector<NeighborCount>& nbrCountFB,
		std::vector<NeighborCount>& nbrCountFR,
		std::vector<NbrChunk>& nbrChunksFF,
		std::vector<NbrChunk>& nbrChunksFB,
		std::vector<NbrChunk>& nbrChunksFR)
	{
		const uint32_t N_chunks = static_cast<uint32_t>(nbrChunksFF.size());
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
					nbrChunksFF[chunk] = NbrChunk{};
					nbrChunksFB[chunk] = NbrChunk{};
					nbrChunksFR[chunk] = NbrChunk{};
				}
			},
			tbb::auto_partitioner{}
		);
	}

	// writes the dictionary entries within the kernel radius of one particle to out, in dictionary order, returns their number
	uint32_t ReadDictNeighborsInRadius(
		const ChunkedDictNeighborSpan_Read& nbrChunk,
		const float xi, const float yi, const float zi,
		const float* xPosJ, const float* yPosJ, const float* zPosJ,
		const float kernelRadiusSqu,
		uint32_t* out) noexcept
	{
		uint32_t k = 0;
		for (uint32_t dictIdx = 0; dictIdx < nbrChunk.N_dict; dictIdx++)
		{
			const uint32_t j = nbrChunk.NbrIdx(dictIdx);
			const float dx = xi - xPosJ[j];
			const float dy = yi - yPosJ[j];
			const float dz = zi - zPosJ[j];

			// same distance test as in the query
			// (branch-free, every entry is written to the next slot and only a neighbor keeps it)
			const float distSqu = std::fmaf(dx, dx, std::fmaf(dy, dy, dz * dz));
			const bool isUsed = nbrChunk.IsDictEntryUsed(dictIdx);
			out[k] = j;
			k += (distSqu <= kernelRadiusSqu && isUsed) ? 1u : 0u;
		}
		return k;
	}

} // namespace anonymous

void NeighborLists_ChunkedDict_CPU_SIMD::Resize(
	const uint32_t N_F, const uint32_t N_B, const uint32_t N_R)
{
	N_F_ = N_F;
	N_B_ = N_B;
	N_R_ = N_R;

	const uint32_t N_chunks = ChunkNumTotal(N_F_);
	const uint32_t N_padded = Sim::CheckedPaddedLocalCount(
		N_F_, chunkWidth, "Chunked neighbor list particle count");

	// count arrays are padded, tail chunk still has a full SIMD width
	Base::ResizeScratchVector(nbrCountFF_, N_padded);
	Base::ResizeScratchVector(nbrCountFB_, N_padded);
	Base::ResizeScratchVector(nbrCountFR_, N_padded);
	nbrChunksFF_.resize(N_chunks);
	nbrChunksFB_.resize(N_chunks);
	nbrChunksFR_.resize(N_chunks);

	const uint32_t N_chunksR = ChunkNumTotal(N_R_);
	const uint32_t N_paddedR = Sim::CheckedPaddedLocalCount(
		N_R_, chunkWidth, "Chunked neighbor list rigid particle count");

	// count arrays are padded, tail chunk still has a full SIMD width
	Base::ResizeScratchVector(nbrCountRF_, N_paddedR);
	Base::ResizeScratchVector(nbrCountRB_, N_paddedR);
	Base::ResizeScratchVector(nbrCountRR_, N_paddedR);
	nbrChunksRF_.resize(N_chunksR);
	nbrChunksRB_.resize(N_chunksR);
	nbrChunksRR_.resize(N_chunksR);
}

void NeighborLists_ChunkedDict_CPU_SIMD::PrepareQueryWrite(
	const bool allFluidChunksWillBeWritten)
{
	// the dictionaries are dead until the query takes write blocks from the front of the dict pages again
	// (every N_DICT_PAGE_FREE_INTERVAL queries, the pages none of them used are freed)
	const uint64_t N_usedPages = (N_dictBlockBytes_ + N_DICT_PAGE_BYTES - 1u) / N_DICT_PAGE_BYTES;
	N_dictPagesUsedMax_ = std::max(N_dictPagesUsedMax_, N_usedPages);
	if (++N_queriesSinceDictPageFree_ >= N_DICT_PAGE_FREE_INTERVAL)
	{
		dictPages_.resize(std::min<uint64_t>(dictPages_.size(), N_dictPagesUsedMax_));
		N_dictPagesUsedMax_ = 0;
		N_queriesSinceDictPageFree_ = 0;
	}
	N_dictBlockBytes_ = 0;
	dictWriteBlocks_.clear();

	// the query only writes the chunks it visits
	if (allFluidChunksWillBeWritten) { return; }
	ClearFluidChunks_Parallel(
		nbrCountFF_, nbrCountFB_, nbrCountFR_,
		nbrChunksFF_, nbrChunksFB_, nbrChunksFR_);
}

void NeighborLists_ChunkedDict_CPU_SIMD::WriteFluidChunk(
	const uint32_t chunk,
	const ChunkedDictNeighborResult& nbrsFF,
	const ChunkedDictNeighborResult& nbrsFB,
	const ChunkedDictNeighborResult& nbrsFR)
{
	const uint32_t begin = ChunkBegin(chunk);
	WriteChunkNeighborCounts(begin, nbrsFF.counts, nbrCountFF_);
	WriteChunkNeighborCounts(begin, nbrsFB.counts, nbrCountFB_);
	WriteChunkNeighborCounts(begin, nbrsFR.counts, nbrCountFR_);

	nbrChunksFF_[chunk] = WriteDict(nbrsFF);
	nbrChunksFB_[chunk] = WriteDict(nbrsFB);
	nbrChunksFR_[chunk] = WriteDict(nbrsFR);

	DictWriteBlock& block = dictWriteBlocks_.local();
	block.N_dictBytesF += DictBytes(nbrChunksFF_[chunk].format, nbrChunksFF_[chunk].N_dict);
	block.N_dictBytesB += DictBytes(nbrChunksFB_[chunk].format, nbrChunksFB_[chunk].N_dict);
	block.N_dictBytesR += DictBytes(nbrChunksFR_[chunk].format, nbrChunksFR_[chunk].N_dict);
}

void NeighborLists_ChunkedDict_CPU_SIMD::WriteRigidChunk(
	const uint32_t chunk,
	const ChunkedDictNeighborResult& nbrsRF,
	const ChunkedDictNeighborResult& nbrsRB,
	const ChunkedDictNeighborResult& nbrsRR)
{
	const uint32_t begin = ChunkBegin(chunk);
	WriteChunkNeighborCounts(begin, nbrsRF.counts, nbrCountRF_);
	WriteChunkNeighborCounts(begin, nbrsRB.counts, nbrCountRB_);
	WriteChunkNeighborCounts(begin, nbrsRR.counts, nbrCountRR_);

	nbrChunksRF_[chunk] = WriteDict(nbrsRF);
	nbrChunksRB_[chunk] = WriteDict(nbrsRB);
	nbrChunksRR_[chunk] = WriteDict(nbrsRR);

	DictWriteBlock& block = dictWriteBlocks_.local();
	block.N_dictBytesR += DictBytes(nbrChunksRF_[chunk].format, nbrChunksRF_[chunk].N_dict);
	block.N_dictBytesR += DictBytes(nbrChunksRB_[chunk].format, nbrChunksRB_[chunk].N_dict);
	block.N_dictBytesR += DictBytes(nbrChunksRR_[chunk].format, nbrChunksRR_[chunk].N_dict);
}

uint8_t* NeighborLists_ChunkedDict_CPU_SIMD::AllocateDict(const uint32_t N_bytes)
{
	static_assert(N_DICT_WRITE_BLOCK_BYTES >= N_DICT_SIZE_MAX * N_DICT_PASS_NEIGHBORS
		* (sizeof(uint32_t) + sizeof(uint16_t)),
		"A dict write block must fit the largest dictionary.");
	static_assert(N_DICT_PAGE_BYTES % N_DICT_WRITE_BLOCK_BYTES == 0u,
		"Dict write blocks must tile the dict pages.");

	// the thread takes the next write block once its current one is full, adding a page once all pages are taken
	DictWriteBlock& block = dictWriteBlocks_.local();
	if (static_cast<uint64_t>(block.end - block.cursor) < N_bytes)
	{
		const std::lock_guard<std::mutex> lock(dictPagesMutex_);
		const uint64_t page = N_dictBlockBytes_ / N_DICT_PAGE_BYTES;
		// (pages are not value-initialized, the writing threads touch their blocks first)
		if (page == dictPages_.size())
		{
			dictPages_.push_back(std::make_unique_for_overwrite<uint8_t[]>(N_DICT_PAGE_BYTES));
		}
		uint8_t* blockBegin = dictPages_[page].get() + N_dictBlockBytes_ % N_DICT_PAGE_BYTES;
		block.cursor = blockBegin;
		block.end = blockBegin + N_DICT_WRITE_BLOCK_BYTES;
		N_dictBlockBytes_ += N_DICT_WRITE_BLOCK_BYTES;
	}

	uint8_t* dict = block.cursor;
	block.cursor += N_bytes;
	return dict;
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::PackDictPasses(
	const ChunkedDictNeighborResult& nbrs, DictPackScratch& scratch)
{
	// passes are opened one block at a time, each holds at least one neighbor
	constexpr uint32_t N_blockPasses = CPU::UInt8xSIMD::size;
	const uint64_t N_entriesMax = static_cast<uint64_t>(nbrs.N_distinct + N_blockPasses) * N_DICT_PASS_NEIGHBORS;
	Base::ResizeGrowScratchVector(scratch.order, nbrs.N_distinct);
	Base::ResizeGrowScratchVector(scratch.nbrIdxs, N_entriesMax);
	Base::ResizeGrowScratchVector(scratch.laneMasks, N_entriesMax);
	uint32_t* order = scratch.order.data();
	uint32_t* nbrIdxs = scratch.nbrIdxs.data();
	uint32_t* laneMasks = scratch.laneMasks.data();

	// neighbors of many lanes are packed first (stable counting sort by descending lane count)
	uint32_t orderOffsets[CPU::N_SIMD_WIDTH + 2]{};
	for (uint32_t n = 0; n < nbrs.N_distinct; n++)
	{
		assert(nbrs.distinctLaneMasks[n] != 0u && nbrs.distinctLaneMasks[n] < (1u << CPU::N_SIMD_WIDTH));
		orderOffsets[CPU::N_SIMD_WIDTH - std::popcount(nbrs.distinctLaneMasks[n]) + 1]++;
	}
	for (uint32_t k = 1; k < CPU::N_SIMD_WIDTH + 2; k++) { orderOffsets[k] += orderOffsets[k - 1]; }
	for (uint32_t n = 0; n < nbrs.N_distinct; n++)
	{
		order[orderOffsets[CPU::N_SIMD_WIDTH - std::popcount(nbrs.distinctLaneMasks[n])]++] = n;
	}

	// each neighbor joins the first pass that has all of its lanes free
	// (branch-free over one block of passes, neighbors that fit none of them stay for the next block)
	const CPU::UInt8xSIMD zeroU8(uint8_t{ 0 });
	uint32_t N_passes = 0;
	uint32_t N_left = nbrs.N_distinct;
	while (N_left > 0u)
	{
		// used lanes of the passes, one byte per pass for the lower and one for the upper 8 lanes
		CPU::UInt8xSIMD usedLanesLow = zeroU8;
		CPU::UInt8xSIMD usedLanesHigh = zeroU8;
		uint64_t openPasses = 0;
		uint64_t fullPasses = 0;
		uint8_t N_passNbrs[N_blockPasses]{};
		uint32_t* blockNbrIdxs = nbrIdxs + N_passes * N_DICT_PASS_NEIGHBORS;
		uint32_t* blockLaneMasks = laneMasks + N_passes * N_DICT_PASS_NEIGHBORS;
		std::fill_n(blockLaneMasks, N_blockPasses * N_DICT_PASS_NEIGHBORS, 0u);

		uint32_t N_next = 0;
		for (uint32_t k = 0; k < N_left; k++)
		{
			const uint32_t laneMask = nbrs.distinctLaneMasks[order[k]];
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

			const uint32_t dictIdx = pass * N_DICT_PASS_NEIGHBORS + N_passNbrs[pass]++;
			blockNbrIdxs[dictIdx] = nbrs.distinct[order[k]];
			blockLaneMasks[dictIdx] = laneMask;
			openPasses |= passBit;
			fullPasses |= static_cast<uint64_t>(N_passNbrs[pass] == N_DICT_PASS_NEIGHBORS) << pass;
		}
		N_passes += static_cast<uint32_t>(std::popcount(openPasses));
		N_left = N_next;
	}

	// unused entries repeat the first neighbor of their pass
	for (uint32_t pass = 0; pass < N_passes; pass++)
	{
		const uint32_t firstDictIdx = pass * N_DICT_PASS_NEIGHBORS;
		for (uint32_t dictIdx = firstDictIdx + 1u; dictIdx < firstDictIdx + N_DICT_PASS_NEIGHBORS; dictIdx++)
		{
			if (laneMasks[dictIdx] == 0u) { nbrIdxs[dictIdx] = nbrIdxs[firstDictIdx]; }
		}
	}

	return N_passes;
}

NbrChunk NeighborLists_ChunkedDict_CPU_SIMD::WriteDict(
	const ChunkedDictNeighborResult& nbrs)
{
	if (nbrs.N_distinct == 0u) { return NbrChunk{}; }
	if (nbrs.N_distinct > N_DICT_SIZE_MAX) [[unlikely]]
	{
		throw std::runtime_error(
			"Too many distinct neighbors in one chunk of a CPU neighbor list, particles may be clumped together.");
	}

	// sort the neighbors into shared passes, otherwise each neighbor is its own pass
	const uint32_t* nbrIdxs = nbrs.distinct;
	const uint32_t* laneMasks = nbrs.distinctLaneMasks;
	uint32_t N_passes = nbrs.N_distinct;
	if constexpr (N_DICT_PASS_NEIGHBORS > 1)
	{
		DictPackScratch& scratch = dictPackScratch_.local();
		N_passes = PackDictPasses(nbrs, scratch);
		nbrIdxs = scratch.nbrIdxs.data();
		laneMasks = scratch.laneMasks.data();
	}

	const uint32_t N_entries = N_passes * N_DICT_PASS_NEIGHBORS;
	uint32_t baseIdx2 = 0;
	const NbrChunkFormat format = ChooseChunkFormat(nbrs, baseIdx2);
	uint8_t* dict = AllocateDict(DictBytes(format, N_entries));
	if (format == NbrChunkFormat::Delta16)
	{
		uint16_t* deltas = reinterpret_cast<uint16_t*>(dict);
		for (uint32_t dictIdx = 0; dictIdx < N_entries; dictIdx++)
		{
			const uint32_t j = nbrIdxs[dictIdx];
			const bool isFirstGroup = (j - nbrs.minRef <= 0x7fffu);
			assert(j >= nbrs.minRef && (isFirstGroup || (j >= baseIdx2 && j - baseIdx2 <= 0x7fffu)));
			deltas[dictIdx] = static_cast<uint16_t>(isFirstGroup ? (j - nbrs.minRef) : ((j - baseIdx2) | 0x8000u));
		}
	}
	else
	{
		std::memcpy(dict, nbrIdxs, sizeof(uint32_t) * N_entries);
	}

	// write the low and high bits of the neighbor position that each lane uses in a shared pass
	if constexpr (N_DICT_PASS_NEIGHBORS > 1)
	{
		uint16_t* positionBits = reinterpret_cast<uint16_t*>(dict + DictEntryBytes(format) * N_entries);
		for (uint32_t pass = 0; pass < N_passes; pass++)
		{
			const uint32_t* passLaneMasks = laneMasks + pass * N_DICT_PASS_NEIGHBORS;
			positionBits[2 * pass] = static_cast<uint16_t>(passLaneMasks[1] | passLaneMasks[3]);
			positionBits[2 * pass + 1] = static_cast<uint16_t>(passLaneMasks[2] | passLaneMasks[3]);
		}
	}

	return NbrChunk
	{
		.dict = dict,
		.baseIdx = nbrs.minRef,
		.baseIdx2 = baseIdx2,
		.N_dict = static_cast<uint16_t>(N_entries),
		.format = format
	};
}

NeighborSpan NeighborLists_ChunkedDict_CPU_SIMD::FF(
	const uint32_t i,
	const float* xPosF, const float* yPosF, const float* zPosF,
	const float kernelRadiusSqu) const
{
	if (nbrCountFF_[i] == 0) [[unlikely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchFF_.local();
	const ChunkedDictNeighborSpan_Read nbrFF = FFChunk(ChunkOfParticle(i));
	out.resize(nbrFF.N_dict, boost::container::default_init);
	const uint32_t N_nbrs = ReadDictNeighborsInRadius(
		nbrFF, xPosF[i], yPosF[i], zPosF[i],
		xPosF, yPosF, zPosF, kernelRadiusSqu, out.data());

	return NeighborSpan{ out.data(), N_nbrs };
}

NeighborSpan NeighborLists_ChunkedDict_CPU_SIMD::RB(
	const uint32_t i,
	const float* xPosR, const float* yPosR, const float* zPosR,
	const float* xPosB, const float* yPosB, const float* zPosB,
	const float kernelRadiusSqu) const
{
	if (nbrCountRB_[i] == 0) [[likely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchRB_.local();
	const ChunkedDictNeighborSpan_Read nbrRB = RBChunk(ChunkOfParticle(i));
	out.resize(nbrRB.N_dict, boost::container::default_init);
	const uint32_t N_nbrs = ReadDictNeighborsInRadius(
		nbrRB, xPosR[i], yPosR[i], zPosR[i],
		xPosB, yPosB, zPosB, kernelRadiusSqu, out.data());

	return NeighborSpan{ out.data(), N_nbrs };
}

NeighborSpan NeighborLists_ChunkedDict_CPU_SIMD::RR(
	const uint32_t i,
	const float* xPosR, const float* yPosR, const float* zPosR,
	const uint32_t* bodyIdR,
	const float kernelRadiusSqu) const
{
	if (nbrCountRR_[i] == 0) [[likely]] { return NeighborSpan{ nullptr, 0 }; }

	auto& out = nbrScratchRR_.local();
	const ChunkedDictNeighborSpan_Read nbrRR = RRChunk(ChunkOfParticle(i));
	out.resize(nbrRR.N_dict, boost::container::default_init);
	const uint32_t N_inRadius = ReadDictNeighborsInRadius(
		nbrRR, xPosR[i], yPosR[i], zPosR[i],
		xPosR, yPosR, zPosR, kernelRadiusSqu, out.data());

	// keep the neighbors from other bodies
	uint32_t N_nbrs = 0;
	for (uint32_t k = 0; k < N_inRadius; k++)
	{
		const uint32_t j = out[k];
		out[N_nbrs] = j;
		N_nbrs += (bodyIdR[j] != bodyIdR[i]) ? 1u : 0u;
	}

	return NeighborSpan{ out.data(), N_nbrs };
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::CountFF(
	const uint32_t i) const
{
	return nbrCountFF_[i];
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::CountFB(
	const uint32_t i) const
{
	return nbrCountFB_[i];
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::CountFR(
	const uint32_t i) const
{
	return nbrCountFR_[i];
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::CountRF(
	const uint32_t i) const
{
	return nbrCountRF_[i];
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::CountRB(
	const uint32_t i) const
{
	return nbrCountRB_[i];
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::CountRR(
	const uint32_t i) const
{
	return nbrCountRR_[i];
}

const NeighborCount* NeighborLists_ChunkedDict_CPU_SIMD::CountsFF() const noexcept
{
	return nbrCountFF_.data();
}

const NeighborCount* NeighborLists_ChunkedDict_CPU_SIMD::CountsFB() const noexcept
{
	return nbrCountFB_.data();
}

const NeighborCount* NeighborLists_ChunkedDict_CPU_SIMD::CountsFR() const noexcept
{
	return nbrCountFR_.data();
}

const NeighborCount* NeighborLists_ChunkedDict_CPU_SIMD::CountsRF() const noexcept
{
	return nbrCountRF_.data();
}

const NeighborCount* NeighborLists_ChunkedDict_CPU_SIMD::CountsRB() const noexcept
{
	return nbrCountRB_.data();
}

const NeighborCount* NeighborLists_ChunkedDict_CPU_SIMD::CountsRR() const noexcept
{
	return nbrCountRR_.data();
}

Mem::ParticleClassMemUsage
NeighborLists_ChunkedDict_CPU_SIMD::GetMemUsage() const
{
	Mem::MemUsage usageF{};
	Mem::MemUsage usageB{};
	Mem::MemUsage usageR{};

	// FF neighbor list memory usage
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrCountFF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(nbrChunksFF_));

	// FB neighbor list memory usage
	Mem::Add(usageB, Mem::MemUsageOf_Vector(nbrCountFB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(nbrChunksFB_));

	// FR neighbor list memory usage
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrCountFR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunksFR_));

	// RF neighbor list memory usage
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrCountRF_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunksRF_));

	// RB neighbor list memory usage
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrCountRB_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunksRB_));

	// RR neighbor list memory usage
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrCountRR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(nbrChunksRR_));

	// dictionary memory usage
	// (the unused rest of the shared dict pages only counts as allocated, in the fluid-side bucket)
	uint64_t N_dictBytesF = 0;
	uint64_t N_dictBytesB = 0;
	uint64_t N_dictBytesR = 0;
	for (const DictWriteBlock& block : dictWriteBlocks_)
	{
		N_dictBytesF += block.N_dictBytesF;
		N_dictBytesB += block.N_dictBytesB;
		N_dictBytesR += block.N_dictBytesR;
	}
	const uint64_t N_dictPageBytes = dictPages_.size() * N_DICT_PAGE_BYTES;
	Mem::Add(usageF, Mem::MemUsageOf_Vector(dictPages_));
	Mem::Add(usageF, Mem::MemUsage{ N_dictBytesF, N_dictPageBytes - N_dictBytesB - N_dictBytesR });
	Mem::Add(usageB, Mem::MemUsage{ N_dictBytesB, N_dictBytesB });
	Mem::Add(usageR, Mem::MemUsage{ N_dictBytesR, N_dictBytesR });

	return { usageF, usageB, usageR };
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::ChunkNumTotal() const noexcept
{
	return ChunkNumTotal(N_F_);
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::ChunkNumTotalRigid() const noexcept
{
	return ChunkNumTotal(N_R_);
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::ChunkOfParticle(
	const uint32_t i) noexcept
{
	return i / chunkWidth;
}

uint32_t NeighborLists_ChunkedDict_CPU_SIMD::ChunkNumTotal(
	const uint32_t N_sources) noexcept
{
	return (N_sources == 0u) ? 0u : ((N_sources - 1u) / chunkWidth) + 1u;
}

NbrChunkFormat NeighborLists_ChunkedDict_CPU_SIMD::ChooseChunkFormat(
	const ChunkedDictNeighborResult& nbrs, uint32_t& baseIdx2) noexcept
{
	// all neighbors within 15-bit reach of the lowest one form the first group
	baseIdx2 = nbrs.minRef;
	if (nbrs.maxRef - nbrs.minRef <= 0x7fffu) { return NbrChunkFormat::Delta16; }

	// the rest form the second group, which needs to be within 15-bit reach of its own lowest one
	baseIdx2 = std::numeric_limits<uint32_t>::max();
	for (uint32_t n = 0; n < nbrs.N_distinct; n++)
	{
		const uint32_t j = nbrs.distinct[n];
		if (j - nbrs.minRef > 0x7fffu) { baseIdx2 = std::min(baseIdx2, j); }
	}

	const bool canUseDelta16 = nbrs.maxRef - baseIdx2 <= 0x7fffu;
	return canUseDelta16 ? NbrChunkFormat::Delta16 : NbrChunkFormat::Abs32;
}
