// neighbor_lists.h
#pragma once

// external
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <tbb/enumerable_thread_specific.h>

// internal
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/CPU/simd.h"



// TODO: make these used the params based on heuristic expected values?
static constexpr uint32_t N_PER_SCRATCH_INLINE_FF = 64;
static constexpr uint32_t N_PER_SCRATCH_INLINE_FB = 48;
static constexpr uint32_t N_PER_SCRATCH_INLINE_FR = 48;
static constexpr uint32_t N_PER_SCRATCH_INLINE_RF = 48;
static constexpr uint32_t N_PER_SCRATCH_INLINE_RB = 48;
static constexpr uint32_t N_PER_SCRATCH_INLINE_RR = 48;

namespace Sim
{
	enum class SELLChunkFormat : uint8_t
	{
		Delta16,
		Abs32
	};

	enum class SELLDictChunkFormat : uint8_t
	{
		DictDelta16x2, // uint16 offsets from the base index of a low or a high group
		DictAbs32
	};

	// TODO: use uint8_t instead?
	using SELLNeighborCount = uint16_t;

	// max distinct neighbors of a dict chunk
	static constexpr uint32_t N_SELL_DICT_SIZE_MAX = 256;

	// one bit per SIMD lane, set for the lanes that have a dict entry as neighbor
	using SELLLaneMask = std::conditional_t<CPU::N_SIMD_WIDTH == 16, uint16_t, uint8_t>;

	// byte size of one dict entry, without its lane mask
	inline uint32_t SELLDictEntryBytes(SELLDictChunkFormat dictFormat) noexcept
	{
		return (dictFormat == SELLDictChunkFormat::DictAbs32)
			? static_cast<uint32_t>(sizeof(uint32_t))
			: static_cast<uint32_t>(sizeof(uint16_t));
	}

	// byte size of a dict chunk's dictionary and lane masks, rounded up to whole uint32 for alignment
	inline uint32_t SELLDictBytes(SELLDictChunkFormat dictFormat, uint32_t N_entries) noexcept
	{
		const uint32_t N_entryBytes = SELLDictEntryBytes(dictFormat)
			+ static_cast<uint32_t>(sizeof(SELLLaneMask));
		return (N_entries * N_entryBytes + 3u) & ~3u;
	}

	struct NeighborSpan
	{
		const uint32_t* data = nullptr;
		uint32_t N = 0;
	};

	// read-view used in the neighbor retrieval (e.g. solver kernels)
	struct ChunkedSELLNeighborSpan_Read
	{
		const uint32_t* data32 = nullptr;
		const uint16_t* data16 = nullptr;
		const SELLNeighborCount* counts = nullptr;
		uint32_t baseIdx = 0; // base index of the chunk, used for delta-encoded neighbors
		uint32_t baseIdx2 = 0; // base index of the high group of a DictDelta16x2 dictionary
		uint32_t N_dictLow = 0; // its low group fills the dictionary positions below this one
		uint32_t chunk = 0;
		uint32_t begin = 0;
		uint32_t end = 0;
		uint32_t pitch = 0;
		SELLChunkFormat format = SELLChunkFormat::Abs32;
		const uint8_t* dict = nullptr; // distinct neighbors of a dict chunk, nullptr for a normal chunk
		SELLDictChunkFormat dictFormat = SELLDictChunkFormat::DictAbs32;
		uint32_t N_dict = 0; // dictionary entries of a dict chunk
		const uint8_t* dictLaneMasks = nullptr; // SELLLaneMask of each dict entry, after the dictionary

		// lanes that have the neighbor at a position in the dictionary
		uint32_t ReadDictLaneMask(uint32_t dictIdx) const noexcept
		{
			SELLLaneMask laneMask = 0;
			std::memcpy(&laneMask, dictLaneMasks + sizeof(laneMask) * dictIdx, sizeof(laneMask));
			return laneMask;
		}

		// neighbor at a position in the dictionary of a dict chunk
		uint32_t ReadDictNeighborIdx(uint32_t dictIdx) const noexcept
		{
			if (dictFormat == SELLDictChunkFormat::DictDelta16x2)
			{
				uint16_t delta = 0;
				std::memcpy(&delta, dict + sizeof(delta) * dictIdx, sizeof(delta));
				return (dictIdx < N_dictLow ? baseIdx : baseIdx2) + static_cast<uint32_t>(delta);
			}

			uint32_t idx = 0;
			std::memcpy(&idx, dict + sizeof(idx) * dictIdx, sizeof(idx));
			return idx;
		}

		uint32_t ReadNeighborIdx(uint32_t lane, uint32_t k) const noexcept
		{
			assert(!dict);
			const uint64_t linearIdx = static_cast<uint64_t>(k) * CPU::N_SIMD_WIDTH + lane;

			if (format == SELLChunkFormat::Delta16)
			{
				return baseIdx + static_cast<uint32_t>(data16[linearIdx]);
			}

			return data32[linearIdx];
		}

		CPU::UInt32xSIMD LoadNeighborIdx32xSIMD(uint32_t k) const noexcept
		{
			assert(!dict);
			const uint64_t linearIdx = static_cast<uint64_t>(k) * CPU::N_SIMD_WIDTH;

			if (format == SELLChunkFormat::Delta16)
			{
				return CPU::LoadUInt16AsUInt32xSIMD(data16 + linearIdx)
					+ CPU::SetUInt32xSIMD(baseIdx);
			}

			return CPU::LoadUInt32xSIMD(data32 + linearIdx);
		}
	};

	// write-view used in the neighbor search (e.g. fill-queries)
	struct ChunkedSELLNeighborSpan_Write
	{
		uint32_t* data32 = nullptr;
		uint16_t* data16 = nullptr;
		const SELLNeighborCount* counts = nullptr;
		uint32_t baseIdx = 0; // base index of the chunk, used for delta-encoded neighbors
		uint32_t baseIdx2 = 0; // base index of the high group of a DictDelta16x2 dictionary
		uint32_t N_dictLow = 0; // those of the low group of a DictDelta16x2 dictionary
		uint32_t chunk = 0;
		uint32_t begin = 0;
		uint32_t end = 0;
		uint32_t pitch = 0;
		SELLChunkFormat format = SELLChunkFormat::Abs32;
		uint8_t* dict = nullptr; // distinct neighbors of a dict chunk, nullptr for a normal chunk
		SELLDictChunkFormat dictFormat = SELLDictChunkFormat::DictAbs32;
		uint32_t N_dictMax = 0; // dictionary size fixed by the count-query
		uint32_t N_dict = 0; // dictionary entries written so far
		uint8_t* dictLaneMasks = nullptr; // SELLLaneMask of each dict entry, after the dictionary

		// stores the lanes that have the neighbor at a position in the dictionary
		void StoreDictLaneMask(uint32_t dictIdx, uint32_t laneMask) const noexcept
		{
			const SELLLaneMask dictLaneMask = static_cast<SELLLaneMask>(laneMask);
			std::memcpy(dictLaneMasks + sizeof(dictLaneMask) * dictIdx, &dictLaneMask, sizeof(dictLaneMask));
		}

		// adds neighbor j to the dictionary of a dict chunk and returns its position for StoreDictLaneMask()
		uint32_t RegisterNeighbor(uint32_t j)
		{
			assert(dict);
			if (N_dict >= N_dictMax) [[unlikely]]
			{
				throw std::runtime_error(
					"ChunkedSELL dict fill exceeded the chunk neighbor dictionary.");
			}

			uint32_t dictIdx = N_dict;
			if (dictFormat == SELLDictChunkFormat::DictDelta16x2)
			{
				// low group fills the dictionary from the front, high group from the back
				const bool isLow = (j - baseIdx <= 0xffffu);
				assert(j >= baseIdx && (isLow || (j >= baseIdx2 && j - baseIdx2 <= 0xffffu)));
				dictIdx = isLow ? N_dictLow++ : N_dictMax - 1u - (N_dict - N_dictLow);
				const uint16_t delta = static_cast<uint16_t>(j - (isLow ? baseIdx : baseIdx2));
				std::memcpy(dict + sizeof(delta) * dictIdx, &delta, sizeof(delta));
			}
			else
			{
				std::memcpy(dict + sizeof(j) * dictIdx, &j, sizeof(j));
			}

			N_dict++;
			return dictIdx;
		}

		void StoreNeighbor(uint32_t lane, uint32_t k, uint32_t j) const noexcept
		{
			assert(!dict);
			const uint64_t linearIdx = static_cast<uint64_t>(k) * CPU::N_SIMD_WIDTH + lane;

			if (format == SELLChunkFormat::Delta16)
			{
				assert(j >= baseIdx && j - baseIdx <= 0xffffu);
				data16[linearIdx] = static_cast<uint16_t>(j - baseIdx);
			}
			else
			{
				data32[linearIdx] = j;
			}
		}
	};

	struct ChunkedSELLNeighborCountResult
	{
		const uint32_t* counts;
		uint32_t minRef;
		uint32_t maxRef;
		uint32_t N_distinct = 0; // distinct neighbors of the chunk, 0 if the query does not track them
		const uint32_t* distinct = nullptr; // their indices, up to N_SELL_DICT_SIZE_MAX
		const uint32_t* distinctLaneMasks = nullptr; // the lanes of each of them, nullptr leaves the chunk a normal chunk
	};

	class NeighborLists_ChunkedSELL_AdaptCompress_CPU final
	{
	public:

		void Resize(uint32_t N_F, uint32_t N_B, uint32_t N_R);

		// lays out the chunk neighbor storage from the counts of the count-query
		void Finalize_Count();

		// gets a "span" of the list of neighbors for a source particle i
		// (they point to per-thread scratch space that the next call overwrites)
		NeighborSpan FF(uint32_t i) const;
		NeighborSpan FB(uint32_t i) const;
		NeighborSpan FR(uint32_t i) const;
		NeighborSpan RF(uint32_t i) const;
		NeighborSpan RB(uint32_t i) const;
		NeighborSpan RR(uint32_t i) const;

		uint32_t CountFF(uint32_t i) const;
		uint32_t CountFB(uint32_t i) const;
		uint32_t CountFR(uint32_t i) const;
		uint32_t CountRF(uint32_t i) const;
		uint32_t CountRB(uint32_t i) const;
		uint32_t CountRR(uint32_t i) const;

		// stats
		Mem::ParticleClassMemUsage GetMemUsage() const;

		uint32_t ChunkNumTotal() const noexcept;
		ChunkedSELLNeighborSpan_Read FFChunk(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Read FBChunk(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Read FRChunk(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Write FFChunkWrite(uint32_t chunk) noexcept;
		ChunkedSELLNeighborSpan_Write FBChunkWrite(uint32_t chunk) noexcept;
		ChunkedSELLNeighborSpan_Write FRChunkWrite(uint32_t chunk) noexcept;

		uint32_t ChunkNumTotalRigid() const noexcept;
		ChunkedSELLNeighborSpan_Read RFChunk(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Read RBChunk(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Read RRChunk(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Write RFChunkWrite(uint32_t chunk) noexcept;
		ChunkedSELLNeighborSpan_Write RBChunkWrite(uint32_t chunk) noexcept;
		ChunkedSELLNeighborSpan_Write RRChunkWrite(uint32_t chunk) noexcept;

		void FinishFFChunkWrite(uint32_t chunk, const uint32_t* writtenCounts);
		void FinishFBChunkWrite(uint32_t chunk, const uint32_t* writtenCounts);
		void FinishFRChunkWrite(uint32_t chunk, const uint32_t* writtenCounts);
		void FinishRFChunkWrite(uint32_t chunk, const uint32_t* writtenCounts);
		void FinishRBChunkWrite(uint32_t chunk, const uint32_t* writtenCounts);
		void FinishRRChunkWrite(uint32_t chunk, const uint32_t* writtenCounts);

		void PrepareFluidCountWrite(bool allChunksWillBeWritten);
		void CommitFluidChunkCounts(
			uint32_t chunk,
			const ChunkedSELLNeighborCountResult& countsFF,
			const ChunkedSELLNeighborCountResult& countsFB,
			const ChunkedSELLNeighborCountResult& countsFR);
		// (the rigid count-query writes every chunk)
		void CommitRigidChunkCounts(
			uint32_t chunk,
			const ChunkedSELLNeighborCountResult& countsRF,
			const ChunkedSELLNeighborCountResult& countsRB,
			const ChunkedSELLNeighborCountResult& countsRR);

	private:

		// metadata
		uint32_t N_F_ = 0;
		uint32_t N_B_ = 0;
		uint32_t N_R_ = 0;

		// compressed chunked SELL neighbor storage
		// (for fluid source particles)
		std::vector<SELLNeighborCount> nbrCountFF_; // per-particle neighbor count
		std::vector<SELLNeighborCount> nbrCountFB_;
		std::vector<SELLNeighborCount> nbrCountFR_;
		std::vector<SELLNeighborCount> nbrChunkMaxCountFF_; // per-chunk max neighbor count (pitch used for chunk length)
		std::vector<SELLNeighborCount> nbrChunkMaxCountFB_;
		std::vector<SELLNeighborCount> nbrChunkMaxCountFR_;
		std::vector<uint32_t> nbrChunkBaseIdxFF_; // per-chunk base index used for delta storage
		std::vector<uint32_t> nbrChunkBaseIdxFB_;
		std::vector<uint32_t> nbrChunkBaseIdxFR_;
		std::vector<SELLChunkFormat> nbrChunkFormatFF_; // per-chunk storage format
		std::vector<SELLChunkFormat> nbrChunkFormatFB_;
		std::vector<SELLChunkFormat> nbrChunkFormatFR_;
		std::vector<uint64_t> nbrChunkOffsetsFF_; // per-chunk starting index into the selected format buffer
		std::vector<uint64_t> nbrChunkOffsetsFB_;
		std::vector<uint64_t> nbrChunkOffsetsFR_;
		std::vector<uint16_t> nbrChunkDictSizeFF_; // per-chunk number of distinct neighbors of dict chunks, 0 for normal chunks
		std::vector<SELLDictChunkFormat> nbrChunkDictFormatFF_; // per-chunk dictionary format of dict chunks
		std::vector<uint16_t> nbrChunkDictLowFF_; // per-chunk low group size of DictDelta16x2 dictionaries
		std::vector<uint32_t> nbrChunkBaseIdx2FF_; // per-chunk base index of their high group
		std::vector<uint8_t*> nbrChunkDictFF_; // per-chunk dictionary of dict chunks, in nbrDictPagesFF_
		std::vector<std::unique_ptr<uint8_t[]>> nbrDictPagesFF_; // dictionaries of the dict chunks, in write blocks of the count-query
		std::vector<uint16_t> nbrList16FF_;
		std::vector<uint16_t> nbrList16FB_;
		std::vector<uint16_t> nbrList16FR_;
		std::vector<uint32_t> nbrList32FF_;
		std::vector<uint32_t> nbrList32FB_;
		std::vector<uint32_t> nbrList32FR_;

		// compressed chunked SELL neighbor storage
		// (for rigid source particles)
		std::vector<SELLNeighborCount> nbrCountRF_; // per-particle neighbor count
		std::vector<SELLNeighborCount> nbrCountRB_;
		std::vector<SELLNeighborCount> nbrCountRR_;
		std::vector<SELLNeighborCount> nbrChunkMaxCountRF_; // per-chunk max neighbor count (pitch used for chunk length)
		std::vector<SELLNeighborCount> nbrChunkMaxCountRB_;
		std::vector<SELLNeighborCount> nbrChunkMaxCountRR_;
		std::vector<uint32_t> nbrChunkBaseIdxRF_; // per-chunk base index used for delta storage
		std::vector<uint32_t> nbrChunkBaseIdxRB_;
		std::vector<uint32_t> nbrChunkBaseIdxRR_;
		std::vector<SELLChunkFormat> nbrChunkFormatRF_; // per-chunk storage format
		std::vector<SELLChunkFormat> nbrChunkFormatRB_;
		std::vector<SELLChunkFormat> nbrChunkFormatRR_;
		std::vector<uint64_t> nbrChunkOffsetsRF_; // per-chunk starting index into the selected format buffer
		std::vector<uint64_t> nbrChunkOffsetsRB_;
		std::vector<uint64_t> nbrChunkOffsetsRR_;
		std::vector<uint16_t> nbrList16RF_;
		std::vector<uint16_t> nbrList16RB_;
		std::vector<uint16_t> nbrList16RR_;
		std::vector<uint32_t> nbrList32RF_;
		std::vector<uint32_t> nbrList32RB_;
		std::vector<uint32_t> nbrList32RR_;

		// thread-local neighbor scratch for contiguous access
		mutable tbb::enumerable_thread_specific<boost::container::small_vector<
			uint32_t, N_PER_SCRATCH_INLINE_FF>> nbrScratchFF_;
		mutable tbb::enumerable_thread_specific<boost::container::small_vector<
			uint32_t, N_PER_SCRATCH_INLINE_FB>> nbrScratchFB_;
		mutable tbb::enumerable_thread_specific<boost::container::small_vector<
			uint32_t, N_PER_SCRATCH_INLINE_FR>> nbrScratchFR_;
		mutable tbb::enumerable_thread_specific<boost::container::small_vector<
			uint32_t, N_PER_SCRATCH_INLINE_RF>> nbrScratchRF_;
		mutable tbb::enumerable_thread_specific<boost::container::small_vector<
			uint32_t, N_PER_SCRATCH_INLINE_RB>> nbrScratchRB_;
		mutable tbb::enumerable_thread_specific<boost::container::small_vector<
			uint32_t, N_PER_SCRATCH_INLINE_RR>> nbrScratchRR_;

		// per-thread write blocks of the count-query, taken from the front of the dict pages
		struct DictWriteBlock
		{
			uint8_t* cursor = nullptr;
			uint8_t* end = nullptr;
		};
		tbb::enumerable_thread_specific<DictWriteBlock> dictWriteBlocksFF_;
		std::mutex dictPagesMutexFF_; // guards nbrDictPagesFF_ and N_dictBlockBytesFF_ while the count-query takes blocks
		uint64_t N_dictBlockBytesFF_ = 0; // bytes of the write blocks taken so far
		uint64_t N_dictPagesUsedMaxFF_ = 0; // most dict pages a count-query used since the last freeing check
		uint32_t N_countQueriesSinceDictPageFreeFF_ = 0; // count-queries since the last freeing check

		// misc
		static constexpr uint32_t chunkWidth = CPU::N_SIMD_WIDTH;
		static constexpr float extraAllocCapacityPct_ = 4.0f; // TODO: fine-tune
		static constexpr uint64_t N_DICT_WRITE_BLOCK_BYTES = 256ull * 1024ull;
		static constexpr uint64_t N_DICT_PAGE_BYTES = 8ull * 1024ull * 1024ull;
		static constexpr uint32_t N_DICT_PAGE_FREE_INTERVAL = 64; // count-queries a dict page has to stay unused before it is freed

		// helpers
		static uint32_t ChunkOfParticle(uint32_t i) noexcept;
		static uint32_t LaneOfParticle(uint32_t i) noexcept;
		static uint32_t ChunkBegin(uint32_t chunk) noexcept;
		static uint32_t ChunkEnd(uint32_t chunk, uint32_t N_sources) noexcept;
		static uint32_t ChunkNumTotal(uint32_t N_sources) noexcept;
		static SELLChunkFormat ChooseChunkFormat(uint32_t pitch, uint32_t minRef, uint32_t maxRef) noexcept;
		static bool SplitDictDelta16x2(
			const ChunkedSELLNeighborCountResult& counts, uint32_t& N_dictLow, uint32_t& baseIdx2) noexcept;
		static uint64_t ChunkStorageSize(uint32_t pitch) noexcept;

		uint8_t* AllocateDictFF(uint32_t N_bytes);

		ChunkedSELLNeighborSpan_Read MakeReadSpanFF(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Read MakeReadSpanFB(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Read MakeReadSpanFR(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Write MakeWriteSpanFF(uint32_t chunk) noexcept;
		ChunkedSELLNeighborSpan_Write MakeWriteSpanFB(uint32_t chunk) noexcept;
		ChunkedSELLNeighborSpan_Write MakeWriteSpanFR(uint32_t chunk) noexcept;
		ChunkedSELLNeighborSpan_Read MakeReadSpanRF(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Read MakeReadSpanRB(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Read MakeReadSpanRR(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Write MakeWriteSpanRF(uint32_t chunk) noexcept;
		ChunkedSELLNeighborSpan_Write MakeWriteSpanRB(uint32_t chunk) noexcept;
		ChunkedSELLNeighborSpan_Write MakeWriteSpanRR(uint32_t chunk) noexcept;

		void FinalizeChunkStorage(
			uint32_t N_sources,
			const std::vector<SELLNeighborCount>& nbrChunkMaxCount,
			const std::vector<SELLChunkFormat>& nbrChunkFormat,
			const std::vector<uint16_t>* nbrChunkDictSize, // nullptr without dict chunks
			std::vector<uint64_t>& nbrChunkOffsets,
			std::vector<uint16_t>& nbrList16,
			std::vector<uint32_t>& nbrList32) const;
	};

	// per-chunk read views, defined inline for the solver kernels

	inline uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::ChunkBegin(
		const uint32_t chunk) noexcept
	{
		return chunk * chunkWidth;
	}

	inline uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU::ChunkEnd(
		const uint32_t chunk, const uint32_t N_sources) noexcept
	{
		return std::min(ChunkBegin(chunk) + chunkWidth, N_sources);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::FFChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpanFF(chunk);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::FBChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpanFB(chunk);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::FRChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpanFR(chunk);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeReadSpanFF(
		const uint32_t chunk) const noexcept
	{
		const uint32_t begin = ChunkBegin(chunk);
		const uint32_t end = ChunkEnd(chunk, N_F_);
		const uint64_t offset = nbrChunkOffsetsFF_[chunk];
		const SELLChunkFormat format = nbrChunkFormatFF_[chunk];
		const bool isDict = nbrChunkDictSizeFF_[chunk] > 0u;

		return ChunkedSELLNeighborSpan_Read
		{
			.data32 = !isDict && format == SELLChunkFormat::Abs32 && !nbrList32FF_.empty()
				? nbrList32FF_.data() + offset : nullptr,
			.data16 = !isDict && format == SELLChunkFormat::Delta16 && !nbrList16FF_.empty()
				? nbrList16FF_.data() + offset : nullptr,
			.counts = nbrCountFF_.empty() ? nullptr : nbrCountFF_.data(),
			.baseIdx = nbrChunkBaseIdxFF_[chunk],
			.baseIdx2 = nbrChunkBaseIdx2FF_[chunk],
			.N_dictLow = nbrChunkDictLowFF_[chunk],
			.chunk = chunk, .begin = begin, .end = end,
			.pitch = nbrChunkMaxCountFF_[chunk],
			.format = format,
			.dict = isDict ? nbrChunkDictFF_[chunk] : nullptr,
			.dictFormat = nbrChunkDictFormatFF_[chunk],
			.N_dict = nbrChunkDictSizeFF_[chunk],
			.dictLaneMasks = isDict
				? nbrChunkDictFF_[chunk]
					+ SELLDictEntryBytes(nbrChunkDictFormatFF_[chunk]) * nbrChunkDictSizeFF_[chunk]
				: nullptr
		};
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeReadSpanFB(
		const uint32_t chunk) const noexcept
	{
		const uint32_t begin = ChunkBegin(chunk);
		const uint32_t end = ChunkEnd(chunk, N_F_);
		const uint64_t offset = nbrChunkOffsetsFB_[chunk];
		const SELLChunkFormat format = nbrChunkFormatFB_[chunk];

		return ChunkedSELLNeighborSpan_Read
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

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeReadSpanFR(
		const uint32_t chunk) const noexcept
	{
		const uint32_t begin = ChunkBegin(chunk);
		const uint32_t end = ChunkEnd(chunk, N_F_);
		const uint64_t offset = nbrChunkOffsetsFR_[chunk];
		const SELLChunkFormat format = nbrChunkFormatFR_[chunk];

		return ChunkedSELLNeighborSpan_Read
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

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::RFChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpanRF(chunk);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::RBChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpanRB(chunk);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::RRChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpanRR(chunk);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeReadSpanRF(
		const uint32_t chunk) const noexcept
	{
		const uint32_t begin = ChunkBegin(chunk);
		const uint32_t end = ChunkEnd(chunk, N_R_);
		const uint64_t offset = nbrChunkOffsetsRF_[chunk];
		const SELLChunkFormat format = nbrChunkFormatRF_[chunk];

		return ChunkedSELLNeighborSpan_Read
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

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeReadSpanRB(
		const uint32_t chunk) const noexcept
	{
		const uint32_t begin = ChunkBegin(chunk);
		const uint32_t end = ChunkEnd(chunk, N_R_);
		const uint64_t offset = nbrChunkOffsetsRB_[chunk];
		const SELLChunkFormat format = nbrChunkFormatRB_[chunk];

		return ChunkedSELLNeighborSpan_Read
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

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU::MakeReadSpanRR(
		const uint32_t chunk) const noexcept
	{
		const uint32_t begin = ChunkBegin(chunk);
		const uint32_t end = ChunkEnd(chunk, N_R_);
		const uint64_t offset = nbrChunkOffsetsRR_[chunk];
		const SELLChunkFormat format = nbrChunkFormatRR_[chunk];

		return ChunkedSELLNeighborSpan_Read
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

} // namespace Sim
