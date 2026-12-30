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
#include <vector>
#include <boost/container/small_vector.hpp>
#include <tbb/enumerable_thread_specific.h>

// internal
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/cpu_simd/simd.h"



// TODO: make these used the params based on heuristic expected values?
static constexpr uint32_t N_PER_SCRATCH_INLINE_FF = 64;
static constexpr uint32_t N_PER_SCRATCH_INLINE_FB = 48;
static constexpr uint32_t N_PER_SCRATCH_INLINE_FR = 48;

namespace Sim
{
	enum class SELLChunkFormat : uint8_t
	{
		Delta16,
		Abs32
	};

	enum class SELLDictChunkFormat : uint8_t
	{
		DictDelta16x2, // 15-bit offsets from one of two base indices, the top bit selects the second
		DictAbs32
	};

	// TODO: use uint8_t instead?
	using SELLNeighborCount = uint16_t;

	// max distinct neighbors of a dict chunk
	static constexpr uint32_t N_SELL_DICT_SIZE_MAX = 256;

	// max neighbors that one pass over a dict chunk computes in disjoint SIMD lanes
	// (shared passes are only faster at 16 lanes)
	static constexpr uint32_t N_SELL_DICT_PASS_NEIGHBORS = (CPU::N_SIMD_WIDTH == 16) ? 4 : 1;
	static_assert(N_SELL_DICT_PASS_NEIGHBORS == 1 || N_SELL_DICT_PASS_NEIGHBORS == 4,
		"SELLDictPass holds the members of one or four neighbors.");

	// byte size of one dict entry
	inline uint32_t SELLDictEntryBytes(SELLDictChunkFormat dictFormat) noexcept
	{
		return (dictFormat == SELLDictChunkFormat::DictAbs32)
			? static_cast<uint32_t>(sizeof(uint32_t))
			: static_cast<uint32_t>(sizeof(uint16_t));
	}

	// byte size of a dict chunk's dictionary and lane masks, rounded up to whole uint32 for alignment
	// (two lane masks per shared pass, the low and high bits of the neighbor position 0 to 3 that each lane uses)
	inline uint32_t SELLDictBytes(SELLDictChunkFormat dictFormat, uint32_t N_entries) noexcept
	{
		const uint32_t N_laneMasks = (N_SELL_DICT_PASS_NEIGHBORS > 1) ? 2u * N_entries / N_SELL_DICT_PASS_NEIGHBORS : 0u;
		return (N_entries * SELLDictEntryBytes(dictFormat)
			+ N_laneMasks * static_cast<uint32_t>(sizeof(uint16_t)) + 3u) & ~3u;
	}

	// neighbors of one pass over a dict chunk
	struct SELLDictPass
	{
		// (separate members instead of arrays, which MSVC keeps on the stack)
		uint32_t j0;
		uint32_t j1, j2, j3; // only set for shared passes, like their lane masks
		uint32_t laneMask1, laneMask2, laneMask3; // 0 for unused entries

		// loads a neighbor property, the first neighbor fills all lanes the others leave free
		XSIMD_INLINE CPU::Float32xSIMD LoadFloat32xSIMD(const float* p) const noexcept
		{
			CPU::Float32xSIMD v = CPU::SetFloat32xSIMD(p[j0]);
			if constexpr (N_SELL_DICT_PASS_NEIGHBORS > 1)
			{
				v = CPU::SetMaskedFloat32xSIMD(v, laneMask1, p[j1]);
				v = CPU::SetMaskedFloat32xSIMD(v, laneMask2, p[j2]);
				v = CPU::SetMaskedFloat32xSIMD(v, laneMask3, p[j3]);
			}
			return v;
		}
	};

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
		uint32_t baseIdx2 = 0; // second base index of a DictDelta16x2 dictionary
		uint32_t chunk = 0;
		uint32_t begin = 0;
		uint32_t end = 0;
		uint32_t pitch = 0;
		SELLChunkFormat format = SELLChunkFormat::Abs32;
		const uint8_t* dict = nullptr; // distinct neighbors of a dict chunk, nullptr for a normal chunk
		SELLDictChunkFormat dictFormat = SELLDictChunkFormat::DictAbs32;
		uint32_t N_dict = 0; // dictionary entries of a dict chunk, including the unused ones of its passes
		const uint8_t* dictLaneMasks = nullptr; // uint16 lane masks of its passes, after the dictionary

		// neighbor at a position in the dictionary of a dict chunk
		uint32_t ReadDictNeighborIdx(uint32_t dictIdx) const noexcept
		{
			if (dictFormat == SELLDictChunkFormat::DictDelta16x2)
			{
				uint16_t delta = 0;
				std::memcpy(&delta, dict + sizeof(delta) * dictIdx, sizeof(delta));
				return ((delta & 0x8000u) ? baseIdx2 : baseIdx) + (delta & 0x7fffu);
			}

			uint32_t idx = 0;
			std::memcpy(&idx, dict + sizeof(idx) * dictIdx, sizeof(idx));
			return idx;
		}

		uint32_t DictPassNum() const noexcept
		{
			return N_dict / N_SELL_DICT_PASS_NEIGHBORS;
		}

		// unused entries repeat the first neighbor of their pass
		bool IsDictEntryUsed(uint32_t dictIdx) const noexcept
		{
			const uint32_t n = dictIdx % N_SELL_DICT_PASS_NEIGHBORS;
			return n == 0u || ReadDictNeighborIdx(dictIdx) != ReadDictNeighborIdx(dictIdx - n);
		}

		XSIMD_INLINE SELLDictPass ReadDictPass(uint32_t pass) const noexcept
		{
			const uint32_t dictIdx = pass * N_SELL_DICT_PASS_NEIGHBORS;
			SELLDictPass dictPass;
			dictPass.j0 = ReadDictNeighborIdx(dictIdx);
			if constexpr (N_SELL_DICT_PASS_NEIGHBORS > 1)
			{
				dictPass.j1 = ReadDictNeighborIdx(dictIdx + 1u);
				dictPass.j2 = ReadDictNeighborIdx(dictIdx + 2u);
				dictPass.j3 = ReadDictNeighborIdx(dictIdx + 3u);

				uint16_t positionBits[2];
				std::memcpy(positionBits, dictLaneMasks + sizeof(positionBits) * pass, sizeof(positionBits));
				const uint32_t lowBits = positionBits[0];
				const uint32_t highBits = positionBits[1];
				dictPass.laneMask1 = lowBits & ~highBits;
				dictPass.laneMask2 = highBits & ~lowBits;
				dictPass.laneMask3 = lowBits & highBits;
			}
			return dictPass;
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
		uint32_t baseIdx2 = 0; // second base index of a DictDelta16x2 dictionary
		uint32_t chunk = 0;
		uint32_t begin = 0;
		uint32_t end = 0;
		uint32_t pitch = 0;
		SELLChunkFormat format = SELLChunkFormat::Abs32;
		uint8_t* dict = nullptr; // distinct neighbors of a dict chunk, nullptr for a normal chunk
		SELLDictChunkFormat dictFormat = SELLDictChunkFormat::DictAbs32;
		uint32_t N_dictMax = 0; // dictionary size fixed by the count-query
		uint32_t N_dict = 0; // dictionary entries written so far
		uint8_t* dictLaneMasks = nullptr; // uint16 lane masks of the passes of a dict chunk, after the dictionary

		// offset of neighbor j in a DictDelta16x2 dictionary
		uint16_t EncodeDictDelta(uint32_t j) const noexcept
		{
			const bool isFirstGroup = (j - baseIdx <= 0x7fffu);
			assert(j >= baseIdx && (isFirstGroup || (j >= baseIdx2 && j - baseIdx2 <= 0x7fffu)));
			return static_cast<uint16_t>(isFirstGroup ? (j - baseIdx) : ((j - baseIdx2) | 0x8000u));
		}

		// adds neighbor j to the dictionary of a dict chunk
		void RegisterNeighbor(uint32_t j)
		{
			assert(dict);
			if (N_dict >= N_dictMax) [[unlikely]]
			{
				throw std::runtime_error(
					"ChunkedSELL dict fill exceeded the chunk neighbor dictionary.");
			}

			if (dictFormat == SELLDictChunkFormat::DictDelta16x2)
			{
				const uint16_t delta = EncodeDictDelta(j);
				std::memcpy(dict + sizeof(delta) * N_dict, &delta, sizeof(delta));
			}
			else
			{
				std::memcpy(dict + sizeof(j) * N_dict, &j, sizeof(j));
			}

			N_dict++;
		}

		// writes the whole dictionary of a dict chunk with shared passes, laneMasks holds the lanes of each entry
		void StoreDictPasses(const uint32_t* nbrIdxs, const uint32_t* laneMasks, uint32_t N_passes) noexcept
		{
			assert(dict && N_passes * N_SELL_DICT_PASS_NEIGHBORS == N_dictMax);
			if (dictFormat == SELLDictChunkFormat::DictDelta16x2)
			{
				uint16_t deltas[N_SELL_DICT_SIZE_MAX * N_SELL_DICT_PASS_NEIGHBORS];
				for (uint32_t dictIdx = 0; dictIdx < N_dictMax; dictIdx++)
				{
					deltas[dictIdx] = EncodeDictDelta(nbrIdxs[dictIdx]);
				}
				std::memcpy(dict, deltas, sizeof(uint16_t) * N_dictMax);
			}
			else
			{
				std::memcpy(dict, nbrIdxs, sizeof(uint32_t) * N_dictMax);
			}

			uint16_t positionBits[N_SELL_DICT_SIZE_MAX * 2];
			for (uint32_t pass = 0; pass < N_passes; pass++)
			{
				const uint32_t* passLaneMasks = laneMasks + pass * N_SELL_DICT_PASS_NEIGHBORS;
				positionBits[2 * pass] = static_cast<uint16_t>(passLaneMasks[1] | passLaneMasks[3]);
				positionBits[2 * pass + 1] = static_cast<uint16_t>(passLaneMasks[2] | passLaneMasks[3]);
			}
			std::memcpy(dictLaneMasks, positionBits, sizeof(uint16_t) * 2 * N_passes);

			N_dict = N_dictMax;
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
		const uint32_t* distinctLaneMasks = nullptr; // the lanes of each of them
	};

	class NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD final
	{
	public:

		void Resize(uint32_t N_F, uint32_t N_B, uint32_t N_R);

		// lays out the chunk neighbor storage from the counts of the count-query
		void Finalize_Count();

		// gets a "span" of the list of neighbors for a source particle i
		// (they point to per-thread scratch space that the next call overwrites)
		// (dict chunks have no per-particle lists, FF finds their neighbors by distance at the given positions)
		NeighborSpan FF(
			uint32_t i,
			const float* xPosF, const float* yPosF, const float* zPosF,
			float kernelRadiusSqu) const;
		NeighborSpan FB(uint32_t i) const;
		NeighborSpan FR(uint32_t i) const;

		uint32_t CountFF(uint32_t i) const;
		uint32_t CountFB(uint32_t i) const;
		uint32_t CountFR(uint32_t i) const;
		uint32_t CountRF(uint32_t i) const;
		uint32_t CountRB(uint32_t i) const;
		uint32_t CountRR(uint32_t i) const;

		// per-particle neighbor counts of the last count-query, indexed by source particle
		const SELLNeighborCount* CountsFF() const noexcept;
		const SELLNeighborCount* CountsFB() const noexcept;
		const SELLNeighborCount* CountsFR() const noexcept;
		const SELLNeighborCount* CountsRF() const noexcept;
		const SELLNeighborCount* CountsRB() const noexcept;
		const SELLNeighborCount* CountsRR() const noexcept;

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
		std::vector<uint16_t> nbrChunkDictSizeFF_; // per-chunk number of dictionary entries of dict chunks, 0 for normal chunks
		std::vector<SELLDictChunkFormat> nbrChunkDictFormatFF_; // per-chunk dictionary format of dict chunks
		std::vector<uint32_t> nbrChunkBaseIdx2FF_; // per-chunk second base index of DictDelta16x2 dictionaries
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
			const ChunkedSELLNeighborCountResult& counts, uint32_t& baseIdx2) noexcept;
		static uint64_t ChunkStorageSize(uint32_t pitch) noexcept;

		uint8_t* AllocateDictFF(uint32_t N_bytes);

		// sorts the distinct neighbors of a dict chunk into passes, returns the number of passes
		// (writes N_SELL_DICT_PASS_NEIGHBORS entries per pass, unused ones repeat its first neighbor without lanes)
		static uint32_t PackDictPasses(
			const ChunkedSELLNeighborCountResult& counts, uint32_t* nbrIdxs, uint32_t* laneMasks) noexcept;
		void WriteDictPassesFF(uint32_t chunk, const ChunkedSELLNeighborCountResult& counts);

		ChunkedSELLNeighborSpan_Read MakeReadSpanFF(uint32_t chunk) const noexcept;
		ChunkedSELLNeighborSpan_Write MakeWriteSpanFF(uint32_t chunk) noexcept;

		// spans of the chunks of a list without dict chunks
		static ChunkedSELLNeighborSpan_Read MakeReadSpan(
			uint32_t chunk, uint32_t N_sources,
			const std::vector<SELLNeighborCount>& nbrCount,
			const std::vector<SELLNeighborCount>& nbrChunkMaxCount,
			const std::vector<uint32_t>& nbrChunkBaseIdx,
			const std::vector<SELLChunkFormat>& nbrChunkFormat,
			const std::vector<uint64_t>& nbrChunkOffsets,
			const std::vector<uint16_t>& nbrList16,
			const std::vector<uint32_t>& nbrList32) noexcept;
		static ChunkedSELLNeighborSpan_Write MakeWriteSpan(
			uint32_t chunk, uint32_t N_sources,
			const std::vector<SELLNeighborCount>& nbrCount,
			const std::vector<SELLNeighborCount>& nbrChunkMaxCount,
			const std::vector<uint32_t>& nbrChunkBaseIdx,
			const std::vector<SELLChunkFormat>& nbrChunkFormat,
			const std::vector<uint64_t>& nbrChunkOffsets,
			std::vector<uint16_t>& nbrList16,
			std::vector<uint32_t>& nbrList32) noexcept;

		// pads a filled chunk of a list without dict chunks
		static void FinishChunkWrite(
			ChunkedSELLNeighborSpan_Write chunkSpan, const uint32_t* writtenCounts, const char* mismatchMsg);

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

	inline uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::ChunkBegin(
		const uint32_t chunk) noexcept
	{
		return chunk * chunkWidth;
	}

	inline uint32_t NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::ChunkEnd(
		const uint32_t chunk, const uint32_t N_sources) noexcept
	{
		return std::min(ChunkBegin(chunk) + chunkWidth, N_sources);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FFChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpanFF(chunk);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FBChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_F_,
			nbrCountFB_, nbrChunkMaxCountFB_, nbrChunkBaseIdxFB_, nbrChunkFormatFB_,
			nbrChunkOffsetsFB_, nbrList16FB_, nbrList32FB_);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::FRChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_F_,
			nbrCountFR_, nbrChunkMaxCountFR_, nbrChunkBaseIdxFR_, nbrChunkFormatFR_,
			nbrChunkOffsetsFR_, nbrList16FR_, nbrList32FR_);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::MakeReadSpanFF(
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

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::MakeReadSpan(
		const uint32_t chunk, const uint32_t N_sources,
		const std::vector<SELLNeighborCount>& nbrCount,
		const std::vector<SELLNeighborCount>& nbrChunkMaxCount,
		const std::vector<uint32_t>& nbrChunkBaseIdx,
		const std::vector<SELLChunkFormat>& nbrChunkFormat,
		const std::vector<uint64_t>& nbrChunkOffsets,
		const std::vector<uint16_t>& nbrList16,
		const std::vector<uint32_t>& nbrList32) noexcept
	{
		const uint32_t begin = ChunkBegin(chunk);
		const uint32_t end = ChunkEnd(chunk, N_sources);
		const uint64_t offset = nbrChunkOffsets[chunk];
		const SELLChunkFormat format = nbrChunkFormat[chunk];

		return ChunkedSELLNeighborSpan_Read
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

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::RFChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_R_,
			nbrCountRF_, nbrChunkMaxCountRF_, nbrChunkBaseIdxRF_, nbrChunkFormatRF_,
			nbrChunkOffsetsRF_, nbrList16RF_, nbrList32RF_);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::RBChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_R_,
			nbrCountRB_, nbrChunkMaxCountRB_, nbrChunkBaseIdxRB_, nbrChunkFormatRB_,
			nbrChunkOffsetsRB_, nbrList16RB_, nbrList32RB_);
	}

	inline ChunkedSELLNeighborSpan_Read NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD::RRChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_R_,
			nbrCountRR_, nbrChunkMaxCountRR_, nbrChunkBaseIdxRR_, nbrChunkFormatRR_,
			nbrChunkOffsetsRR_, nbrList16RR_, nbrList32RR_);
	}

} // namespace Sim
