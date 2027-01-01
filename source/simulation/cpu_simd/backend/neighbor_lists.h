// neighbor_lists.h
#pragma once

// external
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <tbb/enumerable_thread_specific.h>

// internal
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/cpu_simd/simd.h"



// TODO: make these used the params based on heuristic expected values?
static constexpr uint32_t N_PER_SCRATCH_INLINE_FF = 64;
static constexpr uint32_t N_PER_SCRATCH_INLINE_RB = 48;
static constexpr uint32_t N_PER_SCRATCH_INLINE_RR = 48;

namespace Sim
{
	enum class NbrChunkFormat : uint8_t
	{
		Delta16, // 15-bit offsets from one of two base indices, selected by the top bit
		Abs32
	};

	// TODO: use uint8_t instead?
	using NeighborCount = uint16_t;

	// max distinct neighbors of a chunk
	static constexpr uint32_t N_DICT_SIZE_MAX = 8192;

	// max neighbors that one pass over a dictionary computes in disjoint SIMD lanes
	// (shared passes are only faster at 16 lanes)
	static constexpr uint32_t N_DICT_PASS_NEIGHBORS = (CPU::N_SIMD_WIDTH == 16) ? 4 : 1;
	static_assert(N_DICT_PASS_NEIGHBORS == 1 || N_DICT_PASS_NEIGHBORS == 4,
		"DictPass holds the members of one or four neighbors.");

	// byte size of one dict entry
	inline uint32_t DictEntryBytes(NbrChunkFormat format) noexcept
	{
		return (format == NbrChunkFormat::Abs32)
			? static_cast<uint32_t>(sizeof(uint32_t))
			: static_cast<uint32_t>(sizeof(uint16_t));
	}

	// byte size of a chunk's dictionary and lane masks, rounded up to whole uint32 for alignment
	// (two lane masks per shared pass, the low and high bits of the neighbor position 0 to 3 that each lane uses)
	inline uint32_t DictBytes(NbrChunkFormat format, uint32_t N_entries) noexcept
	{
		const uint32_t N_laneMasks = (N_DICT_PASS_NEIGHBORS > 1) ? 2u * N_entries / N_DICT_PASS_NEIGHBORS : 0u;
		return (N_entries * DictEntryBytes(format)
			+ N_laneMasks * static_cast<uint32_t>(sizeof(uint16_t)) + 3u) & ~3u;
	}

	// neighbors of one pass over a dictionary
	struct DictPass
	{
		// (separate members instead of arrays, which MSVC keeps on the stack)
		uint32_t j0;
		uint32_t j1, j2, j3; // only set for shared passes, like their lane masks
		uint32_t laneMask1, laneMask2, laneMask3; // 0 for unused entries

		// loads a neighbor property, the first neighbor fills all lanes the others leave free
		XSIMD_INLINE CPU::Float32xSIMD LoadFloat32xSIMD(const float* p) const noexcept
		{
			CPU::Float32xSIMD v = CPU::SetFloat32xSIMD(p[j0]);
			if constexpr (N_DICT_PASS_NEIGHBORS > 1)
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

	// dictionary of one chunk, storing each distinct neighbor of its particles once
	struct NbrChunk
	{
		const uint8_t* dict = nullptr; // distinct neighbors followed by the lane masks, nullptr without neighbors
		uint32_t baseIdx = 0; // base index of a Delta16 dictionary
		uint32_t baseIdx2 = 0; // second base index of a Delta16 dictionary
		uint16_t N_dict = 0; // dictionary entries, including the unused ones of its passes
		NbrChunkFormat format = NbrChunkFormat::Abs32;
	};

	// read-view used in the neighbor retrieval (e.g. solver kernels)
	struct ChunkedDictNeighborSpan_Read
	{
		uint32_t baseIdx = 0; // base index of a Delta16 dictionary
		uint32_t baseIdx2 = 0; // second base index of a Delta16 dictionary
		uint32_t chunk = 0;
		uint32_t begin = 0;
		uint32_t end = 0;
		const uint8_t* dict = nullptr; // distinct neighbors of the chunk, nullptr without neighbors
		NbrChunkFormat format = NbrChunkFormat::Abs32;
		uint32_t N_dict = 0; // dictionary entries, including the unused ones of its passes
		const uint8_t* dictLaneMasks = nullptr; // uint16 lane masks of its passes, after the dictionary

		// neighbor at a position in the dictionary
		uint32_t NbrIdx(uint32_t dictIdx) const noexcept
		{
			if (format == NbrChunkFormat::Delta16)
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
			return N_dict / N_DICT_PASS_NEIGHBORS;
		}

		// unused entries repeat the first neighbor of their pass
		bool IsDictEntryUsed(uint32_t dictIdx) const noexcept
		{
			const uint32_t n = dictIdx % N_DICT_PASS_NEIGHBORS;
			return n == 0u || NbrIdx(dictIdx) != NbrIdx(dictIdx - n);
		}

		XSIMD_INLINE DictPass ReadDictPass(uint32_t pass) const noexcept
		{
			const uint32_t dictIdx = pass * N_DICT_PASS_NEIGHBORS;
			DictPass dictPass;
			dictPass.j0 = NbrIdx(dictIdx);
			if constexpr (N_DICT_PASS_NEIGHBORS > 1)
			{
				dictPass.j1 = NbrIdx(dictIdx + 1u);
				dictPass.j2 = NbrIdx(dictIdx + 2u);
				dictPass.j3 = NbrIdx(dictIdx + 3u);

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
	};

	// neighbors of one chunk found by the query
	struct ChunkedDictNeighborResult
	{
		const uint32_t* counts; // neighbors of each lane
		uint32_t minRef;
		uint32_t maxRef;
		uint32_t N_distinct; // distinct neighbors of the chunk
		const uint32_t* distinct; // their indices
		const uint32_t* distinctLaneMasks; // the lanes of each of them
	};

	class NeighborLists_ChunkedDict_CPU_SIMD final
	{
	public:

		void Resize(uint32_t N_F, uint32_t N_B, uint32_t N_R);

		// gets a "span" of the list of neighbors for a source particle i, found by distance at the given positions
		// (they point to per-thread scratch space that the next call overwrites)
		NeighborSpan FF(
			uint32_t i,
			const float* xPosF, const float* yPosF, const float* zPosF,
			float kernelRadiusSqu) const;
		NeighborSpan RB(
			uint32_t i,
			const float* xPosR, const float* yPosR, const float* zPosR,
			const float* xPosB, const float* yPosB, const float* zPosB,
			float kernelRadiusSqu) const;
		NeighborSpan RR(
			uint32_t i,
			const float* xPosR, const float* yPosR, const float* zPosR,
			const uint32_t* bodyIdR,
			float kernelRadiusSqu) const;

		uint32_t CountFF(uint32_t i) const;
		uint32_t CountFB(uint32_t i) const;
		uint32_t CountFR(uint32_t i) const;
		uint32_t CountRF(uint32_t i) const;
		uint32_t CountRB(uint32_t i) const;
		uint32_t CountRR(uint32_t i) const;

		// per-particle neighbor counts of the last query, indexed by source particle
		const NeighborCount* CountsFF() const noexcept;
		const NeighborCount* CountsFB() const noexcept;
		const NeighborCount* CountsFR() const noexcept;
		const NeighborCount* CountsRF() const noexcept;
		const NeighborCount* CountsRB() const noexcept;
		const NeighborCount* CountsRR() const noexcept;

		// stats
		Mem::ParticleClassMemUsage GetMemUsage() const;

		uint32_t ChunkNumTotal() const noexcept;
		ChunkedDictNeighborSpan_Read FFChunk(uint32_t chunk) const noexcept;
		ChunkedDictNeighborSpan_Read FBChunk(uint32_t chunk) const noexcept;
		ChunkedDictNeighborSpan_Read FRChunk(uint32_t chunk) const noexcept;

		uint32_t ChunkNumTotalRigid() const noexcept;
		ChunkedDictNeighborSpan_Read RFChunk(uint32_t chunk) const noexcept;
		ChunkedDictNeighborSpan_Read RBChunk(uint32_t chunk) const noexcept;
		ChunkedDictNeighborSpan_Read RRChunk(uint32_t chunk) const noexcept;

		// writes the counts and dictionaries of the query, one chunk at a time
		// (the rigid query writes every chunk)
		void PrepareQueryWrite(bool allFluidChunksWillBeWritten);
		void WriteFluidChunk(
			uint32_t chunk,
			const ChunkedDictNeighborResult& nbrsFF,
			const ChunkedDictNeighborResult& nbrsFB,
			const ChunkedDictNeighborResult& nbrsFR);
		void WriteRigidChunk(
			uint32_t chunk,
			const ChunkedDictNeighborResult& nbrsRF,
			const ChunkedDictNeighborResult& nbrsRB,
			const ChunkedDictNeighborResult& nbrsRR);

	private:

		// metadata
		uint32_t N_F_ = 0;
		uint32_t N_B_ = 0;
		uint32_t N_R_ = 0;

		// neighbor storage for fluid source particles
		std::vector<NeighborCount> nbrCountFF_; // per-particle neighbor count
		std::vector<NeighborCount> nbrCountFB_;
		std::vector<NeighborCount> nbrCountFR_;
		std::vector<NbrChunk> nbrChunksFF_; // per-chunk dictionary, in dictPages_
		std::vector<NbrChunk> nbrChunksFB_;
		std::vector<NbrChunk> nbrChunksFR_;

		// neighbor storage for rigid source particles
		std::vector<NeighborCount> nbrCountRF_; // per-particle neighbor count
		std::vector<NeighborCount> nbrCountRB_;
		std::vector<NeighborCount> nbrCountRR_;
		std::vector<NbrChunk> nbrChunksRF_; // per-chunk dictionary, in dictPages_
		std::vector<NbrChunk> nbrChunksRB_;
		std::vector<NbrChunk> nbrChunksRR_;

		// thread-local neighbor scratch for contiguous access
		mutable tbb::enumerable_thread_specific<boost::container::small_vector<
			uint32_t, N_PER_SCRATCH_INLINE_FF>> nbrScratchFF_;
		mutable tbb::enumerable_thread_specific<boost::container::small_vector<
			uint32_t, N_PER_SCRATCH_INLINE_RB>> nbrScratchRB_;
		mutable tbb::enumerable_thread_specific<boost::container::small_vector<
			uint32_t, N_PER_SCRATCH_INLINE_RR>> nbrScratchRR_;

		// per-thread write blocks of the query, taken from the front of the dict pages
		struct DictWriteBlock
		{
			uint8_t* cursor = nullptr;
			uint8_t* end = nullptr;
			uint64_t N_dictBytesF = 0; // FF dictionaries the thread has written
			uint64_t N_dictBytesB = 0; // FB dictionaries the thread has written
			uint64_t N_dictBytesR = 0; // FR, RF, RB, RR dictionaries the thread has written
		};
		std::vector<std::unique_ptr<uint8_t[]>> dictPages_; // dictionaries of all lists, in write blocks of the query
		tbb::enumerable_thread_specific<DictWriteBlock> dictWriteBlocks_;
		std::mutex dictPagesMutex_; // guards dictPages_ and N_dictBlockBytes_ while the query takes blocks
		uint64_t N_dictBlockBytes_ = 0; // bytes of the write blocks taken so far
		uint64_t N_dictPagesUsedMax_ = 0; // most dict pages a query used since the last freeing check
		uint32_t N_queriesSinceDictPageFree_ = 0; // queries since the last freeing check

		// per-thread scratch for sorting the distinct neighbors of a chunk into passes
		struct DictPackScratch
		{
			std::vector<uint32_t> order;
			std::vector<uint32_t> nbrIdxs; // neighbors of the passes
			std::vector<uint32_t> laneMasks; // the lanes of each of them
		};
		tbb::enumerable_thread_specific<DictPackScratch> dictPackScratch_;

		// misc
		static constexpr uint32_t chunkWidth = CPU::N_SIMD_WIDTH;
		static constexpr uint64_t N_DICT_WRITE_BLOCK_BYTES = 256ull * 1024ull;
		static constexpr uint64_t N_DICT_PAGE_BYTES = 8ull * 1024ull * 1024ull;
		static constexpr uint32_t N_DICT_PAGE_FREE_INTERVAL = 64; // queries a dict page has to stay unused before it is freed

		// helpers
		static uint32_t ChunkOfParticle(uint32_t i) noexcept;
		static uint32_t ChunkBegin(uint32_t chunk) noexcept;
		static uint32_t ChunkEnd(uint32_t chunk, uint32_t N_sources) noexcept;
		static uint32_t ChunkNumTotal(uint32_t N_sources) noexcept;

		// chooses the format of a chunk with its second base index
		static NbrChunkFormat ChooseChunkFormat(
			const ChunkedDictNeighborResult& nbrs, uint32_t& baseIdx2) noexcept;

		uint8_t* AllocateDict(uint32_t N_bytes);

		// sorts the distinct neighbors of a chunk into passes, returns the number of passes
		// (writes N_DICT_PASS_NEIGHBORS entries per pass, unused ones repeat its first neighbor without lanes)
		static uint32_t PackDictPasses(const ChunkedDictNeighborResult& nbrs, DictPackScratch& scratch);

		// allocates and writes the dictionary of a chunk
		NbrChunk WriteDict(const ChunkedDictNeighborResult& nbrs);

		static ChunkedDictNeighborSpan_Read MakeReadSpan(
			uint32_t chunk, uint32_t N_sources, const std::vector<NbrChunk>& nbrChunks) noexcept;
	};

	// per-chunk read views, defined inline for the solver kernels

	inline uint32_t NeighborLists_ChunkedDict_CPU_SIMD::ChunkBegin(
		const uint32_t chunk) noexcept
	{
		return chunk * chunkWidth;
	}

	inline uint32_t NeighborLists_ChunkedDict_CPU_SIMD::ChunkEnd(
		const uint32_t chunk, const uint32_t N_sources) noexcept
	{
		return std::min(ChunkBegin(chunk) + chunkWidth, N_sources);
	}

	inline ChunkedDictNeighborSpan_Read NeighborLists_ChunkedDict_CPU_SIMD::FFChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_F_, nbrChunksFF_);
	}

	inline ChunkedDictNeighborSpan_Read NeighborLists_ChunkedDict_CPU_SIMD::FBChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_F_, nbrChunksFB_);
	}

	inline ChunkedDictNeighborSpan_Read NeighborLists_ChunkedDict_CPU_SIMD::FRChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_F_, nbrChunksFR_);
	}

	inline ChunkedDictNeighborSpan_Read NeighborLists_ChunkedDict_CPU_SIMD::RFChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_R_, nbrChunksRF_);
	}

	inline ChunkedDictNeighborSpan_Read NeighborLists_ChunkedDict_CPU_SIMD::RBChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_R_, nbrChunksRB_);
	}

	inline ChunkedDictNeighborSpan_Read NeighborLists_ChunkedDict_CPU_SIMD::RRChunk(
		const uint32_t chunk) const noexcept
	{
		return MakeReadSpan(chunk, N_R_, nbrChunksRR_);
	}

	inline ChunkedDictNeighborSpan_Read NeighborLists_ChunkedDict_CPU_SIMD::MakeReadSpan(
		const uint32_t chunk, const uint32_t N_sources, const std::vector<NbrChunk>& nbrChunks) noexcept
	{
		const NbrChunk& nbrChunk = nbrChunks[chunk];

		return ChunkedDictNeighborSpan_Read
		{
			.baseIdx = nbrChunk.baseIdx,
			.baseIdx2 = nbrChunk.baseIdx2,
			.chunk = chunk,
			.begin = ChunkBegin(chunk),
			.end = ChunkEnd(chunk, N_sources),
			.dict = nbrChunk.dict,
			.format = nbrChunk.format,
			.N_dict = nbrChunk.N_dict,
			.dictLaneMasks = nbrChunk.dict
				? nbrChunk.dict + DictEntryBytes(nbrChunk.format) * nbrChunk.N_dict
				: nullptr
		};
	}

} // namespace Sim
