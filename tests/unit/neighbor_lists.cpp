// neighbor_lists.cpp

// external
#include <algorithm>
#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

// internal
#include "source/simulation/cpu_simd/backend/neighbor_lists.h"



namespace
{
	using NeighborLists = Sim::NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD;

	// categories follow the public interface order: FF, FB, FR, RF, RB, RR
	using NeighborData = std::array<std::vector<std::vector<uint32_t>>, 6>;
	constexpr std::array readCounts{
		&NeighborLists::CountFF, &NeighborLists::CountFB,
		&NeighborLists::CountFR, &NeighborLists::CountRF,
		&NeighborLists::CountRB, &NeighborLists::CountRR };
	constexpr std::array readLists{
		&NeighborLists::FB, &NeighborLists::FR };
	constexpr std::array readChunks{
		&NeighborLists::FFChunk, &NeighborLists::FBChunk,
		&NeighborLists::FRChunk };
	constexpr std::array writeChunks{
		&NeighborLists::FFChunkWrite, &NeighborLists::FBChunkWrite,
		&NeighborLists::FRChunkWrite };
	constexpr std::array finishChunks{
		&NeighborLists::FinishFFChunkWrite, &NeighborLists::FinishFBChunkWrite,
		&NeighborLists::FinishFRChunkWrite };
	// chunk reads and writes of the rigid source categories RF, RB, RR
	constexpr std::array readChunksR{
		&NeighborLists::RFChunk, &NeighborLists::RBChunk,
		&NeighborLists::RRChunk };
	constexpr std::array writeChunksR{
		&NeighborLists::RFChunkWrite, &NeighborLists::RBChunkWrite,
		&NeighborLists::RRChunkWrite };
	constexpr std::array finishChunksR{
		&NeighborLists::FinishRFChunkWrite, &NeighborLists::FinishRBChunkWrite,
		&NeighborLists::FinishRRChunkWrite };

	NeighborData MakeNeighborData(const uint32_t N_F, const uint32_t N_R)
	{
		NeighborData data;
		for (uint32_t category = 0; category < data.size(); category++)
		{
			data[category].resize(category < 3 ? N_F : N_R);
		}
		return data;
	}

	NeighborData MakeMixedNeighbors(const uint32_t N_F)
	{
		auto data = MakeNeighborData(N_F, 3);
		data[0][0] = { 5, 1, 3 };
		data[0][1] = { 0 };
		data[0][N_F - 1] = { 2, 4 };
		data[1][0] = { 7, 2 };
		data[1][2] = { 1 };
		data[1][N_F - 1] = { 6, 0, 3 };
		data[2][0] = { 2, 0, 1 };
		data[2][1] = { 1 };
		data[2][N_F - 1] = { 0, 2 };
		data[3] = { { 5, 1 }, {}, { 0, 3, 2 } };
		data[4] = { { 6 }, { 2, 0 }, {} };
		data[5] = { { 2, 1 }, {}, { 0 } };
		return data;
	}

	struct ChunkCounts
	{
		std::array<std::array<uint32_t, CPU::N_SIMD_WIDTH>, 3> counts{};
		std::array<uint32_t, 3> minRef{
			std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max(),
			std::numeric_limits<uint32_t>::max() };
		std::array<uint32_t, 3> maxRef{};
	};

	// counts of the three categories from firstCategory on, fluid (0) or rigid (3) source particles
	ChunkCounts CountChunk(const NeighborData& data, const uint32_t chunk, const uint32_t firstCategory = 0)
	{
		ChunkCounts result;
		const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
		for (uint32_t category = 0; category < 3; category++)
		{
			for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH && begin + lane < data[firstCategory + category].size(); lane++)
			{
				const auto& neighbors = data[firstCategory + category][begin + lane];
				result.counts[category][lane] = static_cast<uint32_t>(neighbors.size());
				for (const uint32_t j : neighbors)
				{
					result.minRef[category] = std::min(result.minRef[category], j);
					result.maxRef[category] = std::max(result.maxRef[category], j);
				}
			}
		}
		return result;
	}

	// distinct neighbors of a chunk in first-use order
	std::vector<uint32_t> DistinctChunkNeighbors(const NeighborData& data, const uint32_t category, const uint32_t chunk)
	{
		std::vector<uint32_t> distinct;
		const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
		for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH && begin + lane < data[category].size(); lane++)
		{
			for (const uint32_t j : data[category][begin + lane])
			{
				if (std::find(distinct.begin(), distinct.end(), j) == distinct.end()) { distinct.push_back(j); }
			}
		}
		return distinct;
	}

	// lanes of a chunk that have neighbor j
	uint32_t ChunkLaneMask(const NeighborData& data, const uint32_t category, const uint32_t chunk, const uint32_t j)
	{
		uint32_t laneMask = 0;
		const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
		for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH && begin + lane < data[category].size(); lane++)
		{
			const auto& neighbors = data[category][begin + lane];
			if (std::find(neighbors.begin(), neighbors.end(), j) != neighbors.end()) { laneMask |= 1u << lane; }
		}
		return laneMask;
	}

	// tracking the distinct FF neighbors and their lanes lets the lists write FF chunks as dict chunks
	void CommitFluidCounts(NeighborLists& lists, const NeighborData& data, const uint32_t chunk,
		const bool trackDistinctFF = false)
	{
		const auto counts = CountChunk(data, chunk);
		const auto distinctFF = trackDistinctFF ? DistinctChunkNeighbors(data, 0, chunk) : std::vector<uint32_t>{};
		std::vector<uint32_t> laneMasksFF;
		for (const uint32_t j : distinctFF) { laneMasksFF.push_back(ChunkLaneMask(data, 0, chunk, j)); }
		lists.CommitFluidChunkCounts(chunk,
			{ counts.counts[0].data(), counts.minRef[0], counts.maxRef[0],
				static_cast<uint32_t>(distinctFF.size()), distinctFF.data(), laneMasksFF.data() },
			{ counts.counts[1].data(), counts.minRef[1], counts.maxRef[1] },
			{ counts.counts[2].data(), counts.minRef[2], counts.maxRef[2] });
	}

	void CommitRigidCounts(NeighborLists& lists, const NeighborData& data, const uint32_t chunk)
	{
		const auto counts = CountChunk(data, chunk, 3);
		lists.CommitRigidChunkCounts(chunk,
			{ counts.counts[0].data(), counts.minRef[0], counts.maxRef[0] },
			{ counts.counts[1].data(), counts.minRef[1], counts.maxRef[1] },
			{ counts.counts[2].data(), counts.minRef[2], counts.maxRef[2] });
	}

	void PrepareStorage(NeighborLists& lists, const NeighborData& data, const uint32_t N_B,
		const bool trackDistinctFF = false)
	{
		lists.Resize(static_cast<uint32_t>(data[0].size()), N_B, static_cast<uint32_t>(data[3].size()));
		lists.PrepareFluidCountWrite(true);
		for (uint32_t chunk = 0; chunk < lists.ChunkNumTotal(); chunk++)
		{
			CommitFluidCounts(lists, data, chunk, trackDistinctFF);
		}
		for (uint32_t chunk = 0; chunk < lists.ChunkNumTotalRigid(); chunk++)
		{
			CommitRigidCounts(lists, data, chunk);
		}
		lists.Finalize_Count();
	}

	void FillStorage(NeighborLists& lists, const NeighborData& data)
	{
		for (uint32_t chunk = 0; chunk < lists.ChunkNumTotal(); chunk++)
		{
			const auto counts = CountChunk(data, chunk);
			for (uint32_t category = 0; category < 3; category++)
			{
				auto view = (lists.*writeChunks[category])(chunk);
				if (view.pitch == 0) { continue; }
				// (dict chunks are written during the count, like in the compact cell list query)
				if (view.dict) { continue; }
				// poison payloads so unwritten padding cannot pass through zero-initialized storage
				const uint64_t N_entries = static_cast<uint64_t>(view.pitch) * CPU::N_SIMD_WIDTH;
				if (view.data16) { std::fill_n(view.data16, N_entries, std::numeric_limits<uint16_t>::max()); }
				if (view.data32) { std::fill_n(view.data32, N_entries, std::numeric_limits<uint32_t>::max()); }
				for (uint32_t i = view.begin; i < view.end; i++)
				{
					const auto& neighbors = data[category][i];
					for (uint32_t k = 0; k < neighbors.size(); k++)
					{
						view.StoreNeighbor(i - view.begin, k, neighbors[k]);
					}
				}
				(lists.*finishChunks[category])(chunk, counts.counts[category].data());
			}
		}
		for (uint32_t chunk = 0; chunk < lists.ChunkNumTotalRigid(); chunk++)
		{
			const auto counts = CountChunk(data, chunk, 3);
			for (uint32_t category = 0; category < 3; category++)
			{
				auto view = (lists.*writeChunksR[category])(chunk);
				if (view.pitch == 0) { continue; }
				// poison payloads so unwritten padding cannot pass through zero-initialized storage
				const uint64_t N_entries = static_cast<uint64_t>(view.pitch) * CPU::N_SIMD_WIDTH;
				if (view.data16) { std::fill_n(view.data16, N_entries, std::numeric_limits<uint16_t>::max()); }
				if (view.data32) { std::fill_n(view.data32, N_entries, std::numeric_limits<uint32_t>::max()); }
				for (uint32_t i = view.begin; i < view.end; i++)
				{
					const auto& neighbors = data[3 + category][i];
					for (uint32_t k = 0; k < neighbors.size(); k++)
					{
						view.StoreNeighbor(i - view.begin, k, neighbors[k]);
					}
				}
				(lists.*finishChunksR[category])(chunk, counts.counts[category].data());
			}
		}
	}

	void ExpectNeighbors(const NeighborLists& lists, const NeighborData& data)
	{
		for (uint32_t category = 0; category < data.size(); category++)
		{
			SCOPED_TRACE(category);
			for (uint32_t i = 0; i < data[category].size(); i++)
			{
				SCOPED_TRACE(i);
				const auto& expected = data[category][i];
				ASSERT_EQ((lists.*readCounts[category])(i), expected.size());
				// rigid source lists are read straight from their chunks
				if (category >= 3)
				{
					const auto view = (lists.*readChunksR[category - 3])(i / CPU::N_SIMD_WIDTH);
					for (uint32_t k = 0; k < expected.size(); k++)
					{
						SCOPED_TRACE(k);
						EXPECT_EQ(view.ReadNeighborIdx(i % CPU::N_SIMD_WIDTH, k), expected[k]);
					}
					continue;
				}
				// (dict chunks have no per-particle lists, ExpectFluidChunks covers their dictionaries)
				if (category == 0 && lists.FFChunk(i / CPU::N_SIMD_WIDTH).dict) { continue; }
				// consume each span before another retrieval can overwrite its scratch storage
				// (FF only reads positions for dict chunks)
				const auto actual = category == 0
					? lists.FF(i, nullptr, nullptr, nullptr, 0.0f) : (lists.*readLists[category - 1])(i);
				ASSERT_EQ(actual.N, expected.size());
				if (expected.empty()) { EXPECT_EQ(actual.data, nullptr); continue; }
				ASSERT_NE(actual.data, nullptr);
				for (uint32_t k = 0; k < expected.size(); k++)
				{
					SCOPED_TRACE(k);
					EXPECT_EQ(actual.data[k], expected[k]);
				}
			}
		}
	}

	void ExpectFluidChunks(const NeighborLists& lists, const NeighborData& data, const uint32_t N_B)
	{
		const uint32_t N_F = static_cast<uint32_t>(data[0].size());
		const std::array<uint32_t, 3> targetCounts{ N_F, N_B, static_cast<uint32_t>(data[3].size()) };
		std::vector<float> idxAsFloat(N_F);
		for (uint32_t j = 0; j < N_F; j++) { idxAsFloat[j] = static_cast<float>(j); }
		for (uint32_t chunk = 0; chunk < lists.ChunkNumTotal(); chunk++)
		{
			SCOPED_TRACE(chunk);
			for (uint32_t category = 0; category < 3; category++)
			{
				SCOPED_TRACE(category);
				const auto view = (lists.*readChunks[category])(chunk);
				const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
				const uint32_t end = std::min(begin + CPU::N_SIMD_WIDTH, N_F);
				EXPECT_EQ(view.chunk, chunk);
				EXPECT_EQ(view.begin, begin);
				EXPECT_EQ(view.end, end);
				ASSERT_NE(view.counts, nullptr);
				uint32_t expectedPitch = 0;
				for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH; lane++)
				{
					const uint32_t count = begin + lane < end
						? static_cast<uint32_t>(data[category][begin + lane].size()) : 0;
					EXPECT_EQ(view.counts[begin + lane], count);
					expectedPitch = std::max(expectedPitch, count);
				}
				ASSERT_EQ(view.pitch, expectedPitch);
				if (view.pitch == 0) { continue; }
				if (view.dict)
				{
					// a dict chunk stores each distinct neighbor of its lanes once
					constexpr uint32_t N_passNbrs = Sim::N_SELL_DICT_PASS_NEIGHBORS;
					ASSERT_EQ(view.N_dict % N_passNbrs, 0u);
					std::vector<uint32_t> actual;
					for (uint32_t dictIdx = 0; dictIdx < view.N_dict; dictIdx++)
					{
						const uint32_t j = view.ReadDictNeighborIdx(dictIdx);
						ASSERT_LT(j, N_F);
						if (view.IsDictEntryUsed(dictIdx)) { actual.push_back(j); }
						else { EXPECT_EQ(j, view.ReadDictNeighborIdx(dictIdx - dictIdx % N_passNbrs)); }
					}
					std::vector<uint32_t> expected = DistinctChunkNeighbors(data, category, chunk);
					std::sort(actual.begin(), actual.end());
					std::sort(expected.begin(), expected.end());
					EXPECT_EQ(actual, expected);

					// every lane of a pass computes the neighbor it belongs to
					for (uint32_t pass = 0; pass < view.DictPassNum(); pass++)
					{
						SCOPED_TRACE(pass);
						std::array<float, CPU::N_SIMD_WIDTH> loaded{};
						const auto dictPass = view.ReadDictPass(pass);
						dictPass.LoadFloat32xSIMD(idxAsFloat.data()).store_unaligned(loaded.data());
						uint32_t usedLanes = 0;
						for (uint32_t n = 0; n < N_passNbrs; n++)
						{
							const uint32_t dictIdx = pass * N_passNbrs + n;
							if (!view.IsDictEntryUsed(dictIdx)) { continue; }
							const uint32_t j = view.ReadDictNeighborIdx(dictIdx);
							const uint32_t laneMask = ChunkLaneMask(data, category, chunk, j);
							EXPECT_NE(laneMask, 0u);
							EXPECT_EQ(usedLanes & laneMask, 0u);
							usedLanes |= laneMask;
							if constexpr (N_passNbrs > 1)
							{
								const std::array<uint32_t, 4> laneMasks{ laneMask, dictPass.laneMask1, dictPass.laneMask2, dictPass.laneMask3 };
								EXPECT_EQ(laneMasks[n], laneMask);
							}
							for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH; lane++)
							{
								if ((laneMask >> lane) & 1u) { EXPECT_EQ(loaded[lane], idxAsFloat[j]); }
							}
						}
					}
					continue;
				}
				ASSERT_TRUE(view.data16 || view.data32);
				for (uint32_t k = 0; k < view.pitch; k++)
				{
					SCOPED_TRACE(k);
					std::array<uint32_t, CPU::N_SIMD_WIDTH> loaded{};
					view.LoadNeighborIdx32xSIMD(k).store_unaligned(loaded.data());
					for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH; lane++)
					{
						SCOPED_TRACE(lane);
						EXPECT_EQ(view.ReadNeighborIdx(lane, k), loaded[lane]);
						if (begin + lane < end && k < data[category][begin + lane].size())
						{
							EXPECT_EQ(loaded[lane], data[category][begin + lane][k]);
						}
						else
						{
							EXPECT_LT(loaded[lane], targetCounts[category]);
						}
					}
				}
			}
		}
	}

	class NeighborListStorageTests : public testing::Test
	{
	protected:
		void SetUp() override
		{
			lists_ = std::make_unique<NeighborLists>();
		}

		std::unique_ptr<NeighborLists> lists_;
	};

	// direct chunk writes are readable through the per-particle, scalar, and SIMD interfaces
	TEST_F(NeighborListStorageTests, PreservesDirectChunkWritesAndSafePadding)
	{
		const auto data = MakeMixedNeighbors(CPU::N_SIMD_WIDTH + 2);
		PrepareStorage(*lists_, data, 8);
		FillStorage(*lists_, data);

		ExpectNeighbors(*lists_, data);
		ExpectFluidChunks(*lists_, data, 8);
	}

	// absent populations and particles without neighbors do not require payload storage
	TEST_F(NeighborListStorageTests, HandlesEmptyPopulationsAndLists)
	{
		const std::array<std::array<uint32_t, 3>, 3> populations{{
			{ 0, 0, 0 }, { 0, 8, 3 }, { CPU::N_SIMD_WIDTH + 1, 0, 0 }
		}};
		for (const auto& counts : populations)
		{
			SCOPED_TRACE(counts[0]);
			const auto data = MakeNeighborData(counts[0], counts[2]);
			PrepareStorage(*lists_, data, counts[1]);
			FillStorage(*lists_, data);

			EXPECT_EQ(lists_->ChunkNumTotal(), counts[0] == 0 ? 0u : 2u);
			ExpectNeighbors(*lists_, data);
			ExpectFluidChunks(*lists_, data, counts[1]);
		}
	}

	// empty categories remain empty beside populated categories sharing the same source particles
	TEST_F(NeighborListStorageTests, KeepsEmptyCategoriesIndependent)
	{
		auto data = MakeNeighborData(CPU::N_SIMD_WIDTH + 1, 0);
		data[0][0] = { 2, 1 };
		data[1].back() = { 4, 1 };
		PrepareStorage(*lists_, data, 8);
		FillStorage(*lists_, data);

		ExpectNeighbors(*lists_, data);
		ExpectFluidChunks(*lists_, data, 8);
		EXPECT_EQ(lists_->FRChunk(0).pitch, 0u);
		EXPECT_EQ(lists_->FRChunk(1).pitch, 0u);
	}

	// chunk bounds and counts remain correct immediately below, at, and above a SIMD width
	TEST_F(NeighborListStorageTests, HandlesParticleCountsAroundChunkBoundary)
	{
		const std::array<uint32_t, 3> counts{ CPU::N_SIMD_WIDTH - 1, CPU::N_SIMD_WIDTH, CPU::N_SIMD_WIDTH + 1 };
		for (uint32_t i = 0; i < counts.size(); i++)
		{
			SCOPED_TRACE(counts[i]);
			const auto data = MakeMixedNeighbors(counts[i]);
			PrepareStorage(*lists_, data, 8);
			FillStorage(*lists_, data);

			EXPECT_EQ(lists_->ChunkNumTotal(), i == 2 ? 2u : 1u);
			ExpectNeighbors(*lists_, data);
			ExpectFluidChunks(*lists_, data, 8);
		}
	}

	// compression depends on the index span rather than the absolute index magnitude
	TEST_F(NeighborListStorageTests, PreservesIndicesAtCompressionBoundaries)
	{
		const std::array<uint32_t, 4> spans{ 255, 256, 65'535, 65'536 };
		const std::array<Sim::SELLChunkFormat, 4> formats{
			Sim::SELLChunkFormat::Delta16, Sim::SELLChunkFormat::Delta16,
			Sim::SELLChunkFormat::Delta16, Sim::SELLChunkFormat::Abs32 };
		for (uint32_t i = 0; i < spans.size(); i++)
		{
			SCOPED_TRACE(spans[i]);
			auto data = MakeNeighborData(2, 0);
			data[1][0] = { 70'000 + spans[i], 70'000, 70'001 };
			data[1][1] = { 70'001 };
			PrepareStorage(*lists_, data, 140'000);
			FillStorage(*lists_, data);

			EXPECT_EQ(lists_->FBChunk(0).format, formats[i]);
			ExpectNeighbors(*lists_, data);
			ExpectFluidChunks(*lists_, data, 140'000);
		}
	}

	// separate offsets are required when multiple chunks reuse each compressed payload buffer
	TEST_F(NeighborListStorageTests, KeepsMixedFormatChunksIndependent)
	{
		auto data = MakeNeighborData(4 * CPU::N_SIMD_WIDTH + 1, 0);
		const std::array<uint32_t, 5> spans{ 255, 256, 65'536, 255, 65'535 };
		const std::array<Sim::SELLChunkFormat, 5> formats{
			Sim::SELLChunkFormat::Delta16, Sim::SELLChunkFormat::Delta16, Sim::SELLChunkFormat::Abs32,
			Sim::SELLChunkFormat::Delta16, Sim::SELLChunkFormat::Delta16 };
		for (uint32_t chunk = 0; chunk < spans.size(); chunk++)
		{
			const uint32_t base = 17 + 11 * chunk;
			data[1][chunk * CPU::N_SIMD_WIDTH] = { base + spans[chunk], base, base + 13 };
		}
		PrepareStorage(*lists_, data, 100'000);
		FillStorage(*lists_, data);

		ExpectNeighbors(*lists_, data);
		ExpectFluidChunks(*lists_, data, 100'000);
		for (uint32_t chunk = 0; chunk < spans.size(); chunk++)
		{
			SCOPED_TRACE(chunk);
			EXPECT_EQ(lists_->FBChunk(chunk).format, formats[chunk]);
		}
	}

	// resizing and rebuilding must replace old counts, payloads, and chunk metadata
	TEST_F(NeighborListStorageTests, RebuildsAfterGrowthShrinkageAndEmptyState)
	{
		for (const uint32_t N_F : { CPU::N_SIMD_WIDTH - 1, 2 * CPU::N_SIMD_WIDTH + 1,
			CPU::N_SIMD_WIDTH + 1, 0u, CPU::N_SIMD_WIDTH })
		{
			SCOPED_TRACE(N_F);
			const auto data = N_F == 0 ? MakeNeighborData(0, 0) : MakeMixedNeighbors(N_F);
			PrepareStorage(*lists_, data, 8);
			FillStorage(*lists_, data);

			EXPECT_EQ(lists_->ChunkNumTotal(), N_F == 0 ? 0u : (N_F - 1) / CPU::N_SIMD_WIDTH + 1);
			ExpectNeighbors(*lists_, data);
			ExpectFluidChunks(*lists_, data, 8);
		}
	}

	// a partial count pass clears chunks it does not visit, while rigid counts are rewritten explicitly
	// (with and without dict chunks)
	TEST_F(NeighborListStorageTests, ClearsUnvisitedChunksBeforePartialRebuild)
	{
		for (const bool trackDistinctFF : { false, true })
		{
			SCOPED_TRACE(trackDistinctFF);
			const uint32_t N_F = 2 * CPU::N_SIMD_WIDTH + 1;
			const auto original = MakeMixedNeighbors(N_F);
			PrepareStorage(*lists_, original, 8, trackDistinctFF);
			FillStorage(*lists_, original);
			auto data = MakeNeighborData(N_F, 3);
			data[0][CPU::N_SIMD_WIDTH] = { 1, 0 };
			data[1][CPU::N_SIMD_WIDTH] = { 2 };
			data[2][CPU::N_SIMD_WIDTH] = { 1 };

			lists_->PrepareFluidCountWrite(false);
			CommitFluidCounts(*lists_, data, 1, trackDistinctFF);
			for (uint32_t chunk = 0; chunk < lists_->ChunkNumTotalRigid(); chunk++)
			{
				CommitRigidCounts(*lists_, data, chunk);
			}
			lists_->Finalize_Count();
			FillStorage(*lists_, data);

			ExpectNeighbors(*lists_, data);
			ExpectFluidChunks(*lists_, data, 8);
			EXPECT_EQ(lists_->FFChunk(1).dict != nullptr, trackDistinctFF);
		}
	}

	// rebuilding the same particles can switch payload formats and then remove all neighbors
	TEST_F(NeighborListStorageTests, ReplacesCompressionFormatsAndClearsLists)
	{
		const std::array<uint32_t, 4> spans{ 65'536, 255, 65'535, 0 };
		const std::array<Sim::SELLChunkFormat, 4> formats{
			Sim::SELLChunkFormat::Abs32, Sim::SELLChunkFormat::Delta16,
			Sim::SELLChunkFormat::Delta16, Sim::SELLChunkFormat::Abs32 };
		for (uint32_t i = 0; i < spans.size(); i++)
		{
			const uint32_t span = spans[i];
			SCOPED_TRACE(span);
			auto data = MakeNeighborData(CPU::N_SIMD_WIDTH + 1, 0);
			if (span != 0) { data[1][0] = { 17 + span, 17 }; data[1].back() = { 18 }; }
			PrepareStorage(*lists_, data, 100'000);
			FillStorage(*lists_, data);

			EXPECT_EQ(lists_->FBChunk(0).format, formats[i]);
			ExpectNeighbors(*lists_, data);
			ExpectFluidChunks(*lists_, data, 100'000);
		}
	}

	// dict chunks are readable through the dictionary interface, including the neighbors of tail lanes
	TEST_F(NeighborListStorageTests, PreservesDictChunkWrites)
	{
		const auto data = MakeMixedNeighbors(CPU::N_SIMD_WIDTH + 2);
		PrepareStorage(*lists_, data, 8, true);
		FillStorage(*lists_, data);

		ExpectNeighbors(*lists_, data);
		ExpectFluidChunks(*lists_, data, 8);
		for (uint32_t chunk = 0; chunk < lists_->ChunkNumTotal(); chunk++)
		{
			SCOPED_TRACE(chunk);
			EXPECT_NE(lists_->FFChunk(chunk).dict, nullptr);
		}
	}

	// dict entries take a second base for neighbors beyond 15-bit reach of the lowest one,
	// so only spans that two 15-bit windows cannot cover store absolute indices
	TEST_F(NeighborListStorageTests, PreservesDictChunkIndicesAtCompressionBoundaries)
	{
		const std::array<std::vector<uint32_t>, 4> neighbors{ {
			{ 17 + 32'767, 17, 18 },
			{ 17 + 32'768, 17, 18, 17 + 32'768 + 32'767 },
			{ 17 + 32'768, 17, 18, 17 + 32'768 + 32'768 },
			{ 17 + 65'536, 17, 17 + 32'767, 17 + 65'536 + 32'767 } } };
		const std::array<Sim::SELLChunkFormat, 4> formats{
			Sim::SELLChunkFormat::Delta16, Sim::SELLChunkFormat::Delta16,
			Sim::SELLChunkFormat::Abs32, Sim::SELLChunkFormat::Abs32 };
		const std::array<Sim::SELLDictChunkFormat, 4> dictFormats{
			Sim::SELLDictChunkFormat::DictDelta16x2, Sim::SELLDictChunkFormat::DictDelta16x2,
			Sim::SELLDictChunkFormat::DictAbs32, Sim::SELLDictChunkFormat::DictDelta16x2 };
		for (uint32_t i = 0; i < neighbors.size(); i++)
		{
			SCOPED_TRACE(i);
			auto data = MakeNeighborData(140'000, 0);
			data[0][0] = neighbors[i];
			data[0][1] = { 18 };
			PrepareStorage(*lists_, data, 8, true);
			FillStorage(*lists_, data);

			ExpectNeighbors(*lists_, data);
			ExpectFluidChunks(*lists_, data, 8);
			const auto view = lists_->FFChunk(0);
			ASSERT_NE(view.dict, nullptr);
			EXPECT_EQ(view.format, formats[i]);
			EXPECT_EQ(view.dictFormat, dictFormats[i]);
		}
	}

	// dict chunks list the entries within the kernel radius at the given positions, in dictionary order
	TEST_F(NeighborListStorageTests, FindsDictChunkNeighborsByDistance)
	{
		auto data = MakeNeighborData(6, 0);
		data[0][0] = { 5, 1, 3 };
		data[0][1] = { 3, 0, 5, 1 };
		PrepareStorage(*lists_, data, 8, true);
		FillStorage(*lists_, data);

		const auto ExpectFF = [&](const uint32_t i, const std::vector<float>& xPosF,
			const std::vector<uint32_t>& expected)
		{
			const std::vector<float> zeroPosF(xPosF.size(), 0.0f);
			const auto actual = lists_->FF(i, xPosF.data(), zeroPosF.data(), zeroPosF.data(), 1.0f);
			EXPECT_EQ(std::vector<uint32_t>(actual.data, actual.data + actual.N), expected);
		};

		// (the dictionary holds 5, 1, 3, 0 and the cutoff at 1 is inclusive)
		ExpectFF(1, { 1.5f, 0.0f, 0.0f, -0.5f, 0.0f, 1.0f }, { 5, 1, 3 });
		// moved particles can enter and leave the list
		ExpectFF(1, { 0.5f, 0.0f, 0.0f, -0.5f, 0.0f, 1.25f }, { 1, 3, 0 });
		// particles without counted neighbors stay without them
		ExpectFF(2, { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }, {});
	}

	// the count writes dict chunks across write blocks, over growing and shrinking rebuilds
	TEST_F(NeighborListStorageTests, WritesDictChunksDuringCount)
	{
		const auto MakeDictNeighbors = [](const uint32_t N_nbrs)
		{
			auto data = MakeNeighborData(64'003, 0); // keep every neighbor index in one uint16 delta range
			const uint32_t N_F = static_cast<uint32_t>(data[0].size());
			for (uint32_t i = 0; i < N_F; i++)
			{
				for (uint32_t k = 0; k < N_nbrs; k++) { data[0][i].push_back((i + 3 * k) % N_F); }
			}
			data[1][0] = { 2, 5 };
			return data;
		};

		for (const uint32_t N_nbrs : { 3u, 6u, 3u })
		{
			SCOPED_TRACE(N_nbrs);
			const auto data = MakeDictNeighbors(N_nbrs);
			PrepareStorage(*lists_, data, 8, true);
			FillStorage(*lists_, data);

			ExpectNeighbors(*lists_, data);
			ExpectFluidChunks(*lists_, data, 8);
			for (uint32_t chunk = 0; chunk < lists_->ChunkNumTotal(); chunk++)
			{
				SCOPED_TRACE(chunk);
				const auto view = lists_->FFChunk(chunk);
				ASSERT_NE(view.dict, nullptr);
				// (shared passes store the neighbors of many lanes first instead)
				if (Sim::N_SELL_DICT_PASS_NEIGHBORS > 1) { continue; }
				const auto distinct = DistinctChunkNeighbors(data, 0, chunk);
				ASSERT_EQ(view.N_dict, distinct.size());
				for (uint32_t dictIdx = 0; dictIdx < view.N_dict; dictIdx++)
				{
					EXPECT_EQ(view.ReadDictNeighborIdx(dictIdx), distinct[dictIdx]);
				}
			}
		}
	}

	// neighbors without common lanes share passes up to the pass size, neighbors of the same lane never do
	TEST_F(NeighborListStorageTests, PacksDictChunkNeighborsIntoPasses)
	{
		constexpr uint32_t N_passNbrs = Sim::N_SELL_DICT_PASS_NEIGHBORS;
		// four neighbors covering a quarter of the lanes each fill one shared pass
		auto laneGroups = MakeNeighborData(CPU::N_SIMD_WIDTH, 0);
		for (uint32_t i = 0; i < CPU::N_SIMD_WIDTH; i++) { laneGroups[0][i] = { i / (CPU::N_SIMD_WIDTH / 4) }; }
		PrepareStorage(*lists_, laneGroups, 8, true);
		ExpectFluidChunks(*lists_, laneGroups, 8);
		EXPECT_EQ(lists_->FFChunk(0).DictPassNum(), 4u / N_passNbrs);

		auto separateLanes = MakeNeighborData(CPU::N_SIMD_WIDTH, 0);
		for (uint32_t i = 0; i < CPU::N_SIMD_WIDTH; i++) { separateLanes[0][i] = { CPU::N_SIMD_WIDTH - 1 - i }; }
		PrepareStorage(*lists_, separateLanes, 8, true);
		ExpectFluidChunks(*lists_, separateLanes, 8);
		EXPECT_EQ(lists_->FFChunk(0).DictPassNum(), (CPU::N_SIMD_WIDTH + N_passNbrs - 1) / N_passNbrs);

		auto sameLane = MakeNeighborData(40, 0);
		for (uint32_t j = 0; j < 40; j++) { sameLane[0][1].push_back(j); }
		PrepareStorage(*lists_, sameLane, 8, true);
		ExpectFluidChunks(*lists_, sameLane, 8);
		EXPECT_EQ(lists_->FFChunk(0).DictPassNum(), 40u);

		// (overlapping lanes in every combination, with more passes than one SIMD width)
		auto mixedLanes = MakeNeighborData(100, 0);
		for (uint32_t i = 0; i < CPU::N_SIMD_WIDTH; i++)
		{
			for (uint32_t j = 0; j < 100; j++)
			{
				if (((j * 2'654'435'761u) >> (i + 8)) & 1u) { mixedLanes[0][i].push_back(j); }
			}
		}
		PrepareStorage(*lists_, mixedLanes, 8, true);
		ExpectFluidChunks(*lists_, mixedLanes, 8);
	}

	// dict pages that the following counts leave unused are freed, here after one large count over 8 MB
	// (the pages are checked every 64 counts, so 127 small counts span a whole check window without it)
	TEST_F(NeighborListStorageTests, FreesDictPagesUnusedByLaterCounts)
	{
		const uint32_t N_chunks = 18'000;
		const auto RebuildDictChunks = [&](const uint32_t N_dict)
		{
			lists_->Resize(N_chunks * CPU::N_SIMD_WIDTH, 0, 0);
			lists_->PrepareFluidCountWrite(true);
			// (the first lane of every chunk has the same N_dict neighbors)
			std::vector<uint32_t> distinct(N_dict);
			for (uint32_t n = 0; n < N_dict; n++) { distinct[n] = n; }
			const std::vector<uint32_t> laneMasks(N_dict, 1u);
			std::array<uint32_t, CPU::N_SIMD_WIDTH> countsFF{};
			countsFF[0] = N_dict;
			const std::array<uint32_t, CPU::N_SIMD_WIDTH> noCounts{};
			for (uint32_t chunk = 0; chunk < N_chunks; chunk++)
			{
				lists_->CommitFluidChunkCounts(chunk,
					{ countsFF.data(), 0, N_dict - 1, N_dict, distinct.data(), laneMasks.data() },
					{ noCounts.data(), std::numeric_limits<uint32_t>::max(), 0 },
					{ noCounts.data(), std::numeric_limits<uint32_t>::max(), 0 });
			}
			lists_->Finalize_Count();
		};

		RebuildDictChunks(Sim::N_SELL_DICT_SIZE_MAX);
		const uint64_t N_allocBytesLarge = lists_->GetMemUsage().fluid.N_allocBytes;
		for (uint32_t count = 0; count < 127; count++) { RebuildDictChunks(1); }
		EXPECT_LT(lists_->GetMemUsage().fluid.N_allocBytes, N_allocBytesLarge);
		EXPECT_EQ(lists_->FFChunk(0).DictPassNum(), 1u);
	}

	// chunks with more distinct neighbors than a dict chunk holds stay normal chunks
	TEST_F(NeighborListStorageTests, LimitsDictChunksToDictSize)
	{
		for (const uint32_t N_distinct : { Sim::N_SELL_DICT_SIZE_MAX, Sim::N_SELL_DICT_SIZE_MAX + 1 })
		{
			SCOPED_TRACE(N_distinct);
			auto data = MakeNeighborData(N_distinct + 1, 0);
			for (uint32_t j = 1; j <= N_distinct; j++) { data[0][0].push_back(j); }
			// the second lane shares every neighbor, so it adds no dict entries
			data[0][1].assign(data[0][0].rbegin(), data[0][0].rend());
			PrepareStorage(*lists_, data, 8, true);
			FillStorage(*lists_, data);

			ExpectNeighbors(*lists_, data);
			ExpectFluidChunks(*lists_, data, 8);
			EXPECT_EQ(lists_->FFChunk(0).dict != nullptr, N_distinct <= Sim::N_SELL_DICT_SIZE_MAX);
		}
	}

	#if defined(_DEBUG)
	// debug guards reject counts that cannot fit in the uint16 neighbor-count storage
	TEST_F(NeighborListStorageTests, RejectsNeighborCountOverflow)
	{
		PrepareStorage(*lists_, MakeNeighborData(1, 1), 1);
		auto data = MakeNeighborData(1, 1);
		auto counts = CountChunk(data, 0);
		counts.counts[0][0] = 65'536;
		EXPECT_THROW(lists_->CommitFluidChunkCounts(0,
			{ counts.counts[0].data(), 0, 0 }, { counts.counts[1].data(), 0, 0 },
			{ counts.counts[2].data(), 0, 0 }), std::runtime_error);
		EXPECT_THROW(lists_->CommitRigidChunkCounts(0,
			{ counts.counts[0].data(), 0, 0 }, { counts.counts[1].data(), 0, 0 },
			{ counts.counts[2].data(), 0, 0 }), std::runtime_error);
	}

	// debug guards catch underfilled lists through both per-particle and direct chunk APIs
	TEST_F(NeighborListStorageTests, RejectsCountAndFillMismatches)
	{
		const auto data = MakeMixedNeighbors(CPU::N_SIMD_WIDTH + 1);
		PrepareStorage(*lists_, data, 8);
		FillStorage(*lists_, data);
		const std::array<uint32_t, CPU::N_SIMD_WIDTH> writtenCounts{};
		for (const auto finishChunk : finishChunks)
		{
			EXPECT_THROW((lists_.get()->*finishChunk)(0, writtenCounts.data()), std::runtime_error);
		}
		for (const auto finishChunk : finishChunksR)
		{
			EXPECT_THROW((lists_.get()->*finishChunk)(0, writtenCounts.data()), std::runtime_error);
		}
		ExpectNeighbors(*lists_, data);
	}
	#endif
}
