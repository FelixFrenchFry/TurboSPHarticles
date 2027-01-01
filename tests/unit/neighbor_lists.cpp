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
#include "chunk_neighbors.h"
#include "source/eval/memory/memory.h"
#include "source/simulation/cpu_simd/backend/neighbor_lists.h"



namespace
{
	using NeighborLists = Sim::NeighborLists_ChunkedDict_CPU_SIMD;

	// categories follow the public interface order: FF, FB, FR, RF, RB, RR
	using NeighborData = std::array<Tests::NeighborRows, 6>;
	constexpr std::array readCounts{
		&NeighborLists::CountFF, &NeighborLists::CountFB,
		&NeighborLists::CountFR, &NeighborLists::CountRF,
		&NeighborLists::CountRB, &NeighborLists::CountRR };
	constexpr std::array readChunks{
		&NeighborLists::FFChunk, &NeighborLists::FBChunk,
		&NeighborLists::FRChunk, &NeighborLists::RFChunk,
		&NeighborLists::RBChunk, &NeighborLists::RRChunk };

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
		data[0][0] = { 2, 0, 1 };
		data[0][1] = { 0 };
		data[0][N_F - 1] = { 2, 1 };
		data[1][0] = { 7, 2 };
		data[1][2] = { 1 };
		data[1][N_F - 1] = { 6, 0, 3 };
		data[2][0] = { 2, 0, 1 };
		data[2][1] = { 1 };
		data[2][N_F - 1] = { 0, 2 };
		data[3] = { { 2, 1 }, {}, { 0, 2, 1 } };
		data[4] = { { 6 }, { 2, 0 }, {} };
		data[5] = { { 2, 1 }, {}, { 0 } };
		return data;
	}

	void WriteFluidChunk(NeighborLists& lists, const NeighborData& data, const uint32_t chunk)
	{
		Tests::WriteFluidChunk(lists, chunk, data[0], data[1], data[2]);
	}

	void WriteRigidChunk(NeighborLists& lists, const NeighborData& data, const uint32_t chunk)
	{
		Tests::WriteRigidChunk(lists, chunk, data[3], data[4], data[5]);
	}

	void BuildLists(NeighborLists& lists, const NeighborData& data, const uint32_t N_B)
	{
		lists.Resize(static_cast<uint32_t>(data[0].size()), N_B, static_cast<uint32_t>(data[3].size()));
		lists.PrepareQueryWrite(true);
		for (uint32_t chunk = 0; chunk < lists.ChunkNumTotal(); chunk++) { WriteFluidChunk(lists, data, chunk); }
		for (uint32_t chunk = 0; chunk < lists.ChunkNumTotalRigid(); chunk++) { WriteRigidChunk(lists, data, chunk); }
	}

	// compares the counts and dictionaries of all categories
	void ExpectNeighbors(const NeighborLists& lists, const NeighborData& data, const uint32_t N_B)
	{
		const uint32_t N_F = static_cast<uint32_t>(data[0].size());
		const uint32_t N_R = static_cast<uint32_t>(data[3].size());
		const std::array<uint32_t, 6> targetCounts{ N_F, N_B, N_R, N_F, N_B, N_R };
		std::vector<float> idxAsFloat(std::max({ N_F, N_B, N_R }));
		for (uint32_t j = 0; j < idxAsFloat.size(); j++) { idxAsFloat[j] = static_cast<float>(j); }
		for (uint32_t category = 0; category < data.size(); category++)
		{
			SCOPED_TRACE(category);
			const uint32_t N_sources = static_cast<uint32_t>(data[category].size());
			for (uint32_t i = 0; i < N_sources; i++)
			{
				SCOPED_TRACE(i);
				EXPECT_EQ((lists.*readCounts[category])(i), data[category][i].size());
			}

			const uint32_t N_chunks = category < 3 ? lists.ChunkNumTotal() : lists.ChunkNumTotalRigid();
			for (uint32_t chunk = 0; chunk < N_chunks; chunk++)
			{
				SCOPED_TRACE(chunk);
				const auto view = (lists.*readChunks[category])(chunk);
				const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
				EXPECT_EQ(view.chunk, chunk);
				EXPECT_EQ(view.begin, begin);
				EXPECT_EQ(view.end, std::min(begin + CPU::N_SIMD_WIDTH, N_sources));

				// the dictionary stores each distinct neighbor of its lanes once
				constexpr uint32_t N_passNbrs = Sim::N_DICT_PASS_NEIGHBORS;
				std::vector<uint32_t> expected = Tests::DistinctChunkNeighbors(data[category], chunk);
				EXPECT_EQ(view.dict != nullptr, !expected.empty());
				ASSERT_EQ(view.N_dict % N_passNbrs, 0u);
				std::vector<uint32_t> actual;
				for (uint32_t dictIdx = 0; dictIdx < view.N_dict; dictIdx++)
				{
					const uint32_t j = view.NbrIdx(dictIdx);
					ASSERT_LT(j, targetCounts[category]);
					if (view.IsDictEntryUsed(dictIdx)) { actual.push_back(j); }
					else { EXPECT_EQ(j, view.NbrIdx(dictIdx - dictIdx % N_passNbrs)); }
				}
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
						const uint32_t j = view.NbrIdx(dictIdx);
						const uint32_t laneMask = Tests::ChunkLaneMask(data[category], chunk, j);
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

	// written chunks are readable through the dictionary interface, including the neighbors of tail lanes
	TEST_F(NeighborListStorageTests, PreservesChunkWrites)
	{
		const auto data = MakeMixedNeighbors(CPU::N_SIMD_WIDTH + 2);
		BuildLists(*lists_, data, 8);

		ExpectNeighbors(*lists_, data, 8);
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
			BuildLists(*lists_, data, counts[1]);

			EXPECT_EQ(lists_->ChunkNumTotal(), counts[0] == 0 ? 0u : 2u);
			ExpectNeighbors(*lists_, data, counts[1]);
		}
	}

	// empty categories remain empty beside populated categories sharing the same source particles
	TEST_F(NeighborListStorageTests, KeepsEmptyCategoriesIndependent)
	{
		auto data = MakeNeighborData(CPU::N_SIMD_WIDTH + 1, 0);
		data[0][0] = { 2, 1 };
		data[1].back() = { 4, 1 };
		BuildLists(*lists_, data, 8);

		ExpectNeighbors(*lists_, data, 8);
		EXPECT_EQ(lists_->FRChunk(0).N_dict, 0u);
		EXPECT_EQ(lists_->FRChunk(1).N_dict, 0u);
	}

	// chunk bounds and counts remain correct immediately below, at, and above a SIMD width
	TEST_F(NeighborListStorageTests, HandlesParticleCountsAroundChunkBoundary)
	{
		const std::array<uint32_t, 3> counts{ CPU::N_SIMD_WIDTH - 1, CPU::N_SIMD_WIDTH, CPU::N_SIMD_WIDTH + 1 };
		for (uint32_t i = 0; i < counts.size(); i++)
		{
			SCOPED_TRACE(counts[i]);
			const auto data = MakeMixedNeighbors(counts[i]);
			BuildLists(*lists_, data, 8);

			EXPECT_EQ(lists_->ChunkNumTotal(), i == 2 ? 2u : 1u);
			ExpectNeighbors(*lists_, data, 8);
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
			BuildLists(*lists_, data, 8);

			EXPECT_EQ(lists_->ChunkNumTotal(), N_F == 0 ? 0u : (N_F - 1) / CPU::N_SIMD_WIDTH + 1);
			ExpectNeighbors(*lists_, data, 8);
		}
	}

	// a partial query clears chunks it does not visit, while rigid chunks are rewritten explicitly
	TEST_F(NeighborListStorageTests, ClearsUnvisitedChunksBeforePartialRebuild)
	{
		const uint32_t N_F = 2 * CPU::N_SIMD_WIDTH + 1;
		BuildLists(*lists_, MakeMixedNeighbors(N_F), 8);
		auto data = MakeNeighborData(N_F, 3);
		data[0][CPU::N_SIMD_WIDTH] = { 1, 0 };
		data[1][CPU::N_SIMD_WIDTH] = { 2 };
		data[2][CPU::N_SIMD_WIDTH] = { 1 };

		lists_->PrepareQueryWrite(false);
		WriteFluidChunk(*lists_, data, 1);
		for (uint32_t chunk = 0; chunk < lists_->ChunkNumTotalRigid(); chunk++) { WriteRigidChunk(*lists_, data, chunk); }

		ExpectNeighbors(*lists_, data, 8);
	}

	// dict entries take a second base for neighbors beyond 15-bit reach of the lowest one,
	// so only spans that two 15-bit windows cannot cover store absolute indices
	TEST_F(NeighborListStorageTests, PreservesIndicesAtCompressionBoundaries)
	{
		const std::array<std::vector<uint32_t>, 4> neighbors{ {
			{ 17 + 32'767, 17, 18 },
			{ 17 + 32'768, 17, 18, 17 + 32'768 + 32'767 },
			{ 17 + 32'768, 17, 18, 17 + 32'768 + 32'768 },
			{ 17 + 65'536, 17, 17 + 32'767, 17 + 65'536 + 32'767 } } };
		const std::array<Sim::NbrChunkFormat, 4> formats{
			Sim::NbrChunkFormat::Delta16, Sim::NbrChunkFormat::Delta16,
			Sim::NbrChunkFormat::Abs32, Sim::NbrChunkFormat::Delta16 };
		for (uint32_t i = 0; i < neighbors.size(); i++)
		{
			SCOPED_TRACE(i);
			auto data = MakeNeighborData(2, 0);
			data[1][0] = neighbors[i];
			data[1][1] = { 18 };
			BuildLists(*lists_, data, 140'000);

			ExpectNeighbors(*lists_, data, 140'000);
			EXPECT_EQ(lists_->FBChunk(0).format, formats[i]);
		}
	}

	// particles find the entries within the kernel radius at the given positions, in dictionary order
	TEST_F(NeighborListStorageTests, FindsNeighborsByDistance)
	{
		// (the dictionary holds 5, 1, 3, 0, in another order with shared passes)
		auto data = MakeNeighborData(6, 6);
		for (const uint32_t category : { 0u, 4u, 5u })
		{
			data[category][0] = { 5, 1, 3 };
			data[category][1] = { 5, 1, 3, 0 };
		}
		BuildLists(*lists_, data, 6);

		const std::vector<uint32_t> bodyIdR{ 0, 1, 2, 1, 2, 2 };
		const auto ExpectSpan = [](const Sim::NeighborSpan& actual, std::vector<uint32_t> expected)
		{
			std::vector<uint32_t> neighbors(actual.data, actual.data + actual.N);
			if (Sim::N_DICT_PASS_NEIGHBORS > 1)
			{
				std::sort(neighbors.begin(), neighbors.end());
				std::sort(expected.begin(), expected.end());
			}
			EXPECT_EQ(neighbors, expected);
		};
		const auto ExpectLists = [&](const uint32_t i, const std::vector<float>& xPos,
			const std::vector<uint32_t>& expected, const std::vector<uint32_t>& expectedRR)
		{
			const std::vector<float> zeroPos(xPos.size(), 0.0f);
			const float* x = xPos.data();
			const float* zero = zeroPos.data();
			ExpectSpan(lists_->FF(i, x, zero, zero, 1.0f), expected);
			ExpectSpan(lists_->RB(i, x, zero, zero, x, zero, zero, 1.0f), expected);
			// (rigid neighbors of the same body are left out)
			ExpectSpan(lists_->RR(i, x, zero, zero, bodyIdR.data(), 1.0f), expectedRR);
		};

		// (the cutoff at 1 is inclusive)
		ExpectLists(1, { 1.5f, 0.0f, 0.0f, -0.5f, 0.0f, 1.0f }, { 5, 1, 3 }, { 5 });
		// moved particles can enter and leave the list
		ExpectLists(1, { 0.5f, 0.0f, 0.0f, -0.5f, 0.0f, 1.25f }, { 1, 3, 0 }, { 0 });
		// particles without counted neighbors stay without them
		ExpectLists(2, { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }, {}, {});
	}

	// dictionaries are written across write blocks, over growing and shrinking rebuilds
	TEST_F(NeighborListStorageTests, WritesDictionariesAcrossWriteBlocks)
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
			BuildLists(*lists_, data, 8);

			ExpectNeighbors(*lists_, data, 8);
			for (uint32_t chunk = 0; chunk < lists_->ChunkNumTotal(); chunk++)
			{
				SCOPED_TRACE(chunk);
				const auto view = lists_->FFChunk(chunk);
				ASSERT_NE(view.dict, nullptr);
				// (shared passes store the neighbors of many lanes first instead)
				if (Sim::N_DICT_PASS_NEIGHBORS > 1) { continue; }
				const auto distinct = Tests::DistinctChunkNeighbors(data[0], chunk);
				ASSERT_EQ(view.N_dict, distinct.size());
				for (uint32_t dictIdx = 0; dictIdx < view.N_dict; dictIdx++)
				{
					EXPECT_EQ(view.NbrIdx(dictIdx), distinct[dictIdx]);
				}
			}
		}
	}

	// neighbors without common lanes share passes up to the pass size, neighbors of the same lane never do
	TEST_F(NeighborListStorageTests, PacksNeighborsIntoPasses)
	{
		constexpr uint32_t N_passNbrs = Sim::N_DICT_PASS_NEIGHBORS;
		// four neighbors covering a quarter of the lanes each fill one shared pass
		auto laneGroups = MakeNeighborData(CPU::N_SIMD_WIDTH, 0);
		for (uint32_t i = 0; i < CPU::N_SIMD_WIDTH; i++) { laneGroups[0][i] = { i / (CPU::N_SIMD_WIDTH / 4) }; }
		BuildLists(*lists_, laneGroups, 8);
		ExpectNeighbors(*lists_, laneGroups, 8);
		EXPECT_EQ(lists_->FFChunk(0).DictPassNum(), 4u / N_passNbrs);

		auto separateLanes = MakeNeighborData(CPU::N_SIMD_WIDTH, 0);
		for (uint32_t i = 0; i < CPU::N_SIMD_WIDTH; i++) { separateLanes[0][i] = { CPU::N_SIMD_WIDTH - 1 - i }; }
		BuildLists(*lists_, separateLanes, 8);
		ExpectNeighbors(*lists_, separateLanes, 8);
		EXPECT_EQ(lists_->FFChunk(0).DictPassNum(), (CPU::N_SIMD_WIDTH + N_passNbrs - 1) / N_passNbrs);

		auto sameLane = MakeNeighborData(40, 0);
		for (uint32_t j = 0; j < 40; j++) { sameLane[0][1].push_back(j); }
		BuildLists(*lists_, sameLane, 8);
		ExpectNeighbors(*lists_, sameLane, 8);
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
		BuildLists(*lists_, mixedLanes, 8);
		ExpectNeighbors(*lists_, mixedLanes, 8);
	}

	// dict pages that the following queries leave unused are freed, here after one large query over 8 MB
	// (the pages are checked every 64 queries, so 127 small queries span a whole check window without it)
	TEST_F(NeighborListStorageTests, FreesDictPagesUnusedByLaterQueries)
	{
		const uint32_t N_chunks = 18'000;
		const auto RebuildLists = [&](const uint32_t N_dict)
		{
			lists_->Resize(N_chunks * CPU::N_SIMD_WIDTH, 0, 0);
			lists_->PrepareQueryWrite(true);
			// (the first lane of every chunk has the same N_dict neighbors)
			std::vector<uint32_t> distinct(N_dict);
			for (uint32_t n = 0; n < N_dict; n++) { distinct[n] = n; }
			const std::vector<uint32_t> laneMasks(N_dict, 1u);
			std::array<uint32_t, CPU::N_SIMD_WIDTH> countsFF{};
			countsFF[0] = N_dict;
			const std::array<uint32_t, CPU::N_SIMD_WIDTH> noCounts{};
			for (uint32_t chunk = 0; chunk < N_chunks; chunk++)
			{
				lists_->WriteFluidChunk(chunk,
					{ countsFF.data(), 0, N_dict - 1, N_dict, distinct.data(), laneMasks.data() },
					{ noCounts.data(), std::numeric_limits<uint32_t>::max(), 0, 0, nullptr, nullptr },
					{ noCounts.data(), std::numeric_limits<uint32_t>::max(), 0, 0, nullptr, nullptr });
			}
		};

		RebuildLists(256);
		const uint64_t N_allocBytesLarge = lists_->GetMemUsage().fluid.N_allocBytes;
		for (uint32_t query = 0; query < 127; query++) { RebuildLists(1); }
		EXPECT_LT(lists_->GetMemUsage().fluid.N_allocBytes, N_allocBytesLarge);
		EXPECT_EQ(lists_->FFChunk(0).DictPassNum(), 1u);
	}

	// dictionaries count towards the species of their neighbor relation, the rest of the dict pages towards fluid
	TEST_F(NeighborListStorageTests, CountsDictMemoryPerSpecies)
	{
		const uint32_t N_F = 2 * CPU::N_SIMD_WIDTH + 1;
		auto data = MakeMixedNeighbors(N_F);
		BuildLists(*lists_, data, 8);
		const auto usage = lists_->GetMemUsage();

		std::array<uint64_t, 6> dictBytes{};
		for (uint32_t category = 0; category < data.size(); category++)
		{
			const uint32_t N_chunks = category < 3 ? lists_->ChunkNumTotal() : lists_->ChunkNumTotalRigid();
			for (uint32_t chunk = 0; chunk < N_chunks; chunk++)
			{
				const auto view = (lists_.get()->*readChunks[category])(chunk);
				dictBytes[category] += Sim::DictBytes(view.format, view.N_dict);
			}
			if (category > 0) { EXPECT_GT(dictBytes[category], 0u); }
		}

		// the same lists with neighbors in the FF list only
		for (uint32_t category = 1; category < data.size(); category++)
		{
			for (auto& neighbors : data[category]) { neighbors.clear(); }
		}
		BuildLists(*lists_, data, 8);
		const auto usageFF = lists_->GetMemUsage();

		EXPECT_EQ(usage.boundary.N_usedBytes - usageFF.boundary.N_usedBytes, dictBytes[1]);
		EXPECT_EQ(usage.rigid.N_usedBytes - usageFF.rigid.N_usedBytes,
			dictBytes[2] + dictBytes[3] + dictBytes[4] + dictBytes[5]);
		EXPECT_EQ(
			usage.fluid.N_allocBytes + usage.boundary.N_allocBytes + usage.rigid.N_allocBytes,
			usageFF.fluid.N_allocBytes + usageFF.boundary.N_allocBytes + usageFF.rigid.N_allocBytes);

		// the unused rest of the write blocks does not count as used
		for (auto& neighbors : data[0]) { neighbors.clear(); }
		BuildLists(*lists_, data, 8);
		const auto usageEmpty = lists_->GetMemUsage();
		EXPECT_GT(dictBytes[0], 0u);
		EXPECT_EQ(usage.fluid.N_usedBytes - usageEmpty.fluid.N_usedBytes, dictBytes[0]);
		EXPECT_EQ(usageFF.fluid.N_usedBytes, usage.fluid.N_usedBytes);
	}

	// the species share the dict pages, so the max of their sum stays below the sum of their maxima
	TEST(NeighborListMemoryTests, TracksMaxOfAllSpeciesTogether)
	{
		using enum Mem::MemBucket;
		Mem::MemoryTracker tracker(Sim::SimParams{});
		const auto RecordStep = [&](const uint64_t step,
			const Mem::MemUsage& fluid, const Mem::MemUsage& boundary, const Mem::MemUsage& rigid)
		{
			tracker.BeginStep();
			Mem::Set(tracker.GetCurrentRecord(), Neighbors_ListStorageF, fluid);
			Mem::Set(tracker.GetCurrentRecord(), Neighbors_ListStorageB, boundary);
			Mem::Set(tracker.GetCurrentRecord(), Neighbors_ListStorageR, rigid);
			tracker.EndStep(step, 0.0);
		};

		// boundary and rigid dictionaries take over a part of the same 8 pages, then all lists shrink
		RecordStep(1, { 5, 8 }, { 0, 0 }, { 0, 0 });
		RecordStep(2, { 4, 5 }, { 2, 2 }, { 1, 1 });
		RecordStep(3, { 1, 2 }, { 1, 1 }, { 1, 1 });

		EXPECT_EQ(tracker.GetMem_Max_Alloc(Neighbors_ListStorageF), 8u);
		EXPECT_EQ(tracker.GetMem_Max_Alloc(Neighbors_ListStorageB), 2u);
		EXPECT_EQ(tracker.GetMem_Max_Alloc(Neighbors_ListStorageR), 1u);
		const Mem::MemUsage max = tracker.GetMem_Max_NeighborLists(Mem::MemSpace::RAM);
		EXPECT_EQ(max.N_usedBytes, 7u);
		EXPECT_EQ(max.N_allocBytes, 8u);
		EXPECT_EQ(tracker.GetMem_Max_NeighborLists(Mem::MemSpace::VRAM).N_allocBytes, 0u);

		Sync::MemSnapshot snap{};
		tracker.PackMemSnapshot(snap);
		const Mem::NeighborListMemMax& snapMax = snap.maxNeighborLists[Mem::GetIdx(Mem::MemSpace::RAM)];
		EXPECT_EQ(snapMax.total.N_usedBytes, 7u);
		EXPECT_EQ(snapMax.total.N_allocBytes, 8u);
		// the fluid share belongs to the step of each max, step 2 for used and step 1 for allocated memory
		EXPECT_EQ(snapMax.fluid.N_usedBytes, 4u);
		EXPECT_EQ(snapMax.fluid.N_allocBytes, 8u);
	}

	// crowded chunks are stored up to the maximum dictionary size, more distinct neighbors are rejected
	TEST_F(NeighborListStorageTests, LimitsDictSize)
	{
		for (const uint32_t N_distinct : { 257u, Sim::N_DICT_SIZE_MAX, Sim::N_DICT_SIZE_MAX + 1 })
		{
			SCOPED_TRACE(N_distinct);
			auto data = MakeNeighborData(1, 2);
			for (uint32_t j = 1; j <= N_distinct; j++) { data[4][0].push_back(j); }
			// the second lane shares every neighbor, so it adds no dict entries
			data[4][1].assign(data[4][0].rbegin(), data[4][0].rend());
			if (N_distinct > Sim::N_DICT_SIZE_MAX)
			{
				EXPECT_THROW(BuildLists(*lists_, data, N_distinct + 1), std::runtime_error);
				continue;
			}
			BuildLists(*lists_, data, N_distinct + 1);

			ExpectNeighbors(*lists_, data, N_distinct + 1);
		}
	}
}
