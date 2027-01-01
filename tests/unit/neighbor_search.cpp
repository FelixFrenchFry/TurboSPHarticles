// neighbor_search.cpp

// external
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

// internal
#include "source/simulation/cpu_simd/backend/cpu_simd_backend.h"
#ifdef TURBOSPHARTICLES_WITH_CUDA
#include "source/simulation/gpu_cuda/backend/common.cuh"
#include "source/simulation/gpu_cuda/backend/gpu_cuda_backend.h"
#include "source/simulation/gpu_cuda/gpu_utils.h"
#endif



namespace Sim
{
	// test access to neighbor lists and counts
	// (scene loading and search execution use the public backend API)
	class NeighborSearchTestAccess
	{
	public:
		static const NeighborLists_ChunkedDict_CPU_SIMD& NeighborLists(const SimBackend_CPU_SIMD& backend)
		{
			return *backend.neighborList_;
		}

		// world positions, which the rigid particle view does not hold
		static std::array<const float*, 3> RigidPositions(const SimBackend_CPU_SIMD& backend)
		{
			return { backend.xPosR_.data(), backend.yPosR_.data(), backend.zPosR_.data() };
		}

#ifdef TURBOSPHARTICLES_WITH_CUDA
		// the GPU backend has no public distributed particle layout yet
		static void ConfigureDistributedFluidLayout(SimBackend_GPU_CUDA& backend, const uint32_t N_ownedF)
		{
			backend.N_ownedF_ = N_ownedF;
			backend.useDistributedParticleLayout_ = true;
		}

		// fluid IDs and FF counts in the current local particle order
		static std::vector<uint64_t> FluidIds(const SimBackend_GPU_CUDA& backend)
		{
			return CopyToHost(backend.d_idF_, backend.N_F_, backend.stream_);
		}

		static std::vector<uint16_t> NeighborCountsFF(const SimBackend_GPU_CUDA& backend)
		{
			return CopyToHost(backend.d_nbrCountFF_, backend.N_F_, backend.stream_);
		}

		static std::vector<uint16_t> NeighborCountsFR(const SimBackend_GPU_CUDA& backend)
		{
			return CopyToHost(backend.d_nbrCountFR_, backend.N_F_, backend.stream_);
		}

		// particle IDs of one population in the current local particle order
		static std::vector<uint64_t> Ids(const SimBackend_GPU_CUDA& backend, const uint32_t population)
		{
			if (population == 0) { return FluidIds(backend); }
			if (population == 1) { return CopyToHost(backend.d_idB_, backend.N_B_, backend.stream_); }
			return CopyToHost(backend.d_idR_, backend.N_R_, backend.stream_);
		}

		struct DecodedNbrList
		{
			std::vector<uint16_t> counts;
			std::vector<GPU::NbrChunk> chunks;
			std::vector<std::vector<uint32_t>> neighbors; // neighbor indices of each particle
		};

		static DecodedNbrList NeighborList(const SimBackend_GPU_CUDA& backend, const GPU::NbrList list)
		{
			switch (list)
			{
			case GPU::NbrList::FF:
				return Decode(backend, backend.N_F_, backend.d_nbrCountFF_, backend.d_nbrChunksFF_,
					backend.d_nbrListDelta16FF_, backend.d_nbrListAbs32FF_);
			case GPU::NbrList::FB:
				return Decode(backend, backend.N_F_, backend.d_nbrCountFB_, backend.d_nbrChunksFB_,
					backend.d_nbrListDelta16FB_, backend.d_nbrListAbs32FB_);
			case GPU::NbrList::FR:
				return Decode(backend, backend.N_F_, backend.d_nbrCountFR_, backend.d_nbrChunksFR_,
					backend.d_nbrListDelta16FR_, backend.d_nbrListAbs32FR_);
			case GPU::NbrList::RF:
				return Decode(backend, backend.N_R_, backend.d_nbrCountRF_, backend.d_nbrChunksRF_,
					backend.d_nbrListDelta16RF_, backend.d_nbrListAbs32RF_);
			case GPU::NbrList::RB:
				return Decode(backend, backend.N_R_, backend.d_nbrCountRB_, backend.d_nbrChunksRB_,
					backend.d_nbrListDelta16RB_, backend.d_nbrListAbs32RB_);
			default:
				return Decode(backend, backend.N_R_, backend.d_nbrCountRR_, backend.d_nbrChunksRR_,
					backend.d_nbrListDelta16RR_, backend.d_nbrListAbs32RR_);
			}
		}

		// whether the last search had space for the list in its first query
		static bool NeighborListFit(const SimBackend_GPU_CUDA& backend, const GPU::NbrList list)
		{
			return backend.nbrListsFit_[static_cast<uint32_t>(list)];
		}

		static void ReleaseNeighborListStorageFB(SimBackend_GPU_CUDA& backend)
		{
			backend.d_nbrListDelta16FB_.Release();
			backend.d_nbrListAbs32FB_.Release();
		}

	private:
		// reads the neighbors of N particles from the neighbor blocks of their chunks
		static DecodedNbrList Decode(
			const SimBackend_GPU_CUDA& backend, const uint32_t N,
			const DeviceBuffer<uint16_t>& d_nbrCount, const DeviceBuffer<GPU::NbrChunk>& d_nbrChunks,
			const DeviceBuffer<uint16_t>& d_nbrListDelta16, const DeviceBuffer<uint32_t>& d_nbrListAbs32)
		{
			DecodedNbrList list;
			list.counts = CopyToHost(d_nbrCount, N, backend.stream_);
			list.chunks = CopyToHost(d_nbrChunks, GPU::ChunkNumTotal(N), backend.stream_);
			list.neighbors.resize(N);
			const auto delta16 = CopyToHost(d_nbrListDelta16, d_nbrListDelta16.Size(), backend.stream_);
			const auto abs32 = CopyToHost(d_nbrListAbs32, d_nbrListAbs32.Size(), backend.stream_);

			for (uint32_t i = 0; i < N; i++)
			{
				const GPU::NbrChunk& chunk = list.chunks[i / GPU::N_CHUNK_WIDTH];
				for (uint32_t block = 0; block < chunk.N_blocks; block++)
				{
					uint32_t mask = chunk.NbrMask(block, i % GPU::N_CHUNK_WIDTH, delta16.data(), abs32.data());
					for (; mask != 0u; mask &= mask - 1u)
					{
						list.neighbors[i].push_back(
							chunk.NbrIdx(block, std::countr_zero(mask), delta16.data(), abs32.data()));
					}
				}
			}
			return list;
		}

		// particle buffers may hold growth capacity past the particle count
		template<typename T>
		static std::vector<T> CopyToHost(const DeviceBuffer<T>& buffer, const uint64_t N, const cudaStream_t stream)
		{
			std::vector<T> host(N);
			GPU::Copy_DeviceToHost(host.data(), buffer.Data(), host.size(), stream);
			GPU::StreamSync(stream);
			return host;
		}
#endif
	};
}

namespace
{
	struct SearchParticle
	{
		uint64_t id;
		glm::vec3 position;
		uint32_t bodyIdx = 0;
	};

	// populations follow the universal state order: fluid, boundary, rigid
	using SearchParticles = std::array<std::vector<SearchParticle>, 3>;
	using NeighborIdsByParticle = std::map<uint64_t, std::vector<uint64_t>>;

	SearchParticles MakeParticles(const std::vector<glm::vec3>& fluid,
		const std::vector<glm::vec3>& boundary = {}, const std::vector<glm::vec3>& rigid = {},
		const std::vector<uint32_t>& bodyIds = {})
	{
		const std::array<std::span<const glm::vec3>, 3> positions{ fluid, boundary, rigid };
		SearchParticles particles;
		for (uint32_t population = 0; population < particles.size(); population++)
		{
			for (uint32_t i = 0; i < positions[population].size(); i++)
			{
				// noncontiguous, descending IDs distinguish identity from local index and sorting order
				const uint64_t id = 5'000'000'000ull * (population + 1) + 17 * (positions[population].size() - i);
				const uint32_t bodyIdx = population == 2 ? (bodyIds.empty() ? i : bodyIds[i]) : 0;
				particles[population].push_back({ id, positions[population][i], bodyIdx });
			}
		}
		return particles;
	}

	Sync::UniversalSimState MakeState(const SearchParticles& particles)
	{
		Sync::UniversalSimState state;
		state.ResizeFluid(particles[0].size());
		state.ResizeBoundary(particles[1].size());
		state.ResizeRigid(particles[2].size());
		for (uint32_t i = 0; i < particles[0].size(); i++)
		{
			const auto& particle = particles[0][i];
			state.particlesF.id[i] = particle.id;
			state.particlesF.xPos[i] = particle.position.x;
			state.particlesF.yPos[i] = particle.position.y;
			state.particlesF.zPos[i] = particle.position.z;
		}
		for (uint32_t i = 0; i < particles[1].size(); i++)
		{
			const auto& particle = particles[1][i];
			state.particlesB.id[i] = particle.id;
			state.particlesB.xPos[i] = particle.position.x;
			state.particlesB.yPos[i] = particle.position.y;
			state.particlesB.zPos[i] = particle.position.z;
			state.particlesB.volB[i] = 1.0f;
			state.particlesB.psiB[i] = 1000.0f;
		}
		uint32_t N_bodies = 0;
		for (const auto& particle : particles[2]) { N_bodies = std::max(N_bodies, particle.bodyIdx + 1); }
		state.ResizeRigidBodies(N_bodies);
		for (uint32_t bodyIdx = 0; bodyIdx < N_bodies; bodyIdx++)
		{
			state.rigidBodies.id[bodyIdx] = bodyIdx;
			state.rigidBodies.mass[bodyIdx] = 1.0f;
			state.rigidBodies.massInv[bodyIdx] = 1.0f;
			state.rigidBodies.iBodyInv00[bodyIdx] = 1.0f;
			state.rigidBodies.iBodyInv11[bodyIdx] = 1.0f;
			state.rigidBodies.iBodyInv22[bodyIdx] = 1.0f;
		}
		for (uint32_t i = 0; i < particles[2].size(); i++)
		{
			const auto& particle = particles[2][i];
			state.particlesR.id[i] = particle.id;
			state.particlesR.bodyId[i] = particle.bodyIdx;
			// identity orientation and zero center of mass make relative and world positions equal
			state.particlesR.xPosRel[i] = particle.position.x;
			state.particlesR.yPosRel[i] = particle.position.y;
			state.particlesR.zPosRel[i] = particle.position.z;
			state.particlesR.volR[i] = 1.0f;
			state.particlesR.psiR[i] = 1000.0f;
			state.rigidBodies.rigidParticleCount[particle.bodyIdx]++;
		}
		return state;
	}

	// independent all-pairs reference, including fluid self-neighbors and rigid body exclusions
	NeighborIdsByParticle ReferenceNeighbors(const SearchParticles& particles, const uint32_t source,
		const uint32_t target, const double radiusSqu)
	{
		NeighborIdsByParticle result;
		for (const auto& a : particles[source])
		{
			auto& neighbors = result[a.id];
			for (const auto& b : particles[target])
			{
				if (source == 2 && target == 2 && a.bodyIdx == b.bodyIdx) { continue; }
				const double dx = static_cast<double>(a.position.x) - b.position.x;
				const double dy = static_cast<double>(a.position.y) - b.position.y;
				const double dz = static_cast<double>(a.position.z) - b.position.z;
				if (dx * dx + dy * dy + dz * dz <= radiusSqu) { neighbors.push_back(b.id); }
			}
			std::sort(neighbors.begin(), neighbors.end());
		}
		return result;
	}

	void ExpectNeighbors(const Sim::SimBackend_CPU_SIMD& backend, const SearchParticles& particles, const float radiusSqu)
	{
		const auto& lists = Sim::NeighborSearchTestAccess::NeighborLists(backend);
		const std::array<std::span<const uint64_t>, 3> ids{
			backend.GetFluidParticleView().id, backend.GetBoundaryParticleView().id, backend.GetRigidParticleView().id };
		const auto viewF = backend.GetFluidParticleView();
		const auto viewB = backend.GetBoundaryParticleView();
		const auto viewR = backend.GetRigidParticleView();
		const std::array<std::array<const float*, 3>, 3> positions{{
			{ viewF.xPos.data(), viewF.yPos.data(), viewF.zPos.data() },
			{ viewB.xPos.data(), viewB.yPos.data(), viewB.zPos.data() },
			Sim::NeighborSearchTestAccess::RigidPositions(backend) }};
		constexpr std::array readCounts{
			&Sim::NeighborLists_ChunkedDict_CPU_SIMD::CountFF, &Sim::NeighborLists_ChunkedDict_CPU_SIMD::CountFB,
			&Sim::NeighborLists_ChunkedDict_CPU_SIMD::CountFR, &Sim::NeighborLists_ChunkedDict_CPU_SIMD::CountRF,
			&Sim::NeighborLists_ChunkedDict_CPU_SIMD::CountRB, &Sim::NeighborLists_ChunkedDict_CPU_SIMD::CountRR };
		constexpr std::array readChunks{
			&Sim::NeighborLists_ChunkedDict_CPU_SIMD::FFChunk, &Sim::NeighborLists_ChunkedDict_CPU_SIMD::FBChunk,
			&Sim::NeighborLists_ChunkedDict_CPU_SIMD::FRChunk, &Sim::NeighborLists_ChunkedDict_CPU_SIMD::RFChunk,
			&Sim::NeighborLists_ChunkedDict_CPU_SIMD::RBChunk, &Sim::NeighborLists_ChunkedDict_CPU_SIMD::RRChunk };
		constexpr std::array<uint32_t, 6> sources{ 0, 0, 0, 2, 2, 2 };
		constexpr std::array<uint32_t, 6> targets{ 0, 1, 2, 0, 1, 2 };
		for (uint32_t population = 0; population < particles.size(); population++)
		{
			EXPECT_EQ(ids[population].size(), particles[population].size());
		}
		for (uint32_t category = 0; category < sources.size(); category++)
		{
			SCOPED_TRACE(category);
			const uint32_t source = sources[category];
			const uint32_t target = targets[category];
			NeighborIdsByParticle actual;
			for (uint32_t i = 0; i < ids[source].size(); i++)
			{
				SCOPED_TRACE(ids[source][i]);
				const auto [entry, inserted] = actual.emplace(ids[source][i], std::vector<uint64_t>{});
				ASSERT_TRUE(inserted);
				// dictionary entries of the chunk within the cutoff, without the own rigid body
				std::vector<uint32_t> neighbors;
				const auto view = (lists.*readChunks[category])(i / CPU::N_SIMD_WIDTH);
				for (uint32_t dictIdx = 0; dictIdx < view.N_dict; dictIdx++)
				{
					if (!view.IsDictEntryUsed(dictIdx)) { continue; }
					const uint32_t j = view.ReadDictNeighborIdx(dictIdx);
					ASSERT_LT(j, ids[target].size());
					if (category == 5 && viewR.bodyId[i] == viewR.bodyId[j]) { continue; }
					const glm::vec3 displacement{
						positions[source][0][i] - positions[target][0][j],
						positions[source][1][i] - positions[target][1][j],
						positions[source][2][i] - positions[target][2][j] };
					const float distSqu = std::fmaf(displacement.x, displacement.x,
						std::fmaf(displacement.y, displacement.y, displacement.z * displacement.z));
					if (distSqu <= radiusSqu) { neighbors.push_back(j); }
				}
				EXPECT_EQ(neighbors.size(), (lists.*readCounts[category])(i));

				// the per-particle lists hold the same neighbors
				if (category == 0 || category >= 4)
				{
					const auto& [xF, yF, zF] = positions[0];
					const auto& [xB, yB, zB] = positions[1];
					const auto& [xR, yR, zR] = positions[2];
					const auto span = category == 0 ? lists.FF(i, xF, yF, zF, radiusSqu)
						: category == 4 ? lists.RB(i, xR, yR, zR, xB, yB, zB, radiusSqu)
						: lists.RR(i, xR, yR, zR, viewR.bodyId.data(), radiusSqu);
					EXPECT_EQ(std::vector<uint32_t>(span.data, span.data + span.N), neighbors);
				}
				for (const uint32_t j : neighbors)
				{
					entry->second.push_back(ids[target][j]);
				}
				// preserve duplicates so repeated neighbors cannot disappear during comparison
				std::sort(entry->second.begin(), entry->second.end());
			}
			EXPECT_EQ(actual, ReferenceNeighbors(particles, source, target, radiusSqu));
		}
	}

	class NeighborSearchTests : public testing::Test
	{
	protected:
		void SetUp() override
		{
			params_.particleSizeF = 0.5f;
			params_.particleSizeB = 0.5f;
			params_.particleSizeInvF = 2.0f;
			params_.particleSizeInvB = 2.0f;
			params_.kernelRadius = 1.0f;
			params_.kernelRadiusSqu = 1.0f;
			params_.distHaloRadius = 1.0f;
			params_.massF = 125.0f;
			params_.massB = 125.0f;
			params_.expctdAvgNbrCountHardMax_FF = 0;
			params_.expctdAvgNbrCountHardMax_FB = 0;
			benchmarks_ = std::make_unique<Bench::BenchmarksTracker>(params_);
			backend_ = std::make_unique<Sim::SimBackend_CPU_SIMD>(*benchmarks_);
		}

		void SearchAndExpect(const SearchParticles& particles)
		{
			backend_->ExecuteNeighborSearch(params_);
			ExpectNeighbors(*backend_, particles, params_.kernelRadiusSqu);
		}

		void LoadAndSearch(const SearchParticles& particles)
		{
			auto state = MakeState(particles);
			backend_->PullFromUniversalSimState(state, params_);
			SearchAndExpect(particles);
		}

		Sim::SimParams params_;
		std::unique_ptr<Bench::BenchmarksTracker> benchmarks_;
		std::unique_ptr<Sim::SimBackend_CPU_SIMD> backend_;
	};

	// shuffled input order and separate clusters exercise all six neighbor categories by stable ID
	TEST_F(NeighborSearchTests, FindsMixedPopulationNeighbors)
	{
		const auto particles = MakeParticles(
			{ { 3.0f, 0.0f, 0.0f }, { -0.25f, 0.0f, 0.0f }, { 0.5f, 0.25f, 0.0f },
				{ -3.0f, 1.0f, 0.0f }, { 0.25f, -0.5f, 0.25f } },
			{ { -3.0f, 0.5f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 3.5f, 0.25f, 0.0f }, { 6.0f, 6.0f, 6.0f } },
			{ { 0.25f, 0.25f, 0.25f }, { -0.5f, 0.25f, 0.0f }, { 3.25f, 0.0f, 0.0f }, { -3.0f, 1.5f, 0.0f } },
			{ 0, 0, 1, 2 });

		LoadAndSearch(particles);
	}

	// exactly representable axis-aligned cases separate the inclusive cutoff from its neighboring floats
	TEST_F(NeighborSearchTests, IncludesExactCutoffAndExcludesOutsidePairs)
	{
		const float inside = std::nextafter(1.0f, 0.0f);
		const float outside = std::nextafter(1.0f, 2.0f);
		const auto particles = MakeParticles(
			{ { outside, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { inside, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f } },
			{ { -outside, 0.0f, 0.0f }, { -1.0f, 0.0f, 0.0f }, { -inside, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } },
			{ { 1.0f, 0.0f, 0.0f }, { outside, 0.0f, 0.0f }, { inside, 0.0f, 0.0f }, { -1.0f, 0.0f, 0.0f } });

		LoadAndSearch(particles);
	}

	// this offset rounds to the cutoff with separate multiply-adds, but is outside with nested FMA
	TEST_F(NeighborSearchTests, ExcludesOffAxisPairsJustOutsideCutoff)
	{
		const std::vector<glm::vec3> positions{ { 0.0f, 0.0f, 0.0f }, { 0.1f, 0.3f, 0.94868332f } };
		LoadAndSearch(MakeParticles(positions, positions, positions));
	}

	// binary-fraction coordinates cross positive and negative cell faces, edges, and corners
	TEST_F(NeighborSearchTests, FindsNeighborsAcrossCellBoundaries)
	{
		const auto particles = MakeParticles(
			{ { -0.125f, -0.125f, -0.125f }, { 0.125f, -0.125f, -0.125f },
				{ 0.125f, 0.125f, -0.125f }, { 0.125f, 0.125f, 0.125f },
				{ -1.125f, -0.125f, 0.125f }, { -0.875f, 0.125f, -0.125f }, { 2.125f, 2.125f, 2.125f } },
			{ { 0.875f, -0.125f, 0.125f }, { 1.125f, 0.125f, -0.125f }, { -0.125f, 0.125f, 0.125f } },
			{ { -0.125f, 0.125f, -0.125f }, { 0.125f, -0.125f, 0.125f } });

		LoadAndSearch(particles);
	}

	// smaller cells require querying beyond adjacent cells, including after the cell size changes
	TEST_F(NeighborSearchTests, SearchesBeyondAdjacentCellsWhenCellsAreSmall)
	{
		const auto particles = MakeParticles(
			{ { 0.125f, 0.125f, 0.125f }, { 0.875f, 0.125f, 0.125f },
				{ -0.625f, 0.125f, 0.125f }, { 2.125f, 0.125f, 0.125f } },
			{ { 0.125f, 0.875f, 0.125f }, { 0.125f, -0.625f, 0.125f } },
			{ { 0.125f, 0.125f, 0.875f }, { 0.125f, 0.125f, -0.625f } });
		LoadAndSearch(particles);
		for (const float ratio : { 0.5f, 0.25f, 1.0f })
		{
			SCOPED_TRACE(ratio);
			params_.gridCellSizeRatio = ratio;
			SearchAndExpect(particles);
		}
	}

	// unit cells and 9 cells of padding on each side give the full 20-bit frame at this span
	// (check the oversized frame first so the extra cell cannot fit in an existing frame's padding)
	TEST_F(NeighborSearchTests, HandlesCellFramesAroundAxisLimit)
	{
		constexpr float maxSpan = 1'048'557.0f;
		const glm::vec3 origin{ 0.0f };
		for (int axis = 0; axis < 3; axis++)
		{
			SCOPED_TRACE(axis);
			glm::vec3 outside{ 0.0f };
			outside[axis] = maxSpan + 1.0f;
			auto oversized = MakeState(MakeParticles({ origin, outside }));
			backend_->PullFromUniversalSimState(oversized, params_);
			EXPECT_THROW(backend_->ExecuteNeighborSearch(params_), std::runtime_error);

			glm::vec3 edge{ 0.0f };
			edge[axis] = maxSpan;
			auto neighbor = edge;
			neighbor[axis] -= 0.5f;
			LoadAndSearch(MakeParticles({ origin, edge, neighbor }));
		}
	}

	// out-of-frame particles sort last in their owned or halo range and have no neighbors
	TEST_F(NeighborSearchTests, SortsOutOfFrameParticlesLastInEachPartition)
	{
		const auto particles = MakeParticles(
			{ { -64.0f, 0.0f, 0.0f }, { 0.25f, 0.0f, 0.0f },
				{ 64.0f, 0.0f, 0.0f }, { 0.75f, 0.0f, 0.0f } });
		auto state = MakeState(particles);
		backend_->SetSimDomainBounds(glm::vec3{ -2.0f }, glm::vec3{ 2.0f });
		backend_->PullFromUniversalSimState(state, params_);
		ASSERT_TRUE(backend_->ConfigureDistributedParticleLayout(2, 0, 0));
		backend_->ExecuteNeighborSearch(params_);

		const auto ids = backend_->GetFluidParticleView().id;
		const auto& lists = Sim::NeighborSearchTestAccess::NeighborLists(*backend_);
		const std::array<uint64_t, 4> expectedIds{
			particles[0][1].id, particles[0][0].id, particles[0][3].id, particles[0][2].id };
		constexpr std::array<uint32_t, 4> expectedCounts{ 2, 0, 2, 0 };
		ASSERT_EQ(ids.size(), expectedIds.size());
		for (uint32_t i = 0; i < ids.size(); i++)
		{
			SCOPED_TRACE(i);
			EXPECT_EQ(ids[i], expectedIds[i]);
			EXPECT_EQ(lists.CountFF(i), expectedCounts[i]);
		}
	}

#ifdef TURBOSPHARTICLES_WITH_CUDA
	// tagged GPU sort keys keep out-of-frame particles last in each partition and halo cells reachable
	// (unit cells give 3 coordinate bits per axis for the small frame and the full 20 for the large one)
	TEST_F(NeighborSearchTests, SortsOutOfFrameParticlesLastInEachPartitionGPU)
	{
		int N_devices = 0;
		const cudaError_t countError = cudaGetDeviceCount(&N_devices);
		if (countError != cudaSuccess || N_devices == 0)
		{
			GTEST_SKIP() << "No CUDA device available";
		}

		const auto particles = MakeParticles(
			{ { -64.0f, 0.0f, 0.0f }, { 0.25f, 0.0f, 0.0f },
				{ -32.0f, 0.0f, 0.0f }, { 0.75f, 0.0f, 0.0f } });
		const std::array<uint64_t, 4> expectedIds{
			particles[0][1].id, particles[0][0].id, particles[0][3].id, particles[0][2].id };
		// the owned and halo in-frame particles only find each other through the halo-tagged cells
		constexpr std::array<uint32_t, 4> expectedCounts{ 2, 0, 2, 0 };

		Sim::SimBackend_GPU_CUDA backend(*benchmarks_);
		for (const float domainMax : { 4.0f, 600'000.0f })
		{
			SCOPED_TRACE(domainMax);
			auto state = MakeState(particles);
			backend.SetSimDomainBounds(glm::vec3{ 0.0f }, glm::vec3{ domainMax });
			backend.PullFromUniversalSimState(state, params_);
			Sim::NeighborSearchTestAccess::ConfigureDistributedFluidLayout(backend, 2);
			backend.ExecuteNeighborSearch(params_);

			const auto ids = Sim::NeighborSearchTestAccess::FluidIds(backend);
			const auto countsFF = Sim::NeighborSearchTestAccess::NeighborCountsFF(backend);
			ASSERT_EQ(ids.size(), expectedIds.size());
			ASSERT_EQ(countsFF.size(), expectedCounts.size());
			for (uint32_t i = 0; i < ids.size(); i++)
			{
				SCOPED_TRACE(i);
				EXPECT_EQ(ids[i], expectedIds[i]);
				EXPECT_EQ(countsFF[i], expectedCounts[i]);
			}
		}
	}

	// out-of-frame fluid particles query no cells, whichever of them sorts first into their shared cell
	// (unit cells start the frame at x = -1, where the rigid particle sits within reach of x = -1.125)
	TEST_F(NeighborSearchTests, OutOfFrameFluidParticlesFindNoNeighborsGPU)
	{
		int N_devices = 0;
		const cudaError_t countError = cudaGetDeviceCount(&N_devices);
		if (countError != cudaSuccess || N_devices == 0)
		{
			GTEST_SKIP() << "No CUDA device available";
		}

		const glm::vec3 inFrameF{ -0.5f, 0.0f, 0.0f };
		const std::array<std::vector<glm::vec3>, 2> fluidOrders{
			std::vector<glm::vec3>{ { -2.125f, 0.0f, 0.0f }, { -1.125f, 0.0f, 0.0f }, inFrameF },
			std::vector<glm::vec3>{ { -1.125f, 0.0f, 0.0f }, { -2.125f, 0.0f, 0.0f }, inFrameF } };

		Sim::SimBackend_GPU_CUDA backend(*benchmarks_);
		for (const auto& fluid : fluidOrders)
		{
			SCOPED_TRACE(fluid[0].x);
			const auto particles = MakeParticles(fluid, {}, { { -0.875f, 0.0f, 0.0f } });
			auto state = MakeState(particles);
			backend.SetSimDomainBounds(glm::vec3{ 0.0f }, glm::vec3{ 4.0f });
			backend.PullFromUniversalSimState(state, params_);
			backend.ExecuteNeighborSearch(params_);

			const auto ids = Sim::NeighborSearchTestAccess::FluidIds(backend);
			const auto countsFF = Sim::NeighborSearchTestAccess::NeighborCountsFF(backend);
			const auto countsFR = Sim::NeighborSearchTestAccess::NeighborCountsFR(backend);
			ASSERT_EQ(ids.size(), particles[0].size());
			ASSERT_EQ(countsFF.size(), ids.size());
			ASSERT_EQ(countsFR.size(), ids.size());
			for (uint32_t i = 0; i < ids.size(); i++)
			{
				SCOPED_TRACE(ids[i]);
				// only the in-frame particle finds itself and the rigid particle
				const uint32_t expectedCount = (ids[i] == particles[0][2].id) ? 1u : 0u;
				EXPECT_EQ(countsFF[i], expectedCount);
				EXPECT_EQ(countsFR[i], expectedCount);
			}
		}
	}

	// the stored neighbor blocks hold exactly the all-pairs neighbors, with partly filled last chunks
	// (chunks of the crowded scene exceed the shared memory limits of the search and stream their neighbors)
	TEST_F(NeighborSearchTests, StoresAllNeighborsInBlocksGPU)
	{
		int N_devices = 0;
		const cudaError_t countError = cudaGetDeviceCount(&N_devices);
		if (countError != cudaSuccess || N_devices == 0)
		{
			GTEST_SKIP() << "No CUDA device available";
		}

		constexpr uint32_t N = 1003;
		static_assert(N % GPU::N_CHUNK_WIDTH != 0u);
		constexpr std::array lists{
			GPU::NbrList::FF, GPU::NbrList::FB, GPU::NbrList::FR,
			GPU::NbrList::RF, GPU::NbrList::RB, GPU::NbrList::RR };
		constexpr std::array<uint32_t, 6> sources{ 0, 0, 0, 2, 2, 2 };
		constexpr std::array<uint32_t, 6> targets{ 0, 1, 2, 0, 1, 2 };

		Sim::SimBackend_GPU_CUDA backend(*benchmarks_);
		for (const float boxSize : { 5.0f, 2.0f })
		{
			SCOPED_TRACE(boxSize);
			std::mt19937 rng(1);
			// coarse coordinates keep distances around the cutoff exact in single precision
			const auto coord = [&] { return boxSize * 0x1p-10f * static_cast<float>(rng() >> 22); };
			std::array<std::vector<glm::vec3>, 3> positions;
			for (auto& population : positions)
			{
				for (uint32_t i = 0; i < N; i++) { population.push_back(glm::vec3{ coord(), coord(), coord() }); }
			}
			// two touching bodies give rigid chunks with one body and with both
			std::vector<uint32_t> bodyIds;
			for (const auto& position : positions[2]) { bodyIds.push_back(position.x < 0.5f * boxSize ? 0u : 1u); }
			const auto particles = MakeParticles(positions[0], positions[1], positions[2], bodyIds);
			auto state = MakeState(particles);
			backend.SetSimDomainBounds(glm::vec3{ 0.0f }, glm::vec3{ boxSize });
			backend.PullFromUniversalSimState(state, params_);

			// the first search has to grow the list storage and repeat its query, the second one fits,
			// the third one only repeats the query of the FB list, which must not change the other lists
			for (const uint32_t search : { 0u, 1u, 2u })
			{
				SCOPED_TRACE(search);
				if (search == 2u) { Sim::NeighborSearchTestAccess::ReleaseNeighborListStorageFB(backend); }
				backend.ExecuteNeighborSearch(params_);
				for (uint32_t category = 0; category < lists.size(); category++)
				{
					SCOPED_TRACE(category);
					EXPECT_EQ(Sim::NeighborSearchTestAccess::NeighborListFit(backend, lists[category]),
						search == 1u || (search == 2u && lists[category] != GPU::NbrList::FB));
					const auto list = Sim::NeighborSearchTestAccess::NeighborList(backend, lists[category]);
					const auto idsI = Sim::NeighborSearchTestAccess::Ids(backend, sources[category]);
					const auto idsJ = Sim::NeighborSearchTestAccess::Ids(backend, targets[category]);

					// indices this small are only stored as Abs32 by streamed chunks
					const bool isStreamed = std::ranges::any_of(list.chunks,
						[](const GPU::NbrChunk& chunk) { return chunk.N_blocks > 0 && !chunk.IsDelta16(); });
					EXPECT_EQ(isStreamed, boxSize == 2.0f);

					NeighborIdsByParticle actual;
					for (uint32_t i = 0; i < N; i++)
					{
						EXPECT_EQ(list.counts[i], list.neighbors[i].size());
						auto& neighbors = actual[idsI[i]];
						for (const uint32_t j : list.neighbors[i])
						{
							ASSERT_LT(j, N);
							neighbors.push_back(idsJ[j]);
						}
						std::sort(neighbors.begin(), neighbors.end());
					}
					EXPECT_TRUE(actual == ReferenceNeighbors(
						particles, sources[category], targets[category], params_.kernelRadiusSqu));
				}
			}
		}
	}
#endif

	// empty scenes and missing populations remain valid through repeated imports and searches
	TEST_F(NeighborSearchTests, HandlesEmptyAndSinglePopulationScenes)
	{
		const std::array<SearchParticles, 5> scenes{
			MakeParticles({}),
			MakeParticles({ { 2.0f, 0.0f, 0.0f }, { -2.0f, 0.0f, 0.0f } }),
			MakeParticles({}, { { 0.0f, 0.0f, 0.0f }, { 0.5f, 0.0f, 0.0f } }),
			MakeParticles({}, {}, { { 0.0f, 0.0f, 0.0f }, { 0.5f, 0.0f, 0.0f } }),
			MakeParticles({}) };
		for (uint32_t i = 0; i < scenes.size(); i++)
		{
			SCOPED_TRACE(i);
			LoadAndSearch(scenes[i]);
		}
	}

	// coincident fluid particles include themselves
	// (rigid particles exclude neighbors from their entire own body)
	TEST_F(NeighborSearchTests, HandlesCoincidentParticlesAndRigidBodyExclusions)
	{
		const auto particles = MakeParticles(
			{ { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } },
			{ { 0.0f, 0.0f, 0.0f } },
			{ { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f } },
			{ 0, 0, 1, 1 });

		LoadAndSearch(particles);
	}

	// full and partial SIMD chunks must yield the same neighborhoods as scalar all-pairs queries
	TEST_F(NeighborSearchTests, HandlesParticleCountsAroundSimdWidth)
	{
		for (const uint32_t N_F : { CPU::N_SIMD_WIDTH - 1, CPU::N_SIMD_WIDTH, CPU::N_SIMD_WIDTH + 1 })
		{
			SCOPED_TRACE(N_F);
			std::vector<glm::vec3> fluid;
			for (uint32_t i = 0; i < N_F; i++)
			{
				fluid.push_back({ 0.25f * static_cast<float>(i % 5) - 0.5f,
					0.25f * static_cast<float>(i / 5), i % 2 == 0 ? 0.125f : -0.125f });
			}
			const auto particles = MakeParticles(fluid,
				{ { -0.25f, 0.25f, 0.0f }, { 0.5f, 0.5f, 0.25f } },
				{ { 0.25f, 0.25f, 0.25f }, { -0.5f, 0.5f, -0.25f } });

			LoadAndSearch(particles);
		}
	}

	// crowded chunks list all of their distinct neighbors in every population
	TEST_F(NeighborSearchTests, FindsNeighborsInCrowdedChunks)
	{
		// every pair of these shifted lattices lies within the cutoff
		const auto MakeLattice = [](const float offset)
		{
			std::vector<glm::vec3> positions;
			for (uint32_t i = 0; i < 600; i++)
			{
				positions.push_back({ 0.05f * static_cast<float>(i % 7) + offset,
					0.05f * static_cast<float>((i / 7) % 7), 0.05f * static_cast<float>(i / 49) });
			}
			return positions;
		};
		std::vector<uint32_t> bodyIds;
		for (uint32_t i = 0; i < 600; i++) { bodyIds.push_back(i % 3); }

		LoadAndSearch(MakeParticles(MakeLattice(0.0f), MakeLattice(0.01f), MakeLattice(0.02f), bodyIds));
	}

	// importing moved particles reuses the search object while retiring old cell ranges and neighbors
	TEST_F(NeighborSearchTests, RebuildsAfterParticlesMoveBetweenCells)
	{
		const auto original = MakeParticles(
			{ { 0.0f, 0.0f, 0.0f }, { 0.5f, 0.0f, 0.0f }, { -4.0f, 0.25f, 0.25f } },
			{ { 0.25f, 0.0f, 0.0f }, { -4.25f, 0.25f, 0.25f } },
			{ { 0.75f, 0.0f, 0.0f }, { -4.0f, 0.5f, 0.25f } });
		LoadAndSearch(original);
		auto moved = original;
		moved[0][0].position = { 32.0f, 0.0f, 0.0f };
		moved[0][1].position = { -4.5f, 0.25f, 0.25f };
		moved[1][0].position = { 32.25f, 0.0f, 0.0f };
		moved[2][0].position = { 32.75f, 0.0f, 0.0f };
		LoadAndSearch(moved);
		for (auto& population : moved)
		{
			for (auto& particle : population) { particle.position += glm::vec3{ 64.0f, -16.0f, 8.0f }; }
		}
		LoadAndSearch(moved);
		LoadAndSearch(original);
	}

	// body motion updates rigid world positions without reimporting the scene or replacing the search object
	TEST_F(NeighborSearchTests, RebuildsAfterRigidBodyMotion)
	{
		auto particles = MakeParticles({ { 0.0f, 0.0f, 0.0f } }, { { 0.5f, 0.0f, 0.0f } },
			{ { 0.25f, 0.0f, 0.0f }, { 0.75f, 0.0f, 0.0f } });
		LoadAndSearch(particles);
		Sync::RigidBodies bodies;
		backend_->CopyRigidBodyStateTo(bodies);
		bodies.xCM[0] = 32.0f;
		ASSERT_TRUE(backend_->ApplyRigidBodyStateFrom(bodies));
		particles[2][0].position.x = 32.25f;
		SearchAndExpect(particles);

		bodies.xCM[0] = 0.0f;
		ASSERT_TRUE(backend_->ApplyRigidBodyStateFrom(bodies));
		particles[2][0].position.x = 0.25f;
		SearchAndExpect(particles);
	}
}
