// fluid_halo_exchange.cpp

// external
#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <span>
#include <string>
#include <utility>
#include <vector>

// internal
#include "source/simulation/CPU/backend/cpu_backend.h"
#include "source/simulation/CPU/backend/distributed/particle_routing.h"
#include "source/simulation/distributed/dist_device.h"
#include "source/simulation/distributed/fluid_solver_sync.h"
#include "source/simulation/distributed/particle_redistribution.h"



namespace
{
	constexpr int N_ranks = 3;
	const Dist::AABB slabBounds{ { 0.0f, 0.0f, 0.0f }, { 4.0f, 4.0f, 12.0f } };
	Dist::MpiContext* mpiContext = nullptr;

	struct HaloTestParticle
	{
		glm::vec3 position;
		int ownerRank;
		int singleHaloRank;
		int doubleHaloRank;
	};

	// three slabs along z, with one-way traffic from rank 2 in double-halo mode
	constexpr std::array<HaloTestParticle, 7> particles{ {
		{ { 2.25f, 1.0f, 5.50f }, 1, -1, 0 },
		{ { 2.25f, 1.0f, 3.75f }, 0, 1, 1 },
		{ { 2.25f, 1.0f, 4.75f }, 1, 0, 0 },
		{ { 0.25f, 1.0f, 3.25f }, 0, 1, 1 },
		{ { 0.25f, 1.0f, 4.25f }, 1, 0, 0 },
		{ { 0.25f, 1.0f, 9.75f }, 2, -1, 1 },
		{ { 0.25f, 1.0f, 10.25f }, 2, -1, -1 }
	} };

	Sim::SimParams MakeParams(const Base::DistHaloMode mode)
	{
		Sim::SimParams params;
		params.distHaloMode = mode;
		params.particleSizeF = 0.5f;
		params.particleSizeInvF = 2.0f;
		params.kernelRadius = 1.0f;
		params.kernelRadiusSqu = 1.0f;
		params.distHaloRadius = mode == Base::DistHaloMode::DoubleHalo ? 2.0f : 1.0f;
		params.massF = 125.0f;
		params.viscosityF = 0.0f;
		params.viscosityB = 0.0f;
		params.gravity = glm::vec3(0.0f);
		params.jacobiWarmStart = 1.0f;
		params.fixedIters = 2;
		return params;
	}

	glm::vec3 InitialVelocity(const uint64_t id)
	{
		const float value = static_cast<float>(id);
		return { value + 1.0f, value + 11.0f, -value - 21.0f };
	}

	Sync::UniversalSimState MakeState()
	{
		Sync::UniversalSimState state;
		state.ResizeFluid(particles.size());
		auto& fluid = state.particlesF;
		for (uint64_t id = 0; id < particles.size(); id++)
		{
			fluid.id[id] = id;
			fluid.xPos[id] = particles[id].position.x;
			fluid.yPos[id] = particles[id].position.y;
			fluid.zPos[id] = particles[id].position.z;
			const auto velocity = InitialVelocity(id);
			fluid.xVel[id] = velocity.x;
			fluid.yVel[id] = velocity.y;
			fluid.zVel[id] = velocity.z;
			fluid.pressure[id] = 100.0f + static_cast<float>(id);
		}
		return state;
	}

	void ExecuteDistributedStep(Sim::I_SimBackend& simBackend,
		Dist::FluidSolverSyncMgr& sync, Dist::DistParticleState& fluidState,
		const Dist::IDomainDecomp& decomp, const Sim::SimParams& params, const uint64_t N_global)
	{
		auto& mpi = *mpiContext;
		auto& backend = *simBackend.GetDistributedParticleBackend();
		backend.SetDomainDecomp(decomp, mpi.Rank(), mpi.Size());
		ASSERT_TRUE(mpi.AllTrue(backend.ConfigureDistributedParticleLayout(fluidState.N_owned, 0, 0)));

		std::string failMsg;
		ASSERT_TRUE(mpi.AllTrue(sync.Rebuild(backend, fluidState, decomp,
			params.kernelRadius, params.distHaloMode, N_global, mpi, &failMsg))) << failMsg;
		ASSERT_TRUE(mpi.AllTrue(backend.ConfigureDistributedStep(sync)));
		simBackend.ExecuteFullSimStep(params, 1);
	}

	class FluidHaloExchangeTests : public testing::TestWithParam<Base::DistHaloMode> {};

	// shuffled local slots and distinct velocity components expose packing and remapping errors
	TEST_P(FluidHaloExchangeTests, PreservesHaloFieldsByParticleIdAfterReorder)
	{
		auto& mpi = *mpiContext;
		const int rank = mpi.Rank();
		SCOPED_TRACE(rank);
		const auto mode = GetParam();
		const auto params = MakeParams(mode);
		const bool doubleHalo = mode == Base::DistHaloMode::DoubleHalo;

		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Slabs);
		decomp->Build({ slabBounds, params.distHaloRadius, N_ranks });
		Sync::UniversalSimState state;
		Dist::DistParticleState fluidState, boundaryState, rigidState;
		Dist::BuildLocalParticlesFromGlobalState(
			state, fluidState, boundaryState, rigidState, MakeState(), *decomp, rank);
		// distinguish a missed pressure update from a valid zero received from the owner
		std::fill_n(state.particlesF.pressure.begin() + fluidState.N_owned, fluidState.N_halo, -1.0f);

		Bench::BenchmarksTracker benchmarks(params);
		Sim::SimBackend_CPU backend(benchmarks);
		backend.SetSimDomainBounds(slabBounds.min, slabBounds.max);
		backend.PullFromUniversalSimState(state, params);
		const auto before = backend.GetFluidParticleView();
		const std::vector<uint64_t> idsBefore(before.id.begin(), before.id.end());

		Dist::FluidSolverSyncMgr sync;
		ASSERT_NO_FATAL_FAILURE(ExecuteDistributedStep(backend, sync, fluidState, *decomp, params, particles.size()));

		const auto after = backend.GetFluidParticleView();
		if (rank < 2) { EXPECT_FALSE(std::ranges::equal(idsBefore, after.id)); }
		ASSERT_TRUE(mpi.AllTrue(std::ranges::all_of(after.id,
			[](const uint64_t id) { return id < particles.size(); })));

		std::vector<float> ownerPressure(particles.size(), 0.0f);
		for (uint32_t i = 0; i < fluidState.N_owned; i++)
		{
			EXPECT_EQ(particles[after.id[i]].ownerRank, rank);
			ownerPressure[after.id[i]] = after.pressure[i];
		}
		mpi.AllReduceSumFloats(ownerPressure);

		std::vector<uint64_t> actualHaloIds;
		for (uint32_t i = fluidState.N_owned; i < after.N_; i++)
		{
			const uint64_t id = after.id[i];
			SCOPED_TRACE(id);
			actualHaloIds.push_back(id);
			// predicted velocities use the single halo in both modes
			if (particles[id].singleHaloRank == rank)
			{
				const auto expected = InitialVelocity(id);
				EXPECT_EQ(after.xVelPred[i], expected.x);
				EXPECT_EQ(after.yVelPred[i], expected.y);
				EXPECT_EQ(after.zVelPred[i], expected.z);
			}
			EXPECT_EQ(after.pressure[i], ownerPressure[id]);
		}
		std::ranges::sort(actualHaloIds);
		std::vector<uint64_t> expectedHaloIds;
		for (uint64_t id = 0; id < particles.size(); id++)
		{
			const auto& particle = particles[id];
			const int haloRank = doubleHalo ? particle.doubleHaloRank : particle.singleHaloRank;
			if (haloRank == rank) { expectedHaloIds.push_back(id); }
		}
		EXPECT_EQ(actualHaloIds, expectedHaloIds);
	}

	INSTANTIATE_TEST_SUITE_P(HaloModes, FluidHaloExchangeTests,
		testing::Values(Base::DistHaloMode::SingleHalo, Base::DistHaloMode::DoubleHalo),
		[](const testing::TestParamInfo<Base::DistHaloMode>& info)
		{
			return Base::ToCString(info.param);
		});

	class DoubleHaloPressureTests : public testing::TestWithParam<Base::BackendType> {};

	// an over-dense pair straddles the rank boundary, so each pressure update uses the other's acceleration
	// (a second pair in the second halo layer of rank 0 makes that halo acceleration depend on double-halo pressure)
	TEST_P(DoubleHaloPressureTests, MatchesSerialPressureAcrossRankBoundary)
	{
		const int rank = mpiContext->Rank();
		SCOPED_TRACE(rank);
		const auto backendType = GetParam();
		if (backendType == Base::BackendType::GPU)
		{
#ifdef TURBOSPHARTICLES_WITH_CUDA
			if (!Dist::MpiAcceptsCudaDeviceMemory())
			{
				GTEST_SKIP() << "MPI is not CUDA-aware";
			}
			ASSERT_TRUE(mpiContext->AllTrue(Dist::SelectNodeLocalCudaDevice(*mpiContext)));
#else
			GTEST_SKIP() << "Built without CUDA";
#endif
		}

		auto params = MakeParams(Base::DistHaloMode::DoubleHalo);
		params.restDensity = 500.0f;
		params.timeStep = 0.01f;
		params.jacobiWarmStart = 0.0f;

		Sync::UniversalSimState pairs;
		pairs.ResizeFluid(4);
		pairs.particlesF.id = { 0, 1, 2, 3 };
		pairs.particlesF.xPos = { 1.0f, 1.0f, 1.0f, 1.0f };
		pairs.particlesF.yPos = { 1.0f, 1.0f, 1.0f, 1.0f };
		pairs.particlesF.zPos = { 3.875f, 4.125f, 5.0625f, 5.3125f };
		constexpr std::array<uint32_t, N_ranks> expectedOwned{ 1, 3, 0 };

		auto serialState = pairs;
		Bench::BenchmarksTracker serialBenchmarks(params);
		const auto serialBackend = Sim::MakeSimBackend(backendType, serialBenchmarks);
		serialBackend->SetSimDomainBounds(slabBounds.min, slabBounds.max);
		serialBackend->PullFromUniversalSimState(serialState, params);
		serialBackend->ExecuteFullSimStep(params, 1);
		const auto expected = serialBackend->GetDistributedParticleBackend()->GetFluidParticleView();

		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Slabs);
		decomp->Build({ slabBounds, params.distHaloRadius, N_ranks });
		Sync::UniversalSimState state;
		Dist::DistParticleState fluidState, boundaryState, rigidState;
		Dist::BuildLocalParticlesFromGlobalState(
			state, fluidState, boundaryState, rigidState, std::move(pairs), *decomp, rank);

		Bench::BenchmarksTracker benchmarks(params);
		const auto backend = Sim::MakeSimBackend(backendType, benchmarks);
		backend->SetSimDomainBounds(slabBounds.min, slabBounds.max);
		backend->PullFromUniversalSimState(state, params);
		Dist::FluidSolverSyncMgr sync;
		ASSERT_NO_FATAL_FAILURE(ExecuteDistributedStep(*backend, sync, fluidState, *decomp, params, 4));

		const auto actual = backend->GetDistributedParticleBackend()->GetFluidParticleView();
		EXPECT_EQ(fluidState.N_owned, expectedOwned[rank]);
		for (uint32_t i = 0; i < fluidState.N_owned; i++)
		{
			const uint64_t id = actual.id[i];
			SCOPED_TRACE(id);
			const auto expectedId = std::ranges::find(expected.id, id);
			ASSERT_NE(expectedId, expected.id.end());
			const float pressure = expected.pressure[expectedId - expected.id.begin()];
			EXPECT_GT(pressure, 0.0f);
			EXPECT_NEAR(actual.pressure[i], pressure, pressure * 1e-5f);
		}
	}

	INSTANTIATE_TEST_SUITE_P(Backends, DoubleHaloPressureTests,
		testing::Values(Base::BackendType::CPU, Base::BackendType::GPU),
		[](const testing::TestParamInfo<Base::BackendType>& info)
		{
			return Base::ToCString(info.param);
		});

	// particles 0 and 3 cross the first slab boundary and stay in their old ranks' halos
	// particles 5 and 6 stay near the second boundary, so rank 1 receives halos from both peers
	constexpr std::array<glm::vec3, 7> redistributionPositions{ {
		{ 1.000f, 2.000f, 4.25f },
		{ 1.125f, 1.875f, 3.25f },
		{ 1.250f, 1.750f, 2.00f },
		{ 1.375f, 1.625f, 3.75f },
		{ 1.500f, 1.500f, 4.75f },
		{ 1.625f, 1.375f, 7.75f },
		{ 1.750f, 1.250f, 8.25f }
	} };

	Sync::UniversalSimState MakeRedistributionState(const std::vector<uint64_t>& ownedIds)
	{
		Sync::UniversalSimState state;
		state.ResizeFluid(ownedIds.size());
		state.ResizeBoundary(ownedIds.size());
		state.ResizeRigid(ownedIds.size());
		state.ResizeRigidBodies(2);
		state.rigidBodies.assignSequentialIds();
		state.rigidBodies.rigidParticleCount = { 4, 3 };
		state.rigidBodies.zCM = { 1.0f, 2.0f };

		auto& fluid = state.particlesF;
		auto& boundary = state.particlesB;
		auto& rigid = state.particlesR;
		for (uint32_t i = 0; i < fluid.N_; i++)
		{
			const uint64_t id = ownedIds[i];
			const auto& position = redistributionPositions[id];
			const auto velocity = InitialVelocity(id);
			const float value = static_cast<float>(id);
			fluid.id[i] = id;
			fluid.xPos[i] = position.x;
			fluid.yPos[i] = position.y;
			fluid.zPos[i] = position.z;
			fluid.xVel[i] = velocity.x;
			fluid.yVel[i] = velocity.y;
			fluid.zVel[i] = velocity.z;
			fluid.pressure[i] = 50.0f + value;

			boundary.id[i] = id;
			boundary.xPos[i] = position.x;
			boundary.yPos[i] = position.y;
			boundary.zPos[i] = position.z;
			boundary.volB[i] = 10.0f + value;
			boundary.psiB[i] = 20.0f + value;

			const uint32_t bodyIdx = static_cast<uint32_t>(id % 2);
			rigid.id[i] = id;
			rigid.bodyId[i] = bodyIdx;
			rigid.xPosRel[i] = position.x;
			rigid.yPosRel[i] = position.y;
			rigid.zPosRel[i] = position.z - state.rigidBodies.zCM[bodyIdx];
			rigid.volR[i] = 30.0f + value;
			rigid.psiR[i] = 40.0f + value;
		}
		return state;
	}

	void ExpectRedistributedLayout(const char* species, const Dist::DistParticleState& state,
		const uint32_t N_local, const std::span<const uint64_t> actualIds,
		const std::vector<uint64_t>& expectedIds, const uint32_t N_owned, const uint32_t N_outer)
	{
		SCOPED_TRACE(species);
		EXPECT_EQ(state.N_owned, N_owned);
		EXPECT_EQ(state.N_halo, expectedIds.size() - N_owned);
		EXPECT_EQ(state.N_outer, N_outer);
		ASSERT_EQ(N_local, expectedIds.size());
		ASSERT_EQ(std::vector<uint64_t>(actualIds.begin(), actualIds.end()), expectedIds);
	}

	class ParticleRedistributionTests : public testing::TestWithParam<Base::BackendType> {};

	// checks retained owners, migrated owners, and both sources of halos for every species
	TEST_P(ParticleRedistributionTests, PreservesFieldsAcrossMigrationAndHaloExchange)
	{
		auto& mpi = *mpiContext;
		const int rank = mpi.Rank();
		SCOPED_TRACE(rank);
		const auto backendType = GetParam();
		if (backendType == Base::BackendType::GPU)
		{
#ifdef TURBOSPHARTICLES_WITH_CUDA
			if (!Dist::MpiAcceptsCudaDeviceMemory())
			{
				GTEST_SKIP() << "MPI is not CUDA-aware";
			}
			ASSERT_TRUE(mpiContext->AllTrue(Dist::SelectNodeLocalCudaDevice(*mpiContext)));
#else
			GTEST_SKIP() << "Built without CUDA";
#endif
		}

		const auto params = MakeParams(Base::DistHaloMode::SingleHalo);
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Slabs);
		decomp->Build({ slabBounds, params.distHaloRadius, N_ranks });

		const std::array<std::vector<uint64_t>, N_ranks> initialIds{ {
			{ 0, 1, 2 }, { 3, 4, 5 }, { 6 }
		} };
		// retained owners first, then migrated owners, local halo copies, and received halos
		const std::array<std::vector<uint64_t>, N_ranks> expectedIds{ {
			{ 2, 1, 3, 0, 4 }, { 5, 4, 0, 3, 1, 6 }, { 6, 5 }
		} };
		const std::array<uint32_t, N_ranks> expectedOuterCounts{ 2, 3, 1 };

		auto state = MakeRedistributionState(initialIds[rank]);
		const auto rigidBodies = state.rigidBodies;
		const uint32_t N_owned = state.particlesF.N_;
		constexpr uint64_t N_global = redistributionPositions.size();
		Bench::BenchmarksTracker benchmarks(params);
		const auto simBackend = Sim::MakeSimBackend(backendType, benchmarks);
		simBackend->SetSimDomainBounds(slabBounds.min, slabBounds.max);
		simBackend->PullFromUniversalSimState(state, params);
		auto& backend = *simBackend->GetDistributedParticleBackend();
		backend.SetDomainDecomp(*decomp, rank, N_ranks);
		Dist::DistParticleState fluidState, boundaryState, rigidState;
		fluidState.N_owned = N_owned;
		boundaryState.N_owned = N_owned;
		rigidState.N_owned = N_owned;
		Dist::ParticleRedistributionMgr redistribution;
		std::string failMsg;
		ASSERT_TRUE(redistribution.RedistributeParticles(
			backend, fluidState, boundaryState, rigidState, rigidBodies, mpi,
			params, true, N_global, N_global, N_global, &failMsg)) << failMsg;

		// the outer fluid particles are counted with the solver sync lists
		Dist::FluidSolverSyncMgr sync;
		ASSERT_TRUE(mpi.AllTrue(sync.Rebuild(backend, fluidState, *decomp, params.kernelRadius,
			params.distHaloMode, N_global, mpi, &failMsg))) << failMsg;

		const auto& stats = redistribution.GetStats();
		const uint32_t N_recvOwned = rank < 2 ? 1u : 0u;
		const uint64_t N_recvHalo = rank == 1 ? 2u : 1u;
		EXPECT_EQ(stats.N_recvOwnedF, N_recvOwned);
		EXPECT_EQ(stats.N_recvOwnedB, N_recvOwned);
		EXPECT_EQ(stats.N_recvOwnedR, N_recvOwned);
		EXPECT_EQ(stats.N_recvHaloF, N_recvHalo);
		EXPECT_EQ(stats.N_recvHaloB, N_recvHalo);
		EXPECT_EQ(stats.N_recvHaloR, N_recvHalo);

		const auto actualF = backend.GetFluidParticleView();
		const auto actualB = backend.GetBoundaryParticleView();
		const auto actualR = backend.GetRigidParticleView();
		const uint32_t N_outer = expectedOuterCounts[rank];
		ASSERT_NO_FATAL_FAILURE(ExpectRedistributedLayout(
			"fluid", fluidState, actualF.N_, actualF.id, expectedIds[rank], N_owned, N_outer));
		// boundary and rigid outer particles are not tracked
		ASSERT_NO_FATAL_FAILURE(ExpectRedistributedLayout(
			"boundary", boundaryState, actualB.N_, actualB.id, expectedIds[rank], N_owned, 0));
		ASSERT_NO_FATAL_FAILURE(ExpectRedistributedLayout(
			"rigid", rigidState, actualR.N_, actualR.id, expectedIds[rank], N_owned, 0));

		for (uint32_t i = 0; i < actualF.N_; i++)
		{
			const uint64_t id = actualF.id[i];
			SCOPED_TRACE(id);
			const auto& position = redistributionPositions[id];
			const auto velocity = InitialVelocity(id);
			EXPECT_EQ(actualF.xPos[i], position.x);
			EXPECT_EQ(actualF.yPos[i], position.y);
			EXPECT_EQ(actualF.zPos[i], position.z);
			EXPECT_EQ(actualF.xVel[i], velocity.x);
			EXPECT_EQ(actualF.yVel[i], velocity.y);
			EXPECT_EQ(actualF.zVel[i], velocity.z);
			EXPECT_EQ(actualF.pressure[i], 50.0f + static_cast<float>(id));

			EXPECT_EQ(actualB.xPos[i], position.x);
			EXPECT_EQ(actualB.yPos[i], position.y);
			EXPECT_EQ(actualB.zPos[i], position.z);
			EXPECT_EQ(actualB.volB[i], 10.0f + static_cast<float>(id));
			EXPECT_EQ(actualB.psiB[i], 20.0f + static_cast<float>(id));

			const uint32_t bodyIdx = static_cast<uint32_t>(id % 2);
			EXPECT_EQ(actualR.bodyId[i], bodyIdx);
			EXPECT_EQ(actualR.xPosRel[i], position.x);
			EXPECT_EQ(actualR.yPosRel[i], position.y);
			EXPECT_EQ(actualR.zPosRel[i], position.z - rigidBodies.zCM[bodyIdx]);
			EXPECT_EQ(actualR.volR[i], 30.0f + static_cast<float>(id));
			EXPECT_EQ(actualR.psiR[i], 40.0f + static_cast<float>(id));
		}
	}

	INSTANTIATE_TEST_SUITE_P(Backends, ParticleRedistributionTests,
		testing::Values(Base::BackendType::CPU, Base::BackendType::GPU),
		[](const testing::TestParamInfo<Base::BackendType>& info)
		{
			return Base::ToCString(info.param);
		});

	// provides malformed backend views through the public redistribution entry point
	class RigidRedistributionTestBackend final : public Sim::I_DistributedParticleBackend
	{
	public:
		explicit RigidRedistributionTestBackend(const Sync::RigidConstView rigidView)
			: rigidView_(rigidView) {}

		Sync::FluidConstView GetFluidParticleView() const override { return {}; }
		Sync::BoundaryConstView GetBoundaryParticleView() const override { return {}; }
		Sync::RigidConstView GetRigidParticleView() const override { return rigidView_; }
		Sync::ParticlePositionConstView GetRigidParticleWorldPositionView() const override { return {}; }
		void SetDomainDecomp(const Dist::IDomainDecomp& domainDecomp, const int rank, const int N_ranks) override
		{
			domainDecomp_ = &domainDecomp;
			rank_ = rank;
			N_ranks_ = N_ranks;
			workBuffers_.haloExtentAABB_ByRank.resize(static_cast<uint64_t>(N_ranks));
			for (int haloRank = 0; haloRank != N_ranks; haloRank++)
			{
				workBuffers_.haloExtentAABB_ByRank[haloRank] = domainDecomp.HaloExtentAABB(haloRank);
			}
		}
		bool RouteOwnedFluidParticles(
			const uint32_t N_ownedF, const uint32_t N_localF,
			const Dist::ParticleRouteOutputs& outputs,
			const float extraAllocCapacityPct, std::string* failMsg) override
		{
			// no fluid particles, so the routes stay empty
			return Dist::RouteOwnedParticleIndices_Parallel<false>(
				N_ownedF, N_localF, [](const uint32_t) { return glm::vec3(0.0f); },
				outputs, workBuffers_, *domainDecomp_, rank_, N_ranks_, extraAllocCapacityPct, "Fluid", failMsg);
		}
		void PackFluidRedistributionPayloads(std::span<const std::span<const uint32_t>>) override {}
		void ReserveFluidRedistributionReceives(std::span<const uint32_t>) override {}
		Sim::PayloadSegmentBytes GetFluidRedistributionSendSegment(uint32_t) override { return {}; }
		Sim::PayloadSegmentBytes GetFluidRedistributionRecvSegment(uint32_t) override { return {}; }
		bool RouteOwnedBoundaryParticles(
			uint32_t, uint32_t, const Dist::ParticleRouteOutputs&, float, std::string*) override
		{
			ADD_FAILURE() << "Boundary particles do not redistribute in this test";
			return false;
		}
		void PackBoundaryRedistributionPayloads(std::span<const std::span<const uint32_t>>) override {}
		void ReserveBoundaryRedistributionReceives(std::span<const uint32_t>) override {}
		Sim::PayloadSegmentBytes GetBoundaryRedistributionSendSegment(uint32_t) override { return {}; }
		Sim::PayloadSegmentBytes GetBoundaryRedistributionRecvSegment(uint32_t) override { return {}; }
		bool RouteOwnedRigidParticles(
			const uint32_t N_ownedR, const uint32_t N_localR,
			const Dist::ParticleRouteOutputs& outputs,
			const float extraAllocCapacityPct, std::string* failMsg) override
		{
			// only the ranks without rigid particles hold a valid view
			if (N_ownedR != 0)
			{
				ADD_FAILURE() << "Malformed rigid particle view reached backend routing";
				return false;
			}
			return Dist::RouteOwnedParticleIndices_Parallel<true>(
				N_ownedR, N_localR, [](const uint32_t) { return glm::vec3(0.0f); },
				outputs, workBuffers_, *domainDecomp_, rank_, N_ranks_, extraAllocCapacityPct, "Rigid", failMsg);
		}
		void PackRigidRedistributionPayloads(std::span<const std::span<const uint32_t>>) override {}
		void ReserveRigidRedistributionReceives(std::span<const uint32_t>) override {}
		Sim::PayloadSegmentBytes GetRigidRedistributionSendSegment(uint32_t) override { return {}; }
		Sim::PayloadSegmentBytes GetRigidRedistributionRecvSegment(uint32_t) override { return {}; }
		void BuildOwnedRepartitionProfile(
			const Dist::DomainDecompProfileBinning&, uint32_t, uint32_t, uint32_t,
			Dist::DomainDecompRepartitionProfile&) override {}
		void ApplyParticleRedistribution(
			const Sim::FluidRedistributionMutation&,
			const Sim::BoundaryRedistributionMutation*,
			const Sim::RigidRedistributionMutation&,
			const Sim::SimParams&) override
		{
			ADD_FAILURE() << "Malformed rigid particle view reached backend mutation";
		}
		void CopyRigidBodyStateTo(Sync::RigidBodies&) const override {}
		bool ApplyRigidBodyStateFrom(const Sync::RigidBodies&) override { return false; }
		bool ConfigureDistributedParticleLayout(uint32_t, uint32_t, uint32_t) override { return false; }
		bool BuildFluidSolverSyncLists(
			const Dist::FluidSolverSyncListInput&, Dist::FluidSolverSyncListOutput&, std::string*) override
		{
			return false;
		}
		bool ConfigureDistributedStep(Sim::I_DistributedFluidSolverSync&) override
		{
			return false;
		}
		void PackOwnedExportSnapshot(
			Sync::ExportSnapshot&, const Sim::SimParams&, bool, std::optional<uint64_t>,
			Sim::I_DistributedFluidSolverSync&) const override {}
		bool GetRigidBodyForceTorque(Sim::RigidBodyForceTorque&) const override { return false; }
		bool ApplyRigidBodyForceTorque(const Sim::RigidBodyForceTorque&, float) override { return false; }
		bool FillStatisticsPartial(Stats::StatisticsPartial&, const Sim::SimParams&) const override { return false; }

	private:
		Sync::RigidConstView rigidView_;
		const Dist::IDomainDecomp* domainDecomp_ = nullptr;
		int rank_ = 0;
		int N_ranks_ = 0;
		Dist::ParticleRoutingWorkBuffers workBuffers_;
	};

	enum class RigidViewFault : uint8_t
	{
		ShortBodyIds,
		InvalidBodyIndex
	};

	// the manager checks the rigid view in debug builds only
	void ExpectRigidRedistributionFailure(const RigidViewFault fault)
	{
		auto& mpi = *mpiContext;
		const int rank = mpi.Rank();
		SCOPED_TRACE(rank);
		const auto params = MakeParams(Base::DistHaloMode::SingleHalo);
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Slabs);
		decomp->Build({ slabBounds, params.distHaloRadius, N_ranks });

		Sync::RigidBodies bodies;
		// back both indices with transforms so a missed bounds check reaches the halo exchange
		bodies.resizeAll(2);
		bodies.N_ = 1;
		bodies.rigidParticleCount = { 1 };
		bodies.zCM = { 3.75f, 3.75f };

		Sync::RigidParticles rigid;
		rigid.resizeAll(rank == 0 ? 1 : 0);
		if (rank == 0)
		{
			rigid.id[0] = 0;
			rigid.bodyId[0] = fault == RigidViewFault::InvalidBodyIndex ? bodies.N_ : 0;
			rigid.xPosRel[0] = 1.0f;
			rigid.yPosRel[0] = 1.0f;
		}
		auto rigidView = rigid.constView();
		if (rank == 0 && fault == RigidViewFault::ShortBodyIds)
		{
			rigidView.bodyId = rigidView.bodyId.first(0);
		}

		RigidRedistributionTestBackend backend(rigidView);
		backend.SetDomainDecomp(*decomp, rank, N_ranks);
		Dist::ParticleRedistributionMgr redistribution;
		Dist::DistParticleState fluidState, boundaryState, rigidState;
		rigidState.N_owned = rigid.N_;
		std::string failMsg;
		EXPECT_FALSE(redistribution.RedistributeParticles(
			backend, fluidState, boundaryState, rigidState, bodies, mpi,
			params, false, 0, 0, 1, &failMsg));
		if (rank == 0) { EXPECT_FALSE(failMsg.empty()); }
		EXPECT_EQ(redistribution.GetStats().N_recvHaloR, 0u);
	}

	// a truncated body-ID span must fail before exchanging halos or mutating the backend
	TEST(RigidRedistributionTests, RejectsShortBodyIdViewBeforeHaloExchange)
	{
		#if !defined(_DEBUG)
		GTEST_SKIP() << "The rigid view is checked in debug builds only";
		#endif
		ExpectRigidRedistributionFailure(RigidViewFault::ShortBodyIds);
	}

	// an out-of-range body index must fail before exchanging halos or mutating the backend
	TEST(RigidRedistributionTests, RejectsOutOfRangeBodyIndexBeforeHaloExchange)
	{
		#if !defined(_DEBUG)
		GTEST_SKIP() << "The rigid view is checked in debug builds only";
		#endif
		ExpectRigidRedistributionFailure(RigidViewFault::InvalidBodyIndex);
	}
}

int main(int argc, char** argv)
{
	testing::InitGoogleTest(&argc, argv);
	// let the MPI abort handler catch exceptions from the test body
	GTEST_FLAG_SET(catch_exceptions, false);
	Dist::MpiContext mpi(argc, argv);
	if (mpi.Size() != N_ranks) { mpi.Abort("Fluid halo exchange tests require exactly three MPI ranks."); }
	mpiContext = &mpi;
	try
	{
		const int result = RUN_ALL_TESTS();
		return mpi.AllTrue(result == 0) ? 0 : 1;
	}
	catch (const std::exception& ex)
	{
		mpi.Abort(ex.what());
	}
	catch (...)
	{
		mpi.Abort("Unknown exception in the MPI tests");
	}
}
