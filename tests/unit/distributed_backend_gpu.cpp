// distributed_backend_gpu.cpp

// external
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

// internal
#include "source/eval/stats/statistics.h"
#include "source/simulation/cpu_simd/backend/cpu_simd_backend.h"
#include "source/simulation/distributed/domain_decomp.h"
#include "tests/unit/rigid_contact_scene.h"
#ifdef TURBOSPHARTICLES_WITH_CUDA
#include "source/simulation/gpu_cuda/backend/gpu_cuda_backend.h"
#endif



#ifdef TURBOSPHARTICLES_WITH_CUDA
namespace
{
	// small fluid block with boundary particles and two rigid bodies of two particles each
	// (identity orientation and zero centers of mass make relative and world positions equal)
	Sync::UniversalSimState MakeScene()
	{
		Sync::UniversalSimState state;
		state.ResizeFluid(12);
		for (uint32_t i = 0; i < 12; i++)
		{
			state.particlesF.id[i] = 100 + 7 * i;
			state.particlesF.xPos[i] = 0.5f * static_cast<float>(i % 3);
			state.particlesF.yPos[i] = 0.5f * static_cast<float>((i / 3) % 2);
			state.particlesF.zPos[i] = 0.5f * static_cast<float>(i / 6);
			state.particlesF.xVel[i] = 0.25f * static_cast<float>(i % 4);
			state.particlesF.yVel[i] = -0.125f * static_cast<float>(i % 3);
			state.particlesF.density[i] = 1000.0f + 4.0f * static_cast<float>(i % 5) - 8.0f;
			state.particlesF.pressure[i] = 2.0f * static_cast<float>(i);
		}

		state.ResizeBoundary(3);
		for (uint32_t i = 0; i < 3; i++)
		{
			state.particlesB.id[i] = 900 + i;
			state.particlesB.xPos[i] = 0.5f * static_cast<float>(i);
			state.particlesB.yPos[i] = -0.5f;
			state.particlesB.volB[i] = 1.0f;
			state.particlesB.psiB[i] = 1000.0f;
		}

		state.ResizeRigidBodies(2);
		state.ResizeRigid(4);
		const std::vector<float> xPosRelR{ -0.5f, -0.25f, 1.25f, 1.5f };
		for (uint32_t i = 0; i < 4; i++)
		{
			const uint32_t bodyIdx = i / 2;
			state.particlesR.id[i] = 500 + i;
			state.particlesR.bodyId[i] = bodyIdx;
			state.particlesR.xPosRel[i] = xPosRelR[i];
			state.particlesR.yPosRel[i] = 0.25f;
			state.particlesR.volR[i] = 1.0f;
			state.particlesR.psiR[i] = 1000.0f;
			state.rigidBodies.rigidParticleCount[bodyIdx]++;
		}
		for (uint32_t bodyIdx = 0; bodyIdx < 2; bodyIdx++)
		{
			state.rigidBodies.id[bodyIdx] = bodyIdx;
			state.rigidBodies.mass[bodyIdx] = 2.0f;
			state.rigidBodies.massInv[bodyIdx] = 0.5f;
			state.rigidBodies.iBodyInv00[bodyIdx] = 1.0f;
			state.rigidBodies.iBodyInv11[bodyIdx] = 2.0f;
			state.rigidBodies.iBodyInv22[bodyIdx] = 4.0f;
		}
		return state;
	}

	// cubic fluid block with 7 particles per axis, whose center lies out of reach of the export surface
	Sync::UniversalSimState MakeFluidBlock()
	{
		constexpr uint32_t N_axis = 7;
		constexpr uint32_t N_F = N_axis * N_axis * N_axis;
		Sync::UniversalSimState state;
		state.ResizeFluid(N_F);
		for (uint32_t i = 0; i < N_F; i++)
		{
			state.particlesF.id[i] = i;
			state.particlesF.xPos[i] = 0.5f * static_cast<float>(i % N_axis);
			state.particlesF.yPos[i] = 0.5f * static_cast<float>((i / N_axis) % N_axis);
			state.particlesF.zPos[i] = 0.5f * static_cast<float>(i / (N_axis * N_axis));
		}
		return state;
	}

	// two slab ranks split at x = 0.75, each halo box reaching 0.3 past the wall
	class TwoSlabDecomp final : public Dist::IDomainDecomp
	{
	public:

		const char* Name() const override { return "TwoSlabs"; }
		void Build(const Dist::DomainDecompInput&) override {}
		const Dist::AABB& GlobalExtentAABB() const override { return globalBounds_; }
		int OwnerRank(const glm::vec3& position) const override { return position.x < wall_ ? 0 : 1; }
		const std::vector<int>& NeighborRanks(const int rank) const override { return neighborRanks_[rank]; }
		Dist::AABB OwnedExtentAABB(const int rank) const override
		{
			Dist::AABB bounds = globalBounds_;
			(rank == 0 ? bounds.max : bounds.min).x = wall_;
			return bounds;
		}
		Dist::AABB HaloExtentAABB(const int rank) const override
		{
			Dist::AABB bounds = globalBounds_;
			(rank == 0 ? bounds.max.x : bounds.min.x) = rank == 0 ? wall_ + haloRadius_ : wall_ - haloRadius_;
			return bounds;
		}
		bool IsValidForRankCount(const int N_ranks) const override { return N_ranks == 2; }
		void FillProfileBinning(Dist::DomainDecompProfileBinning&) const override {}
		void Repartition(const Dist::DomainDecompRepartitionProfile&, std::span<const double>) override {}
		void FillLookupData(Dist::DomainDecompLookupData& data) const override
		{
			data = {};
			data.method = Base::DomainDecompMethod::AABB_Slabs;
			data.N_ranks = 2;
			data.splitAxis = 0;
			data.splitPositions = { globalBounds_.min.x, wall_, globalBounds_.max.x };
			data.haloExtentAABB_ByRank = { HaloExtentAABB(0), HaloExtentAABB(1) };
			data.neighborRankOffsets_ByRank = { 0, 1, 2 };
			data.neighborRanks = { 1, 0 };
		}

	private:

		static constexpr float wall_ = 0.75f;
		static constexpr float haloRadius_ = 0.3f;
		const Dist::AABB globalBounds_{ glm::vec3(-4.0f), glm::vec3(4.0f) };
		const std::vector<int> neighborRanks_[2] = { { 1 }, { 0 } };
	};

	// writes particles of a host fluid block as one receive segment of a backend's fluid payload storage
	void WriteFluidRecvSegment(
		Sim::I_DistributedParticleBackend& backend,
		const bool onDevice,
		const uint32_t segmentIdx,
		const Sync::FluidParticles& src,
		const uint32_t begin,
		const uint32_t N)
	{
		std::vector<uint64_t> ids(src.id.begin() + begin, src.id.begin() + begin + N);
		std::vector<float> fields(Sim::N_FLUID_PAYLOAD_FIELDS * N);
		for (uint32_t i = 0; i < N; i++)
		{
			fields[0 * N + i] = src.xPos[begin + i];
			fields[1 * N + i] = src.yPos[begin + i];
			fields[2 * N + i] = src.zPos[begin + i];
			fields[3 * N + i] = src.xVel[begin + i];
			fields[4 * N + i] = src.yVel[begin + i];
			fields[5 * N + i] = src.zVel[begin + i];
			fields[6 * N + i] = src.pressure[begin + i];
		}

		const Sim::PayloadSegmentBytes segment = backend.GetFluidRedistributionRecvSegment(segmentIdx);
		ASSERT_EQ(segment.ids.size(), ids.size() * sizeof(uint64_t));
		ASSERT_EQ(segment.fields.size(), fields.size() * sizeof(float));
		const cudaMemcpyKind kind = onDevice ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost;
		ASSERT_EQ(cudaMemcpy(segment.ids.data(), ids.data(), segment.ids.size(), kind), cudaSuccess);
		ASSERT_EQ(cudaMemcpy(segment.fields.data(), fields.data(), segment.fields.size(), kind), cudaSuccess);
	}

	// writes particles of a host boundary block as one receive segment of a backend's boundary payload storage
	void WriteBoundaryRecvSegment(
		Sim::I_DistributedParticleBackend& backend,
		const bool onDevice,
		const uint32_t segmentIdx,
		const Sync::BoundaryParticles& src,
		const uint32_t begin,
		const uint32_t N)
	{
		std::vector<uint64_t> ids(src.id.begin() + begin, src.id.begin() + begin + N);
		std::vector<float> fields(Sim::N_BOUNDARY_PAYLOAD_FIELDS * N);
		for (uint32_t i = 0; i < N; i++)
		{
			fields[0 * N + i] = src.xPos[begin + i];
			fields[1 * N + i] = src.yPos[begin + i];
			fields[2 * N + i] = src.zPos[begin + i];
			fields[3 * N + i] = src.volB[begin + i];
			fields[4 * N + i] = src.psiB[begin + i];
		}

		const Sim::PayloadSegmentBytes segment = backend.GetBoundaryRedistributionRecvSegment(segmentIdx);
		ASSERT_EQ(segment.ids.size(), ids.size() * sizeof(uint64_t));
		ASSERT_EQ(segment.fields.size(), fields.size() * sizeof(float));
		const cudaMemcpyKind kind = onDevice ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost;
		ASSERT_EQ(cudaMemcpy(segment.ids.data(), ids.data(), segment.ids.size(), kind), cudaSuccess);
		ASSERT_EQ(cudaMemcpy(segment.fields.data(), fields.data(), segment.fields.size(), kind), cudaSuccess);
	}

	// writes particles of a host rigid block as one receive segment of a backend's rigid payload storage
	void WriteRigidRecvSegment(
		Sim::I_DistributedParticleBackend& backend,
		const bool onDevice,
		const uint32_t segmentIdx,
		const Sync::RigidParticles& src,
		const uint32_t begin,
		const uint32_t N)
	{
		std::vector<uint64_t> ids(src.id.begin() + begin, src.id.begin() + begin + N);
		std::vector<float> fields(Sim::N_RIGID_PAYLOAD_FIELDS * N);
		for (uint32_t i = 0; i < N; i++)
		{
			fields[0 * N + i] = std::bit_cast<float>(src.bodyId[begin + i]);
			fields[1 * N + i] = src.xPosRel[begin + i];
			fields[2 * N + i] = src.yPosRel[begin + i];
			fields[3 * N + i] = src.zPosRel[begin + i];
			fields[4 * N + i] = src.volR[begin + i];
			fields[5 * N + i] = src.psiR[begin + i];
		}

		const Sim::PayloadSegmentBytes segment = backend.GetRigidRedistributionRecvSegment(segmentIdx);
		ASSERT_EQ(segment.ids.size(), ids.size() * sizeof(uint64_t));
		ASSERT_EQ(segment.fields.size(), fields.size() * sizeof(float));
		const cudaMemcpyKind kind = onDevice ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost;
		ASSERT_EQ(cudaMemcpy(segment.ids.data(), ids.data(), segment.ids.size(), kind), cudaSuccess);
		ASSERT_EQ(cudaMemcpy(segment.fields.data(), fields.data(), segment.fields.size(), kind), cudaSuccess);
	}

	template<typename T>
	void ExpectSameValues(const std::span<const T> actual, const std::vector<T>& expected)
	{
		ASSERT_EQ(actual.size(), expected.size());
		EXPECT_TRUE(std::equal(actual.begin(), actual.end(), expected.begin()));
	}

	class DistributedBackendGpuTests : public testing::Test
	{
	protected:
		void SetUp() override
		{
			int N_devices = 0;
			const cudaError_t countError = cudaGetDeviceCount(&N_devices);
			if (countError != cudaSuccess || N_devices == 0)
			{
				GTEST_SKIP() << "No CUDA device available";
			}

			params_.particleSizeF = 0.5f;
			params_.particleSizeB = 0.5f;
			params_.particleSizeInvF = 2.0f;
			params_.particleSizeInvB = 2.0f;
			params_.kernelRadius = 1.0f;
			params_.kernelRadiusSqu = 1.0f;
			params_.massF = 125.0f;
			params_.massB = 125.0f;
			params_.expctdAvgNbrCountHardMax_FF = 0;
			params_.expctdAvgNbrCountHardMax_FB = 0;
			params_.statGroupsEnabled.fill(true);
			benchmarks_ = std::make_unique<Bench::BenchmarksTracker>(params_);
		}

		// pulls the scene into a backend and runs one neighbor search, which re-orders the particles
		template<typename Backend>
		std::unique_ptr<Backend> MakeSearchedBackend(Sync::UniversalSimState state = MakeScene())
		{
			auto backend = std::make_unique<Backend>(*benchmarks_);
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			backend->ExecuteNeighborSearch(params_);
			return backend;
		}

		Sim::SimParams params_;
		std::unique_ptr<Bench::BenchmarksTracker> benchmarks_;
	};

	// views are host copies of the current device data, in the re-ordered local particle order
	TEST_F(DistributedBackendGpuTests, ViewsMatchPushedState)
	{
		const auto backend = MakeSearchedBackend<Sim::SimBackend_GPU_CUDA>();
		Sync::UniversalSimState pushed;
		backend->PushToUniversalSimState(pushed, false);

		const auto& F = pushed.particlesF;
		const auto viewF = backend->GetFluidParticleView();
		EXPECT_EQ(viewF.N_, F.N_);
		ExpectSameValues(viewF.id, F.id);
		ExpectSameValues(viewF.xPos, F.xPos);
		ExpectSameValues(viewF.yPos, F.yPos);
		ExpectSameValues(viewF.zPos, F.zPos);
		ExpectSameValues(viewF.xVel, F.xVel);
		ExpectSameValues(viewF.yVel, F.yVel);
		ExpectSameValues(viewF.zVel, F.zVel);
		ExpectSameValues(viewF.xVelPred, F.xVelPred);
		ExpectSameValues(viewF.yVelPred, F.yVelPred);
		ExpectSameValues(viewF.zVelPred, F.zVelPred);
		ExpectSameValues(viewF.xAccPress, F.xAccPress);
		ExpectSameValues(viewF.yAccPress, F.yAccPress);
		ExpectSameValues(viewF.zAccPress, F.zAccPress);
		ExpectSameValues(viewF.sourceTerm, F.sourceTerm);
		ExpectSameValues(viewF.diagElem, F.diagElem);
		ExpectSameValues(viewF.pressure, F.pressure);
		ExpectSameValues(viewF.density, F.density);

		const auto& B = pushed.particlesB;
		const auto viewB = backend->GetBoundaryParticleView();
		EXPECT_EQ(viewB.N_, B.N_);
		ExpectSameValues(viewB.id, B.id);
		ExpectSameValues(viewB.xPos, B.xPos);
		ExpectSameValues(viewB.yPos, B.yPos);
		ExpectSameValues(viewB.zPos, B.zPos);
		ExpectSameValues(viewB.volB, B.volB);
		ExpectSameValues(viewB.psiB, B.psiB);

		const auto& R = pushed.particlesR;
		const auto viewR = backend->GetRigidParticleView();
		EXPECT_EQ(viewR.N_, R.N_);
		ExpectSameValues(viewR.id, R.id);
		ExpectSameValues(viewR.bodyId, R.bodyId);
		ExpectSameValues(viewR.xPosRel, R.xPosRel);
		ExpectSameValues(viewR.yPosRel, R.yPosRel);
		ExpectSameValues(viewR.zPosRel, R.zPosRel);
		ExpectSameValues(viewR.volR, R.volR);
		ExpectSameValues(viewR.psiR, R.psiR);

		// world positions equal relative positions for identity orientation and zero centers of mass
		const auto worldR = backend->GetRigidParticleWorldPositionView();
		ExpectSameValues(worldR.xPos, R.xPosRel);
		ExpectSameValues(worldR.yPos, R.yPosRel);
		ExpectSameValues(worldR.zPos, R.zPosRel);
	}

	// applied body state round-trips exactly and moves the rigid particles of the body
	TEST_F(DistributedBackendGpuTests, RoundTripsRigidBodyState)
	{
		const auto backend = MakeSearchedBackend<Sim::SimBackend_GPU_CUDA>();
		Sync::RigidBodies bodies;
		backend->CopyRigidBodyStateTo(bodies);
		ASSERT_EQ(bodies.N_, 2u);
		bodies.xCM[0] = 2.0f;
		bodies.yVel[1] = 0.5f;
		bodies.zAngMom[1] = 0.25f;
		ASSERT_TRUE(backend->ApplyRigidBodyStateFrom(bodies));

		Sync::RigidBodies copied;
		backend->CopyRigidBodyStateTo(copied);
		EXPECT_EQ(copied.xCM, bodies.xCM);
		EXPECT_EQ(copied.yVel, bodies.yVel);
		EXPECT_EQ(copied.zAngMom, bodies.zAngMom);
		EXPECT_EQ(copied.a00, bodies.a00);
		EXPECT_EQ(copied.a22, bodies.a22);

		const auto viewR = backend->GetRigidParticleView();
		const auto worldR = backend->GetRigidParticleWorldPositionView();
		for (uint32_t i = 0; i < viewR.N_; i++)
		{
			SCOPED_TRACE(i);
			EXPECT_EQ(worldR.xPos[i], viewR.xPosRel[i] + bodies.xCM[viewR.bodyId[i]]);
		}

		bodies.a12.pop_back();
		EXPECT_FALSE(backend->ApplyRigidBodyStateFrom(bodies));
	}

	// export snapshots carry the body poses, which map relative positions onto the exported world positions
	TEST_F(DistributedBackendGpuTests, ExportsRigidBodyPoses)
	{
		const auto expectPoses = [this](auto& backend)
		{
			Sync::RigidBodies bodies;
			backend.CopyRigidBodyStateTo(bodies);
			ASSERT_EQ(bodies.N_, 2u);
			bodies.xCM[1] = 1.5f;
			bodies.zCM[1] = -0.5f;
			bodies.a00[1] = 0.0f; bodies.a01[1] = -1.0f;   // 90 degrees about z
			bodies.a10[1] = 1.0f; bodies.a11[1] = 0.0f;
			ASSERT_TRUE(backend.ApplyRigidBodyStateFrom(bodies));

			Sync::ExportSnapshot snap{};
			backend.PackExportSnapshot(snap, params_, false, std::nullopt);
			ASSERT_EQ(snap.N_RB, 2u);
			EXPECT_EQ(snap.xCMRB, bodies.xCM);
			EXPECT_EQ(snap.yCMRB, bodies.yCM);
			EXPECT_EQ(snap.zCMRB, bodies.zCM);
			EXPECT_EQ(snap.a00RB, bodies.a00);
			EXPECT_EQ(snap.a01RB, bodies.a01);
			EXPECT_EQ(snap.a02RB, bodies.a02);
			EXPECT_EQ(snap.a10RB, bodies.a10);
			EXPECT_EQ(snap.a11RB, bodies.a11);
			EXPECT_EQ(snap.a12RB, bodies.a12);
			EXPECT_EQ(snap.a20RB, bodies.a20);
			EXPECT_EQ(snap.a21RB, bodies.a21);
			EXPECT_EQ(snap.a22RB, bodies.a22);

			const auto viewR = backend.GetRigidParticleView();
			ASSERT_EQ(snap.N_R, viewR.N_);
			for (uint32_t i = 0; i < snap.N_R; i++)
			{
				SCOPED_TRACE(i);
				const uint32_t b = snap.bodyIdR[i];
				const float lx = viewR.xPosRel[i], ly = viewR.yPosRel[i], lz = viewR.zPosRel[i];
				EXPECT_NEAR(snap.xPosR[i], snap.xCMRB[b] + snap.a00RB[b] * lx + snap.a01RB[b] * ly + snap.a02RB[b] * lz, 1e-6f);
				EXPECT_NEAR(snap.yPosR[i], snap.yCMRB[b] + snap.a10RB[b] * lx + snap.a11RB[b] * ly + snap.a12RB[b] * lz, 1e-6f);
				EXPECT_NEAR(snap.zPosR[i], snap.zCMRB[b] + snap.a20RB[b] * lx + snap.a21RB[b] * ly + snap.a22RB[b] * lz, 1e-6f);
			}
		};

		{
			SCOPED_TRACE("CPU");
			expectPoses(*MakeSearchedBackend<Sim::SimBackend_CPU_SIMD>());
		}
		{
			SCOPED_TRACE("GPU");
			expectPoses(*MakeSearchedBackend<Sim::SimBackend_GPU_CUDA>());
		}
	}

	// surface exports leave out the center of a fluid block, the full export threshold packs every particle
	TEST_F(DistributedBackendGpuTests, FullExportsContainEveryFluidParticle)
	{
		const auto expectFullExport = [this](const auto& backend)
		{
			const uint32_t N_F = backend.GetFluidParticleView().N_;
			Sync::ExportSnapshot snap{};
			backend.PackExportSnapshot(snap, params_, false, std::nullopt);
			EXPECT_GT(snap.N_F, 0u);
			EXPECT_LT(snap.N_F, N_F);

			auto fullParams = params_;
			fullParams.surfaceNbrCountThreshold = std::numeric_limits<uint32_t>::max();
			backend.PackExportSnapshot(snap, fullParams, false, std::nullopt);
			EXPECT_EQ(snap.N_F, N_F);
		};

		{
			SCOPED_TRACE("CPU");
			expectFullExport(*MakeSearchedBackend<Sim::SimBackend_CPU_SIMD>(MakeFluidBlock()));
		}
		{
			SCOPED_TRACE("GPU");
			expectFullExport(*MakeSearchedBackend<Sim::SimBackend_GPU_CUDA>(MakeFluidBlock()));
		}
	}

	// both backends pick the same surface particles for the export
	TEST_F(DistributedBackendGpuTests, ExportsTheSameSurfaceParticlesOnBothBackends)
	{
		const auto surfacePositions = [this](const auto& backend)
		{
			Sync::ExportSnapshot snap{};
			backend.PackExportSnapshot(snap, params_, false, std::nullopt);
			std::vector<std::array<float, 3>> positions(snap.N_F);
			for (uint32_t i = 0; i < snap.N_F; i++)
			{
				positions[i] = { snap.xPosF[i], snap.yPosF[i], snap.zPosF[i] };
			}
			std::ranges::sort(positions);
			return positions;
		};

		const auto positionsCPU = surfacePositions(*MakeSearchedBackend<Sim::SimBackend_CPU_SIMD>(MakeFluidBlock()));
		const auto positionsGPU = surfacePositions(*MakeSearchedBackend<Sim::SimBackend_GPU_CUDA>(MakeFluidBlock()));
		EXPECT_FALSE(positionsCPU.empty());
		EXPECT_EQ(positionsGPU, positionsCPU);
	}

	// externally reduced body force and torque integrate like the CPU rigid-body integrator
	TEST_F(DistributedBackendGpuTests, AppliesRigidBodyForceTorqueLikeCpu)
	{
		const auto backendCPU = MakeSearchedBackend<Sim::SimBackend_CPU_SIMD>();
		const auto backendGPU = MakeSearchedBackend<Sim::SimBackend_GPU_CUDA>();
		Sim::RigidBodyForceTorque forceTorque;
		forceTorque.Resize(2);
		forceTorque.xForce = { 4.0f, -2.0f };
		forceTorque.yForce = { 1.0f, 3.0f };
		forceTorque.zTorque = { 0.5f, -1.0f };
		forceTorque.xTorque = { -0.25f, 0.75f };
		constexpr float timeStep = 0.01f;
		ASSERT_TRUE(backendCPU->ApplyRigidBodyForceTorque(forceTorque, timeStep));
		ASSERT_TRUE(backendGPU->ApplyRigidBodyForceTorque(forceTorque, timeStep));

		Sync::RigidBodies bodiesCPU;
		Sync::RigidBodies bodiesGPU;
		backendCPU->CopyRigidBodyStateTo(bodiesCPU);
		backendGPU->CopyRigidBodyStateTo(bodiesGPU);
		const auto expectNear = [](const std::vector<float>& actual, const std::vector<float>& expected)
		{
			ASSERT_EQ(actual.size(), expected.size());
			for (uint32_t bodyIdx = 0; bodyIdx < actual.size(); bodyIdx++)
			{
				EXPECT_NEAR(actual[bodyIdx], expected[bodyIdx], 1e-6f) << bodyIdx;
			}
		};
		expectNear(bodiesGPU.xCM, bodiesCPU.xCM);
		expectNear(bodiesGPU.yCM, bodiesCPU.yCM);
		expectNear(bodiesGPU.xVel, bodiesCPU.xVel);
		expectNear(bodiesGPU.yVel, bodiesCPU.yVel);
		expectNear(bodiesGPU.xOmega, bodiesCPU.xOmega);
		expectNear(bodiesGPU.zOmega, bodiesCPU.zOmega);
		expectNear(bodiesGPU.xAngMom, bodiesCPU.xAngMom);
		expectNear(bodiesGPU.zAngMom, bodiesCPU.zAngMom);
		expectNear(bodiesGPU.a00, bodiesCPU.a00);
		expectNear(bodiesGPU.a01, bodiesCPU.a01);
		expectNear(bodiesGPU.a12, bodiesCPU.a12);

		forceTorque.zForce.pop_back();
		EXPECT_FALSE(backendGPU->ApplyRigidBodyForceTorque(forceTorque, timeStep));
	}

	// a kinematic body (zero inverse mass) keeps its velocity and spin under force and torque
	TEST_F(DistributedBackendGpuTests, KeepsKinematicRigidBodyMotion)
	{
		const auto expectKinematic = [this]<typename Backend>()
		{
			auto state = MakeScene();
			state.rigidBodies.massInv[0] = 0.0f;
			state.rigidBodies.xVel[0] = 1.5f;
			state.rigidBodies.zOmega[0] = 2.0f;
			state.rigidBodies.zAngMom[0] = 0.5f; // spin 2 for iBodyInv22 = 4
			state.rigidBodies.xAngMom[0] = 0.3f; // off the spin axis, must not tilt the spin
			auto backend = std::make_unique<Backend>(*benchmarks_);
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			backend->ExecuteNeighborSearch(params_);

			Sim::RigidBodyForceTorque forceTorque;
			forceTorque.Resize(2);
			forceTorque.xForce = { 4.0f, -2.0f };
			forceTorque.yForce = { 1.0f, 3.0f };
			forceTorque.xTorque = { -0.25f, 0.75f };
			forceTorque.zTorque = { 0.5f, -1.0f };
			constexpr float timeStep = 0.01f;
			constexpr uint32_t N_steps = 3;
			for (uint32_t step = 0; step < N_steps; step++)
			{
				ASSERT_TRUE(backend->ApplyRigidBodyForceTorque(forceTorque, timeStep));
			}

			Sync::RigidBodies bodies;
			backend->CopyRigidBodyStateTo(bodies);
			EXPECT_EQ(bodies.xVel[0], 1.5f);
			EXPECT_EQ(bodies.yVel[0], 0.0f);
			EXPECT_EQ(bodies.xAngMom[0], 0.3f);
			EXPECT_EQ(bodies.zAngMom[0], 0.5f);
			EXPECT_EQ(bodies.xOmega[0], 0.0f);
			EXPECT_EQ(bodies.yOmega[0], 0.0f);
			EXPECT_EQ(bodies.zOmega[0], 2.0f);
			EXPECT_NEAR(bodies.xCM[0], 1.5f * timeStep * N_steps, 1e-6f);
			EXPECT_GT(bodies.a10[0], 0.0f); // turned about z

			// the dynamic body still responds
			EXPECT_NE(bodies.xVel[1], 0.0f);
		};

		{
			SCOPED_TRACE("CPU");
			expectKinematic.template operator()<Sim::SimBackend_CPU_SIMD>();
		}
		{
			SCOPED_TRACE("GPU");
			expectKinematic.template operator()<Sim::SimBackend_GPU_CUDA>();
		}
	}

	// a kinematic body with a stop time slows down linearly and stays at rest after it
	TEST_F(DistributedBackendGpuTests, StopsKinematicRigidBodyAtStopTime)
	{
		const auto expectStop = [this]<typename Backend>()
		{
			constexpr float timeStep = 0.01f;
			auto state = MakeScene();
			state.rigidBodies.massInv[0] = 0.0f;
			state.rigidBodies.xVel[0] = 1.0f;
			state.rigidBodies.zOmega[0] = 2.0f;
			state.rigidBodies.stopTimeLeft[0] = 4.0f * timeStep;
			auto backend = std::make_unique<Backend>(*benchmarks_);
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			backend->ExecuteNeighborSearch(params_);

			Sim::RigidBodyForceTorque forceTorque;
			forceTorque.Resize(2);
			Sync::RigidBodies bodies;
			for (uint32_t step = 0; step < 2; step++)
			{
				ASSERT_TRUE(backend->ApplyRigidBodyForceTorque(forceTorque, timeStep));
			}
			backend->CopyRigidBodyStateTo(bodies);
			EXPECT_NEAR(bodies.xVel[0], 0.5f, 1e-5f);
			EXPECT_NEAR(bodies.zOmega[0], 1.0f, 1e-5f);
			EXPECT_NEAR(bodies.stopTimeLeft[0], 2.0f * timeStep, 1e-6f);

			for (uint32_t step = 0; step < 4; step++)
			{
				ASSERT_TRUE(backend->ApplyRigidBodyForceTorque(forceTorque, timeStep));
			}
			backend->CopyRigidBodyStateTo(bodies);
			EXPECT_EQ(bodies.xVel[0], 0.0f);
			EXPECT_EQ(bodies.zOmega[0], 0.0f);
			EXPECT_EQ(bodies.stopTimeLeft[0], 0.0f);
			EXPECT_NEAR(bodies.xCM[0], timeStep * (0.75f + 0.5f + 0.25f), 1e-6f);
		};

		{
			SCOPED_TRACE("CPU");
			expectStop.template operator()<Sim::SimBackend_CPU_SIMD>();
		}
		{
			SCOPED_TRACE("GPU");
			expectStop.template operator()<Sim::SimBackend_GPU_CUDA>();
		}
	}

	// rigid-rigid and rigid-boundary contacts give the same body motion on both backends
	TEST_F(DistributedBackendGpuTests, SolvesRigidContactsLikeCpu)
	{
		params_.timeStep = 0.001f;
		constexpr uint32_t N_steps = 5;
		const auto run = [this]<typename Backend>(Sync::RigidBodies& bodies, uint32_t& N_solverIters, float& avgDensityError)
		{
			auto backend = std::make_unique<Backend>(*benchmarks_);
			auto state = Tests::MakeRigidContactScene();
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			for (uint32_t step = 0; step < N_steps; step++) { backend->ExecuteFullSimStep(params_, 1); }
			backend->CopyRigidBodyStateTo(bodies);
			N_solverIters = backend->GetRigidContactReport().N_solverIters;
			avgDensityError = backend->GetRigidContactReport().avgDensityError;
		};

		Sync::RigidBodies bodiesCPU, bodiesGPU;
		uint32_t N_itersCPU = 0, N_itersGPU = 0;
		float errorCPU = 0.0f, errorGPU = 0.0f;
		run.template operator()<Sim::SimBackend_CPU_SIMD>(bodiesCPU, N_itersCPU, errorCPU);
		run.template operator()<Sim::SimBackend_GPU_CUDA>(bodiesGPU, N_itersGPU, errorGPU);

		// the contacts push both plates up against gravity
		const float freeFallVel = params_.gravity.y * params_.timeStep * static_cast<float>(N_steps);
		EXPECT_GT(bodiesCPU.yVel[0], freeFallVel + 0.1f);
		EXPECT_GT(bodiesCPU.yVel[1], -1.0f + freeFallVel + 0.1f);

		const auto expectNear = [](const std::vector<float>& actual, const std::vector<float>& expected, const char* name)
		{
			ASSERT_EQ(actual.size(), expected.size()) << name;
			for (size_t k = 0; k < expected.size(); k++)
			{
				EXPECT_NEAR(actual[k], expected[k], 1e-3f * std::max(1.0f, std::abs(expected[k]))) << name << "[" << k << "]";
			}
		};
		expectNear(bodiesGPU.xCM, bodiesCPU.xCM, "xCM");
		expectNear(bodiesGPU.yCM, bodiesCPU.yCM, "yCM");
		expectNear(bodiesGPU.zCM, bodiesCPU.zCM, "zCM");
		expectNear(bodiesGPU.xVel, bodiesCPU.xVel, "xVel");
		expectNear(bodiesGPU.yVel, bodiesCPU.yVel, "yVel");
		expectNear(bodiesGPU.zVel, bodiesCPU.zVel, "zVel");
		expectNear(bodiesGPU.xOmega, bodiesCPU.xOmega, "xOmega");
		expectNear(bodiesGPU.yOmega, bodiesCPU.yOmega, "yOmega");
		expectNear(bodiesGPU.zOmega, bodiesCPU.zOmega, "zOmega");
		EXPECT_NEAR(static_cast<float>(N_itersGPU), static_cast<float>(N_itersCPU), 1.0f);
		EXPECT_NEAR(errorGPU, errorCPU, 1e-3f * std::max(1.0f, errorCPU));
	}

	// two plates without fluid and boundary particles collide the same way on both backends
	TEST_F(DistributedBackendGpuTests, SolvesRigidContactsWithoutBoundaryLikeCpu)
	{
		params_.timeStep = 0.001f;
		constexpr uint32_t N_steps = 5;
		const auto run = [this]<typename Backend>(Sync::RigidBodies& bodies)
		{
			auto backend = std::make_unique<Backend>(*benchmarks_);
			auto state = Tests::MakeRigidContactScene();
			state.ResizeBoundary(0);
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			for (uint32_t step = 0; step < N_steps; step++) { backend->ExecuteFullSimStep(params_, 1); }
			backend->CopyRigidBodyStateTo(bodies);
		};

		Sync::RigidBodies bodiesCPU, bodiesGPU;
		run.template operator()<Sim::SimBackend_CPU_SIMD>(bodiesCPU);
		run.template operator()<Sim::SimBackend_GPU_CUDA>(bodiesGPU);

		// the contact pushes the plates apart, the lower one down and the upper one up
		const float freeFallVel = params_.gravity.y * params_.timeStep * static_cast<float>(N_steps);
		EXPECT_LT(bodiesCPU.yVel[0], freeFallVel - 0.1f);
		EXPECT_GT(bodiesCPU.yVel[1], -1.0f + freeFallVel + 0.1f);

		for (uint32_t bodyIdx = 0; bodyIdx < 2; bodyIdx++)
		{
			SCOPED_TRACE(bodyIdx);
			EXPECT_NEAR(bodiesGPU.yCM[bodyIdx], bodiesCPU.yCM[bodyIdx], 1e-3f * std::max(1.0f, std::abs(bodiesCPU.yCM[bodyIdx])));
			EXPECT_NEAR(bodiesGPU.yVel[bodyIdx], bodiesCPU.yVel[bodyIdx], 1e-3f * std::max(1.0f, std::abs(bodiesCPU.yVel[bodyIdx])));
			EXPECT_NEAR(bodiesGPU.zOmega[bodyIdx], bodiesCPU.zOmega[bodyIdx], 1e-3f * std::max(1.0f, std::abs(bodiesCPU.zOmega[bodyIdx])));
		}
	}

	// a plate sliding at its resting height keeps its speed without friction, with friction every landing slows it down,
	// by the Coulomb deceleration on average, the same way on both backends
	TEST_F(DistributedBackendGpuTests, SlowsSlidingRigidPlateByFrictionLikeCpu)
	{
		params_.timeStep = 0.001f;
		constexpr uint32_t N_samples = 3;
		constexpr uint32_t N_stepsPerSample = 40;
		constexpr float restHeight = 0.547f;
		constexpr float friction = 0.5f;
		struct Samples { float xVel[N_samples]; float yCM[N_samples]; };
		const auto run = [this]<typename Backend>(const float frictionCoeff) -> Samples
		{
			auto state = Tests::MakeRigidContactScene();
			state.rigidBodies.yCM[0] = restHeight;
			state.rigidBodies.xVel[0] = 1.0f;
			state.rigidBodies.yCM[1] = 3.0f;
			state.rigidBodies.yVel[1] = 0.0f;
			params_.rigidContactFriction = frictionCoeff;
			auto backend = std::make_unique<Backend>(*benchmarks_);
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			Samples samples{};
			for (uint32_t sample = 0; sample < N_samples; sample++)
			{
				for (uint32_t step = 0; step < N_stepsPerSample; step++) { backend->ExecuteFullSimStep(params_, 1); }
				Sync::RigidBodies bodies;
				backend->CopyRigidBodyStateTo(bodies);
				samples.xVel[sample] = bodies.xVel[0];
				samples.yCM[sample] = bodies.yCM[0];
			}
			return samples;
		};

		const Samples frictionlessCPU = run.template operator()<Sim::SimBackend_CPU_SIMD>(0.0f);
		const Samples frictionlessGPU = run.template operator()<Sim::SimBackend_GPU_CUDA>(0.0f);
		const Samples frictionCPU = run.template operator()<Sim::SimBackend_CPU_SIMD>(friction);
		const Samples frictionGPU = run.template operator()<Sim::SimBackend_GPU_CUDA>(friction);

		// the plate lands once per sample, it stays at the floor
		float xVelPrev = 1.0f;
		for (uint32_t sample = 0; sample < N_samples; sample++)
		{
			SCOPED_TRACE(sample);
			EXPECT_GT(frictionlessCPU.xVel[sample], 0.98f);
			EXPECT_GT(frictionlessGPU.xVel[sample], 0.98f);
			EXPECT_NEAR(frictionCPU.yCM[sample], restHeight, 0.01f);
			EXPECT_LT(frictionCPU.xVel[sample], xVelPrev - 0.05f);
			EXPECT_NEAR(frictionGPU.xVel[sample], frictionCPU.xVel[sample], 1e-3f);
			xVelPrev = frictionCPU.xVel[sample];
		}

		// the speed lost over all landings matches the Coulomb deceleration
		const float coulombLoss = friction * -params_.gravity.y * params_.timeStep * static_cast<float>(N_samples * N_stepsPerSample);
		EXPECT_NEAR(1.0f - frictionCPU.xVel[N_samples - 1], coulombLoss, 0.4f * coulombLoss);
	}

	// friction between two movable plates moves momentum from the faster one to the slower one without changing the sum,
	// the same way on both backends
	TEST_F(DistributedBackendGpuTests, KeepsMomentumOfRigidPlatesUnderFrictionLikeCpu)
	{
		params_.timeStep = 0.001f;
		constexpr uint32_t N_steps = 5;
		static constexpr float mass[2] = { 2.0f, 4.0f };
		const auto run = [this]<typename Backend>(const float frictionCoeff, Sync::RigidBodies& bodies)
		{
			auto state = Tests::MakeRigidContactScene();
			state.ResizeBoundary(0);
			state.rigidBodies.mass[1] = mass[1];
			state.rigidBodies.massInv[1] = 1.0f / mass[1];
			state.rigidBodies.xVel[0] = 1.0f;
			params_.rigidContactFriction = frictionCoeff;
			auto backend = std::make_unique<Backend>(*benchmarks_);
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			for (uint32_t step = 0; step < N_steps; step++) { backend->ExecuteFullSimStep(params_, 1); }
			backend->CopyRigidBodyStateTo(bodies);
		};

		Sync::RigidBodies frictionlessCPU, frictionCPU, frictionGPU;
		run.template operator()<Sim::SimBackend_CPU_SIMD>(0.0f, frictionlessCPU);
		run.template operator()<Sim::SimBackend_CPU_SIMD>(0.5f, frictionCPU);
		run.template operator()<Sim::SimBackend_GPU_CUDA>(0.5f, frictionGPU);

		// the lower plate starts with all of the momentum
		const auto momentumX = [](const Sync::RigidBodies& bodies) { return mass[0] * bodies.xVel[0] + mass[1] * bodies.xVel[1]; };
		EXPECT_NEAR(momentumX(frictionCPU), mass[0], 1e-4f);
		EXPECT_NEAR(momentumX(frictionGPU), mass[0], 1e-4f);

		// friction drags the upper plate along, the lower one stays the faster one
		EXPECT_GT(frictionCPU.xVel[1], frictionlessCPU.xVel[1] + 0.02f);
		EXPECT_GT(frictionCPU.xVel[0], frictionCPU.xVel[1]);
		for (uint32_t bodyIdx = 0; bodyIdx < 2; bodyIdx++)
		{
			SCOPED_TRACE(bodyIdx);
			EXPECT_NEAR(frictionGPU.xVel[bodyIdx], frictionCPU.xVel[bodyIdx], 1e-3f);
		}
	}

	// interlinked coupling moves the plates the same way on both backends, dry with converging contacts or under fluid
	TEST_F(DistributedBackendGpuTests, SolvesInterlinkedRigidCouplingLikeCpu)
	{
		params_.timeStep = 0.001f;
		params_.rigidCouplingMode = Base::RigidCouplingMode::Interlinked;
		params_.solverTerminationCond = Base::SolverTerminationCond::RelDensityError_Abs;
		constexpr uint32_t N_steps = 5;
		const auto run = [this]<typename Backend>(Sync::UniversalSimState state, Sync::RigidBodies& bodies, uint32_t& N_contactIters)
		{
			auto backend = std::make_unique<Backend>(*benchmarks_);
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			for (uint32_t step = 0; step < N_steps; step++) { backend->ExecuteFullSimStep(params_, 1); }
			backend->CopyRigidBodyStateTo(bodies);
			N_contactIters = backend->GetRigidContactReport().N_solverIters;
		};
		const auto expectNear = [](const std::vector<float>& actual, const std::vector<float>& expected, const char* name)
		{
			ASSERT_EQ(actual.size(), expected.size()) << name;
			for (size_t k = 0; k < expected.size(); k++)
			{
				EXPECT_NEAR(actual[k], expected[k], 1e-3f * std::max(1.0f, std::abs(expected[k]))) << name << "[" << k << "]";
			}
		};

		for (const bool withFluid : { false, true })
		{
			SCOPED_TRACE(withFluid ? "fluid" : "dry");
			const Sync::UniversalSimState scene = withFluid ? Tests::MakeRigidFluidScene() : Tests::MakeRigidContactScene();
			Sync::RigidBodies bodiesCPU, bodiesGPU;
			uint32_t N_itersCPU = 0, N_itersGPU = 0;
			run.template operator()<Sim::SimBackend_CPU_SIMD>(scene, bodiesCPU, N_itersCPU);
			run.template operator()<Sim::SimBackend_GPU_CUDA>(scene, bodiesGPU, N_itersGPU);

			expectNear(bodiesGPU.xCM, bodiesCPU.xCM, "xCM");
			expectNear(bodiesGPU.yCM, bodiesCPU.yCM, "yCM");
			expectNear(bodiesGPU.zCM, bodiesCPU.zCM, "zCM");
			expectNear(bodiesGPU.xVel, bodiesCPU.xVel, "xVel");
			expectNear(bodiesGPU.yVel, bodiesCPU.yVel, "yVel");
			expectNear(bodiesGPU.zVel, bodiesCPU.zVel, "zVel");
			expectNear(bodiesGPU.xOmega, bodiesCPU.xOmega, "xOmega");
			expectNear(bodiesGPU.yOmega, bodiesCPU.yOmega, "yOmega");
			expectNear(bodiesGPU.zOmega, bodiesCPU.zOmega, "zOmega");
			EXPECT_NEAR(static_cast<float>(N_itersGPU), static_cast<float>(N_itersCPU), 1.0f);
		}
	}

	// bodies that span, end at or share the fixed chunks of the by-body index lists get their exact force and torque sums
	// (empty bodies keep their loads, the small dyadic values make every sum exact in any order)
	TEST_F(DistributedBackendGpuTests, ReducesRigidParticleForcesAcrossChunks)
	{
		static constexpr std::array<uint32_t, 7> particleCounts{ 5000, 0, 300, 2892, 1, 9000, 0 };
		constexpr uint32_t N_RB = static_cast<uint32_t>(particleCounts.size());
		std::vector<uint32_t> particleOffsetsR_ByBody(N_RB + 1, 0);
		for (uint32_t bodyIdx = 0; bodyIdx < N_RB; bodyIdx++)
		{
			particleOffsetsR_ByBody[bodyIdx + 1] = particleOffsetsR_ByBody[bodyIdx] + particleCounts[bodyIdx];
		}
		const uint32_t N_R = particleOffsetsR_ByBody[N_RB];
		ASSERT_EQ(particleOffsetsR_ByBody[4], 2 * GPU::N_RIGID_REDUCE_CHUNK_SIZE);
		ASSERT_GT(N_R, 4 * GPU::N_RIGID_REDUCE_CHUNK_SIZE);

		// the lists name the local particles in a scrambled order
		std::vector<uint32_t> particleLocalIdxsR_ByBody(N_R);
		std::array<std::vector<float>, 3> posRelR, forceR;
		for (uint32_t axis = 0; axis < 3; axis++) { posRelR[axis].resize(N_R); forceR[axis].resize(N_R); }
		for (uint32_t i = 0; i < N_R; i++)
		{
			particleLocalIdxsR_ByBody[i] = static_cast<uint32_t>((7919ull * i) % N_R);
			posRelR[0][i] = 0.25f * static_cast<float>(i % 17) - 2.0f;
			posRelR[1][i] = 0.25f * static_cast<float>(i % 13) - 1.5f;
			posRelR[2][i] = 0.25f * static_cast<float>(i % 11) - 1.25f;
			forceR[0][i] = static_cast<float>(i % 7) - 3.0f;
			forceR[1][i] = static_cast<float>(i % 5) - 2.0f;
			forceR[2][i] = static_cast<float>(i % 3) - 1.0f;
		}

		// every body turns its particles by one of three signed axis permutations, row-major
		static constexpr float rotations[3][9] = {
			{ 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f },
			{ 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f },
			{ 0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f } };
		std::array<std::vector<float>, 9> aRB;
		for (uint32_t k = 0; k < 9; k++)
		{
			aRB[k].resize(N_RB);
			for (uint32_t bodyIdx = 0; bodyIdx < N_RB; bodyIdx++) { aRB[k][bodyIdx] = rotations[bodyIdx % 3][k]; }
		}

		// the reduction adds to loads that are already there, in the order force x, y, z, torque x, y, z
		std::array<std::vector<float>, 6> loadsRB;
		std::array<std::vector<double>, 6> expected;
		for (uint32_t k = 0; k < 6; k++)
		{
			loadsRB[k].resize(N_RB);
			for (uint32_t bodyIdx = 0; bodyIdx < N_RB; bodyIdx++) { loadsRB[k][bodyIdx] = static_cast<float>(k + 1 + bodyIdx); }
			expected[k].assign(loadsRB[k].begin(), loadsRB[k].end());
		}
		for (uint32_t bodyIdx = 0; bodyIdx < N_RB; bodyIdx++)
		{
			const float* a = rotations[bodyIdx % 3];
			for (uint32_t k = particleOffsetsR_ByBody[bodyIdx]; k < particleOffsetsR_ByBody[bodyIdx + 1]; k++)
			{
				const uint32_t i = particleLocalIdxsR_ByBody[k];
				const double l[3] = { posRelR[0][i], posRelR[1][i], posRelR[2][i] };
				const double f[3] = { forceR[0][i], forceR[1][i], forceR[2][i] };
				const double r[3] = {
					a[0] * l[0] + a[1] * l[1] + a[2] * l[2],
					a[3] * l[0] + a[4] * l[1] + a[5] * l[2],
					a[6] * l[0] + a[7] * l[1] + a[8] * l[2] };
				expected[0][bodyIdx] += f[0];
				expected[1][bodyIdx] += f[1];
				expected[2][bodyIdx] += f[2];
				expected[3][bodyIdx] += r[1] * f[2] - r[2] * f[1];
				expected[4][bodyIdx] += r[2] * f[0] - r[0] * f[2];
				expected[5][bodyIdx] += r[0] * f[1] - r[1] * f[0];
			}
		}

		// a partial slot that is read without being written turns its body's sums into NaN
		const std::vector<float> partials(GPU::RigidReducePartialCount(N_R, N_RB), std::numeric_limits<float>::quiet_NaN());

		const cudaStream_t stream = nullptr;
		const auto upload = [stream]<typename T>(const std::vector<T>& values, Sim::DeviceBuffer<T>& d_values)
		{
			d_values.Resize(values.size());
			GPU::Copy_HostToDevice(d_values.Data(), values.data(), values.size(), stream);
		};
		Sim::DeviceBuffer<uint32_t> d_particleOffsetsR_ByBody, d_particleLocalIdxsR_ByBody;
		Sim::DeviceBuffer<float> d_partials;
		std::array<Sim::DeviceBuffer<float>, 3> d_posRelR, d_forceR;
		std::array<Sim::DeviceBuffer<float>, 9> d_aRB;
		std::array<Sim::DeviceBuffer<float>, 6> d_loadsRB;
		upload(particleOffsetsR_ByBody, d_particleOffsetsR_ByBody);
		upload(particleLocalIdxsR_ByBody, d_particleLocalIdxsR_ByBody);
		upload(partials, d_partials);
		for (uint32_t axis = 0; axis < 3; axis++) { upload(posRelR[axis], d_posRelR[axis]); upload(forceR[axis], d_forceR[axis]); }
		for (uint32_t k = 0; k < 9; k++) { upload(aRB[k], d_aRB[k]); }
		for (uint32_t k = 0; k < 6; k++) { upload(loadsRB[k], d_loadsRB[k]); }

		GPU::Launch_ReduceRigidParticleForces(
			d_particleOffsetsR_ByBody.Data(),
			d_particleLocalIdxsR_ByBody.Data(),
			d_posRelR[0].Data(), d_posRelR[1].Data(), d_posRelR[2].Data(),
			d_forceR[0].Data(), d_forceR[1].Data(), d_forceR[2].Data(),
			d_aRB[0].Data(), d_aRB[1].Data(), d_aRB[2].Data(),
			d_aRB[3].Data(), d_aRB[4].Data(), d_aRB[5].Data(),
			d_aRB[6].Data(), d_aRB[7].Data(), d_aRB[8].Data(),
			N_RB, N_R, stream,
			d_partials.Data(),
			d_loadsRB[0].Data(), d_loadsRB[1].Data(), d_loadsRB[2].Data(),
			d_loadsRB[3].Data(), d_loadsRB[4].Data(), d_loadsRB[5].Data());
		for (uint32_t k = 0; k < 6; k++) { GPU::Copy_DeviceToHost(loadsRB[k].data(), d_loadsRB[k].Data(), N_RB, stream); }
		GPU::StreamSync(stream);

		for (uint32_t bodyIdx = 0; bodyIdx < N_RB; bodyIdx++)
		{
			SCOPED_TRACE(bodyIdx);
			for (uint32_t k = 0; k < 6; k++) { EXPECT_EQ(loadsRB[k][bodyIdx], static_cast<float>(expected[k][bodyIdx])) << "load " << k; }
		}
	}

	// with every particle owned, the finalized partial reproduces the record, which matches the CPU backend
	TEST_F(DistributedBackendGpuTests, FinalizesStatisticsPartialLikeRecordAndCpu)
	{
		const auto backendCPU = MakeSearchedBackend<Sim::SimBackend_CPU_SIMD>();
		const auto backendGPU = MakeSearchedBackend<Sim::SimBackend_GPU_CUDA>();
		Stats::StatRecordStep recordCPU;
		Stats::StatRecordStep recordGPU;
		backendCPU->FillStatisticsRecord(recordCPU, params_);
		backendGPU->FillStatisticsRecord(recordGPU, params_);

		ASSERT_TRUE(backendGPU->ConfigureDistributedParticleLayout(
			backendGPU->GetNumFluidParticles(), backendGPU->GetNumBoundaryParticles(),
			backendGPU->GetNumRigidParticles()));
		Stats::StatisticsPartial partial;
		ASSERT_TRUE(backendGPU->FillStatisticsPartial(partial, params_));
		Stats::StatRecordStep recordPartial;
		Stats::StatisticsTracker::FinalizeStatisticsRecord(recordPartial, partial, params_);

		for (uint32_t metric = 0; metric < Stats::GetIdx(Stats::StatMetric::Count); metric++)
		{
			SCOPED_TRACE(metric);
			// owned partials leave boundary particles to the global counts
			if (metric != Stats::GetIdx(Stats::StatMetric::NumB))
			{
				EXPECT_EQ(recordPartial.stats[metric], recordGPU.stats[metric]);
			}
			// device reductions sum in single precision
			const double expected = recordCPU.stats[metric];
			EXPECT_NEAR(recordGPU.stats[metric], expected, 1e-5 * std::max(1.0, std::abs(expected)));
		}
		EXPECT_GT(recordGPU.stats[Stats::GetIdx(Stats::StatMetric::NumNbrFF_Avg)], 1.0);
		EXPECT_GT(recordGPU.stats[Stats::GetIdx(Stats::StatMetric::VelMag_Max)], 0.0);
	}

	// routing, compaction, growth past the old count, and appends match the CPU backend for the same decomp
	TEST_F(DistributedBackendGpuTests, AppliesParticleRedistributionLikeCpu)
	{
		const auto makeBackend = [&]<typename Backend>()
		{
			auto backend = std::make_unique<Backend>(*benchmarks_);
			auto state = MakeScene();
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			return backend;
		};
		const auto backendCPU = makeBackend.template operator()<Sim::SimBackend_CPU_SIMD>();
		const auto backendGPU = makeBackend.template operator()<Sim::SimBackend_GPU_CUDA>();

		// as rank 1 of x >= 0.75, the particles below the wall migrate to rank 0, the ones near it are halos
		const TwoSlabDecomp decomp;
		constexpr int rank = 1;
		constexpr int N_ranks = 2;
		backendCPU->SetDomainDecomp(decomp, rank, N_ranks);
		backendGPU->SetDomainDecomp(decomp, rank, N_ranks);

		// counts per route bucket, [ dstRank ] migrated (this rank kept), [ N_ranks + dstRank ] halos (this rank local)
		using RouteCounts = std::array<uint32_t, 2 * N_ranks>;
		const auto route = [&](Sim::I_DistributedParticleBackend& backend,
			RouteCounts& countsF, RouteCounts& countsB, RouteCounts& countsR)
		{
			std::string failMsg;
			EXPECT_TRUE(backend.RouteOwnedFluidParticles(12, 12, countsF, &failMsg)) << failMsg;
			EXPECT_TRUE(backend.RouteOwnedBoundaryParticles(3, 3, countsB, &failMsg)) << failMsg;
			EXPECT_TRUE(backend.RouteOwnedRigidParticles(4, 4, countsR, &failMsg)) << failMsg;
			backend.PackFluidRedistributionPayloads();
			backend.PackBoundaryRedistributionPayloads();
			backend.PackRigidRedistributionPayloads();
		};
		RouteCounts countsF_CPU{}, countsB_CPU{}, countsR_CPU{};
		RouteCounts countsF_GPU{}, countsB_GPU{}, countsR_GPU{};
		route(*backendCPU, countsF_CPU, countsB_CPU, countsR_CPU);
		route(*backendGPU, countsF_GPU, countsB_GPU, countsR_GPU);

		// fluid x in { 0, 0.5, 1 }: 8 migrate, 4 stay and are halos of rank 0, the 4 migrating at 0.5 stay as local halos
		EXPECT_EQ(countsF_CPU, (RouteCounts{ 8, 4, 4, 4 }));
		EXPECT_EQ(countsF_GPU, countsF_CPU);
		// boundary x in { 0, 0.5, 1 }
		EXPECT_EQ(countsB_CPU, (RouteCounts{ 2, 1, 1, 1 }));
		EXPECT_EQ(countsB_GPU, countsB_CPU);
		// rigid x in { -0.5, -0.25, 1.25, 1.5 }, the two staying ones inside the inner box
		EXPECT_EQ(countsR_CPU, (RouteCounts{ 2, 2, 0, 0 }));
		EXPECT_EQ(countsR_GPU, countsR_CPU);

		// both backends pack the same send segments, per destination rank owned then halo, then the local halos
		const auto expectSameSendSegments = [&](const auto& sendSegmentOf)
		{
			for (uint32_t segmentIdx = 0; segmentIdx != 2 * N_ranks + 1; segmentIdx++)
			{
				SCOPED_TRACE(segmentIdx);
				const Sim::PayloadSegmentBytes segmentCPU = sendSegmentOf(static_cast<Sim::I_DistributedParticleBackend&>(*backendCPU), segmentIdx);
				const Sim::PayloadSegmentBytes segmentGPU = sendSegmentOf(static_cast<Sim::I_DistributedParticleBackend&>(*backendGPU), segmentIdx);
				ASSERT_EQ(segmentGPU.ids.size(), segmentCPU.ids.size());
				ASSERT_EQ(segmentGPU.fields.size(), segmentCPU.fields.size());
				std::vector<std::byte> idsGPU(segmentGPU.ids.size());
				std::vector<std::byte> fieldsGPU(segmentGPU.fields.size());
				ASSERT_EQ(cudaMemcpy(idsGPU.data(), segmentGPU.ids.data(), idsGPU.size(), cudaMemcpyDeviceToHost), cudaSuccess);
				ASSERT_EQ(cudaMemcpy(fieldsGPU.data(), segmentGPU.fields.data(), fieldsGPU.size(), cudaMemcpyDeviceToHost), cudaSuccess);
				EXPECT_TRUE(std::equal(idsGPU.begin(), idsGPU.end(), segmentCPU.ids.begin()));
				EXPECT_TRUE(std::equal(fieldsGPU.begin(), fieldsGPU.end(), segmentCPU.fields.begin()));
			}
		};
		expectSameSendSegments([](Sim::I_DistributedParticleBackend& backend, const uint32_t segmentIdx)
			{ return backend.GetFluidRedistributionSendSegment(segmentIdx); });
		expectSameSendSegments([](Sim::I_DistributedParticleBackend& backend, const uint32_t segmentIdx)
			{ return backend.GetBoundaryRedistributionSendSegment(segmentIdx); });
		expectSameSendSegments([](Sim::I_DistributedParticleBackend& backend, const uint32_t segmentIdx)
			{ return backend.GetRigidRedistributionSendSegment(segmentIdx); });

		// receive segments per source rank owned, then per source rank halo, all from rank 0
		Sync::FluidParticles appendedF;
		appendedF.resizeAll(6);
		for (uint32_t i = 0; i < 6; i++)
		{
			appendedF.id[i] = 2000 + i;
			appendedF.xPos[i] = 1.0f + 0.25f * static_cast<float>(i);
			appendedF.yPos[i] = 0.75f;
			appendedF.zPos[i] = 0.125f * static_cast<float>(i);
			appendedF.xVel[i] = 0.5f;
			appendedF.zVel[i] = -0.25f * static_cast<float>(i);
			appendedF.pressure[i] = 10.0f + static_cast<float>(i);
		}
		Sync::BoundaryParticles appendedB;
		appendedB.resizeAll(1);
		appendedB.id[0] = 3000;
		appendedB.xPos[0] = 0.6f;
		appendedB.volB[0] = 0.5f;
		appendedB.psiB[0] = 500.0f;
		Sync::RigidParticles appendedR;
		appendedR.resizeAll(1);
		appendedR.id[0] = 4000;
		appendedR.bodyId[0] = 1;
		appendedR.xPosRel[0] = 0.6f;
		appendedR.volR[0] = 1.0f;
		appendedR.psiR[0] = 1000.0f;
		for (const bool onDevice : { false, true })
		{
			Sim::I_DistributedParticleBackend& backend = onDevice
				? static_cast<Sim::I_DistributedParticleBackend&>(*backendGPU)
				: static_cast<Sim::I_DistributedParticleBackend&>(*backendCPU);
			// the first appended fluid particle arrives as a migrated owner, the others as halos
			backend.ReserveFluidRedistributionReceives(std::array<uint32_t, 4>{ 1, 0, 5, 0 });
			ASSERT_NO_FATAL_FAILURE(WriteFluidRecvSegment(backend, onDevice, 0, appendedF, 0, 1));
			ASSERT_NO_FATAL_FAILURE(WriteFluidRecvSegment(backend, onDevice, 2, appendedF, 1, 5));
			backend.ReserveBoundaryRedistributionReceives(std::array<uint32_t, 4>{ 0, 0, 1, 0 });
			ASSERT_NO_FATAL_FAILURE(WriteBoundaryRecvSegment(backend, onDevice, 2, appendedB, 0, 1));
			backend.ReserveRigidRedistributionReceives(std::array<uint32_t, 4>{ 0, 0, 1, 0 });
			ASSERT_NO_FATAL_FAILURE(WriteRigidRecvSegment(backend, onDevice, 2, appendedR, 0, 1));
		}

		// kept owners compact through the moves of the routing, then the received owners, local halos, and received halos
		const Sim::FluidRedistributionMutation mutationF{ .N_retained = countsF_CPU[rank], .N_owned = countsF_CPU[rank] + 1 };
		const Sim::BoundaryRedistributionMutation mutationB{ .N_retained = countsB_CPU[rank], .N_owned = countsB_CPU[rank] };
		const Sim::RigidRedistributionMutation mutationR{ .N_retained = countsR_CPU[rank], .N_owned = countsR_CPU[rank] };
		backendCPU->ApplyParticleRedistribution(mutationF, &mutationB, mutationR, params_);
		backendGPU->ApplyParticleRedistribution(mutationF, &mutationB, mutationR, params_);

		// appended rows only define the transferred fields, the solver fields are compared on the retained prefix
		const auto F_CPU = backendCPU->GetFluidParticleView();
		const auto F_GPU = backendGPU->GetFluidParticleView();
		ASSERT_EQ(F_GPU.N_, 4u + 1u + 4u + 5u);
		ASSERT_EQ(F_CPU.N_, F_GPU.N_);
		const auto expectSameF = [](const std::span<const float> actual, const std::span<const float> expected,
			const uint32_t N)
		{
			for (uint32_t i = 0; i < N; i++) { EXPECT_EQ(actual[i], expected[i]) << i; }
		};
		ExpectSameValues(F_GPU.id, std::vector<uint64_t>(F_CPU.id.begin(), F_CPU.id.end()));
		expectSameF(F_GPU.xPos, F_CPU.xPos, F_GPU.N_);
		expectSameF(F_GPU.yPos, F_CPU.yPos, F_GPU.N_);
		expectSameF(F_GPU.zPos, F_CPU.zPos, F_GPU.N_);
		expectSameF(F_GPU.xVel, F_CPU.xVel, F_GPU.N_);
		expectSameF(F_GPU.yVel, F_CPU.yVel, F_GPU.N_);
		expectSameF(F_GPU.zVel, F_CPU.zVel, F_GPU.N_);
		expectSameF(F_GPU.pressure, F_CPU.pressure, F_GPU.N_);
		expectSameF(F_GPU.density, F_CPU.density, mutationF.N_retained);
		expectSameF(F_GPU.xVelPred, F_CPU.xVelPred, mutationF.N_retained);
		expectSameF(F_GPU.sourceTerm, F_CPU.sourceTerm, mutationF.N_retained);

		const auto B_CPU = backendCPU->GetBoundaryParticleView();
		const auto B_GPU = backendGPU->GetBoundaryParticleView();
		ASSERT_EQ(B_GPU.N_, 1u + 1u + 1u);
		ExpectSameValues(B_GPU.id, std::vector<uint64_t>(B_CPU.id.begin(), B_CPU.id.end()));
		ExpectSameValues(B_GPU.xPos, std::vector<float>(B_CPU.xPos.begin(), B_CPU.xPos.end()));
		ExpectSameValues(B_GPU.volB, std::vector<float>(B_CPU.volB.begin(), B_CPU.volB.end()));
		ExpectSameValues(B_GPU.psiB, std::vector<float>(B_CPU.psiB.begin(), B_CPU.psiB.end()));

		const auto R_CPU = backendCPU->GetRigidParticleView();
		const auto R_GPU = backendGPU->GetRigidParticleView();
		ASSERT_EQ(R_GPU.N_, 2u + 1u);
		ExpectSameValues(R_GPU.id, std::vector<uint64_t>(R_CPU.id.begin(), R_CPU.id.end()));
		ExpectSameValues(R_GPU.bodyId, std::vector<uint32_t>(R_CPU.bodyId.begin(), R_CPU.bodyId.end()));
		EXPECT_EQ(R_GPU.id[2], 4000u);
		EXPECT_EQ(R_GPU.bodyId[2], 1u);
		ExpectSameValues(R_GPU.xPosRel, std::vector<float>(R_CPU.xPosRel.begin(), R_CPU.xPosRel.end()));
		const auto worldR_CPU = backendCPU->GetRigidParticleWorldPositionView();
		const auto worldR_GPU = backendGPU->GetRigidParticleWorldPositionView();
		ExpectSameValues(worldR_GPU.xPos, std::vector<float>(worldR_CPU.xPos.begin(), worldR_CPU.xPos.end()));

		// the redistributed layout searches like any other, without losing or duplicating particles
		// (a new view call refreshes the same host copies, so the old IDs are copied first)
		std::vector<uint64_t> idsBefore(F_GPU.id.begin(), F_GPU.id.end());
		backendGPU->ExecuteNeighborSearch(params_);
		const auto F_searched = backendGPU->GetFluidParticleView();
		std::vector<uint64_t> idsAfter(F_searched.id.begin(), F_searched.id.end());
		std::sort(idsBefore.begin(), idsBefore.end());
		std::sort(idsAfter.begin(), idsAfter.end());
		EXPECT_EQ(idsAfter, idsBefore);
	}
}
#endif
