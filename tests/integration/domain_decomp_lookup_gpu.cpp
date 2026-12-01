// domain_decomp_lookup_gpu.cpp

// external
#include <cmath>
#include <cstdint>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <span>
#include <vector>

// internal
#include "source/simulation/distributed/domain_decomp.h"
#include "source/simulation/distributed/load_balance.h"
#ifdef TURBOSPHARTICLES_WITH_CUDA
#include "source/simulation/GPU/backend/distributed_kernels.cuh"
#include "source/simulation/GPU/backend/gpu_backend.h"
#include "source/simulation/GPU/gpu_utils.h"
#endif



#ifdef TURBOSPHARTICLES_WITH_CUDA
namespace
{
	const Dist::AABB globalBounds{ { 0.0f, 0.0f, 0.0f }, { 2.0f, 1.0f, 1.5f } };
	constexpr float haloRadius = 0.05f;

	struct ParticleRoute
	{
		int ownerRank = -1;
		uint32_t N_haloDsts = 0;
	};

	// the host routing decision the device lookup has to reproduce
	ParticleRoute RouteOnHost(const Dist::IDomainDecomp& decomp, const int N_ranks, const glm::vec3& position)
	{
		const int ownerRank = decomp.OwnerRank(position);
		if (ownerRank < 0 || ownerRank >= N_ranks) { return {}; }

		uint32_t N_haloDsts = 0;
		for (const int haloRank : decomp.NeighborRanks(ownerRank))
		{
			if (decomp.HaloExtentAABB(haloRank).Contains(position)) { N_haloDsts++; }
		}
		return { ownerRank, N_haloDsts };
	}

	// random positions around the global domain, positions on every wall and halo face, and non-finite ones
	std::vector<glm::vec3> MakeTestPositions(const Dist::DomainDecompLookupData& data)
	{
		std::mt19937 rng(1234);
		std::uniform_real_distribution<float> unit(-0.2f, 1.2f);
		const glm::vec3 extents = globalBounds.max - globalBounds.min;
		const auto randomPosition = [&]()
		{
			return globalBounds.min + extents * glm::vec3(unit(rng), unit(rng), unit(rng));
		};

		std::vector<glm::vec3> positions;
		for (int i = 0; i < 20000; i++) { positions.push_back(randomPosition()); }

		// exact coordinates on one axis, random on the others
		const auto addOnAxis = [&](const int axis, const float coordinate)
		{
			for (int i = 0; i < 8; i++)
			{
				glm::vec3 position = randomPosition();
				position[axis] = coordinate;
				positions.push_back(position);
			}
		};
		for (const float splitPosition : data.splitPositions) { addOnAxis(data.splitAxis, splitPosition); }
		for (const float splitPosition : data.xSplitPositions) { addOnAxis(0, splitPosition); }
		for (const float splitPosition : data.zSplitPositions) { addOnAxis(2, splitPosition); }
		for (const Dist::DomainDecompLookupOrbNode& node : data.orbNodes)
		{
			if (node.lowerNode >= 0) { addOnAxis(node.splitAxis, node.splitPosition); }
		}
		for (const Dist::AABB& bounds : data.haloExtentAABB_ByRank)
		{
			for (int axis = 0; axis < 3; axis++)
			{
				addOnAxis(axis, bounds.min[axis]);
				addOnAxis(axis, bounds.max[axis]);
			}
		}

		for (int axis = 0; axis < 3; axis++)
		{
			for (const float value : {
				std::numeric_limits<float>::quiet_NaN(),
				std::numeric_limits<float>::infinity(),
				-std::numeric_limits<float>::infinity() })
			{
				glm::vec3 position = randomPosition();
				position[axis] = value;
				positions.push_back(position);
			}
		}
		return positions;
	}

	void ExpectDeviceRoutesMatchHost(const Dist::IDomainDecomp& decomp, const int N_ranks)
	{
		Dist::DomainDecompLookupData data;
		decomp.FillLookupData(data);
		ASSERT_EQ(data.N_ranks, N_ranks);

		const std::vector<glm::vec3> positions = MakeTestPositions(data);
		const uint32_t N = static_cast<uint32_t>(positions.size());
		std::vector<float> xPos(N), yPos(N), zPos(N);
		for (uint32_t i = 0; i < N; i++)
		{
			xPos[i] = positions[i].x;
			yPos[i] = positions[i].y;
			zPos[i] = positions[i].z;
		}

		const cudaStream_t stream = nullptr;
		Sim::DeviceBuffer<float> d_xPos, d_yPos, d_zPos;
		Sim::DeviceBuffer<int> d_ownerRank;
		Sim::DeviceBuffer<uint32_t> d_haloDstCount;
		d_xPos.Resize(N);
		d_yPos.Resize(N);
		d_zPos.Resize(N);
		d_ownerRank.Resize(N);
		d_haloDstCount.Resize(N);
		GPU::Copy_HostToDevice(d_xPos.Data(), xPos.data(), N, stream);
		GPU::Copy_HostToDevice(d_yPos.Data(), yPos.data(), N, stream);
		GPU::Copy_HostToDevice(d_zPos.Data(), zPos.data(), N, stream);

		Sim::DomainDecompLookupDeviceData lookup;
		GPU::Launch_ClassifyOwnedParticleRoutes(
			lookup.Upload(data, stream),
			d_xPos.Data(), d_yPos.Data(), d_zPos.Data(), N, stream,
			d_ownerRank.Data(), d_haloDstCount.Data());

		std::vector<int> ownerRank(N);
		std::vector<uint32_t> haloDstCount(N);
		GPU::Copy_DeviceToHost(ownerRank.data(), d_ownerRank.Data(), N, stream);
		GPU::Copy_DeviceToHost(haloDstCount.data(), d_haloDstCount.Data(), N, stream);
		GPU::StreamSync(stream);

		uint32_t N_mismatches = 0;
		for (uint32_t i = 0; i < N && N_mismatches < 10; i++)
		{
			const ParticleRoute expected = RouteOnHost(decomp, N_ranks, positions[i]);
			const bool matches =
				ownerRank[i] == expected.ownerRank &&
				haloDstCount[i] == expected.N_haloDsts;
			if (!matches)
			{
				N_mismatches++;
				ADD_FAILURE() << "position " << i << " (" << positions[i].x << ", " << positions[i].y << ", "
					<< positions[i].z << "): host owner " << expected.ownerRank << " with "
					<< expected.N_haloDsts << " halo ranks, device owner " << ownerRank[i] << " with "
					<< haloDstCount[i] << " halo ranks";
			}
		}
	}

	// skewed profile, so the repartitioned walls move away from the uniform ones
	void RepartitionSkewed(Dist::IDomainDecomp& decomp, const int N_ranks)
	{
		std::mt19937 rng(5678);
		std::uniform_real_distribution<float> unit(0.0f, 1.0f);
		const glm::vec3 extents = globalBounds.max - globalBounds.min;
		std::vector<float> xPos(50000), yPos(50000), zPos(50000);
		for (uint64_t i = 0; i < xPos.size(); i++)
		{
			const float u = unit(rng), v = unit(rng), w = unit(rng);
			xPos[i] = globalBounds.min.x + extents.x * u * u * u;
			yPos[i] = globalBounds.min.y + extents.y * v;
			zPos[i] = globalBounds.min.z + extents.z * w * w;
		}

		Dist::DomainDecompProfileBinning binning;
		decomp.FillProfileBinning(binning);
		Dist::DomainDecompRepartitionProfile profile;
		Dist::ResetRepartitionProfile(binning, profile);
		Dist::AccumulateRepartitionProfile(
			{ .x = xPos, .y = yPos, .z = zPos }, binning, profile.ownedFluidByUnit, "fluid");

		const std::vector<double> loadByRank(static_cast<uint64_t>(N_ranks), 1.0);
		decomp.Repartition(profile, loadByRank, Base::LoadBalanceWeightModel::MemoryWeighted);
	}

	// device profile bins match the host binning, also next to the bin edges and outside the global domain
	void ExpectDeviceProfileMatchesHost(const Dist::IDomainDecomp& decomp)
	{
		Dist::DomainDecompProfileBinning binning;
		decomp.FillProfileBinning(binning);

		std::mt19937 rng(4321);
		std::uniform_real_distribution<float> unit(-0.2f, 1.2f);
		const glm::vec3 extents = globalBounds.max - globalBounds.min;
		const auto randomPosition = [&]()
		{
			return globalBounds.min + extents * glm::vec3(unit(rng), unit(rng), unit(rng));
		};

		std::vector<glm::vec3> positions;
		for (int i = 0; i < 20000; i++) { positions.push_back(randomPosition()); }

		// coordinates on and next to every bin edge of one axis, random on the others
		for (int axis = 0; axis < 3; axis++)
		{
			const uint32_t binCount = binning.binCountByAxis[axis];
			for (uint32_t bin = 0; bin <= binCount; bin++)
			{
				const float edge = globalBounds.min[axis] +
					extents[axis] * (static_cast<float>(bin) / static_cast<float>(binCount));
				for (const float coordinate : {
					std::nextafter(edge, -std::numeric_limits<float>::infinity()),
					edge,
					std::nextafter(edge, std::numeric_limits<float>::infinity()) })
				{
					glm::vec3 position = randomPosition();
					position[axis] = coordinate;
					positions.push_back(position);
				}
			}
		}

		const uint32_t N = static_cast<uint32_t>(positions.size());
		std::vector<float> xPos(N), yPos(N), zPos(N);
		for (uint32_t i = 0; i < N; i++)
		{
			xPos[i] = positions[i].x;
			yPos[i] = positions[i].y;
			zPos[i] = positions[i].z;
		}

		Dist::DomainDecompRepartitionProfile hostProfile;
		Dist::ResetRepartitionProfile(binning, hostProfile);
		Dist::AccumulateRepartitionProfile(
			{ .x = xPos, .y = yPos, .z = zPos }, binning, hostProfile.ownedFluidByUnit, "fluid");

		const cudaStream_t stream = nullptr;
		const uint64_t N_bins = binning.BinCount();
		Sim::DeviceBuffer<float> d_xPos, d_yPos, d_zPos;
		Sim::DeviceBuffer<uint64_t> d_profile;
		d_xPos.Resize(N);
		d_yPos.Resize(N);
		d_zPos.Resize(N);
		d_profile.Resize(N_bins);
		GPU::Copy_HostToDevice(d_xPos.Data(), xPos.data(), N, stream);
		GPU::Copy_HostToDevice(d_yPos.Data(), yPos.data(), N, stream);
		GPU::Copy_HostToDevice(d_zPos.Data(), zPos.data(), N, stream);
		GPU::MemsetZero(d_profile.Data(), N_bins, stream);
		GPU::Launch_AccumulateRepartitionProfile(
			d_xPos.Data(), d_yPos.Data(), d_zPos.Data(), N, binning, stream, d_profile.Data());

		std::vector<uint64_t> deviceProfile(N_bins);
		GPU::Copy_DeviceToHost(deviceProfile.data(), d_profile.Data(), N_bins, stream);
		GPU::StreamSync(stream);

		EXPECT_EQ(deviceProfile, hostProfile.ownedFluidByUnit);
	}

	struct DomainDecompLookupCase
	{
		Base::DomainDecompMethod method;
		int N_ranks;
	};

	class DomainDecompLookupGpuTests : public testing::TestWithParam<DomainDecompLookupCase>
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
		}
	};

	// device owner and halo decisions match the host decomp, before and after a repartition
	TEST_P(DomainDecompLookupGpuTests, DeviceRoutesMatchHost)
	{
		const DomainDecompLookupCase testCase = GetParam();
		auto decomp = Dist::MakeDomainDecomp(testCase.method);
		decomp->Build({ .globalBounds = globalBounds, .haloRadius = haloRadius, .N_ranks = testCase.N_ranks });
		ExpectDeviceRoutesMatchHost(*decomp, testCase.N_ranks);

		RepartitionSkewed(*decomp, testCase.N_ranks);
		ExpectDeviceRoutesMatchHost(*decomp, testCase.N_ranks);
	}

	// device repartition profile bins match the host binning of the strategy
	TEST_P(DomainDecompLookupGpuTests, DeviceProfileMatchesHost)
	{
		const DomainDecompLookupCase testCase = GetParam();
		auto decomp = Dist::MakeDomainDecomp(testCase.method);
		decomp->Build({ .globalBounds = globalBounds, .haloRadius = haloRadius, .N_ranks = testCase.N_ranks });
		ExpectDeviceProfileMatchesHost(*decomp);
	}

	INSTANTIATE_TEST_SUITE_P(
		AllStrategies,
		DomainDecompLookupGpuTests,
		testing::Values(
			DomainDecompLookupCase{ Base::DomainDecompMethod::AABB_Slabs, 4 },
			DomainDecompLookupCase{ Base::DomainDecompMethod::AABB_Columns, 6 },
			DomainDecompLookupCase{ Base::DomainDecompMethod::AABB_Orb, 5 }));
}
#endif

namespace
{
	const Dist::AABB slabTestBounds{ { 0.0f, 0.0f, 0.0f }, { 2.0f, 1.0f, 1.5f } };

	struct BoxPositions
	{
		std::vector<float> x;
		std::vector<float> y;
		std::vector<float> z;
	};

	// uniformly random positions inside the box
	BoxPositions MakeBoxPositions(const glm::vec3& boxMin, const glm::vec3& boxMax, const uint32_t N, const uint32_t seed)
	{
		std::mt19937 rng(seed);
		std::uniform_real_distribution<float> unit(0.0f, 1.0f);
		BoxPositions positions{ std::vector<float>(N), std::vector<float>(N), std::vector<float>(N) };
		for (uint32_t i = 0; i < N; i++)
		{
			positions.x[i] = boxMin.x + (boxMax.x - boxMin.x) * unit(rng);
			positions.y[i] = boxMin.y + (boxMax.y - boxMin.y) * unit(rng);
			positions.z[i] = boxMin.z + (boxMax.z - boxMin.z) * unit(rng);
		}
		return positions;
	}

	// repartitions four slabs from fluid and boundary positions and returns the new layout
	Dist::DomainDecompLookupData RepartitionSlabs(
		Dist::IDomainDecomp& decomp,
		const BoxPositions& fluid,
		const BoxPositions& boundary,
		const Base::LoadBalanceWeightModel weightModel)
	{
		Dist::DomainDecompProfileBinning binning;
		decomp.FillProfileBinning(binning);
		Dist::DomainDecompRepartitionProfile profile;
		Dist::ResetRepartitionProfile(binning, profile);
		Dist::AccumulateRepartitionProfile(
			{ .x = fluid.x, .y = fluid.y, .z = fluid.z }, binning, profile.ownedFluidByUnit, "fluid");
		Dist::AccumulateRepartitionProfile(
			{ .x = boundary.x, .y = boundary.y, .z = boundary.z }, binning, profile.ownedBoundaryByUnit, "boundary");
		const std::vector<double> loadByRank(4, 1.0);
		decomp.Repartition(profile, loadByRank, weightModel);

		Dist::DomainDecompLookupData data;
		decomp.FillLookupData(data);
		return data;
	}

	// repartitions with uniformly random fluid inside the box and returns the chosen slab axis
	int RepartitionSlabsWithFluidBox(Dist::IDomainDecomp& decomp, const glm::vec3& boxMin, const glm::vec3& boxMax)
	{
		return RepartitionSlabs(
			decomp, MakeBoxPositions(boxMin, boxMax, 20000, 91), {}, Base::LoadBalanceWeightModel::MemoryWeighted).splitAxis;
	}

	// slabs split along the widest fluid axis, and later repartitions switch only when another axis is 1.25x wider
	TEST(SlabDecompTests, ChoosesWidestFluidAxisWithHysteresis)
	{
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Slabs);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 4 });
		EXPECT_EQ(RepartitionSlabsWithFluidBox(*decomp, { 0.0f, 0.0f, 0.0f }, { 2.0f, 0.2f, 0.2f }), 0);
		EXPECT_TRUE(decomp->IsValidForRankCount(4));

		// y is wider than x, but by less than the switch ratio
		EXPECT_EQ(RepartitionSlabsWithFluidBox(*decomp, { 0.0f, 0.0f, 0.0f }, { 0.9f, 1.0f, 0.2f }), 0);

		// y is wider than x by more than the switch ratio
		EXPECT_EQ(RepartitionSlabsWithFluidBox(*decomp, { 0.0f, 0.0f, 0.0f }, { 0.5f, 1.0f, 0.2f }), 1);
		EXPECT_TRUE(decomp->IsValidForRankCount(4));

		// a new build forgets the previous axis, so the first repartition takes the widest axis outright
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 4 });
		EXPECT_EQ(RepartitionSlabsWithFluidBox(*decomp, { 0.0f, 0.0f, 0.0f }, { 0.9f, 1.0f, 0.2f }), 1);
	}

	// thin boundary walls at both x faces of the domain do not widen the weighted spread of the x axis
	TEST(SlabDecompTests, IgnoresThinBoundaryWallsInAxisChoice)
	{
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Slabs);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 4 });

		const BoxPositions fluid = MakeBoxPositions({ 0.0f, 0.0f, 0.0f }, { 0.2f, 0.2f, 1.5f }, 20000, 92);
		BoxPositions walls = MakeBoxPositions({ 0.0f, 0.0f, 0.0f }, { 0.001f, 1.0f, 1.5f }, 100, 93);
		const BoxPositions farWall = MakeBoxPositions({ 1.999f, 0.0f, 0.0f }, { 2.0f, 1.0f, 1.5f }, 100, 94);
		walls.x.insert(walls.x.end(), farWall.x.begin(), farWall.x.end());
		walls.y.insert(walls.y.end(), farWall.y.begin(), farWall.y.end());
		walls.z.insert(walls.z.end(), farWall.z.begin(), farWall.z.end());

		EXPECT_EQ(RepartitionSlabs(*decomp, fluid, walls, Base::LoadBalanceWeightModel::MemoryWeighted).splitAxis, 2);
	}

	// memory weights count the boundary particles into the slab walls far more than compute weights
	TEST(SlabDecompTests, MemoryWeightsCountBoundaryParticles)
	{
		const BoxPositions fluid = MakeBoxPositions({ 0.0f, 0.0f, 0.0f }, { 2.0f, 0.2f, 0.2f }, 20000, 95);
		const BoxPositions boundary = MakeBoxPositions({ 1.5f, 0.0f, 0.0f }, { 2.0f, 0.2f, 0.2f }, 20000, 96);

		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Slabs);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 4 });
		const Dist::DomainDecompLookupData memoryLayout =
			RepartitionSlabs(*decomp, fluid, boundary, Base::LoadBalanceWeightModel::MemoryWeighted);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 4 });
		const Dist::DomainDecompLookupData computeLayout =
			RepartitionSlabs(*decomp, fluid, boundary, Base::LoadBalanceWeightModel::ComputeWeighted);

		// the middle wall splits the weight in half, at x = 1 + weightB / weightF while that stays within [1, 1.5]
		const auto expectedWall = [](const Dist::ParticleTypeWeights& weights)
		{
			return 1.0f + static_cast<float>(weights.weightB) / static_cast<float>(weights.weightF);
		};
		ASSERT_EQ(memoryLayout.splitAxis, 0);
		ASSERT_EQ(computeLayout.splitAxis, 0);
		EXPECT_NEAR(memoryLayout.splitPositions[2], expectedWall(Dist::MEMORY_PARTICLE_WEIGHTS), 0.05f);
		EXPECT_NEAR(computeLayout.splitPositions[2], expectedWall(Dist::COMPUTE_PARTICLE_WEIGHTS), 0.05f);
	}

	// compute time per weighted load relative to the global one, clamped to [1/2, 2]
	TEST(LoadBalanceWeightTests, ComputeTimeCalibratedProfileScale)
	{
		constexpr uint64_t one = Dist::TIME_PROFILE_SCALE_ONE;
		EXPECT_EQ(Dist::ComputeTimeCalibratedProfileScale(25.0, 100.0, 100.0, 400.0), one);
		EXPECT_EQ(Dist::ComputeTimeCalibratedProfileScale(37.5, 100.0, 100.0, 400.0), one * 3 / 2);
		EXPECT_EQ(Dist::ComputeTimeCalibratedProfileScale(18.75, 100.0, 100.0, 400.0), one * 3 / 4);
		EXPECT_EQ(Dist::ComputeTimeCalibratedProfileScale(90.0, 100.0, 100.0, 400.0), one * 2);
		EXPECT_EQ(Dist::ComputeTimeCalibratedProfileScale(10.0, 100.0, 100.0, 400.0), one / 2);
		EXPECT_EQ(Dist::ComputeTimeCalibratedProfileScale(0.0, 100.0, 100.0, 400.0), one);
		EXPECT_EQ(Dist::ComputeTimeCalibratedProfileScale(30.0, 0.0, 100.0, 400.0), one);
	}
}
