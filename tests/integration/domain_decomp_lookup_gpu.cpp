// domain_decomp_lookup_gpu.cpp

// external
#include <algorithm>
#include <array>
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
#include "source/simulation/distributed/particle_routing.h"
#include "source/simulation/distributed/repartition_profile_accumulation.h"
#ifdef TURBOSPHARTICLES_WITH_CUDA
#include "source/simulation/GPU/backend/distributed/dist_kernels.cuh"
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

		// cell regions replace the halo boxes
		if (const Dist::SfcHilbertCells* const sfcCells = decomp.SfcHilbertCellLookup())
		{
			Dist::SfcCellOwnerCache cache;
			std::array<int, Dist::SFC_HILBERT_MAX_NEAR_RANKS> nearRanks{};
			std::array<bool, Dist::SFC_HILBERT_MAX_NEAR_RANKS> isSingleNear{};
			return { ownerRank, Dist::SfcNearRanks(
				*sfcCells, position, ownerRank, sfcCells->grid.storedHaloRadius, cache, nearRanks, isSingleNear) };
		}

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
		const GPU::DomainDecompLookupDevice lookupDevice = lookup.Upload(data, stream);

		// classify as every rank, whose own box skips the owner lookup, whose inner box skips every test
		for (int rank = 0; rank < N_ranks; rank++)
		{
			const Dist::AABB ownedExtentAABB =
				decomp.SfcHilbertCellLookup() ? Dist::AABB{} : decomp.OwnedExtentAABB(rank);
			const Dist::AABB innerExtentAABB = Dist::InnerExtentAABB(decomp, rank);
			GPU::Launch_ClassifyOwnedParticleRoutes(
				lookupDevice,
				d_xPos.Data(), d_yPos.Data(), d_zPos.Data(), N, rank, ownedExtentAABB, innerExtentAABB, stream,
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
					ADD_FAILURE() << "rank " << rank << ", position " << i << " (" << positions[i].x << ", "
						<< positions[i].y << ", " << positions[i].z << "): host owner " << expected.ownerRank
						<< " with " << expected.N_haloDsts << " halo ranks, device owner " << ownerRank[i]
						<< " with " << haloDstCount[i] << " halo ranks";
				}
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
			DomainDecompLookupCase{ Base::DomainDecompMethod::AABB_Orb, 5 },
			DomainDecompLookupCase{ Base::DomainDecompMethod::SFC_Hilbert, 7 }));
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

	// consecutive Hilbert keys are face neighbors, and every cell has its own key
	TEST(SfcHilbertDecompTests, KeysWalkFaceNeighbors)
	{
		constexpr uint32_t keyBits = 3;
		constexpr uint32_t N_axisCells = 1u << keyBits;
		std::vector<std::array<uint32_t, 3>> cell_ByKey(N_axisCells * N_axisCells * N_axisCells, { ~0u, ~0u, ~0u });
		for (uint32_t x = 0; x < N_axisCells; x++)
		{
			for (uint32_t y = 0; y < N_axisCells; y++)
			{
				for (uint32_t z = 0; z < N_axisCells; z++)
				{
					const uint64_t key = Dist::SfcHilbertKey(x, y, z, keyBits);
					ASSERT_LT(key, cell_ByKey.size());
					EXPECT_EQ(cell_ByKey[key][0], ~0u);
					cell_ByKey[key] = { x, y, z };
				}
			}
		}
		for (uint64_t key = 1; key < cell_ByKey.size(); key++)
		{
			int distance = 0;
			for (int axis = 0; axis < 3; axis++)
			{
				distance += std::abs(static_cast<int>(cell_ByKey[key][axis]) - static_cast<int>(cell_ByKey[key - 1][axis]));
			}
			EXPECT_EQ(distance, 1) << "key " << key;
		}
	}

	// repartitions 9 key ranges from a skewed fluid profile and checks the layout against the particles
	TEST(SfcHilbertDecompTests, BalancedRangesWithCompleteSymmetricNeighbors)
	{
		constexpr int N_ranks = 9;
		constexpr float sfcHaloRadius = 0.02f;
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::SFC_Hilbert);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = sfcHaloRadius, .N_ranks = N_ranks });

		BoxPositions fluid = MakeBoxPositions(slabTestBounds.min, slabTestBounds.max, 60000, 17);
		for (float& x : fluid.x)
		{
			x = slabTestBounds.min.x + (x - slabTestBounds.min.x) * (x - slabTestBounds.min.x) / 2.0f;
		}
		Dist::DomainDecompProfileBinning binning;
		decomp->FillProfileBinning(binning);
		Dist::DomainDecompRepartitionProfile profile;
		Dist::ResetRepartitionProfile(binning, profile);
		Dist::AccumulateRepartitionProfile(
			{ .x = fluid.x, .y = fluid.y, .z = fluid.z }, binning, profile.ownedFluidByUnit, "fluid");
		decomp->Repartition(profile, std::vector<double>(N_ranks, 1.0), Base::LoadBalanceWeightModel::MemoryWeighted);
		ASSERT_TRUE(decomp->IsValidForRankCount(N_ranks));

		const Dist::SfcHilbertCells* const cells = decomp->SfcHilbertCellLookup();
		ASSERT_NE(cells, nullptr);
		Dist::SfcCellOwnerCache cache;
		std::vector<uint32_t> N_owned_ByRank(N_ranks, 0);
		for (uint64_t i = 0; i < fluid.x.size(); i++)
		{
			const glm::vec3 position{ fluid.x[i], fluid.y[i], fluid.z[i] };
			const int owner = decomp->OwnerRank(position);
			ASSERT_GE(owner, 0);
			ASSERT_EQ(owner, Dist::SfcOwnerRank(*cells, position, cache));
			N_owned_ByRank[owner]++;

			// the owned extent bounds the particle, and every halo destination is a neighbor of the owner
			EXPECT_TRUE(decomp->OwnedExtentAABB(owner).Expanded(1e-5f).Contains(position));
			std::array<int, Dist::SFC_HILBERT_MAX_NEAR_RANKS> nearRanks{};
			std::array<bool, Dist::SFC_HILBERT_MAX_NEAR_RANKS> isSingleNear{};
			const uint32_t N_near = Dist::SfcNearRanks(
				*cells, position, owner, sfcHaloRadius, cache, nearRanks, isSingleNear);
			const std::vector<int>& neighbors = decomp->NeighborRanks(owner);
			for (uint32_t nearIdx = 0; nearIdx != N_near; nearIdx++)
			{
				EXPECT_NE(std::find(neighbors.begin(), neighbors.end(), nearRanks[nearIdx]), neighbors.end())
					<< "rank " << nearRanks[nearIdx] << " is near a particle of rank " << owner << " but not its neighbor";
				EXPECT_TRUE(Dist::SfcTouchesRank(*cells, position, sfcHaloRadius, nearRanks[nearIdx], cache));
			}
		}

		// cell granularity leaves a small imbalance
		const double meanOwned = static_cast<double>(fluid.x.size()) / N_ranks;
		for (int rank = 0; rank < N_ranks; rank++)
		{
			EXPECT_NEAR(N_owned_ByRank[rank] / meanOwned, 1.0, 0.05) << "rank " << rank;
			for (const int neighbor : decomp->NeighborRanks(rank))
			{
				const std::vector<int>& back = decomp->NeighborRanks(neighbor);
				EXPECT_NE(std::find(back.begin(), back.end(), rank), back.end());
			}
		}
	}

	// four equally weighted cells split evenly between two ranks
	TEST(SfcHilbertDecompTests, CutsAfterTheCellThatCompletesAShare)
	{
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::SFC_Hilbert);
		decomp->Build({
			.globalBounds = Dist::AABB{ { 0.0f, 0.0f, 0.0f }, { 2.0f, 0.5f, 0.5f } }, .haloRadius = 0.25f, .N_ranks = 2 });

		const BoxPositions fluid{
			{ 0.25f, 0.75f, 1.25f, 1.75f }, std::vector<float>(4, 0.25f), std::vector<float>(4, 0.25f) };
		Dist::DomainDecompProfileBinning binning;
		decomp->FillProfileBinning(binning);
		Dist::DomainDecompRepartitionProfile profile;
		Dist::ResetRepartitionProfile(binning, profile);
		Dist::AccumulateRepartitionProfile(
			{ .x = fluid.x, .y = fluid.y, .z = fluid.z }, binning, profile.ownedFluidByUnit, "fluid");
		decomp->Repartition(profile, std::vector<double>(2, 1.0), Base::LoadBalanceWeightModel::MemoryWeighted);

		uint32_t N_ownedByFirstRank = 0;
		for (uint64_t i = 0; i < fluid.x.size(); i++)
		{
			if (decomp->OwnerRank({ fluid.x[i], fluid.y[i], fluid.z[i] }) == 0) { N_ownedByFirstRank++; }
		}
		EXPECT_EQ(N_ownedByFirstRank, 2u);
	}

	// positions on cell faces fall into the profile bin of their ownership cell
	TEST(SfcHilbertDecompTests, ProfileBinsMatchOwnershipCells)
	{
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::SFC_Hilbert);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 4 });
		const Dist::SfcHilbertGrid& grid = decomp->SfcHilbertCellLookup()->grid;
		Dist::DomainDecompProfileBinning binning;
		decomp->FillProfileBinning(binning);

		const std::vector<float> y{ 0.55f }, z{ 0.55f };
		const uint64_t binY = Dist::SfcCellCoordinate(
			y[0], grid.origin.y, grid.cellLengthInv, grid.N_cells_ByAxis[1]) >> binning.cellBlockBits;
		const uint64_t binZ = Dist::SfcCellCoordinate(
			z[0], grid.origin.z, grid.cellLengthInv, grid.N_cells_ByAxis[2]) >> binning.cellBlockBits;
		for (uint32_t face = 0; face <= grid.N_cells_ByAxis[0]; face++)
		{
			const std::vector<float> x{ grid.origin.x + static_cast<float>(face) * grid.cellLength };
			Dist::DomainDecompRepartitionProfile profile;
			Dist::ResetRepartitionProfile(binning, profile);
			Dist::AccumulateRepartitionProfile({ .x = x, .y = y, .z = z }, binning, profile.ownedFluidByUnit, "fluid");

			const uint64_t binX = Dist::SfcCellCoordinate(
				x[0], grid.origin.x, grid.cellLengthInv, grid.N_cells_ByAxis[0]) >> binning.cellBlockBits;
			const uint64_t binIdx = (binX * binning.binCountByAxis[1] + binY) * binning.binCountByAxis[2] + binZ;
			EXPECT_EQ(profile.ownedFluidByUnit[binIdx], 1u) << "face " << face;
		}
	}

	// the region filter accepts exactly the positions whose box touches a cell of the rank
	TEST(SfcHilbertDecompTests, RegionFilterMatchesTouchedCells)
	{
		constexpr int N_ranks = 9;
		constexpr float radius = 0.04f;
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::SFC_Hilbert);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.02f, .N_ranks = N_ranks });
		const Dist::SfcHilbertCells* const cells = decomp->SfcHilbertCellLookup();
		ASSERT_NE(cells, nullptr);

		const BoxPositions positions = MakeBoxPositions(
			slabTestBounds.min - glm::vec3(0.1f), slabTestBounds.max + glm::vec3(0.1f), 20000, 23);
		Dist::SfcCellOwnerCache cache;
		uint32_t N_mismatches = 0;
		uint32_t N_accepted = 0;
		for (int rank = 0; rank < N_ranks; rank++)
		{
			Dist::SfcRegionFilter filter(*cells, rank, radius);
			for (uint64_t i = 0; i < positions.x.size(); i++)
			{
				const glm::vec3 position{ positions.x[i], positions.y[i], positions.z[i] };
				const bool isAccepted = filter.Contains(position);
				if (isAccepted != Dist::SfcTouchesRank(*cells, position, radius, rank, cache)) { N_mismatches++; }
				if (isAccepted) { N_accepted++; }
			}
		}
		EXPECT_EQ(N_mismatches, 0u);
		EXPECT_GT(N_accepted, 0u);
		EXPECT_LT(N_accepted, N_ranks * positions.x.size());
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

	// snapshot with a 100 ns mean step, only the imbalance and the rebalance cost vary
	Dist::LoadBalanceSnapshot CostBenefitSnapshot(const double relativeImbalance, const double rebalanceCostNs)
	{
		return Dist::LoadBalanceSnapshot{
			.relativeImbalance = relativeImbalance,
			.meanComputeTimeNs = 100.0,
			.rebalanceCostNs = rebalanceCostNs
		};
	}

	// steps until the trigger fires on a repeated snapshot, zero when it stays quiet for the step limit
	uint32_t StepsUntilRebalance(
		Dist::CostBenefitTrigger& trigger,
		const Dist::LoadBalanceSnapshot& snapshot,
		const uint32_t N_maxSteps)
	{
		for (uint32_t step = 1; step <= N_maxSteps; step++)
		{
			if (trigger.ShouldRebalance(snapshot)) { return step; }
		}
		return 0;
	}

	// 0.25 imbalance above the threshold loses 25 ns per step, paying for a 500 ns rebalance after 20 steps
	TEST(LoadBalanceTriggerTests, CostBenefitRebalancesOnceLostTimeCoversTheCost)
	{
		Dist::CostBenefitTrigger trigger(0.125, 3, 0);
		EXPECT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.375, 500.0), 100), 20u);
	}

	// one mean step stands in for the cost before the first measured rebalance
	TEST(LoadBalanceTriggerTests, CostBenefitUsesOneMeanStepWithoutMeasuredCost)
	{
		Dist::CostBenefitTrigger trigger(0.125, 3, 0);
		EXPECT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.375, 0.0), 100), 4u);
	}

	// steps without measured compute times never fire, even without a cooldown
	TEST(LoadBalanceTriggerTests, CostBenefitWaitsForMeasuredTimes)
	{
		Dist::CostBenefitTrigger trigger(0.125, 3, 0);
		const Dist::LoadBalanceSnapshot untimedSnapshot{ .relativeImbalance = 0.375 };
		EXPECT_EQ(StepsUntilRebalance(trigger, untimedSnapshot, 100), 0u);
		EXPECT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.375, 0.0), 100), 4u);
	}

	// lost time keeps adding up during the cooldown, the trigger fires on its first step after it
	TEST(LoadBalanceTriggerTests, CostBenefitWaitsForTheCooldown)
	{
		Dist::CostBenefitTrigger trigger(0.125, 0, 30);
		EXPECT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.375, 0.0), 100), 31u);
	}

	// imbalance the new layout keeps becomes the floor, never counting as lost time
	TEST(LoadBalanceTriggerTests, CostBenefitIgnoresImbalanceAtTheFloor)
	{
		Dist::CostBenefitTrigger trigger(0.125, 3, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.375, 500.0), 100), 20u);
		EXPECT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.375, 500.0), 1000), 0u);
	}

	// growth above the floor counts once the floor steps are over
	TEST(LoadBalanceTriggerTests, CostBenefitCountsGrowthAboveTheFloor)
	{
		Dist::CostBenefitTrigger trigger(0.125, 3, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.375, 500.0), 100), 20u);
		ASSERT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.25, 500.0), 3), 0u);
		EXPECT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.5, 500.0), 100), 20u);
	}

	// the floor is the lowest imbalance of the floor steps, a single high step does not raise it
	TEST(LoadBalanceTriggerTests, CostBenefitFloorIsTheLowestImbalance)
	{
		Dist::CostBenefitTrigger trigger(0.125, 3, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.375, 500.0), 100), 20u);
		ASSERT_FALSE(trigger.ShouldRebalance(CostBenefitSnapshot(0.375, 500.0)));
		ASSERT_FALSE(trigger.ShouldRebalance(CostBenefitSnapshot(0.25, 500.0)));
		ASSERT_FALSE(trigger.ShouldRebalance(CostBenefitSnapshot(0.375, 500.0)));
		EXPECT_EQ(StepsUntilRebalance(trigger, CostBenefitSnapshot(0.375, 500.0), 100), 40u);
	}
}
