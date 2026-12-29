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
#include <string>
#include <vector>

// internal
#include "source/simulation/cpu_simd/backend/distributed/orb_level_profile_accumulation.h"
#include "source/simulation/distributed/domain_decomp.h"
#include "source/simulation/distributed/load_balance.h"
#include "source/simulation/distributed/particle_routing.h"
#include "source/simulation/distributed/repartition_profile_accumulation.h"
#ifdef TURBOSPHARTICLES_WITH_CUDA
#include "source/simulation/gpu_cuda/backend/distributed/dist_kernels.cuh"
#include "source/simulation/gpu_cuda/backend/gpu_cuda_backend.h"
#include "source/simulation/gpu_cuda/gpu_utils.h"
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
			{ .x = xPos, .y = yPos, .z = zPos },
			Dist::ParticleWeightsFluid(Dist::MEMORY_PARTICLE_WEIGHTS_CPU, nullptr, nullptr, nullptr),
			binning, profile.ownedWeightByUnitF, "fluid");

		const std::vector<double> loadByRank(static_cast<uint64_t>(N_ranks), 1.0);
		decomp.Repartition(profile, loadByRank);
	}

	// device profile bins match the host binning with neighbor weights, also next to the bin edges and outside the global domain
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

		std::vector<uint16_t> nbrCountF(N), nbrCountR(N);
		for (uint32_t i = 0; i < N; i++)
		{
			nbrCountF[i] = static_cast<uint16_t>(i % 61);
			nbrCountR[i] = static_cast<uint16_t>(i % 7);
		}
		const Dist::ParticleWeightView hostWeights{
			.weight = 150, .weightPerNbrF = 3, .weightPerNbrR = 11,
			.nbrCountF = nbrCountF.data(), .nbrCountR = nbrCountR.data() };

		Dist::DomainDecompRepartitionProfile hostProfile;
		Dist::ResetRepartitionProfile(binning, hostProfile);
		Dist::AccumulateRepartitionProfile(
			{ .x = xPos, .y = yPos, .z = zPos }, hostWeights, binning, hostProfile.ownedWeightByUnitF, "fluid");

		const cudaStream_t stream = nullptr;
		const uint64_t N_bins = binning.BinCount();
		Sim::DeviceBuffer<float> d_xPos, d_yPos, d_zPos;
		Sim::DeviceBuffer<uint16_t> d_nbrCountF, d_nbrCountR;
		Sim::DeviceBuffer<uint64_t> d_profile;
		d_xPos.Resize(N);
		d_yPos.Resize(N);
		d_zPos.Resize(N);
		d_nbrCountF.Resize(N);
		d_nbrCountR.Resize(N);
		d_profile.Resize(N_bins);
		GPU::Copy_HostToDevice(d_xPos.Data(), xPos.data(), N, stream);
		GPU::Copy_HostToDevice(d_yPos.Data(), yPos.data(), N, stream);
		GPU::Copy_HostToDevice(d_zPos.Data(), zPos.data(), N, stream);
		GPU::Copy_HostToDevice(d_nbrCountF.Data(), nbrCountF.data(), N, stream);
		GPU::Copy_HostToDevice(d_nbrCountR.Data(), nbrCountR.data(), N, stream);
		GPU::MemsetZero(d_profile.Data(), N_bins, stream);
		Dist::ParticleWeightView deviceWeights = hostWeights;
		deviceWeights.nbrCountF = d_nbrCountF.Data();
		deviceWeights.nbrCountR = d_nbrCountR.Data();
		GPU::Launch_AccumulateRepartitionProfile(
			d_xPos.Data(), d_yPos.Data(), d_zPos.Data(), N, deviceWeights, binning, stream, d_profile.Data());

		std::vector<uint64_t> deviceProfile(N_bins);
		GPU::Copy_DeviceToHost(deviceProfile.data(), d_profile.Data(), N_bins, stream);
		GPU::StreamSync(stream);

		EXPECT_EQ(deviceProfile, hostProfile.ownedWeightByUnitF);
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

	// device level histograms match the host ones with neighbor weights on every level of a repartition, also at cut planes or bin edges
	TEST(OrbLevelProfileGpuTests, DeviceLevelHistogramsMatchHost)
	{
		int N_devices = 0;
		if (cudaGetDeviceCount(&N_devices) != cudaSuccess || N_devices == 0) { GTEST_SKIP() << "No CUDA device available"; }

		constexpr int N_ranks = 7;
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Orb);
		decomp->Build({ .globalBounds = globalBounds, .haloRadius = haloRadius, .N_ranks = N_ranks });

		std::mt19937 rng(8765);
		std::uniform_real_distribution<float> unit(0.0f, 1.0f);
		const glm::vec3 extents = globalBounds.max - globalBounds.min;
		std::vector<float> xPos(40000), yPos(40000), zPos(40000);
		for (uint64_t i = 0; i < xPos.size(); i++)
		{
			const float u = unit(rng), v = unit(rng), w = unit(rng);
			xPos[i] = globalBounds.min.x + extents.x * u * u;
			yPos[i] = globalBounds.min.y + extents.y * v;
			zPos[i] = globalBounds.min.z + extents.z * w * w * w;
		}

		const cudaStream_t stream = nullptr;
		uint32_t N_levels = 0;
		const bool repartitioned = decomp->RepartitionByLevels(
			[&](const Dist::OrbLevelProfileQuery& query, std::vector<uint64_t>& weightBySlotAxisBin)
		{
			N_levels++;

			// positions at the cuts above the level, at the bin edges of every slot axis, random on the other axes
			std::vector<float> x = xPos, y = yPos, z = zPos;
			const auto addOnAxis = [&](const uint32_t axis, const float coordinate)
			{
				for (const float c : {
					std::nextafter(coordinate, -std::numeric_limits<float>::infinity()),
					coordinate,
					std::nextafter(coordinate, std::numeric_limits<float>::infinity()) })
				{
					const uint64_t src = x.size() % xPos.size();
					float position[3] = { xPos[src], yPos[src], zPos[src] };
					position[axis] = c;
					x.push_back(position[0]);
					y.push_back(position[1]);
					z.push_back(position[2]);
				}
			};
			for (uint64_t nodeIdx = 0; nodeIdx < query.nodes.size(); nodeIdx++)
			{
				const Dist::DomainDecompLookupOrbNode& node = query.nodes[nodeIdx];
				if (query.depth_ByNode[nodeIdx] < query.level && node.lowerNode >= 0)
				{
					addOnAxis(static_cast<uint32_t>(node.splitAxis), node.splitPosition);
				}
			}
			for (uint32_t slotAxis = 0; slotAxis < 3 * query.N_slots; slotAxis++)
			{
				for (uint32_t bin = 0; bin <= query.N_binsPerAxis; bin++)
				{
					addOnAxis(slotAxis % 3,
						query.binMin_BySlotAxis[slotAxis] + static_cast<float>(bin) / query.binWidthInv_BySlotAxis[slotAxis]);
				}
			}

			const uint32_t N = static_cast<uint32_t>(x.size());
			std::vector<uint16_t> nbrCountF(N), nbrCountB(N);
			for (uint32_t i = 0; i < N; i++)
			{
				nbrCountF[i] = static_cast<uint16_t>(i % 53);
				nbrCountB[i] = static_cast<uint16_t>(i % 5);
			}
			const Dist::ParticleWeightView hostWeights{
				.weight = 100, .weightPerNbrF = 2, .weightPerNbrB = 7,
				.nbrCountF = nbrCountF.data(), .nbrCountB = nbrCountB.data() };

			std::vector<uint64_t> hostBins(weightBySlotAxisBin.size(), 0);
			Dist::AccumulateOrbLevelProfile(query, x, y, z, hostWeights, hostBins, "fluid");

			const uint64_t N_bins = hostBins.size();
			Sim::DeviceBuffer<float> d_xPos, d_yPos, d_zPos, d_binMin, d_binWidthInv;
			Sim::DeviceBuffer<uint16_t> d_nbrCountF, d_nbrCountB;
			Sim::DeviceBuffer<Dist::DomainDecompLookupOrbNode> d_nodes;
			Sim::DeviceBuffer<uint8_t> d_depth;
			Sim::DeviceBuffer<int32_t> d_slot;
			Sim::DeviceBuffer<uint64_t> d_bins;
			d_xPos.Resize(N);
			d_yPos.Resize(N);
			d_zPos.Resize(N);
			d_binMin.Resize(query.binMin_BySlotAxis.size());
			d_binWidthInv.Resize(query.binWidthInv_BySlotAxis.size());
			d_nodes.Resize(query.nodes.size());
			d_depth.Resize(query.depth_ByNode.size());
			d_slot.Resize(query.slot_ByNode.size());
			d_bins.Resize(N_bins);
			d_nbrCountF.Resize(N);
			d_nbrCountB.Resize(N);
			GPU::Copy_HostToDevice(d_nbrCountF.Data(), nbrCountF.data(), N, stream);
			GPU::Copy_HostToDevice(d_nbrCountB.Data(), nbrCountB.data(), N, stream);
			GPU::Copy_HostToDevice(d_xPos.Data(), x.data(), N, stream);
			GPU::Copy_HostToDevice(d_yPos.Data(), y.data(), N, stream);
			GPU::Copy_HostToDevice(d_zPos.Data(), z.data(), N, stream);
			GPU::Copy_HostToDevice(d_binMin.Data(), query.binMin_BySlotAxis.data(), query.binMin_BySlotAxis.size(), stream);
			GPU::Copy_HostToDevice(
				d_binWidthInv.Data(), query.binWidthInv_BySlotAxis.data(), query.binWidthInv_BySlotAxis.size(), stream);
			GPU::Copy_HostToDevice(d_nodes.Data(), query.nodes.data(), query.nodes.size(), stream);
			GPU::Copy_HostToDevice(d_depth.Data(), query.depth_ByNode.data(), query.depth_ByNode.size(), stream);
			GPU::Copy_HostToDevice(d_slot.Data(), query.slot_ByNode.data(), query.slot_ByNode.size(), stream);
			GPU::MemsetZero(d_bins.Data(), N_bins, stream);
			Dist::ParticleWeightView deviceWeights = hostWeights;
			deviceWeights.nbrCountF = d_nbrCountF.Data();
			deviceWeights.nbrCountB = d_nbrCountB.Data();
			GPU::Launch_AccumulateOrbLevelProfile(
				d_xPos.Data(), d_yPos.Data(), d_zPos.Data(), N,
				d_nodes.Data(), d_depth.Data(), query.level, d_slot.Data(),
				d_binMin.Data(), d_binWidthInv.Data(), query.N_binsPerAxis,
				deviceWeights, stream, d_bins.Data());

			std::vector<uint64_t> deviceBins(N_bins);
			GPU::Copy_DeviceToHost(deviceBins.data(), d_bins.Data(), N_bins, stream);
			GPU::StreamSync(stream);
			EXPECT_EQ(deviceBins, hostBins) << "level " << query.level;
			weightBySlotAxisBin = hostBins;
		}, {}, {}, {});
		EXPECT_TRUE(repartitioned);
		EXPECT_EQ(N_levels, 3u);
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
		const Dist::ParticleTypeWeights& weights)
	{
		Dist::DomainDecompProfileBinning binning;
		decomp.FillProfileBinning(binning);
		Dist::DomainDecompRepartitionProfile profile;
		Dist::ResetRepartitionProfile(binning, profile);
		Dist::AccumulateRepartitionProfile(
			{ .x = fluid.x, .y = fluid.y, .z = fluid.z }, Dist::ParticleWeightsFluid(weights, nullptr, nullptr, nullptr),
			binning, profile.ownedWeightByUnitF, "fluid");
		Dist::AccumulateRepartitionProfile(
			{ .x = boundary.x, .y = boundary.y, .z = boundary.z }, Dist::ParticleWeightsBoundary(weights),
			binning, profile.ownedWeightByUnitB, "boundary");
		const std::vector<double> loadByRank(4, 1.0);
		decomp.Repartition(profile, loadByRank);

		Dist::DomainDecompLookupData data;
		decomp.FillLookupData(data);
		return data;
	}

	// repartitions with uniformly random fluid inside the box and returns the chosen slab axis
	int RepartitionSlabsWithFluidBox(Dist::IDomainDecomp& decomp, const glm::vec3& boxMin, const glm::vec3& boxMax)
	{
		return RepartitionSlabs(
			decomp, MakeBoxPositions(boxMin, boxMax, 20000, 91), {}, Dist::MEMORY_PARTICLE_WEIGHTS_CPU).splitAxis;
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
			{ .x = fluid.x, .y = fluid.y, .z = fluid.z },
			Dist::ParticleWeightsFluid(Dist::MEMORY_PARTICLE_WEIGHTS_CPU, nullptr, nullptr, nullptr),
			binning, profile.ownedWeightByUnitF, "fluid");
		decomp->Repartition(profile, std::vector<double>(N_ranks, 1.0));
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
			{ .x = fluid.x, .y = fluid.y, .z = fluid.z },
			Dist::ParticleWeightsFluid(Dist::MEMORY_PARTICLE_WEIGHTS_CPU, nullptr, nullptr, nullptr),
			binning, profile.ownedWeightByUnitF, "fluid");
		decomp->Repartition(profile, std::vector<double>(2, 1.0));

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
			Dist::AccumulateRepartitionProfile(
				{ .x = x, .y = y, .z = z }, Dist::ParticleWeightView{ .weight = 1 }, binning, profile.ownedWeightByUnitF, "fluid");

			const uint64_t binX = Dist::SfcCellCoordinate(
				x[0], grid.origin.x, grid.cellLengthInv, grid.N_cells_ByAxis[0]) >> binning.cellBlockBits;
			const uint64_t binIdx = (binX * binning.binCountByAxis[1] + binY) * binning.binCountByAxis[2] + binZ;
			EXPECT_EQ(profile.ownedWeightByUnitF[binIdx], 1u) << "face " << face;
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

		EXPECT_EQ(RepartitionSlabs(*decomp, fluid, walls, Dist::MEMORY_PARTICLE_WEIGHTS_CPU).splitAxis, 2);
	}

	// memory weights count the boundary particles into the slab walls far more than compute weights
	TEST(SlabDecompTests, MemoryWeightsCountBoundaryParticles)
	{
		const BoxPositions fluid = MakeBoxPositions({ 0.0f, 0.0f, 0.0f }, { 2.0f, 0.2f, 0.2f }, 20000, 95);
		const BoxPositions boundary = MakeBoxPositions({ 1.5f, 0.0f, 0.0f }, { 2.0f, 0.2f, 0.2f }, 20000, 96);

		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Slabs);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 4 });
		const Dist::DomainDecompLookupData memoryLayout =
			RepartitionSlabs(*decomp, fluid, boundary, Dist::MEMORY_PARTICLE_WEIGHTS_CPU);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 4 });
		const Dist::DomainDecompLookupData computeLayout =
			RepartitionSlabs(*decomp, fluid, boundary, Dist::COMPUTE_PARTICLE_WEIGHTS_CPU);

		// the middle wall splits the weight in half, at x = 1 + weightB / weightF while that stays within [1, 1.5]
		const auto expectedWall = [](const Dist::ParticleTypeWeights& weights)
		{
			return 1.0f + static_cast<float>(weights.weightB) / static_cast<float>(weights.weightF);
		};
		ASSERT_EQ(memoryLayout.splitAxis, 0);
		ASSERT_EQ(computeLayout.splitAxis, 0);
		EXPECT_NEAR(memoryLayout.splitPositions[2], expectedWall(Dist::MEMORY_PARTICLE_WEIGHTS_CPU), 0.05f);
		EXPECT_NEAR(computeLayout.splitPositions[2], expectedWall(Dist::COMPUTE_PARTICLE_WEIGHTS_CPU), 0.05f);
	}

	// the ORB repartition from the global profile grid or from per-node histograms one tree level at a time
	enum class OrbRepartitionPath { Profile, Levels };

	// repartitions the ORB boxes from fluid plus boundary positions with memory weights, then returns the new layout
	Dist::DomainDecompLookupData RepartitionOrb(
		Dist::IDomainDecomp& decomp,
		const int N_ranks,
		const BoxPositions& fluid,
		const BoxPositions& boundary,
		const OrbRepartitionPath path)
	{
		if (path == OrbRepartitionPath::Profile)
		{
			Dist::DomainDecompProfileBinning binning;
			decomp.FillProfileBinning(binning);
			Dist::DomainDecompRepartitionProfile profile;
			Dist::ResetRepartitionProfile(binning, profile);
			Dist::AccumulateRepartitionProfile(
				{ .x = fluid.x, .y = fluid.y, .z = fluid.z },
				Dist::ParticleWeightsFluid(Dist::MEMORY_PARTICLE_WEIGHTS_CPU, nullptr, nullptr, nullptr),
				binning, profile.ownedWeightByUnitF, "fluid");
			Dist::AccumulateRepartitionProfile(
				{ .x = boundary.x, .y = boundary.y, .z = boundary.z },
				Dist::ParticleWeightsBoundary(Dist::MEMORY_PARTICLE_WEIGHTS_CPU),
				binning, profile.ownedWeightByUnitB, "boundary");
			decomp.Repartition(profile, std::vector<double>(static_cast<uint64_t>(N_ranks), 1.0));
		}
		else
		{
			const bool repartitioned = decomp.RepartitionByLevels(
				[&](const Dist::OrbLevelProfileQuery& query, std::vector<uint64_t>& weightBySlotAxisBin)
			{
				Dist::AccumulateOrbLevelProfile(
					query, fluid.x, fluid.y, fluid.z,
					Dist::ParticleWeightsFluid(Dist::MEMORY_PARTICLE_WEIGHTS_CPU, nullptr, nullptr, nullptr),
					weightBySlotAxisBin, "fluid");
				Dist::AccumulateOrbLevelProfile(
					query, boundary.x, boundary.y, boundary.z,
					Dist::ParticleWeightsBoundary(Dist::MEMORY_PARTICLE_WEIGHTS_CPU),
					weightBySlotAxisBin, "boundary");
			}, {}, {}, {});
			EXPECT_TRUE(repartitioned);
		}

		Dist::DomainDecompLookupData data;
		decomp.FillLookupData(data);
		return data;
	}

	// checks every particle against its owner box plus the halo boxes holding it, then returns the largest owned count over the mean
	double ExpectCompleteOrbLayout(const Dist::IDomainDecomp& decomp, const int N_ranks, const BoxPositions& fluid)
	{
		std::vector<uint32_t> N_owned_ByRank(static_cast<uint64_t>(N_ranks), 0);
		uint32_t N_outsideOwnedBox = 0;
		uint32_t N_missingNeighbors = 0;
		for (uint64_t i = 0; i < fluid.x.size(); i++)
		{
			const glm::vec3 position{ fluid.x[i], fluid.y[i], fluid.z[i] };
			const int owner = decomp.OwnerRank(position);
			if (owner < 0 || owner >= N_ranks) { ADD_FAILURE() << "no owner for particle " << i; continue; }
			N_owned_ByRank[owner]++;
			if (!decomp.OwnedExtentAABB(owner).Contains(position)) { N_outsideOwnedBox++; }

			// every rank whose halo box holds the particle has to be a neighbor of its owner
			const std::vector<int>& neighbors = decomp.NeighborRanks(owner);
			for (int rank = 0; rank < N_ranks; rank++)
			{
				if (rank != owner && decomp.HaloExtentAABB(rank).Contains(position) &&
					std::find(neighbors.begin(), neighbors.end(), rank) == neighbors.end())
				{
					N_missingNeighbors++;
				}
			}
		}
		EXPECT_EQ(N_outsideOwnedBox, 0u);
		EXPECT_EQ(N_missingNeighbors, 0u);

		for (int rank = 0; rank < N_ranks; rank++)
		{
			for (const int neighbor : decomp.NeighborRanks(rank))
			{
				const std::vector<int>& back = decomp.NeighborRanks(neighbor);
				EXPECT_NE(std::find(back.begin(), back.end(), rank), back.end()) << "rank " << rank << " neighbor " << neighbor;
			}
		}

		const double meanOwned = static_cast<double>(fluid.x.size()) / N_ranks;
		return *std::max_element(N_owned_ByRank.begin(), N_owned_ByRank.end()) / meanOwned;
	}

	class OrbDecompTests : public testing::TestWithParam<OrbRepartitionPath> {};

	// repartitions 12 boxes from a fluid profile denser toward the low x face, then checks the layout against the particles
	TEST_P(OrbDecompTests, BalancesSkewedFluidWithCompleteHalos)
	{
		constexpr int N_ranks = 12;
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Orb);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = N_ranks });

		BoxPositions fluid = MakeBoxPositions(slabTestBounds.min, slabTestBounds.max, 60000, 31);
		for (float& x : fluid.x) { x = x * x / 2.0f; }
		RepartitionOrb(*decomp, N_ranks, fluid, {}, GetParam());
		ASSERT_TRUE(decomp->IsValidForRankCount(N_ranks));
		EXPECT_LT(ExpectCompleteOrbLayout(*decomp, N_ranks, fluid), 1.03);
	}

	// uniform fluid over 96 boxes, whose cuts fall inside the global profile bins instead of on their edges
	TEST_P(OrbDecompTests, BalancesUniformFluidAtUnalignedCuts)
	{
		constexpr int N_ranks = 96;
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Orb);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = N_ranks });

		const BoxPositions fluid = MakeBoxPositions(slabTestBounds.min, slabTestBounds.max, 192000, 32);
		RepartitionOrb(*decomp, N_ranks, fluid, {}, GetParam());
		ASSERT_TRUE(decomp->IsValidForRankCount(N_ranks));
		EXPECT_LT(ExpectCompleteOrbLayout(*decomp, N_ranks, fluid), 1.03);
	}

	// the cut takes the axis with the least halo weight, a later repartition switches only when another axis is 1.25x cheaper
	TEST_P(OrbDecompTests, ChoosesCheapestCutAxisWithHysteresis)
	{
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Orb);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 2 });
		const auto rootAxisWithFluidBox = [&](const glm::vec3& boxMax)
		{
			const BoxPositions fluid = MakeBoxPositions({ 0.0f, 0.0f, 0.0f }, boxMax, 20000, 33);
			return RepartitionOrb(*decomp, 2, fluid, {}, GetParam()).orbNodes.front().splitAxis;
		};

		// a cut across x meets the smallest fluid cross section
		EXPECT_EQ(rootAxisWithFluidBox({ 2.0f, 0.2f, 0.2f }), 0);

		// a cut across y meets a smaller cross section than across x, by less than the switch ratio
		EXPECT_EQ(rootAxisWithFluidBox({ 0.9f, 1.0f, 0.2f }), 0);

		// a cut across y meets half the cross section of a cut across x
		EXPECT_EQ(rootAxisWithFluidBox({ 0.5f, 1.0f, 0.2f }), 1);
		EXPECT_TRUE(decomp->IsValidForRankCount(2));
	}

	// a profile without weight keeps the current layout
	TEST_P(OrbDecompTests, KeepsLayoutWithoutWeight)
	{
		auto decomp = Dist::MakeDomainDecomp(Base::DomainDecompMethod::AABB_Orb);
		decomp->Build({ .globalBounds = slabTestBounds, .haloRadius = 0.05f, .N_ranks = 5 });
		Dist::DomainDecompLookupData before;
		decomp->FillLookupData(before);

		const Dist::DomainDecompLookupData after = RepartitionOrb(*decomp, 5, {}, {}, GetParam());
		ASSERT_EQ(after.orbNodes.size(), before.orbNodes.size());
		for (uint64_t nodeIdx = 0; nodeIdx < before.orbNodes.size(); nodeIdx++)
		{
			SCOPED_TRACE(nodeIdx);
			EXPECT_EQ(after.orbNodes[nodeIdx].splitAxis, before.orbNodes[nodeIdx].splitAxis);
			EXPECT_EQ(after.orbNodes[nodeIdx].splitPosition, before.orbNodes[nodeIdx].splitPosition);
		}
	}

	INSTANTIATE_TEST_SUITE_P(
		BothPaths,
		OrbDecompTests,
		testing::Values(OrbRepartitionPath::Profile, OrbRepartitionPath::Levels),
		[](const testing::TestParamInfo<OrbRepartitionPath>& info)
		{
			return std::string(info.param == OrbRepartitionPath::Profile ? "Profile" : "Levels");
		});

	// snapshot with a 100 ns mean step, only the imbalance and the rebalance cost vary
	Dist::LoadBalanceSnapshot TimedSnapshot(const double relativeImbalance, const double rebalanceCostNs)
	{
		return Dist::LoadBalanceSnapshot{
			.relativeImbalance = relativeImbalance,
			.meanWorkTimeNs = 100.0,
			.rebalanceCostNs = rebalanceCostNs
		};
	}

	// steps until the trigger fires on a repeated snapshot, zero when it stays quiet for the step limit
	uint32_t StepsUntilRebalance(
		Dist::IRebalanceTrigger& trigger,
		const Dist::LoadBalanceSnapshot& snapshot,
		const uint32_t N_maxSteps)
	{
		for (uint32_t step = 1; step <= N_maxSteps; step++)
		{
			if (trigger.ShouldRebalance(snapshot)) { return step; }
		}
		return 0;
	}

	// the median of the latest three steps exceeds the threshold one step after the imbalance does
	TEST(LoadBalanceTriggerTests, ImbalanceFiresOnceTheMedianGrowthExceedsTheThreshold)
	{
		Dist::ImbalanceTrigger trigger(0.125, 0, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.1, 0.0), 100), 0u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.15, 0.0), 100), 2u);
	}

	// the first median after a rebalance sets the baseline the growth is measured from
	TEST(LoadBalanceTriggerTests, ImbalanceMeasuresGrowthFromTheFirstMedianAfterARebalance)
	{
		Dist::ImbalanceTrigger trigger(0.125, 0, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 3u);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 1000), 0u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.5, 0.0), 100), 2u);
	}

	// an outlier first step after a rebalance does not reach the baseline median
	TEST(LoadBalanceTriggerTests, ImbalanceBaselineIgnoresAnOutlierFirstStep)
	{
		Dist::ImbalanceTrigger trigger(0.125, 0, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 3u);
		ASSERT_FALSE(trigger.ShouldRebalance(TimedSnapshot(1.0, 0.0)));
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 1000), 0u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.5, 0.0), 100), 2u);
	}

	// steps with an unknown imbalance leave the growth alone, while the force steps still count them
	TEST(LoadBalanceTriggerTests, ImbalanceSkipsStepsWithAnUnknownImbalance)
	{
		Dist::LoadBalanceSnapshot unknownSnapshot = TimedSnapshot(1.0, 0.0);
		unknownSnapshot.isImbalanceKnown = false;
		Dist::ImbalanceTrigger trigger(0.125, 0, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, unknownSnapshot, 100), 0u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 3u);
		Dist::ImbalanceTrigger forcedTrigger(0.125, 0, 10);
		EXPECT_EQ(StepsUntilRebalance(forcedTrigger, unknownSnapshot, 100), 10u);
	}

	// growth above the threshold fires on the first step after the cooldown
	TEST(LoadBalanceTriggerTests, ImbalanceWaitsForTheCooldown)
	{
		Dist::ImbalanceTrigger trigger(0.125, 30, 0);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 31u);
	}

	// a single step far above the threshold never reaches the median
	TEST(LoadBalanceTriggerTests, ImbalanceIgnoresASingleOutlierStep)
	{
		Dist::ImbalanceTrigger trigger(0.125, 0, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.0, 0.0), 3), 0u);
		ASSERT_FALSE(trigger.ShouldRebalance(TimedSnapshot(1.0, 0.0)));
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.0, 0.0), 100), 0u);
	}

	// 0.25 growth over the zero baseline loses 25 ns per step from the third step on, paying for a 500 ns rebalance after 20 of them
	TEST(LoadBalanceTriggerTests, CostBenefitRebalancesOnceLostTimeCoversTheCost)
	{
		Dist::CostBenefitTrigger trigger(0, 0);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 100), 22u);
	}

	// one mean step stands in for the cost before the first measured rebalance
	TEST(LoadBalanceTriggerTests, CostBenefitUsesOneMeanStepWithoutMeasuredCost)
	{
		Dist::CostBenefitTrigger trigger(0, 0);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 6u);
	}

	// steps without measured work times never fire, even without a cooldown
	TEST(LoadBalanceTriggerTests, CostBenefitWaitsForMeasuredTimes)
	{
		Dist::CostBenefitTrigger trigger(0, 0);
		const Dist::LoadBalanceSnapshot untimedSnapshot{ .relativeImbalance = 0.25 };
		EXPECT_EQ(StepsUntilRebalance(trigger, untimedSnapshot, 100), 0u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 4u);
	}

	// lost time keeps adding up during the cooldown, the trigger fires on its first step after it
	TEST(LoadBalanceTriggerTests, CostBenefitWaitsForTheCooldown)
	{
		Dist::CostBenefitTrigger trigger(30, 0);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 31u);
	}

	// imbalance the new layout keeps becomes the baseline, never counting as lost time
	TEST(LoadBalanceTriggerTests, CostBenefitIgnoresImbalanceAtTheBaseline)
	{
		Dist::CostBenefitTrigger trigger(0, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 100), 22u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 1000), 0u);
	}

	// growth above the baseline of the first median after a rebalance counts once the median sees it
	TEST(LoadBalanceTriggerTests, CostBenefitCountsGrowthAboveTheBaseline)
	{
		Dist::CostBenefitTrigger trigger(0, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 100), 22u);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 3), 0u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.5, 500.0), 100), 21u);
	}

	// imbalance growing with the squared step fires at step 22 by the cycle average, the lost time alone covers the cost at step 26
	TEST(LoadBalanceTriggerTests, CostBenefitFiresEarlierOnAcceleratingGrowth)
	{
		Dist::CostBenefitTrigger trigger(0, 0);
		uint32_t rebalanceStep = 0;
		for (uint32_t step = 1; step <= 100 && rebalanceStep == 0; step++)
		{
			const double relativeImbalance = 0.001 * static_cast<double>(step) * static_cast<double>(step);
			if (trigger.ShouldRebalance(TimedSnapshot(relativeImbalance, 500.0))) { rebalanceStep = step; }
		}
		EXPECT_EQ(rebalanceStep, 22u);
	}

	// the force steps without a rebalance force one, counted from the last rebalance of either kind
	TEST(LoadBalanceTriggerTests, ImbalanceForcesARebalanceAfterTheForceSteps)
	{
		Dist::ImbalanceTrigger trigger(0.125, 0, 50);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 3u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 50u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 0.0), 100), 50u);
	}

	// the force steps cover steps without measured work times, which never fire on their own
	TEST(LoadBalanceTriggerTests, CostBenefitForcesARebalanceWithoutMeasuredTimes)
	{
		Dist::CostBenefitTrigger trigger(0, 40);
		const Dist::LoadBalanceSnapshot untimedSnapshot{ .relativeImbalance = 0.25 };
		EXPECT_EQ(StepsUntilRebalance(trigger, untimedSnapshot, 100), 40u);
	}

	// a rebalance on lost time restarts the force steps
	TEST(LoadBalanceTriggerTests, CostBenefitRestartsTheForceStepsOnARebalance)
	{
		Dist::CostBenefitTrigger trigger(0, 100);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 100), 22u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 1000), 100u);
	}

	// zero-mean jitter around the baseline cancels in the lost time
	TEST(LoadBalanceTriggerTests, CostBenefitCancelsJitterAroundTheBaseline)
	{
		Dist::CostBenefitTrigger trigger(0, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 100), 22u);
		ASSERT_FALSE(trigger.ShouldRebalance(TimedSnapshot(0.25, 500.0)));
		bool rebalanced = false;
		for (uint32_t step = 1; step <= 1000 && !rebalanced; step++)
		{
			rebalanced = trigger.ShouldRebalance(TimedSnapshot(step % 2 == 0 ? 0.28125 : 0.21875, 500.0));
		}
		EXPECT_FALSE(rebalanced);
	}

	// steps below the baseline build no credit against later growth
	TEST(LoadBalanceTriggerTests, CostBenefitBuildsNoCreditBelowTheBaseline)
	{
		Dist::CostBenefitTrigger trigger(0, 0);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 100), 22u);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.25, 500.0), 3), 0u);
		ASSERT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.125, 500.0), 50), 0u);
		EXPECT_EQ(StepsUntilRebalance(trigger, TimedSnapshot(0.5, 500.0), 100), 21u);
	}

	// force steps must exceed the cooldown steps unless forcing is off
	TEST(LoadBalanceTriggerTests, ForceStepsMustExceedTheCooldown)
	{
		EXPECT_ANY_THROW(Dist::ImbalanceTrigger(0.05, 5, 5));
		EXPECT_ANY_THROW(Dist::CostBenefitTrigger(5, 1));
		EXPECT_NO_THROW(Dist::ImbalanceTrigger(0.05, 5, 6));
		EXPECT_NO_THROW(Dist::CostBenefitTrigger(5, 0));
	}
}
