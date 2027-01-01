// sph_density.cpp

// external
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <memory>
#include <numbers>
#include <optional>
#include <span>
#include <tbb/partitioner.h>
#include <vector>

// internal
#include "chunk_neighbors.h"
#include "source/simulation/cpu_simd/backend/sph_solver.h"
#include "source/simulation/core/solver_constants.h"



namespace
{
	struct DensityParticles
	{
		std::vector<float> xPos, yPos, zPos;
		std::vector<float> psi;
	};

	// populations and neighbor categories follow fluid, boundary, rigid order
	using DensityScene = std::array<DensityParticles, 3>;
	using DensityNeighbors = std::array<Tests::NeighborRows, 3>;
	constexpr float untouchedDensity = -12345.0f;
	using NeighborLists = Sim::NeighborLists_ChunkedDict_CPU_SIMD;

	DensityParticles MakeParticles(const std::vector<glm::vec3>& positions, const std::vector<float>& psi = {})
	{
		DensityParticles particles;
		for (const auto& position : positions)
		{
			particles.xPos.push_back(position.x);
			particles.yPos.push_back(position.y);
			particles.zPos.push_back(position.z);
		}
		particles.psi = psi;
		return particles;
	}

	DensityNeighbors MakeNeighbors(const uint32_t N_F)
	{
		DensityNeighbors neighbors;
		for (auto& category : neighbors) { category.resize(N_F); }
		return neighbors;
	}

	DensityScene MakeMixedScene(const uint32_t N_F)
	{
		std::vector<glm::vec3> fluid;
		for (uint32_t i = 0; i < N_F; i++)
		{
			fluid.push_back({ 0.25f * (i % 7) - 0.5f, 0.125f * (i % 3), 0.2f * (i % 5) });
		}
		return { MakeParticles(fluid),
			MakeParticles({ { 0.0f, 0.0f, 0.0f }, { 0.5f, -0.25f, 0.75f },
				{ -0.25f, 0.5f, 0.0f }, { 1.0f, 0.0f, -0.5f }, { 0.0f, -0.5f, 0.25f } },
				{ 2.0f, 0.0f, 5.0f, 7.0f, 11.0f }),
			MakeParticles({ { 0.0f, 0.0f, 0.0f }, { -0.5f, 0.25f, 0.0f },
				{ 0.5f, 1.0f, 0.25f }, { 0.0f, -0.25f, 1.0f } }, { 13.0f, 17.0f, 0.0f, 23.0f }) };
	}

	// neighbors of each fluid particle by distance, itself included like in the neighbor search
	DensityNeighbors MakeSupportNeighbors(const DensityScene& scene, const float kernelRadiusSqu)
	{
		auto neighbors = MakeNeighbors(static_cast<uint32_t>(scene[0].xPos.size()));
		for (uint32_t category = 0; category < neighbors.size(); category++)
		{
			for (uint32_t i = 0; i < scene[0].xPos.size(); i++)
			{
				for (uint32_t j = 0; j < scene[category].xPos.size(); j++)
				{
					const float dx = scene[0].xPos[i] - scene[category].xPos[j];
					const float dy = scene[0].yPos[i] - scene[category].yPos[j];
					const float dz = scene[0].zPos[i] - scene[category].zPos[j];
					if (dx * dx + dy * dy + dz * dz <= kernelRadiusSqu) { neighbors[category][i].push_back(j); }
				}
			}
		}
		return neighbors;
	}

	// independent piecewise polynomial in double precision, without production kernels or list decoding
	std::vector<double> ReferenceDensity(const DensityScene& scene, const DensityNeighbors& neighbors,
		const double particleSizeF = 1.0, const double massF = 2.0)
	{
		const double normalization = 1.0 / (std::numbers::pi_v<double>
			* particleSizeF * particleSizeF * particleSizeF);
		std::vector<double> density(scene[0].xPos.size(), 0.0);
		for (uint32_t i = 0; i < density.size(); i++)
		{
			for (uint32_t category = 0; category < neighbors.size(); category++)
			{
				const auto& target = scene[category];
				for (const uint32_t j : neighbors[category][i])
				{
					const double dx = static_cast<double>(scene[0].xPos[i]) - target.xPos[j];
					const double dy = static_cast<double>(scene[0].yPos[i]) - target.yPos[j];
					const double dz = static_cast<double>(scene[0].zPos[i]) - target.zPos[j];
					const double q = std::sqrt(dx * dx + dy * dy + dz * dz) / particleSizeF;
					if (q >= 2.0) { continue; }
					const double shape = q < 1.0
						? 1.0 - 1.5 * q * q + 0.75 * q * q * q
						: 0.25 * std::pow(2.0 - q, 3);
					const double weight = category == 0 ? massF : target.psi[j];
					density[i] += weight * normalization * shape;
				}
			}
		}
		return density;
	}

	void ExpectDensityNear(const std::vector<float>& actual, const std::vector<double>& expected)
	{
		ASSERT_EQ(actual.size(), expected.size());
		for (uint32_t i = 0; i < expected.size(); i++)
		{
			SCOPED_TRACE(i);
			EXPECT_NEAR(actual[i], expected[i], 1e-7 + 3e-6 * std::abs(expected[i]));
		}
	}

	class SphDensityTests : public testing::Test
	{
	protected:
		void SetUp() override
		{
			lists_ = std::make_unique<NeighborLists>();
		}

		std::vector<float> EvaluateDensity(const DensityScene& scene, const DensityNeighbors& neighbors,
			const float particleSizeF = 1.0f, const float massF = 2.0f,
			const std::span<const uint32_t> selectedChunks = {}, const bool useSelectedChunks = false,
			const std::optional<uint32_t> particleLimit = {})
		{
			Tests::BuildFluidLists(*lists_, neighbors, static_cast<uint32_t>(scene[1].xPos.size()), static_cast<uint32_t>(scene[2].xPos.size()));
			const uint32_t N_F = static_cast<uint32_t>(scene[0].xPos.size());
			const auto constants = Sim::BuildSolverConstants(particleSizeF, 1000.0f);
			// a full SIMD-width guard also catches writes beyond the last active lane
			std::vector<float> density(N_F + CPU::N_SIMD_WIDTH + 1, untouchedDensity);
			CPU::Density_ChunkedDict(
				scene[0].xPos.data(), scene[0].yPos.data(), scene[0].zPos.data(),
				scene[1].xPos.data(), scene[1].yPos.data(), scene[1].zPos.data(),
				scene[2].xPos.data(), scene[2].yPos.data(), scene[2].zPos.data(),
				scene[1].psi.data(), scene[2].psi.data(), *lists_,
				constants.sizeInvF, 4.0f * particleSizeF * particleSizeF,
				constants.cubicSplineAlpha, massF, particleLimit.value_or(N_F),
				density.data() + 1, selectedChunks, useSelectedChunks);

			EXPECT_EQ(density.front(), untouchedDensity);
			for (uint32_t i = N_F + 1; i < density.size(); i++) { EXPECT_EQ(density[i], untouchedDensity); }
			return std::vector<float>(density.begin() + 1, density.begin() + 1 + N_F);
		}

		std::unique_ptr<NeighborLists> lists_;
	};

	// fluid mass multiplies the listed kernel weights, including the self-neighbor
	TEST_F(SphDensityTests, ComputesKnownFluidContributions)
	{
		DensityScene scene;
		scene[0] = MakeParticles({ { 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { -1.5f, 0.0f, 0.0f } });
		auto neighbors = MakeNeighbors(3);
		neighbors[0] = { { 2, 0, 1 }, { 0, 1 }, { 2, 0 } };
		const auto actual = EvaluateDensity(scene, neighbors);

		ExpectDensityNear(actual, { 10.25 / (4.0 * std::numbers::pi_v<double>),
			10.0 / (4.0 * std::numbers::pi_v<double>), 8.25 / (4.0 * std::numbers::pi_v<double>) });
	}

	// boundary and rigid contributions use each neighbor's psi independently of the fluid mass
	TEST_F(SphDensityTests, ComputesKnownBoundaryAndRigidContributions)
	{
		for (uint32_t category = 1; category < 3; category++)
		{
			SCOPED_TRACE(category);
			DensityScene scene;
			scene[0] = MakeParticles({ { 0.0f, 0.0f, 0.0f } });
			scene[category] = MakeParticles({ { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.5f, 0.0f },
				{ 0.0f, 0.0f, 1.0f }, { -1.5f, 0.0f, 0.0f } }, { 2.0f, 3.0f, 5.0f, 7.0f });
			auto neighbors = MakeNeighbors(1);
			neighbors[category][0] = { 3, 1, 0, 2 };
			const auto actual = EvaluateDensity(scene, neighbors, 1.0f, 11.0f);

			ExpectDensityNear(actual, { 22.5 / (4.0 * std::numbers::pi_v<double>) });
		}
	}

	// full and partial chunks must agree with an independent mixed-population sum
	TEST_F(SphDensityTests, MatchesScalarReferenceAcrossSimdBoundaries)
	{
		for (const uint32_t N_F : { 1u, CPU::N_SIMD_WIDTH - 1, CPU::N_SIMD_WIDTH,
			CPU::N_SIMD_WIDTH + 1, 2 * CPU::N_SIMD_WIDTH + 3 })
		{
			SCOPED_TRACE(N_F);
			const auto scene = MakeMixedScene(N_F);
			const auto neighbors = MakeSupportNeighbors(scene, 4.0f);

			ExpectDensityNear(EvaluateDensity(scene, neighbors), ReferenceDensity(scene, neighbors));
		}
	}

	// supplied neighbors at or beyond support contribute zero in every population
	TEST_F(SphDensityTests, ExcludesContributionsOutsideKernelSupport)
	{
		// (the fluid neighbors are in the next chunk, the other lanes are far away from all neighbors)
		const uint32_t N_F = CPU::N_SIMD_WIDTH + 2;
		std::vector<glm::vec3> fluid(N_F, glm::vec3(10.0f));
		fluid[0] = { 0.0f, 0.0f, 0.0f };
		fluid[N_F - 2] = { 2.0f, 0.0f, 0.0f };
		fluid[N_F - 1] = { 2.5f, 0.0f, 0.0f };
		DensityScene scene;
		scene[0] = MakeParticles(fluid);
		scene[1] = MakeParticles({ { 0.0f, 2.0f, 0.0f }, { 0.0f, 2.5f, 0.0f } }, { 5.0f, 7.0f });
		scene[2] = MakeParticles({ { 0.0f, 0.0f, 2.0f }, { 0.0f, 0.0f, 2.5f } }, { 11.0f, 13.0f });
		auto neighbors = MakeNeighbors(N_F);
		for (auto& category : neighbors) { category[0] = { 0, 1 }; }
		neighbors[0][0] = { N_F - 2, N_F - 1 };
		const auto actual = EvaluateDensity(scene, neighbors);

		EXPECT_EQ(actual, std::vector<float>(N_F, 0.0f));
	}

	// changing particle size and mass must retain the correct normalization and population weighting
	TEST_F(SphDensityTests, MatchesScalarReferenceAtDifferentScales)
	{
		for (const float particleSizeF : { 0.25f, 1.0f, 2.0f })
		{
			SCOPED_TRACE(particleSizeF);
			auto scene = MakeMixedScene(CPU::N_SIMD_WIDTH + 1);
			for (auto& population : scene)
			{
				for (auto* positions : { &population.xPos, &population.yPos, &population.zPos })
				{
					for (auto& value : *positions) { value *= particleSizeF; }
				}
			}
			const auto neighbors = MakeSupportNeighbors(scene, 4.0f * particleSizeF * particleSizeF);
			for (const float massF : { 0.5f, 3.0f })
			{
				SCOPED_TRACE(massF);
				ExpectDensityNear(EvaluateDensity(scene, neighbors, particleSizeF, massF),
					ReferenceDensity(scene, neighbors, particleSizeF, massF));
			}
		}
	}

	// the inverse cubed particle size is close to the float32 maximum here, but the scaled density stays finite
	TEST_F(SphDensityTests, KeepsFluidDensityFiniteAtTinyParticleSize)
	{
		constexpr float particleSizeF = 1e-12f;
		constexpr float massF = 1000.0f * particleSizeF * particleSizeF * particleSizeF;
		DensityScene scene;
		scene[0] = MakeParticles({ { 0.0f, 0.0f, 0.0f }, { 0.25f * particleSizeF, 0.0f, 0.0f } });
		auto neighbors = MakeNeighbors(2);
		neighbors[0] = { { 0, 1 }, { 0, 1 } };

		ExpectDensityNear(EvaluateDensity(scene, neighbors, particleSizeF, massF),
			ReferenceDensity(scene, neighbors, particleSizeF, massF));
	}

	// particles without listed neighbors overwrite old density with zero
	TEST_F(SphDensityTests, ClearsDensityForEmptyNeighborLists)
	{
		const auto scene = MakeMixedScene(CPU::N_SIMD_WIDTH + 1);
		const auto actual = EvaluateDensity(scene, MakeNeighbors(CPU::N_SIMD_WIDTH + 1));

		EXPECT_EQ(actual, std::vector<float>(CPU::N_SIMD_WIDTH + 1, 0.0f));
	}

	// absent fluid particles leave output guards untouched with or without other populations
	TEST_F(SphDensityTests, HandlesEmptyFluidPopulations)
	{
		EXPECT_TRUE(EvaluateDensity({}, MakeNeighbors(0)).empty());
		EXPECT_TRUE(EvaluateDensity(MakeMixedScene(0), MakeNeighbors(0)).empty());
	}

	// noncontiguous chunks can be visited out of order, including the final partial chunk
	TEST_F(SphDensityTests, UpdatesOnlySelectedChunks)
	{
		const auto scene = MakeMixedScene(3 * CPU::N_SIMD_WIDTH + 1);
		const auto neighbors = MakeSupportNeighbors(scene, 4.0f);
		const std::array<uint32_t, 2> selectedChunks{ 3, 1 };
		const auto actual = EvaluateDensity(scene, neighbors, 1.0f, 2.0f, selectedChunks, true);
		auto expected = ReferenceDensity(scene, neighbors);
		for (uint32_t i = 0; i < expected.size(); i++)
		{
			const uint32_t chunk = i / CPU::N_SIMD_WIDTH;
			if (chunk != 1 && chunk != 3)
			{
				EXPECT_EQ(actual[i], untouchedDensity);
				expected[i] = untouchedDensity;
			}
		}

		ExpectDensityNear(actual, expected);
	}

	// an empty selection does no work only when selected-chunk processing is enabled
	TEST_F(SphDensityTests, HonorsSelectedChunkMode)
	{
		const auto scene = MakeMixedScene(CPU::N_SIMD_WIDTH + 1);
		const auto neighbors = MakeSupportNeighbors(scene, 4.0f);
		const auto actual = EvaluateDensity(scene, neighbors, 1.0f, 2.0f, {}, true);
		EXPECT_EQ(actual, std::vector<float>(CPU::N_SIMD_WIDTH + 1, untouchedDensity));
		const std::array<uint32_t, 1> selectedChunks{ 1 };

		ExpectDensityNear(EvaluateDensity(scene, neighbors, 1.0f, 2.0f, selectedChunks, false),
			ReferenceDensity(scene, neighbors));
	}

	// an owned prefix can end inside a stored chunk while still loading neighbors from the halo
	TEST_F(SphDensityTests, ComputesOwnedPrefixUsingHaloNeighbors)
	{
		const uint32_t N_F = 2 * CPU::N_SIMD_WIDTH + 3;
		const uint32_t N_ownedF = CPU::N_SIMD_WIDTH + 1;
		const auto scene = MakeMixedScene(N_F);
		auto neighbors = MakeSupportNeighbors(scene, 4.0f);
		auto expected = ReferenceDensity(scene, neighbors);
		for (uint32_t i = N_ownedF; i < N_F; i++) { expected[i] = untouchedDensity; }
		const std::array<uint32_t, 2> selectedChunks{ 1, 0 };
		for (const bool useSelectedChunks : { false, true })
		{
			SCOPED_TRACE(useSelectedChunks);
			const auto actual = EvaluateDensity(scene, neighbors, 1.0f, 2.0f,
				selectedChunks, useSelectedChunks, N_ownedF);
			ExpectDensityNear(actual, expected);
			for (uint32_t i = N_ownedF; i < N_F; i++)
			{
				SCOPED_TRACE(i);
				EXPECT_EQ(actual[i], untouchedDensity);
			}
		}
	}

	// fluid passes must decode every format and apply the shared fluid mass
	TEST_F(SphDensityTests, ComputesFluidDensityAcrossCompressedIndexFormats)
	{
		DensityScene scene;
		scene[0] = MakeParticles(std::vector<glm::vec3>(70'000, glm::vec3{ 0.0f }));
		auto neighbors = MakeNeighbors(static_cast<uint32_t>(scene[0].xPos.size()));
		const std::array<uint32_t, 3> spans{ 255, 32'768, 66'000 };
		const std::array<Sim::NbrChunkFormat, 3> formats{
			Sim::NbrChunkFormat::Delta16, Sim::NbrChunkFormat::Delta16, Sim::NbrChunkFormat::Abs32 };
		for (uint32_t chunk = 0; chunk < spans.size(); chunk++)
		{
			const uint32_t base = 17 + 3 * chunk;
			scene[0].xPos[base] = 0.25f * (chunk + 1);
			scene[0].zPos[base + spans[chunk]] = 0.5f * (chunk + 1);
			for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH; lane++)
			{
				// (a neighbor in the middle of the widest span leaves it to absolute indices)
				neighbors[0][chunk * CPU::N_SIMD_WIDTH + lane] = { base + spans[chunk], base, base + spans[chunk] / 2 };
			}
		}
		ExpectDensityNear(EvaluateDensity(scene, neighbors), ReferenceDensity(scene, neighbors));
		for (uint32_t chunk = 0; chunk < spans.size(); chunk++)
		{
			SCOPED_TRACE(chunk);
			EXPECT_EQ(lists_->FFChunk(chunk).dictFormat, formats[chunk]);
		}
	}

	// density passes must decode deltas and absolute indices with distinct per-neighbor weights
	TEST_F(SphDensityTests, ComputesDensityAcrossCompressedIndexFormats)
	{
		const uint32_t N_F = 2 * CPU::N_SIMD_WIDTH + 1;
		auto scene = MakeMixedScene(N_F);
		for (uint32_t category = 1; category < 3; category++)
		{
			scene[category] = MakeParticles(std::vector<glm::vec3>(70'000, glm::vec3(0.0f)),
				std::vector<float>(70'000, 0.0f));
		}
		auto neighbors = MakeNeighbors(N_F);
		const std::array<uint32_t, 3> spans{ 255, 32'768, 66'000 };
		const std::array<Sim::NbrChunkFormat, 3> formats{
			Sim::NbrChunkFormat::Delta16, Sim::NbrChunkFormat::Delta16, Sim::NbrChunkFormat::Abs32 };
		for (uint32_t chunk = 0; chunk < spans.size(); chunk++)
		{
			const uint32_t base = 17 + 3 * chunk;
			for (uint32_t category = 1; category < 3; category++)
			{
				auto& target = scene[category];
				target.xPos[base] = 0.25f * category;
				target.yPos[base + spans[chunk]] = -0.5f * category;
				target.psi[base] = static_cast<float>(2 + 5 * category + chunk);
				target.psi[base + spans[chunk]] = static_cast<float>(11 + 7 * category + chunk);
				for (uint32_t i = chunk * CPU::N_SIMD_WIDTH; i < std::min((chunk + 1) * CPU::N_SIMD_WIDTH, N_F); i++)
				{
					// (a neighbor in the middle of the widest span leaves it to absolute indices)
					neighbors[category][i] = { base + spans[chunk], base, base + spans[chunk] / 2 };
				}
			}
		}
		ExpectDensityNear(EvaluateDensity(scene, neighbors), ReferenceDensity(scene, neighbors));
		for (uint32_t chunk = 0; chunk < spans.size(); chunk++)
		{
			SCOPED_TRACE(chunk);
			EXPECT_EQ(lists_->FBChunk(chunk).dictFormat, formats[chunk]);
			EXPECT_EQ(lists_->FRChunk(chunk).dictFormat, formats[chunk]);
		}
	}
}
