// surface_sampling.h
#pragma once

// external
#include <cstdint>
#include <glm/mat3x3.hpp>
#include <glm/vec3.hpp>
#include <memory>
#include <vector>

// internal
#include "source/simulation/core/parameters_sim.h"
#include "triangle_surface.h"



namespace Scene
{
	// generated input and output counts
	struct SurfaceSamplingStats
	{
		uint64_t N_candidates = 0;
		uint32_t N_initialSamples = 0;
		uint32_t N_coverageRepairs = 0;
		uint64_t N_coverageProbes = 0;
		float surfaceArea = 0.0f;
	};

	// world-space bounds and mesh pose restricting the sampling to a part of the surface
	struct SurfaceSamplingRegion
	{
		glm::vec3 min{ 0.0f };
		glm::vec3 max{ 0.0f };
		glm::vec3 meshCenter{ 0.0f };      // world position of the mesh-local origin
		glm::mat3 meshOrientation{ 1.0f }; // mesh-local to world rotation
	};

	struct SurfaceSamplingResult
	{
		std::vector<glm::vec3> acceptedSamples;
		std::vector<uint64_t> sampleKeys; // key per sample, independent of the sampled region
		uint64_t N_sampleKeys = 0;        // exclusive end of the key range of the whole surface
		SurfaceSamplingStats stats;
	};

	// performs deterministic Poisson surface sampling with extensive coverage constraints
	// (minimum/maximum spacing and coverage repair)
	class SurfaceSampler
	{
	public:

		SurfaceSampler(
			const TriangleSurfaceMesh& mesh,
			const Sim::SimParams& params,
			float minDistance,
			float maxDistance,
			float coverageProbeSpacing);
		~SurfaceSampler();

		SurfaceSampler(const SurfaceSampler&) = delete;
		SurfaceSampler& operator=(const SurfaceSampler&) = delete;

		// samples the whole surface, or the part inside a region plus a margin
		// (samples in the margin can differ from those of the whole surface)
		SurfaceSamplingResult Sample(const SurfaceSamplingRegion* region = nullptr);

	private:

		// bounds temporary candidate and uncovered probe buffers
		static constexpr uint32_t N_samplingBatch = 1000000u;

		void PreprocessMesh(const TriangleSurfaceMesh& mesh);
		void SelectPoissonSamples();
		void RepairCoverage();
		void ValidateSamples();

		struct Storage;
		std::unique_ptr<Storage> storage_;
		Sim::SimParams params_; // param snapshot used by sampling stages
		float minDistance_ = 0.0f;
		float maxDistance_ = 0.0f;
		float coverageProbeSpacing_ = 0.0f;
	};

} // namespace Scene
