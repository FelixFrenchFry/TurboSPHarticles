// surface_sampling.h
#pragma once

// external
#include <cstdint>
#include <glm/vec3.hpp>
#include <memory>
#include <vector>

// internal
#include "source/simulation/core/parameters_sim.h"
#include "triangle_surface.h"



namespace Scene
{
	// preprocessed triangle geometry shared by all sampling stages
	struct TriangleData
	{
		glm::vec3 v0{ 0.0f };
		glm::vec3 v1{ 0.0f };
		glm::vec3 v2{ 0.0f };
		float area = 0.0f; // triangle area before cumulative prefix
		double cumulativeArea = 0.0;
		float longestEdge = 0.0f;
	};

	// generated input and output counts
	struct SurfaceSamplingStats
	{
		uint64_t N_candidates = 0;
		uint32_t N_initialSamples = 0;
		uint32_t N_coverageRepairs = 0;
		uint64_t N_coverageProbes = 0;
		float surfaceArea = 0.0f;
	};

	struct SurfaceSamplingResult
	{
		std::vector<glm::vec3> acceptedSamples;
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

		SurfaceSamplingResult Sample();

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

#ifdef TURBOSPHARTICLES_WITH_CUDA
	// GPU Poisson selection and coverage repair, samples ordered by candidate stream index
	void SampleSurface_GPU_CUDA(
		const std::vector<TriangleData>& triangles,
		double surfaceArea,
		const Sim::SimParams& params,
		float minDistance,
		float maxDistance,
		float coverageProbeSpacing,
		std::vector<glm::vec3>& acceptedSamples,
		SurfaceSamplingStats& stats);
#endif

} // namespace Scene
