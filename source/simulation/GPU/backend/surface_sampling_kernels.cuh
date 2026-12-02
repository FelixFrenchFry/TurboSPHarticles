// surface_sampling_kernels.cuh
#pragma once

// external
#include <cuda_runtime.h>
#include <cstdint>

// internal
#include "common.cuh"



namespace GPU
{
	// relative cell coordinates packed as z | y | x with 20 bits per axis, phase group above them
	static constexpr uint32_t N_SAMPLE_CELL_AXIS_BITS = 20u;
	static constexpr uint64_t SAMPLE_CELL_AXIS_MASK = (1ull << N_SAMPLE_CELL_AXIS_BITS) - 1ull;
	static constexpr uint32_t SAMPLE_PHASE_GROUP_SHIFT = 3u * N_SAMPLE_CELL_AXIS_BITS;
	static constexpr uint64_t SAMPLE_CELL_KEY_MASK = (1ull << SAMPLE_PHASE_GROUP_SHIFT) - 1ull;
	static constexpr uint64_t EMPTY_SAMPLE_CELL_KEY = ~0ull;
	static constexpr uint32_t INVALID_SAMPLE_IDX = 0xFFFFFFFFu;

	// cell parity classes, same-class cells lie outside each other's 3x3x3 query
	static constexpr uint32_t N_SAMPLE_PHASE_GROUPS = 8u;

	// device counters and batch results, read back in one copy
	static constexpr uint32_t SamplingCounter_N_batchCells = 0u;
	static constexpr uint32_t SamplingCounter_PhaseGroupBegins = 1u; // N_SAMPLE_PHASE_GROUPS + 1 entries
	static constexpr uint32_t SamplingCounter_N_maxCellCandidates =
		SamplingCounter_PhaseGroupBegins + N_SAMPLE_PHASE_GROUPS + 1u;
	static constexpr uint32_t SamplingCounter_N_samples = SamplingCounter_N_maxCellCandidates + 1u;
	static constexpr uint32_t SamplingCounter_N_cells = SamplingCounter_N_samples + 1u;
	static constexpr uint32_t SamplingCounter_N_uncoveredProbes = SamplingCounter_N_cells + 1u;
	static constexpr uint32_t SamplingCounter_N_repairs = SamplingCounter_N_uncoveredProbes + 1u;
	static constexpr uint32_t N_SAMPLING_COUNTERS = SamplingCounter_N_repairs + 1u;

	// device copy of the preprocessed triangle geometry
	struct SurfaceTriangleData
	{
		float3 v0;
		float3 v1;
		float3 v2;
		float area;
		double cumulativeArea;
		float longestEdge;
	};

	// device view of the accepted samples and their open-addressing cell table
	struct SurfaceSampleGrid
	{
		float cellSizeInv = 0.0f;
		int3 cellOrigin{}; // absolute cell coordinate of relative cell 0
		uint64_t N_slots = 0;
		uint64_t* cellKeys = nullptr;
		uint32_t* cellHeads = nullptr; // last inserted sample of each cell
		float3* samples = nullptr;
		uint32_t* nextSampleIdxs = nullptr; // previous sample of the same cell
		uint64_t* sampleKeys = nullptr; // candidate stream index, repairs after all candidates
		uint32_t* counters = nullptr;
	};

	void Launch_GenerateSurfaceCandidates(
		const SurfaceTriangleData* triangles,
		const uint32_t N_triangles,
		const double surfaceArea,
		const uint64_t seed,
		const uint64_t candidateBegin,
		const uint32_t N_batch,
		const SurfaceSampleGrid& grid,
		cudaStream_t stream,
		// destinations
		float3* candidates,
		uint64_t* candidateSortKeys,
		uint32_t* cellCandidateIdxs);

	void Launch_FindSamplePhaseGroupBegins(
		const uint64_t* cellSortKeys,
		cudaStream_t stream,
		// destinations
		uint32_t* counters);

	void Launch_SelectPhaseGroupCandidates(
		const SurfaceSampleGrid& grid,
		const uint64_t* cellSortKeys,
		const uint32_t* cellCandidateBegins,
		const uint32_t* cellCandidateCounts,
		const uint32_t* cellCandidateIdxs,
		const float3* candidates,
		const uint64_t candidateBegin,
		const uint32_t sweepBegin,
		const uint32_t sweepEnd,
		const uint32_t candidateRound,
		const float minDistanceSqu,
		cudaStream_t stream);

	void Launch_RehashSampleCellTable(
		const uint64_t* oldCellKeys,
		const uint32_t* oldCellHeads,
		const uint64_t N_oldSlots,
		const SurfaceSampleGrid& grid,
		cudaStream_t stream);

	void Launch_TestCoverageProbes(
		const SurfaceSampleGrid& grid,
		const SurfaceTriangleData* triangles,
		const uint64_t* triangleProbeBegins,
		const uint32_t* triangleSubdivisions,
		const uint32_t N_triangles,
		const uint64_t probeBegin,
		const uint32_t N_batch,
		const int32_t cellQueryReach,
		const float probeTargetDistanceSqu,
		cudaStream_t stream,
		// destinations
		uint8_t* uncoveredFlags);

	void Launch_RepairCoverageProbes(
		const SurfaceSampleGrid& grid,
		const SurfaceTriangleData* triangles,
		const uint64_t* triangleProbeBegins,
		const uint32_t* triangleSubdivisions,
		const uint32_t N_triangles,
		const uint64_t probeBegin,
		const uint32_t* uncoveredProbeOffsets,
		const uint32_t N_uncoveredProbes,
		const uint64_t N_candidates,
		const int32_t cellQueryReach,
		const float probeTargetDistanceSqu,
		cudaStream_t stream);

	void Launch_FillSampleOrder(
		const uint32_t N_samples,
		cudaStream_t stream,
		// destinations
		uint32_t* sampleOrder);

	void Launch_GatherSamples(
		const float3* samples,
		const uint32_t* sampleOrder,
		const uint32_t N_samples,
		cudaStream_t stream,
		// destinations
		float3* orderedSamples);

} // namespace GPU
