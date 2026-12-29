// surface_sampling.cu

// external
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <glm/common.hpp>
#include <thrust/iterator/counting_iterator.h>

// internal
#include "common.cuh"
#include "gpu_cuda_backend.h"
#include "surface_sampling_kernels.cuh"
#include "source/simulation/core/particle_types.h"
#include "source/simulation/gpu_cuda/gpu_utils.h"
#include "source/simulation/scene/geometry/surface_sampling.h"



namespace
{
	using Sim::DeviceBuffer;

	static_assert(sizeof(GPU::SurfaceTriangleData) == sizeof(Scene::TriangleData) &&
		offsetof(GPU::SurfaceTriangleData, cumulativeArea) == offsetof(Scene::TriangleData, cumulativeArea),
		"GPU triangle data must match the host triangle data layout.");
	static_assert(sizeof(float3) == sizeof(glm::vec3),
		"GPU sample positions must match the host sample layout.");

	// divisor of the estimated sample count giving the selection batch size
	constexpr uint32_t SAMPLE_SELECTION_BATCH_DIVISOR = 16;

	// bounds the uncovered probe buffers
	constexpr uint32_t N_SAMPLE_PROBE_BATCH = 1u << 22;

	// grows a device buffer to N_capacity elements, keeping its first N_used elements
	template <typename T>
	inline void GrowDeviceBuffer(
		DeviceBuffer<T>& buffer,
		const uint64_t N_used,
		const uint64_t N_capacity,
		cudaStream_t stream)
	{
		DeviceBuffer<T> grown;
		grown.Resize(N_capacity);
		if (N_used > 0)
		{
			GPU::Check(cudaMemcpyAsync(
				grown.Data(), buffer.Data(), static_cast<size_t>(N_used) * sizeof(T),
				cudaMemcpyDeviceToDevice, stream));
		}
		GPU::StreamSync(stream);
		buffer.Swap(grown);
	}

	inline uint64_t SurfaceCandidateCount(
		const double N_estimatedSamplesD,
		const uint32_t candidateMultiplier)
	{
		// the reserve estimate stays uint32, while the product requires uint64
		if (!std::isfinite(N_estimatedSamplesD) || N_estimatedSamplesD < 0.0 ||
			N_estimatedSamplesD > std::numeric_limits<uint32_t>::max())
		{
			throw std::runtime_error("Surface estimated sample count exceeds uint32 limits.");
		}

		return std::max<uint64_t>(1,
			static_cast<uint64_t>(N_estimatedSamplesD) * candidateMultiplier);
	}

	inline uint32_t SurfaceCoverageSubdivisions(const float longestEdge, const float probeSpacing)
	{
		// keep the float division used by probe generation for both passes
		const double N_subdivisionsD = std::ceil(longestEdge / probeSpacing);
		if (!std::isfinite(N_subdivisionsD) ||
			N_subdivisionsD >= std::numeric_limits<uint32_t>::max())
		{
			throw std::runtime_error("Surface probe subdivision count exceeds uint32 loop limits.");
		}

		return std::max<uint32_t>(1, static_cast<uint32_t>(N_subdivisionsD));
	}

	inline uint64_t AddSurfaceCoverageProbes(const uint64_t N_probes, const uint32_t N_subdivisions)
	{
		const uint64_t factorA = static_cast<uint64_t>(N_subdivisions) + 1ull;
		const uint64_t factorB = static_cast<uint64_t>(N_subdivisions) + 2ull;
		if (factorA > std::numeric_limits<uint64_t>::max() / factorB)
		{
			throw std::runtime_error("Surface coverage probe count exceeds uint64 limits.");
		}

		const uint64_t N_triangleProbes = factorA * factorB / 2ull;
		if (N_triangleProbes > std::numeric_limits<uint64_t>::max() - N_probes)
		{
			throw std::runtime_error("Surface coverage probe count exceeds uint64 limits.");
		}
		return N_probes + N_triangleProbes;
	}

	// first cell of the sample grid on one axis, one cell below the mesh bounds
	// (an even origin keeps relative phase groups equal to the absolute cell parity classes)
	inline int32_t SampleGridCellOrigin(const float boundMin, const float boundMax, const float cellSizeInv)
	{
		const double cellMin = 2.0 * std::floor(0.5 * (std::floor(
			static_cast<double>(boundMin) * static_cast<double>(cellSizeInv)) - 1.0));
		const double cellMax = std::floor(
			static_cast<double>(boundMax) * static_cast<double>(cellSizeInv)) + 1.0;
		if (!std::isfinite(cellMin) || !std::isfinite(cellMax) ||
			cellMin < std::numeric_limits<int32_t>::min() ||
			cellMax > std::numeric_limits<int32_t>::max() ||
			cellMax - cellMin > static_cast<double>(GPU::SAMPLE_CELL_AXIS_MASK))
		{
			throw std::runtime_error("Surface sample grid exceeds the GPU limit of 2^20 cells per axis.");
		}
		return static_cast<int32_t>(cellMin);
	}

	// GPU Poisson selection and coverage repair of one preprocessed triangle surface
	class SurfaceSampler_GPU_CUDA
	{
	public:

		SurfaceSampler_GPU_CUDA(
			const std::vector<Scene::TriangleData>& triangles,
			double surfaceArea,
			const Sim::SimParams& params,
			float minDistance,
			float maxDistance,
			float coverageProbeSpacing);

		void SelectPoissonSamples(Scene::SurfaceSamplingStats& stats);

		void RepairCoverage(Scene::SurfaceSamplingStats& stats);

		// copies the samples ordered by sample key, independent of the insertion order
		void CopyOrderedSamples(std::vector<glm::vec3>& acceptedSamples);

	private:

		const std::vector<Scene::TriangleData>& triangles_;
		const double surfaceArea_;
		const Sim::SimParams& params_;
		const float minDistance_;
		const float maxDistance_;
		const float coverageProbeSpacing_;
		cudaStream_t stream_ = nullptr;

		// sampling counts
		uint32_t N_triangles_ = 0;
		uint64_t N_candidates_ = 0;
		uint32_t N_estimatedSamples_ = 0;
		uint64_t N_probes_ = 0;

		// device counters with their host copy
		DeviceBuffer<uint32_t> d_counters_;
		std::array<uint32_t, GPU::N_SAMPLING_COUNTERS> counters_{};

		// data structures
		GPU::SurfaceSampleGrid grid_;
		DeviceBuffer<GPU::SurfaceTriangleData> d_triangles_; // preprocessed triangle geometry
		DeviceBuffer<float3> d_samples_; // accepted samples
		DeviceBuffer<uint32_t> d_nextSampleIdxs_;
		DeviceBuffer<uint64_t> d_sampleKeys_;
		DeviceBuffer<uint64_t> d_cellKeys_; // cell table of the accepted samples
		DeviceBuffer<uint32_t> d_cellHeads_;
		DeviceBuffer<uint8_t> d_cubTemp_; // CUB temporary storage

		// helpers
		void ReadCounters();
		void UpdateGridBuffers();
		void ReserveSamples(uint64_t N_samplesMax);
		void ReserveCells(uint64_t N_cellsMax);
	};

} // namespace anonymous

// -------------------------------------------------------------------------------------------------
// --- [ GPU surface sampler ] ---------------------------------------------------------------------
// -------------------------------------------------------------------------------------------------

SurfaceSampler_GPU_CUDA::SurfaceSampler_GPU_CUDA(
	const std::vector<Scene::TriangleData>& triangles,
	const double surfaceArea,
	const Sim::SimParams& params,
	const float minDistance,
	const float maxDistance,
	const float coverageProbeSpacing)
	:
	triangles_(triangles)
	, surfaceArea_(surfaceArea)
	, params_(params)
	, minDistance_(minDistance)
	, maxDistance_(maxDistance)
	, coverageProbeSpacing_(coverageProbeSpacing)
{
	N_triangles_ = static_cast<uint32_t>(triangles_.size());

	// derive candidate and estimated sample counts from surface area
	const double N_estimatedSamplesD = std::ceil(
		surfaceArea_ /
		(static_cast<double>(minDistance_) * static_cast<double>(minDistance_)));
	N_candidates_ = SurfaceCandidateCount(
		N_estimatedSamplesD, params_.surfaceSamplingCandidateMultiplier);
	N_estimatedSamples_ = std::max<uint32_t>(
		1,
		static_cast<uint32_t>(N_estimatedSamplesD));

	// sample grid relative to the mesh bounds with one cell of margin
	grid_.cellSizeInv = 1.0f / minDistance_;
	if (!std::isfinite(grid_.cellSizeInv) || grid_.cellSizeInv <= 0.0f)
	{
		throw std::runtime_error("Surface sample grid inverse cell size must be finite and positive.");
	}

	glm::vec3 boundsMin{ std::numeric_limits<float>::max() };
	glm::vec3 boundsMax{ std::numeric_limits<float>::lowest() };
	for (const Scene::TriangleData& triangle : triangles_)
	{
		boundsMin = glm::min(boundsMin, glm::min(triangle.v0, glm::min(triangle.v1, triangle.v2)));
		boundsMax = glm::max(boundsMax, glm::max(triangle.v0, glm::max(triangle.v1, triangle.v2)));
	}
	grid_.cellOrigin = make_int3(
		SampleGridCellOrigin(boundsMin.x, boundsMax.x, grid_.cellSizeInv),
		SampleGridCellOrigin(boundsMin.y, boundsMax.y, grid_.cellSizeInv),
		SampleGridCellOrigin(boundsMin.z, boundsMax.z, grid_.cellSizeInv));

	// upload preprocessed triangle geometry
	d_triangles_.Resize(N_triangles_);
	GPU::Copy_HostToDevice(
		d_triangles_.Data(),
		reinterpret_cast<const GPU::SurfaceTriangleData*>(triangles_.data()),
		N_triangles_, stream_);

	// device counters with their host copy
	d_counters_.Resize(GPU::N_SAMPLING_COUNTERS);
	GPU::MemsetBytes(d_counters_.Data(), 0, GPU::N_SAMPLING_COUNTERS, stream_);
	grid_.counters = d_counters_.Data();

	// reserve persistent selection state from estimated sample count
	ReserveSamples(N_estimatedSamples_);
	ReserveCells(N_estimatedSamples_);
}

void SurfaceSampler_GPU_CUDA::SelectPoissonSamples(Scene::SurfaceSamplingStats& stats)
{
	stats.N_candidates = N_candidates_;

	// batch candidate buffers
	const uint32_t N_candidateBatch = static_cast<uint32_t>(std::min<uint64_t>(
		N_candidates_,
		std::max<uint32_t>(1, N_estimatedSamples_ / SAMPLE_SELECTION_BATCH_DIVISOR)));
	DeviceBuffer<float3> d_candidates;
	DeviceBuffer<uint64_t> d_candidateSortKeys;
	DeviceBuffer<uint64_t> d_candidateSortKeysAlt;
	DeviceBuffer<uint32_t> d_cellCandidateIdxs;
	DeviceBuffer<uint32_t> d_cellCandidateIdxsAlt;
	DeviceBuffer<uint64_t> d_cellSortKeys;
	DeviceBuffer<uint32_t> d_cellCandidateCounts;
	DeviceBuffer<uint32_t> d_cellCandidateBegins;
	d_candidates.Resize(N_candidateBatch);
	d_candidateSortKeys.Resize(N_candidateBatch);
	d_candidateSortKeysAlt.Resize(N_candidateBatch);
	d_cellCandidateIdxs.Resize(N_candidateBatch);
	d_cellCandidateIdxsAlt.Resize(N_candidateBatch);
	d_cellSortKeys.Resize(N_candidateBatch);
	d_cellCandidateCounts.Resize(N_candidateBatch);
	d_cellCandidateBegins.Resize(N_candidateBatch);

	// CUB temporary storage for the largest batch
	const int N_sortKeyBits = static_cast<int>(GPU::SAMPLE_PHASE_GROUP_SHIFT + 3);
	{
		const int N_items = static_cast<int>(N_candidateBatch);
		size_t N_sortBytes = 0;
		size_t N_encodeBytes = 0;
		size_t N_scanBytes = 0;
		size_t N_maxBytes = 0;
		cub::DoubleBuffer<uint64_t> keys;
		cub::DoubleBuffer<uint32_t> values;
		GPU::Check(cub::DeviceRadixSort::SortPairs(
			nullptr, N_sortBytes, keys, values, N_items, 0, N_sortKeyBits));
		GPU::Check(cub::DeviceRunLengthEncode::Encode(
			nullptr, N_encodeBytes, static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
			static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr), N_items));
		GPU::Check(cub::DeviceScan::ExclusiveSum(
			nullptr, N_scanBytes, static_cast<const uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr), N_items));
		GPU::Check(cub::DeviceReduce::Max(
			nullptr, N_maxBytes, static_cast<const uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr), N_items));
		d_cubTemp_.Resize(std::max({ N_sortBytes, N_encodeBytes, N_scanBytes, N_maxBytes, size_t{ 1 } }));
	}

	// generate and select candidate batches in stable global order
	const float minDistanceSqu = minDistance_ * minDistance_;
	for (uint64_t candidateBegin = 0; candidateBegin < N_candidates_;)
	{
		const uint32_t N_batch = static_cast<uint32_t>(std::min<uint64_t>(
			N_candidates_ - candidateBegin, N_candidateBatch));
		const int N_items = static_cast<int>(N_batch);

		GPU::Launch_GenerateSurfaceCandidates(
			d_triangles_.Data(), N_triangles_, surfaceArea_, params_.surfaceSamplingSeed,
			candidateBegin, N_batch, grid_, stream_,
			d_candidates.Data(), d_candidateSortKeys.Data(), d_cellCandidateIdxs.Data());

		// group candidates by phase group and cell, in candidate order within each cell
		cub::DoubleBuffer<uint64_t> sortKeys(d_candidateSortKeys.Data(), d_candidateSortKeysAlt.Data());
		cub::DoubleBuffer<uint32_t> sortIdxs(d_cellCandidateIdxs.Data(), d_cellCandidateIdxsAlt.Data());
		size_t N_tempBytes = static_cast<size_t>(d_cubTemp_.Size());
		GPU::Check(cub::DeviceRadixSort::SortPairs(
			d_cubTemp_.Data(), N_tempBytes, sortKeys, sortIdxs, N_items, 0, N_sortKeyBits, stream_));

		// find per-cell candidate ranges and the largest per-cell candidate count
		GPU::MemsetBytes(d_cellCandidateCounts.Data(), 0, N_batch, stream_);
		N_tempBytes = static_cast<size_t>(d_cubTemp_.Size());
		GPU::Check(cub::DeviceRunLengthEncode::Encode(
			d_cubTemp_.Data(), N_tempBytes, sortKeys.Current(), d_cellSortKeys.Data(),
			d_cellCandidateCounts.Data(), d_counters_.Data() + GPU::SamplingCounter_N_batchCells, N_items, stream_));
		N_tempBytes = static_cast<size_t>(d_cubTemp_.Size());
		GPU::Check(cub::DeviceScan::ExclusiveSum(
			d_cubTemp_.Data(), N_tempBytes, d_cellCandidateCounts.Data(),
			d_cellCandidateBegins.Data(), N_items, stream_));
		N_tempBytes = static_cast<size_t>(d_cubTemp_.Size());
		GPU::Check(cub::DeviceReduce::Max(
			d_cubTemp_.Data(), N_tempBytes, d_cellCandidateCounts.Data(),
			d_counters_.Data() + GPU::SamplingCounter_N_maxCellCandidates, N_items, stream_));
		GPU::Launch_FindSamplePhaseGroupBegins(d_cellSortKeys.Data(), stream_, d_counters_.Data());
		ReadCounters();

		if (counters_[GPU::SamplingCounter_N_samples] > Sim::MaxLocalParticleCount)
		{
			throw std::runtime_error("Surface sample count exceeds the local particle limit.");
		}
		ReserveSamples(static_cast<uint64_t>(counters_[GPU::SamplingCounter_N_samples]) + N_batch);
		ReserveCells(static_cast<uint64_t>(counters_[GPU::SamplingCounter_N_cells]) +
			counters_[GPU::SamplingCounter_N_batchCells]);

		// select one candidate per cell and round, sweeping phase groups in alternating order per batch
		const bool isPhaseGroupOrderReversed = (candidateBegin / N_candidateBatch) % 2 == 1;
		for (uint32_t candidateRound = 0;
			candidateRound < counters_[GPU::SamplingCounter_N_maxCellCandidates];
			candidateRound++)
		{
			for (uint32_t phaseGroupStep = 0; phaseGroupStep < GPU::N_SAMPLE_PHASE_GROUPS; phaseGroupStep++)
			{
				const uint32_t phaseGroup = isPhaseGroupOrderReversed
					? GPU::N_SAMPLE_PHASE_GROUPS - 1 - phaseGroupStep
					: phaseGroupStep;

				const uint32_t sweepBegin = counters_[GPU::SamplingCounter_PhaseGroupBegins + phaseGroup];
				const uint32_t sweepEnd = counters_[GPU::SamplingCounter_PhaseGroupBegins + phaseGroup + 1];
				if (sweepBegin == sweepEnd) { continue; }

				GPU::Launch_SelectPhaseGroupCandidates(
					grid_, d_cellSortKeys.Data(), d_cellCandidateBegins.Data(), d_cellCandidateCounts.Data(),
					sortIdxs.Current(), d_candidates.Data(), candidateBegin,
					sweepBegin, sweepEnd, candidateRound, minDistanceSqu, stream_);
			}
		}

		candidateBegin += N_batch;
	}

	ReadCounters();
	if (counters_[GPU::SamplingCounter_N_samples] > Sim::MaxLocalParticleCount)
	{
		throw std::runtime_error("Surface sample count exceeds the local particle limit.");
	}
	stats.N_initialSamples = counters_[GPU::SamplingCounter_N_samples];
}

void SurfaceSampler_GPU_CUDA::RepairCoverage(Scene::SurfaceSamplingStats& stats)
{
	// count barycentric coverage probes per triangle with checked uint64 totals
	std::vector<uint32_t> triangleSubdivisions(triangles_.size());
	std::vector<uint64_t> triangleProbeBegins(triangles_.size() + 1, 0);
	for (uint32_t triangleIdx = 0; triangleIdx < N_triangles_; triangleIdx++)
	{
		triangleSubdivisions[triangleIdx] = SurfaceCoverageSubdivisions(
			triangles_[triangleIdx].longestEdge, coverageProbeSpacing_);
		triangleProbeBegins[triangleIdx + 1] = AddSurfaceCoverageProbes(
			triangleProbeBegins[triangleIdx], triangleSubdivisions[triangleIdx]);
	}
	N_probes_ = triangleProbeBegins.back();
	stats.N_coverageProbes = N_probes_;

	// reserve probe spacing as the continuous coverage error budget
	const float probeTargetDistance = std::max(
		minDistance_,
		maxDistance_ - coverageProbeSpacing_);
	const float probeTargetDistanceSqu = probeTargetDistance * probeTargetDistance;
	const double cellQueryReachD = std::ceil(
		static_cast<double>(probeTargetDistance) / static_cast<double>(minDistance_));
	if (!std::isfinite(cellQueryReachD) || cellQueryReachD < 0.0 ||
		cellQueryReachD > static_cast<double>(GPU::SAMPLE_CELL_AXIS_MASK))
	{
		throw std::runtime_error("Surface sample grid query exceeds the GPU cell key range.");
	}
	const int32_t cellQueryReach = std::max<int32_t>(1, static_cast<int32_t>(cellQueryReachD));

	DeviceBuffer<uint32_t> d_triangleSubdivisions;
	DeviceBuffer<uint64_t> d_triangleProbeBegins;
	d_triangleSubdivisions.Resize(triangleSubdivisions.size());
	d_triangleProbeBegins.Resize(triangleProbeBegins.size());
	GPU::Copy_HostToDevice(
		d_triangleSubdivisions.Data(), triangleSubdivisions.data(), triangleSubdivisions.size(), stream_);
	GPU::Copy_HostToDevice(
		d_triangleProbeBegins.Data(), triangleProbeBegins.data(), triangleProbeBegins.size(), stream_);

	// uncovered probe buffers for the largest probe batch
	const uint32_t N_probeBatchMax = static_cast<uint32_t>(std::min<uint64_t>(N_probes_, N_SAMPLE_PROBE_BATCH));
	DeviceBuffer<uint8_t> d_uncoveredFlags;
	DeviceBuffer<uint32_t> d_uncoveredProbeOffsets;
	d_uncoveredFlags.Resize(N_probeBatchMax);
	d_uncoveredProbeOffsets.Resize(N_probeBatchMax);
	{
		size_t N_selectBytes = 0;
		GPU::Check(cub::DeviceSelect::Flagged(
			nullptr, N_selectBytes, thrust::counting_iterator<uint32_t>(0),
			static_cast<const uint8_t*>(nullptr), static_cast<uint32_t*>(nullptr),
			static_cast<uint32_t*>(nullptr), static_cast<int>(N_probeBatchMax)));
		if (N_selectBytes > d_cubTemp_.Size()) { d_cubTemp_.Resize(N_selectBytes); }
	}

	// test and repair coverage probes in bounded batches
	for (uint64_t probeBegin = 0; probeBegin < N_probes_;)
	{
		const uint32_t N_batch = static_cast<uint32_t>(std::min<uint64_t>(
			N_probes_ - probeBegin, N_probeBatchMax));

		GPU::Launch_TestCoverageProbes(
			grid_, d_triangles_.Data(), d_triangleProbeBegins.Data(), d_triangleSubdivisions.Data(),
			N_triangles_, probeBegin, N_batch, cellQueryReach, probeTargetDistanceSqu, stream_,
			d_uncoveredFlags.Data());

		// collect uncovered probes of the batch in stable probe order
		size_t N_tempBytes = static_cast<size_t>(d_cubTemp_.Size());
		GPU::Check(cub::DeviceSelect::Flagged(
			d_cubTemp_.Data(), N_tempBytes, thrust::counting_iterator<uint32_t>(0),
			d_uncoveredFlags.Data(), d_uncoveredProbeOffsets.Data(),
			d_counters_.Data() + GPU::SamplingCounter_N_uncoveredProbes, static_cast<int>(N_batch), stream_));
		ReadCounters();

		// recheck and insert repairs in stable probe order
		const uint32_t N_uncoveredProbes = counters_[GPU::SamplingCounter_N_uncoveredProbes];
		if (N_uncoveredProbes > 0)
		{
			ReserveSamples(static_cast<uint64_t>(counters_[GPU::SamplingCounter_N_samples]) + N_uncoveredProbes);
			ReserveCells(static_cast<uint64_t>(counters_[GPU::SamplingCounter_N_cells]) + N_uncoveredProbes);

			GPU::Launch_RepairCoverageProbes(
				grid_, d_triangles_.Data(), d_triangleProbeBegins.Data(), d_triangleSubdivisions.Data(),
				N_triangles_, probeBegin, d_uncoveredProbeOffsets.Data(), N_uncoveredProbes,
				N_candidates_, cellQueryReach, probeTargetDistanceSqu, stream_);
		}

		probeBegin += N_batch;
	}

	ReadCounters();
	if (counters_[GPU::SamplingCounter_N_samples] > Sim::MaxLocalParticleCount)
	{
		throw std::runtime_error("Repaired surface sample count exceeds the local particle limit.");
	}
	stats.N_coverageRepairs = counters_[GPU::SamplingCounter_N_repairs];

	// free the triangle geometry and the cell table ahead of the sample ordering
	d_triangles_.Release();
	d_cellKeys_.Release();
	d_cellHeads_.Release();
	d_nextSampleIdxs_.Release();
}

void SurfaceSampler_GPU_CUDA::CopyOrderedSamples(std::vector<glm::vec3>& acceptedSamples)
{
	const uint32_t N_samples = counters_[GPU::SamplingCounter_N_samples];

	acceptedSamples.clear();
	if (N_samples == 0) { return; }

	// order samples by sample key, independent of the insertion order
	const uint64_t maxSampleKey = N_candidates_ + N_probes_;
	int N_sampleKeyBits = 1;
	while (N_sampleKeyBits < 64 && (maxSampleKey >> N_sampleKeyBits) != 0) { N_sampleKeyBits++; }

	DeviceBuffer<uint64_t> d_sampleKeysAlt;
	DeviceBuffer<uint32_t> d_sampleOrder;
	DeviceBuffer<uint32_t> d_sampleOrderAlt;
	d_sampleKeysAlt.Resize(N_samples);
	d_sampleOrder.Resize(N_samples);
	d_sampleOrderAlt.Resize(N_samples);
	{
		size_t N_sortBytes = 0;
		cub::DoubleBuffer<uint64_t> keys;
		cub::DoubleBuffer<uint32_t> values;
		GPU::Check(cub::DeviceRadixSort::SortPairs(
			nullptr, N_sortBytes, keys, values, static_cast<int>(N_samples), 0, N_sampleKeyBits));
		if (N_sortBytes > d_cubTemp_.Size()) { d_cubTemp_.Resize(N_sortBytes); }
	}

	GPU::Launch_FillSampleOrder(N_samples, stream_, d_sampleOrder.Data());

	cub::DoubleBuffer<uint64_t> sampleKeys(d_sampleKeys_.Data(), d_sampleKeysAlt.Data());
	cub::DoubleBuffer<uint32_t> sampleOrder(d_sampleOrder.Data(), d_sampleOrderAlt.Data());
	size_t N_tempBytes = static_cast<size_t>(d_cubTemp_.Size());
	GPU::Check(cub::DeviceRadixSort::SortPairs(
		d_cubTemp_.Data(), N_tempBytes, sampleKeys, sampleOrder,
		static_cast<int>(N_samples), 0, N_sampleKeyBits, stream_));

	DeviceBuffer<float3> d_orderedSamples;
	d_orderedSamples.Resize(N_samples);
	GPU::Launch_GatherSamples(
		d_samples_.Data(), sampleOrder.Current(), N_samples, stream_, d_orderedSamples.Data());

	acceptedSamples.resize(N_samples);
	GPU::Copy_DeviceToHost(
		reinterpret_cast<float3*>(acceptedSamples.data()), d_orderedSamples.Data(), N_samples, stream_);
	GPU::StreamSync(stream_);
}

void SurfaceSampler_GPU_CUDA::ReadCounters()
{
	GPU::Copy_DeviceToHost(counters_.data(), d_counters_.Data(), GPU::N_SAMPLING_COUNTERS, stream_);
	GPU::StreamSync(stream_);
}

void SurfaceSampler_GPU_CUDA::UpdateGridBuffers()
{
	grid_.N_slots = d_cellKeys_.Size();
	grid_.cellKeys = d_cellKeys_.Data();
	grid_.cellHeads = d_cellHeads_.Data();
	grid_.samples = d_samples_.Data();
	grid_.nextSampleIdxs = d_nextSampleIdxs_.Data();
	grid_.sampleKeys = d_sampleKeys_.Data();
}

// grows the sample buffers to hold N_samplesMax samples
void SurfaceSampler_GPU_CUDA::ReserveSamples(const uint64_t N_samplesMax)
{
	if (N_samplesMax <= d_samples_.Size()) { return; }

	const uint64_t N_capacity = std::max<uint64_t>(N_samplesMax, d_samples_.Size() + d_samples_.Size() / 2);
	const uint64_t N_used = counters_[GPU::SamplingCounter_N_samples];
	GrowDeviceBuffer(d_samples_, N_used, N_capacity, stream_);
	GrowDeviceBuffer(d_nextSampleIdxs_, N_used, N_capacity, stream_);
	GrowDeviceBuffer(d_sampleKeys_, N_used, N_capacity, stream_);
	UpdateGridBuffers();
}

// grows the cell table to keep N_cellsMax cells within two thirds of its slots
void SurfaceSampler_GPU_CUDA::ReserveCells(const uint64_t N_cellsMax)
{
	const uint64_t N_slotsMin = N_cellsMax + N_cellsMax / 2ull + 1ull;
	if (N_slotsMin <= d_cellKeys_.Size()) { return; }

	DeviceBuffer<uint64_t> d_oldCellKeys;
	DeviceBuffer<uint32_t> d_oldCellHeads;
	d_oldCellKeys.Swap(d_cellKeys_);
	d_oldCellHeads.Swap(d_cellHeads_);

	const uint64_t N_slots = std::max<uint64_t>(N_slotsMin, d_oldCellKeys.Size() + d_oldCellKeys.Size() / 2);
	d_cellKeys_.Resize(N_slots);
	d_cellHeads_.Resize(N_slots);
	GPU::MemsetBytes(d_cellKeys_.Data(), 0xFF, N_slots, stream_);
	UpdateGridBuffers();

	// reinsert the cells of the old cell table
	if (d_oldCellKeys.Size() > 0)
	{
		GPU::Launch_RehashSampleCellTable(
			d_oldCellKeys.Data(), d_oldCellHeads.Data(), d_oldCellKeys.Size(), grid_, stream_);
	}
	GPU::StreamSync(stream_);
}

// -------------------------------------------------------------------------------------------------
// --- [ backend dispatch of the surface sampler ] -------------------------------------------------
// -------------------------------------------------------------------------------------------------

namespace Scene
{
	void SampleSurface_GPU_CUDA(
		const std::vector<TriangleData>& triangles,
		const double surfaceArea,
		const Sim::SimParams& params,
		const float minDistance,
		const float maxDistance,
		const float coverageProbeSpacing,
		std::vector<glm::vec3>& acceptedSamples,
		SurfaceSamplingStats& stats)
	{
		SurfaceSampler_GPU_CUDA sampler(
			triangles, surfaceArea, params,
			minDistance, maxDistance, coverageProbeSpacing);

		// generate and select the initial Poisson sample set
		sampler.SelectPoissonSamples(stats);

		// detect and repair remaining surface coverage gaps
		sampler.RepairCoverage(stats);

		sampler.CopyOrderedSamples(acceptedSamples);
	}

} // namespace Scene
