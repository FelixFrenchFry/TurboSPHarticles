// surface_sampling_kernels.cu

// external
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

// internal
#include "source/simulation/gpu_cuda/gpu_utils.h"
#include "common.cuh"
#include "surface_sampling_kernels.cuh"



namespace GPU
{
	// bounds the uncovered probes of one single-thread repair launch
	static constexpr uint32_t N_SAMPLE_REPAIR_LAUNCH = 1u << 15u;

	// ------------------------------------------------------------------------------------------------
	// --- [ helpers ] --------------------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	// barycentric lattice position of a coverage probe
	struct ProbeLatticePoint
	{
		uint32_t triangleIdx = 0;
		uint32_t N_subdivisions = 1;
		uint32_t i = 0;
		uint32_t j = 0;
	};

	// splitmix64 finalizer
	__device__ __forceinline__
	uint64_t Mix(uint64_t h)
	{
		h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
		h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
		return h ^ (h >> 31);
	}

	// splitmix64 output at a position of the seeded stream, mapped to [0, 1)
	__device__ __forceinline__
	double Random01(const uint64_t seed, const uint64_t streamIdx)
	{
		const uint64_t h = Mix(seed + (streamIdx + 1ull) * 0x9e3779b97f4a7c15ull);
		return static_cast<double>(h >> 11) * 0x1.0p-53;
	}

	__device__ __forceinline__
	float3 MakeSurfacePoint(
		const SurfaceTriangleData& triangle,
		const float3 barycentric)
	{
		return make_float3(
			triangle.v0.x * barycentric.x + triangle.v1.x * barycentric.y + triangle.v2.x * barycentric.z,
			triangle.v0.y * barycentric.x + triangle.v1.y * barycentric.y + triangle.v2.y * barycentric.z,
			triangle.v0.z * barycentric.x + triangle.v1.z * barycentric.y + triangle.v2.z * barycentric.z);
	}

	__device__ __forceinline__
	uint64_t PackCellKey(const uint32_t x, const uint32_t y, const uint32_t z)
	{
		return (static_cast<uint64_t>(z) << (2 * N_SAMPLE_CELL_AXIS_BITS)) |
			(static_cast<uint64_t>(y) << N_SAMPLE_CELL_AXIS_BITS) |
			static_cast<uint64_t>(x);
	}

	__device__ __forceinline__
	uint32_t CellAxisOf(const float value, const float cellSizeInv, const int32_t origin)
	{
		return static_cast<uint32_t>(
			static_cast<int32_t>(floor(static_cast<double>(value) * static_cast<double>(cellSizeInv))) - origin);
	}

	__device__ __forceinline__
	uint64_t CellKeyOf(const SurfaceSampleGrid& grid, const float3 pos)
	{
		return PackCellKey(
			CellAxisOf(pos.x, grid.cellSizeInv, grid.cellOrigin.x),
			CellAxisOf(pos.y, grid.cellSizeInv, grid.cellOrigin.y),
			CellAxisOf(pos.z, grid.cellSizeInv, grid.cellOrigin.z));
	}

	__device__ __forceinline__
	uint32_t PhaseGroup(const uint64_t cellKey)
	{
		return static_cast<uint32_t>(
			(cellKey & 1ull) |
			(((cellKey >> N_SAMPLE_CELL_AXIS_BITS) & 1ull) << 1) |
			(((cellKey >> (2 * N_SAMPLE_CELL_AXIS_BITS)) & 1ull) << 2));
	}

	__device__ __forceinline__
	uint64_t HomeSlot(const uint64_t cellKey, const uint64_t N_slots)
	{
		return __umul64hi(Mix(cellKey), N_slots);
	}

	// slot of a cell, N_slots for a cell without samples
	__device__ __forceinline__
	uint64_t FindCellSlot(const SurfaceSampleGrid& grid, const uint64_t cellKey)
	{
		uint64_t slotIdx = HomeSlot(cellKey, grid.N_slots);
		for (;;)
		{
			// atomic load, other threads insert cells during the lookup
			const uint64_t slotKey = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
				grid.cellKeys[slotIdx]).load(cuda::std::memory_order_relaxed);
			if (slotKey == cellKey) { return slotIdx; }
			if (slotKey == EMPTY_SAMPLE_CELL_KEY) { return grid.N_slots; }
			if (++slotIdx == grid.N_slots) { slotIdx = 0; }
		}
	}

	// true if an accepted sample lies within the query radius of the position
	__device__
	bool AnyNearby(
		const SurfaceSampleGrid& grid,
		const float3 pos,
		const uint64_t cellKey,
		const int32_t cellQueryReach,
		const float queryRadiusSqu,
		const bool isRadiusInclusive)
	{
		const int32_t cx = static_cast<int32_t>(cellKey & SAMPLE_CELL_AXIS_MASK);
		const int32_t cy = static_cast<int32_t>((cellKey >> N_SAMPLE_CELL_AXIS_BITS) & SAMPLE_CELL_AXIS_MASK);
		const int32_t cz = static_cast<int32_t>(cellKey >> (2 * N_SAMPLE_CELL_AXIS_BITS));

		// visit the query cell first, then shells of growing cell distance around it
		for (int32_t shell = 0; shell <= cellQueryReach; shell++)
		{
			for (int32_t dz = -shell; dz <= shell; dz++)
			{
				const uint32_t z = static_cast<uint32_t>(cz + dz);
				if (z > SAMPLE_CELL_AXIS_MASK) { continue; }

				for (int32_t dy = -shell; dy <= shell; dy++)
				{
					const uint32_t y = static_cast<uint32_t>(cy + dy);
					if (y > SAMPLE_CELL_AXIS_MASK) { continue; }

					// rows inside the shell hold only its two end cells
					const bool isShellRow = dz == -shell || dz == shell || dy == -shell || dy == shell;
					const int32_t dxStep = isShellRow ? 1 : 2 * shell;
					for (int32_t dx = -shell; dx <= shell; dx += dxStep)
					{
						const uint32_t x = static_cast<uint32_t>(cx + dx);
						if (x > SAMPLE_CELL_AXIS_MASK) { continue; }

						const uint64_t slotIdx = FindCellSlot(grid, PackCellKey(x, y, z));
						if (slotIdx == grid.N_slots) { continue; }

						for (uint32_t sampleIdx = grid.cellHeads[slotIdx];
							sampleIdx != INVALID_SAMPLE_IDX;
							sampleIdx = grid.nextSampleIdxs[sampleIdx])
						{
							const float3 sample = grid.samples[sampleIdx];
							const float ddx = sample.x - pos.x;
							const float ddy = sample.y - pos.y;
							const float ddz = sample.z - pos.z;
							const float distanceSqu = ddx * ddx + ddy * ddy + ddz * ddz;
							if (distanceSqu < queryRadiusSqu ||
								(isRadiusInclusive && distanceSqu == queryRadiusSqu))
							{
								return true;
							}
						}
					}
				}
			}
		}

		return false;
	}

	// appends a sample to its cell, concurrent calls take samples of different cells
	__device__
	void InsertSample(
		const SurfaceSampleGrid& grid,
		const uint64_t cellKey,
		const float3 pos,
		const uint64_t sampleKey)
	{
		const uint32_t sampleIdx = atomicAdd(grid.counters + SamplingCounter_N_samples, 1u);
		grid.samples[sampleIdx] = pos;
		grid.sampleKeys[sampleIdx] = sampleKey;

		uint64_t slotIdx = HomeSlot(cellKey, grid.N_slots);
		for (;;)
		{
			const uint64_t slotKey = atomicCAS(
				reinterpret_cast<unsigned long long*>(grid.cellKeys + slotIdx),
				static_cast<unsigned long long>(EMPTY_SAMPLE_CELL_KEY),
				static_cast<unsigned long long>(cellKey));
			if (slotKey == EMPTY_SAMPLE_CELL_KEY)
			{
				atomicAdd(grid.counters + SamplingCounter_N_cells, 1u);
				grid.nextSampleIdxs[sampleIdx] = INVALID_SAMPLE_IDX;
				grid.cellHeads[slotIdx] = sampleIdx;
				return;
			}
			if (slotKey == cellKey)
			{
				grid.nextSampleIdxs[sampleIdx] = grid.cellHeads[slotIdx];
				grid.cellHeads[slotIdx] = sampleIdx;
				return;
			}
			if (++slotIdx == grid.N_slots) { slotIdx = 0; }
		}
	}

	// first lattice index of barycentric row i, rows shrink from N_subdivisions + 1 points
	__device__ __forceinline__
	uint64_t ProbeRowBegin(const uint32_t N_subdivisions, const uint32_t i)
	{
		return static_cast<uint64_t>(i) * (2ull * N_subdivisions + 3ull - i) / 2ull;
	}

	// locates a probe in stable triangle and barycentric lattice order
	__device__
	ProbeLatticePoint LocateProbe(
		const uint64_t probeIdx,
		const uint64_t* __restrict__ triangleProbeBegins,
		const uint32_t* __restrict__ triangleSubdivisions,
		const uint32_t N_triangles)
	{
		// last triangle whose first probe lies at or before the probe index
		uint32_t triangleLow = 0;
		uint32_t triangleHigh = N_triangles + 1;
		while (triangleLow < triangleHigh)
		{
			const uint32_t triangleMid = triangleLow + (triangleHigh - triangleLow) / 2;
			if (triangleProbeBegins[triangleMid] <= probeIdx) { triangleLow = triangleMid + 1; }
			else { triangleHigh = triangleMid; }
		}

		ProbeLatticePoint point;
		point.triangleIdx = triangleLow - 1;
		point.N_subdivisions = triangleSubdivisions[point.triangleIdx];

		// binary search for the last row starting at or before the lattice index
		const uint64_t latticeIdx = probeIdx - triangleProbeBegins[point.triangleIdx];
		uint32_t rowHigh = point.N_subdivisions;
		while (point.i < rowHigh)
		{
			const uint32_t rowMid = point.i + (rowHigh - point.i + 1) / 2;
			if (ProbeRowBegin(point.N_subdivisions, rowMid) <= latticeIdx) { point.i = rowMid; }
			else { rowHigh = rowMid - 1; }
		}
		point.j = static_cast<uint32_t>(latticeIdx - ProbeRowBegin(point.N_subdivisions, point.i));
		return point;
	}

	__device__ __forceinline__
	float3 MakeProbe(const SurfaceTriangleData& triangle, const ProbeLatticePoint& point)
	{
		const float N_subdivisionsInv = 1.0f / static_cast<float>(point.N_subdivisions);
		const uint32_t k = point.N_subdivisions - point.i - point.j;
		const float3 barycentric = make_float3(
			static_cast<float>(point.i) * N_subdivisionsInv,
			static_cast<float>(point.j) * N_subdivisionsInv,
			static_cast<float>(k) * N_subdivisionsInv);
		return MakeSurfacePoint(triangle, barycentric);
	}

} // namespace GPU

// -------------------------------------------------------------------------------------------------
// --- [ Poisson sample selection ] ----------------------------------------------------------------
// -------------------------------------------------------------------------------------------------

namespace GPU
{
	// draws one batch of candidates with their phase-group-major cell sort keys
	__global__
	void K_GenerateSurfaceCandidates(
		const SurfaceTriangleData* __restrict__ triangles,
		const uint32_t N_triangles,
		const double surfaceArea,
		const uint64_t seed,
		const uint64_t candidateBegin,
		const uint32_t N_batch,
		const SurfaceSampleGrid grid,
		// destinations
		float3* __restrict__ candidates,
		uint64_t* __restrict__ candidateSortKeys,
		uint32_t* __restrict__ cellCandidateIdxs)
	{
		const uint32_t batchIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (batchIdx >= N_batch) { return; }

		// draw three random inputs at the candidate's position in the seeded stream
		const uint64_t streamIdx = 3ull * (candidateBegin + batchIdx);
		const double areaTarget = Random01(seed, streamIdx) * surfaceArea;
		const float barycentricScale = sqrtf(static_cast<float>(Random01(seed, streamIdx + 1)));
		const float barycentricOffset = static_cast<float>(Random01(seed, streamIdx + 2));

		// choose a triangle proportional to its surface area
		uint32_t triangleLow = 0;
		uint32_t triangleHigh = N_triangles;
		while (triangleLow < triangleHigh)
		{
			const uint32_t triangleMid = triangleLow + (triangleHigh - triangleLow) / 2;
			if (triangles[triangleMid].cumulativeArea < areaTarget) { triangleLow = triangleMid + 1; }
			else { triangleHigh = triangleMid; }
		}
		const uint32_t triangleIdx = triangleLow == N_triangles ? N_triangles - 1 : triangleLow;

		// sample a uniform position on the selected triangle
		const float b1 = barycentricScale * (1.0f - barycentricOffset);
		const float3 candidate = MakeSurfacePoint(
			triangles[triangleIdx],
			make_float3(1.0f - barycentricScale, b1, barycentricScale - b1));
		const uint64_t cellKey = CellKeyOf(grid, candidate);

		candidates[batchIdx] = candidate;
		candidateSortKeys[batchIdx] = (static_cast<uint64_t>(PhaseGroup(cellKey)) << SAMPLE_PHASE_GROUP_SHIFT) | cellKey;
		cellCandidateIdxs[batchIdx] = batchIdx;
	}

	// finds per-phase-group cell ranges by binary search over the phase-group-major cell order
	__global__
	void K_FindSamplePhaseGroupBegins(
		const uint64_t* __restrict__ cellSortKeys,
		// destinations
		uint32_t* __restrict__ counters)
	{
		const uint32_t phaseGroup = threadIdx.x;
		if (phaseGroup > N_SAMPLE_PHASE_GROUPS) { return; }

		const uint64_t phaseGroupKey = static_cast<uint64_t>(phaseGroup) << SAMPLE_PHASE_GROUP_SHIFT;
		uint32_t cellLow = 0;
		uint32_t cellHigh = counters[SamplingCounter_N_batchCells];
		while (cellLow < cellHigh)
		{
			const uint32_t cellMid = cellLow + (cellHigh - cellLow) / 2;
			if (cellSortKeys[cellMid] < phaseGroupKey) { cellLow = cellMid + 1; }
			else { cellHigh = cellMid; }
		}
		counters[SamplingCounter_PhaseGroupBegins + phaseGroup] = cellLow;
	}

	// tests and inserts the round's candidate of every cell of one phase group
	__global__
	void K_SelectPhaseGroupCandidates(
		const SurfaceSampleGrid grid,
		const uint64_t* __restrict__ cellSortKeys,
		const uint32_t* __restrict__ cellCandidateBegins,
		const uint32_t* __restrict__ cellCandidateCounts,
		const uint32_t* __restrict__ cellCandidateIdxs,
		const float3* __restrict__ candidates,
		const uint64_t candidateBegin,
		const uint32_t sweepBegin,
		const uint32_t sweepEnd,
		const uint32_t candidateRound,
		const float minDistanceSqu)
	{
		const uint32_t cellIdx = sweepBegin + blockIdx.x * blockDim.x + threadIdx.x;
		if (cellIdx >= sweepEnd) { return; }
		if (candidateRound >= cellCandidateCounts[cellIdx]) { return; }

		const uint32_t batchIdx = cellCandidateIdxs[cellCandidateBegins[cellIdx] + candidateRound];
		const float3 candidate = candidates[batchIdx];
		const uint64_t cellKey = cellSortKeys[cellIdx] & SAMPLE_CELL_KEY_MASK;
		if (AnyNearby(grid, candidate, cellKey, 1, minDistanceSqu, false)) { return; }

		InsertSample(grid, cellKey, candidate, candidateBegin + batchIdx);
	}

	// reinserts the cells of an old cell table into the grid's cell table
	__global__
	void K_RehashSampleCellTable(
		const uint64_t* __restrict__ oldCellKeys,
		const uint32_t* __restrict__ oldCellHeads,
		const uint64_t N_oldSlots,
		const SurfaceSampleGrid grid)
	{
		const uint64_t oldSlotIdx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		if (oldSlotIdx >= N_oldSlots) { return; }

		const uint64_t cellKey = oldCellKeys[oldSlotIdx];
		if (cellKey == EMPTY_SAMPLE_CELL_KEY) { return; }

		uint64_t slotIdx = HomeSlot(cellKey, grid.N_slots);
		while (atomicCAS(
			reinterpret_cast<unsigned long long*>(grid.cellKeys + slotIdx),
			static_cast<unsigned long long>(EMPTY_SAMPLE_CELL_KEY),
			static_cast<unsigned long long>(cellKey)) != EMPTY_SAMPLE_CELL_KEY)
		{
			if (++slotIdx == grid.N_slots) { slotIdx = 0; }
		}
		grid.cellHeads[slotIdx] = oldCellHeads[oldSlotIdx];
	}

} // namespace GPU

// -------------------------------------------------------------------------------------------------
// --- [ coverage repair ] -------------------------------------------------------------------------
// -------------------------------------------------------------------------------------------------

namespace GPU
{
	// flags the probes of one batch without an accepted sample within the probe target distance
	__global__
	void K_TestCoverageProbes(
		const SurfaceSampleGrid grid,
		const SurfaceTriangleData* __restrict__ triangles,
		const uint64_t* __restrict__ triangleProbeBegins,
		const uint32_t* __restrict__ triangleSubdivisions,
		const uint32_t N_triangles,
		const uint64_t probeBegin,
		const uint32_t N_batch,
		const int32_t cellQueryReach,
		const float probeTargetDistanceSqu,
		// destinations
		uint8_t* __restrict__ uncoveredFlags)
	{
		const uint32_t batchIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (batchIdx >= N_batch) { return; }

		const ProbeLatticePoint point = LocateProbe(
			probeBegin + batchIdx, triangleProbeBegins, triangleSubdivisions, N_triangles);
		const float3 probe = MakeProbe(triangles[point.triangleIdx], point);
		const bool isCovered = AnyNearby(
			grid, probe, CellKeyOf(grid, probe), cellQueryReach, probeTargetDistanceSqu, true);
		uncoveredFlags[batchIdx] = isCovered ? 0 : 1;
	}

	// rechecks and inserts repairs in stable probe order, single thread
	__global__
	void K_RepairCoverageProbes(
		const SurfaceSampleGrid grid,
		const SurfaceTriangleData* __restrict__ triangles,
		const uint64_t* __restrict__ triangleProbeBegins,
		const uint32_t* __restrict__ triangleSubdivisions,
		const uint32_t N_triangles,
		const uint64_t probeBegin,
		const uint32_t* __restrict__ uncoveredProbeOffsets,
		const uint32_t N_uncoveredProbes,
		const uint64_t N_candidates,
		const int32_t cellQueryReach,
		const float probeTargetDistanceSqu)
	{
		for (uint32_t uncoveredIdx = 0; uncoveredIdx < N_uncoveredProbes; uncoveredIdx++)
		{
			const uint64_t probeIdx = probeBegin + uncoveredProbeOffsets[uncoveredIdx];
			const ProbeLatticePoint point = LocateProbe(
				probeIdx, triangleProbeBegins, triangleSubdivisions, N_triangles);
			const float3 probe = MakeProbe(triangles[point.triangleIdx], point);
			const uint64_t cellKey = CellKeyOf(grid, probe);
			if (AnyNearby(grid, probe, cellKey, cellQueryReach, probeTargetDistanceSqu, true)) { continue; }

			InsertSample(grid, cellKey, probe, N_candidates + probeIdx);
			grid.counters[SamplingCounter_N_repairs]++;
		}
	}

} // namespace GPU

// -------------------------------------------------------------------------------------------------
// --- [ sample ordering ] -------------------------------------------------------------------------
// -------------------------------------------------------------------------------------------------

namespace GPU
{
	// initial sample order, every sample at its own index
	__global__
	void K_FillSampleOrder(
		const uint32_t N_samples,
		// destinations
		uint32_t* __restrict__ sampleOrder)
	{
		const uint32_t sampleIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (sampleIdx >= N_samples) { return; }

		sampleOrder[sampleIdx] = sampleIdx;
	}

	// copies the samples into their sorted order
	__global__
	void K_GatherSamples(
		const float3* __restrict__ samples,
		const uint32_t* __restrict__ sampleOrder,
		const uint32_t N_samples,
		// destinations
		float3* __restrict__ orderedSamples)
	{
		const uint32_t sampleIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (sampleIdx >= N_samples) { return; }

		orderedSamples[sampleIdx] = samples[sampleOrder[sampleIdx]];
	}

} // namespace GPU

// -------------------------------------------------------------------------------------------------
// --- [ kernel launchers ] ------------------------------------------------------------------------
// -------------------------------------------------------------------------------------------------

namespace GPU
{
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
		uint32_t* cellCandidateIdxs)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_batch + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_GenerateSurfaceCandidates<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			triangles, N_triangles, surfaceArea, seed, candidateBegin, N_batch, grid,
			candidates, candidateSortKeys, cellCandidateIdxs);

		GPU::CheckLastKernel("K_GenerateSurfaceCandidates()");
	}

	void Launch_FindSamplePhaseGroupBegins(
		const uint64_t* cellSortKeys,
		cudaStream_t stream,
		// destinations
		uint32_t* counters)
	{
		// one thread per phase group begin and one for the end of the last group
		K_FindSamplePhaseGroupBegins<<<1, N_SAMPLE_PHASE_GROUPS + 1, 0, stream>>>(
			cellSortKeys, counters);

		GPU::CheckLastKernel("K_FindSamplePhaseGroupBegins()");
	}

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
		cudaStream_t stream)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (sweepEnd - sweepBegin + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_SelectPhaseGroupCandidates<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			grid, cellSortKeys, cellCandidateBegins, cellCandidateCounts,
			cellCandidateIdxs, candidates, candidateBegin,
			sweepBegin, sweepEnd, candidateRound, minDistanceSqu);

		GPU::CheckLastKernel("K_SelectPhaseGroupCandidates()");
	}

	void Launch_RehashSampleCellTable(
		const uint64_t* oldCellKeys,
		const uint32_t* oldCellHeads,
		const uint64_t N_oldSlots,
		const SurfaceSampleGrid& grid,
		cudaStream_t stream)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint64_t N_GRID_SIZE = (N_oldSlots + N_BLOCK_SIZE - 1ull) / N_BLOCK_SIZE;
		if (N_GRID_SIZE > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
		{
			throw std::runtime_error("Surface sampling kernel grid exceeds CUDA launch limits.");
		}

		K_RehashSampleCellTable<<<static_cast<uint32_t>(N_GRID_SIZE), N_BLOCK_SIZE, 0, stream>>>(
			oldCellKeys, oldCellHeads, N_oldSlots, grid);

		GPU::CheckLastKernel("K_RehashSampleCellTable()");
	}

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
		uint8_t* uncoveredFlags)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_batch + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_TestCoverageProbes<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			grid, triangles, triangleProbeBegins, triangleSubdivisions,
			N_triangles, probeBegin, N_batch, cellQueryReach, probeTargetDistanceSqu,
			uncoveredFlags);

		GPU::CheckLastKernel("K_TestCoverageProbes()");
	}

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
		cudaStream_t stream)
	{
		// repair in stable probe order over bounded launches
		for (uint32_t repairBegin = 0; repairBegin < N_uncoveredProbes; repairBegin += N_SAMPLE_REPAIR_LAUNCH)
		{
			K_RepairCoverageProbes<<<1, 1, 0, stream>>>(
				grid, triangles, triangleProbeBegins, triangleSubdivisions,
				N_triangles, probeBegin, uncoveredProbeOffsets + repairBegin,
				std::min(N_SAMPLE_REPAIR_LAUNCH, N_uncoveredProbes - repairBegin),
				N_candidates, cellQueryReach, probeTargetDistanceSqu);

			GPU::CheckLastKernel("K_RepairCoverageProbes()");
		}
	}

	void Launch_FillSampleOrder(
		const uint32_t N_samples,
		cudaStream_t stream,
		// destinations
		uint32_t* sampleOrder)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_samples + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_FillSampleOrder<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			N_samples, sampleOrder);

		GPU::CheckLastKernel("K_FillSampleOrder()");
	}

	void Launch_GatherSamples(
		const float3* samples,
		const uint32_t* sampleOrder,
		const uint32_t N_samples,
		cudaStream_t stream,
		// destinations
		float3* orderedSamples)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_samples + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_GatherSamples<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			samples, sampleOrder, N_samples, orderedSamples);

		GPU::CheckLastKernel("K_GatherSamples()");
	}

} // namespace GPU
