// neighbor_search.cpp

// external
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <span>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <string>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/parallel_scan.h>
#include <tbb/partitioner.h>
#include <utility>
#include <vector>

// internal
#include "cpu_backend.h"
#include "neighbor_lists.h"
#include "neighbor_search.h"
#include "source/base/helpers.h"
#include "source/simulation/CPU/simd.h"

#if defined(_MSC_VER)
#define RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define RESTRICT __restrict__
#else
#define RESTRICT
#endif



using namespace Sim;

namespace
{
	// gathers data in the order of sortedKeys into scratch, then swaps both vectors (or copies back)
	// TODO: rework this?
	template<typename TIdx, typename TData>
	void ApplyPermutation(
		const std::vector<TIdx>& sortedKeys,
		std::vector<TData>& data,
		std::vector<TData>& scratch,
		bool preserveDataCapacity = false)
	{
		// (capped at uint32_t to correspond to max particle count)
		const uint32_t N = static_cast<uint32_t>(sortedKeys.size());
		if (N == 0) { return; }

		assert(data.size() == N && "Permutation and data vector size mismatch");
		// (copying back only reads the first N elements, so the scratch never shrinks)
		if (preserveDataCapacity) { Base::ResizeGrowScratchVector(scratch, N); }
		else { scratch.resize(N); }

		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t i = r.begin(); i != r.end(); i++)
				{
					const uint32_t srcIdx = static_cast<uint32_t>(sortedKeys[i]);
					scratch[i] = data[srcIdx];
				}
			},
			tbb::auto_partitioner{}
		);

		if (preserveDataCapacity)
		{
			tbb::parallel_for(
				tbb::blocked_range<uint32_t>(0, N),
				[&](const tbb::blocked_range<uint32_t>& r)
				{
					for (uint32_t i = r.begin(); i != r.end(); i++)
					{
						data[i] = scratch[i];
					}
				},
				tbb::auto_partitioner{}
			);
		}
		else
		{
			data.swap(scratch);
		}
	}

	// gathers the three components of a vector field in one pass over the permutation,
	// so the sorted keys are streamed once instead of once per component
	template<typename TIdx, typename TData>
	void ApplyPermutation_Vec3(
		const std::vector<TIdx>& sortedKeys,
		std::vector<TData>& xData,
		std::vector<TData>& yData,
		std::vector<TData>& zData,
		std::vector<TData>& xScratch,
		std::vector<TData>& yScratch,
		std::vector<TData>& zScratch)
	{
		// (capped at uint32_t to correspond to max particle count)
		const uint32_t N = static_cast<uint32_t>(sortedKeys.size());
		if (N == 0) { return; }

		assert(xData.size() == N && "Permutation and data vector size mismatch");
		assert(yData.size() == N && "Permutation and data vector size mismatch");
		assert(zData.size() == N && "Permutation and data vector size mismatch");
		xScratch.resize(N);
		yScratch.resize(N);
		zScratch.resize(N);

		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t i = r.begin(); i != r.end(); i++)
				{
					const uint32_t srcIdx = static_cast<uint32_t>(sortedKeys[i]);
					xScratch[i] = xData[srcIdx];
					yScratch[i] = yData[srcIdx];
					zScratch[i] = zData[srcIdx];
				}
			},
			tbb::auto_partitioner{}
		);

		xData.swap(xScratch);
		yData.swap(yScratch);
		zData.swap(zScratch);
	}

	// checks whether the per-particle cell IDs are already in ascending order
	bool IsNonDecreasing(const std::span<const uint64_t> cellIds)
	{
		const uint32_t N = static_cast<uint32_t>(cellIds.size());
		if (N < 2) { return true; }

		return tbb::parallel_reduce(
			tbb::blocked_range<uint32_t>(1, N), true,
			[&](const tbb::blocked_range<uint32_t>& r, bool sorted) -> bool
			{
				for (uint32_t i = r.begin(); i != r.end() && sorted; i++)
				{
					sorted = cellIds[i - 1] <= cellIds[i];
				}
				return sorted;
			},
			[](const bool a, const bool b) -> bool { return a && b; },
			tbb::auto_partitioner{}
		);
	}

	inline int FloorToInt(float v) noexcept
	{
		int i = static_cast<int>(v);

		return (v < static_cast<float>(i)) ? (i - 1) : i;
	}

	inline uint32_t ValidLaneMask_SIMD(
		const uint32_t begin,
		const uint32_t end) noexcept
	{
		uint32_t mask = 0u;

		for (uint32_t i = begin; i < end; i++)
		{
			mask |= (1u << (i - begin));
		}

		return mask;
	}

	// merges the overlapping and adjacent ranges that query stencils leave behind
	// (the merged range covers the same particles as the ranges it replaces)
	template<typename TCellRanges>
	void MergeCellRanges(TCellRanges& ranges)
	{
		if (ranges.size() < 2) { return; }

		std::sort(ranges.begin(), ranges.end(),
			[](const auto& a, const auto& b) { return a.begin < b.begin; });

		auto mergedIt = ranges.begin();
		for (auto it = std::next(ranges.begin()); it != ranges.end(); it++)
		{
			// still inside the range being merged into
			if (it->begin <= mergedIt->end)
			{
				mergedIt->end = std::max(mergedIt->end, it->end);
				continue;
			}

			mergedIt++;
			*mergedIt = *it;
		}

		ranges.erase(std::next(mergedIt), ranges.end());
	}

	struct SceneAABB
	{
		float minX = std::numeric_limits<float>::max();
		float minY = std::numeric_limits<float>::max();
		float minZ = std::numeric_limits<float>::max();
		float maxX = std::numeric_limits<float>::lowest();
		float maxY = std::numeric_limits<float>::lowest();
		float maxZ = std::numeric_limits<float>::lowest();
	};

	// merges one AABB into another (default bounds are the identity, so an empty one is a no-op)
	inline void MergeSceneAABB(SceneAABB& dst, const SceneAABB& src)
	{
		dst.minX = std::min(dst.minX, src.minX);
		dst.minY = std::min(dst.minY, src.minY);
		dst.minZ = std::min(dst.minZ, src.minZ);
		dst.maxX = std::max(dst.maxX, src.maxX);
		dst.maxY = std::max(dst.maxY, src.maxY);
		dst.maxZ = std::max(dst.maxZ, src.maxZ);
	}

	// reduces the positions of one particle class into its occupied AABB
	inline SceneAABB ComputeSceneAABB_ParticleClass(
		const float* xPos, const float* yPos, const float* zPos, uint32_t N)
	{
		return tbb::parallel_reduce(
			tbb::blocked_range<uint32_t>(0, N),
			SceneAABB{},
			[&](const tbb::blocked_range<uint32_t>& r, SceneAABB classAABB) -> SceneAABB
			{
				for (uint32_t i = r.begin(); i != r.end(); i++)
				{
					const float x = xPos[i];
					const float y = yPos[i];
					const float z = zPos[i];

					classAABB.minX = std::min(classAABB.minX, x);
					classAABB.minY = std::min(classAABB.minY, y);
					classAABB.minZ = std::min(classAABB.minZ, z);
					classAABB.maxX = std::max(classAABB.maxX, x);
					classAABB.maxY = std::max(classAABB.maxY, y);
					classAABB.maxZ = std::max(classAABB.maxZ, z);
				}

				return classAABB;
			},
			[](SceneAABB a, const SceneAABB& b) -> SceneAABB
			{
				MergeSceneAABB(a, b);
				return a;
			},
			tbb::auto_partitioner{}
		);
	}

	inline SceneAABB ComputeSceneAABB_Combined(
		const float* xPosF, const float* yPosF, const float* zPosF, uint32_t N_F,
		const float* xPosB, const float* yPosB, const float* zPosB, uint32_t N_B,
		const float* xPosR, const float* yPosR, const float* zPosR, uint32_t N_R)
	{
		SceneAABB sceneAABB = ComputeSceneAABB_ParticleClass(xPosF, yPosF, zPosF, N_F);
		MergeSceneAABB(sceneAABB, ComputeSceneAABB_ParticleClass(xPosB, yPosB, zPosB, N_B));
		MergeSceneAABB(sceneAABB, ComputeSceneAABB_ParticleClass(xPosR, yPosR, zPosR, N_R));

		return sceneAABB;
	}

	// clips the scene AABB to the simulation domain (an empty domain extent clips nothing)
	inline void ClipSceneAABB_ToSimDomain(
		SceneAABB& sceneAABB,
		const glm::vec3& simDomainMin,
		const glm::vec3& simDomainMax)
	{
		if (simDomainMax.x <= simDomainMin.x ||
			simDomainMax.y <= simDomainMin.y ||
			simDomainMax.z <= simDomainMin.z) { return; }

		// clamping every bound keeps the AABB well formed, even with all particles on one side
		sceneAABB.minX = std::clamp(sceneAABB.minX, simDomainMin.x, simDomainMax.x);
		sceneAABB.minY = std::clamp(sceneAABB.minY, simDomainMin.y, simDomainMax.y);
		sceneAABB.minZ = std::clamp(sceneAABB.minZ, simDomainMin.z, simDomainMax.z);
		sceneAABB.maxX = std::clamp(sceneAABB.maxX, simDomainMin.x, simDomainMax.x);
		sceneAABB.maxY = std::clamp(sceneAABB.maxY, simDomainMin.y, simDomainMax.y);
		sceneAABB.maxZ = std::clamp(sceneAABB.maxZ, simDomainMin.z, simDomainMax.z);
	}

	constexpr uint64_t N_COMPACT_CELL_TABLE_CHUNK = 4096;

	// finds the start of every cell run in the sorted per-particle cell ID array
	// using a "parallel count -> prefix sum -> parallel fill" pipeline
	// (runStartCounts_ByChunk is caller-owned scratch and is overwritten on every call)
	void BuildCompactCellTable(
		const std::span<const uint64_t> cellId,
		const uint32_t particleLocalIdxOffset,
		std::vector<uint64_t>& uniqueCellId,
		std::vector<uint32_t>& cellStartIdx,
		std::vector<uint32_t>& runStartCounts_ByChunk)
	{
		// (particle counts are capped at uint32_t, so cell counts and start indices are too)
		const uint64_t N = cellId.size();
		if (N == 0)
		{
			uniqueCellId.clear();
			cellStartIdx.clear();
			return;
		}

		const uint64_t N_chunks = (N + N_COMPACT_CELL_TABLE_CHUNK - 1)
								/ N_COMPACT_CELL_TABLE_CHUNK;
		Base::ResizeGrowScratchVector(runStartCounts_ByChunk, N_chunks);

		// count cell run starts per chunk without shared counters
		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, N_chunks),
			[&](const tbb::blocked_range<uint64_t>& r)
			{
				for (uint64_t chunkIdx = r.begin(); chunkIdx != r.end(); chunkIdx++)
				{
					const uint64_t beginIdx = chunkIdx * N_COMPACT_CELL_TABLE_CHUNK;
					const uint64_t endIdx = std::min(beginIdx + N_COMPACT_CELL_TABLE_CHUNK, N);

					// the very first particle always starts the first cell run
					uint32_t N_runStarts = (beginIdx == 0) ? 1u : 0u;

					const uint64_t firstIdx = (beginIdx == 0) ? 1u : beginIdx;
					for (uint64_t i = firstIdx; i != endIdx; i++)
					{
						if (cellId[i] != cellId[i - 1]) { N_runStarts++; }
					}

					runStartCounts_ByChunk[chunkIdx] = N_runStarts;
				}
			},
			tbb::auto_partitioner{}
		);

		// prefix chunk-local run start counts so each worker fills a disjoint output range
		uint32_t N_cells = 0;
		for (uint64_t chunkIdx = 0; chunkIdx != N_chunks; chunkIdx++)
		{
			const uint32_t N_runStarts = runStartCounts_ByChunk[chunkIdx];
			runStartCounts_ByChunk[chunkIdx] = N_cells; // now the chunk's write offset
			N_cells += N_runStarts;
		}

		// (not cleared before, so a stable cell count avoids re-initializing the storage)
		uniqueCellId.resize(N_cells);
		cellStartIdx.resize(static_cast<uint64_t>(N_cells) + 1ull); // +1 for sentinel

		// fill the compact cell array while preserving the sorted cell run order
		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, N_chunks),
			[&](const tbb::blocked_range<uint64_t>& r)
			{
				for (uint64_t chunkIdx = r.begin(); chunkIdx != r.end(); chunkIdx++)
				{
					const uint64_t beginIdx = chunkIdx * N_COMPACT_CELL_TABLE_CHUNK;
					const uint64_t endIdx = std::min(beginIdx + N_COMPACT_CELL_TABLE_CHUNK, N);
					uint32_t writeIdx = runStartCounts_ByChunk[chunkIdx];

					// must mirror the counting pass exactly,
					// or the chunk write offsets do not line up
					if (beginIdx == 0)
					{
						cellStartIdx[writeIdx] = particleLocalIdxOffset;
						uniqueCellId[writeIdx] = cellId[0];
						writeIdx++;
					}

					// TODO: use uint32_t instead?
					const uint64_t firstIdx = (beginIdx == 0) ? 1u : beginIdx;
					for (uint64_t i = firstIdx; i != endIdx; i++)
					{
						// still inside the same cell
						if (cellId[i] == cellId[i - 1]) { continue; }

						cellStartIdx[writeIdx] = particleLocalIdxOffset
											   + static_cast<uint32_t>(i);
						uniqueCellId[writeIdx] = cellId[i];
						writeIdx++;
					}
				}
			},
			tbb::auto_partitioner{}
		);

		// end of the last cell's range as sentinel
		cellStartIdx[N_cells] = particleLocalIdxOffset + static_cast<uint32_t>(N);
	}

	// (larger than the cell table chunk, so the digit-count matrix stays compact)
	constexpr uint64_t N_RADIX_SORT_CHUNK = 65536;
	constexpr uint32_t N_RADIX_SORT_BITS = 8;
	constexpr uint32_t N_RADIX_SORT_BINS = 1u << N_RADIX_SORT_BITS;
	using RadixDigitCounts = std::array<uint32_t, N_RADIX_SORT_BINS>;

	// number of significant bits in the Morton cell IDs of a cell frame,
	// plus one bit that keeps the out-of-frame cell ID above every in-frame one
	uint32_t CellIdKeyBits(const CellCoordFrame& frame) noexcept
	{
		return MortonCellIdBits(frame) + 1u;
	}

	// sorts the particle permutation by cell ID using a stable LSD radix sort
	// with a "parallel count -> prefix sum -> parallel scatter" pipeline per digit
	// (the cell IDs are carried along, so every pass reads them sequentially instead of
	// gathering them through the permutation, and both scratches are overwritten)
	void SortParticleOrderByCellId(
		const std::span<uint64_t> cellId,
		const std::span<uint32_t> particleOrder,
		std::vector<uint64_t>& cellIdScratch,
		std::vector<uint32_t>& particleOrderScratch,
		std::vector<uint32_t>& digitCounts_ByChunk,
		const uint32_t N_keyBits)
	{
		// (particle counts are capped at uint32_t, so digit counts and write offsets are too)
		const uint64_t N = cellId.size();
		if (N < 2) { return; }

		assert(particleOrder.size() == N && "Permutation and cell ID vector size mismatch");
		Base::ResizeGrowScratchVector(cellIdScratch, N);
		Base::ResizeGrowScratchVector(particleOrderScratch, N);

		const uint64_t N_chunks = (N + N_RADIX_SORT_CHUNK - 1) / N_RADIX_SORT_CHUNK;

		// out-of-frame cell IDs sort behind every in-frame one without sorting all 64 bits
		const uint64_t outOfFrameKey = 1ull << (N_keyBits - 1u);

		std::span<uint64_t> srcCellId = cellId;
		std::span<uint32_t> srcOrder = particleOrder;
		std::span<uint64_t> dstCellId = std::span<uint64_t>(cellIdScratch).first(N);
		std::span<uint32_t> dstOrder = std::span<uint32_t>(particleOrderScratch).first(N);

		for (uint32_t shift = 0; shift < N_keyBits; shift += N_RADIX_SORT_BITS)
		{
			const uint64_t N_digitCounts = N_chunks * N_RADIX_SORT_BINS;
			Base::ResizeGrowScratchVector(digitCounts_ByChunk, N_digitCounts);

			// count digits per chunk without shared counters
			tbb::parallel_for(
				tbb::blocked_range<uint64_t>(0, N_chunks),
				[&](const tbb::blocked_range<uint64_t>& r)
				{
					for (uint64_t chunkIdx = r.begin(); chunkIdx != r.end(); chunkIdx++)
					{
						const uint64_t beginIdx = chunkIdx * N_RADIX_SORT_CHUNK;
						const uint64_t endIdx = std::min(beginIdx + N_RADIX_SORT_CHUNK, N);
						uint32_t* counts = &digitCounts_ByChunk[chunkIdx * N_RADIX_SORT_BINS];
						std::fill(counts, counts + N_RADIX_SORT_BINS, uint32_t{ 0 });

						for (uint64_t i = beginIdx; i != endIdx; i++)
						{
							const uint64_t key = std::min(srcCellId[i], outOfFrameKey);
							counts[(key >> shift) & (N_RADIX_SORT_BINS - 1)]++;
						}
					}
				},
				tbb::auto_partitioner{}
			);

			// prefix each digit across chunks, so particles with an equal
			// cell ID keep their relative order and the sort stays stable
			const RadixDigitCounts digitTotals = tbb::parallel_scan(
				tbb::blocked_range<uint64_t>(0, N_chunks),
				RadixDigitCounts{},
				[&](const tbb::blocked_range<uint64_t>& r,
					RadixDigitCounts prefix,
					const bool isFinalScan)
				{
					for (uint64_t chunkIdx = r.begin(); chunkIdx != r.end(); chunkIdx++)
					{
						uint32_t* counts = &digitCounts_ByChunk[chunkIdx * N_RADIX_SORT_BINS];
						for (uint32_t digit = 0; digit != N_RADIX_SORT_BINS; digit++)
						{
							const uint32_t N_digit = counts[digit];
							if (isFinalScan) { counts[digit] = prefix[digit]; }
							prefix[digit] += N_digit;
						}
					}

					return prefix;
				},
				[](RadixDigitCounts lhs, const RadixDigitCounts& rhs)
				{
					for (uint32_t digit = 0; digit != N_RADIX_SORT_BINS; digit++)
					{
						lhs[digit] += rhs[digit];
					}
					return lhs;
				},
				tbb::auto_partitioner{}
			);

			RadixDigitCounts digitWriteBase{};
			uint32_t writeIdx = 0;
			for (uint32_t digit = 0; digit != N_RADIX_SORT_BINS; digit++)
			{
				digitWriteBase[digit] = writeIdx;
				writeIdx += digitTotals[digit];
			}

			// scatter cell IDs and particle indices into their digit buckets
			tbb::parallel_for(
				tbb::blocked_range<uint64_t>(0, N_chunks),
				[&](const tbb::blocked_range<uint64_t>& r)
				{
					for (uint64_t chunkIdx = r.begin(); chunkIdx != r.end(); chunkIdx++)
					{
						const uint64_t beginIdx = chunkIdx * N_RADIX_SORT_CHUNK;
						const uint64_t endIdx = std::min(beginIdx + N_RADIX_SORT_CHUNK, N);
						uint32_t* offsets = &digitCounts_ByChunk[chunkIdx * N_RADIX_SORT_BINS];

						// must mirror the counting pass exactly,
						// or the chunk write offsets do not line up
						for (uint64_t i = beginIdx; i != endIdx; i++)
						{
							const uint64_t cellIdValue = srcCellId[i];
							const uint64_t key = std::min(cellIdValue, outOfFrameKey);
							const uint32_t digit = static_cast<uint32_t>(
								(key >> shift) & (N_RADIX_SORT_BINS - 1));
							uint32_t& offsetInDigit = offsets[digit];
							const uint32_t outputIdx = digitWriteBase[digit] + offsetInDigit;

							dstCellId[outputIdx] = cellIdValue;
							dstOrder[outputIdx] = srcOrder[i];
							offsetInDigit++;
						}
					}
				},
				tbb::auto_partitioner{}
			);

			std::swap(srcCellId, dstCellId);
			std::swap(srcOrder, dstOrder);
		}

		// an odd pass count leaves the sorted result in the scratch buffers
		if (srcCellId.data() != cellId.data())
		{
			tbb::parallel_for(
				tbb::blocked_range<uint64_t>(0, N),
				[&](const tbb::blocked_range<uint64_t>& r)
				{
					for (uint64_t i = r.begin(); i != r.end(); i++)
					{
						cellId[i] = srcCellId[i];
						particleOrder[i] = srcOrder[i];
					}
				},
				tbb::auto_partitioner{}
			);
		}
	}

	// state machine of the 3D Hilbert curve of Skilling's transpose algorithm, one or two grid levels per step
	// (state is one of 6 axis permutations * 8 reflections, step yields the transposed index bits of its levels)
	struct HilbertCurveTables
	{
		std::array<uint8_t, 48 * 8> bits1{};
		std::array<uint8_t, 48 * 8> next1{};
		std::array<uint8_t, 48 * 64> bits2{};
		std::array<uint8_t, 48 * 64> next2{};
		std::array<uint8_t, 48 * 8> octant1{}; // inverse of bits1
		std::array<uint8_t, 48 * 64> octants2{}; // inverse of bits2

		HilbertCurveTables()
		{
			constexpr uint8_t perms[6][3] = { {0,1,2}, {0,2,1}, {1,0,2}, {1,2,0}, {2,0,1}, {2,1,0} };
			const auto PermIdx = [&](const uint8_t* perm)
			{
				uint32_t k = 0;
				while (perms[k][0] != perm[0] || perms[k][1] != perm[1] || perms[k][2] != perm[2]) { k++; }
				return k;
			};

			for (uint32_t state = 0; state < 48; state++)
			{
				for (uint32_t octant = 0; octant < 8; octant++)
				{
					uint8_t perm[3] = { perms[state / 8][0], perms[state / 8][1], perms[state / 8][2] };
					uint32_t flip = state % 8;
					uint32_t bits = 0;
					for (uint32_t axis = 0; axis < 3; axis++)
					{
						bits |= (((octant >> perm[axis]) & 1u) ^ ((flip >> axis) & 1u)) << axis;
					}

					// invert and exchange steps acting on the lower levels
					for (uint32_t axis = 0; axis < 3; axis++)
					{
						if ((bits >> axis) & 1u)
						{
							flip ^= 1u;
						}
						else if (axis != 0)
						{
							std::swap(perm[0], perm[axis]);
							const uint32_t flip0 = flip & 1u;
							const uint32_t flipAxis = (flip >> axis) & 1u;
							flip = (flip & ~(1u | (1u << axis))) | flipAxis | (flip0 << axis);
						}
					}

					bits1[state * 8 + octant] = static_cast<uint8_t>(bits);
					next1[state * 8 + octant] = static_cast<uint8_t>(PermIdx(perm) * 8 + flip);
				}
			}

			for (uint32_t state = 0; state < 48; state++)
			{
				for (uint32_t octants = 0; octants < 64; octants++)
				{
					const uint32_t idxHi = state * 8 + (octants >> 3);
					const uint32_t idxLo = next1[idxHi] * 8u + (octants & 7u);
					bits2[state * 64 + octants] = static_cast<uint8_t>((bits1[idxHi] << 3) | bits1[idxLo]);
					next2[state * 64 + octants] = next1[idxLo];
					octants2[state * 64 + bits2[state * 64 + octants]] = static_cast<uint8_t>(octants);
				}
				for (uint32_t octant = 0; octant < 8; octant++)
				{
					octant1[state * 8 + bits1[state * 8 + octant]] = static_cast<uint8_t>(octant);
				}
			}
		}
	};

	const HilbertCurveTables hilbertCurveTables;

	// adds the three bits of one grid level to the transposed index words
	inline void AddHilbertLevelBits(
		const uint32_t bits, const uint32_t level, uint32_t& word0, uint32_t& word1, uint32_t& word2) noexcept
	{
		word0 |= (bits & 1u) << level;
		word1 |= ((bits >> 1) & 1u) << level;
		word2 |= ((bits >> 2) & 1u) << level;
	}

	// fluid particles sort into the cells of a cell run by their position along this direction
	inline float CellRunProjection(
		const float x, const float y, const float z,
		const float xDir, const float yDir, const float zDir) noexcept
	{
		return x * xDir + y * yDir + z * zDir;
	}

} // namespace anonymous

void NeighborSearch_CellLinkedList_Compact_CPU::Init()
{
	cellSize_ = 0.0f;
	cellSizeInv_ = 0.0f;
	cellQueryReach_ = 1;
	cellFrame_ = {};
	cellFrameValid_ = false;
	cellIdsMatchCurrentParticleOrder_ = false;

	cellStartIdxF_.clear();
	cellIdF_.clear();
	particleOrderF_.clear();
	uniqueCellIdF_.clear();
	cellStartIdxHaloF_.clear();
	uniqueCellIdHaloF_.clear();

	cellStartIdxB_.clear();
	cellIdB_.clear();
	particleOrderB_.clear();
	uniqueCellIdB_.clear();
	cellStartIdxHaloB_.clear();
	uniqueCellIdHaloB_.clear();

	cellStartIdxR_.clear();
	cellIdR_.clear();
	particleOrderR_.clear();
	uniqueCellIdR_.clear();
	cellStartIdxHaloR_.clear();
	uniqueCellIdHaloR_.clear();

	N_blocksX_ = 0;
	N_blocksY_ = 0;
	N_blocksZ_ = 0;
	blockWords_.clear();
	blockCells_.clear();
	N_solverReOrdersF_ = 0;

	compactCellBuildScratch_.cellIds.clear();
	compactCellBuildScratch_.particleOrder.clear();
	compactCellBuildScratch_.chunkData.clear();
}

void NeighborSearch_CellLinkedList_Compact_CPU::Construct(const SimParams& params)
{
	const uint32_t N_F = be_.N_F_;
	const uint32_t N_B = be_.N_B_;
	const uint32_t N_R = be_.N_R_;

	if (N_F == 0 && N_B == 0 && N_R == 0)
	{
		SPDLOG_WARN("Cannot construct neighbor search for an empty simulation.");
		cellFrame_ = {};
		cellFrameValid_ = false;
		cellIdsMatchCurrentParticleOrder_ = false;

		cellStartIdxF_.clear();
		cellIdF_.clear();
		particleOrderF_.clear();
		uniqueCellIdF_.clear();
		cellStartIdxHaloF_.clear();
		uniqueCellIdHaloF_.clear();

		cellStartIdxB_.clear();
		cellIdB_.clear();
		particleOrderB_.clear();
		uniqueCellIdB_.clear();
		cellStartIdxHaloB_.clear();
		uniqueCellIdHaloB_.clear();

		cellStartIdxR_.clear();
		cellIdR_.clear();
		particleOrderR_.clear();
		uniqueCellIdR_.clear();
		cellStartIdxHaloR_.clear();
		uniqueCellIdHaloR_.clear();

		N_blocksX_ = 0;
		N_blocksY_ = 0;
		N_blocksZ_ = 0;
		blockWords_.clear();
		blockCells_.clear();

		compactCellBuildScratch_.cellIds.clear();
		compactCellBuildScratch_.particleOrder.clear();
		compactCellBuildScratch_.chunkData.clear();

		return;
	}

	const float cellSize = params.kernelRadius * params.gridCellSizeRatio;
	const float querySpanCells = Base::ApproxEqu(cellSize, 0.0f)
		? 0.0f : (params.kernelRadius / cellSize);
	const uint32_t cellQueryReach = Base::ApproxEqu(cellSize, 0.0f)
		? 1u : std::max<uint32_t>(1u,
			static_cast<uint32_t>(std::ceil(std::max(0.0f, querySpanCells - 1e-6f))));

	const bool cellSizeChanged = !Base::ApproxEqu(cellSize_, cellSize);
	const bool cellQueryReachChanged = (cellQueryReach_ != cellQueryReach);

	cellSize_ = cellSize;
	cellSizeInv_ = Base::ApproxEqu(cellSize, 0.0f)
		? 0.0f : (1.0f / cellSize);
	cellQueryReach_ = cellQueryReach;

	const bool cellFrameInvalidated = cellSizeChanged || cellQueryReachChanged;
	if (cellFrameInvalidated) { cellFrameValid_ = false; }

	// if DataReOrder() already computed and permuted the per-particle cell IDs for
	// this step, then they can be reused directly here and no re-computation is needed
	const bool canReuseCellIds =
		!cellFrameInvalidated
		&& cellIdsMatchCurrentParticleOrder_
		&& cellIdF_.size() == N_F
		&& cellIdB_.size() == N_B
		&& cellIdR_.size() == N_R;

	// re-usable cell IDs imply a current cell frame, because DataReOrder() built them under it
	if (!canReuseCellIds) { UpdateCellFrame(); }

	// --- [ cell coordinates and indices for fluid, boundary, and rigid particles ] ------------------

	// fluid
	if (!canReuseCellIds)
	{
		cellIdF_.resize(N_F);
		cellIdB_.resize(N_B);
		cellIdR_.resize(N_R);

		if (N_F > 0)
		{
			tbb::parallel_for(tbb::blocked_range<uint32_t>(0, N_F),
				[&](const tbb::blocked_range<uint32_t>& r)
				{
					for (uint32_t i = r.begin(); i != r.end(); i++)
					{
						// compute cell coordinates
						const int cx = FloorToInt(be_.xPosF_[i] * cellSizeInv_);
						const int cy = FloorToInt(be_.yPosF_[i] * cellSizeInv_);
						const int cz = FloorToInt(be_.zPosF_[i] * cellSizeInv_);

						// particles outside the frame left the domain and stay out of the grid
						cellIdF_[i] = IsInsideCellFrame(cx, cy, cz)
							? MapToCellId_Hilbert(cx, cy, cz)
							: CELL_ID_OUT_OF_FRAME;
					}
				},
				tbb::auto_partitioner{}
			);
		}

		if (N_B > 0)
		{
			tbb::parallel_for(tbb::blocked_range<uint32_t>(0, N_B),
				[&](const tbb::blocked_range<uint32_t>& r)
				{
					for (uint32_t i = r.begin(); i != r.end(); i++)
					{
						// compute cell coordinates
						const int cx = FloorToInt(be_.xPosB_[i] * cellSizeInv_);
						const int cy = FloorToInt(be_.yPosB_[i] * cellSizeInv_);
						const int cz = FloorToInt(be_.zPosB_[i] * cellSizeInv_);

						cellIdB_[i] = IsInsideCellFrame(cx, cy, cz)
							? MapToCellId_Morton(cx, cy, cz)
							: CELL_ID_OUT_OF_FRAME;
					}
				},
				tbb::auto_partitioner{}
			);
		}

		if (N_R > 0)
		{
			tbb::parallel_for(tbb::blocked_range<uint32_t>(0, N_R),
				[&](const tbb::blocked_range<uint32_t>& r)
				{
					for (uint32_t i = r.begin(); i != r.end(); i++)
					{
						// compute cell coordinates
						const int cx = FloorToInt(be_.xPosR_[i] * cellSizeInv_);
						const int cy = FloorToInt(be_.yPosR_[i] * cellSizeInv_);
						const int cz = FloorToInt(be_.zPosR_[i] * cellSizeInv_);

						cellIdR_[i] = IsInsideCellFrame(cx, cy, cz)
							? MapToCellId_Morton(cx, cy, cz)
							: CELL_ID_OUT_OF_FRAME;
					}
				},
				tbb::auto_partitioner{}
			);
		}

		// cell IDs now correspond to the current particle order again
		cellIdsMatchCurrentParticleOrder_ = true;
	}

	// --- [ build compact cell list and fill in cell start indices ] ---------------------------------

	const uint32_t N_ownedF = be_.useDistributedParticleLayout_ ? be_.N_ownedF_ : N_F;
	const uint32_t N_ownedB = be_.useDistributedParticleLayout_ ? be_.N_ownedB_ : N_B;
	const uint32_t N_ownedR = be_.useDistributedParticleLayout_ ? be_.N_ownedR_ : N_R;
	const std::span<const uint64_t> cellIdsF = cellIdF_;
	const std::span<const uint64_t> cellIdsB = cellIdB_;
	const std::span<const uint64_t> cellIdsR = cellIdR_;

	// sort owned and halo particles separately to preserve [ owned ][ halo ] layout
	BuildCompactCellTable(
		cellIdsF.first(N_ownedF), 0, uniqueCellIdF_, cellStartIdxF_,
		compactCellBuildScratch_.chunkData);
	BuildCompactCellTable(
		cellIdsF.subspan(N_ownedF), N_ownedF,
		uniqueCellIdHaloF_, cellStartIdxHaloF_, compactCellBuildScratch_.chunkData);
	BuildCompactCellTable(
		cellIdsB.first(N_ownedB), 0, uniqueCellIdB_, cellStartIdxB_,
		compactCellBuildScratch_.chunkData);
	BuildCompactCellTable(
		cellIdsB.subspan(N_ownedB), N_ownedB,
		uniqueCellIdHaloB_, cellStartIdxHaloB_, compactCellBuildScratch_.chunkData);
	BuildCompactCellTable(
		cellIdsR.first(N_ownedR), 0, uniqueCellIdR_, cellStartIdxR_,
		compactCellBuildScratch_.chunkData);
	BuildCompactCellTable(
		cellIdsR.subspan(N_ownedR), N_ownedR,
		uniqueCellIdHaloR_, cellStartIdxHaloR_, compactCellBuildScratch_.chunkData);

	BuildCellBlockGrid();
}

inline uint32_t NeighborSearch_CellLinkedList_Compact_CPU::FindBlockSlot(const uint64_t block) const noexcept
{
	const BlockWord& word = blockWords_[block / 64u];
	const uint64_t blockBit = 1ull << (block % 64u);
	if ((word.occupiedBits & blockBit) == 0) { return EMPTY_32; }

	return word.slotBase + static_cast<uint32_t>(std::popcount(word.occupiedBits & (blockBit - 1u)));
}

void NeighborSearch_CellLinkedList_Compact_CPU::BuildCellBlockGrid()
{
	constexpr uint32_t blockMask = (1u << N_CELL_BLOCK_BITS) - 1u;
	N_blocksX_ = (cellFrame_.N_dimX + blockMask) >> N_CELL_BLOCK_BITS;
	N_blocksY_ = (cellFrame_.N_dimY + blockMask) >> N_CELL_BLOCK_BITS;
	N_blocksZ_ = (cellFrame_.N_dimZ + blockMask) >> N_CELL_BLOCK_BITS;
	const uint64_t N_blocks = static_cast<uint64_t>(N_blocksX_) * N_blocksY_ * N_blocksZ_;

	const uint64_t N_blockWords = (N_blocks + 63u) / 64u;
	blockWords_.resize(N_blockWords);
	tbb::parallel_for(tbb::blocked_range<uint64_t>(0, N_blockWords),
		[&](const tbb::blocked_range<uint64_t>& r)
		{
			std::fill(blockWords_.begin() + r.begin(), blockWords_.begin() + r.end(), BlockWord{});
		},
		tbb::auto_partitioner{});

	// grid position of every cell of every table, as block index * N_BLOCK_CELLS + cell index inside the block
	// (held in the sort scratch)
	const uint64_t cellOffsetHaloF = uniqueCellIdF_.size();
	const uint64_t cellOffsetB = cellOffsetHaloF + uniqueCellIdHaloF_.size();
	const uint64_t cellOffsetHaloB = cellOffsetB + uniqueCellIdB_.size();
	const uint64_t cellOffsetR = cellOffsetHaloB + uniqueCellIdHaloB_.size();
	const uint64_t cellOffsetHaloR = cellOffsetR + uniqueCellIdR_.size();
	const uint64_t N_cellsAll = cellOffsetHaloR + uniqueCellIdHaloR_.size();
	std::vector<uint64_t>& cellGridPos = compactCellBuildScratch_.cellIds;
	Base::ResizeGrowScratchVector(cellGridPos, N_cellsAll);

	// locates each cell by its ID, marking its block
	const auto LocateCells = [&](
		const std::vector<uint64_t>& uniqueCellIds, const uint64_t cellOffset, const bool isHilbertCellId)
	{
		tbb::parallel_for(tbb::blocked_range<uint32_t>(0, static_cast<uint32_t>(uniqueCellIds.size())),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t k = r.begin(); k != r.end(); k++)
				{
					if (uniqueCellIds[k] == CELL_ID_OUT_OF_FRAME)
					{
						cellGridPos[cellOffset + k] = EMPTY_64;
						continue;
					}

					uint32_t lx, ly, lz;
					if (isHilbertCellId) { MapCellIdToLocal_Hilbert(uniqueCellIds[k], lx, ly, lz); }
					else { MapCellIdToLocal_Morton(uniqueCellIds[k], lx, ly, lz); }
					assert(lx < cellFrame_.N_dimX && ly < cellFrame_.N_dimY && lz < cellFrame_.N_dimZ);

					const uint64_t block = (static_cast<uint64_t>(lz >> N_CELL_BLOCK_BITS) * N_blocksY_
						+ (ly >> N_CELL_BLOCK_BITS)) * N_blocksX_ + (lx >> N_CELL_BLOCK_BITS);
					const uint32_t cellInBlock = ((lz & blockMask) << (2 * N_CELL_BLOCK_BITS))
						| ((ly & blockMask) << N_CELL_BLOCK_BITS) | (lx & blockMask);
					cellGridPos[cellOffset + k] = block * N_BLOCK_CELLS + cellInBlock;
					std::atomic_ref<uint64_t> occupiedBits(blockWords_[block / 64u].occupiedBits);
					const uint64_t blockBit = 1ull << (block % 64u);
					if ((occupiedBits.load(std::memory_order_relaxed) & blockBit) == 0)
					{
						occupiedBits.fetch_or(blockBit, std::memory_order_relaxed);
					}
				}
			},
			tbb::auto_partitioner{});
	};

	// F cells are keyed by Hilbert index, B and R cells by Morton code
	LocateCells(uniqueCellIdF_, 0, true);
	LocateCells(uniqueCellIdHaloF_, cellOffsetHaloF, true);
	LocateCells(uniqueCellIdB_, cellOffsetB, false);
	LocateCells(uniqueCellIdHaloB_, cellOffsetHaloB, false);
	LocateCells(uniqueCellIdR_, cellOffsetR, false);
	LocateCells(uniqueCellIdHaloR_, cellOffsetHaloR, false);

	// numbers the occupied blocks in block order
	const uint32_t N_occupiedBlocks = tbb::parallel_scan(
		tbb::blocked_range<uint64_t>(0, N_blockWords), 0u,
		[&](const tbb::blocked_range<uint64_t>& r, uint32_t slot, const bool isFinalScan)
		{
			for (uint64_t blockWordIdx = r.begin(); blockWordIdx != r.end(); blockWordIdx++)
			{
				if (isFinalScan) { blockWords_[blockWordIdx].slotBase = slot; }
				slot += static_cast<uint32_t>(std::popcount(blockWords_[blockWordIdx].occupiedBits));
			}
			return slot;
		},
		[](const uint32_t a, const uint32_t b) { return a + b; });

	const uint64_t N_records = static_cast<uint64_t>(N_occupiedBlocks) * N_BLOCK_CELLS;
	Base::ResizeScratchVector(blockCells_, N_records, 5.0f);
	tbb::parallel_for(tbb::blocked_range<uint64_t>(0, N_records),
		[&](const tbb::blocked_range<uint64_t>& r)
		{
			std::fill(blockCells_.begin() + r.begin(), blockCells_.begin() + r.end(), CellRecord{});
		},
		tbb::auto_partitioner{});

	// record of the grid cell at a grid position
	const auto CellRecordAt = [&](const uint64_t gridPos) -> CellRecord&
	{
		const uint64_t slot = FindBlockSlot(gridPos / N_BLOCK_CELLS);
		return blockCells_[slot * N_BLOCK_CELLS + (gridPos % N_BLOCK_CELLS)];
	};

	// writes each cell's compact index into its record
	tbb::parallel_for(tbb::blocked_range<uint32_t>(0, static_cast<uint32_t>(uniqueCellIdF_.size())),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t k = r.begin(); k != r.end(); k++)
			{
				const uint64_t gridPos = cellGridPos[k];
				if (gridPos != EMPTY_64) { CellRecordAt(gridPos).cellIdxF = k; }
			}
		},
		tbb::auto_partitioner{});
	tbb::parallel_for(tbb::blocked_range<uint32_t>(0, static_cast<uint32_t>(uniqueCellIdHaloF_.size())),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t k = r.begin(); k != r.end(); k++)
			{
				const uint64_t gridPos = cellGridPos[cellOffsetHaloF + k];
				if (gridPos != EMPTY_64) { CellRecordAt(gridPos).haloCellIdxF = k; }
			}
		},
		tbb::auto_partitioner{});
	tbb::parallel_for(tbb::blocked_range<uint32_t>(0, static_cast<uint32_t>(uniqueCellIdB_.size())),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t k = r.begin(); k != r.end(); k++)
			{
				const uint64_t gridPos = cellGridPos[cellOffsetB + k];
				if (gridPos != EMPTY_64) { CellRecordAt(gridPos).cellIdxB = k; }
			}
		},
		tbb::auto_partitioner{});
	tbb::parallel_for(tbb::blocked_range<uint32_t>(0, static_cast<uint32_t>(uniqueCellIdHaloB_.size())),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t k = r.begin(); k != r.end(); k++)
			{
				const uint64_t gridPos = cellGridPos[cellOffsetHaloB + k];
				if (gridPos != EMPTY_64) { CellRecordAt(gridPos).haloCellIdxB = k; }
			}
		},
		tbb::auto_partitioner{});
	tbb::parallel_for(tbb::blocked_range<uint32_t>(0, static_cast<uint32_t>(uniqueCellIdR_.size())),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t k = r.begin(); k != r.end(); k++)
			{
				const uint64_t gridPos = cellGridPos[cellOffsetR + k];
				if (gridPos != EMPTY_64) { CellRecordAt(gridPos).cellIdxR = k; }
			}
		},
		tbb::auto_partitioner{});
	tbb::parallel_for(tbb::blocked_range<uint32_t>(0, static_cast<uint32_t>(uniqueCellIdHaloR_.size())),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t k = r.begin(); k != r.end(); k++)
			{
				const uint64_t gridPos = cellGridPos[cellOffsetHaloR + k];
				if (gridPos != EMPTY_64) { CellRecordAt(gridPos).haloCellIdxR = k; }
			}
		},
		tbb::auto_partitioner{});
}

void NeighborSearch_CellLinkedList_Compact_CPU::GatherBoxQueryRanges(
	const int cxBegin, const int cxEnd,
	const int cyBegin, const int cyEnd,
	const int czBegin, const int czEnd,
	boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesF,
	boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesB,
	boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesR) const
{
	// keeps the cell lookups in bounds for boxes reaching past the clipped frame
	const int cxLo = std::max(cxBegin, static_cast<int>(cellFrame_.cellOrigX));
	const int cyLo = std::max(cyBegin, static_cast<int>(cellFrame_.cellOrigY));
	const int czLo = std::max(czBegin, static_cast<int>(cellFrame_.cellOrigZ));
	const int cxHi = std::min(cxEnd,
		static_cast<int>(cellFrame_.cellOrigX) + static_cast<int>(cellFrame_.N_dimX) - 1);
	const int cyHi = std::min(cyEnd,
		static_cast<int>(cellFrame_.cellOrigY) + static_cast<int>(cellFrame_.N_dimY) - 1);
	const int czHi = std::min(czEnd,
		static_cast<int>(cellFrame_.cellOrigZ) + static_cast<int>(cellFrame_.N_dimZ) - 1);

	const int frameOrigX = static_cast<int>(cellFrame_.cellOrigX);
	const int frameOrigY = static_cast<int>(cellFrame_.cellOrigY);
	const int frameOrigZ = static_cast<int>(cellFrame_.cellOrigZ);

	// append a cell range, extending the previous one when the two are contiguous
	// (the query loops read a range as a plain particle index interval)
	const auto appendCellRange = [](auto& ranges, const CellRange& cellRange)
	{
		if (cellRange.begin >= cellRange.end) { return; }

		if (!ranges.empty() && ranges.back().end == cellRange.begin)
		{
			ranges.back().end = cellRange.end;
			return;
		}

		ranges.push_back(cellRange);
	};

	const auto CellRangeOf = [](const uint32_t cellIdx, const std::vector<uint32_t>& cellStartIdx)
	{
		return cellIdx == EMPTY_32 ? CellRange{} : CellRange{ cellStartIdx[cellIdx], cellStartIdx[cellIdx + 1] };
	};

	constexpr uint32_t blockMask = (1u << N_CELL_BLOCK_BITS) - 1u;
	for (int oz = czLo; oz <= czHi; oz++)
	{
		const uint32_t lz = static_cast<uint32_t>(oz - frameOrigZ);
		for (int oy = cyLo; oy <= cyHi; oy++)
		{
			const uint32_t ly = static_cast<uint32_t>(oy - frameOrigY);
			const uint64_t blockRow = (static_cast<uint64_t>(lz >> N_CELL_BLOCK_BITS) * N_blocksY_
				+ (ly >> N_CELL_BLOCK_BITS)) * N_blocksX_;
			const uint32_t cellRow = ((lz & blockMask) << (2 * N_CELL_BLOCK_BITS))
				| ((ly & blockMask) << N_CELL_BLOCK_BITS);
			for (int ox = cxLo; ox <= cxHi; ox++)
			{
				const uint32_t lx = static_cast<uint32_t>(ox - frameOrigX);
				const uint32_t slot = FindBlockSlot(blockRow + (lx >> N_CELL_BLOCK_BITS));
				if (slot == EMPTY_32) { continue; }

				const CellRecord& cell = blockCells_[
					static_cast<uint64_t>(slot) * N_BLOCK_CELLS + (cellRow | (lx & blockMask))];
				appendCellRange(rangesF, CellRangeOf(cell.cellIdxF, cellStartIdxF_));
				appendCellRange(rangesF, CellRangeOf(cell.haloCellIdxF, cellStartIdxHaloF_));
				appendCellRange(rangesB, CellRangeOf(cell.cellIdxB, cellStartIdxB_));
				appendCellRange(rangesB, CellRangeOf(cell.haloCellIdxB, cellStartIdxHaloB_));
				appendCellRange(rangesR, CellRangeOf(cell.cellIdxR, cellStartIdxR_));
				appendCellRange(rangesR, CellRangeOf(cell.haloCellIdxR, cellStartIdxHaloR_));
			}
		}
	}
}

void NeighborSearch_CellLinkedList_Compact_CPU::GatherCellQueryRanges(
	const int cx,
	const int cy,
	const int cz,
	boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesF,
	boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesB,
	boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesR) const
{
	const int cellQueryReach = static_cast<int>(cellQueryReach_);
	const int cxBegin = cx - cellQueryReach;
	const int cxEnd = cx + cellQueryReach;
	const int cyBegin = cy - cellQueryReach;
	const int cyEnd = cy + cellQueryReach;
	const int czBegin = cz - cellQueryReach;
	const int czEnd = cz + cellQueryReach;

	const int cxLo = std::max(cxBegin, static_cast<int>(cellFrame_.cellOrigX));
	const int cyLo = std::max(cyBegin, static_cast<int>(cellFrame_.cellOrigY));
	const int czLo = std::max(czBegin, static_cast<int>(cellFrame_.cellOrigZ));
	const int cxHi = std::min(cxEnd,
		static_cast<int>(cellFrame_.cellOrigX) + static_cast<int>(cellFrame_.N_dimX) - 1);
	const int cyHi = std::min(cyEnd,
		static_cast<int>(cellFrame_.cellOrigY) + static_cast<int>(cellFrame_.N_dimY) - 1);
	const int czHi = std::min(czEnd,
		static_cast<int>(cellFrame_.cellOrigZ) + static_cast<int>(cellFrame_.N_dimZ) - 1);
	if (cxLo > cxHi || cyLo > cyHi || czLo > czHi) { return; }

	GatherBoxQueryRanges(
		cxBegin, cxEnd, cyBegin, cyEnd, czBegin, czEnd,
		rangesF, rangesB, rangesR);
}

void NeighborSearch_CellLinkedList_Compact_CPU::GatherChunkQueryRanges(
	const uint32_t begin,
	const uint32_t end,
	const std::span<const uint64_t> cellIds,
	const float* xPos,
	const float* yPos,
	const float* zPos,
	boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesF,
	boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesB,
	boost::container::small_vector<CellRange, N_QUERY_CELL_INLINE>& rangesR) const
{
	rangesF.clear();
	rangesB.clear();
	rangesR.clear();

	// collect the distinct cells the chunk's particles sit in
	int cellX[CPU::N_SIMD_WIDTH]{};
	int cellY[CPU::N_SIMD_WIDTH]{};
	int cellZ[CPU::N_SIMD_WIDTH]{};
	uint32_t N_cells = 0;

	// sorted cell IDs keep a cell's particles adjacent, so only an ID change starts a new cell
	// (a chunk straddling the owned/halo boundary can repeat one, which the query tolerates)
	uint64_t previousCellId = EMPTY_64;

	// TODO: parallelize with TBB?
	for (uint32_t i = begin; i < end; i++)
	{
		const uint64_t cellId = cellIds[i];

		// particles that left the domain query no cells, the frame cannot address them
		if (cellId == CELL_ID_OUT_OF_FRAME) [[unlikely]] { continue; }
		if (cellId == previousCellId) { continue; }
		previousCellId = cellId;

		cellX[N_cells] = FloorToInt(xPos[i] * cellSizeInv_);
		cellY[N_cells] = FloorToInt(yPos[i] * cellSizeInv_);
		cellZ[N_cells] = FloorToInt(zPos[i] * cellSizeInv_);
		N_cells++;
	}

	if (N_cells == 0) { return; }

	// cell-coordinate box enclosing all of them
	int cxMin = cellX[0]; int cxMax = cellX[0];
	int cyMin = cellY[0]; int cyMax = cellY[0];
	int czMin = cellZ[0]; int czMax = cellZ[0];

	for (uint32_t cell = 1; cell < N_cells; cell++)
	{
		cxMin = std::min(cxMin, cellX[cell]); cxMax = std::max(cxMax, cellX[cell]);
		cyMin = std::min(cyMin, cellY[cell]); cyMax = std::max(cyMax, cellY[cell]);
		czMin = std::min(czMin, cellZ[cell]); czMax = std::max(czMax, cellZ[cell]);
	}

	const int cellQueryReach = static_cast<int>(cellQueryReach_);
	const uint64_t N_stencilSpan = 2ull * cellQueryReach_ + 1ull;
	const uint64_t N_stencilCells = N_stencilSpan * N_stencilSpan * N_stencilSpan;
	const uint64_t N_boxCells =
		(static_cast<uint64_t>(cxMax - cxMin) + N_stencilSpan) *
		(static_cast<uint64_t>(cyMax - cyMin) + N_stencilSpan) *
		(static_cast<uint64_t>(czMax - czMin) + N_stencilSpan);

	// one box sweep visits every cell once and needs no duplicate filtering, but Z-ordered cell IDs
	// can spread a chunk out, so only use if it is smaller than the per-cell stencils it replaces
	if (N_boxCells <= static_cast<uint64_t>(N_cells) * N_stencilCells)
	{
		GatherBoxQueryRanges(
			cxMin - cellQueryReach, cxMax + cellQueryReach,
			cyMin - cellQueryReach, cyMax + cellQueryReach,
			czMin - cellQueryReach, czMax + cellQueryReach,
			rangesF, rangesB, rangesR);
		return;
	}

	// spread-out cells keep their own stencils, whose overlaps have to be merged again
	for (uint32_t cell = 0; cell < N_cells; cell++)
	{
		GatherCellQueryRanges(
			cellX[cell], cellY[cell], cellZ[cell],
			rangesF, rangesB, rangesR);
	}

	MergeCellRanges(rangesF);
	MergeCellRanges(rangesB);
	MergeCellRanges(rangesR);
}

void NeighborSearch_CellLinkedList_Compact_CPU::Query_Count(const SimParams& params)
{
	{
		const float kernelRadiusSqu = params.kernelRadiusSqu;
		const uint32_t N_F = be_.N_F_;
		const uint32_t N_R = be_.N_R_;
		if (N_F == 0 && N_R == 0)
		{
			be_.neighborList_->PrepareFluidCountWrite(true);
			return;
		}

		// local references for fewer pointer indirections
		const float* RESTRICT xPosF = be_.xPosF_.data();
		const float* RESTRICT yPosF = be_.yPosF_.data();
		const float* RESTRICT zPosF = be_.zPosF_.data();
		const float* RESTRICT xPosB = be_.xPosB_.data();
		const float* RESTRICT yPosB = be_.yPosB_.data();
		const float* RESTRICT zPosB = be_.zPosB_.data();
		const float* RESTRICT xPosR = be_.xPosR_.data();
		const float* RESTRICT yPosR = be_.yPosR_.data();
		const float* RESTRICT zPosR = be_.zPosR_.data();
		const uint32_t* RESTRICT bodyIdR = be_.bodyIdR_.data();

		const uint32_t N_totalChunks = (N_F == 0u)
			? 0u : ((N_F - 1u) / CPU::N_SIMD_WIDTH) + 1u;
		const bool useSelectedFluidCenters = be_.useDistributedStepWork_;
		const uint32_t N_chunks = useSelectedFluidCenters
			? static_cast<uint32_t>(be_.pressureAccChunkIdxs_.size())
			: N_totalChunks;
		const CPU::Float32xSIMD kernelRadiusSquV = CPU::SetFloat32xSIMD(kernelRadiusSqu);

		// bit of each SIMD lane in a lane mask
		alignas(CPU::N_SIMD_ALIGNMENT) uint32_t laneBits[CPU::N_SIMD_WIDTH]{};
		for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH; lane++)
		{
			laneBits[lane] = 1u << lane;
		}
		const CPU::UInt32xSIMD laneBitsV = CPU::LoadUInt32xSIMD(laneBits);
		const CPU::UInt32xSIMD zeroU = CPU::SetUInt32xSIMD(0u);

		// the distributed chunk indices are unique and ascending, a full list spans every chunk
		be_.neighborList_->PrepareFluidCountWrite(N_chunks == N_totalChunks);

		const auto countFluidChunks = [&](const tbb::blocked_range<uint32_t>& range)
			{
				auto& queryMetaScratch = queryMetaScratch_.local();
				const float* const RESTRICT xPosNbrF = xPosF;
				const float* const RESTRICT yPosNbrF = yPosF;
				const float* const RESTRICT zPosNbrF = zPosF;
				const float* const RESTRICT xPosNbrB = xPosB;
				const float* const RESTRICT yPosNbrB = yPosB;
				const float* const RESTRICT zPosNbrB = zPosB;
				const float* const RESTRICT xPosNbrR = xPosR;
				const float* const RESTRICT yPosNbrR = yPosR;
				const float* const RESTRICT zPosNbrR = zPosR;
				auto& rangesF = queryMetaScratch.rangesF;
				auto& rangesB = queryMetaScratch.rangesB;
				auto& rangesR = queryMetaScratch.rangesR;

				for (uint32_t workIdx = range.begin(); workIdx != range.end(); workIdx++)
				{
					const uint32_t chunk = useSelectedFluidCenters
						? be_.pressureAccChunkIdxs_[workIdx] : workIdx;
					const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
					const uint32_t end = std::min(begin + CPU::N_SIMD_WIDTH, N_F);
					const CPU::Mask32xSIMD validLanes = CPU::ParticleFlagsMask32xSIMD(
						useSelectedFluidCenters
							? be_.pressureAccFluidParticleFlags_.data() : nullptr,
						begin, end);
					// lanes without a valid particle sit far outside every kernel radius and never hit
					// (finite, so the distance test stays exact without IEEE infinities)
					const CPU::Float32xSIMD farV = CPU::SetFloat32xSIMD(1e18f);
					const CPU::Float32xSIMD xi = CPU::SelectFloat32xSIMD(
						validLanes, CPU::LoadFloat32xSIMDPartial(xPosF, begin, end), farV);
					const CPU::Float32xSIMD yi = CPU::SelectFloat32xSIMD(
						validLanes, CPU::LoadFloat32xSIMDPartial(yPosF, begin, end), farV);
					const CPU::Float32xSIMD zi = CPU::SelectFloat32xSIMD(
						validLanes, CPU::LoadFloat32xSIMDPartial(zPosF, begin, end), farV);
					CPU::UInt32xSIMD cntFF = CPU::SetUInt32xSIMD(0u);
					CPU::UInt32xSIMD cntFB = CPU::SetUInt32xSIMD(0u);
					CPU::UInt32xSIMD cntFR = CPU::SetUInt32xSIMD(0u);
					uint32_t minRefFF = std::numeric_limits<uint32_t>::max();
					uint32_t minRefFB = std::numeric_limits<uint32_t>::max();
					uint32_t minRefFR = std::numeric_limits<uint32_t>::max();
					uint32_t maxRefFF = 0;
					uint32_t maxRefFB = 0;
					uint32_t maxRefFR = 0;
					uint32_t N_distinctFF = 0;
					// (one spare slot takes the candidates written past a full dictionary)
					uint32_t distinctFF[N_SELL_DICT_SIZE_MAX + 1];
					uint32_t distinctLaneMasksFF[N_SELL_DICT_SIZE_MAX + 1];

					GatherChunkQueryRanges(begin, end, cellIdF_, xPosF, yPosF, zPosF, rangesF, rangesB, rangesR);

					// FF count neighbors
					// (with the lanes of each distinct neighbor, the neighbor list writes dict chunks right away)
					// branch-free pass, every candidate is written to the next slot and only a hit keeps it
					for (const CellRange& cellRange : rangesF)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosNbrF[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosNbrF[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosNbrF[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const CPU::Mask32xSIMD hit = distSqu <= kernelRadiusSquV;

							const uint32_t hitLanes = CPU::MaskBits32xSIMD(hit);
							const uint32_t slot = std::min(N_distinctFF, N_SELL_DICT_SIZE_MAX);
							distinctFF[slot] = l;
							distinctLaneMasksFF[slot] = hitLanes;
							N_distinctFF += (hitLanes != 0u) ? 1u : 0u;
						}
					}

					// counts and index range from the kept slots, unless the dictionary overflowed
					if (N_distinctFF <= N_SELL_DICT_SIZE_MAX)
					{
						for (uint32_t n = 0; n < N_distinctFF; n++)
						{
							minRefFF = std::min(minRefFF, distinctFF[n]);
							maxRefFF = std::max(maxRefFF, distinctFF[n]);
							cntFF = CPU::AddMaskedOneUInt32xSIMD(cntFF, CPU::SelectMask32xSIMD(
								(CPU::SetUInt32xSIMD(distinctLaneMasksFF[n]) & laneBitsV) != zeroU));
						}
					}
					else
					{
						// overflowed dictionaries count every candidate
						N_distinctFF = 0;
						for (const CellRange& cellRange : rangesF)
						{
							for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
							{
								const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosNbrF[l]);
								const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosNbrF[l]);
								const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosNbrF[l]);
								const CPU::Float32xSIMD dx = xi - xj;
								const CPU::Float32xSIMD dy = yi - yj;
								const CPU::Float32xSIMD dz = zi - zj;
								const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
									xsimd::fma(dy, dy, dz * dz));
								const CPU::Mask32xSIMD hit = distSqu <= kernelRadiusSquV;

								const uint32_t hitLanes = CPU::MaskBits32xSIMD(hit);
								if (hitLanes != 0u)
								{
									minRefFF = std::min(minRefFF, l);
									maxRefFF = std::max(maxRefFF, l);
									if (N_distinctFF < N_SELL_DICT_SIZE_MAX)
									{
										distinctFF[N_distinctFF] = l;
										distinctLaneMasksFF[N_distinctFF] = hitLanes;
									}
									N_distinctFF++;
								}

								cntFF = CPU::AddMaskedOneUInt32xSIMD(cntFF, hit);
							}
						}
					}

					// FB count neighbors
					for (const CellRange& cellRange : rangesB)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosNbrB[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosNbrB[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosNbrB[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const CPU::Mask32xSIMD hit = distSqu <= kernelRadiusSquV;

							if (CPU::MaskBits32xSIMD(hit) != 0u)
							{
								minRefFB = std::min(minRefFB, l);
								maxRefFB = std::max(maxRefFB, l);
							}

							cntFB = CPU::AddMaskedOneUInt32xSIMD(cntFB, hit);
						}
					}

					// FR count neighbors
					for (const CellRange& cellRange : rangesR)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosNbrR[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosNbrR[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosNbrR[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const CPU::Mask32xSIMD hit = distSqu <= kernelRadiusSquV;
							if (CPU::MaskBits32xSIMD(hit) != 0u)
							{
								minRefFR = std::min(minRefFR, l);
								maxRefFR = std::max(maxRefFR, l);
							}
							cntFR = CPU::AddMaskedOneUInt32xSIMD(cntFR, hit);
						}
					}

					// commit final neighbor counts to backend storage
					alignas(CPU::N_SIMD_ALIGNMENT) uint32_t cntLanesFF[CPU::N_SIMD_WIDTH]{};
					alignas(CPU::N_SIMD_ALIGNMENT) uint32_t cntLanesFB[CPU::N_SIMD_WIDTH]{};
					alignas(CPU::N_SIMD_ALIGNMENT) uint32_t cntLanesFR[CPU::N_SIMD_WIDTH]{};
					cntFF.store_aligned(cntLanesFF);
					cntFB.store_aligned(cntLanesFB);
					cntFR.store_aligned(cntLanesFR);

					be_.neighborList_->CommitFluidChunkCounts(
						chunk,
						{ cntLanesFF, minRefFF, maxRefFF, N_distinctFF, distinctFF, distinctLaneMasksFF },
						{ cntLanesFB, minRefFB, maxRefFB },
						{ cntLanesFR, minRefFR, maxRefFR });
				}
			};
		// probe steps time the fluid source queries segment by segment
		be_.loadProbe_.RunSegments(Dist::LoadProbeList::Query, N_chunks, &Dist::LoadProbeSegmentSample::queryNs,
			[&](const uint32_t begin, const uint32_t end)
		{
			tbb::parallel_for(tbb::blocked_range<uint32_t>(begin, end), countFluidChunks, tbb::auto_partitioner{});
		});

		// rigid source queries, one SIMD chunk of rigid particles at a time
		// (distributed steps leave the halo lanes without neighbors)
		const uint32_t N_workR = be_.useDistributedStepWork_ ? be_.N_ownedR_ : N_R;
		const auto countRigidChunks = [&](const tbb::blocked_range<uint32_t>& range)
			{
				auto& queryMetaScratch = queryMetaScratch_.local();
				auto& rangesF = queryMetaScratch.rangesF;
				auto& rangesB = queryMetaScratch.rangesB;
				auto& rangesR = queryMetaScratch.rangesR;

				for (uint32_t chunk = range.begin(); chunk != range.end(); chunk++)
				{
					const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
					const uint32_t end = std::min(begin + CPU::N_SIMD_WIDTH, N_R);
					const uint32_t endWork = std::clamp(N_workR, begin, end);
					const CPU::Mask32xSIMD validLanes = CPU::ValidLaneMask32xSIMD(begin, endWork);
					// lanes without a valid particle sit far outside every kernel radius and never hit
					// (finite, so the distance test stays exact without IEEE infinities)
					const CPU::Float32xSIMD farV = CPU::SetFloat32xSIMD(1e18f);
					const CPU::Float32xSIMD xi = CPU::SelectFloat32xSIMD(
						validLanes, CPU::LoadFloat32xSIMDPartial(xPosR, begin, end), farV);
					const CPU::Float32xSIMD yi = CPU::SelectFloat32xSIMD(
						validLanes, CPU::LoadFloat32xSIMDPartial(yPosR, begin, end), farV);
					const CPU::Float32xSIMD zi = CPU::SelectFloat32xSIMD(
						validLanes, CPU::LoadFloat32xSIMDPartial(zPosR, begin, end), farV);
					const CPU::UInt32xSIMD bodyIdi = CPU::LoadUInt32xSIMDPartial(bodyIdR, begin, end);
					CPU::UInt32xSIMD cntRF = CPU::SetUInt32xSIMD(0u);
					CPU::UInt32xSIMD cntRB = CPU::SetUInt32xSIMD(0u);
					CPU::UInt32xSIMD cntRR = CPU::SetUInt32xSIMD(0u);
					uint32_t minRefRF = std::numeric_limits<uint32_t>::max();
					uint32_t minRefRB = std::numeric_limits<uint32_t>::max();
					uint32_t minRefRR = std::numeric_limits<uint32_t>::max();
					uint32_t maxRefRF = 0;
					uint32_t maxRefRB = 0;
					uint32_t maxRefRR = 0;

					GatherChunkQueryRanges(begin, endWork, cellIdR_, xPosR, yPosR, zPosR, rangesF, rangesB, rangesR);

					// RF count neighbors
					for (const CellRange& cellRange : rangesF)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosF[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosF[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosF[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const CPU::Mask32xSIMD hit = distSqu <= kernelRadiusSquV;

							if (CPU::MaskBits32xSIMD(hit) != 0u)
							{
								minRefRF = std::min(minRefRF, l);
								maxRefRF = std::max(maxRefRF, l);
							}

							cntRF = CPU::AddMaskedOneUInt32xSIMD(cntRF, hit);
						}
					}

					// RB count neighbors
					for (const CellRange& cellRange : rangesB)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosB[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosB[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosB[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const CPU::Mask32xSIMD hit = distSqu <= kernelRadiusSquV;

							if (CPU::MaskBits32xSIMD(hit) != 0u)
							{
								minRefRB = std::min(minRefRB, l);
								maxRefRB = std::max(maxRefRB, l);
							}

							cntRB = CPU::AddMaskedOneUInt32xSIMD(cntRB, hit);
						}
					}

					// RR count neighbors from other bodies
					for (const CellRange& cellRange : rangesR)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosR[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosR[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosR[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const CPU::Mask32xSIMD hit = (distSqu <= kernelRadiusSquV)
								& CPU::SelectMask32xSIMD(CPU::SetUInt32xSIMD(bodyIdR[l]) != bodyIdi);

							if (CPU::MaskBits32xSIMD(hit) != 0u)
							{
								minRefRR = std::min(minRefRR, l);
								maxRefRR = std::max(maxRefRR, l);
							}

							cntRR = CPU::AddMaskedOneUInt32xSIMD(cntRR, hit);
						}
					}

					// commit final neighbor counts to backend storage
					alignas(CPU::N_SIMD_ALIGNMENT) uint32_t cntLanesRF[CPU::N_SIMD_WIDTH]{};
					alignas(CPU::N_SIMD_ALIGNMENT) uint32_t cntLanesRB[CPU::N_SIMD_WIDTH]{};
					alignas(CPU::N_SIMD_ALIGNMENT) uint32_t cntLanesRR[CPU::N_SIMD_WIDTH]{};
					cntRF.store_aligned(cntLanesRF);
					cntRB.store_aligned(cntLanesRB);
					cntRR.store_aligned(cntLanesRR);

					be_.neighborList_->CommitRigidChunkCounts(
						chunk,
						{ cntLanesRF, minRefRF, maxRefRF },
						{ cntLanesRB, minRefRB, maxRefRB },
						{ cntLanesRR, minRefRR, maxRefRR });
				}
			};
		be_.loadProbe_.RunRigid([&]()
		{
			tbb::parallel_for(tbb::blocked_range<uint32_t>(0, be_.neighborList_->ChunkNumTotalRigid()), countRigidChunks, tbb::auto_partitioner{});
		});
	}
}

void NeighborSearch_CellLinkedList_Compact_CPU::Query_Fill(const SimParams& params)
{
	{
		const float kernelRadiusSqu = params.kernelRadiusSqu;
		const uint32_t N_F = be_.N_F_;
		const uint32_t N_R = be_.N_R_;
		if (N_F == 0 && N_R == 0) { return; }

		// local references for fewer pointer indirections
		const float* RESTRICT xPosF = be_.xPosF_.data();
		const float* RESTRICT yPosF = be_.yPosF_.data();
		const float* RESTRICT zPosF = be_.zPosF_.data();
		const float* RESTRICT xPosB = be_.xPosB_.data();
		const float* RESTRICT yPosB = be_.yPosB_.data();
		const float* RESTRICT zPosB = be_.zPosB_.data();
		const float* RESTRICT xPosR = be_.xPosR_.data();
		const float* RESTRICT yPosR = be_.yPosR_.data();
		const float* RESTRICT zPosR = be_.zPosR_.data();
		const uint32_t* RESTRICT bodyIdR = be_.bodyIdR_.data();

		const uint32_t N_totalChunks = (N_F == 0u)
			? 0u : ((N_F - 1u) / CPU::N_SIMD_WIDTH) + 1u;
		const bool useSelectedFluidCenters = be_.useDistributedStepWork_;
		const uint32_t N_chunks = useSelectedFluidCenters
			? static_cast<uint32_t>(be_.pressureAccChunkIdxs_.size())
			: N_totalChunks;
		const CPU::Float32xSIMD kernelRadiusSquV = CPU::SetFloat32xSIMD(kernelRadiusSqu);

		const auto fillFluidChunks = [&](const tbb::blocked_range<uint32_t>& range)
			{
				auto& queryMetaScratch = queryMetaScratch_.local();
				auto& rangesF = queryMetaScratch.rangesF;
				auto& rangesB = queryMetaScratch.rangesB;
				auto& rangesR = queryMetaScratch.rangesR;

				for (uint32_t workIdx = range.begin(); workIdx != range.end(); workIdx++)
				{
					const uint32_t chunk = useSelectedFluidCenters
						? be_.pressureAccChunkIdxs_[workIdx] : workIdx;
					const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
					const uint32_t end = std::min(begin + CPU::N_SIMD_WIDTH, N_F);
					uint32_t validMask = ValidLaneMask_SIMD(begin, end);
					if (useSelectedFluidCenters)
					{
						validMask = 0;
						for (uint32_t lane = 0; lane < end - begin; lane++)
						{
							if (be_.pressureAccFluidParticleFlags_[begin + lane] != 0)
							{
								validMask |= 1u << lane;
							}
						}
					}
					const CPU::Float32xSIMD xi = CPU::LoadFloat32xSIMDPartial(xPosF, begin, end);
					const CPU::Float32xSIMD yi = CPU::LoadFloat32xSIMDPartial(yPosF, begin, end);
					const CPU::Float32xSIMD zi = CPU::LoadFloat32xSIMDPartial(zPosF, begin, end);
					uint32_t writtenFF[CPU::N_SIMD_WIDTH]{};
					uint32_t writtenFB[CPU::N_SIMD_WIDTH]{};
					uint32_t writtenFR[CPU::N_SIMD_WIDTH]{};
					ChunkedSELLNeighborSpan_Write chunkFF = be_.neighborList_->FFChunkWrite(chunk);
					ChunkedSELLNeighborSpan_Write chunkFB = be_.neighborList_->FBChunkWrite(chunk);
					ChunkedSELLNeighborSpan_Write chunkFR = be_.neighborList_->FRChunkWrite(chunk);
					const bool isDictFF = chunkFF.dict != nullptr;

					// dict chunks are written by the count-query, so they only need their B and R neighbors
					if (isDictFF && chunkFB.pitch == 0u && chunkFR.pitch == 0u) { continue; }

					GatherChunkQueryRanges(begin, end, cellIdF_, xPosF, yPosF, zPosF, rangesF, rangesB, rangesR);

					// FF fill neighbor list
					if (!isDictFF)
					{
						for (const CellRange& cellRange : rangesF)
						{
							for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
							{
								const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosF[l]);
								const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosF[l]);
								const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosF[l]);
								const CPU::Float32xSIMD dx = xi - xj;
								const CPU::Float32xSIMD dy = yi - yj;
								const CPU::Float32xSIMD dz = zi - zj;
								const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
									xsimd::fma(dy, dy, dz * dz));
								const uint32_t mask =
									CPU::MaskBits32xSIMD(distSqu <= kernelRadiusSquV) & validMask;

								// padding lanes are already cleared, so only the matching lanes are visited
								for (uint32_t hitLanes = mask; hitLanes != 0u; hitLanes &= hitLanes - 1u)
								{
									const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitLanes));
									if (writtenFF[lane] >= chunkFF.pitch) [[unlikely]]
									{
										throw std::runtime_error(
											"CPU ChunkedSELL FF direct fill exceeded chunk pitch.");
									}

									chunkFF.StoreNeighbor(lane, writtenFF[lane], l);
									writtenFF[lane]++;
								}
							}
						}
					}

					// FB fill neighbor list
					for (const CellRange& cellRange : rangesB)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosB[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosB[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosB[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const uint32_t mask =
								CPU::MaskBits32xSIMD(distSqu <= kernelRadiusSquV) & validMask;

							// padding lanes are already cleared, so only the matching lanes are visited
							for (uint32_t hitLanes = mask; hitLanes != 0u; hitLanes &= hitLanes - 1u)
							{
								const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitLanes));
								if (writtenFB[lane] >= chunkFB.pitch) [[unlikely]]
								{
									throw std::runtime_error(
										"CPU ChunkedSELL FB direct fill exceeded chunk pitch.");
								}

								chunkFB.StoreNeighbor(lane, writtenFB[lane], l);
								writtenFB[lane]++;
							}
						}
					}

					// FR fill neighbor list
					for (const CellRange& cellRange : rangesR)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosR[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosR[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosR[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const uint32_t mask =
								CPU::MaskBits32xSIMD(distSqu <= kernelRadiusSquV) & validMask;
							// padding lanes are already cleared, so only the matching lanes are visited
							for (uint32_t hitLanes = mask; hitLanes != 0u; hitLanes &= hitLanes - 1u)
							{
								const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitLanes));
								if (writtenFR[lane] >= chunkFR.pitch) [[unlikely]]
								{
									throw std::runtime_error(
										"CPU ChunkedSELL FR direct fill exceeded chunk pitch.");
								}

								chunkFR.StoreNeighbor(lane, writtenFR[lane], l);
								writtenFR[lane]++;
							}
						}
					}

					if (!isDictFF) { be_.neighborList_->FinishFFChunkWrite(chunk, writtenFF); }
					be_.neighborList_->FinishFBChunkWrite(chunk, writtenFB);
					be_.neighborList_->FinishFRChunkWrite(chunk, writtenFR);
				}
			};
		// probe steps time the fluid source queries segment by segment
		be_.loadProbe_.RunSegments(Dist::LoadProbeList::Query, N_chunks, &Dist::LoadProbeSegmentSample::queryNs,
			[&](const uint32_t begin, const uint32_t end)
		{
			tbb::parallel_for(tbb::blocked_range<uint32_t>(begin, end), fillFluidChunks, tbb::auto_partitioner{});
		});

		// fill rigid source neighbors, one SIMD chunk of rigid particles at a time
		const uint32_t N_workR = be_.useDistributedStepWork_ ? be_.N_ownedR_ : N_R;
		const auto fillRigidChunks = [&](const tbb::blocked_range<uint32_t>& range)
			{
				auto& queryMetaScratch = queryMetaScratch_.local();
				auto& rangesF = queryMetaScratch.rangesF;
				auto& rangesB = queryMetaScratch.rangesB;
				auto& rangesR = queryMetaScratch.rangesR;

				for (uint32_t chunk = range.begin(); chunk != range.end(); chunk++)
				{
					const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
					const uint32_t end = std::min(begin + CPU::N_SIMD_WIDTH, N_R);
					const uint32_t endWork = std::clamp(N_workR, begin, end);
					const uint32_t validMask = ValidLaneMask_SIMD(begin, endWork);
					const CPU::Float32xSIMD xi = CPU::LoadFloat32xSIMDPartial(xPosR, begin, end);
					const CPU::Float32xSIMD yi = CPU::LoadFloat32xSIMDPartial(yPosR, begin, end);
					const CPU::Float32xSIMD zi = CPU::LoadFloat32xSIMDPartial(zPosR, begin, end);
					const CPU::UInt32xSIMD bodyIdi = CPU::LoadUInt32xSIMDPartial(bodyIdR, begin, end);
					uint32_t writtenRF[CPU::N_SIMD_WIDTH]{};
					uint32_t writtenRB[CPU::N_SIMD_WIDTH]{};
					uint32_t writtenRR[CPU::N_SIMD_WIDTH]{};
					ChunkedSELLNeighborSpan_Write chunkRF = be_.neighborList_->RFChunkWrite(chunk);
					ChunkedSELLNeighborSpan_Write chunkRB = be_.neighborList_->RBChunkWrite(chunk);
					ChunkedSELLNeighborSpan_Write chunkRR = be_.neighborList_->RRChunkWrite(chunk);

					// chunks without neighbors have no storage to fill
					if (chunkRF.pitch == 0u && chunkRB.pitch == 0u && chunkRR.pitch == 0u) { continue; }

					GatherChunkQueryRanges(begin, endWork, cellIdR_, xPosR, yPosR, zPosR, rangesF, rangesB, rangesR);

					// RF fill neighbor list
					for (const CellRange& cellRange : rangesF)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosF[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosF[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosF[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const uint32_t mask =
								CPU::MaskBits32xSIMD(distSqu <= kernelRadiusSquV) & validMask;

							// padding lanes are already cleared, so only the matching lanes are visited
							for (uint32_t hitLanes = mask; hitLanes != 0u; hitLanes &= hitLanes - 1u)
							{
								const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitLanes));
								if (writtenRF[lane] >= chunkRF.pitch) [[unlikely]]
								{
									throw std::runtime_error(
										"CPU ChunkedSELL RF direct fill exceeded chunk pitch.");
								}

								chunkRF.StoreNeighbor(lane, writtenRF[lane], l);
								writtenRF[lane]++;
							}
						}
					}

					// RB fill neighbor list
					for (const CellRange& cellRange : rangesB)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosB[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosB[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosB[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const uint32_t mask =
								CPU::MaskBits32xSIMD(distSqu <= kernelRadiusSquV) & validMask;

							// padding lanes are already cleared, so only the matching lanes are visited
							for (uint32_t hitLanes = mask; hitLanes != 0u; hitLanes &= hitLanes - 1u)
							{
								const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitLanes));
								if (writtenRB[lane] >= chunkRB.pitch) [[unlikely]]
								{
									throw std::runtime_error(
										"CPU ChunkedSELL RB direct fill exceeded chunk pitch.");
								}

								chunkRB.StoreNeighbor(lane, writtenRB[lane], l);
								writtenRB[lane]++;
							}
						}
					}

					// RR fill neighbor list from other bodies
					for (const CellRange& cellRange : rangesR)
					{
						for (uint32_t l = cellRange.begin; l < cellRange.end; l++)
						{
							const CPU::Float32xSIMD xj = CPU::SetFloat32xSIMD(xPosR[l]);
							const CPU::Float32xSIMD yj = CPU::SetFloat32xSIMD(yPosR[l]);
							const CPU::Float32xSIMD zj = CPU::SetFloat32xSIMD(zPosR[l]);
							const CPU::Float32xSIMD dx = xi - xj;
							const CPU::Float32xSIMD dy = yi - yj;
							const CPU::Float32xSIMD dz = zi - zj;
							const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
								xsimd::fma(dy, dy, dz * dz));
							const CPU::Mask32xSIMD hit = (distSqu <= kernelRadiusSquV)
								& CPU::SelectMask32xSIMD(CPU::SetUInt32xSIMD(bodyIdR[l]) != bodyIdi);
							const uint32_t mask = CPU::MaskBits32xSIMD(hit) & validMask;

							// padding lanes are already cleared, so only the matching lanes are visited
							for (uint32_t hitLanes = mask; hitLanes != 0u; hitLanes &= hitLanes - 1u)
							{
								const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hitLanes));
								if (writtenRR[lane] >= chunkRR.pitch) [[unlikely]]
								{
									throw std::runtime_error(
										"CPU ChunkedSELL RR direct fill exceeded chunk pitch.");
								}

								chunkRR.StoreNeighbor(lane, writtenRR[lane], l);
								writtenRR[lane]++;
							}
						}
					}

					be_.neighborList_->FinishRFChunkWrite(chunk, writtenRF);
					be_.neighborList_->FinishRBChunkWrite(chunk, writtenRB);
					be_.neighborList_->FinishRRChunkWrite(chunk, writtenRR);
				}
			};
		be_.loadProbe_.RunRigid([&]()
		{
			tbb::parallel_for(tbb::blocked_range<uint32_t>(0, be_.neighborList_->ChunkNumTotalRigid()), fillRigidChunks, tbb::auto_partitioner{});
		});
	}
}

void NeighborSearch_CellLinkedList_Compact_CPU::DataReOrder(const SimParams& params)
{
	ReOrderParticleData(params, true);
}

void NeighborSearch_CellLinkedList_Compact_CPU::DataReOrder_SolverStep(const SimParams& params)
{
	ReOrderParticleData(params, false);
}

void NeighborSearch_CellLinkedList_Compact_CPU::ReserveFluidParticleIdScratch(const uint32_t N_reservedF)
{
	Base::ReserveScratchVector(compactCellBuildScratch_.cellIds, N_reservedF);
}

void NeighborSearch_CellLinkedList_Compact_CPU::ReOrderParticleData(
	const SimParams& params,
	const bool permuteSolverFields)
{
	const uint32_t N_F = be_.N_F_;
	const uint32_t N_B = be_.N_B_;
	const uint32_t N_R = be_.N_R_;
	const uint32_t N_ownedF = be_.useDistributedParticleLayout_ ? be_.N_ownedF_ : N_F;
	const uint32_t N_ownedB = be_.useDistributedParticleLayout_ ? be_.N_ownedB_ : N_B;
	const uint32_t N_ownedR = be_.useDistributedParticleLayout_ ? be_.N_ownedR_ : N_R;
	if (N_ownedF > N_F || N_ownedB > N_B || N_ownedR > N_R)
	{
		throw std::runtime_error(
			"CPU particle re-order split exceeds the local particle count.");
	}
	if (N_F == 0 && N_B == 0 && N_R == 0)
	{
		cellIdsMatchCurrentParticleOrder_ = false;
		return;
	}

	cellIdsMatchCurrentParticleOrder_ = false;

	const float cellSize = params.kernelRadius * params.gridCellSizeRatio;
	const float querySpanCells = Base::ApproxEqu(cellSize, 0.0f)
		? 0.0f : (params.kernelRadius / cellSize);
	const uint32_t cellQueryReach = Base::ApproxEqu(cellSize, 0.0f)
		? 1u : std::max<uint32_t>(1u,
			static_cast<uint32_t>(std::ceil(std::max(0.0f, querySpanCells - 1e-6f))));

	const bool cellSizeChanged = !Base::ApproxEqu(cellSize_, cellSize);
	const bool cellQueryReachChanged = (cellQueryReach_ != cellQueryReach);

	cellSize_ = cellSize;
	cellSizeInv_ = Base::ApproxEqu(cellSize, 0.0f) ? 0.0f : (1.0f / cellSize);
	cellQueryReach_ = cellQueryReach;

	if (cellSizeChanged || cellQueryReachChanged) { cellFrameValid_ = false; }
	UpdateCellFrame();

	const uint32_t N_keyBits = CellIdKeyBits(cellFrame_);

	// build the exact compact-CLL cell IDs and particle permutation for fluid particles
	cellIdF_.resize(N_F); // TODO: use own resize helpers?
	particleOrderF_.resize(N_F);
	if (N_F > 0)
	{
		tbb::parallel_for(tbb::blocked_range<uint32_t>(0, N_F),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				// particles are still sorted by cell, so most reuse the previous cell ID
				int cxPrev = 0;
				int cyPrev = 0;
				int czPrev = 0;
				uint64_t cellIdPrev = CELL_ID_OUT_OF_FRAME;
				for (uint32_t i = r.begin(); i != r.end(); i++)
				{
					const int cx = FloorToInt(be_.xPosF_[i] * cellSizeInv_);
					const int cy = FloorToInt(be_.yPosF_[i] * cellSizeInv_);
					const int cz = FloorToInt(be_.zPosF_[i] * cellSizeInv_);

					if (i == r.begin() || cx != cxPrev || cy != cyPrev || cz != czPrev)
					{
						cxPrev = cx;
						cyPrev = cy;
						czPrev = cz;
						cellIdPrev = IsInsideCellFrame(cx, cy, cz)
							? MapToCellId_Hilbert(cx, cy, cz)
							: CELL_ID_OUT_OF_FRAME;
					}
					cellIdF_[i] = cellIdPrev;

					particleOrderF_[i] = i;
				}
			},
			tbb::auto_partitioner{}
		);

		// sort owned and halo particles separately to preserve [ owned ][ halo ] layout
		std::span<uint64_t> cellIdsF = cellIdF_;
		std::span<uint32_t> particleOrderF = particleOrderF_;
		SortParticleOrderByCellId(
			cellIdsF.first(N_ownedF), particleOrderF.first(N_ownedF),
			compactCellBuildScratch_.cellIds, compactCellBuildScratch_.particleOrder,
			compactCellBuildScratch_.chunkData, N_keyBits);
		SortParticleOrderByCellId(
			cellIdsF.subspan(N_ownedF), particleOrderF.subspan(N_ownedF),
			compactCellBuildScratch_.cellIds, compactCellBuildScratch_.particleOrder,
			compactCellBuildScratch_.chunkData, N_keyBits);

		// the stable sort keeps the order inside cell runs, which drifts only slowly between orderings
		// (only solver-step re-orders count, so extra neighbor searches leave the cadence unchanged)
		if (!permuteSolverFields && N_solverReOrdersF_++ % N_CELL_RUN_ORDER_INTERVAL == 0u)
		{
			// the ordered runs go to the free sort scratch, so no thread reads a run another one writes
			Base::ResizeGrowScratchVector(compactCellBuildScratch_.particleOrder, N_F);
			const std::span<uint32_t> orderedParticleOrderF =
				std::span<uint32_t>(compactCellBuildScratch_.particleOrder).first(N_F);
			OrderFluidCellRunsAlongCurve(
				cellIdsF.first(N_ownedF), particleOrderF.first(N_ownedF), orderedParticleOrderF.first(N_ownedF));
			OrderFluidCellRunsAlongCurve(
				cellIdsF.subspan(N_ownedF), particleOrderF.subspan(N_ownedF), orderedParticleOrderF.subspan(N_ownedF));

			tbb::parallel_for(tbb::blocked_range<uint32_t>(0, N_F),
				[&](const tbb::blocked_range<uint32_t>& r)
				{
					std::copy(orderedParticleOrderF.begin() + r.begin(), orderedParticleOrderF.begin() + r.end(),
						particleOrderF.begin() + r.begin());
				},
				tbb::auto_partitioner{}
			);
		}

		// particle IDs swap with the cell ID scratch of the finished sort
		ApplyPermutation(particleOrderF_, be_.idF_, compactCellBuildScratch_.cellIds);

		// the remaining fluid particle fields only need to be permuted after backend-only neighbor searches,
		// because a following full solver step re-initializes them (TODO: update if solver step behavior changes)
		if (permuteSolverFields)
		{
			// all fields are live here and swap with the work buffers
			ApplyPermutation_Vec3(particleOrderF_,
				be_.xPosF_, be_.yPosF_, be_.zPosF_,
				be_.workBufferF_, be_.workBufferF2_, be_.workBufferF3_);
			ApplyPermutation_Vec3(particleOrderF_,
				be_.xVelF_, be_.yVelF_, be_.zVelF_,
				be_.workBufferF_, be_.workBufferF2_, be_.workBufferF3_);
			ApplyPermutation_Vec3(particleOrderF_,
				be_.xVelPredF_, be_.yVelPredF_, be_.zVelPredF_,
				be_.workBufferF_, be_.workBufferF2_, be_.workBufferF3_);
			ApplyPermutation_Vec3(particleOrderF_,
				be_.xAccPressF_, be_.yAccPressF_, be_.zAccPressF_,
				be_.workBufferF_, be_.workBufferF2_, be_.workBufferF3_);

			ApplyPermutation(particleOrderF_, be_.sourceTermF_, be_.workBufferF_);
			ApplyPermutation(particleOrderF_, be_.diagElemF_, be_.workBufferF_);
			ApplyPermutation(particleOrderF_, be_.pressureF_, be_.workBufferF_);
			ApplyPermutation(particleOrderF_, be_.densityF_, be_.workBufferF_);

			// release the work buffers after their last use
			// (12 bytes per F particle of transient memory during the init neighbor search)
			std::vector<float>().swap(be_.workBufferF_);
			std::vector<float>().swap(be_.workBufferF2_);
			std::vector<float>().swap(be_.workBufferF3_);
		}
		else
		{
			// WARN: the velPred buffers are stale here and used as work buffers
			ApplyPermutation_Vec3(particleOrderF_,
				be_.xPosF_, be_.yPosF_, be_.zPosF_,
				be_.xVelPredF_, be_.yVelPredF_, be_.zVelPredF_);

			// WARN: the velPred buffers are stale here and used as work buffers
			ApplyPermutation_Vec3(particleOrderF_,
				be_.xVelF_, be_.yVelF_, be_.zVelF_,
				be_.xVelPredF_, be_.yVelPredF_, be_.zVelPredF_);

			if (params.jacobiWarmStart > 0.0f)
			{
				ApplyPermutation(particleOrderF_, be_.pressureF_, be_.xVelPredF_);
			}
		}
	}

	// build the exact compact-CLL cell IDs and particle permutation for boundary particles
	cellIdB_.resize(N_B); // TODO: use own resize helpers?
	particleOrderB_.resize(N_B);
	if (N_B > 0)
	{
		tbb::parallel_for(tbb::blocked_range<uint32_t>(0, N_B),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t i = r.begin(); i != r.end(); i++)
				{
					const int cx = FloorToInt(be_.xPosB_[i] * cellSizeInv_);
					const int cy = FloorToInt(be_.yPosB_[i] * cellSizeInv_);
					const int cz = FloorToInt(be_.zPosB_[i] * cellSizeInv_);

					cellIdB_[i] = IsInsideCellFrame(cx, cy, cz)
						? MapToCellId_Morton(cx, cy, cz)
						: CELL_ID_OUT_OF_FRAME;

					particleOrderB_[i] = i;
				}
			},
			tbb::auto_partitioner{}
		);

		std::span<uint64_t> cellIdsB = cellIdB_;
		std::span<uint32_t> particleOrderB = particleOrderB_;
		const bool reOrderOwned = !IsNonDecreasing(cellIdsB.first(N_ownedB));
		const bool reOrderHalo = !IsNonDecreasing(cellIdsB.subspan(N_ownedB));
		if (reOrderOwned)
		{
			SortParticleOrderByCellId(
				cellIdsB.first(N_ownedB), particleOrderB.first(N_ownedB),
				compactCellBuildScratch_.cellIds, compactCellBuildScratch_.particleOrder,
				compactCellBuildScratch_.chunkData, N_keyBits);
		}
		if (reOrderHalo)
		{
			SortParticleOrderByCellId(
				cellIdsB.subspan(N_ownedB), particleOrderB.subspan(N_ownedB),
				compactCellBuildScratch_.cellIds, compactCellBuildScratch_.particleOrder,
				compactCellBuildScratch_.chunkData, N_keyBits);
		}

		if (reOrderOwned || reOrderHalo)
		{
			// keep the exact compact-CLL cell IDs in sync with the re-ordered particle arrays,
			// so Construct() can reuse them instead of re-computing them right away
			// (IDs reuse the sort's cell ID scratch, the other fields one local work buffer)
			ApplyPermutation(particleOrderB_, be_.idB_, compactCellBuildScratch_.cellIds, true);
			std::vector<float> workBufferB;
			ApplyPermutation(particleOrderB_, be_.xPosB_, workBufferB, true);
			ApplyPermutation(particleOrderB_, be_.yPosB_, workBufferB, true);
			ApplyPermutation(particleOrderB_, be_.zPosB_, workBufferB, true);
			ApplyPermutation(particleOrderB_, be_.volB_, workBufferB, true);
			ApplyPermutation(particleOrderB_, be_.psiB_, workBufferB, true);
		}
	}

	// build the exact compact-CLL cell IDs and particle permutation for rigid particles
	cellIdR_.resize(N_R); // TODO: use own resize helpers?
	particleOrderR_.resize(N_R);
	if (N_R > 0)
	{
		tbb::parallel_for(tbb::blocked_range<uint32_t>(0, N_R),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t i = r.begin(); i != r.end(); i++)
				{
					const int cx = FloorToInt(be_.xPosR_[i] * cellSizeInv_);
					const int cy = FloorToInt(be_.yPosR_[i] * cellSizeInv_);
					const int cz = FloorToInt(be_.zPosR_[i] * cellSizeInv_);

					cellIdR_[i] = IsInsideCellFrame(cx, cy, cz)
						? MapToCellId_Morton(cx, cy, cz)
						: CELL_ID_OUT_OF_FRAME;

					particleOrderR_[i] = i;
				}
			},
			tbb::auto_partitioner{}
		);

		std::span<uint64_t> cellIdsR = cellIdR_;
		std::span<uint32_t> particleOrderR = particleOrderR_;
		const bool reOrderOwned = !IsNonDecreasing(cellIdsR.first(N_ownedR));
		const bool reOrderHalo = !IsNonDecreasing(cellIdsR.subspan(N_ownedR));
		if (reOrderOwned)
		{
			SortParticleOrderByCellId(
				cellIdsR.first(N_ownedR), particleOrderR.first(N_ownedR),
				compactCellBuildScratch_.cellIds, compactCellBuildScratch_.particleOrder,
				compactCellBuildScratch_.chunkData, N_keyBits);
		}
		if (reOrderHalo)
		{
			SortParticleOrderByCellId(
				cellIdsR.subspan(N_ownedR), particleOrderR.subspan(N_ownedR),
				compactCellBuildScratch_.cellIds, compactCellBuildScratch_.particleOrder,
				compactCellBuildScratch_.chunkData, N_keyBits);
		}

		if (reOrderOwned || reOrderHalo)
		{
			// the solver step rewrites the other rigid particle fields before reading them
			// (IDs reuse the sort's cell ID scratch, body IDs its order scratch)
			ApplyPermutation(particleOrderR_, be_.idR_, compactCellBuildScratch_.cellIds, true);
			ApplyPermutation(particleOrderR_, be_.bodyIdR_, compactCellBuildScratch_.particleOrder, true);

			// WARN: the velPred buffers are stale here and used as work buffers
			ApplyPermutation_Vec3(particleOrderR_,
				be_.xPosR_, be_.yPosR_, be_.zPosR_,
				be_.xVelPredR_, be_.yVelPredR_, be_.zVelPredR_);
			ApplyPermutation_Vec3(particleOrderR_,
				be_.xPosRelR_, be_.yPosRelR_, be_.zPosRelR_,
				be_.xVelPredR_, be_.yVelPredR_, be_.zVelPredR_);
			ApplyPermutation_Vec3(particleOrderR_,
				be_.xVelR_, be_.yVelR_, be_.zVelR_,
				be_.xVelPredR_, be_.yVelPredR_, be_.zVelPredR_);
			ApplyPermutation(particleOrderR_, be_.volR_, be_.xVelPredR_);
			ApplyPermutation(particleOrderR_, be_.psiR_, be_.xVelPredR_);

			// the rigid body index lists name the old local indices
			be_.particleOffsetsR_ByBody_.clear();
			be_.particleLocalIdxsR_ByBody_.clear();
		}
	}

	#if defined(_DEBUG)
	// exhaustively validate that distributed permutations are complete and keep the [ owned ][ halo ] layout
	// TODO: parallelize with TBB?
	const auto validateParticleOrder = [](
		const std::vector<uint32_t>& oldLocalIdx_FromNewLocalIdx,
		const uint32_t N_owned,
		const char* particleType)
	{
		const uint32_t N_local = static_cast<uint32_t>(oldLocalIdx_FromNewLocalIdx.size());
		std::vector<uint8_t> oldLocalIdxUsed(N_local, 0);
		for (uint32_t newLocalIdx = 0; newLocalIdx != N_local; newLocalIdx++)
		{
			const uint32_t oldLocalIdx = oldLocalIdx_FromNewLocalIdx[newLocalIdx];
			if (oldLocalIdx >= N_local || oldLocalIdxUsed[oldLocalIdx] != 0)
			{
				throw std::runtime_error(
					std::string("Invalid CPU ") + particleType + " particle re-order index.");
			}
			if ((newLocalIdx < N_owned) != (oldLocalIdx < N_owned))
			{
				throw std::runtime_error(
					std::string("CPU ") + particleType + " particle re-order crosses the owned/halo boundary.");
			}

			oldLocalIdxUsed[oldLocalIdx] = 1;
		}
	};
	if (be_.useDistributedParticleLayout_)
	{
		validateParticleOrder(particleOrderF_, N_ownedF, "fluid");
		validateParticleOrder(particleOrderB_, N_ownedB, "boundary");
		validateParticleOrder(particleOrderR_, N_ownedR, "rigid");
	}
	#endif

	cellIdsMatchCurrentParticleOrder_ = true;
}

bool NeighborSearch_CellLinkedList_Compact_CPU::TryGetLastParticleReOrder(
	std::span<const uint32_t>& oldFluidLocalIdx_FromNewLocalIdx,
	std::span<const uint32_t>& oldBoundaryLocalIdx_FromNewLocalIdx) const
{
	if (!cellIdsMatchCurrentParticleOrder_) { return false; }

	// the permutations stay until the next re-order rebuilds them
	oldFluidLocalIdx_FromNewLocalIdx = particleOrderF_;
	oldBoundaryLocalIdx_FromNewLocalIdx = particleOrderB_;
	return true;
}

void NeighborSearch_CellLinkedList_Compact_CPU::OrderFluidCellRunsAlongCurve(
	const std::span<const uint64_t> cellIdsF,
	const std::span<const uint32_t> particleOrderF,
	const std::span<uint32_t> orderedParticleOrderF) const
{
	const uint32_t N = static_cast<uint32_t>(cellIdsF.size());
	if (N == 0) { return; }

	const float* xPosF = be_.xPosF_.data();
	const float* yPosF = be_.yPosF_.data();
	const float* zPosF = be_.zPosF_.data();
	const auto CellOfSortedIdx = [&](const uint32_t sortedIdx, int& cx, int& cy, int& cz)
	{
		const uint32_t i = particleOrderF[sortedIdx];
		cx = FloorToInt(xPosF[i] * cellSizeInv_);
		cy = FloorToInt(yPosF[i] * cellSizeInv_);
		cz = FloorToInt(zPosF[i] * cellSizeInv_);
	};

	// each cell run, from the side of the previous run's cell toward the next run's cell
	// (a run belongs to the block its first particle is in)
	constexpr uint32_t N_RUN_BLOCK = 16384;
	constexpr uint32_t N_RUN_INLINE = 64;
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, (N + N_RUN_BLOCK - 1) / N_RUN_BLOCK),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			struct RunKey
			{
				float projection;
				uint32_t i;
			};
			const auto IsBefore = [](const RunKey& a, const RunKey& b)
			{
				return a.projection < b.projection || (a.projection == b.projection && a.i < b.i);
			};
			RunKey keysInline[N_RUN_INLINE];
			std::vector<RunKey> keysLong;

			for (uint32_t block = r.begin(); block != r.end(); block++)
			{
				const uint32_t blockBegin = block * N_RUN_BLOCK;
				const uint32_t blockEnd = std::min(blockBegin + N_RUN_BLOCK, N);

				uint32_t runBegin = blockBegin;
				while (runBegin < blockEnd && runBegin > 0 && cellIdsF[runBegin] == cellIdsF[runBegin - 1]) { runBegin++; }

				while (runBegin < blockEnd)
				{
					uint32_t runEnd = runBegin + 1;
					while (runEnd < N && cellIdsF[runEnd] == cellIdsF[runBegin]) { runEnd++; }
					const uint32_t N_run = runEnd - runBegin;

					bool isRunOrdered = false;
					if (N_run >= 2 && cellIdsF[runBegin] != CELL_ID_OUT_OF_FRAME)
					{
						// out-of-frame neighbor runs count as missing, their particles have no valid cell
						const bool hasPrevRun = runBegin > 0 && cellIdsF[runBegin - 1] != CELL_ID_OUT_OF_FRAME;
						const bool hasNextRun = runEnd < N && cellIdsF[runEnd] != CELL_ID_OUT_OF_FRAME;
						int cxPrev = 0, cyPrev = 0, czPrev = 0;
						int cxNext = 0, cyNext = 0, czNext = 0;
						CellOfSortedIdx(hasPrevRun ? runBegin - 1 : runBegin, cxPrev, cyPrev, czPrev);
						CellOfSortedIdx(hasNextRun ? runEnd : runBegin, cxNext, cyNext, czNext);
						const float xDir = static_cast<float>(cxNext - cxPrev);
						const float yDir = static_cast<float>(cyNext - cyPrev);
						const float zDir = static_cast<float>(czNext - czPrev);
						isRunOrdered = xDir != 0.0f || yDir != 0.0f || zDir != 0.0f;

						if (isRunOrdered)
						{
							if (N_run > N_RUN_INLINE) { keysLong.resize(N_run); }
							RunKey* keys = (N_run > N_RUN_INLINE) ? keysLong.data() : keysInline;
							for (uint32_t k = 0; k < N_run; k++)
							{
								const uint32_t i = particleOrderF[runBegin + k];
								keys[k] = { CellRunProjection(xPosF[i], yPosF[i], zPosF[i], xDir, yDir, zDir), i };
							}

							// (short runs are insertion sorted)
							if (N_run > N_RUN_INLINE) { std::sort(keys, keys + N_run, IsBefore); }
							else
							{
								for (uint32_t k = 1; k < N_run; k++)
								{
									const RunKey key = keys[k];
									uint32_t m = k;
									while (m > 0 && IsBefore(key, keys[m - 1])) { keys[m] = keys[m - 1]; m--; }
									keys[m] = key;
								}
							}

							for (uint32_t k = 0; k < N_run; k++) { orderedParticleOrderF[runBegin + k] = keys[k].i; }
						}
					}

					if (!isRunOrdered)
					{
						std::copy(particleOrderF.begin() + runBegin, particleOrderF.begin() + runEnd,
							orderedParticleOrderF.begin() + runBegin);
					}

					runBegin = runEnd;
				}
			}
		},
		tbb::auto_partitioner{}
	);
}

Mem::ParticleClassMemUsage NeighborSearch_CellLinkedList_Compact_CPU::GetMemUsage() const
{
	Mem::MemUsage usageF{};
	Mem::MemUsage usageB{};
	Mem::MemUsage usageR{};

	// F
	Mem::Add(usageF, Mem::MemUsageOf_Vector(cellStartIdxF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(cellIdF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(particleOrderF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(uniqueCellIdF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(cellStartIdxHaloF_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(uniqueCellIdHaloF_));
	// (the block grid serves every table, booked for F)
	Mem::Add(usageF, Mem::MemUsageOf_Vector(blockWords_));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(blockCells_));
	// (shared compact-cell build scratch is booked for F to avoid double-counting it)
	Mem::Add(usageF, Mem::MemUsageOf_Vector(compactCellBuildScratch_.cellIds));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(compactCellBuildScratch_.particleOrder));
	Mem::Add(usageF, Mem::MemUsageOf_Vector(compactCellBuildScratch_.chunkData));

	// B
	Mem::Add(usageB, Mem::MemUsageOf_Vector(cellStartIdxB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(cellIdB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(particleOrderB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(uniqueCellIdB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(cellStartIdxHaloB_));
	Mem::Add(usageB, Mem::MemUsageOf_Vector(uniqueCellIdHaloB_));

	// R
	Mem::Add(usageR, Mem::MemUsageOf_Vector(cellStartIdxR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(cellIdR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(particleOrderR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(uniqueCellIdR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(cellStartIdxHaloR_));
	Mem::Add(usageR, Mem::MemUsageOf_Vector(uniqueCellIdHaloR_));

	return { usageF, usageB, usageR };
}

void NeighborSearch_CellLinkedList_Compact_CPU::UpdateCellFrame()
{
	const uint32_t N_F = be_.N_F_;
	const uint32_t N_B = be_.N_B_;
	const uint32_t N_R = be_.N_R_;
	if (N_F == 0 && N_B == 0 && N_R == 0)
	{
		cellFrame_ = {};
		cellFrameValid_ = false;
		return;
	}

	bool rebuildFrame = !cellFrameValid_;
	if (!rebuildFrame)
	{
		const int margin = static_cast<int>(cellQueryReach_);
		const int xMinInner = static_cast<int>(cellFrame_.cellOrigX) + margin;
		const int yMinInner = static_cast<int>(cellFrame_.cellOrigY) + margin;
		const int zMinInner = static_cast<int>(cellFrame_.cellOrigZ) + margin;
		const int xMaxInner = static_cast<int>(cellFrame_.cellOrigX)
			+ static_cast<int>(cellFrame_.N_dimX) - 1 - margin;
		const int yMaxInner = static_cast<int>(cellFrame_.cellOrigY)
			+ static_cast<int>(cellFrame_.N_dimY) - 1 - margin;
		const int zMaxInner = static_cast<int>(cellFrame_.cellOrigZ)
			+ static_cast<int>(cellFrame_.N_dimZ) - 1 - margin;

		const auto particlesExceeded = [&](const std::vector<float>& xPos,
			const std::vector<float>& yPos, const std::vector<float>& zPos,
			const uint32_t N) -> bool
			{
				return tbb::parallel_reduce(
					tbb::blocked_range<uint32_t>(0, N), false,
					[&](const tbb::blocked_range<uint32_t>& r, bool exceeded) -> bool
					{
						for (uint32_t i = r.begin(); i != r.end() && !exceeded; i++)
						{
							// particles that left the domain sit outside the clipped frame
							// permanently, so they must not keep triggering rebuilds
							if (!IsInsideSimDomain(xPos[i], yPos[i], zPos[i])) { continue; }

							const int cx = FloorToInt(xPos[i] * cellSizeInv_);
							const int cy = FloorToInt(yPos[i] * cellSizeInv_);
							const int cz = FloorToInt(zPos[i] * cellSizeInv_);
							exceeded = cx < xMinInner || cx > xMaxInner ||
								cy < yMinInner || cy > yMaxInner ||
								cz < zMinInner || cz > zMaxInner;
						}
						return exceeded;
					},
					[](const bool a, const bool b) -> bool { return a || b; },
					tbb::auto_partitioner{}
				);
			};

		rebuildFrame = xMinInner > xMaxInner || yMinInner > yMaxInner || zMinInner > zMaxInner ||
			particlesExceeded(be_.xPosF_, be_.yPosF_, be_.zPosF_, N_F) ||
			particlesExceeded(be_.xPosB_, be_.yPosB_, be_.zPosB_, N_B) ||
			particlesExceeded(be_.xPosR_, be_.yPosR_, be_.zPosR_, N_R);
	}

	if (!rebuildFrame) { return; }

	// rebuild cell frame from current occupied cell AABB
	SceneAABB sceneAABB = ComputeSceneAABB_Combined(
		be_.xPosF_.data(), be_.yPosF_.data(), be_.zPosF_.data(), N_F,
		be_.xPosB_.data(), be_.yPosB_.data(), be_.zPosB_.data(), N_B,
		be_.xPosR_.data(), be_.yPosR_.data(), be_.zPosR_.data(), N_R);

	// particles that left the simulation domain must not stretch the frame,
	// because they are dropped from the compact cell directory by the cell ID build
	ClipSceneAABB_ToSimDomain(sceneAABB, be_.simDomainMin_, be_.simDomainMax_);

	const int64_t margin = static_cast<int64_t>(cellQueryReach_)
		+ N_CELL_FRAME_REBUILD_MARGIN;
	const int64_t frameOrigX = static_cast<int64_t>(
		FloorToInt(sceneAABB.minX * cellSizeInv_)) - margin;
	const int64_t frameOrigY = static_cast<int64_t>(
		FloorToInt(sceneAABB.minY * cellSizeInv_)) - margin;
	const int64_t frameOrigZ = static_cast<int64_t>(
		FloorToInt(sceneAABB.minZ * cellSizeInv_)) - margin;
	const int64_t frameMaxX = static_cast<int64_t>(
		FloorToInt(sceneAABB.maxX * cellSizeInv_)) + margin;
	const int64_t frameMaxY = static_cast<int64_t>(
		FloorToInt(sceneAABB.maxY * cellSizeInv_)) + margin;
	const int64_t frameMaxZ = static_cast<int64_t>(
		FloorToInt(sceneAABB.maxZ * cellSizeInv_)) + margin;
	const int64_t N_dimX = frameMaxX - frameOrigX + 1;
	const int64_t N_dimY = frameMaxY - frameOrigY + 1;
	const int64_t N_dimZ = frameMaxZ - frameOrigZ + 1;

	CellCoordFrame nextFrame{};
	if (!TryBuildCellCoordFrame(
		frameOrigX, frameOrigY, frameOrigZ,
		frameMaxX, frameMaxY, frameMaxZ,
		nextFrame))
	{
		throw std::runtime_error(
			"CPU compact CLL cell frame [" + std::to_string(N_dimX) + ", " + std::to_string(N_dimY)
			+ ", " + std::to_string(N_dimZ) + "] exceeds the supported range (signed 32-bit coordinates and up to "
			+ std::to_string(N_MAX_CELL_FRAME_AXIS_CELLS) + " cells per axis).");
	}

	cellFrame_ = nextFrame;
	cellFrameValid_ = true;
}

inline bool NeighborSearch_CellLinkedList_Compact_CPU::IsInsideSimDomain(
	const float x, const float y, const float z) const noexcept
{
	const glm::vec3& min = be_.simDomainMin_;
	const glm::vec3& max = be_.simDomainMax_;
	if (max.x <= min.x || max.y <= min.y || max.z <= min.z) { return true; }

	return x >= min.x && x <= max.x
		&& y >= min.y && y <= max.y
		&& z >= min.z && z <= max.z;
}

inline bool NeighborSearch_CellLinkedList_Compact_CPU::IsInsideCellFrame(
	int cx, int cy, int cz) const noexcept
{
	const int lx = cx - static_cast<int>(cellFrame_.cellOrigX);
	const int ly = cy - static_cast<int>(cellFrame_.cellOrigY);
	const int lz = cz - static_cast<int>(cellFrame_.cellOrigZ);

	return lx >= 0 && lx < static_cast<int>(cellFrame_.N_dimX)
		&& ly >= 0 && ly < static_cast<int>(cellFrame_.N_dimY)
		&& lz >= 0 && lz < static_cast<int>(cellFrame_.N_dimZ);
}

inline uint64_t NeighborSearch_CellLinkedList_Compact_CPU::MapToCellId_Morton(
	int cx, int cy, int cz) const noexcept
{
	// shift to local cell frame
	const int lx = cx - static_cast<int>(cellFrame_.cellOrigX);
	const int ly = cy - static_cast<int>(cellFrame_.cellOrigY);
	const int lz = cz - static_cast<int>(cellFrame_.cellOrigZ);
	assert(lx >= 0 && lx < static_cast<int>(cellFrame_.N_dimX));
	assert(ly >= 0 && ly < static_cast<int>(cellFrame_.N_dimY));
	assert(lz >= 0 && lz < static_cast<int>(cellFrame_.N_dimZ));

	const uint32_t ux = static_cast<uint32_t>(lx);
	const uint32_t uy = static_cast<uint32_t>(ly);
	const uint32_t uz = static_cast<uint32_t>(lz);
	assert(ux < N_MAX_CELL_FRAME_AXIS_CELLS);
	assert(uy < N_MAX_CELL_FRAME_AXIS_CELLS);
	assert(uz < N_MAX_CELL_FRAME_AXIS_CELLS);

	const uint64_t xx = SpreadBitsWithGaps_20to60(ux); // bits at pos 0,3,6,...
	const uint64_t yy = SpreadBitsWithGaps_20to60(uy) << 1; // bits at pos 1,4,7,...
	const uint64_t zz = SpreadBitsWithGaps_20to60(uz) << 2; // bits at pos 2,5,8,...

	return xx | yy | zz; // interleaving for 3D Morton code
}

// local cell coordinates of a Morton cell ID (inverse of MapToCellId_Morton)
inline void NeighborSearch_CellLinkedList_Compact_CPU::MapCellIdToLocal_Morton(
	const uint64_t cellId, uint32_t& lx, uint32_t& ly, uint32_t& lz) noexcept
{
	lx = CompactBitsWithGaps_60to20(cellId);
	ly = CompactBitsWithGaps_60to20(cellId >> 1);
	lz = CompactBitsWithGaps_60to20(cellId >> 2);
}

inline uint64_t NeighborSearch_CellLinkedList_Compact_CPU::MapToCellId_Hilbert(
	int cx, int cy, int cz) const noexcept
{
	// shift to local cell frame
	const int lx = cx - static_cast<int>(cellFrame_.cellOrigX);
	const int ly = cy - static_cast<int>(cellFrame_.cellOrigY);
	const int lz = cz - static_cast<int>(cellFrame_.cellOrigZ);
	assert(lx >= 0 && lx < static_cast<int>(cellFrame_.N_dimX));
	assert(ly >= 0 && ly < static_cast<int>(cellFrame_.N_dimY));
	assert(lz >= 0 && lz < static_cast<int>(cellFrame_.N_dimZ));

	return MapLocalToCellId_Hilbert(
		static_cast<uint32_t>(lx), static_cast<uint32_t>(ly), static_cast<uint32_t>(lz));
}

// cell index along the 3D Hilbert curve over the cube around the frame (as many bits as the Morton IDs)
inline uint64_t NeighborSearch_CellLinkedList_Compact_CPU::MapLocalToCellId_Hilbert(
	const uint32_t lx, const uint32_t ly, const uint32_t lz) const noexcept
{
	const auto Octant = [lx, ly, lz](const uint32_t level)
	{
		return ((lx >> level) & 1u) | (((ly >> level) & 1u) << 1) | (((lz >> level) & 1u) << 2);
	};

	// transposed index words, one bit per grid level each
	uint32_t word0 = 0;
	uint32_t word1 = 0;
	uint32_t word2 = 0;
	uint32_t state = 0;
	int level = static_cast<int>(MortonCellIdBits(cellFrame_) / 3u) - 1;

	// odd level counts start with a single-level step
	if ((level & 1) == 0)
	{
		const uint32_t idx = state * 8u + Octant(static_cast<uint32_t>(level));
		AddHilbertLevelBits(hilbertCurveTables.bits1[idx], static_cast<uint32_t>(level), word0, word1, word2);
		state = hilbertCurveTables.next1[idx];
		level--;
	}
	for (; level > 0; level -= 2)
	{
		const uint32_t idx = state * 64u
			+ (Octant(static_cast<uint32_t>(level)) << 3) + Octant(static_cast<uint32_t>(level - 1));
		const uint32_t bits = hilbertCurveTables.bits2[idx];
		AddHilbertLevelBits(bits >> 3, static_cast<uint32_t>(level), word0, word1, word2);
		AddHilbertLevelBits(bits & 7u, static_cast<uint32_t>(level - 1), word0, word1, word2);
		state = hilbertCurveTables.next2[idx];
	}

	// decode of the transposed index
	word1 ^= word0;
	word2 ^= word1;
	uint32_t grayMask = word2 >> 1;
	grayMask ^= grayMask >> 1;
	grayMask ^= grayMask >> 2;
	grayMask ^= grayMask >> 4;
	grayMask ^= grayMask >> 8;
	grayMask ^= grayMask >> 16;
	word0 ^= grayMask;
	word1 ^= grayMask;
	word2 ^= grayMask;

	// interleave the words, word0 holds the top bit of each level
	return (SpreadBitsWithGaps_20to60(word0) << 2)
		| (SpreadBitsWithGaps_20to60(word1) << 1)
		| SpreadBitsWithGaps_20to60(word2);
}

// local cell coordinates of a Hilbert cell index (inverse of MapLocalToCellId_Hilbert)
inline void NeighborSearch_CellLinkedList_Compact_CPU::MapCellIdToLocal_Hilbert(
	const uint64_t cellId, uint32_t& lx, uint32_t& ly, uint32_t& lz) const noexcept
{
	const int N_levels = static_cast<int>(MortonCellIdBits(cellFrame_) / 3u);
	const uint32_t word0Gray = CompactBitsWithGaps_60to20(cellId >> 2);
	const uint32_t word1Gray = CompactBitsWithGaps_60to20(cellId >> 1);
	const uint32_t word2Gray = CompactBitsWithGaps_60to20(cellId);
	const uint32_t grayMask = word2Gray >> 1;
	const uint32_t word2Xor = word2Gray ^ grayMask;
	const uint32_t word0 = word0Gray ^ grayMask;
	const uint32_t word1Xor = word1Gray ^ grayMask;
	const uint32_t word1 = word1Xor ^ word0;
	const uint32_t word2 = word2Xor ^ word1Xor;

	const auto LevelBits = [&](const int level)
	{
		return ((word0 >> level) & 1u) | (((word1 >> level) & 1u) << 1) | (((word2 >> level) & 1u) << 2);
	};
	const auto AddOctant = [&](const uint32_t octant, const int level)
	{
		lx |= (octant & 1u) << level;
		ly |= ((octant >> 1) & 1u) << level;
		lz |= ((octant >> 2) & 1u) << level;
	};

	lx = 0;
	ly = 0;
	lz = 0;
	uint32_t state = 0;
	int level = N_levels - 1;
	if (level >= 0 && (level & 1) == 0)
	{
		const uint32_t octant = hilbertCurveTables.octant1[state * 8u + LevelBits(level)];
		AddOctant(octant, level);
		state = hilbertCurveTables.next1[state * 8u + octant];
		level--;
	}
	for (; level > 0; level -= 2)
	{
		const uint32_t octants = hilbertCurveTables.octants2[state * 64u + ((LevelBits(level) << 3) | LevelBits(level - 1))];
		AddOctant(octants >> 3, level);
		AddOctant(octants & 7u, level - 1);
		state = hilbertCurveTables.next2[state * 64u + octants];
	}
}

inline uint64_t NeighborSearch_CellLinkedList_Compact_CPU::SpreadBitsWithGaps_20to60(uint32_t v) noexcept
{
	uint64_t x = static_cast<uint64_t>(v & (N_MAX_CELL_FRAME_AXIS_CELLS - 1u));

	// spread out lower 20 bits of v into lower 60 bits and fill gaps with zeros
	// -> 000x00x00x00x00x...
	x = (x | (x << 32)) & 0x1f00000000ffffULL;
	x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
	x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
	x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
	x = (x | (x << 2)) & 0x1249249249249249ULL;

	return x;
}

// gathers every third bit of x into the lower 20 bits (inverse of SpreadBitsWithGaps_20to60)
inline uint32_t NeighborSearch_CellLinkedList_Compact_CPU::CompactBitsWithGaps_60to20(uint64_t x) noexcept
{
	x &= 0x1249249249249249ULL;
	x = (x | (x >> 2)) & 0x10c30c30c30c30c3ULL;
	x = (x | (x >> 4)) & 0x100f00f00f00f00fULL;
	x = (x | (x >> 8)) & 0x1f0000ff0000ffULL;
	x = (x | (x >> 16)) & 0x1f00000000ffffULL;
	x = (x | (x >> 32)) & 0xfffffULL;
	return static_cast<uint32_t>(x);
}
