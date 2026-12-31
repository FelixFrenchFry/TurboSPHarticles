// neighbor_search_kernels.cuh
#pragma once

// external
#include <cuda_runtime.h>
#include <cstdint>

// internal
#include "common.cuh"
#include "source/simulation/core/cell_frame.h"



namespace GPU
{
	void NeighborSearch_ReloadConstants(
		uint32_t N_F, uint32_t N_B, uint32_t N_R,
		float kernelRadius, float cellSize, uint32_t cellQueryReach,
		float xBoxOrig, float yBoxOrig, float zBoxOrig,
		const Sim::CellCoordFrame& cellFrame,
		uint32_t N_cells, uint32_t EMPTY,
		uint32_t N_spatialCellIdBits, uint32_t N_cellIdPartitions,
		cudaStream_t stream);

	void Launch_MarkCellStarts(
		const uint64_t* cellIdSorted,
		const uint32_t N,
		cudaStream_t stream,
		// destinations
		uint32_t* cellStartMarker);

	void Launch_FillUniqueCellIdAndCellStartIdx(
		const uint64_t* cellIdSorted,
		const uint32_t* cellStartScan,
		const uint32_t N,
		const uint32_t N_nonEmptyCells,
		cudaStream_t stream,
		// destinations
		uint64_t* uniqueCellId,
		uint32_t* cellStartIdx);

	void Launch_FillMergedCompactCellRanges(
		const uint64_t* uniqueCellIdAny,
		const uint32_t N_nonEmptyCellsAny,
		const uint64_t* uniqueCellIdF,
		const uint64_t* uniqueCellIdB,
		const uint64_t* uniqueCellIdR,
		const uint32_t* cellStartIdxF,
		const uint32_t* cellStartIdxB,
		const uint32_t* cellStartIdxR,
		const uint32_t N_nonEmptyCellsF,
		const uint32_t N_nonEmptyCellsB,
		const uint32_t N_nonEmptyCellsR,
		cudaStream_t stream,
		// destinations
		CellRangeByAny* cellRangeByAny,
		CellRange* cellRangeRByAny);

	void Launch_FillCellPrefixStartIdx(
		const uint64_t* uniqueCellIdAny,
		const uint32_t N_nonEmptyCellsAny,
		const uint32_t cellPrefixShift,
		const uint32_t N_cellPrefixBuckets,
		const uint64_t cellIdFlags,
		cudaStream_t stream,
		// destinations
		uint32_t* cellPrefixStartIdx);

	void Launch_FillQueryCellRefsByCell(
		const float* xPos, const float* yPos, const float* zPos,
		const uint32_t* cellStartIdx,
		const uint64_t* uniqueCellIdAny,
		const uint32_t* cellPrefixStartIdxAny,
		const uint32_t* cellPrefixStartIdxHaloAny,
		const uint32_t cellPrefixShift,
		const uint32_t N_nonEmptyCells,
		const uint32_t N_queryCellSlots,
		cudaStream_t stream,
		// destinations
		uint32_t* compactCellIdxByParticle,
		uint32_t* queryCellRefAnyByCell);

	void Launch_FillCellIdAndInitParticleIdx(
		const float* xPos, const float* yPos, const float* zPos,
		const uint32_t N,
		const uint32_t N_owned,
		cudaStream_t stream,
		// destinations
		uint64_t* cellId, uint32_t* sortedParticleIdx);

	// neighbor list one query builds for one neighbor species j
	struct NbrQueryList
	{
		bool isActive = false;
		const float* xPosJ = nullptr;
		const float* yPosJ = nullptr;
		const float* zPosJ = nullptr;
		uint64_t capacityDelta16 = 0;
		uint64_t capacityAbs32 = 0;
		// destinations
		uint64_t* listEntries = nullptr; // per chunk format, also counts lists beyond the capacity
		uint16_t* nbrCount = nullptr;
		NbrChunk* nbrChunks = nullptr;
		uint16_t* nbrListDelta16 = nullptr;
		uint32_t* nbrListAbs32 = nullptr;
	};

	// builds the active neighbor lists of all particles i in a single pass
	// (body IDs are only passed for rigid particles i, which leave out the particles of their own body)
	void Launch_CellLinkedList_Compact_Query(
		const float* xPosI, const float* yPosI, const float* zPosI,
		const uint32_t* bodyIdR,
		const CellRangeByAny* cellRangeByAny,
		const CellRange* cellRangeRByAny,
		const uint32_t* compactCellIdxByParticleI,
		const uint32_t* queryCellRefAnyByCellI,
		const uint32_t N_queryCellSlots,
		const uint32_t N_I, const uint32_t N_ownedI, const uint8_t* particleFlags,
		cudaStream_t stream,
		// destinations
		const NbrQueryList& listF, const NbrQueryList& listB, const NbrQueryList& listR);

} // namespace GPU
