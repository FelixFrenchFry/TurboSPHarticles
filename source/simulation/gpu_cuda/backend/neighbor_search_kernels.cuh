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

	void Launch_CellLinkedList_Compact_Query_FF(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleF,
		const uint32_t* queryCellRefAnyByCellF,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_ownedF, const uint8_t* particleFlags,
		const uint64_t capacityDelta16, const uint64_t capacityAbs32,
		cudaStream_t stream,
		// destinations
		uint64_t* listEntriesFF,
		uint16_t* nbrCountFF,
		uint16_t* nbrChunkBlockCountFF,
		uint32_t* nbrChunkBaseIdxFF,
		uint32_t* nbrChunkBaseIdx2FF,
		uint8_t* nbrChunkFormatFF,
		uint64_t* nbrChunkOffsetsFF,
		uint16_t* nbrListDelta16FF,
		uint32_t* nbrListAbs32FF);

	void Launch_CellLinkedList_Compact_Query_Count_FB_FR(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleF,
		const uint32_t* queryCellRefAnyByCellF,
		const CellRange* cellRangeRByAny,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t N_ownedF, const uint8_t* particleFlags,
		cudaStream_t stream,
		// destinations
		uint16_t* nbrCountFB,
		uint16_t* nbrCountFR,
		uint16_t* nbrChunkMaxCountFB,
		uint16_t* nbrChunkMaxCountFR,
		uint32_t* nbrChunkBaseIdxFB,
		uint32_t* nbrChunkBaseIdxFR,
		uint8_t* nbrChunkFormatFB,
		uint8_t* nbrChunkFormatFR);

	void Launch_CellLinkedList_Compact_Query_Fill_FB_FR(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleF,
		const uint32_t* queryCellRefAnyByCellF,
		const CellRange* cellRangeRByAny,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t N_ownedF, const uint8_t* particleFlags,
		cudaStream_t stream,
		const uint16_t* nbrChunkMaxCountFB,
		const uint16_t* nbrChunkMaxCountFR,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		// destinations
		uint16_t* nbrListDelta16FB,
		uint16_t* nbrListDelta16FR,
		uint32_t* nbrListAbs32FB,
		uint32_t* nbrListAbs32FR,
		uint32_t* overflowFlag);

	void Launch_CellLinkedList_Compact_Query_Count_RF_RB_RR(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const uint32_t* bodyIdR,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleR,
		const uint32_t* queryCellRefAnyByCellR,
		const CellRange* cellRangeRByAny,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t N_ownedR,
		cudaStream_t stream,
		// destinations
		uint16_t* nbrCountRF,
		uint16_t* nbrCountRB,
		uint16_t* nbrCountRR,
		uint16_t* nbrChunkMaxCountRF,
		uint16_t* nbrChunkMaxCountRB,
		uint16_t* nbrChunkMaxCountRR,
		uint32_t* nbrChunkBaseIdxRF,
		uint32_t* nbrChunkBaseIdxRB,
		uint32_t* nbrChunkBaseIdxRR,
		uint8_t* nbrChunkFormatRF,
		uint8_t* nbrChunkFormatRB,
		uint8_t* nbrChunkFormatRR);

	void Launch_CellLinkedList_Compact_Query_Fill_RF_RB_RR(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const uint32_t* bodyIdR,
		const CellRangeByAny* cellRangeByAny,
		const uint32_t* compactCellIdxByParticleR,
		const uint32_t* queryCellRefAnyByCellR,
		const CellRange* cellRangeRByAny,
		const uint32_t N_queryCellSlots,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t N_ownedR,
		cudaStream_t stream,
		const uint16_t* nbrChunkMaxCountRF,
		const uint16_t* nbrChunkMaxCountRB,
		const uint16_t* nbrChunkMaxCountRR,
		const uint64_t* nbrChunkOffsetsRF,
		const uint64_t* nbrChunkOffsetsRB,
		const uint64_t* nbrChunkOffsetsRR,
		const uint32_t* nbrChunkBaseIdxRF,
		const uint32_t* nbrChunkBaseIdxRB,
		const uint32_t* nbrChunkBaseIdxRR,
		const uint8_t* nbrChunkFormatRF,
		const uint8_t* nbrChunkFormatRB,
		const uint8_t* nbrChunkFormatRR,
		// destinations
		uint16_t* nbrListDelta16RF,
		uint16_t* nbrListDelta16RB,
		uint16_t* nbrListDelta16RR,
		uint32_t* nbrListAbs32RF,
		uint32_t* nbrListAbs32RB,
		uint32_t* nbrListAbs32RR,
		uint32_t* overflowFlag);

} // namespace GPU
