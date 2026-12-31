// sph_kernels.cuh
#pragma once

// external
#include <cuda_runtime.h>
#include <cstdint>

// internal
#include "common.cuh"
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/core/parameters_sim.h"



namespace GPU
{
	// one partial error sum per pressure solver block
	inline uint32_t PressureSolveErrorPartialCount(const uint32_t N_F)
	{
		return (N_F + N_DEFAULT_BLOCK_SIZE - 1u) / N_DEFAULT_BLOCK_SIZE;
	}

	// solver threads over the first N_F fluid particles, or over the listed SELL32 chunks of them
	// (solver launchers compute every particle for null chunk indices)
	inline uint32_t SolverThreadCount(
		const uint32_t* const chunkIdxs,
		const uint32_t N_chunkIdxs,
		const uint32_t N_F)
	{
		if (N_F == 0) { return 0; }

		return (chunkIdxs == nullptr) ? N_F : N_chunkIdxs * N_SELL_WIDTH;
	}

	void ReloadConstants(const Sim::SimParams& params, cudaStream_t stream);

	void Launch_Density(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* psiB, const float* psiR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		cudaStream_t stream,
		// destinations
		float* densityF);

	void Launch_NonPressureAcceleration(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const float* xVelR, const float* yVelR, const float* zVelR,
		const float* densityF,
		const float* volB, const float* volR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		cudaStream_t stream,
		// destinations
		float* xVelPredF, float* yVelPredF, float* zVelPredF);

	void Launch_SourceTermAndDiagonalElementAndPressureJacobiInit(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xVelPredF, const float* yVelPredF, const float* zVelPredF,
		const float* xVelR, const float* yVelR, const float* zVelR,
		const float* densityF,
		const float* psiB, const float* psiR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		cudaStream_t stream,
		// destinations
		float* sourceTermF,
		float* diagElemF,
		float* pressureF);

	void Launch_PressureAcceleration(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* pressureF,
		const float* psiB, const float* psiR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		const uint8_t* particleFlags,
		cudaStream_t stream,
		// destinations
		float* xAccPressF,
		float* yAccPressF,
		float* zAccPressF);

	void Launch_PressureRelaxedJacobiSolver(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xAccPressF, const float* yAccPressF, const float* zAccPressF,
		const float* xAccPressR, const float* yAccPressR, const float* zAccPressR,
		const float* sourceTermF,
		const float* diagElemF,
		const float* psiB, const float* psiR,
		const uint16_t* nbrChunkBlockCountFF,
		const uint16_t* nbrCountFB,
		const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint64_t* nbrChunkOffsetsFB,
		const uint64_t* nbrChunkOffsetsFR,
		const uint32_t* nbrChunkBaseIdxFF,
		const uint32_t* nbrChunkBaseIdxFB,
		const uint32_t* nbrChunkBaseIdxFR,
		const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint8_t* nbrChunkFormatFB,
		const uint8_t* nbrChunkFormatFR,
		const uint16_t* nbrListDelta16FF,
		const uint16_t* nbrListDelta16FB,
		const uint16_t* nbrListDelta16FR,
		const uint32_t* nbrListAbs32FF,
		const uint32_t* nbrListAbs32FB,
		const uint32_t* nbrListAbs32FR,
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R,
		const uint32_t* chunkIdxs, const uint32_t N_chunkIdxs,
		cudaStream_t stream,
		// destinations
		float* pressureF,
		Sim::PressureSolveErrorSums* partialErrorSums,
		Sim::PressureSolveErrorSums* errorSums,
		bool computeErrors);

	void Launch_Integration(
		const float* xVelPredF, const float* yVelPredF, const float* zVelPredF,
		const float* xAccPressF, const float* yAccPressF, const float* zAccPressF,
		const uint32_t N_F, const uint32_t N_B,
		cudaStream_t stream,
		// destinations
		float* xPosF, float* yPosF, float* zPosF,
		float* xVelF, float* yVelF, float* zVelF);

} // namespace GPU
