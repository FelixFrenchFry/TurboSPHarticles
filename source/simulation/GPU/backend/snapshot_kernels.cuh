// snapshot_kernels.cuh
#pragma once

// external
#include <cstdint>
#include <cuda_runtime.h>

// internal
#include "source/base/enum_hub.h"
#include "source/simulation/sync/mailboxes_cuda.h"



namespace GPU
{
	void Launch_PackVisualSnapshotCUDA(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const float* densityF, const float* pressureF,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* volR,
		const Base::ColorCodingMode scalarMode,
		const uint32_t N_F, const uint32_t N_R,
		cudaStream_t stream,
		// destinations
		Sync::VisualParticleSample* dstF,
		Sync::VisualParticleSample* dstR);

	// classifies local fluid particles against the export near-surface criterion
	void Launch_FillFluidParticleNearSurfaceFlags(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint16_t* nbrCountFF, const uint16_t* nbrCountFB, const uint16_t* nbrCountFR,
		const uint64_t* nbrChunkOffsetsFF,
		const uint32_t* nbrChunkBaseIdxFF, const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint16_t* nbrListDelta16FF, const uint32_t* nbrListAbs32FF,
		const uint32_t nbrCountThreshold,
		const uint32_t N_F,
		cudaStream_t stream,
		// destinations
		uint8_t* nearSurfaceFlags);

	void Launch_ClassifyExportSurfaceParticles(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint16_t* nbrCountFF,
		const uint64_t* nbrChunkOffsetsFF,
		const uint32_t* nbrChunkBaseIdxFF, const uint32_t* nbrChunkBaseIdx2FF,
		const uint8_t* nbrChunkFormatFF,
		const uint16_t* nbrListDelta16FF, const uint32_t* nbrListAbs32FF,
		const uint8_t* nearSurfaceFlags,
		const float wideningRadiusSqu,
		const uint32_t N_packF,
		cudaStream_t stream,
		// destinations
		uint8_t* surfaceFlags);

	// packs the flagged fluid particles in their local order
	void Launch_PackExportFluidParticles(
		const uint8_t* surfaceFlags,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const uint32_t N_packF,
		cudaStream_t stream,
		// destinations
		float* xPosPackedF, float* yPosPackedF, float* zPosPackedF, float* velMagPackedF,
		uint32_t& N_surface);

} // namespace GPU
