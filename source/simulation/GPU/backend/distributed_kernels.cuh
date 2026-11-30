// distributed_kernels.cuh
#pragma once

// external
#include <cuda_runtime.h>
#include <cstdint>

// internal
#include "source/simulation/sync/state_sim.h"



namespace GPU
{
	// compact retained particles into a dense prefix, filling its holes with particles from the old tail
	// (one thread per move, all fields of a moved particle together)
	void Launch_CompactFluidParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idF,
		float* xPosF, float* yPosF, float* zPosF,
		float* xVelF, float* yVelF, float* zVelF,
		float* xVelPredF, float* yVelPredF, float* zVelPredF,
		float* xAccPressF, float* yAccPressF, float* zAccPressF,
		float* sourceTermF,
		float* diagElemF,
		float* pressureF,
		float* densityF);

	void Launch_CompactBoundaryParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idB,
		float* xPosB, float* yPosB, float* zPosB,
		float* volB,
		float* psiB);

	void Launch_CompactRigidParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idR,
		uint32_t* bodyIdR,
		float* xPosRelR, float* yPosRelR, float* zPosRelR,
		float* volR,
		float* psiR);

	// inverts the latest fluid re-order (old local index per new local index) for direct index remapping
	void Launch_InvertFluidParticleReOrder(
		const uint32_t* oldLocalIdx_FromNewLocalIdx,
		uint32_t N_F,
		cudaStream_t stream,
		// destinations
		uint32_t* newLocalIdx_FromOldLocalIdx);

	// remaps local indices of the old particle order into the latest re-order
	void Launch_RemapFluidParticleLocalIdxs(
		const uint32_t* newLocalIdx_FromOldLocalIdx,
		uint32_t N_localIdxs,
		cudaStream_t stream,
		// destinations (remapped in place)
		uint32_t* localIdxs);

	// packs up to three fields of the send slots, interleaved per particle
	// (unused trailing fields are null)
	void Launch_PackFluidSyncPayload(
		const uint32_t* sendLocalIdxs,
		uint32_t N_sendLocalIdxs,
		const float* field0, const float* field1, const float* field2,
		uint32_t N_fields,
		cudaStream_t stream,
		// destinations
		float* sendPayload);

	// writes received values, interleaved per particle, into the halo slots
	void Launch_UnpackFluidSyncPayload(
		const uint32_t* recvLocalIdxs,
		uint32_t N_recvLocalIdxs,
		const float* recvPayload,
		uint32_t N_fields,
		cudaStream_t stream,
		// destinations
		float* field0, float* field1, float* field2);

	// flags the owned particles plus the listed halo particles, and lists the SELL32 chunks holding any of them, ascending
	void Launch_BuildPressureAccelerationChunkIdxs(
		const uint32_t* haloLocalIdxs,
		uint32_t N_haloLocalIdxs,
		uint32_t N_ownedF,
		uint32_t N_F,
		cudaStream_t stream,
		// scratch
		uint8_t* chunkFlags,
		// destinations
		uint8_t* particleFlags,
		uint32_t* chunkIdxs,
		uint32_t& N_chunkIdxs);

	// splits the owned SELL32 chunks into those holding at least one outer particle and the rest, both ascending
	void Launch_BuildDistributedSolverChunkIdxs(
		const uint32_t* outerLocalIdxs,
		uint32_t N_outerLocalIdxs,
		uint32_t N_ownedF,
		cudaStream_t stream,
		// scratch
		uint8_t* chunkFlags,
		// destinations
		uint32_t* outerChunkIdxs,
		uint32_t* innerChunkIdxs,
		uint32_t& N_outerChunkIdxs,
		uint32_t& N_innerChunkIdxs);

} // namespace GPU
