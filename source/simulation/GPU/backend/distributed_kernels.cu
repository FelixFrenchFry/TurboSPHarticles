// distributed_kernels.cu

// external
#include <cuda_runtime.h>

// internal
#include "common.cuh"
#include "distributed_kernels.cuh"
#include "source/simulation/GPU/gpu_utils.h"



namespace GPU
{
	// (moves read only the old tail above the retained prefix and write only holes inside it)
	__global__
	void K_CompactFluidParticles(
		const Sync::ParticleCompactionMove* __restrict__ compactionMoves,
		const uint32_t N_moves,
		// destinations (compacted in place)
		uint64_t* __restrict__ idF,
		float* __restrict__ xPosF, float* __restrict__ yPosF, float* __restrict__ zPosF,
		float* __restrict__ xVelF, float* __restrict__ yVelF, float* __restrict__ zVelF,
		float* __restrict__ xVelPredF, float* __restrict__ yVelPredF, float* __restrict__ zVelPredF,
		float* __restrict__ xAccPressF, float* __restrict__ yAccPressF, float* __restrict__ zAccPressF,
		float* __restrict__ sourceTermF,
		float* __restrict__ diagElemF,
		float* __restrict__ pressureF,
		float* __restrict__ densityF)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_moves) { return; }

		const uint32_t oldLocalIdx = compactionMoves[i].oldLocalIdx;
		const uint32_t newLocalIdx = compactionMoves[i].newLocalIdx;

		idF[newLocalIdx] = idF[oldLocalIdx];
		xPosF[newLocalIdx] = xPosF[oldLocalIdx];
		yPosF[newLocalIdx] = yPosF[oldLocalIdx];
		zPosF[newLocalIdx] = zPosF[oldLocalIdx];
		xVelF[newLocalIdx] = xVelF[oldLocalIdx];
		yVelF[newLocalIdx] = yVelF[oldLocalIdx];
		zVelF[newLocalIdx] = zVelF[oldLocalIdx];
		xVelPredF[newLocalIdx] = xVelPredF[oldLocalIdx];
		yVelPredF[newLocalIdx] = yVelPredF[oldLocalIdx];
		zVelPredF[newLocalIdx] = zVelPredF[oldLocalIdx];
		xAccPressF[newLocalIdx] = xAccPressF[oldLocalIdx];
		yAccPressF[newLocalIdx] = yAccPressF[oldLocalIdx];
		zAccPressF[newLocalIdx] = zAccPressF[oldLocalIdx];
		sourceTermF[newLocalIdx] = sourceTermF[oldLocalIdx];
		diagElemF[newLocalIdx] = diagElemF[oldLocalIdx];
		pressureF[newLocalIdx] = pressureF[oldLocalIdx];
		densityF[newLocalIdx] = densityF[oldLocalIdx];
	}

	__global__
	void K_CompactBoundaryParticles(
		const Sync::ParticleCompactionMove* __restrict__ compactionMoves,
		const uint32_t N_moves,
		// destinations (compacted in place)
		uint64_t* __restrict__ idB,
		float* __restrict__ xPosB, float* __restrict__ yPosB, float* __restrict__ zPosB,
		float* __restrict__ volB,
		float* __restrict__ psiB)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_moves) { return; }

		const uint32_t oldLocalIdx = compactionMoves[i].oldLocalIdx;
		const uint32_t newLocalIdx = compactionMoves[i].newLocalIdx;

		idB[newLocalIdx] = idB[oldLocalIdx];
		xPosB[newLocalIdx] = xPosB[oldLocalIdx];
		yPosB[newLocalIdx] = yPosB[oldLocalIdx];
		zPosB[newLocalIdx] = zPosB[oldLocalIdx];
		volB[newLocalIdx] = volB[oldLocalIdx];
		psiB[newLocalIdx] = psiB[oldLocalIdx];
	}

	__global__
	void K_CompactRigidParticles(
		const Sync::ParticleCompactionMove* __restrict__ compactionMoves,
		const uint32_t N_moves,
		// destinations (compacted in place)
		uint64_t* __restrict__ idR,
		uint32_t* __restrict__ bodyIdR,
		float* __restrict__ xPosRelR, float* __restrict__ yPosRelR, float* __restrict__ zPosRelR,
		float* __restrict__ volR,
		float* __restrict__ psiR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_moves) { return; }

		const uint32_t oldLocalIdx = compactionMoves[i].oldLocalIdx;
		const uint32_t newLocalIdx = compactionMoves[i].newLocalIdx;

		idR[newLocalIdx] = idR[oldLocalIdx];
		bodyIdR[newLocalIdx] = bodyIdR[oldLocalIdx];
		xPosRelR[newLocalIdx] = xPosRelR[oldLocalIdx];
		yPosRelR[newLocalIdx] = yPosRelR[oldLocalIdx];
		zPosRelR[newLocalIdx] = zPosRelR[oldLocalIdx];
		volR[newLocalIdx] = volR[oldLocalIdx];
		psiR[newLocalIdx] = psiR[oldLocalIdx];
	}

	__global__
	void K_InvertFluidParticleReOrder(
		const uint32_t* __restrict__ oldLocalIdx_FromNewLocalIdx,
		const uint32_t N_F,
		// destinations
		uint32_t* __restrict__ newLocalIdx_FromOldLocalIdx)
	{
		const uint32_t newLocalIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (newLocalIdx >= N_F) { return; }

		newLocalIdx_FromOldLocalIdx[oldLocalIdx_FromNewLocalIdx[newLocalIdx]] = newLocalIdx;
	}

	__global__
	void K_RemapFluidParticleLocalIdxs(
		const uint32_t* __restrict__ newLocalIdx_FromOldLocalIdx,
		const uint32_t N_localIdxs,
		// destinations (remapped in place)
		uint32_t* __restrict__ localIdxs)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_localIdxs) { return; }

		localIdxs[i] = newLocalIdx_FromOldLocalIdx[localIdxs[i]];
	}

	// fields are interleaved per particle, so every peer slice stays one contiguous range
	__global__
	void K_PackFluidSyncPayload(
		const uint32_t* __restrict__ sendLocalIdxs,
		const uint32_t N_sendLocalIdxs,
		const float* __restrict__ field0, const float* __restrict__ field1, const float* __restrict__ field2,
		const uint32_t N_fields,
		// destinations
		float* __restrict__ sendPayload)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_sendLocalIdxs) { return; }

		const uint32_t localIdx = sendLocalIdxs[i];
		const uint64_t payloadIdx = static_cast<uint64_t>(N_fields) * i;
		sendPayload[payloadIdx] = field0[localIdx];
		if (N_fields > 1u) { sendPayload[payloadIdx + 1] = field1[localIdx]; }
		if (N_fields > 2u) { sendPayload[payloadIdx + 2] = field2[localIdx]; }
	}

	// every halo slot is owned by exactly one peer, so the writes are disjoint
	__global__
	void K_UnpackFluidSyncPayload(
		const uint32_t* __restrict__ recvLocalIdxs,
		const uint32_t N_recvLocalIdxs,
		const float* __restrict__ recvPayload,
		const uint32_t N_fields,
		// destinations
		float* __restrict__ field0, float* __restrict__ field1, float* __restrict__ field2)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_recvLocalIdxs) { return; }

		const uint32_t localIdx = recvLocalIdxs[i];
		const uint64_t payloadIdx = static_cast<uint64_t>(N_fields) * i;
		field0[localIdx] = recvPayload[payloadIdx];
		if (N_fields > 1u) { field1[localIdx] = recvPayload[payloadIdx + 1]; }
		if (N_fields > 2u) { field2[localIdx] = recvPayload[payloadIdx + 2]; }
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ kernel launchers ] -----------------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	void Launch_CompactFluidParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		const uint32_t N_moves,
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
		float* densityF)
	{
		if (N_moves == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_moves + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CompactFluidParticles<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			compactionMoves, N_moves,
			idF, xPosF, yPosF, zPosF, xVelF, yVelF, zVelF,
			xVelPredF, yVelPredF, zVelPredF, xAccPressF, yAccPressF, zAccPressF,
			sourceTermF, diagElemF, pressureF, densityF);

		GPU::CheckLastKernel("K_CompactFluidParticles()");
	}

	void Launch_CompactBoundaryParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		const uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idB,
		float* xPosB, float* yPosB, float* zPosB,
		float* volB,
		float* psiB)
	{
		if (N_moves == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_moves + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CompactBoundaryParticles<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			compactionMoves, N_moves,
			idB, xPosB, yPosB, zPosB, volB, psiB);

		GPU::CheckLastKernel("K_CompactBoundaryParticles()");
	}

	void Launch_CompactRigidParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		const uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idR,
		uint32_t* bodyIdR,
		float* xPosRelR, float* yPosRelR, float* zPosRelR,
		float* volR,
		float* psiR)
	{
		if (N_moves == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_moves + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CompactRigidParticles<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			compactionMoves, N_moves,
			idR, bodyIdR, xPosRelR, yPosRelR, zPosRelR, volR, psiR);

		GPU::CheckLastKernel("K_CompactRigidParticles()");
	}

	void Launch_InvertFluidParticleReOrder(
		const uint32_t* oldLocalIdx_FromNewLocalIdx,
		const uint32_t N_F,
		cudaStream_t stream,
		// destinations
		uint32_t* newLocalIdx_FromOldLocalIdx)
	{
		if (N_F == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_F + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_InvertFluidParticleReOrder<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			oldLocalIdx_FromNewLocalIdx, N_F, newLocalIdx_FromOldLocalIdx);

		GPU::CheckLastKernel("K_InvertFluidParticleReOrder()");
	}

	void Launch_RemapFluidParticleLocalIdxs(
		const uint32_t* newLocalIdx_FromOldLocalIdx,
		const uint32_t N_localIdxs,
		cudaStream_t stream,
		// destinations (remapped in place)
		uint32_t* localIdxs)
	{
		if (N_localIdxs == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_localIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_RemapFluidParticleLocalIdxs<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			newLocalIdx_FromOldLocalIdx, N_localIdxs, localIdxs);

		GPU::CheckLastKernel("K_RemapFluidParticleLocalIdxs()");
	}

	void Launch_PackFluidSyncPayload(
		const uint32_t* sendLocalIdxs,
		const uint32_t N_sendLocalIdxs,
		const float* field0, const float* field1, const float* field2,
		const uint32_t N_fields,
		cudaStream_t stream,
		// destinations
		float* sendPayload)
	{
		if (N_sendLocalIdxs == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_sendLocalIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_PackFluidSyncPayload<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			sendLocalIdxs, N_sendLocalIdxs, field0, field1, field2, N_fields, sendPayload);

		GPU::CheckLastKernel("K_PackFluidSyncPayload()");
	}

	void Launch_UnpackFluidSyncPayload(
		const uint32_t* recvLocalIdxs,
		const uint32_t N_recvLocalIdxs,
		const float* recvPayload,
		const uint32_t N_fields,
		cudaStream_t stream,
		// destinations
		float* field0, float* field1, float* field2)
	{
		if (N_recvLocalIdxs == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_recvLocalIdxs + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_UnpackFluidSyncPayload<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			recvLocalIdxs, N_recvLocalIdxs, recvPayload, N_fields, field0, field1, field2);

		GPU::CheckLastKernel("K_UnpackFluidSyncPayload()");
	}

} // namespace GPU
