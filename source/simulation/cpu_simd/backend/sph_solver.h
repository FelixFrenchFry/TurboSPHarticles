// sph_solver.h
#pragma once

// external
#include <cstdint>
#include <span>

// internal
#include "neighbor_lists.h"

#if defined(_MSC_VER)
	#define RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
	#define RESTRICT __restrict__
#else
	#define RESTRICT
#endif



namespace CPU
{
	void Density_ChunkedSELL(
		const float* RESTRICT xPosF,
		const float* RESTRICT yPosF,
		const float* RESTRICT zPosF,
		const float* RESTRICT xPosB,
		const float* RESTRICT yPosB,
		const float* RESTRICT zPosB,
		const float* RESTRICT xPosR,
		const float* RESTRICT yPosR,
		const float* RESTRICT zPosR,
		const float* RESTRICT psiB,
		const float* RESTRICT psiR,
		const Sim::NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
		float particleSizeInvF, float kernelRadiusSqu,
		float cubicSplineAlpha, float massF,
		uint32_t N_F,
		// destinations
		float* RESTRICT densityF,
		std::span<const uint32_t> selectedChunkIdxs = {},
		bool useSelectedChunks = false);

	void NonPressureAcceleration_ChunkedSELL(
		const float* RESTRICT xPosF,
		const float* RESTRICT yPosF,
		const float* RESTRICT zPosF,
		const float* RESTRICT xPosB,
		const float* RESTRICT yPosB,
		const float* RESTRICT zPosB,
		const float* RESTRICT xPosR,
		const float* RESTRICT yPosR,
		const float* RESTRICT zPosR,
		const float* RESTRICT xVelF,
		const float* RESTRICT yVelF,
		const float* RESTRICT zVelF,
		const float* RESTRICT xVelR,
		const float* RESTRICT yVelR,
		const float* RESTRICT zVelR,
		const float* RESTRICT densityF,
		const float* RESTRICT volB,
		const float* RESTRICT volR,
		const Sim::NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
		float timeStep, float particleSizeInvF,
		float particleSizeSquF,
		float cubicSplineAlpha,
		float massF, float viscosityF, float viscosityB,
		float xGravity, float yGravity, float zGravity,
		uint32_t N_F,
		// destinations
		float* RESTRICT xVelPredF,
		float* RESTRICT yVelPredF,
		float* RESTRICT zVelPredF,
		std::span<const uint32_t> selectedChunkIdxs = {},
		bool useSelectedChunks = false);

	void SourceTermAndDiagonalElementAndPressureJacobiInit_ChunkedSELL(
		const float* RESTRICT xPosF,
		const float* RESTRICT yPosF,
		const float* RESTRICT zPosF,
		const float* RESTRICT xPosB,
		const float* RESTRICT yPosB,
		const float* RESTRICT zPosB,
		const float* RESTRICT xPosR,
		const float* RESTRICT yPosR,
		const float* RESTRICT zPosR,
		const float* RESTRICT xVelPredF,
		const float* RESTRICT yVelPredF,
		const float* RESTRICT zVelPredF,
		const float* RESTRICT xVelR,
		const float* RESTRICT yVelR,
		const float* RESTRICT zVelR,
		const float* RESTRICT densityF,
		const float* RESTRICT psiB,
		const float* RESTRICT psiR,
		const Sim::NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
		float timeStep, float particleSizeInvF,
		float cubicSplineAlpha,
		float restDensity, float restDensitySquInv,
		float massF, float pressGamma, float jacobiOmega,
		float jacobiWarmStart,
		uint32_t N_F,
		// destinations
		float* RESTRICT sourceTermF,
		float* RESTRICT diagElemF,
		float* RESTRICT pressureF,
		std::span<const uint32_t> selectedChunkIdxs = {},
		bool useSelectedChunks = false);

	void PressureAcceleration_ChunkedSELL(
		const float* RESTRICT xPosF,
		const float* RESTRICT yPosF,
		const float* RESTRICT zPosF,
		const float* RESTRICT xPosB,
		const float* RESTRICT yPosB,
		const float* RESTRICT zPosB,
		const float* RESTRICT xPosR,
		const float* RESTRICT yPosR,
		const float* RESTRICT zPosR,
		const float* RESTRICT pressureF,
		const float* RESTRICT psiB,
		const float* RESTRICT psiR,
		const Sim::NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
		float particleSizeInvF,
		float cubicSplineAlpha, float restDensity,
		float massF, float pressGamma,
		uint32_t N_F,
		tbb::affinity_partitioner& affPart,
		// destinations
		float* RESTRICT xAccPressF,
		float* RESTRICT yAccPressF,
		float* RESTRICT zAccPressF,
		std::span<const uint32_t> selectedChunkIdxs = {},
		bool useSelectedChunks = false,
		const uint8_t* RESTRICT activeParticleFlags = nullptr);

	void PressureRelaxedJacobiSolver_ChunkedSELL(
		const float* RESTRICT xPosF,
		const float* RESTRICT yPosF,
		const float* RESTRICT zPosF,
		const float* RESTRICT xPosB,
		const float* RESTRICT yPosB,
		const float* RESTRICT zPosB,
		const float* RESTRICT xPosR,
		const float* RESTRICT yPosR,
		const float* RESTRICT zPosR,
		const float* RESTRICT xAccPressF,
		const float* RESTRICT yAccPressF,
		const float* RESTRICT zAccPressF,
		const float* RESTRICT xAccPressR,
		const float* RESTRICT yAccPressR,
		const float* RESTRICT zAccPressR,
		const float* RESTRICT sourceTermF,
		const float* RESTRICT diagElemF,
		const float* RESTRICT psiB,
		const float* RESTRICT psiR,
		const Sim::NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
		float timeStep, float particleSizeInvF,
		float cubicSplineAlpha,
		float restDensity, float massF,
		float jacobiOmega,
		uint32_t N_F,
		tbb::affinity_partitioner& affPart,
		// destinations
		float* RESTRICT pressureF,
		const uint8_t* RESTRICT errorParticleFlags,
		Sim::PressureSolveErrorSums& errorSums,
		std::span<const uint32_t> selectedChunkIdxs = {},
		bool useSelectedChunks = false,
		bool computeErrors = true);

	void AccumulateRigidParticleNonPressureForces_ChunkedSELL(
		const float* RESTRICT xPosF,
		const float* RESTRICT yPosF,
		const float* RESTRICT zPosF,
		const float* RESTRICT xPosR,
		const float* RESTRICT yPosR,
		const float* RESTRICT zPosR,
		const float* RESTRICT xVelF,
		const float* RESTRICT yVelF,
		const float* RESTRICT zVelF,
		const float* RESTRICT xVelR,
		const float* RESTRICT yVelR,
		const float* RESTRICT zVelR,
		const float* RESTRICT volR,
		const Sim::NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
		float particleSizeInvF, float particleSizeSquF,
		float cubicSplineAlpha,
		float massF, float viscosityB,
		uint32_t N_R,
		// destinations
		float* RESTRICT xForceR,
		float* RESTRICT yForceR,
		float* RESTRICT zForceR);

	void AccumulateRigidParticlePressureForces_ChunkedSELL(
		const float* RESTRICT xPosF,
		const float* RESTRICT yPosF,
		const float* RESTRICT zPosF,
		const float* RESTRICT xPosR,
		const float* RESTRICT yPosR,
		const float* RESTRICT zPosR,
		const float* RESTRICT pressureF,
		const float* RESTRICT psiR,
		const Sim::NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
		float particleSizeInvF,
		float cubicSplineAlpha, float restDensity,
		float massF, float pressGamma,
		uint32_t N_R,
		// destinations
		float* RESTRICT xForceR,
		float* RESTRICT yForceR,
		float* RESTRICT zForceR);

	void Integration(
		const float* RESTRICT xVelPredF,
		const float* RESTRICT yVelPredF,
		const float* RESTRICT zVelPredF,
		const float* RESTRICT xAccPressF,
		const float* RESTRICT yAccPressF,
		const float* RESTRICT zAccPressF,
		float timeStep,
		uint32_t N_F,
		// destinations
		float* RESTRICT xPosF,
		float* RESTRICT yPosF,
		float* RESTRICT zPosF,
		float* RESTRICT xVelF,
		float* RESTRICT yVelF,
		float* RESTRICT zVelF);

} // namespace CPU
