// rigid_kernels.cuh
#pragma once

// external
#include <cuda_runtime.h>
#include <cstdint>



namespace GPU
{
	constexpr float RIGID_CONTACT_VOLUME_FACTOR = 0.7f;

	// by-body index list positions summed by one block of the per-body reductions
	constexpr uint32_t N_RIGID_REDUCE_CHUNK_SIZE = 4096u;

	struct RigidContactReport
	{
		uint32_t N_solverIters = 0;
		float avgDensityError = 0.0f;
		bool converged = true;
	};

	struct RigidBoundaryContactNeighbors
	{
		const uint16_t* nbrCountRR = nullptr;
		const uint64_t* nbrChunkOffsetsRR = nullptr;
		const uint32_t* nbrChunkBaseIdxRR = nullptr;
		const uint8_t* nbrChunkFormatRR = nullptr;
		const uint16_t* nbrListDelta16RR = nullptr;
		const uint32_t* nbrListAbs32RR = nullptr;
		const uint16_t* nbrCountRB = nullptr;
		const uint64_t* offsetsRB = nullptr; // start of each rigid particle's boundary contact indices
		const uint32_t* localIdxsB = nullptr; // boundary particle local index for each contact index
		const uint32_t* indicesRB = nullptr; // boundary contact indices
		const uint64_t* offsetsBR = nullptr;
		const uint32_t* indicesBR = nullptr; // rigid particle local indices
	};

	// bit-mask written by the rigid contact solver checks
	static constexpr uint32_t RigidContactError_InvalidDiagonal = 1u << 0u;
	static constexpr uint32_t RigidContactError_NonFiniteDensityError = 1u << 1u;
	static constexpr uint32_t RigidContactError_NonFinitePressure = 1u << 2u;
	static constexpr uint32_t RigidContactError_TooManyBodies = 1u << 3u;

	void Launch_UpdateRigidParticles(
		const uint32_t* bodyIdR,
		const float* xPosRelR, const float* yPosRelR, const float* zPosRelR,
		const float* xCMRB, const float* yCMRB, const float* zCMRB,
		const float* xVelRB, const float* yVelRB, const float* zVelRB,
		const float* xOmegaRB, const float* yOmegaRB, const float* zOmegaRB,
		const float* a00RB, const float* a01RB, const float* a02RB,
		const float* a10RB, const float* a11RB, const float* a12RB,
		const float* a20RB, const float* a21RB, const float* a22RB,
		bool predicted,
		uint32_t N_R, uint32_t N_RB, cudaStream_t stream,
		// destinations
		float* xPosR, float* yPosR, float* zPosR,
		float* xVelR, float* yVelR, float* zVelR);

	void Launch_ClearRigidForcesAndAddGravity(
		const float* massRB,
		const float* massInvRB,
		float xGravity, float yGravity, float zGravity,
		const float* xVelRB, const float* yVelRB, const float* zVelRB,
		const uint32_t* thrustAxisRB, const float* targetVelRB, const float* maxThrustAccelRB,
		bool addThrust, float timeStep,
		uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xForceRB, float* yForceRB, float* zForceRB,
		float* xTorqueRB, float* yTorqueRB, float* zTorqueRB);

	void Launch_AccumulateRigidParticleNonPressureForces(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const float* xVelR, const float* yVelR, const float* zVelR,
		const float* volR,
		const uint16_t* nbrCountRF,
		const uint64_t* nbrChunkOffsetsRF,
		const uint32_t* nbrChunkBaseIdxRF,
		const uint8_t* nbrChunkFormatRF,
		const uint16_t* nbrListDelta16RF,
		const uint32_t* nbrListAbs32RF,
		float particleSizeInvF,
		float particleSizeSquF,
		float kernelRadiusSqu,
		float cubicSplineAlpha,
		float massF,
		float viscosityB,
		uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xForceR, float* yForceR, float* zForceR);

	void Launch_AccumulateRigidParticlePressureForces(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* pressureF,
		const float* psiR,
		const uint16_t* nbrCountRF,
		const uint64_t* nbrChunkOffsetsRF,
		const uint32_t* nbrChunkBaseIdxRF,
		const uint8_t* nbrChunkFormatRF,
		const uint16_t* nbrListDelta16RF,
		const uint32_t* nbrListAbs32RF,
		float particleSizeInvF,
		float kernelRadiusSqu,
		float cubicSplineAlpha,
		float restDensity,
		float massF,
		float pressGamma,
		uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xForceR, float* yForceR, float* zForceR);

	// sums each body's particle forces over fixed chunks of the by-body index lists, adding the chunk partials in chunk order
	void Launch_ReduceRigidParticleForces(
		const uint32_t* particleOffsetsR_ByBody,
		const uint32_t* particleLocalIdxsR_ByBody,
		const float* xPosRelR,
		const float* yPosRelR,
		const float* zPosRelR,
		const float* xForceR,
		const float* yForceR,
		const float* zForceR,
		const float* a00RB, const float* a01RB, const float* a02RB,
		const float* a10RB, const float* a11RB, const float* a12RB,
		const float* a20RB, const float* a21RB, const float* a22RB,
		uint32_t N_RB,
		uint32_t N_R,
		cudaStream_t stream,
		float* reducePartials,
		// destinations
		float* xForceRB, float* yForceRB, float* zForceRB,
		float* xTorqueRB, float* yTorqueRB, float* zTorqueRB);

	// number of floats in the chunk partials of the per-body reductions
	uint32_t RigidReducePartialCount(uint32_t N_R, uint32_t N_RB);

	void Launch_PredictRigidBodies(
		const float* xVelRB, const float* yVelRB, const float* zVelRB,
		const float* xOmegaRB, const float* yOmegaRB, const float* zOmegaRB,
		const float* xAngMomRB, const float* yAngMomRB, const float* zAngMomRB,
		const float* xForceRB, const float* yForceRB, const float* zForceRB,
		const float* xTorqueRB, const float* yTorqueRB, const float* zTorqueRB,
		const float* a00RB, const float* a01RB, const float* a02RB,
		const float* a10RB, const float* a11RB, const float* a12RB,
		const float* a20RB, const float* a21RB, const float* a22RB,
		const float* massInvRB, const float* stopTimeLeftRB,
		const uint32_t* thrustAxisRB, const float* targetVelRB, float stepEndTime,
		const float* iBodyInv00RB, const float* iBodyInv01RB, const float* iBodyInv02RB,
		const float* iBodyInv10RB, const float* iBodyInv11RB, const float* iBodyInv12RB,
		const float* iBodyInv20RB, const float* iBodyInv21RB, const float* iBodyInv22RB,
		float timeStep,
		uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xVelPredRB, float* yVelPredRB, float* zVelPredRB,
		float* xOmegaPredRB, float* yOmegaPredRB, float* zOmegaPredRB,
		float* xAngMomPredRB, float* yAngMomPredRB, float* zAngMomPredRB);

	void Launch_IntegrateRigidBodies(
		const float* xVelPredRB, const float* yVelPredRB, const float* zVelPredRB,
		const float* xOmegaPredRB, const float* yOmegaPredRB, const float* zOmegaPredRB,
		const float* xAngMomPredRB, const float* yAngMomPredRB, const float* zAngMomPredRB,
		float timeStep,
		uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xCMRB, float* yCMRB, float* zCMRB,
		float* xVelRB, float* yVelRB, float* zVelRB,
		float* xOmegaRB, float* yOmegaRB, float* zOmegaRB,
		float* xAngMomRB, float* yAngMomRB, float* zAngMomRB,
		float* a00RB, float* a01RB, float* a02RB,
		float* a10RB, float* a11RB, float* a12RB,
		float* a20RB, float* a21RB, float* a22RB,
		float* stopTimeLeftRB);

	// counts the rigid neighbors of every boundary particle, returns the number of boundary particles referenced by them
	// (syncs the stream)
	uint32_t Launch_CountRigidBoundaryNeighbors(
		const uint16_t* nbrCountRB,
		const uint64_t* nbrChunkOffsetsRB,
		const uint32_t* nbrChunkBaseIdxRB,
		const uint8_t* nbrChunkFormatRB,
		const uint16_t* nbrListDelta16RB,
		const uint32_t* nbrListAbs32RB,
		uint32_t N_R, uint32_t N_B,
		cudaStream_t stream,
		// destinations
		uint32_t* countsB, uint32_t* contactIdxsB);

	void Launch_BuildRigidBoundaryNeighbors(
		const uint16_t* nbrCountRB,
		const uint64_t* nbrChunkOffsetsRB,
		const uint32_t* nbrChunkBaseIdxRB,
		const uint8_t* nbrChunkFormatRB,
		const uint16_t* nbrListDelta16RB,
		const uint32_t* nbrListAbs32RB,
		const uint32_t* countsB, const uint32_t* contactIdxsB,
		uint32_t N_R, uint32_t N_B, uint32_t N_contactB, uint64_t N_totalRB,
		cudaStream_t stream,
		// destinations
		uint64_t* offsetsRB, uint32_t* localIdxsB, uint32_t* indicesRB, uint64_t* offsetsBR, uint32_t* indicesBR,
		uint32_t* sortKeysBR);

	void Launch_RigidContactGeometry(
		const float* xPosRelR, const float* yPosRelR, const float* zPosRelR,
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const float* a00RB, const float* a01RB, const float* a02RB,
		const float* a10RB, const float* a11RB, const float* a12RB,
		const float* a20RB, const float* a21RB, const float* a22RB,
		const float* iBodyInv00RB, const float* iBodyInv01RB, const float* iBodyInv02RB,
		const float* iBodyInv10RB, const float* iBodyInv11RB, const float* iBodyInv12RB,
		const float* iBodyInv20RB, const float* iBodyInv21RB, const float* iBodyInv22RB,
		uint32_t N_R,
		uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xPosRelWorldR, float* yPosRelWorldR, float* zPosRelWorldR,
		float* iWorldInv00RB, float* iWorldInv01RB, float* iWorldInv02RB,
		float* iWorldInv10RB, float* iWorldInv11RB, float* iWorldInv12RB,
		float* iWorldInv20RB, float* iWorldInv21RB, float* iWorldInv22RB);

	void Launch_RigidContactDensityAndDiagonal(
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volR,
		const float* volB,
		const float* xPosRelWorldR, const float* yPosRelWorldR, const float* zPosRelWorldR,
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const float* iWorldInv00RB, const float* iWorldInv01RB, const float* iWorldInv02RB,
		const float* iWorldInv10RB, const float* iWorldInv11RB, const float* iWorldInv12RB,
		const float* iWorldInv20RB, const float* iWorldInv21RB, const float* iWorldInv22RB,
		const RigidBoundaryContactNeighbors& contactNeighbors,
		float particleSizeInvF,
		float kernelRadiusSqu,
		float cubicSplineAlpha,
		float timeStep,
		uint32_t N_R,
		uint32_t N_B,
		cudaStream_t stream,
		// destinations
		float* densityContactR,
		float* densityContactB,
		float* diagElemContactR,
		float* diagElemContactB,
		float* pressureContactR,
		float* pressureContactB,
		float* sourceTermContactR,
		float* sourceTermContactB,
		float* jacobiOmegaContactR,
		float* jacobiOmegaContactB,
		uint32_t* errorFlags);

	void Launch_RigidContactRelaxation(
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const uint64_t* offsetsBR,
		const uint32_t* indicesBR,
		const float* diagElemContactB,
		uint32_t N_R,
		uint32_t N_RB,
		uint32_t N_B,
		cudaStream_t stream,
		// destinations
		float* jacobiOmegaContactR,
		float* jacobiOmegaContactB,
		uint32_t* N_contactsR_ByBody,
		uint32_t* N_contactsB_ByBody,
		unsigned long long* N_contacts);

	void Launch_RigidContactPressureForces(
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volR,
		const float* volB,
		const float* densityContactR,
		const float* densityContactB,
		const float* pressureContactR,
		const float* pressureContactB,
		const RigidBoundaryContactNeighbors& contactNeighbors,
		float particleSizeInvF,
		float kernelRadiusSqu,
		float cubicSplineAlpha,
		uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xForceContactR, float* yForceContactR, float* zForceContactR);

	void Launch_RigidContactParticleVelocities(
		const float* xPosRelWorldR, const float* yPosRelWorldR, const float* zPosRelWorldR,
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const float* iWorldInv00RB, const float* iWorldInv01RB, const float* iWorldInv02RB,
		const float* iWorldInv10RB, const float* iWorldInv11RB, const float* iWorldInv12RB,
		const float* iWorldInv20RB, const float* iWorldInv21RB, const float* iWorldInv22RB,
		const float* xForceContactRB, const float* yForceContactRB, const float* zForceContactRB,
		const float* xTorqueContactRB, const float* yTorqueContactRB, const float* zTorqueContactRB,
		float timeStep,
		uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xVelContactR, float* yVelContactR, float* zVelContactR);

	// sets the rigid particle pressure accelerations from the contact velocity changes over the step
	void Launch_RigidParticlePressureAccelerations(
		const float* xVelContactR, const float* yVelContactR, const float* zVelContactR,
		float timeStepInv,
		uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xAccPressR, float* yAccPressR, float* zAccPressR);

	// computes the contact density errors of the rigid particles, then of the contact boundary particles,
	// with the sum of the errors counting toward convergence left in errorSum
	void Launch_RigidContactDensityError(
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volR,
		const float* volB,
		const float* xVelR, const float* yVelR, const float* zVelR,
		const float* sourceTermContactR,
		const float* sourceTermContactB,
		const float* pressureContactR,
		const float* pressureContactB,
		const float* diagElemContactR,
		const float* diagElemContactB,
		const RigidBoundaryContactNeighbors& contactNeighbors,
		float particleSizeInvF,
		float kernelRadiusSqu,
		float cubicSplineAlpha,
		float timeStep,
		uint32_t N_R,
		uint32_t N_B,
		cudaStream_t stream,
		// destinations
		float* densityErrorContactR,
		float* densityErrorContactB,
		double* partialErrorSums,
		double* errorSum,
		uint32_t* errorFlags);

	// number of block partials of the rigid contact density error sum
	uint32_t RigidContactDensityErrorPartialCount(uint32_t N_R, uint32_t N_B);

	void Launch_RigidContactPressureRelaxedJacobi(
		const float* densityErrorContact,
		const float* diagElemContact,
		const float* jacobiOmegaContact,
		uint32_t N,
		cudaStream_t stream,
		// destinations
		float* pressureContact,
		uint32_t* errorFlags);

	// computes Coulomb friction forces of rigid particles per contact pair, from the pair's pressure force
	// (both sides of a pair get the same force size, capped where it stops their share of the relative tangential velocity)
	void Launch_RigidContactFrictionForces(
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volR,
		const float* volB,
		const float* densityContactR,
		const float* densityContactB,
		const float* pressureContactR,
		const float* pressureContactB,
		const float* xVelPredR, const float* yVelPredR, const float* zVelPredR,
		const float* xVelContactR, const float* yVelContactR, const float* zVelContactR,
		const float* xPosRelWorldR, const float* yPosRelWorldR, const float* zPosRelWorldR,
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const float* iWorldInv00RB, const float* iWorldInv01RB, const float* iWorldInv02RB,
		const float* iWorldInv10RB, const float* iWorldInv11RB, const float* iWorldInv12RB,
		const float* iWorldInv20RB, const float* iWorldInv21RB, const float* iWorldInv22RB,
		const float* jacobiOmegaContactR,
		const RigidBoundaryContactNeighbors& contactNeighbors,
		float particleSizeInvF,
		float kernelRadiusSqu,
		float cubicSplineAlpha,
		float frictionCoeff,
		float timeStep,
		uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xForceContactR, float* yForceContactR, float* zForceContactR);

	void Launch_AddRigidContactLoads(
		const float* xForceContactRB, const float* yForceContactRB, const float* zForceContactRB,
		const float* xTorqueContactRB, const float* yTorqueContactRB, const float* zTorqueContactRB,
		uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xForceRB, float* yForceRB, float* zForceRB,
		float* xTorqueRB, float* yTorqueRB, float* zTorqueRB);

} // namespace GPU
