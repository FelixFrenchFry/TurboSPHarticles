// sph_solver.cpp

// external
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <spdlog/spdlog.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/partitioner.h>

// internal
#include "source/simulation/core/solver_constants.h"
#include "neighbor_lists.h"
#include "neighbor_search.h"
#include "cpu_simd_backend.h"
#include "sph_solver.h"
#include "source/simulation/cpu_simd/simd.h"
#if defined(_MSC_VER)
	#define RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
	#define RESTRICT __restrict__
#else
	#define RESTRICT
#endif



using namespace Sim;

void SimBackend_CPU_SIMD::Step_IISPH(const SimParams& params)
{
	// distributed execution path
	if (distributedFluidSolverSync_)
	{
		if (params.rigidCouplingMode == Base::RigidCouplingMode::Interlinked && N_RB_ > 0)
		{
			throw std::runtime_error("CPU distributed steps currently require 'Sequential' rigid coupling.");
		}
		Step_IISPH_Distributed(params);
		return;
	}
	if (params.rigidContactDiagonal != Base::RigidContactDiagonal::Full)
	{
		// TODO: update this when the other diagonal is implemented
		throw std::runtime_error("CPU rigid solving currently requires the 'Full' contact diagonal.");
	}

	// --- [ temporary pre-computed constants ] ------------------------------------------------------

	// misc hoisted constants
	const SolverConstants solverConstants = BuildSolverConstants(params.particleSizeF, params.restDensity);
	const float timeStep = params.timeStep;
	const float sizeInvF = solverConstants.sizeInvF;
	const float sizeSquF = solverConstants.sizeSquF;
	const float kernelRadiusSqu = params.kernelRadiusSqu;
	const float cubicSplineAlpha = solverConstants.cubicSplineAlpha;
	const float restDensitySquInv = solverConstants.restDensitySquInv;
	const float massF = params.massF;

	// --- [ particle data re-ordering ] -------------------------------------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::ParticleData_Reordering);
	neighborSearch_->DataReOrder_SolverStep(params);
	ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(false);
	affinityParts_ = std::make_unique<StepAffinityPartitioners>(); // reset mapping
	benchmarksTracker_.StopBench(Bench::BenchOp::ParticleData_Reordering);

	// restricted pointers for all the SoA particle properties
	float* RESTRICT xPosF = xPosF_.data();
	float* RESTRICT yPosF = yPosF_.data();
	float* RESTRICT zPosF = zPosF_.data();
	float* RESTRICT xPosB = xPosB_.data();
	float* RESTRICT yPosB = yPosB_.data();
	float* RESTRICT zPosB = zPosB_.data();
	float* RESTRICT xPosR = xPosR_.data();
	float* RESTRICT yPosR = yPosR_.data();
	float* RESTRICT zPosR = zPosR_.data();
	float* RESTRICT xVelF = xVelF_.data();
	float* RESTRICT yVelF = yVelF_.data();
	float* RESTRICT zVelF = zVelF_.data();
	float* RESTRICT xVelR = xVelR_.data();
	float* RESTRICT yVelR = yVelR_.data();
	float* RESTRICT zVelR = zVelR_.data();
	float* RESTRICT xVelPredF = xVelPredF_.data();
	float* RESTRICT yVelPredF = yVelPredF_.data();
	float* RESTRICT zVelPredF = zVelPredF_.data();
	float* RESTRICT xAccPressF = xAccPressF_.data();
	float* RESTRICT yAccPressF = yAccPressF_.data();
	float* RESTRICT zAccPressF = zAccPressF_.data();
	float* RESTRICT xForceR = xForceR_.data();
	float* RESTRICT yForceR = yForceR_.data();
	float* RESTRICT zForceR = zForceR_.data();
	float* RESTRICT sourceTermF = sourceTermF_.data();
	float* RESTRICT diagElemF = diagElemF_.data();
	float* RESTRICT pressureF = pressureF_.data();
	float* RESTRICT densityF = densityF_.data();
	float* RESTRICT volB = volB_.data();
	float* RESTRICT volR = volR_.data();
	float* RESTRICT psiB = psiB_.data();
	float* RESTRICT psiR = psiR_.data();
	NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList = *neighborList_;

	// --- [ neighbor search ] -----------------------------------------------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Construction);
	neighborSearch_->Construct(params);
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Construction);

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Query);
	neighborSearch_->Query_Count(params);
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Query);

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Construction);
	neighborList.Finalize_Count();
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Construction);

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Query);
	neighborSearch_->Query_Fill(params);
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Query);

	// --- [ density computations ] ------------------------------------------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::Density_Computation);
	CPU::Density_ChunkedSELL(
		xPosF, yPosF, zPosF,
		xPosB, yPosB, zPosB,
		xPosR, yPosR, zPosR,
		psiB, psiR,
		neighborList,
		sizeInvF, kernelRadiusSqu, cubicSplineAlpha, massF, N_F_,
		densityF);
	benchmarksTracker_.StopBench(Bench::BenchOp::Density_Computation);

	// --- [ non-pressure accelerations ] ------------------------------------------------------------

	if (N_RB_ > 0)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_ForceAccumulation);
		ClearRigidForcesAndAddGravity(params);
		benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_ForceAccumulation);
	}

	benchmarksTracker_.StartBench(Bench::BenchOp::NonPressure_Acceleration);
	CPU::NonPressureAcceleration_ChunkedSELL(
		xPosF, yPosF, zPosF,
		xPosB, yPosB, zPosB,
		xPosR, yPosR, zPosR,
		xVelF, yVelF, zVelF,
		xVelR, yVelR, zVelR,
		densityF,
		volB, volR,
		neighborList,
		timeStep, sizeInvF, sizeSquF,
		cubicSplineAlpha, massF,
		params.viscosityF, params.viscosityB,
		params.gravity.x, params.gravity.y, params.gravity.z, N_F_,
		xVelPredF, yVelPredF, zVelPredF);
	benchmarksTracker_.StopBench(Bench::BenchOp::NonPressure_Acceleration);

	if (N_RB_ > 0)
	{
		// accumulate rigid particle forces and torques
		benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_ForceAccumulation);
		CPU::AccumulateRigidParticleNonPressureForces_ChunkedSELL(
			xPosF, yPosF, zPosF,
			xPosR, yPosR, zPosR,
			xVelF, yVelF, zVelF,
			xVelR, yVelR, zVelR,
			volR,
			neighborList,
			sizeInvF, sizeSquF,
			cubicSplineAlpha, massF, params.viscosityB, N_R_,
			xForceR, yForceR, zForceR);

		// reduce rigid particle forces into body force and torque, and predict rigid body states
		ReduceRigidParticleForcesToBody(RigidForceSource::Fluid);
		PredictRigidBodies(timeStep);
		PredictRigidParticleVelocities();
		benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_ForceAccumulation);
	}

	// --- [ source-term (density invariance) and diagonal elements ] --------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_SourceAndDiagonal);
	CPU::SourceTermAndDiagonalElementAndPressureJacobiInit_ChunkedSELL(
		xPosF, yPosF, zPosF,
		xPosB, yPosB, zPosB,
		xPosR, yPosR, zPosR,
		xVelPredF, yVelPredF, zVelPredF,
		xVelPredR_.data(), yVelPredR_.data(), zVelPredR_.data(),
		densityF,
		psiB, psiR,
		neighborList,
		timeStep, sizeInvF, cubicSplineAlpha,
		params.restDensity, restDensitySquInv,
		massF, params.pressGamma, params.jacobiOmega,
		params.jacobiWarmStart, N_F_,
		sourceTermF, diagElemF, pressureF);
	benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_SourceAndDiagonal);

	// --- [ relaxed Jacobi solver for pressure ] ----------------------------------------------------

	// interlinked coupling iterates the rigid contact solver one-to-one with the fluid solver
	const bool interlinkedRigidCoupling =
		params.rigidCouplingMode == Base::RigidCouplingMode::Interlinked && N_RB_ > 0;
	const bool rigidContactsPreviouslyConverged = rigidContactReport_.converged;
	if (interlinkedRigidCoupling)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_StateUpdate);
		(void)PrepareRigidContacts(params);
		benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_StateUpdate);
	}

	benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);

	// reset solver-related variables
	N_solverIters_ = 1;
	avgRelDensityErrorF_raw_ = 0.0f;
	avgRelDensityErrorF_pos_ = 0.0f;
	avgRelDensityErrorF_abs_ = 0.0f;

	while (N_F_ > 0 || interlinkedRigidCoupling) // Jacobi iteration loop
	{
		PressureSolveErrorSums errorSums{};

		// compute pressure acceleration from current pressure field
		CPU::PressureAcceleration_ChunkedSELL(
			xPosF, yPosF, zPosF,
			xPosB, yPosB, zPosB,
			xPosR, yPosR, zPosR,
			pressureF,
			psiB, psiR,
			neighborList,
			sizeInvF, cubicSplineAlpha, params.restDensity,
			massF, params.pressGamma, N_F_, affinityParts_->full,
			xAccPressF, yAccPressF, zAccPressF);

		N_solverIters_++;

		// fixed iterations only read the error sums of the last one
		// (and iterations below minSolverIters cannot terminate, so they skip them too)
		const bool computeErrors = N_solverIters_ >= params.minSolverIters &&
			(params.solverTerminationCond != Base::SolverTerminationCond::FixedIters ||
			 TerminationConditionSatisfied(params));

		// rigid pressure loads of the current fluid and contact pressures, then the next contact pressures
		if (interlinkedRigidCoupling)
		{
			benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
			benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_StateUpdate);
			IterateRigidContacts(params, true);
			UpdateRigidContactPressures();
			benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_StateUpdate);
			benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);
		}

		// update system vector and pressure
		CPU::PressureRelaxedJacobiSolver_ChunkedSELL(
			xPosF, yPosF, zPosF,
			xPosB, yPosB, zPosB,
			xPosR, yPosR, zPosR,
			xAccPressF, yAccPressF, zAccPressF,
			interlinkedRigidCoupling ? xAccPressR_.data() : nullptr,
			interlinkedRigidCoupling ? yAccPressR_.data() : nullptr,
			interlinkedRigidCoupling ? zAccPressR_.data() : nullptr,
			sourceTermF, diagElemF,
			psiB, psiR,
			neighborList,
			timeStep, sizeInvF, cubicSplineAlpha,
			params.restDensity, massF, params.jacobiOmega,
			N_F_, affinityParts_->full, pressureF, nullptr, errorSums, {}, false, computeErrors);

		// without fluid particles only the rigid contacts decide the termination
		if (computeErrors && N_F_ > 0)
		{
			avgRelDensityErrorF_raw_ = static_cast<float>(errorSums.raw)
				/ static_cast<float>(N_F_);
			avgRelDensityErrorF_pos_ = static_cast<float>(errorSums.pos)
				/ static_cast<float>(N_F_);
			avgRelDensityErrorF_abs_ = static_cast<float>(errorSums.abs)
				/ static_cast<float>(N_F_);
		}

		if (TerminationConditionSatisfied(params)) { break; }
	}

	benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);

	// --- [ finalize pressure acceleration ] --------------------------------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_Acceleration);
	CPU::PressureAcceleration_ChunkedSELL(
		xPosF, yPosF, zPosF,
		xPosB, yPosB, zPosB,
		xPosR, yPosR, zPosR,
		pressureF,
		psiB, psiR,
		neighborList,
		sizeInvF, cubicSplineAlpha, params.restDensity,
		massF, params.pressGamma, N_F_, affinityParts_->full,
		xAccPressF, yAccPressF, zAccPressF);
	benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_Acceleration);

	if (N_RB_ > 0)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_ForceAccumulation);
		CPU::AccumulateRigidParticlePressureForces_ChunkedSELL(
			xPosF, yPosF, zPosF,
			xPosR, yPosR, zPosR,
			pressureF,
			psiR,
			neighborList,
			sizeInvF, cubicSplineAlpha, params.restDensity,
			massF, params.pressGamma, N_R_,
			xForceR, yForceR, zForceR);

		// reduce rigid particle forces into body force and torque
		ClearRigidForcesAndAddGravity(params);
		ReduceRigidParticleForcesToBody(RigidForceSource::Fluid);
		benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_ForceAccumulation);
	}

	// --- [ integrate velocity and position ] -------------------------------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::Particle_Integration);
	CPU::Integration(
		xVelPredF, yVelPredF, zVelPredF,
		xAccPressF, yAccPressF, zAccPressF,
		timeStep, N_F_,
		xPosF, yPosF, zPosF,
		xVelF, yVelF, zVelF);
	benchmarksTracker_.StopBench(Bench::BenchOp::Particle_Integration);

	if (N_RB_ > 0 && integrateRigidBodies_)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_StateUpdate);
		if (interlinkedRigidCoupling) { FinishRigidContacts(params, rigidContactsPreviouslyConverged); }
		else { SolveRigidContacts(params); }
		PredictRigidBodies(timeStep);
		IntegrateRigidBodies(timeStep);
		UpdateRigidParticles();
		benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_StateUpdate);
	}
}

void SimBackend_CPU_SIMD::Step_IISPH_Distributed(const SimParams& params)
{
	I_DistributedFluidSolverSync& sync = *distributedFluidSolverSync_;
	const bool computeFirstHaloLayerPressAcc =
		params.distHaloMode == Base::DistHaloMode::DoubleHalo;

	// --- [ temporary pre-computed constants ] ------------------------------------------------------

	// misc hoisted constants
	const SolverConstants solverConstants = BuildSolverConstants(params.particleSizeF, params.restDensity);
	const float timeStep = params.timeStep;
	const float sizeInvF = solverConstants.sizeInvF;
	const float sizeSquF = solverConstants.sizeSquF;
	const float kernelRadiusSqu = params.kernelRadiusSqu;
	const float cubicSplineAlpha = solverConstants.cubicSplineAlpha;
	const float restDensitySquInv = solverConstants.restDensitySquInv;
	const float massF = params.massF;

	// --- [ particle data re-ordering ] -------------------------------------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::ParticleData_Reordering);
	neighborSearch_->DataReOrder_SolverStep(params);
	// update owned indices and the synchronization plan for the reordered storage
	ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(computeFirstHaloLayerPressAcc);
	affinityParts_ = std::make_unique<StepAffinityPartitioners>(); // reset mapping
	benchmarksTracker_.StopBench(Bench::BenchOp::ParticleData_Reordering);

	// restricted pointers for all the SoA particle properties
	float* RESTRICT xPosF = xPosF_.data();
	float* RESTRICT yPosF = yPosF_.data();
	float* RESTRICT zPosF = zPosF_.data();
	float* RESTRICT xPosB = xPosB_.data();
	float* RESTRICT yPosB = yPosB_.data();
	float* RESTRICT zPosB = zPosB_.data();
	float* RESTRICT xPosR = xPosR_.data();
	float* RESTRICT yPosR = yPosR_.data();
	float* RESTRICT zPosR = zPosR_.data();
	float* RESTRICT xVelF = xVelF_.data();
	float* RESTRICT yVelF = yVelF_.data();
	float* RESTRICT zVelF = zVelF_.data();
	float* RESTRICT xVelR = xVelR_.data();
	float* RESTRICT yVelR = yVelR_.data();
	float* RESTRICT zVelR = zVelR_.data();
	float* RESTRICT xVelPredF = xVelPredF_.data();
	float* RESTRICT yVelPredF = yVelPredF_.data();
	float* RESTRICT zVelPredF = zVelPredF_.data();
	float* RESTRICT xAccPressF = xAccPressF_.data();
	float* RESTRICT yAccPressF = yAccPressF_.data();
	float* RESTRICT zAccPressF = zAccPressF_.data();
	float* RESTRICT xForceR = xForceR_.data();
	float* RESTRICT yForceR = yForceR_.data();
	float* RESTRICT zForceR = zForceR_.data();
	float* RESTRICT sourceTermF = sourceTermF_.data();
	float* RESTRICT diagElemF = diagElemF_.data();
	float* RESTRICT pressureF = pressureF_.data();
	float* RESTRICT densityF = densityF_.data();
	float* RESTRICT volB = volB_.data();
	float* RESTRICT volR = volR_.data();
	float* RESTRICT psiB = psiB_.data();
	float* RESTRICT psiR = psiR_.data();
	NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList = *neighborList_;

	// --- [ neighbor search ] -----------------------------------------------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Construction);
	neighborSearch_->Construct(params);
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Construction);

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Query);
	neighborSearch_->Query_Count(params);
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Query);

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Construction);
	neighborList.Finalize_Count();
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Construction);

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Query);
	neighborSearch_->Query_Fill(params);
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Query);

	// --- [ density computations ] ------------------------------------------------------------------
	// exported outer values are complete before Begin, inner work cannot require halo results,
	// and every consumer of received values runs only after End

	benchmarksTracker_.StartBench(Bench::BenchOp::Density_Computation);
	const auto computeDensity = [&](const std::span<const uint32_t> chunkIdxs)
	{
		CPU::Density_ChunkedSELL(
			xPosF, yPosF, zPosF,
			xPosB, yPosB, zPosB,
			xPosR, yPosR, zPosR,
			psiB, psiR,
			neighborList,
			sizeInvF, kernelRadiusSqu, cubicSplineAlpha, massF, N_ownedF_,
			densityF, chunkIdxs, true);
	};
	computeDensity(outerFluidChunkIdxs_);
	benchmarksTracker_.StopBench(Bench::BenchOp::Density_Computation);
	BeginFluidFieldSync(
		{ std::span<float>(densityF_.data(), N_F_), {}, {} }, 1,
		Base::DistHaloMode::SingleHalo,
		Sim::FluidSolverSyncPhase::Density);
	benchmarksTracker_.StartBench(Bench::BenchOp::Density_Computation);
	ComputeInnerFluidChunksWithSyncProgress([&]()
	{
		computeDensity(innerFluidChunkIdxs_);
	});
	benchmarksTracker_.StopBench(Bench::BenchOp::Density_Computation);
	EndFluidFieldSync();

	// --- [ non-pressure accelerations ] ------------------------------------------------------------

	if (N_RB_ > 0)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_ForceAccumulation);
		ClearRigidForcesAndAddGravity(params);
		benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_ForceAccumulation);
	}

	benchmarksTracker_.StartBench(Bench::BenchOp::NonPressure_Acceleration);
	const auto computeNonPressureAcceleration =
		[&](const std::span<const uint32_t> chunkIdxs)
	{
		CPU::NonPressureAcceleration_ChunkedSELL(
			xPosF, yPosF, zPosF,
			xPosB, yPosB, zPosB,
			xPosR, yPosR, zPosR,
			xVelF, yVelF, zVelF,
			xVelR, yVelR, zVelR,
			densityF,
			volB, volR,
			neighborList,
			timeStep, sizeInvF, sizeSquF,
			cubicSplineAlpha, massF,
			params.viscosityF, params.viscosityB,
			params.gravity.x, params.gravity.y, params.gravity.z, N_ownedF_,
			xVelPredF, yVelPredF, zVelPredF, chunkIdxs, true);
	};
	computeNonPressureAcceleration(outerFluidChunkIdxs_);
	benchmarksTracker_.StopBench(Bench::BenchOp::NonPressure_Acceleration);
	BeginFluidFieldSync(
		{
			std::span<float>(xVelPredF_.data(), N_F_),
			std::span<float>(yVelPredF_.data(), N_F_),
			std::span<float>(zVelPredF_.data(), N_F_)
		}, 3,
		Base::DistHaloMode::SingleHalo,
		Sim::FluidSolverSyncPhase::PredictedVelocity);
	benchmarksTracker_.StartBench(Bench::BenchOp::NonPressure_Acceleration);
	ComputeInnerFluidChunksWithSyncProgress([&]()
	{
		computeNonPressureAcceleration(innerFluidChunkIdxs_);
	});
	benchmarksTracker_.StopBench(Bench::BenchOp::NonPressure_Acceleration);
	EndFluidFieldSync();

	if (N_RB_ > 0)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_ForceAccumulation);
		CPU::AccumulateRigidParticleNonPressureForces_ChunkedSELL(
			xPosF, yPosF, zPosF,
			xPosR, yPosR, zPosR,
			xVelF, yVelF, zVelF,
			xVelR, yVelR, zVelR,
			volR,
			neighborList,
			sizeInvF, sizeSquF,
			cubicSplineAlpha, massF, params.viscosityB, N_ownedR_,
			xForceR, yForceR, zForceR);
		benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_ForceAccumulation);
	}

	// --- [ source-term (density invariance) and diagonal elements ] --------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_SourceAndDiagonal);
	const auto computeSourceAndDiagonal = [&](const std::span<const uint32_t> chunkIdxs)
	{
		CPU::SourceTermAndDiagonalElementAndPressureJacobiInit_ChunkedSELL(
			xPosF, yPosF, zPosF,
			xPosB, yPosB, zPosB,
			xPosR, yPosR, zPosR,
			xVelPredF, yVelPredF, zVelPredF,
			xVelR, yVelR, zVelR,
			densityF,
			psiB, psiR,
			neighborList,
			timeStep, sizeInvF, cubicSplineAlpha,
			params.restDensity, restDensitySquInv,
			massF, params.pressGamma, params.jacobiOmega,
			params.jacobiWarmStart, N_ownedF_,
			sourceTermF, diagElemF, pressureF, chunkIdxs, true);
	};
	computeSourceAndDiagonal(outerFluidChunkIdxs_);
	benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_SourceAndDiagonal);
	BeginFluidFieldSync(
		{ std::span<float>(pressureF_.data(), N_F_), {}, {} }, 1, params.distHaloMode,
		Sim::FluidSolverSyncPhase::InitialPressure);
	benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_SourceAndDiagonal);
	ComputeInnerFluidChunksWithSyncProgress([&]()
	{
		computeSourceAndDiagonal(innerFluidChunkIdxs_);
	});
	benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_SourceAndDiagonal);
	EndFluidFieldSync();

	// --- [ relaxed Jacobi solver for pressure ] ----------------------------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);

	// reset solver-related variables
	const uint64_t N_globalF = sync.GetGlobalFluidParticleCount();
	N_solverIters_ = 1;
	avgRelDensityErrorF_raw_ = 0.0f;
	avgRelDensityErrorF_pos_ = 0.0f;
	avgRelDensityErrorF_abs_ = 0.0f;

	while (N_globalF > 0) // Jacobi iteration loop
	{
		// compute pressure acceleration from current pressure field
		const auto computePressureAcceleration = [&](
			const std::span<const uint32_t> chunkIdxs,
			const uint32_t N_fluidCenters,
			const uint8_t* particleFlags,
			tbb::affinity_partitioner& affPart)
		{
			CPU::PressureAcceleration_ChunkedSELL(
				xPosF, yPosF, zPosF,
				xPosB, yPosB, zPosB,
				xPosR, yPosR, zPosR,
				pressureF,
				psiB, psiR,
				neighborList,
				sizeInvF, cubicSplineAlpha, params.restDensity,
				massF, params.pressGamma, N_fluidCenters, affPart,
				xAccPressF, yAccPressF, zAccPressF,
				chunkIdxs, true, particleFlags);
		};

		if (computeFirstHaloLayerPressAcc)
		{
			computePressureAcceleration(
				pressureAccChunkIdxs_, N_F_, pressureAccFluidParticleFlags_.data(),
				affinityParts_->pressureAcc);
		}
		else
		{
			computePressureAcceleration(
				outerFluidChunkIdxs_, N_ownedF_, nullptr, affinityParts_->outer);
			benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
			BeginFluidFieldSync(
				{
					std::span<float>(xAccPressF_.data(), N_F_),
					std::span<float>(yAccPressF_.data(), N_F_),
					std::span<float>(zAccPressF_.data(), N_F_)
				}, 3,
				Base::DistHaloMode::SingleHalo,
				Sim::FluidSolverSyncPhase::PressureAcceleration);
			benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);
			ComputeInnerFluidChunksWithSyncProgress([&]()
			{
				computePressureAcceleration(
					innerFluidChunkIdxs_, N_ownedF_, nullptr, affinityParts_->inner);
			});
			benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
			EndFluidFieldSync();
			benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);
		}

		N_solverIters_++;

		// fixed iterations only read the error sums of the last one
		// (and iterations below minSolverIters cannot terminate, so they skip them too)
		const bool computeErrors = N_solverIters_ >= params.minSolverIters &&
			(params.solverTerminationCond != Base::SolverTerminationCond::FixedIters ||
			 TerminationConditionSatisfied(params));

		// update system vector and pressure
		const auto updatePressure = [&](const std::span<const uint32_t> chunkIdxs,
			tbb::affinity_partitioner& affPart)
		{
			PressureSolveErrorSums errorSums{};
			CPU::PressureRelaxedJacobiSolver_ChunkedSELL(
				xPosF, yPosF, zPosF,
				xPosB, yPosB, zPosB,
				xPosR, yPosR, zPosR,
				xAccPressF, yAccPressF, zAccPressF,
				nullptr, nullptr, nullptr,
				sourceTermF, diagElemF,
				psiB, psiR,
				neighborList,
				timeStep, sizeInvF, cubicSplineAlpha,
				params.restDensity, massF, params.jacobiOmega,
				N_ownedF_, affPart, pressureF,
				nullptr, errorSums,
				chunkIdxs, true, computeErrors);
			return errorSums;
		};

		PressureSolveErrorSums localErrorSums = updatePressure(
			outerFluidChunkIdxs_, affinityParts_->outer);
		benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
		BeginFluidFieldSync(
			{ std::span<float>(pressureF_.data(), N_F_), {}, {} }, 1, params.distHaloMode,
			Sim::FluidSolverSyncPhase::Pressure);
		benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);
		PressureSolveErrorSums innerErrorSums;
		ComputeInnerFluidChunksWithSyncProgress([&]()
		{
			innerErrorSums = updatePressure(innerFluidChunkIdxs_, affinityParts_->inner);
		});
		localErrorSums.raw += innerErrorSums.raw;
		localErrorSums.pos += innerErrorSums.pos;
		localErrorSums.abs += innerErrorSums.abs;
		benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
		EndFluidFieldSync();
		benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);

		if (computeErrors)
		{
			// make every rank use the same global convergence criterion
			benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
			benchmarksTracker_.StartBench(Bench::BenchOp::Dist_HaloFieldExchange);
			const auto mpiBegin = std::chrono::steady_clock::now();
			const PressureSolveErrorSums errorSums =
				sync.GlobalizePressureSolveErrorSums(localErrorSums);
			benchmarksTracker_.AddTimingSample(Bench::BenchOp::Dist_RankMpi, static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - mpiBegin).count()));
			benchmarksTracker_.StopBench(Bench::BenchOp::Dist_HaloFieldExchange);
			benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);
			const double N_globalF_inv = 1.0 / static_cast<double>(N_globalF);
			avgRelDensityErrorF_raw_ = static_cast<float>(errorSums.raw * N_globalF_inv);
			avgRelDensityErrorF_pos_ = static_cast<float>(errorSums.pos * N_globalF_inv);
			avgRelDensityErrorF_abs_ = static_cast<float>(errorSums.abs * N_globalF_inv);
		}

		if (TerminationConditionSatisfied(params)) { break; }
	}

	benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);

	// --- [ finalize pressure acceleration ] --------------------------------------------------------

	benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_Acceleration);
	CPU::PressureAcceleration_ChunkedSELL(
		xPosF, yPosF, zPosF,
		xPosB, yPosB, zPosB,
		xPosR, yPosR, zPosR,
		pressureF,
		psiB, psiR,
		neighborList,
		sizeInvF, cubicSplineAlpha, params.restDensity,
		massF, params.pressGamma, N_ownedF_, affinityParts_->full,
		xAccPressF, yAccPressF, zAccPressF);
	benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_Acceleration);

	if (N_RB_ > 0)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_ForceAccumulation);
		CPU::AccumulateRigidParticlePressureForces_ChunkedSELL(
			xPosF, yPosF, zPosF,
			xPosR, yPosR, zPosR,
			pressureF,
			psiR,
			neighborList,
			sizeInvF, cubicSplineAlpha, params.restDensity,
			massF, params.pressGamma, N_ownedR_,
			xForceR, yForceR, zForceR);

		// reduce rigid particle forces into body force and torque
		ReduceRigidParticleForcesToBody(RigidForceSource::Fluid);
		benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_ForceAccumulation);
	}

	// --- [ integrate velocity and position ] -------------------------------------------------------

	// integrate owned fluid particles only
	benchmarksTracker_.StartBench(Bench::BenchOp::Particle_Integration);
	CPU::Integration(
		xVelPredF, yVelPredF, zVelPredF,
		xAccPressF, yAccPressF, zAccPressF,
		timeStep, N_ownedF_,
		xPosF, yPosF, zPosF,
		xVelF, yVelF, zVelF);
	benchmarksTracker_.StopBench(Bench::BenchOp::Particle_Integration);

	// rigid bodies are integrated after their forces are reduced across ranks
}

bool SimBackend_CPU_SIMD::TerminationConditionSatisfied(const SimParams& params) const
{
	// check min/max iteration condition for potential early-out
	if (N_solverIters_ < params.minSolverIters) { return false; }
	if (N_solverIters_ >= params.maxSolverIters) { return true; }

	bool satisfied = false;

	// check actual termination condition
	switch (params.solverTerminationCond)
	{
	case Base::SolverTerminationCond::FixedIters:
		if (N_solverIters_ >= params.fixedIters)
		{
			satisfied = true;
		}
		break;

	case Base::SolverTerminationCond::RelDensityError_Raw:
		if (avgRelDensityErrorF_raw_ <= params.densityDevTarget)
		{
			satisfied = true;
		}
		break;

	case Base::SolverTerminationCond::RelDensityError_Pos:
		if (avgRelDensityErrorF_pos_ <= params.densityDevTarget)
		{
			satisfied = true;
		}
		break;
	case Base::SolverTerminationCond::RelDensityError_Abs:
		if (avgRelDensityErrorF_abs_ <= params.densityDevTarget)
		{
			satisfied = true;
		}
		break;
	default:
		if (N_solverIters_ >= 3)
		{
			satisfied = true;
		}
		break;
	}

	// interlinked rigid coupling also waits for the rigid contacts, except with fixed iterations
	if (params.solverTerminationCond != Base::SolverTerminationCond::FixedIters &&
		params.rigidCouplingMode == Base::RigidCouplingMode::Interlinked)
	{
		satisfied = satisfied && rigidContactReport_.converged;
	}

	return satisfied;
}

void CPU::Density_ChunkedSELL(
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
	const NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
	const float particleSizeInvF, const float kernelRadiusSqu,
	const float cubicSplineAlpha, const float massF,
	const uint32_t N_F,
	// destinations
	float* RESTRICT densityF,
	const std::span<const uint32_t> selectedChunkIdxs,
	const bool useSelectedChunks)
{
	const uint32_t N_chunks = useSelectedChunks
		? static_cast<uint32_t>(selectedChunkIdxs.size())
		: neighborList.ChunkNumTotal();
	const CPU::Float32xSIMD massFV = CPU::SetFloat32xSIMD(massF);
	const CPU::KernelConstants_CubicSpline_SIMD kernelConstants =
		CPU::BuildKernelConstants_CubicSpline_SIMD(particleSizeInvF, cubicSplineAlpha);
	const CPU::Float32xSIMD weightScaleFV = CPU::SetFloat32xSIMD(
		massF * cubicSplineAlpha * particleSizeInvF * particleSizeInvF * particleSizeInvF);

	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_chunks),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t workIdx = r.begin(); workIdx != r.end(); workIdx++)
			{
				const uint32_t chunk = useSelectedChunks
					? selectedChunkIdxs[workIdx] : workIdx;
				const ChunkedSELLNeighborSpan_Read nbrFF = neighborList.FFChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFB = neighborList.FBChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFR = neighborList.FRChunk(chunk);
				const uint32_t begin = nbrFF.begin;
				const uint32_t end = std::min(nbrFF.end, N_F);
				if (begin >= end) { continue; }

				// one SELL chunk, covering up to CPU::N_SIMD_WIDTH consecutive fluid particles
				const CPU::Float32xSIMD xi = CPU::LoadFloat32xSIMDPartial(xPosF, begin, end);
				const CPU::Float32xSIMD yi = CPU::LoadFloat32xSIMDPartial(yPosF, begin, end);
				const CPU::Float32xSIMD zi = CPU::LoadFloat32xSIMDPartial(zPosF, begin, end);

				CPU::Float32xSIMD tmp_densityF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_densityB = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_densityR = CPU::ZeroFloat32xSIMD();

				// FF density contribution
				if (nbrFF.dict)
				{
					// every dict entry of the chunk against all lanes, broadcast instead of gathered
					// (the kernel is zero for the lanes it is not a neighbor of)
					const float* const RESTRICT xPosNbrF = xPosF;
					const float* const RESTRICT yPosNbrF = yPosF;
					const float* const RESTRICT zPosNbrF = zPosF;
					CPU::Float32xSIMD weightSumFF = CPU::ZeroFloat32xSIMD();
					for (uint32_t dictIdx = 0; dictIdx < nbrFF.N_dict; dictIdx++)
					{
						const uint32_t j = nbrFF.ReadDictNeighborIdx(dictIdx);

						const CPU::Float32xSIMD dx = xi - CPU::SetFloat32xSIMD(xPosNbrF[j]);
						const CPU::Float32xSIMD dy = yi - CPU::SetFloat32xSIMD(yPosNbrF[j]);
						const CPU::Float32xSIMD dz = zi - CPU::SetFloat32xSIMD(zPosNbrF[j]);

						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						weightSumFF += CPU::KernelWeightUnscaled_CubicSpline_SIMD(distSqu, kernelConstants);
					}
					// mass, alpha and 1 / size^3 scale the whole FF sum
					tmp_densityF = weightSumFF * weightScaleFV;
				}
				else
				{
					const CPU::UInt32xSIMD countFF = CPU::LoadUInt16AsUInt32xSIMD(nbrFF.counts + begin);

					for (uint32_t k = 0; k < nbrFF.pitch; k++)
					{
						// one SELL column, storing neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFF);
						const CPU::UInt32xSIMD idxJ = nbrFF.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosF, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosF, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosF, idxJ);

						const CPU::Float32xSIMD kw = CPU::ZeroMaskedFloat32xSIMD(
							CPU::KernelWeight_CubicSpline_SIMD(
								dx, dy, dz, particleSizeInvF,
								kernelRadiusSqu, cubicSplineAlpha), mask);
						// padded lanes gathered valid indices but contribute zero
						tmp_densityF = xsimd::fma(massFV, kw, tmp_densityF);
					}
				}

				// FB density contribution
				{
					const CPU::UInt32xSIMD countFB = CPU::LoadUInt16AsUInt32xSIMD(nbrFB.counts + begin);

					for (uint32_t k = 0; k < nbrFB.pitch; k++)
					{
						// one SELL column, storing neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFB);
						const CPU::UInt32xSIMD idxJ = nbrFB.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosB, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosB, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosB, idxJ);

						const CPU::Float32xSIMD kw = CPU::ZeroMaskedFloat32xSIMD(
							CPU::KernelWeight_CubicSpline_SIMD(
								dx, dy, dz, particleSizeInvF,
								kernelRadiusSqu, cubicSplineAlpha), mask);
						const CPU::Float32xSIMD psiBj = CPU::GatherFloat32xSIMD(psiB, idxJ);
						// padded lanes gathered valid indices but contribute zero
						tmp_densityB = xsimd::fma(psiBj, kw, tmp_densityB);
					}
				}

				// FR density contribution
				{
					const CPU::UInt32xSIMD countFR = CPU::LoadUInt16AsUInt32xSIMD(nbrFR.counts + begin);

					for (uint32_t k = 0; k < nbrFR.pitch; k++)
					{
						// one SELL column, storing neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFR);
						const CPU::UInt32xSIMD idxJ = nbrFR.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosR, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosR, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosR, idxJ);

						const CPU::Float32xSIMD kw = CPU::ZeroMaskedFloat32xSIMD(
							CPU::KernelWeight_CubicSpline_SIMD(
								dx, dy, dz, particleSizeInvF,
								kernelRadiusSqu, cubicSplineAlpha), mask);
						const CPU::Float32xSIMD psiRj = CPU::GatherFloat32xSIMD(psiR, idxJ);
						// padded lanes gathered valid indices but contribute zero
						tmp_densityR = xsimd::fma(psiRj, kw, tmp_densityR);
					}
				}

				const CPU::Float32xSIMD density = tmp_densityF + tmp_densityB + tmp_densityR;
				// final chunk, maybe containing fewer than CPU::N_SIMD_WIDTH particles
				CPU::StoreFloat32xSIMDPartial(densityF, begin, end, density);
			}
		},
		tbb::auto_partitioner{}
	);
}

void CPU::NonPressureAcceleration_ChunkedSELL(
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
	const NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
	const float timeStep, const float particleSizeInvF,
	const float particleSizeSquF,
	const float cubicSplineAlpha,
	const float massF, const float viscosityF, const float viscosityB,
	const float xGravity, const float yGravity, const float zGravity,
	const uint32_t N_F,
	// destinations
	float* RESTRICT xVelPredF,
	float* RESTRICT yVelPredF,
	float* RESTRICT zVelPredF,
	const std::span<const uint32_t> selectedChunkIdxs,
	const bool useSelectedChunks)
{
	const uint32_t N_chunks = useSelectedChunks
		? static_cast<uint32_t>(selectedChunkIdxs.size())
		: neighborList.ChunkNumTotal();
	const CPU::Float32xSIMD massFV = CPU::SetFloat32xSIMD(massF);
	const CPU::KernelConstants_CubicSpline_SIMD kernelConstants =
		CPU::BuildKernelConstants_CubicSpline_SIMD(particleSizeInvF, cubicSplineAlpha);
	const CPU::Float32xSIMD eps = CPU::SetFloat32xSIMD(ZERO_EQU_LIM_F);
	const CPU::Float32xSIMD particleSizeSquEps = CPU::SetFloat32xSIMD(0.01f * particleSizeSquF);
	const CPU::Float32xSIMD viscosityFacF = CPU::SetFloat32xSIMD(10.0f * viscosityF);
	const CPU::Float32xSIMD viscosityFacB = CPU::SetFloat32xSIMD(10.0f * viscosityB);
	const CPU::Float32xSIMD timeStepV = CPU::SetFloat32xSIMD(timeStep);
	const CPU::Float32xSIMD xGravityV = CPU::SetFloat32xSIMD(xGravity);
	const CPU::Float32xSIMD yGravityV = CPU::SetFloat32xSIMD(yGravity);
	const CPU::Float32xSIMD zGravityV = CPU::SetFloat32xSIMD(zGravity);

	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_chunks),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t workIdx = r.begin(); workIdx != r.end(); workIdx++)
			{
				const uint32_t chunk = useSelectedChunks
					? selectedChunkIdxs[workIdx] : workIdx;
				const ChunkedSELLNeighborSpan_Read nbrFF = neighborList.FFChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFB = neighborList.FBChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFR = neighborList.FRChunk(chunk);
				const uint32_t begin = nbrFF.begin;
				const uint32_t end = std::min(nbrFF.end, N_F);
				if (begin >= end) { continue; }

				// one SELL chunk covers up to CPU::N_SIMD_WIDTH consecutive i-particles
				const CPU::Float32xSIMD xi = CPU::LoadFloat32xSIMDPartial(xPosF, begin, end);
				const CPU::Float32xSIMD yi = CPU::LoadFloat32xSIMDPartial(yPosF, begin, end);
				const CPU::Float32xSIMD zi = CPU::LoadFloat32xSIMDPartial(zPosF, begin, end);
				const CPU::Float32xSIMD vxi = CPU::LoadFloat32xSIMDPartial(xVelF, begin, end);
				const CPU::Float32xSIMD vyi = CPU::LoadFloat32xSIMDPartial(yVelF, begin, end);
				const CPU::Float32xSIMD vzi = CPU::LoadFloat32xSIMDPartial(zVelF, begin, end);

				CPU::Float32xSIMD tmp_xAccViscF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_yAccViscF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_zAccViscF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_xAccViscB = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_yAccViscB = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_zAccViscB = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_xAccViscR = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_yAccViscR = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_zAccViscR = CPU::ZeroFloat32xSIMD();

				// FF viscosity acceleration
				if (nbrFF.dict)
				{
					// every dict entry of the chunk against all lanes, broadcast instead of gathered
					// (the kernel is zero for the lanes it is not a neighbor of)
					const float* const RESTRICT densityNbrF = densityF;
					const float* const RESTRICT xPosNbrF = xPosF;
					const float* const RESTRICT xVelNbrF = xVelF;
					const float* const RESTRICT yPosNbrF = yPosF;
					const float* const RESTRICT yVelNbrF = yVelF;
					const float* const RESTRICT zPosNbrF = zPosF;
					const float* const RESTRICT zVelNbrF = zVelF;
					for (uint32_t dictIdx = 0; dictIdx < nbrFF.N_dict; dictIdx++)
					{
						const uint32_t j = nbrFF.ReadDictNeighborIdx(dictIdx);

						const CPU::Float32xSIMD dx = xi - CPU::SetFloat32xSIMD(xPosNbrF[j]);
						const CPU::Float32xSIMD dy = yi - CPU::SetFloat32xSIMD(yPosNbrF[j]);
						const CPU::Float32xSIMD dz = zi - CPU::SetFloat32xSIMD(zPosNbrF[j]);
						const CPU::Float32xSIMD dvx = vxi - CPU::SetFloat32xSIMD(xVelNbrF[j]);
						const CPU::Float32xSIMD dvy = vyi - CPU::SetFloat32xSIMD(yVelNbrF[j]);
						const CPU::Float32xSIMD dvz = vzi - CPU::SetFloat32xSIMD(zVelNbrF[j]);

						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD kgFac =
							CPU::KernelGradientFactorNoMinDist_CubicSpline_SIMD(distSqu, kernelConstants);

						const CPU::Float32xSIMD dot = xsimd::fma(dvx, dx,
							xsimd::fma(dvy, dy, dvz * dz));
						const CPU::Float32xSIMD densityJ =
							xsimd::max(CPU::SetFloat32xSIMD(densityNbrF[j]), eps);
						const CPU::Float32xSIMD accCoeff =
							dot / (densityJ * (distSqu + particleSizeSquEps)) * kgFac;

						tmp_xAccViscF = xsimd::fma(accCoeff, dx, tmp_xAccViscF);
						tmp_yAccViscF = xsimd::fma(accCoeff, dy, tmp_yAccViscF);
						tmp_zAccViscF = xsimd::fma(accCoeff, dz, tmp_zAccViscF);
					}
					// mass scales the whole FF sum
					tmp_xAccViscF *= massFV;
					tmp_yAccViscF *= massFV;
					tmp_zAccViscF *= massFV;
				}
				else
				{
					const CPU::UInt32xSIMD countFF = CPU::LoadUInt16AsUInt32xSIMD(nbrFF.counts + begin);

					for (uint32_t k = 0; k < nbrFF.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFF);
						const CPU::UInt32xSIMD idxJ = nbrFF.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosF, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosF, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosF, idxJ);
						const CPU::Float32xSIMD dvx = vxi - CPU::GatherFloat32xSIMD(xVelF, idxJ);
						const CPU::Float32xSIMD dvy = vyi - CPU::GatherFloat32xSIMD(yVelF, idxJ);
						const CPU::Float32xSIMD dvz = vzi - CPU::GatherFloat32xSIMD(zVelF, idxJ);

						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD kgFac =
							CPU::KernelGradientFactorNoMinDist_CubicSpline_SIMD(distSqu, kernelConstants);

						const CPU::Float32xSIMD dot = xsimd::fma(dvx, dx,
							xsimd::fma(dvy, dy, dvz * dz));
						const CPU::Float32xSIMD densityJ =
							xsimd::max(CPU::GatherFloat32xSIMD(densityF, idxJ), eps);
						const CPU::Float32xSIMD accCoeff =
							(massFV * dot) / (densityJ * (distSqu + particleSizeSquEps)) * kgFac;
						const CPU::Float32xSIMD accCoeffMasked =
							CPU::ZeroMaskedFloat32xSIMD(accCoeff, mask);

						// padded lanes gathered valid indices but contribute zero
						tmp_xAccViscF = xsimd::fma(accCoeffMasked, dx, tmp_xAccViscF);
						tmp_yAccViscF = xsimd::fma(accCoeffMasked, dy, tmp_yAccViscF);
						tmp_zAccViscF = xsimd::fma(accCoeffMasked, dz, tmp_zAccViscF);
					}
				}

				// FB viscosity acceleration
				{
					const CPU::UInt32xSIMD countFB = CPU::LoadUInt16AsUInt32xSIMD(nbrFB.counts + begin);

					for (uint32_t k = 0; k < nbrFB.pitch; k++)
					{
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFB);
						const CPU::UInt32xSIMD idxJ = nbrFB.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosB, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosB, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosB, idxJ);

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						const CPU::Float32xSIMD dvx = vxi - CPU::ZeroFloat32xSIMD();
						const CPU::Float32xSIMD dvy = vyi - CPU::ZeroFloat32xSIMD();
						const CPU::Float32xSIMD dvz = vzi - CPU::ZeroFloat32xSIMD();
						const CPU::Float32xSIMD dot = xsimd::fma(dvx, dx,
							xsimd::fma(dvy, dy, dvz * dz));
						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD volBj = CPU::GatherFloat32xSIMD(volB, idxJ);
						const CPU::Float32xSIMD accCoeff =
							(volBj * dot) / (distSqu + particleSizeSquEps);
						const CPU::Float32xSIMD accCoeffMasked =
							CPU::ZeroMaskedFloat32xSIMD(accCoeff, mask);

						tmp_xAccViscB = xsimd::fma(accCoeffMasked, xkg, tmp_xAccViscB);
						tmp_yAccViscB = xsimd::fma(accCoeffMasked, ykg, tmp_yAccViscB);
						tmp_zAccViscB = xsimd::fma(accCoeffMasked, zkg, tmp_zAccViscB);
					}
				}

				// FR viscosity acceleration
				{
					const CPU::UInt32xSIMD countFR = CPU::LoadUInt16AsUInt32xSIMD(nbrFR.counts + begin);

					for (uint32_t k = 0; k < nbrFR.pitch; k++)
					{
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFR);
						const CPU::UInt32xSIMD idxJ = nbrFR.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosR, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosR, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosR, idxJ);

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						const CPU::Float32xSIMD dvx = vxi - CPU::GatherFloat32xSIMD(xVelR, idxJ);
						const CPU::Float32xSIMD dvy = vyi - CPU::GatherFloat32xSIMD(yVelR, idxJ);
						const CPU::Float32xSIMD dvz = vzi - CPU::GatherFloat32xSIMD(zVelR, idxJ);
						const CPU::Float32xSIMD dot = xsimd::fma(dvx, dx,
							xsimd::fma(dvy, dy, dvz * dz));
						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD volRj = CPU::GatherFloat32xSIMD(volR, idxJ);
						const CPU::Float32xSIMD accCoeff =
							(volRj * dot) / (distSqu + particleSizeSquEps);
						const CPU::Float32xSIMD accCoeffMasked =
							CPU::ZeroMaskedFloat32xSIMD(accCoeff, mask);

						tmp_xAccViscR = xsimd::fma(accCoeffMasked, xkg, tmp_xAccViscR);
						tmp_yAccViscR = xsimd::fma(accCoeffMasked, ykg, tmp_yAccViscR);
						tmp_zAccViscR = xsimd::fma(accCoeffMasked, zkg, tmp_zAccViscR);
					}
				}

				const CPU::Float32xSIMD xAccNonPressF =
					tmp_xAccViscF * viscosityFacF + (tmp_xAccViscB + tmp_xAccViscR) * viscosityFacB + xGravityV;
				const CPU::Float32xSIMD yAccNonPressF =
					tmp_yAccViscF * viscosityFacF + (tmp_yAccViscB + tmp_yAccViscR) * viscosityFacB + yGravityV;
				const CPU::Float32xSIMD zAccNonPressF =
					tmp_zAccViscF * viscosityFacF + (tmp_zAccViscB + tmp_zAccViscR) * viscosityFacB + zGravityV;

				// final chunk may contain fewer than CPU::N_SIMD_WIDTH active particles
				CPU::StoreFloat32xSIMDPartial(
					xVelPredF, begin, end, xsimd::fma(xAccNonPressF, timeStepV, vxi));
				CPU::StoreFloat32xSIMDPartial(
					yVelPredF, begin, end, xsimd::fma(yAccNonPressF, timeStepV, vyi));
				CPU::StoreFloat32xSIMDPartial(
					zVelPredF, begin, end, xsimd::fma(zAccNonPressF, timeStepV, vzi));
			}
		},
		tbb::auto_partitioner{}
	);
}

void CPU::AccumulateRigidParticleNonPressureForces_ChunkedSELL(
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
	const NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
	const float particleSizeInvF, const float particleSizeSquF,
	const float cubicSplineAlpha,
	const float massF, const float viscosityB,
	const uint32_t N_R,
	// destinations
	float* RESTRICT xForceR,
	float* RESTRICT yForceR,
	float* RESTRICT zForceR)
{
	const CPU::KernelConstants_CubicSpline_SIMD kernelConstants =
		CPU::BuildKernelConstants_CubicSpline_SIMD(particleSizeInvF, cubicSplineAlpha);
	const CPU::Float32xSIMD particleSizeSquEps = CPU::SetFloat32xSIMD(0.01f * particleSizeSquF);
	const CPU::Float32xSIMD forceFacB = CPU::SetFloat32xSIMD(-massF * (10.0f * viscosityB));

	// accumulate one force per rigid particle without atomics
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, neighborList.ChunkNumTotalRigid()),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t chunk = r.begin(); chunk != r.end(); chunk++)
			{
				const ChunkedSELLNeighborSpan_Read nbrRF = neighborList.RFChunk(chunk);
				const uint32_t begin = nbrRF.begin;
				const uint32_t end = std::min(nbrRF.end, N_R);
				if (begin >= end) { continue; }

				// one SELL chunk covers up to CPU::N_SIMD_WIDTH consecutive i-particles
				const CPU::Float32xSIMD xi = CPU::LoadFloat32xSIMDPartial(xPosR, begin, end);
				const CPU::Float32xSIMD yi = CPU::LoadFloat32xSIMDPartial(yPosR, begin, end);
				const CPU::Float32xSIMD zi = CPU::LoadFloat32xSIMDPartial(zPosR, begin, end);
				const CPU::Float32xSIMD vxi = CPU::LoadFloat32xSIMDPartial(xVelR, begin, end);
				const CPU::Float32xSIMD vyi = CPU::LoadFloat32xSIMDPartial(yVelR, begin, end);
				const CPU::Float32xSIMD vzi = CPU::LoadFloat32xSIMDPartial(zVelR, begin, end);
				const CPU::Float32xSIMD volRi = CPU::LoadFloat32xSIMDPartial(volR, begin, end);

				CPU::Float32xSIMD xForce = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD yForce = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD zForce = CPU::ZeroFloat32xSIMD();

				// RF viscosity reaction force
				{
					const CPU::UInt32xSIMD countRF = CPU::LoadUInt16AsUInt32xSIMD(nbrRF.counts + begin);

					for (uint32_t k = 0; k < nbrRF.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countRF);
						const CPU::UInt32xSIMD idxJ = nbrRF.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = CPU::GatherFloat32xSIMD(xPosF, idxJ) - xi;
						const CPU::Float32xSIMD dy = CPU::GatherFloat32xSIMD(yPosF, idxJ) - yi;
						const CPU::Float32xSIMD dz = CPU::GatherFloat32xSIMD(zPosF, idxJ) - zi;
						const CPU::Float32xSIMD dvx = CPU::GatherFloat32xSIMD(xVelF, idxJ) - vxi;
						const CPU::Float32xSIMD dvy = CPU::GatherFloat32xSIMD(yVelF, idxJ) - vyi;
						const CPU::Float32xSIMD dvz = CPU::GatherFloat32xSIMD(zVelF, idxJ) - vzi;

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						const CPU::Float32xSIMD dot = xsimd::fma(dvx, dx,
							xsimd::fma(dvy, dy, dvz * dz));
						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD accCoeff =
							(volRi * dot) / (distSqu + particleSizeSquEps);
						const CPU::Float32xSIMD forceCoeffMasked =
							CPU::ZeroMaskedFloat32xSIMD(forceFacB * accCoeff, mask);

						// padded lanes gathered valid indices but contribute zero
						xForce = xsimd::fma(forceCoeffMasked, xkg, xForce);
						yForce = xsimd::fma(forceCoeffMasked, ykg, yForce);
						zForce = xsimd::fma(forceCoeffMasked, zkg, zForce);
					}
				}

				// final chunk may contain fewer than CPU::N_SIMD_WIDTH active particles
				CPU::StoreFloat32xSIMDPartial(xForceR, begin, end, xForce);
				CPU::StoreFloat32xSIMDPartial(yForceR, begin, end, yForce);
				CPU::StoreFloat32xSIMDPartial(zForceR, begin, end, zForce);
			}
		},
		tbb::auto_partitioner{}
	);
}

void CPU::SourceTermAndDiagonalElementAndPressureJacobiInit_ChunkedSELL(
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
	const NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
	const float timeStep, const float particleSizeInvF,
	const float cubicSplineAlpha,
	const float restDensity, const float restDensitySquInv,
	const float massF, const float pressGamma, const float jacobiOmega,
	const float jacobiWarmStart,
	const uint32_t N_F,
	// destinations
	float* RESTRICT sourceTermF,
	float* RESTRICT diagElemF,
	float* RESTRICT pressureF,
	const std::span<const uint32_t> selectedChunkIdxs,
	const bool useSelectedChunks)
{
	const uint32_t N_chunks = useSelectedChunks
		? static_cast<uint32_t>(selectedChunkIdxs.size())
		: neighborList.ChunkNumTotal();
	const CPU::Float32xSIMD timeStepV = CPU::SetFloat32xSIMD(timeStep);
	const CPU::Float32xSIMD timeStepSquV = CPU::SetFloat32xSIMD(timeStep * timeStep);
	const CPU::Float32xSIMD restDensityV = CPU::SetFloat32xSIMD(restDensity);
	const CPU::Float32xSIMD massFV = CPU::SetFloat32xSIMD(massF);
	const CPU::KernelConstants_CubicSpline_SIMD kernelConstants =
		CPU::BuildKernelConstants_CubicSpline_SIMD(particleSizeInvF, cubicSplineAlpha);
	const CPU::Float32xSIMD cTermFacF = CPU::SetFloat32xSIMD(-massF * restDensitySquInv);
	const CPU::Float32xSIMD cTermFacB = CPU::SetFloat32xSIMD(-2.0f * pressGamma * restDensitySquInv);
	const CPU::Float32xSIMD diagBFac = CPU::SetFloat32xSIMD(-massF * restDensitySquInv);
	const CPU::Float32xSIMD jacobiOmegaV = CPU::SetFloat32xSIMD(jacobiOmega);
	const bool isWarmStart = jacobiWarmStart > 0.0f;
	const CPU::Float32xSIMD jacobiWarmStartV = CPU::SetFloat32xSIMD(jacobiWarmStart);
	const CPU::Float32xSIMD zero = CPU::ZeroFloat32xSIMD();
	const CPU::Float32xSIMD eps = CPU::SetFloat32xSIMD(ZERO_EQU_LIM_F);

	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_chunks),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t workIdx = r.begin(); workIdx != r.end(); workIdx++)
			{
				const uint32_t chunk = useSelectedChunks
					? selectedChunkIdxs[workIdx] : workIdx;
				const ChunkedSELLNeighborSpan_Read nbrFF = neighborList.FFChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFB = neighborList.FBChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFR = neighborList.FRChunk(chunk);
				const uint32_t begin = nbrFF.begin;
				const uint32_t end = std::min(nbrFF.end, N_F);
				if (begin >= end) { continue; }

				// one SELL chunk covers up to CPU::N_SIMD_WIDTH consecutive i-particles
				const CPU::Float32xSIMD xi = CPU::LoadFloat32xSIMDPartial(xPosF, begin, end);
				const CPU::Float32xSIMD yi = CPU::LoadFloat32xSIMDPartial(yPosF, begin, end);
				const CPU::Float32xSIMD zi = CPU::LoadFloat32xSIMDPartial(zPosF, begin, end);
				const CPU::Float32xSIMD vpxi = CPU::LoadFloat32xSIMDPartial(xVelPredF, begin, end);
				const CPU::Float32xSIMD vpyi = CPU::LoadFloat32xSIMDPartial(yVelPredF, begin, end);
				const CPU::Float32xSIMD vpzi = CPU::LoadFloat32xSIMDPartial(zVelPredF, begin, end);

				CPU::Float32xSIMD tmp_SourceTermF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_SourceTermB = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD xCTermF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD yCTermF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD zCTermF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD gradSquSumF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD xCTermB = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD yCTermB = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD zCTermB = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_SourceTermR = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD xCTermR = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD yCTermR = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD zCTermR = CPU::ZeroFloat32xSIMD();

				// FF pressure source term and diagonal
				if (nbrFF.dict)
				{
					// every dict entry of the chunk against all lanes, broadcast instead of gathered
					// (the kernel is zero for the lanes it is not a neighbor of)
					const float* const RESTRICT xPosNbrF = xPosF;
					const float* const RESTRICT xVelPredNbrF = xVelPredF;
					const float* const RESTRICT yPosNbrF = yPosF;
					const float* const RESTRICT yVelPredNbrF = yVelPredF;
					const float* const RESTRICT zPosNbrF = zPosF;
					const float* const RESTRICT zVelPredNbrF = zVelPredF;
					for (uint32_t dictIdx = 0; dictIdx < nbrFF.N_dict; dictIdx++)
					{
						const uint32_t j = nbrFF.ReadDictNeighborIdx(dictIdx);

						const CPU::Float32xSIMD dx = xi - CPU::SetFloat32xSIMD(xPosNbrF[j]);
						const CPU::Float32xSIMD dy = yi - CPU::SetFloat32xSIMD(yPosNbrF[j]);
						const CPU::Float32xSIMD dz = zi - CPU::SetFloat32xSIMD(zPosNbrF[j]);
						const CPU::Float32xSIMD dvpx = vpxi - CPU::SetFloat32xSIMD(xVelPredNbrF[j]);
						const CPU::Float32xSIMD dvpy = vpyi - CPU::SetFloat32xSIMD(yVelPredNbrF[j]);
						const CPU::Float32xSIMD dvpz = vpzi - CPU::SetFloat32xSIMD(zVelPredNbrF[j]);

						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD kgFac =
							CPU::KernelGradientFactorNoMinDist_CubicSpline_SIMD(distSqu, kernelConstants);

						const CPU::Float32xSIMD sourceTerm =
							xsimd::fma(dvpx, dx, xsimd::fma(dvpy, dy, dvpz * dz));

						tmp_SourceTermF = xsimd::fma(kgFac, sourceTerm, tmp_SourceTermF);
						xCTermF = xsimd::fma(kgFac, dx, xCTermF);
						yCTermF = xsimd::fma(kgFac, dy, yCTermF);
						zCTermF = xsimd::fma(kgFac, dz, zCTermF);

						// (kgFac * distSqu first keeps the self pair exactly zero)
						gradSquSumF = xsimd::fma(kgFac, kgFac * distSqu, gradSquSumF);
					}
				}
				else
				{
					const CPU::UInt32xSIMD countFF = CPU::LoadUInt16AsUInt32xSIMD(nbrFF.counts + begin);

					for (uint32_t k = 0; k < nbrFF.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFF);
						const CPU::UInt32xSIMD idxJ = nbrFF.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosF, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosF, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosF, idxJ);
						const CPU::Float32xSIMD dvpx = vpxi - CPU::GatherFloat32xSIMD(xVelPredF, idxJ);
						const CPU::Float32xSIMD dvpy = vpyi - CPU::GatherFloat32xSIMD(yVelPredF, idxJ);
						const CPU::Float32xSIMD dvpz = vpzi - CPU::GatherFloat32xSIMD(zVelPredF, idxJ);

						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD kgFac =
							CPU::KernelGradientFactorNoMinDist_CubicSpline_SIMD(distSqu, kernelConstants);

						const CPU::Float32xSIMD sourceTerm =
							xsimd::fma(dvpx, dx, xsimd::fma(dvpy, dy, dvpz * dz));

						// padded lanes gathered valid indices but contribute zero
						const CPU::Float32xSIMD kgFacMasked = CPU::ZeroMaskedFloat32xSIMD(kgFac, mask);
						tmp_SourceTermF = xsimd::fma(kgFacMasked, sourceTerm, tmp_SourceTermF);
						xCTermF = xsimd::fma(kgFacMasked, dx, xCTermF);
						yCTermF = xsimd::fma(kgFacMasked, dy, yCTermF);
						zCTermF = xsimd::fma(kgFacMasked, dz, zCTermF);

						// (kgFac * distSqu first keeps the self pair exactly zero)
						gradSquSumF = xsimd::fma(kgFacMasked, kgFac * distSqu, gradSquSumF);
					}
				}

				// FB pressure source term and diagonal
				{
					const CPU::UInt32xSIMD countFB = CPU::LoadUInt16AsUInt32xSIMD(nbrFB.counts + begin);

					for (uint32_t k = 0; k < nbrFB.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFB);
						const CPU::UInt32xSIMD idxJ = nbrFB.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosB, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosB, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosB, idxJ);

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						const CPU::Float32xSIMD dvpx = vpxi - CPU::ZeroFloat32xSIMD();
						const CPU::Float32xSIMD dvpy = vpyi - CPU::ZeroFloat32xSIMD();
						const CPU::Float32xSIMD dvpz = vpzi - CPU::ZeroFloat32xSIMD();
						const CPU::Float32xSIMD sourceTerm =
							xsimd::fma(dvpx, xkg, xsimd::fma(dvpy, ykg, dvpz * zkg));
						const CPU::Float32xSIMD psiBj = CPU::GatherFloat32xSIMD(psiB, idxJ);
						const CPU::Float32xSIMD psiBjMasked = CPU::ZeroMaskedFloat32xSIMD(psiBj, mask);

						// padded lanes gathered valid indices but contribute zero
						tmp_SourceTermB = xsimd::fma(psiBjMasked, sourceTerm, tmp_SourceTermB);
						xCTermB = xsimd::fma(psiBjMasked, xkg, xCTermB);
						yCTermB = xsimd::fma(psiBjMasked, ykg, yCTermB);
						zCTermB = xsimd::fma(psiBjMasked, zkg, zCTermB);
					}
				}

				// FR pressure source term and diagonal
				{
					const CPU::UInt32xSIMD countFR = CPU::LoadUInt16AsUInt32xSIMD(nbrFR.counts + begin);

					for (uint32_t k = 0; k < nbrFR.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFR);
						const CPU::UInt32xSIMD idxJ = nbrFR.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosR, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosR, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosR, idxJ);

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						const CPU::Float32xSIMD dvpx = vpxi - CPU::GatherFloat32xSIMD(xVelR, idxJ);
						const CPU::Float32xSIMD dvpy = vpyi - CPU::GatherFloat32xSIMD(yVelR, idxJ);
						const CPU::Float32xSIMD dvpz = vpzi - CPU::GatherFloat32xSIMD(zVelR, idxJ);
						const CPU::Float32xSIMD sourceTerm =
							xsimd::fma(dvpx, xkg, xsimd::fma(dvpy, ykg, dvpz * zkg));
						const CPU::Float32xSIMD psiRj = CPU::GatherFloat32xSIMD(psiR, idxJ);
						const CPU::Float32xSIMD psiRjMasked = CPU::ZeroMaskedFloat32xSIMD(psiRj, mask);

						// padded lanes gathered valid indices but contribute zero
						tmp_SourceTermR = xsimd::fma(psiRjMasked, sourceTerm, tmp_SourceTermR);
						xCTermR = xsimd::fma(psiRjMasked, xkg, xCTermR);
						yCTermR = xsimd::fma(psiRjMasked, ykg, yCTermR);
						zCTermR = xsimd::fma(psiRjMasked, zkg, zCTermR);
					}
				}

				tmp_SourceTermF *= massFV;

				const CPU::Float32xSIMD fin_sourceTermF =
					restDensityV - CPU::LoadFloat32xSIMDPartial(densityF, begin, end)
					- timeStepV * (tmp_SourceTermF + tmp_SourceTermB + tmp_SourceTermR);

				const CPU::Float32xSIMD xCTerm = xCTermF * cTermFacF + (xCTermB + xCTermR) * cTermFacB;
				const CPU::Float32xSIMD yCTerm = yCTermF * cTermFacF + (yCTermB + yCTermR) * cTermFacB;
				const CPU::Float32xSIMD zCTerm = zCTermF * cTermFacF + (zCTermB + zCTermR) * cTermFacB;

				// part A of diagonal element
				const CPU::Float32xSIMD tmp_DiagElemA = massFV *
					xsimd::fma(xCTerm, xCTermF,
						xsimd::fma(yCTerm, yCTermF, zCTerm * zCTermF));
				// part B of diagonal element
				const CPU::Float32xSIMD tmp_DiagElemB = massFV * diagBFac * gradSquSumF;
				// part C of diagonal element
				const CPU::Float32xSIMD tmp_DiagElemC =
					xsimd::fma(xCTerm, xCTermB + xCTermR,
						xsimd::fma(yCTerm, yCTermB + yCTermR, zCTerm * (zCTermB + zCTermR)));

				const CPU::Float32xSIMD fin_diagElemF =
					timeStepSquV * (tmp_DiagElemA + tmp_DiagElemB + tmp_DiagElemC);
				const CPU::Mask32xSIMD validDiag = CPU::AbsFloat32xSIMD(fin_diagElemF) > eps;

				// (warm start from the scaled previous pressure if any, otherwise one Jacobi step from zero)
				const CPU::Float32xSIMD pressureInitCold = jacobiOmegaV * (fin_sourceTermF / fin_diagElemF);
				const CPU::Float32xSIMD pressurePrev = isWarmStart
					? CPU::LoadFloat32xSIMDPartial(pressureF, begin, end) : zero;
				const CPU::Float32xSIMD pressureInit = isWarmStart
					? CPU::SelectFloat32xSIMD(pressurePrev > zero, jacobiWarmStartV * pressurePrev, pressureInitCold)
					: pressureInitCold;
				const CPU::Float32xSIMD pressure = xsimd::max(zero,
					CPU::ZeroMaskedFloat32xSIMD(pressureInit, validDiag));

				// final chunk may contain fewer than CPU::N_SIMD_WIDTH active particles
				CPU::StoreFloat32xSIMDPartial(sourceTermF, begin, end, fin_sourceTermF);
				CPU::StoreFloat32xSIMDPartial(diagElemF, begin, end, fin_diagElemF);
				CPU::StoreFloat32xSIMDPartial(pressureF, begin, end, pressure);
			}
		},
		tbb::auto_partitioner{}
	);
}

// TODO: create separate optimized versions of this kernel, instead of having flags affect behavior?
void CPU::PressureAcceleration_ChunkedSELL(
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
	const NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
	const float particleSizeInvF,
	const float cubicSplineAlpha, const float restDensity,
	const float massF, const float pressGamma,
	const uint32_t N_F,
	tbb::affinity_partitioner& affPart,
	// destinations
	float* RESTRICT xAccPressF,
	float* RESTRICT yAccPressF,
	float* RESTRICT zAccPressF,
	const std::span<const uint32_t> selectedChunkIdxs,
	const bool useSelectedChunks,
	const uint8_t* RESTRICT activeParticleFlags)
{
	const uint32_t N_chunks = useSelectedChunks
		? static_cast<uint32_t>(selectedChunkIdxs.size())
		: (N_F + CPU::N_SIMD_WIDTH - 1) / CPU::N_SIMD_WIDTH;
	const float densiInvSqu = 1.0f / (restDensity * restDensity);
	const CPU::Float32xSIMD massFV = CPU::SetFloat32xSIMD(massF);
	const CPU::KernelConstants_CubicSpline_SIMD kernelConstants =
		CPU::BuildKernelConstants_CubicSpline_SIMD(particleSizeInvF, cubicSplineAlpha);
	const CPU::Float32xSIMD densiInvSquV = CPU::SetFloat32xSIMD(densiInvSqu);
	const CPU::Float32xSIMD accCoeffB_outer = CPU::SetFloat32xSIMD(2.0f * pressGamma * densiInvSqu);
	const CPU::Float32xSIMD zero = CPU::ZeroFloat32xSIMD();

	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_chunks),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t workIdx = r.begin(); workIdx != r.end(); workIdx++)
			{
				const uint32_t chunk = useSelectedChunks
					? selectedChunkIdxs[workIdx]
					: workIdx;
				const ChunkedSELLNeighborSpan_Read nbrFF = neighborList.FFChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFB = neighborList.FBChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFR = neighborList.FRChunk(chunk);
				const uint32_t begin = nbrFF.begin;
				const uint32_t end = std::min(nbrFF.end, N_F);
				if (begin >= end) { continue; }

				// one SELL chunk covers up to CPU::N_SIMD_WIDTH consecutive i-particles
				const CPU::Float32xSIMD xi = CPU::LoadFloat32xSIMDPartial(xPosF, begin, end);
				const CPU::Float32xSIMD yi = CPU::LoadFloat32xSIMDPartial(yPosF, begin, end);
				const CPU::Float32xSIMD zi = CPU::LoadFloat32xSIMDPartial(zPosF, begin, end);
				const CPU::Float32xSIMD presi = CPU::LoadFloat32xSIMDPartial(pressureF, begin, end);
				const CPU::Float32xSIMD accCoeffF_outer = massFV * presi * densiInvSquV;

				CPU::Float32xSIMD tmp_xAccPressF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_yAccPressF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_zAccPressF = CPU::ZeroFloat32xSIMD();

				// FF pressure acceleration
				if (nbrFF.dict)
				{
					// every dict entry of the chunk against all lanes, broadcast instead of gathered
					// (the kernel is zero for the lanes it is not a neighbor of)
					CPU::Float32xSIMD xAccPressFF = CPU::ZeroFloat32xSIMD();
					CPU::Float32xSIMD yAccPressFF = CPU::ZeroFloat32xSIMD();
					CPU::Float32xSIMD zAccPressFF = CPU::ZeroFloat32xSIMD();
					const float* const RESTRICT pressureNbrF = pressureF;
					const float* const RESTRICT xPosNbrF = xPosF;
					const float* const RESTRICT yPosNbrF = yPosF;
					const float* const RESTRICT zPosNbrF = zPosF;
					for (uint32_t dictIdx = 0; dictIdx < nbrFF.N_dict; dictIdx++)
					{
						const uint32_t j = nbrFF.ReadDictNeighborIdx(dictIdx);

						const CPU::Float32xSIMD dx = xi - CPU::SetFloat32xSIMD(xPosNbrF[j]);
						const CPU::Float32xSIMD dy = yi - CPU::SetFloat32xSIMD(yPosNbrF[j]);
						const CPU::Float32xSIMD dz = zi - CPU::SetFloat32xSIMD(zPosNbrF[j]);

						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD kgFac =
							CPU::KernelGradientFactorNoMinDist_CubicSpline_SIMD(distSqu, kernelConstants);

						const CPU::Float32xSIMD presj = CPU::SetFloat32xSIMD(pressureNbrF[j]);
						const CPU::Float32xSIMD accCoeffF = (presi + presj) * kgFac;

						xAccPressFF = xsimd::fma(accCoeffF, dx, xAccPressFF);
						yAccPressFF = xsimd::fma(accCoeffF, dy, yAccPressFF);
						zAccPressFF = xsimd::fma(accCoeffF, dz, zAccPressFF);
					}

					// scale the FF sum by massF / restDensity^2, shared by all FF terms
					const CPU::Float32xSIMD accCoeffFF_outer = massFV * densiInvSquV;
					tmp_xAccPressF = xAccPressFF * accCoeffFF_outer;
					tmp_yAccPressF = yAccPressFF * accCoeffFF_outer;
					tmp_zAccPressF = zAccPressFF * accCoeffFF_outer;
				}
				else
				{
					const CPU::UInt32xSIMD countFF = CPU::LoadUInt16AsUInt32xSIMD(nbrFF.counts + begin);

					for (uint32_t k = 0; k < nbrFF.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFF);
						const CPU::UInt32xSIMD idxJ = nbrFF.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosF, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosF, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosF, idxJ);

						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD kgFac =
							CPU::KernelGradientFactorNoMinDist_CubicSpline_SIMD(distSqu, kernelConstants);

						const CPU::Float32xSIMD presj = CPU::GatherFloat32xSIMD(pressureF, idxJ);
						const CPU::Float32xSIMD accCoeffF =
							(accCoeffF_outer + massFV * presj * densiInvSquV) * kgFac;
						const CPU::Float32xSIMD accCoeffFMasked = CPU::ZeroMaskedFloat32xSIMD(accCoeffF, mask);

						// padded lanes gathered valid indices but contribute zero
						tmp_xAccPressF = xsimd::fma(accCoeffFMasked, dx, tmp_xAccPressF);
						tmp_yAccPressF = xsimd::fma(accCoeffFMasked, dy, tmp_yAccPressF);
						tmp_zAccPressF = xsimd::fma(accCoeffFMasked, dz, tmp_zAccPressF);
					}
				}

				// FB pressure acceleration
				{
					const CPU::UInt32xSIMD countFB = CPU::LoadUInt16AsUInt32xSIMD(nbrFB.counts + begin);

					for (uint32_t k = 0; k < nbrFB.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFB);
						const CPU::UInt32xSIMD idxJ = nbrFB.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosB, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosB, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosB, idxJ);

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						const CPU::Float32xSIMD psiBj = CPU::GatherFloat32xSIMD(psiB, idxJ);
						const CPU::Float32xSIMD accCoeffB = accCoeffB_outer * psiBj * presi;
						const CPU::Float32xSIMD accCoeffBMasked = CPU::ZeroMaskedFloat32xSIMD(accCoeffB, mask);

						// padded lanes gathered valid indices but contribute zero
						tmp_xAccPressF = xsimd::fma(accCoeffBMasked, xkg, tmp_xAccPressF);
						tmp_yAccPressF = xsimd::fma(accCoeffBMasked, ykg, tmp_yAccPressF);
						tmp_zAccPressF = xsimd::fma(accCoeffBMasked, zkg, tmp_zAccPressF);
					}
				}

				// FR pressure acceleration
				{
					const CPU::UInt32xSIMD countFR = CPU::LoadUInt16AsUInt32xSIMD(nbrFR.counts + begin);

					for (uint32_t k = 0; k < nbrFR.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFR);
						const CPU::UInt32xSIMD idxJ = nbrFR.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosR, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosR, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosR, idxJ);

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						const CPU::Float32xSIMD psiRj = CPU::GatherFloat32xSIMD(psiR, idxJ);
						const CPU::Float32xSIMD accCoeffB = accCoeffB_outer * psiRj * presi;
						const CPU::Float32xSIMD accCoeffBMasked = CPU::ZeroMaskedFloat32xSIMD(accCoeffB, mask);

						// padded lanes gathered valid indices but contribute zero
						tmp_xAccPressF = xsimd::fma(accCoeffBMasked, xkg, tmp_xAccPressF);
						tmp_yAccPressF = xsimd::fma(accCoeffBMasked, ykg, tmp_yAccPressF);
						tmp_zAccPressF = xsimd::fma(accCoeffBMasked, zkg, tmp_zAccPressF);
					}
				}

				// final chunk may contain fewer than CPU::N_SIMD_WIDTH active particles
				CPU::StoreFloat32xSIMDPartialSelected(
					xAccPressF, begin, end, zero - tmp_xAccPressF, activeParticleFlags);
				CPU::StoreFloat32xSIMDPartialSelected(
					yAccPressF, begin, end, zero - tmp_yAccPressF, activeParticleFlags);
				CPU::StoreFloat32xSIMDPartialSelected(
					zAccPressF, begin, end, zero - tmp_zAccPressF, activeParticleFlags);
			}
		},
		affPart
	);
}

void CPU::AccumulateRigidParticlePressureForces_ChunkedSELL(
	const float* RESTRICT xPosF,
	const float* RESTRICT yPosF,
	const float* RESTRICT zPosF,
	const float* RESTRICT xPosR,
	const float* RESTRICT yPosR,
	const float* RESTRICT zPosR,
	const float* RESTRICT pressureF,
	const float* RESTRICT psiR,
	const NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
	const float particleSizeInvF,
	const float cubicSplineAlpha, const float restDensity,
	const float massF, const float pressGamma,
	const uint32_t N_R,
	// destinations
	float* RESTRICT xForceR,
	float* RESTRICT yForceR,
	float* RESTRICT zForceR)
{
	const float densiInvSqu = 1.0f / (restDensity * restDensity);
	const float accCoeffB_outer = 2.0f * pressGamma * densiInvSqu;
	const CPU::KernelConstants_CubicSpline_SIMD kernelConstants =
		CPU::BuildKernelConstants_CubicSpline_SIMD(particleSizeInvF, cubicSplineAlpha);
	const CPU::Float32xSIMD forceFacB = CPU::SetFloat32xSIMD(massF * accCoeffB_outer);

	// accumulate the opposite pressure force from the RF neighbor relation
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, neighborList.ChunkNumTotalRigid()),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t chunk = r.begin(); chunk != r.end(); chunk++)
			{
				const ChunkedSELLNeighborSpan_Read nbrRF = neighborList.RFChunk(chunk);
				const uint32_t begin = nbrRF.begin;
				const uint32_t end = std::min(nbrRF.end, N_R);
				if (begin >= end) { continue; }

				// one SELL chunk covers up to CPU::N_SIMD_WIDTH consecutive i-particles
				const CPU::Float32xSIMD xi = CPU::LoadFloat32xSIMDPartial(xPosR, begin, end);
				const CPU::Float32xSIMD yi = CPU::LoadFloat32xSIMDPartial(yPosR, begin, end);
				const CPU::Float32xSIMD zi = CPU::LoadFloat32xSIMDPartial(zPosR, begin, end);
				const CPU::Float32xSIMD forceFacBi = forceFacB * CPU::LoadFloat32xSIMDPartial(psiR, begin, end);

				CPU::Float32xSIMD xForce = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD yForce = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD zForce = CPU::ZeroFloat32xSIMD();

				// RF pressure reaction force
				{
					const CPU::UInt32xSIMD countRF = CPU::LoadUInt16AsUInt32xSIMD(nbrRF.counts + begin);

					for (uint32_t k = 0; k < nbrRF.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countRF);
						const CPU::UInt32xSIMD idxJ = nbrRF.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = CPU::GatherFloat32xSIMD(xPosF, idxJ) - xi;
						const CPU::Float32xSIMD dy = CPU::GatherFloat32xSIMD(yPosF, idxJ) - yi;
						const CPU::Float32xSIMD dz = CPU::GatherFloat32xSIMD(zPosF, idxJ) - zi;

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						const CPU::Float32xSIMD forceCoeffMasked = CPU::ZeroMaskedFloat32xSIMD(
							forceFacBi * CPU::GatherFloat32xSIMD(pressureF, idxJ), mask);

						// padded lanes gathered valid indices but contribute zero
						xForce = xsimd::fma(forceCoeffMasked, xkg, xForce);
						yForce = xsimd::fma(forceCoeffMasked, ykg, yForce);
						zForce = xsimd::fma(forceCoeffMasked, zkg, zForce);
					}
				}

				// final chunk may contain fewer than CPU::N_SIMD_WIDTH active particles
				CPU::StoreFloat32xSIMDPartial(
					xForceR, begin, end, CPU::LoadFloat32xSIMDPartial(xForceR, begin, end) + xForce);
				CPU::StoreFloat32xSIMDPartial(
					yForceR, begin, end, CPU::LoadFloat32xSIMDPartial(yForceR, begin, end) + yForce);
				CPU::StoreFloat32xSIMDPartial(
					zForceR, begin, end, CPU::LoadFloat32xSIMDPartial(zForceR, begin, end) + zForce);
			}
		},
		tbb::auto_partitioner{}
	);
}

// TODO: create separate optimized versions of this kernel, instead of having flags affect behavior?
void CPU::PressureRelaxedJacobiSolver_ChunkedSELL(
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
	const NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD& neighborList,
	const float timeStep, const float particleSizeInvF,
	const float cubicSplineAlpha,
	const float restDensity, const float massF,
	const float jacobiOmega,
	const uint32_t N_F,
	tbb::affinity_partitioner& affPart,
	// destinations
	float* RESTRICT pressureF,
	const uint8_t* RESTRICT errorParticleFlags,
	PressureSolveErrorSums& errorSums,
	const std::span<const uint32_t> selectedChunkIdxs,
	const bool useSelectedChunks,
	const bool computeErrors)
{
	struct DensityErrorAccum
	{
		double sumRaw = 0.0;
		double sumPos = 0.0;
		double sumAbs = 0.0;
		DensityErrorAccum() = default;

		void join(const DensityErrorAccum& rhs)
		{
			sumRaw += rhs.sumRaw;
			sumPos += rhs.sumPos;
			sumAbs += rhs.sumAbs;
		}
	};

	const uint32_t N_chunks = useSelectedChunks
		? static_cast<uint32_t>(selectedChunkIdxs.size())
		: neighborList.ChunkNumTotal();
	const CPU::Float32xSIMD timeStepSquV = CPU::SetFloat32xSIMD(timeStep * timeStep);
	const CPU::Float32xSIMD restDensityV = CPU::SetFloat32xSIMD(restDensity);
	const CPU::Float32xSIMD massFV = CPU::SetFloat32xSIMD(massF);
	const CPU::KernelConstants_CubicSpline_SIMD kernelConstants =
		CPU::BuildKernelConstants_CubicSpline_SIMD(particleSizeInvF, cubicSplineAlpha);
	const CPU::Float32xSIMD jacobiOmegaV = CPU::SetFloat32xSIMD(jacobiOmega);
	const CPU::Float32xSIMD zero = CPU::ZeroFloat32xSIMD();
	const CPU::Float32xSIMD eps = CPU::SetFloat32xSIMD(ZERO_EQU_LIM_F);
	// rigid particles without a pressure acceleration are at rest
	const bool hasAccPressR = xAccPressR != nullptr;

	DensityErrorAccum acc = tbb::parallel_reduce(
		tbb::blocked_range<uint32_t>(0, N_chunks), DensityErrorAccum{},
		[&](const tbb::blocked_range<uint32_t>& r, DensityErrorAccum local)
		{
			alignas(CPU::N_SIMD_ALIGNMENT) float relErrTmp[CPU::N_SIMD_WIDTH]{};

			for (uint32_t workIdx = r.begin(); workIdx != r.end(); workIdx++)
			{
				const uint32_t chunk = useSelectedChunks
					? selectedChunkIdxs[workIdx]
					: workIdx;
				const ChunkedSELLNeighborSpan_Read nbrFF = neighborList.FFChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFB = neighborList.FBChunk(chunk);
				const ChunkedSELLNeighborSpan_Read nbrFR = neighborList.FRChunk(chunk);
				const uint32_t begin = nbrFF.begin;
				const uint32_t end = std::min(nbrFF.end, N_F);
				if (begin >= end) { continue; }

				// one SELL chunk covers up to CPU::N_SIMD_WIDTH consecutive i-particles
				const CPU::Float32xSIMD xi = CPU::LoadFloat32xSIMDPartial(xPosF, begin, end);
				const CPU::Float32xSIMD yi = CPU::LoadFloat32xSIMDPartial(yPosF, begin, end);
				const CPU::Float32xSIMD zi = CPU::LoadFloat32xSIMDPartial(zPosF, begin, end);
				const CPU::Float32xSIMD axi = CPU::LoadFloat32xSIMDPartial(xAccPressF, begin, end);
				const CPU::Float32xSIMD ayi = CPU::LoadFloat32xSIMDPartial(yAccPressF, begin, end);
				const CPU::Float32xSIMD azi = CPU::LoadFloat32xSIMDPartial(zAccPressF, begin, end);

				CPU::Float32xSIMD tmp_SysVecElemF = CPU::ZeroFloat32xSIMD();
				CPU::Float32xSIMD tmp_SysVecElemB = CPU::ZeroFloat32xSIMD();

				// FF pressure system vector element
				if (nbrFF.dict)
				{
					// every dict entry of the chunk against all lanes, broadcast instead of gathered
					// (the kernel is zero for the lanes it is not a neighbor of)
					const float* const RESTRICT xAccPressNbrF = xAccPressF;
					const float* const RESTRICT xPosNbrF = xPosF;
					const float* const RESTRICT yAccPressNbrF = yAccPressF;
					const float* const RESTRICT yPosNbrF = yPosF;
					const float* const RESTRICT zAccPressNbrF = zAccPressF;
					const float* const RESTRICT zPosNbrF = zPosF;
					for (uint32_t dictIdx = 0; dictIdx < nbrFF.N_dict; dictIdx++)
					{
						const uint32_t j = nbrFF.ReadDictNeighborIdx(dictIdx);

						const CPU::Float32xSIMD dx = xi - CPU::SetFloat32xSIMD(xPosNbrF[j]);
						const CPU::Float32xSIMD dy = yi - CPU::SetFloat32xSIMD(yPosNbrF[j]);
						const CPU::Float32xSIMD dz = zi - CPU::SetFloat32xSIMD(zPosNbrF[j]);

						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD kgFac =
							CPU::KernelGradientFactorNoMinDist_CubicSpline_SIMD(distSqu, kernelConstants);

						const CPU::Float32xSIMD dapx = axi - CPU::SetFloat32xSIMD(xAccPressNbrF[j]);
						const CPU::Float32xSIMD dapy = ayi - CPU::SetFloat32xSIMD(yAccPressNbrF[j]);
						const CPU::Float32xSIMD dapz = azi - CPU::SetFloat32xSIMD(zAccPressNbrF[j]);

						const CPU::Float32xSIMD sysVecElem = CPU::FmaFloat32xSIMD(
							dapx, dx, CPU::FmaFloat32xSIMD(dapy, dy, dapz * dz));

						tmp_SysVecElemF = xsimd::fma(kgFac, sysVecElem, tmp_SysVecElemF);
					}
				}
				else
				{
					const CPU::UInt32xSIMD countFF = CPU::LoadUInt16AsUInt32xSIMD(nbrFF.counts + begin);

					for (uint32_t k = 0; k < nbrFF.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFF);
						const CPU::UInt32xSIMD idxJ = nbrFF.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosF, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosF, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosF, idxJ);

						const CPU::Float32xSIMD distSqu = xsimd::fma(dx, dx,
							xsimd::fma(dy, dy, dz * dz));
						const CPU::Float32xSIMD kgFac =
							CPU::KernelGradientFactorNoMinDist_CubicSpline_SIMD(distSqu, kernelConstants);

						const CPU::Float32xSIMD dapx = axi - CPU::GatherFloat32xSIMD(xAccPressF, idxJ);
						const CPU::Float32xSIMD dapy = ayi - CPU::GatherFloat32xSIMD(yAccPressF, idxJ);
						const CPU::Float32xSIMD dapz = azi - CPU::GatherFloat32xSIMD(zAccPressF, idxJ);

						const CPU::Float32xSIMD sysVecElem = CPU::FmaFloat32xSIMD(
							dapx, dx, CPU::FmaFloat32xSIMD(dapy, dy, dapz * dz));

						// padded lanes gathered valid indices but contribute zero
						tmp_SysVecElemF = xsimd::fma(
							CPU::AndMaskedFloat32xSIMD(kgFac, mask), sysVecElem, tmp_SysVecElemF);
					}
				}
				tmp_SysVecElemF *= massFV;

				// FB pressure system vector element
				{
					const CPU::UInt32xSIMD countFB = CPU::LoadUInt16AsUInt32xSIMD(nbrFB.counts + begin);

					for (uint32_t k = 0; k < nbrFB.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFB);
						const CPU::UInt32xSIMD idxJ = nbrFB.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosB, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosB, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosB, idxJ);

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						// TODO: subtract actual boundary pressure acc when adding non-static boundaries?
						const CPU::Float32xSIMD sysVecElem = CPU::FmaFloat32xSIMD(
							axi, xkg, CPU::FmaFloat32xSIMD(ayi, ykg, azi * zkg));
						const CPU::Float32xSIMD psiBj = CPU::GatherFloat32xSIMD(psiB, idxJ);
						const CPU::Float32xSIMD sysVecElemWeighted = psiBj * sysVecElem;

						// padded lanes gathered valid indices but contribute zero
						tmp_SysVecElemB += CPU::AndMaskedFloat32xSIMD(sysVecElemWeighted, mask);
					}
				}

				// FR pressure system vector element
				{
					const CPU::UInt32xSIMD countFR = CPU::LoadUInt16AsUInt32xSIMD(nbrFR.counts + begin);

					for (uint32_t k = 0; k < nbrFR.pitch; k++)
					{
						// one SELL column stores neighbor k for all SIMD lanes
						const CPU::Mask32xSIMD mask = CPU::MaskKLessThanCounts32xSIMD(k, countFR);
						const CPU::UInt32xSIMD idxJ = nbrFR.LoadNeighborIdx32xSIMD(k);

						const CPU::Float32xSIMD dx = xi - CPU::GatherFloat32xSIMD(xPosR, idxJ);
						const CPU::Float32xSIMD dy = yi - CPU::GatherFloat32xSIMD(yPosR, idxJ);
						const CPU::Float32xSIMD dz = zi - CPU::GatherFloat32xSIMD(zPosR, idxJ);

						CPU::Float32xSIMD xkg;
						CPU::Float32xSIMD ykg;
						CPU::Float32xSIMD zkg;
						CPU::KernelGradient_CubicSpline_SIMD(
							dx, dy, dz, kernelConstants, xkg, ykg, zkg);

						CPU::Float32xSIMD dapx = axi;
						CPU::Float32xSIMD dapy = ayi;
						CPU::Float32xSIMD dapz = azi;
						if (hasAccPressR)
						{
							dapx -= CPU::GatherFloat32xSIMD(xAccPressR, idxJ);
							dapy -= CPU::GatherFloat32xSIMD(yAccPressR, idxJ);
							dapz -= CPU::GatherFloat32xSIMD(zAccPressR, idxJ);
						}
						const CPU::Float32xSIMD sysVecElem = CPU::FmaFloat32xSIMD(
							dapx, xkg, CPU::FmaFloat32xSIMD(dapy, ykg, dapz * zkg));
						const CPU::Float32xSIMD psiRj = CPU::GatherFloat32xSIMD(psiR, idxJ);
						const CPU::Float32xSIMD sysVecElemWeighted = psiRj * sysVecElem;

						// padded lanes gathered valid indices but contribute zero
						tmp_SysVecElemB += CPU::AndMaskedFloat32xSIMD(sysVecElemWeighted, mask);
					}
				}

				const CPU::Float32xSIMD sysVecElemF = timeStepSquV * (tmp_SysVecElemF + tmp_SysVecElemB);
				const CPU::Float32xSIMD sourceTerm = CPU::LoadFloat32xSIMDPartial(sourceTermF, begin, end);
				const CPU::Float32xSIMD diagElem = CPU::LoadFloat32xSIMDPartial(diagElemF, begin, end);
				const CPU::Float32xSIMD solverResidual = sourceTerm - sysVecElemF;
				const CPU::Float32xSIMD predDensityError = sysVecElemF - sourceTerm;

				const CPU::Mask32xSIMD validDiag = CPU::AbsBitwiseFloat32xSIMD(diagElem) > eps;
				const CPU::Float32xSIMD pressure = CPU::LoadFloat32xSIMDPartial(pressureF, begin, end);
				const CPU::Float32xSIMD pressureNext = xsimd::max(zero,
					CPU::AndMaskedFloat32xSIMD(
						CPU::FmaFloat32xSIMD(jacobiOmegaV, solverResidual / diagElem, pressure),
						validDiag));

				// final chunk may contain fewer than CPU::N_SIMD_WIDTH active particles
				CPU::StoreFloat32xSIMDPartial(pressureF, begin, end, pressureNext);

				if (!computeErrors) { continue; }

				const CPU::Float32xSIMD relErr = predDensityError / restDensityV;
				const uint32_t validDiagMask = CPU::MaskBits32xSIMD(validDiag);
				relErr.store_aligned(relErrTmp);

				for (uint32_t lane = 0; lane < end - begin; lane++)
				{
					if ((validDiagMask & (1u << lane)) == 0u) { continue; }
					if (errorParticleFlags && errorParticleFlags[begin + lane] == 0) { continue; }

					const double relErrLane = relErrTmp[lane];
					const double relPosErrLane = std::max(0.0, relErrLane);
					const double relAbsErrLane = std::fabs(relErrLane);

					local.sumRaw += relErrLane;
					local.sumPos += relPosErrLane;
					local.sumAbs += relAbsErrLane;
				}
			}

			return local;
		},
		[](const DensityErrorAccum& a, const DensityErrorAccum& b) -> DensityErrorAccum
		{
			DensityErrorAccum c = a;
			c.join(b);
			return c;
		},
		affPart
	);

	errorSums.raw = acc.sumRaw;
	errorSums.pos = acc.sumPos;
	errorSums.abs = acc.sumAbs;
}

void CPU::Integration(
	const float* RESTRICT xVelPredF,
	const float* RESTRICT yVelPredF,
	const float* RESTRICT zVelPredF,
	const float* RESTRICT xAccPressF,
	const float* RESTRICT yAccPressF,
	const float* RESTRICT zAccPressF,
	const float timeStep,
	const uint32_t N_F,
	// destinations
	float* RESTRICT xPosF,
	float* RESTRICT yPosF,
	float* RESTRICT zPosF,
	float* RESTRICT xVelF,
	float* RESTRICT yVelF,
	float* RESTRICT zVelF)
{
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_F),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				// explicit Euler integration
				// (refining predicted velocity with pressure acc)
				xVelF[i] = std::fmaf(timeStep, xAccPressF[i], xVelPredF[i]);
				yVelF[i] = std::fmaf(timeStep, yAccPressF[i], yVelPredF[i]);
				zVelF[i] = std::fmaf(timeStep, zAccPressF[i], zVelPredF[i]);

				// semi-implicit Euler integration
				// (using updated velocity for position update)
				xPosF[i] = std::fmaf(timeStep, xVelF[i], xPosF[i]);
				yPosF[i] = std::fmaf(timeStep, yVelF[i], yPosF[i]);
				zPosF[i] = std::fmaf(timeStep, zVelF[i], zPosF[i]);
			}
		},
		tbb::auto_partitioner{}
	);
}
