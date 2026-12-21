// gpu_backend.cpp

// external
#include <algorithm>
#include <glm/vec3.hpp>
#include <cmath>
#include <spdlog/spdlog.h>
#include <tbb/parallel_for.h>

// internal
#include "source/base/helpers.h"
#include "source/base/parallel_checks.h"
#include "source/simulation/core/solver_constants.h"
#include "source/simulation/GPU/gpu_utils.h"
#include "source/simulation/sync/mailboxes_cuda.h"
#include "gpu_backend.h"
#include "neighbor_search.cuh"
#include "rigid_kernels.cuh"
#include "sph_kernels.cuh"
#include "statistics_kernels.cuh"
#include "snapshot_kernels.cuh"



using namespace Sim;

namespace
{
	template <typename T>
	inline Mem::MemUsage MemUsageOf_DeviceBuffer(
		const DeviceBuffer<T>& src) noexcept
	{
		const uint64_t N_bytes = static_cast<uint64_t>(src.Size()) * sizeof(T);

		return Mem::MemUsage{ N_bytes, N_bytes };
	}

	inline uint32_t ReadCompressedSell32Neighbor(
		const std::vector<uint64_t>& chunkOffsets,
		const std::vector<uint32_t>& chunkBaseIdx,
		const std::vector<uint32_t>& chunkBaseIdx2,
		const std::vector<uint8_t>& chunkFormat,
		const std::vector<uint16_t>& nbrListDelta16,
		const std::vector<uint32_t>& nbrListAbs32,
		const uint32_t i, const uint32_t k) noexcept
	{
		const uint32_t chunk = i / GPU::N_SELL_WIDTH;
		const uint32_t lane = i % GPU::N_SELL_WIDTH;
		const uint64_t linearIdx = GPU::SellEntryIdx(k, lane);
		const uint64_t base = chunkOffsets[chunk];

		if (chunkFormat[chunk] == static_cast<uint8_t>(GPU::NbrChunkFormat::Delta16x2))
		{
			// the top bit selects the second base index
			const uint32_t delta = static_cast<uint32_t>(nbrListDelta16[base + linearIdx]);
			return ((delta & 0x8000u) ? chunkBaseIdx2[chunk] : chunkBaseIdx[chunk]) + (delta & 0x7fffu);
		}

		return nbrListAbs32[base + linearIdx];
	}

} // namespace anonymous

SimBackend_GPU::SimBackend_GPU(
	Bench::BenchmarksTracker& benchmarksTracker)
	: benchmarksTracker_ { benchmarksTracker }
{
	GPU::Check(cudaStreamCreate(&stream_), "cudaStreamCreate()");
	GPU::Check(cudaEventCreate(&solverSyncInnerBegin_), "cudaEventCreate()");
	GPU::Check(cudaEventCreate(&solverSyncInnerEnd_), "cudaEventCreate()");
	GPU::Check(cudaEventCreateWithFlags(&errorSumsReadback_, cudaEventDisableTiming), "cudaEventCreateWithFlags()");
	GPU::Check(cudaEventCreate(&errorReductionOuterBegin_), "cudaEventCreate()");
	GPU::Check(cudaEventCreate(&errorReductionOuterEnd_), "cudaEventCreate()");
	GPU::Check(cudaMallocHost(&h_pressureSolveErrorSums_, 2 * sizeof(PressureSolveErrorSums)), "cudaMallocHost()");
	GPU::Check(cudaMallocHost(&h_rigidContactReadback_, sizeof(RigidContactReadback)), "cudaMallocHost()");
	for (cudaEvent_t& ev : stageBenchEvents_)
	{
		GPU::Check(cudaEventCreate(&ev), "cudaEventCreate()");
	}

	neighborSearch_ = std::make_unique<NeighborSearch_CellLinkedList_Compact_GPU>(*this);
	neighborSearch_->Init();
}

void SimBackend_GPU::SetSimDomainBounds(
	const glm::vec3& min,
	const glm::vec3& max)
{
	simDomainMin_ = Vec3f{ min.x, min.y, min.z };
	simDomainMax_ = Vec3f{ max.x, max.y, max.z };
	simDomainBoundsValid_ = max.x > min.x && max.y > min.y && max.z > min.z;
}

SimBackend_GPU::~SimBackend_GPU()
{
	for (cudaEvent_t& ev : stageBenchEvents_)
	{
		if (ev)
		{
			GPU::Check(cudaEventDestroy(ev), "cudaEventDestroy()");
			ev = nullptr;
		}
	}
	if (solverSyncInnerBegin_) { GPU::Check(cudaEventDestroy(solverSyncInnerBegin_), "cudaEventDestroy()"); }
	if (solverSyncInnerEnd_) { GPU::Check(cudaEventDestroy(solverSyncInnerEnd_), "cudaEventDestroy()"); }
	if (errorSumsReadback_) { GPU::Check(cudaEventDestroy(errorSumsReadback_), "cudaEventDestroy()"); }
	if (errorReductionOuterBegin_) { GPU::Check(cudaEventDestroy(errorReductionOuterBegin_), "cudaEventDestroy()"); }
	if (errorReductionOuterEnd_) { GPU::Check(cudaEventDestroy(errorReductionOuterEnd_), "cudaEventDestroy()"); }
	if (h_pressureSolveErrorSums_) { GPU::Check(cudaFreeHost(h_pressureSolveErrorSums_), "cudaFreeHost()"); }
	if (h_rigidContactReadback_) { GPU::Check(cudaFreeHost(h_rigidContactReadback_), "cudaFreeHost()"); }
	if (stream_)
	{
		GPU::Check(cudaStreamDestroy(stream_), "cudaStreamDestroy()");
	}
}

void SimBackend_GPU::PullFromUniversalSimState(
	Sync::UniversalSimState& src, const SimParams& params)
{
	distributedFluidSolverSync_ = nullptr;
	useDistributedParticleLayout_ = false;
	N_ownedF_ = 0;
	N_ownedB_ = 0;
	N_ownedR_ = 0;
	N_solverSyncSendLocalIdxsF_[0] = 0;
	N_solverSyncSendLocalIdxsF_[1] = 0;
	N_solverSyncRecvLocalIdxsF_[0] = 0;
	N_solverSyncRecvLocalIdxsF_[1] = 0;
	N_outerF_ = 0;
	N_outerFluidChunks_ = 0;
	N_innerFluidChunks_ = 0;
	N_pressureAccChunks_ = 0;
	useDistributedStepWork_ = false;
	rigidContactReport_ = {};

	auto& F = src.particlesF;
	auto& B = src.particlesB;
	auto& R = src.particlesR;
	auto& RB = src.rigidBodies;
	(void)CheckedLocalParticleCount(F.N_, "GPU fluid state");
	(void)CheckedLocalParticleCount(B.N_, "GPU boundary state");
	(void)CheckedLocalParticleCount(R.N_, "GPU rigid state");
	N_F_ = F.N_;
	N_B_ = B.N_;
	N_R_ = R.N_;
	N_RB_ = RB.N_;
	simStep_ = src.step;
	simTime_ = src.time;
	F.ensureParticleIdsPresent();
	B.ensureParticleIdsPresent();
	B.ensureBoundaryCoefficientsPresent(params.massB, params.restDensity);
	R.ensureParticleIdsPresent();
	R.ensureRigidCoefficientsPresent(params.massB, params.restDensity);
	RB.ensureRigidBodyIdsPresent();

	EnsureCapacity(N_F_, N_B_);
	EnsureRigidCapacity(N_RB_, N_R_);

	// derived body membership remains valid until the next particle import or R re-order
	std::vector<uint32_t> particleOffsetsR_ByBody;
	std::vector<uint32_t> particleLocalIdxsR_ByBody;
	Sync::BuildRigidParticleIndicesByBody(
		R.bodyId, N_RB_, particleOffsetsR_ByBody, particleLocalIdxsR_ByBody);
	GPU::Copy_HostToDevice(d_particleOffsetsR_ByBody_.Data(),
		particleOffsetsR_ByBody.data(), particleOffsetsR_ByBody.size(), stream_);
	GPU::Copy_HostToDevice(d_particleLocalIdxsR_ByBody_.Data(),
		particleLocalIdxsR_ByBody.data(), N_R_, stream_);

	// copy fluid particle data to device
	if (N_F_ > 0)
	{
		GPU::Copy_HostToDevice(d_idF_.Data(), F.id.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_xPosF_.Data(), F.xPos.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_yPosF_.Data(), F.yPos.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_zPosF_.Data(), F.zPos.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_xVelF_.Data(), F.xVel.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_yVelF_.Data(), F.yVel.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_zVelF_.Data(), F.zVel.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_xVelPredF_.Data(), F.xVelPred.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_yVelPredF_.Data(), F.yVelPred.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_zVelPredF_.Data(), F.zVelPred.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_xAccPressF_.Data(), F.xAccPress.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_yAccPressF_.Data(), F.yAccPress.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_zAccPressF_.Data(), F.zAccPress.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_sourceTermF_.Data(), F.sourceTerm.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_diagElemF_.Data(), F.diagElem.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_pressureF_.Data(), F.pressure.data(), N_F_, stream_);
		GPU::Copy_HostToDevice(d_densityF_.Data(), F.density.data(), N_F_, stream_);
	}

	// copy boundary particle data to device
	if (N_B_ > 0)
	{
		GPU::Copy_HostToDevice(d_idB_.Data(), B.id.data(), N_B_, stream_);
		GPU::Copy_HostToDevice(d_xPosB_.Data(), B.xPos.data(), N_B_, stream_);
		GPU::Copy_HostToDevice(d_yPosB_.Data(), B.yPos.data(), N_B_, stream_);
		GPU::Copy_HostToDevice(d_zPosB_.Data(), B.zPos.data(), N_B_, stream_);
		GPU::Copy_HostToDevice(d_volB_.Data(), B.volB.data(), N_B_, stream_);
		GPU::Copy_HostToDevice(d_psiB_.Data(), B.psiB.data(), N_B_, stream_);
	}
	neighborSearch_->InvalidateStaticBoundary();

	// copy rigid particle data to device
	if (N_R_ > 0)
	{
		GPU::Copy_HostToDevice(d_idR_.Data(), R.id.data(), N_R_, stream_);
		GPU::Copy_HostToDevice(d_bodyIdR_.Data(), R.bodyId.data(), N_R_, stream_);
		GPU::Copy_HostToDevice(d_xPosRelR_.Data(), R.xPosRel.data(), N_R_, stream_);
		GPU::Copy_HostToDevice(d_yPosRelR_.Data(), R.yPosRel.data(), N_R_, stream_);
		GPU::Copy_HostToDevice(d_zPosRelR_.Data(), R.zPosRel.data(), N_R_, stream_);
		GPU::MemsetZero(d_xForceR_.Data(), N_R_, stream_);
		GPU::MemsetZero(d_yForceR_.Data(), N_R_, stream_);
		GPU::MemsetZero(d_zForceR_.Data(), N_R_, stream_);
		GPU::Copy_HostToDevice(d_volR_.Data(), R.volR.data(), N_R_, stream_);
		GPU::Copy_HostToDevice(d_psiR_.Data(), R.psiR.data(), N_R_, stream_);
	}

	// copy rigid body data to device
	if (N_RB_ > 0)
	{
		GPU::Copy_HostToDevice(d_idRB_.Data(), RB.id.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_rigidParticleCountRB_.Data(), RB.rigidParticleCount.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_xCMRB_.Data(), RB.xCM.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_yCMRB_.Data(), RB.yCM.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_zCMRB_.Data(), RB.zCM.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_xVelRB_.Data(), RB.xVel.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_yVelRB_.Data(), RB.yVel.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_zVelRB_.Data(), RB.zVel.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_xOmegaRB_.Data(), RB.xOmega.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_yOmegaRB_.Data(), RB.yOmega.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_zOmegaRB_.Data(), RB.zOmega.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_xAngMomRB_.Data(), RB.xAngMom.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_yAngMomRB_.Data(), RB.yAngMom.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_zAngMomRB_.Data(), RB.zAngMom.data(), N_RB_, stream_);
		GPU::MemsetZero(d_xForceRB_.Data(), N_RB_, stream_);
		GPU::MemsetZero(d_yForceRB_.Data(), N_RB_, stream_);
		GPU::MemsetZero(d_zForceRB_.Data(), N_RB_, stream_);
		GPU::MemsetZero(d_xTorqueRB_.Data(), N_RB_, stream_);
		GPU::MemsetZero(d_yTorqueRB_.Data(), N_RB_, stream_);
		GPU::MemsetZero(d_zTorqueRB_.Data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_a00RB_.Data(), RB.a00.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_a01RB_.Data(), RB.a01.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_a02RB_.Data(), RB.a02.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_a10RB_.Data(), RB.a10.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_a11RB_.Data(), RB.a11.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_a12RB_.Data(), RB.a12.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_a20RB_.Data(), RB.a20.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_a21RB_.Data(), RB.a21.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_a22RB_.Data(), RB.a22.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_massRB_.Data(), RB.mass.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_massInvRB_.Data(), RB.massInv.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_stopTimeLeftRB_.Data(), RB.stopTimeLeft.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_thrustAxisRB_.Data(), RB.thrustAxis.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_targetVelRB_.Data(), RB.targetVel.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_maxThrustAccelRB_.Data(), RB.maxThrustAccel.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_iBodyInv00RB_.Data(), RB.iBodyInv00.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_iBodyInv01RB_.Data(), RB.iBodyInv01.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_iBodyInv02RB_.Data(), RB.iBodyInv02.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_iBodyInv10RB_.Data(), RB.iBodyInv10.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_iBodyInv11RB_.Data(), RB.iBodyInv11.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_iBodyInv12RB_.Data(), RB.iBodyInv12.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_iBodyInv20RB_.Data(), RB.iBodyInv20.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_iBodyInv21RB_.Data(), RB.iBodyInv21.data(), N_RB_, stream_);
		GPU::Copy_HostToDevice(d_iBodyInv22RB_.Data(), RB.iBodyInv22.data(), N_RB_, stream_);
	}

	// initialize rigid particle world state and neighbor counts
	UpdateRigidParticles();
	GPU::MemsetZero(d_nbrCountFF_.Data(), N_F_, stream_);
	GPU::MemsetZero(d_nbrCountFB_.Data(), N_F_, stream_);
	GPU::MemsetZero(d_nbrCountFR_.Data(), N_F_, stream_);
	GPU::MemsetZero(d_nbrCountRF_.Data(), N_R_, stream_);
	GPU::MemsetZero(d_nbrCountRB_.Data(), N_R_, stream_);
	GPU::MemsetZero(d_nbrCountRR_.Data(), N_R_, stream_);
	GPU::MemsetZero(d_nbrOverflowFlag_.Data(), 1, stream_);
	N_totalFF_ = N_totalFB_ = N_totalFR_ = N_totalRF_ = N_totalRB_ = N_totalRR_ = 0;
	N_packedFF_ = N_packedFB_ = N_packedFR_ = N_packedRF_ = N_packedRB_ = N_packedRR_ = 0;
	N_delta16FF_ = N_delta16FB_ = N_delta16FR_ = N_delta16RF_ = N_delta16RB_ = N_delta16RR_ = 0;
	N_abs32FF_ = N_abs32FB_ = N_abs32FR_ = N_abs32RF_ = N_abs32RB_ = N_abs32RR_ = 0;

	GPU::StreamSync(stream_);
}

void SimBackend_GPU::PushToUniversalSimState(
	Sync::UniversalSimState& dst,
	const bool backendWillBeRetired)
{
	auto& F = dst.particlesF;
	auto& B = dst.particlesB;
	auto& R = dst.particlesR;
	auto& RB = dst.rigidBodies;
	(void)backendWillBeRetired; // device storage is released by the owning manager after synchronization

	dst.ResizeFluid(N_F_);
	dst.ResizeBoundary(N_B_);
	dst.ResizeRigid(N_R_);
	dst.ResizeRigidBodies(N_RB_);
	dst.step = simStep_;
	dst.time = simTime_;

	CopyFluidParticlesToHost(F);
	CopyBoundaryParticlesToHost(B);
	CopyRigidParticlesToHost(R);

	// copy rigid body data to host
	if (N_RB_ > 0)
	{
		GPU::Copy_DeviceToHost(RB.id.data(), d_idRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.rigidParticleCount.data(), d_rigidParticleCountRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.xCM.data(), d_xCMRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.yCM.data(), d_yCMRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.zCM.data(), d_zCMRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.xVel.data(), d_xVelRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.yVel.data(), d_yVelRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.zVel.data(), d_zVelRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.xOmega.data(), d_xOmegaRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.yOmega.data(), d_yOmegaRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.zOmega.data(), d_zOmegaRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.xAngMom.data(), d_xAngMomRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.yAngMom.data(), d_yAngMomRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.zAngMom.data(), d_zAngMomRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.a00.data(), d_a00RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.a01.data(), d_a01RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.a02.data(), d_a02RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.a10.data(), d_a10RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.a11.data(), d_a11RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.a12.data(), d_a12RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.a20.data(), d_a20RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.a21.data(), d_a21RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.a22.data(), d_a22RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.mass.data(), d_massRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.massInv.data(), d_massInvRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.stopTimeLeft.data(), d_stopTimeLeftRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.thrustAxis.data(), d_thrustAxisRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.targetVel.data(), d_targetVelRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.maxThrustAccel.data(), d_maxThrustAccelRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.iBodyInv00.data(), d_iBodyInv00RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.iBodyInv01.data(), d_iBodyInv01RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.iBodyInv02.data(), d_iBodyInv02RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.iBodyInv10.data(), d_iBodyInv10RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.iBodyInv11.data(), d_iBodyInv11RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.iBodyInv12.data(), d_iBodyInv12RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.iBodyInv20.data(), d_iBodyInv20RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.iBodyInv21.data(), d_iBodyInv21RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(RB.iBodyInv22.data(), d_iBodyInv22RB_.Data(), N_RB_, stream_);
	}

	GPU::StreamSync(stream_);
}

void SimBackend_GPU::CopyFluidParticlesToHost(Sync::FluidParticles& F) const
{
	if (N_F_ == 0) { return; }

	GPU::Copy_DeviceToHost(F.id.data(), d_idF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.xPos.data(), d_xPosF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.yPos.data(), d_yPosF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.zPos.data(), d_zPosF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.xVel.data(), d_xVelF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.yVel.data(), d_yVelF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.zVel.data(), d_zVelF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.xVelPred.data(), d_xVelPredF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.yVelPred.data(), d_yVelPredF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.zVelPred.data(), d_zVelPredF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.xAccPress.data(), d_xAccPressF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.yAccPress.data(), d_yAccPressF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.zAccPress.data(), d_zAccPressF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.sourceTerm.data(), d_sourceTermF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.diagElem.data(), d_diagElemF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.pressure.data(), d_pressureF_.Data(), N_F_, stream_);
	GPU::Copy_DeviceToHost(F.density.data(), d_densityF_.Data(), N_F_, stream_);
}

void SimBackend_GPU::CopyBoundaryParticlesToHost(Sync::BoundaryParticles& B) const
{
	if (N_B_ == 0) { return; }

	GPU::Copy_DeviceToHost(B.id.data(), d_idB_.Data(), N_B_, stream_);
	GPU::Copy_DeviceToHost(B.xPos.data(), d_xPosB_.Data(), N_B_, stream_);
	GPU::Copy_DeviceToHost(B.yPos.data(), d_yPosB_.Data(), N_B_, stream_);
	GPU::Copy_DeviceToHost(B.zPos.data(), d_zPosB_.Data(), N_B_, stream_);
	GPU::Copy_DeviceToHost(B.volB.data(), d_volB_.Data(), N_B_, stream_);
	GPU::Copy_DeviceToHost(B.psiB.data(), d_psiB_.Data(), N_B_, stream_);
}

void SimBackend_GPU::CopyRigidParticlesToHost(Sync::RigidParticles& R) const
{
	if (N_R_ == 0) { return; }

	GPU::Copy_DeviceToHost(R.id.data(), d_idR_.Data(), N_R_, stream_);
	GPU::Copy_DeviceToHost(R.bodyId.data(), d_bodyIdR_.Data(), N_R_, stream_);
	GPU::Copy_DeviceToHost(R.xPosRel.data(), d_xPosRelR_.Data(), N_R_, stream_);
	GPU::Copy_DeviceToHost(R.yPosRel.data(), d_yPosRelR_.Data(), N_R_, stream_);
	GPU::Copy_DeviceToHost(R.zPosRel.data(), d_zPosRelR_.Data(), N_R_, stream_);
	GPU::Copy_DeviceToHost(R.volR.data(), d_volR_.Data(), N_R_, stream_);
	GPU::Copy_DeviceToHost(R.psiR.data(), d_psiR_.Data(), N_R_, stream_);
}

void SimBackend_GPU::PackExportSnapshot(
	Sync::ExportSnapshot& snap, const SimParams& simParams,
	const bool includeB, const std::optional<uint64_t> meshIdBeginB) const
{
	PackLocalExportSnapshot(snap, simParams, includeB, meshIdBeginB, nullptr);
}

void SimBackend_GPU::PackOwnedExportSnapshot(
	Sync::ExportSnapshot& snap,
	const SimParams& simParams,
	const bool includeB,
	const std::optional<uint64_t> meshIdBeginB,
	I_DistributedFluidSolverSync& distributedFluidSolverSync) const
{
	if (!useDistributedParticleLayout_)
	{
		throw std::runtime_error(
			"Distributed export snapshot packing requires a configured particle layout.");
	}

	PackLocalExportSnapshot(snap, simParams, includeB, meshIdBeginB, &distributedFluidSolverSync);
}

void SimBackend_GPU::PackLocalExportSnapshot(
	Sync::ExportSnapshot& snap,
	const SimParams& simParams,
	const bool includeB,
	const std::optional<uint64_t> meshIdBeginB,
	I_DistributedFluidSolverSync* const distributedFluidSolverSync) const
{
	// distributed snapshots hold only the owned particles, which occupy the compact local prefix
	const bool ownedOnly = distributedFluidSolverSync != nullptr;
	const uint32_t N_packF = ownedOnly ? N_ownedF_ : N_F_;
	const uint32_t N_packB = ownedOnly ? N_ownedB_ : N_B_;
	const uint32_t N_packR = ownedOnly ? N_ownedR_ : N_R_;

	snap.simStep = simStep_;
	snap.simTime = simTime_;

	// copy boundary particles
	snap.N_B = includeB ? N_packB : 0;
	snap.xPosB.resize(snap.N_B);
	snap.yPosB.resize(snap.N_B);
	snap.zPosB.resize(snap.N_B);
	snap.volB.resize(snap.N_B);
	snap.isMeshB.assign(snap.N_B, 0);
	std::vector<uint64_t> idB(meshIdBeginB ? snap.N_B : 0);
	if (snap.N_B > 0)
	{
		GPU::Copy_DeviceToHost(snap.xPosB.data(), d_xPosB_.Data(), snap.N_B, stream_);
		GPU::Copy_DeviceToHost(snap.yPosB.data(), d_yPosB_.Data(), snap.N_B, stream_);
		GPU::Copy_DeviceToHost(snap.zPosB.data(), d_zPosB_.Data(), snap.N_B, stream_);
		GPU::Copy_DeviceToHost(snap.volB.data(), d_volB_.Data(), snap.N_B, stream_);
		if (!idB.empty()) { GPU::Copy_DeviceToHost(idB.data(), d_idB_.Data(), snap.N_B, stream_); }
	}
	GPU::StreamSync(stream_);
	for (size_t i = 0; i < idB.size(); i++)
	{
		snap.isMeshB[i] = idB[i] >= *meshIdBeginB;
	}

	// copy rigid particles
	snap.N_R = N_packR;
	snap.bodyIdR.resize(snap.N_R);
	snap.xPosR.resize(snap.N_R);
	snap.yPosR.resize(snap.N_R);
	snap.zPosR.resize(snap.N_R);
	snap.volR.resize(snap.N_R);
	if (snap.N_R > 0)
	{
		GPU::Copy_DeviceToHost(snap.bodyIdR.data(), d_bodyIdR_.Data(), snap.N_R, stream_);
		GPU::Copy_DeviceToHost(snap.xPosR.data(), d_xPosR_.Data(), snap.N_R, stream_);
		GPU::Copy_DeviceToHost(snap.yPosR.data(), d_yPosR_.Data(), snap.N_R, stream_);
		GPU::Copy_DeviceToHost(snap.zPosR.data(), d_zPosR_.Data(), snap.N_R, stream_);
		GPU::Copy_DeviceToHost(snap.volR.data(), d_volR_.Data(), snap.N_R, stream_);
	}

	// copy rigid body poses
	snap.N_RB = N_RB_;
	snap.xCMRB.resize(N_RB_); snap.yCMRB.resize(N_RB_); snap.zCMRB.resize(N_RB_);
	snap.a00RB.resize(N_RB_); snap.a01RB.resize(N_RB_); snap.a02RB.resize(N_RB_);
	snap.a10RB.resize(N_RB_); snap.a11RB.resize(N_RB_); snap.a12RB.resize(N_RB_);
	snap.a20RB.resize(N_RB_); snap.a21RB.resize(N_RB_); snap.a22RB.resize(N_RB_);
	if (N_RB_ > 0)
	{
		GPU::Copy_DeviceToHost(snap.xCMRB.data(), d_xCMRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.yCMRB.data(), d_yCMRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.zCMRB.data(), d_zCMRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.a00RB.data(), d_a00RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.a01RB.data(), d_a01RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.a02RB.data(), d_a02RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.a10RB.data(), d_a10RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.a11RB.data(), d_a11RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.a12RB.data(), d_a12RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.a20RB.data(), d_a20RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.a21RB.data(), d_a21RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(snap.a22RB.data(), d_a22RB_.Data(), N_RB_, stream_);
	}
	GPU::StreamSync(stream_);

	// host staging for fluid neighbor list data
	auto& h_nbrCountFF = h_expNbrCountFF_;
	auto& h_nbrCountFB = h_expNbrCountFB_;
	auto& h_nbrCountFR = h_expNbrCountFR_;
	auto& h_nbrChunkOffsetsFF = h_expNbrChunkOffsetsFF_;
	auto& h_nbrChunkBaseIdxFF = h_expNbrChunkBaseIdxFF_;
	auto& h_nbrChunkBaseIdx2FF = h_expNbrChunkBaseIdx2FF_;
	auto& h_nbrChunkFormatFF = h_expNbrChunkFormatFF_;
	auto& h_nbrListDelta16FF = h_expNbrListDelta16FF_;
	auto& h_nbrListAbs32FF = h_expNbrListAbs32FF_;
	const uint32_t N_sellChunks = GPU::SellChunkNumTotal(N_F_);

	h_nbrCountFF.resize(N_F_);
	h_nbrCountFB.resize(N_F_);
	h_nbrCountFR.resize(N_F_);
	h_nbrChunkOffsetsFF.resize(static_cast<size_t>(N_sellChunks) + 1ull);
	h_nbrChunkBaseIdxFF.resize(N_sellChunks);
	h_nbrChunkBaseIdx2FF.resize(N_sellChunks);
	h_nbrChunkFormatFF.resize(N_sellChunks);
	h_nbrListDelta16FF.resize(static_cast<size_t>(N_delta16FF_));
	h_nbrListAbs32FF.resize(static_cast<size_t>(N_abs32FF_));

	// host staging for fluid positions and velocities
	auto& h_xPosF = h_expXPosF_;
	auto& h_yPosF = h_expYPosF_;
	auto& h_zPosF = h_expZPosF_;
	auto& h_xVelF = h_expXVelF_;
	auto& h_yVelF = h_expYVelF_;
	auto& h_zVelF = h_expZVelF_;

	h_xPosF.resize(N_F_);
	h_yPosF.resize(N_F_);
	h_zPosF.resize(N_F_);
	h_xVelF.resize(N_F_);
	h_yVelF.resize(N_F_);
	h_zVelF.resize(N_F_);

	// launch async device to host copies
	// (a distributed rank without fluid particles still joins the flag exchange below)
	if (N_F_ > 0)
	{
		GPU::Copy_DeviceToHost(h_nbrCountFF.data(), d_nbrCountFF_.Data(), N_F_, stream_);
		GPU::Copy_DeviceToHost(h_nbrCountFB.data(), d_nbrCountFB_.Data(), N_F_, stream_);
		GPU::Copy_DeviceToHost(h_nbrCountFR.data(), d_nbrCountFR_.Data(), N_F_, stream_);
		GPU::Copy_DeviceToHost(h_nbrChunkOffsetsFF.data(), d_nbrChunkOffsetsFF_.Data(),
							   static_cast<size_t>(N_sellChunks) + 1ull, stream_);
		GPU::Copy_DeviceToHost(h_nbrChunkBaseIdxFF.data(), d_nbrChunkBaseIdxFF_.Data(),
							   N_sellChunks, stream_);
		GPU::Copy_DeviceToHost(h_nbrChunkBaseIdx2FF.data(), d_nbrChunkBaseIdx2FF_.Data(),
							   N_sellChunks, stream_);
		GPU::Copy_DeviceToHost(h_nbrChunkFormatFF.data(), d_nbrChunkFormatFF_.Data(),
							   N_sellChunks, stream_);
		GPU::Copy_DeviceToHost(h_nbrListDelta16FF.data(), d_nbrListDelta16FF_.Data(),
							   N_delta16FF_, stream_);
		GPU::Copy_DeviceToHost(h_nbrListAbs32FF.data(), d_nbrListAbs32FF_.Data(),
							   N_abs32FF_, stream_);

		GPU::Copy_DeviceToHost(h_xPosF.data(), d_xPosF_.Data(), N_F_, stream_);
		GPU::Copy_DeviceToHost(h_yPosF.data(), d_yPosF_.Data(), N_F_, stream_);
		GPU::Copy_DeviceToHost(h_zPosF.data(), d_zPosF_.Data(), N_F_, stream_);

		GPU::Copy_DeviceToHost(h_xVelF.data(), d_xVelF_.Data(), N_F_, stream_);
		GPU::Copy_DeviceToHost(h_yVelF.data(), d_yVelF_.Data(), N_F_, stream_);
		GPU::Copy_DeviceToHost(h_zVelF.data(), d_zVelF_.Data(), N_F_, stream_);
	}

	// wait for all copies to finish
	GPU::StreamSync(stream_);

	// classify fluid particles wanted for export
	// (distributed halos take their near-surface flags from their owners, so every rank joins the exchange)
	const uint32_t nbrCountThreshold = simParams.surfaceNbrCountThreshold;

	auto& nearSurfaceFlags = h_expNearSurfaceFlagsScratch_;
	nearSurfaceFlags.resize(N_F_);
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_F_),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				nearSurfaceFlags[i] = static_cast<uint8_t>(IsNearSurfaceFluidParticle(
					i, h_nbrCountFF[i], h_nbrCountFB[i], h_nbrCountFR[i], nbrCountThreshold,
					h_xPosF.data(), h_yPosF.data(), h_zPosF.data(),
					[&](const uint32_t k) noexcept
					{
						return ReadCompressedSell32Neighbor(
							h_nbrChunkOffsetsFF, h_nbrChunkBaseIdxFF, h_nbrChunkBaseIdx2FF,
							h_nbrChunkFormatFF,
							h_nbrListDelta16FF, h_nbrListAbs32FF,
							i, k);
					}));
			}
		},
		tbb::auto_partitioner{});
	if (ownedOnly)
	{
		SynchronizeFluidParticleFlagsToHalos(
			nearSurfaceFlags, simParams.distHaloMode, *distributedFluidSolverSync);
	}

	const float wideningRadius = SurfaceWideningRadiusRatio * simParams.particleSizeF;
	const float wideningRadiusSqu = wideningRadius * wideningRadius;

	auto& surfaceFlags = h_expSurfaceFlagsScratch_;
	surfaceFlags.assign(N_F_, 0);

	// each packed particle checks itself and its fluid neighbors for a near-surface particle
	// (distributed halo particles carry near-surface flags, but no neighbor lists to mark from)
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_packF),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				surfaceFlags[i] = static_cast<uint8_t>(IsExportSurfaceFluidParticle(
					i, h_nbrCountFF[i], nearSurfaceFlags.data(), wideningRadiusSqu,
					h_xPosF.data(), h_yPosF.data(), h_zPosF.data(),
					[&](const uint32_t k) noexcept
					{
						return ReadCompressedSell32Neighbor(
							h_nbrChunkOffsetsFF, h_nbrChunkBaseIdxFF, h_nbrChunkBaseIdx2FF,
							h_nbrChunkFormatFF,
							h_nbrListDelta16FF, h_nbrListAbs32FF,
							i, k);
					}));
			}
		},
		tbb::auto_partitioner{});

	const uint32_t N_surface = static_cast<uint32_t>(
		std::count(surfaceFlags.begin(), surfaceFlags.begin() + N_packF, uint8_t{ 1 }));

	if (N_surface == 0) // no particles to export
	{
		snap.N_F = 0;
		snap.xPosF.clear();
		snap.yPosF.clear();
		snap.zPosF.clear();
		snap.velMagF.clear();

		return;
	}

	// prepare snapshot buffers
	snap.N_F = N_surface;

	snap.xPosF.resize(N_surface);
	snap.yPosF.resize(N_surface);
	snap.zPosF.resize(N_surface);
	snap.velMagF.resize(N_surface);

	// copy only surface particles
	uint32_t dst = 0;
	for (uint32_t i = 0; i < N_packF; i++)
	{
		if (!surfaceFlags[i]) { continue; }

		snap.xPosF[dst] = h_xPosF[i];
		snap.yPosF[dst] = h_yPosF[i];
		snap.zPosF[dst] = h_zPosF[i];

		const float vx = h_xVelF[i];
		const float vy = h_yVelF[i];
		const float vz = h_zVelF[i];

		snap.velMagF[dst] = std::sqrt(vx * vx + vy * vy + vz * vz);

		dst++;
	}
}

void SimBackend_GPU::PackVisualSnapshot(
	Sync::VisualSnapshot& snap, const bool includeF, const bool includeR) const
{
	snap.N_F = includeF ? N_F_ : 0;
	snap.N_R = includeR ? N_R_ : 0;
	snap.N_RB = N_RB_;
	snap.simStep = simStep_;

	if (snap.N_F == 0)
	{
		snap.posF.clear();
		snap.scalarDataF.clear();
	}
	else
	{
		// copy fluid particles
		std::vector<float> xPosF(snap.N_F), yPosF(snap.N_F), zPosF(snap.N_F);
		GPU::Copy_DeviceToHost(xPosF.data(), d_xPosF_.Data(), snap.N_F, stream_);
		GPU::Copy_DeviceToHost(yPosF.data(), d_yPosF_.Data(), snap.N_F, stream_);
		GPU::Copy_DeviceToHost(zPosF.data(), d_zPosF_.Data(), snap.N_F, stream_);
		GPU::StreamSync(stream_);

		snap.posF.resize(snap.N_F);
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, snap.N_F),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t i = r.begin(); i != r.end(); i++)
				{
					snap.posF[i] = glm::vec3{ xPosF[i], yPosF[i], zPosF[i] };
				}
			},
			tbb::auto_partitioner{});

		FillScalarData(snap, snap.scalarModeF);
	}

	// copy rigid particles
	snap.posR.resize(snap.N_R);
	snap.volR.resize(snap.N_R);
	std::vector<float> xPosR(snap.N_R), yPosR(snap.N_R), zPosR(snap.N_R);
	if (snap.N_R > 0)
	{
		GPU::Copy_DeviceToHost(xPosR.data(), d_xPosR_.Data(), snap.N_R, stream_);
		GPU::Copy_DeviceToHost(yPosR.data(), d_yPosR_.Data(), snap.N_R, stream_);
		GPU::Copy_DeviceToHost(zPosR.data(), d_zPosR_.Data(), snap.N_R, stream_);
		GPU::Copy_DeviceToHost(snap.volR.data(), d_volR_.Data(), snap.N_R, stream_);
	}
	GPU::StreamSync(stream_);

	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, snap.N_R),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				snap.posR[i] = glm::vec3{ xPosR[i], yPosR[i], zPosR[i] };
			}
		},
		tbb::auto_partitioner{});

	PackVisualRigidBodyState(snap);
}

Sync::VisualPackResultCUDA SimBackend_GPU::TryPackVisualSnapshotCUDA(
	Sync::VisualFrameMailboxCUDA& visualFrameMailboxCUDA,
	std::shared_ptr<Sync::VisualSnapshot> auxiliarySnap, const bool includeF, const bool includeR) const
{
	const uint32_t N_F = includeF ? N_F_ : 0;
	const uint32_t N_R = includeR ? N_R_ : 0;

	// acquire reusable CUDA mailbox slot for particle data
	Sync::VisualFrameWriteCUDA write{};
	if (!visualFrameMailboxCUDA.TryAcquireWrite(N_F, N_R, write))
	{
		return visualFrameMailboxCUDA.IsEnabled()
			? Sync::VisualPackResultCUDA::Skipped
			: Sync::VisualPackResultCUDA::Unsupported;
	}

	// pack fluid and rigid particles into CUDA-device buffers
	try
	{
		GPU::Launch_PackVisualSnapshotCUDA(
			d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
			d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
			d_densityF_.Data(), d_pressureF_.Data(),
			d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(), d_volR_.Data(),
			auxiliarySnap->scalarModeF, N_F, N_R, stream_,
			write.fluid, write.rigid);

		// pack remaining rigid body state into auxiliary host snapshot
		auxiliarySnap->N_F = 0;
		auxiliarySnap->N_R = 0;
		auxiliarySnap->N_RB = N_RB_;
		PackVisualRigidBodyState(*auxiliarySnap);
	}
	catch (const std::exception& ex)
	{
		visualFrameMailboxCUDA.Disable(ex.what());
		return Sync::VisualPackResultCUDA::Unsupported;
	}

	// publish packed frame to visualization thread
	if (!visualFrameMailboxCUDA.Publish(write, stream_, std::move(auxiliarySnap)))
	{
		return Sync::VisualPackResultCUDA::Unsupported;
	}
	return Sync::VisualPackResultCUDA::Published;
}

void SimBackend_GPU::PackVisualRigidBodyState(
	Sync::VisualSnapshot& snap) const
{
	snap.centerOfMassRB.resize(N_RB_);
	snap.orientationRB.resize(N_RB_);
	if (N_RB_ > 0)
	{
		std::vector<float> h_xCMR(N_RB_), h_yCMR(N_RB_), h_zCMR(N_RB_);
		std::vector<float> h_a00R(N_RB_), h_a01R(N_RB_), h_a02R(N_RB_);
		std::vector<float> h_a10R(N_RB_), h_a11R(N_RB_), h_a12R(N_RB_);
		std::vector<float> h_a20R(N_RB_), h_a21R(N_RB_), h_a22R(N_RB_);

		GPU::Copy_DeviceToHost(h_xCMR.data(), d_xCMRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_yCMR.data(), d_yCMRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_zCMR.data(), d_zCMRB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_a00R.data(), d_a00RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_a01R.data(), d_a01RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_a02R.data(), d_a02RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_a10R.data(), d_a10RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_a11R.data(), d_a11RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_a12R.data(), d_a12RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_a20R.data(), d_a20RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_a21R.data(), d_a21RB_.Data(), N_RB_, stream_);
		GPU::Copy_DeviceToHost(h_a22R.data(), d_a22RB_.Data(), N_RB_, stream_);
		GPU::StreamSync(stream_);

		for (uint32_t bodyIdx = 0; bodyIdx < N_RB_; bodyIdx++)
		{
			snap.centerOfMassRB[bodyIdx] =
				{ h_xCMR[bodyIdx], h_yCMR[bodyIdx], h_zCMR[bodyIdx] };
			snap.orientationRB[bodyIdx][0] =
				{ h_a00R[bodyIdx], h_a10R[bodyIdx], h_a20R[bodyIdx] };
			snap.orientationRB[bodyIdx][1] =
				{ h_a01R[bodyIdx], h_a11R[bodyIdx], h_a21R[bodyIdx] };
			snap.orientationRB[bodyIdx][2] =
				{ h_a02R[bodyIdx], h_a12R[bodyIdx], h_a22R[bodyIdx] };
		}
	}
}

void SimBackend_GPU::FillScalarData(
	Sync::VisualSnapshot& snap,
	Base::ColorCodingMode mode) const
{
	if (N_F_ == 0) // empty sim
	{
		snap.scalarDataF.clear();

		// TODO: add boundary particles

		return;
	}

	switch (mode)
	{
	case Base::ColorCodingMode::None:
		{
			snap.scalarDataF.clear();
			return;
		}
	case Base::ColorCodingMode::VelocityMag:
		{
			snap.scalarDataF.resize(N_F_);

			// host staging for velocities
			std::vector<float> h_xVelF(N_F_);
			std::vector<float> h_yVelF(N_F_);
			std::vector<float> h_zVelF(N_F_);

			// launch async device to host copies
			GPU::Copy_DeviceToHost(h_xVelF.data(), d_xVelF_.Data(), N_F_, stream_);
			GPU::Copy_DeviceToHost(h_yVelF.data(), d_yVelF_.Data(), N_F_, stream_);
			GPU::Copy_DeviceToHost(h_zVelF.data(), d_zVelF_.Data(), N_F_, stream_);

			// wait for all copies to finish
			GPU::StreamSync(stream_);

			tbb::parallel_for(
				tbb::blocked_range<uint32_t>(0, N_F_),
				[&](const tbb::blocked_range<uint32_t>& r)
				{
					for (uint32_t i = r.begin(); i != r.end(); i++)
					{
						const float vxi = h_xVelF[i];
						const float vyi = h_yVelF[i];
						const float vzi = h_zVelF[i];

						// magnitude of velocity vector
						snap.scalarDataF[i] = std::sqrt(vxi * vxi
							+ vyi * vyi
							+ vzi * vzi);
					}
				},
				tbb::auto_partitioner{}
			);
			return;
		}
	case Base::ColorCodingMode::Density:
		{
			snap.scalarDataF.resize(N_F_);

			// copy density data directly into the host snapshot
			GPU::Copy_DeviceToHost(snap.scalarDataF.data(), d_densityF_.Data(), N_F_, stream_);
			GPU::StreamSync(stream_);
			return;
		}
	case Base::ColorCodingMode::Pressure:
		{
			snap.scalarDataF.resize(N_F_);

			// copy pressure data directly into the host snapshot
			GPU::Copy_DeviceToHost(snap.scalarDataF.data(), d_pressureF_.Data(), N_F_, stream_);
			GPU::StreamSync(stream_);
			return;
		}
	}
	
	throw std::runtime_error("Unsupported scalar data mode in GPU.");
}

void SimBackend_GPU::FillMemoryRecord(Mem::MemRecordStep& record) const
{
	using namespace Mem;
	constexpr MemSpace memSpaceRAM = MemSpace::RAM;
	constexpr MemSpace memSpaceVRAM = MemSpace::VRAM;

	// --- [ RAM: particle properties ] --------------------------------------------------------------

	{
		MemUsage usageF{};
		MemUsage usageB{};
		MemUsage usageR{};

		// fluid
		Add(usageF, MemUsageOf_Vector(h_expXPosF_));
		Add(usageF, MemUsageOf_Vector(h_expYPosF_));
		Add(usageF, MemUsageOf_Vector(h_expZPosF_));
		Add(usageF, MemUsageOf_Vector(h_expXVelF_));
		Add(usageF, MemUsageOf_Vector(h_expYVelF_));
		Add(usageF, MemUsageOf_Vector(h_expZVelF_));

		// boundary

		// rigid

		// finalize
		Set(record, memSpaceRAM, MemBucket::ParticlePropertiesF, usageF);
		Set(record, memSpaceRAM, MemBucket::ParticlePropertiesB, usageB);
		Set(record, memSpaceRAM, MemBucket::ParticlePropertiesR, usageR);
	}

	// --- [ RAM: neighbor list storage ] ------------------------------------------------------------

	{
		MemUsage usageF{};
		MemUsage usageB{};
		MemUsage usageR{};

		// FF export neighbor list memory usage
		Add(usageF, MemUsageOf_Vector(h_expNbrCountFF_));
		Add(usageF, MemUsageOf_Vector(h_expNbrChunkOffsetsFF_));
		Add(usageF, MemUsageOf_Vector(h_expNbrChunkBaseIdxFF_));
		Add(usageF, MemUsageOf_Vector(h_expNbrChunkBaseIdx2FF_));
		Add(usageF, MemUsageOf_Vector(h_expNbrChunkFormatFF_));
		Add(usageF, MemUsageOf_Vector(h_expNbrListDelta16FF_));
		Add(usageF, MemUsageOf_Vector(h_expNbrListAbs32FF_));

		// FB export neighbor list memory usage
		Add(usageB, MemUsageOf_Vector(h_expNbrCountFB_));

		// FR export neighbor list memory usage
		Add(usageR, MemUsageOf_Vector(h_expNbrCountFR_));

		// finalize
		Set(record, memSpaceRAM, MemBucket::Neighbors_ListStorageF, usageF);
		Set(record, memSpaceRAM, MemBucket::Neighbors_ListStorageB, usageB);
		Set(record, memSpaceRAM, MemBucket::Neighbors_ListStorageR, usageR);
	}

	// --- [ RAM: misc ] -----------------------------------------------------------------------------

	{
		MemUsage usage{};

		Add(usage, MemUsageOf_Vector(h_expSurfaceFlagsScratch_));
		for (const PayloadSegmentDeviceStorage* payloads : { &redistPayloadsF_, &redistPayloadsB_, &redistPayloadsR_ })
		{
			Add(usage, MemUsageOf_Vector(payloads->h_sendSegmentBegins));
			Add(usage, MemUsageOf_Vector(payloads->h_recvSegmentBegins));
		}
		Add(usage, MemUsageOf_Vector(h_syncBounds_));
		Add(usage, MemUsageOf_Vector(h_syncBucketCounts_));
		Add(usage, MemUsageOf_Vector(h_orbLevelWeightBySlotAxisBin_));

		// finalize
		Set(record, memSpaceRAM, MemBucket::Misc, usage);
	}

	// --- [ VRAM: particle properties ] -------------------------------------------------------------

	{
		MemUsage usageF{};
		MemUsage usageB{};
		MemUsage usageR{};

		// fluid
		Add(usageF, MemUsageOf_DeviceBuffer(d_idF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_xPosF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_yPosF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_zPosF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_xVelF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_yVelF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_zVelF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_xVelPredF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_yVelPredF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_zVelPredF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_xAccPressF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_yAccPressF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_zAccPressF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_sourceTermF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_diagElemF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_pressureF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_densityF_));

		// boundary
		Add(usageB, MemUsageOf_DeviceBuffer(d_idB_));
		Add(usageB, MemUsageOf_DeviceBuffer(d_xPosB_));
		Add(usageB, MemUsageOf_DeviceBuffer(d_yPosB_));
		Add(usageB, MemUsageOf_DeviceBuffer(d_zPosB_));
		Add(usageB, MemUsageOf_DeviceBuffer(d_volB_));
		Add(usageB, MemUsageOf_DeviceBuffer(d_psiB_));

		// rigid
		Add(usageR, MemUsageOf_DeviceBuffer(d_idR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_bodyIdR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_xPosR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_yPosR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_zPosR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_xPosRelR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_yPosRelR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_zPosRelR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_xVelR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_yVelR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_zVelR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_xVelPredR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_yVelPredR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_zVelPredR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_xForceR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_yForceR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_zForceR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_volR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_psiR_));

		// finalize
		Set(record, memSpaceVRAM, MemBucket::ParticlePropertiesF, usageF);
		Set(record, memSpaceVRAM, MemBucket::ParticlePropertiesB, usageB);
		Set(record, memSpaceVRAM, MemBucket::ParticlePropertiesR, usageR);
	}

	// --- [ VRAM: neighbor search data structures ] -------------------------------------------------

	{
		const ParticleClassMemUsage usage = neighborSearch_->GetMemUsage();

		// finalize
		Set(record, memSpaceVRAM, MemBucket::Neighbors_SearchDataStructF, usage.fluid);
		Set(record, memSpaceVRAM, MemBucket::Neighbors_SearchDataStructB, usage.boundary);
		Set(record, memSpaceVRAM, MemBucket::Neighbors_SearchDataStructR, usage.rigid);
	}

	// --- [ VRAM: neighbor list storage ] -----------------------------------------------------------

	{
		MemUsage usageF{};
		MemUsage usageB{};
		MemUsage usageR{};

		Add(usageF, MemUsageOf_DeviceBuffer(d_nbrCountFF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_nbrChunkMaxCountFF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_nbrChunkBaseIdxFF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_nbrChunkBaseIdx2FF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_nbrChunkFormatFF_));
		Add(usageF, MemUsageOf_DeviceBuffer(d_nbrChunkOffsetsFF_));

		Add(usageB, MemUsageOf_DeviceBuffer(d_nbrCountFB_));
		Add(usageB, MemUsageOf_DeviceBuffer(d_nbrChunkMaxCountFB_));
		Add(usageB, MemUsageOf_DeviceBuffer(d_nbrChunkBaseIdxFB_));
		Add(usageB, MemUsageOf_DeviceBuffer(d_nbrChunkFormatFB_));
		Add(usageB, MemUsageOf_DeviceBuffer(d_nbrChunkOffsetsFB_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrCountFR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkMaxCountFR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkBaseIdxFR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkFormatFR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkOffsetsFR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrCountRF_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrCountRB_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrCountRR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkMaxCountRF_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkMaxCountRB_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkMaxCountRR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkBaseIdxRF_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkBaseIdxRB_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkBaseIdxRR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkFormatRF_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkFormatRB_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkFormatRR_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkOffsetsRF_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkOffsetsRB_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrChunkOffsetsRR_));

		// compressed SELL32 storage used for every neighbor list
		// FF neighbor list memory usage
		MemUsage listFF{};
		listFF.N_usedBytes = static_cast<uint64_t>(N_packedFF_);
		listFF.N_allocBytes =
			static_cast<uint64_t>(d_nbrListDelta16FF_.Size()) * sizeof(uint16_t)
			+ static_cast<uint64_t>(d_nbrListAbs32FF_.Size()) * sizeof(uint32_t);
		Add(usageF, listFF);

		// FB neighbor list memory usage
		MemUsage listFB{};
		listFB.N_usedBytes = static_cast<uint64_t>(N_packedFB_);
		listFB.N_allocBytes =
			static_cast<uint64_t>(d_nbrListDelta16FB_.Size()) * sizeof(uint16_t)
			+ static_cast<uint64_t>(d_nbrListAbs32FB_.Size()) * sizeof(uint32_t);
		Add(usageB, listFB);

		// FR neighbor list memory usage
		MemUsage listFR{};
		listFR.N_usedBytes = static_cast<uint64_t>(N_packedFR_);
		listFR.N_allocBytes =
			static_cast<uint64_t>(d_nbrListDelta16FR_.Size()) * sizeof(uint16_t)
			+ static_cast<uint64_t>(d_nbrListAbs32FR_.Size()) * sizeof(uint32_t);
		Add(usageR, listFR);

		// RF neighbor list memory usage
		MemUsage listRF{};
		listRF.N_usedBytes = static_cast<uint64_t>(N_packedRF_);
		listRF.N_allocBytes =
			static_cast<uint64_t>(d_nbrListDelta16RF_.Size()) * sizeof(uint16_t)
			+ static_cast<uint64_t>(d_nbrListAbs32RF_.Size()) * sizeof(uint32_t);
		Add(usageR, listRF);

		// RB neighbor list memory usage
		MemUsage listRB{};
		listRB.N_usedBytes = static_cast<uint64_t>(N_packedRB_);
		listRB.N_allocBytes =
			static_cast<uint64_t>(d_nbrListDelta16RB_.Size()) * sizeof(uint16_t)
			+ static_cast<uint64_t>(d_nbrListAbs32RB_.Size()) * sizeof(uint32_t);
		Add(usageR, listRB);

		// RR neighbor list memory usage
		MemUsage listRR{};
		listRR.N_usedBytes = static_cast<uint64_t>(N_packedRR_);
		listRR.N_allocBytes =
			static_cast<uint64_t>(d_nbrListDelta16RR_.Size()) * sizeof(uint16_t)
			+ static_cast<uint64_t>(d_nbrListAbs32RR_.Size()) * sizeof(uint32_t);
		Add(usageR, listRR);

		// shared overflow flag is accounted in the fluid-side bucket to avoid double-counting
		Add(usageF, MemUsageOf_DeviceBuffer(d_nbrOverflowFlag_));

		// finalize
		Set(record, memSpaceVRAM, MemBucket::Neighbors_ListStorageF, usageF);
		Set(record, memSpaceVRAM, MemBucket::Neighbors_ListStorageB, usageB);
		Set(record, memSpaceVRAM, MemBucket::Neighbors_ListStorageR, usageR);
	}

	// --- [ VRAM: misc ] ----------------------------------------------------------------------------

	{
		MemUsage usage{};

		Add(usage, MemUsageOf_DeviceBuffer(d_domainDecompLookup_.packedArrays));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeDepartingLocalIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeDepartingOwnerRanks_));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeOuterLocalIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeHaloDstRanks_));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeHaloLocalIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeCompactionMoveCount_));
		for (const PayloadSegmentDeviceStorage* payloads : { &redistPayloadsF_, &redistPayloadsB_, &redistPayloadsR_ })
		{
			Add(usage, MemUsageOf_DeviceBuffer(payloads->packLocalIdxs));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->sendSegmentBegins));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->compactionMoves));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->sendIds));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->sendFields));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->recvIds));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->recvFields));
		}
		Add(usage, MemUsageOf_DeviceBuffer(d_repartitionProfileScratch_));
		Add(usage, MemUsageOf_DeviceBuffer(d_orbLevelNodes_));
		Add(usage, MemUsageOf_DeviceBuffer(d_orbLevelDepth_ByNode_));
		Add(usage, MemUsageOf_DeviceBuffer(d_orbLevelSlot_ByNode_));
		Add(usage, MemUsageOf_DeviceBuffer(d_orbLevelBinMin_BySlotAxis_));
		Add(usage, MemUsageOf_DeviceBuffer(d_orbLevelBinWidthInv_BySlotAxis_));
		Add(usage, MemUsageOf_DeviceBuffer(d_syncPeerIdx_ByRank_));
		Add(usage, MemUsageOf_DeviceBuffer(d_syncSendSingleBounds_ByPeer_));
		Add(usage, MemUsageOf_DeviceBuffer(d_syncSendDoubleBounds_ByPeer_));
		Add(usage, MemUsageOf_DeviceBuffer(d_syncEntryBuckets_));
		Add(usage, MemUsageOf_DeviceBuffer(d_syncEntryIds_));
		Add(usage, MemUsageOf_DeviceBuffer(d_syncEntryLocalIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_syncBucketCounts_));
		Add(usage, MemUsageOf_DeviceBuffer(d_syncFailFlags_));
		Add(usage, MemUsageOf_DeviceBuffer(d_solverSyncSendLocalIdxsF_[0]));
		Add(usage, MemUsageOf_DeviceBuffer(d_solverSyncSendLocalIdxsF_[1]));
		Add(usage, MemUsageOf_DeviceBuffer(d_solverSyncRecvLocalIdxsF_[0]));
		Add(usage, MemUsageOf_DeviceBuffer(d_solverSyncRecvLocalIdxsF_[1]));
		Add(usage, MemUsageOf_DeviceBuffer(d_solverSyncSendPayloadF_));
		Add(usage, MemUsageOf_DeviceBuffer(d_solverSyncRecvPayloadF_));
		Add(usage, MemUsageOf_DeviceBuffer(d_outerFluidParticleLocalIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_outerFluidChunkIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_innerFluidChunkIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_chunkFlagsScratch_));
		Add(usage, MemUsageOf_DeviceBuffer(d_pressureAccFluidParticleFlags_));
		Add(usage, MemUsageOf_DeviceBuffer(d_pressureAccChunkIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xPosRelWorldR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yPosRelWorldR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zPosRelWorldR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xVelContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yVelContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zVelContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xForceContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yForceContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zForceContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xAccPressR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yAccPressR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zAccPressR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_densityContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_diagElemContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_pressureContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_sourceTermContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_densityErrorContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_jacobiOmegaContactR_));
		Add(usage, MemUsageOf_DeviceBuffer(d_densityContactB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_diagElemContactB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_pressureContactB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_sourceTermContactB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_densityErrorContactB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_jacobiOmegaContactB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iWorldInv00RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iWorldInv01RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iWorldInv02RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iWorldInv10RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iWorldInv11RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iWorldInv12RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iWorldInv20RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iWorldInv21RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iWorldInv22RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xForceContactRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yForceContactRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zForceContactRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xTorqueContactRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yTorqueContactRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zTorqueContactRB_));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.countsB));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.contactIdxsB));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.localIdxsB));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.offsetsRB));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.indicesRB));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.offsetsBR));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.indicesBR));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.sortKeysBR));
		Add(usage, MemUsageOf_DeviceBuffer(d_N_contactsR_ByBody_));
		Add(usage, MemUsageOf_DeviceBuffer(d_N_contactsB_ByBody_));
		Add(usage, MemUsageOf_DeviceBuffer(d_N_rigidContacts_));
		Add(usage, MemUsageOf_DeviceBuffer(d_rigidContactDensityErrorPartials_));
		Add(usage, MemUsageOf_DeviceBuffer(d_rigidContactDensityErrorSum_));
		Add(usage, MemUsageOf_DeviceBuffer(d_rigidContactErrorFlags_));
		Add(usage, MemUsageOf_DeviceBuffer(d_idRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_particleOffsetsR_ByBody_));
		Add(usage, MemUsageOf_DeviceBuffer(d_particleLocalIdxsR_ByBody_));
		Add(usage, MemUsageOf_DeviceBuffer(d_rigidReducePartials_));
		Add(usage, MemUsageOf_DeviceBuffer(d_rigidParticleCountRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xCMRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yCMRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zCMRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xVelRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yVelRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zVelRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xOmegaRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yOmegaRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zOmegaRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xAngMomRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yAngMomRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zAngMomRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xVelPredRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yVelPredRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zVelPredRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xOmegaPredRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yOmegaPredRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zOmegaPredRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xAngMomPredRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yAngMomPredRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zAngMomPredRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xForceRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yForceRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zForceRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_xTorqueRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_yTorqueRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_zTorqueRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_a00RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_a01RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_a02RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_a10RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_a11RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_a12RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_a20RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_a21RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_a22RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_massRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_massInvRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_stopTimeLeftRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_thrustAxisRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_targetVelRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_maxThrustAccelRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iBodyInv00RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iBodyInv01RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iBodyInv02RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iBodyInv10RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iBodyInv11RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iBodyInv12RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iBodyInv20RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iBodyInv21RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_iBodyInv22RB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_nbrCountHist_));
		Add(usage, MemUsageOf_DeviceBuffer(d_nbrCountHistChunk_));
		Add(usage, MemUsageOf_DeviceBuffer(d_nbrCountStats_));
		Add(usage, MemUsageOf_DeviceBuffer(d_densityStatsPartials_));
		Add(usage, MemUsageOf_DeviceBuffer(d_densityStats_));
		Add(usage, MemUsageOf_DeviceBuffer(d_velocityStatsPartials_));
		Add(usage, MemUsageOf_DeviceBuffer(d_velocityStats_));
		Add(usage, MemUsageOf_DeviceBuffer(d_pressureSolveErrorSumsPartials_));
		Add(usage, MemUsageOf_DeviceBuffer(d_pressureSolveErrorSums_));

		Set(record, memSpaceVRAM, MemBucket::Misc, usage);
	}
}

void SimBackend_GPU::FillStatisticsRecord(
	Stats::StatRecordStep& record,
	const SimParams& simParams) const
{
	auto& partial = statisticsPartialScratch_;
	ComputeStatisticsPartial(partial, simParams, false);
	Stats::StatisticsTracker::FinalizeStatisticsRecord(record, partial, simParams);
}

bool SimBackend_GPU::FillStatisticsPartial(
	Stats::StatisticsPartial& partial,
	const SimParams& simParams) const
{
	ComputeStatisticsPartial(partial, simParams, true);
	return true;
}

void SimBackend_GPU::ComputeStatisticsPartial(
	Stats::StatisticsPartial& partial,
	const SimParams& simParams,
	const bool ownedOnly) const
{
	using namespace Stats;

	partial.Clear();

	const uint32_t N_F = ownedOnly ? N_ownedF_ : N_F_;
	const uint32_t N_R = ownedOnly ? N_ownedR_ : N_R_;

	partial.N_F = N_F;
	partial.N_B = ownedOnly ? 0 : N_B_;
	partial.N_R = N_R;
	partial.N_solverIters = N_solverIters_;

	benchmarksTracker_.StartBench(Bench::BenchOp::Statistics_Computation);

	// --- [ particle counts ] -----------------------------------------------------------------------

	if (simParams.statGroupsEnabled[GetIdx(StatGroup::Particles)])
	{
		d_nbrCountStats_.Resize(1);
		if (N_F > 0 || N_R > 0)
		{
			d_nbrCountHist_.Resize(GPU::N_NBR_COUNT_HISTOGRAM_BINS);
			d_nbrCountHistChunk_.Resize(GPU::N_NBR_COUNT_HISTOGRAM_CHUNKS);
		}

		// histograms are built on device and copied only up to the largest neighbor count
		const auto fillNbrCountPartial = [&](
			const uint32_t N_particles,
			const uint16_t* const d_nbrCount,
			DistributionPartial& distribution)
		{
			distribution.Clear();
			distribution.N = N_particles;
			if (N_particles == 0) { return; }

			GPU::Launch_ComputeNeighborCountStats(
				d_nbrCount, N_particles, stream_,
				d_nbrCountHist_.Data(), d_nbrCountHistChunk_.Data(),
				d_nbrCountStats_.Data());
			GPU::Copy_DeviceToHost(&h_nbrCountStats_, d_nbrCountStats_.Data(), 1, stream_);
			GPU::StreamSync(stream_);

			const uint32_t N_bins = h_nbrCountStats_.max + 1u;
			h_nbrCountHist_.resize(N_bins);
			GPU::Copy_DeviceToHost(h_nbrCountHist_.data(), d_nbrCountHist_.Data(), N_bins, stream_);
			GPU::StreamSync(stream_);

			uint64_t N_nbrsSum = 0;
			distribution.histogram.assign(h_nbrCountHist_.begin(), h_nbrCountHist_.end());
			for (uint32_t N_nbrs = 0; N_nbrs < N_bins; N_nbrs++)
			{
				N_nbrsSum += static_cast<uint64_t>(N_nbrs) * h_nbrCountHist_[N_nbrs];
			}

			distribution.sum = static_cast<double>(N_nbrsSum);
			distribution.min = static_cast<float>(h_nbrCountStats_.min);
			distribution.max = static_cast<float>(h_nbrCountStats_.max);
		};

		fillNbrCountPartial(N_F, d_nbrCountFF_.Data(), partial.nbrCountFF);
		fillNbrCountPartial(N_F, d_nbrCountFB_.Data(), partial.nbrCountFB);
		fillNbrCountPartial(N_F, d_nbrCountFR_.Data(), partial.nbrCountFR);
		fillNbrCountPartial(N_R, d_nbrCountRF_.Data(), partial.nbrCountRF);
		fillNbrCountPartial(N_R, d_nbrCountRB_.Data(), partial.nbrCountRB);
		fillNbrCountPartial(N_R, d_nbrCountRR_.Data(), partial.nbrCountRR);
	}

	// --- [ density stats ] -------------------------------------------------------------------------

	const bool computeDensityStats = simParams.statGroupsEnabled[GetIdx(StatGroup::Density)] && N_F > 0;
	if (computeDensityStats)
	{
		d_densityStats_.Resize(1);
		d_densityStatsPartials_.Resize(GPU::StatisticsReductionBlockCount(N_F));

		GPU::Launch_ComputeDensityStats(
			d_densityF_.Data(),
			simParams.restDensity,
			N_F,
			stream_,
			d_densityStatsPartials_.Data(),
			d_densityStats_.Data());
	}

	// --- [ velocity stats ] ------------------------------------------------------------------------

	const bool computeVelocityStats = simParams.statGroupsEnabled[GetIdx(StatGroup::Velocity)] && N_F > 0;
	if (computeVelocityStats)
	{
		d_velocityStats_.Resize(1);
		d_velocityStatsPartials_.Resize(GPU::StatisticsReductionBlockCount(N_F));

		GPU::Launch_ComputeVelocityStats(
			d_xVelF_.Data(),
			d_yVelF_.Data(),
			d_zVelF_.Data(),
			N_F,
			stream_,
			d_velocityStatsPartials_.Data(),
			d_velocityStats_.Data());
	}

	if (computeDensityStats)
	{
		GPU::Copy_DeviceToHost(&h_densityStats_, d_densityStats_.Data(), 1, stream_);
	}
	if (computeVelocityStats)
	{
		GPU::Copy_DeviceToHost(&h_velocityStats_, d_velocityStats_.Data(), 1, stream_);
	}
	if (computeDensityStats || computeVelocityStats)
	{
		GPU::StreamSync(stream_);
	}

	if (computeDensityStats)
	{
		partial.densRelErrorRawSum = h_densityStats_.sumRelErrRaw;
		partial.densRelErrorPosSum = h_densityStats_.sumRelErrPos;
		partial.densRelErrorAbsSum = h_densityStats_.sumRelErrAbs;
	}
	if (simParams.statGroupsEnabled[GetIdx(StatGroup::Velocity)])
	{
		auto& velMag = partial.velMag;
		velMag.N = N_F;
		if (computeVelocityStats)
		{
			velMag.sum = h_velocityStats_.velMagSum;
			velMag.min = h_velocityStats_.velMagMin;
			velMag.max = h_velocityStats_.velMagMax;
		}
	}

	benchmarksTracker_.StopBench(Bench::BenchOp::Statistics_Computation);
}

void SimBackend_GPU::PredictRigidParticleVelocities()
{
	UpdateRigidParticles(true);
}

void SimBackend_GPU::UpdateRigidParticles(const bool predicted)
{
	GPU::Launch_UpdateRigidParticles(
		d_bodyIdR_.Data(), d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
		d_xCMRB_.Data(), d_yCMRB_.Data(), d_zCMRB_.Data(),
		predicted ? d_xVelPredRB_.Data() : d_xVelRB_.Data(),
		predicted ? d_yVelPredRB_.Data() : d_yVelRB_.Data(),
		predicted ? d_zVelPredRB_.Data() : d_zVelRB_.Data(),
		predicted ? d_xOmegaPredRB_.Data() : d_xOmegaRB_.Data(),
		predicted ? d_yOmegaPredRB_.Data() : d_yOmegaRB_.Data(),
		predicted ? d_zOmegaPredRB_.Data() : d_zOmegaRB_.Data(),
		d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
		d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
		d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
		predicted,
		N_R_, N_RB_, stream_,
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
		predicted ? d_xVelPredR_.Data() : d_xVelR_.Data(),
		predicted ? d_yVelPredR_.Data() : d_yVelR_.Data(),
		predicted ? d_zVelPredR_.Data() : d_zVelR_.Data());
}

void SimBackend_GPU::PredictRigidBodies(const float timeStep)
{
	d_xVelPredRB_.Resize(N_RB_);
	d_yVelPredRB_.Resize(N_RB_);
	d_zVelPredRB_.Resize(N_RB_);
	d_xOmegaPredRB_.Resize(N_RB_);
	d_yOmegaPredRB_.Resize(N_RB_);
	d_zOmegaPredRB_.Resize(N_RB_);
	d_xAngMomPredRB_.Resize(N_RB_);
	d_yAngMomPredRB_.Resize(N_RB_);
	d_zAngMomPredRB_.Resize(N_RB_);

	GPU::Launch_PredictRigidBodies(
		d_xVelRB_.Data(), d_yVelRB_.Data(), d_zVelRB_.Data(),
		d_xOmegaRB_.Data(), d_yOmegaRB_.Data(), d_zOmegaRB_.Data(),
		d_xAngMomRB_.Data(), d_yAngMomRB_.Data(), d_zAngMomRB_.Data(),
		d_xForceRB_.Data(), d_yForceRB_.Data(), d_zForceRB_.Data(),
		d_xTorqueRB_.Data(), d_yTorqueRB_.Data(), d_zTorqueRB_.Data(),
		d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
		d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
		d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
		d_massInvRB_.Data(), d_stopTimeLeftRB_.Data(),
		d_thrustAxisRB_.Data(), d_targetVelRB_.Data(), rigidStepEndTime_,
		d_iBodyInv00RB_.Data(), d_iBodyInv01RB_.Data(), d_iBodyInv02RB_.Data(),
		d_iBodyInv10RB_.Data(), d_iBodyInv11RB_.Data(), d_iBodyInv12RB_.Data(),
		d_iBodyInv20RB_.Data(), d_iBodyInv21RB_.Data(), d_iBodyInv22RB_.Data(),
		timeStep, N_RB_, stream_,
		d_xVelPredRB_.Data(), d_yVelPredRB_.Data(), d_zVelPredRB_.Data(),
		d_xOmegaPredRB_.Data(), d_yOmegaPredRB_.Data(), d_zOmegaPredRB_.Data(),
		d_xAngMomPredRB_.Data(), d_yAngMomPredRB_.Data(), d_zAngMomPredRB_.Data());
}

void SimBackend_GPU::IntegrateRigidBodies(const float timeStep)
{
	GPU::Launch_IntegrateRigidBodies(
		d_xVelPredRB_.Data(), d_yVelPredRB_.Data(), d_zVelPredRB_.Data(),
		d_xOmegaPredRB_.Data(), d_yOmegaPredRB_.Data(), d_zOmegaPredRB_.Data(),
		d_xAngMomPredRB_.Data(), d_yAngMomPredRB_.Data(), d_zAngMomPredRB_.Data(),
		timeStep, N_RB_, stream_,
		d_xCMRB_.Data(), d_yCMRB_.Data(), d_zCMRB_.Data(),
		d_xVelRB_.Data(), d_yVelRB_.Data(), d_zVelRB_.Data(),
		d_xOmegaRB_.Data(), d_yOmegaRB_.Data(), d_zOmegaRB_.Data(),
		d_xAngMomRB_.Data(), d_yAngMomRB_.Data(), d_zAngMomRB_.Data(),
		d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
		d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
		d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
		d_stopTimeLeftRB_.Data());
}

GPU::RigidBoundaryContactNeighbors SimBackend_GPU::ViewRigidBoundaryContactNeighbors()
{
	auto& contactStorage = rigidBoundaryContactNeighbors_;
	GPU::RigidBoundaryContactNeighbors contactNeighbors;
	contactNeighbors.nbrCountRR = d_nbrCountRR_.Data();
	contactNeighbors.nbrChunkOffsetsRR = d_nbrChunkOffsetsRR_.Data();
	contactNeighbors.nbrChunkBaseIdxRR = d_nbrChunkBaseIdxRR_.Data();
	contactNeighbors.nbrChunkFormatRR = d_nbrChunkFormatRR_.Data();
	contactNeighbors.nbrListDelta16RR = d_nbrListDelta16RR_.Data();
	contactNeighbors.nbrListAbs32RR = d_nbrListAbs32RR_.Data();
	contactNeighbors.nbrCountRB = d_nbrCountRB_.Data();
	contactNeighbors.offsetsRB = contactStorage.offsetsRB.Data();
	contactNeighbors.localIdxsB = contactStorage.localIdxsB.Data();
	contactNeighbors.indicesRB = contactStorage.indicesRB.Data();
	contactNeighbors.offsetsBR = contactStorage.offsetsBR.Data();
	contactNeighbors.indicesBR = contactStorage.indicesBR.Data();
	return contactNeighbors;
}

bool SimBackend_GPU::PrepareRigidContacts(const SimParams& params)
{
	if (!std::isfinite(params.rigidContactDensityDevTarget) ||
		params.rigidContactDensityDevTarget <= 0.0f)
	{
		throw std::runtime_error("Invalid GPU rigid contact solver tolerance.");
	}
	rigidContactReport_ = {};
	hasRigidContacts_ = N_totalRB_ > 0 || N_totalRR_ > 0;
	// interlinked coupling moves the rigid bodies by their pressure loads even without contacts
	if (!hasRigidContacts_ && params.rigidCouplingMode != Base::RigidCouplingMode::Interlinked) { return false; }

	const auto reserve = [](auto& buffer, const uint64_t N) { if (buffer.Size() < N) { buffer.Resize(N); } };
	auto& contactStorage = rigidBoundaryContactNeighbors_;
	uint32_t N_contactB = 0;
	if (N_totalRB_ > 0)
	{
		reserve(contactStorage.countsB, N_B_);
		reserve(contactStorage.contactIdxsB, N_B_);
		N_contactB = GPU::Launch_CountRigidBoundaryNeighbors(
			d_nbrCountRB_.Data(), d_nbrChunkOffsetsRB_.Data(), d_nbrChunkBaseIdxRB_.Data(), d_nbrChunkFormatRB_.Data(),
			d_nbrListDelta16RB_.Data(), d_nbrListAbs32RB_.Data(),
			N_R_, N_B_, stream_,
			contactStorage.countsB.Data(), contactStorage.contactIdxsB.Data());
	}
	contactStorage.N_contactB = N_contactB;
	reserve(contactStorage.localIdxsB, N_contactB);
	reserve(contactStorage.offsetsRB, N_R_);
	reserve(contactStorage.indicesRB, N_totalRB_);
	reserve(contactStorage.offsetsBR, static_cast<uint64_t>(N_contactB) + 1);
	reserve(contactStorage.indicesBR, N_totalRB_);
	reserve(contactStorage.sortKeysBR, N_totalRB_);
	GPU::Launch_BuildRigidBoundaryNeighbors(
		d_nbrCountRB_.Data(), d_nbrChunkOffsetsRB_.Data(), d_nbrChunkBaseIdxRB_.Data(), d_nbrChunkFormatRB_.Data(),
		d_nbrListDelta16RB_.Data(), d_nbrListAbs32RB_.Data(),
		contactStorage.countsB.Data(), contactStorage.contactIdxsB.Data(),
		N_R_, N_B_, N_contactB, N_totalRB_, stream_,
		contactStorage.offsetsRB.Data(), contactStorage.localIdxsB.Data(), contactStorage.indicesRB.Data(),
		contactStorage.offsetsBR.Data(), contactStorage.indicesBR.Data(),
		contactStorage.sortKeysBR.Data());
	reserve(d_densityContactB_, N_contactB);
	reserve(d_diagElemContactB_, N_contactB);
	reserve(d_pressureContactB_, N_contactB);
	reserve(d_sourceTermContactB_, N_contactB);
	reserve(d_densityErrorContactB_, N_contactB);
	reserve(d_jacobiOmegaContactB_, N_contactB);

	const GPU::RigidBoundaryContactNeighbors contactNeighbors = ViewRigidBoundaryContactNeighbors();
	const SolverConstants constants = BuildSolverConstants(params.particleSizeF, params.restDensity);

	// resize contact work and prepare fixed geometry
	reserve(d_xPosRelWorldR_, N_R_);
	reserve(d_yPosRelWorldR_, N_R_);
	reserve(d_zPosRelWorldR_, N_R_);
	reserve(d_xVelContactR_, N_R_);
	reserve(d_yVelContactR_, N_R_);
	reserve(d_zVelContactR_, N_R_);
	reserve(d_xForceContactR_, N_R_);
	reserve(d_yForceContactR_, N_R_);
	reserve(d_zForceContactR_, N_R_);
	reserve(d_densityContactR_, N_R_);
	reserve(d_diagElemContactR_, N_R_);
	reserve(d_pressureContactR_, N_R_);
	reserve(d_sourceTermContactR_, N_R_);
	reserve(d_densityErrorContactR_, N_R_);
	reserve(d_jacobiOmegaContactR_, N_R_);
	reserve(d_iWorldInv00RB_, N_RB_);
	reserve(d_iWorldInv01RB_, N_RB_);
	reserve(d_iWorldInv02RB_, N_RB_);
	reserve(d_iWorldInv10RB_, N_RB_);
	reserve(d_iWorldInv11RB_, N_RB_);
	reserve(d_iWorldInv12RB_, N_RB_);
	reserve(d_iWorldInv20RB_, N_RB_);
	reserve(d_iWorldInv21RB_, N_RB_);
	reserve(d_iWorldInv22RB_, N_RB_);
	reserve(d_xForceContactRB_, N_RB_);
	reserve(d_yForceContactRB_, N_RB_);
	reserve(d_zForceContactRB_, N_RB_);
	reserve(d_xTorqueContactRB_, N_RB_);
	reserve(d_yTorqueContactRB_, N_RB_);
	reserve(d_zTorqueContactRB_, N_RB_);
	if (params.rigidCouplingMode == Base::RigidCouplingMode::Interlinked)
	{
		reserve(d_xAccPressR_, N_R_);
		reserve(d_yAccPressR_, N_R_);
		reserve(d_zAccPressR_, N_R_);
	}
	reserve(d_N_contactsR_ByBody_, N_RB_);
	reserve(d_N_contactsB_ByBody_, N_RB_);
	EnsureRigidReducePartialsCapacity(N_R_);
	reserve(d_N_rigidContacts_, 1);
	reserve(d_rigidContactDensityErrorPartials_, GPU::RigidContactDensityErrorPartialCount(N_R_, N_contactB));
	reserve(d_rigidContactDensityErrorSum_, 1);
	reserve(d_rigidContactErrorFlags_, 1);
	GPU::MemsetZero(d_rigidContactErrorFlags_.Data(), 1, stream_);

	GPU::Launch_RigidContactGeometry(
		d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
		d_bodyIdR_.Data(),
		d_massInvRB_.Data(),
		d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
		d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
		d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
		d_iBodyInv00RB_.Data(), d_iBodyInv01RB_.Data(), d_iBodyInv02RB_.Data(),
		d_iBodyInv10RB_.Data(), d_iBodyInv11RB_.Data(), d_iBodyInv12RB_.Data(),
		d_iBodyInv20RB_.Data(), d_iBodyInv21RB_.Data(), d_iBodyInv22RB_.Data(),
		N_R_,
		N_RB_,
		stream_,
		d_xPosRelWorldR_.Data(), d_yPosRelWorldR_.Data(), d_zPosRelWorldR_.Data(),
		d_iWorldInv00RB_.Data(), d_iWorldInv01RB_.Data(), d_iWorldInv02RB_.Data(),
		d_iWorldInv10RB_.Data(), d_iWorldInv11RB_.Data(), d_iWorldInv12RB_.Data(),
		d_iWorldInv20RB_.Data(), d_iWorldInv21RB_.Data(), d_iWorldInv22RB_.Data());
	if (!hasRigidContacts_) { return false; }

	GPU::Launch_RigidContactDensityAndDiagonal(
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
		d_volR_.Data(), d_volB_.Data(),
		d_xPosRelWorldR_.Data(), d_yPosRelWorldR_.Data(), d_zPosRelWorldR_.Data(),
		d_bodyIdR_.Data(),
		d_massInvRB_.Data(),
		d_iWorldInv00RB_.Data(), d_iWorldInv01RB_.Data(), d_iWorldInv02RB_.Data(),
		d_iWorldInv10RB_.Data(), d_iWorldInv11RB_.Data(), d_iWorldInv12RB_.Data(),
		d_iWorldInv20RB_.Data(), d_iWorldInv21RB_.Data(), d_iWorldInv22RB_.Data(),
		contactNeighbors,
		constants.sizeInvF, params.kernelRadiusSqu, constants.cubicSplineAlpha,
		params.timeStep,
		N_R_,
		N_contactB,
		stream_,
		d_densityContactR_.Data(), d_densityContactB_.Data(),
		d_diagElemContactR_.Data(), d_diagElemContactB_.Data(),
		d_pressureContactR_.Data(), d_pressureContactB_.Data(),
		d_sourceTermContactR_.Data(), d_sourceTermContactB_.Data(),
		d_jacobiOmegaContactR_.Data(), d_jacobiOmegaContactB_.Data(),
		d_rigidContactErrorFlags_.Data());
	GPU::Launch_RigidContactRelaxation(
		d_bodyIdR_.Data(), d_massInvRB_.Data(),
		contactStorage.offsetsBR.Data(), contactStorage.indicesBR.Data(),
		d_diagElemContactB_.Data(),
		N_R_,
		N_RB_,
		N_contactB,
		stream_,
		d_jacobiOmegaContactR_.Data(), d_jacobiOmegaContactB_.Data(),
		d_N_contactsR_ByBody_.Data(), d_N_contactsB_ByBody_.Data(), d_N_rigidContacts_.Data());

	// source motion includes the current body loads, but no contact loads
	PredictRigidBodies(params.timeStep);
	PredictRigidParticleVelocities();
	ComputeRigidContactDensityError(params, true);
	d_sourceTermContactR_.Swap(d_densityErrorContactR_);
	d_sourceTermContactB_.Swap(d_densityErrorContactB_);
	return true;
}

void SimBackend_GPU::SolveRigidContacts(const SimParams& params)
{
	if (params.rigidContactMaxSolverIters == 0)
	{
		throw std::runtime_error("Invalid GPU rigid contact solver iteration limit.");
	}
	const bool previouslyConverged = rigidContactReport_.converged;
	if (!PrepareRigidContacts(params)) { return; }

	while (true)
	{
		IterateRigidContacts(params, false);
		QueueRigidContactReportReadback();
		GPU::StreamSync(stream_);
		ReadRigidContactReport(params);
		if (rigidContactReport_.converged || rigidContactReport_.N_solverIters == params.rigidContactMaxSolverIters) { break; }
		UpdateRigidContactPressures();
	}
	FinishRigidContacts(params, previouslyConverged);
}

void SimBackend_GPU::IterateRigidContacts(const SimParams& params, const bool interlinked)
{
	ComputeRigidContactLoads(params, interlinked);

	// the pressure loads change the predicted rigid particle velocities by their pressure accelerations over the step
	if (interlinked)
	{
		GPU::Launch_RigidParticlePressureAccelerations(
			d_xVelContactR_.Data(), d_yVelContactR_.Data(), d_zVelContactR_.Data(),
			1.0f / params.timeStep,
			N_R_,
			stream_,
			d_xAccPressR_.Data(), d_yAccPressR_.Data(), d_zAccPressR_.Data());
	}

	if (!hasRigidContacts_) { return; }
	ComputeRigidContactDensityError(params, false);
}

void SimBackend_GPU::UpdateRigidContactPressures()
{
	if (!hasRigidContacts_) { return; }

	GPU::Launch_RigidContactPressureRelaxedJacobi(
		d_densityErrorContactR_.Data(),
		d_diagElemContactR_.Data(),
		d_jacobiOmegaContactR_.Data(),
		N_R_,
		stream_,
		d_pressureContactR_.Data(),
		d_rigidContactErrorFlags_.Data());
	GPU::Launch_RigidContactPressureRelaxedJacobi(
		d_densityErrorContactB_.Data(),
		d_diagElemContactB_.Data(),
		d_jacobiOmegaContactB_.Data(),
		rigidBoundaryContactNeighbors_.N_contactB,
		stream_,
		d_pressureContactB_.Data(),
		d_rigidContactErrorFlags_.Data());
	rigidContactReport_.N_solverIters++;
}

void SimBackend_GPU::FinishRigidContacts(const SimParams& params, const bool previouslyConverged)
{
	if (!hasRigidContacts_) { return; }

	// interlinked contact loads still hold fluid pressure forces of older contact pressures, friction needs the final ones
	if (params.rigidCouplingMode == Base::RigidCouplingMode::Interlinked)
	{
		ComputeRigidContactLoads(params, false);
		PredictRigidBodies(params.timeStep);
		PredictRigidParticleVelocities();
	}

	const GPU::RigidBoundaryContactNeighbors contactNeighbors = ViewRigidBoundaryContactNeighbors();
	const SolverConstants constants = BuildSolverConstants(params.particleSizeF, params.restDensity);

	// add the friction forces of the final contact pressures to the contact loads
	if (params.rigidContactFriction > 0.0f)
	{
		GPU::Launch_RigidContactFrictionForces(
			d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
			d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
			d_volR_.Data(), d_volB_.Data(),
			d_densityContactR_.Data(), d_densityContactB_.Data(),
			d_pressureContactR_.Data(), d_pressureContactB_.Data(),
			d_xVelPredR_.Data(), d_yVelPredR_.Data(), d_zVelPredR_.Data(),
			d_xVelContactR_.Data(), d_yVelContactR_.Data(), d_zVelContactR_.Data(),
			d_xPosRelWorldR_.Data(), d_yPosRelWorldR_.Data(), d_zPosRelWorldR_.Data(),
			d_bodyIdR_.Data(),
			d_massInvRB_.Data(),
			d_iWorldInv00RB_.Data(), d_iWorldInv01RB_.Data(), d_iWorldInv02RB_.Data(),
			d_iWorldInv10RB_.Data(), d_iWorldInv11RB_.Data(), d_iWorldInv12RB_.Data(),
			d_iWorldInv20RB_.Data(), d_iWorldInv21RB_.Data(), d_iWorldInv22RB_.Data(),
			d_jacobiOmegaContactR_.Data(),
			contactNeighbors,
			constants.sizeInvF, params.kernelRadiusSqu, constants.cubicSplineAlpha,
			params.rigidContactFriction,
			params.timeStep,
			N_R_,
			stream_,
			d_xForceContactR_.Data(), d_yForceContactR_.Data(), d_zForceContactR_.Data());
		GPU::Launch_ReduceRigidParticleForces(
			d_particleOffsetsR_ByBody_.Data(),
			d_particleLocalIdxsR_ByBody_.Data(),
			d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
			d_xForceContactR_.Data(), d_yForceContactR_.Data(), d_zForceContactR_.Data(),
			d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
			d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
			d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
			N_RB_, N_R_, stream_,
			d_rigidReducePartials_.Data(),
			d_xForceContactRB_.Data(), d_yForceContactRB_.Data(), d_zForceContactRB_.Data(),
			d_xTorqueContactRB_.Data(), d_yTorqueContactRB_.Data(), d_zTorqueContactRB_.Data());
	}

	// add the final contact loads once
	GPU::Launch_AddRigidContactLoads(
		d_xForceContactRB_.Data(), d_yForceContactRB_.Data(), d_zForceContactRB_.Data(),
		d_xTorqueContactRB_.Data(), d_yTorqueContactRB_.Data(), d_zTorqueContactRB_.Data(),
		N_RB_,
		stream_,
		d_xForceRB_.Data(), d_yForceRB_.Data(), d_zForceRB_.Data(),
		d_xTorqueRB_.Data(), d_yTorqueRB_.Data(), d_zTorqueRB_.Data());
	if (!rigidContactReport_.converged && previouslyConverged)
	{
		SPDLOG_WARN("GPU rigid contact solver reached {} iterations with density error {} (target {}).",
			rigidContactReport_.N_solverIters, rigidContactReport_.avgDensityError, params.rigidContactDensityDevTarget);
	}
}

void SimBackend_GPU::ComputeRigidContactLoads(const SimParams& params, const bool addFluidPressureForces)
{
	const GPU::RigidBoundaryContactNeighbors contactNeighbors = ViewRigidBoundaryContactNeighbors();
	const SolverConstants constants = BuildSolverConstants(params.particleSizeF, params.restDensity);

	if (hasRigidContacts_)
	{
		GPU::Launch_RigidContactPressureForces(
			d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
			d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
			d_volR_.Data(), d_volB_.Data(),
			d_densityContactR_.Data(), d_densityContactB_.Data(),
			d_pressureContactR_.Data(), d_pressureContactB_.Data(),
			contactNeighbors,
			constants.sizeInvF, params.kernelRadiusSqu, constants.cubicSplineAlpha,
			N_R_,
			stream_,
			d_xForceContactR_.Data(), d_yForceContactR_.Data(), d_zForceContactR_.Data());
	}
	else
	{
		GPU::MemsetZero(d_xForceContactR_.Data(), N_R_, stream_);
		GPU::MemsetZero(d_yForceContactR_.Data(), N_R_, stream_);
		GPU::MemsetZero(d_zForceContactR_.Data(), N_R_, stream_);
	}

	// interlinked coupling also loads the rigid bodies with the fluid pressure forces of the current fluid pressures
	if (addFluidPressureForces)
	{
		GPU::Launch_AccumulateRigidParticlePressureForces(
			d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
			d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
			d_pressureF_.Data(),
			d_psiR_.Data(),
			d_nbrCountRF_.Data(), d_nbrChunkOffsetsRF_.Data(), d_nbrChunkBaseIdxRF_.Data(), d_nbrChunkFormatRF_.Data(),
			d_nbrListDelta16RF_.Data(), d_nbrListAbs32RF_.Data(),
			constants.sizeInvF, params.kernelRadiusSqu, constants.cubicSplineAlpha,
			params.restDensity, params.massF, params.pressGamma, N_R_, stream_,
			d_xForceContactR_.Data(), d_yForceContactR_.Data(), d_zForceContactR_.Data());
	}

	GPU::MemsetZero(d_xForceContactRB_.Data(), N_RB_, stream_);
	GPU::MemsetZero(d_yForceContactRB_.Data(), N_RB_, stream_);
	GPU::MemsetZero(d_zForceContactRB_.Data(), N_RB_, stream_);
	GPU::MemsetZero(d_xTorqueContactRB_.Data(), N_RB_, stream_);
	GPU::MemsetZero(d_yTorqueContactRB_.Data(), N_RB_, stream_);
	GPU::MemsetZero(d_zTorqueContactRB_.Data(), N_RB_, stream_);
	GPU::Launch_ReduceRigidParticleForces(
		d_particleOffsetsR_ByBody_.Data(),
		d_particleLocalIdxsR_ByBody_.Data(),
		d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
		d_xForceContactR_.Data(), d_yForceContactR_.Data(), d_zForceContactR_.Data(),
		d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
		d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
		d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
		N_RB_, N_R_, stream_,
		d_rigidReducePartials_.Data(),
		d_xForceContactRB_.Data(), d_yForceContactRB_.Data(), d_zForceContactRB_.Data(),
		d_xTorqueContactRB_.Data(), d_yTorqueContactRB_.Data(), d_zTorqueContactRB_.Data());
	GPU::Launch_RigidContactParticleVelocities(
		d_xPosRelWorldR_.Data(), d_yPosRelWorldR_.Data(), d_zPosRelWorldR_.Data(),
		d_bodyIdR_.Data(),
		d_massInvRB_.Data(),
		d_iWorldInv00RB_.Data(), d_iWorldInv01RB_.Data(), d_iWorldInv02RB_.Data(),
		d_iWorldInv10RB_.Data(), d_iWorldInv11RB_.Data(), d_iWorldInv12RB_.Data(),
		d_iWorldInv20RB_.Data(), d_iWorldInv21RB_.Data(), d_iWorldInv22RB_.Data(),
		d_xForceContactRB_.Data(), d_yForceContactRB_.Data(), d_zForceContactRB_.Data(),
		d_xTorqueContactRB_.Data(), d_yTorqueContactRB_.Data(), d_zTorqueContactRB_.Data(),
		params.timeStep,
		N_R_,
		stream_,
		d_xVelContactR_.Data(), d_yVelContactR_.Data(), d_zVelContactR_.Data());
}

void SimBackend_GPU::ComputeRigidContactDensityError(const SimParams& params, const bool predicted)
{
	const GPU::RigidBoundaryContactNeighbors contactNeighbors = ViewRigidBoundaryContactNeighbors();
	const SolverConstants constants = BuildSolverConstants(params.particleSizeF, params.restDensity);
	GPU::Launch_RigidContactDensityError(
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
		d_volR_.Data(), d_volB_.Data(),
		predicted ? d_xVelPredR_.Data() : d_xVelContactR_.Data(),
		predicted ? d_yVelPredR_.Data() : d_yVelContactR_.Data(),
		predicted ? d_zVelPredR_.Data() : d_zVelContactR_.Data(),
		d_sourceTermContactR_.Data(), d_sourceTermContactB_.Data(),
		d_pressureContactR_.Data(), d_pressureContactB_.Data(),
		d_diagElemContactR_.Data(), d_diagElemContactB_.Data(),
		contactNeighbors,
		constants.sizeInvF, params.kernelRadiusSqu, constants.cubicSplineAlpha,
		params.timeStep,
		N_R_,
		rigidBoundaryContactNeighbors_.N_contactB,
		stream_,
		d_densityErrorContactR_.Data(), d_densityErrorContactB_.Data(),
		d_rigidContactDensityErrorPartials_.Data(),
		d_rigidContactDensityErrorSum_.Data(),
		d_rigidContactErrorFlags_.Data());
}

void SimBackend_GPU::QueueRigidContactReportReadback()
{
	GPU::Copy_DeviceToHost(&h_rigidContactReadback_->errorSum, d_rigidContactDensityErrorSum_.Data(), 1, stream_);
	GPU::Copy_DeviceToHost(&h_rigidContactReadback_->N_contacts, d_N_rigidContacts_.Data(), 1, stream_);
	GPU::Copy_DeviceToHost(&h_rigidContactReadback_->errorFlags, d_rigidContactErrorFlags_.Data(), 1, stream_);
}

void SimBackend_GPU::ReadRigidContactReport(const SimParams& params)
{
	const RigidContactReadback& readback = *h_rigidContactReadback_;
	if (readback.errorFlags & GPU::RigidContactError_InvalidDiagonal)
	{
		throw std::runtime_error("Invalid GPU rigid contact diagonal.");
	}
	if (readback.errorFlags & GPU::RigidContactError_TooManyBodies)
	{
		throw std::runtime_error("GPU rigid contact particle touches more rigid bodies than supported.");
	}
	if (readback.errorFlags & GPU::RigidContactError_NonFiniteDensityError)
	{
		throw std::runtime_error("Non-finite GPU rigid contact density error.");
	}
	if (readback.errorFlags & GPU::RigidContactError_NonFinitePressure)
	{
		throw std::runtime_error("Non-finite GPU rigid contact pressure.");
	}

	rigidContactReport_.avgDensityError = readback.N_contacts > 0
		? static_cast<float>(readback.errorSum / readback.N_contacts) : 0.0f;
	rigidContactReport_.converged = rigidContactReport_.avgDensityError <= params.rigidContactDensityDevTarget;
}

void SimBackend_GPU::ExecuteNeighborSearch(const SimParams& params, bool bench)
{
	if (N_F_ == 0 && N_R_ == 0)
	{
		N_totalFF_ = N_totalFB_ = N_totalFR_ = N_totalRF_ = N_totalRB_ = N_totalRR_ = 0;
		N_packedFF_ = N_packedFB_ = N_packedFR_ = N_packedRF_ = N_packedRB_ = N_packedRR_ = 0;
		N_delta16FF_ = N_delta16FB_ = N_delta16FR_ = N_delta16RF_ = N_delta16RB_ = N_delta16RR_ = 0;
		N_abs32FF_ = N_abs32FB_ = N_abs32FR_ = N_abs32RF_ = N_abs32RB_ = N_abs32RR_ = 0;
		return;
	}

	GPU::ReloadConstants(params, stream_);
	UpdateRigidParticles();

	if (bench)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::ParticleData_Reordering);
	}
	neighborSearch_->DataReOrder(params);
	ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(
		params.distHaloMode == Base::DistHaloMode::DoubleHalo);
	if (bench)
	{
		GPU::StreamSync(stream_);
		benchmarksTracker_.StopBench(Bench::BenchOp::ParticleData_Reordering);
	}
	if (useDistributedParticleLayout_) { ReserveFluidParticleFieldsForRedistribution(); }

	if (bench)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Construction);
	}
	neighborSearch_->Construct(params);
	if (bench)
	{
		GPU::StreamSync(stream_);
		benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Construction);
	}

	if (bench)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Query);
	}
	neighborSearch_->Query_Count(params);
	FinalizeNeighborLists_Count();
	neighborSearch_->Query_Fill(params);
	GPU::StreamSync(stream_);
	if (bench)
	{
		benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Query);
	}
}

void SimBackend_GPU::ExecuteFullSimStep(const SimParams& params, uint32_t N_steps)
{
	// distributed steps compute the owned particles and synchronize their halo copies with the owning ranks
	// (every rank joins the halo exchanges, even without fluid particles)
	const bool distributedStep = distributedFluidSolverSync_ != nullptr;
	if (N_F_ == 0 && N_RB_ == 0 && !distributedStep) // empty serial sim
	{
		simStep_ += N_steps;
		simTime_ += N_steps * params.timeStep;

		return;
	}

	rigidStepEndTime_ = static_cast<float>(simTime_ + params.timeStep);

	// distributed steps run on the step work configured after the latest particle redistribution
	if (distributedStep && !useDistributedStepWork_)
	{
		throw std::runtime_error("GPU distributed steps require configured step work after particle redistribution.");
	}
	if (distributedStep && params.rigidCouplingMode == Base::RigidCouplingMode::Interlinked && N_RB_ > 0)
	{
		throw std::runtime_error("GPU distributed steps currently require 'Sequential' rigid coupling.");
	}
	if (!distributedStep && params.rigidContactDiagonal != Base::RigidContactDiagonal::Full)
	{
		// TODO: update this when the other diagonal is implemented
		throw std::runtime_error("GPU rigid solving currently requires the 'Full' contact diagonal.");
	}

	const SolverConstants solverConstants = BuildSolverConstants(params.particleSizeF, params.restDensity);
	const bool computeFirstHaloLayerPressAcc =
		distributedStep && params.distHaloMode == Base::DistHaloMode::DoubleHalo;
	const uint32_t N_workF = distributedStep ? N_ownedF_ : N_F_;
	const uint32_t N_workR = distributedStep ? N_ownedR_ : N_R_;
	// distributed body gravity is added once, where the reduced body forces are integrated, thrust included
	const glm::vec3 gravityRB = distributedStep ? glm::vec3{ 0.0f } : params.gravity;
	const bool addThrustRB = !distributedStep;

	for (uint64_t step = 0; step < N_steps; step++)
	{
		N_stageBenchEvents_ = 0;

		GPU::ReloadConstants(params, stream_);

		if (N_RB_ > 0)
		{
			BeginStageBench(Bench::BenchOp::Rigid_StateUpdate);
			UpdateRigidParticles();
			EndStageBench(Bench::BenchOp::Rigid_StateUpdate);
		}

		if (N_F_ > 0 || N_B_ > 0 || (!distributedStep && N_R_ > 0))
		{
			// --- [ particle data re-ordering ] -------------------------------------------------------

			BeginStageBench(Bench::BenchOp::ParticleData_Reordering);
			neighborSearch_->DataReOrder_SolverStep(params);
			// update the synchronization plan for the reordered storage
			ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(computeFirstHaloLayerPressAcc);
			EndStageBench(Bench::BenchOp::ParticleData_Reordering);

			// --- [ neighbor search ] ------------------------------------------------------------------

			BeginStageBench(Bench::BenchOp::Neighbors_Construction);
			neighborSearch_->Construct(params);
			EndStageBench(Bench::BenchOp::Neighbors_Construction);

			BeginStageBench(Bench::BenchOp::Neighbors_Query);
			neighborSearch_->Query_Count(params);
			FinalizeNeighborLists_Count();
			neighborSearch_->Query_Fill(params);
			EndStageBench(Bench::BenchOp::Neighbors_Query);
		}
		else
		{
			// distributed rank without fluid and boundary particles, its rigid particles have no neighbors
			N_totalFF_ = N_totalFB_ = N_totalFR_ = N_totalRF_ = N_totalRB_ = N_totalRR_ = 0;
			N_packedFF_ = N_packedFB_ = N_packedFR_ = N_packedRF_ = N_packedRB_ = N_packedRR_ = 0;
			N_delta16FF_ = N_delta16FB_ = N_delta16FR_ = N_delta16RF_ = N_delta16RB_ = N_delta16RR_ = 0;
			N_abs32FF_ = N_abs32FB_ = N_abs32FR_ = N_abs32RF_ = N_abs32RB_ = N_abs32RR_ = 0;
			GPU::MemsetZero(d_nbrCountRF_.Data(), N_R_, stream_);
			GPU::MemsetZero(d_nbrCountRB_.Data(), N_R_, stream_);
			GPU::MemsetZero(d_nbrCountRR_.Data(), N_R_, stream_);
		}

		// distributed steps compute the outer chunks before each halo exchange and the inner chunks during it
		// (serial steps pass no chunk list, inner kernels are timed on the device and taken out of the exchange time)
		const uint32_t* const outerChunkIdxs = distributedStep ? d_outerFluidChunkIdxs_.Data() : nullptr;
		const uint32_t N_outerChunks = distributedStep ? N_outerFluidChunks_ : 0u;
		const uint32_t* const innerChunkIdxs = d_innerFluidChunkIdxs_.Data();
		const uint32_t N_innerChunks = N_innerFluidChunks_;

		// --- [ density computations ] -----------------------------------------------------------------

		BeginStageBench(Bench::BenchOp::Density_Computation);
		const auto computeDensity = [&](const uint32_t* const chunkIdxs, const uint32_t N_chunkIdxs)
		{
			GPU::Launch_Density(
				d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
				d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
				d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
				d_psiB_.Data(), d_psiR_.Data(),
				d_nbrCountFF_.Data(), d_nbrCountFB_.Data(), d_nbrCountFR_.Data(),
				d_nbrChunkOffsetsFF_.Data(), d_nbrChunkOffsetsFB_.Data(), d_nbrChunkOffsetsFR_.Data(),
				d_nbrChunkBaseIdxFF_.Data(), d_nbrChunkBaseIdxFB_.Data(), d_nbrChunkBaseIdxFR_.Data(),
				d_nbrChunkBaseIdx2FF_.Data(),
				d_nbrChunkFormatFF_.Data(), d_nbrChunkFormatFB_.Data(), d_nbrChunkFormatFR_.Data(),
				d_nbrListDelta16FF_.Data(), d_nbrListDelta16FB_.Data(), d_nbrListDelta16FR_.Data(),
				d_nbrListAbs32FF_.Data(), d_nbrListAbs32FB_.Data(), d_nbrListAbs32FR_.Data(),
				N_workF, N_B_, N_R_,
				chunkIdxs, N_chunkIdxs, stream_,
				d_densityF_.Data());
		};
		computeDensity(outerChunkIdxs, N_outerChunks);
		EndStageBench(Bench::BenchOp::Density_Computation);

		if (distributedStep)
		{
			BeginFluidFieldSync(
				{ d_densityF_.Data(), nullptr, nullptr }, 1,
				Base::DistHaloMode::SingleHalo,
				Sim::FluidSolverSyncPhase::Density);
			computeDensity(innerChunkIdxs, N_innerChunks);
			EndFluidFieldSync(Bench::BenchOp::Density_Computation);
		}

		// --- [ non-pressure accelerations ] -----------------------------------------------------------

		if (N_RB_ > 0)
		{
			BeginStageBench(Bench::BenchOp::Rigid_ForceAccumulation);
			GPU::Launch_ClearRigidForcesAndAddGravity(
				d_massRB_.Data(), d_massInvRB_.Data(),
				gravityRB.x, gravityRB.y, gravityRB.z,
				d_xVelRB_.Data(), d_yVelRB_.Data(), d_zVelRB_.Data(),
				d_thrustAxisRB_.Data(), d_targetVelRB_.Data(), d_maxThrustAccelRB_.Data(),
				addThrustRB, params.timeStep,
				N_RB_, stream_,
				d_xForceRB_.Data(), d_yForceRB_.Data(), d_zForceRB_.Data(),
				d_xTorqueRB_.Data(), d_yTorqueRB_.Data(), d_zTorqueRB_.Data());
			EndStageBench(Bench::BenchOp::Rigid_ForceAccumulation);
		}

		BeginStageBench(Bench::BenchOp::NonPressure_Acceleration);
		const auto computeNonPressureAcceleration = [&](const uint32_t* const chunkIdxs, const uint32_t N_chunkIdxs)
		{
			GPU::Launch_NonPressureAcceleration(
				d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
				d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
				d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
				d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
				d_xVelR_.Data(), d_yVelR_.Data(), d_zVelR_.Data(),
				d_densityF_.Data(),
				d_volB_.Data(), d_volR_.Data(),
				d_nbrCountFF_.Data(), d_nbrCountFB_.Data(), d_nbrCountFR_.Data(),
				d_nbrChunkOffsetsFF_.Data(), d_nbrChunkOffsetsFB_.Data(), d_nbrChunkOffsetsFR_.Data(),
				d_nbrChunkBaseIdxFF_.Data(), d_nbrChunkBaseIdxFB_.Data(), d_nbrChunkBaseIdxFR_.Data(),
				d_nbrChunkBaseIdx2FF_.Data(),
				d_nbrChunkFormatFF_.Data(), d_nbrChunkFormatFB_.Data(), d_nbrChunkFormatFR_.Data(),
				d_nbrListDelta16FF_.Data(), d_nbrListDelta16FB_.Data(), d_nbrListDelta16FR_.Data(),
				d_nbrListAbs32FF_.Data(), d_nbrListAbs32FB_.Data(), d_nbrListAbs32FR_.Data(),
				N_workF, N_B_, N_R_,
				chunkIdxs, N_chunkIdxs, stream_,
				d_xVelPredF_.Data(), d_yVelPredF_.Data(), d_zVelPredF_.Data());
		};
		computeNonPressureAcceleration(outerChunkIdxs, N_outerChunks);
		EndStageBench(Bench::BenchOp::NonPressure_Acceleration);

		if (distributedStep)
		{
			BeginFluidFieldSync(
				{ d_xVelPredF_.Data(), d_yVelPredF_.Data(), d_zVelPredF_.Data() }, 3,
				Base::DistHaloMode::SingleHalo,
				Sim::FluidSolverSyncPhase::PredictedVelocity);
			computeNonPressureAcceleration(innerChunkIdxs, N_innerChunks);
			EndFluidFieldSync(Bench::BenchOp::NonPressure_Acceleration);
		}

		if (N_RB_ > 0)
		{
			BeginStageBench(Bench::BenchOp::Rigid_ForceAccumulation);
			GPU::Launch_AccumulateRigidParticleNonPressureForces(
				d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
				d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
				d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
				d_xVelR_.Data(), d_yVelR_.Data(), d_zVelR_.Data(),
				d_volR_.Data(),
				d_nbrCountRF_.Data(), d_nbrChunkOffsetsRF_.Data(), d_nbrChunkBaseIdxRF_.Data(), d_nbrChunkFormatRF_.Data(),
				d_nbrListDelta16RF_.Data(), d_nbrListAbs32RF_.Data(),
				solverConstants.sizeInvF, solverConstants.sizeSquF,
				params.kernelRadiusSqu, solverConstants.cubicSplineAlpha,
				params.massF, params.viscosityB, N_workR, stream_,
				d_xForceR_.Data(), d_yForceR_.Data(), d_zForceR_.Data());

			// reduce rigid particle forces into body force and torque, and predict rigid body states
			if (!distributedStep)
			{
				EnsureRigidReducePartialsCapacity(N_R_);
				GPU::Launch_ReduceRigidParticleForces(
					d_particleOffsetsR_ByBody_.Data(),
					d_particleLocalIdxsR_ByBody_.Data(),
					d_xPosRelR_.Data(),
					d_yPosRelR_.Data(),
					d_zPosRelR_.Data(),
					d_xForceR_.Data(),
					d_yForceR_.Data(),
					d_zForceR_.Data(),
					d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
					d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
					d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
					N_RB_, N_R_, stream_,
					d_rigidReducePartials_.Data(),
					d_xForceRB_.Data(), d_yForceRB_.Data(), d_zForceRB_.Data(),
					d_xTorqueRB_.Data(), d_yTorqueRB_.Data(), d_zTorqueRB_.Data());
				PredictRigidBodies(params.timeStep);
				PredictRigidParticleVelocities();
			}
			EndStageBench(Bench::BenchOp::Rigid_ForceAccumulation);
		}

		// --- [ source-term (density invariance) and diagonal elements ] -------------------------------

		// serial steps use the predicted rigid particle velocities, distributed steps the current ones
		const bool predictedVelR = !distributedStep && N_RB_ > 0;
		const float* const xVelSourceR = predictedVelR ? d_xVelPredR_.Data() : d_xVelR_.Data();
		const float* const yVelSourceR = predictedVelR ? d_yVelPredR_.Data() : d_yVelR_.Data();
		const float* const zVelSourceR = predictedVelR ? d_zVelPredR_.Data() : d_zVelR_.Data();

		BeginStageBench(Bench::BenchOp::Pressure_SourceAndDiagonal);
		const auto computeSourceAndDiagonal = [&](const uint32_t* const chunkIdxs, const uint32_t N_chunkIdxs)
		{
			GPU::Launch_SourceTermAndDiagonalElementAndPressureJacobiInit(
				d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
				d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
				d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
				d_xVelPredF_.Data(), d_yVelPredF_.Data(), d_zVelPredF_.Data(),
				xVelSourceR, yVelSourceR, zVelSourceR,
				d_densityF_.Data(),
				d_psiB_.Data(), d_psiR_.Data(),
				d_nbrCountFF_.Data(), d_nbrCountFB_.Data(), d_nbrCountFR_.Data(),
				d_nbrChunkOffsetsFF_.Data(), d_nbrChunkOffsetsFB_.Data(), d_nbrChunkOffsetsFR_.Data(),
				d_nbrChunkBaseIdxFF_.Data(), d_nbrChunkBaseIdxFB_.Data(), d_nbrChunkBaseIdxFR_.Data(),
				d_nbrChunkBaseIdx2FF_.Data(),
				d_nbrChunkFormatFF_.Data(), d_nbrChunkFormatFB_.Data(), d_nbrChunkFormatFR_.Data(),
				d_nbrListDelta16FF_.Data(), d_nbrListDelta16FB_.Data(), d_nbrListDelta16FR_.Data(),
				d_nbrListAbs32FF_.Data(), d_nbrListAbs32FB_.Data(), d_nbrListAbs32FR_.Data(),
				N_workF, N_B_, N_R_,
				chunkIdxs, N_chunkIdxs, stream_,
				d_sourceTermF_.Data(), d_diagElemF_.Data(), d_pressureF_.Data());
		};
		computeSourceAndDiagonal(outerChunkIdxs, N_outerChunks);
		EndStageBench(Bench::BenchOp::Pressure_SourceAndDiagonal);

		if (distributedStep)
		{
			BeginFluidFieldSync(
				{ d_pressureF_.Data(), nullptr, nullptr }, 1, params.distHaloMode,
				Sim::FluidSolverSyncPhase::InitialPressure);
			computeSourceAndDiagonal(innerChunkIdxs, N_innerChunks);
			EndFluidFieldSync(Bench::BenchOp::Pressure_SourceAndDiagonal);
		}

		// --- [ relaxed Jacobi solver for pressure ] ---------------------------------------------------

		BeginStageBench(Bench::BenchOp::Pressure_JacobiSolver);

		// interlinked coupling iterates the rigid contact solver one-to-one with the fluid solver
		// (serial steps time its rigid work inside the Jacobi stage)
		const bool interlinkedRigidCoupling =
			params.rigidCouplingMode == Base::RigidCouplingMode::Interlinked && N_RB_ > 0;
		const bool rigidContactsPreviouslyConverged = rigidContactReport_.converged;
		if (interlinkedRigidCoupling) { (void)PrepareRigidContacts(params); }

		// reset solver-related variables
		// (distributed ranks iterate on the global fluid particle count, so they all run the same iterations)
		const uint64_t N_globalF = distributedStep
			? distributedFluidSolverSync_->GetGlobalFluidParticleCount() : N_F_;
		N_solverIters_ = 1;
		avgRelDensityErrorF_raw_ = 0.0f;
		avgRelDensityErrorF_pos_ = 0.0f;
		avgRelDensityErrorF_abs_ = 0.0f;
		const uint32_t N_errorPartials = GPU::PressureSolveErrorPartialCount(N_workF);
		if (d_pressureSolveErrorSumsPartials_.Size() < N_errorPartials)
		{
			d_pressureSolveErrorSumsPartials_.Resize(N_errorPartials);
		}
		// (outer and inner error sums of distributed steps)
		d_pressureSolveErrorSums_.Resize(2);

		const bool isFixedIters = (params.solverTerminationCond == Base::SolverTerminationCond::FixedIters);
		bool deferredReadFinalError = false;
		// outer pressure acceleration launched ahead of the host error check, for the next iteration or the finalize
		bool outerPressAccQueued = false;

		while (N_globalF > 0 || interlinkedRigidCoupling) // Jacobi iteration loop
		{
			PressureSolveErrorSums errorSums{};

			// compute pressure acceleration from current pressure field
			const auto computePressureAcceleration = [&](
				const uint32_t* const chunkIdxs,
				const uint32_t N_chunkIdxs,
				const uint32_t N_fluidCenters,
				const uint8_t* const particleFlags)
			{
				GPU::Launch_PressureAcceleration(
					d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
					d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
					d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
					d_pressureF_.Data(),
					d_psiB_.Data(), d_psiR_.Data(),
					d_nbrCountFF_.Data(), d_nbrCountFB_.Data(), d_nbrCountFR_.Data(),
					d_nbrChunkOffsetsFF_.Data(), d_nbrChunkOffsetsFB_.Data(), d_nbrChunkOffsetsFR_.Data(),
					d_nbrChunkBaseIdxFF_.Data(), d_nbrChunkBaseIdxFB_.Data(), d_nbrChunkBaseIdxFR_.Data(),
					d_nbrChunkBaseIdx2FF_.Data(),
					d_nbrChunkFormatFF_.Data(), d_nbrChunkFormatFB_.Data(), d_nbrChunkFormatFR_.Data(),
					d_nbrListDelta16FF_.Data(), d_nbrListDelta16FB_.Data(), d_nbrListDelta16FR_.Data(),
					d_nbrListAbs32FF_.Data(), d_nbrListAbs32FB_.Data(), d_nbrListAbs32FR_.Data(),
					N_fluidCenters, N_B_, N_R_,
					chunkIdxs, N_chunkIdxs, particleFlags, stream_,
					d_xAccPressF_.Data(), d_yAccPressF_.Data(), d_zAccPressF_.Data());
			};

			// DoubleHalo mode computes the first halo layer itself instead of exchanging its pressure accelerations
			if (computeFirstHaloLayerPressAcc)
			{
				computePressureAcceleration(
					d_pressureAccChunkIdxs_.Data(), N_pressureAccChunks_, N_F_,
					d_pressureAccFluidParticleFlags_.Data());
			}
			else
			{
				if (!outerPressAccQueued)
				{
					computePressureAcceleration(outerChunkIdxs, N_outerChunks, N_workF, nullptr);
				}
				outerPressAccQueued = false;

				if (distributedStep)
				{
					GPU::StreamSync(stream_);
					benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
					BeginFluidFieldSync(
						{ d_xAccPressF_.Data(), d_yAccPressF_.Data(), d_zAccPressF_.Data() }, 3,
						Base::DistHaloMode::SingleHalo,
						Sim::FluidSolverSyncPhase::PressureAcceleration);
					computePressureAcceleration(innerChunkIdxs, N_innerChunks, N_workF, nullptr);
					EndFluidFieldSync(Bench::BenchOp::Pressure_JacobiSolver);
					benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);
				}
			}

			N_solverIters_++;

			// fixed iterations only read the error sums of the last one
			// (and iterations below minSolverIters cannot terminate, so they skip them too)
			const bool fixedWillEnd = isFixedIters && TerminationConditionSatisfied(params);
			const bool computeErrors = N_solverIters_ >= params.minSolverIters &&
				(!isFixedIters || fixedWillEnd);

			// rigid pressure loads of the current fluid and contact pressures, then the next contact pressures
			if (interlinkedRigidCoupling)
			{
				IterateRigidContacts(params, true);
				UpdateRigidContactPressures();
			}

			// update system vector and pressure
			const auto updatePressure = [&](
				const uint32_t* const chunkIdxs,
				const uint32_t N_chunkIdxs,
				PressureSolveErrorSums* const d_errorSums)
			{
				GPU::Launch_PressureRelaxedJacobiSolver(
					d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
					d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
					d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
					d_xAccPressF_.Data(), d_yAccPressF_.Data(), d_zAccPressF_.Data(),
					interlinkedRigidCoupling ? d_xAccPressR_.Data() : nullptr,
					interlinkedRigidCoupling ? d_yAccPressR_.Data() : nullptr,
					interlinkedRigidCoupling ? d_zAccPressR_.Data() : nullptr,
					d_sourceTermF_.Data(), d_diagElemF_.Data(),
					d_psiB_.Data(), d_psiR_.Data(),
					d_nbrCountFF_.Data(), d_nbrCountFB_.Data(), d_nbrCountFR_.Data(),
					d_nbrChunkOffsetsFF_.Data(), d_nbrChunkOffsetsFB_.Data(), d_nbrChunkOffsetsFR_.Data(),
					d_nbrChunkBaseIdxFF_.Data(), d_nbrChunkBaseIdxFB_.Data(), d_nbrChunkBaseIdxFR_.Data(),
					d_nbrChunkBaseIdx2FF_.Data(),
					d_nbrChunkFormatFF_.Data(), d_nbrChunkFormatFB_.Data(), d_nbrChunkFormatFR_.Data(),
					d_nbrListDelta16FF_.Data(), d_nbrListDelta16FB_.Data(), d_nbrListDelta16FR_.Data(),
					d_nbrListAbs32FF_.Data(), d_nbrListAbs32FB_.Data(), d_nbrListAbs32FR_.Data(),
					N_workF, N_B_, N_R_,
					chunkIdxs, N_chunkIdxs, stream_,
					d_pressureF_.Data(),
					d_pressureSolveErrorSumsPartials_.Data(),
					d_errorSums,
					computeErrors);
			};
			updatePressure(outerChunkIdxs, N_outerChunks, d_pressureSolveErrorSums_.Data());

			if (distributedStep)
			{
				GPU::StreamSync(stream_);
				benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
				BeginFluidFieldSync(
					{ d_pressureF_.Data(), nullptr, nullptr }, 1, params.distHaloMode,
					Sim::FluidSolverSyncPhase::Pressure);
				updatePressure(innerChunkIdxs, N_innerChunks, d_pressureSolveErrorSums_.Data() + 1);
				EndFluidFieldSync(Bench::BenchOp::Pressure_JacobiSolver);
				benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);
			}

			if (computeErrors)
			{
				// on serial fixed-iteration steps, defer error readback to the single end-of-step sync
				// (interlinked rigid contacts read their contact report before the end of the step)
				const bool readRigidContactReport = interlinkedRigidCoupling && hasRigidContacts_;
				if (!distributedStep && fixedWillEnd && !readRigidContactReport)
				{
					deferredReadFinalError = true;
					break;
				}

				GPU::Copy_DeviceToHost(
					h_pressureSolveErrorSums_, d_pressureSolveErrorSums_.Data(), distributedStep ? 2 : 1, stream_);
				if (readRigidContactReport) { QueueRigidContactReportReadback(); }
				GPU::Check(cudaEventRecord(errorSumsReadback_, stream_), "cudaEventRecord()");

				// the next iteration or the finalize starts with the outer pressure acceleration
				if (!computeFirstHaloLayerPressAcc)
				{
					if (distributedStep) { GPU::Check(cudaEventRecord(errorReductionOuterBegin_, stream_), "cudaEventRecord()"); }
					computePressureAcceleration(outerChunkIdxs, N_outerChunks, N_workF, nullptr);
					if (distributedStep) { GPU::Check(cudaEventRecord(errorReductionOuterEnd_, stream_), "cudaEventRecord()"); }
					outerPressAccQueued = true;
				}
				GPU::Check(cudaEventSynchronize(errorSumsReadback_), "cudaEventSynchronize()");
				const auto outerBeginHost = std::chrono::steady_clock::now();
				if (readRigidContactReport) { ReadRigidContactReport(params); }
				errorSums = h_pressureSolveErrorSums_[0];

				if (distributedStep)
				{
					errorSums.raw += h_pressureSolveErrorSums_[1].raw;
					errorSums.pos += h_pressureSolveErrorSums_[1].pos;
					errorSums.abs += h_pressureSolveErrorSums_[1].abs;

					// make every rank use the same global convergence criterion
					benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
					benchmarksTracker_.StartBench(Bench::BenchOp::Dist_HaloFieldExchange);
					// an outer pressure acceleration already done before the reduction has no overlap with it
					bool outerRunsAtMpiBegin = false;
					if (outerPressAccQueued)
					{
						const cudaError_t outerState = cudaEventQuery(errorReductionOuterEnd_);
						if (outerState != cudaErrorNotReady) { GPU::Check(outerState, "cudaEventQuery()"); }
						outerRunsAtMpiBegin = outerState == cudaErrorNotReady;
					}
					const auto mpiBegin = std::chrono::steady_clock::now();
					errorSums = distributedFluidSolverSync_->GlobalizePressureSolveErrorSums(errorSums);
					const auto mpiEnd = std::chrono::steady_clock::now();
					benchmarksTracker_.StopBench(Bench::BenchOp::Dist_HaloFieldExchange);

					// time blocked in MPI, minus the outer pressure acceleration running under it
					auto outerEndHost = outerBeginHost;
					if (outerRunsAtMpiBegin)
					{
						const cudaError_t outerState = cudaEventQuery(errorReductionOuterEnd_);
						if (outerState == cudaErrorNotReady) { outerEndHost = mpiEnd; }
						else
						{
							GPU::Check(outerState, "cudaEventQuery()");
							float outerMs = 0.0f;
							GPU::Check(cudaEventElapsedTime(&outerMs, errorReductionOuterBegin_, errorReductionOuterEnd_),
								"cudaEventElapsedTime()");
							outerEndHost += std::chrono::nanoseconds(static_cast<int64_t>(std::max(0.0, static_cast<double>(outerMs) * 1e6)));
						}
					}
					const auto overlap = std::max(std::chrono::steady_clock::duration::zero(),
						std::min(mpiEnd, outerEndHost) - std::max(mpiBegin, outerBeginHost));
					benchmarksTracker_.AddTimingSample(Bench::BenchOp::Dist_RankMpi, static_cast<uint64_t>(
						std::chrono::duration_cast<std::chrono::nanoseconds>(mpiEnd - mpiBegin - overlap).count()));
					benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);
					const double N_globalF_inv = 1.0 / static_cast<double>(N_globalF);
					avgRelDensityErrorF_raw_ = static_cast<float>(errorSums.raw * N_globalF_inv);
					avgRelDensityErrorF_pos_ = static_cast<float>(errorSums.pos * N_globalF_inv);
					avgRelDensityErrorF_abs_ = static_cast<float>(errorSums.abs * N_globalF_inv);
				}
				// without fluid particles only the rigid contacts decide the termination
				else if (N_F_ > 0)
				{
					avgRelDensityErrorF_raw_ = static_cast<float>(errorSums.raw)
						/ static_cast<float>(N_F_);
					avgRelDensityErrorF_pos_ = static_cast<float>(errorSums.pos)
						/ static_cast<float>(N_F_);
					avgRelDensityErrorF_abs_ = static_cast<float>(errorSums.abs)
						/ static_cast<float>(N_F_);
				}
			}

			if (TerminationConditionSatisfied(params)) { break; }
		}
		EndStageBench(Bench::BenchOp::Pressure_JacobiSolver);

		// --- [ finalize pressure acceleration for integration ] ---------------------------------------

		BeginStageBench(Bench::BenchOp::Pressure_Acceleration);
		// a queued outer pressure acceleration leaves only the inner chunks, which serial steps do not split off
		if (!outerPressAccQueued || distributedStep)
		{
			GPU::Launch_PressureAcceleration(
				d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
				d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
				d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
				d_pressureF_.Data(),
				d_psiB_.Data(), d_psiR_.Data(),
				d_nbrCountFF_.Data(), d_nbrCountFB_.Data(), d_nbrCountFR_.Data(),
				d_nbrChunkOffsetsFF_.Data(), d_nbrChunkOffsetsFB_.Data(), d_nbrChunkOffsetsFR_.Data(),
				d_nbrChunkBaseIdxFF_.Data(), d_nbrChunkBaseIdxFB_.Data(), d_nbrChunkBaseIdxFR_.Data(),
				d_nbrChunkBaseIdx2FF_.Data(),
				d_nbrChunkFormatFF_.Data(), d_nbrChunkFormatFB_.Data(), d_nbrChunkFormatFR_.Data(),
				d_nbrListDelta16FF_.Data(), d_nbrListDelta16FB_.Data(), d_nbrListDelta16FR_.Data(),
				d_nbrListAbs32FF_.Data(), d_nbrListAbs32FB_.Data(), d_nbrListAbs32FR_.Data(),
				N_workF, N_B_, N_R_,
				outerPressAccQueued ? innerChunkIdxs : nullptr, outerPressAccQueued ? N_innerChunks : 0u,
				nullptr, stream_,
				d_xAccPressF_.Data(), d_yAccPressF_.Data(), d_zAccPressF_.Data());
		}
		EndStageBench(Bench::BenchOp::Pressure_Acceleration);

		if (N_RB_ > 0)
		{
			BeginStageBench(Bench::BenchOp::Rigid_ForceAccumulation);
			GPU::Launch_AccumulateRigidParticlePressureForces(
				d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
				d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
				d_pressureF_.Data(),
				d_psiR_.Data(),
				d_nbrCountRF_.Data(), d_nbrChunkOffsetsRF_.Data(), d_nbrChunkBaseIdxRF_.Data(), d_nbrChunkFormatRF_.Data(),
				d_nbrListDelta16RF_.Data(), d_nbrListAbs32RF_.Data(),
				solverConstants.sizeInvF, params.kernelRadiusSqu, solverConstants.cubicSplineAlpha,
				params.restDensity, params.massF, params.pressGamma, N_workR, stream_,
				d_xForceR_.Data(), d_yForceR_.Data(), d_zForceR_.Data());

			// reduce rigid particle forces into body force and torque
			// (serial steps clear the body loads reduced after the non-pressure forces)
			if (!distributedStep)
			{
				GPU::Launch_ClearRigidForcesAndAddGravity(
					d_massRB_.Data(), d_massInvRB_.Data(),
					gravityRB.x, gravityRB.y, gravityRB.z,
					d_xVelRB_.Data(), d_yVelRB_.Data(), d_zVelRB_.Data(),
					d_thrustAxisRB_.Data(), d_targetVelRB_.Data(), d_maxThrustAccelRB_.Data(),
					addThrustRB, params.timeStep,
					N_RB_, stream_,
					d_xForceRB_.Data(), d_yForceRB_.Data(), d_zForceRB_.Data(),
					d_xTorqueRB_.Data(), d_yTorqueRB_.Data(), d_zTorqueRB_.Data());
			}
			EnsureRigidReducePartialsCapacity(N_R_);
			GPU::Launch_ReduceRigidParticleForces(
				d_particleOffsetsR_ByBody_.Data(),
				d_particleLocalIdxsR_ByBody_.Data(),
				d_xPosRelR_.Data(),
				d_yPosRelR_.Data(),
				d_zPosRelR_.Data(),
				d_xForceR_.Data(),
				d_yForceR_.Data(),
				d_zForceR_.Data(),
				d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
				d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
				d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
				N_RB_, N_R_, stream_,
				d_rigidReducePartials_.Data(),
				d_xForceRB_.Data(), d_yForceRB_.Data(), d_zForceRB_.Data(),
				d_xTorqueRB_.Data(), d_yTorqueRB_.Data(), d_zTorqueRB_.Data());
			EndStageBench(Bench::BenchOp::Rigid_ForceAccumulation);
		}

		// --- [ velocity and position updates ] --------------------------------------------------------

		// integrate owned fluid particles only in distributed steps
		BeginStageBench(Bench::BenchOp::Particle_Integration);
		GPU::Launch_Integration(
			d_xVelPredF_.Data(), d_yVelPredF_.Data(), d_zVelPredF_.Data(),
			d_xAccPressF_.Data(), d_yAccPressF_.Data(), d_zAccPressF_.Data(),
			N_workF, N_B_, stream_,
			d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
			d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data());
		EndStageBench(Bench::BenchOp::Particle_Integration);

		// distributed rigid bodies are integrated after their forces are reduced across ranks
		if (N_RB_ > 0 && !distributedStep)
		{
			BeginStageBench(Bench::BenchOp::Rigid_StateUpdate);
			if (interlinkedRigidCoupling) { FinishRigidContacts(params, rigidContactsPreviouslyConverged); }
			else { SolveRigidContacts(params); }
			PredictRigidBodies(params.timeStep);
			IntegrateRigidBodies(params.timeStep);
			UpdateRigidParticles();
			EndStageBench(Bench::BenchOp::Rigid_StateUpdate);
		}

		if (!distributedStep)
		{
			PressureSolveErrorSums deferredErrorSums{};
			if (deferredReadFinalError)
			{
				GPU::Copy_DeviceToHost(&deferredErrorSums, d_pressureSolveErrorSums_.Data(), 1, stream_);
			}
			GPU::StreamSync(stream_);

			if (deferredReadFinalError && N_F_ > 0)
			{
				avgRelDensityErrorF_raw_ = static_cast<float>(deferredErrorSums.raw) / static_cast<float>(N_F_);
				avgRelDensityErrorF_pos_ = static_cast<float>(deferredErrorSums.pos) / static_cast<float>(N_F_);
				avgRelDensityErrorF_abs_ = static_cast<float>(deferredErrorSums.abs) / static_cast<float>(N_F_);
			}

			FlushStageBench();
		}
	}

	simStep_ += N_steps;
	simTime_ += N_steps * params.timeStep;
}

bool SimBackend_GPU::TerminationConditionSatisfied(const SimParams& params) const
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

void SimBackend_GPU::BeginStageBench(const Bench::BenchOp op)
{
	if (distributedFluidSolverSync_ != nullptr)
	{
		benchmarksTracker_.StartBench(op);
		return;
	}

	// the first stage of a serial step stamps its begin, every later stage begins at the end of the previous one
	if (N_stageBenchEvents_ == 0)
	{
		GPU::Check(cudaEventRecord(stageBenchEvents_[0], stream_), "cudaEventRecord()");
		N_stageBenchEvents_ = 1;
	}
}

void SimBackend_GPU::EndStageBench(const Bench::BenchOp op)
{
	if (distributedFluidSolverSync_ != nullptr)
	{
		GPU::StreamSync(stream_);
		benchmarksTracker_.StopBench(op);
		return;
	}

	stageBenchOps_[N_stageBenchEvents_] = op;
	GPU::Check(cudaEventRecord(stageBenchEvents_[N_stageBenchEvents_], stream_), "cudaEventRecord()");
	N_stageBenchEvents_++;
}

void SimBackend_GPU::FlushStageBench()
{
	for (uint32_t i = 1; i < N_stageBenchEvents_; i++)
	{
		float stageMs = 0.0f;
		GPU::Check(cudaEventElapsedTime(&stageMs, stageBenchEvents_[i - 1], stageBenchEvents_[i]), "cudaEventElapsedTime()");
		const uint64_t stageNs = static_cast<uint64_t>(std::max(0.0, static_cast<double>(stageMs) * 1e6));
		benchmarksTracker_.AddTimingSample(stageBenchOps_[i], stageNs);
	}
	N_stageBenchEvents_ = 0;
}
