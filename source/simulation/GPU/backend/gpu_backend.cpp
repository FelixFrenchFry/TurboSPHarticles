// gpu_backend.cpp

// external
#include <algorithm>
#include <atomic>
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
#include "distributed_kernels.cuh"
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

	inline uint32_t SellChunkNumTotal(const uint32_t N_F) noexcept
	{
		return (N_F == 0u) ? 0u : ((N_F - 1u) / GPU::N_SELL_WIDTH) + 1u;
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
		const uint64_t linearIdx =
			static_cast<uint64_t>(k) * GPU::N_SELL_WIDTH + lane;
		const uint64_t base = chunkOffsets[chunk];

		if (chunkFormat[chunk] == static_cast<uint8_t>(GPU::NbrChunkFormat::Delta16x2))
		{
			// the top bit selects the second base index
			const uint32_t delta = static_cast<uint32_t>(nbrListDelta16[base + linearIdx]);
			return ((delta & 0x8000u) ? chunkBaseIdx2[chunk] : chunkBaseIdx[chunk]) + (delta & 0x7fffu);
		}

		return nbrListAbs32[base + linearIdx];
	}

	// grows a particle field with extra capacity, keeping its first N_kept values
	// (device buffers lose their data when reallocated, unlike reserved vectors)
	template <typename T>
	void ReserveParticleFieldWithExtra(
		DeviceBuffer<T>& values,
		const uint64_t N_particles,
		const uint64_t N_kept,
		const float extraAllocCapacityPct,
		cudaStream_t stream)
	{
		if (values.Size() >= N_particles) { return; }

		DeviceBuffer<T> reserved;
		reserved.Resize(Sim::CheckedCapacityWithSlack(
			N_particles,
			Base::ExtraPercent(N_particles, extraAllocCapacityPct),
			std::numeric_limits<uint64_t>::max(),
			"GPU particle reserve"));
		if (N_kept > 0)
		{
			GPU::Check(cudaMemcpyAsync(
				reserved.Data(), values.Data(), N_kept * sizeof(T),
				cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync() D to D");
		}
		values.Swap(reserved);

		// the replaced buffer is freed when leaving this scope, after the copy finished
		GPU::StreamSync(stream);
	}

} // namespace anonymous

SimBackend_GPU::SimBackend_GPU(
	Bench::BenchmarksTracker& benchmarksTracker)
	: benchmarksTracker_ { benchmarksTracker }
{
	GPU::Check(cudaStreamCreate(&stream_), "cudaStreamCreate()");
	GPU::Check(cudaEventCreate(&solverSyncInnerBegin_), "cudaEventCreate()");
	GPU::Check(cudaEventCreate(&solverSyncInnerEnd_), "cudaEventCreate()");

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
	if (solverSyncInnerBegin_) { GPU::Check(cudaEventDestroy(solverSyncInnerBegin_), "cudaEventDestroy()"); }
	if (solverSyncInnerEnd_) { GPU::Check(cudaEventDestroy(solverSyncInnerEnd_), "cudaEventDestroy()"); }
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
	solverSyncSendLocalIdxsF_[0].clear();
	solverSyncSendLocalIdxsF_[1].clear();
	solverSyncRecvLocalIdxsF_[0].clear();
	solverSyncRecvLocalIdxsF_[1].clear();
	N_outerF_ = 0;
	N_outerFluidChunks_ = 0;
	N_innerFluidChunks_ = 0;
	N_pressureAccChunks_ = 0;
	useDistributedStepWork_ = false;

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

	// derived body membership remains valid until the next particle import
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
	N_packedFF_ = N_packedFB_ = N_packedFR_ = 0;
	N_delta16FF_ = N_delta16FB_ = N_delta16FR_ = 0;
	N_abs32FF_ = N_abs32FB_ = N_abs32FR_ = 0;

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

Sync::FluidConstView SimBackend_GPU::GetFluidParticleView() const
{
	auto& F = h_viewParticlesF_;
	F.resizeAll(N_F_);
	CopyFluidParticlesToHost(F);
	GPU::StreamSync(stream_);

	return
	{
		.N_ = N_F_,
		.id = F.id,
		.xPos = F.xPos, .yPos = F.yPos, .zPos = F.zPos,
		.xVel = F.xVel, .yVel = F.yVel, .zVel = F.zVel,
		.xVelPred = F.xVelPred, .yVelPred = F.yVelPred, .zVelPred = F.zVelPred,
		.xAccPress = F.xAccPress, .yAccPress = F.yAccPress, .zAccPress = F.zAccPress,
		.sourceTerm = F.sourceTerm,
		.diagElem = F.diagElem,
		.pressure = F.pressure,
		.density = F.density
	};
}

Sync::BoundaryConstView SimBackend_GPU::GetBoundaryParticleView() const
{
	auto& B = h_viewParticlesB_;
	B.resizeAll(N_B_);
	CopyBoundaryParticlesToHost(B);
	GPU::StreamSync(stream_);

	return
	{
		.N_ = N_B_,
		.id = B.id,
		.xPos = B.xPos, .yPos = B.yPos, .zPos = B.zPos,
		.volB = B.volB,
		.psiB = B.psiB
	};
}

Sync::RigidConstView SimBackend_GPU::GetRigidParticleView() const
{
	auto& R = h_viewParticlesR_;
	R.resizeAll(N_R_);
	CopyRigidParticlesToHost(R);
	GPU::StreamSync(stream_);

	return
	{
		.N_ = N_R_,
		.id = R.id,
		.bodyId = R.bodyId,
		.xPosRel = R.xPosRel, .yPosRel = R.yPosRel, .zPosRel = R.zPosRel,
		.volR = R.volR,
		.psiR = R.psiR
	};
}

Sync::ParticlePositionConstView SimBackend_GPU::GetRigidParticleWorldPositionView() const
{
	h_viewXPosR_.resize(N_R_);
	h_viewYPosR_.resize(N_R_);
	h_viewZPosR_.resize(N_R_);
	if (N_R_ > 0)
	{
		GPU::Copy_DeviceToHost(h_viewXPosR_.data(), d_xPosR_.Data(), N_R_, stream_);
		GPU::Copy_DeviceToHost(h_viewYPosR_.data(), d_yPosR_.Data(), N_R_, stream_);
		GPU::Copy_DeviceToHost(h_viewZPosR_.data(), d_zPosR_.Data(), N_R_, stream_);
		GPU::StreamSync(stream_);
	}

	return { h_viewXPosR_, h_viewYPosR_, h_viewZPosR_ };
}

void SimBackend_GPU::ApplyParticleRedistribution(
	const ParticleRedistributionMutation<Sync::FluidParticles>& mutationF,
	const ParticleRedistributionMutation<Sync::BoundaryParticles>* mutationB,
	const ParticleRedistributionMutation<Sync::RigidParticles>& mutationR,
	const SimParams& params)
{
	(void)params;

	const bool redistributeParticlesB = mutationB != nullptr;
	if (!redistributeParticlesB && !useDistributedParticleLayout_)
	{
		throw std::runtime_error(
			"Particle redistribution without boundary mutation requires a configured particle layout.");
	}
	const uint32_t N_finalF = mutationF.N_retained + mutationF.appendedParticles.N_;
	const uint32_t N_finalB = redistributeParticlesB
		? mutationB->N_retained + mutationB->appendedParticles.N_
		: N_B_;
	const uint32_t N_finalR = mutationR.N_retained + mutationR.appendedParticles.N_;
	const uint32_t N_finalChunksF = SellChunkNumTotal(N_finalF);
	const float extraPct = particleFieldExtraAllocCapacityPct_;

	// reserve all required field capacity before compacting particles in place,
	// keeping the current particles (old tail included) where a field gets reallocated
	ReserveParticleFieldWithExtra(d_idF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xPosF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yPosF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zPosF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xVelF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yVelF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zVelF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xVelPredF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yVelPredF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zVelPredF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xAccPressF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yAccPressF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zAccPressF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_sourceTermF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_diagElemF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_pressureF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_densityF_, N_finalF, N_F_, extraPct, stream_);
	if (redistributeParticlesB)
	{
		ReserveParticleFieldWithExtra(d_idB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_xPosB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_yPosB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_zPosB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_volB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_psiB_, N_finalB, N_B_, extraPct, stream_);
	}
	ReserveParticleFieldWithExtra(d_idR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_bodyIdR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xPosRelR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yPosRelR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zPosRelR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_volR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_psiR_, N_finalR, N_R_, extraPct, stream_);

	// derived rigid fields and neighbor storage keep nothing, they are rewritten before being read
	ReserveParticleFieldWithExtra(d_xPosR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yPosR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zPosR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xVelR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yVelR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zVelR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xForceR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yForceR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zForceR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_particleLocalIdxsR_ByBody_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountFF_, N_finalF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountFB_, N_finalF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountFR_, N_finalF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkMaxCountFF_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkMaxCountFB_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkMaxCountFR_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdxFF_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdxFB_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdxFR_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdx2FF_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkFormatFF_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkFormatFB_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkFormatFR_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkOffsetsFF_, N_finalChunksF + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkOffsetsFB_, N_finalChunksF + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkOffsetsFR_, N_finalChunksF + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountRF_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountRB_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountRR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrOffsetsRF_, N_finalR + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrOffsetsRB_, N_finalR + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrOffsetsRR_, N_finalR + 1ull, 0, extraPct, stream_);

	// uploads the compaction moves of one species, the previous species' kernel runs first in stream order
	const auto uploadCompactionMoves = [&](
		const std::span<const Sync::ParticleCompactionMove> compactionMoves)
	{
		const uint32_t N_moves = static_cast<uint32_t>(compactionMoves.size());
		ReserveParticleFieldWithExtra(d_compactionMoves_, N_moves, 0, extraPct, stream_);
		GPU::Copy_HostToDevice(d_compactionMoves_.Data(), compactionMoves.data(), N_moves, stream_);
		return N_moves;
	};

	// compact retained fluid particles into a dense prefix, filling its holes with particles from the old tail
	const uint32_t N_movesF = uploadCompactionMoves(mutationF.compactionMoves);
	GPU::Launch_CompactFluidParticles(
		d_compactionMoves_.Data(), N_movesF, stream_,
		d_idF_.Data(),
		d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
		d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
		d_xVelPredF_.Data(), d_yVelPredF_.Data(), d_zVelPredF_.Data(),
		d_xAccPressF_.Data(), d_yAccPressF_.Data(), d_zAccPressF_.Data(),
		d_sourceTermF_.Data(),
		d_diagElemF_.Data(),
		d_pressureF_.Data(),
		d_densityF_.Data());

	if (redistributeParticlesB)
	{
		// compact retained boundary particles into a dense prefix, filling its holes with particles from the old tail
		const uint32_t N_movesB = uploadCompactionMoves(mutationB->compactionMoves);
		GPU::Launch_CompactBoundaryParticles(
			d_compactionMoves_.Data(), N_movesB, stream_,
			d_idB_.Data(),
			d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
			d_volB_.Data(),
			d_psiB_.Data());
	}

	// compact retained rigid fields together
	const uint32_t N_movesR = uploadCompactionMoves(mutationR.compactionMoves);
	GPU::Launch_CompactRigidParticles(
		d_compactionMoves_.Data(), N_movesR, stream_,
		d_idR_.Data(),
		d_bodyIdR_.Data(),
		d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
		d_volR_.Data(),
		d_psiR_.Data());

	N_F_ = N_finalF;
	if (redistributeParticlesB) { N_B_ = N_finalB; }
	N_R_ = N_finalR;

	// append migrated and halo fluid particles after the retained prefix to complete the new local layout
	const Sync::FluidParticles& srcF = mutationF.appendedParticles;
	const uint32_t fluidAppendBegin = mutationF.N_retained;
	GPU::Copy_HostToDevice(d_idF_.Data() + fluidAppendBegin, srcF.id.data(), srcF.N_, stream_);
	GPU::Copy_HostToDevice(d_xPosF_.Data() + fluidAppendBegin, srcF.xPos.data(), srcF.N_, stream_);
	GPU::Copy_HostToDevice(d_yPosF_.Data() + fluidAppendBegin, srcF.yPos.data(), srcF.N_, stream_);
	GPU::Copy_HostToDevice(d_zPosF_.Data() + fluidAppendBegin, srcF.zPos.data(), srcF.N_, stream_);
	GPU::Copy_HostToDevice(d_xVelF_.Data() + fluidAppendBegin, srcF.xVel.data(), srcF.N_, stream_);
	GPU::Copy_HostToDevice(d_yVelF_.Data() + fluidAppendBegin, srcF.yVel.data(), srcF.N_, stream_);
	GPU::Copy_HostToDevice(d_zVelF_.Data() + fluidAppendBegin, srcF.zVel.data(), srcF.N_, stream_);
	GPU::Copy_HostToDevice(d_pressureF_.Data() + fluidAppendBegin, srcF.pressure.data(), srcF.N_, stream_);

	// velPred, accPress, sourceTerm, diagElem, and density are not transferred, the next solver step writes them first
	// (zeroed to keep reallocated device memory defined)
	GPU::MemsetZero(d_xVelPredF_.Data() + fluidAppendBegin, srcF.N_, stream_);
	GPU::MemsetZero(d_yVelPredF_.Data() + fluidAppendBegin, srcF.N_, stream_);
	GPU::MemsetZero(d_zVelPredF_.Data() + fluidAppendBegin, srcF.N_, stream_);
	GPU::MemsetZero(d_xAccPressF_.Data() + fluidAppendBegin, srcF.N_, stream_);
	GPU::MemsetZero(d_yAccPressF_.Data() + fluidAppendBegin, srcF.N_, stream_);
	GPU::MemsetZero(d_zAccPressF_.Data() + fluidAppendBegin, srcF.N_, stream_);
	GPU::MemsetZero(d_sourceTermF_.Data() + fluidAppendBegin, srcF.N_, stream_);
	GPU::MemsetZero(d_diagElemF_.Data() + fluidAppendBegin, srcF.N_, stream_);
	GPU::MemsetZero(d_densityF_.Data() + fluidAppendBegin, srcF.N_, stream_);

	if (redistributeParticlesB)
	{
		// append migrated and halo boundary particles after the retained prefix to complete the new local layout
		const Sync::BoundaryParticles& srcB = mutationB->appendedParticles;
		const uint32_t boundaryAppendBegin = mutationB->N_retained;
		GPU::Copy_HostToDevice(d_idB_.Data() + boundaryAppendBegin, srcB.id.data(), srcB.N_, stream_);
		GPU::Copy_HostToDevice(d_xPosB_.Data() + boundaryAppendBegin, srcB.xPos.data(), srcB.N_, stream_);
		GPU::Copy_HostToDevice(d_yPosB_.Data() + boundaryAppendBegin, srcB.yPos.data(), srcB.N_, stream_);
		GPU::Copy_HostToDevice(d_zPosB_.Data() + boundaryAppendBegin, srcB.zPos.data(), srcB.N_, stream_);
		GPU::Copy_HostToDevice(d_volB_.Data() + boundaryAppendBegin, srcB.volB.data(), srcB.N_, stream_);
		GPU::Copy_HostToDevice(d_psiB_.Data() + boundaryAppendBegin, srcB.psiB.data(), srcB.N_, stream_);
	}

	// append migrated owners and halos after the retained rigid prefix
	const Sync::RigidParticles& srcR = mutationR.appendedParticles;
	const uint32_t rigidAppendBegin = mutationR.N_retained;
	GPU::Copy_HostToDevice(d_idR_.Data() + rigidAppendBegin, srcR.id.data(), srcR.N_, stream_);
	GPU::Copy_HostToDevice(d_bodyIdR_.Data() + rigidAppendBegin, srcR.bodyId.data(), srcR.N_, stream_);
	GPU::Copy_HostToDevice(d_xPosRelR_.Data() + rigidAppendBegin, srcR.xPosRel.data(), srcR.N_, stream_);
	GPU::Copy_HostToDevice(d_yPosRelR_.Data() + rigidAppendBegin, srcR.yPosRel.data(), srcR.N_, stream_);
	GPU::Copy_HostToDevice(d_zPosRelR_.Data() + rigidAppendBegin, srcR.zPosRel.data(), srcR.N_, stream_);
	GPU::Copy_HostToDevice(d_volR_.Data() + rigidAppendBegin, srcR.volR.data(), srcR.N_, stream_);
	GPU::Copy_HostToDevice(d_psiR_.Data() + rigidAppendBegin, srcR.psiR.data(), srcR.N_, stream_);

	// rebuild body membership of the owned rigid particles, which carry the rigid forces of a distributed step
	const uint32_t N_ownedR = mutationR.N_owned;
	std::vector<uint32_t> bodyIdR(N_ownedR);
	GPU::Copy_DeviceToHost(bodyIdR.data(), d_bodyIdR_.Data(), N_ownedR, stream_);
	GPU::StreamSync(stream_);
	std::vector<uint32_t> particleOffsetsR_ByBody;
	std::vector<uint32_t> particleLocalIdxsR_ByBody;
	Sync::BuildRigidParticleIndicesByBody(
		bodyIdR, N_RB_, particleOffsetsR_ByBody, particleLocalIdxsR_ByBody);
	GPU::Copy_HostToDevice(d_particleOffsetsR_ByBody_.Data(),
		particleOffsetsR_ByBody.data(), particleOffsetsR_ByBody.size(), stream_);
	GPU::Copy_HostToDevice(d_particleLocalIdxsR_ByBody_.Data(),
		particleLocalIdxsR_ByBody.data(), N_ownedR, stream_);
	UpdateRigidParticles();

	// publish the rebuilt [ owned ][ halo ] layout and clear step work configured for the old one
	useDistributedParticleLayout_ = true;
	N_ownedF_ = mutationF.N_owned;
	if (redistributeParticlesB) { N_ownedB_ = mutationB->N_owned; }
	N_ownedR_ = mutationR.N_owned;
	solverSyncSendLocalIdxsF_[0].clear();
	solverSyncSendLocalIdxsF_[1].clear();
	solverSyncRecvLocalIdxsF_[0].clear();
	solverSyncRecvLocalIdxsF_[1].clear();
	N_outerF_ = 0;
	N_outerFluidChunks_ = 0;
	N_innerFluidChunks_ = 0;
	N_pressureAccChunks_ = 0;
	useDistributedStepWork_ = false;

	// (host sources of the uploads stay valid until the stream finished them)
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::CopyRigidBodyStateTo(
	Sync::RigidBodies& rigidBodies) const
{
	rigidBodies.N_ = N_RB_;
	rigidBodies.xCM.resize(N_RB_); rigidBodies.yCM.resize(N_RB_); rigidBodies.zCM.resize(N_RB_);
	rigidBodies.xVel.resize(N_RB_); rigidBodies.yVel.resize(N_RB_); rigidBodies.zVel.resize(N_RB_);
	rigidBodies.xOmega.resize(N_RB_); rigidBodies.yOmega.resize(N_RB_); rigidBodies.zOmega.resize(N_RB_);
	rigidBodies.xAngMom.resize(N_RB_); rigidBodies.yAngMom.resize(N_RB_); rigidBodies.zAngMom.resize(N_RB_);
	rigidBodies.a00.resize(N_RB_); rigidBodies.a01.resize(N_RB_); rigidBodies.a02.resize(N_RB_);
	rigidBodies.a10.resize(N_RB_); rigidBodies.a11.resize(N_RB_); rigidBodies.a12.resize(N_RB_);
	rigidBodies.a20.resize(N_RB_); rigidBodies.a21.resize(N_RB_); rigidBodies.a22.resize(N_RB_);
	if (N_RB_ == 0) { return; }

	GPU::Copy_DeviceToHost(rigidBodies.xCM.data(), d_xCMRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.yCM.data(), d_yCMRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.zCM.data(), d_zCMRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.xVel.data(), d_xVelRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.yVel.data(), d_yVelRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.zVel.data(), d_zVelRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.xOmega.data(), d_xOmegaRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.yOmega.data(), d_yOmegaRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.zOmega.data(), d_zOmegaRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.xAngMom.data(), d_xAngMomRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.yAngMom.data(), d_yAngMomRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.zAngMom.data(), d_zAngMomRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a00.data(), d_a00RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a01.data(), d_a01RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a02.data(), d_a02RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a10.data(), d_a10RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a11.data(), d_a11RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a12.data(), d_a12RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a20.data(), d_a20RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a21.data(), d_a21RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a22.data(), d_a22RB_.Data(), N_RB_, stream_);
	GPU::StreamSync(stream_);
}

bool SimBackend_GPU::ApplyRigidBodyStateFrom(
	const Sync::RigidBodies& rigidBodies)
{
	const auto bodySizeValid = [&rigidBodies](const auto& values)
	{
		return values.size() == rigidBodies.N_;
	};

	if (rigidBodies.N_ != N_RB_ ||
		!bodySizeValid(rigidBodies.xCM) ||
		!bodySizeValid(rigidBodies.yCM) ||
		!bodySizeValid(rigidBodies.zCM) ||
		!bodySizeValid(rigidBodies.xVel) ||
		!bodySizeValid(rigidBodies.yVel) ||
		!bodySizeValid(rigidBodies.zVel) ||
		!bodySizeValid(rigidBodies.xOmega) ||
		!bodySizeValid(rigidBodies.yOmega) ||
		!bodySizeValid(rigidBodies.zOmega) ||
		!bodySizeValid(rigidBodies.xAngMom) ||
		!bodySizeValid(rigidBodies.yAngMom) ||
		!bodySizeValid(rigidBodies.zAngMom) ||
		!bodySizeValid(rigidBodies.a00) ||
		!bodySizeValid(rigidBodies.a01) ||
		!bodySizeValid(rigidBodies.a02) ||
		!bodySizeValid(rigidBodies.a10) ||
		!bodySizeValid(rigidBodies.a11) ||
		!bodySizeValid(rigidBodies.a12) ||
		!bodySizeValid(rigidBodies.a20) ||
		!bodySizeValid(rigidBodies.a21) ||
		!bodySizeValid(rigidBodies.a22))
	{
		return false;
	}
	if (N_RB_ == 0) { return true; }

	GPU::Copy_HostToDevice(d_xCMRB_.Data(), rigidBodies.xCM.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yCMRB_.Data(), rigidBodies.yCM.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zCMRB_.Data(), rigidBodies.zCM.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_xVelRB_.Data(), rigidBodies.xVel.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yVelRB_.Data(), rigidBodies.yVel.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zVelRB_.Data(), rigidBodies.zVel.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_xOmegaRB_.Data(), rigidBodies.xOmega.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yOmegaRB_.Data(), rigidBodies.yOmega.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zOmegaRB_.Data(), rigidBodies.zOmega.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_xAngMomRB_.Data(), rigidBodies.xAngMom.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yAngMomRB_.Data(), rigidBodies.yAngMom.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zAngMomRB_.Data(), rigidBodies.zAngMom.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a00RB_.Data(), rigidBodies.a00.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a01RB_.Data(), rigidBodies.a01.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a02RB_.Data(), rigidBodies.a02.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a10RB_.Data(), rigidBodies.a10.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a11RB_.Data(), rigidBodies.a11.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a12RB_.Data(), rigidBodies.a12.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a20RB_.Data(), rigidBodies.a20.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a21RB_.Data(), rigidBodies.a21.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a22RB_.Data(), rigidBodies.a22.data(), N_RB_, stream_);
	UpdateRigidParticles();
	GPU::StreamSync(stream_);
	return true;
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
	const uint32_t N_sellChunks = SellChunkNumTotal(N_F_);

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
					h_nbrCountFF[i], h_nbrCountFB[i], h_nbrCountFR[i], nbrCountThreshold));
			}
		},
		tbb::auto_partitioner{});
	if (ownedOnly)
	{
		SynchronizeFluidParticleFlagsToHalos(
			nearSurfaceFlags, simParams.distHaloMode, *distributedFluidSolverSync);
	}

	auto& surfaceFlags = h_expSurfaceFlagsScratch_;
	surfaceFlags.assign(N_F_, 0);

	// only near-surface particles are traversed, each marking itself and its fluid neighbors
	// (equivalent to checking every particle for near-surface neighbors, since FF is symmetric)
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_F_),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			// neighbors of different near-surface particles overlap, so the marks are
			// written as relaxed atomic stores (plain byte stores, no synchronization)
			const auto Mark = [&](const uint32_t i) noexcept
			{
				std::atomic_ref<uint8_t>{ surfaceFlags[i] }.store(1, std::memory_order_relaxed);
			};

			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				if (nearSurfaceFlags[i] == 0) { continue; }

				Mark(i);

				const uint32_t N_FF = h_nbrCountFF[i];

				for (uint32_t k = 0; k < N_FF; k++)
				{
					Mark(ReadCompressedSell32Neighbor(
						h_nbrChunkOffsetsFF, h_nbrChunkBaseIdxFF, h_nbrChunkBaseIdx2FF,
						h_nbrChunkFormatFF,
						h_nbrListDelta16FF, h_nbrListAbs32FF,
						i, k));
				}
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
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrOffsetsRF_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrOffsetsRB_));
		Add(usageR, MemUsageOf_DeviceBuffer(d_nbrOffsetsRR_));

		// compressed SELL32 storage used for FF, FB, and FR neighbors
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
		listRF.N_usedBytes = N_totalRF_ * sizeof(uint32_t);
		listRF.N_allocBytes = static_cast<uint64_t>(d_nbrListRF_.Size()) * sizeof(uint32_t);
		Add(usageR, listRF);

		// RB neighbor list memory usage
		MemUsage listRB{};
		listRB.N_usedBytes = N_totalRB_ * sizeof(uint32_t);
		listRB.N_allocBytes = static_cast<uint64_t>(d_nbrListRB_.Size()) * sizeof(uint32_t);
		Add(usageR, listRB);

		// RR neighbor list memory usage
		MemUsage listRR{};
		listRR.N_usedBytes = N_totalRR_ * sizeof(uint32_t);
		listRR.N_allocBytes = static_cast<uint64_t>(d_nbrListRR_.Size()) * sizeof(uint32_t);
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

		Add(usage, MemUsageOf_DeviceBuffer(d_compactionMoves_));
		Add(usage, MemUsageOf_DeviceBuffer(d_newFluidLocalIdx_FromOldLocalIdx_));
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
		Add(usage, MemUsageOf_DeviceBuffer(d_idRB_));
		Add(usage, MemUsageOf_DeviceBuffer(d_particleOffsetsR_ByBody_));
		Add(usage, MemUsageOf_DeviceBuffer(d_particleLocalIdxsR_ByBody_));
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

	if (simParams.statGroupsEnabled[GetIdx(StatGroup::Density)] &&
		N_F > 0)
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

		GPU::Copy_DeviceToHost(&h_densityStats_, d_densityStats_.Data(), 1, stream_);
		GPU::StreamSync(stream_);

		partial.densRelErrorRawSum = h_densityStats_.sumRelErrRaw;
		partial.densRelErrorPosSum = h_densityStats_.sumRelErrPos;
		partial.densRelErrorAbsSum = h_densityStats_.sumRelErrAbs;
	}

	// --- [ velocity stats ] ------------------------------------------------------------------------

	if (simParams.statGroupsEnabled[GetIdx(StatGroup::Velocity)])
	{
		auto& velMag = partial.velMag;
		velMag.N = N_F;
		if (N_F > 0)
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

			GPU::Copy_DeviceToHost(&h_velocityStats_, d_velocityStats_.Data(), 1, stream_);
			GPU::StreamSync(stream_);

			velMag.sum = h_velocityStats_.velMagSum;
			velMag.min = h_velocityStats_.velMagMin;
			velMag.max = h_velocityStats_.velMagMax;
		}
	}

	benchmarksTracker_.StopBench(Bench::BenchOp::Statistics_Computation);
}

void SimBackend_GPU::UpdateRigidParticles()
{
	GPU::Launch_UpdateRigidParticles(
		d_bodyIdR_.Data(), d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
		d_xCMRB_.Data(), d_yCMRB_.Data(), d_zCMRB_.Data(),
		d_xVelRB_.Data(), d_yVelRB_.Data(), d_zVelRB_.Data(),
		d_xOmegaRB_.Data(), d_yOmegaRB_.Data(), d_zOmegaRB_.Data(),
		d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
		d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
		d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
		N_R_, N_RB_, stream_,
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
		d_xVelR_.Data(), d_yVelR_.Data(), d_zVelR_.Data());
}

void SimBackend_GPU::IntegrateRigidBodies(const float timeStep)
{
	GPU::Launch_IntegrateRigidBodies(
		timeStep, N_RB_, stream_,
		d_xCMRB_.Data(), d_yCMRB_.Data(), d_zCMRB_.Data(),
		d_xVelRB_.Data(), d_yVelRB_.Data(), d_zVelRB_.Data(),
		d_xOmegaRB_.Data(), d_yOmegaRB_.Data(), d_zOmegaRB_.Data(),
		d_xAngMomRB_.Data(), d_yAngMomRB_.Data(), d_zAngMomRB_.Data(),
		d_xForceRB_.Data(), d_yForceRB_.Data(), d_zForceRB_.Data(),
		d_xTorqueRB_.Data(), d_yTorqueRB_.Data(), d_zTorqueRB_.Data(),
		d_a00RB_.Data(), d_a01RB_.Data(), d_a02RB_.Data(),
		d_a10RB_.Data(), d_a11RB_.Data(), d_a12RB_.Data(),
		d_a20RB_.Data(), d_a21RB_.Data(), d_a22RB_.Data(),
		d_massInvRB_.Data(),
		d_iBodyInv00RB_.Data(), d_iBodyInv01RB_.Data(), d_iBodyInv02RB_.Data(),
		d_iBodyInv10RB_.Data(), d_iBodyInv11RB_.Data(), d_iBodyInv12RB_.Data(),
		d_iBodyInv20RB_.Data(), d_iBodyInv21RB_.Data(), d_iBodyInv22RB_.Data());
}

void SimBackend_GPU::ExecuteNeighborSearch(const SimParams& params, bool bench)
{
	if (N_F_ == 0 && N_R_ == 0)
	{
		N_totalFF_ = N_totalFB_ = N_totalFR_ = N_totalRF_ = N_totalRB_ = N_totalRR_ = 0;
		N_packedFF_ = N_packedFB_ = N_packedFR_ = 0;
		N_delta16FF_ = N_delta16FB_ = N_delta16FR_ = 0;
		N_abs32FF_ = N_abs32FB_ = N_abs32FR_ = 0;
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
		benchmarksTracker_.StopBench(Bench::BenchOp::ParticleData_Reordering);
	}

	if (bench)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Construction);
	}
	neighborSearch_->Construct(params);
	if (bench)
	{
		benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Construction);
	}

	if (bench)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Query);
	}
	neighborSearch_->Query_Count(params);
	FinalizeNeighborLists_Count();
	neighborSearch_->Query_Fill(params);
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
	if (N_F_ == 0 && !distributedStep) // empty serial sim
	{
		simStep_ += N_steps;
		simTime_ += N_steps * params.timeStep;

		return;
	}
	// distributed steps run on the step work configured after the latest particle redistribution
	if (distributedStep && !useDistributedStepWork_)
	{
		throw std::runtime_error("GPU distributed steps require configured step work after particle redistribution.");
	}

	const SolverConstants solverConstants = BuildSolverConstants(params.particleSizeF, params.restDensity);
	const bool computeFirstHaloLayerPressAcc =
		distributedStep && params.distHaloMode == Base::DistHaloMode::DoubleHalo;
	const uint32_t N_workF = distributedStep ? N_ownedF_ : N_F_;
	const uint32_t N_workR = distributedStep ? N_ownedR_ : N_R_;
	// distributed body gravity is added once, where the reduced body forces are integrated
	const glm::vec3 gravityRB = distributedStep ? glm::vec3{ 0.0f } : params.gravity;

	for (uint64_t step = 0; step < N_steps; step++)
	{
		GPU::ReloadConstants(params, stream_);

		if (N_RB_ > 0)
		{
			benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_StateUpdate);
			UpdateRigidParticles();
			GPU::StreamSync(stream_);
			benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_StateUpdate);
		}

		if (N_F_ > 0 || N_B_ > 0)
		{
			// --- [ particle data re-ordering ] -------------------------------------------------------

			benchmarksTracker_.StartBench(Bench::BenchOp::ParticleData_Reordering);
			neighborSearch_->DataReOrder_SolverStep(params);
			// update the synchronization plan for the reordered storage
			ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(computeFirstHaloLayerPressAcc);
			benchmarksTracker_.StopBench(Bench::BenchOp::ParticleData_Reordering);

			// --- [ neighbor search ] ------------------------------------------------------------------

			benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Construction);
			neighborSearch_->Construct(params);
			benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Construction);

			benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Query);
			neighborSearch_->Query_Count(params);
			FinalizeNeighborLists_Count();
			neighborSearch_->Query_Fill(params);
			benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Query);
		}
		else
		{
			// distributed rank without fluid and boundary particles, its rigid particles have no neighbors
			N_totalFF_ = N_totalFB_ = N_totalFR_ = N_totalRF_ = N_totalRB_ = N_totalRR_ = 0;
			N_packedFF_ = N_packedFB_ = N_packedFR_ = 0;
			N_delta16FF_ = N_delta16FB_ = N_delta16FR_ = 0;
			N_abs32FF_ = N_abs32FB_ = N_abs32FR_ = 0;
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

		benchmarksTracker_.StartBench(Bench::BenchOp::Density_Computation);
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

		GPU::StreamSync(stream_);
		benchmarksTracker_.StopBench(Bench::BenchOp::Density_Computation);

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
			benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_ForceAccumulation);
			GPU::Launch_ClearRigidForcesAndAddGravity(
				d_massRB_.Data(), d_massInvRB_.Data(),
				gravityRB.x, gravityRB.y, gravityRB.z,
				N_RB_, stream_,
				d_xForceRB_.Data(), d_yForceRB_.Data(), d_zForceRB_.Data(),
				d_xTorqueRB_.Data(), d_yTorqueRB_.Data(), d_zTorqueRB_.Data());
			GPU::StreamSync(stream_);
			benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_ForceAccumulation);
		}

		benchmarksTracker_.StartBench(Bench::BenchOp::NonPressure_Acceleration);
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

		GPU::StreamSync(stream_);
		benchmarksTracker_.StopBench(Bench::BenchOp::NonPressure_Acceleration);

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
			benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_ForceAccumulation);
			GPU::Launch_AccumulateRigidParticleNonPressureForces(
				d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
				d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
				d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
				d_xVelR_.Data(), d_yVelR_.Data(), d_zVelR_.Data(),
				d_volR_.Data(),
				d_nbrCountRF_.Data(), d_nbrOffsetsRF_.Data(), d_nbrListRF_.Data(),
				solverConstants.sizeInvF, solverConstants.sizeSquF,
				params.kernelRadiusSqu, solverConstants.cubicSplineAlpha,
				params.massF, params.viscosityB, N_workR, stream_,
				d_xForceR_.Data(), d_yForceR_.Data(), d_zForceR_.Data());
			GPU::StreamSync(stream_);
			benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_ForceAccumulation);
		}

		// --- [ source-term (density invariance) and diagonal elements ] -------------------------------

		benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_SourceAndDiagonal);
		const auto computeSourceAndDiagonal = [&](const uint32_t* const chunkIdxs, const uint32_t N_chunkIdxs)
		{
			GPU::Launch_SourceTermAndDiagonalElementAndPressureJacobiInit(
				d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
				d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
				d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
				d_xVelPredF_.Data(), d_yVelPredF_.Data(), d_zVelPredF_.Data(),
				d_xVelR_.Data(), d_yVelR_.Data(), d_zVelR_.Data(),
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

		GPU::StreamSync(stream_);
		benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_SourceAndDiagonal);

		if (distributedStep)
		{
			BeginFluidFieldSync(
				{ d_pressureF_.Data(), nullptr, nullptr }, 1, params.distHaloMode,
				Sim::FluidSolverSyncPhase::InitialPressure);
			computeSourceAndDiagonal(innerChunkIdxs, N_innerChunks);
			EndFluidFieldSync(Bench::BenchOp::Pressure_SourceAndDiagonal);
		}

		// --- [ relaxed Jacobi solver for pressure ] ---------------------------------------------------

		benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);

		// reset solver-related variables
		// (distributed ranks iterate on the global fluid particle count, so they all run the same iterations)
		const uint64_t N_globalF = distributedStep
			? distributedFluidSolverSync_->GetGlobalFluidParticleCount() : N_F_;
		N_solverIters_ = N_globalF > 0 ? 1 : 0;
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

		while (N_globalF > 0) // Jacobi iteration loop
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
				computePressureAcceleration(outerChunkIdxs, N_outerChunks, N_workF, nullptr);

				if (distributedStep)
				{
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
			const bool computeErrors = N_solverIters_ >= params.minSolverIters &&
				(params.solverTerminationCond != Base::SolverTerminationCond::FixedIters ||
				 TerminationConditionSatisfied(params));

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
				GPU::Copy_DeviceToHost(&errorSums, d_pressureSolveErrorSums_.Data(), 1, stream_);
				PressureSolveErrorSums innerErrorSums{};
				if (distributedStep)
				{
					GPU::Copy_DeviceToHost(&innerErrorSums, d_pressureSolveErrorSums_.Data() + 1, 1, stream_);
				}
				GPU::StreamSync(stream_);

				if (distributedStep)
				{
					errorSums.raw += innerErrorSums.raw;
					errorSums.pos += innerErrorSums.pos;
					errorSums.abs += innerErrorSums.abs;

					// make every rank use the same global convergence criterion
					errorSums = distributedFluidSolverSync_->GlobalizePressureSolveErrorSums(errorSums);
					const double N_globalF_inv = 1.0 / static_cast<double>(N_globalF);
					avgRelDensityErrorF_raw_ = static_cast<float>(errorSums.raw * N_globalF_inv);
					avgRelDensityErrorF_pos_ = static_cast<float>(errorSums.pos * N_globalF_inv);
					avgRelDensityErrorF_abs_ = static_cast<float>(errorSums.abs * N_globalF_inv);
				}
				else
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
		GPU::StreamSync(stream_);
		benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);

		// --- [ finalize pressure acceleration for integration ] ---------------------------------------

		benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_Acceleration);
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
			N_workF, N_B_, N_R_, nullptr, 0, nullptr, stream_,
			d_xAccPressF_.Data(), d_yAccPressF_.Data(), d_zAccPressF_.Data());

		GPU::StreamSync(stream_);
		benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_Acceleration);

		if (N_RB_ > 0)
		{
			benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_ForceAccumulation);
			GPU::Launch_AccumulateRigidParticlePressureForces(
				d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
				d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
				d_pressureF_.Data(),
				d_psiR_.Data(),
				d_nbrCountRF_.Data(), d_nbrOffsetsRF_.Data(), d_nbrListRF_.Data(),
				solverConstants.sizeInvF, params.kernelRadiusSqu, solverConstants.cubicSplineAlpha,
				params.restDensity, params.massF, params.pressGamma, N_workR, stream_,
				d_xForceR_.Data(), d_yForceR_.Data(), d_zForceR_.Data());

			// reduce rigid particle forces into body force and torque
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
				N_RB_, N_workR, stream_,
				d_xForceRB_.Data(), d_yForceRB_.Data(), d_zForceRB_.Data(),
				d_xTorqueRB_.Data(), d_yTorqueRB_.Data(), d_zTorqueRB_.Data());
			GPU::StreamSync(stream_);
			benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_ForceAccumulation);
		}

		// --- [ velocity and position updates ] --------------------------------------------------------

		// integrate owned fluid particles only in distributed steps
		benchmarksTracker_.StartBench(Bench::BenchOp::Particle_Integration);
		GPU::Launch_Integration(
			d_xVelPredF_.Data(), d_yVelPredF_.Data(), d_zVelPredF_.Data(),
			d_xAccPressF_.Data(), d_yAccPressF_.Data(), d_zAccPressF_.Data(),
			N_workF, N_B_, stream_,
			d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
			d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data());

		GPU::StreamSync(stream_);
		benchmarksTracker_.StopBench(Bench::BenchOp::Particle_Integration);

		// distributed rigid bodies are integrated after their forces are reduced across ranks
		if (N_RB_ > 0 && !distributedStep)
		{
			benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_StateUpdate);
			IntegrateRigidBodies(params.timeStep);
			UpdateRigidParticles();
			GPU::StreamSync(stream_);
			benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_StateUpdate);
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

	return satisfied;
}

bool SimBackend_GPU::ConfigureDistributedParticleLayout(
	const uint32_t N_ownedF,
	const uint32_t N_ownedB,
	const uint32_t N_ownedR)
{
	if (N_ownedF > N_F_ || N_ownedB > N_B_ || N_ownedR > N_R_)
	{
		SPDLOG_ERROR(
			"Invalid GPU distributed particle layout (owned fluid={}, boundary={}, rigid={}).",
			N_ownedF, N_ownedB, N_ownedR);
		return false;
	}

	N_ownedF_ = N_ownedF;
	N_ownedB_ = N_ownedB;
	N_ownedR_ = N_ownedR;
	useDistributedParticleLayout_ = true;
	return true;
}

void SimBackend_GPU::TakeFluidSolverSyncLocalIdxs(
	I_DistributedFluidSolverSync& distributedFluidSolverSync)
{
	for (const Base::DistHaloMode haloExtent :
		{ Base::DistHaloMode::SingleHalo, Base::DistHaloMode::DoubleHalo })
	{
		const uint8_t haloExtentIdx = Base::GetIdx(haloExtent);
		distributedFluidSolverSync.SwapFluidSyncLocalIdxs(
			haloExtent,
			solverSyncSendLocalIdxsF_[haloExtentIdx],
			solverSyncRecvLocalIdxsF_[haloExtentIdx]);

		// the device copies are the ones the solver sync works with
		const std::vector<uint32_t>& sendLocalIdxs = solverSyncSendLocalIdxsF_[haloExtentIdx];
		const std::vector<uint32_t>& recvLocalIdxs = solverSyncRecvLocalIdxsF_[haloExtentIdx];
		ReserveParticleFieldWithExtra(d_solverSyncSendLocalIdxsF_[haloExtentIdx],
			sendLocalIdxs.size(), 0, particleFieldExtraAllocCapacityPct_, stream_);
		ReserveParticleFieldWithExtra(d_solverSyncRecvLocalIdxsF_[haloExtentIdx],
			recvLocalIdxs.size(), 0, particleFieldExtraAllocCapacityPct_, stream_);
		GPU::Copy_HostToDevice(d_solverSyncSendLocalIdxsF_[haloExtentIdx].Data(),
			sendLocalIdxs.data(), sendLocalIdxs.size(), stream_);
		GPU::Copy_HostToDevice(d_solverSyncRecvLocalIdxsF_[haloExtentIdx].Data(),
			recvLocalIdxs.data(), recvLocalIdxs.size(), stream_);
	}
	GPU::StreamSync(stream_);
}

bool SimBackend_GPU::ConfigureDistributedStep(
	const std::vector<uint32_t>& outerLocalIdxsF,
	I_DistributedFluidSolverSync& distributedFluidSolverSync)
{
	if (!useDistributedParticleLayout_)
	{
		SPDLOG_ERROR("GPU distributed step work requires a configured particle layout.");
		return false;
	}

	#if defined(_DEBUG)
	// outer list range and order checks (debug builds only)
	const uint32_t N_outerF = static_cast<uint32_t>(outerLocalIdxsF.size());
	const auto isInvalidOuterIdx = [&](const uint32_t outerIdx)
	{
		return outerLocalIdxsF[outerIdx] >= N_ownedF_;
	};
	if (Check::CountViolations(0, N_outerF, isInvalidOuterIdx) != 0)
	{
		const uint32_t outerIdx = Check::FindFirstViolation(0, N_outerF, isInvalidOuterIdx);
		SPDLOG_ERROR(
			"Invalid outer fluid particle local index {}.",
			outerLocalIdxsF[outerIdx]);
		return false;
	}

	const auto isNotAscendingOuterIdx = [&](const uint32_t outerIdx)
	{
		return outerLocalIdxsF[outerIdx - 1] >= outerLocalIdxsF[outerIdx];
	};
	if (Check::CountViolations(1, N_outerF, isNotAscendingOuterIdx) != 0)
	{
		const uint32_t outerIdx = Check::FindFirstViolation(1, N_outerF, isNotAscendingOuterIdx);
		SPDLOG_ERROR(
			"Outer fluid particle local indices must be strictly ascending "
			"(outerIdx={}, localIdx={}, previousLocalIdx={}).",
			outerIdx, outerLocalIdxsF[outerIdx], outerLocalIdxsF[outerIdx - 1]);
		return false;
	}
	#endif

	// the outer and inner chunk lists are built from it after the next re-order
	N_outerF_ = static_cast<uint32_t>(outerLocalIdxsF.size());
	ReserveParticleFieldWithExtra(d_outerFluidParticleLocalIdxs_, N_outerF_, 0, particleFieldExtraAllocCapacityPct_, stream_);
	GPU::Copy_HostToDevice(d_outerFluidParticleLocalIdxs_.Data(), outerLocalIdxsF.data(), N_outerF_, stream_);
	GPU::StreamSync(stream_);

	distributedFluidSolverSync_ = &distributedFluidSolverSync;
	useDistributedStepWork_ = true;
	return true;
}

bool SimBackend_GPU::GetRigidBodyForceTorque(
	RigidBodyForceTorque& dst) const
{
	dst.Resize(N_RB_);
	if (N_RB_ == 0) { return true; }

	GPU::Copy_DeviceToHost(dst.xForce.data(), d_xForceRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.yForce.data(), d_yForceRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.zForce.data(), d_zForceRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.xTorque.data(), d_xTorqueRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.yTorque.data(), d_yTorqueRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.zTorque.data(), d_zTorqueRB_.Data(), N_RB_, stream_);
	GPU::StreamSync(stream_);
	return true;
}

bool SimBackend_GPU::ApplyRigidBodyForceTorque(
	const RigidBodyForceTorque& forceTorque,
	const float timeStep)
{
	const auto bodySizeValid = [this](const auto& values)
	{
		return values.size() == N_RB_;
	};

	if (!bodySizeValid(forceTorque.xForce) ||
		!bodySizeValid(forceTorque.yForce) ||
		!bodySizeValid(forceTorque.zForce) ||
		!bodySizeValid(forceTorque.xTorque) ||
		!bodySizeValid(forceTorque.yTorque) ||
		!bodySizeValid(forceTorque.zTorque))
	{
		return false;
	}
	if (N_RB_ == 0) { return true; }

	GPU::Copy_HostToDevice(d_xForceRB_.Data(), forceTorque.xForce.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yForceRB_.Data(), forceTorque.yForce.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zForceRB_.Data(), forceTorque.zForce.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_xTorqueRB_.Data(), forceTorque.xTorque.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yTorqueRB_.Data(), forceTorque.yTorque.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zTorqueRB_.Data(), forceTorque.zTorque.data(), N_RB_, stream_);

	benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_StateUpdate);
	IntegrateRigidBodies(timeStep);
	UpdateRigidParticles();
	GPU::StreamSync(stream_);
	benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_StateUpdate);
	return true;
}

void SimBackend_GPU::ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(
	const bool computeFirstHaloLayerPressAcc)
{
	if (!useDistributedStepWork_) { return; }

	// the neighbor search kept the inverted re-order, since the solver sync lists depend on it
	GPU::Launch_RemapFluidParticleLocalIdxs(
		d_newFluidLocalIdx_FromOldLocalIdx_.Data(), N_outerF_, stream_,
		d_outerFluidParticleLocalIdxs_.Data());
	for (uint32_t haloExtentIdx = 0; haloExtentIdx != solverSyncSendLocalIdxsF_.size(); haloExtentIdx++)
	{
		GPU::Launch_RemapFluidParticleLocalIdxs(
			d_newFluidLocalIdx_FromOldLocalIdx_.Data(),
			static_cast<uint32_t>(solverSyncSendLocalIdxsF_[haloExtentIdx].size()), stream_,
			d_solverSyncSendLocalIdxsF_[haloExtentIdx].Data());
		GPU::Launch_RemapFluidParticleLocalIdxs(
			d_newFluidLocalIdx_FromOldLocalIdx_.Data(),
			static_cast<uint32_t>(solverSyncRecvLocalIdxsF_[haloExtentIdx].size()), stream_,
			d_solverSyncRecvLocalIdxsF_[haloExtentIdx].Data());
	}

	BuildDistributedSolverChunkIdxs(computeFirstHaloLayerPressAcc);
}

void SimBackend_GPU::BuildDistributedSolverChunkIdxs(
	const bool computeFirstHaloLayerPressAcc)
{
	const uint32_t N_chunks = SellChunkNumTotal(N_F_);
	const uint32_t N_ownedChunks = SellChunkNumTotal(N_ownedF_);
	ReserveParticleFieldWithExtra(d_chunkFlagsScratch_, computeFirstHaloLayerPressAcc ? N_chunks : N_ownedChunks,
		0, particleFieldExtraAllocCapacityPct_, stream_);
	ReserveParticleFieldWithExtra(d_outerFluidChunkIdxs_, N_ownedChunks, 0, particleFieldExtraAllocCapacityPct_, stream_);
	ReserveParticleFieldWithExtra(d_innerFluidChunkIdxs_, N_ownedChunks, 0, particleFieldExtraAllocCapacityPct_, stream_);

	// pressure acceleration covers the owned prefix plus the single-halo receive list in DoubleHalo mode
	// (SingleHalo mode exchanges the pressure accelerations instead and builds neither list)
	N_pressureAccChunks_ = 0;
	if (computeFirstHaloLayerPressAcc)
	{
		const uint8_t singleHaloIdx = Base::GetIdx(Base::DistHaloMode::SingleHalo);
		ReserveParticleFieldWithExtra(d_pressureAccFluidParticleFlags_, N_F_, 0, particleFieldExtraAllocCapacityPct_, stream_);
		ReserveParticleFieldWithExtra(d_pressureAccChunkIdxs_, N_chunks, 0, particleFieldExtraAllocCapacityPct_, stream_);
		GPU::Launch_BuildPressureAccelerationChunkIdxs(
			d_solverSyncRecvLocalIdxsF_[singleHaloIdx].Data(),
			static_cast<uint32_t>(solverSyncRecvLocalIdxsF_[singleHaloIdx].size()), N_ownedF_, N_F_, stream_,
			d_chunkFlagsScratch_.Data(),
			d_pressureAccFluidParticleFlags_.Data(), d_pressureAccChunkIdxs_.Data(), N_pressureAccChunks_);
	}

	GPU::Launch_BuildDistributedSolverChunkIdxs(
		d_outerFluidParticleLocalIdxs_.Data(), N_outerF_, N_ownedF_, stream_,
		d_chunkFlagsScratch_.Data(),
		d_outerFluidChunkIdxs_.Data(), d_innerFluidChunkIdxs_.Data(),
		N_outerFluidChunks_, N_innerFluidChunks_);
}

void SimBackend_GPU::BeginFluidFieldSync(
	const std::array<float*, 3>& fields,
	const uint32_t N_fields,
	const Base::DistHaloMode haloExtent,
	const FluidSolverSyncPhase phase)
{
	const uint8_t haloExtentIdx = Base::GetIdx(haloExtent);
	const uint32_t N_sendLocalIdxs = static_cast<uint32_t>(solverSyncSendLocalIdxsF_[haloExtentIdx].size());
	const uint32_t N_recvLocalIdxs = static_cast<uint32_t>(solverSyncRecvLocalIdxsF_[haloExtentIdx].size());
	const uint64_t N_sendValues = static_cast<uint64_t>(N_fields) * N_sendLocalIdxs;
	const uint64_t N_recvValues = static_cast<uint64_t>(N_fields) * N_recvLocalIdxs;

	benchmarksTracker_.StartBench(Bench::BenchOp::Dist_HaloFieldExchange);
	ReserveParticleFieldWithExtra(d_solverSyncSendPayloadF_, N_sendValues, 0, particleFieldExtraAllocCapacityPct_, stream_);
	ReserveParticleFieldWithExtra(d_solverSyncRecvPayloadF_, N_recvValues, 0, particleFieldExtraAllocCapacityPct_, stream_);

	// fields are interleaved per particle, so every peer slice stays one contiguous range
	GPU::Launch_PackFluidSyncPayload(
		d_solverSyncSendLocalIdxsF_[haloExtentIdx].Data(), N_sendLocalIdxs,
		fields[0], fields[1], fields[2], N_fields, stream_,
		d_solverSyncSendPayloadF_.Data());
	GPU::StreamSync(stream_);

	// CUDA-aware MPI reads and writes the device payloads
	distributedFluidSolverSync_->BeginFluidHaloExchange(
		std::as_bytes(std::span<const float>(d_solverSyncSendPayloadF_.Data(), N_sendValues)),
		std::as_writable_bytes(std::span<float>(d_solverSyncRecvPayloadF_.Data(), N_recvValues)),
		haloExtent,
		phase);
	solverSyncPendingFieldsF_ = fields;
	N_solverSyncPendingFields_ = N_fields;
	solverSyncPendingHaloExtent_ = haloExtent;
	GPU::Check(cudaEventRecord(solverSyncInnerBegin_, stream_), "cudaEventRecord()");
	benchmarksTracker_.StopBench(Bench::BenchOp::Dist_HaloFieldExchange);
}

void SimBackend_GPU::EndFluidFieldSync(const Bench::BenchOp innerOp)
{
	const auto wallBegin = std::chrono::steady_clock::now();
	GPU::Check(cudaEventRecord(solverSyncInnerEnd_, stream_), "cudaEventRecord()");
	distributedFluidSolverSync_->EndFluidHaloExchange();

	// every halo slot is owned by exactly one peer, so the writes are disjoint
	const uint8_t haloExtentIdx = Base::GetIdx(solverSyncPendingHaloExtent_);
	const uint32_t N_recvLocalIdxs = static_cast<uint32_t>(solverSyncRecvLocalIdxsF_[haloExtentIdx].size());
	const uint32_t N_fields = N_solverSyncPendingFields_;
	GPU::Launch_UnpackFluidSyncPayload(
		d_solverSyncRecvLocalIdxsF_[haloExtentIdx].Data(), N_recvLocalIdxs,
		d_solverSyncRecvPayloadF_.Data(), N_fields, stream_,
		solverSyncPendingFieldsF_[0], solverSyncPendingFieldsF_[1], solverSyncPendingFieldsF_[2]);
	GPU::StreamSync(stream_);
	solverSyncPendingFieldsF_ = {};
	N_solverSyncPendingFields_ = 0;

	// inner kernel time on the device goes to its own operation, the exchange keeps the remaining wall time
	float innerMs = 0.0f;
	GPU::Check(cudaEventElapsedTime(&innerMs, solverSyncInnerBegin_, solverSyncInnerEnd_), "cudaEventElapsedTime()");
	const uint64_t wallNs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		std::chrono::steady_clock::now() - wallBegin).count());
	const uint64_t innerNs = std::min(wallNs, static_cast<uint64_t>(std::max(0.0, static_cast<double>(innerMs) * 1e6)));
	benchmarksTracker_.AddTimingSample(innerOp, innerNs);
	benchmarksTracker_.AddTimingSample(Bench::BenchOp::Dist_HaloFieldExchange, wallNs - innerNs);
}

void SimBackend_GPU::SynchronizeFluidParticleFlagsToHalos(
	std::vector<uint8_t>& flags,
	const Base::DistHaloMode haloExtent,
	I_DistributedFluidSolverSync& distributedFluidSolverSync) const
{
	// the current local indices live on the device, since they follow every re-order
	const uint8_t haloExtentIdx = Base::GetIdx(haloExtent);
	const uint64_t N_sendLocalIdxs = solverSyncSendLocalIdxsF_[haloExtentIdx].size();
	const uint64_t N_recvLocalIdxs = solverSyncRecvLocalIdxsF_[haloExtentIdx].size();
	std::vector<uint32_t>& localIdxs = h_solverSyncLocalIdxsScratch_;
	Base::ResizeGrowScratchVector(solverSyncSendFlagsF_, N_sendLocalIdxs);
	Base::ResizeGrowScratchVector(solverSyncRecvFlagsF_, N_recvLocalIdxs);

	Base::ResizeGrowScratchVector(localIdxs, N_sendLocalIdxs);
	GPU::Copy_DeviceToHost(localIdxs.data(), d_solverSyncSendLocalIdxsF_[haloExtentIdx].Data(), N_sendLocalIdxs, stream_);
	GPU::StreamSync(stream_);
	for (uint64_t i = 0; i != N_sendLocalIdxs; i++)
	{
		solverSyncSendFlagsF_[i] = flags[localIdxs[i]];
	}

	distributedFluidSolverSync.BeginFluidHaloExchange(
		std::as_bytes(std::span<const uint8_t>(solverSyncSendFlagsF_.data(), N_sendLocalIdxs)),
		std::as_writable_bytes(std::span<uint8_t>(solverSyncRecvFlagsF_.data(), N_recvLocalIdxs)),
		haloExtent,
		FluidSolverSyncPhase::ExportSurfaceFlags);
	distributedFluidSolverSync.EndFluidHaloExchange();

	Base::ResizeGrowScratchVector(localIdxs, N_recvLocalIdxs);
	GPU::Copy_DeviceToHost(localIdxs.data(), d_solverSyncRecvLocalIdxsF_[haloExtentIdx].Data(), N_recvLocalIdxs, stream_);
	GPU::StreamSync(stream_);
	for (uint64_t i = 0; i != N_recvLocalIdxs; i++)
	{
		flags[localIdxs[i]] = solverSyncRecvFlagsF_[i];
	}
}
