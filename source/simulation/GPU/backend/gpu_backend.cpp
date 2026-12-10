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
#include "source/simulation/distributed/fluid_solver_sync_lists.h"
#include "source/simulation/distributed/particle_routing.h"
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

	// appends the bytes of an array to a packed byte buffer and returns the byte offset the array starts at
	template <typename T>
	uint64_t AppendArrayBytes(
		std::vector<std::byte>& bytes,
		const std::vector<T>& values)
	{
		const uint64_t arrayBegin = bytes.size();
		const std::span<const std::byte> arrayBytes = std::as_bytes(std::span(values));
		bytes.insert(bytes.end(), arrayBytes.begin(), arrayBytes.end());
		return arrayBegin;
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

GPU::DomainDecompLookupDevice DomainDecompLookupDeviceData::Upload(
	const Dist::DomainDecompLookupData& data,
	const cudaStream_t stream)
{
	// halo extents as 6 floats per rank
	std::vector<float> h_haloExtentBounds(6 * data.haloExtentAABB_ByRank.size());
	for (uint64_t rank = 0; rank != data.haloExtentAABB_ByRank.size(); rank++)
	{
		const Dist::AABB& bounds = data.haloExtentAABB_ByRank[rank];
		float* const dst = h_haloExtentBounds.data() + 6 * rank;
		dst[0] = bounds.min.x; dst[1] = bounds.min.y; dst[2] = bounds.min.z;
		dst[3] = bounds.max.x; dst[4] = bounds.max.y; dst[5] = bounds.max.z;
	}

	// all arrays are packed back to back for a single copy
	// (the 8-byte SFC keys first, then arrays of 4-byte aligned values of a multiple of 4 bytes,
	// each one aligned behind the others)
	static_assert(sizeof(Dist::DomainDecompLookupOrbNode) % sizeof(float) == 0
		&& alignof(Dist::DomainDecompLookupOrbNode) == alignof(float));
	std::vector<std::byte> h_packedArrays;
	const uint64_t sfcFirstKeysBegin = AppendArrayBytes(h_packedArrays, data.sfcFirstKey_ByRank);
	const uint64_t splitPositionsBegin = AppendArrayBytes(h_packedArrays, data.splitPositions);
	const uint64_t xSplitPositionsBegin = AppendArrayBytes(h_packedArrays, data.xSplitPositions);
	const uint64_t zSplitPositionsBegin = AppendArrayBytes(h_packedArrays, data.zSplitPositions);
	const uint64_t orbNodesBegin = AppendArrayBytes(h_packedArrays, data.orbNodes);
	const uint64_t haloExtentBoundsBegin = AppendArrayBytes(h_packedArrays, h_haloExtentBounds);
	const uint64_t neighborRankOffsetsBegin = AppendArrayBytes(h_packedArrays, data.neighborRankOffsets_ByRank);
	const uint64_t neighborRanksBegin = AppendArrayBytes(h_packedArrays, data.neighborRanks);

	packedArrays.Resize(h_packedArrays.size());
	GPU::Copy_HostToDevice(packedArrays.Data(), h_packedArrays.data(), h_packedArrays.size(), stream);

	// the packed arrays are staged in a local vector
	GPU::StreamSync(stream);

	const std::byte* const d_packedArrays = packedArrays.Data();
	return
	{
		.method = data.method,
		.N_ranks = data.N_ranks,
		.splitAxis = data.splitAxis,
		.N_splitPositions = static_cast<int>(data.splitPositions.size()),
		.splitPositions = reinterpret_cast<const float*>(d_packedArrays + splitPositionsBegin),
		.N_sectionsX = data.N_sectionsX,
		.N_sectionsZ = data.N_sectionsZ,
		.xSplitPositions = reinterpret_cast<const float*>(d_packedArrays + xSplitPositionsBegin),
		.zSplitPositions = reinterpret_cast<const float*>(d_packedArrays + zSplitPositionsBegin),
		.orbNodes = reinterpret_cast<const Dist::DomainDecompLookupOrbNode*>(d_packedArrays + orbNodesBegin),
		.sfcOrigin = { data.sfcGrid.origin.x, data.sfcGrid.origin.y, data.sfcGrid.origin.z },
		.sfcCellLengthInv = data.sfcGrid.cellLengthInv,
		.N_sfcCells_ByAxis = { data.sfcGrid.N_cells_ByAxis[0], data.sfcGrid.N_cells_ByAxis[1], data.sfcGrid.N_cells_ByAxis[2] },
		.sfcKeyBits = data.sfcGrid.keyBits,
		.sfcStoredHaloRadius = data.sfcGrid.storedHaloRadius,
		.sfcFirstKey_ByRank = reinterpret_cast<const uint64_t*>(d_packedArrays + sfcFirstKeysBegin),
		.haloExtentBounds_ByRank = reinterpret_cast<const float*>(d_packedArrays + haloExtentBoundsBegin),
		.neighborRankOffsets_ByRank = reinterpret_cast<const uint32_t*>(d_packedArrays + neighborRankOffsetsBegin),
		.neighborRanks = reinterpret_cast<const int*>(d_packedArrays + neighborRanksBegin)
	};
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

void SimBackend_GPU::UploadDomainDecompLookup(
	const Dist::IDomainDecomp& domainDecomp)
{
	Dist::DomainDecompLookupData lookupData;
	domainDecomp.FillLookupData(lookupData);
	domainDecompLookup_ = d_domainDecompLookup_.Upload(lookupData, stream_);
}

bool SimBackend_GPU::RouteOwnedFluidParticles(
	const Dist::IDomainDecomp& domainDecomp,
	const int rank, const int N_ranks,
	const uint32_t N_ownedF, const uint32_t N_localF,
	const Dist::ParticleRouteOutputs& outputs,
	Dist::ParticleRoutingWorkBuffers& workBuffers,
	const float extraAllocCapacityPct,
	std::string* failMsg)
{
	// the host routing scratch stays unused, the device decides every route
	(void)workBuffers;

	if (N_localF != N_F_ || N_ownedF > N_localF)
	{
		if (failMsg) { *failMsg = "Fluid particle layout does not match the backend fluid particle count."; }
		return false;
	}

	return RouteOwnedParticlesOnDevice(
		d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF,
		domainDecomp, rank, N_ranks, outputs, extraAllocCapacityPct, "Fluid", failMsg);
}

bool SimBackend_GPU::RouteOwnedBoundaryParticles(
	const Dist::IDomainDecomp& domainDecomp,
	const int rank, const int N_ranks,
	const uint32_t N_ownedB, const uint32_t N_localB,
	const Dist::ParticleRouteOutputs& outputs,
	Dist::ParticleRoutingWorkBuffers& workBuffers,
	const float extraAllocCapacityPct,
	std::string* failMsg)
{
	// the host routing scratch stays unused, the device decides every route
	(void)workBuffers;

	if (N_localB != N_B_ || N_ownedB > N_localB)
	{
		if (failMsg) { *failMsg = "Boundary particle layout does not match the backend boundary particle count."; }
		return false;
	}

	return RouteOwnedParticlesOnDevice(
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(), N_ownedB,
		domainDecomp, rank, N_ranks, outputs, extraAllocCapacityPct, "Boundary", failMsg);
}

bool SimBackend_GPU::RouteOwnedRigidParticles(
	const Dist::IDomainDecomp& domainDecomp,
	const int rank, const int N_ranks,
	const uint32_t N_ownedR, const uint32_t N_localR,
	const Dist::ParticleRouteOutputs& outputs,
	Dist::ParticleRoutingWorkBuffers& workBuffers,
	const float extraAllocCapacityPct,
	std::string* failMsg)
{
	// the host routing scratch stays unused, the device decides every route
	(void)workBuffers;

	if (N_localR != N_R_ || N_ownedR > N_localR)
	{
		if (failMsg) { *failMsg = "Rigid particle layout does not match the backend rigid particle count."; }
		return false;
	}
	if (GPU::Launch_CountNonFinitePositions(d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(), N_ownedR, stream_) > 0)
	{
		if (failMsg) { *failMsg = "Rigid particle position is not finite."; }
		return false;
	}

	return RouteOwnedParticlesOnDevice(
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(), N_ownedR,
		domainDecomp, rank, N_ranks, outputs, extraAllocCapacityPct, "Rigid", failMsg);
}

bool SimBackend_GPU::RouteOwnedParticlesOnDevice(
	const float* xPos, const float* yPos, const float* zPos,
	const uint32_t N_owned,
	const Dist::IDomainDecomp& domainDecomp,
	const int rank, const int N_ranks,
	const Dist::ParticleRouteOutputs& outputs,
	const float extraAllocCapacityPct,
	const char* particleTypeName,
	std::string* failMsg)
{
	UploadDomainDecompLookup(domainDecomp);

	// decide the new owner and the halo destinations of every owned particle
	const float extraPct = particleFieldExtraAllocCapacityPct_;
	neighborSearch_->InvalidateReusableCellIds();
	EnsureNsSharedScratchCapacity(3ull * N_owned * sizeof(uint32_t));
	int* const d_routeOwnerRanks = reinterpret_cast<int*>(d_nsSharedScratch_.Data());
	uint32_t* const d_particleCountsScratch = reinterpret_cast<uint32_t*>(d_nsSharedScratch_.Data()) + N_owned;
	uint32_t* const d_particleCountEndsScratch = d_particleCountsScratch + N_owned;

	// particles inside the own box keep this rank without an owner lookup
	const Dist::AABB ownedExtentAABB =
		domainDecomp.SfcHilbertCellLookup() ? Dist::AABB{} : domainDecomp.OwnedExtentAABB(rank);
	GPU::Launch_ClassifyOwnedParticleRoutes(
		domainDecompLookup_,
		xPos, yPos, zPos,
		N_owned, rank, ownedExtentAABB, stream_,
		d_routeOwnerRanks, d_particleCountsScratch);

	uint32_t N_departing = 0;
	uint32_t N_outer = 0;
	uint32_t N_unroutable = 0;
	GPU::Launch_CountOwnedParticleRoutes(
		d_routeOwnerRanks, d_particleCountsScratch, N_owned, rank, stream_,
		N_departing, N_outer, N_unroutable);
	if (N_unroutable > 0)
	{
		if (failMsg) { *failMsg = std::string(particleTypeName) + " particle owner rank is out of range."; }
		return false;
	}

	// list the departing and the outer particles, then the halo routes of the outer ones
	ReserveParticleFieldWithExtra(d_routeDepartingLocalIdxs_, N_departing, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_routeDepartingOwnerRanks_, N_departing, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_routeOuterLocalIdxs_, N_outer, 0, extraPct, stream_);
	GPU::Launch_CollectOwnedParticleRoutes(
		d_routeOwnerRanks, d_particleCountsScratch, N_owned, rank, stream_,
		d_routeDepartingLocalIdxs_.Data(), d_routeDepartingOwnerRanks_.Data(), d_routeOuterLocalIdxs_.Data());

	uint32_t N_haloRoutes = 0;
	GPU::Launch_ScanCountsAtLocalIdxs(
		d_particleCountsScratch, d_routeOuterLocalIdxs_.Data(), N_outer, stream_,
		d_particleCountEndsScratch, N_haloRoutes);
	ReserveParticleFieldWithExtra(d_routeHaloDstRanks_, N_haloRoutes, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_routeHaloLocalIdxs_, N_haloRoutes, 0, extraPct, stream_);
	GPU::Launch_FillOwnedParticleHaloRoutes(
		domainDecompLookup_,
		xPos, yPos, zPos,
		d_routeOwnerRanks, d_routeOuterLocalIdxs_.Data(), N_outer, d_particleCountEndsScratch, stream_,
		d_routeHaloDstRanks_.Data(), d_routeHaloLocalIdxs_.Data());

	// download the routes, the outer fluid list follows from the solver sync lists instead of the outer flags
	h_routeDepartingLocalIdxs_.resize(N_departing);
	h_routeDepartingOwnerRanks_.resize(N_departing);
	h_routeHaloDstRanks_.resize(N_haloRoutes);
	h_routeHaloLocalIdxs_.resize(N_haloRoutes);
	GPU::Copy_DeviceToHost(h_routeDepartingLocalIdxs_.data(), d_routeDepartingLocalIdxs_.Data(), N_departing, stream_);
	GPU::Copy_DeviceToHost(h_routeDepartingOwnerRanks_.data(), d_routeDepartingOwnerRanks_.Data(), N_departing, stream_);
	GPU::Copy_DeviceToHost(h_routeHaloDstRanks_.data(), d_routeHaloDstRanks_.Data(), N_haloRoutes, stream_);
	GPU::Copy_DeviceToHost(h_routeHaloLocalIdxs_.data(), d_routeHaloLocalIdxs_.Data(), N_haloRoutes, stream_);
	GPU::StreamSync(stream_);

	// group the routes by destination, keeping the owned index order within each one
	// (counts indexed by [ dstRank ] for migration and [ N_ranks + dstRank ] for halos)
	std::vector<uint32_t>& routeCounts = h_routeCounts_ByDstRank_;
	routeCounts.assign(2 * static_cast<uint64_t>(N_ranks), 0);
	for (const int ownerRank : h_routeDepartingOwnerRanks_) { routeCounts[ownerRank]++; }
	for (const int haloRank : h_routeHaloDstRanks_) { routeCounts[N_ranks + haloRank]++; }

	outputs.N_keptOwned = N_owned - N_departing;
	outputs.ownedLocalIdxs_ByDstRank[rank].clear();
	outputs.haloLocalIdxs_ByDstRank[rank].clear();
	Base::ResizeScratchVector(outputs.localHaloLocalIdxs, routeCounts[N_ranks + rank], extraAllocCapacityPct);
	for (int dstRank = 0; dstRank != N_ranks; dstRank++)
	{
		if (dstRank == rank) { continue; }

		Base::ResizeScratchVector(
			outputs.ownedLocalIdxs_ByDstRank[dstRank], routeCounts[dstRank], extraAllocCapacityPct);
		Base::ResizeScratchVector(
			outputs.haloLocalIdxs_ByDstRank[dstRank], routeCounts[N_ranks + dstRank], extraAllocCapacityPct);
	}

	// the counts turn into write positions
	std::fill(routeCounts.begin(), routeCounts.end(), 0u);
	for (uint32_t departingIdx = 0; departingIdx != N_departing; departingIdx++)
	{
		const int ownerRank = h_routeDepartingOwnerRanks_[departingIdx];
		outputs.ownedLocalIdxs_ByDstRank[ownerRank][routeCounts[ownerRank]++] =
			h_routeDepartingLocalIdxs_[departingIdx];
	}
	for (uint32_t routeIdx = 0; routeIdx != N_haloRoutes; routeIdx++)
	{
		const int haloRank = h_routeHaloDstRanks_[routeIdx];
		const uint32_t localIdx = h_routeHaloLocalIdxs_[routeIdx];
		if (haloRank == rank)
		{
			outputs.localHaloLocalIdxs[routeCounts[N_ranks + rank]++] = localIdx;
		}
		else
		{
			outputs.haloLocalIdxs_ByDstRank[haloRank][routeCounts[N_ranks + haloRank]++] = localIdx;
		}
	}

	return true;
}

uint32_t PayloadSegmentDeviceStorage::UploadSendLocalIdxs(
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment,
	const float extraAllocCapacityPct,
	const cudaStream_t stream)
{
	// concatenate the local indices of all segments and upload them with the segment begins
	const uint64_t N_segments = localIdxs_BySegment.size();
	h_sendSegmentBegins.resize(N_segments + 1);
	h_packLocalIdxs.clear();
	for (uint64_t segmentIdx = 0; segmentIdx != N_segments; segmentIdx++)
	{
		const std::span<const uint32_t> localIdxs = localIdxs_BySegment[segmentIdx];
		h_sendSegmentBegins[segmentIdx + 1] =
			h_sendSegmentBegins[segmentIdx] + static_cast<uint32_t>(localIdxs.size());
		h_packLocalIdxs.insert(h_packLocalIdxs.end(), localIdxs.begin(), localIdxs.end());
	}
	const uint32_t N_total = h_sendSegmentBegins.back();
	ReserveParticleFieldWithExtra(packLocalIdxs, N_total, 0, extraAllocCapacityPct, stream);
	ReserveParticleFieldWithExtra(sendSegmentBegins, N_segments + 1, 0, extraAllocCapacityPct, stream);
	ReserveParticleFieldWithExtra(sendIds, N_total, 0, extraAllocCapacityPct, stream);
	ReserveParticleFieldWithExtra(sendFields, static_cast<uint64_t>(N_fields) * N_total, 0, extraAllocCapacityPct, stream);
	GPU::Copy_HostToDevice(packLocalIdxs.Data(), h_packLocalIdxs.data(), N_total, stream);
	GPU::Copy_HostToDevice(sendSegmentBegins.Data(), h_sendSegmentBegins.data(), N_segments + 1, stream);
	return N_total;
}

void PayloadSegmentDeviceStorage::ReserveReceives(
	const std::span<const uint32_t> N_particles_BySegment,
	const float extraAllocCapacityPct,
	const cudaStream_t stream)
{
	const uint64_t N_segments = N_particles_BySegment.size();
	h_recvSegmentBegins.resize(N_segments + 1);
	for (uint64_t segmentIdx = 0; segmentIdx != N_segments; segmentIdx++)
	{
		h_recvSegmentBegins[segmentIdx + 1] = h_recvSegmentBegins[segmentIdx] + N_particles_BySegment[segmentIdx];
	}
	const uint32_t N_total = h_recvSegmentBegins.back();
	ReserveParticleFieldWithExtra(recvIds, N_total, 0, extraAllocCapacityPct, stream);
	ReserveParticleFieldWithExtra(recvFields, static_cast<uint64_t>(N_fields) * N_total, 0, extraAllocCapacityPct, stream);
}

PayloadSegmentBytes PayloadSegmentDeviceStorage::SendSegment(
	const uint32_t segmentIdx)
{
	const uint64_t segmentBegin = h_sendSegmentBegins[segmentIdx];
	const uint64_t N = h_sendSegmentBegins[segmentIdx + 1] - segmentBegin;
	return
	{
		.ids = std::span<std::byte>(
			reinterpret_cast<std::byte*>(sendIds.Data() + segmentBegin), N * sizeof(uint64_t)),
		.fields = std::span<std::byte>(
			reinterpret_cast<std::byte*>(sendFields.Data() + N_fields * segmentBegin), N_fields * N * sizeof(float))
	};
}

PayloadSegmentBytes PayloadSegmentDeviceStorage::RecvSegment(
	const uint32_t segmentIdx)
{
	const uint64_t segmentBegin = h_recvSegmentBegins[segmentIdx];
	const uint64_t N = h_recvSegmentBegins[segmentIdx + 1] - segmentBegin;
	return
	{
		.ids = std::span<std::byte>(
			reinterpret_cast<std::byte*>(recvIds.Data() + segmentBegin), N * sizeof(uint64_t)),
		.fields = std::span<std::byte>(
			reinterpret_cast<std::byte*>(recvFields.Data() + N_fields * segmentBegin), N_fields * N * sizeof(float))
	};
}

void SimBackend_GPU::PackFluidRedistributionPayloads(
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment)
{
	PayloadSegmentDeviceStorage& payloads = redistPayloadsF_;
	const uint32_t N_total = payloads.UploadSendLocalIdxs(localIdxs_BySegment, particleFieldExtraAllocCapacityPct_, stream_);
	GPU::Launch_PackFluidPayloadSegments(
		payloads.packLocalIdxs.Data(), N_total,
		payloads.sendSegmentBegins.Data(), static_cast<uint32_t>(localIdxs_BySegment.size()),
		d_idF_.Data(),
		d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
		d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
		d_pressureF_.Data(),
		stream_,
		payloads.sendIds.Data(), payloads.sendFields.Data());

	// MPI reads the packed payloads right after
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::ReserveFluidRedistributionReceives(
	const std::span<const uint32_t> N_particles_BySegment)
{
	redistPayloadsF_.ReserveReceives(N_particles_BySegment, particleFieldExtraAllocCapacityPct_, stream_);
}

PayloadSegmentBytes SimBackend_GPU::GetFluidRedistributionSendSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsF_.SendSegment(segmentIdx);
}

PayloadSegmentBytes SimBackend_GPU::GetFluidRedistributionRecvSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsF_.RecvSegment(segmentIdx);
}

void SimBackend_GPU::PackBoundaryRedistributionPayloads(
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment)
{
	PayloadSegmentDeviceStorage& payloads = redistPayloadsB_;
	const uint32_t N_total = payloads.UploadSendLocalIdxs(localIdxs_BySegment, particleFieldExtraAllocCapacityPct_, stream_);
	GPU::Launch_PackBoundaryPayloadSegments(
		payloads.packLocalIdxs.Data(), N_total,
		payloads.sendSegmentBegins.Data(), static_cast<uint32_t>(localIdxs_BySegment.size()),
		d_idB_.Data(),
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
		d_volB_.Data(), d_psiB_.Data(),
		stream_,
		payloads.sendIds.Data(), payloads.sendFields.Data());

	// MPI reads the packed payloads right after
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::ReserveBoundaryRedistributionReceives(
	const std::span<const uint32_t> N_particles_BySegment)
{
	redistPayloadsB_.ReserveReceives(N_particles_BySegment, particleFieldExtraAllocCapacityPct_, stream_);
}

PayloadSegmentBytes SimBackend_GPU::GetBoundaryRedistributionSendSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsB_.SendSegment(segmentIdx);
}

PayloadSegmentBytes SimBackend_GPU::GetBoundaryRedistributionRecvSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsB_.RecvSegment(segmentIdx);
}

void SimBackend_GPU::PackRigidRedistributionPayloads(
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment)
{
	PayloadSegmentDeviceStorage& payloads = redistPayloadsR_;
	const uint32_t N_total = payloads.UploadSendLocalIdxs(localIdxs_BySegment, particleFieldExtraAllocCapacityPct_, stream_);
	GPU::Launch_PackRigidPayloadSegments(
		payloads.packLocalIdxs.Data(), N_total,
		payloads.sendSegmentBegins.Data(), static_cast<uint32_t>(localIdxs_BySegment.size()),
		d_idR_.Data(),
		d_bodyIdR_.Data(),
		d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
		d_volR_.Data(), d_psiR_.Data(),
		stream_,
		payloads.sendIds.Data(), payloads.sendFields.Data());

	// MPI reads the packed payloads right after
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::ReserveRigidRedistributionReceives(
	const std::span<const uint32_t> N_particles_BySegment)
{
	redistPayloadsR_.ReserveReceives(N_particles_BySegment, particleFieldExtraAllocCapacityPct_, stream_);
}

PayloadSegmentBytes SimBackend_GPU::GetRigidRedistributionSendSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsR_.SendSegment(segmentIdx);
}

PayloadSegmentBytes SimBackend_GPU::GetRigidRedistributionRecvSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsR_.RecvSegment(segmentIdx);
}

void SimBackend_GPU::BuildOwnedRepartitionProfile(
	const Dist::DomainDecompProfileBinning& binning,
	const uint32_t N_ownedF, const uint32_t N_ownedB, const uint32_t N_ownedR,
	Dist::DomainDecompRepartitionProfile& profile)
{
	if (N_ownedF > N_F_ || N_ownedB > N_B_ || N_ownedR > N_R_)
	{
		throw std::runtime_error("Owned particle counts exceed the backend particle counts.");
	}

	// bin the owned particles of every particle type, the rigid ones by their world positions
	Dist::ValidateProfileBinning(binning);
	Dist::ResetRepartitionProfile(binning, profile);
	AccumulateRepartitionProfileOnDevice(
		d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF,
		binning, profile.ownedFluidByUnit, "fluid");
	AccumulateRepartitionProfileOnDevice(
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(), N_ownedB,
		binning, profile.ownedBoundaryByUnit, "boundary");
	AccumulateRepartitionProfileOnDevice(
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(), N_ownedR,
		binning, profile.ownedRigidByUnit, "rigid");
}

void SimBackend_GPU::AccumulateRepartitionProfileOnDevice(
	const float* xPos, const float* yPos, const float* zPos,
	const uint32_t N_owned,
	const Dist::DomainDecompProfileBinning& binning,
	std::vector<uint64_t>& profileByUnit,
	const char* particleTypeName)
{
	if (GPU::Launch_CountNonFinitePositions(xPos, yPos, zPos, N_owned, stream_) > 0)
	{
		throw std::runtime_error(
			std::string("Cannot build a repartition profile from an invalid ") +
			particleTypeName + " particle position.");
	}

	// count on the device, then download the bins
	const uint64_t N_bins = binning.BinCount();
	d_repartitionProfileScratch_.Resize(N_bins);
	GPU::MemsetZero(d_repartitionProfileScratch_.Data(), N_bins, stream_);
	GPU::Launch_AccumulateRepartitionProfile(
		xPos, yPos, zPos, N_owned, binning, stream_, d_repartitionProfileScratch_.Data());
	GPU::Copy_DeviceToHost(profileByUnit.data(), d_repartitionProfileScratch_.Data(), N_bins, stream_);
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::ApplyParticleRedistribution(
	const FluidRedistributionMutation& mutationF,
	const BoundaryRedistributionMutation* mutationB,
	const RigidRedistributionMutation& mutationR,
	const SimParams& params)
{
	(void)params;

	const bool redistributeParticlesB = mutationB != nullptr;
	if (!redistributeParticlesB && !useDistributedParticleLayout_)
	{
		throw std::runtime_error(
			"Particle redistribution without boundary mutation requires a configured particle layout.");
	}
	const PayloadSegmentDeviceStorage& payloadsF = redistPayloadsF_;
	const PayloadSegmentDeviceStorage& payloadsB = redistPayloadsB_;
	const PayloadSegmentDeviceStorage& payloadsR = redistPayloadsR_;
	if (payloadsF.h_sendSegmentBegins.size() < 2 || payloadsR.h_sendSegmentBegins.size() < 2 ||
		(redistributeParticlesB && payloadsB.h_sendSegmentBegins.size() < 2))
	{
		throw std::runtime_error("Particle redistribution payloads have to be packed before the mutation.");
	}
	if (mutationF.N_owned != mutationF.N_retained + payloadsF.N_recvOwned())
	{
		throw std::runtime_error("Fluid redistribution mutation does not match the received fluid payloads.");
	}
	if (redistributeParticlesB && mutationB->N_owned != mutationB->N_retained + payloadsB.N_recvOwned())
	{
		throw std::runtime_error("Boundary redistribution mutation does not match the received boundary payloads.");
	}
	if (mutationR.N_owned != mutationR.N_retained + payloadsR.N_recvOwned())
	{
		throw std::runtime_error("Rigid redistribution mutation does not match the received rigid payloads.");
	}
	const uint32_t N_appendedF = payloadsF.N_recv() + payloadsF.N_localHalo();
	const uint32_t N_finalF = mutationF.N_retained + N_appendedF;
	const uint32_t N_finalB = redistributeParticlesB
		? mutationB->N_retained + payloadsB.N_recv() + payloadsB.N_localHalo()
		: N_B_;
	const uint32_t N_finalR = mutationR.N_retained + payloadsR.N_recv() + payloadsR.N_localHalo();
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

	// append received owners, local halos, and received halos after the retained fluid prefix
	const uint32_t fluidAppendBegin = mutationF.N_retained;
	uint32_t fluidAppendLocalIdx = fluidAppendBegin;
	const auto appendFluidPayloadSegment = [&](const uint64_t* ids, const float* fields, const uint32_t N)
	{
		GPU::Launch_AppendFluidPayloadSegment(
			ids, fields, N, fluidAppendLocalIdx, stream_,
			d_idF_.Data(),
			d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
			d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
			d_pressureF_.Data());
		fluidAppendLocalIdx += N;
	};
	const auto appendFluidRecvSegments = [&](const uint32_t beginSegmentIdx, const uint32_t endSegmentIdx)
	{
		for (uint32_t segmentIdx = beginSegmentIdx; segmentIdx != endSegmentIdx; segmentIdx++)
		{
			const uint32_t segmentBegin = payloadsF.h_recvSegmentBegins[segmentIdx];
			appendFluidPayloadSegment(
				payloadsF.RecvIdsAt(segmentBegin), payloadsF.RecvFieldsOf(segmentIdx),
				payloadsF.h_recvSegmentBegins[segmentIdx + 1] - segmentBegin);
		}
	};
	appendFluidRecvSegments(0, payloadsF.N_recvSegments() / 2);
	appendFluidPayloadSegment(
		payloadsF.sendIds.Data() + payloadsF.LocalHaloBegin(),
		payloadsF.sendFields.Data() + N_FLUID_PAYLOAD_FIELDS * static_cast<uint64_t>(payloadsF.LocalHaloBegin()),
		payloadsF.N_localHalo());
	appendFluidRecvSegments(payloadsF.N_recvSegments() / 2, payloadsF.N_recvSegments());

	// velPred, accPress, sourceTerm, diagElem, and density are not transferred, the next solver step writes them first
	// (zeroed to keep reallocated device memory defined)
	GPU::MemsetZero(d_xVelPredF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_yVelPredF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_zVelPredF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_xAccPressF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_yAccPressF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_zAccPressF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_sourceTermF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_diagElemF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_densityF_.Data() + fluidAppendBegin, N_appendedF, stream_);

	if (redistributeParticlesB)
	{
		// append received owners, local halos, and received halos after the retained boundary prefix
		uint32_t boundaryAppendLocalIdx = mutationB->N_retained;
		const auto appendBoundaryPayloadSegment = [&](const uint64_t* ids, const float* fields, const uint32_t N)
		{
			GPU::Launch_AppendBoundaryPayloadSegment(
				ids, fields, N, boundaryAppendLocalIdx, stream_,
				d_idB_.Data(),
				d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
				d_volB_.Data(), d_psiB_.Data());
			boundaryAppendLocalIdx += N;
		};
		const auto appendBoundaryRecvSegments = [&](const uint32_t beginSegmentIdx, const uint32_t endSegmentIdx)
		{
			for (uint32_t segmentIdx = beginSegmentIdx; segmentIdx != endSegmentIdx; segmentIdx++)
			{
				const uint32_t segmentBegin = payloadsB.h_recvSegmentBegins[segmentIdx];
				appendBoundaryPayloadSegment(
					payloadsB.RecvIdsAt(segmentBegin), payloadsB.RecvFieldsOf(segmentIdx),
					payloadsB.h_recvSegmentBegins[segmentIdx + 1] - segmentBegin);
			}
		};
		appendBoundaryRecvSegments(0, payloadsB.N_recvSegments() / 2);
		appendBoundaryPayloadSegment(
			payloadsB.sendIds.Data() + payloadsB.LocalHaloBegin(),
			payloadsB.sendFields.Data() + N_BOUNDARY_PAYLOAD_FIELDS * static_cast<uint64_t>(payloadsB.LocalHaloBegin()),
			payloadsB.N_localHalo());
		appendBoundaryRecvSegments(payloadsB.N_recvSegments() / 2, payloadsB.N_recvSegments());
	}

	// append received owners, local halos, and received halos after the retained rigid prefix
	uint32_t rigidAppendLocalIdx = mutationR.N_retained;
	const auto appendRigidPayloadSegment = [&](const uint64_t* ids, const float* fields, const uint32_t N)
	{
		GPU::Launch_AppendRigidPayloadSegment(
			ids, fields, N, rigidAppendLocalIdx, stream_,
			d_idR_.Data(),
			d_bodyIdR_.Data(),
			d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
			d_volR_.Data(), d_psiR_.Data());
		rigidAppendLocalIdx += N;
	};
	const auto appendRigidRecvSegments = [&](const uint32_t beginSegmentIdx, const uint32_t endSegmentIdx)
	{
		for (uint32_t segmentIdx = beginSegmentIdx; segmentIdx != endSegmentIdx; segmentIdx++)
		{
			const uint32_t segmentBegin = payloadsR.h_recvSegmentBegins[segmentIdx];
			appendRigidPayloadSegment(
				payloadsR.RecvIdsAt(segmentBegin), payloadsR.RecvFieldsOf(segmentIdx),
				payloadsR.h_recvSegmentBegins[segmentIdx + 1] - segmentBegin);
		}
	};
	appendRigidRecvSegments(0, payloadsR.N_recvSegments() / 2);
	appendRigidPayloadSegment(
		payloadsR.sendIds.Data() + payloadsR.LocalHaloBegin(),
		payloadsR.sendFields.Data() + N_RIGID_PAYLOAD_FIELDS * static_cast<uint64_t>(payloadsR.LocalHaloBegin()),
		payloadsR.N_localHalo());
	appendRigidRecvSegments(payloadsR.N_recvSegments() / 2, payloadsR.N_recvSegments());

	// rebuild body membership of the owned rigid particles, which carry the rigid forces of a distributed step
	// (the body attachments of the appended rigid particles are checked first)
	const uint32_t N_ownedR = mutationR.N_owned;
	if (GPU::Launch_CountInvalidRigidBodyAttachments(
		d_bodyIdR_.Data() + mutationR.N_retained, N_R_ - mutationR.N_retained, N_RB_, stream_) > 0)
	{
		throw std::runtime_error("Invalid GPU rigid particle attachment.");
	}
	neighborSearch_->InvalidateReusableCellIds();
	EnsureNsSharedScratchCapacity(static_cast<uint64_t>(N_ownedR) * sizeof(uint32_t));
	GPU::Launch_BuildRigidParticleIndicesByBody(
		d_bodyIdR_.Data(), N_ownedR, N_RB_, stream_,
		reinterpret_cast<uint32_t*>(d_nsSharedScratch_.Data()),
		d_particleOffsetsR_ByBody_.Data(), d_particleLocalIdxsR_ByBody_.Data());
	UpdateRigidParticles();

	// publish the rebuilt [ owned ][ halo ] layout and clear step work configured for the old one
	useDistributedParticleLayout_ = true;
	N_ownedF_ = mutationF.N_owned;
	if (redistributeParticlesB) { N_ownedB_ = mutationB->N_owned; }
	N_ownedR_ = mutationR.N_owned;
	N_solverSyncSendLocalIdxsF_[0] = 0;
	N_solverSyncSendLocalIdxsF_[1] = 0;
	N_solverSyncRecvLocalIdxsF_[0] = 0;
	N_solverSyncRecvLocalIdxsF_[1] = 0;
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
	rigidBodies.stopTimeLeft.resize(N_RB_);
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
	GPU::Copy_DeviceToHost(rigidBodies.stopTimeLeft.data(), d_stopTimeLeftRB_.Data(), N_RB_, stream_);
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
		!bodySizeValid(rigidBodies.a22) ||
		!bodySizeValid(rigidBodies.stopTimeLeft))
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
	GPU::Copy_HostToDevice(d_stopTimeLeftRB_.Data(), rigidBodies.stopTimeLeft.data(), N_RB_, stream_);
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

	// each packed particle checks itself and its fluid neighbors for a near-surface particle
	// (distributed halo particles carry near-surface flags, but no neighbor lists to mark from)
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_packF),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				bool wanted = nearSurfaceFlags[i] != 0;
				const uint32_t N_FF = h_nbrCountFF[i];

				for (uint32_t k = 0; k < N_FF && !wanted; k++)
				{
					wanted = nearSurfaceFlags[ReadCompressedSell32Neighbor(
						h_nbrChunkOffsetsFF, h_nbrChunkBaseIdxFF, h_nbrChunkBaseIdx2FF,
						h_nbrChunkFormatFF,
						h_nbrListDelta16FF, h_nbrListAbs32FF,
						i, k)] != 0;
				}

				surfaceFlags[i] = static_cast<uint8_t>(wanted);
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
		Add(usage, MemUsageOf_Vector(h_routeDepartingLocalIdxs_));
		Add(usage, MemUsageOf_Vector(h_routeDepartingOwnerRanks_));
		Add(usage, MemUsageOf_Vector(h_routeHaloDstRanks_));
		Add(usage, MemUsageOf_Vector(h_routeHaloLocalIdxs_));
		Add(usage, MemUsageOf_Vector(h_routeCounts_ByDstRank_));
		for (const PayloadSegmentDeviceStorage* payloads : { &redistPayloadsF_, &redistPayloadsB_, &redistPayloadsR_ })
		{
			Add(usage, MemUsageOf_Vector(payloads->h_packLocalIdxs));
			Add(usage, MemUsageOf_Vector(payloads->h_sendSegmentBegins));
			Add(usage, MemUsageOf_Vector(payloads->h_recvSegmentBegins));
		}
		Add(usage, MemUsageOf_Vector(h_syncBounds_));
		Add(usage, MemUsageOf_Vector(h_syncBucketCounts_));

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
		Add(usage, MemUsageOf_DeviceBuffer(d_domainDecompLookup_.packedArrays));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeDepartingLocalIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeDepartingOwnerRanks_));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeOuterLocalIdxs_));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeHaloDstRanks_));
		Add(usage, MemUsageOf_DeviceBuffer(d_routeHaloLocalIdxs_));
		for (const PayloadSegmentDeviceStorage* payloads : { &redistPayloadsF_, &redistPayloadsB_, &redistPayloadsR_ })
		{
			Add(usage, MemUsageOf_DeviceBuffer(payloads->packLocalIdxs));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->sendSegmentBegins));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->sendIds));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->sendFields));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->recvIds));
			Add(usage, MemUsageOf_DeviceBuffer(payloads->recvFields));
		}
		Add(usage, MemUsageOf_DeviceBuffer(d_repartitionProfileScratch_));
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
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.indicesRB));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.offsetsBR));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.indicesBR));
		Add(usage, MemUsageOf_DeviceBuffer(rigidBoundaryContactNeighbors_.sortKeysBR));
		Add(usage, MemUsageOf_DeviceBuffer(d_N_contactsB_ByBody_));
		Add(usage, MemUsageOf_DeviceBuffer(d_N_rigidContacts_));
		Add(usage, MemUsageOf_DeviceBuffer(d_rigidContactDensityErrorPartials_));
		Add(usage, MemUsageOf_DeviceBuffer(d_rigidContactDensityErrorSum_));
		Add(usage, MemUsageOf_DeviceBuffer(d_rigidContactErrorFlags_));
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
	d_xVelPredR_.Resize(N_R_);
	d_yVelPredR_.Resize(N_R_);
	d_zVelPredR_.Resize(N_R_);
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

void SimBackend_GPU::SolveRigidContacts(const SimParams& params)
{
	if (!std::isfinite(params.rigidContactDensityDevTarget) ||
		params.rigidContactDensityDevTarget <= 0.0f ||
		params.rigidContactMaxSolverIters == 0)
	{
		throw std::runtime_error("Invalid GPU rigid contact solver tolerance or iteration limit.");
	}
	const bool previouslyConverged = rigidContactReport_.converged;
	rigidContactReport_ = {};
	const bool hasContact = N_totalRB_ > 0 || N_totalRR_ > 0;
	if (!hasContact) { return; }

	const auto reserve = [](auto& buffer, const uint64_t N) { if (buffer.Size() < N) { buffer.Resize(N); } };
	auto& contactStorage = rigidBoundaryContactNeighbors_;
	uint32_t N_contactB = 0;
	if (N_totalRB_ > 0)
	{
		reserve(contactStorage.countsB, N_B_);
		reserve(contactStorage.contactIdxsB, N_B_);
		N_contactB = GPU::Launch_CountRigidBoundaryNeighbors(
			d_nbrCountRB_.Data(), d_nbrOffsetsRB_.Data(), d_nbrListRB_.Data(),
			N_R_, N_B_, stream_,
			contactStorage.countsB.Data(), contactStorage.contactIdxsB.Data());
	}
	reserve(contactStorage.localIdxsB, N_contactB);
	reserve(contactStorage.indicesRB, N_totalRB_);
	reserve(contactStorage.offsetsBR, static_cast<uint64_t>(N_contactB) + 1);
	reserve(contactStorage.indicesBR, N_totalRB_);
	reserve(contactStorage.sortKeysBR, N_totalRB_);
	GPU::Launch_BuildRigidBoundaryNeighbors(
		d_nbrCountRB_.Data(), d_nbrOffsetsRB_.Data(), d_nbrListRB_.Data(),
		contactStorage.countsB.Data(), contactStorage.contactIdxsB.Data(),
		N_R_, N_B_, N_contactB, N_totalRB_, stream_,
		contactStorage.localIdxsB.Data(), contactStorage.indicesRB.Data(),
		contactStorage.offsetsBR.Data(), contactStorage.indicesBR.Data(),
		contactStorage.sortKeysBR.Data());
	reserve(d_densityContactB_, N_contactB);
	reserve(d_diagElemContactB_, N_contactB);
	reserve(d_pressureContactB_, N_contactB);
	reserve(d_sourceTermContactB_, N_contactB);
	reserve(d_densityErrorContactB_, N_contactB);
	reserve(d_jacobiOmegaContactB_, N_contactB);

	GPU::RigidBoundaryContactNeighbors contactNeighbors;
	contactNeighbors.nbrCountRR = d_nbrCountRR_.Data();
	contactNeighbors.nbrOffsetsRR = d_nbrOffsetsRR_.Data();
	contactNeighbors.nbrListRR = d_nbrListRR_.Data();
	contactNeighbors.nbrCountRB = d_nbrCountRB_.Data();
	contactNeighbors.nbrOffsetsRB = d_nbrOffsetsRB_.Data();
	contactNeighbors.localIdxsB = contactStorage.localIdxsB.Data();
	contactNeighbors.indicesRB = contactStorage.indicesRB.Data();
	contactNeighbors.offsetsBR = contactStorage.offsetsBR.Data();
	contactNeighbors.indicesBR = contactStorage.indicesBR.Data();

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
	reserve(d_N_contactsB_ByBody_, N_RB_);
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
		d_particleOffsetsR_ByBody_.Data(),
		d_particleLocalIdxsR_ByBody_.Data(),
		d_bodyIdR_.Data(), d_massInvRB_.Data(),
		contactStorage.offsetsBR.Data(), contactStorage.indicesBR.Data(),
		d_diagElemContactB_.Data(),
		N_RB_,
		N_contactB,
		stream_,
		d_jacobiOmegaContactR_.Data(), d_jacobiOmegaContactB_.Data(),
		d_N_contactsB_ByBody_.Data(), d_N_rigidContacts_.Data());

	// source motion includes external and fluid forces, but no contact forces
	PredictRigidBodies(params.timeStep);
	PredictRigidParticleVelocities();
	GPU::Launch_RigidContactDensityError(
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
		d_volR_.Data(), d_volB_.Data(),
		d_xVelPredR_.Data(), d_yVelPredR_.Data(), d_zVelPredR_.Data(),
		d_sourceTermContactR_.Data(), d_sourceTermContactB_.Data(),
		d_pressureContactR_.Data(), d_pressureContactB_.Data(),
		d_diagElemContactR_.Data(), d_diagElemContactB_.Data(),
		contactNeighbors,
		constants.sizeInvF, params.kernelRadiusSqu, constants.cubicSplineAlpha,
		params.timeStep,
		N_R_,
		N_contactB,
		stream_,
		d_densityErrorContactR_.Data(), d_densityErrorContactB_.Data(),
		d_rigidContactDensityErrorPartials_.Data(),
		d_rigidContactDensityErrorSum_.Data(),
		d_rigidContactErrorFlags_.Data());

	d_sourceTermContactR_.Swap(d_densityErrorContactR_);
	d_sourceTermContactB_.Swap(d_densityErrorContactB_);

	for (;;)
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
		GPU::Launch_RigidContactDensityError(
			d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(),
			d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
			d_volR_.Data(), d_volB_.Data(),
			d_xVelContactR_.Data(), d_yVelContactR_.Data(), d_zVelContactR_.Data(),
			d_sourceTermContactR_.Data(), d_sourceTermContactB_.Data(),
			d_pressureContactR_.Data(), d_pressureContactB_.Data(),
			d_diagElemContactR_.Data(), d_diagElemContactB_.Data(),
			contactNeighbors,
			constants.sizeInvF, params.kernelRadiusSqu, constants.cubicSplineAlpha,
			params.timeStep,
			N_R_,
			N_contactB,
			stream_,
			d_densityErrorContactR_.Data(), d_densityErrorContactB_.Data(),
			d_rigidContactDensityErrorPartials_.Data(),
			d_rigidContactDensityErrorSum_.Data(),
			d_rigidContactErrorFlags_.Data());

		double errorSum = 0.0;
		unsigned long long N_contacts = 0;
		uint32_t errorFlags = 0;
		GPU::Copy_DeviceToHost(&errorSum, d_rigidContactDensityErrorSum_.Data(), 1, stream_);
		GPU::Copy_DeviceToHost(&N_contacts, d_N_rigidContacts_.Data(), 1, stream_);
		GPU::Copy_DeviceToHost(&errorFlags, d_rigidContactErrorFlags_.Data(), 1, stream_);
		GPU::StreamSync(stream_);
		if (errorFlags & GPU::RigidContactError_InvalidDiagonal)
		{
			throw std::runtime_error("Invalid GPU rigid contact diagonal.");
		}
		if (errorFlags & GPU::RigidContactError_TooManyBodies)
		{
			throw std::runtime_error("GPU rigid contact particle touches more rigid bodies than supported.");
		}
		if (errorFlags & GPU::RigidContactError_NonFiniteDensityError)
		{
			throw std::runtime_error("Non-finite GPU rigid contact density error.");
		}
		if (errorFlags & GPU::RigidContactError_NonFinitePressure)
		{
			throw std::runtime_error("Non-finite GPU rigid contact pressure.");
		}

		rigidContactReport_.avgDensityError = N_contacts > 0 ? static_cast<float>(errorSum / N_contacts) : 0.0f;
		rigidContactReport_.converged = rigidContactReport_.avgDensityError <= params.rigidContactDensityDevTarget;
		if (rigidContactReport_.converged || rigidContactReport_.N_solverIters == params.rigidContactMaxSolverIters) { break; }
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
			N_contactB,
			stream_,
			d_pressureContactB_.Data(),
			d_rigidContactErrorFlags_.Data());
		rigidContactReport_.N_solverIters++;
	}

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
	// distributed steps run on the step work configured after the latest particle redistribution
	if (distributedStep && !useDistributedStepWork_)
	{
		throw std::runtime_error("GPU distributed steps require configured step work after particle redistribution.");
	}
	if (!distributedStep && (params.rigidCouplingMode != Base::RigidCouplingMode::Sequential ||
		params.rigidContactDiagonal != Base::RigidContactDiagonal::Full))
	{
		// TODO: update this when the other modes are implemented
		throw std::runtime_error(
			"GPU rigid solving currently requires 'Sequential' coupling and the 'Full' contact diagonal.");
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
				d_nbrCountRF_.Data(), d_nbrOffsetsRF_.Data(), d_nbrListRF_.Data(),
				solverConstants.sizeInvF, solverConstants.sizeSquF,
				params.kernelRadiusSqu, solverConstants.cubicSplineAlpha,
				params.massF, params.viscosityB, N_workR, stream_,
				d_xForceR_.Data(), d_yForceR_.Data(), d_zForceR_.Data());

			// reduce rigid particle forces into body force and torque, and predict rigid body states
			if (!distributedStep)
			{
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

		const bool isFixedIters = (params.solverTerminationCond == Base::SolverTerminationCond::FixedIters);
		bool deferredReadFinalError = false;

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
				if (!distributedStep && fixedWillEnd)
				{
					deferredReadFinalError = true;
					break;
				}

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
					benchmarksTracker_.StopBench(Bench::BenchOp::Pressure_JacobiSolver);
					benchmarksTracker_.StartBench(Bench::BenchOp::Dist_HaloFieldExchange);
					errorSums = distributedFluidSolverSync_->GlobalizePressureSolveErrorSums(errorSums);
					benchmarksTracker_.StopBench(Bench::BenchOp::Dist_HaloFieldExchange);
					benchmarksTracker_.StartBench(Bench::BenchOp::Pressure_JacobiSolver);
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
		EndStageBench(Bench::BenchOp::Pressure_JacobiSolver);

		// --- [ finalize pressure acceleration for integration ] ---------------------------------------

		BeginStageBench(Bench::BenchOp::Pressure_Acceleration);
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
		EndStageBench(Bench::BenchOp::Pressure_Acceleration);

		if (N_RB_ > 0)
		{
			BeginStageBench(Bench::BenchOp::Rigid_ForceAccumulation);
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
			SolveRigidContacts(params);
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

			if (deferredReadFinalError)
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

bool SimBackend_GPU::BuildFluidSolverSyncLists(
	const Dist::FluidSolverSyncListInput& input,
	Dist::FluidSolverSyncListOutput& output,
	std::string* failMsg)
{
	const auto fail = [failMsg](const char* message)
	{
		if (failMsg) { *failMsg = message; }
		return false;
	};
	if (input.N_localF != N_F_ || input.N_ownedF > input.N_localF)
	{
		return fail("Fluid particle layout does not match the backend fluid particle count.");
	}

	// lists are rebuilt in place, a failed build stops the run
	const uint32_t N_peers = static_cast<uint32_t>(input.peerRanks.size());
	const uint32_t N_ownedF = input.N_ownedF;
	const uint32_t N_haloF = input.N_localF - input.N_ownedF;
	for (Dist::FluidSolverSyncPeerSlices& slices : output.peerSlices)
	{
		slices.sendOffsets_ByPeer.assign(N_peers + 1, 0);
		slices.recvOffsets_ByPeer.assign(N_peers + 1, 0);
		slices.sendParticleIds.clear();
		slices.recvParticleIds.clear();
	}
	N_solverSyncSendLocalIdxsF_ = {};
	N_solverSyncRecvLocalIdxsF_ = {};
	N_outerF_ = 0;
	output.N_outerF = 0;
	if (N_peers == 0)
	{
		return N_haloF == 0 || fail("Remote fluid particle owner is not a neighboring rank.");
	}

	// upload the peer lookup and the send bounds, 6 floats per peer and halo extent
	UploadDomainDecompLookup(input.domainDecomp);
	const bool useDoubleHalo = input.distHaloMode == Base::DistHaloMode::DoubleHalo;
	const float extraPct = particleFieldExtraAllocCapacityPct_;
	h_syncBounds_.resize(12 * static_cast<uint64_t>(N_peers));
	for (uint32_t peerIdx = 0; peerIdx != N_peers; peerIdx++)
	{
		const Dist::AABB& singleBounds = input.sendSingleBounds_ByPeer[peerIdx];
		float* const single = h_syncBounds_.data() + 6 * peerIdx;
		single[0] = singleBounds.min.x; single[1] = singleBounds.min.y; single[2] = singleBounds.min.z;
		single[3] = singleBounds.max.x; single[4] = singleBounds.max.y; single[5] = singleBounds.max.z;
		if (useDoubleHalo)
		{
			const Dist::AABB& doubleBounds = input.sendDoubleBounds_ByPeer[peerIdx];
			float* const dbl = h_syncBounds_.data() + 6 * (N_peers + peerIdx);
			dbl[0] = doubleBounds.min.x; dbl[1] = doubleBounds.min.y; dbl[2] = doubleBounds.min.z;
			dbl[3] = doubleBounds.max.x; dbl[4] = doubleBounds.max.y; dbl[5] = doubleBounds.max.z;
		}
	}
	ReserveParticleFieldWithExtra(d_syncPeerIdx_ByRank_, input.peerIdx_ByRank.size(), 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncSendSingleBounds_ByPeer_, 6 * N_peers, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncSendDoubleBounds_ByPeer_, 6 * N_peers, 0, extraPct, stream_);
	GPU::Copy_HostToDevice(d_syncPeerIdx_ByRank_.Data(), input.peerIdx_ByRank.data(), input.peerIdx_ByRank.size(), stream_);
	GPU::Copy_HostToDevice(d_syncSendSingleBounds_ByPeer_.Data(), h_syncBounds_.data(), 6 * N_peers, stream_);
	if (useDoubleHalo)
	{
		GPU::Copy_HostToDevice(d_syncSendDoubleBounds_ByPeer_.Data(), h_syncBounds_.data() + 6 * N_peers, 6 * N_peers, stream_);
	}

	const Dist::AABB& recvSingleBounds = input.recvSingleBounds;
	const GPU::FluidSolverSyncListDevice syncList
	{
		.domainDecomp = domainDecompLookup_,
		.useDoubleHalo = useDoubleHalo,
		.N_peers = N_peers,
		.N_peerIdx_ByRank = static_cast<uint32_t>(input.peerIdx_ByRank.size()),
		.peerIdx_ByRank = d_syncPeerIdx_ByRank_.Data(),
		.sendSingleBounds_ByPeer = d_syncSendSingleBounds_ByPeer_.Data(),
		.sendDoubleBounds_ByPeer = d_syncSendDoubleBounds_ByPeer_.Data(),
		.recvSingleBounds =
		{
			recvSingleBounds.min.x, recvSingleBounds.min.y, recvSingleBounds.min.z,
			recvSingleBounds.max.x, recvSingleBounds.max.y, recvSingleBounds.max.z
		},
		.rank = input.rank,
		.singleHaloRadius = input.singleHaloRadius
	};

	// the per-particle entry counts and ends use the shared particle count scratch
	const uint32_t N_countedMax = std::max(N_ownedF, N_haloF);
	neighborSearch_->InvalidateReusableCellIds();
	EnsureNsSharedScratchCapacity(2ull * N_countedMax * sizeof(uint32_t));
	uint32_t* const d_particleCountsScratch = reinterpret_cast<uint32_t*>(d_nsSharedScratch_.Data());
	uint32_t* const d_particleCountEndsScratch = d_particleCountsScratch + N_countedMax;

	// send side, outer particles are the owned ones with at least one send entry
	GPU::Launch_CountFluidSyncSendEntries(
		syncList, d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF, stream_,
		d_particleCountsScratch);
	uint32_t N_outerF = 0;
	GPU::Launch_CountOuterFluidParticles(d_particleCountsScratch, N_ownedF, stream_, N_outerF);
	ReserveParticleFieldWithExtra(d_outerFluidParticleLocalIdxs_, N_outerF, 0, extraPct, stream_);
	GPU::Launch_CollectOuterFluidParticles(
		d_particleCountsScratch, N_ownedF, stream_, d_outerFluidParticleLocalIdxs_.Data());
	N_outerF_ = N_outerF;
	output.N_outerF = N_outerF;

	uint32_t N_sendEntries = 0;
	GPU::Launch_ScanCountsAtLocalIdxs(
		d_particleCountsScratch, d_outerFluidParticleLocalIdxs_.Data(), N_outerF, stream_,
		d_particleCountEndsScratch, N_sendEntries);
	ReserveParticleFieldWithExtra(d_syncEntryBuckets_, N_sendEntries, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncEntryIds_, N_sendEntries, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncEntryLocalIdxs_, N_sendEntries, 0, extraPct, stream_);
	GPU::Launch_FillFluidSyncSendEntries(
		syncList, d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), d_idF_.Data(),
		d_outerFluidParticleLocalIdxs_.Data(), N_outerF, d_particleCountEndsScratch, stream_,
		d_syncEntryBuckets_.Data(), d_syncEntryIds_.Data(), d_syncEntryLocalIdxs_.Data());
	if (!BuildFluidSolverSyncSideLists(N_sendEntries, N_peers, true, output))
	{
		return fail("Fluid solver synchronization plan contains duplicate particle IDs.");
	}

	// receive side, every halo particle is owned by a peer
	ReserveParticleFieldWithExtra(d_syncFailFlags_, 1, 0, extraPct, stream_);
	GPU::Launch_CountFluidSyncRecvEntries(
		syncList, d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF, N_haloF, stream_,
		d_particleCountsScratch, d_syncFailFlags_.Data());
	uint32_t failFlags = 0;
	GPU::Copy_DeviceToHost(&failFlags, d_syncFailFlags_.Data(), 1, stream_);
	GPU::StreamSync(stream_);
	if ((failFlags & GPU::FLUID_SYNC_FAIL_NOT_NEIGHBOR) != 0)
	{
		return fail("Remote fluid particle owner is not a neighboring rank.");
	}
	if ((failFlags & GPU::FLUID_SYNC_FAIL_OUTSIDE_SINGLE_HALO) != 0)
	{
		return fail("Single-halo fluid particle lies outside the single halo extent.");
	}

	uint32_t N_recvEntries = 0;
	GPU::Launch_ScanCounts(
		d_particleCountsScratch, N_haloF, stream_, d_particleCountEndsScratch, N_recvEntries);
	ReserveParticleFieldWithExtra(d_syncEntryBuckets_, N_recvEntries, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncEntryIds_, N_recvEntries, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncEntryLocalIdxs_, N_recvEntries, 0, extraPct, stream_);
	GPU::Launch_FillFluidSyncRecvEntries(
		syncList, d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), d_idF_.Data(),
		N_ownedF, N_haloF, d_particleCountEndsScratch, stream_,
		d_syncEntryBuckets_.Data(), d_syncEntryIds_.Data(), d_syncEntryLocalIdxs_.Data());
	if (!BuildFluidSolverSyncSideLists(N_recvEntries, N_peers, false, output))
	{
		return fail("Fluid solver synchronization plan contains duplicate particle IDs.");
	}

	return true;
}

bool SimBackend_GPU::BuildFluidSolverSyncSideLists(
	const uint32_t N_entries,
	const uint32_t N_peers,
	const bool isSendSide,
	Dist::FluidSolverSyncListOutput& output)
{
	const uint32_t N_buckets = Dist::N_HALO_EXTENTS * N_peers;
	ReserveParticleFieldWithExtra(d_syncBucketCounts_, N_buckets + 1, 0, particleFieldExtraAllocCapacityPct_, stream_);
	GPU::Launch_SortFluidSyncEntries(
		N_entries, N_buckets, stream_,
		d_syncEntryBuckets_.Data(), d_syncEntryIds_.Data(), d_syncEntryLocalIdxs_.Data(),
		d_syncBucketCounts_.Data());
	h_syncBucketCounts_.resize(N_buckets + 1);
	GPU::Copy_DeviceToHost(h_syncBucketCounts_.data(), d_syncBucketCounts_.Data(), N_buckets + 1, stream_);
	GPU::StreamSync(stream_);
	if (h_syncBucketCounts_[N_buckets] != 0) { return false; }

	// each halo extent's list is one contiguous, peer-major range of the sorted entries
	uint64_t extentBegin = 0;
	for (uint32_t haloExtentIdx = 0; haloExtentIdx != Dist::N_HALO_EXTENTS; haloExtentIdx++)
	{
		Dist::FluidSolverSyncPeerSlices& slices = output.peerSlices[haloExtentIdx];
		std::vector<uint64_t>& offsets_ByPeer = isSendSide ? slices.sendOffsets_ByPeer : slices.recvOffsets_ByPeer;
		for (uint32_t peerIdx = 0; peerIdx != N_peers; peerIdx++)
		{
			offsets_ByPeer[peerIdx + 1] = offsets_ByPeer[peerIdx] + h_syncBucketCounts_[haloExtentIdx * N_peers + peerIdx];
		}

		const uint32_t N_listed = static_cast<uint32_t>(offsets_ByPeer.back());
		DeviceBuffer<uint32_t>& d_localIdxs = isSendSide
			? d_solverSyncSendLocalIdxsF_[haloExtentIdx] : d_solverSyncRecvLocalIdxsF_[haloExtentIdx];
		(isSendSide ? N_solverSyncSendLocalIdxsF_ : N_solverSyncRecvLocalIdxsF_)[haloExtentIdx] = N_listed;
		ReserveParticleFieldWithExtra(d_localIdxs, N_listed, 0, particleFieldExtraAllocCapacityPct_, stream_);
		if (N_listed > 0)
		{
			GPU::Check(cudaMemcpyAsync(
				d_localIdxs.Data(), d_syncEntryLocalIdxs_.Data() + extentBegin, N_listed * sizeof(uint32_t),
				cudaMemcpyDeviceToDevice, stream_), "cudaMemcpyAsync() D to D");
		}
		#if defined(_DEBUG)
		std::vector<uint64_t>& particleIds = isSendSide ? slices.sendParticleIds : slices.recvParticleIds;
		particleIds.resize(N_listed);
		GPU::Copy_DeviceToHost(particleIds.data(), d_syncEntryIds_.Data() + extentBegin, N_listed, stream_);
		#endif
		extentBegin += N_listed;
	}
	GPU::StreamSync(stream_);
	return true;
}

bool SimBackend_GPU::ConfigureDistributedStep(
	I_DistributedFluidSolverSync& distributedFluidSolverSync)
{
	if (!useDistributedParticleLayout_)
	{
		SPDLOG_ERROR("GPU distributed step work requires a configured particle layout.");
		return false;
	}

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
	PredictRigidBodies(timeStep);
	IntegrateRigidBodies(timeStep);
	UpdateRigidParticles();
	GPU::StreamSync(stream_);
	benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_StateUpdate);
	return true;
}

void SimBackend_GPU::ReserveFluidParticleFieldsForRedistribution()
{
	const uint32_t N_reservedF = static_cast<uint32_t>(Sim::CheckedCapacityWithSlack(
		N_F_,
		Base::ExtraPercent(N_F_, particleFieldExtraAllocCapacityPct_),
		Sim::MaxLocalParticleCount,
		"GPU particle reserve"));
	ReserveParticleFieldWithExtra(d_idF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_xPosF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_yPosF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_zPosF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_xVelF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_yVelF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_zVelF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_xVelPredF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_yVelPredF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_zVelPredF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_xAccPressF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_yAccPressF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_zAccPressF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_sourceTermF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_diagElemF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_pressureF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_densityF_, N_reservedF, N_F_, 0.0f, stream_);
}

void SimBackend_GPU::ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(
	const bool computeFirstHaloLayerPressAcc)
{
	if (!useDistributedStepWork_) { return; }
	if (d_newFluidLocalIdx_FromOldLocalIdx_ == nullptr &&
		(N_outerF_ > 0 ||
		 N_solverSyncSendLocalIdxsF_[0] > 0 || N_solverSyncSendLocalIdxsF_[1] > 0 ||
		 N_solverSyncRecvLocalIdxsF_[0] > 0 || N_solverSyncRecvLocalIdxsF_[1] > 0))
	{
		throw std::runtime_error("GPU solver sync lists require the inverted re-order of the latest particle re-order.");
	}

	// the neighbor search kept the inverted re-order, since the solver sync lists depend on it
	GPU::Launch_RemapFluidParticleLocalIdxs(
		d_newFluidLocalIdx_FromOldLocalIdx_, N_outerF_, stream_,
		d_outerFluidParticleLocalIdxs_.Data());
	for (uint32_t haloExtentIdx = 0; haloExtentIdx != N_solverSyncSendLocalIdxsF_.size(); haloExtentIdx++)
	{
		GPU::Launch_RemapFluidParticleLocalIdxs(
			d_newFluidLocalIdx_FromOldLocalIdx_,
			N_solverSyncSendLocalIdxsF_[haloExtentIdx], stream_,
			d_solverSyncSendLocalIdxsF_[haloExtentIdx].Data());
		GPU::Launch_RemapFluidParticleLocalIdxs(
			d_newFluidLocalIdx_FromOldLocalIdx_,
			N_solverSyncRecvLocalIdxsF_[haloExtentIdx], stream_,
			d_solverSyncRecvLocalIdxsF_[haloExtentIdx].Data());
	}

	BuildDistributedSolverChunkIdxs(computeFirstHaloLayerPressAcc);

	// the neighbor search construction overwrites the inverted re-order next
	d_newFluidLocalIdx_FromOldLocalIdx_ = nullptr;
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
			N_solverSyncRecvLocalIdxsF_[singleHaloIdx], N_ownedF_, N_F_, stream_,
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
	const uint32_t N_sendLocalIdxs = N_solverSyncSendLocalIdxsF_[haloExtentIdx];
	const uint32_t N_recvLocalIdxs = N_solverSyncRecvLocalIdxsF_[haloExtentIdx];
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
	const uint32_t N_recvLocalIdxs = N_solverSyncRecvLocalIdxsF_[haloExtentIdx];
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

void SimBackend_GPU::SynchronizeFluidParticleFlagsToHalos(
	std::vector<uint8_t>& flags,
	const Base::DistHaloMode haloExtent,
	I_DistributedFluidSolverSync& distributedFluidSolverSync) const
{
	// the current local indices live on the device, since they follow every re-order
	const uint8_t haloExtentIdx = Base::GetIdx(haloExtent);
	const uint64_t N_sendLocalIdxs = N_solverSyncSendLocalIdxsF_[haloExtentIdx];
	const uint64_t N_recvLocalIdxs = N_solverSyncRecvLocalIdxsF_[haloExtentIdx];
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
