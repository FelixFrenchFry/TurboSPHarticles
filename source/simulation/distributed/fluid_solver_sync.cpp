// fluid_solver_sync.cpp

// external
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// internal
#include "fluid_solver_sync.h"



using namespace Dist;

std::optional<FluidSolverSyncPayloadProtocol> Dist::GetFluidSolverSyncPayloadProtocol(
	const Sim::FluidSolverSyncPhase phase) noexcept
{
	switch (phase)
	{
	case Sim::FluidSolverSyncPhase::Density:
		return FluidSolverSyncPayloadProtocol{
			.tag = FLUID_SOLVER_SYNC_TAG_DENSITY,
			.N_bytesPerParticle = sizeof(float)
		};
	case Sim::FluidSolverSyncPhase::PredictedVelocity:
		return FluidSolverSyncPayloadProtocol{
			.tag = FLUID_SOLVER_SYNC_TAG_PREDICTED_VELOCITY,
			.N_bytesPerParticle = 3 * sizeof(float)
		};
	case Sim::FluidSolverSyncPhase::InitialPressure:
		return FluidSolverSyncPayloadProtocol{
			.tag = FLUID_SOLVER_SYNC_TAG_INITIAL_PRESSURE,
			.N_bytesPerParticle = sizeof(float)
		};
	case Sim::FluidSolverSyncPhase::PressureAcceleration:
		return FluidSolverSyncPayloadProtocol{
			.tag = FLUID_SOLVER_SYNC_TAG_PRESSURE_ACCELERATION,
			.N_bytesPerParticle = 3 * sizeof(float)
		};
	case Sim::FluidSolverSyncPhase::Pressure:
		return FluidSolverSyncPayloadProtocol{
			.tag = FLUID_SOLVER_SYNC_TAG_PRESSURE,
			.N_bytesPerParticle = sizeof(float)
		};
	case Sim::FluidSolverSyncPhase::PressureErrorReduction:
		return std::nullopt;
	case Sim::FluidSolverSyncPhase::ExportSurfaceFlags:
		return FluidSolverSyncPayloadProtocol{
			.tag = FLUID_SOLVER_SYNC_TAG_BYTE_PAYLOAD,
			.N_bytesPerParticle = sizeof(uint8_t)
		};
	}

	return std::nullopt;
}

namespace
{
	const char* FluidSolverSyncPhaseName(const Sim::FluidSolverSyncPhase phase)
	{
		switch (phase)
		{
		case Sim::FluidSolverSyncPhase::Density:
			return "density";
		case Sim::FluidSolverSyncPhase::PredictedVelocity:
			return "predicted_velocity";
		case Sim::FluidSolverSyncPhase::InitialPressure:
			return "initial_pressure";
		case Sim::FluidSolverSyncPhase::PressureAcceleration:
			return "pressure_acceleration";
		case Sim::FluidSolverSyncPhase::Pressure:
			return "pressure";
		case Sim::FluidSolverSyncPhase::PressureErrorReduction:
			return "pressure_error_reduction";
		case Sim::FluidSolverSyncPhase::ExportSurfaceFlags:
			return "export_surface_flags";
		}

		return "unknown";
	}

	std::string FluidSolverSyncContext(const Sim::FluidSolverSyncPhase phase)
	{
		return "fluid solver synchronization (phase=" +
			std::string(FluidSolverSyncPhaseName(phase)) + ")";
	}

	// retain the first local validation failure for rank-wide reporting
	bool SetFailure(std::string& localFailMsg, const std::string& failMsg)
	{
		if (localFailMsg.empty()) { localFailMsg = failMsg; }
		return false;
	}

	// report validation failures consistently on every rank
	bool FinishCollectiveValidation(
		const MpiContext& mpiContext,
		const bool localOk,
		const std::string& localFailMsg,
		std::string* failMsg)
	{
		if (mpiContext.AllTrue(localOk)) { return true; }

		if (failMsg)
		{
			*failMsg = localOk
				? "Fluid solver synchronization validation failed on another rank."
				: localFailMsg;
		}
		return false;
	}

} // namespace anonymous

bool FluidSolverSyncMgr::Rebuild(
	Sim::I_DistributedParticleBackend& distParticleBackend,
	DistParticleState& particleStateF,
	const IDomainDecomp& domainDecomp,
	const float singleHaloRadius,
	const Base::DistHaloMode distHaloMode,
	const uint64_t N_expectedGlobalF,
	MpiContext& mpiContext,
	std::string* failMsg)
{
	std::string localFailMsg;
	bool localOk = true;

	// --- [ input validation ] ----------------------------------------------------------------------

	if (fluidFieldExchangePending_)
	{
		localOk = SetFailure(localFailMsg,
			"Cannot rebuild a fluid solver synchronization plan while an exchange is pending.");
	}

	// validate the domain-decomposition neighbors used by the solver plan
	const std::vector<int>& neighborRanks = domainDecomp.NeighborRanks(mpiContext.Rank());
	std::vector<int> sortedNeighborRanks = neighborRanks;
	std::ranges::sort(sortedNeighborRanks);
	if (localOk && std::adjacent_find(
		sortedNeighborRanks.begin(), sortedNeighborRanks.end()) != sortedNeighborRanks.end())
	{
		localOk = SetFailure(localFailMsg,
			"Fluid solver synchronization neighbor ranks contain duplicates.");
	}
	for (const int peerRank : sortedNeighborRanks)
	{
		if (!localOk) { break; }
		if (peerRank < 0 || peerRank >= mpiContext.Size() || peerRank == mpiContext.Rank())
		{
			localOk = SetFailure(localFailMsg,
				"Fluid solver synchronization neighbor rank is invalid.");
		}
	}

	if (!FinishCollectiveValidation(
		mpiContext, localOk, localFailMsg, failMsg))
	{
		return false;
	}

	// --- [ local peer-list construction ] ----------------------------------------------------------

	peerRanks_ = std::move(sortedNeighborRanks);
	const bool useDoubleHalo = distHaloMode == Base::DistHaloMode::DoubleHalo;
	const uint32_t N_peerPlans = static_cast<uint32_t>(peerRanks_.size());

	// in DoubleHalo mode, the single-halo receive list is also the first halo layer that computes pressure acc
	// (a larger radius here also needs a matching larger double-halo extent)
	const AABB singleHaloBounds =
		domainDecomp.OwnedExtentAABB(mpiContext.Rank())
			.ExtendedAtGlobalBounds(domainDecomp.GlobalExtentAABB()).Expanded(singleHaloRadius);

	// build a compact rank-to-peer lookup for the receive pass
	peerIdx_ByRank_.resize(static_cast<uint64_t>(mpiContext.Size()));
	std::fill(peerIdx_ByRank_.begin(), peerIdx_ByRank_.end(), -1);
	for (uint32_t peerIdx = 0; peerIdx != N_peerPlans; peerIdx++)
	{
		peerIdx_ByRank_[peerRanks_[peerIdx]] = static_cast<int>(peerIdx);
	}

	// cache the bounds used by every send test
	sendSingleBounds_ByPeer_.resize(N_peerPlans);
	sendDoubleBounds_ByPeer_.resize(N_peerPlans);
	for (uint32_t peerIdx = 0; peerIdx != N_peerPlans; peerIdx++)
	{
		const int peerRank = peerRanks_[peerIdx];
		sendSingleBounds_ByPeer_[peerIdx] =
			domainDecomp.OwnedExtentAABB(peerRank)
				.ExtendedAtGlobalBounds(domainDecomp.GlobalExtentAABB()).Expanded(singleHaloRadius);
		if (useDoubleHalo)
		{
			sendDoubleBounds_ByPeer_[peerIdx] = domainDecomp.HaloExtentAABB(peerRank);
		}
	}

	// the backend builds the outer list and the peer-major lists from its own particles
	const FluidSolverSyncListInput listInput
	{
		.domainDecomp = domainDecomp,
		.distHaloMode = distHaloMode,
		.N_ownedF = particleStateF.N_owned,
		.N_localF = particleStateF.N_owned + particleStateF.N_halo,
		.peerRanks = peerRanks_,
		.peerIdx_ByRank = peerIdx_ByRank_,
		.sendSingleBounds_ByPeer = sendSingleBounds_ByPeer_,
		.sendDoubleBounds_ByPeer = sendDoubleBounds_ByPeer_,
		.recvSingleBounds = singleHaloBounds,
		.rank = mpiContext.Rank(),
		.singleHaloRadius = singleHaloRadius
	};
	if (!distParticleBackend.BuildFluidSolverSyncLists(listInput, listOutput_, &localFailMsg))
	{
		localOk = false;
	}

	if (!FinishCollectiveValidation(
		mpiContext, localOk, localFailMsg, failMsg))
	{
		return false;
	}
	particleStateF.N_outer = listOutput_.N_outerF;

	// --- [ peer count exchange ] ------------------------------------------------------------------
	// peer counts are validated in every build, the full global-ID exchange in debug builds

	const uint32_t N_activeHaloExtents = useDoubleHalo ? N_HALO_EXTENTS : 1;
	const uint64_t N_countBytes = N_activeHaloExtents * sizeof(uint64_t);
	std::vector<std::array<uint64_t, N_HALO_EXTENTS>> sendCounts_ByPeer(N_peerPlans);
	std::vector<std::array<uint64_t, N_HALO_EXTENTS>> recvCounts_ByPeer(N_peerPlans);
	requests_.clear();
	requestInfos_.clear();
	requests_.reserve(N_peerPlans * 2);
	requestInfos_.reserve(N_peerPlans * 2);
	for (uint32_t peerIdx = 0; peerIdx != N_peerPlans; peerIdx++)
	{
		for (uint32_t haloExtentIdx = 0; haloExtentIdx != N_activeHaloExtents; haloExtentIdx++)
		{
			const FluidSolverSyncPeerSlices& slices = listOutput_.peerSlices[haloExtentIdx];
			sendCounts_ByPeer[peerIdx][haloExtentIdx] =
				slices.sendOffsets_ByPeer[peerIdx + 1] - slices.sendOffsets_ByPeer[peerIdx];
		}
	}

	for (uint32_t peerIdx = 0; peerIdx != N_peerPlans; peerIdx++)
	{
		mpiContext.IRecvBytesChunked(
			recvCounts_ByPeer[peerIdx].data(),
			N_countBytes,
			peerRanks_[peerIdx],
			FLUID_SOLVER_SYNC_TAG_PLAN_SUMMARY,
			requests_,
			&requestInfos_);
	}
	for (uint32_t peerIdx = 0; peerIdx != N_peerPlans; peerIdx++)
	{
		mpiContext.ISendBytesChunked(
			sendCounts_ByPeer[peerIdx].data(),
			N_countBytes,
			peerRanks_[peerIdx],
			FLUID_SOLVER_SYNC_TAG_PLAN_SUMMARY,
			requests_,
			&requestInfos_);
	}
	mpiContext.WaitAll(
		requests_, "fluid solver peer plan counts", &requestInfos_);

	for (uint32_t peerIdx = 0; peerIdx != N_peerPlans; peerIdx++)
	{
		for (uint32_t haloExtentIdx = 0; haloExtentIdx != N_activeHaloExtents; haloExtentIdx++)
		{
			const FluidSolverSyncPeerSlices& slices = listOutput_.peerSlices[haloExtentIdx];
			const uint64_t N_expectedRecv =
				slices.recvOffsets_ByPeer[peerIdx + 1] - slices.recvOffsets_ByPeer[peerIdx];
			if (recvCounts_ByPeer[peerIdx][haloExtentIdx] != N_expectedRecv)
			{
				localOk = SetFailure(localFailMsg,
					"Fluid solver synchronization peer particle count does not match the local halo plan (peer rank " +
					std::to_string(peerRanks_[peerIdx]) + ", " +
					(haloExtentIdx == Base::GetIdx(Base::DistHaloMode::SingleHalo) ? "single" : "double") +
					" halo: peer sent " + std::to_string(recvCounts_ByPeer[peerIdx][haloExtentIdx]) +
					", local plan expects " + std::to_string(N_expectedRecv) + ").");
			}
		}
	}
	if (!FinishCollectiveValidation(
		mpiContext, localOk, localFailMsg, failMsg))
	{
		return false;
	}

	#if defined(_DEBUG)
	const auto ValidatePeerParticleIds = [&](const Base::DistHaloMode haloExtent) -> bool
	{
		// --- [ peer global-index exchange ] --------------------------------------------------------

		const FluidSolverSyncPeerSlices& slices = listOutput_.peerSlices[Base::GetIdx(haloExtent)];
		std::vector<std::vector<uint64_t>> receivedParticleIds(N_peerPlans);
		requests_.clear();
		requestInfos_.clear();
		for (uint32_t peerIdx = 0; peerIdx != N_peerPlans; peerIdx++)
		{
			receivedParticleIds[peerIdx].resize(
				slices.recvOffsets_ByPeer[peerIdx + 1] - slices.recvOffsets_ByPeer[peerIdx]);
			mpiContext.IRecvBytesChunked(
				receivedParticleIds[peerIdx].data(),
				Sim::CheckedParticleMultiply(receivedParticleIds[peerIdx].size(),
					sizeof(uint64_t), "fluid solver received global ID payload"),
				peerRanks_[peerIdx],
				FLUID_SOLVER_SYNC_TAG_GLOBAL_IDXS,
				requests_,
				&requestInfos_);
		}
		for (uint32_t peerIdx = 0; peerIdx != N_peerPlans; peerIdx++)
		{
			const std::span<const uint64_t> sendParticleIds =
				FluidSolverSyncPeerSlice(slices.sendParticleIds, slices.sendOffsets_ByPeer, peerIdx);
			mpiContext.ISendBytesChunked(
				sendParticleIds.data(),
				Sim::CheckedParticleMultiply(sendParticleIds.size(),
					sizeof(uint64_t), "fluid solver sent global ID payload"),
				peerRanks_[peerIdx],
				FLUID_SOLVER_SYNC_TAG_GLOBAL_IDXS,
				requests_,
				&requestInfos_);
		}
		mpiContext.WaitAll(
			requests_, "fluid solver peer global IDs", &requestInfos_);

		for (uint32_t peerIdx = 0; peerIdx != N_peerPlans; peerIdx++)
		{
			if (!std::ranges::equal(receivedParticleIds[peerIdx],
				FluidSolverSyncPeerSlice(slices.recvParticleIds, slices.recvOffsets_ByPeer, peerIdx)))
			{
				localOk = SetFailure(localFailMsg,
					"Fluid solver synchronization peer particle IDs do not match the local halo plan.");
			}
		}
		return FinishCollectiveValidation(
			mpiContext, localOk, localFailMsg, failMsg);
	};

	if (!ValidatePeerParticleIds(Base::DistHaloMode::SingleHalo) ||
		(useDoubleHalo && !ValidatePeerParticleIds(Base::DistHaloMode::DoubleHalo)))
	{
		return false;
	}
	#endif

	// publish the locally validated plan after peer-plan validation
	mpiContext_ = &mpiContext;
	N_globalF_ = N_expectedGlobalF;
	distHaloMode_ = distHaloMode;
	return true;
}

void FluidSolverSyncMgr::BeginFluidHaloExchange(
	const std::span<const std::byte> sendPayload,
	const std::span<std::byte> recvPayload,
	const Base::DistHaloMode haloExtent,
	const Sim::FluidSolverSyncPhase phase)
{
	if (!mpiContext_)
	{
		throw std::runtime_error("Fluid solver synchronization plan is not initialized.");
	}
	if (fluidFieldExchangePending_)
	{
		throw std::runtime_error("A fluid solver synchronization exchange is already pending.");
	}
	const std::optional<FluidSolverSyncPayloadProtocol> protocol =
		GetFluidSolverSyncPayloadProtocol(phase);
	if (!protocol)
	{
		throw std::runtime_error(
			"Fluid solver synchronization phase does not carry a halo payload.");
	}

	const bool validHaloExtent =
		haloExtent == Base::DistHaloMode::SingleHalo ||
		(haloExtent == Base::DistHaloMode::DoubleHalo &&
			distHaloMode_ == Base::DistHaloMode::DoubleHalo);
	if (!validHaloExtent)
	{
		throw std::runtime_error("Invalid fluid solver synchronization halo extent.");
	}
	const FluidSolverSyncPeerSlices& particlePlan = listOutput_.peerSlices[Base::GetIdx(haloExtent)];
	const uint64_t N_bytesPerParticle = protocol->N_bytesPerParticle;
	// payload sizes follow from the published plan, reject malformed calls locally
	if (sendPayload.size() != N_bytesPerParticle * particlePlan.sendOffsets_ByPeer.back() ||
		recvPayload.size() != N_bytesPerParticle * particlePlan.recvOffsets_ByPeer.back())
	{
		throw std::runtime_error(
			"Fluid solver synchronization payload does not match the published plan.");
	}

	requests_.clear();
	requestInfos_.clear();
	// receives are posted before sends on every rank, each peer slice is one contiguous byte range
	for (uint32_t peerIdx = 0; peerIdx != peerRanks_.size(); peerIdx++)
	{
		const uint64_t beginRecvIdx = particlePlan.recvOffsets_ByPeer[peerIdx];
		const uint64_t N_recv = particlePlan.recvOffsets_ByPeer[peerIdx + 1] - beginRecvIdx;
		mpiContext_->IRecvBytesChunked(
			recvPayload.data() + N_bytesPerParticle * beginRecvIdx,
			N_bytesPerParticle * N_recv,
			peerRanks_[peerIdx],
			protocol->tag,
			requests_,
			&requestInfos_);
	}
	for (uint32_t peerIdx = 0; peerIdx != peerRanks_.size(); peerIdx++)
	{
		const uint64_t beginSendIdx = particlePlan.sendOffsets_ByPeer[peerIdx];
		const uint64_t N_send = particlePlan.sendOffsets_ByPeer[peerIdx + 1] - beginSendIdx;
		mpiContext_->ISendBytesChunked(
			sendPayload.data() + N_bytesPerParticle * beginSendIdx,
			N_bytesPerParticle * N_send,
			peerRanks_[peerIdx],
			protocol->tag,
			requests_,
			&requestInfos_);
	}
	pendingPhase_ = phase;
	fluidFieldExchangePending_ = true;
}

void FluidSolverSyncMgr::EndFluidHaloExchange()
{
	if (!mpiContext_)
	{
		throw std::runtime_error("Fluid solver synchronization plan is not initialized.");
	}
	if (!fluidFieldExchangePending_)
	{
		throw std::runtime_error("No fluid solver synchronization exchange is pending.");
	}

	const std::string waitContext = FluidSolverSyncContext(pendingPhase_);
	mpiContext_->WaitAll(requests_, waitContext.c_str(), &requestInfos_);
	fluidFieldExchangePending_ = false;
}

void FluidSolverSyncMgr::ProgressFluidHaloExchange(
	const uint32_t N_maxProgressCalls)
{
	if (!mpiContext_ || !fluidFieldExchangePending_) { return; }

	const std::string progressContext = FluidSolverSyncContext(pendingPhase_);
	for (uint32_t callIdx = 0; callIdx != N_maxProgressCalls; callIdx++)
	{
		if (mpiContext_->TestAll(requests_, progressContext.c_str())) { break; }
	}
}

Sim::PressureSolveErrorSums FluidSolverSyncMgr::GlobalizePressureSolveErrorSums(
	const Sim::PressureSolveErrorSums& localSums) const
{
	if (!mpiContext_)
	{
		throw std::runtime_error("Fluid solver synchronization plan is not initialized.");
	}

	// reduce raw, positive, and absolute errors
	std::array<double, 3> sums{ localSums.raw, localSums.pos, localSums.abs };
	const std::string waitContext = FluidSolverSyncContext(
		Sim::FluidSolverSyncPhase::PressureErrorReduction);
	mpiContext_->AllReduceSumDoubles(sums, waitContext.c_str());
	return Sim::PressureSolveErrorSums
	{
		.raw = sums[0],
		.pos = sums[1],
		.abs = sums[2]
	};
}

Mem::MemUsage FluidSolverSyncMgr::GetExchangeBufferMemoryUsage() const
{
	// MPI requests, the exchange payloads are owned by the backend
	Mem::MemUsage usage{};

	Mem::Add(usage, Mem::MemUsageOf_Vector(requests_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(requestInfos_));

	return usage;
}

Mem::MemUsage FluidSolverSyncMgr::GetPlanMemoryUsage() const
{
	// peer slice offsets with the global IDs of debug builds, and the neighbor data of the list build
	Mem::MemUsage usage = Mem::MemUsageOf_Vector(peerRanks_);

	for (const FluidSolverSyncPeerSlices& slices : listOutput_.peerSlices)
	{
		Mem::Add(usage, Mem::MemUsageOf_Vector(slices.sendOffsets_ByPeer));
		Mem::Add(usage, Mem::MemUsageOf_Vector(slices.recvOffsets_ByPeer));
		Mem::Add(usage, Mem::MemUsageOf_Vector(slices.sendParticleIds));
		Mem::Add(usage, Mem::MemUsageOf_Vector(slices.recvParticleIds));
	}
	Mem::Add(usage, Mem::MemUsageOf_Vector(peerIdx_ByRank_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(sendSingleBounds_ByPeer_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(sendDoubleBounds_ByPeer_));

	return usage;
}
