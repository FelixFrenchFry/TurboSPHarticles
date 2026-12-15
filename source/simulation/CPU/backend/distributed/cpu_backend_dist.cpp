// cpu_backend_dist.cpp

// external
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <spdlog/spdlog.h>
#include <glm/vec3.hpp>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/task_group.h>

// internal
#include "source/base/helpers.h"
#include "source/simulation/CPU/simd.h"
#include "source/simulation/CPU/backend/cpu_backend.h"
#include "source/simulation/CPU/backend/neighbor_lists.h"
#include "source/simulation/CPU/backend/neighbor_search.h"
#include "source/simulation/distributed/repartition_profile_accumulation.h"
#include "orb_level_profile_accumulation.h"
#include "particle_routing.h"



using namespace Sim;

// ---------------------------------------------------------------------------------------------------

namespace
{
	// prefixes the particle counts of consecutive payload segments
	template <typename SizeAt>
	void SetPayloadSegmentBegins(
		std::vector<uint64_t>& segmentBegins,
		const uint64_t N_segments,
		const SizeAt& sizeAt)
	{
		segmentBegins.resize(N_segments + 1);
		segmentBegins[0] = 0;
		for (uint64_t segmentIdx = 0; segmentIdx != N_segments; segmentIdx++)
		{
			segmentBegins[segmentIdx + 1] = segmentBegins[segmentIdx] + sizeAt(segmentIdx);
		}
	}

	// byte ranges of one payload segment stored segment after segment, its ids then its field blocks
	PayloadSegmentBytes PayloadSegmentBytesAt(
		std::vector<uint64_t>& ids,
		std::vector<float>& fields,
		const std::vector<uint64_t>& segmentBegins,
		const uint32_t N_fields,
		const uint32_t segmentIdx)
	{
		const uint64_t segmentBegin = segmentBegins[segmentIdx];
		const uint64_t N = segmentBegins[segmentIdx + 1] - segmentBegin;
		return
		{
			.ids = std::as_writable_bytes(std::span(ids.data() + segmentBegin, N)),
			.fields = std::as_writable_bytes(std::span(fields.data() + N_fields * segmentBegin, N_fields * N))
		};
	}

	// compacts a block of compaction moves, copying each moved particle from its
	// old local index above the retained prefix to its new local index inside it
	template <typename CopyParticleOldToNew>
	void CompactParticles(
		const std::span<const Sync::ParticleCompactionMove> compactionMoves,
		const tbb::blocked_range<uint32_t>& blockRange,
		const CopyParticleOldToNew& copyParticleOldToNew)
	{
		for (uint32_t moveIdx = blockRange.begin(); moveIdx < blockRange.end(); moveIdx++)
		{
			const Sync::ParticleCompactionMove& move = compactionMoves[moveIdx];
			copyParticleOldToNew(move.oldLocalIdx, move.newLocalIdx);
		}
	}

	// reserves capacity for a particle field, plus extra X% to avoid repeated reallocations during growth
	template <typename Values>
	void ReserveParticleFieldWithExtra(
		Values& values,
		const uint32_t N_particles,
		const float extraAllocCapacityPct)
	{
		if (values.capacity() >= N_particles) { return; }

		const uint64_t capacityTarget = std::min(
			Sim::CheckedParticleAdd(
				N_particles,
				Base::ExtraPercent(N_particles, extraAllocCapacityPct),
				"CPU particle reserve"),
			static_cast<uint64_t>(Sim::MaxLocalParticleCount));
		values.reserve(capacityTarget);
	}

	// sums the neighbor counts of the first N source particles of one neighbor list
	uint64_t SumNeighborCounts_Parallel(const SELLNeighborCount* counts, const uint32_t N)
	{
		return tbb::parallel_reduce(
			tbb::blocked_range<uint32_t>(0, N),
			uint64_t{ 0 },
			[&](const tbb::blocked_range<uint32_t>& range, uint64_t sum)
			{
				for (uint32_t i = range.begin(); i != range.end(); i++) { sum += counts[i]; }
				return sum;
			},
			[](const uint64_t lhs, const uint64_t rhs) { return lhs + rhs; });
	}

} // namespace anonymous

// ---------------------------------------------------------------------------------------------------

Sync::FluidConstView SimBackend_CPU::GetFluidParticleView() const
{
	return
	{
		.N_ = N_F_,
		.id = idF_,
		.xPos = xPosF_, .yPos = yPosF_, .zPos = zPosF_,
		.xVel = xVelF_, .yVel = yVelF_, .zVel = zVelF_,
		.xVelPred = xVelPredF_, .yVelPred = yVelPredF_, .zVelPred = zVelPredF_,
		.xAccPress = xAccPressF_, .yAccPress = yAccPressF_, .zAccPress = zAccPressF_,
		.sourceTerm = sourceTermF_,
		.diagElem = diagElemF_,
		.pressure = pressureF_,
		.density = densityF_
	};
}

Sync::BoundaryConstView SimBackend_CPU::GetBoundaryParticleView() const
{
	return
	{
		.N_ = N_B_,
		.id = idB_,
		.xPos = xPosB_, .yPos = yPosB_, .zPos = zPosB_,
		.volB = volB_,
		.psiB = psiB_
	};
}

Sync::RigidConstView SimBackend_CPU::GetRigidParticleView() const
{
	return
	{
		.N_ = N_R_,
		.id = idR_,
		.bodyId = bodyIdR_,
		.xPosRel = xPosRelR_, .yPosRel = yPosRelR_, .zPosRel = zPosRelR_,
		.volR = volR_,
		.psiR = psiR_
	};
}

Sync::ParticlePositionConstView SimBackend_CPU::GetRigidParticleWorldPositionView() const
{
	return { xPosR_, yPosR_, zPosR_ };
}

void SimBackend_CPU::SetDomainDecomp(
	const Dist::IDomainDecomp& domainDecomp,
	const int rank, const int N_ranks)
{
	domainDecomp_ = &domainDecomp;
	rank_ = rank;
	N_ranks_ = N_ranks;

	// halo bounds stay fixed until the next repartition
	std::vector<Dist::AABB>& haloExtentAABB_ByRank = routingWorkBuffers_.haloExtentAABB_ByRank;
	haloExtentAABB_ByRank.resize(static_cast<uint64_t>(N_ranks));
	for (int haloRank = 0; haloRank != N_ranks; haloRank++)
	{
		haloExtentAABB_ByRank[haloRank] = domainDecomp.HaloExtentAABB(haloRank);
	}
	routingWorkBuffers_.innerExtentAABB = Dist::InnerExtentAABB(domainDecomp, rank);
}

bool SimBackend_CPU::FinishOwnedParticleRoutes(
	const uint32_t N_owned, const uint32_t N_local,
	const Dist::ParticleRoutes& routes,
	std::vector<Sync::ParticleCompactionMove>& compactionMoves,
	const std::span<uint32_t> N_particles_ByRouteBucket,
	const char* particleTypeName,
	std::string* failMsg)
{
	const int rank = rank_;
	const int N_ranks = N_ranks_;
	if (N_particles_ByRouteBucket.size() != 2 * static_cast<uint64_t>(N_ranks))
	{
		if (failMsg) { *failMsg = std::string(particleTypeName) + " particle route counts do not match the rank count."; }
		return false;
	}

	// fill the holes of the departing particles inside the retained prefix from the old tail
	if (!Dist::BuildCompactionMoves(
		N_owned, N_local, routes.N_keptOwned, routes.departingLocalIdxs,
		compactionMoves, particleFieldExtraAllocCapacityPct_, failMsg))
	{
		return false;
	}

	// counts per route bucket, where this rank counts the kept owned particles and the local halos
	const std::vector<uint32_t>& segmentBegins = routes.sendSegmentBegins;
	const uint64_t N_segments = 2 * static_cast<uint64_t>(N_ranks) + 1;
	for (int dstRank = 0; dstRank != N_ranks; dstRank++)
	{
		const uint64_t ownedSegment = 2 * static_cast<uint64_t>(dstRank);
		N_particles_ByRouteBucket[dstRank] = segmentBegins[ownedSegment + 1] - segmentBegins[ownedSegment];
		N_particles_ByRouteBucket[N_ranks + dstRank] = segmentBegins[ownedSegment + 2] - segmentBegins[ownedSegment + 1];
	}
	N_particles_ByRouteBucket[rank] = routes.N_keptOwned;
	N_particles_ByRouteBucket[N_ranks + rank] = segmentBegins[N_segments] - segmentBegins[N_segments - 1];

	return true;
}

std::span<const std::span<const uint32_t>> SimBackend_CPU::RouteSendSegments(
	const Dist::ParticleRoutes& routes)
{
	// the segments of this rank stay empty, its halos are the local halos of the last segment
	const uint64_t N_segments = 2 * static_cast<uint64_t>(N_ranks_) + 1;
	routeSendSegmentsScratch_.resize(N_segments);
	for (uint64_t segmentIdx = 0; segmentIdx != N_segments; segmentIdx++)
	{
		routeSendSegmentsScratch_[segmentIdx] = std::span<const uint32_t>(
			routes.packLocalIdxs.data() + routes.sendSegmentBegins[segmentIdx],
			routes.sendSegmentBegins[segmentIdx + 1] - routes.sendSegmentBegins[segmentIdx]);
	}
	return routeSendSegmentsScratch_;
}

bool SimBackend_CPU::RouteOwnedFluidParticles(
	const uint32_t N_ownedF, const uint32_t N_localF,
	const std::span<uint32_t> N_particles_ByRouteBucket,
	std::string* failMsg)
{
	if (!domainDecomp_)
	{
		if (failMsg) { *failMsg = "Fluid particle routing requires a domain decomp."; }
		return false;
	}
	if (N_localF != N_F_ || N_ownedF > N_localF)
	{
		if (failMsg) { *failMsg = "Fluid particle layout does not match the backend fluid particle count."; }
		return false;
	}

	return Dist::RouteOwnedParticleIndices_Parallel<false>(
		N_ownedF,
		[&](const uint32_t localIdx)
		{
			return glm::vec3(xPosF_[localIdx], yPosF_[localIdx], zPosF_[localIdx]);
		},
		routesF_, routingWorkBuffers_, *domainDecomp_, rank_, N_ranks_,
		particleFieldExtraAllocCapacityPct_, "Fluid", failMsg) &&
		FinishOwnedParticleRoutes(
			N_ownedF, N_localF, routesF_, compactionMovesF_, N_particles_ByRouteBucket, "Fluid", failMsg);
}

void SimBackend_CPU::PackFluidRedistributionPayloads()
{
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment = RouteSendSegments(routesF_);
	const uint64_t N_segments = localIdxs_BySegment.size();
	SetPayloadSegmentBegins(redistSendSegmentBeginsF_, N_segments,
		[&](const uint64_t segmentIdx) { return localIdxs_BySegment[segmentIdx].size(); });
	const uint64_t N_total = redistSendSegmentBeginsF_.back();
	Base::ResizeScratchVector(redistSendIdsF_, N_total, particleFieldExtraAllocCapacityPct_);
	Base::ResizeScratchVector(redistSendFieldsF_, N_FLUID_PAYLOAD_FIELDS * N_total, particleFieldExtraAllocCapacityPct_);

	// gather every segment, ids first, then one block per payload field
	for (uint64_t segmentIdx = 0; segmentIdx != N_segments; segmentIdx++)
	{
		const std::span<const uint32_t> localIdxs = localIdxs_BySegment[segmentIdx];
		const uint64_t N = localIdxs.size();
		const uint64_t segmentBegin = redistSendSegmentBeginsF_[segmentIdx];
		uint64_t* const ids = redistSendIdsF_.data() + segmentBegin;
		float* const fields = redistSendFieldsF_.data() + N_FLUID_PAYLOAD_FIELDS * segmentBegin;
		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, N),
			[&](const tbb::blocked_range<uint64_t>& range)
		{
			for (uint64_t bufferIdx = range.begin(); bufferIdx != range.end(); bufferIdx++)
			{
				const uint32_t localIdx = localIdxs[bufferIdx];
				ids[bufferIdx] = idF_[localIdx];
				fields[0 * N + bufferIdx] = xPosF_[localIdx];
				fields[1 * N + bufferIdx] = yPosF_[localIdx];
				fields[2 * N + bufferIdx] = zPosF_[localIdx];
				fields[3 * N + bufferIdx] = xVelF_[localIdx];
				fields[4 * N + bufferIdx] = yVelF_[localIdx];
				fields[5 * N + bufferIdx] = zVelF_[localIdx];
				fields[6 * N + bufferIdx] = pressureF_[localIdx];
			}
		});
	}
}

void SimBackend_CPU::ReserveFluidRedistributionReceives(
	const std::span<const uint32_t> N_particles_BySegment)
{
	SetPayloadSegmentBegins(redistRecvSegmentBeginsF_, N_particles_BySegment.size(),
		[&](const uint64_t segmentIdx) { return N_particles_BySegment[segmentIdx]; });
	const uint64_t N_total = redistRecvSegmentBeginsF_.back();
	Base::ResizeScratchVector(redistRecvIdsF_, N_total, particleFieldExtraAllocCapacityPct_);
	Base::ResizeScratchVector(redistRecvFieldsF_, N_FLUID_PAYLOAD_FIELDS * N_total, particleFieldExtraAllocCapacityPct_);
}

PayloadSegmentBytes SimBackend_CPU::GetFluidRedistributionSendSegment(
	const uint32_t segmentIdx)
{
	return PayloadSegmentBytesAt(
		redistSendIdsF_, redistSendFieldsF_, redistSendSegmentBeginsF_, N_FLUID_PAYLOAD_FIELDS, segmentIdx);
}

PayloadSegmentBytes SimBackend_CPU::GetFluidRedistributionRecvSegment(
	const uint32_t segmentIdx)
{
	return PayloadSegmentBytesAt(
		redistRecvIdsF_, redistRecvFieldsF_, redistRecvSegmentBeginsF_, N_FLUID_PAYLOAD_FIELDS, segmentIdx);
}

bool SimBackend_CPU::RouteOwnedBoundaryParticles(
	const uint32_t N_ownedB, const uint32_t N_localB,
	const std::span<uint32_t> N_particles_ByRouteBucket,
	std::string* failMsg)
{
	if (!domainDecomp_)
	{
		if (failMsg) { *failMsg = "Boundary particle routing requires a domain decomp."; }
		return false;
	}
	if (N_localB != N_B_ || N_ownedB > N_localB)
	{
		if (failMsg) { *failMsg = "Boundary particle layout does not match the backend boundary particle count."; }
		return false;
	}

	return Dist::RouteOwnedParticleIndices_Parallel<false>(
		N_ownedB,
		[&](const uint32_t localIdx)
		{
			return glm::vec3(xPosB_[localIdx], yPosB_[localIdx], zPosB_[localIdx]);
		},
		routesB_, routingWorkBuffers_, *domainDecomp_, rank_, N_ranks_,
		particleFieldExtraAllocCapacityPct_, "Boundary", failMsg) &&
		FinishOwnedParticleRoutes(
			N_ownedB, N_localB, routesB_, compactionMovesB_, N_particles_ByRouteBucket, "Boundary", failMsg);
}

void SimBackend_CPU::PackBoundaryRedistributionPayloads()
{
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment = RouteSendSegments(routesB_);
	const uint64_t N_segments = localIdxs_BySegment.size();
	SetPayloadSegmentBegins(redistSendSegmentBeginsB_, N_segments,
		[&](const uint64_t segmentIdx) { return localIdxs_BySegment[segmentIdx].size(); });
	const uint64_t N_total = redistSendSegmentBeginsB_.back();
	Base::ResizeScratchVector(redistSendIdsB_, N_total, particleFieldExtraAllocCapacityPct_);
	Base::ResizeScratchVector(redistSendFieldsB_, N_BOUNDARY_PAYLOAD_FIELDS * N_total, particleFieldExtraAllocCapacityPct_);

	// gather every segment, ids first, then one block per payload field
	for (uint64_t segmentIdx = 0; segmentIdx != N_segments; segmentIdx++)
	{
		const std::span<const uint32_t> localIdxs = localIdxs_BySegment[segmentIdx];
		const uint64_t N = localIdxs.size();
		const uint64_t segmentBegin = redistSendSegmentBeginsB_[segmentIdx];
		uint64_t* const ids = redistSendIdsB_.data() + segmentBegin;
		float* const fields = redistSendFieldsB_.data() + N_BOUNDARY_PAYLOAD_FIELDS * segmentBegin;
		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, N),
			[&](const tbb::blocked_range<uint64_t>& range)
		{
			for (uint64_t bufferIdx = range.begin(); bufferIdx != range.end(); bufferIdx++)
			{
				const uint32_t localIdx = localIdxs[bufferIdx];
				ids[bufferIdx] = idB_[localIdx];
				fields[0 * N + bufferIdx] = xPosB_[localIdx];
				fields[1 * N + bufferIdx] = yPosB_[localIdx];
				fields[2 * N + bufferIdx] = zPosB_[localIdx];
				fields[3 * N + bufferIdx] = volB_[localIdx];
				fields[4 * N + bufferIdx] = psiB_[localIdx];
			}
		});
	}
}

void SimBackend_CPU::ReserveBoundaryRedistributionReceives(
	const std::span<const uint32_t> N_particles_BySegment)
{
	SetPayloadSegmentBegins(redistRecvSegmentBeginsB_, N_particles_BySegment.size(),
		[&](const uint64_t segmentIdx) { return N_particles_BySegment[segmentIdx]; });
	const uint64_t N_total = redistRecvSegmentBeginsB_.back();
	Base::ResizeScratchVector(redistRecvIdsB_, N_total, particleFieldExtraAllocCapacityPct_);
	Base::ResizeScratchVector(redistRecvFieldsB_, N_BOUNDARY_PAYLOAD_FIELDS * N_total, particleFieldExtraAllocCapacityPct_);
}

PayloadSegmentBytes SimBackend_CPU::GetBoundaryRedistributionSendSegment(
	const uint32_t segmentIdx)
{
	return PayloadSegmentBytesAt(
		redistSendIdsB_, redistSendFieldsB_, redistSendSegmentBeginsB_, N_BOUNDARY_PAYLOAD_FIELDS, segmentIdx);
}

PayloadSegmentBytes SimBackend_CPU::GetBoundaryRedistributionRecvSegment(
	const uint32_t segmentIdx)
{
	return PayloadSegmentBytesAt(
		redistRecvIdsB_, redistRecvFieldsB_, redistRecvSegmentBeginsB_, N_BOUNDARY_PAYLOAD_FIELDS, segmentIdx);
}

bool SimBackend_CPU::RouteOwnedRigidParticles(
	const uint32_t N_ownedR, const uint32_t N_localR,
	const std::span<uint32_t> N_particles_ByRouteBucket,
	std::string* failMsg)
{
	if (!domainDecomp_)
	{
		if (failMsg) { *failMsg = "Rigid particle routing requires a domain decomp."; }
		return false;
	}
	if (N_localR != N_R_ || N_ownedR > N_localR)
	{
		if (failMsg) { *failMsg = "Rigid particle layout does not match the backend rigid particle count."; }
		return false;
	}

	return Dist::RouteOwnedParticleIndices_Parallel<true>(
		N_ownedR,
		[&](const uint32_t localIdx)
		{
			return glm::vec3(xPosR_[localIdx], yPosR_[localIdx], zPosR_[localIdx]);
		},
		routesR_, routingWorkBuffers_, *domainDecomp_, rank_, N_ranks_,
		particleFieldExtraAllocCapacityPct_, "Rigid", failMsg) &&
		FinishOwnedParticleRoutes(
			N_ownedR, N_localR, routesR_, compactionMovesR_, N_particles_ByRouteBucket, "Rigid", failMsg);
}

void SimBackend_CPU::PackRigidRedistributionPayloads()
{
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment = RouteSendSegments(routesR_);
	const uint64_t N_segments = localIdxs_BySegment.size();
	SetPayloadSegmentBegins(redistSendSegmentBeginsR_, N_segments,
		[&](const uint64_t segmentIdx) { return localIdxs_BySegment[segmentIdx].size(); });
	const uint64_t N_total = redistSendSegmentBeginsR_.back();
	Base::ResizeScratchVector(redistSendIdsR_, N_total, particleFieldExtraAllocCapacityPct_);
	Base::ResizeScratchVector(redistSendFieldsR_, N_RIGID_PAYLOAD_FIELDS * N_total, particleFieldExtraAllocCapacityPct_);

	// gather every segment, ids first, then one block per payload field (the body IDs as uint32 bits)
	for (uint64_t segmentIdx = 0; segmentIdx != N_segments; segmentIdx++)
	{
		const std::span<const uint32_t> localIdxs = localIdxs_BySegment[segmentIdx];
		const uint64_t N = localIdxs.size();
		const uint64_t segmentBegin = redistSendSegmentBeginsR_[segmentIdx];
		uint64_t* const ids = redistSendIdsR_.data() + segmentBegin;
		float* const fields = redistSendFieldsR_.data() + N_RIGID_PAYLOAD_FIELDS * segmentBegin;
		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, N),
			[&](const tbb::blocked_range<uint64_t>& range)
		{
			for (uint64_t bufferIdx = range.begin(); bufferIdx != range.end(); bufferIdx++)
			{
				const uint32_t localIdx = localIdxs[bufferIdx];
				ids[bufferIdx] = idR_[localIdx];
				fields[0 * N + bufferIdx] = std::bit_cast<float>(bodyIdR_[localIdx]);
				fields[1 * N + bufferIdx] = xPosRelR_[localIdx];
				fields[2 * N + bufferIdx] = yPosRelR_[localIdx];
				fields[3 * N + bufferIdx] = zPosRelR_[localIdx];
				fields[4 * N + bufferIdx] = volR_[localIdx];
				fields[5 * N + bufferIdx] = psiR_[localIdx];
			}
		});
	}
}

void SimBackend_CPU::ReserveRigidRedistributionReceives(
	const std::span<const uint32_t> N_particles_BySegment)
{
	SetPayloadSegmentBegins(redistRecvSegmentBeginsR_, N_particles_BySegment.size(),
		[&](const uint64_t segmentIdx) { return N_particles_BySegment[segmentIdx]; });
	const uint64_t N_total = redistRecvSegmentBeginsR_.back();
	Base::ResizeScratchVector(redistRecvIdsR_, N_total, particleFieldExtraAllocCapacityPct_);
	Base::ResizeScratchVector(redistRecvFieldsR_, N_RIGID_PAYLOAD_FIELDS * N_total, particleFieldExtraAllocCapacityPct_);
}

PayloadSegmentBytes SimBackend_CPU::GetRigidRedistributionSendSegment(
	const uint32_t segmentIdx)
{
	return PayloadSegmentBytesAt(
		redistSendIdsR_, redistSendFieldsR_, redistSendSegmentBeginsR_, N_RIGID_PAYLOAD_FIELDS, segmentIdx);
}

PayloadSegmentBytes SimBackend_CPU::GetRigidRedistributionRecvSegment(
	const uint32_t segmentIdx)
{
	return PayloadSegmentBytesAt(
		redistRecvIdsR_, redistRecvFieldsR_, redistRecvSegmentBeginsR_, N_RIGID_PAYLOAD_FIELDS, segmentIdx);
}

void SimBackend_CPU::BuildOwnedRepartitionProfile(
	const Dist::DomainDecompProfileBinning& binning,
	const Dist::ParticleTypeWeights& weights,
	const uint32_t N_ownedF, const uint32_t N_ownedB, const uint32_t N_ownedR,
	Dist::DomainDecompRepartitionProfile& profile)
{
	if (N_ownedF > N_F_ || N_ownedB > N_B_ || N_ownedR > N_R_)
	{
		throw std::runtime_error("Owned particle counts exceed the backend particle counts.");
	}

	// bin the owned particle weights of every particle type, the rigid ones by their world positions
	Dist::ResetRepartitionProfile(binning, profile);
	Dist::AccumulateRepartitionProfile(
		{
			.x = std::span<const float>(xPosF_.data(), N_ownedF),
			.y = std::span<const float>(yPosF_.data(), N_ownedF),
			.z = std::span<const float>(zPosF_.data(), N_ownedF)
		},
		Dist::ParticleWeightsFluid(weights,
			neighborList_->CountsFF(), neighborList_->CountsFB(), neighborList_->CountsFR()),
		binning, profile.ownedWeightByUnitF, "fluid");
	Dist::AccumulateRepartitionProfile(
		{
			.x = std::span<const float>(xPosB_.data(), N_ownedB),
			.y = std::span<const float>(yPosB_.data(), N_ownedB),
			.z = std::span<const float>(zPosB_.data(), N_ownedB)
		},
		Dist::ParticleWeightsBoundary(weights),
		binning, profile.ownedWeightByUnitB, "boundary");
	Dist::AccumulateRepartitionProfile(
		{
			.x = std::span<const float>(xPosR_.data(), N_ownedR),
			.y = std::span<const float>(yPosR_.data(), N_ownedR),
			.z = std::span<const float>(zPosR_.data(), N_ownedR)
		},
		Dist::ParticleWeightsRigid(weights,
			neighborList_->CountsRF(), neighborList_->CountsRB(), neighborList_->CountsRR()),
		binning, profile.ownedWeightByUnitR, "rigid");
}

void SimBackend_CPU::AccumulateOrbLevelProfile(
	const Dist::OrbLevelProfileQuery& query,
	const uint32_t N_ownedF, const uint32_t N_ownedB, const uint32_t N_ownedR,
	std::vector<uint64_t>& weightBySlotAxisBin)
{
	if (N_ownedF > N_F_ || N_ownedB > N_B_ || N_ownedR > N_R_)
	{
		throw std::runtime_error("Owned particle counts exceed the backend particle counts.");
	}
	if (weightBySlotAxisBin.size() != 3ull * query.N_slots * query.N_binsPerAxis)
	{
		throw std::runtime_error("ORB level profile bins do not match the level query.");
	}

	// bin the owned particles of every particle type, the rigid ones by their world positions
	Dist::AccumulateOrbLevelProfile(
		query,
		std::span<const float>(xPosF_.data(), N_ownedF),
		std::span<const float>(yPosF_.data(), N_ownedF),
		std::span<const float>(zPosF_.data(), N_ownedF),
		Dist::ParticleWeightsFluid(query.weights,
			neighborList_->CountsFF(), neighborList_->CountsFB(), neighborList_->CountsFR()),
		weightBySlotAxisBin, "fluid");
	Dist::AccumulateOrbLevelProfile(
		query,
		std::span<const float>(xPosB_.data(), N_ownedB),
		std::span<const float>(yPosB_.data(), N_ownedB),
		std::span<const float>(zPosB_.data(), N_ownedB),
		Dist::ParticleWeightsBoundary(query.weights), weightBySlotAxisBin, "boundary");
	Dist::AccumulateOrbLevelProfile(
		query,
		std::span<const float>(xPosR_.data(), N_ownedR),
		std::span<const float>(yPosR_.data(), N_ownedR),
		std::span<const float>(zPosR_.data(), N_ownedR),
		Dist::ParticleWeightsRigid(query.weights,
			neighborList_->CountsRF(), neighborList_->CountsRB(), neighborList_->CountsRR()),
		weightBySlotAxisBin, "rigid");
}

void SimBackend_CPU::SumOwnedNeighborCounts(
	const Dist::ParticleTypeWeights& weights,
	const uint32_t N_ownedF, const uint32_t N_ownedR,
	Dist::OwnedNeighborCountSums& sums)
{
	if (N_ownedF > N_F_ || N_ownedR > N_R_)
	{
		throw std::runtime_error("Owned particle counts exceed the backend particle counts.");
	}

	// only the lists with a neighbor weight are summed
	sums = {};
	if (weights.weightFF != 0) { sums.N_nbrsFF = SumNeighborCounts_Parallel(neighborList_->CountsFF(), N_ownedF); }
	if (weights.weightFB != 0) { sums.N_nbrsFB = SumNeighborCounts_Parallel(neighborList_->CountsFB(), N_ownedF); }
	if (weights.weightFR != 0) { sums.N_nbrsFR = SumNeighborCounts_Parallel(neighborList_->CountsFR(), N_ownedF); }
	if (weights.weightRF != 0) { sums.N_nbrsRF = SumNeighborCounts_Parallel(neighborList_->CountsRF(), N_ownedR); }
	if (weights.weightRB != 0) { sums.N_nbrsRB = SumNeighborCounts_Parallel(neighborList_->CountsRB(), N_ownedR); }
	if (weights.weightRR != 0) { sums.N_nbrsRR = SumNeighborCounts_Parallel(neighborList_->CountsRR(), N_ownedR); }
}

void SimBackend_CPU::ApplyParticleRedistribution(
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
	if (redistSendSegmentBeginsF_.size() < 2 || redistSendSegmentBeginsR_.size() < 2 ||
		(redistributeParticlesB && redistSendSegmentBeginsB_.size() < 2))
	{
		throw std::runtime_error("Particle redistribution payloads have to be packed before the mutation.");
	}
	// compaction follows the moves of the latest routing, which kept exactly the retained particles
	if (mutationF.N_retained != routesF_.N_keptOwned ||
		(redistributeParticlesB && mutationB->N_retained != routesB_.N_keptOwned) ||
		mutationR.N_retained != routesR_.N_keptOwned)
	{
		throw std::runtime_error("Particle redistribution mutation does not match the latest particle routing.");
	}
	// received owners fill the first half of the receive segments, the local halos the last send segment
	const uint64_t N_recvSegmentsF = redistRecvSegmentBeginsF_.size() - 1;
	const uint64_t N_recvOwnedF = redistRecvSegmentBeginsF_[N_recvSegmentsF / 2];
	const uint64_t N_localHaloF = redistSendSegmentBeginsF_.back() - redistSendSegmentBeginsF_[redistSendSegmentBeginsF_.size() - 2];
	if (mutationF.N_owned != mutationF.N_retained + N_recvOwnedF)
	{
		throw std::runtime_error("Fluid redistribution mutation does not match the received fluid payloads.");
	}
	const uint32_t N_finalF = static_cast<uint32_t>(
		mutationF.N_retained + redistRecvSegmentBeginsF_.back() + N_localHaloF);
	const uint64_t N_recvSegmentsB = redistRecvSegmentBeginsB_.size() - 1;
	const uint64_t N_recvOwnedB = redistRecvSegmentBeginsB_[N_recvSegmentsB / 2];
	const uint64_t N_localHaloB = redistributeParticlesB
		? redistSendSegmentBeginsB_.back() - redistSendSegmentBeginsB_[redistSendSegmentBeginsB_.size() - 2]
		: 0;
	if (redistributeParticlesB && mutationB->N_owned != mutationB->N_retained + N_recvOwnedB)
	{
		throw std::runtime_error("Boundary redistribution mutation does not match the received boundary payloads.");
	}
	const uint32_t N_finalB = redistributeParticlesB
		? static_cast<uint32_t>(mutationB->N_retained + redistRecvSegmentBeginsB_.back() + N_localHaloB)
		: N_B_;
	const uint64_t N_recvSegmentsR = redistRecvSegmentBeginsR_.size() - 1;
	const uint64_t N_recvOwnedR = redistRecvSegmentBeginsR_[N_recvSegmentsR / 2];
	const uint64_t N_localHaloR = redistSendSegmentBeginsR_.back() - redistSendSegmentBeginsR_[redistSendSegmentBeginsR_.size() - 2];
	if (mutationR.N_owned != mutationR.N_retained + N_recvOwnedR)
	{
		throw std::runtime_error("Rigid redistribution mutation does not match the received rigid payloads.");
	}
	const uint32_t N_finalR = static_cast<uint32_t>(
		mutationR.N_retained + redistRecvSegmentBeginsR_.back() + N_localHaloR);

	// reserve all required field capacity before compacting particles in place,
	// so subsequent resize calls can then use this capacity without reallocating
	ReserveParticleFieldWithExtra(idF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(xPosF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(yPosF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(zPosF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(xVelF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(yVelF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(zVelF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(xVelPredF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(yVelPredF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(zVelPredF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(xAccPressF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(yAccPressF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(zAccPressF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(sourceTermF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(diagElemF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(pressureF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(densityF_, N_finalF, particleFieldExtraAllocCapacityPct_);
	if (redistributeParticlesB)
	{
		ReserveParticleFieldWithExtra(idB_, N_finalB, particleFieldExtraAllocCapacityPct_);
		ReserveParticleFieldWithExtra(xPosB_, N_finalB, particleFieldExtraAllocCapacityPct_);
		ReserveParticleFieldWithExtra(yPosB_, N_finalB, particleFieldExtraAllocCapacityPct_);
		ReserveParticleFieldWithExtra(zPosB_, N_finalB, particleFieldExtraAllocCapacityPct_);
		ReserveParticleFieldWithExtra(volB_, N_finalB, particleFieldExtraAllocCapacityPct_);
		ReserveParticleFieldWithExtra(psiB_, N_finalB, particleFieldExtraAllocCapacityPct_);
	}
	ReserveParticleFieldWithExtra(idR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(bodyIdR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(xPosRelR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(yPosRelR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(zPosRelR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(volR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(psiR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(xPosR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(yPosR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(zPosR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(xVelR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(yVelR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(zVelR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(xVelPredR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(yVelPredR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(zVelPredR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(xForceR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(yForceR_, N_finalR, particleFieldExtraAllocCapacityPct_);
	ReserveParticleFieldWithExtra(zForceR_, N_finalR, particleFieldExtraAllocCapacityPct_);

	const auto copyFluidParticleOldToNew = [&](
		const uint32_t oldLocalIdx,
		const uint32_t newLocalIdx)
	{
		idF_[newLocalIdx] = idF_[oldLocalIdx];
		xPosF_[newLocalIdx] = xPosF_[oldLocalIdx];
		yPosF_[newLocalIdx] = yPosF_[oldLocalIdx];
		zPosF_[newLocalIdx] = zPosF_[oldLocalIdx];
		xVelF_[newLocalIdx] = xVelF_[oldLocalIdx];
		yVelF_[newLocalIdx] = yVelF_[oldLocalIdx];
		zVelF_[newLocalIdx] = zVelF_[oldLocalIdx];
		xVelPredF_[newLocalIdx] = xVelPredF_[oldLocalIdx];
		yVelPredF_[newLocalIdx] = yVelPredF_[oldLocalIdx];
		zVelPredF_[newLocalIdx] = zVelPredF_[oldLocalIdx];
		xAccPressF_[newLocalIdx] = xAccPressF_[oldLocalIdx];
		yAccPressF_[newLocalIdx] = yAccPressF_[oldLocalIdx];
		zAccPressF_[newLocalIdx] = zAccPressF_[oldLocalIdx];
		sourceTermF_[newLocalIdx] = sourceTermF_[oldLocalIdx];
		diagElemF_[newLocalIdx] = diagElemF_[oldLocalIdx];
		pressureF_[newLocalIdx] = pressureF_[oldLocalIdx];
		densityF_[newLocalIdx] = densityF_[oldLocalIdx];
	};

	// compact retained fluid particles into a dense prefix, filling its holes with particles from the old tail
	// (move blocks processed in parallel, and all fields of a moved particle together)
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(
			0, static_cast<uint32_t>(compactionMovesF_.size()), particleCompactionBlockSize_),
		[&](const tbb::blocked_range<uint32_t>& blockRange)
		{
			CompactParticles(
				compactionMovesF_,
				blockRange,
				copyFluidParticleOldToNew);
		},
		tbb::auto_partitioner{});

	if (redistributeParticlesB)
	{
		const auto copyBoundaryParticleOldToNew = [&](
			const uint32_t oldLocalIdx,
			const uint32_t newLocalIdx)
		{
			idB_[newLocalIdx] = idB_[oldLocalIdx];
			xPosB_[newLocalIdx] = xPosB_[oldLocalIdx];
			yPosB_[newLocalIdx] = yPosB_[oldLocalIdx];
			zPosB_[newLocalIdx] = zPosB_[oldLocalIdx];
			volB_[newLocalIdx] = volB_[oldLocalIdx];
			psiB_[newLocalIdx] = psiB_[oldLocalIdx];
		};

		// compact retained boundary particles into a dense prefix, filling its holes with particles from the old tail
		// (move blocks processed in parallel, and all fields of a moved particle together)
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(
				0, static_cast<uint32_t>(compactionMovesB_.size()), particleCompactionBlockSize_),
			[&](const tbb::blocked_range<uint32_t>& blockRange)
			{
				CompactParticles(
					compactionMovesB_,
					blockRange,
					copyBoundaryParticleOldToNew);
			},
			tbb::auto_partitioner{});
	}

	const auto copyRigidParticleOldToNew = [&](
		const uint32_t oldLocalIdx,
		const uint32_t newLocalIdx)
	{
		idR_[newLocalIdx] = idR_[oldLocalIdx];
		bodyIdR_[newLocalIdx] = bodyIdR_[oldLocalIdx];
		xPosRelR_[newLocalIdx] = xPosRelR_[oldLocalIdx];
		yPosRelR_[newLocalIdx] = yPosRelR_[oldLocalIdx];
		zPosRelR_[newLocalIdx] = zPosRelR_[oldLocalIdx];
		volR_[newLocalIdx] = volR_[oldLocalIdx];
		psiR_[newLocalIdx] = psiR_[oldLocalIdx];
	};

	// compact retained rigid fields together
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(
			0, static_cast<uint32_t>(compactionMovesR_.size()), particleCompactionBlockSize_),
		[&](const tbb::blocked_range<uint32_t>& blockRange)
		{
			CompactParticles(
				compactionMovesR_,
				blockRange,
				copyRigidParticleOldToNew);
		},
		tbb::auto_partitioner{});

	// resize fluid fields to their final particle count after compaction,
	// keeping the old tail while retained particles are moved into the prefix
	N_F_ = N_finalF;
	idF_.resize(N_F_);
	xPosF_.resize(N_F_);
	yPosF_.resize(N_F_);
	zPosF_.resize(N_F_);
	xVelF_.resize(N_F_);
	yVelF_.resize(N_F_);
	zVelF_.resize(N_F_);
	xVelPredF_.resize(N_F_);
	yVelPredF_.resize(N_F_);
	zVelPredF_.resize(N_F_);
	xAccPressF_.resize(N_F_);
	yAccPressF_.resize(N_F_);
	zAccPressF_.resize(N_F_);
	sourceTermF_.resize(N_F_);
	diagElemF_.resize(N_F_);
	pressureF_.resize(N_F_);
	densityF_.resize(N_F_);
	if (redistributeParticlesB)
	{
		N_B_ = N_finalB;
		idB_.resize(N_B_);
		xPosB_.resize(N_B_);
		yPosB_.resize(N_B_);
		zPosB_.resize(N_B_);
		volB_.resize(N_B_);
		psiB_.resize(N_B_);
	}

	N_R_ = N_finalR;
	idR_.resize(N_R_);
	bodyIdR_.resize(N_R_);
	xPosRelR_.resize(N_R_);
	yPosRelR_.resize(N_R_);
	zPosRelR_.resize(N_R_);
	volR_.resize(N_R_);
	psiR_.resize(N_R_);
	xPosR_.resize(N_R_);
	yPosR_.resize(N_R_);
	zPosR_.resize(N_R_);
	xVelR_.resize(N_R_);
	yVelR_.resize(N_R_);
	zVelR_.resize(N_R_);
	xVelPredR_.resize(N_R_);
	yVelPredR_.resize(N_R_);
	zVelPredR_.resize(N_R_);
	xForceR_.resize(N_R_);
	yForceR_.resize(N_R_);
	zForceR_.resize(N_R_);

	// append received owners, local halos, and received halos after the retained fluid prefix
	// (index blocks processed in parallel, and fields sequentially within each block)
	uint64_t fluidAppendLocalIdx = mutationF.N_retained;
	const auto appendFluidPayloadSegment = [&](const uint64_t* ids, const float* fields, const uint64_t N)
	{
		const uint64_t appendBegin = fluidAppendLocalIdx;
		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, N, particleAppendBlockSize_),
			[&](const tbb::blocked_range<uint64_t>& blockRange)
			{
				for (uint64_t bufferIdx = blockRange.begin(); bufferIdx != blockRange.end(); bufferIdx++)
				{
					const uint64_t localIdx = appendBegin + bufferIdx;
					idF_[localIdx] = ids[bufferIdx];
					xPosF_[localIdx] = fields[0 * N + bufferIdx];
					yPosF_[localIdx] = fields[1 * N + bufferIdx];
					zPosF_[localIdx] = fields[2 * N + bufferIdx];
					xVelF_[localIdx] = fields[3 * N + bufferIdx];
					yVelF_[localIdx] = fields[4 * N + bufferIdx];
					zVelF_[localIdx] = fields[5 * N + bufferIdx];
					pressureF_[localIdx] = fields[6 * N + bufferIdx];
				}
			},
			tbb::auto_partitioner{});
		fluidAppendLocalIdx += N;
	};
	const auto appendFluidRecvSegments = [&](const uint64_t beginSegmentIdx, const uint64_t endSegmentIdx)
	{
		for (uint64_t segmentIdx = beginSegmentIdx; segmentIdx != endSegmentIdx; segmentIdx++)
		{
			const uint64_t segmentBegin = redistRecvSegmentBeginsF_[segmentIdx];
			appendFluidPayloadSegment(
				redistRecvIdsF_.data() + segmentBegin,
				redistRecvFieldsF_.data() + N_FLUID_PAYLOAD_FIELDS * segmentBegin,
				redistRecvSegmentBeginsF_[segmentIdx + 1] - segmentBegin);
		}
	};
	const uint64_t localHaloBeginF = redistSendSegmentBeginsF_[redistSendSegmentBeginsF_.size() - 2];
	appendFluidRecvSegments(0, N_recvSegmentsF / 2);
	appendFluidPayloadSegment(
		redistSendIdsF_.data() + localHaloBeginF,
		redistSendFieldsF_.data() + N_FLUID_PAYLOAD_FIELDS * localHaloBeginF,
		N_localHaloF);
	appendFluidRecvSegments(N_recvSegmentsF / 2, N_recvSegmentsF);

	if (redistributeParticlesB)
	{
		// append received owners, local halos, and received halos after the retained boundary prefix
		// (index blocks processed in parallel, and fields sequentially within each block)
		uint64_t boundaryAppendLocalIdx = mutationB->N_retained;
		const auto appendBoundaryPayloadSegment = [&](const uint64_t* ids, const float* fields, const uint64_t N)
		{
			const uint64_t appendBegin = boundaryAppendLocalIdx;
			tbb::parallel_for(
				tbb::blocked_range<uint64_t>(0, N, particleAppendBlockSize_),
				[&](const tbb::blocked_range<uint64_t>& blockRange)
				{
					for (uint64_t bufferIdx = blockRange.begin(); bufferIdx != blockRange.end(); bufferIdx++)
					{
						const uint64_t localIdx = appendBegin + bufferIdx;
						idB_[localIdx] = ids[bufferIdx];
						xPosB_[localIdx] = fields[0 * N + bufferIdx];
						yPosB_[localIdx] = fields[1 * N + bufferIdx];
						zPosB_[localIdx] = fields[2 * N + bufferIdx];
						volB_[localIdx] = fields[3 * N + bufferIdx];
						psiB_[localIdx] = fields[4 * N + bufferIdx];
					}
				},
				tbb::auto_partitioner{});
			boundaryAppendLocalIdx += N;
		};
		const auto appendBoundaryRecvSegments = [&](const uint64_t beginSegmentIdx, const uint64_t endSegmentIdx)
		{
			for (uint64_t segmentIdx = beginSegmentIdx; segmentIdx != endSegmentIdx; segmentIdx++)
			{
				const uint64_t segmentBegin = redistRecvSegmentBeginsB_[segmentIdx];
				appendBoundaryPayloadSegment(
					redistRecvIdsB_.data() + segmentBegin,
					redistRecvFieldsB_.data() + N_BOUNDARY_PAYLOAD_FIELDS * segmentBegin,
					redistRecvSegmentBeginsB_[segmentIdx + 1] - segmentBegin);
			}
		};
		const uint64_t localHaloBeginB = redistSendSegmentBeginsB_[redistSendSegmentBeginsB_.size() - 2];
		appendBoundaryRecvSegments(0, N_recvSegmentsB / 2);
		appendBoundaryPayloadSegment(
			redistSendIdsB_.data() + localHaloBeginB,
			redistSendFieldsB_.data() + N_BOUNDARY_PAYLOAD_FIELDS * localHaloBeginB,
			N_localHaloB);
		appendBoundaryRecvSegments(N_recvSegmentsB / 2, N_recvSegmentsB);
	}

	// append received owners, local halos, and received halos after the retained rigid prefix
	// (index blocks processed in parallel, and fields sequentially within each block)
	uint64_t rigidAppendLocalIdx = mutationR.N_retained;
	const auto appendRigidPayloadSegment = [&](const uint64_t* ids, const float* fields, const uint64_t N)
	{
		const uint64_t appendBegin = rigidAppendLocalIdx;
		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, N, particleAppendBlockSize_),
			[&](const tbb::blocked_range<uint64_t>& blockRange)
			{
				for (uint64_t bufferIdx = blockRange.begin(); bufferIdx != blockRange.end(); bufferIdx++)
				{
					const uint64_t localIdx = appendBegin + bufferIdx;
					idR_[localIdx] = ids[bufferIdx];
					bodyIdR_[localIdx] = std::bit_cast<uint32_t>(fields[0 * N + bufferIdx]);
					xPosRelR_[localIdx] = fields[1 * N + bufferIdx];
					yPosRelR_[localIdx] = fields[2 * N + bufferIdx];
					zPosRelR_[localIdx] = fields[3 * N + bufferIdx];
					volR_[localIdx] = fields[4 * N + bufferIdx];
					psiR_[localIdx] = fields[5 * N + bufferIdx];
				}
			},
			tbb::auto_partitioner{});
		rigidAppendLocalIdx += N;
	};
	const auto appendRigidRecvSegments = [&](const uint64_t beginSegmentIdx, const uint64_t endSegmentIdx)
	{
		for (uint64_t segmentIdx = beginSegmentIdx; segmentIdx != endSegmentIdx; segmentIdx++)
		{
			const uint64_t segmentBegin = redistRecvSegmentBeginsR_[segmentIdx];
			appendRigidPayloadSegment(
				redistRecvIdsR_.data() + segmentBegin,
				redistRecvFieldsR_.data() + N_RIGID_PAYLOAD_FIELDS * segmentBegin,
				redistRecvSegmentBeginsR_[segmentIdx + 1] - segmentBegin);
		}
	};
	const uint64_t localHaloBeginR = redistSendSegmentBeginsR_[redistSendSegmentBeginsR_.size() - 2];
	appendRigidRecvSegments(0, N_recvSegmentsR / 2);
	appendRigidPayloadSegment(
		redistSendIdsR_.data() + localHaloBeginR,
		redistSendFieldsR_.data() + N_RIGID_PAYLOAD_FIELDS * localHaloBeginR,
		N_localHaloR);
	appendRigidRecvSegments(N_recvSegmentsR / 2, N_recvSegmentsR);

	particleOffsetsR_ByBody_.clear();
	particleLocalIdxsR_ByBody_.clear();
	UpdateRigidParticles();

	// publish the rebuilt [ owned ][ halo ] layout and clear step work configured for the old one
	useDistributedParticleLayout_ = true;
	N_ownedF_ = mutationF.N_owned;
	if (redistributeParticlesB) { N_ownedB_ = mutationB->N_owned; }
	N_ownedR_ = mutationR.N_owned;
	outerFluidParticleLocalIdxs_.clear();
	pressureAccFluidParticleFlags_.clear();
	pressureAccChunkIdxs_.clear();
	innerFluidChunkIdxs_.clear();
	outerFluidChunkIdxs_.clear();
	chunkFlagsScratch_.clear();
	solverSyncSendLocalIdxsF_[0].clear();
	solverSyncSendLocalIdxsF_[1].clear();
	solverSyncRecvLocalIdxsF_[0].clear();
	solverSyncRecvLocalIdxsF_[1].clear();
	useDistributedStepWork_ = false;
	neighborList_->Resize(N_F_, N_B_, N_R_);
}

void SimBackend_CPU::CopyRigidBodyStateTo(
	Sync::RigidBodies& rigidBodies) const
{
	rigidBodies.N_ = N_RB_;
	rigidBodies.xCM = xCMRB_; rigidBodies.yCM = yCMRB_; rigidBodies.zCM = zCMRB_;
	rigidBodies.xVel = xVelRB_; rigidBodies.yVel = yVelRB_; rigidBodies.zVel = zVelRB_;
	rigidBodies.xOmega = xOmegaRB_; rigidBodies.yOmega = yOmegaRB_; rigidBodies.zOmega = zOmegaRB_;
	rigidBodies.xAngMom = xAngMomRB_; rigidBodies.yAngMom = yAngMomRB_; rigidBodies.zAngMom = zAngMomRB_;
	rigidBodies.a00 = a00RB_; rigidBodies.a01 = a01RB_; rigidBodies.a02 = a02RB_;
	rigidBodies.a10 = a10RB_; rigidBodies.a11 = a11RB_; rigidBodies.a12 = a12RB_;
	rigidBodies.a20 = a20RB_; rigidBodies.a21 = a21RB_; rigidBodies.a22 = a22RB_;
	rigidBodies.stopTimeLeft = stopTimeLeftRB_;
}

bool SimBackend_CPU::ApplyRigidBodyStateFrom(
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

	xCMRB_ = rigidBodies.xCM; yCMRB_ = rigidBodies.yCM; zCMRB_ = rigidBodies.zCM;
	xVelRB_ = rigidBodies.xVel; yVelRB_ = rigidBodies.yVel; zVelRB_ = rigidBodies.zVel;
	xOmegaRB_ = rigidBodies.xOmega; yOmegaRB_ = rigidBodies.yOmega; zOmegaRB_ = rigidBodies.zOmega;
	xAngMomRB_ = rigidBodies.xAngMom; yAngMomRB_ = rigidBodies.yAngMom; zAngMomRB_ = rigidBodies.zAngMom;
	a00RB_ = rigidBodies.a00; a01RB_ = rigidBodies.a01; a02RB_ = rigidBodies.a02;
	a10RB_ = rigidBodies.a10; a11RB_ = rigidBodies.a11; a12RB_ = rigidBodies.a12;
	a20RB_ = rigidBodies.a20; a21RB_ = rigidBodies.a21; a22RB_ = rigidBodies.a22;
	stopTimeLeftRB_ = rigidBodies.stopTimeLeft;
	UpdateRigidParticles();
	return true;
}

bool SimBackend_CPU::ConfigureDistributedParticleLayout(
	const uint32_t N_ownedF,
	const uint32_t N_ownedB,
	const uint32_t N_ownedR)
{
	if (N_ownedF > N_F_ || N_ownedB > N_B_ || N_ownedR > N_R_)
	{
		SPDLOG_ERROR(
			"Invalid CPU distributed particle layout (owned fluid={}, boundary={}, rigid={}).",
			N_ownedF, N_ownedB, N_ownedR);
		return false;
	}

	N_ownedF_ = N_ownedF;
	N_ownedB_ = N_ownedB;
	N_ownedR_ = N_ownedR;
	useDistributedParticleLayout_ = true;
	return true;
}

bool SimBackend_CPU::BuildFluidSolverSyncLists(
	const Dist::FluidSolverSyncListInput& input,
	Dist::FluidSolverSyncListOutput& output,
	std::string* failMsg)
{
	if (input.N_localF != N_F_ || input.N_ownedF > input.N_localF)
	{
		if (failMsg) { *failMsg = "Fluid particle layout does not match the backend fluid particle count."; }
		return false;
	}

	const bool built = Dist::BuildFluidSolverSyncLists_Parallel(
		input, idF_, xPosF_, yPosF_, zPosF_,
		outerFluidParticleLocalIdxs_, solverSyncSendLocalIdxsF_, solverSyncRecvLocalIdxsF_,
		output.peerSlices, solverSyncListWorkBuffers_, failMsg);
	output.N_outerF = static_cast<uint32_t>(outerFluidParticleLocalIdxs_.size());
	return built;
}

bool SimBackend_CPU::ConfigureDistributedStep(
	I_DistributedFluidSolverSync& distributedFluidSolverSync)
{
	if (!useDistributedParticleLayout_)
	{
		SPDLOG_ERROR("CPU distributed step work requires a configured particle layout.");
		return false;
	}

	distributedFluidSolverSync_ = &distributedFluidSolverSync;
	useDistributedStepWork_ = true;
	integrateRigidBodies_ = false;
	applyRigidBodyExternalForces_ = false;
	return true;
}

bool SimBackend_CPU::GetRigidBodyForceTorque(
	RigidBodyForceTorque& dst) const
{
	dst.Resize(N_RB_);
	dst.xForce = xForceRB_;
	dst.yForce = yForceRB_;
	dst.zForce = zForceRB_;
	dst.xTorque = xTorqueRB_;
	dst.yTorque = yTorqueRB_;
	dst.zTorque = zTorqueRB_;
	return true;
}

bool SimBackend_CPU::ApplyRigidBodyForceTorque(
	const RigidBodyForceTorque& forceTorque,
	const float timeStep)
{
	xForceRB_ = forceTorque.xForce;
	yForceRB_ = forceTorque.yForce;
	zForceRB_ = forceTorque.zForce;
	xTorqueRB_ = forceTorque.xTorque;
	yTorqueRB_ = forceTorque.yTorque;
	zTorqueRB_ = forceTorque.zTorque;

	benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_StateUpdate);
	PredictRigidBodies(timeStep);
	IntegrateRigidBodies(timeStep);
	UpdateRigidParticles();
	benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_StateUpdate);
	return true;
}

void SimBackend_CPU::ReserveFluidParticleFieldsForRedistribution()
{
	const uint32_t N_reservedF = static_cast<uint32_t>(Sim::CheckedCapacityWithSlack(
		N_F_,
		Base::ExtraPercent(N_F_, particleFieldExtraAllocCapacityPct_),
		Sim::MaxLocalParticleCount,
		"CPU particle reserve"));
	ReserveParticleFieldWithExtra(idF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(xPosF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(yPosF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(zPosF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(xVelF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(yVelF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(zVelF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(xVelPredF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(yVelPredF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(zVelPredF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(xAccPressF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(yAccPressF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(zAccPressF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(sourceTermF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(diagElemF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(pressureF_, N_reservedF, 0.0f);
	ReserveParticleFieldWithExtra(densityF_, N_reservedF, 0.0f);
	neighborSearch_->ReserveFluidParticleIdScratch(N_reservedF);
}

void SimBackend_CPU::ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(
	const bool computeFirstHaloLayerPressAcc)
{
	if (!useDistributedStepWork_) { return; }
	if (!neighborSearch_) { return; }

	std::span<const uint32_t> oldFluidLocalIdx_FromNewLocalIdx;
	std::span<const uint32_t> oldBoundaryLocalIdx_FromNewLocalIdx;
	if (!neighborSearch_->TryGetLastParticleReOrder(
		oldFluidLocalIdx_FromNewLocalIdx,
		oldBoundaryLocalIdx_FromNewLocalIdx))
	{
		BuildDistributedSolverChunkIdxs(computeFirstHaloLayerPressAcc);
		return;
	}

	if (oldFluidLocalIdx_FromNewLocalIdx.size() != N_F_)
	{
		throw std::runtime_error("Invalid CPU fluid particle re-order size.");
	}
	if (oldBoundaryLocalIdx_FromNewLocalIdx.size() != N_B_)
	{
		throw std::runtime_error("Invalid CPU boundary particle re-order size.");
	}

	// invert the re-order to allow direct index remapping
	// (already validated by the neighbor search in debug builds)
	Base::ResizeScratchVector(newFluidLocalIdx_FromOldLocalIdx_, N_F_);
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_F_),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t newLocalIdx = r.begin(); newLocalIdx != r.end(); newLocalIdx++)
			{
				const uint32_t oldLocalIdx = oldFluidLocalIdx_FromNewLocalIdx[newLocalIdx];
				if (oldLocalIdx >= N_F_)
				{
					throw std::runtime_error(
						"Invalid CPU fluid particle re-order index.");
				}

				newFluidLocalIdx_FromOldLocalIdx_[oldLocalIdx] = newLocalIdx;
			}
		},
		tbb::auto_partitioner{}
	);

	auto remapLocalIdxs = [this](
		std::vector<uint32_t>& localIdxs,
		const uint32_t beginValidLocalIdx,
		const uint32_t endValidLocalIdx,
		const char* failMsg)
	{
		tbb::parallel_for(
			tbb::blocked_range<uint64_t>(0, localIdxs.size()),
			[&](const tbb::blocked_range<uint64_t>& r)
			{
				for (uint64_t i = r.begin(); i != r.end(); i++)
				{
					uint32_t& localIdx = localIdxs[i];
					if (localIdx >= N_F_) { throw std::runtime_error(failMsg); }

					const uint32_t newLocalIdx = newFluidLocalIdx_FromOldLocalIdx_[localIdx];
					if (newLocalIdx < beginValidLocalIdx || newLocalIdx >= endValidLocalIdx)
					{
						throw std::runtime_error(failMsg);
					}

					localIdx = newLocalIdx;
				}
			},
			tbb::auto_partitioner{}
		);
	};

	remapLocalIdxs(outerFluidParticleLocalIdxs_, 0, N_ownedF_,
		"Invalid outer CPU fluid particle local index.");
	for (uint32_t haloExtentIdx = 0; haloExtentIdx != solverSyncSendLocalIdxsF_.size(); haloExtentIdx++)
	{
		remapLocalIdxs(solverSyncSendLocalIdxsF_[haloExtentIdx], 0, N_ownedF_,
			"Invalid solver sync send CPU fluid particle local index.");
		remapLocalIdxs(solverSyncRecvLocalIdxsF_[haloExtentIdx], N_ownedF_, N_F_,
			"Invalid solver sync receive CPU fluid particle local index.");
	}

	BuildDistributedSolverChunkIdxs(computeFirstHaloLayerPressAcc);
}

void SimBackend_CPU::BeginFluidFieldSync(
	const std::array<std::span<float>, 3>& fields,
	const uint32_t N_fields,
	const Base::DistHaloMode haloExtent,
	const FluidSolverSyncPhase phase)
{
	const std::vector<uint32_t>& sendLocalIdxs = solverSyncSendLocalIdxsF_[Base::GetIdx(haloExtent)];
	const std::vector<uint32_t>& recvLocalIdxs = solverSyncRecvLocalIdxsF_[Base::GetIdx(haloExtent)];
	const uint64_t N_sendValues = static_cast<uint64_t>(N_fields) * sendLocalIdxs.size();
	const uint64_t N_recvValues = static_cast<uint64_t>(N_fields) * recvLocalIdxs.size();

	benchmarksTracker_.StartBench(Bench::BenchOp::Dist_HaloFieldExchange);
	Base::ResizeGrowScratchVector(solverSyncSendPayloadF_, N_sendValues);
	Base::ResizeGrowScratchVector(solverSyncRecvPayloadF_, N_recvValues);

	// fields are interleaved per particle, so every peer slice stays one contiguous range
	tbb::parallel_for(
		tbb::blocked_range<uint64_t>(0, sendLocalIdxs.size(), solverSyncPackBlockSize_),
		[&](const tbb::blocked_range<uint64_t>& r)
		{
			for (uint64_t i = r.begin(); i != r.end(); i++)
			{
				const uint32_t localIdx = sendLocalIdxs[i];
				for (uint32_t fieldIdx = 0; fieldIdx != N_fields; fieldIdx++)
				{
					solverSyncSendPayloadF_[N_fields * i + fieldIdx] =
						fields[fieldIdx][localIdx];
				}
			}
		});

	distributedFluidSolverSync_->BeginFluidHaloExchange(
		std::as_bytes(std::span<const float>(solverSyncSendPayloadF_.data(), N_sendValues)),
		std::as_writable_bytes(std::span<float>(solverSyncRecvPayloadF_.data(), N_recvValues)),
		haloExtent,
		phase);
	solverSyncPendingFieldsF_ = fields;
	N_solverSyncPendingFields_ = N_fields;
	solverSyncPendingHaloExtent_ = haloExtent;
	benchmarksTracker_.StopBench(Bench::BenchOp::Dist_HaloFieldExchange);
}

void SimBackend_CPU::EndFluidFieldSync()
{
	benchmarksTracker_.StartBench(Bench::BenchOp::Dist_HaloFieldExchange);
	distributedFluidSolverSync_->EndFluidHaloExchange();

	// every halo slot is owned by exactly one peer, so the writes are disjoint
	const std::vector<uint32_t>& recvLocalIdxs =
		solverSyncRecvLocalIdxsF_[Base::GetIdx(solverSyncPendingHaloExtent_)];
	const uint32_t N_fields = N_solverSyncPendingFields_;
	tbb::parallel_for(
		tbb::blocked_range<uint64_t>(0, recvLocalIdxs.size(), solverSyncPackBlockSize_),
		[&](const tbb::blocked_range<uint64_t>& r)
		{
			for (uint64_t i = r.begin(); i != r.end(); i++)
			{
				const uint32_t localIdx = recvLocalIdxs[i];
				for (uint32_t fieldIdx = 0; fieldIdx != N_fields; fieldIdx++)
				{
					solverSyncPendingFieldsF_[fieldIdx][localIdx] =
						solverSyncRecvPayloadF_[N_fields * i + fieldIdx];
				}
			}
		});
	solverSyncPendingFieldsF_ = {};
	N_solverSyncPendingFields_ = 0;
	benchmarksTracker_.StopBench(Bench::BenchOp::Dist_HaloFieldExchange);
}

void SimBackend_CPU::ComputeInnerFluidChunksWithSyncProgress(
	const std::function<void()>& compute)
{
	// without worker threads this thread computes right away
	const uint64_t N_threads = tbb::global_control::active_value(tbb::global_control::max_allowed_parallelism);
	if (N_threads == 1)
	{
		compute();
		return;
	}

	// polling stops once the exchange is complete or the workers finished first
	std::atomic<bool> computeDone{ false };
	tbb::task_group computeGroup;
	computeGroup.run([&]()
	{
		compute();
		computeDone.store(true, std::memory_order_release);
	});
	const auto pollBegin = std::chrono::steady_clock::now();
	while (!computeDone.load(std::memory_order_acquire))
	{
		if (distributedFluidSolverSync_->ProgressFluidHaloExchange()) { break; }
	}
	// the computation ran one thread short while polling, that share of the time counts as halo field exchange
	const uint64_t pollNs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		std::chrono::steady_clock::now() - pollBegin).count());
	benchmarksTracker_.AddTimingSample(Bench::BenchOp::Dist_HaloFieldExchange, pollNs / N_threads);
	computeGroup.wait();
}

void SimBackend_CPU::SynchronizeFluidParticleFlagsToHalos(
	std::vector<uint8_t>& flags,
	const Base::DistHaloMode haloExtent,
	I_DistributedFluidSolverSync& distributedFluidSolverSync) const
{
	const std::vector<uint32_t>& sendLocalIdxs = solverSyncSendLocalIdxsF_[Base::GetIdx(haloExtent)];
	const std::vector<uint32_t>& recvLocalIdxs = solverSyncRecvLocalIdxsF_[Base::GetIdx(haloExtent)];
	Base::ResizeGrowScratchVector(solverSyncSendFlagsF_, sendLocalIdxs.size());
	Base::ResizeGrowScratchVector(solverSyncRecvFlagsF_, recvLocalIdxs.size());

	for (uint64_t i = 0; i != sendLocalIdxs.size(); i++)
	{
		solverSyncSendFlagsF_[i] = flags[sendLocalIdxs[i]];
	}

	distributedFluidSolverSync.BeginFluidHaloExchange(
		std::as_bytes(std::span<const uint8_t>(solverSyncSendFlagsF_.data(), sendLocalIdxs.size())),
		std::as_writable_bytes(std::span<uint8_t>(solverSyncRecvFlagsF_.data(), recvLocalIdxs.size())),
		haloExtent,
		FluidSolverSyncPhase::ExportSurfaceFlags);
	distributedFluidSolverSync.EndFluidHaloExchange();

	for (uint64_t i = 0; i != recvLocalIdxs.size(); i++)
	{
		flags[recvLocalIdxs[i]] = solverSyncRecvFlagsF_[i];
	}
}

void SimBackend_CPU::BuildLoadProbeSegments()
{
	const Sim::SELLNeighborCount* countsFF = neighborList_->CountsFF();
	const Sim::SELLNeighborCount* countsFB = neighborList_->CountsFB();
	const Sim::SELLNeighborCount* countsFR = neighborList_->CountsFR();

	// adds the lanes plus neighbor counts of each segment's chunks to its sample
	const auto sumSegments = [&](const Dist::LoadProbeList list, const std::vector<uint32_t>& chunkIdxs)
	{
		const uint32_t N_chunks = static_cast<uint32_t>(chunkIdxs.size());
		for (uint32_t seg = 0; seg != Dist::LOAD_PROBE_SEGMENTS_PER_LIST; seg++)
		{
			Dist::LoadProbeSegmentSample& sample = loadProbe_.Segment(list, seg);
			const uint32_t segEnd = Dist::LoadProbeRecorder::SegmentBegin(N_chunks, seg + 1);
			for (uint32_t pos = Dist::LoadProbeRecorder::SegmentBegin(N_chunks, seg); pos != segEnd; pos++)
			{
				const uint32_t begin = chunkIdxs[pos] * CPU::N_SIMD_WIDTH;
				const uint32_t end = std::min(begin + CPU::N_SIMD_WIDTH, N_ownedF_);
				for (uint32_t i = begin; i < end; i++)
				{
					sample.N_nbrsFF += countsFF[i];
					sample.N_nbrsFB += countsFB[i];
					sample.N_nbrsFR += countsFR[i];
				}
				sample.N_lanes += end > begin ? end - begin : 0;
			}
		}
	};
	sumSegments(Dist::LoadProbeList::Outer, outerFluidChunkIdxs_);
	sumSegments(Dist::LoadProbeList::Inner, innerFluidChunkIdxs_);
	sumSegments(Dist::LoadProbeList::Query, pressureAccChunkIdxs_);
}

void SimBackend_CPU::BuildDistributedSolverChunkIdxs(
	const bool computeFirstHaloLayerPressAcc)
{
	// marking chunks that hold at least one of the particles yields the chunk indices in ascending order
	// (the callers validate the local indices against the fluid particle count)
	const uint32_t N_chunks = (N_F_ + CPU::N_SIMD_WIDTH - 1) / CPU::N_SIMD_WIDTH;
	const uint32_t N_ownedChunks = (N_ownedF_ + CPU::N_SIMD_WIDTH - 1) / CPU::N_SIMD_WIDTH;

	// pressure acceleration covers the owned prefix plus the single-halo receive list in DoubleHalo mode
	// TODO: parallelize with TBB?
	pressureAccFluidParticleFlags_.assign(N_ownedF_, 1);
	pressureAccFluidParticleFlags_.resize(N_F_, 0);
	chunkFlagsScratch_.assign(N_chunks, 0);
	std::fill(chunkFlagsScratch_.begin(), chunkFlagsScratch_.begin() + N_ownedChunks, uint8_t{ 1 });
	if (computeFirstHaloLayerPressAcc)
	{
		for (const uint32_t localIdx :
			solverSyncRecvLocalIdxsF_[Base::GetIdx(Base::DistHaloMode::SingleHalo)])
		{
			pressureAccFluidParticleFlags_[localIdx] = 1;
			chunkFlagsScratch_[localIdx / CPU::N_SIMD_WIDTH] = 1;
		}
	}

	pressureAccChunkIdxs_.clear();
	pressureAccChunkIdxs_.reserve(N_chunks);
	for (uint32_t chunkIdx = 0; chunkIdx != N_chunks; chunkIdx++)
	{
		if (chunkFlagsScratch_[chunkIdx] != 0) { pressureAccChunkIdxs_.push_back(chunkIdx); }
	}

	#if defined(_DEBUG)
	// exhaustively validate that the chunk indices are strictly ascending and in range,
	// so the count query can treat a full-length list as covering every chunk
	const uint32_t N_pressureAccChunks = static_cast<uint32_t>(pressureAccChunkIdxs_.size());
	for (uint32_t i = 0; i != N_pressureAccChunks; i++)
	{
		if (pressureAccChunkIdxs_[i] >= N_chunks
			|| (i > 0 && pressureAccChunkIdxs_[i] <= pressureAccChunkIdxs_[i - 1]))
		{
			throw std::runtime_error(
				"Invalid pressure-acceleration CPU fluid chunk index.");
		}
	}
	#endif

	chunkFlagsScratch_.assign(N_ownedChunks, 0);
	for (const uint32_t localIdx : outerFluidParticleLocalIdxs_)
	{
		chunkFlagsScratch_[localIdx / CPU::N_SIMD_WIDTH] = 1;
	}

	innerFluidChunkIdxs_.clear();
	outerFluidChunkIdxs_.clear();
	innerFluidChunkIdxs_.reserve(N_ownedChunks);
	outerFluidChunkIdxs_.reserve(N_ownedChunks);
	for (uint32_t chunkIdx = 0; chunkIdx != N_ownedChunks; chunkIdx++)
	{
		std::vector<uint32_t>& dst = chunkFlagsScratch_[chunkIdx] != 0
			? outerFluidChunkIdxs_ : innerFluidChunkIdxs_;
		dst.push_back(chunkIdx);
	}
}
