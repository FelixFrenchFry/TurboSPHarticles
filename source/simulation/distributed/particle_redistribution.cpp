// particle_redistribution.cpp

// external
#include <algorithm>
#include <chrono>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

// internal
#include "source/base/helpers.h"
#include "particle_redistribution.h"
#include "mpi_context.h"



using namespace Dist;

uint64_t Dist::AggregateParticleTrafficCounts(
	const std::span<const int> packedCounts,
	const int lane,
	const int laneCount,
	const char* const countName)
{
	if (laneCount <= 0 || lane < 0 || lane >= laneCount ||
		packedCounts.size() % static_cast<uint64_t>(laneCount) != 0)
	{
		throw std::runtime_error("Invalid packed particle traffic count layout.");
	}

	uint64_t total = 0;
	for (uint64_t countIdx = static_cast<uint64_t>(lane);
		countIdx < packedCounts.size();
		countIdx += static_cast<uint64_t>(laneCount))
	{
		const int count = packedCounts[countIdx];
		if (count < 0)
		{
			throw std::runtime_error(std::string(countName) + " contains a negative count.");
		}
		total = Sim::CheckedParticleAdd(
			total, static_cast<uint64_t>(count), countName);
	}
	return total;
}

Mem::MemUsage ParticleRedistributionMgr::GetScratchMemoryUsage() const
{
	Mem::MemUsage usage{};

	Mem::Add(usage, Mem::MemUsageOf_Vector(N_particlesF_ByRouteBucket_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(N_particlesB_ByRouteBucket_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(N_particlesR_ByRouteBucket_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(sendCounts_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(recvCounts_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(N_particlesF_ByRecvSegment_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(N_particlesB_ByRecvSegment_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(N_particlesR_ByRecvSegment_));

	return usage;
}

bool ParticleRedistributionMgr::ValidateFluidParticleView(
	const Sync::FluidConstView& particlesF,
	const DistParticleState& particleStateF,
	const uint64_t N_globalF,
	std::string* failMsg)
{
	const uint32_t N_localF = particlesF.N_;

	// check that all fluid particle fields have the same size
	const auto fluidSizeMatches = [N_localF](const auto& values)
	{
		return values.size() == N_localF;
	};
	if (!fluidSizeMatches(particlesF.id) ||
		!fluidSizeMatches(particlesF.xPos) ||
		!fluidSizeMatches(particlesF.yPos) ||
		!fluidSizeMatches(particlesF.zPos) ||
		!fluidSizeMatches(particlesF.xVel) ||
		!fluidSizeMatches(particlesF.yVel) ||
		!fluidSizeMatches(particlesF.zVel) ||
		!fluidSizeMatches(particlesF.xVelPred) ||
		!fluidSizeMatches(particlesF.yVelPred) ||
		!fluidSizeMatches(particlesF.zVelPred) ||
		!fluidSizeMatches(particlesF.xAccPress) ||
		!fluidSizeMatches(particlesF.yAccPress) ||
		!fluidSizeMatches(particlesF.zAccPress) ||
		!fluidSizeMatches(particlesF.sourceTerm) ||
		!fluidSizeMatches(particlesF.diagElem) ||
		!fluidSizeMatches(particlesF.pressure) ||
		!fluidSizeMatches(particlesF.density))
	{
		if (failMsg) { *failMsg = "Backend fluid particle view has inconsistent field sizes."; }
		return false;
	}

	// check that the particle layout matches the view (exhaustive in debug builds)
	return particleStateF.IsValidLocalParticleState(particlesF.id, N_globalF, failMsg);
}

bool ParticleRedistributionMgr::ValidateBoundaryParticleView(
	const Sync::BoundaryConstView& particlesB,
	const DistParticleState& particleStateB,
	const uint64_t N_globalB,
	std::string* failMsg)
{
	const uint32_t N_localB = particlesB.N_;

	// check that all boundary particle fields have the same size
	const auto boundarySizeMatches = [N_localB](const auto& values)
	{
		return values.size() == N_localB;
	};
	if (!boundarySizeMatches(particlesB.id) ||
		!boundarySizeMatches(particlesB.xPos) ||
		!boundarySizeMatches(particlesB.yPos) ||
		!boundarySizeMatches(particlesB.zPos) ||
		!boundarySizeMatches(particlesB.volB) ||
		!boundarySizeMatches(particlesB.psiB))
	{
		if (failMsg) { *failMsg = "Backend boundary particle view has inconsistent field sizes."; }
		return false;
	}

	// check that the particle layout matches the view (exhaustive in debug builds)
	return particleStateB.IsValidLocalParticleState(particlesB.id, N_globalB, failMsg);
}

void ParticleRedistributionMgr::ClearRouteCounts()
{
	std::fill(N_particlesF_ByRouteBucket_.begin(), N_particlesF_ByRouteBucket_.end(), 0u);
	std::fill(N_particlesB_ByRouteBucket_.begin(), N_particlesB_ByRouteBucket_.end(), 0u);
	std::fill(N_particlesR_ByRouteBucket_.begin(), N_particlesR_ByRouteBucket_.end(), 0u);
}

void ParticleRedistributionMgr::PrepareBuffers(const int N_ranks)
{
	// boundary counts stay zero when boundary particles do not redistribute
	N_particlesF_ByRouteBucket_.assign(2 * static_cast<uint64_t>(N_ranks), 0);
	N_particlesB_ByRouteBucket_.assign(2 * static_cast<uint64_t>(N_ranks), 0);
	N_particlesR_ByRouteBucket_.assign(2 * static_cast<uint64_t>(N_ranks), 0);

	// reset the send and receive counts between this rank and every other rank
	sendCounts_.assign(static_cast<uint64_t>(N_ranks) * PARTICLE_REDISTRIBUTION_LANE_COUNT, 0);
	recvCounts_.clear();
}

bool ParticleRedistributionMgr::RouteOwnedParticles(
	Sim::I_DistributedParticleBackend& distParticleBackend,
	const DistParticleState& particleStateF,
	const DistParticleState& particleStateB,
	const DistParticleState& particleStateR,
	const bool redistributeParticlesB,
	std::string* failMsg)
{
	// route fluid migration and halos
	if (!distParticleBackend.RouteOwnedFluidParticles(
		particleStateF.N_owned, particleStateF.N_owned + particleStateF.N_halo,
		N_particlesF_ByRouteBucket_, failMsg))
	{
		return false;
	}

	// route boundary migration and halos
	// (only if needed, since boundary particles are static)
	if (redistributeParticlesB &&
		!distParticleBackend.RouteOwnedBoundaryParticles(
			particleStateB.N_owned, particleStateB.N_owned + particleStateB.N_halo,
			N_particlesB_ByRouteBucket_, failMsg))
	{
		return false;
	}

	// route rigid migration and halos
	return distParticleBackend.RouteOwnedRigidParticles(
		particleStateR.N_owned, particleStateR.N_owned + particleStateR.N_halo,
		N_particlesR_ByRouteBucket_, failMsg);
}

void ParticleRedistributionMgr::PackSendBuffers(
	Sim::I_DistributedParticleBackend& distParticleBackend,
	const bool redistributeParticlesB,
	const int rank, const int N_ranks)
{
	const auto checkedCount = [](const uint64_t N, const char* particleTypeName)
	{
		if (N > static_cast<uint64_t>(std::numeric_limits<int>::max()))
		{
			throw std::runtime_error(
				std::string("Particle redistribution count exceeds MPI int range for ") + particleTypeName + " particles.");
		}
		return static_cast<int>(N);
	};

	// send counts per destination rank, the backend packs its own send segments
	for (int dstRank = 0; dstRank != N_ranks; dstRank++)
	{
		if (dstRank == rank) { continue; }

		int* const sendCounts = sendCounts_.data() +
			static_cast<uint64_t>(dstRank) * PARTICLE_REDISTRIBUTION_LANE_COUNT;
		const uint64_t ownedBucket = static_cast<uint64_t>(dstRank);
		const uint64_t haloBucket = static_cast<uint64_t>(N_ranks) + dstRank;

		// fluid particles
		sendCounts[PARTICLE_REDISTRIBUTION_LANE_OWNED_FLUID] = checkedCount(N_particlesF_ByRouteBucket_[ownedBucket], "fluid");
		sendCounts[PARTICLE_REDISTRIBUTION_LANE_HALO_FLUID] = checkedCount(N_particlesF_ByRouteBucket_[haloBucket], "fluid");

		// boundary particles
		if (redistributeParticlesB) // (only if required)
		{
			sendCounts[PARTICLE_REDISTRIBUTION_LANE_OWNED_BOUNDARY] = checkedCount(N_particlesB_ByRouteBucket_[ownedBucket], "boundary");
			sendCounts[PARTICLE_REDISTRIBUTION_LANE_HALO_BOUNDARY] = checkedCount(N_particlesB_ByRouteBucket_[haloBucket], "boundary");
		}

		// rigid particles
		sendCounts[PARTICLE_REDISTRIBUTION_LANE_OWNED_RIGID] = checkedCount(N_particlesR_ByRouteBucket_[ownedBucket], "rigid");
		sendCounts[PARTICLE_REDISTRIBUTION_LANE_HALO_RIGID] = checkedCount(N_particlesR_ByRouteBucket_[haloBucket], "rigid");
	}

	distParticleBackend.PackFluidRedistributionPayloads();
	if (redistributeParticlesB)
	{
		distParticleBackend.PackBoundaryRedistributionPayloads();
	}
	distParticleBackend.PackRigidRedistributionPayloads();

	// store aggregate traffic counts for diagnostics
	redistStats_.N_sentOwnedF = Sim::CheckedLocalParticleCount(
		AggregateParticleTrafficCounts(
			sendCounts_, PARTICLE_REDISTRIBUTION_LANE_OWNED_FLUID,
			PARTICLE_REDISTRIBUTION_LANE_COUNT, "Sent owned fluid particle count"),
		"Sent owned fluid particle count");
	redistStats_.N_sentHaloF = AggregateParticleTrafficCounts(
		sendCounts_, PARTICLE_REDISTRIBUTION_LANE_HALO_FLUID,
		PARTICLE_REDISTRIBUTION_LANE_COUNT, "Sent halo fluid particle count");
	redistStats_.N_sentOwnedB = Sim::CheckedLocalParticleCount(
		AggregateParticleTrafficCounts(
			sendCounts_, PARTICLE_REDISTRIBUTION_LANE_OWNED_BOUNDARY,
			PARTICLE_REDISTRIBUTION_LANE_COUNT, "Sent owned boundary particle count"),
		"Sent owned boundary particle count");
	redistStats_.N_sentHaloB = AggregateParticleTrafficCounts(
		sendCounts_, PARTICLE_REDISTRIBUTION_LANE_HALO_BOUNDARY,
		PARTICLE_REDISTRIBUTION_LANE_COUNT, "Sent halo boundary particle count");
	redistStats_.N_sentOwnedR = Sim::CheckedLocalParticleCount(
		AggregateParticleTrafficCounts(
			sendCounts_, PARTICLE_REDISTRIBUTION_LANE_OWNED_RIGID,
			PARTICLE_REDISTRIBUTION_LANE_COUNT, "Sent owned rigid particle count"),
		"Sent owned rigid particle count");
	redistStats_.N_sentHaloR = AggregateParticleTrafficCounts(
		sendCounts_, PARTICLE_REDISTRIBUTION_LANE_HALO_RIGID,
		PARTICLE_REDISTRIBUTION_LANE_COUNT, "Sent halo rigid particle count");
}

bool ParticleRedistributionMgr::PrepareReceiveBuffers(
	Sim::I_DistributedParticleBackend& distParticleBackend,
	const int rank, const int N_ranks,
	std::string* failMsg)
{
	// validate the final retained + received + halo layout before any receive payload allocation
	const uint64_t N_recvOwnedF = AggregateParticleTrafficCounts(
		recvCounts_, PARTICLE_REDISTRIBUTION_LANE_OWNED_FLUID,
		PARTICLE_REDISTRIBUTION_LANE_COUNT, "Received owned fluid particle count");
	const uint64_t N_recvHaloF = AggregateParticleTrafficCounts(
		recvCounts_, PARTICLE_REDISTRIBUTION_LANE_HALO_FLUID,
		PARTICLE_REDISTRIBUTION_LANE_COUNT, "Received halo fluid particle count");
	const uint64_t N_recvOwnedB = AggregateParticleTrafficCounts(
		recvCounts_, PARTICLE_REDISTRIBUTION_LANE_OWNED_BOUNDARY,
		PARTICLE_REDISTRIBUTION_LANE_COUNT, "Received owned boundary particle count");
	const uint64_t N_recvHaloB = AggregateParticleTrafficCounts(
		recvCounts_, PARTICLE_REDISTRIBUTION_LANE_HALO_BOUNDARY,
		PARTICLE_REDISTRIBUTION_LANE_COUNT, "Received halo boundary particle count");

	const uint64_t N_recvOwnedR = AggregateParticleTrafficCounts(
		recvCounts_, PARTICLE_REDISTRIBUTION_LANE_OWNED_RIGID,
		PARTICLE_REDISTRIBUTION_LANE_COUNT, "Received owned rigid particle count");
	const uint64_t N_recvHaloR = AggregateParticleTrafficCounts(
		recvCounts_, PARTICLE_REDISTRIBUTION_LANE_HALO_RIGID,
		PARTICLE_REDISTRIBUTION_LANE_COUNT, "Received halo rigid particle count");

	const uint64_t N_ownedF = Sim::CheckedParticleAdd(
		N_particlesF_ByRouteBucket_[rank],
		N_recvOwnedF,
		"Owned fluid particle count");
	const uint64_t N_haloF = Sim::CheckedParticleAdd(
		N_particlesF_ByRouteBucket_[static_cast<uint64_t>(N_ranks) + rank],
		N_recvHaloF,
		"Halo fluid particle count");
	(void)Sim::CheckedCombinedLocalParticleCount(
		N_ownedF, N_haloF, "Local fluid particle count");

	const uint64_t N_ownedB = Sim::CheckedParticleAdd(
		N_particlesB_ByRouteBucket_[rank],
		N_recvOwnedB,
		"Owned boundary particle count");
	const uint64_t N_haloB = Sim::CheckedParticleAdd(
		N_particlesB_ByRouteBucket_[static_cast<uint64_t>(N_ranks) + rank],
		N_recvHaloB,
		"Halo boundary particle count");
	(void)Sim::CheckedCombinedLocalParticleCount(
		N_ownedB, N_haloB, "Local boundary particle count");

	const uint64_t N_ownedR = Sim::CheckedParticleAdd(
		N_particlesR_ByRouteBucket_[rank],
		N_recvOwnedR,
		"Owned rigid particle count");
	const uint64_t N_haloR = Sim::CheckedParticleAdd(
		N_particlesR_ByRouteBucket_[static_cast<uint64_t>(N_ranks) + rank],
		N_recvHaloR,
		"Halo rigid particle count");
	(void)Sim::CheckedCombinedLocalParticleCount(
		N_ownedR, N_haloR, "Local rigid particle count");

	// receive totals fit the validated local populations
	redistStats_.N_recvOwnedF = static_cast<uint32_t>(N_recvOwnedF);
	redistStats_.N_recvHaloF = N_recvHaloF;
	redistStats_.N_recvOwnedB = static_cast<uint32_t>(N_recvOwnedB);
	redistStats_.N_recvHaloB = N_recvHaloB;
	redistStats_.N_recvOwnedR = static_cast<uint32_t>(N_recvOwnedR);
	redistStats_.N_recvHaloR = N_recvHaloR;

	// configure one compact receive buffer per source rank
	// (the backend sizes the receive segments, per source rank owned, then per source rank halo)
	N_particlesF_ByRecvSegment_.assign(2 * static_cast<uint64_t>(N_ranks), 0);
	N_particlesB_ByRecvSegment_.assign(2 * static_cast<uint64_t>(N_ranks), 0);
	N_particlesR_ByRecvSegment_.assign(2 * static_cast<uint64_t>(N_ranks), 0);
	for (int srcRank = 0; srcRank != N_ranks; srcRank++)
	{
		if (srcRank == rank) { continue; }

		const int* const recvCounts = recvCounts_.data() +
			static_cast<uint64_t>(srcRank) * PARTICLE_REDISTRIBUTION_LANE_COUNT;
		for (int laneIdx = 0; laneIdx != PARTICLE_REDISTRIBUTION_LANE_COUNT; laneIdx++)
		{
			if (recvCounts[laneIdx] < 0)
			{
				if (failMsg) { *failMsg = "Received particle count is negative."; }
				return false;
			}
		}

		N_particlesF_ByRecvSegment_[srcRank] =
			static_cast<uint32_t>(recvCounts[PARTICLE_REDISTRIBUTION_LANE_OWNED_FLUID]);
		N_particlesF_ByRecvSegment_[N_ranks + srcRank] =
			static_cast<uint32_t>(recvCounts[PARTICLE_REDISTRIBUTION_LANE_HALO_FLUID]);
		N_particlesB_ByRecvSegment_[srcRank] =
			static_cast<uint32_t>(recvCounts[PARTICLE_REDISTRIBUTION_LANE_OWNED_BOUNDARY]);
		N_particlesB_ByRecvSegment_[N_ranks + srcRank] =
			static_cast<uint32_t>(recvCounts[PARTICLE_REDISTRIBUTION_LANE_HALO_BOUNDARY]);
		N_particlesR_ByRecvSegment_[srcRank] =
			static_cast<uint32_t>(recvCounts[PARTICLE_REDISTRIBUTION_LANE_OWNED_RIGID]);
		N_particlesR_ByRecvSegment_[N_ranks + srcRank] =
			static_cast<uint32_t>(recvCounts[PARTICLE_REDISTRIBUTION_LANE_HALO_RIGID]);
	}
	distParticleBackend.ReserveFluidRedistributionReceives(N_particlesF_ByRecvSegment_);
	distParticleBackend.ReserveBoundaryRedistributionReceives(N_particlesB_ByRecvSegment_);
	distParticleBackend.ReserveRigidRedistributionReceives(N_particlesR_ByRecvSegment_);

	return true;
}

void ParticleRedistributionMgr::ExchangePayloads(
	Sim::I_DistributedParticleBackend& distParticleBackend,
	const bool redistributeParticlesB,
	const int rank, const int N_ranks,
	const MpiContext& mpiContext)
{
	std::vector<MPI_Request> requests;

	// the payload segments live in the backend, each sent as its ids and its payload fields
	const auto queueIRecvSegment = [&](const Sim::PayloadSegmentBytes segment, const int srcRank, const int tagBase)
	{
		if (segment.ids.empty()) { return; }
		mpiContext.IRecvBytesChunked(segment.ids.data(), segment.ids.size(), srcRank, tagBase + 2, requests);
		mpiContext.IRecvBytesChunked(segment.fields.data(), segment.fields.size(), srcRank, tagBase + 3, requests);
	};
	const auto queueISendSegment = [&](const Sim::PayloadSegmentBytes segment, const int dstRank, const int tagBase)
	{
		if (segment.ids.empty()) { return; }
		mpiContext.ISendBytesChunked(segment.ids.data(), segment.ids.size(), dstRank, tagBase + 2, requests);
		mpiContext.ISendBytesChunked(segment.fields.data(), segment.fields.size(), dstRank, tagBase + 3, requests);
	};

	// post receives before matching sends, receives rotate upward from the next rank
	for (int i = 1; i < N_ranks; i++)
	{
		const int srcRank = (rank + i) % N_ranks;

		queueIRecvSegment(
			distParticleBackend.GetFluidRedistributionRecvSegment(static_cast<uint32_t>(srcRank)),
			srcRank, PARTICLE_REDISTRIBUTION_TAG_OWNED_FLUID);
		queueIRecvSegment(
			distParticleBackend.GetFluidRedistributionRecvSegment(static_cast<uint32_t>(N_ranks + srcRank)),
			srcRank, PARTICLE_REDISTRIBUTION_TAG_HALO_FLUID);
		queueIRecvSegment(
			distParticleBackend.GetBoundaryRedistributionRecvSegment(static_cast<uint32_t>(srcRank)),
			srcRank, PARTICLE_REDISTRIBUTION_TAG_OWNED_BOUNDARY);
		queueIRecvSegment(
			distParticleBackend.GetBoundaryRedistributionRecvSegment(static_cast<uint32_t>(N_ranks + srcRank)),
			srcRank, PARTICLE_REDISTRIBUTION_TAG_HALO_BOUNDARY);
		queueIRecvSegment(
			distParticleBackend.GetRigidRedistributionRecvSegment(static_cast<uint32_t>(srcRank)),
			srcRank, PARTICLE_REDISTRIBUTION_TAG_OWNED_RIGID);
		queueIRecvSegment(
			distParticleBackend.GetRigidRedistributionRecvSegment(static_cast<uint32_t>(N_ranks + srcRank)),
			srcRank, PARTICLE_REDISTRIBUTION_TAG_HALO_RIGID);
	}

	// post sends for all six payload lanes, sends rotate downward from the previous rank
	for (int i = 1; i < N_ranks; i++)
	{
		const int dstRank = (rank - i + N_ranks) % N_ranks;

		queueISendSegment(
			distParticleBackend.GetFluidRedistributionSendSegment(static_cast<uint32_t>(2 * dstRank)),
			dstRank, PARTICLE_REDISTRIBUTION_TAG_OWNED_FLUID);
		queueISendSegment(
			distParticleBackend.GetFluidRedistributionSendSegment(static_cast<uint32_t>(2 * dstRank + 1)),
			dstRank, PARTICLE_REDISTRIBUTION_TAG_HALO_FLUID);
		if (redistributeParticlesB)
		{
			queueISendSegment(
				distParticleBackend.GetBoundaryRedistributionSendSegment(static_cast<uint32_t>(2 * dstRank)),
				dstRank, PARTICLE_REDISTRIBUTION_TAG_OWNED_BOUNDARY);
			queueISendSegment(
				distParticleBackend.GetBoundaryRedistributionSendSegment(static_cast<uint32_t>(2 * dstRank + 1)),
				dstRank, PARTICLE_REDISTRIBUTION_TAG_HALO_BOUNDARY);
		}
		queueISendSegment(
			distParticleBackend.GetRigidRedistributionSendSegment(static_cast<uint32_t>(2 * dstRank)),
			dstRank, PARTICLE_REDISTRIBUTION_TAG_OWNED_RIGID);
		queueISendSegment(
			distParticleBackend.GetRigidRedistributionSendSegment(static_cast<uint32_t>(2 * dstRank + 1)),
			dstRank, PARTICLE_REDISTRIBUTION_TAG_HALO_RIGID);
	}

	mpiContext.WaitAll(requests, "particle redistribution payloads");
}

bool ParticleRedistributionMgr::PrepareBackendAppendedParticleMutation(
	const uint32_t N_retained,
	const uint64_t N_localHalo,
	const uint32_t N_recvOwned,
	const uint64_t N_recvHalo,
	DistParticleState& rebuiltParticleState,
	std::string* failMsg)
{
	// size the rebuilt layout from the validated receive totals
	const uint64_t N_owned_U64 = Sim::CheckedParticleAdd(N_retained, N_recvOwned, "Owned particle count");
	const uint64_t N_halo_U64 = Sim::CheckedParticleAdd(N_localHalo, N_recvHalo, "Halo particle count");
	const uint32_t N_local = Sim::CheckedCombinedLocalParticleCount(
		N_owned_U64, N_halo_U64, "Local particle count");

	// fluid outer particles are listed with the solver sync lists, boundary and rigid ones are not tracked
	rebuiltParticleState = {
		.N_owned = static_cast<uint32_t>(N_owned_U64),
		.N_halo = static_cast<uint32_t>(N_halo_U64) };

	return rebuiltParticleState.IsValidLocalParticleLayout(N_local, failMsg);
}

bool ParticleRedistributionMgr::BuildExchangeRoutes(
	Sim::I_DistributedParticleBackend& distParticleBackend,
	const Sync::FluidConstView& particlesF,
	const Sync::BoundaryConstView& particlesB,
	const Sync::RigidConstView& particlesR,
	const Sync::RigidBodies& rigidBodies,
	const DistParticleState& particleStateF,
	const DistParticleState& particleStateB,
	const DistParticleState& particleStateR,
	const bool redistributeParticlesB,
	const int rank, const int N_ranks,
	const uint64_t N_globalF, const uint64_t N_globalB, const uint64_t N_globalR,
	std::string* failMsg)
{
	// validate the rank and backend views before replacing reusable routes
	{
		if (failMsg) { failMsg->clear(); }
		if (rank < 0 || rank >= N_ranks)
		{
			if (failMsg) { *failMsg = "Particle redistribution rank is out of range."; }
			return false;
		}
		// the particle views are pulled in debug builds only, the backend checks their layouts while routing
		#if defined(_DEBUG)
		if (!ValidateFluidParticleView(particlesF, particleStateF, N_globalF, failMsg))
		{
			return false;
		}
		if (redistributeParticlesB &&
			!ValidateBoundaryParticleView(particlesB, particleStateB, N_globalB, failMsg))
		{
			return false;
		}
		if (!particleStateR.IsValidLocalParticleState(particlesR.id, N_globalR, failMsg))
		{
			return false;
		}
		if (!ValidateLocalRigidParticleAttachments(particlesR, rigidBodies, failMsg))
		{
			return false;
		}
		#else
		(void)particlesF;
		(void)particlesB;
		(void)particlesR;
		(void)rigidBodies;
		(void)N_globalF;
		(void)N_globalB;
		(void)N_globalR;
		#endif

		PrepareBuffers(N_ranks);
	}

	try
	{
		const bool routesValid = RouteOwnedParticles(
			distParticleBackend,
			particleStateF, particleStateB, particleStateR,
			redistributeParticlesB, failMsg);
		if (!routesValid) { ClearRouteCounts(); }
		return routesValid;
	}
	catch (...)
	{
		ClearRouteCounts();
		throw;
	}
}

bool ParticleRedistributionMgr::RedistributeParticles(
	Sim::I_DistributedParticleBackend& distParticleBackend,
	DistParticleState& particleStateF,
	DistParticleState& particleStateB,
	DistParticleState& particleStateR,
	const Sync::RigidBodies& rigidBodies,
	const MpiContext& mpiContext,
	const Sim::SimParams& simParams,
	const bool redistributeParticlesB,
	const uint64_t N_globalF, const uint64_t N_globalB, const uint64_t N_globalR,
	std::string* failMsg)
{
	if (failMsg) { failMsg->clear(); }

	// reset per-step statistics before building rank-local exchange state
	ResetRedistStats();
	const int rank = mpiContext.Rank();
	const int N_ranks = mpiContext.Size();
	Sync::FluidConstView particlesF{};
	Sync::BoundaryConstView particlesB{};
	Sync::RigidConstView particlesR{};
	bool localOk = true;

	// adds the wall time since the previous lap to one phase
	auto lapStart = std::chrono::steady_clock::now();
	const auto Lap = [&lapStart](uint64_t& phaseNs)
	{
		const auto lapEnd = std::chrono::steady_clock::now();
		phaseNs += static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::nanoseconds>(lapEnd - lapStart).count());
		lapStart = lapEnd;
	};

	// ensure explicit agreement between ranks independently of local work
	const auto AllRanksTrue = [&](const bool value)
	{
		const bool allTrue = mpiContext.AllTrue(value);
		Lap(redistStats_.agreementNs);
		return allTrue;
	};

	// build exchange routes through the backend, which routes and gathers the particles itself
	try
	{
		{
			#if defined(_DEBUG)
			particlesF = distParticleBackend.GetFluidParticleView();
			if (redistributeParticlesB) { particlesB = distParticleBackend.GetBoundaryParticleView(); }
			particlesR = distParticleBackend.GetRigidParticleView();
			#endif
		}

		localOk = BuildExchangeRoutes(
			distParticleBackend, particlesF, particlesB, particlesR, rigidBodies,
			particleStateF, particleStateB, particleStateR,
			redistributeParticlesB,
			rank, N_ranks, N_globalF, N_globalB, N_globalR, failMsg);

		// pack outgoing migration and halo payloads
		if (localOk)
		{
			PackSendBuffers(
				distParticleBackend,
				redistributeParticlesB,
				rank, N_ranks);
		}
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		localOk = false;
	}
	Lap(redistStats_.routePackNs);

	// no rank may enter the count exchange while another rank failed validation
	if (!AllRanksTrue(localOk)) { return false; }

	// exchange migration and halo particle counts and resize all receive buffers accordingly
	try
	{
		mpiContext.SparseAllToAllInts(
			sendCounts_, recvCounts_,
			PARTICLE_REDISTRIBUTION_LANE_COUNT);
		Lap(redistStats_.countExchangeNs);
		localOk = PrepareReceiveBuffers(distParticleBackend, rank, N_ranks, failMsg);
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		localOk = false;
	}
	Lap(redistStats_.rebuildNs);
	if (!AllRanksTrue(localOk)) { return false; }

	// transfer migration and halo payloads together
	{
		ExchangePayloads(distParticleBackend, redistributeParticlesB, rank, N_ranks, mpiContext);
	}
	Lap(redistStats_.payloadExchangeNs);

	// prepare the matching metadata of the retained and appended particles
	const uint64_t ownBucket = static_cast<uint64_t>(rank);
	const uint64_t localHaloBucket = static_cast<uint64_t>(N_ranks) + rank;
	try
	{
		localOk = PrepareBackendAppendedParticleMutation(
			N_particlesF_ByRouteBucket_[ownBucket], N_particlesF_ByRouteBucket_[localHaloBucket],
			redistStats_.N_recvOwnedF, redistStats_.N_recvHaloF,
			rebuiltParticleStateF_, failMsg);
		if (localOk && redistributeParticlesB)
		{
			localOk = PrepareBackendAppendedParticleMutation(
				N_particlesB_ByRouteBucket_[ownBucket], N_particlesB_ByRouteBucket_[localHaloBucket],
				redistStats_.N_recvOwnedB, redistStats_.N_recvHaloB,
				rebuiltParticleStateB_, failMsg);
		}
		if (localOk)
		{
			localOk = PrepareBackendAppendedParticleMutation(
				N_particlesR_ByRouteBucket_[ownBucket], N_particlesR_ByRouteBucket_[localHaloBucket],
				redistStats_.N_recvOwnedR, redistStats_.N_recvHaloR,
				rebuiltParticleStateR_, failMsg);
		}
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		localOk = false;
	}

	// apply prepared fluid, boundary, and rigid mutations
	// (a rank whose preparation failed skips its mutation)
	try
	{
		if (localOk)
		{
			const Sim::FluidRedistributionMutation mutationF{
				.N_retained = N_particlesF_ByRouteBucket_[ownBucket],
				.N_owned = rebuiltParticleStateF_.N_owned };
			const Sim::BoundaryRedistributionMutation mutationB{
				.N_retained = N_particlesB_ByRouteBucket_[ownBucket],
				.N_owned = rebuiltParticleStateB_.N_owned };
			const Sim::RigidRedistributionMutation mutationR{
				.N_retained = N_particlesR_ByRouteBucket_[ownBucket],
				.N_owned = rebuiltParticleStateR_.N_owned };
			distParticleBackend.ApplyParticleRedistribution(
				mutationF,
				redistributeParticlesB ? &mutationB : nullptr,
				mutationR,
				simParams);
		}
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		localOk = false;
	}
	Lap(redistStats_.rebuildNs);
	if (!AllRanksTrue(localOk)) { return false; }

	// publish matching metadata only after every backend mutation succeeded
	std::swap(particleStateF, rebuiltParticleStateF_);
	if (redistributeParticlesB)
	{
		std::swap(particleStateB, rebuiltParticleStateB_);
	}

	std::swap(particleStateR, rebuiltParticleStateR_);

	return true;
}
