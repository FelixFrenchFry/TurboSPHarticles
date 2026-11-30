// particle_redistribution.h
#pragma once

// external
#include <cstdint>
#include <span>
#include <string>
#include <vector>

// internal
#include "source/simulation/core/backend_sim.h"
#include "dist_particle_state.h"
#include "domain_decomp.h"
#include "particle_routing.h"



namespace Dist
{
	// packed particle count lanes exchanged once per redistribution
	inline constexpr int PARTICLE_REDISTRIBUTION_LANE_COUNT = 6;
	inline constexpr int PARTICLE_REDISTRIBUTION_LANE_OWNED_FLUID = 0;
	inline constexpr int PARTICLE_REDISTRIBUTION_LANE_HALO_FLUID = 1;
	inline constexpr int PARTICLE_REDISTRIBUTION_LANE_OWNED_BOUNDARY = 2;
	inline constexpr int PARTICLE_REDISTRIBUTION_LANE_HALO_BOUNDARY = 3;
	inline constexpr int PARTICLE_REDISTRIBUTION_LANE_OWNED_RIGID = 4;
	inline constexpr int PARTICLE_REDISTRIBUTION_LANE_HALO_RIGID = 5;

	// disjoint MPI tag ranges for the six particle payloads
	inline constexpr int PARTICLE_REDISTRIBUTION_TAG_OWNED_FLUID = 5310;
	inline constexpr int PARTICLE_REDISTRIBUTION_TAG_HALO_FLUID = 5410;
	inline constexpr int PARTICLE_REDISTRIBUTION_TAG_OWNED_BOUNDARY = 5510;
	inline constexpr int PARTICLE_REDISTRIBUTION_TAG_HALO_BOUNDARY = 5610;
	inline constexpr int PARTICLE_REDISTRIBUTION_TAG_OWNED_RIGID = 5710;
	inline constexpr int PARTICLE_REDISTRIBUTION_TAG_HALO_RIGID = 5810;

	uint64_t AggregateParticleTrafficCounts(
		std::span<const int> packedCounts,
		int lane,
		int laneCount,
		const char* countName);

	class MpiContext;

	struct ParticleRedistributionRoutes
	{
		// outgoing migration and halo routes, defining what the destination rank does with them
		// (outer vector = destination rank, inner vector = local particle indices)
		std::vector<std::vector<uint32_t>> ownedFluidLocalIdxs_ByDstRank;
		std::vector<std::vector<uint32_t>> haloFluidLocalIdxs_ByDstRank;
		std::vector<std::vector<uint32_t>> ownedBoundaryLocalIdxs_ByDstRank;
		std::vector<std::vector<uint32_t>> haloBoundaryLocalIdxs_ByDstRank;
		std::vector<std::vector<uint32_t>> ownedRigidLocalIdxs_ByDstRank;
		std::vector<std::vector<uint32_t>> haloRigidLocalIdxs_ByDstRank;

		// particles retained locally in the rebuilt backend state
		// (kept owned particles are every owned particle without an outgoing migration route)
		uint32_t N_keptOwnedF = 0;
		uint32_t N_keptOwnedB = 0;
		uint32_t N_keptOwnedR = 0;
		std::vector<uint32_t> localHaloFluidLocalIdxs;
		std::vector<uint32_t> localHaloBoundaryLocalIdxs;
		std::vector<uint32_t> localHaloRigidLocalIdxs;
	};

	struct ParticleRedistributionStats
	{
		// ownership migration
		uint32_t N_sentOwnedF = 0;
		uint32_t N_recvOwnedF = 0;
		uint32_t N_sentOwnedB = 0;
		uint32_t N_recvOwnedB = 0;
		uint32_t N_sentOwnedR = 0;
		uint32_t N_recvOwnedR = 0;

		// halo exchange
		uint64_t N_sentHaloF = 0;
		uint64_t N_recvHaloF = 0;
		uint64_t N_sentHaloB = 0;
		uint64_t N_recvHaloB = 0;
		uint64_t N_sentHaloR = 0;
		uint64_t N_recvHaloR = 0;
	};

	class ParticleRedistributionMgr final
	{
	public:

		ParticleRedistributionMgr() = default;

		// builds rank-indexed routes from the current owned particles without communication
		// (the views are only validated in debug builds, and may be empty)
		bool BuildExchangeRoutes(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			const Sync::FluidConstView& particlesF,
			const Sync::BoundaryConstView& particlesB,
			const Sync::RigidConstView& particlesR,
			const Sync::RigidBodies& rigidBodies,
			const DistParticleState& particleStateF,
			const DistParticleState& particleStateB,
			const DistParticleState& particleStateR,
			const IDomainDecomp& domainDecomp,
			bool redistributeParticlesB,
			int rank, int N_ranks,
			uint64_t N_globalF, uint64_t N_globalB, uint64_t N_globalR,
			std::string* failMsg = nullptr);

		// routes and exchanges F/B/R particles, then updates backend storage
		// (outer fluid particles index the rebuilt layout until the backend re-orders it)
		bool RedistributeParticles(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			DistParticleState& particleStateF,
			DistParticleState& particleStateB,
			DistParticleState& particleStateR,
			const Sync::RigidBodies& rigidBodies,
			const IDomainDecomp& domainDecomp,
			const MpiContext& mpiContext,
			const Sim::SimParams& simParams,
			bool redistributeParticlesB,
			uint64_t N_globalF,
			uint64_t N_globalB,
			uint64_t N_globalR,
			std::string* failMsg = nullptr);

		// latest routes and traffic statistics
		const ParticleRedistributionRoutes& GetRoutes() const { return routes_; }
		const ParticleRedistributionStats& GetStats() const { return redistStats_; }
		void ResetRedistStats() { redistStats_ = {}; }

		// memory usage for reusable communication and mutation scratch storage
		Mem::MemUsage GetScratchMemoryUsage() const;

	private:

		// extra capacity for reusable pipeline scratch storage
		static constexpr float scratchBufferExtraAllocCapacityPct_ = 5.0f; // TODO: fine-tune

		// sparse compaction construction, filling the slots of departing owned particles
		// inside the retained prefix with the retained particles above it
		bool BuildCompactionMoves(
			uint32_t N_oldOwned,
			uint32_t N_oldLocal,
			uint32_t N_retained,
			const std::vector<std::vector<uint32_t>>& departingLocalIdxs_ByDstRank,
			std::vector<Sync::ParticleCompactionMove>& compactionMoves,
			std::string* failMsg);
		static bool ValidateFluidParticleView(
			const Sync::FluidConstView& particlesF,
			const DistParticleState& particleStateF,
			uint64_t N_globalF,
			std::string* failMsg);
		static bool ValidateBoundaryParticleView(
			const Sync::BoundaryConstView& particlesB,
			const DistParticleState& particleStateB,
			uint64_t N_globalB,
			std::string* failMsg);

		// routing and communication phases
		void PrepareBuffers(int N_ranks);
		void ClearFluidRouteOutputs();
		void ClearBoundaryRouteOutputs();
		void ClearRigidRouteOutputs();
		bool RouteOwnedParticles(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			const DistParticleState& particleStateF,
			const DistParticleState& particleStateB,
			const DistParticleState& particleStateR,
			const IDomainDecomp& domainDecomp,
			bool redistributeParticlesB,
			int rank, int N_ranks,
			std::string* failMsg);
		void PackSendBuffers(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			bool redistributeParticlesB,
			int rank, int N_ranks);
		bool PrepareReceiveBuffers(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			int rank, int N_ranks,
			std::string* failMsg);
		void ExchangePayloads(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			bool redistributeParticlesB,
			int rank, int N_ranks,
			const MpiContext& mpiContext);

		// prepares the compaction and matching metadata of one species, the backend appends its received payloads itself
		bool PrepareBackendAppendedParticleMutation(
			uint32_t N_oldOwned,
			uint32_t N_oldLocal,
			uint32_t N_retained,
			const std::vector<std::vector<uint32_t>>& ownedLocalIdxs_ByDstRank,
			uint64_t N_localHalo,
			uint32_t N_recvOwned,
			uint64_t N_recvHalo,
			std::vector<Sync::ParticleCompactionMove>& compactionMoves,
			DistParticleState& rebuiltParticleState,
			std::string* failMsg);

		// peer communication routes and storage
		ParticleRedistributionRoutes routes_;
		ParticleRoutingWorkBuffers routingWorkBuffers_;
		std::vector<int> sendCounts_;
		std::vector<int> recvCounts_;

		// sparse compaction moves
		std::vector<Sync::ParticleCompactionMove> compactionMovesF_;
		std::vector<Sync::ParticleCompactionMove> compactionMovesB_;
		std::vector<Sync::ParticleCompactionMove> compactionMovesR_;
		std::vector<uint32_t> departingOldLocalIdxScratch_;
		// send segments handed to the backend (per destination rank owned then halo, then the local halos),
		// and their receive segment sizes (per source rank owned, then per source rank halo)
		std::vector<std::span<const uint32_t>> localIdxsF_BySendSegment_;
		std::vector<std::span<const uint32_t>> localIdxsB_BySendSegment_;
		std::vector<std::span<const uint32_t>> localIdxsR_BySendSegment_;
		std::vector<uint32_t> N_particlesF_ByRecvSegment_;
		std::vector<uint32_t> N_particlesB_ByRecvSegment_;
		std::vector<uint32_t> N_particlesR_ByRecvSegment_;

		// metadata matching the compacted and appended backend state
		DistParticleState rebuiltParticleStateF_;
		DistParticleState rebuiltParticleStateB_;
		DistParticleState rebuiltParticleStateR_;

		// latest per-step network traffic
		ParticleRedistributionStats redistStats_{};
	};

} // namespace Dist
