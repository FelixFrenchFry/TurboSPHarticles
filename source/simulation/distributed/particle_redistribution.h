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

		// wall time of each redistribution phase
		uint64_t routePackNs = 0;        // routing, payload packing
		uint64_t countExchangeNs = 0;    // sparse all-to-all of the particle counts
		uint64_t payloadExchangeNs = 0;  // payload sends, receives, completion wait
		uint64_t rebuildNs = 0;          // receive buffers, metadata, backend mutation
		uint64_t agreementNs = 0;        // the three all-ranks-ok reductions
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
			const MpiContext& mpiContext,
			const Sim::SimParams& simParams,
			bool redistributeParticlesB,
			uint64_t N_globalF,
			uint64_t N_globalB,
			uint64_t N_globalR,
			std::string* failMsg = nullptr);

		// latest traffic statistics
		const ParticleRedistributionStats& GetStats() const { return redistStats_; }
		void ResetRedistStats() { redistStats_ = {}; }

		// memory usage for reusable communication and mutation scratch storage
		Mem::MemUsage GetScratchMemoryUsage() const;

	private:

		// extra capacity for reusable pipeline scratch storage
		static constexpr float scratchBufferExtraAllocCapacityPct_ = 5.0f; // TODO: fine-tune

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
		void ClearRouteCounts();
		bool RouteOwnedParticles(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			const DistParticleState& particleStateF,
			const DistParticleState& particleStateB,
			const DistParticleState& particleStateR,
			bool redistributeParticlesB,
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

		// prepares the matching metadata of one species, the backend compacts its particles and appends its payloads itself
		bool PrepareBackendAppendedParticleMutation(
			uint32_t N_retained,
			uint64_t N_localHalo,
			uint32_t N_recvOwned,
			uint64_t N_recvHalo,
			DistParticleState& rebuiltParticleState,
			std::string* failMsg);

		// particle counts of the latest routing per route bucket, the backend keeps the routes themselves
		// ([ dstRank ] for migration, [ N_ranks + dstRank ] for halos, this rank's own buckets count kept owned or local halos)
		std::vector<uint32_t> N_particlesF_ByRouteBucket_;
		std::vector<uint32_t> N_particlesB_ByRouteBucket_;
		std::vector<uint32_t> N_particlesR_ByRouteBucket_;

		// peer communication counts
		std::vector<int> sendCounts_;
		std::vector<int> recvCounts_;

		// receive segment sizes handed to the backend (per source rank owned, then per source rank halo)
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
