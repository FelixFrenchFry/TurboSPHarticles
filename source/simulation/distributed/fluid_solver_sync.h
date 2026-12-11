// fluid_solver_sync.h
#pragma once

// external
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

// internal
#include "source/eval/memory/categories.h"
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/sync/state_sim.h"
#include "dist_particle_state.h"
#include "domain_decomp.h"
#include "fluid_solver_sync_lists.h"
#include "mpi_context.h"



namespace Dist
{
	// separate tags for plan validation and solver payloads
	inline constexpr int FLUID_SOLVER_SYNC_TAG_PLAN_SUMMARY = 6200;
	inline constexpr int FLUID_SOLVER_SYNC_TAG_GLOBAL_IDXS = 6201;
	inline constexpr int FLUID_SOLVER_SYNC_TAG_DENSITY = 6202;
	inline constexpr int FLUID_SOLVER_SYNC_TAG_BYTE_PAYLOAD = 6203;
	inline constexpr int FLUID_SOLVER_SYNC_TAG_PREDICTED_VELOCITY = 6205;
	inline constexpr int FLUID_SOLVER_SYNC_TAG_INITIAL_PRESSURE = 6206;
	inline constexpr int FLUID_SOLVER_SYNC_TAG_PRESSURE_ACCELERATION = 6207;
	inline constexpr int FLUID_SOLVER_SYNC_TAG_PRESSURE = 6208;

	struct FluidSolverSyncPayloadProtocol
	{
		int tag = -1;
		uint32_t N_bytesPerParticle = 0;
	};

	// phase-specific message identity and payload shape for solver field exchanges
	std::optional<FluidSolverSyncPayloadProtocol> GetFluidSolverSyncPayloadProtocol(
		Sim::FluidSolverSyncPhase phase) noexcept;

	// owner-to-halo fluid field synchronization over a cached per-neighbor exchange plan
	class FluidSolverSyncMgr final : public Sim::I_DistributedFluidSolverSync
	{
	public:

		// builds the peer exchange plan, the backend lists the outer particles and the peer slices of its own particles
		// (collective peer-count validation is enabled in every build,
		// full peer-plan validation is enabled in debug/validation builds)
		bool Rebuild(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			DistParticleState& particleStateF,
			const IDomainDecomp& domainDecomp,
			float singleHaloRadius,
			Base::DistHaloMode distHaloMode,
			uint64_t N_expectedGlobalF,
			MpiContext& mpiContext,
			std::string* failMsg = nullptr);

		// posts the receives and sends of every peer slice of the packed payloads
		void BeginFluidHaloExchange(
			std::span<const std::byte> sendPayload,
			std::span<std::byte> recvPayload,
			Base::DistHaloMode haloExtent,
			Sim::FluidSolverSyncPhase phase) override;
		void EndFluidHaloExchange() override;
		bool ProgressFluidHaloExchange() override;

		// sums rank-local solver errors, normalization happens in the solver
		Sim::PressureSolveErrorSums GlobalizePressureSolveErrorSums(
			const Sim::PressureSolveErrorSums& localSums) const override;
		uint64_t GetGlobalFluidParticleCount() const override { return N_globalF_; }

		Mem::MemUsage GetExchangeBufferMemoryUsage() const;
		Mem::MemUsage GetPlanMemoryUsage() const;

	private:

		// set when Rebuild() publishes a validated plan
		MpiContext* mpiContext_ = nullptr;

		// particle count the current plan was built for
		uint64_t N_globalF_ = 0;
		Base::DistHaloMode distHaloMode_ = Base::DistHaloMode::SingleHalo;

		// neighboring ranks in ascending order, peer slices of the single/double halo lists and reusable MPI requests
		// (peer slices are sorted by global particle ID, the backend keeps the matching local index lists)
		std::vector<int> peerRanks_;
		FluidSolverSyncListOutput listOutput_;

		std::vector<MPI_Request> requests_;
		std::vector<MpiRequestInfo> requestInfos_;
		Sim::FluidSolverSyncPhase pendingPhase_ = Sim::FluidSolverSyncPhase::Density;
		std::string pendingProgressContext_; // error context of the progress calls, built once per exchange
		bool fluidFieldExchangePending_ = false;

		// compact rank-to-peer lookup and send bounds handed to the backend list build
		std::vector<int> peerIdx_ByRank_;
		std::vector<AABB> sendSingleBounds_ByPeer_;
		std::vector<AABB> sendDoubleBounds_ByPeer_;
	};

} // namespace Dist
