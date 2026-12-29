// cpu_simd_backend.h
#pragma once

// external
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>
#include <tbb/partitioner.h>

// internal
#include "source/eval/bench/benchmarks.h"
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/cpu_simd/backend/distributed/fluid_solver_sync_lists.h"
#include "source/simulation/cpu_simd/backend/distributed/particle_routing.h"
#include "neighbor_lists.h"
#include "rigid_solver.h"



namespace Sim
{
	// forward declarations
	class NeighborSearch_CellLinkedList_Compact_CPU_SIMD;

	class SimBackend_CPU_SIMD final  : public I_SimBackend, public I_DistributedParticleBackend
	{
	public:

		explicit SimBackend_CPU_SIMD(Bench::BenchmarksTracker& benchmarksTracker);
		~SimBackend_CPU_SIMD() override;

		const char* Name() const override
			{ return "CPU"; }

		void SetSimDomainBounds(const glm::vec3& min, const glm::vec3& max) override
			{ simDomainMin_ = min; simDomainMax_ = max; }

		// copies & translates a universal simulation state into -> backend-specific data structures
		void PullFromUniversalSimState(Sync::UniversalSimState& src, const SimParams& params) override;

		// materializes backend-specific data structures into -> universal simulation state
		void PushToUniversalSimState(Sync::UniversalSimState& dst, bool backendWillBeRetired) override;

		// packs the current simulation state into a snapshot used for exporting or visualization
		// (implementation is backend-specific for better performance)
		void PackExportSnapshot(Sync::ExportSnapshot& snap, const SimParams& simParams,
			bool includeB, std::optional<uint64_t> meshIdBeginB) const override;
		void PackVisualSnapshot(Sync::VisualSnapshot& snap, bool includeF, bool includeR) const override;

		// fills in the scalar data based on given different color coding modes
		// (backend-specific such that possible transformations can be applied efficiently)
		void FillScalarData(Sync::VisualSnapshot& snap, Base::ColorCodingMode mode) const override;

		// computes & fills in the memory usage data for the current sim step
		// (backend-specific so that the memory usage can be computed from the custom data structures efficiently)
		void FillMemoryRecord(Mem::MemRecordStep& record) const override;

		// computes & fills in the stat data for the current sim step
		// (backend-specific so that the stats can be computed from the custom data structures efficiently)
		void FillStatisticsRecord(Stats::StatRecordStep& record, const SimParams& simParams) const override;

		// computes & fills in rank-local partial stat data for distributed execution
		bool FillStatisticsPartial(Stats::StatisticsPartial& partial, const SimParams& simParams) const override;

		I_DistributedParticleBackend* GetDistributedParticleBackend() override { return this; }

		Sync::FluidConstView GetFluidParticleView() const override;
		Sync::BoundaryConstView GetBoundaryParticleView() const override;
		Sync::RigidConstView GetRigidParticleView() const override;
		Sync::ParticlePositionConstView GetRigidParticleWorldPositionView() const override;

		// caches the halo bounds of the given domain decomp
		void SetDomainDecomp(const Dist::IDomainDecomp& domainDecomp, int rank, int N_ranks) override;

		bool RouteOwnedFluidParticles(
			uint32_t N_ownedF, uint32_t N_localF,
			std::span<uint32_t> N_particles_ByRouteBucket,
			std::string* failMsg) override;
		void PackFluidRedistributionPayloads() override;
		void ReserveFluidRedistributionReceives(
			std::span<const uint32_t> N_particles_BySegment) override;
		PayloadSegmentBytes GetFluidRedistributionSendSegment(uint32_t segmentIdx) override;
		PayloadSegmentBytes GetFluidRedistributionRecvSegment(uint32_t segmentIdx) override;

		bool RouteOwnedBoundaryParticles(
			uint32_t N_ownedB, uint32_t N_localB,
			std::span<uint32_t> N_particles_ByRouteBucket,
			std::string* failMsg) override;
		void PackBoundaryRedistributionPayloads() override;
		void ReserveBoundaryRedistributionReceives(
			std::span<const uint32_t> N_particles_BySegment) override;
		PayloadSegmentBytes GetBoundaryRedistributionSendSegment(uint32_t segmentIdx) override;
		PayloadSegmentBytes GetBoundaryRedistributionRecvSegment(uint32_t segmentIdx) override;

		bool RouteOwnedRigidParticles(
			uint32_t N_ownedR, uint32_t N_localR,
			std::span<uint32_t> N_particles_ByRouteBucket,
			std::string* failMsg) override;
		void PackRigidRedistributionPayloads() override;
		void ReserveRigidRedistributionReceives(
			std::span<const uint32_t> N_particles_BySegment) override;
		PayloadSegmentBytes GetRigidRedistributionSendSegment(uint32_t segmentIdx) override;
		PayloadSegmentBytes GetRigidRedistributionRecvSegment(uint32_t segmentIdx) override;

		void BuildOwnedRepartitionProfile(
			const Dist::DomainDecompProfileBinning& binning,
			const Dist::ParticleTypeWeights& weights,
			uint32_t N_ownedF, uint32_t N_ownedB, uint32_t N_ownedR,
			Dist::DomainDecompRepartitionProfile& profile) override;
		void AccumulateOrbLevelProfile(
			const Dist::OrbLevelProfileQuery& query,
			uint32_t N_ownedF, uint32_t N_ownedB, uint32_t N_ownedR,
			std::vector<uint64_t>& weightBySlotAxisBin) override;
		void SumOwnedNeighborCounts(
			const Dist::ParticleTypeWeights& weights,
			uint32_t N_ownedF, uint32_t N_ownedR,
			Dist::OwnedNeighborCountSums& sums) override;

		void ApplyParticleRedistribution(
			const FluidRedistributionMutation& mutationF,
			const BoundaryRedistributionMutation* mutationB,
			const RigidRedistributionMutation& mutationR,
			const SimParams& params) override;

		void CopyRigidBodyStateTo(Sync::RigidBodies& rigidBodies) const override;
		bool ApplyRigidBodyStateFrom(const Sync::RigidBodies& rigidBodies) override;

		// executes only the neighbor search (construction and query of the data NS structure)
		void ExecuteNeighborSearch(const SimParams& params, bool bench = false) override;

		bool ConfigureDistributedParticleLayout(
			uint32_t N_ownedF,
			uint32_t N_ownedB,
			uint32_t N_ownedR) override;

		// builds the outer list and the peer-major solver sync send and receive lists of the current layout
		bool BuildFluidSolverSyncLists(
			const Dist::FluidSolverSyncListInput& input,
			Dist::FluidSolverSyncListOutput& output,
			std::string* failMsg) override;

		// configures rank-authoritative particle work for one distributed step
		bool ConfigureDistributedStep(
			I_DistributedFluidSolverSync& distributedFluidSolverSync) override;

		// classifies local fluid particles against the export near-surface criterion
		bool FillFluidParticleNearSurfaceFlags(
			const SimParams& simParams,
			std::vector<uint8_t>& nearSurfaceFlags) const;

		// packs the owned particles into an export snapshot, with halo near-surface flags taken from their owners
		void PackOwnedExportSnapshot(
			Sync::ExportSnapshot& snap,
			const SimParams& simParams,
			bool includeB,
			std::optional<uint64_t> meshIdBeginB,
			I_DistributedFluidSolverSync& distributedFluidSolverSync) const override;

		// reads body-level force and torque accumulated during the latest backend step
		bool GetRigidBodyForceTorque(RigidBodyForceTorque& dst) const override;

		// applies synchronized body force and torque through the rigid-body integrator
		bool ApplyRigidBodyForceTorque(const RigidBodyForceTorque& forceTorque, float timeStep) override;

		// advances the simulation by N_steps
		void ExecuteFullSimStep(const SimParams& params, uint32_t N_steps) override;

		bool TerminationConditionSatisfied(const SimParams& params) const;

		// provides the benchmark operation display order
		void GetBenchOps(Bench::BenchOpList& out) const override { out = benchOps_; }

		// info
		uint32_t GetNumFluidParticles() const override { return N_F_; }
		uint32_t GetNumBoundaryParticles() const override { return N_B_; }
		uint32_t GetNumRigidParticles() const override { return N_R_; }
		const CPU::RigidContactReport& GetRigidContactReport() const { return rigidContactReport_; }

	private:

		// IISPH fluid solver step
		void Step_IISPH(const SimParams& params);
		void Step_IISPH_Distributed(const SimParams& params);

		// extra capacity for particle fields that grow during distributed redistribution
		static constexpr float particleFieldExtraAllocCapacityPct_ = 5.0f; // TODO: fine-tune

		// TODO: fine-tune chunk size by trying out 1024, 2048, 4096, 8192, 16384, 32768?
		static constexpr uint32_t particleCompactionBlockSize_ = 1024;
		static constexpr uint32_t particleAppendBlockSize_ = 4096;
		static constexpr uint32_t solverSyncPackBlockSize_ = 2048;

		// computes rank-local statistics for all particles or active distributed particles,
		// so records can be finalized locally OR aggregated across ranks before finalization
		void ComputeStatisticsPartial(
			Stats::StatisticsPartial& partial,
			const SimParams& simParams,
			bool ownedOnly) const;

		// reserves the redistribution growth slack of every fluid field before the first distributed step
		void ReserveFluidParticleFieldsForRedistribution();

		// builds the compaction moves of the latest routing of one species, then hands out its route counts
		bool FinishOwnedParticleRoutes(
			uint32_t N_owned, uint32_t N_local,
			const Dist::ParticleRoutes& routes,
			std::vector<Sync::ParticleCompactionMove>& compactionMoves,
			std::span<uint32_t> N_particles_ByRouteBucket,
			const char* particleTypeName,
			std::string* failMsg);

		// send segments of the routes of one species, per destination rank owned then halo, then the local halos
		std::span<const std::span<const uint32_t>> RouteSendSegments(const Dist::ParticleRoutes& routes);
		void ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(bool computeFirstHaloLayerPressAcc);
		void BuildDistributedSolverChunkIdxs(bool computeFirstHaloLayerPressAcc);

		// packs the send slots of up to three fields, interleaved per particle, and starts their halo exchange
		void BeginFluidFieldSync(
			const std::array<std::span<float>, 3>& fields,
			uint32_t N_fields,
			Base::DistHaloMode haloExtent,
			FluidSolverSyncPhase phase);
		// waits for the pending halo exchange and writes the received values into the halo slots
		void EndFluidFieldSync();
		// computes the inner fluid chunks on the worker threads while this thread advances the pending halo exchange
		// (this thread joins the computation once the exchange is complete)
		void ComputeInnerFluidChunksWithSyncProgress(
			const std::function<void()>& compute);

		// overwrites halo flags with the values held by their owning ranks
		void SynchronizeFluidParticleFlagsToHalos(
			std::vector<uint8_t>& flags,
			Base::DistHaloMode haloExtent,
			I_DistributedFluidSolverSync& distributedFluidSolverSync) const;

		void ClassifyExportSurfaceParticles(
			const SimParams& simParams,
			const std::vector<uint8_t>& nearSurfaceFlags,
			uint32_t N_packF) const;

		// packs local particles into an export snapshot, restricted to the owned particles if a solver sync is given
		void PackLocalExportSnapshot(
			Sync::ExportSnapshot& snap,
			const SimParams& simParams,
			bool includeB,
			std::optional<uint64_t> meshIdBeginB,
			I_DistributedFluidSolverSync* distributedFluidSolverSync) const;

		enum class RigidForceSource : uint8_t
		{
			Fluid,
			Contact
		};

		// --- [ rigid bodies ] ----------------------------------------------------------------------

		void UpdateRigidParticles(bool predicted = false);

		void PredictRigidBodies(float timeStep);

		void PredictRigidParticleVelocities();

		void ClearRigidForcesAndAddGravity(const SimParams& params);

		void ReduceRigidParticleForcesToBody(RigidForceSource source);

		void IntegrateRigidBodies(float timeStep);

		// --- [ rigid contacts ] --------------------------------------------------------------------

		void SolveRigidContacts(const SimParams& params);

		// builds the contact work of the step with its source term, returns false without any rigid contact
		bool PrepareRigidContacts(const SimParams& params);

		// one contact iteration up to the contact report, interlinked with fluid pressure loads plus accelerations
		void IterateRigidContacts(const SimParams& params, bool interlinked);

		// one relaxed Jacobi update of the contact pressures
		void UpdateRigidContactPressures();

		// sets the final contact loads plus their friction forces, then adds them to the body loads
		void FinishRigidContacts(const SimParams& params, bool previouslyConverged);

		// sets the contact loads of the current contact pressures, then the rigid particle velocity changes they cause
		void ComputeRigidContactLoads(const SimParams& params, bool addFluidPressureForces);

		// sets the contact density errors of the predicted or the contact velocities, returns their average per contact
		float ComputeRigidContactDensityError(const SimParams& params, bool predicted);

		// benchmarks
		Bench::BenchmarksTracker& benchmarksTracker_;

		// neighbor search
		std::unique_ptr<NeighborSearch_CellLinkedList_Compact_CPU_SIMD> neighborSearch_;
		std::unique_ptr<NeighborLists_ChunkedSELL_AdaptCompress_CPU_SIMD> neighborList_;
		friend class NeighborSearch_CellLinkedList_Compact_CPU_SIMD;
		friend class NeighborSearchTestAccess;

		// metadata
		uint64_t simStep_ = 0;
		double simTime_ = 0.0;
		float rigidStepEndTime_ = 0.0f; // simulation time at the end of the current step, for kinematic easing
		// number of local F/B/R particles, including halos
		uint32_t N_F_ = 0;
		uint32_t N_B_ = 0;
		uint32_t N_R_ = 0;
		uint32_t N_RB_ = 0;
		// number of actually owned F/B/R particles (distributed execution)
		uint32_t N_ownedF_ = 0;
		uint32_t N_ownedB_ = 0;
		uint32_t N_ownedR_ = 0;
		uint32_t N_solverIters_ = 0;
		// average relative density errors of the latest pressure solver iteration that computed them
		float avgRelDensityErrorF_raw_ = 0.0f;
		float avgRelDensityErrorF_pos_ = 0.0f;
		float avgRelDensityErrorF_abs_ = 0.0f;

		// simulation domain reported by the manager, empty extent while it is unknown
		glm::vec3 simDomainMin_ = glm::vec3(0.0f);
		glm::vec3 simDomainMax_ = glm::vec3(0.0f);

		// persistent parallelization partitioners for TBB, one per chunk range
		struct StepAffinityPartitioners
		{
			tbb::affinity_partitioner full; // every fluid chunk
			tbb::affinity_partitioner pressureAcc; // pressureAccChunkIdxs_
			tbb::affinity_partitioner outer; // outerFluidChunkIdxs_
			tbb::affinity_partitioner inner; // innerFluidChunkIdxs_
		};
		mutable std::unique_ptr<StepAffinityPartitioners> affinityParts_;

		// --- [ backend-specific data structures for operating the simulation ] ---

		// fluid particles
		std::vector<uint64_t> idF_;
		std::vector<float> xPosF_, yPosF_, zPosF_;
		std::vector<float> xVelF_, yVelF_, zVelF_;
		std::vector<float> xVelPredF_, yVelPredF_, zVelPredF_; // TODO: unify with velF?
		std::vector<float> xAccPressF_, yAccPressF_, zAccPressF_;
		std::vector<float> sourceTermF_;
		std::vector<float> diagElemF_;
		std::vector<float> pressureF_;
		std::vector<float> densityF_;

		// boundary particles
		std::vector<uint64_t> idB_;
		std::vector<float> xPosB_, yPosB_, zPosB_;
		std::vector<float> volB_; // non-uniform volumes for non-uniform boundary particle spacing
		std::vector<float> psiB_; // non-uniform pseudo-masses for non-uniform boundary particle spacing

		// rigid particles
		std::vector<uint64_t> idR_;
		std::vector<uint32_t> bodyIdR_;
		std::vector<float> xPosR_, yPosR_, zPosR_;
		std::vector<float> xPosRelR_, yPosRelR_, zPosRelR_;
		std::vector<float> xVelR_, yVelR_, zVelR_;
		std::vector<float> xVelPredR_, yVelPredR_, zVelPredR_; // predicted velocities at current geometry
		std::vector<float> xForceR_, yForceR_, zForceR_; // force accumulated before body reduction
		std::vector<float> volR_; // non-uniform volumes for non-uniform rigid particle spacing
		std::vector<float> psiR_; // non-uniform pseudo-masses for non-uniform rigid particle spacing
		// rigid contact work (not exported)
		std::vector<float> xPosRelWorldR_, yPosRelWorldR_, zPosRelWorldR_;
		std::vector<float> xVelContactR_, yVelContactR_, zVelContactR_;
		std::vector<float> xForceContactR_, yForceContactR_, zForceContactR_;
		std::vector<float> xAccPressR_, yAccPressR_, zAccPressR_; // pressure accelerations of interlinked coupling
		std::vector<float> densityContactR_;
		std::vector<float> diagElemContactR_;
		std::vector<float> pressureContactR_;
		std::vector<float> sourceTermContactR_;
		std::vector<float> densityErrorContactR_;
		std::vector<float> jacobiOmegaContactR_;
		std::vector<float> densityContactB_;
		std::vector<float> diagElemContactB_;
		std::vector<float> pressureContactB_;
		std::vector<float> sourceTermContactB_;
		std::vector<float> densityErrorContactB_;
		std::vector<float> jacobiOmegaContactB_;
		std::vector<float> iWorldInv00RB_, iWorldInv01RB_, iWorldInv02RB_;
		std::vector<float> iWorldInv10RB_, iWorldInv11RB_, iWorldInv12RB_;
		std::vector<float> iWorldInv20RB_, iWorldInv21RB_, iWorldInv22RB_;
		std::vector<float> xForceContactRB_, yForceContactRB_, zForceContactRB_;
		std::vector<float> xTorqueContactRB_, yTorqueContactRB_, zTorqueContactRB_;
		CPU::RigidBoundaryContactNeighbors rigidBoundaryContactNeighbors_;
		CPU::RigidContactReport rigidContactReport_;
		uint64_t N_rigidContacts_ = 0; // rigid and boundary contact particles of the step
		bool hasRigidContacts_ = false; // rigid particles have rigid or boundary contact neighbors in the step

		// rigid bodies (using RB suffix to mark rigid body data structures)
		std::vector<uint32_t> idRB_;
		std::vector<uint32_t> rigidParticleCountRB_; // global particle count per body

		// local particle indices grouped by body for force reduction
		std::vector<uint32_t> particleOffsetsR_ByBody_;
		std::vector<uint32_t> particleLocalIdxsR_ByBody_;
		std::vector<uint32_t> particleCountsR_ByChunkBody_; // per-chunk body counts, then write offsets, of the grouping

		// body state (in world frame)
		std::vector<float> xCMRB_, yCMRB_, zCMRB_; // center of mass
		std::vector<float> xVelRB_, yVelRB_, zVelRB_; // linear velocity (time rate of change of center of mass)
		std::vector<float> xOmegaRB_, yOmegaRB_, zOmegaRB_; // angular velocity (time rate of change of orientation)
		std::vector<float> xAngMomRB_, yAngMomRB_, zAngMomRB_; // angular momentum (angular velocity * mass distribution)
		// predicted body motion (not exported)
		std::vector<float> xVelPredRB_, yVelPredRB_, zVelPredRB_;
		std::vector<float> xOmegaPredRB_, yOmegaPredRB_, zOmegaPredRB_;
		std::vector<float> xAngMomPredRB_, yAngMomPredRB_, zAngMomPredRB_;
		std::vector<float> xForceRB_, yForceRB_, zForceRB_; // force accumulated from rigid particles (time rate of change of linear momentum)
		std::vector<float> xTorqueRB_, yTorqueRB_, zTorqueRB_; // torque accumulated from rigid particles (time rate of change of angular momentum)

		// orientation matrix A, stored row-major
		std::vector<float> a00RB_, a01RB_, a02RB_;
		std::vector<float> a10RB_, a11RB_, a12RB_;
		std::vector<float> a20RB_, a21RB_, a22RB_;

		// mass
		std::vector<float> massRB_;
		std::vector<float> massInvRB_;

		// time until a kinematic body stops, 0 keeps its motion
		std::vector<float> stopTimeLeftRB_;

		// world velocity axis thrust drives toward the target velocity (1 x, 2 y, 3 z), 0 none
		std::vector<uint32_t> thrustAxisRB_;
		std::vector<float> targetVelRB_;
		std::vector<float> maxThrustAccelRB_;

		// inverse inertia in body frame, stored row-major
		std::vector<float> iBodyInv00RB_, iBodyInv01RB_, iBodyInv02RB_;
		std::vector<float> iBodyInv10RB_, iBodyInv11RB_, iBodyInv12RB_;
		std::vector<float> iBodyInv20RB_, iBodyInv21RB_, iBodyInv22RB_;

		// flags for particle filtering in distributed execution
		// TODO: rework this?
		std::vector<uint32_t> outerFluidParticleLocalIdxs_;
		std::vector<uint8_t> pressureAccFluidParticleFlags_;
		std::vector<uint32_t> pressureAccChunkIdxs_;
		std::vector<uint32_t> innerFluidChunkIdxs_;
		std::vector<uint32_t> outerFluidChunkIdxs_;
		bool useDistributedParticleLayout_ = false;
		// inverted particle re-order, kept between steps and handed to the solver sync
		std::vector<uint32_t> newFluidLocalIdx_FromOldLocalIdx_;
		// marks the SIMD chunks holding at least one selected particle during the chunk build
		std::vector<uint8_t> chunkFlagsScratch_;
		I_DistributedFluidSolverSync* distributedFluidSolverSync_ = nullptr;
		// peer-major send and receive local index lists of the solver sync plan per halo extent (single, double)
		std::array<std::vector<uint32_t>, 2> solverSyncSendLocalIdxsF_;
		std::array<std::vector<uint32_t>, 2> solverSyncRecvLocalIdxsF_;
		Dist::FluidSolverSyncListWorkBuffers solverSyncListWorkBuffers_;
		const Dist::IDomainDecomp* domainDecomp_ = nullptr;
		int rank_ = 0;
		int N_ranks_ = 0;
		Dist::ParticleRoutingWorkBuffers routingWorkBuffers_;
		// routes of the latest routing per species, with the compaction moves of the following mutation
		Dist::ParticleRoutes routesF_;
		Dist::ParticleRoutes routesB_;
		Dist::ParticleRoutes routesR_;
		std::vector<Sync::ParticleCompactionMove> compactionMovesF_;
		std::vector<Sync::ParticleCompactionMove> compactionMovesB_;
		std::vector<Sync::ParticleCompactionMove> compactionMovesR_;
		std::vector<std::span<const uint32_t>> routeSendSegmentsScratch_;
		// fluid redistribution payloads, segment after segment, each one's ids then its payload field blocks
		// (segment begins count particles, a segment's fields start at N_FLUID_PAYLOAD_FIELDS times its begin)
		std::vector<uint64_t> redistSendIdsF_;
		std::vector<float> redistSendFieldsF_;
		std::vector<uint64_t> redistSendSegmentBeginsF_{ 0 };
		std::vector<uint64_t> redistRecvIdsF_;
		std::vector<float> redistRecvFieldsF_;
		std::vector<uint64_t> redistRecvSegmentBeginsF_{ 0 };
		std::vector<uint64_t> redistSendIdsB_;
		std::vector<float> redistSendFieldsB_;
		std::vector<uint64_t> redistSendSegmentBeginsB_{ 0 };
		std::vector<uint64_t> redistRecvIdsB_;
		std::vector<float> redistRecvFieldsB_;
		std::vector<uint64_t> redistRecvSegmentBeginsB_{ 0 };
		std::vector<uint64_t> redistSendIdsR_;
		std::vector<float> redistSendFieldsR_;
		std::vector<uint64_t> redistSendSegmentBeginsR_{ 0 };
		std::vector<uint64_t> redistRecvIdsR_;
		std::vector<float> redistRecvFieldsR_;
		std::vector<uint64_t> redistRecvSegmentBeginsR_{ 0 };
		// packed payloads and target fields of the pending solver sync exchange
		std::vector<float> solverSyncSendPayloadF_;
		std::vector<float> solverSyncRecvPayloadF_;
		mutable std::vector<uint8_t> solverSyncSendFlagsF_;
		mutable std::vector<uint8_t> solverSyncRecvFlagsF_;
		std::array<std::span<float>, 3> solverSyncPendingFieldsF_{};
		uint32_t N_solverSyncPendingFields_ = 0;
		Base::DistHaloMode solverSyncPendingHaloExtent_ = Base::DistHaloMode::SingleHalo;
		bool useDistributedStepWork_ = false;
		bool integrateRigidBodies_ = true;
		bool applyRigidBodyExternalForces_ = true;

		// re-usable work (scratch) buffers for temp storage
		// TODO: rework this?
		// (buffers 2 and 3 hold the remaining components while a whole vector field is permuted in one pass)
		mutable std::vector<float> workBufferF_;
		mutable std::vector<float> workBufferF2_;
		mutable std::vector<float> workBufferF3_;
		mutable std::vector<uint8_t> expSurfaceFlagsScratch_;
		mutable std::vector<uint8_t> expNearSurfaceFlagsScratch_;
		mutable Stats::StatisticsPartial statisticsPartialScratch_;

		// operation benchmarking order
		Bench::BenchOpList benchOps_ = Bench::MakeDefaultSimBenchOps();
	};

} // namespace Sim
