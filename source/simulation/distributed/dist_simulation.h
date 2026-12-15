// dist_simulation.h
#pragma once

// external
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// internal
#include "source/eval/bench/benchmarks.h"
#include "source/eval/memory/memory.h"
#include "source/eval/serial/metrics_logger.h"
#include "source/eval/serial/serialization.h"
#include "source/eval/trace/trace.h"
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/scene/scenario_sim.h"
#include "domain_decomp.h"
#include "dist_diagnostics.h"
#include "dist_particle_state.h"
#include "dist_snapshots.h"
#include "fluid_solver_sync.h"
#include "load_balance.h"
#include "mpi_context.h"
#include "particle_redistribution.h"
#include "rigid_body_sync.h"



namespace Dist
{
	inline constexpr float INITIAL_DOMAIN_DECOMP_PROFILE_PARTICLE_SIZE_MULTIPLIER = 8.0f;
	inline constexpr int DIST_SIMULATION_TAG_MESH_SAMPLES = 5910;

	// relative single-thread cost of mesh surface sampling per sample and per triangle (measured)
	inline constexpr double MESH_SAMPLING_COST_PER_SAMPLE = 16.0;
	inline constexpr double MESH_SAMPLING_COST_PER_TRIANGLE = 1.1;

	// end pieces of a mesh below this share of a rank's sampling cost join their neighbor piece
	inline constexpr double MESH_SAMPLING_MIN_PIECE_SHARE = 0.25;

	// full-resolution sampling size of one mesh, estimated by the probe build
	struct MeshSamplingEstimate
	{
		double N_samples = 0.0;
		uint64_t N_triangles = 0;
	};

	class DistSimulationMgr final
	{
	public:

		DistSimulationMgr(MpiContext& mpiContext, Sim::SimParamsMgr& simParamsMgr);

		// initialize sub-systems
		bool Init(std::string& profile, const std::vector<std::string>& simOverrides,
			const std::vector<std::string>& sceneOverrides, bool logParamStatus = true, const std::string& restartCheckpoint = {});

		// destroy sub-systems and free up resources
		void Shutdown();

		// create or switch scenario
		// (destroys previous scenario and all its data)
		void SelectSimScenario(Base::ScenarioType type, const std::string& profile);

		// create backend and metric trackers when no backend is active
		void CreateSimBackend(Base::BackendType backendType);

		// create or switch domain decomp
		// (destroys previous domain decomp, so it has to be built again afterwards)
		void SelectDomainDecomp(Base::DomainDecompMethod method);

		bool ResetAndRebuildSimState();

		// prints root-gathered distributed setup diagnostics
		void RunStartupCheck() const;

		// builds root-level startup diagnostics after initialization
		DistSimSetupReport BuildDistSimSetupReport() const;

		// simulation loop on the calling thread
		bool RunSim();

		void RequestStop();

		// metadata
		uint64_t simStep_ = 0;
		double simTime_ = 0.0;

	private:

		// helpers marked [ rank-reduced ] run their own collective before returning, so they hand back
		// the same result on every rank and callers branch on it directly instead of reducing it again

		// [ rank-reduced ] root reads the selected params config, then every rank loads the broadcast copy
		bool LoadParamsFromProfileBroadcast(std::string& profile, bool logStatus = true);

		// [ rank-reduced ] applies the same command-line overrides on every rank
		bool LoadParamsFromCliOverrides(const std::vector<std::string>& simOverrides, bool logStatus = true);

		// [ rank-reduced ] creates the ownership / halo decomp from the selected scenario bounds
		bool BuildDomainDecomp();

		// [ rank-reduced ] profiles a coarse probe scenario state to balance the initial domain decomposition
		bool BuildInitialDomainDecomp();

		// [ rank-reduced ] combines startup profiles and applies the selected repartition strategy
		void ApplyInitialDomainDecompProfile(DomainDecompRepartitionProfile& profile);

		// [ rank-reduced ] selects load metric and trigger policies for the current domain decomp
		bool ConfigureLoadBalancing();

		// builds the full scenario state before rank-local compaction
		void BuildGlobalSimState(Sync::UniversalSimState& globalSimState);

		// [ rank-reduced ] builds the particles of this rank's build region with the given params
		// (the probe build records the sampling size of each mesh, the full build splits each mesh by these sizes)
		void BuildRegionSimState(Sync::UniversalSimState& state, const Sim::SimParams& params, bool isProbeBuild);

		// region a rank builds particles in: its halo extent plus one kernel radius,
		// narrowed by the cell filter of cell-set decomps
		AABB BuildRegionAABB(int rank) const;
		std::optional<SfcRegionFilter> MakeBuildRegionFilter(int rank) const;

		// triangles of a mesh this rank samples: owned centroids in the probe build,
		// the rank's piece of the cost line split in the full build
		std::vector<uint32_t> SelectMeshSamplingTriangles(
			const std::vector<glm::vec3>& centroids, const std::vector<float>& areas, bool isProbeBuild) const;

		// [ rank-reduced ] first mesh-wide sample index of this rank, N_global receives the count of all ranks
		// (throws on every rank if any rank failed to sample or the ranks do not own every triangle once)
		uint64_t AssignMeshSampleIdxs(
			uint64_t N_local, uint64_t N_ownedTriangles, uint64_t N_triangles, bool isLocalOk, uint64_t& N_global) const;

		// [ rank-reduced ] replaces this rank's mesh samples by the samples of all ranks inside its build region
		void ExchangeMeshSurfaceSamples(
			Scene::MeshSurfaceSamples& samples,
			const glm::vec3& origin,
			const glm::mat3& orientation) const;

		// keeps owned + halo particles for this rank and releases source particle storage
		void BuildRankLocalSimState(Sync::UniversalSimState&& globalSimState);

		// validates rank-local [ owned ][ halo ] state
		bool ValidateRankLocalSimState(bool includeRigidState) const;

		// [ rank-reduced ] validates that the owned particle sums still add up to the global counts established during initialization
		// (optionally also the owned particle ID checksums, which read every owned particle ID)
		bool ValidateGlobalOwnedParticleCounts(bool useBackendState = true, bool includeIdChecksums = true) const;

		// [ rank-reduced ] transfers rank-local state into the selected backend
		bool InitializeSimBackendFromState();

		// [ rank-reduced ] runs a backend startup smoke test on rank-local data
		bool RunRankLocalBackendStartupCheck();

		// rebuilds the fluid solver synchronization plan from the current rank-local particle state
		bool RebuildFluidSolverSyncPlan();

		// [ rank-reduced ] gathers and serializes an export snapshot on the root rank
		bool WriteExportSnapshot(const Sim::SimParams& params);

		// [ rank-reduced ] retires the backend and optionally saves a distributed checkpoint
		bool WriteFinalState(const Sim::SimParams& params, bool enabled);

		// [ rank-reduced ] writes shared simulation state, then publishes the completion manifest
		bool SaveCheckpoint(const Sim::SimParams& params);

		// [ rank-reduced ] loads particles owned by the currently selected domain decomposition
		bool LoadCheckpoint(const std::string& manifestPath);

		// [ rank-reduced ] validates the local fluid layout and particle IDs before the collective export packing
		bool ValidateExportFluidParticles(const Sync::FluidConstView& particlesF) const;

		// builds rank-local startup diagnostics gathered by the root rank
		DistStartupRankReport BuildStartupRankReport() const;

		// writes a trace marker without charging active benchmark timers for trace I/O
		void MarkTrace(Trace::TraceStage stage);

		// manages per-rank CSV metric logging
		void BeginRunLogging(const Sim::SimParams& params);
		void EndRunLogging();
		void AppendInitialMemoryMetricsLog() const;
		void AppendLatestMemoryMetricsLog() const;
		void AppendLatestBenchmarkMetricsLog() const;
		void AppendLatestDistParticleMetricsLog() const;
		void AppendLatestStatisticsMetricsLog(const Sim::SimParams& params) const;

		// archives step metrics and reports root-level distributed diagnostics
		void FillDistributedMemoryRecord(Mem::MemRecordStep& record) const;

		// [ rank-reduced ] reduces rank-local partial stats into the global stat record
		bool FillDistributedStatisticsRecord(const Sim::SimParams& params) const;
		void FinalizeBenchMemMeasurements() const;
		DistRankStepReport BuildRankStepReport(const Sim::SimParams& params, bool exportedStep) const;
		DistRankBenchReport BuildRankBenchReport() const;
		void DisplayMemoryUsageStats(const Sim::SimParams& params, bool force = false) const;
		void DisplayDistributedProgress(const Sim::SimParams& params, bool exportedStep) const;

		// [ rank-reduced ] runs one distributed step with backend-resident particle storage
		bool ExecuteDistributedStep(const Sim::SimParams& params);

		// [ rank-reduced ] evaluates load balancing after a completed and measured step
		bool UpdateLoadBalancing();

		// logs the split axis of slab decomps when it differs from the last logged one
		void LogSlabSplitAxis();

		// [ rank-reduced ] routes owned particles and replaces backend [ owned ][ halo ] storage
		bool RedistributeRankLocalParticles(const Sim::SimParams& params);

		// [ rank-reduced ] copies backend state into localSimState_ for checkpoint output
		bool MaterializeRankLocalState(bool backendWillBeRetired = false);

		// [ rank-reduced ] prepares rank-authoritative particle work and backend state for the next step
		bool PrepareRankLocalBackendStep();

		// [ rank-reduced ] reduces rigid loads, integrates on root, and broadcasts body dynamics
		// (a rank that rejects the broadcast body state clears localOk for the step reduction)
		bool FinishRankLocalBackendStep(const Sim::SimParams& params, bool& localOk);

		// validates particle identity metadata without comparing changed solver payload
		bool ValidateRankLocalParticleMetadata() const;

		// reads raw params config text, parsing happens after broadcast
		static bool TryReadProfileJson(const std::string& profile, std::string& jsonText);

		MpiContext& mpiContext_;

		// parameter manager and snapshot to be managed and passed to sub-systems
		Sim::SimParamsMgr& simParamsMgr_;
		Sim::SimParams simParams_;
		std::chrono::steady_clock::time_point initTime_{};

		// configuration profile
		std::string configProfile_ = "default";
		std::string paramsFile_ = "params_def.json";
		std::string scenariosFile_ = "scenarios_def.json";
		std::vector<std::string> sceneOverrides_{};

		// scenario management
		Scene::ScenarioMgr scenarioMgr_;
		std::unique_ptr<Scene::ISimScenario> simScenario_{ nullptr };
		std::optional<uint64_t> meshIdBeginB_{};

		// mesh sampling estimates of the probe build per mesh in build order, and the mesh index within the current build
		std::vector<MeshSamplingEstimate> meshSamplingEstimates_{};
		size_t meshSamplingIdx_ = 0;

		// distributed domain and simulation state
		std::unique_ptr<IDomainDecomp> domainDecomp_{ nullptr };
		Sync::UniversalSimState localSimState_{};

		// expected global F/B/R counts and ID checksums
		uint64_t N_expectedGlobalF_ = 0;
		uint64_t N_expectedGlobalB_ = 0;
		uint64_t N_expectedGlobalR_ = 0;
		uint64_t expectedOwnedIdChecksumF_ = 0;
		uint64_t expectedOwnedIdChecksumB_ = 0;
		uint64_t expectedOwnedIdChecksumR_ = 0;

		DistParticleState particleStateF_{};
		DistParticleState particleStateB_{};
		DistParticleState particleStateR_{};
		ParticleRedistributionMgr particleRedistributionMgr_{};
		bool boundaryRedistributionRequired_ = true;
		FluidSolverSyncMgr fluidSolverSyncMgr_{};
		LoadBalanceMgr loadBalanceMgr_{};
		// a probe step's samples wait one step for its backend step time (the benchmarks are one step old)
		bool loadProbeStepRequested_ = false;
		bool loadProbeSamplePending_ = false;
		LoadProbeRankSample pendingLoadProbeSample_{};
		int loggedSlabSplitAxis_ = -1;

		// distributed step preparation
		Sim::RigidBodyForceTorque rigidBodyForceTorque_{};
		RigidBodySyncBuffers rigidBodySyncBuffers_{};

		// backend over compact rank-local state
		std::unique_ptr<Bench::BenchmarksTracker> benchmarksTracker_{ nullptr };
		std::unique_ptr<Mem::MemoryTracker> memoryTracker_{ nullptr };
		std::unique_ptr<Stats::StatisticsTracker> statisticsTracker_{ nullptr };
		Bench::BenchOpList curBenchOps_;
		std::unique_ptr<Sim::I_SimBackend> simBackend_{ nullptr };
		Sim::I_DistributedParticleBackend* distParticleBackend_ = nullptr;
		mutable Stats::StatisticsPartial statisticsPartialScratch_{};

		// serialization management
		Export::SerializationMgr serializationMgr_{};
		mutable Export::LoggingMgr loggingMgr_;
		Trace::TraceRecorder traceRecorder_{};
		mutable Sync::ExportSnapshot exportSnapScratch_{};
		std::string exportSnapshotBaseDir_;
		std::string exportSnapshotDir_;
		bool exportBoundaryWritten_ = false;

		std::atomic<bool> stopRequested_{ false };
	};

} // namespace Dist
