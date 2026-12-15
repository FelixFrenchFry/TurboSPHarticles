// dist_simulation.cpp

// external
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <glm/common.hpp>
#include <iomanip>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <spdlog/spdlog.h>
#include <sstream>
#include <stdexcept>
#include <tbb/parallel_sort.h>
#include <utility>
#include <vector>

// internal
#include "source/base/enum_hub.h"
#include "source/base/helpers.h"
#include "source/eval/memory/memory.h"
#include "source/simulation/scene/geometry/mesh_sampling_split.h"
#include "source/simulation/scene/scenario_sim.h"
#include "dist_device.h"
#include "dist_diagnostics.h"
#include "dist_simulation.h"
#include "dist_helpers.h"
#include "dist_snapshots.h"
#include "dist_statistics.h"
#include "repartition_profile_accumulation.h"
#include "rigid_body_sync.h"



using namespace Dist;

namespace
{
	// per-step owned particle ID checksums (debug builds only, owned counts are checked in every build)
	#if defined(_DEBUG)
	constexpr bool ValidateOwnedParticleIdsEveryStep = true;
	#else
	constexpr bool ValidateOwnedParticleIdsEveryStep = false;
	#endif

	// checksum over the particle IDs owned by this rank, summed across all ranks it has
	// to stay at the value the initial partition produced (wrap-around sums are intended)
	uint64_t OwnedParticleIdChecksum(
		const DistParticleState& particleState,
		const std::span<const uint64_t> particleIds)
	{
		uint64_t checksum = 0;

		// owned particles occupy the compact local prefix
		const uint64_t N_owned = std::min<uint64_t>(particleState.N_owned, particleIds.size());
		for (const uint64_t particleId : particleIds.first(N_owned))
		{
			// using SplitMix64-style mix
			uint64_t x = particleId + 0x9E3779B97F4A7C15ull;
			x ^= x >> 30;
			x *= 0xBF58476D1CE4E5B9ull;
			x ^= x >> 27;
			x *= 0x94D049BB133111EBull;
			x ^= x >> 31;

			checksum += x;
		}

		return checksum;
	}

	// build the global domain AABB that will be split between MPI ranks
	// (decomp starts from one global AABB, while scenarios describe their bounds with OBBs)
	AABB ComputeGlobalDomainBounds(
		const std::vector<Scene::OBB>& boundaryBoxes,
		const Sim::SimParams& params)
	{
		AABB globalBounds{};
		if (!Scene::ComputeSimDomainBounds(
			boundaryBoxes, params, globalBounds.min, globalBounds.max))
		{
			throw std::runtime_error("Scenario does not provide boundary boxes.");
		}

		return globalBounds;
	}

	Sim::SimParams MakeInitialDomainDecompProbeParams(const Sim::SimParams& params)
	{
		Sim::SimParams probeParams = params;
		probeParams.particleSizeF *= INITIAL_DOMAIN_DECOMP_PROFILE_PARTICLE_SIZE_MULTIPLIER;
		probeParams.particleSizeB *= INITIAL_DOMAIN_DECOMP_PROFILE_PARTICLE_SIZE_MULTIPLIER;
		probeParams.particleSizeInvF = 1.0f / probeParams.particleSizeF;
		probeParams.particleSizeInvB = 1.0f / probeParams.particleSizeB;

		probeParams.kernelRadius = probeParams.kernelSuppRatio * probeParams.particleSizeF;
		probeParams.kernelRadiusSqu = probeParams.kernelRadius * probeParams.kernelRadius;
		probeParams.distHaloRadius = probeParams.distHaloMode == Base::DistHaloMode::DoubleHalo
			? 2.0f * probeParams.kernelRadius
			: probeParams.kernelRadius;

		probeParams.massF = probeParams.restDensity * probeParams.particleSizeF
			* probeParams.particleSizeF * probeParams.particleSizeF;
		probeParams.massB = probeParams.restDensity * probeParams.particleSizeB
			* probeParams.particleSizeB * probeParams.particleSizeB;

		probeParams.surfaceSamplingMinDistanceB =
			probeParams.surfaceSamplingMinDistanceRatioB * probeParams.particleSizeB;
		probeParams.surfaceSamplingMaxDistanceB =
			probeParams.surfaceSamplingMaxDistanceRatioB * probeParams.particleSizeB;
		probeParams.surfaceSamplingCoverageProbeSpacingB =
			probeParams.surfaceSamplingCoverageProbeSpacingRatioB * probeParams.particleSizeB;
		probeParams.surfaceSamplingMinDistanceR =
			probeParams.surfaceSamplingMinDistanceRatioR * probeParams.particleSizeB;
		probeParams.surfaceSamplingMaxDistanceR =
			probeParams.surfaceSamplingMaxDistanceRatioR * probeParams.particleSizeB;
		probeParams.surfaceSamplingCoverageProbeSpacingR =
			probeParams.surfaceSamplingCoverageProbeSpacingRatioR * probeParams.particleSizeB;

		return probeParams;
	}

	std::string FormatNeighborRanks(const std::vector<int>& neighborRanks)
	{
		std::ostringstream oss;
		oss << '[';
		for (uint64_t i = 0; i < neighborRanks.size(); i++)
		{
			if (i > 0) { oss << ","; }
			oss << neighborRanks[i];
		}
		oss << ']';
		return oss.str();
	}

	template <std::size_t N>
	void CopyTextField(char (&dst)[N], const std::string& src)
	{
		std::snprintf(dst, N, "%s", src.c_str());
	}

	std::string FormatRankLogDirName(const int rank)
	{
		std::ostringstream oss;
		oss << "rank_" << std::setw(3) << std::setfill('0') << rank;
		return oss.str();
	}

	Export::LoggingOptions MakeRankLoggingOptions(const MpiContext& mpiContext)
	{
		Export::LoggingOptions loggingOptions{};
		// each rank writes its own CSV files to avoid shared log-file writes
		loggingOptions.rankSubDir = FormatRankLogDirName(mpiContext.Rank());
		loggingOptions.mpiRank = mpiContext.Rank();
		loggingOptions.N_mpiRanks = mpiContext.Size();
		return loggingOptions;
	}

	Mem::MemSpace PrimaryMemSpace(const Base::BackendType backendType)
	{
		return backendType == Base::BackendType::GPU
			? Mem::MemSpace::VRAM
			: Mem::MemSpace::RAM;
	}

	Mem::MemUsage SumMemoryUsage(
		const Mem::MemRecordStep& record,
		const Mem::MemSpace space)
	{
		Mem::MemUsage total{};

		for (uint8_t i = 0; i < Mem::GetIdx(Mem::MemBucket::Count); i++)
		{
			Mem::Add(total, record.mem[Mem::GetIdx(space)][i]);
		}

		return total;
	}

	Mem::MemUsage SumMaxMemoryUsage(
		const Mem::MemoryTracker& memoryTracker,
		const Mem::MemSpace space)
	{
		Mem::MemUsage total{};

		for (uint8_t i = 0; i < Mem::GetIdx(Mem::MemBucket::Count); i++)
		{
			const auto bucket = static_cast<Mem::MemBucket>(i);
			total.N_usedBytes += memoryTracker.GetMem_Max_Used(space, bucket);
			total.N_allocBytes += memoryTracker.GetMem_Max_Alloc(space, bucket);
		}

		return total;
	}

	constexpr std::array<Mem::MemBucket, 10> BACKEND_MEM_BUCKETS =
	{
		Mem::MemBucket::ParticlePropertiesF,
		Mem::MemBucket::ParticlePropertiesB,
		Mem::MemBucket::ParticlePropertiesR,
		Mem::MemBucket::Neighbors_SearchDataStructF,
		Mem::MemBucket::Neighbors_SearchDataStructB,
		Mem::MemBucket::Neighbors_SearchDataStructR,
		Mem::MemBucket::Neighbors_ListStorageF,
		Mem::MemBucket::Neighbors_ListStorageB,
		Mem::MemBucket::Neighbors_ListStorageR,
		Mem::MemBucket::Misc
	};

	Mem::MemUsage SumBackendMaxMemoryUsage(
		const Mem::MemoryTracker& memoryTracker,
		const Mem::MemSpace space)
	{
		Mem::MemUsage total{};

		for (const Mem::MemBucket bucket : BACKEND_MEM_BUCKETS)
		{
			total.N_usedBytes += memoryTracker.GetMem_Max_Used(space, bucket);
			total.N_allocBytes += memoryTracker.GetMem_Max_Alloc(space, bucket);
		}

		return total;
	}

	Mem::MemUsage MemoryUsageOfExportSnapshot(
		const Sync::ExportSnapshot& snap)
	{
		Mem::MemUsage usage{};

		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.xPosF));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.yPosF));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.zPosF));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.velMagF));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.rankF));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.xPosB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.yPosB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.zPosB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.volB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.isMeshB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.bodyIdR));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.xPosR));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.yPosR));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.zPosR));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.volR));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.xCMRB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.yCMRB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.zCMRB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.a00RB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.a01RB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.a02RB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.a10RB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.a11RB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.a12RB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.a20RB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.a21RB));
		Mem::Add(usage, Mem::MemUsageOf_Vector(snap.a22RB));

		return usage;
	}

	Mem::MemUsage MemoryUsageOfRigidBodyForceTorque(
		const Sim::RigidBodyForceTorque& forceTorque)
	{
		Mem::MemUsage usage{};

		Mem::Add(usage, Mem::MemUsageOf_Vector(forceTorque.xForce));
		Mem::Add(usage, Mem::MemUsageOf_Vector(forceTorque.yForce));
		Mem::Add(usage, Mem::MemUsageOf_Vector(forceTorque.zForce));
		Mem::Add(usage, Mem::MemUsageOf_Vector(forceTorque.xTorque));
		Mem::Add(usage, Mem::MemUsageOf_Vector(forceTorque.yTorque));
		Mem::Add(usage, Mem::MemUsageOf_Vector(forceTorque.zTorque));

		return usage;
	}

	Mem::MemUsage MemoryUsageOfRigidBodySyncBuffers(
		const RigidBodySyncBuffers& buffers)
	{
		Mem::MemUsage usage{};

		Mem::Add(usage, Mem::MemUsageOf_Vector(buffers.forceTorqueValues));
		Mem::Add(usage, Mem::MemUsageOf_Vector(buffers.stateValues));

		return usage;
	}

	Mem::MemUsage MemoryUsageOfStatisticsPartial(
		const Stats::StatisticsPartial& partial)
	{
		Mem::MemUsage usage{};

		Mem::Add(usage, Mem::MemUsageOf_Vector(partial.nbrCountFF.histogram));
		Mem::Add(usage, Mem::MemUsageOf_Vector(partial.nbrCountFB.histogram));
		Mem::Add(usage, Mem::MemUsageOf_Vector(partial.nbrCountFR.histogram));
		Mem::Add(usage, Mem::MemUsageOf_Vector(partial.nbrCountRF.histogram));
		Mem::Add(usage, Mem::MemUsageOf_Vector(partial.nbrCountRB.histogram));
		Mem::Add(usage, Mem::MemUsageOf_Vector(partial.nbrCountRR.histogram));
		Mem::Add(usage, Mem::MemUsageOf_Vector(partial.velMag.histogram));

		return usage;
	}

} // namespace anonymous

DistSimulationMgr::DistSimulationMgr(MpiContext& mpiContext,
									 Sim::SimParamsMgr& simParamsMgr)
	: mpiContext_{ mpiContext }
	, simParamsMgr_{ simParamsMgr }
	, loggingMgr_{ MakeRankLoggingOptions(mpiContext) }
{
	// nothing to do
}

bool DistSimulationMgr::Init(
	std::string& profile,
	const std::vector<std::string>& simOverrides,
	const std::vector<std::string>& sceneOverrides,
	const bool logParamStatus,
	const std::string& restartCheckpoint)
{
	initTime_ = std::chrono::steady_clock::now();

	boundaryRedistributionRequired_ = true;
	if (!LoadParamsFromProfileBroadcast(profile, logParamStatus))
	{
		return false;
	}

	configProfile_ = profile;
	sceneOverrides_ = sceneOverrides;
	paramsFile_ = Base::ParamsPathForProfile(configProfile_);
	scenariosFile_ = Base::ScenariosPathForProfile(configProfile_);

	if (!LoadParamsFromCliOverrides(simOverrides, logParamStatus))
	{
		return false;
	}

	// parameters stay fixed for the whole run after this snapshot
	simParams_ = simParamsMgr_.SnapshotParams().first;

	// create the backend before building or restoring its domain bounds
	SPDLOG_INFO_MPI("Create distributed simulation backend...", mpiContext_);
	CreateSimBackend(simParams_.backendType);
	if (!mpiContext_.AllTrue(distParticleBackend_ != nullptr)) { return false; }

	SPDLOG_INFO_MPI("Init distributed domain decomp...", mpiContext_);
	// every rank parses the same broadcast parameters, so all ranks pick the same strategy
	SelectDomainDecomp(simParams_.domainDecompMethod);
	if (!mpiContext_.AllTrue(domainDecomp_ != nullptr)) { return false; }
	if (!ConfigureLoadBalancing()) { return false; }

	SPDLOG_INFO_MPI("Init simulation state...", mpiContext_);
	if (restartCheckpoint.empty())
	{
		SelectSimScenario(simParams_.scenarioType, configProfile_);
		if (!mpiContext_.AllTrue(simScenario_ != nullptr)) { return false; }

		if (!BuildDomainDecomp()) { return false; }
		SPDLOG_INFO_MPI("Init initial domain decomp profile...", mpiContext_);
		if (!BuildInitialDomainDecomp()) { return false; }

		SPDLOG_INFO_MPI("Init rank-local particle states...", mpiContext_);
		if (!ResetAndRebuildSimState()) { return false; }
	}
	else // restart from a simulation state checkpoint
	{
		if (!sceneOverrides_.empty())
		{
			SPDLOG_WARN_MPI("The '--scene' overrides do not change the simulation state restored from the checkpoint.", mpiContext_);
		}
		if (!LoadCheckpoint(restartCheckpoint)) { return false; }
	}
	SPDLOG_INFO_MPI("Init backend data structures...", mpiContext_);
	if (!InitializeSimBackendFromState()) { return false; }
	if (!restartCheckpoint.empty())
	{
		// redistribute restored particles and rebuild halos in backend storage
		if (!RedistributeRankLocalParticles(simParams_)) { return false; }
		if (!ValidateGlobalOwnedParticleCounts()) { return false; }
	}
	if (!RunRankLocalBackendStartupCheck()) { return false; }

	// build the fluid solver synchronization plan required by the initial export
	if (!RebuildFluidSolverSyncPlan()) { return false; }

	if (localSimState_.rigidBodies.N_ > 0)
	{
		SPDLOG_WARN_MPI("Rigid-rigid contact solving not implemented here", mpiContext_);
	}

	return true;
}

void DistSimulationMgr::Shutdown()
{
	RequestStop();
	EndRunLogging();

	// TODO: free memory occupied by particles, grids, etc...

	simBackend_.reset();
	statisticsTracker_.reset();
	memoryTracker_.reset();
	benchmarksTracker_.reset();
}

void DistSimulationMgr::SelectSimScenario(
	const Base::ScenarioType type,
	const std::string& profile)
{
	// create new scenario
	simScenario_ = Scene::MakeSimScenario(scenarioMgr_, type, profile, sceneOverrides_);
	if (!simScenario_)
	{
		SPDLOG_ERROR("[rank {}/{}] Failed to create sim scenario ({}).",
			mpiContext_.Rank(), mpiContext_.Size(), static_cast<int>(type));
		return;
	}
}

void DistSimulationMgr::CreateSimBackend(const Base::BackendType backendType)
{
	if (simBackend_)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Distributed simulation backend switching is currently disabled.",
			mpiContext_.Rank(), mpiContext_.Size());
		return;
	}

	distParticleBackend_ = nullptr;
	statisticsTracker_.reset();
	memoryTracker_.reset();
	benchmarksTracker_.reset();
	curBenchOps_.clear();

	#if defined(TURBOSPHARTICLES_WITH_CUDA)
	if (backendType == Base::BackendType::GPU)
	{
		// one CUDA device per node-local rank, selected before any CUDA allocation
		if (!SelectNodeLocalCudaDevice(mpiContext_)) { return; }

		// solver sync payloads are exchanged from device memory
		if (!MpiAcceptsCudaDeviceMemory())
		{
			SPDLOG_ERROR(
				"[rank {}/{}] The distributed GPU backend requires CUDA-aware MPI, "
				"which the used MPI library implementation does not report.",
				mpiContext_.Rank(), mpiContext_.Size());
			return;
		}
	}
	#endif

	// create metric trackers and backend, particle state is loaded separately
	benchmarksTracker_ = std::make_unique<Bench::BenchmarksTracker>(simParams_);
	memoryTracker_ = std::make_unique<Mem::MemoryTracker>(simParams_);
	statisticsTracker_ = std::make_unique<Stats::StatisticsTracker>(simParams_);
	try
	{
		simBackend_ = Sim::MakeSimBackend(backendType, *benchmarksTracker_);
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to create distributed sim backend ({}): {}",
			mpiContext_.Rank(), mpiContext_.Size(),
			static_cast<int>(backendType), ex.what());
		return;
	}
	if (!simBackend_)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to create distributed sim backend ({}).",
			mpiContext_.Rank(), mpiContext_.Size(), static_cast<int>(backendType));
		return;
	}

	distParticleBackend_ = simBackend_->GetDistributedParticleBackend();
	if (!distParticleBackend_)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Sim backend ({}) does not support distributed simulation.",
			mpiContext_.Rank(), mpiContext_.Size(), static_cast<int>(backendType));
		simBackend_.reset();
		return;
	}

	simBackend_->GetBenchOps(curBenchOps_);
	const Bench::BenchOpList distBenchOps =
	{
		Bench::BenchOp::Dist_ParticleRedistribution,
		Bench::BenchOp::Dist_PlanRebuild,
		Bench::BenchOp::Dist_HaloFieldExchange,
		Bench::BenchOp::Dist_LoadBalancing,
		Bench::BenchOp::Dist_Misc
	};
	auto distBenchInsertIt = curBenchOps_.end();
	for (auto it = curBenchOps_.begin(); it != curBenchOps_.end(); it++)
	{
		if (*it == Bench::BenchOp::Visualization)
		{
			distBenchInsertIt = it;
			distBenchInsertIt++;
			break;
		}
	}
	if (distBenchInsertIt == curBenchOps_.end())
	{
		for (auto it = curBenchOps_.begin(); it != curBenchOps_.end(); it++)
		{
			if (*it == Bench::BenchOp::Total)
			{
				distBenchInsertIt = it;
				break;
			}
		}
	}
	curBenchOps_.insert(distBenchInsertIt, distBenchOps.begin(), distBenchOps.end());

	if (!Bench::ValidateOpList(curBenchOps_))
	{
		SPDLOG_ERROR("[rank {}/{}] Invalid distributed benchmark operation list "
			"for sim backend ({}).",
			mpiContext_.Rank(), mpiContext_.Size(), static_cast<int>(backendType));
		curBenchOps_.clear();
	}
}

void DistSimulationMgr::SelectDomainDecomp(const Base::DomainDecompMethod method)
{
	domainDecomp_.reset();

	// create new domain decomp, which still has to be built for the selected scenario
	try
	{
		domainDecomp_ = MakeDomainDecomp(method);
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to create distributed domain decomp ({}): {} "
			"AABB_Slabs, AABB_Orb and SFC_Hilbert are the domain decomps.",
			mpiContext_.Rank(), mpiContext_.Size(),
			static_cast<int>(method), ex.what());
		return;
	}
	if (!domainDecomp_)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to create distributed domain decomp ({}). "
			"AABB_Slabs, AABB_Orb and SFC_Hilbert are the domain decomps.",
			mpiContext_.Rank(), mpiContext_.Size(), static_cast<int>(method));
		return;
	}
}

bool DistSimulationMgr::ResetAndRebuildSimState()
{
	bool localOk = true;
	Sync::UniversalSimState globalSimState{};

	try
	{
		simStep_ = 0;
		simTime_ = 0.0;
		serializationMgr_.ResetExportDirState();
		exportSnapshotDir_.clear();

		BuildGlobalSimState(globalSimState);
	}
	catch (const std::exception& ex)
	{
		// the other ranks may be waiting inside the mesh sampling collectives of the build
		mpiContext_.Abort(
			"Failed to re-build initial sim state: " +
			std::string(ex.what()));
	}

	// cached before the broadcast to confirm below that every rank generated the same particles
	const uint64_t N_builtGlobalF = N_expectedGlobalF_;
	const uint64_t N_builtGlobalB = N_expectedGlobalB_;
	const uint64_t N_builtGlobalR = N_expectedGlobalR_;
	mpiContext_.BroadcastUint64(N_expectedGlobalF_, mpiContext_.RootRank());
	mpiContext_.BroadcastUint64(N_expectedGlobalB_, mpiContext_.RootRank());
	mpiContext_.BroadcastUint64(N_expectedGlobalR_, mpiContext_.RootRank());

	const bool globalParticleCountsMatch =
		N_builtGlobalF == N_expectedGlobalF_ &&
		N_builtGlobalB == N_expectedGlobalB_ &&
		N_builtGlobalR == N_expectedGlobalR_;

	if (!mpiContext_.AllTrue(globalParticleCountsMatch))
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Global particle counts differ across ranks.",
			mpiContext_.Rank(), mpiContext_.Size());
		return false;
	}

	try
	{
		BuildRankLocalSimState(std::move(globalSimState));
		if (!ValidateRankLocalSimState(true)) { localOk = false; }
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR("[rank {}/{}] Failed to build rank-local initial sim state: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		localOk = false;
	}
	if (!mpiContext_.AllTrue(localOk)) { return false; }

	// use initial partition to validate if per-step ownership checksums match across ranks
	expectedOwnedIdChecksumF_ =
		mpiContext_.AllReduceSumUint64(
			OwnedParticleIdChecksum(particleStateF_, localSimState_.particlesF.id));
	expectedOwnedIdChecksumB_ =
		mpiContext_.AllReduceSumUint64(
			OwnedParticleIdChecksum(particleStateB_, localSimState_.particlesB.id));
	expectedOwnedIdChecksumR_ =
		mpiContext_.AllReduceSumUint64(
			OwnedParticleIdChecksum(particleStateR_, localSimState_.particlesR.id));

	try
	{
		rigidBodySyncBuffers_.Resize(localSimState_.rigidBodies.N_);
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to prepare rigid body synchronization buffers: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		localOk = false;
	}
	if (!mpiContext_.AllTrue(localOk)) { return false; }

	return ValidateGlobalOwnedParticleCounts(false);
}

void DistSimulationMgr::RunStartupCheck() const
{
	DistDiagnosticsMgr::PrintDistSimSetup(
		mpiContext_,
		simParams_,
		BuildDistSimSetupReport(),
		BuildStartupRankReport());
}

DistSimSetupReport DistSimulationMgr::BuildDistSimSetupReport() const
{
	DistSimSetupReport report{};

	report.N_globalF = N_expectedGlobalF_;
	report.N_globalB = N_expectedGlobalB_;
	report.N_globalR = N_expectedGlobalR_;
	report.N_globalRB = localSimState_.rigidBodies.N_;

	return report;
}

DistStartupRankReport DistSimulationMgr::BuildStartupRankReport() const
{
	DistStartupRankReport report{};
	report.rank = mpiContext_.Rank();

	CopyTextField(
		report.neighborRanks,
		FormatNeighborRanks(domainDecomp_->NeighborRanks(mpiContext_.Rank())));

	report.N_ownedF = particleStateF_.N_owned;
	report.N_ownedB = particleStateB_.N_owned;
	report.N_ownedR = particleStateR_.N_owned;
	report.N_outerF = particleStateF_.N_outer;
	report.N_haloF = particleStateF_.N_halo;
	report.N_haloB = particleStateB_.N_halo;
	report.N_haloR = particleStateR_.N_halo;

	return report;
}

bool DistSimulationMgr::RunSim()
{
	stopRequested_.store(false, std::memory_order_release);

	if (mpiContext_.IsRoot())
	{
		printf("\n");
	}
	SPDLOG_INFO_MPI("Distributed simulation started running...", mpiContext_);

	// --- [ initialize before entering the simulation loop ] ----------------------------------------

	const Sim::SimParams& params = simParams_;
	const uint64_t startStep = simStep_;
	BeginRunLogging(params);
	DistDiagnosticsMgr::ResetProgress(startStep);
	bool runOk = true;
	const char* stopReason = "unknown reason";
	bool checkpointDue = false;

	// restarted runs export after their next scheduled solver step,
	// startup routing rebuilds halos but does not reconstruct their pressure/density fields
	if (params.exportEnabled && simStep_ == 0)
	{
		MarkTrace(Trace::TraceStage::Dist_ExportSnapshot);
		if (!WriteExportSnapshot(params)) { runOk = false; }
	}

	AppendInitialMemoryMetricsLog();
	DistDiagnosticsMgr::SetProgressRunning(true);

	// --- [ enter the simulation loop ] -------------------------------------------------------------

	while (true)
	{
		if (!runOk)
		{
			stopReason = "failed export, statistics, or load balancing stage";
			break;
		}

		// check checkpoint deadline on root
		checkpointDue = mpiContext_.IsRoot() && params.checkpointTime > 0.0 &&
			std::chrono::duration<double>(std::chrono::steady_clock::now() - initTime_).count() >=
			params.checkpointTime;

		// synchronize shutdown requests across ranks
		const bool keepRunning = mpiContext_.AllTrue(
			!stopRequested_.load(std::memory_order_acquire) && !checkpointDue);
		if (!keepRunning)
		{
			// broadcast whether shutdown requires a checkpoint
			int checkpointRequested = checkpointDue ? 1 : 0;
			mpiContext_.BroadcastInt(checkpointRequested);
			checkpointDue = checkpointRequested != 0;

			stopReason = "stop requested";
			if (checkpointDue)
			{
				stopReason = "checkpoint time reached";
				SPDLOG_INFO_MPI("Checkpoint time reached, saving checkpoint and stopping...", mpiContext_);
			}
			break;
		}

		// explicit max number of steps reached
		if (simStep_ >= static_cast<uint64_t>(params.maxSteps) &&
			params.maxSteps > 0)
		{
			stopReason = "max number of steps reached";
			break;
		}

		// reset data records for the new step
		benchmarksTracker_->BeginStep();
		memoryTracker_->BeginStep();
		statisticsTracker_->BeginStep();
		particleRedistributionMgr_.ResetRedistStats();
		traceRecorder_.BeginStep(
			simStep_ + 1,
			simTime_ + static_cast<double>(params.timeStep));

		// starting point of total benchmark
		benchmarksTracker_->StartBench(Bench::BenchOp::Total);

		// perform the actual distributed simulation step
		const bool stepOk = ExecuteDistributedStep(params);

		if (stepOk)
		{
			// update metadata
			simStep_ += 1;
			simTime_ += params.timeStep;
			localSimState_.step = simStep_;
			localSimState_.time = simTime_;
		}

		if (!stepOk)
		{
			FinalizeBenchMemMeasurements();
			runOk = false;
			stopReason = "failed simulation step";
			break;
		}

		// pack and serialize export snapshot at given frequency
		bool exportedStep = false;
		if (simStep_ % params.exportInterval == 0 &&
			params.exportEnabled)
		{
			exportedStep = true;
			MarkTrace(Trace::TraceStage::Dist_ExportSnapshot);
			if (!WriteExportSnapshot(params)) { runOk = false; }
		}

		if (runOk)
		{
			MarkTrace(Trace::TraceStage::Dist_Statistics);
			if (!FillDistributedStatisticsRecord(params)) { runOk = false; }
		}

		benchmarksTracker_->StartBench(Bench::BenchOp::Dist_LoadBalancing);
		if (runOk)
		{
			MarkTrace(Trace::TraceStage::Dist_LoadBalancing);
			if (!UpdateLoadBalancing()) { runOk = false; }
		}
		benchmarksTracker_->StopBench(Bench::BenchOp::Dist_LoadBalancing);

		// evaluate the benchmarks and memory usage for this step
		if (runOk) { MarkTrace(Trace::TraceStage::Dist_Metrics); }
		FinalizeBenchMemMeasurements();
		AppendLatestMemoryMetricsLog();
		AppendLatestBenchmarkMetricsLog();
		AppendLatestDistParticleMetricsLog();
		if (runOk) { AppendLatestStatisticsMetricsLog(params); }

		if (runOk) { MarkTrace(Trace::TraceStage::Dist_ProgressReport); }
		DisplayMemoryUsageStats(params, simStep_ == startStep + 1);

		// the progress block redraw would overwrite the error a failed stage just reported
		if (runOk) { DisplayDistributedProgress(params, exportedStep); }
		if (runOk) { MarkTrace(Trace::TraceStage::StepComplete); }
	}

	// --- [ finalize after exiting the simulation loop ] --------------------------------------------

	const bool wantsFinalState = runOk && (params.saveFinalState || checkpointDue);
	if (wantsFinalState)
	{
		MarkTrace(Trace::TraceStage::Dist_FinalStateSerialization);
	}
	const bool shouldSaveFinalState = mpiContext_.AllTrue(
		wantsFinalState);
	const bool finalStateOk = WriteFinalState(
		params,
		shouldSaveFinalState);
	if (runOk && !finalStateOk)
	{
		runOk = false;
		stopReason = "failed final state serialization";
	}

	if (mpiContext_.IsRoot())
	{
		std::printf("\n");
	}
	DisplayMemoryUsageStats(params, true);
	const bool processMemoryChanged = memoryTracker_->SampleProcessMemory();
	if (processMemoryChanged) { AppendLatestMemoryMetricsLog(); }

	EndRunLogging();

	SPDLOG_INFO_MPI("Distributed simulation stopped running ({})", mpiContext_, stopReason);
	DistDiagnosticsMgr::PrintFinalProgressPeakRam(
		mpiContext_, BuildRankStepReport(params, false));

	return runOk;
}

void DistSimulationMgr::RequestStop()
{
	stopRequested_.store(true, std::memory_order_release);
}

bool DistSimulationMgr::LoadParamsFromProfileBroadcast(
	std::string& profile,
	const bool logStatus)
{
	std::string jsonText{};
	int loadOk = 1;

	if (mpiContext_.IsRoot())
	{
		if (!TryReadProfileJson(profile, jsonText))
		{
			if (profile != "default")
			{
				if (logStatus)
				{
					SPDLOG_WARN_MPI(
						"Failed to load '/{}/params.json'. Falling back to '/{}'.",
						mpiContext_, profile, Base::ParamsPathForProfile("default"));
				}
				profile = "default";
			}

			if (!TryReadProfileJson(profile, jsonText))
			{
				SPDLOG_ERROR_MPI(
					"Failed to load '/{}'.",
					mpiContext_, Base::ParamsPathForProfile(profile));
				loadOk = 0;
			}
		}
	}

	mpiContext_.BroadcastInt(loadOk);
	mpiContext_.BroadcastString(profile);
	if (loadOk == 0) { return false; }

	mpiContext_.BroadcastString(jsonText);

	bool localOk = true;
	try
	{
		const nlohmann::json j = nlohmann::json::parse(jsonText);
		localOk = simParamsMgr_.LoadSimParamsFromJson(j);
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR("[rank {}/{}] Failed to parse broadcast params JSON: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		localOk = false;
	}

	const bool globalOk = mpiContext_.AllTrue(localOk);
	if (globalOk && logStatus)
	{
		SPDLOG_INFO_MPI("Using config profile '{}'", mpiContext_, profile);
	}

	return globalOk;
}

bool DistSimulationMgr::LoadParamsFromCliOverrides(
	const std::vector<std::string>& simOverrides,
	const bool logStatus)
{
	bool localOk = true;
	if (!simOverrides.empty())
	{
		localOk = simParamsMgr_.LoadSimParamsFromCliOverrides(
			simOverrides,
			logStatus && mpiContext_.IsRoot());
	}

	const bool globalOk = mpiContext_.AllTrue(localOk);
	if (globalOk && logStatus && !simOverrides.empty())
	{
		SPDLOG_INFO_MPI(
			"Applied {} simulation override(s) from CLI args",
			mpiContext_,
			simOverrides.size());
	}

	return globalOk;
}

bool DistSimulationMgr::BuildDomainDecomp()
{
	bool localOk = true;

	try
	{
		const AABB globalBounds =
			ComputeGlobalDomainBounds(simScenario_->GetBoundaryBoxes(), simParams_);

		// selected distributed halo mode defines the complete stored remote extent
		const DomainDecompInput input
		{
			.globalBounds = globalBounds,
			.haloRadius = simParams_.distHaloRadius,
			.N_ranks = mpiContext_.Size()
		};

		domainDecomp_->Build(input);

		// used to keep the backend spatial data structures bounded by the domain
		simBackend_->SetSimDomainBounds(globalBounds.min, globalBounds.max);

		if (!domainDecomp_->IsValidForRankCount(mpiContext_.Size()))
		{
			SPDLOG_ERROR("[rank {}/{}] Invalid distributed domain decomp.",
				mpiContext_.Rank(), mpiContext_.Size());
			localOk = false;
		}
		else
		{
			// layout is uniform at this stage, initial profile is applied afterwards
			constexpr const char* axisNames[] = { "X", "Y", "Z" };
			const glm::vec3 ownedExtents = domainDecomp_->OwnedExtentAABB(mpiContext_.Rank()).Extents();
			const glm::vec3 globalExtents = globalBounds.Extents();

			for (int axis = 0; axis < 3; axis++)
			{
				// only split axes shrink below the global extent
				if (ownedExtents[axis] >= globalExtents[axis] ||
					ownedExtents[axis] >= simParams_.distHaloRadius)
				{
					continue;
				}

				SPDLOG_WARN_MPI(
					"Distributed subdomains are thinner than the halo radius on the {} axis "
					"({:.4f} < {:.4f}), so their halos reach past the direct neighbors.",
					mpiContext_, axisNames[axis], ownedExtents[axis],
					simParams_.distHaloRadius);
			}
		}
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR("[rank {}/{}] Failed to build distributed domain decomp: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		localOk = false;
	}

	return mpiContext_.AllTrue(localOk);
}

bool DistSimulationMgr::BuildInitialDomainDecomp()
{
	bool localOk = true;

	Sync::UniversalSimState probeState{};
	std::vector<float> probeXPosR{};
	std::vector<float> probeYPosR{};
	std::vector<float> probeZPosR{};

	try
	{
		// every rank builds the probe particles of its region in the uniform startup layout
		BuildRegionSimState(probeState, MakeInitialDomainDecompProbeParams(simParams_), true);

		const auto& R = probeState.particlesR;
		const auto& RB = probeState.rigidBodies;
		probeXPosR.resize(R.N_);
		probeYPosR.resize(R.N_);
		probeZPosR.resize(R.N_);
		for (uint32_t i = 0; i != R.N_; i++)
		{
			const uint32_t bodyIdx = R.bodyId[i];
			const float x = R.xPosRel[i];
			const float y = R.yPosRel[i];
			const float z = R.zPosRel[i];
			probeXPosR[i] = RB.xCM[bodyIdx] + std::fmaf(RB.a00[bodyIdx], x,
				std::fmaf(RB.a01[bodyIdx], y, RB.a02[bodyIdx] * z));
			probeYPosR[i] = RB.yCM[bodyIdx] + std::fmaf(RB.a10[bodyIdx], x,
				std::fmaf(RB.a11[bodyIdx], y, RB.a12[bodyIdx] * z));
			probeZPosR[i] = RB.zCM[bodyIdx] + std::fmaf(RB.a20[bodyIdx], x,
				std::fmaf(RB.a21[bodyIdx], y, RB.a22[bodyIdx] * z));
		}
	}
	catch (const std::exception& ex)
	{
		// the other ranks may be waiting inside the mesh sampling collectives of the build
		mpiContext_.Abort(
			"Failed to build initial domain decomp profile: " +
			std::string(ex.what()));
	}

	DomainDecompRepartitionProfile profile{};
	try
	{
		DomainDecompProfileBinning binning{};
		domainDecomp_->FillProfileBinning(binning);
		ResetRepartitionProfile(binning, profile);

		// every rank bins the probe particles it owns, halo copies are binned by their owner
		const int rank = mpiContext_.Rank();
		std::vector<float> ownedXPos;
		std::vector<float> ownedYPos;
		std::vector<float> ownedZPos;

		// probe particles carry no neighbor counts, only the base weights apply
		const ParticleTypeWeights weights =
			ParticleTypeWeightsOf(simParams_.loadBalanceWeightModel, simParams_.backendType);
		const auto AccumulateOwned = [&](
			const std::vector<float>& xPos, const std::vector<float>& yPos, const std::vector<float>& zPos,
			const ParticleWeightView& particleWeights,
			std::vector<uint64_t>& profileByUnit, const char* particleTypeName)
			{
				ownedXPos.clear();
				ownedYPos.clear();
				ownedZPos.clear();
				for (size_t i = 0; i != xPos.size(); i++)
				{
					if (domainDecomp_->OwnerRank(glm::vec3(xPos[i], yPos[i], zPos[i])) != rank) { continue; }
					ownedXPos.push_back(xPos[i]);
					ownedYPos.push_back(yPos[i]);
					ownedZPos.push_back(zPos[i]);
				}
				AccumulateRepartitionProfile(
					{ .x = ownedXPos, .y = ownedYPos, .z = ownedZPos }, particleWeights, binning,
					profileByUnit, particleTypeName);
			};
		AccumulateOwned(probeState.particlesF.xPos, probeState.particlesF.yPos, probeState.particlesF.zPos,
			ParticleWeightsFluid(weights, nullptr, nullptr, nullptr), profile.ownedWeightByUnitF, "fluid");
		AccumulateOwned(probeState.particlesB.xPos, probeState.particlesB.yPos, probeState.particlesB.zPos,
			ParticleWeightsBoundary(weights), profile.ownedWeightByUnitB, "boundary");
		AccumulateOwned(probeXPosR, probeYPosR, probeZPosR,
			ParticleWeightsRigid(weights, nullptr, nullptr, nullptr), profile.ownedWeightByUnitR, "rigid");

		// the probe thins volumes by the particle size multiplier cubed and surfaces by its square,
		// so scaling the fluid by the multiplier restores the real fluid to boundary and rigid ratio
		const uint64_t probeFluidScale =
			static_cast<uint64_t>(INITIAL_DOMAIN_DECOMP_PROFILE_PARTICLE_SIZE_MULTIPLIER);
		for (uint64_t& binWeight : profile.ownedWeightByUnitF) { binWeight *= probeFluidScale; }
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to build initial domain decomp profile: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		localOk = false;
	}
	if (!mpiContext_.AllTrue(localOk)) { return false; }

	ApplyInitialDomainDecompProfile(profile);
	return true;
}

void DistSimulationMgr::ApplyInitialDomainDecompProfile(DomainDecompRepartitionProfile& profile)
{
	try
	{
		mpiContext_.AllReduceSumUint64s(profile.ownedWeightByUnitF);
		mpiContext_.AllReduceSumUint64s(profile.ownedWeightByUnitB);
		mpiContext_.AllReduceSumUint64s(profile.ownedWeightByUnitR);

		// repartition validates rank loads, despite the initial profile supplying
		// the spatial weights used to place the domain walls
		const std::vector<double> initialLoadByRank(
			static_cast<uint64_t>(mpiContext_.Size()), 1.0);
		domainDecomp_->Repartition(profile, initialLoadByRank);

		if (!domainDecomp_->IsValidForRankCount(mpiContext_.Size()))
		{
			throw std::runtime_error(
				"Initial domain decomposition produced an invalid rank layout.");
		}
		LogSlabSplitAxis();
	}
	catch (const std::exception& ex)
	{
		mpiContext_.Abort(
			"Failed to apply initial domain decomp profile: " +
			std::string(ex.what()));
	}
	catch (...)
	{
		mpiContext_.Abort(
			"Failed to apply initial domain decomp profile: unknown error.");
	}
}

bool DistSimulationMgr::ConfigureLoadBalancing()
{
	bool localOk = true;
	std::string failMsg{};

	try
	{
		if (!loadBalanceMgr_.Configure(simParams_, &failMsg))
		{
			localOk = false;
		}
	}
	catch (const std::exception& ex)
	{
		failMsg = ex.what();
		localOk = false;
	}

	if (!localOk)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to configure distributed load balancing: {}",
			mpiContext_.Rank(), mpiContext_.Size(), failMsg);
	}
	return mpiContext_.AllTrue(localOk);
}

void DistSimulationMgr::BuildGlobalSimState(Sync::UniversalSimState& globalSimState)
{
	// reset scenario and all full-state data
	globalSimState = {};
	globalSimState.step = 0;
	globalSimState.time = 0.0;

	BuildRegionSimState(globalSimState, simParams_, false);
	meshIdBeginB_ = scenarioMgr_.GetBoundaryMeshParticleIdBegin();

	// the generated particle set does not depend on the build region, so these counts are
	// the full scenario counts and every rank arrives at the same values
	N_expectedGlobalF_ = scenarioMgr_.GetBuiltGlobalFluidParticleCount();
	N_expectedGlobalB_ = scenarioMgr_.GetBuiltGlobalBoundaryParticleCount();
	N_expectedGlobalR_ = scenarioMgr_.GetBuiltGlobalRigidParticleCount();

	globalSimState.particlesF.ensureParticleIdsPresent();
	globalSimState.particlesB.ensureParticleIdsPresent();
	globalSimState.particlesR.ensureParticleIdsPresent();
	globalSimState.particlesB.ensureBoundaryCoefficientsPresent(
		simParams_.massB, simParams_.restDensity);
	globalSimState.particlesR.ensureRigidCoefficientsPresent(
		simParams_.massB, simParams_.restDensity);
	globalSimState.ShrinkToFitAll();
}

void DistSimulationMgr::BuildRegionSimState(
	Sync::UniversalSimState& state, const Sim::SimParams& params, const bool isProbeBuild)
{
	// expand the stored remote extent by one physical kernel radius so B and R
	// coefficient computations still see complete halo neighborhoods
	const AABB buildRegion = BuildRegionAABB(mpiContext_.Rank());

	// cell regions narrow the build region to the positions near the cells of this rank
	std::function<bool(const glm::vec3&)> regionFilter;
	if (std::optional<SfcRegionFilter> filter = MakeBuildRegionFilter(mpiContext_.Rank()))
	{
		regionFilter = [filter = std::move(*filter)]
			(const glm::vec3& position) mutable { return filter.Contains(position); };
	}

	// every rank samples its triangles of each mesh and receives the mesh samples of its build region,
	// the probe build records the sampling size of each mesh for the split of the full build
	if (isProbeBuild) { meshSamplingEstimates_.clear(); }
	meshSamplingIdx_ = 0;
	Scene::MeshSamplingRouting samplingRouting;
	samplingRouting.selectOwnedTriangles = [this, isProbeBuild](
		const std::vector<glm::vec3>& centroids, const std::vector<float>& areas)
		{
			return SelectMeshSamplingTriangles(centroids, areas, isProbeBuild);
		};
	samplingRouting.assignSampleIdxs = [this, isProbeBuild](const uint64_t N_local, const uint64_t N_ownedTriangles,
		const uint64_t N_triangles, const bool isLocalOk, uint64_t& N_global)
		{
			const uint64_t N_lowerRanks =
				AssignMeshSampleIdxs(N_local, N_ownedTriangles, N_triangles, isLocalOk, N_global);
			if (isProbeBuild)
			{
				// the probe thins surfaces by the particle size multiplier squared
				constexpr double probeSurfaceScale =
					INITIAL_DOMAIN_DECOMP_PROFILE_PARTICLE_SIZE_MULTIPLIER * INITIAL_DOMAIN_DECOMP_PROFILE_PARTICLE_SIZE_MULTIPLIER;
				meshSamplingEstimates_.push_back(
					{ .N_samples = static_cast<double>(N_global) * probeSurfaceScale, .N_triangles = N_triangles });
			}
			meshSamplingIdx_++;
			return N_lowerRanks;
		};
	samplingRouting.exchange = [this](
		Scene::MeshSurfaceSamples& samples, const glm::vec3& origin, const glm::mat3& orientation)
		{
			ExchangeMeshSurfaceSamples(samples, origin, orientation);
		};

	scenarioMgr_.BeginBuildRegion(
		buildRegion.min, buildRegion.max, std::move(regionFilter), std::move(samplingRouting));
	simScenario_->Build(state, params);
	scenarioMgr_.FinalizeBuild(state, params);
	scenarioMgr_.EndBuildRegion();
}

AABB DistSimulationMgr::BuildRegionAABB(const int rank) const
{
	return domainDecomp_->HaloExtentAABB(rank).Expanded(simParams_.kernelRadius);
}

std::optional<SfcRegionFilter> DistSimulationMgr::MakeBuildRegionFilter(const int rank) const
{
	const SfcHilbertCells* const sfcCells = domainDecomp_->SfcHilbertCellLookup();
	if (!sfcCells) { return std::nullopt; }

	return SfcRegionFilter(*sfcCells, rank, sfcCells->grid.storedHaloRadius + simParams_.kernelRadius);
}

std::vector<uint32_t> DistSimulationMgr::SelectMeshSamplingTriangles(
	const std::vector<glm::vec3>& centroids,
	const std::vector<float>& areas,
	const bool isProbeBuild) const
{
	const int rank = mpiContext_.Rank();
	std::vector<uint32_t> ownedTriangleIdxs;

	// probe build, or a mesh the probe did not record: the triangles whose centroid this rank owns
	if (isProbeBuild || meshSamplingIdx_ >= meshSamplingEstimates_.size())
	{
		for (size_t triangleIdx = 0; triangleIdx < centroids.size(); triangleIdx++)
		{
			if (domainDecomp_->OwnerRank(centroids[triangleIdx]) == rank)
			{
				ownedTriangleIdxs.push_back(static_cast<uint32_t>(triangleIdx));
			}
		}
		return ownedTriangleIdxs;
	}

	// this rank's piece of the mesh on the sampling cost line of all meshes
	std::vector<double> meshCosts;
	meshCosts.reserve(meshSamplingEstimates_.size());
	for (const MeshSamplingEstimate& estimate : meshSamplingEstimates_)
	{
		meshCosts.push_back(MESH_SAMPLING_COST_PER_SAMPLE * estimate.N_samples +
			MESH_SAMPLING_COST_PER_TRIANGLE * static_cast<double>(estimate.N_triangles));
	}
	const std::vector<Scene::MeshSamplingPiece> pieces = Scene::PlanMeshSamplingPieces(
		meshCosts, meshSamplingIdx_, mpiContext_.Size(), MESH_SAMPLING_MIN_PIECE_SHARE);
	const auto ownPiece = std::find_if(pieces.begin(), pieces.end(),
		[rank](const Scene::MeshSamplingPiece& piece) { return piece.rank == rank; });
	if (ownPiece == pieces.end()) { return ownedTriangleIdxs; }

	// triangle weights: the estimated sample cost spread by area plus the cost per triangle
	double areaTotal = 0.0;
	for (const float area : areas) { areaTotal += area; }
	const double sampleCost = MESH_SAMPLING_COST_PER_SAMPLE * meshSamplingEstimates_[meshSamplingIdx_].N_samples;
	std::vector<double> weights(areas.size(), MESH_SAMPLING_COST_PER_TRIANGLE);
	if (areaTotal > 0.0)
	{
		for (size_t triangleIdx = 0; triangleIdx < areas.size(); triangleIdx++)
		{
			weights[triangleIdx] += sampleCost * areas[triangleIdx] / areaTotal;
		}
	}

	std::vector<double> pieceCuts{ 0.0 };
	for (const Scene::MeshSamplingPiece& piece : pieces) { pieceCuts.push_back(piece.costEnd); }
	return Scene::SelectTrianglePiece(
		centroids, weights, pieceCuts, static_cast<size_t>(ownPiece - pieces.begin()));
}

uint64_t DistSimulationMgr::AssignMeshSampleIdxs(
	const uint64_t N_local,
	const uint64_t N_ownedTriangles,
	const uint64_t N_triangles,
	const bool isLocalOk,
	uint64_t& N_global) const
{
	// one sample count per rank, then the count of failed ranks and the triangles owned by all ranks
	const int N_ranks = mpiContext_.Size();
	std::vector<uint64_t> counts(static_cast<size_t>(N_ranks) + 2, 0);
	counts[mpiContext_.Rank()] = N_local;
	counts[N_ranks] = isLocalOk ? 0 : 1;
	counts[N_ranks + 1] = N_ownedTriangles;
	mpiContext_.AllReduceSumUint64s(counts);
	if (counts[N_ranks] != 0)
	{
		throw std::runtime_error(
			"Mesh surface sampling failed on " + std::to_string(counts[N_ranks]) + " rank(s).");
	}
	if (counts[N_ranks + 1] != N_triangles)
	{
		throw std::runtime_error(
			"Mesh surface sampling covered " + std::to_string(counts[N_ranks + 1]) + " of " +
			std::to_string(N_triangles) + " triangles.");
	}

	uint64_t N_lowerRanks = 0;
	N_global = 0;
	for (int srcRank = 0; srcRank != N_ranks; srcRank++)
	{
		if (srcRank < mpiContext_.Rank()) { N_lowerRanks += counts[srcRank]; }
		N_global += counts[srcRank];
	}
	return N_lowerRanks;
}

namespace
{
	// mesh surface sample exchanged between ranks, position in the mesh frame
	struct MeshSampleRecord
	{
		uint64_t sampleIdx = 0;
		glm::vec3 position{ 0.0f };
		float unused = 0.0f;
	};
	static_assert(sizeof(MeshSampleRecord) == 24, "Mesh sample records must stay 24 bytes.");
}

void DistSimulationMgr::ExchangeMeshSurfaceSamples(
	Scene::MeshSurfaceSamples& samples,
	const glm::vec3& origin,
	const glm::mat3& orientation) const
{
	const int rank = mpiContext_.Rank();
	const int N_ranks = mpiContext_.Size();
	const size_t N_local = samples.positions.size();
	const auto WorldPosition = [&](const glm::vec3& position) { return origin + orientation * position; };

	// destination candidates are the ranks whose build region overlaps the bounds of this rank's samples
	struct Destination
	{
		int rank = -1;
		AABB region;
		std::optional<SfcRegionFilter> filter;
	};
	std::vector<Destination> destinations;
	if (N_local > 0)
	{
		AABB sampleBounds{ WorldPosition(samples.positions.front()), WorldPosition(samples.positions.front()) };
		for (const glm::vec3& position : samples.positions)
		{
			const glm::vec3 worldPos = WorldPosition(position);
			sampleBounds.min = glm::min(sampleBounds.min, worldPos);
			sampleBounds.max = glm::max(sampleBounds.max, worldPos);
		}
		for (int dstRank = 0; dstRank != N_ranks; dstRank++)
		{
			const AABB region = BuildRegionAABB(dstRank);
			if (region.max.x < sampleBounds.min.x || region.min.x > sampleBounds.max.x ||
				region.max.y < sampleBounds.min.y || region.min.y > sampleBounds.max.y ||
				region.max.z < sampleBounds.min.z || region.min.z > sampleBounds.max.z)
			{
				continue;
			}
			destinations.push_back({ dstRank, region, MakeBuildRegionFilter(dstRank) });
		}
	}

	// sample records per destination rank, in sample order
	std::vector<std::vector<MeshSampleRecord>> sendRecords(static_cast<size_t>(N_ranks));
	for (size_t localIdx = 0; localIdx < N_local; localIdx++)
	{
		const glm::vec3 worldPos = WorldPosition(samples.positions[localIdx]);
		for (Destination& destination : destinations)
		{
			if (!destination.region.Contains(worldPos)) { continue; }
			if (destination.filter && !destination.filter->Contains(worldPos)) { continue; }

			sendRecords[destination.rank].push_back(
				{ samples.sampleIdxs[localIdx], samples.positions[localIdx], 0.0f });
		}
	}
	samples.positions = {};
	samples.sampleIdxs = {};

	std::vector<int> sendCounts(static_cast<size_t>(N_ranks), 0);
	for (int dstRank = 0; dstRank != N_ranks; dstRank++)
	{
		if (sendRecords[dstRank].size() > static_cast<size_t>(std::numeric_limits<int>::max()))
		{
			throw std::length_error("Mesh sample exchange exceeds the int32 count limit.");
		}
		sendCounts[dstRank] = static_cast<int>(sendRecords[dstRank].size());
	}
	std::vector<int> recvCounts;
	mpiContext_.AllToAllInts(sendCounts, recvCounts);

	// received records grouped by source rank
	std::vector<size_t> recvOffsets(static_cast<size_t>(N_ranks) + 1, 0);
	for (int srcRank = 0; srcRank != N_ranks; srcRank++)
	{
		recvOffsets[srcRank + 1] = recvOffsets[srcRank] + static_cast<size_t>(recvCounts[srcRank]);
	}
	std::vector<MeshSampleRecord> recvRecords(recvOffsets[N_ranks]);

	std::vector<MPI_Request> requests;
	for (int srcRank = 0; srcRank != N_ranks; srcRank++)
	{
		if (srcRank == rank || recvCounts[srcRank] == 0) { continue; }
		mpiContext_.IRecvBytesChunked(
			recvRecords.data() + recvOffsets[srcRank],
			static_cast<uint64_t>(recvCounts[srcRank]) * sizeof(MeshSampleRecord),
			srcRank, DIST_SIMULATION_TAG_MESH_SAMPLES, requests);
	}
	for (int dstRank = 0; dstRank != N_ranks; dstRank++)
	{
		if (dstRank == rank || sendCounts[dstRank] == 0) { continue; }
		mpiContext_.ISendBytesChunked(
			sendRecords[dstRank].data(),
			static_cast<uint64_t>(sendCounts[dstRank]) * sizeof(MeshSampleRecord),
			dstRank, DIST_SIMULATION_TAG_MESH_SAMPLES, requests);
	}
	std::copy(sendRecords[rank].begin(), sendRecords[rank].end(), recvRecords.begin() + recvOffsets[rank]);
	mpiContext_.WaitAll(requests, "mesh surface sample exchange");
	sendRecords = {};

	// build region samples ordered by mesh-wide index
	tbb::parallel_sort(recvRecords.begin(), recvRecords.end(),
		[](const MeshSampleRecord& a, const MeshSampleRecord& b) { return a.sampleIdx < b.sampleIdx; });
	samples.positions.resize(recvRecords.size());
	samples.sampleIdxs.resize(recvRecords.size());
	for (size_t recvIdx = 0; recvIdx < recvRecords.size(); recvIdx++)
	{
		samples.positions[recvIdx] = recvRecords[recvIdx].position;
		samples.sampleIdxs[recvIdx] = recvRecords[recvIdx].sampleIdx;
	}
}

void DistSimulationMgr::BuildRankLocalSimState(Sync::UniversalSimState&& globalSimState)
{
	// reset rank-local work buffers
	rigidBodyForceTorque_ = {};

	// keep owned particles first, then append halo particles
	BuildLocalParticlesFromGlobalState(
		localSimState_,
		particleStateF_,
		particleStateB_,
		particleStateR_,
		std::move(globalSimState),
		*domainDecomp_,
		mpiContext_.Rank());

	localSimState_.ShrinkToFitAll();
}

bool DistSimulationMgr::ValidateRankLocalSimState(
	const bool includeRigidState) const
{
	bool localOk = true;

	std::string failMsg{};
	if (!particleStateF_.IsValidLocalParticleState(
		localSimState_.particlesF.id,
		N_expectedGlobalF_,
		&failMsg))
	{
		SPDLOG_ERROR("[rank {}/{}] Invalid rank-local fluid particle state: {}",
			mpiContext_.Rank(), mpiContext_.Size(), failMsg);
		localOk = false;
	}

	if (!particleStateB_.IsValidLocalParticleState(
		localSimState_.particlesB.id,
		N_expectedGlobalB_,
		&failMsg))
	{
		SPDLOG_ERROR("[rank {}/{}] Invalid rank-local boundary particle state: {}",
			mpiContext_.Rank(), mpiContext_.Size(), failMsg);
		localOk = false;
	}

	if (includeRigidState)
	{
		if (!particleStateR_.IsValidLocalParticleState(
			localSimState_.particlesR.id,
			N_expectedGlobalR_,
			&failMsg))
		{
			SPDLOG_ERROR("[rank {}/{}] Invalid rank-local rigid particle state: {}",
				mpiContext_.Rank(), mpiContext_.Size(), failMsg);
			localOk = false;
		}

		if (!ValidateLocalRigidParticleAttachments(
			localSimState_.particlesR.constView(), localSimState_.rigidBodies, &failMsg))
		{
			SPDLOG_ERROR("[rank {}/{}] Invalid rank-local rigid attachments: {}",
				mpiContext_.Rank(), mpiContext_.Size(), failMsg);
			localOk = false;
		}
	}

	return localOk;
}

bool DistSimulationMgr::ValidateGlobalOwnedParticleCounts(
	const bool useBackendState,
	const bool includeIdChecksums) const
{
	std::span<const uint64_t> particleIdsF = localSimState_.particlesF.id;
	std::span<const uint64_t> particleIdsB = localSimState_.particlesB.id;
	std::span<const uint64_t> particleIdsR = localSimState_.particlesR.id;

	if (includeIdChecksums && useBackendState && distParticleBackend_)
	{
		const Sync::FluidConstView backendParticlesF =
			distParticleBackend_->GetFluidParticleView();
		if (backendParticlesF.N_ == particleStateF_.N_owned + particleStateF_.N_halo)
		{
			particleIdsF = backendParticlesF.id;
		}
		const Sync::BoundaryConstView backendParticlesB =
			distParticleBackend_->GetBoundaryParticleView();
		if (backendParticlesB.N_ == particleStateB_.N_owned + particleStateB_.N_halo)
		{
			particleIdsB = backendParticlesB.id;
		}
		const Sync::RigidConstView backendParticlesR =
			distParticleBackend_->GetRigidParticleView();
		if (backendParticlesR.N_ == particleStateR_.N_owned + particleStateR_.N_halo)
		{
			particleIdsR = backendParticlesR.id;
		}
	}

	// rank-local owned particle counts and particle ID checksums, summed across all ranks
	std::vector<uint64_t> N_globalOwned
	{
		particleStateF_.N_owned,
		particleStateB_.N_owned,
		particleStateR_.N_owned
	};
	if (includeIdChecksums)
	{
		N_globalOwned.push_back(OwnedParticleIdChecksum(particleStateF_, particleIdsF));
		N_globalOwned.push_back(OwnedParticleIdChecksum(particleStateB_, particleIdsB));
		N_globalOwned.push_back(OwnedParticleIdChecksum(particleStateR_, particleIdsR));
	}
	mpiContext_.AllReduceSumUint64s(N_globalOwned);

	const bool countsValid =
		N_globalOwned[0] == N_expectedGlobalF_ &&
		N_globalOwned[1] == N_expectedGlobalB_ &&
		N_globalOwned[2] == N_expectedGlobalR_;
	const bool checksumsValid = !includeIdChecksums || (
		N_globalOwned[3] == expectedOwnedIdChecksumF_ &&
		N_globalOwned[4] == expectedOwnedIdChecksumB_ &&
		N_globalOwned[5] == expectedOwnedIdChecksumR_);

	if (!countsValid)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Invalid global owned particle counts "
			"(fluid={}/{}, boundary={}/{}, rigid={}/{}).",
			mpiContext_.Rank(), mpiContext_.Size(),
			N_globalOwned[0],
			N_expectedGlobalF_,
			N_globalOwned[1],
			N_expectedGlobalB_,
			N_globalOwned[2],
			N_expectedGlobalR_);
	}
	else if (!checksumsValid)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Global owned particle IDs are not owned by exactly one rank "
			"(fluid checksum={}/{}, boundary checksum={}/{}, rigid checksum={}/{}).",
			mpiContext_.Rank(), mpiContext_.Size(),
			N_globalOwned[3],
			expectedOwnedIdChecksumF_,
			N_globalOwned[4],
			expectedOwnedIdChecksumB_,
			N_globalOwned[5],
			expectedOwnedIdChecksumR_);
	}

	#if defined(_DEBUG)
	// expensive owner diagnosis runs only after every rank has observed the same
	// reduced count/checksum failure, scanning a bounded global-ID window at a time
	if (!countsValid || !checksumsValid)
	{
		const auto ReportOwnedIdConflict = [&](
			const DistParticleState& particleState,
			const std::span<const uint64_t> particleIds,
			const uint64_t N_global,
			const char* const particleTypeName) -> bool
		{
			std::optional<OwnedParticleConflict> conflict{};
			std::string diagnosticFailure{};
			if (!FindFirstOwnedParticleConflict(
				particleIds.first(std::min<uint64_t>(particleState.N_owned, particleIds.size())),
				N_global,
				mpiContext_,
				conflict,
				&diagnosticFailure))
			{
				SPDLOG_ERROR(
					"[rank {}/{}] Failed to diagnose global {} ownership: {}",
					mpiContext_.Rank(), mpiContext_.Size(),
					particleTypeName, diagnosticFailure);
				return false;
			}
			if (conflict)
			{
				SPDLOG_ERROR(
					"[rank {}/{}] Global {} particle {} has {} owner claims "
					"(expected exactly one).",
					mpiContext_.Rank(), mpiContext_.Size(),
					particleTypeName, conflict->id, conflict->ownerCount);
				return false;
			}
			return true;
		};

		if ((N_globalOwned[0] != N_expectedGlobalF_ ||
			(includeIdChecksums && N_globalOwned[3] != expectedOwnedIdChecksumF_)) &&
			!ReportOwnedIdConflict(
				particleStateF_, particleIdsF, N_expectedGlobalF_, "fluid"))
		{
			return false;
		}
		if ((N_globalOwned[1] != N_expectedGlobalB_ ||
			(includeIdChecksums && N_globalOwned[4] != expectedOwnedIdChecksumB_)) &&
			!ReportOwnedIdConflict(
				particleStateB_, particleIdsB, N_expectedGlobalB_, "boundary"))
		{
			return false;
		}
		if ((N_globalOwned[2] != N_expectedGlobalR_ ||
			(includeIdChecksums && N_globalOwned[5] != expectedOwnedIdChecksumR_)) &&
			!ReportOwnedIdConflict(
				particleStateR_, particleIdsR, N_expectedGlobalR_, "rigid"))
		{
			return false;
		}
	}
	#endif

	return countsValid && checksumsValid;
}

bool DistSimulationMgr::InitializeSimBackendFromState()
{
	bool localOk = true;

	try
	{
		// transfer rank-local SoA state into backend-specific data structures
		// (the rank-local state keeps its copy of the replicated rigid bodies)
		Sync::RigidBodies rigidBodies = localSimState_.rigidBodies;
		simBackend_->PullFromUniversalSimState(localSimState_, simParams_);
		localSimState_.rigidBodies = std::move(rigidBodies);

		if (simBackend_->GetNumFluidParticles() != particleStateF_.N_owned +
			particleStateF_.N_halo)
		{
			SPDLOG_ERROR("[rank {}/{}] Rank-local backend fluid count mismatch.",
				mpiContext_.Rank(), mpiContext_.Size());
			localOk = false;
		}

		if (simBackend_->GetNumBoundaryParticles() != particleStateB_.N_owned +
			particleStateB_.N_halo)
		{
			SPDLOG_ERROR("[rank {}/{}] Rank-local backend boundary count mismatch.",
				mpiContext_.Rank(), mpiContext_.Size());
			localOk = false;
		}

		if (simBackend_->GetNumRigidParticles() != particleStateR_.N_owned +
			particleStateR_.N_halo)
		{
			SPDLOG_ERROR("[rank {}/{}] Rank-local backend rigid count mismatch.",
				mpiContext_.Rank(), mpiContext_.Size());
			localOk = false;
		}

		// the backend routes against this domain decomp until the next repartition
		distParticleBackend_->SetDomainDecomp(*domainDecomp_, mpiContext_.Rank(), mpiContext_.Size());

		// configure compact [ owned ][ halo ] layout before any backend re-order
		if (localOk && !distParticleBackend_->ConfigureDistributedParticleLayout(
			particleStateF_.N_owned,
			particleStateB_.N_owned,
			particleStateR_.N_owned))
		{
			SPDLOG_ERROR(
				"[rank {}/{}] Failed to configure rank-local backend particle layout.",
				mpiContext_.Rank(), mpiContext_.Size());
			localOk = false;
		}
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR("[rank {}/{}] Failed to initialize rank-local backend: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		localOk = false;
	}

	return mpiContext_.AllTrue(localOk);
}

bool DistSimulationMgr::RunRankLocalBackendStartupCheck()
{
	bool localOk = true;

	try
	{
		// first backend smoke test on compact [ owned ][ halo ] layout
		simBackend_->ExecuteNeighborSearch(simParams_);

		localSimState_.rigidBodies.ensureRigidBodyIdsPresent();
		localSimState_.step = simStep_;
		localSimState_.time = simTime_;

		if (!ValidateRankLocalParticleMetadata()) { localOk = false; }
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR("[rank {}/{}] Failed rank-local backend startup check: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		localOk = false;
	}

	return mpiContext_.AllTrue(localOk);
}

bool DistSimulationMgr::RebuildFluidSolverSyncPlan()
{
	bool localOk = true;
	std::string failMsg{};

	try
	{
		if (!fluidSolverSyncMgr_.Rebuild(
			*distParticleBackend_,
			particleStateF_,
			*domainDecomp_,
			simParams_.kernelRadius,
			simParams_.distHaloMode,
			N_expectedGlobalF_,
			mpiContext_,
			&failMsg))
		{
			localOk = false;
		}
	}
	catch (const std::exception& ex)
	{
		mpiContext_.Abort(
			"Failed to rebuild distributed fluid solver synchronization: " +
			std::string(ex.what()));
	}
	catch (...)
	{
		mpiContext_.Abort(
			"Failed to rebuild distributed fluid solver synchronization: unknown error.");
	}

	if (!localOk)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to rebuild distributed fluid solver synchronization: {}",
			mpiContext_.Rank(), mpiContext_.Size(), failMsg);
	}
	return localOk;
}

bool DistSimulationMgr::WriteExportSnapshot(const Sim::SimParams& params)
{
	benchmarksTracker_->StartBench(Bench::BenchOp::Serialization);

	// validate the local layout on each rank before the backend enters the owner-to-halo exchange
	if (!ValidateExportFluidParticles(distParticleBackend_->GetFluidParticleView()))
	{
		benchmarksTracker_->StopBench(Bench::BenchOp::Serialization);
		return false;
	}

	bool writeOk = true;
	// reserve the export directory on the first snapshot of this session
	if (exportSnapshotDir_.empty() || exportSnapshotBaseDir_ != params.exportDir)
	{
		try
		{
			exportSnapshotBaseDir_ = params.exportDir;
			if (mpiContext_.IsRoot())
			{
				exportSnapshotDir_ = serializationMgr_.CreateExportDirectory(params.exportDir);
				loggingMgr_.CopyRunMetaToExportDir(exportSnapshotDir_);
				SPDLOG_INFO("Distributed snapshots: {}", exportSnapshotDir_);
			}
		}
		catch (const std::exception& ex)
		{
			SPDLOG_ERROR("Failed to prepare distributed snapshot directory or run metadata: {}", ex.what());
			writeOk = false;
		}
		if (!mpiContext_.AllTrue(writeOk))
		{
			benchmarksTracker_->StopBench(Bench::BenchOp::Serialization);
			return false;
		}
		mpiContext_.BroadcastString(exportSnapshotDir_, mpiContext_.RootRank());
		exportBoundaryWritten_ = false;
	}

	// pack owned particles on each rank
	// (failures inside the neighbor exchange abort every rank)
	auto& expSnap = exportSnapScratch_;
	try
	{
		MarkTrace(Trace::TraceStage::Dist_ExportSnapshotPack);
		distParticleBackend_->PackOwnedExportSnapshot(
			expSnap,
			params,
			!exportBoundaryWritten_,
			meshIdBeginB_,
			fluidSolverSyncMgr_);
	}
	catch (const std::exception& ex)
	{
		mpiContext_.Abort(
			"Failed to pack distributed snapshot: " + std::string(ex.what()));
	}
	catch (...)
	{
		mpiContext_.Abort(
			"Failed to pack distributed snapshot: unknown error.");
	}

	// tag every exported fluid particle with its owning rank
	if (mpiContext_.Rank() > std::numeric_limits<uint16_t>::max())
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Rank exceeds the uint16_t range of distributed snapshots.",
			mpiContext_.Rank(), mpiContext_.Size());
		writeOk = false;
	}
	else
	{
		expSnap.rankF.assign(expSnap.N_F, static_cast<uint16_t>(mpiContext_.Rank()));
	}
	if (!mpiContext_.AllTrue(writeOk))
	{
		benchmarksTracker_->StopBench(Bench::BenchOp::Serialization);
		return false;
	}

	MarkTrace(Trace::TraceStage::Dist_ExportSnapshotSerialization);
	std::vector<uint64_t> rankCounts;
	if (!SaveDistributedExportSnapshot(
		expSnap,
		serializationMgr_,
		exportSnapshotDir_,
		!exportBoundaryWritten_,
		mpiContext_,
		rankCounts))
	{
		benchmarksTracker_->StopBench(Bench::BenchOp::Serialization);
		return false;
	}

	if (mpiContext_.IsRoot())
	{
		try
		{
			serializationMgr_.SaveDistributedExportSnapshotXdmfViews(
				simStep_, simTime_, rankCounts, exportSnapshotDir_);
		}
		catch (const std::exception& ex)
		{
			SPDLOG_ERROR("Failed to publish distributed snapshot views: {}", ex.what());
			writeOk = false;
		}
	}

	benchmarksTracker_->StopBench(Bench::BenchOp::Serialization);

	if (!mpiContext_.AllTrue(writeOk)) { return false; }
	if (!exportBoundaryWritten_)
	{
		// boundary output keeps its initial partition after load balancing
		exportBoundaryWritten_ = true;
		std::vector<uint8_t>().swap(expSnap.isMeshB);
		expSnap.N_B = 0;
		std::vector<float>().swap(expSnap.xPosB);
		std::vector<float>().swap(expSnap.yPosB);
		std::vector<float>().swap(expSnap.zPosB);
		std::vector<float>().swap(expSnap.volB);
	}

	return true;
}

bool DistSimulationMgr::WriteFinalState(
	const Sim::SimParams& params,
	const bool enabled)
{
	bool writeOk = !enabled || MaterializeRankLocalState(true);

	// final-state output is the last backend consumer, even on failure
	simBackend_.reset();
	distParticleBackend_ = nullptr;
	if (enabled && writeOk) { writeOk = SaveCheckpoint(params); }
	localSimState_ = {};
	return writeOk;
}

bool DistSimulationMgr::ValidateExportFluidParticles(
	const Sync::FluidConstView& particlesF) const
{
	bool localOk = true;

	if (!particleStateF_.IsValidLocalParticleLayout(particlesF.N_))
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Invalid fluid particle layout "
			"during distributed surface export.",
			mpiContext_.Rank(), mpiContext_.Size());
		localOk = false;
	}

	if (localOk)
	{
		for (uint32_t localIdx = 0; localIdx < particlesF.N_; localIdx++)
		{
			if (localIdx >= particlesF.id.size() ||
				particlesF.id[localIdx] >= N_expectedGlobalF_)
			{
				SPDLOG_ERROR(
					"[rank {}/{}] Invalid fluid particle ID "
					"during distributed surface export (localIdx={}).",
					mpiContext_.Rank(), mpiContext_.Size(), localIdx);
				localOk = false;
				break;
			}
		}
	}

	return mpiContext_.AllTrue(localOk);
}

void DistSimulationMgr::BeginRunLogging(const Sim::SimParams& params)
{
	// start a fresh export session for this run
	exportSnapshotDir_.clear();

	// the root rank reserves the run directory shared by all ranks
	uint64_t runIdx = mpiContext_.IsRoot() ? loggingMgr_.ReserveNextRunIdx() : 0;
	mpiContext_.BroadcastUint64(runIdx, mpiContext_.RootRank());
	if (runIdx == 0)
	{
		SPDLOG_ERROR("[rank {}/{}] Failed to reserve a run log directory.",
			mpiContext_.Rank(), mpiContext_.Size());
		EndRunLogging();
		return;
	}

	loggingMgr_.BeginRun(configProfile_, paramsFile_, scenariosFile_, params,
		simParamsMgr_.CliOverrides(), sceneOverrides_, mpiContext_.IsRoot(), runIdx);
	traceRecorder_.BeginRun(loggingMgr_.GetRunDir(), mpiContext_.Rank());
}

void DistSimulationMgr::MarkTrace(const Trace::TraceStage stage)
{
	if (!traceRecorder_.IsActive()) { return; }

	benchmarksTracker_->PauseActiveTimers();

	try
	{
		traceRecorder_.Mark(stage);
	}
	catch (...)
	{
		benchmarksTracker_->ResumeActiveTimers();
		throw;
	}

	benchmarksTracker_->ResumeActiveTimers();
}

void DistSimulationMgr::EndRunLogging()
{
	traceRecorder_.EndRun();
	loggingMgr_.EndRun();
}

void DistSimulationMgr::AppendInitialMemoryMetricsLog() const
{
	if (!loggingMgr_.IsActive()) { return; }

	Mem::MemRecordStep record{};
	record.simStep = simStep_;
	record.simTime = simTime_;

	simBackend_->FillMemoryRecord(record);
	FillDistributedMemoryRecord(record);
	memoryTracker_->SampleProcessMemory();
	record.process = memoryTracker_->GetCurrentRecord().process;
	record.device = memoryTracker_->GetCurrentRecord().device;
	loggingMgr_.AppendMemoryRecord(record);
}

void DistSimulationMgr::AppendLatestMemoryMetricsLog() const
{
	if (!loggingMgr_.IsActive()) { return; }

	loggingMgr_.AppendMemoryRecord(memoryTracker_->GetCurrentRecord());
}

void DistSimulationMgr::AppendLatestBenchmarkMetricsLog() const
{
	if (!loggingMgr_.IsActive()) { return; }

	loggingMgr_.AppendBenchmarkRecord(benchmarksTracker_->GetCurrentRecord());
}

void DistSimulationMgr::AppendLatestDistParticleMetricsLog() const
{
	if (!loggingMgr_.IsActive()) { return; }

	Export::DistParticleRecordStep record{};
	record.simStep = simStep_;
	record.simTime = simTime_;

	record.N_ownedF = particleStateF_.N_owned;
	record.N_outerF = particleStateF_.N_outer;
	record.N_haloF = particleStateF_.N_halo;
	record.N_ownedB = particleStateB_.N_owned;
	record.N_haloB = particleStateB_.N_halo;
	record.N_ownedR = particleStateR_.N_owned;
	record.N_haloR = particleStateR_.N_halo;

	const ParticleRedistributionStats& redistributionStats =
		particleRedistributionMgr_.GetStats();
	record.N_sentMigratedF = redistributionStats.N_sentOwnedF;
	record.N_recvMigratedF = redistributionStats.N_recvOwnedF;
	record.N_sentMigratedB = redistributionStats.N_sentOwnedB;
	record.N_recvMigratedB = redistributionStats.N_recvOwnedB;
	record.N_sentMigratedR = redistributionStats.N_sentOwnedR;
	record.N_recvMigratedR = redistributionStats.N_recvOwnedR;
	record.N_sentHaloF = redistributionStats.N_sentHaloF;
	record.N_recvHaloF = redistributionStats.N_recvHaloF;
	record.N_sentHaloB = redistributionStats.N_sentHaloB;
	record.N_recvHaloB = redistributionStats.N_recvHaloB;
	record.N_sentHaloR = redistributionStats.N_sentHaloR;
	record.N_recvHaloR = redistributionStats.N_recvHaloR;

	loggingMgr_.AppendDistParticleRecord(record);
}

void DistSimulationMgr::AppendLatestStatisticsMetricsLog(const Sim::SimParams& params) const
{
	if (!loggingMgr_.IsActive()) { return; }

	loggingMgr_.AppendStatisticsRecord(statisticsTracker_->GetCurrentRecord(), params);
}

void DistSimulationMgr::FillDistributedMemoryRecord(
	Mem::MemRecordStep& record) const
{
	Mem::Set(record, Mem::MemSpace::RAM, Mem::MemBucket::Dist_LocalState,
		GetParticleMemoryUsage(localSimState_));
	Mem::MemUsage exchangeBufferUsage =
		Mem::Get(record, Mem::MemSpace::RAM, Mem::MemBucket::Dist_ExchangeBuffers);
	Mem::Add(exchangeBufferUsage, fluidSolverSyncMgr_.GetExchangeBufferMemoryUsage());
	Mem::Set(record, Mem::MemSpace::RAM, Mem::MemBucket::Dist_ExchangeBuffers, exchangeBufferUsage);

	Mem::MemUsage miscUsage{};
	Mem::Add(miscUsage, particleRedistributionMgr_.GetScratchMemoryUsage());
	Mem::Add(miscUsage, fluidSolverSyncMgr_.GetPlanMemoryUsage());
	Mem::Add(miscUsage, loadBalanceMgr_.GetScratchMemoryUsage());
	Mem::Add(miscUsage, MemoryUsageOfRigidBodyForceTorque(rigidBodyForceTorque_));
	Mem::Add(miscUsage, MemoryUsageOfRigidBodySyncBuffers(rigidBodySyncBuffers_));
	Mem::Add(miscUsage, MemoryUsageOfStatisticsPartial(statisticsPartialScratch_));
	Mem::Add(miscUsage, MemoryUsageOfExportSnapshot(exportSnapScratch_));
	Mem::Set(record, Mem::MemSpace::RAM, Mem::MemBucket::Dist_Misc, miscUsage);
}

bool DistSimulationMgr::FillDistributedStatisticsRecord(
	const Sim::SimParams& params) const
{
	bool localOk = true;

	auto& partial = statisticsPartialScratch_;
	if (!distParticleBackend_->FillStatisticsPartial(partial, params))
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to fill rank-local distributed statistics partial.",
			mpiContext_.Rank(), mpiContext_.Size());
		localOk = false;
	}
	if (!mpiContext_.AllTrue(localOk)) { return false; }

	partial.N_B = particleStateB_.N_owned;
	FinalizeDistributedStatisticsRecord(
		statisticsTracker_->GetCurrentRecord(),
		partial,
		params,
		mpiContext_);

	statisticsTracker_->EndStep(simStep_, simTime_);
	return true;
}

void DistSimulationMgr::FinalizeBenchMemMeasurements() const
{
	// record memory usage, archive data and update aggregates
	simBackend_->FillMemoryRecord(memoryTracker_->GetCurrentRecord());
	FillDistributedMemoryRecord(memoryTracker_->GetCurrentRecord());
	memoryTracker_->EndStep(simStep_, simTime_);

	// ending point of total benchmark, archive data and update aggregates
	benchmarksTracker_->StopBench(Bench::BenchOp::Total);
	benchmarksTracker_->EndStep(simStep_, simTime_);
}

DistRankStepReport DistSimulationMgr::BuildRankStepReport(
	const Sim::SimParams& params,
	const bool exportedStep) const
{
	DistRankStepReport report{};
	report.rank = mpiContext_.Rank();
	report.step = simStep_;
	report.maxSteps = params.maxSteps;

	report.N_ownedF = particleStateF_.N_owned;
	report.N_outerF = particleStateF_.N_outer;
	report.N_haloF = particleStateF_.N_halo;
	report.N_ownedB = particleStateB_.N_owned;
	report.N_haloB = particleStateB_.N_halo;
	report.N_ownedR = particleStateR_.N_owned;
	report.N_haloR = particleStateR_.N_halo;

	const ParticleRedistributionStats& redistributionStats =
		particleRedistributionMgr_.GetStats();
	report.N_sentMigratedF = redistributionStats.N_sentOwnedF;
	report.N_recvMigratedF = redistributionStats.N_recvOwnedF;
	report.N_sentHaloF = redistributionStats.N_sentHaloF;
	report.N_recvHaloF = redistributionStats.N_recvHaloF;
	report.N_sentMigratedB = redistributionStats.N_sentOwnedB;
	report.N_recvMigratedB = redistributionStats.N_recvOwnedB;
	report.N_sentHaloB = redistributionStats.N_sentHaloB;
	report.N_recvHaloB = redistributionStats.N_recvHaloB;
	report.N_sentMigratedR = redistributionStats.N_sentOwnedR;
	report.N_recvMigratedR = redistributionStats.N_recvOwnedR;
	report.N_sentHaloR = redistributionStats.N_sentHaloR;
	report.N_recvHaloR = redistributionStats.N_recvHaloR;

	report.totalStepLatestNs =
		benchmarksTracker_->GetBench_Latest(Bench::BenchOp::Total);
	report.totalStepAvgNs =
		benchmarksTracker_->GetBench_Avg_OverAll(Bench::BenchOp::Total);

	const Mem::MemSpace memSpace = PrimaryMemSpace(params.backendType);
	const Mem::MemUsage latest = SumMemoryUsage(memoryTracker_->GetCurrentRecord(), memSpace);
	const Mem::MemUsage max = SumMaxMemoryUsage(*memoryTracker_, memSpace);
	const Mem::MemUsage backendMax = SumBackendMaxMemoryUsage(*memoryTracker_, memSpace);

	report.N_latestMemUsedBytes = latest.N_usedBytes;
	report.N_latestMemAllocBytes = latest.N_allocBytes;
	report.N_maxMemUsedBytes = max.N_usedBytes;
	report.N_maxMemAllocBytes = max.N_allocBytes;

	report.N_maxBackendMemAllocBytes = backendMax.N_allocBytes;
	report.N_maxDistLocalStateMemAllocBytes =
		memoryTracker_->GetMem_Max_Alloc(
			Mem::MemSpace::RAM, Mem::MemBucket::Dist_LocalState);
	report.N_maxDistExchangeBuffersMemAllocBytes =
		memoryTracker_->GetMem_Max_Alloc(
			Mem::MemSpace::RAM, Mem::MemBucket::Dist_ExchangeBuffers);
	report.N_maxDistMiscMemAllocBytes =
		memoryTracker_->GetMem_Max_Alloc(
			Mem::MemSpace::RAM, Mem::MemBucket::Dist_Misc);
	report.N_maxTotalTrackedMemAllocBytes =
		report.N_maxBackendMemAllocBytes +
		report.N_maxDistLocalStateMemAllocBytes +
		report.N_maxDistExchangeBuffersMemAllocBytes +
		report.N_maxDistMiscMemAllocBytes;

	report.exportedStep = exportedStep ? 1 : 0;
	report.N_processResidentBytes =
		memoryTracker_->GetCurrentRecord().process.N_residentBytes;
	report.N_processPeakResidentBytes =
		memoryTracker_->GetCurrentRecord().process.N_peakResidentBytes;
	return report;
}

DistRankBenchReport DistSimulationMgr::BuildRankBenchReport() const
{
	DistRankBenchReport report{};
	report.rank = mpiContext_.Rank();
	report.step = simStep_;

	for (uint8_t i = 0; i < Bench::GetIdx(Bench::BenchOp::Count); i++)
	{
		const auto op = static_cast<Bench::BenchOp>(i);
		report.latestNs[i] = benchmarksTracker_->GetBench_Latest(op);
		report.avgNs[i] = benchmarksTracker_->GetBench_Avg_OverAll(op);
	}

	return report;
}

void DistSimulationMgr::DisplayMemoryUsageStats(
	const Sim::SimParams& params,
	const bool force) const
{
	if (!force && simStep_ != 1) { return; }

	DistDiagnosticsMgr::PrintMemorySummary(
		mpiContext_, params, BuildRankStepReport(params, false));
}

void DistSimulationMgr::DisplayDistributedProgress(
	const Sim::SimParams& params,
	const bool exportedStep) const
{
	if (simStep_ == 0) { return; }

	DistDiagnosticsMgr::PrintLatestPerformanceSummaryAndProgress(
		mpiContext_, params, curBenchOps_,
		BuildRankStepReport(params, exportedStep),
		BuildRankBenchReport());
}

void DistSimulationMgr::LogSlabSplitAxis()
{
	if (simParams_.domainDecompMethod != Base::DomainDecompMethod::AABB_Slabs || !mpiContext_.IsRoot()) { return; }

	DomainDecompLookupData data{};
	domainDecomp_->FillLookupData(data);
	if (data.splitAxis == loggedSlabSplitAxis_) { return; }

	constexpr const char* axisNames[] = { "X", "Y", "Z" };
	SPDLOG_INFO("Slab domain decomp splits along the {} axis.", axisNames[data.splitAxis]);
	loggedSlabSplitAxis_ = data.splitAxis;
}

bool DistSimulationMgr::UpdateLoadBalancing()
{
	if (!loadBalanceMgr_.Enabled()) { return true; }

	// (measurements are one step old, since the record is finalized after load balancing)
	const uint64_t backendStepNs = benchmarksTracker_->GetBench_Latest(Bench::BenchOp::Dist_RankBackendStep);
	const uint64_t haloFieldExchangeNs = benchmarksTracker_->GetBench_Latest(Bench::BenchOp::Dist_HaloFieldExchange);
	const uint64_t redistributionNs = benchmarksTracker_->GetBench_Latest(Bench::BenchOp::Dist_ParticleRedistribution);

	// the neighbor counts of the last neighbor search
	OwnedNeighborCountSums ownedNbrCounts{};
	try
	{
		distParticleBackend_->SumOwnedNeighborCounts(
			loadBalanceMgr_.Weights(), particleStateF_.N_owned, particleStateR_.N_owned, ownedNbrCounts);
	}
	catch (const std::exception& ex)
	{
		mpiContext_.Abort(
			"Failed to sum owned neighbor counts: " + std::string(ex.what()));
	}
	catch (...)
	{
		mpiContext_.Abort("Failed to sum owned neighbor counts: unknown error.");
	}
	const RankLoadSample localSample
	{
		.step = simStep_,
		.N_ownedF = particleStateF_.N_owned,
		.N_ownedB = particleStateB_.N_owned,
		.N_ownedR = particleStateR_.N_owned,
		.N_haloF = particleStateF_.N_halo,
		.N_haloB = particleStateB_.N_halo,
		.N_haloR = particleStateR_.N_halo,
		.ownedNbrCounts = ownedNbrCounts,
		.computeTimeNs = backendStepNs > haloFieldExchangeNs ? backendStepNs - haloFieldExchangeNs : 0,
		.redistributionTimeNs = redistributionNs
	};
	std::string failMsg{};
	bool ok = true;

	// the pending probe sample gets the compute time outside its timed runs, then every rank's sample feeds the fit
	if (loadProbeSamplePending_)
	{
		LoadProbeRankSample& probeSample = pendingLoadProbeSample_;
		uint64_t timedNs = probeSample.rigidNs;
		for (const LoadProbeSegmentSample& segment : probeSample.segments) { timedNs += segment.stepNs + segment.solverNs + segment.queryNs; }
		probeSample.remainderNs = localSample.computeTimeNs > timedNs ? localSample.computeTimeNs - timedNs : 0;
		ok = loadBalanceMgr_.UpdateFitWeights(probeSample, mpiContext_, &failMsg);
		loadProbeSamplePending_ = false;
	}

	// a probe step keeps its segment samples plus the counts of its own neighbor search
	if (ok && loadProbeStepRequested_)
	{
		const LoadProbeSamples& probeSamples = distParticleBackend_->GetLoadProbeSamples();
		ParticleTypeWeights everyList{};
		everyList.weightFF = everyList.weightFB = everyList.weightFR = 1;
		everyList.weightRF = everyList.weightRB = everyList.weightRR = 1;
		OwnedNeighborCountSums probeNbrCounts{};
		distParticleBackend_->SumOwnedNeighborCounts(everyList, particleStateF_.N_owned, particleStateR_.N_owned, probeNbrCounts);
		pendingLoadProbeSample_ = LoadProbeRankSample
		{
			.segments = probeSamples.segments,
			.N_ownedF = particleStateF_.N_owned,
			.N_nbrsFF = probeNbrCounts.N_nbrsFF,
			.N_nbrsFB = probeNbrCounts.N_nbrsFB,
			.N_nbrsFR = probeNbrCounts.N_nbrsFR,
			.N_ownedB = particleStateB_.N_owned,
			.N_ownedR = particleStateR_.N_owned,
			.N_nbrsRF = probeNbrCounts.N_nbrsRF,
			.N_nbrsRB = probeNbrCounts.N_nbrsRB,
			.N_nbrsRR = probeNbrCounts.N_nbrsRR,
			.N_haloF = particleStateF_.N_halo,
			.rigidNs = probeSamples.rigidNs,
			.N_solverIters = probeSamples.N_solverIters,
			.valid = probeSamples.valid ? 1u : 0u
		};
		loadProbeSamplePending_ = true;
	}
	loadProbeStepRequested_ = loadBalanceMgr_.ProbeNextStep();
	distParticleBackend_->SetLoadProbeStep(loadProbeStepRequested_);

	bool shouldRebalance = false;
	if (ok)
	{
		ok = loadBalanceMgr_.EvaluateRebalanceTrigger(
			localSample,
			mpiContext_,
			shouldRebalance,
			&failMsg);
	}

	// the backend bins its owned particle positions only when the domain gets repartitioned
	if (ok && shouldRebalance)
	{
		ok = loadBalanceMgr_.Rebalance(
			*distParticleBackend_,
			particleStateF_.N_owned, particleStateB_.N_owned, particleStateR_.N_owned,
			*domainDecomp_,
			mpiContext_,
			&failMsg);
		if (ok)
		{
			boundaryRedistributionRequired_ = true;
			LogSlabSplitAxis();
		}
	}
	if (!ok)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to update distributed load balancing: {}",
			mpiContext_.Rank(), mpiContext_.Size(),
			failMsg.empty() ? "Another rank reported an error." : failMsg);
	}
	return ok;
}

bool DistSimulationMgr::ExecuteDistributedStep(const Sim::SimParams& params)
{
	// results of [ rank-reduced ] helpers are returned directly, because every rank already
	// agrees on them, while rank-local results are reduced before the next collective runs
	bool localOk = true;

	try
	{
		MarkTrace(Trace::TraceStage::Dist_ParticleRedistribution);
		benchmarksTracker_->StartBench(Bench::BenchOp::Dist_ParticleRedistribution);
		const bool redistributionOk = RedistributeRankLocalParticles(params);
		benchmarksTracker_->StopBench(Bench::BenchOp::Dist_ParticleRedistribution);
		if (!redistributionOk) { return false; }

		MarkTrace(Trace::TraceStage::Dist_GlobalCountValidation);
		benchmarksTracker_->StartBench(Bench::BenchOp::Dist_Misc);
		const bool globalCountsOk = ValidateGlobalOwnedParticleCounts(
			true, ValidateOwnedParticleIdsEveryStep);
		benchmarksTracker_->StopBench(Bench::BenchOp::Dist_Misc);
		if (!globalCountsOk) { return false; }

		MarkTrace(Trace::TraceStage::Dist_RankParticlePreparation);
		if (!PrepareRankLocalBackendStep()) { return false; }

		MarkTrace(Trace::TraceStage::Dist_RankBackendStep);
		benchmarksTracker_->StartBench(Bench::BenchOp::Dist_RankBackendStep);
		try
		{
			simBackend_->ExecuteFullSimStep(params);
		}
		catch (const std::exception& ex)
		{
			mpiContext_.Abort(
				"Failed rank-local backend solver step: " + std::string(ex.what()));
		}
		catch (...)
		{
			mpiContext_.Abort(
				"Failed rank-local backend solver step: unknown error.");
		}
		benchmarksTracker_->StopBench(Bench::BenchOp::Dist_RankBackendStep);
		MarkTrace(Trace::TraceStage::Dist_RankBackendStepComplete);

		benchmarksTracker_->StartBench(Bench::BenchOp::Dist_Misc);
		const bool finishOk = FinishRankLocalBackendStep(params, localOk);
		benchmarksTracker_->StopBench(Bench::BenchOp::Dist_Misc);
		if (!finishOk) { return false; }

		MarkTrace(Trace::TraceStage::Dist_ParticleMetadataValidation);
		benchmarksTracker_->StartBench(Bench::BenchOp::Dist_Misc);
		if (!ValidateRankLocalParticleMetadata()) { localOk = false; }
		benchmarksTracker_->StopBench(Bench::BenchOp::Dist_Misc);
	}
	catch (const std::exception& ex)
	{
		mpiContext_.Abort(
			"Failed distributed step: " + std::string(ex.what()));
	}
	catch (...)
	{
		mpiContext_.Abort("Failed distributed step: unknown error.");
	}

	return mpiContext_.AllTrue(localOk);
}

bool DistSimulationMgr::RedistributeRankLocalParticles(
	const Sim::SimParams& params)
{
	bool localOk = true;

	try
	{
		std::string failMsg{};
		const bool redistributeParticlesB = boundaryRedistributionRequired_;
		if (!particleRedistributionMgr_.RedistributeParticles(
			*distParticleBackend_,
			particleStateF_,
			particleStateB_,
			particleStateR_,
			localSimState_.rigidBodies,
			mpiContext_,
			params,
			redistributeParticlesB,
			N_expectedGlobalF_,
			N_expectedGlobalB_,
			N_expectedGlobalR_,
			&failMsg))
		{
			SPDLOG_ERROR(
				"[rank {}/{}] Failed to redistribute particles: {}",
				mpiContext_.Rank(), mpiContext_.Size(), failMsg);
			localOk = false;
		}
		else if (redistributeParticlesB)
		{
			boundaryRedistributionRequired_ = false;
		}
	}
	catch (const std::exception& ex)
	{
		mpiContext_.Abort(
			"Failed to redistribute particles: " + std::string(ex.what()));
	}
	catch (...)
	{
		mpiContext_.Abort("Failed to redistribute particles: unknown error.");
	}

	return localOk;
}

bool DistSimulationMgr::MaterializeRankLocalState(const bool backendWillBeRetired)
{
	bool localOk = true;

	try
	{
		Sync::UniversalSimState backendSimState{};
		simBackend_->PushToUniversalSimState(backendSimState, backendWillBeRetired);
		localSimState_ = std::move(backendSimState);
		localSimState_.step = simStep_;
		localSimState_.time = simTime_;
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to materialize rank-local state: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		localOk = false;
	}

	return mpiContext_.AllTrue(localOk);
}

bool DistSimulationMgr::PrepareRankLocalBackendStep()
{
	benchmarksTracker_->StartBench(Bench::BenchOp::Dist_PlanRebuild);

	bool localOk = true;

	try
	{
		MarkTrace(Trace::TraceStage::Dist_FluidSyncPlanRebuild);
		if (!RebuildFluidSolverSyncPlan()) { localOk = false; }

		bool configured = false;
		if (localOk)
		{
			MarkTrace(Trace::TraceStage::Dist_BackendConfiguration);
			configured = distParticleBackend_->ConfigureDistributedStep(
				fluidSolverSyncMgr_);
		}
		if (localOk && !configured)
		{
			SPDLOG_ERROR(
				"[rank {}/{}] Failed to configure rank-local distributed backend step.",
				mpiContext_.Rank(), mpiContext_.Size());
			localOk = false;
		}
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to configure rank-local distributed backend step: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		localOk = false;
	}
	benchmarksTracker_->StopBench(Bench::BenchOp::Dist_PlanRebuild);

	return mpiContext_.AllTrue(localOk);
}

bool DistSimulationMgr::FinishRankLocalBackendStep(
	const Sim::SimParams& params,
	bool& localOk)
{
	MarkTrace(Trace::TraceStage::Dist_RigidBodySynchronization);

	// derived from the replicated global topology, so every rank agrees on whether the
	// rigid body collectives below run at all
	const bool hasRigidBodies =
		N_expectedGlobalR_ > 0 ||
		localSimState_.rigidBodies.N_ > 0;
	if (!hasRigidBodies) { return true; }

	bool forceTorqueOk = true;

	MarkTrace(Trace::TraceStage::Dist_RigidForceCollection);
	try
	{
		if (!distParticleBackend_->GetRigidBodyForceTorque(rigidBodyForceTorque_))
		{
			SPDLOG_ERROR(
				"[rank {}/{}] Failed to read rank-local rigid body force and torque.",
				mpiContext_.Rank(), mpiContext_.Size());
			forceTorqueOk = false;
		}
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to read rank-local rigid body force and torque: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		forceTorqueOk = false;
	}

	// the sum carries the failure flags of all ranks
	MarkTrace(Trace::TraceStage::Dist_RigidForceReduction);
	if (!SumRigidBodyForceTorqueAcrossRanks(
		rigidBodyForceTorque_,
		rigidBodySyncBuffers_,
		mpiContext_,
		forceTorqueOk))
	{
		return false;
	}

	if (mpiContext_.IsRoot())
	{
		AddRigidBodyGravity(
			rigidBodyForceTorque_,
			localSimState_.rigidBodies,
			params.gravity,
			params.timeStep);
	}

	bool rootOk = true;
	try
	{
		MarkTrace(Trace::TraceStage::Dist_RigidForceIntegration);
		if (mpiContext_.IsRoot() &&
			!distParticleBackend_->ApplyRigidBodyForceTorque(
				rigidBodyForceTorque_,
				params.timeStep))
		{
			SPDLOG_ERROR(
				"[rank {}/{}] Failed to apply synchronized rigid body force and torque.",
				mpiContext_.Rank(), mpiContext_.Size());
			rootOk = false;
		}
	}
	catch (const std::exception& ex)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Failed to apply synchronized rigid body force and torque: {}",
			mpiContext_.Rank(), mpiContext_.Size(), ex.what());
		rootOk = false;
	}

	try
	{
		MarkTrace(Trace::TraceStage::Dist_RigidStateBroadcast);
		if (mpiContext_.IsRoot() && rootOk)
		{
			distParticleBackend_->CopyRigidBodyStateTo(
				localSimState_.rigidBodies);
		}

		// the broadcast carries the root failure flag
		if (!BroadcastRigidBodyState(
			localSimState_.rigidBodies,
			rigidBodySyncBuffers_,
			mpiContext_,
			rootOk))
		{
			return false;
		}
		if (!distParticleBackend_->ApplyRigidBodyStateFrom(
			localSimState_.rigidBodies))
		{
			SPDLOG_ERROR(
				"[rank {}/{}] Backend rejected synchronized rigid body state.",
				mpiContext_.Rank(), mpiContext_.Size());
			localOk = false;
		}
	}
	catch (const std::exception& ex)
	{
		mpiContext_.Abort(
			"Failed to synchronize rigid body state: " + std::string(ex.what()));
	}
	catch (...)
	{
		mpiContext_.Abort(
			"Failed to synchronize rigid body state: unknown error.");
	}

	// a rank that rejected the state fails with the step result
	return true;
}

bool DistSimulationMgr::ValidateRankLocalParticleMetadata() const
{
	std::string fluidFailMsg{};
	std::string boundaryFailMsg{};
	std::string rigidFailMsg{};

	#if defined(_DEBUG)
	const Sync::FluidConstView particlesF =
		distParticleBackend_->GetFluidParticleView();
	const Sync::BoundaryConstView particlesB =
		distParticleBackend_->GetBoundaryParticleView();
	const Sync::RigidConstView particlesR =
		distParticleBackend_->GetRigidParticleView();

	const bool fluidMetadataValid =
		particleStateF_.IsValidLocalParticleState(
			particlesF.id,
			N_expectedGlobalF_,
			&fluidFailMsg);
	const bool boundaryMetadataValid =
		particleStateB_.IsValidLocalParticleState(
			particlesB.id,
			N_expectedGlobalB_,
			&boundaryFailMsg);
	const bool rigidMetadataValid =
		particleStateR_.IsValidLocalParticleState(
			particlesR.id,
			N_expectedGlobalR_,
			&rigidFailMsg);
	#else
	// release builds check only the layout counts, which need no particle views
	const bool fluidMetadataValid =
		particleStateF_.IsValidLocalParticleLayout(
			simBackend_->GetNumFluidParticles(),
			&fluidFailMsg);
	const bool boundaryMetadataValid =
		particleStateB_.IsValidLocalParticleLayout(
			simBackend_->GetNumBoundaryParticles(),
			&boundaryFailMsg);
	const bool rigidMetadataValid =
		particleStateR_.IsValidLocalParticleLayout(
			simBackend_->GetNumRigidParticles(),
			&rigidFailMsg);
	#endif

	if (!fluidMetadataValid || !boundaryMetadataValid || !rigidMetadataValid)
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Invalid rank-local particle metadata "
			"(fluid={}, boundary={}, rigid={}).",
			mpiContext_.Rank(), mpiContext_.Size(),
			fluidMetadataValid ? "valid" : fluidFailMsg,
			boundaryMetadataValid ? "valid" : boundaryFailMsg,
			rigidMetadataValid ? "valid" : rigidFailMsg);
		return false;
	}

	#if defined(_DEBUG)
	if (!ValidateLocalRigidParticleAttachments(
		particlesR, localSimState_.rigidBodies, &rigidFailMsg))
	{
		SPDLOG_ERROR(
			"[rank {}/{}] Invalid rank-local rigid particle attachments: {}",
			mpiContext_.Rank(), mpiContext_.Size(), rigidFailMsg);
		return false;
	}
	#endif

	return true;
}

bool DistSimulationMgr::TryReadProfileJson(
	const std::string& profile,
	std::string& jsonText)
{
	const std::filesystem::path paramsPath =
		std::filesystem::path(TSP_CONFIG_DIR) / Base::ParamsPathForProfile(profile);

	std::ifstream file(paramsPath, std::ios::in | std::ios::binary);
	if (!file) { return false; }

	jsonText.assign(
		std::istreambuf_iterator<char>(file),
		std::istreambuf_iterator<char>());
	return true;
}
