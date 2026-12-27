// backend_sim.h
#pragma once

// external
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

// internal
#include "source/base/enum_hub.h"
#include "source/base/host_device.h"
#include "source/eval/bench/benchmarks.h"
#include "source/eval/memory/memory.h"
#include "source/eval/stats/statistics.h"
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/sync/snapshots.h"
#include "source/simulation/sync/state_sim.h"



#ifdef TURBOSPHARTICLES_WITH_CUDA
namespace Sync
{
	class VisualFrameMailboxCUDA;

	enum class VisualPackResultCUDA : uint8_t
	{
		Unsupported,
		Skipped,
		Published,
	};

} // namespace Sync
#endif

namespace Dist
{
	class IDomainDecomp;
	struct FluidSolverSyncListInput;
	struct FluidSolverSyncListOutput;
	struct DomainDecompProfileBinning;
	struct DomainDecompRepartitionProfile;
	struct OrbLevelProfileQuery;
	struct ParticleTypeWeights;
	struct OwnedNeighborCountSums;

} // namespace Dist

namespace Sim
{
	// body-level force and torque accumulated during one backend step used for distributed execution
	// (accumulated by each rank, summed up and integrated at root, then broadcast back to each rank)
	struct RigidBodyForceTorque
	{
		std::vector<float> xForce;
		std::vector<float> yForce;
		std::vector<float> zForce;
		std::vector<float> xTorque;
		std::vector<float> yTorque;
		std::vector<float> zTorque;

		void Resize(const uint32_t N)
		{
			xForce.resize(N);
			yForce.resize(N);
			zForce.resize(N);
			xTorque.resize(N);
			yTorque.resize(N);
			zTorque.resize(N);
		}
	};

	struct PressureSolveErrorSums
	{
		double raw = 0.0;
		double pos = 0.0;
		double abs = 0.0;
	};

	enum class FluidSolverSyncPhase : uint8_t
	{
		Density,
		PredictedVelocity,
		InitialPressure,
		PressureAcceleration,
		Pressure,
		PressureErrorReduction,
		ExportSurfaceFlags,
	};

	// optional owner-to-halo synchronization used by distributed fluid solvers
	class I_DistributedFluidSolverSync
	{
	public:

		virtual ~I_DistributedFluidSolverSync() = default;

		// split owner-to-halo exchange of per-particle payloads packed in the order of the index lists
		// (payloads stay untouched until the exchange ends, and may be device memory under CUDA-aware MPI)
		virtual void BeginFluidHaloExchange(
			std::span<const std::byte> sendPayload,
			std::span<std::byte> recvPayload,
			Base::DistHaloMode haloExtent,
			FluidSolverSyncPhase phase) = 0;
		virtual void EndFluidHaloExchange() = 0;

		// advances the pending exchange without waiting for it, returns whether it is complete
		virtual bool ProgressFluidHaloExchange() = 0;

		virtual PressureSolveErrorSums GlobalizePressureSolveErrorSums(
			const PressureSolveErrorSums& localSums) const = 0;
		virtual uint64_t GetGlobalFluidParticleCount() const = 0;
	};

	// squared cosine of the 45 degree half-angle of the export surface scan cone
	inline constexpr float SurfaceScanConeCosSqu = 0.5f;
	// reach of the export surface widening around near-surface particles, relative to the fluid particle size
	inline constexpr float SurfaceWideningRadiusRatio = 1.5f;

	// shared export surface criteria, so every backend classifies fluid particles identically
	// (scan cone around the cover vector of Barecasco et al. 2013, nbrIdxFF(k) returns the k-th fluid neighbor)
	template <typename NbrIdxFn>
	TSP_HOST_DEVICE inline bool IsNearSurfaceFluidParticle(
		const uint32_t i,
		const uint32_t N_nbrsFF,
		const uint32_t nbrCountFB,
		const uint32_t nbrCountFR,
		const uint32_t nbrCountThreshold,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const NbrIdxFn& nbrIdxFF) noexcept
	{
		// near-surface particle IF touching boundary OR rigid body OR low fluid neighbor count OR empty scan cone
		if (nbrCountFB > 0 || nbrCountFR > 0 || N_nbrsFF < nbrCountThreshold) { return true; }

		const float xPos = xPosF[i];
		const float yPos = yPosF[i];
		const float zPos = zPosF[i];

		// cover vector sums the unit vectors pointing from the fluid neighbors to the particle
		float xCover = 0.0f, yCover = 0.0f, zCover = 0.0f;
		for (uint32_t k = 0; k < N_nbrsFF; k++)
		{
			const uint32_t j = nbrIdxFF(k);
			const float xDiff = xPos - xPosF[j];
			const float yDiff = yPos - yPosF[j];
			const float zDiff = zPos - zPosF[j];
			const float distSqu = xDiff * xDiff + yDiff * yDiff + zDiff * zDiff;
			if (distSqu == 0.0f) { continue; }

			const float distInv = 1.0f / Base::Sqrt(distSqu);
			xCover += xDiff * distInv;
			yCover += yDiff * distInv;
			zCover += zDiff * distInv;
		}

		// a fully balanced neighborhood has no open side
		const float coverSqu = xCover * xCover + yCover * yCover + zCover * zCover;
		if (coverSqu == 0.0f) { return false; }

		for (uint32_t k = 0; k < N_nbrsFF; k++)
		{
			const uint32_t j = nbrIdxFF(k);
			const float xDiff = xPosF[j] - xPos;
			const float yDiff = yPosF[j] - yPos;
			const float zDiff = zPosF[j] - zPos;
			const float distSqu = xDiff * xDiff + yDiff * yDiff + zDiff * zDiff;
			const float dot = xDiff * xCover + yDiff * yCover + zDiff * zCover;
			if (dot > 0.0f && dot * dot > SurfaceScanConeCosSqu * distSqu * coverSqu) { return false; }
		}

		return true;
	}

	template <typename NbrIdxFn>
	TSP_HOST_DEVICE inline bool IsExportSurfaceFluidParticle(
		const uint32_t i,
		const uint32_t N_nbrsFF,
		const uint8_t* nearSurfaceFlags,
		const float wideningRadiusSqu,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const NbrIdxFn& nbrIdxFF) noexcept
	{
		// export surface particle IF near-surface OR any near-surface fluid neighbor within the widening radius
		if (nearSurfaceFlags[i] != 0) { return true; }

		for (uint32_t k = 0; k < N_nbrsFF; k++)
		{
			const uint32_t j = nbrIdxFF(k);
			if (nearSurfaceFlags[j] == 0) { continue; }

			const float xDiff = xPosF[j] - xPosF[i];
			const float yDiff = yPosF[j] - yPosF[i];
			const float zDiff = zPosF[j] - zPosF[i];
			if (xDiff * xDiff + yDiff * yDiff + zDiff * zDiff <= wideningRadiusSqu) { return true; }
		}

		return false;
	}

	// fluid counts after the redistribution, the backend compacts through the moves of its latest routing
	// and appends the received payloads and the local halos itself
	struct FluidRedistributionMutation
	{
		uint32_t N_retained = 0;
		uint32_t N_owned = 0;
	};

	// boundary counts after the redistribution, the backend compacts through the moves of its latest routing
	// and appends the received payloads and the local halos itself
	struct BoundaryRedistributionMutation
	{
		uint32_t N_retained = 0;
		uint32_t N_owned = 0;
	};

	// rigid counts after the redistribution, the backend compacts through the moves of its latest routing
	// and appends the received payloads and the local halos itself
	struct RigidRedistributionMutation
	{
		uint32_t N_retained = 0;
		uint32_t N_owned = 0;
	};

	// payload fields of migrated or halo fluid particles, in packed order x, y, z, xVel, yVel, zVel, pressure
	// (the fields velPred, accPress, sourceTerm, diagElem, and density are omitted,
	// because the following solver step re-writes them before reading them)
	inline constexpr uint32_t N_FLUID_PAYLOAD_FIELDS = 7;

	// payload fields of migrated or halo boundary particles, in packed order x, y, z, volB, psiB
	inline constexpr uint32_t N_BOUNDARY_PAYLOAD_FIELDS = 5;

	// payload fields of migrated or halo rigid particles, in packed order bodyId (as uint32 bits), xPosRel, yPosRel, zPosRel, volR, psiR
	inline constexpr uint32_t N_RIGID_PAYLOAD_FIELDS = 6;

	// byte ranges of one payload segment, its ids then its payload field blocks
	// (device memory on the GPU, handed to CUDA-aware MPI)
	struct PayloadSegmentBytes
	{
		std::span<std::byte> ids;
		std::span<std::byte> fields;
	};

	// optional backend capability for distributed execution (particle exchange between ranks and rank-local work)
	class I_DistributedParticleBackend
	{
	public:

		virtual ~I_DistributedParticleBackend() = default;

		// non-owning views remain valid until backend particle storage is replaced or re-ordered
		virtual Sync::FluidConstView GetFluidParticleView() const = 0;
		virtual Sync::BoundaryConstView GetBoundaryParticleView() const = 0;
		virtual Sync::RigidConstView GetRigidParticleView() const = 0;
		virtual Sync::ParticlePositionConstView GetRigidParticleWorldPositionView() const = 0;

		// domain decomp read by the distributed calls below, set again after every repartition
		// (the backend keeps a reference to it, its derived lookups are rebuilt here)
		virtual void SetDomainDecomp(const Dist::IDomainDecomp& domainDecomp, int rank, int N_ranks) = 0;

		// fluid routing and redistribution payload calls
		// (routes stay in owned index order per destination, route bucket counts are indexed by [ dstRank ] for migration,
		// [ N_ranks + dstRank ] for halos, this rank's own buckets count its kept owned particles or local halos,
		// send segments hold per destination rank the owned then the halo particles, the local halos last)
		virtual bool RouteOwnedFluidParticles(
			uint32_t N_ownedF, uint32_t N_localF,
			std::span<uint32_t> N_particles_ByRouteBucket,
			std::string* failMsg) = 0;
		virtual void PackFluidRedistributionPayloads() = 0;
		virtual void ReserveFluidRedistributionReceives(
			std::span<const uint32_t> N_particles_BySegment) = 0;
		virtual PayloadSegmentBytes GetFluidRedistributionSendSegment(uint32_t segmentIdx) = 0;
		virtual PayloadSegmentBytes GetFluidRedistributionRecvSegment(uint32_t segmentIdx) = 0;

		// boundary routing and redistribution payload calls
		// (used when boundary particles redistribute)
		virtual bool RouteOwnedBoundaryParticles(
			uint32_t N_ownedB, uint32_t N_localB,
			std::span<uint32_t> N_particles_ByRouteBucket,
			std::string* failMsg) = 0;
		virtual void PackBoundaryRedistributionPayloads() = 0;
		virtual void ReserveBoundaryRedistributionReceives(
			std::span<const uint32_t> N_particles_BySegment) = 0;
		virtual PayloadSegmentBytes GetBoundaryRedistributionSendSegment(uint32_t segmentIdx) = 0;
		virtual PayloadSegmentBytes GetBoundaryRedistributionRecvSegment(uint32_t segmentIdx) = 0;

		// rigid routing and redistribution payload calls
		// (routed by the rigid world positions)
		virtual bool RouteOwnedRigidParticles(
			uint32_t N_ownedR, uint32_t N_localR,
			std::span<uint32_t> N_particles_ByRouteBucket,
			std::string* failMsg) = 0;
		virtual void PackRigidRedistributionPayloads() = 0;
		virtual void ReserveRigidRedistributionReceives(
			std::span<const uint32_t> N_particles_BySegment) = 0;
		virtual PayloadSegmentBytes GetRigidRedistributionSendSegment(uint32_t segmentIdx) = 0;
		virtual PayloadSegmentBytes GetRigidRedistributionRecvSegment(uint32_t segmentIdx) = 0;

		// sums the owned particle weights of every particle type per bin of the load balancing repartition profile
		// (rigid particles by their world positions, failures throw)
		virtual void BuildOwnedRepartitionProfile(
			const Dist::DomainDecompProfileBinning& binning,
			const Dist::ParticleTypeWeights& weights,
			uint32_t N_ownedF, uint32_t N_ownedB, uint32_t N_ownedR,
			Dist::DomainDecompRepartitionProfile& profile) = 0;

		// adds the owned particle weights of every particle type to the node histograms of one ORB level query
		// (rigid particles by their world positions, failures throw)
		virtual void AccumulateOrbLevelProfile(
			const Dist::OrbLevelProfileQuery& query,
			uint32_t N_ownedF, uint32_t N_ownedB, uint32_t N_ownedR,
			std::vector<uint64_t>& weightBySlotAxisBin) = 0;

		// sums the neighbor counts of the owned particles of the last neighbor search, per neighbor list
		// (lists without a neighbor weight are left at 0)
		virtual void SumOwnedNeighborCounts(
			const Dist::ParticleTypeWeights& weights,
			uint32_t N_ownedF, uint32_t N_ownedR,
			Dist::OwnedNeighborCountSums& sums) = 0;

		// compacts retained particles in place through the compaction moves of the latest routing, appends migration + halo particles
		// (appended fluid particles carry only id, positions, velocities, and pressure, boundary particles stay put without mutationB)
		// (appends the payloads of the pack, reserve, and exchange calls of the same redistribution)
		virtual void ApplyParticleRedistribution(
			const FluidRedistributionMutation& mutationF,
			const BoundaryRedistributionMutation* mutationB,
			const RigidRedistributionMutation& mutationR,
			const SimParams& params) = 0;

		// copies/applies only dynamic rigid-body state used by distributed synchronization
		virtual void CopyRigidBodyStateTo(Sync::RigidBodies& rigidBodies) const = 0;
		virtual bool ApplyRigidBodyStateFrom(const Sync::RigidBodies& rigidBodies) = 0;

		// configures the compact [ owned ][ halo ] layout of pulled particles before any distributed re-order
		virtual bool ConfigureDistributedParticleLayout(
			uint32_t N_ownedF,
			uint32_t N_ownedB,
			uint32_t N_ownedR) = 0;

		// builds the outer fluid list and the peer-major solver sync send and receive lists of the current layout,
		// sorted by global ID within each peer slice (the backend keeps them valid across re-orders)
		virtual bool BuildFluidSolverSyncLists(
			const Dist::FluidSolverSyncListInput& input,
			Dist::FluidSolverSyncListOutput& output,
			std::string* failMsg) = 0;

		// configures rank-authoritative particle work for distributed execution from the latest solver sync lists
		// (with DoubleHalo, the single-halo receive list adds the first halo layer to the pressure acceleration)
		virtual bool ConfigureDistributedStep(
			I_DistributedFluidSolverSync& distributedFluidSolverSync) = 0;

		// packs the owned particles into an export snapshot, with near-surface flags of halos taken from their owners
		// (collective with the neighboring ranks, failures before or during the exchange throw)
		virtual void PackOwnedExportSnapshot(
			Sync::ExportSnapshot& snap,
			const SimParams& simParams,
			bool includeB,
			std::optional<uint64_t> meshIdBeginB,
			I_DistributedFluidSolverSync& distributedFluidSolverSync) const = 0;

		// reads body-level force and torque accumulated during the latest backend step
		virtual bool GetRigidBodyForceTorque(RigidBodyForceTorque& dst) const = 0;

		// applies externally synchronized body force and torque through integrator of the backend
		virtual bool ApplyRigidBodyForceTorque(
			const RigidBodyForceTorque& forceTorque,
			float timeStep) = 0;

		// computes & fills in the partial stat data for the current sim step
		virtual bool FillStatisticsPartial(Stats::StatisticsPartial& partial, const SimParams& simParams) const = 0;
	};

	// -----------------------------------------------------------------------------------------------
	// --- [ simulation backend interface ] ----------------------------------------------------------
	// -----------------------------------------------------------------------------------------------

	class I_SimBackend
	{
	public:

		virtual ~I_SimBackend() = default;

		virtual const char* Name() const = 0;

		// reports the simulation domain, so spatial acceleration structures can stay bounded by it
		// instead of by particles that left it (an empty extent leaves the backend unbounded)
		virtual void SetSimDomainBounds(const glm::vec3& min, const glm::vec3& max) = 0;

		// transfers a validated universal simulation state into -> backend-specific data structures
		virtual void PullFromUniversalSimState(Sync::UniversalSimState& src, const SimParams& params) = 0;

		// materializes backend-specific data structures into -> universal simulation state
		// (implementations may transfer storage when the backend will be retired afterwards)
		virtual void PushToUniversalSimState(Sync::UniversalSimState& dst, bool backendWillBeRetired) = 0;

		// packs the current simulation state into a snapshot used for exporting or visualization
		// (implementation is backend-specific for better performance)
		virtual void PackExportSnapshot(Sync::ExportSnapshot& snap, const SimParams& params,
			bool includeB, std::optional<uint64_t> meshIdBeginB) const = 0;
		virtual void PackVisualSnapshot(Sync::VisualSnapshot& snap, bool includeF, bool includeR) const = 0;

		// additional CUDA-OpenGL interop for visualization (if the backend supports it)
	#ifdef TURBOSPHARTICLES_WITH_CUDA
		virtual Sync::VisualPackResultCUDA TryPackVisualSnapshotCUDA(
			Sync::VisualFrameMailboxCUDA& visualFrameMailboxCUDA,
			std::shared_ptr<Sync::VisualSnapshot> auxiliarySnap, bool includeF, bool includeR) const
		{
			(void)visualFrameMailboxCUDA;
			(void)auxiliarySnap;
			(void)includeF;
			(void)includeR;
			return Sync::VisualPackResultCUDA::Unsupported;
		}
	#endif

		// computes & fills in the scalar data based on different color coding modes
		// (backend-specific so that possible transformations can be applied efficiently)
		virtual void FillScalarData(Sync::VisualSnapshot& snap, Base::ColorCodingMode mode) const = 0;

		// computes & fills in the memory usage data for the current sim step
		// (backend-specific so that the memory usage can be computed from the custom data structures efficiently)
		virtual void FillMemoryRecord(Mem::MemRecordStep& record) const = 0;

		// computes & fills in the stat data for the current sim step
		// (backend-specific so that the stats can be computed from the custom data structures efficiently)
		virtual void FillStatisticsRecord(Stats::StatRecordStep& record, const SimParams& params) const = 0;

		// exposes the distributed execution capability of the backend (null if unsupported)
		virtual I_DistributedParticleBackend* GetDistributedParticleBackend() { return nullptr; }

		// executes only the neighbor search (construction and query of the data NS structure)
		virtual void ExecuteNeighborSearch(const SimParams& params, bool bench = false) = 0;

		// advances the simulation by N_steps
		virtual void ExecuteFullSimStep(const SimParams& params, uint32_t N_steps = 1) = 0;

		// provides the list defining which operations are shown in benchmark summaries
		virtual void GetBenchOps(Bench::BenchOpList& out) const = 0;

		// info
		virtual uint32_t GetNumFluidParticles() const = 0;
		virtual uint32_t GetNumBoundaryParticles() const = 0;
		virtual uint32_t GetNumRigidParticles() const = 0;
	};

	// backend factory
	std::unique_ptr<I_SimBackend> MakeSimBackend(Base::BackendType backendType,
												 Bench::BenchmarksTracker& benchmarksTracker);

} // namespace Sim
