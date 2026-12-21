// gpu_backend.h
#pragma once
#ifdef TURBOSPHARTICLES_WITH_CUDA

// external
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <stdexcept>

// internal
#include "common.cuh"
#include "distributed/dist_kernels.cuh"
#include "source/base/helpers.h"
#include "source/eval/bench/benchmarks.h"
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/GPU/gpu_utils.h"
#include "rigid_kernels.cuh"
#include "statistics_kernels.cuh"



namespace Sim
{
	// forward declarations
	class NeighborSearch_CellLinkedList_Compact_GPU;

	// vector struct for device-side 3D floats
	struct Vec3f
	{
		float x, y, z;
		__host__ __device__ Vec3f() : x(0.f), y(0.f), z(0.f) {}
		__host__ __device__ Vec3f(float X, float Y, float Z) : x(X), y(Y), z(Z) {}
	};

	template <class T>
	class DeviceBuffer
	{
	public:

		DeviceBuffer() = default;
		~DeviceBuffer() { Release(); }

		DeviceBuffer(const DeviceBuffer&) = delete;
		DeviceBuffer& operator=(const DeviceBuffer&) = delete;

		DeviceBuffer(DeviceBuffer&& other) noexcept { Swap_(other); }
		DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
		{
			if (this != &other) Swap_(other);
			return *this;
		}

		void Resize(uint64_t n)
		{
			if (n == size_) { return; }
			if (n > std::numeric_limits<size_t>::max() / sizeof(T))
			{
				throw std::length_error("CUDA device buffer byte size overflow.");
			}
			const uint64_t N_bytes = n * sizeof(T);

			Release();

			if (n)
			{
				cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), static_cast<size_t>(N_bytes));
				if (err != cudaSuccess) throw std::runtime_error("cudaMalloc failed.");

				Mem::TrackDeviceAlloc(N_bytes);
			}

			size_ = n;
		}

		T* Data() { return ptr_; }
		const T* Data() const { return ptr_; }
		uint64_t Size() const { return size_; }

		void Release()
		{
			if (ptr_)
			{
				cudaFree(ptr_);
				ptr_ = nullptr;
				Mem::TrackDeviceFree(size_ * sizeof(T));
			}

			size_ = 0;
		}

		void Swap(DeviceBuffer& other) noexcept { Swap_(other); }

	private:

		void Swap_(DeviceBuffer& o) noexcept
		{
			std::swap(ptr_, o.ptr_);
			std::swap(size_, o.size_);
		}

		T* ptr_ = nullptr;
		uint64_t size_ = 0;
	};

	// device routes, compaction moves, payload storage of one species, each segment its ids then its field blocks
	// (segment begins count particles, a segment's fields start at N_fields times its begin,
	// received owners fill the first half of the receive segments, the local halos the last send segment)
	struct PayloadSegmentDeviceStorage
	{
		explicit PayloadSegmentDeviceStorage(const uint32_t N_payloadFields) : N_fields(N_payloadFields) {}

		uint32_t N_fields = 0;
		// local indices of the latest routing grouped into the send segments,
		// with its kept owned particle count, the moves of the following mutation
		DeviceBuffer<uint32_t> packLocalIdxs;
		DeviceBuffer<uint32_t> sendSegmentBegins;
		uint32_t N_keptOwned = 0;
		DeviceBuffer<Sync::ParticleCompactionMove> compactionMoves;
		uint32_t N_compactionMoves = 0;
		DeviceBuffer<uint64_t> sendIds;
		DeviceBuffer<float> sendFields;
		DeviceBuffer<uint64_t> recvIds;
		DeviceBuffer<float> recvFields;
		std::vector<uint32_t> h_sendSegmentBegins{ 0 };
		std::vector<uint32_t> h_recvSegmentBegins{ 0 };

		// sizes the send storage for the routed segments, returns their particle count
		uint32_t ReserveSends(float extraAllocCapacityPct, cudaStream_t stream);
		void ReserveReceives(
			std::span<const uint32_t> N_particles_BySegment, float extraAllocCapacityPct, cudaStream_t stream);
		PayloadSegmentBytes SendSegment(uint32_t segmentIdx);
		PayloadSegmentBytes RecvSegment(uint32_t segmentIdx);

		uint32_t N_sendSegments() const { return static_cast<uint32_t>(h_sendSegmentBegins.size() - 1); }
		uint32_t N_recvSegments() const { return static_cast<uint32_t>(h_recvSegmentBegins.size() - 1); }
		uint32_t N_recvOwned() const { return h_recvSegmentBegins[N_recvSegments() / 2]; }
		uint32_t N_recv() const { return h_recvSegmentBegins.back(); }
		uint32_t LocalHaloBegin() const { return h_sendSegmentBegins[h_sendSegmentBegins.size() - 2]; }
		uint32_t N_localHalo() const { return h_sendSegmentBegins.back() - LocalHaloBegin(); }
		const uint64_t* RecvIdsAt(uint32_t particleIdx) const { return recvIds.Data() + particleIdx; }
		const float* RecvFieldsOf(uint32_t segmentIdx) const { return recvFields.Data() + static_cast<uint64_t>(N_fields) * h_recvSegmentBegins[segmentIdx]; }
	};

	// device storage of the rigid-boundary contact neighbors, build scratch included
	struct RigidBoundaryContactNeighborDeviceStorage
	{
		DeviceBuffer<uint32_t> countsB; // rigid neighbor count of every boundary particle
		DeviceBuffer<uint32_t> contactIdxsB; // contact index of every boundary particle with rigid neighbors
		DeviceBuffer<uint32_t> localIdxsB; // boundary particle local index for each contact index
		DeviceBuffer<uint64_t> offsetsRB; // start of each rigid particle's boundary contact indices
		DeviceBuffer<uint32_t> indicesRB; // boundary contact indices
		DeviceBuffer<uint64_t> offsetsBR;
		DeviceBuffer<uint32_t> indicesBR; // rigid particle local indices
		DeviceBuffer<uint32_t> sortKeysBR;
		uint32_t N_contactB = 0; // boundary particles with rigid neighbors in the current step
	};

	// device copy of a domain decomp lookup, all of its arrays packed back to back in one buffer
	struct DomainDecompLookupDeviceData
	{
		DeviceBuffer<std::byte> packedArrays;

		// copies the lookup into device memory and returns the view the kernels read
		GPU::DomainDecompLookupDevice Upload(const Dist::DomainDecompLookupData& data, cudaStream_t stream);
	};

	class SimBackend_GPU final : public I_SimBackend, public I_DistributedParticleBackend
	{
	public:

		explicit SimBackend_GPU(Bench::BenchmarksTracker& benchmarksTracker);
		~SimBackend_GPU() override;

		const char* Name() const override
			{ return "GPU"; }

		void SetSimDomainBounds(const glm::vec3& min, const glm::vec3& max) override;

		// copies & translates a universal simulation state into -> backend-specific data structures
		void PullFromUniversalSimState(Sync::UniversalSimState& src, const SimParams& params) override;

		// materializes backend-specific data structures into -> universal simulation state
		void PushToUniversalSimState(Sync::UniversalSimState& dst, bool backendWillBeRetired) override;

		// packs the current simulation state into a snapshot used for exporting or visualization
		// (implementation is backend-specific for better performance)
		void PackExportSnapshot(Sync::ExportSnapshot& snap, const SimParams& params,
			bool includeB, std::optional<uint64_t> meshIdBeginB) const override;
		void PackVisualSnapshot(Sync::VisualSnapshot& snap, bool includeF, bool includeR) const override;
		Sync::VisualPackResultCUDA TryPackVisualSnapshotCUDA(
			Sync::VisualFrameMailboxCUDA& visualFrameMailboxCUDA,
			std::shared_ptr<Sync::VisualSnapshot> auxiliarySnap, bool includeF, bool includeR) const override;

		// fills in the scalar data based on given different color coding modes
		// (backend-specific such that possible transformations can be applied efficiently)
		void FillScalarData(Sync::VisualSnapshot& snap, Base::ColorCodingMode mode) const override;

		// computes & fills in the memory usage data for the current sim step
		// (backend-specific so that the memory usage can be computed from the custom data structures efficiently)
		void FillMemoryRecord(Mem::MemRecordStep& record) const override;

		// computes & fills in the stat data for the current sim step
		// (backend-specific so that the stats can be computed from the custom data structures efficiently)
		void FillStatisticsRecord(Stats::StatRecordStep& record, const SimParams& params) const override;

		// computes & fills in rank-local partial stat data for distributed execution
		bool FillStatisticsPartial(Stats::StatisticsPartial& partial, const SimParams& simParams) const override;

		I_DistributedParticleBackend* GetDistributedParticleBackend() override { return this; }

		// host copies of the device particle data, refreshed on every call
		Sync::FluidConstView GetFluidParticleView() const override;
		Sync::BoundaryConstView GetBoundaryParticleView() const override;
		Sync::RigidConstView GetRigidParticleView() const override;
		Sync::ParticlePositionConstView GetRigidParticleWorldPositionView() const override;

		// uploads the domain decomp lookup of the given decomp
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
		void GetBenchOps(Bench::BenchOpList& out) const override
			{ out = benchOps_; }

		// info
		uint32_t GetNumFluidParticles() const override { return N_F_; }
		uint32_t GetNumBoundaryParticles() const override { return N_B_; }
		uint32_t GetNumRigidParticles() const override { return N_R_; }
		const GPU::RigidContactReport& GetRigidContactReport() const { return rigidContactReport_; }

	private:

		// benchmarks
		Bench::BenchmarksTracker& benchmarksTracker_;

		// neighbor search
		std::unique_ptr<NeighborSearch_CellLinkedList_Compact_GPU> neighborSearch_;
		friend class NeighborSearch_CellLinkedList_Compact_GPU;
		friend class NeighborSearchTestAccess;

		// CUDA stream
		cudaStream_t stream_ = nullptr;

		// metadata
		uint64_t simStep_ = 0;
		double simTime_ = 0.0;
		float rigidStepEndTime_ = 0.0f; // simulation time at the end of the current step, for kinematic easing
		uint32_t N_F_ = 0; // number of fluid particles
		uint32_t N_B_ = 0; // number of boundary particles
		uint32_t N_R_ = 0; // number of rigid particles
		uint32_t N_RB_ = 0; // number of rigid bodies
		uint32_t N_ownedF_ = 0;
		uint32_t N_ownedB_ = 0;
		uint32_t N_ownedR_ = 0;
		bool useDistributedParticleLayout_ = false;
		bool useDistributedStepWork_ = false;
		uint32_t N_solverIters_ = 0;
		// average relative density errors of the latest pressure solver iteration that computed them
		float avgRelDensityErrorF_raw_ = 0.0f;
		float avgRelDensityErrorF_pos_ = 0.0f;
		float avgRelDensityErrorF_abs_ = 0.0f;
		Vec3f simDomainMin_{};
		Vec3f simDomainMax_{};
		bool simDomainBoundsValid_ = false;

		// --- [ backend-specific data structures for operating the simulation ] ---

		// fluid particles
		DeviceBuffer<uint64_t> d_idF_;
		DeviceBuffer<float> d_xPosF_, d_yPosF_, d_zPosF_;
		DeviceBuffer<float> d_xVelF_, d_yVelF_, d_zVelF_;
		DeviceBuffer<float> d_xVelPredF_, d_yVelPredF_, d_zVelPredF_;
		DeviceBuffer<float> d_xAccPressF_, d_yAccPressF_, d_zAccPressF_;
		DeviceBuffer<float> d_sourceTermF_;
		DeviceBuffer<float> d_diagElemF_;
		DeviceBuffer<float> d_pressureF_;
		DeviceBuffer<float> d_densityF_;

		// boundary particles
		DeviceBuffer<uint64_t> d_idB_;
		DeviceBuffer<float> d_xPosB_, d_yPosB_, d_zPosB_;
		DeviceBuffer<float> d_volB_; // non-uniform volumes for non-uniform boundary particle spacing
		DeviceBuffer<float> d_psiB_; // non-uniform pseudo-masses for non-uniform boundary particle spacing

		// rigid particles
		DeviceBuffer<uint64_t> d_idR_;
		DeviceBuffer<uint32_t> d_bodyIdR_;
		DeviceBuffer<float> d_xPosR_, d_yPosR_, d_zPosR_;
		DeviceBuffer<float> d_xPosRelR_, d_yPosRelR_, d_zPosRelR_;
		DeviceBuffer<float> d_xVelR_, d_yVelR_, d_zVelR_;
		DeviceBuffer<float> d_xVelPredR_, d_yVelPredR_, d_zVelPredR_; // predicted velocities at current geometry
		DeviceBuffer<float> d_xForceR_, d_yForceR_, d_zForceR_;
		DeviceBuffer<float> d_volR_;
		DeviceBuffer<float> d_psiR_;
		// rigid contact work (not exported)
		DeviceBuffer<float> d_xPosRelWorldR_, d_yPosRelWorldR_, d_zPosRelWorldR_;
		DeviceBuffer<float> d_xVelContactR_, d_yVelContactR_, d_zVelContactR_;
		DeviceBuffer<float> d_xForceContactR_, d_yForceContactR_, d_zForceContactR_;
		DeviceBuffer<float> d_xAccPressR_, d_yAccPressR_, d_zAccPressR_; // pressure accelerations of interlinked coupling
		DeviceBuffer<float> d_densityContactR_;
		DeviceBuffer<float> d_diagElemContactR_;
		DeviceBuffer<float> d_pressureContactR_;
		DeviceBuffer<float> d_sourceTermContactR_;
		DeviceBuffer<float> d_densityErrorContactR_;
		DeviceBuffer<float> d_jacobiOmegaContactR_;
		DeviceBuffer<float> d_densityContactB_;
		DeviceBuffer<float> d_diagElemContactB_;
		DeviceBuffer<float> d_pressureContactB_;
		DeviceBuffer<float> d_sourceTermContactB_;
		DeviceBuffer<float> d_densityErrorContactB_;
		DeviceBuffer<float> d_jacobiOmegaContactB_;
		DeviceBuffer<float> d_iWorldInv00RB_, d_iWorldInv01RB_, d_iWorldInv02RB_;
		DeviceBuffer<float> d_iWorldInv10RB_, d_iWorldInv11RB_, d_iWorldInv12RB_;
		DeviceBuffer<float> d_iWorldInv20RB_, d_iWorldInv21RB_, d_iWorldInv22RB_;
		DeviceBuffer<float> d_xForceContactRB_, d_yForceContactRB_, d_zForceContactRB_;
		DeviceBuffer<float> d_xTorqueContactRB_, d_yTorqueContactRB_, d_zTorqueContactRB_;
		RigidBoundaryContactNeighborDeviceStorage rigidBoundaryContactNeighbors_;
		GPU::RigidContactReport rigidContactReport_;
		DeviceBuffer<uint32_t> d_N_contactsR_ByBody_;
		DeviceBuffer<uint32_t> d_N_contactsB_ByBody_;
		DeviceBuffer<unsigned long long> d_N_rigidContacts_;
		DeviceBuffer<double> d_rigidContactDensityErrorPartials_;
		DeviceBuffer<double> d_rigidContactDensityErrorSum_;
		DeviceBuffer<uint32_t> d_rigidContactErrorFlags_;
		bool hasRigidContacts_ = false; // rigid particles have rigid or boundary contact neighbors in the step

		// rigid bodies
		DeviceBuffer<uint32_t> d_idRB_;
		DeviceBuffer<uint32_t> d_particleOffsetsR_ByBody_;
		DeviceBuffer<uint32_t> d_particleLocalIdxsR_ByBody_;
		DeviceBuffer<float> d_rigidReducePartials_;
		DeviceBuffer<uint32_t> d_rigidParticleCountRB_;

		// body state (in world frame)
		DeviceBuffer<float> d_xCMRB_, d_yCMRB_, d_zCMRB_; // center of mass
		DeviceBuffer<float> d_xVelRB_, d_yVelRB_, d_zVelRB_; // linear velocity
		DeviceBuffer<float> d_xOmegaRB_, d_yOmegaRB_, d_zOmegaRB_; // angular velocity
		DeviceBuffer<float> d_xAngMomRB_, d_yAngMomRB_, d_zAngMomRB_; // angular momentum
		// predicted body motion (not exported)
		DeviceBuffer<float> d_xVelPredRB_, d_yVelPredRB_, d_zVelPredRB_;
		DeviceBuffer<float> d_xOmegaPredRB_, d_yOmegaPredRB_, d_zOmegaPredRB_;
		DeviceBuffer<float> d_xAngMomPredRB_, d_yAngMomPredRB_, d_zAngMomPredRB_;
		DeviceBuffer<float> d_xForceRB_, d_yForceRB_, d_zForceRB_; // force accumulated from rigid particles
		DeviceBuffer<float> d_xTorqueRB_, d_yTorqueRB_, d_zTorqueRB_; // torque accumulated from rigid particles

		// orientation matrix A, stored row-major
		DeviceBuffer<float> d_a00RB_, d_a01RB_, d_a02RB_;
		DeviceBuffer<float> d_a10RB_, d_a11RB_, d_a12RB_;
		DeviceBuffer<float> d_a20RB_, d_a21RB_, d_a22RB_;

		// mass
		DeviceBuffer<float> d_massRB_;
		DeviceBuffer<float> d_massInvRB_;

		// time until a kinematic body stops, 0 keeps its motion
		DeviceBuffer<float> d_stopTimeLeftRB_;

		// world velocity axis thrust drives toward the target velocity (1 x, 2 y, 3 z), 0 none
		DeviceBuffer<uint32_t> d_thrustAxisRB_;
		DeviceBuffer<float> d_targetVelRB_;
		DeviceBuffer<float> d_maxThrustAccelRB_;

		// inverse inertia in body frame, stored row-major
		DeviceBuffer<float> d_iBodyInv00RB_, d_iBodyInv01RB_, d_iBodyInv02RB_;
		DeviceBuffer<float> d_iBodyInv10RB_, d_iBodyInv11RB_, d_iBodyInv12RB_;
		DeviceBuffer<float> d_iBodyInv20RB_, d_iBodyInv21RB_, d_iBodyInv22RB_;

		// neighbor list storage
		// (compressed SELL32 for every neighbor list)
		DeviceBuffer<uint16_t> d_nbrCountFF_; // temporary counts written by count-query
		DeviceBuffer<uint16_t> d_nbrCountFB_;
		DeviceBuffer<uint16_t> d_nbrCountFR_;
		DeviceBuffer<uint16_t> d_nbrCountRF_;
		DeviceBuffer<uint16_t> d_nbrCountRB_;
		DeviceBuffer<uint16_t> d_nbrCountRR_;
		DeviceBuffer<uint16_t> d_nbrChunkMaxCountFF_; // per-SELL32-chunk max neighbor count (pitch)
		DeviceBuffer<uint16_t> d_nbrChunkMaxCountFB_;
		DeviceBuffer<uint16_t> d_nbrChunkMaxCountFR_;
		DeviceBuffer<uint16_t> d_nbrChunkMaxCountRF_;
		DeviceBuffer<uint16_t> d_nbrChunkMaxCountRB_;
		DeviceBuffer<uint16_t> d_nbrChunkMaxCountRR_;
		DeviceBuffer<uint32_t> d_nbrChunkBaseIdxFF_; // per-chunk base index used for delta storage
		DeviceBuffer<uint32_t> d_nbrChunkBaseIdxFB_;
		DeviceBuffer<uint32_t> d_nbrChunkBaseIdxFR_;
		DeviceBuffer<uint32_t> d_nbrChunkBaseIdxRF_;
		DeviceBuffer<uint32_t> d_nbrChunkBaseIdxRB_;
		DeviceBuffer<uint32_t> d_nbrChunkBaseIdxRR_;
		DeviceBuffer<uint32_t> d_nbrChunkBaseIdx2FF_; // per-chunk second base index of Delta16x2 chunks
		DeviceBuffer<uint8_t> d_nbrChunkFormatFF_; // per-chunk storage format
		DeviceBuffer<uint8_t> d_nbrChunkFormatFB_;
		DeviceBuffer<uint8_t> d_nbrChunkFormatFR_;
		DeviceBuffer<uint8_t> d_nbrChunkFormatRF_;
		DeviceBuffer<uint8_t> d_nbrChunkFormatRB_;
		DeviceBuffer<uint8_t> d_nbrChunkFormatRR_;
		DeviceBuffer<uint64_t> d_nbrChunkOffsetsFF_; // per-chunk starting index into the selected format buffer
		DeviceBuffer<uint64_t> d_nbrChunkOffsetsFB_;
		DeviceBuffer<uint64_t> d_nbrChunkOffsetsFR_;
		DeviceBuffer<uint64_t> d_nbrChunkOffsetsRF_;
		DeviceBuffer<uint64_t> d_nbrChunkOffsetsRB_;
		DeviceBuffer<uint64_t> d_nbrChunkOffsetsRR_;
		DeviceBuffer<uint16_t> d_nbrListDelta16FF_; // contiguous delta16 neighbor storage
		DeviceBuffer<uint16_t> d_nbrListDelta16FB_;
		DeviceBuffer<uint16_t> d_nbrListDelta16FR_;
		DeviceBuffer<uint16_t> d_nbrListDelta16RF_;
		DeviceBuffer<uint16_t> d_nbrListDelta16RB_;
		DeviceBuffer<uint16_t> d_nbrListDelta16RR_;
		DeviceBuffer<uint32_t> d_nbrListAbs32FF_; // contiguous abs32 neighbor storage
		DeviceBuffer<uint32_t> d_nbrListAbs32FB_;
		DeviceBuffer<uint32_t> d_nbrListAbs32FR_;
		DeviceBuffer<uint32_t> d_nbrListAbs32RF_;
		DeviceBuffer<uint32_t> d_nbrListAbs32RB_;
		DeviceBuffer<uint32_t> d_nbrListAbs32RR_;
		DeviceBuffer<uint32_t> d_nbrOverflowFlag_; // TODO: use smaller data type?
		uint64_t N_totalFF_ = 0; // actual neighbor count sum over all particles
		uint64_t N_totalFB_ = 0;
		uint64_t N_totalFR_ = 0;
		uint64_t N_totalRF_ = 0;
		uint64_t N_totalRB_ = 0;
		uint64_t N_totalRR_ = 0;
		uint64_t N_packedFF_ = 0; // total compressed storage length in bytes
		uint64_t N_packedFB_ = 0;
		uint64_t N_packedFR_ = 0;
		uint64_t N_packedRF_ = 0;
		uint64_t N_packedRB_ = 0;
		uint64_t N_packedRR_ = 0;
		uint64_t N_delta16FF_ = 0; // compressed delta16 storage length in refs
		uint64_t N_delta16FB_ = 0;
		uint64_t N_delta16FR_ = 0;
		uint64_t N_delta16RF_ = 0;
		uint64_t N_delta16RB_ = 0;
		uint64_t N_delta16RR_ = 0;
		uint64_t N_abs32FF_ = 0; // compressed abs32 storage length in refs
		uint64_t N_abs32FB_ = 0;
		uint64_t N_abs32FR_ = 0;
		uint64_t N_abs32RF_ = 0;
		uint64_t N_abs32RB_ = 0;
		uint64_t N_abs32RR_ = 0;

		const float extraAllocCapacityPct_ = 2.0f; // TODO: fine-tune
		DeviceBuffer<uint8_t> d_nsSharedScratch_; // shared scratch arena for neighbor search/query/finalize
		DeviceBuffer<uint8_t> d_scanTempStorage_; // prefix sum / set union temp storage, kept between steps

		// distributed particle redistribution
		static constexpr float particleFieldExtraAllocCapacityPct_ = 5.0f; // TODO: fine-tune
		const Dist::IDomainDecomp* domainDecomp_ = nullptr;
		int rank_ = 0;
		int N_ranks_ = 0;
		// owned particles strictly inside skip the owner lookup and the halo destination tests
		Dist::AABB innerExtentAABB_{};
		// domain decomp lookup, uploaded by SetDomainDecomp
		DomainDecompLookupDeviceData d_domainDecompLookup_;
		GPU::DomainDecompLookupDevice domainDecompLookup_{};
		// owned particle routes of one species at a time, decided on the device and grouped into its send segments there
		DeviceBuffer<uint32_t> d_routeDepartingLocalIdxs_;
		DeviceBuffer<int> d_routeDepartingOwnerRanks_;
		DeviceBuffer<uint32_t> d_routeOuterLocalIdxs_;
		DeviceBuffer<int> d_routeHaloDstRanks_;
		DeviceBuffer<uint32_t> d_routeHaloLocalIdxs_;
		DeviceBuffer<uint32_t> d_routeCompactionMoveCount_;
		// per-particle counts with their prefix ends of the routing, the solver sync list build, one entry per counted particle each
		// (in the shared neighbor search scratch, which also holds the sorted keys of the route grouping, the rigid membership rebuild)
		// fluid, boundary, and rigid redistribution payloads
		PayloadSegmentDeviceStorage redistPayloadsF_{ N_FLUID_PAYLOAD_FIELDS };
		PayloadSegmentDeviceStorage redistPayloadsB_{ N_BOUNDARY_PAYLOAD_FIELDS };
		PayloadSegmentDeviceStorage redistPayloadsR_{ N_RIGID_PAYLOAD_FIELDS };
		// load balancing repartition profile bins of one particle type at a time, or the node histograms of one ORB level
		DeviceBuffer<uint64_t> d_repartitionProfileScratch_;
		// load balancing ORB level query arrays, indexed like Dist::OrbLevelProfileQuery
		DeviceBuffer<Dist::DomainDecompLookupOrbNode> d_orbLevelNodes_;
		DeviceBuffer<uint8_t> d_orbLevelDepth_ByNode_;
		DeviceBuffer<int32_t> d_orbLevelSlot_ByNode_;
		DeviceBuffer<float> d_orbLevelBinMin_BySlotAxis_;
		DeviceBuffer<float> d_orbLevelBinWidthInv_BySlotAxis_;
		// downloaded node histograms of one ORB level
		std::vector<uint64_t> h_orbLevelWeightBySlotAxisBin_;
		// solver sync list build: peer data and the (bucket, global ID, local index) entries of one side at a time
		// (the per-particle entry counts and ends use the shared particle count scratch)
		DeviceBuffer<int> d_syncPeerIdx_ByRank_;
		DeviceBuffer<float> d_syncSendSingleBounds_ByPeer_;
		DeviceBuffer<float> d_syncSendDoubleBounds_ByPeer_;
		DeviceBuffer<uint32_t> d_syncEntryBuckets_;
		DeviceBuffer<uint64_t> d_syncEntryIds_;
		DeviceBuffer<uint32_t> d_syncEntryLocalIdxs_;
		DeviceBuffer<uint32_t> d_syncBucketCounts_;
		DeviceBuffer<uint32_t> d_syncFailFlags_;
		std::vector<float> h_syncBounds_;
		std::vector<uint32_t> h_syncBucketCounts_;

		// distributed solver synchronization
		I_DistributedFluidSolverSync* distributedFluidSolverSync_ = nullptr;
		// inverted particle re-order, written by the neighbor search for the solver sync lists
		// (inside the shared neighbor search scratch, behind the cell IDs kept for the neighbor search construction)
		uint32_t* d_newFluidLocalIdx_FromOldLocalIdx_ = nullptr;
		// peer-major send and receive local index lists of the solver sync plan per halo extent (single, double)
		// (built on the device, the lists follow every re-order)
		std::array<uint32_t, 2> N_solverSyncSendLocalIdxsF_{};
		std::array<uint32_t, 2> N_solverSyncRecvLocalIdxsF_{};
		std::array<DeviceBuffer<uint32_t>, 2> d_solverSyncSendLocalIdxsF_;
		std::array<DeviceBuffer<uint32_t>, 2> d_solverSyncRecvLocalIdxsF_;
		// packed payloads and target fields of the pending solver sync exchange
		// (CUDA-aware MPI reads and writes them directly)
		DeviceBuffer<float> d_solverSyncSendPayloadF_;
		DeviceBuffer<float> d_solverSyncRecvPayloadF_;
		mutable std::vector<uint32_t> h_solverSyncLocalIdxsScratch_;
		mutable std::vector<uint8_t> solverSyncSendFlagsF_;
		mutable std::vector<uint8_t> solverSyncRecvFlagsF_;
		std::array<float*, 3> solverSyncPendingFieldsF_{};
		uint32_t N_solverSyncPendingFields_ = 0;
		Base::DistHaloMode solverSyncPendingHaloExtent_ = Base::DistHaloMode::SingleHalo;
		// device time stamps around the inner kernels launched during the pending solver sync exchange
		cudaEvent_t solverSyncInnerBegin_ = nullptr;
		cudaEvent_t solverSyncInnerEnd_ = nullptr;
		// host time at which the idle device starts the inner kernels
		std::chrono::steady_clock::time_point solverSyncInnerBeginHost_{};

		// device time stamps of the stages of a serial simulation step, the first one at the begin of the first stage
		static constexpr uint32_t N_MAX_STAGE_BENCH_EVENTS = 16;
		std::array<cudaEvent_t, N_MAX_STAGE_BENCH_EVENTS> stageBenchEvents_{};
		std::array<Bench::BenchOp, N_MAX_STAGE_BENCH_EVENTS> stageBenchOps_{};
		uint32_t N_stageBenchEvents_ = 0;

		DeviceBuffer<uint32_t> d_outerFluidParticleLocalIdxs_;
		uint32_t N_outerF_ = 0;
		DeviceBuffer<uint32_t> d_outerFluidChunkIdxs_;
		DeviceBuffer<uint32_t> d_innerFluidChunkIdxs_;
		uint32_t N_outerFluidChunks_ = 0;
		uint32_t N_innerFluidChunks_ = 0;
		DeviceBuffer<uint8_t> d_chunkFlagsScratch_;
		DeviceBuffer<uint8_t> d_pressureAccFluidParticleFlags_;
		DeviceBuffer<uint32_t> d_pressureAccChunkIdxs_;
		uint32_t N_pressureAccChunks_ = 0;

		// reusable device scratch for particle statistics
		mutable DeviceBuffer<uint32_t> d_nbrCountHist_;
		mutable DeviceBuffer<uint32_t> d_nbrCountHistChunk_;
		mutable DeviceBuffer<GPU::NeighborCountStats> d_nbrCountStats_;
		mutable GPU::NeighborCountStats h_nbrCountStats_{};
		mutable std::vector<uint32_t> h_nbrCountHist_;
		mutable Stats::StatisticsPartial statisticsPartialScratch_;

		// scratch for density stats reduction, ceil(N_F / 256) entries -> one result
		mutable DeviceBuffer<GPU::DensityStats> d_densityStatsPartials_;
		mutable DeviceBuffer<GPU::DensityStats> d_densityStats_;
		mutable GPU::DensityStats h_densityStats_;
		// scratch for velocity stats reduction, ceil(N_F / 256) entries -> one result
		mutable DeviceBuffer<GPU::VelocityStats> d_velocityStatsPartials_;
		mutable DeviceBuffer<GPU::VelocityStats> d_velocityStats_;
		mutable GPU::VelocityStats h_velocityStats_;

		// scratch for pressure solver error sums, ceil(N_F / 256) entries -> one result
		DeviceBuffer<PressureSolveErrorSums> d_pressureSolveErrorSumsPartials_;
		DeviceBuffer<PressureSolveErrorSums> d_pressureSolveErrorSums_;
		// pinned host copy of the error sums, read back while the next pressure acceleration runs
		PressureSolveErrorSums* h_pressureSolveErrorSums_ = nullptr;
		cudaEvent_t errorSumsReadback_ = nullptr;
		// device time stamps around the outer pressure acceleration that runs during the error reduction
		cudaEvent_t errorReductionOuterBegin_ = nullptr;
		cudaEvent_t errorReductionOuterEnd_ = nullptr;
		// pinned host copy of the device sums behind the contact report
		struct RigidContactReadback
		{
			double errorSum = 0.0;
			unsigned long long N_contacts = 0;
			uint32_t errorFlags = 0;
		};
		RigidContactReadback* h_rigidContactReadback_ = nullptr;

		// re-usable host staging buffers for export snapshot packing
		// (reduces per-export allocations and allocator overhead)
		mutable std::vector<uint16_t> h_expNbrCountFF_;
		mutable std::vector<uint16_t> h_expNbrCountFB_;
		mutable std::vector<uint16_t> h_expNbrCountFR_;
		mutable std::vector<uint64_t> h_expNbrChunkOffsetsFF_;
		mutable std::vector<uint32_t> h_expNbrChunkBaseIdxFF_;
		mutable std::vector<uint32_t> h_expNbrChunkBaseIdx2FF_;
		mutable std::vector<uint8_t> h_expNbrChunkFormatFF_;
		mutable std::vector<uint16_t> h_expNbrListDelta16FF_;
		mutable std::vector<uint32_t> h_expNbrListAbs32FF_;
		mutable std::vector<float> h_expXPosF_;
		mutable std::vector<float> h_expYPosF_;
		mutable std::vector<float> h_expZPosF_;
		mutable std::vector<float> h_expXVelF_;
		mutable std::vector<float> h_expYVelF_;
		mutable std::vector<float> h_expZVelF_;
		mutable std::vector<uint8_t> h_expSurfaceFlagsScratch_;
		mutable std::vector<uint8_t> h_expNearSurfaceFlagsScratch_;

		// host copies behind the distributed particle views
		mutable Sync::FluidParticles h_viewParticlesF_;
		mutable Sync::BoundaryParticles h_viewParticlesB_;
		mutable Sync::RigidParticles h_viewParticlesR_;
		mutable std::vector<float> h_viewXPosR_, h_viewYPosR_, h_viewZPosR_;

		// operation benchmarking order
		Bench::BenchOpList benchOps_ = Bench::MakeDefaultSimBenchOps();

		// pack rigid body state metadata into host snapshot (for both CUDA-OpenGL interop path and otherwise)
		void PackVisualRigidBodyState(Sync::VisualSnapshot& snap) const;

		// --- [ rigid bodies ] ----------------------------------------------------------------------

		void UpdateRigidParticles(bool predicted = false);

		void PredictRigidBodies(float timeStep);

		void PredictRigidParticleVelocities();

		void IntegrateRigidBodies(float timeStep);

		// --- [ rigid contacts ] --------------------------------------------------------------------

		void SolveRigidContacts(const SimParams& params);

		// builds the contact work of the step with its source term, returns false without any rigid contact
		bool PrepareRigidContacts(const SimParams& params);

		// one contact iteration up to the device error sum, interlinked with fluid pressure loads plus accelerations
		void IterateRigidContacts(const SimParams& params, bool interlinked);

		// one relaxed Jacobi update of the contact pressures
		void UpdateRigidContactPressures();

		// sets the final contact loads plus their friction forces, then adds them to the body loads
		void FinishRigidContacts(const SimParams& params, bool previouslyConverged);

		// sets the contact loads of the current contact pressures, then the rigid particle velocity changes they cause
		void ComputeRigidContactLoads(const SimParams& params, bool addFluidPressureForces);

		// sets the contact density errors of the predicted or the contact velocities, sums them on the device
		void ComputeRigidContactDensityError(const SimParams& params, bool predicted);

		// queues the host copy of the device sums behind the contact report
		void QueueRigidContactReportReadback();

		// sets the contact report from the host copy, once the stream has passed the queued readback
		void ReadRigidContactReport(const SimParams& params);

		// device pointers of the contact neighbor lists of the step
		GPU::RigidBoundaryContactNeighbors ViewRigidBoundaryContactNeighbors();

		// reserves the redistribution growth slack of every fluid field before the first distributed step
		void ReserveFluidParticleFieldsForRedistribution();
		void ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(bool computeFirstHaloLayerPressAcc);
		void BuildDistributedSolverChunkIdxs(bool computeFirstHaloLayerPressAcc);

		// routes the owned particles at the given device positions to their new owner and halo ranks,
		// grouped into the send segments of the given storage with the compaction moves of the following mutation
		bool RouteOwnedParticlesOnDevice(
			const float* xPos, const float* yPos, const float* zPos,
			uint32_t N_owned,
			PayloadSegmentDeviceStorage& payloads,
			std::span<uint32_t> N_particles_ByRouteBucket,
			const char* particleTypeName,
			std::string* failMsg);

		// counts the owned particles at the given device positions per repartition profile bin
		void AccumulateRepartitionProfileOnDevice(
			const float* xPos, const float* yPos, const float* zPos,
			uint32_t N_owned,
			const Dist::ParticleWeightView& weights,
			const Dist::DomainDecompProfileBinning& binning,
			std::vector<uint64_t>& profileByUnit,
			const char* particleTypeName);

		// sorts the entries of one solver sync side and splits them into the peer-major list of each halo extent
		// (returns false on duplicate IDs within a peer slice)
		bool BuildFluidSolverSyncSideLists(
			uint32_t N_entries,
			uint32_t N_peers,
			bool isSendSide,
			Dist::FluidSolverSyncListOutput& output);

		// packs the send slots of up to three fields, interleaved per particle, and starts their halo exchange
		void BeginFluidFieldSync(
			const std::array<float*, 3>& fields,
			uint32_t N_fields,
			Base::DistHaloMode haloExtent,
			FluidSolverSyncPhase phase);

		// waits for the pending halo exchange and writes the received values into the halo slots
		// (the device time of the inner kernels launched since the begin is added to innerOp instead of the exchange)
		void EndFluidFieldSync(Bench::BenchOp innerOp);

		// times one stage of a simulation step
		// (serial steps stamp the stage ends on the device, distributed steps sync and use the host timers)
		void BeginStageBench(Bench::BenchOp op);
		void EndStageBench(Bench::BenchOp op);
		void FlushStageBench();

		// overwrites halo flags with the values held by their owning ranks
		void SynchronizeFluidParticleFlagsToHalos(
			std::vector<uint8_t>& flags,
			Base::DistHaloMode haloExtent,
			I_DistributedFluidSolverSync& distributedFluidSolverSync) const;

		// packs local particles into an export snapshot, restricted to the owned particles if a solver sync is given
		void PackLocalExportSnapshot(
			Sync::ExportSnapshot& snap,
			const SimParams& simParams,
			bool includeB,
			std::optional<uint64_t> meshIdBeginB,
			I_DistributedFluidSolverSync* distributedFluidSolverSync) const;

		// copies the device particle data into host particle containers sized for it (without stream sync)
		void CopyFluidParticlesToHost(Sync::FluidParticles& F) const;
		void CopyBoundaryParticlesToHost(Sync::BoundaryParticles& B) const;
		void CopyRigidParticlesToHost(Sync::RigidParticles& R) const;

		// computes rank-local statistics for all particles or active distributed particles,
		// so records can be finalized locally OR aggregated across ranks before finalization
		void ComputeStatisticsPartial(
			Stats::StatisticsPartial& partial,
			const SimParams& simParams,
			bool ownedOnly) const;

		// resizes all device buffers when particle counts change
		// (does not preserve data)
		void EnsureCapacity(uint32_t N_newF, uint32_t N_newB, bool force = false)
		{
			(void)CheckedLocalParticleCount(N_newF, "GPU fluid capacity");
			(void)CheckedLocalParticleCount(N_newB, "GPU boundary capacity");

			const uint32_t N_newChunks = GPU::SellChunkNumTotal(N_newF);
			const bool needOverflow = d_nbrOverflowFlag_.Size() != 1;
			const bool needParticlesF = force || N_newF != N_F_ ||
				d_idF_.Size() != N_newF ||
				d_xPosF_.Size() != N_newF || d_yPosF_.Size() != N_newF || d_zPosF_.Size() != N_newF ||
				d_xVelF_.Size() != N_newF || d_yVelF_.Size() != N_newF || d_zVelF_.Size() != N_newF ||
				d_xVelPredF_.Size() != N_newF || d_yVelPredF_.Size() != N_newF || d_zVelPredF_.Size() != N_newF ||
				d_xAccPressF_.Size() != N_newF || d_yAccPressF_.Size() != N_newF || d_zAccPressF_.Size() != N_newF ||
				d_sourceTermF_.Size() != N_newF || d_diagElemF_.Size() != N_newF ||
				d_pressureF_.Size() != N_newF || d_densityF_.Size() != N_newF ||
				d_nbrCountFF_.Size() != N_newF || d_nbrCountFB_.Size() != N_newF || d_nbrCountFR_.Size() != N_newF ||
				d_nbrChunkMaxCountFF_.Size() != N_newChunks || d_nbrChunkMaxCountFB_.Size() != N_newChunks || d_nbrChunkMaxCountFR_.Size() != N_newChunks ||
				d_nbrChunkBaseIdxFF_.Size() != N_newChunks || d_nbrChunkBaseIdxFB_.Size() != N_newChunks || d_nbrChunkBaseIdxFR_.Size() != N_newChunks ||
				d_nbrChunkBaseIdx2FF_.Size() != N_newChunks ||
				d_nbrChunkFormatFF_.Size() != N_newChunks || d_nbrChunkFormatFB_.Size() != N_newChunks || d_nbrChunkFormatFR_.Size() != N_newChunks ||
				d_nbrChunkOffsetsFF_.Size() != static_cast<uint64_t>(N_newChunks) + 1 ||
				d_nbrChunkOffsetsFB_.Size() != static_cast<uint64_t>(N_newChunks) + 1 ||
				d_nbrChunkOffsetsFR_.Size() != static_cast<uint64_t>(N_newChunks) + 1;
			const bool needParticlesB = force || N_newB != N_B_ ||
				d_idB_.Size() != N_newB ||
				d_xPosB_.Size() != N_newB || d_yPosB_.Size() != N_newB || d_zPosB_.Size() != N_newB ||
				d_volB_.Size() != N_newB || d_psiB_.Size() != N_newB;
			if (!(needParticlesF || needParticlesB || needOverflow)) { return; }

			N_F_ = N_newF;
			N_B_ = N_newB;
			d_idF_.Resize(N_F_);
			d_xPosF_.Resize(N_F_); d_yPosF_.Resize(N_F_); d_zPosF_.Resize(N_F_);
			d_xVelF_.Resize(N_F_); d_yVelF_.Resize(N_F_); d_zVelF_.Resize(N_F_);
			d_xVelPredF_.Resize(N_F_); d_yVelPredF_.Resize(N_F_); d_zVelPredF_.Resize(N_F_);
			d_xAccPressF_.Resize(N_F_); d_yAccPressF_.Resize(N_F_); d_zAccPressF_.Resize(N_F_);
			d_sourceTermF_.Resize(N_F_); d_diagElemF_.Resize(N_F_);
			d_pressureF_.Resize(N_F_); d_densityF_.Resize(N_F_);

			d_idB_.Resize(N_B_);
			d_xPosB_.Resize(N_B_); d_yPosB_.Resize(N_B_); d_zPosB_.Resize(N_B_);
			d_volB_.Resize(N_B_); d_psiB_.Resize(N_B_);

			d_nbrCountFF_.Resize(N_F_); d_nbrCountFB_.Resize(N_F_); d_nbrCountFR_.Resize(N_F_);
			d_nbrChunkMaxCountFF_.Resize(N_newChunks); d_nbrChunkMaxCountFB_.Resize(N_newChunks); d_nbrChunkMaxCountFR_.Resize(N_newChunks);
			d_nbrChunkBaseIdxFF_.Resize(N_newChunks); d_nbrChunkBaseIdxFB_.Resize(N_newChunks); d_nbrChunkBaseIdxFR_.Resize(N_newChunks);
			d_nbrChunkBaseIdx2FF_.Resize(N_newChunks);
			d_nbrChunkFormatFF_.Resize(N_newChunks); d_nbrChunkFormatFB_.Resize(N_newChunks); d_nbrChunkFormatFR_.Resize(N_newChunks);
			d_nbrChunkOffsetsFF_.Resize(static_cast<uint64_t>(N_newChunks) + 1);
			d_nbrChunkOffsetsFB_.Resize(static_cast<uint64_t>(N_newChunks) + 1);
			d_nbrChunkOffsetsFR_.Resize(static_cast<uint64_t>(N_newChunks) + 1);
			d_nbrOverflowFlag_.Resize(1);
		}

		void EnsureRigidCapacity(
			uint32_t N_newRB, uint32_t N_newR, bool force = false)
		{
			(void)CheckedLocalParticleCount(N_newR, "GPU rigid capacity");

			const bool needRigidBodies = force || N_newRB != N_RB_ ||
				d_idRB_.Size() != N_newRB ||
				d_particleOffsetsR_ByBody_.Size() != static_cast<uint64_t>(N_newRB) + 1 ||
				d_rigidParticleCountRB_.Size() != N_newRB ||
				d_xCMRB_.Size() != N_newRB || d_yCMRB_.Size() != N_newRB || d_zCMRB_.Size() != N_newRB ||
				d_xVelRB_.Size() != N_newRB || d_yVelRB_.Size() != N_newRB || d_zVelRB_.Size() != N_newRB ||
				d_xOmegaRB_.Size() != N_newRB || d_yOmegaRB_.Size() != N_newRB || d_zOmegaRB_.Size() != N_newRB ||
				d_xAngMomRB_.Size() != N_newRB || d_yAngMomRB_.Size() != N_newRB || d_zAngMomRB_.Size() != N_newRB ||
				d_xForceRB_.Size() != N_newRB || d_yForceRB_.Size() != N_newRB || d_zForceRB_.Size() != N_newRB ||
				d_xTorqueRB_.Size() != N_newRB || d_yTorqueRB_.Size() != N_newRB || d_zTorqueRB_.Size() != N_newRB ||
				d_a00RB_.Size() != N_newRB || d_a01RB_.Size() != N_newRB || d_a02RB_.Size() != N_newRB ||
				d_a10RB_.Size() != N_newRB || d_a11RB_.Size() != N_newRB || d_a12RB_.Size() != N_newRB ||
				d_a20RB_.Size() != N_newRB || d_a21RB_.Size() != N_newRB || d_a22RB_.Size() != N_newRB ||
				d_massRB_.Size() != N_newRB || d_massInvRB_.Size() != N_newRB || d_stopTimeLeftRB_.Size() != N_newRB ||
				d_thrustAxisRB_.Size() != N_newRB || d_targetVelRB_.Size() != N_newRB || d_maxThrustAccelRB_.Size() != N_newRB ||
				d_iBodyInv00RB_.Size() != N_newRB || d_iBodyInv01RB_.Size() != N_newRB || d_iBodyInv02RB_.Size() != N_newRB ||
				d_iBodyInv10RB_.Size() != N_newRB || d_iBodyInv11RB_.Size() != N_newRB || d_iBodyInv12RB_.Size() != N_newRB ||
				d_iBodyInv20RB_.Size() != N_newRB || d_iBodyInv21RB_.Size() != N_newRB || d_iBodyInv22RB_.Size() != N_newRB;
			const bool needParticlesR = force || N_newR != N_R_ ||
				d_idR_.Size() != N_newR || d_bodyIdR_.Size() != N_newR ||
				d_particleLocalIdxsR_ByBody_.Size() != N_newR ||
				d_xPosR_.Size() != N_newR || d_yPosR_.Size() != N_newR || d_zPosR_.Size() != N_newR ||
				d_xPosRelR_.Size() != N_newR || d_yPosRelR_.Size() != N_newR || d_zPosRelR_.Size() != N_newR ||
				d_xVelR_.Size() != N_newR || d_yVelR_.Size() != N_newR || d_zVelR_.Size() != N_newR ||
				d_xVelPredR_.Size() != N_newR || d_yVelPredR_.Size() != N_newR || d_zVelPredR_.Size() != N_newR ||
				d_xForceR_.Size() != N_newR || d_yForceR_.Size() != N_newR || d_zForceR_.Size() != N_newR ||
				d_volR_.Size() != N_newR || d_psiR_.Size() != N_newR ||
				d_nbrCountRF_.Size() != N_newR || d_nbrCountRB_.Size() != N_newR ||
				d_nbrCountRR_.Size() != N_newR ||
				d_nbrChunkOffsetsRF_.Size() != static_cast<uint64_t>(GPU::SellChunkNumTotal(N_newR)) + 1 ||
				d_nbrChunkOffsetsRB_.Size() != static_cast<uint64_t>(GPU::SellChunkNumTotal(N_newR)) + 1 ||
				d_nbrChunkOffsetsRR_.Size() != static_cast<uint64_t>(GPU::SellChunkNumTotal(N_newR)) + 1;
			if (!(needRigidBodies || needParticlesR)) { return; }

			N_RB_ = N_newRB;
			N_R_ = N_newR;
			d_idR_.Resize(N_R_); d_bodyIdR_.Resize(N_R_);
			d_xPosR_.Resize(N_R_); d_yPosR_.Resize(N_R_); d_zPosR_.Resize(N_R_);
			d_xPosRelR_.Resize(N_R_); d_yPosRelR_.Resize(N_R_); d_zPosRelR_.Resize(N_R_);
			d_xVelR_.Resize(N_R_); d_yVelR_.Resize(N_R_); d_zVelR_.Resize(N_R_);
			d_xVelPredR_.Resize(N_R_); d_yVelPredR_.Resize(N_R_); d_zVelPredR_.Resize(N_R_);
			d_xForceR_.Resize(N_R_); d_yForceR_.Resize(N_R_); d_zForceR_.Resize(N_R_);
			d_volR_.Resize(N_R_); d_psiR_.Resize(N_R_);
			d_nbrCountRF_.Resize(N_R_); d_nbrCountRB_.Resize(N_R_); d_nbrCountRR_.Resize(N_R_);
			const uint32_t N_chunksR = GPU::SellChunkNumTotal(N_R_);
			d_nbrChunkMaxCountRF_.Resize(N_chunksR); d_nbrChunkMaxCountRB_.Resize(N_chunksR); d_nbrChunkMaxCountRR_.Resize(N_chunksR);
			d_nbrChunkBaseIdxRF_.Resize(N_chunksR); d_nbrChunkBaseIdxRB_.Resize(N_chunksR); d_nbrChunkBaseIdxRR_.Resize(N_chunksR);
			d_nbrChunkFormatRF_.Resize(N_chunksR); d_nbrChunkFormatRB_.Resize(N_chunksR); d_nbrChunkFormatRR_.Resize(N_chunksR);
			d_nbrChunkOffsetsRF_.Resize(static_cast<uint64_t>(N_chunksR) + 1);
			d_nbrChunkOffsetsRB_.Resize(static_cast<uint64_t>(N_chunksR) + 1);
			d_nbrChunkOffsetsRR_.Resize(static_cast<uint64_t>(N_chunksR) + 1);

			d_idRB_.Resize(N_RB_);
			d_particleOffsetsR_ByBody_.Resize(static_cast<uint64_t>(N_RB_) + 1);
			d_particleLocalIdxsR_ByBody_.Resize(N_R_);
			d_rigidParticleCountRB_.Resize(N_RB_);
			d_xCMRB_.Resize(N_RB_); d_yCMRB_.Resize(N_RB_); d_zCMRB_.Resize(N_RB_);
			d_xVelRB_.Resize(N_RB_); d_yVelRB_.Resize(N_RB_); d_zVelRB_.Resize(N_RB_);
			d_xOmegaRB_.Resize(N_RB_); d_yOmegaRB_.Resize(N_RB_); d_zOmegaRB_.Resize(N_RB_);
			d_xAngMomRB_.Resize(N_RB_); d_yAngMomRB_.Resize(N_RB_); d_zAngMomRB_.Resize(N_RB_);
			d_xForceRB_.Resize(N_RB_); d_yForceRB_.Resize(N_RB_); d_zForceRB_.Resize(N_RB_);
			d_xTorqueRB_.Resize(N_RB_); d_yTorqueRB_.Resize(N_RB_); d_zTorqueRB_.Resize(N_RB_);
			d_a00RB_.Resize(N_RB_); d_a01RB_.Resize(N_RB_); d_a02RB_.Resize(N_RB_);
			d_a10RB_.Resize(N_RB_); d_a11RB_.Resize(N_RB_); d_a12RB_.Resize(N_RB_);
			d_a20RB_.Resize(N_RB_); d_a21RB_.Resize(N_RB_); d_a22RB_.Resize(N_RB_);
			d_massRB_.Resize(N_RB_); d_massInvRB_.Resize(N_RB_); d_stopTimeLeftRB_.Resize(N_RB_);
			d_thrustAxisRB_.Resize(N_RB_); d_targetVelRB_.Resize(N_RB_); d_maxThrustAccelRB_.Resize(N_RB_);
			d_iBodyInv00RB_.Resize(N_RB_); d_iBodyInv01RB_.Resize(N_RB_); d_iBodyInv02RB_.Resize(N_RB_);
			d_iBodyInv10RB_.Resize(N_RB_); d_iBodyInv11RB_.Resize(N_RB_); d_iBodyInv12RB_.Resize(N_RB_);
			d_iBodyInv20RB_.Resize(N_RB_); d_iBodyInv21RB_.Resize(N_RB_); d_iBodyInv22RB_.Resize(N_RB_);
		}

		void EnsureRigidReducePartialsCapacity(const uint32_t N_workR)
		{
			const uint64_t N_partials = GPU::RigidReducePartialCount(N_workR, N_RB_);
			if (d_rigidReducePartials_.Size() < N_partials) { d_rigidReducePartials_.Resize(N_partials); }
		}

		// turns temporary count-query output into compressed SELL32 metadata
		// and ensures list-storage capacity for the fill-query.
		void FinalizeNeighborLists_Count();

		void EnsureNsSharedScratchCapacity(const uint64_t N_requiredBytes)
		{
			if (N_requiredBytes <= d_nsSharedScratch_.Size()) { return; }

			const uint64_t capacity = Sim::CheckedCapacityWithSlack(
				N_requiredBytes,
				Base::ExtraPercent(
					N_requiredBytes,
					extraAllocCapacityPct_),
				std::numeric_limits<uint64_t>::max(),
				"GPU neighbor-search scratch reserve");
			// (the inverted re-order sits in the scratch and is lost with the old allocation)
			d_newFluidLocalIdx_FromOldLocalIdx_ = nullptr;
			GPU::StreamSync(stream_);
			d_nsSharedScratch_.Resize(capacity);
		}
	};

} // namespace Sim

#endif
