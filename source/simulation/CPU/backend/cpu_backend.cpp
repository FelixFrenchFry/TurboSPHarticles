// cpu_backend.cpp

// external
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <glm/exponential.hpp>
#include <glm/vec3.hpp>
#include <limits>
#include <span>
#include <stdexcept>
#include <spdlog/spdlog.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

// internal
#include "source/base/helpers.h"
#include "source/base/parallel_checks.h"
#include "source/simulation/CPU/simd.h"
#include "source/simulation/distributed/particle_routing.h"
#include "source/simulation/distributed/repartition_profile_accumulation.h"
#include "cpu_backend.h"
#include "neighbor_lists.h"
#include "neighbor_search.h"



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

	constexpr float RigidOrthonormalEps = 1e-12f;

	float Dot3(
		const float ax, const float ay, const float az,
		const float bx, const float by, const float bz)
	{
		return std::fmaf(ax, bx, std::fmaf(ay, by, az * bz));
	}

	float Length3(const float x, const float y, const float z)
	{
		return std::sqrt(Dot3(x, y, z, x, y, z));
	}

	void Normalize3(float& x, float& y, float& z)
	{
		const float len = Length3(x, y, z);
		if (len <= RigidOrthonormalEps || !std::isfinite(len))
		{
			throw std::runtime_error("Degenerate CPU rigid body orientation.");
		}

		const float lenInv = 1.0f / len;
		x *= lenInv;
		y *= lenInv;
		z *= lenInv;
	}

	struct RigidForceTorqueAccum
	{
		float xForce = 0.0f;
		float yForce = 0.0f;
		float zForce = 0.0f;
		float xTorque = 0.0f;
		float yTorque = 0.0f;
		float zTorque = 0.0f;

		void Add(const RigidForceTorqueAccum& rhs)
		{
			xForce += rhs.xForce;
			yForce += rhs.yForce;
			zForce += rhs.zForce;
			xTorque += rhs.xTorque;
			yTorque += rhs.yTorque;
			zTorque += rhs.zTorque;
		}
	};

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

} // namespace anonymous

// ---------------------------------------------------------------------------------------------------

SimBackend_CPU::SimBackend_CPU(
	Bench::BenchmarksTracker& benchmarksTracker)
	: benchmarksTracker_{ benchmarksTracker }
{
	affinityParts_ = std::make_unique<StepAffinityPartitioners>();

	neighborSearch_ = std::make_unique<NeighborSearch_CellLinkedList_Compact_CPU>(*this);
	neighborSearch_->Init();

	neighborList_ = std::make_unique<NeighborLists_ChunkedSELL_AdaptCompress_CPU>();
}

SimBackend_CPU::~SimBackend_CPU() = default;

void SimBackend_CPU::PullFromUniversalSimState(
	Sync::UniversalSimState& src, const SimParams& params)
{
	affinityParts_ = std::make_unique<StepAffinityPartitioners>(); // reset mapping
	distributedFluidSolverSync_ = nullptr;
	useDistributedParticleLayout_ = false;
	N_ownedF_ = 0;
	N_ownedB_ = 0;
	N_ownedR_ = 0;
	outerFluidParticleLocalIdxs_.clear();
	pressureAccFluidParticleFlags_.clear();
	pressureAccChunkIdxs_.clear();
	innerFluidChunkIdxs_.clear();
	outerFluidChunkIdxs_.clear();
	particleOffsetsR_ByBody_.clear();
	particleLocalIdxsR_ByBody_.clear();
	rigidContactReport_ = {};
	xPosRelWorldR_.clear();
	yPosRelWorldR_.clear();
	zPosRelWorldR_.clear();
	xVelContactR_.clear();
	yVelContactR_.clear();
	zVelContactR_.clear();
	xForceContactR_.clear();
	yForceContactR_.clear();
	zForceContactR_.clear();
	densityContactR_.clear();
	diagElemContactR_.clear();
	pressureContactR_.clear();
	sourceTermContactR_.clear();
	densityErrorContactR_.clear();
	jacobiOmegaContactR_.clear();
	densityContactB_.clear();
	diagElemContactB_.clear();
	pressureContactB_.clear();
	sourceTermContactB_.clear();
	densityErrorContactB_.clear();
	jacobiOmegaContactB_.clear();
	iWorldInv00RB_.clear();
	iWorldInv01RB_.clear();
	iWorldInv02RB_.clear();
	iWorldInv10RB_.clear();
	iWorldInv11RB_.clear();
	iWorldInv12RB_.clear();
	iWorldInv20RB_.clear();
	iWorldInv21RB_.clear();
	iWorldInv22RB_.clear();
	xForceContactRB_.clear();
	yForceContactRB_.clear();
	zForceContactRB_.clear();
	xTorqueContactRB_.clear();
	yTorqueContactRB_.clear();
	zTorqueContactRB_.clear();
	rigidBoundaryContactNeighbors_.Clear();
	newFluidLocalIdx_FromOldLocalIdx_.clear();
	chunkFlagsScratch_.clear();
	solverSyncSendLocalIdxsF_[0].clear();
	solverSyncSendLocalIdxsF_[1].clear();
	solverSyncRecvLocalIdxsF_[0].clear();
	solverSyncRecvLocalIdxsF_[1].clear();
	useDistributedStepWork_ = false;
	integrateRigidBodies_ = true;
	applyRigidBodyExternalForces_ = true;

	auto& F = src.particlesF;
	auto& B = src.particlesB;
	auto& R = src.particlesR;
	auto& RB = src.rigidBodies;
	(void)CheckedLocalParticleCount(F.N_, "CPU fluid state");
	(void)CheckedLocalParticleCount(B.N_, "CPU boundary state");
	(void)CheckedLocalParticleCount(R.N_, "CPU rigid state");
	N_F_ = F.N_;
	N_B_ = B.N_;
	N_R_ = R.N_;
	N_RB_ = RB.N_;
	simStep_ = src.step;
	simTime_ = src.time;
	F.ensureParticleIdsPresent();
	B.ensureParticleIdsPresent();
	B.ensureBoundaryCoefficientsPresent(params.massB, params.restDensity);
	R.ensureParticleIdsPresent();
	R.ensureRigidCoefficientsPresent(params.massB, params.restDensity);
	RB.ensureRigidBodyIdsPresent();

	// (no resize, because it is included in the transfer operations)

	// transfer to backend fluid data structures
	idF_ = std::move(F.id);
	xPosF_ = std::move(F.xPos);
	yPosF_ = std::move(F.yPos);
	zPosF_ = std::move(F.zPos);
	xVelF_ = std::move(F.xVel);
	yVelF_ = std::move(F.yVel);
	zVelF_ = std::move(F.zVel);
	xVelPredF_ = std::move(F.xVelPred);
	yVelPredF_ = std::move(F.yVelPred);
	zVelPredF_ = std::move(F.zVelPred);
	xAccPressF_ = std::move(F.xAccPress);
	yAccPressF_ = std::move(F.yAccPress);
	zAccPressF_ = std::move(F.zAccPress);
	sourceTermF_ = std::move(F.sourceTerm);
	diagElemF_ = std::move(F.diagElem);
	pressureF_ = std::move(F.pressure);
	densityF_ = std::move(F.density);

	// transfer to backend boundary data structures
	idB_ = std::move(B.id);
	xPosB_ = std::move(B.xPos);
	yPosB_ = std::move(B.yPos);
	zPosB_ = std::move(B.zPos);
	volB_ = std::move(B.volB);
	psiB_ = std::move(B.psiB);

	// transfer to backend rigid particle data structures
	idR_ = std::move(R.id);
	bodyIdR_ = std::move(R.bodyId);
	xPosR_.resize(N_R_);
	yPosR_.resize(N_R_);
	zPosR_.resize(N_R_);
	xPosRelR_ = std::move(R.xPosRel);
	yPosRelR_ = std::move(R.yPosRel);
	zPosRelR_ = std::move(R.zPosRel);
	xVelR_.resize(N_R_);
	yVelR_.resize(N_R_);
	zVelR_.resize(N_R_);
	xForceR_.assign(N_R_, 0.0f);
	yForceR_.assign(N_R_, 0.0f);
	zForceR_.assign(N_R_, 0.0f);
	volR_ = std::move(R.volR);
	psiR_ = std::move(R.psiR);

	// transfer to backend rigid body data structures
	idRB_ = std::move(RB.id);
	rigidParticleCountRB_ = std::move(RB.rigidParticleCount);
	xCMRB_ = std::move(RB.xCM);
	yCMRB_ = std::move(RB.yCM);
	zCMRB_ = std::move(RB.zCM);
	xVelRB_ = std::move(RB.xVel);
	yVelRB_ = std::move(RB.yVel);
	zVelRB_ = std::move(RB.zVel);
	xOmegaRB_ = std::move(RB.xOmega);
	yOmegaRB_ = std::move(RB.yOmega);
	zOmegaRB_ = std::move(RB.zOmega);
	xAngMomRB_ = std::move(RB.xAngMom);
	yAngMomRB_ = std::move(RB.yAngMom);
	zAngMomRB_ = std::move(RB.zAngMom);

	xForceRB_.assign(N_RB_, 0.0f);
	yForceRB_.assign(N_RB_, 0.0f);
	zForceRB_.assign(N_RB_, 0.0f);
	xTorqueRB_.assign(N_RB_, 0.0f);
	yTorqueRB_.assign(N_RB_, 0.0f);
	zTorqueRB_.assign(N_RB_, 0.0f);

	a00RB_ = std::move(RB.a00);
	a01RB_ = std::move(RB.a01);
	a02RB_ = std::move(RB.a02);
	a10RB_ = std::move(RB.a10);
	a11RB_ = std::move(RB.a11);
	a12RB_ = std::move(RB.a12);
	a20RB_ = std::move(RB.a20);
	a21RB_ = std::move(RB.a21);
	a22RB_ = std::move(RB.a22);
	massRB_ = std::move(RB.mass);
	massInvRB_ = std::move(RB.massInv);
	stopTimeLeftRB_ = std::move(RB.stopTimeLeft);
	thrustAxisRB_ = std::move(RB.thrustAxis);
	targetVelRB_ = std::move(RB.targetVel);
	maxThrustAccelRB_ = std::move(RB.maxThrustAccel);
	iBodyInv00RB_ = std::move(RB.iBodyInv00);
	iBodyInv01RB_ = std::move(RB.iBodyInv01);
	iBodyInv02RB_ = std::move(RB.iBodyInv02);
	iBodyInv10RB_ = std::move(RB.iBodyInv10);
	iBodyInv11RB_ = std::move(RB.iBodyInv11);
	iBodyInv12RB_ = std::move(RB.iBodyInv12);
	iBodyInv20RB_ = std::move(RB.iBodyInv20);
	iBodyInv21RB_ = std::move(RB.iBodyInv21);
	iBodyInv22RB_ = std::move(RB.iBodyInv22);

	F = {};
	B = {};
	R = {};
	RB = {};

	// initialize derived rigid state and neighbor storage
	UpdateRigidParticles();
	neighborList_->Resize(N_F_, N_B_, N_R_, params);
}

void SimBackend_CPU::PushToUniversalSimState(
	Sync::UniversalSimState& dst,
	const bool backendWillBeRetired)
{
	auto& F = dst.particlesF;
	auto& B = dst.particlesB;
	auto& R = dst.particlesR;
	auto& RB = dst.rigidBodies;
	F.N_ = N_F_;
	B.N_ = N_B_;
	R.N_ = N_R_;
	RB.N_ = N_RB_;
	dst.step = simStep_;
	dst.time = simTime_;

	const auto transferField = [backendWillBeRetired](auto& dstField, auto& srcField)
	{
		if (backendWillBeRetired)
		{
			dstField = std::move(srcField);
		}
		else
		{
			dstField = srcField;
		}
	};

	// (no resize, because it is included in the transfer operations)

	// transfer from backend fluid data structures
	transferField(F.id, idF_);
	transferField(F.xPos, xPosF_);
	transferField(F.yPos, yPosF_);
	transferField(F.zPos, zPosF_);
	transferField(F.xVel, xVelF_);
	transferField(F.yVel, yVelF_);
	transferField(F.zVel, zVelF_);
	transferField(F.xVelPred, xVelPredF_);
	transferField(F.yVelPred, yVelPredF_);
	transferField(F.zVelPred, zVelPredF_);
	transferField(F.xAccPress, xAccPressF_);
	transferField(F.yAccPress, yAccPressF_);
	transferField(F.zAccPress, zAccPressF_);
	transferField(F.sourceTerm, sourceTermF_);
	transferField(F.diagElem, diagElemF_);
	transferField(F.pressure, pressureF_);
	transferField(F.density, densityF_);

	// transfer from backend boundary data structures
	transferField(B.id, idB_);
	transferField(B.xPos, xPosB_);
	transferField(B.yPos, yPosB_);
	transferField(B.zPos, zPosB_);
	transferField(B.volB, volB_);
	transferField(B.psiB, psiB_);

	// transfer from backend rigid particle data structures
	transferField(R.id, idR_);
	transferField(R.bodyId, bodyIdR_);
	transferField(R.xPosRel, xPosRelR_);
	transferField(R.yPosRel, yPosRelR_);
	transferField(R.zPosRel, zPosRelR_);
	transferField(R.volR, volR_);
	transferField(R.psiR, psiR_);

	// transfer from backend rigid body data structures
	transferField(RB.id, idRB_);
	transferField(RB.rigidParticleCount, rigidParticleCountRB_);
	transferField(RB.xCM, xCMRB_);
	transferField(RB.yCM, yCMRB_);
	transferField(RB.zCM, zCMRB_);
	transferField(RB.xVel, xVelRB_);
	transferField(RB.yVel, yVelRB_);
	transferField(RB.zVel, zVelRB_);
	transferField(RB.xOmega, xOmegaRB_);
	transferField(RB.yOmega, yOmegaRB_);
	transferField(RB.zOmega, zOmegaRB_);
	transferField(RB.xAngMom, xAngMomRB_);
	transferField(RB.yAngMom, yAngMomRB_);
	transferField(RB.zAngMom, zAngMomRB_);
	transferField(RB.a00, a00RB_);
	transferField(RB.a01, a01RB_);
	transferField(RB.a02, a02RB_);
	transferField(RB.a10, a10RB_);
	transferField(RB.a11, a11RB_);
	transferField(RB.a12, a12RB_);
	transferField(RB.a20, a20RB_);
	transferField(RB.a21, a21RB_);
	transferField(RB.a22, a22RB_);
	transferField(RB.mass, massRB_);
	transferField(RB.massInv, massInvRB_);
	transferField(RB.stopTimeLeft, stopTimeLeftRB_);
	transferField(RB.thrustAxis, thrustAxisRB_);
	transferField(RB.targetVel, targetVelRB_);
	transferField(RB.maxThrustAccel, maxThrustAccelRB_);
	transferField(RB.iBodyInv00, iBodyInv00RB_);
	transferField(RB.iBodyInv01, iBodyInv01RB_);
	transferField(RB.iBodyInv02, iBodyInv02RB_);
	transferField(RB.iBodyInv10, iBodyInv10RB_);
	transferField(RB.iBodyInv11, iBodyInv11RB_);
	transferField(RB.iBodyInv12, iBodyInv12RB_);
	transferField(RB.iBodyInv20, iBodyInv20RB_);
	transferField(RB.iBodyInv21, iBodyInv21RB_);
	transferField(RB.iBodyInv22, iBodyInv22RB_);
}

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

bool SimBackend_CPU::RouteOwnedFluidParticles(
	const Dist::IDomainDecomp& domainDecomp,
	const int rank, const int N_ranks,
	const uint32_t N_ownedF, const uint32_t N_localF,
	const Dist::ParticleRouteOutputs& outputs,
	Dist::ParticleRoutingWorkBuffers& workBuffers,
	const float extraAllocCapacityPct,
	std::string* failMsg)
{
	if (N_localF != N_F_ || N_ownedF > N_localF)
	{
		if (failMsg) { *failMsg = "Fluid particle layout does not match the backend fluid particle count."; }
		return false;
	}

	return Dist::RouteOwnedParticleIndices_Parallel<false>(
		N_ownedF, N_F_,
		[&](const uint32_t localIdx)
		{
			return glm::vec3(xPosF_[localIdx], yPosF_[localIdx], zPosF_[localIdx]);
		},
		outputs, workBuffers, domainDecomp, rank, N_ranks,
		extraAllocCapacityPct, "Fluid", failMsg);
}

void SimBackend_CPU::PackFluidRedistributionPayloads(
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment)
{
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
	const Dist::IDomainDecomp& domainDecomp,
	const int rank, const int N_ranks,
	const uint32_t N_ownedB, const uint32_t N_localB,
	const Dist::ParticleRouteOutputs& outputs,
	Dist::ParticleRoutingWorkBuffers& workBuffers,
	const float extraAllocCapacityPct,
	std::string* failMsg)
{
	if (N_localB != N_B_ || N_ownedB > N_localB)
	{
		if (failMsg) { *failMsg = "Boundary particle layout does not match the backend boundary particle count."; }
		return false;
	}

	return Dist::RouteOwnedParticleIndices_Parallel<false>(
		N_ownedB, N_B_,
		[&](const uint32_t localIdx)
		{
			return glm::vec3(xPosB_[localIdx], yPosB_[localIdx], zPosB_[localIdx]);
		},
		outputs, workBuffers, domainDecomp, rank, N_ranks,
		extraAllocCapacityPct, "Boundary", failMsg);
}

void SimBackend_CPU::PackBoundaryRedistributionPayloads(
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment)
{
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
	const Dist::IDomainDecomp& domainDecomp,
	const int rank, const int N_ranks,
	const uint32_t N_ownedR, const uint32_t N_localR,
	const Dist::ParticleRouteOutputs& outputs,
	Dist::ParticleRoutingWorkBuffers& workBuffers,
	const float extraAllocCapacityPct,
	std::string* failMsg)
{
	if (N_localR != N_R_ || N_ownedR > N_localR)
	{
		if (failMsg) { *failMsg = "Rigid particle layout does not match the backend rigid particle count."; }
		return false;
	}

	return Dist::RouteOwnedParticleIndices_Parallel<true>(
		N_ownedR, N_R_,
		[&](const uint32_t localIdx)
		{
			return glm::vec3(xPosR_[localIdx], yPosR_[localIdx], zPosR_[localIdx]);
		},
		outputs, workBuffers, domainDecomp, rank, N_ranks,
		extraAllocCapacityPct, "Rigid", failMsg);
}

void SimBackend_CPU::PackRigidRedistributionPayloads(
	const std::span<const std::span<const uint32_t>> localIdxs_BySegment)
{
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
	const uint32_t N_ownedF, const uint32_t N_ownedB, const uint32_t N_ownedR,
	Dist::DomainDecompRepartitionProfile& profile)
{
	if (N_ownedF > N_F_ || N_ownedB > N_B_ || N_ownedR > N_R_)
	{
		throw std::runtime_error("Owned particle counts exceed the backend particle counts.");
	}

	// bin the owned particles of every particle type, the rigid ones by their world positions
	Dist::ResetRepartitionProfile(binning, profile);
	Dist::AccumulateRepartitionProfile(
		{
			.x = std::span<const float>(xPosF_.data(), N_ownedF),
			.y = std::span<const float>(yPosF_.data(), N_ownedF),
			.z = std::span<const float>(zPosF_.data(), N_ownedF)
		},
		binning, profile.ownedFluidByUnit, "fluid");
	Dist::AccumulateRepartitionProfile(
		{
			.x = std::span<const float>(xPosB_.data(), N_ownedB),
			.y = std::span<const float>(yPosB_.data(), N_ownedB),
			.z = std::span<const float>(zPosB_.data(), N_ownedB)
		},
		binning, profile.ownedBoundaryByUnit, "boundary");
	Dist::AccumulateRepartitionProfile(
		{
			.x = std::span<const float>(xPosR_.data(), N_ownedR),
			.y = std::span<const float>(yPosR_.data(), N_ownedR),
			.z = std::span<const float>(zPosR_.data(), N_ownedR)
		},
		binning, profile.ownedRigidByUnit, "rigid");
}

void SimBackend_CPU::ApplyParticleRedistribution(
	const FluidRedistributionMutation& mutationF,
	const BoundaryRedistributionMutation* mutationB,
	const RigidRedistributionMutation& mutationR,
	const SimParams& params)
{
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
			0, static_cast<uint32_t>(mutationF.compactionMoves.size()), particleCompactionBlockSize_),
		[&](const tbb::blocked_range<uint32_t>& blockRange)
		{
			CompactParticles(
				mutationF.compactionMoves,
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
				0, static_cast<uint32_t>(mutationB->compactionMoves.size()), particleCompactionBlockSize_),
			[&](const tbb::blocked_range<uint32_t>& blockRange)
			{
				CompactParticles(
					mutationB->compactionMoves,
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
			0, static_cast<uint32_t>(mutationR.compactionMoves.size()), particleCompactionBlockSize_),
		[&](const tbb::blocked_range<uint32_t>& blockRange)
		{
			CompactParticles(
				mutationR.compactionMoves,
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
	neighborList_->Resize(N_F_, N_B_, N_R_, params);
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

void SimBackend_CPU::PackExportSnapshot(
	Sync::ExportSnapshot& snap,
	const SimParams& simParams,
	const bool includeB,
	const std::optional<uint64_t> meshIdBeginB) const
{
	PackLocalExportSnapshot(snap, simParams, includeB, meshIdBeginB, nullptr);
}

void SimBackend_CPU::PackOwnedExportSnapshot(
	Sync::ExportSnapshot& snap,
	const SimParams& simParams,
	const bool includeB,
	const std::optional<uint64_t> meshIdBeginB,
	I_DistributedFluidSolverSync& distributedFluidSolverSync) const
{
	if (!useDistributedParticleLayout_)
	{
		throw std::runtime_error(
			"Distributed export snapshot packing requires a configured particle layout.");
	}

	PackLocalExportSnapshot(snap, simParams, includeB, meshIdBeginB, &distributedFluidSolverSync);
}

void SimBackend_CPU::PackLocalExportSnapshot(
	Sync::ExportSnapshot& snap,
	const SimParams& simParams,
	const bool includeB,
	const std::optional<uint64_t> meshIdBeginB,
	I_DistributedFluidSolverSync* const distributedFluidSolverSync) const
{
	// distributed snapshots hold only the owned particles, which occupy the compact local prefix
	const bool ownedOnly = distributedFluidSolverSync != nullptr;
	const uint32_t N_packF = ownedOnly ? N_ownedF_ : N_F_;
	const uint32_t N_packB = ownedOnly ? N_ownedB_ : N_B_;
	const uint32_t N_packR = ownedOnly ? N_ownedR_ : N_R_;

	snap.simStep = simStep_;
	snap.simTime = simTime_;

	// copy boundary particles
	snap.N_B = includeB ? N_packB : 0;
	snap.xPosB.assign(xPosB_.begin(), xPosB_.begin() + snap.N_B);
	snap.yPosB.assign(yPosB_.begin(), yPosB_.begin() + snap.N_B);
	snap.zPosB.assign(zPosB_.begin(), zPosB_.begin() + snap.N_B);
	snap.volB.assign(volB_.begin(), volB_.begin() + snap.N_B);
	snap.isMeshB.resize(snap.N_B);
	for (uint32_t i = 0; i < snap.N_B; i++)
	{
		snap.isMeshB[i] = meshIdBeginB && idB_[i] >= *meshIdBeginB;
	}

	// copy rigid particles
	snap.N_R = N_packR;
	snap.bodyIdR.assign(bodyIdR_.begin(), bodyIdR_.begin() + snap.N_R);
	snap.xPosR.assign(xPosR_.begin(), xPosR_.begin() + snap.N_R);
	snap.yPosR.assign(yPosR_.begin(), yPosR_.begin() + snap.N_R);
	snap.zPosR.assign(zPosR_.begin(), zPosR_.begin() + snap.N_R);
	snap.volR.assign(volR_.begin(), volR_.begin() + snap.N_R);

	// copy rigid body poses
	snap.N_RB = N_RB_;
	snap.xCMRB = xCMRB_; snap.yCMRB = yCMRB_; snap.zCMRB = zCMRB_;
	snap.a00RB = a00RB_; snap.a01RB = a01RB_; snap.a02RB = a02RB_;
	snap.a10RB = a10RB_; snap.a11RB = a11RB_; snap.a12RB = a12RB_;
	snap.a20RB = a20RB_; snap.a21RB = a21RB_; snap.a22RB = a22RB_;

	// classify fluid particles wanted for export
	// (distributed halos take their near-surface flags from their owners, so every rank joins the exchange)
	const bool nearSurfaceFlagsValid = FillFluidParticleNearSurfaceFlags(simParams, expNearSurfaceFlagsScratch_);
	if (ownedOnly)
	{
		if (!nearSurfaceFlagsValid)
		{
			throw std::runtime_error(
				"Failed to classify CPU fluid particles before the near-surface flag exchange.");
		}
		SynchronizeFluidParticleFlagsToHalos(
			expNearSurfaceFlagsScratch_, simParams.distHaloMode, *distributedFluidSolverSync);
	}
	ClassifyExportSurfaceParticles(expNearSurfaceFlagsScratch_);
	const uint32_t N_surface = expSurfaceFlagsScratch_.empty() ? 0 : static_cast<uint32_t>(
		std::count(expSurfaceFlagsScratch_.begin(), expSurfaceFlagsScratch_.begin() + N_packF, uint8_t{ 1 }));

	if (N_surface == 0) // no particles to export
	{
		snap.N_F = 0;
		snap.xPosF.clear();
		snap.yPosF.clear();
		snap.zPosF.clear();
		snap.velMagF.clear();

		return;
	}

	// prepare snapshot buffers
	snap.N_F = N_surface;
	snap.xPosF.resize(N_surface);
	snap.yPosF.resize(N_surface);
	snap.zPosF.resize(N_surface);
	snap.velMagF.resize(N_surface);

	// copy only surface particles
	uint32_t dst = 0;
	// TODO: parallelize with TBB?
	for (uint32_t i = 0; i < N_packF; i++)
	{
		if (!expSurfaceFlagsScratch_[i]) { continue; }

		snap.xPosF[dst] = xPosF_[i];
		snap.yPosF[dst] = yPosF_[i];
		snap.zPosF[dst] = zPosF_[i];

		const float vx = xVelF_[i];
		const float vy = yVelF_[i];
		const float vz = zVelF_[i];

		snap.velMagF[dst] = glm::sqrt(vx * vx + vy * vy + vz * vz);

		dst++;
	}
}

bool SimBackend_CPU::FillFluidParticleNearSurfaceFlags(
	const SimParams& simParams,
	std::vector<uint8_t>& nearSurfaceFlags) const
{
	if (!neighborList_) { return false; }

	const uint32_t nbrCountThreshold = simParams.surfaceNbrCountThreshold;

	Base::ResizeScratchVector(nearSurfaceFlags, N_F_);
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_F_),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				nearSurfaceFlags[i] = static_cast<uint8_t>(
					IsNearSurfaceFluidParticle(
						neighborList_->CountFF(i),
						neighborList_->CountFB(i),
						neighborList_->CountFR(i),
						nbrCountThreshold));
			}
		},
		tbb::auto_partitioner{});

	return true;
}

void SimBackend_CPU::ClassifyExportSurfaceParticles(
	const std::vector<uint8_t>& nearSurfaceFlags) const
{
	if (!neighborList_ || nearSurfaceFlags.size() != N_F_)
	{
		expSurfaceFlagsScratch_.clear();
		return;
	}

	auto& surfaceFlags = expSurfaceFlagsScratch_;
	surfaceFlags.assign(N_F_, 0);

	// only near-surface particles are traversed, each marking itself and its fluid neighbors
	// (equivalent to checking every particle for near-surface neighbors, since FF is symmetric)
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_F_),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			// neighbors of different near-surface particles overlap, so the marks are
			// written as relaxed atomic stores (plain byte stores, no synchronization)
			const auto Mark = [&](const uint32_t i) noexcept
			{
				std::atomic_ref<uint8_t>{ surfaceFlags[i] }.store(1, std::memory_order_relaxed);
			};

			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				if (nearSurfaceFlags[i] == 0) { continue; }

				Mark(i);

				const NeighborSpan nbrListFF = neighborList_->FF(i);
				const uint32_t* nbrFF = nbrListFF.data;
				const uint32_t N_nbrsFF = nbrListFF.N;

				for (uint32_t k = 0; k < N_nbrsFF; k++)
				{
					Mark(nbrFF[k]);
				}
			}
		},
		tbb::auto_partitioner{});
}

void SimBackend_CPU::PackVisualSnapshot(
	Sync::VisualSnapshot& snap, const bool includeF, const bool includeR) const
{
	snap.simStep = simStep_;
	snap.N_F = includeF ? N_F_ : 0;
	snap.N_R = includeR ? N_R_ : 0;
	snap.N_RB = N_RB_;

	// copy fluid particles
	if (snap.N_F == 0)
	{
		snap.posF.clear();
		snap.scalarDataF.clear();
	}
	else
	{
		snap.posF.resize(snap.N_F);
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, snap.N_F),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t i = r.begin(); i != r.end(); i++)
				{
					snap.posF[i] = glm::vec3{ xPosF_[i], yPosF_[i], zPosF_[i] };
				}
			},
			tbb::auto_partitioner{}
		);
		FillScalarData(snap, snap.scalarModeF);
	}

	// copy rigid particles
	snap.posR.resize(snap.N_R);
	snap.volR.resize(snap.N_R);
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, snap.N_R),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				snap.posR[i] = glm::vec3{ xPosR_[i], yPosR_[i], zPosR_[i] };
				snap.volR[i] = volR_[i];
			}
		},
		tbb::auto_partitioner{}
	);

	// copy rigid body state
	snap.centerOfMassRB.resize(N_RB_);
	snap.orientationRB.resize(N_RB_);
	for (uint32_t bodyIdx = 0; bodyIdx < N_RB_; bodyIdx++)
	{
		snap.centerOfMassRB[bodyIdx] = { xCMRB_[bodyIdx], yCMRB_[bodyIdx], zCMRB_[bodyIdx] };
		snap.orientationRB[bodyIdx][0] = { a00RB_[bodyIdx], a10RB_[bodyIdx], a20RB_[bodyIdx] };
		snap.orientationRB[bodyIdx][1] = { a01RB_[bodyIdx], a11RB_[bodyIdx], a21RB_[bodyIdx] };
		snap.orientationRB[bodyIdx][2] = { a02RB_[bodyIdx], a12RB_[bodyIdx], a22RB_[bodyIdx] };
	}
}

void SimBackend_CPU::FillScalarData(
	Sync::VisualSnapshot& snap, Base::ColorCodingMode mode) const
{
	if (N_F_ == 0) // empty sim
	{
		snap.scalarDataF.clear();

		// TODO: add boundary particles

		return;
	}

	switch (mode)
	{
	case Base::ColorCodingMode::None:
		{
			snap.scalarDataF.clear();
			return;
		}
	case Base::ColorCodingMode::VelocityMag:
		{
			snap.scalarDataF.resize(N_F_);
			tbb::parallel_for(
				tbb::blocked_range<uint32_t>(0, N_F_),
				[&](const tbb::blocked_range<uint32_t>& r)
				{
					for (uint32_t i = r.begin(); i != r.end(); i++)
					{
						// magnitude of velocity vector
						snap.scalarDataF[i] = glm::sqrt(xVelF_[i] * xVelF_[i]
							+ yVelF_[i] * yVelF_[i]
							+ zVelF_[i] * zVelF_[i]);
					}
				},
				tbb::auto_partitioner{}
			);
			return;
		}
	case Base::ColorCodingMode::Density:
		{
			snap.scalarDataF = densityF_;
			return;
		}
	case Base::ColorCodingMode::Pressure:
		{
			snap.scalarDataF = pressureF_;
			return;
		}
	}

	throw std::runtime_error("Unsupported scalar data mode in CPU.");
}

void SimBackend_CPU::FillMemoryRecord(Mem::MemRecordStep& record) const
{
	using namespace Mem;
	constexpr MemSpace memSpace = MemSpace::RAM;

	// --- [ particle properties ] -------------------------------------------------------------------

	{
		MemUsage usageF{};
		MemUsage usageB{};
		MemUsage usageR{};

		// fluid
		Add(usageF, MemUsageOf_Vector(idF_));
		Add(usageF, MemUsageOf_Vector(xPosF_));
		Add(usageF, MemUsageOf_Vector(yPosF_));
		Add(usageF, MemUsageOf_Vector(zPosF_));
		Add(usageF, MemUsageOf_Vector(xVelF_));
		Add(usageF, MemUsageOf_Vector(yVelF_));
		Add(usageF, MemUsageOf_Vector(zVelF_));
		Add(usageF, MemUsageOf_Vector(xVelPredF_));
		Add(usageF, MemUsageOf_Vector(yVelPredF_));
		Add(usageF, MemUsageOf_Vector(zVelPredF_));
		Add(usageF, MemUsageOf_Vector(xAccPressF_));
		Add(usageF, MemUsageOf_Vector(yAccPressF_));
		Add(usageF, MemUsageOf_Vector(zAccPressF_));
		Add(usageF, MemUsageOf_Vector(sourceTermF_));
		Add(usageF, MemUsageOf_Vector(diagElemF_));
		Add(usageF, MemUsageOf_Vector(pressureF_));
		Add(usageF, MemUsageOf_Vector(densityF_));

		// boundary
		Add(usageB, MemUsageOf_Vector(idB_));
		Add(usageB, MemUsageOf_Vector(xPosB_));
		Add(usageB, MemUsageOf_Vector(yPosB_));
		Add(usageB, MemUsageOf_Vector(zPosB_));
		Add(usageB, MemUsageOf_Vector(volB_));
		Add(usageB, MemUsageOf_Vector(psiB_));

		// rigid
		Add(usageR, MemUsageOf_Vector(idR_));
		Add(usageR, MemUsageOf_Vector(bodyIdR_));
		Add(usageR, MemUsageOf_Vector(xPosR_));
		Add(usageR, MemUsageOf_Vector(yPosR_));
		Add(usageR, MemUsageOf_Vector(zPosR_));
		Add(usageR, MemUsageOf_Vector(xPosRelR_));
		Add(usageR, MemUsageOf_Vector(yPosRelR_));
		Add(usageR, MemUsageOf_Vector(zPosRelR_));
		Add(usageR, MemUsageOf_Vector(xVelR_));
		Add(usageR, MemUsageOf_Vector(yVelR_));
		Add(usageR, MemUsageOf_Vector(zVelR_));
		Add(usageR, MemUsageOf_Vector(xVelPredR_));
		Add(usageR, MemUsageOf_Vector(yVelPredR_));
		Add(usageR, MemUsageOf_Vector(zVelPredR_));
		Add(usageR, MemUsageOf_Vector(xForceR_));
		Add(usageR, MemUsageOf_Vector(yForceR_));
		Add(usageR, MemUsageOf_Vector(zForceR_));
		Add(usageR, MemUsageOf_Vector(volR_));
		Add(usageR, MemUsageOf_Vector(psiR_));

		// finalize
		Set(record, memSpace, MemBucket::ParticlePropertiesF, usageF);
		Set(record, memSpace, MemBucket::ParticlePropertiesB, usageB);
		Set(record, memSpace, MemBucket::ParticlePropertiesR, usageR);
	}

	// --- [ neighbor search data structures ] -------------------------------------------------------

	{
		const ParticleClassMemUsage usage = neighborSearch_->GetMemUsage();

		// finalize
		Set(record, memSpace, MemBucket::Neighbors_SearchDataStructF, usage.fluid);
		Set(record, memSpace, MemBucket::Neighbors_SearchDataStructB, usage.boundary);
		Set(record, memSpace, MemBucket::Neighbors_SearchDataStructR, usage.rigid);
	}

	// --- [ neighbor list storage ] -----------------------------------------------------------------

	{
		const ParticleClassMemUsage usage = neighborList_->GetMemUsage();

		// finalize
		Set(record, memSpace, MemBucket::Neighbors_ListStorageF, usage.fluid);
		Set(record, memSpace, MemBucket::Neighbors_ListStorageB, usage.boundary);
		Set(record, memSpace, MemBucket::Neighbors_ListStorageR, usage.rigid);
	}

	// --- [ distributed exchange buffers ] ---------------------------------------------------------

	{
		MemUsage usage{};
		Add(usage, MemUsageOf_Vector(solverSyncSendPayloadF_));
		Add(usage, MemUsageOf_Vector(solverSyncRecvPayloadF_));
		Add(usage, MemUsageOf_Vector(solverSyncSendFlagsF_));
		Add(usage, MemUsageOf_Vector(solverSyncRecvFlagsF_));
		Set(record, memSpace, MemBucket::Dist_ExchangeBuffers, usage);
	}

	// --- [ misc ] ----------------------------------------------------------------------------------

	{
		MemUsage usage{};

		Add(usage, MemUsageOf_Vector(workBufferF_));
		Add(usage, MemUsageOf_Vector(workBufferF2_));
		Add(usage, MemUsageOf_Vector(workBufferF3_));
		Add(usage, MemUsageOf_Vector(expSurfaceFlagsScratch_));
		Add(usage, MemUsageOf_Vector(expNearSurfaceFlagsScratch_));
		Add(usage, MemUsageOf_Vector(statisticsPartialScratch_.nbrCountFF.histogram));
		Add(usage, MemUsageOf_Vector(statisticsPartialScratch_.nbrCountFB.histogram));
		Add(usage, MemUsageOf_Vector(statisticsPartialScratch_.nbrCountFR.histogram));
		Add(usage, MemUsageOf_Vector(statisticsPartialScratch_.nbrCountRF.histogram));
		Add(usage, MemUsageOf_Vector(statisticsPartialScratch_.nbrCountRB.histogram));
		Add(usage, MemUsageOf_Vector(statisticsPartialScratch_.nbrCountRR.histogram));
		Add(usage, MemUsageOf_Vector(outerFluidParticleLocalIdxs_));
		Add(usage, MemUsageOf_Vector(pressureAccFluidParticleFlags_));
		Add(usage, MemUsageOf_Vector(pressureAccChunkIdxs_));
		Add(usage, MemUsageOf_Vector(innerFluidChunkIdxs_));
		Add(usage, MemUsageOf_Vector(outerFluidChunkIdxs_));
		Add(usage, MemUsageOf_Vector(particleOffsetsR_ByBody_));
		Add(usage, MemUsageOf_Vector(particleLocalIdxsR_ByBody_));
		Add(usage, MemUsageOf_Vector(particleCountsR_ByChunkBody_));
		Add(usage, MemUsageOf_Vector(newFluidLocalIdx_FromOldLocalIdx_));
		Add(usage, MemUsageOf_Vector(chunkFlagsScratch_));
		Add(usage, MemUsageOf_Vector(solverSyncSendLocalIdxsF_[0]));
		Add(usage, MemUsageOf_Vector(solverSyncSendLocalIdxsF_[1]));
		Add(usage, MemUsageOf_Vector(solverSyncRecvLocalIdxsF_[0]));
		Add(usage, MemUsageOf_Vector(solverSyncRecvLocalIdxsF_[1]));
		Add(usage, MemUsageOf_Vector(solverSyncListWorkBuffers_.sendCounts_ByChunkBucket));
		Add(usage, MemUsageOf_Vector(solverSyncListWorkBuffers_.sendWriteOffsets_ByChunkBucket));
		Add(usage, MemUsageOf_Vector(solverSyncListWorkBuffers_.sendTotals));
		Add(usage, MemUsageOf_Vector(solverSyncListWorkBuffers_.recvCounts_ByChunkBucket));
		Add(usage, MemUsageOf_Vector(solverSyncListWorkBuffers_.recvWriteOffsets_ByChunkBucket));
		Add(usage, MemUsageOf_Vector(solverSyncListWorkBuffers_.recvTotals));
		Add(usage, MemUsageOf_Vector(solverSyncListWorkBuffers_.recvPeerIdx_ByHaloIdx));
		Add(usage, MemUsageOf_Vector(solverSyncListWorkBuffers_.peerIdxSortScratch));
		Add(usage, MemUsageOf_Vector(redistSendIdsF_));
		Add(usage, MemUsageOf_Vector(redistSendFieldsF_));
		Add(usage, MemUsageOf_Vector(redistSendSegmentBeginsF_));
		Add(usage, MemUsageOf_Vector(redistRecvIdsF_));
		Add(usage, MemUsageOf_Vector(redistRecvFieldsF_));
		Add(usage, MemUsageOf_Vector(redistRecvSegmentBeginsF_));
		Add(usage, MemUsageOf_Vector(redistSendIdsB_));
		Add(usage, MemUsageOf_Vector(redistSendFieldsB_));
		Add(usage, MemUsageOf_Vector(redistSendSegmentBeginsB_));
		Add(usage, MemUsageOf_Vector(redistRecvIdsB_));
		Add(usage, MemUsageOf_Vector(redistRecvFieldsB_));
		Add(usage, MemUsageOf_Vector(redistRecvSegmentBeginsB_));
		Add(usage, MemUsageOf_Vector(redistSendIdsR_));
		Add(usage, MemUsageOf_Vector(redistSendFieldsR_));
		Add(usage, MemUsageOf_Vector(redistSendSegmentBeginsR_));
		Add(usage, MemUsageOf_Vector(redistRecvIdsR_));
		Add(usage, MemUsageOf_Vector(redistRecvFieldsR_));
		Add(usage, MemUsageOf_Vector(redistRecvSegmentBeginsR_));
		Add(usage, MemUsageOf_Vector(xPosRelWorldR_));
		Add(usage, MemUsageOf_Vector(yPosRelWorldR_));
		Add(usage, MemUsageOf_Vector(zPosRelWorldR_));
		Add(usage, MemUsageOf_Vector(xVelContactR_));
		Add(usage, MemUsageOf_Vector(yVelContactR_));
		Add(usage, MemUsageOf_Vector(zVelContactR_));
		Add(usage, MemUsageOf_Vector(xForceContactR_));
		Add(usage, MemUsageOf_Vector(yForceContactR_));
		Add(usage, MemUsageOf_Vector(zForceContactR_));
		Add(usage, MemUsageOf_Vector(densityContactR_));
		Add(usage, MemUsageOf_Vector(diagElemContactR_));
		Add(usage, MemUsageOf_Vector(pressureContactR_));
		Add(usage, MemUsageOf_Vector(sourceTermContactR_));
		Add(usage, MemUsageOf_Vector(densityErrorContactR_));
		Add(usage, MemUsageOf_Vector(jacobiOmegaContactR_));
		Add(usage, MemUsageOf_Vector(densityContactB_));
		Add(usage, MemUsageOf_Vector(diagElemContactB_));
		Add(usage, MemUsageOf_Vector(pressureContactB_));
		Add(usage, MemUsageOf_Vector(sourceTermContactB_));
		Add(usage, MemUsageOf_Vector(densityErrorContactB_));
		Add(usage, MemUsageOf_Vector(jacobiOmegaContactB_));
		Add(usage, MemUsageOf_Vector(iWorldInv00RB_));
		Add(usage, MemUsageOf_Vector(iWorldInv01RB_));
		Add(usage, MemUsageOf_Vector(iWorldInv02RB_));
		Add(usage, MemUsageOf_Vector(iWorldInv10RB_));
		Add(usage, MemUsageOf_Vector(iWorldInv11RB_));
		Add(usage, MemUsageOf_Vector(iWorldInv12RB_));
		Add(usage, MemUsageOf_Vector(iWorldInv20RB_));
		Add(usage, MemUsageOf_Vector(iWorldInv21RB_));
		Add(usage, MemUsageOf_Vector(iWorldInv22RB_));
		Add(usage, MemUsageOf_Vector(xForceContactRB_));
		Add(usage, MemUsageOf_Vector(yForceContactRB_));
		Add(usage, MemUsageOf_Vector(zForceContactRB_));
		Add(usage, MemUsageOf_Vector(xTorqueContactRB_));
		Add(usage, MemUsageOf_Vector(yTorqueContactRB_));
		Add(usage, MemUsageOf_Vector(zTorqueContactRB_));
		Add(usage, MemUsageOf_Vector(rigidBoundaryContactNeighbors_.localIdxsB));
		Add(usage, MemUsageOf_Vector(rigidBoundaryContactNeighbors_.offsetsRB));
		Add(usage, MemUsageOf_Vector(rigidBoundaryContactNeighbors_.indicesRB));
		Add(usage, MemUsageOf_Vector(rigidBoundaryContactNeighbors_.offsetsBR));
		Add(usage, MemUsageOf_Vector(rigidBoundaryContactNeighbors_.indicesBR));
		Add(usage, MemUsageOf_Vector(idRB_));
		Add(usage, MemUsageOf_Vector(rigidParticleCountRB_));
		Add(usage, MemUsageOf_Vector(xCMRB_));
		Add(usage, MemUsageOf_Vector(yCMRB_));
		Add(usage, MemUsageOf_Vector(zCMRB_));
		Add(usage, MemUsageOf_Vector(xVelRB_));
		Add(usage, MemUsageOf_Vector(yVelRB_));
		Add(usage, MemUsageOf_Vector(zVelRB_));
		Add(usage, MemUsageOf_Vector(xOmegaRB_));
		Add(usage, MemUsageOf_Vector(yOmegaRB_));
		Add(usage, MemUsageOf_Vector(zOmegaRB_));
		Add(usage, MemUsageOf_Vector(xAngMomRB_));
		Add(usage, MemUsageOf_Vector(yAngMomRB_));
		Add(usage, MemUsageOf_Vector(zAngMomRB_));
		Add(usage, MemUsageOf_Vector(xVelPredRB_));
		Add(usage, MemUsageOf_Vector(yVelPredRB_));
		Add(usage, MemUsageOf_Vector(zVelPredRB_));
		Add(usage, MemUsageOf_Vector(xOmegaPredRB_));
		Add(usage, MemUsageOf_Vector(yOmegaPredRB_));
		Add(usage, MemUsageOf_Vector(zOmegaPredRB_));
		Add(usage, MemUsageOf_Vector(xAngMomPredRB_));
		Add(usage, MemUsageOf_Vector(yAngMomPredRB_));
		Add(usage, MemUsageOf_Vector(zAngMomPredRB_));
		Add(usage, MemUsageOf_Vector(xForceRB_));
		Add(usage, MemUsageOf_Vector(yForceRB_));
		Add(usage, MemUsageOf_Vector(zForceRB_));
		Add(usage, MemUsageOf_Vector(xTorqueRB_));
		Add(usage, MemUsageOf_Vector(yTorqueRB_));
		Add(usage, MemUsageOf_Vector(zTorqueRB_));
		Add(usage, MemUsageOf_Vector(a00RB_));
		Add(usage, MemUsageOf_Vector(a01RB_));
		Add(usage, MemUsageOf_Vector(a02RB_));
		Add(usage, MemUsageOf_Vector(a10RB_));
		Add(usage, MemUsageOf_Vector(a11RB_));
		Add(usage, MemUsageOf_Vector(a12RB_));
		Add(usage, MemUsageOf_Vector(a20RB_));
		Add(usage, MemUsageOf_Vector(a21RB_));
		Add(usage, MemUsageOf_Vector(a22RB_));
		Add(usage, MemUsageOf_Vector(massRB_));
		Add(usage, MemUsageOf_Vector(massInvRB_));
		Add(usage, MemUsageOf_Vector(stopTimeLeftRB_));
		Add(usage, MemUsageOf_Vector(thrustAxisRB_));
		Add(usage, MemUsageOf_Vector(targetVelRB_));
		Add(usage, MemUsageOf_Vector(maxThrustAccelRB_));
		Add(usage, MemUsageOf_Vector(iBodyInv00RB_));
		Add(usage, MemUsageOf_Vector(iBodyInv01RB_));
		Add(usage, MemUsageOf_Vector(iBodyInv02RB_));
		Add(usage, MemUsageOf_Vector(iBodyInv10RB_));
		Add(usage, MemUsageOf_Vector(iBodyInv11RB_));
		Add(usage, MemUsageOf_Vector(iBodyInv12RB_));
		Add(usage, MemUsageOf_Vector(iBodyInv20RB_));
		Add(usage, MemUsageOf_Vector(iBodyInv21RB_));
		Add(usage, MemUsageOf_Vector(iBodyInv22RB_));

		// finalize
		Set(record, memSpace, MemBucket::Misc, usage);
	}
}

void SimBackend_CPU::FillStatisticsRecord(
	Stats::StatRecordStep& record,
	const SimParams& simParams) const
{
	auto& partial = statisticsPartialScratch_;
	ComputeStatisticsPartial(partial, simParams, false);
	Stats::StatisticsTracker::FinalizeStatisticsRecord(record, partial, simParams);
}

bool SimBackend_CPU::FillStatisticsPartial(
	Stats::StatisticsPartial& partial,
	const SimParams& simParams) const
{
	ComputeStatisticsPartial(partial, simParams, true);
	return true;
}

void SimBackend_CPU::ComputeStatisticsPartial(
	Stats::StatisticsPartial& partial,
	const SimParams& simParams,
	const bool ownedOnly) const
{
	using namespace Stats;

	partial.Clear();

	const uint32_t N_F = ownedOnly ? N_ownedF_ : N_F_;
	const uint32_t N_R = ownedOnly ? N_ownedR_ : N_R_;

	partial.N_F = N_F;
	partial.N_B = ownedOnly ? 0 : N_B_;
	partial.N_R = N_R;
	partial.N_solverIters = N_solverIters_;

	benchmarksTracker_.StartBench(Bench::BenchOp::Statistics_Computation);

	// --- [ particle counts ] -----------------------------------------------------------------------

	if (simParams.statGroupsEnabled[GetIdx(StatGroup::Particles)])
	{
		const auto fillNbrCountPartial =
			[&]<typename NbrCountFunc>(
				const uint32_t N_particles,
				NbrCountFunc getNbrCount,
				DistributionPartial& distribution)
		{
			distribution.Clear();
			distribution.N = N_particles;
			if (N_particles == 0) { return; }

			struct NbrCountStatsLocal
			{
				uint64_t sum = 0;
				uint32_t min = std::numeric_limits<uint32_t>::max();
				uint32_t max = 0;
			};

			const NbrCountStatsLocal nbrCountStats = tbb::parallel_reduce(
				tbb::blocked_range<uint32_t>(0, N_particles),
				NbrCountStatsLocal{},
				[&](const tbb::blocked_range<uint32_t>& r,
					NbrCountStatsLocal local) -> NbrCountStatsLocal
				{
					for (uint32_t i = r.begin(); i != r.end(); i++)
					{
						const uint32_t N_nbrs = getNbrCount(i);
						local.sum += N_nbrs;
						local.min = std::min(local.min, N_nbrs);
						local.max = std::max(local.max, N_nbrs);
					}
					return local;
				},
				[](const NbrCountStatsLocal& a,
					const NbrCountStatsLocal& b) -> NbrCountStatsLocal
				{
					return NbrCountStatsLocal
					{
						a.sum + b.sum,
						std::min(a.min, b.min),
						std::max(a.max, b.max)
					};
				},
				tbb::auto_partitioner{});

			distribution.sum = static_cast<double>(nbrCountStats.sum);
			distribution.min = static_cast<float>(nbrCountStats.min);
			distribution.max = static_cast<float>(nbrCountStats.max);
			distribution.histogram.assign(static_cast<uint64_t>(nbrCountStats.max) + 1, 0);

			for (uint32_t i = 0; i < N_particles; i++)
			{
				const uint32_t N_nbrs = getNbrCount(i);
				distribution.histogram[N_nbrs]++;
			}
		};

		fillNbrCountPartial(
			N_F,
			[&](const uint32_t localIdx)
			{
				return neighborList_->CountFF(localIdx);
			},
			partial.nbrCountFF);
		fillNbrCountPartial(
			N_F,
			[&](const uint32_t localIdx)
			{
				return neighborList_->CountFB(localIdx);
			},
			partial.nbrCountFB);
		fillNbrCountPartial(
			N_F,
			[&](const uint32_t localIdx)
			{
				return neighborList_->CountFR(localIdx);
			},
			partial.nbrCountFR);
		fillNbrCountPartial(
			N_R,
			[&](const uint32_t localIdx)
			{
				return neighborList_->CountRF(localIdx);
			},
			partial.nbrCountRF);
		fillNbrCountPartial(
			N_R,
			[&](const uint32_t localIdx)
			{
				return neighborList_->CountRB(localIdx);
			},
			partial.nbrCountRB);
		fillNbrCountPartial(
			N_R,
			[&](const uint32_t localIdx)
			{
				return neighborList_->CountRR(localIdx);
			},
			partial.nbrCountRR);
	}

	// --- [ density stats ] -------------------------------------------------------------------------

	if (simParams.statGroupsEnabled[GetIdx(StatGroup::Density)] &&
		N_F > 0)
	{
		struct DensityStatsLocal
		{
			double rawSum = 0.0;
			double positiveSum = 0.0;
			double absoluteSum = 0.0;
		};

		const DensityStatsLocal densityStats = tbb::parallel_reduce(
			tbb::blocked_range<uint32_t>(0, N_F),
			DensityStatsLocal{},
			[&](const tbb::blocked_range<uint32_t>& r,
				DensityStatsLocal local) -> DensityStatsLocal
			{
				for (uint32_t i = r.begin(); i != r.end(); i++)
				{
					const uint32_t localIdx = i;
					const float relErr =
						(densityF_[localIdx] / simParams.restDensity) - 1.0f;
					local.rawSum += relErr;
					local.positiveSum += std::max(0.0f, relErr);
					local.absoluteSum += std::fabs(relErr);
				}
				return local;
			},
			[](const DensityStatsLocal& a,
				const DensityStatsLocal& b) -> DensityStatsLocal
			{
				return DensityStatsLocal
				{
					a.rawSum + b.rawSum,
					a.positiveSum + b.positiveSum,
					a.absoluteSum + b.absoluteSum
				};
			},
			tbb::auto_partitioner{});

		partial.densRelErrorRawSum = densityStats.rawSum;
		partial.densRelErrorPosSum = densityStats.positiveSum;
		partial.densRelErrorAbsSum = densityStats.absoluteSum;
	}

	// --- [ velocity stats ] ------------------------------------------------------------------------

	if (simParams.statGroupsEnabled[GetIdx(StatGroup::Velocity)])
	{
		auto& velMag = partial.velMag;
		velMag.N = N_F;

		if (N_F > 0)
		{
			struct VelMagStatsLocal
			{
				double sum = 0.0;
				float min = std::numeric_limits<float>::max();
				float max = 0.0f;
			};

			const VelMagStatsLocal velMagStats = tbb::parallel_reduce(
				tbb::blocked_range<uint32_t>(0, N_F),
				VelMagStatsLocal{},
				[&](const tbb::blocked_range<uint32_t>& r,
					VelMagStatsLocal local) -> VelMagStatsLocal
				{
					for (uint32_t i = r.begin(); i != r.end(); i++)
					{
						const uint32_t localIdx = i;
						const float vx = xVelF_[localIdx];
						const float vy = yVelF_[localIdx];
						const float vz = zVelF_[localIdx];
						const float velMagValue =
							std::sqrt(vx * vx + vy * vy + vz * vz);

						local.sum += velMagValue;
						local.min = std::min(local.min, velMagValue);
						local.max = std::max(local.max, velMagValue);
					}
					return local;
				},
				[](const VelMagStatsLocal& a,
					const VelMagStatsLocal& b) -> VelMagStatsLocal
				{
					return VelMagStatsLocal
					{
						a.sum + b.sum,
						std::min(a.min, b.min),
						std::max(a.max, b.max)
					};
				},
				tbb::auto_partitioner{});

			velMag.sum = velMagStats.sum;
			velMag.min = velMagStats.min;
			velMag.max = velMagStats.max;
		}
	}

	benchmarksTracker_.StopBench(Bench::BenchOp::Statistics_Computation);
}

void SimBackend_CPU::ExecuteNeighborSearch(const SimParams& params, const bool bench)
{
	// initial re-ordering of the data before the initial neighbor search
	if (bench)
	{
		benchmarksTracker_.StartBench(Bench::BenchOp::ParticleData_Reordering);
	}
	neighborSearch_->DataReOrder(params);
	ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(
		params.distHaloMode == Base::DistHaloMode::DoubleHalo);
	affinityParts_ = std::make_unique<StepAffinityPartitioners>(); // reset mapping
	if (bench)
	{
		benchmarksTracker_.StopBench(Bench::BenchOp::ParticleData_Reordering);
	}
	if (useDistributedParticleLayout_) { ReserveFluidParticleFieldsForRedistribution(); }

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Construction);
	neighborSearch_->Construct(params);
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Construction);

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Query);
	neighborSearch_->Query_Count(params);
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Query);

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Construction);
	neighborList_->Finalize_Count();
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Construction);

	benchmarksTracker_.StartBench(Bench::BenchOp::Neighbors_Query);
	neighborSearch_->Query_Fill(params);
	benchmarksTracker_.StopBench(Bench::BenchOp::Neighbors_Query);
}

bool SimBackend_CPU::TryGetLastParticleReOrder(
	std::span<const uint32_t>& oldFluidLocalIdx_FromNewLocalIdx,
	std::span<const uint32_t>& oldBoundaryLocalIdx_FromNewLocalIdx) const
{
	if (!neighborSearch_) { return false; }

	return neighborSearch_->TryGetLastParticleReOrder(
		oldFluidLocalIdx_FromNewLocalIdx,
		oldBoundaryLocalIdx_FromNewLocalIdx);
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

void SimBackend_CPU::PredictRigidParticleVelocities()
{
	xVelPredR_.resize(N_R_);
	yVelPredR_.resize(N_R_);
	zVelPredR_.resize(N_R_);
	UpdateRigidParticles(true);
}

void SimBackend_CPU::UpdateRigidParticles(const bool predicted)
{
	const auto& xVelRB = predicted ? xVelPredRB_ : xVelRB_;
	const auto& yVelRB = predicted ? yVelPredRB_ : yVelRB_;
	const auto& zVelRB = predicted ? zVelPredRB_ : zVelRB_;
	const auto& xOmegaRB = predicted ? xOmegaPredRB_ : xOmegaRB_;
	const auto& yOmegaRB = predicted ? yOmegaPredRB_ : yOmegaRB_;
	const auto& zOmegaRB = predicted ? zOmegaPredRB_ : zOmegaRB_;
	auto& xVelR = predicted ? xVelPredR_ : xVelR_;
	auto& yVelR = predicted ? yVelPredR_ : yVelR_;
	auto& zVelR = predicted ? zVelPredR_ : zVelR_;

	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_R_),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t i = r.begin(); i != r.end(); i++)
			{
				const uint32_t bodyIdx = bodyIdR_[i];
				if (bodyIdx >= N_RB_) // TODO: hide check behind debug compiler flag?
				{
					throw std::runtime_error(
						"Invalid CPU rigid particle attachment.");
				}

				const float lx = xPosRelR_[i];
				const float ly = yPosRelR_[i];
				const float lz = zPosRelR_[i];

				const float rx = std::fmaf(a00RB_[bodyIdx], lx,
					std::fmaf(a01RB_[bodyIdx], ly, a02RB_[bodyIdx] * lz));
				const float ry = std::fmaf(a10RB_[bodyIdx], lx,
					std::fmaf(a11RB_[bodyIdx], ly, a12RB_[bodyIdx] * lz));
				const float rz = std::fmaf(a20RB_[bodyIdx], lx,
					std::fmaf(a21RB_[bodyIdx], ly, a22RB_[bodyIdx] * lz));

				if (!predicted)
				{
					xPosR_[i] = xCMRB_[bodyIdx] + rx;
					yPosR_[i] = yCMRB_[bodyIdx] + ry;
					zPosR_[i] = zCMRB_[bodyIdx] + rz;
				}

				const float wx = xOmegaRB[bodyIdx];
				const float wy = yOmegaRB[bodyIdx];
				const float wz = zOmegaRB[bodyIdx];

				xVelR[i] = xVelRB[bodyIdx] + wy * rz - wz * ry;
				yVelR[i] = yVelRB[bodyIdx] + wz * rx - wx * rz;
				zVelR[i] = zVelRB[bodyIdx] + wx * ry - wy * rx;
			}
		},
		tbb::auto_partitioner{}
	);
}

void SimBackend_CPU::ClearRigidForcesAndAddGravity(const SimParams& params)
{
	std::ranges::fill(xForceRB_, 0.0f);
	std::ranges::fill(yForceRB_, 0.0f);
	std::ranges::fill(zForceRB_, 0.0f);
	std::ranges::fill(xTorqueRB_, 0.0f);
	std::ranges::fill(yTorqueRB_, 0.0f);
	std::ranges::fill(zTorqueRB_, 0.0f);

	if (!applyRigidBodyExternalForces_) { return; }

	// gravity acts at the center of mass
	for (uint32_t bodyIdx = 0; bodyIdx < N_RB_; bodyIdx++)
	{
		const float mass = massRB_[bodyIdx];
		const float massInv = massInvRB_[bodyIdx];
		if (mass <= 0.0f || massInv <= 0.0f) { continue; }

		xForceRB_[bodyIdx] += mass * params.gravity.x;
		yForceRB_[bodyIdx] += mass * params.gravity.y;
		zForceRB_[bodyIdx] += mass * params.gravity.z;

		// thrust drives the step-start velocity toward the target along the thrust axis, capped by the max acceleration if set
		const uint32_t thrustAxis = thrustAxisRB_[bodyIdx];
		if (thrustAxis == 0) { continue; }
		const float vel = thrustAxis == 1 ? xVelRB_[bodyIdx] : thrustAxis == 2 ? yVelRB_[bodyIdx] : zVelRB_[bodyIdx];
		const float maxThrustAccel = maxThrustAccelRB_[bodyIdx];
		float thrustAccel = (targetVelRB_[bodyIdx] - vel) / params.timeStep;
		if (maxThrustAccel > 0.0f) { thrustAccel = std::clamp(thrustAccel, -maxThrustAccel, maxThrustAccel); }
		float* const forceRB = thrustAxis == 1 ? xForceRB_.data() : thrustAxis == 2 ? yForceRB_.data() : zForceRB_.data();
		forceRB[bodyIdx] += mass * thrustAccel;
	}
}

void SimBackend_CPU::ReduceRigidParticleForcesToBody(const RigidForceSource source)
{
	const bool contact = source == RigidForceSource::Contact;
	const float* xForceR = contact ? xForceContactR_.data() : xForceR_.data();
	const float* yForceR = contact ? yForceContactR_.data() : yForceR_.data();
	const float* zForceR = contact ? zForceContactR_.data() : zForceR_.data();
	float* xForceRB = contact ? xForceContactRB_.data() : xForceRB_.data();
	float* yForceRB = contact ? yForceContactRB_.data() : yForceRB_.data();
	float* zForceRB = contact ? zForceContactRB_.data() : zForceRB_.data();
	float* xTorqueRB = contact ? xTorqueContactRB_.data() : xTorqueRB_.data();
	float* yTorqueRB = contact ? yTorqueContactRB_.data() : yTorqueRB_.data();
	float* zTorqueRB = contact ? zTorqueContactRB_.data() : zTorqueRB_.data();

	// rebuild after import, redistribution, or an owned-prefix change
	const uint32_t N_work = useDistributedStepWork_ ? N_ownedR_ : N_R_;
	if (particleOffsetsR_ByBody_.empty() || particleLocalIdxsR_ByBody_.size() != N_work)
	{
		CPU::BuildRigidParticleIndicesByBody_Parallel(
			std::span<const uint32_t>(bodyIdR_).first(N_work), N_RB_,
			particleOffsetsR_ByBody_, particleLocalIdxsR_ByBody_, particleCountsR_ByChunkBody_);
	}

	for (uint32_t bodyIdx = 0; bodyIdx < N_RB_; bodyIdx++)
	{
		const uint32_t begin = particleOffsetsR_ByBody_[bodyIdx];
		const uint32_t end = particleOffsetsR_ByBody_[bodyIdx + 1];

		const float a00 = a00RB_[bodyIdx];
		const float a01 = a01RB_[bodyIdx];
		const float a02 = a02RB_[bodyIdx];
		const float a10 = a10RB_[bodyIdx];
		const float a11 = a11RB_[bodyIdx];
		const float a12 = a12RB_[bodyIdx];
		const float a20 = a20RB_[bodyIdx];
		const float a21 = a21RB_[bodyIdx];
		const float a22 = a22RB_[bodyIdx];

		// reduce rigid-particle forces of one rigid body into body force and torque
		const RigidForceTorqueAccum acc = tbb::parallel_reduce(
			tbb::blocked_range<uint32_t>(begin, end),
			RigidForceTorqueAccum{},
			[&](const tbb::blocked_range<uint32_t>& r, RigidForceTorqueAccum local) -> RigidForceTorqueAccum
			{
				for (uint32_t workIdx = r.begin(); workIdx != r.end(); workIdx++)
				{
					const uint32_t rigidParticleIdx = particleLocalIdxsR_ByBody_[workIdx];

					const float lx = xPosRelR_[rigidParticleIdx];
					const float ly = yPosRelR_[rigidParticleIdx];
					const float lz = zPosRelR_[rigidParticleIdx];

					const float xForce = xForceR[rigidParticleIdx];
					const float yForce = yForceR[rigidParticleIdx];
					const float zForce = zForceR[rigidParticleIdx];

					const float rx = std::fmaf(a00, lx, std::fmaf(a01, ly, a02 * lz));
					const float ry = std::fmaf(a10, lx, std::fmaf(a11, ly, a12 * lz));
					const float rz = std::fmaf(a20, lx, std::fmaf(a21, ly, a22 * lz));

					local.xForce += xForce;
					local.yForce += yForce;
					local.zForce += zForce;
					local.xTorque += ry * zForce - rz * yForce;
					local.yTorque += rz * xForce - rx * zForce;
					local.zTorque += rx * yForce - ry * xForce;
				}

				return local;
			},
			[](RigidForceTorqueAccum a, const RigidForceTorqueAccum& b) -> RigidForceTorqueAccum
			{
				a.Add(b);
				return a;
			}
		);

		xForceRB[bodyIdx] += acc.xForce;
		yForceRB[bodyIdx] += acc.yForce;
		zForceRB[bodyIdx] += acc.zForce;
		xTorqueRB[bodyIdx] += acc.xTorque;
		yTorqueRB[bodyIdx] += acc.yTorque;
		zTorqueRB[bodyIdx] += acc.zTorque;
	}
}

void SimBackend_CPU::PredictRigidBodies(const float timeStep)
{
	xVelPredRB_.resize(N_RB_);
	yVelPredRB_.resize(N_RB_);
	zVelPredRB_.resize(N_RB_);
	xOmegaPredRB_.resize(N_RB_);
	yOmegaPredRB_.resize(N_RB_);
	zOmegaPredRB_.resize(N_RB_);
	xAngMomPredRB_.resize(N_RB_);
	yAngMomPredRB_.resize(N_RB_);
	zAngMomPredRB_.resize(N_RB_);

	// predict from current state to avoid accumulating impulses across iterations
	// TODO: parallelize with TBB?
	for (uint32_t bodyIdx = 0; bodyIdx < N_RB_; bodyIdx++)
	{
		const float massInv = massInvRB_[bodyIdx];

		// kinematic bodies with a stop time slow down linearly until they stop
		const float stopTimeLeft = stopTimeLeftRB_[bodyIdx];
		const float slowdown = stopTimeLeft > 0.0f ? std::max(0.0f, stopTimeLeft - timeStep) / stopTimeLeft : 1.0f;

		xVelPredRB_[bodyIdx] = (xVelRB_[bodyIdx] + timeStep * xForceRB_[bodyIdx] * massInv) * slowdown;
		yVelPredRB_[bodyIdx] = (yVelRB_[bodyIdx] + timeStep * yForceRB_[bodyIdx] * massInv) * slowdown;
		zVelPredRB_[bodyIdx] = (zVelRB_[bodyIdx] + timeStep * zForceRB_[bodyIdx] * massInv) * slowdown;

		// kinematic bodies (zero inverse mass) keep their angular momentum and angular velocity
		if (!(massInv > 0.0f))
		{
			xAngMomPredRB_[bodyIdx] = xAngMomRB_[bodyIdx];
			yAngMomPredRB_[bodyIdx] = yAngMomRB_[bodyIdx];
			zAngMomPredRB_[bodyIdx] = zAngMomRB_[bodyIdx];
			xOmegaPredRB_[bodyIdx] = xOmegaRB_[bodyIdx] * slowdown;
			yOmegaPredRB_[bodyIdx] = yOmegaRB_[bodyIdx] * slowdown;
			zOmegaPredRB_[bodyIdx] = zOmegaRB_[bodyIdx] * slowdown;
			continue;
		}

		xAngMomPredRB_[bodyIdx] = xAngMomRB_[bodyIdx] + timeStep * xTorqueRB_[bodyIdx];
		yAngMomPredRB_[bodyIdx] = yAngMomRB_[bodyIdx] + timeStep * yTorqueRB_[bodyIdx];
		zAngMomPredRB_[bodyIdx] = zAngMomRB_[bodyIdx] + timeStep * zTorqueRB_[bodyIdx];

		const float a00 = a00RB_[bodyIdx], a01 = a01RB_[bodyIdx], a02 = a02RB_[bodyIdx];
		const float a10 = a10RB_[bodyIdx], a11 = a11RB_[bodyIdx], a12 = a12RB_[bodyIdx];
		const float a20 = a20RB_[bodyIdx], a21 = a21RB_[bodyIdx], a22 = a22RB_[bodyIdx];

		const float b00 = iBodyInv00RB_[bodyIdx], b01 = iBodyInv01RB_[bodyIdx], b02 = iBodyInv02RB_[bodyIdx];
		const float b10 = iBodyInv10RB_[bodyIdx], b11 = iBodyInv11RB_[bodyIdx], b12 = iBodyInv12RB_[bodyIdx];
		const float b20 = iBodyInv20RB_[bodyIdx], b21 = iBodyInv21RB_[bodyIdx], b22 = iBodyInv22RB_[bodyIdx];

		const float t00 = a00 * b00 + a01 * b10 + a02 * b20;
		const float t01 = a00 * b01 + a01 * b11 + a02 * b21;
		const float t02 = a00 * b02 + a01 * b12 + a02 * b22;
		const float t10 = a10 * b00 + a11 * b10 + a12 * b20;
		const float t11 = a10 * b01 + a11 * b11 + a12 * b21;
		const float t12 = a10 * b02 + a11 * b12 + a12 * b22;
		const float t20 = a20 * b00 + a21 * b10 + a22 * b20;
		const float t21 = a20 * b01 + a21 * b11 + a22 * b21;
		const float t22 = a20 * b02 + a21 * b12 + a22 * b22;

		const float i00 = t00 * a00 + t01 * a01 + t02 * a02;
		const float i01 = t00 * a10 + t01 * a11 + t02 * a12;
		const float i02 = t00 * a20 + t01 * a21 + t02 * a22;
		const float i10 = t10 * a00 + t11 * a01 + t12 * a02;
		const float i11 = t10 * a10 + t11 * a11 + t12 * a12;
		const float i12 = t10 * a20 + t11 * a21 + t12 * a22;
		const float i20 = t20 * a00 + t21 * a01 + t22 * a02;
		const float i21 = t20 * a10 + t21 * a11 + t22 * a12;
		const float i22 = t20 * a20 + t21 * a21 + t22 * a22;

		const float lx = xAngMomPredRB_[bodyIdx];
		const float ly = yAngMomPredRB_[bodyIdx];
		const float lz = zAngMomPredRB_[bodyIdx];
		xOmegaPredRB_[bodyIdx] = std::fmaf(i00, lx, std::fmaf(i01, ly, i02 * lz));
		yOmegaPredRB_[bodyIdx] = std::fmaf(i10, lx, std::fmaf(i11, ly, i12 * lz));
		zOmegaPredRB_[bodyIdx] = std::fmaf(i20, lx, std::fmaf(i21, ly, i22 * lz));
	}
}

void SimBackend_CPU::IntegrateRigidBodies(const float timeStep)
{
	for (uint32_t bodyIdx = 0; bodyIdx < N_RB_; bodyIdx++)
	{
		xVelRB_[bodyIdx] = xVelPredRB_[bodyIdx];
		yVelRB_[bodyIdx] = yVelPredRB_[bodyIdx];
		zVelRB_[bodyIdx] = zVelPredRB_[bodyIdx];
		xAngMomRB_[bodyIdx] = xAngMomPredRB_[bodyIdx];
		yAngMomRB_[bodyIdx] = yAngMomPredRB_[bodyIdx];
		zAngMomRB_[bodyIdx] = zAngMomPredRB_[bodyIdx];
		stopTimeLeftRB_[bodyIdx] = std::max(0.0f, stopTimeLeftRB_[bodyIdx] - timeStep);

		xCMRB_[bodyIdx] += timeStep * xVelRB_[bodyIdx];
		yCMRB_[bodyIdx] += timeStep * yVelRB_[bodyIdx];
		zCMRB_[bodyIdx] += timeStep * zVelRB_[bodyIdx];

		const float wx = xOmegaPredRB_[bodyIdx];
		const float wy = yOmegaPredRB_[bodyIdx];
		const float wz = zOmegaPredRB_[bodyIdx];

		xOmegaRB_[bodyIdx] = wx;
		yOmegaRB_[bodyIdx] = wy;
		zOmegaRB_[bodyIdx] = wz;

		const float a00 = a00RB_[bodyIdx], a01 = a01RB_[bodyIdx], a02 = a02RB_[bodyIdx];
		const float a10 = a10RB_[bodyIdx], a11 = a11RB_[bodyIdx], a12 = a12RB_[bodyIdx];
		const float a20 = a20RB_[bodyIdx], a21 = a21RB_[bodyIdx], a22 = a22RB_[bodyIdx];

		a00RB_[bodyIdx] += timeStep * (-wz * a10 + wy * a20);
		a01RB_[bodyIdx] += timeStep * (-wz * a11 + wy * a21);
		a02RB_[bodyIdx] += timeStep * (-wz * a12 + wy * a22);
		a10RB_[bodyIdx] += timeStep * ( wz * a00 - wx * a20);
		a11RB_[bodyIdx] += timeStep * ( wz * a01 - wx * a21);
		a12RB_[bodyIdx] += timeStep * ( wz * a02 - wx * a22);
		a20RB_[bodyIdx] += timeStep * (-wy * a00 + wx * a10);
		a21RB_[bodyIdx] += timeStep * (-wy * a01 + wx * a11);
		a22RB_[bodyIdx] += timeStep * (-wy * a02 + wx * a12);

		// use Gram-Schmidt algo on orientation columns
		float b1x = a00RB_[bodyIdx];
		float b1y = a10RB_[bodyIdx];
		float b1z = a20RB_[bodyIdx];
		Normalize3(b1x, b1y, b1z);

		float b2x = a01RB_[bodyIdx];
		float b2y = a11RB_[bodyIdx];
		float b2z = a21RB_[bodyIdx];
		const float b1DotA2 = Dot3(b1x, b1y, b1z, b2x, b2y, b2z);
		b2x -= b1DotA2 * b1x;
		b2y -= b1DotA2 * b1y;
		b2z -= b1DotA2 * b1z;
		Normalize3(b2x, b2y, b2z);

		float b3x = a02RB_[bodyIdx];
		float b3y = a12RB_[bodyIdx];
		float b3z = a22RB_[bodyIdx];
		const float b1DotA3 = Dot3(b1x, b1y, b1z, b3x, b3y, b3z);
		const float b2DotA3 = Dot3(b2x, b2y, b2z, b3x, b3y, b3z);
		b3x -= b1DotA3 * b1x + b2DotA3 * b2x;
		b3y -= b1DotA3 * b1y + b2DotA3 * b2y;
		b3z -= b1DotA3 * b1z + b2DotA3 * b2z;
		Normalize3(b3x, b3y, b3z);

		a00RB_[bodyIdx] = b1x; a01RB_[bodyIdx] = b2x; a02RB_[bodyIdx] = b3x;
		a10RB_[bodyIdx] = b1y; a11RB_[bodyIdx] = b2y; a12RB_[bodyIdx] = b3y;
		a20RB_[bodyIdx] = b1z; a21RB_[bodyIdx] = b2z; a22RB_[bodyIdx] = b3z;
	}
}

void SimBackend_CPU::ExecuteFullSimStep(
	const SimParams& params,
	const uint32_t N_steps)
{
	if (N_F_ == 0 && N_RB_ == 0 && !distributedFluidSolverSync_) // empty serial sim
	{
		simStep_ += N_steps;
		simTime_ += static_cast<double>(N_steps) * params.timeStep;

		return;
	}

	Step_IISPH(params);

	simStep_ += N_steps;
	simTime_ += static_cast<double>(N_steps) * params.timeStep;
}
