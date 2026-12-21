// gpu_backend_dist.cpp

// external
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <spdlog/spdlog.h>

// internal
#include "source/base/helpers.h"
#include "source/simulation/GPU/gpu_utils.h"
#include "source/simulation/GPU/backend/gpu_backend.h"
#include "source/simulation/GPU/backend/neighbor_search.cuh"
#include "source/simulation/distributed/domain_decomp.h"
#include "source/simulation/distributed/fluid_solver_sync_lists.h"
#include "source/simulation/distributed/particle_routing.h"
#include "dist_kernels.cuh"



using namespace Sim;

namespace
{
	// appends the bytes of an array to a packed byte buffer and returns the byte offset the array starts at
	template <typename T>
	uint64_t AppendArrayBytes(
		std::vector<std::byte>& bytes,
		const std::vector<T>& values)
	{
		const uint64_t arrayBegin = bytes.size();
		const std::span<const std::byte> arrayBytes = std::as_bytes(std::span(values));
		bytes.insert(bytes.end(), arrayBytes.begin(), arrayBytes.end());
		return arrayBegin;
	}

	// grows a particle field with extra capacity, keeping its first N_kept values
	// (device buffers lose their data when reallocated, unlike reserved vectors)
	template <typename T>
	void ReserveParticleFieldWithExtra(
		DeviceBuffer<T>& values,
		const uint64_t N_particles,
		const uint64_t N_kept,
		const float extraAllocCapacityPct,
		cudaStream_t stream)
	{
		if (values.Size() >= N_particles) { return; }

		DeviceBuffer<T> reserved;
		reserved.Resize(Sim::CheckedCapacityWithSlack(
			N_particles,
			Base::ExtraPercent(N_particles, extraAllocCapacityPct),
			std::numeric_limits<uint64_t>::max(),
			"GPU particle reserve"));
		if (N_kept > 0)
		{
			GPU::Check(cudaMemcpyAsync(
				reserved.Data(), values.Data(), N_kept * sizeof(T),
				cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync() D to D");
		}
		values.Swap(reserved);

		// the replaced buffer is freed when leaving this scope, after the copy finished
		GPU::StreamSync(stream);
	}

} // namespace anonymous

GPU::DomainDecompLookupDevice DomainDecompLookupDeviceData::Upload(
	const Dist::DomainDecompLookupData& data,
	const cudaStream_t stream)
{
	// halo extents as 6 floats per rank
	std::vector<float> h_haloExtentBounds(6 * data.haloExtentAABB_ByRank.size());
	for (uint64_t rank = 0; rank != data.haloExtentAABB_ByRank.size(); rank++)
	{
		const Dist::AABB& bounds = data.haloExtentAABB_ByRank[rank];
		float* const dst = h_haloExtentBounds.data() + 6 * rank;
		dst[0] = bounds.min.x; dst[1] = bounds.min.y; dst[2] = bounds.min.z;
		dst[3] = bounds.max.x; dst[4] = bounds.max.y; dst[5] = bounds.max.z;
	}

	// all arrays are packed back to back for a single copy
	// (the 8-byte SFC keys first, then arrays of 4-byte aligned values of a multiple of 4 bytes,
	// each one aligned behind the others)
	static_assert(sizeof(Dist::DomainDecompLookupOrbNode) % sizeof(float) == 0
		&& alignof(Dist::DomainDecompLookupOrbNode) == alignof(float));
	std::vector<std::byte> h_packedArrays;
	const uint64_t sfcFirstKeysBegin = AppendArrayBytes(h_packedArrays, data.sfcFirstKey_ByRank);
	const uint64_t splitPositionsBegin = AppendArrayBytes(h_packedArrays, data.splitPositions);
	const uint64_t orbNodesBegin = AppendArrayBytes(h_packedArrays, data.orbNodes);
	const uint64_t haloExtentBoundsBegin = AppendArrayBytes(h_packedArrays, h_haloExtentBounds);
	const uint64_t neighborRankOffsetsBegin = AppendArrayBytes(h_packedArrays, data.neighborRankOffsets_ByRank);
	const uint64_t neighborRanksBegin = AppendArrayBytes(h_packedArrays, data.neighborRanks);

	packedArrays.Resize(h_packedArrays.size());
	GPU::Copy_HostToDevice(packedArrays.Data(), h_packedArrays.data(), h_packedArrays.size(), stream);

	// the packed arrays are staged in a local vector
	GPU::StreamSync(stream);

	const std::byte* const d_packedArrays = packedArrays.Data();
	return
	{
		.method = data.method,
		.N_ranks = data.N_ranks,
		.splitAxis = data.splitAxis,
		.N_splitPositions = static_cast<int>(data.splitPositions.size()),
		.splitPositions = reinterpret_cast<const float*>(d_packedArrays + splitPositionsBegin),
		.orbNodes = reinterpret_cast<const Dist::DomainDecompLookupOrbNode*>(d_packedArrays + orbNodesBegin),
		.sfcOrigin = { data.sfcGrid.origin.x, data.sfcGrid.origin.y, data.sfcGrid.origin.z },
		.sfcCellLengthInv = data.sfcGrid.cellLengthInv,
		.N_sfcCells_ByAxis = { data.sfcGrid.N_cells_ByAxis[0], data.sfcGrid.N_cells_ByAxis[1], data.sfcGrid.N_cells_ByAxis[2] },
		.sfcKeyBits = data.sfcGrid.keyBits,
		.sfcStoredHaloRadius = data.sfcGrid.storedHaloRadius,
		.sfcFirstKey_ByRank = reinterpret_cast<const uint64_t*>(d_packedArrays + sfcFirstKeysBegin),
		.haloExtentBounds_ByRank = reinterpret_cast<const float*>(d_packedArrays + haloExtentBoundsBegin),
		.neighborRankOffsets_ByRank = reinterpret_cast<const uint32_t*>(d_packedArrays + neighborRankOffsetsBegin),
		.neighborRanks = reinterpret_cast<const int*>(d_packedArrays + neighborRanksBegin)
	};
}

Sync::FluidConstView SimBackend_GPU::GetFluidParticleView() const
{
	auto& F = h_viewParticlesF_;
	F.resizeAll(N_F_);
	CopyFluidParticlesToHost(F);
	GPU::StreamSync(stream_);

	return
	{
		.N_ = N_F_,
		.id = F.id,
		.xPos = F.xPos, .yPos = F.yPos, .zPos = F.zPos,
		.xVel = F.xVel, .yVel = F.yVel, .zVel = F.zVel,
		.xVelPred = F.xVelPred, .yVelPred = F.yVelPred, .zVelPred = F.zVelPred,
		.xAccPress = F.xAccPress, .yAccPress = F.yAccPress, .zAccPress = F.zAccPress,
		.sourceTerm = F.sourceTerm,
		.diagElem = F.diagElem,
		.pressure = F.pressure,
		.density = F.density
	};
}

Sync::BoundaryConstView SimBackend_GPU::GetBoundaryParticleView() const
{
	auto& B = h_viewParticlesB_;
	B.resizeAll(N_B_);
	CopyBoundaryParticlesToHost(B);
	GPU::StreamSync(stream_);

	return
	{
		.N_ = N_B_,
		.id = B.id,
		.xPos = B.xPos, .yPos = B.yPos, .zPos = B.zPos,
		.volB = B.volB,
		.psiB = B.psiB
	};
}

Sync::RigidConstView SimBackend_GPU::GetRigidParticleView() const
{
	auto& R = h_viewParticlesR_;
	R.resizeAll(N_R_);
	CopyRigidParticlesToHost(R);
	GPU::StreamSync(stream_);

	return
	{
		.N_ = N_R_,
		.id = R.id,
		.bodyId = R.bodyId,
		.xPosRel = R.xPosRel, .yPosRel = R.yPosRel, .zPosRel = R.zPosRel,
		.volR = R.volR,
		.psiR = R.psiR
	};
}

Sync::ParticlePositionConstView SimBackend_GPU::GetRigidParticleWorldPositionView() const
{
	h_viewXPosR_.resize(N_R_);
	h_viewYPosR_.resize(N_R_);
	h_viewZPosR_.resize(N_R_);
	if (N_R_ > 0)
	{
		GPU::Copy_DeviceToHost(h_viewXPosR_.data(), d_xPosR_.Data(), N_R_, stream_);
		GPU::Copy_DeviceToHost(h_viewYPosR_.data(), d_yPosR_.Data(), N_R_, stream_);
		GPU::Copy_DeviceToHost(h_viewZPosR_.data(), d_zPosR_.Data(), N_R_, stream_);
		GPU::StreamSync(stream_);
	}

	return { h_viewXPosR_, h_viewYPosR_, h_viewZPosR_ };
}

void SimBackend_GPU::SetDomainDecomp(
	const Dist::IDomainDecomp& domainDecomp,
	const int rank, const int N_ranks)
{
	domainDecomp_ = &domainDecomp;
	rank_ = rank;
	N_ranks_ = N_ranks;

	Dist::DomainDecompLookupData lookupData;
	domainDecomp.FillLookupData(lookupData);
	domainDecompLookup_ = d_domainDecompLookup_.Upload(lookupData, stream_);
	innerExtentAABB_ = Dist::InnerExtentAABB(domainDecomp, rank);
}

bool SimBackend_GPU::RouteOwnedFluidParticles(
	const uint32_t N_ownedF, const uint32_t N_localF,
	const std::span<uint32_t> N_particles_ByRouteBucket,
	std::string* failMsg)
{
	if (N_localF != N_F_ || N_ownedF > N_localF)
	{
		if (failMsg) { *failMsg = "Fluid particle layout does not match the backend fluid particle count."; }
		return false;
	}

	return RouteOwnedParticlesOnDevice(
		d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF,
		redistPayloadsF_, N_particles_ByRouteBucket, "Fluid", failMsg);
}

bool SimBackend_GPU::RouteOwnedBoundaryParticles(
	const uint32_t N_ownedB, const uint32_t N_localB,
	const std::span<uint32_t> N_particles_ByRouteBucket,
	std::string* failMsg)
{
	if (N_localB != N_B_ || N_ownedB > N_localB)
	{
		if (failMsg) { *failMsg = "Boundary particle layout does not match the backend boundary particle count."; }
		return false;
	}

	return RouteOwnedParticlesOnDevice(
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(), N_ownedB,
		redistPayloadsB_, N_particles_ByRouteBucket, "Boundary", failMsg);
}

bool SimBackend_GPU::RouteOwnedRigidParticles(
	const uint32_t N_ownedR, const uint32_t N_localR,
	const std::span<uint32_t> N_particles_ByRouteBucket,
	std::string* failMsg)
{
	if (N_localR != N_R_ || N_ownedR > N_localR)
	{
		if (failMsg) { *failMsg = "Rigid particle layout does not match the backend rigid particle count."; }
		return false;
	}
	if (GPU::Launch_CountNonFinitePositions(d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(), N_ownedR, stream_) > 0)
	{
		if (failMsg) { *failMsg = "Rigid particle position is not finite."; }
		return false;
	}

	return RouteOwnedParticlesOnDevice(
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(), N_ownedR,
		redistPayloadsR_, N_particles_ByRouteBucket, "Rigid", failMsg);
}

bool SimBackend_GPU::RouteOwnedParticlesOnDevice(
	const float* xPos, const float* yPos, const float* zPos,
	const uint32_t N_owned,
	PayloadSegmentDeviceStorage& payloads,
	const std::span<uint32_t> N_particles_ByRouteBucket,
	const char* particleTypeName,
	std::string* failMsg)
{
	if (!domainDecomp_)
	{
		if (failMsg) { *failMsg = std::string(particleTypeName) + " particle routing requires a domain decomp."; }
		return false;
	}
	const Dist::IDomainDecomp& domainDecomp = *domainDecomp_;
	const int rank = rank_;
	const int N_ranks = N_ranks_;
	if (N_particles_ByRouteBucket.size() != 2 * static_cast<uint64_t>(N_ranks))
	{
		if (failMsg) { *failMsg = std::string(particleTypeName) + " particle route counts do not match the rank count."; }
		return false;
	}

	// decide the new owner and the halo destinations of every owned particle
	const float extraPct = particleFieldExtraAllocCapacityPct_;
	neighborSearch_->InvalidateReusableCellIds();
	EnsureNsSharedScratchCapacity(3ull * N_owned * sizeof(uint32_t));
	int* const d_routeOwnerRanks = reinterpret_cast<int*>(d_nsSharedScratch_.Data());
	uint32_t* const d_particleCountsScratch = reinterpret_cast<uint32_t*>(d_nsSharedScratch_.Data()) + N_owned;
	uint32_t* const d_particleCountEndsScratch = d_particleCountsScratch + N_owned;

	// particles inside the own box keep this rank without an owner lookup
	const Dist::AABB ownedExtentAABB =
		domainDecomp.SfcHilbertCellLookup() ? Dist::AABB{} : domainDecomp.OwnedExtentAABB(rank);
	GPU::Launch_ClassifyOwnedParticleRoutes(
		domainDecompLookup_,
		xPos, yPos, zPos,
		N_owned, rank, ownedExtentAABB, innerExtentAABB_, stream_,
		d_routeOwnerRanks, d_particleCountsScratch);

	uint32_t N_departing = 0;
	uint32_t N_outer = 0;
	uint32_t N_unroutable = 0;
	GPU::Launch_CountOwnedParticleRoutes(
		d_routeOwnerRanks, d_particleCountsScratch, N_owned, rank, stream_,
		N_departing, N_outer, N_unroutable);
	if (N_unroutable > 0)
	{
		if (failMsg) { *failMsg = std::string(particleTypeName) + " particle owner rank is out of range."; }
		return false;
	}

	// list the departing and the outer particles, then the halo routes of the outer ones
	ReserveParticleFieldWithExtra(d_routeDepartingLocalIdxs_, N_departing, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_routeDepartingOwnerRanks_, N_departing, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_routeOuterLocalIdxs_, N_outer, 0, extraPct, stream_);
	GPU::Launch_CollectOwnedParticleRoutes(
		d_routeOwnerRanks, d_particleCountsScratch, N_owned, rank, stream_,
		d_routeDepartingLocalIdxs_.Data(), d_routeDepartingOwnerRanks_.Data(), d_routeOuterLocalIdxs_.Data());

	uint32_t N_haloRoutes = 0;
	GPU::Launch_ScanCountsAtLocalIdxs(
		d_particleCountsScratch, d_routeOuterLocalIdxs_.Data(), N_outer, stream_,
		d_particleCountEndsScratch, N_haloRoutes);
	ReserveParticleFieldWithExtra(d_routeHaloDstRanks_, N_haloRoutes, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_routeHaloLocalIdxs_, N_haloRoutes, 0, extraPct, stream_);
	GPU::Launch_FillOwnedParticleHaloRoutes(
		domainDecompLookup_,
		xPos, yPos, zPos,
		d_routeOwnerRanks, d_routeOuterLocalIdxs_.Data(), N_outer, d_particleCountEndsScratch, stream_,
		d_routeHaloDstRanks_.Data(), d_routeHaloLocalIdxs_.Data());

	// group the routes into the send segments, per destination rank owned then halo, then the local halos
	// (the outer fluid list follows from the solver sync lists instead of the outer flags)
	const uint32_t N_routes = N_departing + N_haloRoutes;
	const uint32_t N_segments = 2 * static_cast<uint32_t>(N_ranks) + 1;
	ReserveParticleFieldWithExtra(payloads.packLocalIdxs, N_routes, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(payloads.sendSegmentBegins, N_segments + 1ull, 0, extraPct, stream_);
	// (the shared scratch holds nothing of the routing anymore, its halo route fill is done)
	const uint64_t groupScratchBytes = GPU::QueryGroupOwnedParticleRoutesScratchBytes(N_routes, N_ranks);
	EnsureNsSharedScratchCapacity(groupScratchBytes);
	GPU::Launch_GroupOwnedParticleRoutesBySegment(
		d_routeDepartingLocalIdxs_.Data(), d_routeDepartingOwnerRanks_.Data(), N_departing,
		d_routeHaloLocalIdxs_.Data(), d_routeHaloDstRanks_.Data(), N_haloRoutes,
		rank, N_ranks, stream_,
		d_nsSharedScratch_.Data(), groupScratchBytes,
		payloads.packLocalIdxs.Data(), payloads.sendSegmentBegins.Data());

	// fill the holes of the departing particles inside the retained prefix from the old tail
	ReserveParticleFieldWithExtra(payloads.compactionMoves, N_departing, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_routeCompactionMoveCount_, 1, 0, extraPct, stream_);
	payloads.N_keptOwned = N_owned - N_departing;
	GPU::Launch_BuildCompactionMoves(
		d_routeDepartingLocalIdxs_.Data(), N_departing, N_owned, stream_,
		payloads.compactionMoves.Data(), d_routeCompactionMoveCount_.Data());

	// only the segment begins with the move count leave the device
	payloads.h_sendSegmentBegins.resize(N_segments + 1ull);
	GPU::Copy_DeviceToHost(payloads.h_sendSegmentBegins.data(), payloads.sendSegmentBegins.Data(), N_segments + 1ull, stream_);
	GPU::Copy_DeviceToHost(&payloads.N_compactionMoves, d_routeCompactionMoveCount_.Data(), 1, stream_);
	GPU::StreamSync(stream_);

	// counts per route bucket, where this rank counts the kept owned particles and the local halos
	const std::vector<uint32_t>& segmentBegins = payloads.h_sendSegmentBegins;
	for (int dstRank = 0; dstRank != N_ranks; dstRank++)
	{
		const uint64_t ownedSegment = 2 * static_cast<uint64_t>(dstRank);
		N_particles_ByRouteBucket[dstRank] = segmentBegins[ownedSegment + 1] - segmentBegins[ownedSegment];
		N_particles_ByRouteBucket[N_ranks + dstRank] = segmentBegins[ownedSegment + 2] - segmentBegins[ownedSegment + 1];
	}
	N_particles_ByRouteBucket[rank] = N_owned - N_departing;
	N_particles_ByRouteBucket[N_ranks + rank] = segmentBegins[N_segments] - segmentBegins[N_segments - 1];

	return true;
}

uint32_t PayloadSegmentDeviceStorage::ReserveSends(
	const float extraAllocCapacityPct,
	const cudaStream_t stream)
{
	const uint32_t N_total = h_sendSegmentBegins.back();
	ReserveParticleFieldWithExtra(sendIds, N_total, 0, extraAllocCapacityPct, stream);
	ReserveParticleFieldWithExtra(sendFields, static_cast<uint64_t>(N_fields) * N_total, 0, extraAllocCapacityPct, stream);
	return N_total;
}

void PayloadSegmentDeviceStorage::ReserveReceives(
	const std::span<const uint32_t> N_particles_BySegment,
	const float extraAllocCapacityPct,
	const cudaStream_t stream)
{
	const uint64_t N_segments = N_particles_BySegment.size();
	h_recvSegmentBegins.resize(N_segments + 1);
	for (uint64_t segmentIdx = 0; segmentIdx != N_segments; segmentIdx++)
	{
		h_recvSegmentBegins[segmentIdx + 1] = h_recvSegmentBegins[segmentIdx] + N_particles_BySegment[segmentIdx];
	}
	const uint32_t N_total = h_recvSegmentBegins.back();
	ReserveParticleFieldWithExtra(recvIds, N_total, 0, extraAllocCapacityPct, stream);
	ReserveParticleFieldWithExtra(recvFields, static_cast<uint64_t>(N_fields) * N_total, 0, extraAllocCapacityPct, stream);
}

PayloadSegmentBytes PayloadSegmentDeviceStorage::SendSegment(
	const uint32_t segmentIdx)
{
	const uint64_t segmentBegin = h_sendSegmentBegins[segmentIdx];
	const uint64_t N = h_sendSegmentBegins[segmentIdx + 1] - segmentBegin;
	return
	{
		.ids = std::span<std::byte>(
			reinterpret_cast<std::byte*>(sendIds.Data() + segmentBegin), N * sizeof(uint64_t)),
		.fields = std::span<std::byte>(
			reinterpret_cast<std::byte*>(sendFields.Data() + N_fields * segmentBegin), N_fields * N * sizeof(float))
	};
}

PayloadSegmentBytes PayloadSegmentDeviceStorage::RecvSegment(
	const uint32_t segmentIdx)
{
	const uint64_t segmentBegin = h_recvSegmentBegins[segmentIdx];
	const uint64_t N = h_recvSegmentBegins[segmentIdx + 1] - segmentBegin;
	return
	{
		.ids = std::span<std::byte>(
			reinterpret_cast<std::byte*>(recvIds.Data() + segmentBegin), N * sizeof(uint64_t)),
		.fields = std::span<std::byte>(
			reinterpret_cast<std::byte*>(recvFields.Data() + N_fields * segmentBegin), N_fields * N * sizeof(float))
	};
}

void SimBackend_GPU::PackFluidRedistributionPayloads()
{
	PayloadSegmentDeviceStorage& payloads = redistPayloadsF_;
	const uint32_t N_total = payloads.ReserveSends(particleFieldExtraAllocCapacityPct_, stream_);
	GPU::Launch_PackFluidPayloadSegments(
		payloads.packLocalIdxs.Data(), N_total,
		payloads.sendSegmentBegins.Data(), payloads.N_sendSegments(),
		d_idF_.Data(),
		d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
		d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
		d_pressureF_.Data(),
		stream_,
		payloads.sendIds.Data(), payloads.sendFields.Data());

	// MPI reads the packed payloads right after
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::ReserveFluidRedistributionReceives(
	const std::span<const uint32_t> N_particles_BySegment)
{
	redistPayloadsF_.ReserveReceives(N_particles_BySegment, particleFieldExtraAllocCapacityPct_, stream_);
}

PayloadSegmentBytes SimBackend_GPU::GetFluidRedistributionSendSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsF_.SendSegment(segmentIdx);
}

PayloadSegmentBytes SimBackend_GPU::GetFluidRedistributionRecvSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsF_.RecvSegment(segmentIdx);
}

void SimBackend_GPU::PackBoundaryRedistributionPayloads()
{
	PayloadSegmentDeviceStorage& payloads = redistPayloadsB_;
	const uint32_t N_total = payloads.ReserveSends(particleFieldExtraAllocCapacityPct_, stream_);
	GPU::Launch_PackBoundaryPayloadSegments(
		payloads.packLocalIdxs.Data(), N_total,
		payloads.sendSegmentBegins.Data(), payloads.N_sendSegments(),
		d_idB_.Data(),
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
		d_volB_.Data(), d_psiB_.Data(),
		stream_,
		payloads.sendIds.Data(), payloads.sendFields.Data());

	// MPI reads the packed payloads right after
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::ReserveBoundaryRedistributionReceives(
	const std::span<const uint32_t> N_particles_BySegment)
{
	redistPayloadsB_.ReserveReceives(N_particles_BySegment, particleFieldExtraAllocCapacityPct_, stream_);
}

PayloadSegmentBytes SimBackend_GPU::GetBoundaryRedistributionSendSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsB_.SendSegment(segmentIdx);
}

PayloadSegmentBytes SimBackend_GPU::GetBoundaryRedistributionRecvSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsB_.RecvSegment(segmentIdx);
}

void SimBackend_GPU::PackRigidRedistributionPayloads()
{
	PayloadSegmentDeviceStorage& payloads = redistPayloadsR_;
	const uint32_t N_total = payloads.ReserveSends(particleFieldExtraAllocCapacityPct_, stream_);
	GPU::Launch_PackRigidPayloadSegments(
		payloads.packLocalIdxs.Data(), N_total,
		payloads.sendSegmentBegins.Data(), payloads.N_sendSegments(),
		d_idR_.Data(),
		d_bodyIdR_.Data(),
		d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
		d_volR_.Data(), d_psiR_.Data(),
		stream_,
		payloads.sendIds.Data(), payloads.sendFields.Data());

	// MPI reads the packed payloads right after
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::ReserveRigidRedistributionReceives(
	const std::span<const uint32_t> N_particles_BySegment)
{
	redistPayloadsR_.ReserveReceives(N_particles_BySegment, particleFieldExtraAllocCapacityPct_, stream_);
}

PayloadSegmentBytes SimBackend_GPU::GetRigidRedistributionSendSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsR_.SendSegment(segmentIdx);
}

PayloadSegmentBytes SimBackend_GPU::GetRigidRedistributionRecvSegment(
	const uint32_t segmentIdx)
{
	return redistPayloadsR_.RecvSegment(segmentIdx);
}

void SimBackend_GPU::BuildOwnedRepartitionProfile(
	const Dist::DomainDecompProfileBinning& binning,
	const Dist::ParticleTypeWeights& weights,
	const uint32_t N_ownedF, const uint32_t N_ownedB, const uint32_t N_ownedR,
	Dist::DomainDecompRepartitionProfile& profile)
{
	if (N_ownedF > N_F_ || N_ownedB > N_B_ || N_ownedR > N_R_)
	{
		throw std::runtime_error("Owned particle counts exceed the backend particle counts.");
	}

	// bin the owned particle weights of every particle type, the rigid ones by their world positions
	Dist::ValidateProfileBinning(binning);
	Dist::ResetRepartitionProfile(binning, profile);
	AccumulateRepartitionProfileOnDevice(
		d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF,
		Dist::ParticleWeightsFluid(weights, d_nbrCountFF_.Data(), d_nbrCountFB_.Data(), d_nbrCountFR_.Data()),
		binning, profile.ownedWeightByUnitF, "fluid");
	AccumulateRepartitionProfileOnDevice(
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(), N_ownedB,
		Dist::ParticleWeightsBoundary(weights),
		binning, profile.ownedWeightByUnitB, "boundary");
	AccumulateRepartitionProfileOnDevice(
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(), N_ownedR,
		Dist::ParticleWeightsRigid(weights, d_nbrCountRF_.Data(), d_nbrCountRB_.Data(), d_nbrCountRR_.Data()),
		binning, profile.ownedWeightByUnitR, "rigid");
}

void SimBackend_GPU::AccumulateRepartitionProfileOnDevice(
	const float* xPos, const float* yPos, const float* zPos,
	const uint32_t N_owned,
	const Dist::ParticleWeightView& weights,
	const Dist::DomainDecompProfileBinning& binning,
	std::vector<uint64_t>& profileByUnit,
	const char* particleTypeName)
{
	if (GPU::Launch_CountNonFinitePositions(xPos, yPos, zPos, N_owned, stream_) > 0)
	{
		throw std::runtime_error(
			std::string("Cannot build a repartition profile from an invalid ") +
			particleTypeName + " particle position.");
	}

	// weigh on the device, then download the bins
	const uint64_t N_bins = binning.BinCount();
	d_repartitionProfileScratch_.Resize(N_bins);
	GPU::MemsetZero(d_repartitionProfileScratch_.Data(), N_bins, stream_);
	GPU::Launch_AccumulateRepartitionProfile(
		xPos, yPos, zPos, N_owned, weights, binning, stream_, d_repartitionProfileScratch_.Data());
	GPU::Copy_DeviceToHost(profileByUnit.data(), d_repartitionProfileScratch_.Data(), N_bins, stream_);
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::AccumulateOrbLevelProfile(
	const Dist::OrbLevelProfileQuery& query,
	const uint32_t N_ownedF, const uint32_t N_ownedB, const uint32_t N_ownedR,
	std::vector<uint64_t>& weightBySlotAxisBin)
{
	if (N_ownedF > N_F_ || N_ownedB > N_B_ || N_ownedR > N_R_)
	{
		throw std::runtime_error("Owned particle counts exceed the backend particle counts.");
	}
	if (weightBySlotAxisBin.size() != 3ull * query.N_slots * query.N_binsPerAxis)
	{
		throw std::runtime_error("ORB level profile bins do not match the level query.");
	}

	// positions are checked once per repartition, at the root level
	if (query.level == 0)
	{
		if (GPU::Launch_CountNonFinitePositions(d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF, stream_) > 0)
		{
			throw std::runtime_error("Cannot build an ORB level profile from an invalid fluid particle position.");
		}
		if (GPU::Launch_CountNonFinitePositions(d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(), N_ownedB, stream_) > 0)
		{
			throw std::runtime_error("Cannot build an ORB level profile from an invalid boundary particle position.");
		}
		if (GPU::Launch_CountNonFinitePositions(d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(), N_ownedR, stream_) > 0)
		{
			throw std::runtime_error("Cannot build an ORB level profile from an invalid rigid particle position.");
		}
	}

	// upload the query arrays, then bin the owned particles of every particle type, the rigid ones by their world positions
	d_orbLevelNodes_.Resize(query.nodes.size());
	d_orbLevelDepth_ByNode_.Resize(query.depth_ByNode.size());
	d_orbLevelSlot_ByNode_.Resize(query.slot_ByNode.size());
	d_orbLevelBinMin_BySlotAxis_.Resize(query.binMin_BySlotAxis.size());
	d_orbLevelBinWidthInv_BySlotAxis_.Resize(query.binWidthInv_BySlotAxis.size());
	GPU::Copy_HostToDevice(d_orbLevelNodes_.Data(), query.nodes.data(), query.nodes.size(), stream_);
	GPU::Copy_HostToDevice(d_orbLevelDepth_ByNode_.Data(), query.depth_ByNode.data(), query.depth_ByNode.size(), stream_);
	GPU::Copy_HostToDevice(d_orbLevelSlot_ByNode_.Data(), query.slot_ByNode.data(), query.slot_ByNode.size(), stream_);
	GPU::Copy_HostToDevice(
		d_orbLevelBinMin_BySlotAxis_.Data(), query.binMin_BySlotAxis.data(), query.binMin_BySlotAxis.size(), stream_);
	GPU::Copy_HostToDevice(
		d_orbLevelBinWidthInv_BySlotAxis_.Data(), query.binWidthInv_BySlotAxis.data(), query.binWidthInv_BySlotAxis.size(), stream_);

	const uint64_t N_bins = weightBySlotAxisBin.size();
	d_repartitionProfileScratch_.Resize(N_bins);
	GPU::MemsetZero(d_repartitionProfileScratch_.Data(), N_bins, stream_);
	GPU::Launch_AccumulateOrbLevelProfile(
		d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF,
		d_orbLevelNodes_.Data(), d_orbLevelDepth_ByNode_.Data(), query.level, d_orbLevelSlot_ByNode_.Data(),
		d_orbLevelBinMin_BySlotAxis_.Data(), d_orbLevelBinWidthInv_BySlotAxis_.Data(), query.N_binsPerAxis,
		Dist::ParticleWeightsFluid(query.weights, d_nbrCountFF_.Data(), d_nbrCountFB_.Data(), d_nbrCountFR_.Data()),
		stream_, d_repartitionProfileScratch_.Data());
	GPU::Launch_AccumulateOrbLevelProfile(
		d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(), N_ownedB,
		d_orbLevelNodes_.Data(), d_orbLevelDepth_ByNode_.Data(), query.level, d_orbLevelSlot_ByNode_.Data(),
		d_orbLevelBinMin_BySlotAxis_.Data(), d_orbLevelBinWidthInv_BySlotAxis_.Data(), query.N_binsPerAxis,
		Dist::ParticleWeightsBoundary(query.weights),
		stream_, d_repartitionProfileScratch_.Data());
	GPU::Launch_AccumulateOrbLevelProfile(
		d_xPosR_.Data(), d_yPosR_.Data(), d_zPosR_.Data(), N_ownedR,
		d_orbLevelNodes_.Data(), d_orbLevelDepth_ByNode_.Data(), query.level, d_orbLevelSlot_ByNode_.Data(),
		d_orbLevelBinMin_BySlotAxis_.Data(), d_orbLevelBinWidthInv_BySlotAxis_.Data(), query.N_binsPerAxis,
		Dist::ParticleWeightsRigid(query.weights, d_nbrCountRF_.Data(), d_nbrCountRB_.Data(), d_nbrCountRR_.Data()),
		stream_, d_repartitionProfileScratch_.Data());

	// add the device bins to the level bins
	h_orbLevelWeightBySlotAxisBin_.resize(N_bins);
	GPU::Copy_DeviceToHost(h_orbLevelWeightBySlotAxisBin_.data(), d_repartitionProfileScratch_.Data(), N_bins, stream_);
	GPU::StreamSync(stream_);
	for (uint64_t bin = 0; bin != N_bins; bin++) { weightBySlotAxisBin[bin] += h_orbLevelWeightBySlotAxisBin_[bin]; }
}

void SimBackend_GPU::SumOwnedNeighborCounts(
	const Dist::ParticleTypeWeights& weights,
	const uint32_t N_ownedF, const uint32_t N_ownedR,
	Dist::OwnedNeighborCountSums& sums)
{
	if (N_ownedF > N_F_ || N_ownedR > N_R_)
	{
		throw std::runtime_error("Owned particle counts exceed the backend particle counts.");
	}

	// only the lists with a neighbor weight are summed
	sums = {};
	if (weights.weightFF != 0) { sums.N_nbrsFF = GPU::Launch_SumNeighborCounts(d_nbrCountFF_.Data(), N_ownedF, stream_); }
	if (weights.weightFB != 0) { sums.N_nbrsFB = GPU::Launch_SumNeighborCounts(d_nbrCountFB_.Data(), N_ownedF, stream_); }
	if (weights.weightFR != 0) { sums.N_nbrsFR = GPU::Launch_SumNeighborCounts(d_nbrCountFR_.Data(), N_ownedF, stream_); }
	if (weights.weightRF != 0) { sums.N_nbrsRF = GPU::Launch_SumNeighborCounts(d_nbrCountRF_.Data(), N_ownedR, stream_); }
	if (weights.weightRB != 0) { sums.N_nbrsRB = GPU::Launch_SumNeighborCounts(d_nbrCountRB_.Data(), N_ownedR, stream_); }
	if (weights.weightRR != 0) { sums.N_nbrsRR = GPU::Launch_SumNeighborCounts(d_nbrCountRR_.Data(), N_ownedR, stream_); }
}

void SimBackend_GPU::ApplyParticleRedistribution(
	const FluidRedistributionMutation& mutationF,
	const BoundaryRedistributionMutation* mutationB,
	const RigidRedistributionMutation& mutationR,
	const SimParams& params)
{
	(void)params;

	const bool redistributeParticlesB = mutationB != nullptr;
	if (!redistributeParticlesB && !useDistributedParticleLayout_)
	{
		throw std::runtime_error(
			"Particle redistribution without boundary mutation requires a configured particle layout.");
	}
	const PayloadSegmentDeviceStorage& payloadsF = redistPayloadsF_;
	const PayloadSegmentDeviceStorage& payloadsB = redistPayloadsB_;
	const PayloadSegmentDeviceStorage& payloadsR = redistPayloadsR_;
	if (payloadsF.h_sendSegmentBegins.size() < 2 || payloadsR.h_sendSegmentBegins.size() < 2 ||
		(redistributeParticlesB && payloadsB.h_sendSegmentBegins.size() < 2))
	{
		throw std::runtime_error("Particle redistribution payloads have to be packed before the mutation.");
	}
	// compaction follows the moves of the latest routing, which kept exactly the retained particles
	if (mutationF.N_retained != payloadsF.N_keptOwned ||
		(redistributeParticlesB && mutationB->N_retained != payloadsB.N_keptOwned) ||
		mutationR.N_retained != payloadsR.N_keptOwned)
	{
		throw std::runtime_error("Particle redistribution mutation does not match the latest particle routing.");
	}
	if (mutationF.N_owned != mutationF.N_retained + payloadsF.N_recvOwned())
	{
		throw std::runtime_error("Fluid redistribution mutation does not match the received fluid payloads.");
	}
	if (redistributeParticlesB && mutationB->N_owned != mutationB->N_retained + payloadsB.N_recvOwned())
	{
		throw std::runtime_error("Boundary redistribution mutation does not match the received boundary payloads.");
	}
	if (mutationR.N_owned != mutationR.N_retained + payloadsR.N_recvOwned())
	{
		throw std::runtime_error("Rigid redistribution mutation does not match the received rigid payloads.");
	}
	const uint32_t N_appendedF = payloadsF.N_recv() + payloadsF.N_localHalo();
	const uint32_t N_finalF = mutationF.N_retained + N_appendedF;
	const uint32_t N_finalB = redistributeParticlesB
		? mutationB->N_retained + payloadsB.N_recv() + payloadsB.N_localHalo()
		: N_B_;
	const uint32_t N_finalR = mutationR.N_retained + payloadsR.N_recv() + payloadsR.N_localHalo();
	const uint32_t N_finalChunksF = GPU::SellChunkNumTotal(N_finalF);
	const uint32_t N_finalChunksR = GPU::SellChunkNumTotal(N_finalR);
	const float extraPct = particleFieldExtraAllocCapacityPct_;

	// reserve all required field capacity before compacting particles in place,
	// keeping the current particles (old tail included) where a field gets reallocated
	ReserveParticleFieldWithExtra(d_idF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xPosF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yPosF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zPosF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xVelF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yVelF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zVelF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xVelPredF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yVelPredF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zVelPredF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xAccPressF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yAccPressF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zAccPressF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_sourceTermF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_diagElemF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_pressureF_, N_finalF, N_F_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_densityF_, N_finalF, N_F_, extraPct, stream_);
	if (redistributeParticlesB)
	{
		ReserveParticleFieldWithExtra(d_idB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_xPosB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_yPosB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_zPosB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_volB_, N_finalB, N_B_, extraPct, stream_);
		ReserveParticleFieldWithExtra(d_psiB_, N_finalB, N_B_, extraPct, stream_);
	}
	ReserveParticleFieldWithExtra(d_idR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_bodyIdR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xPosRelR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yPosRelR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zPosRelR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_volR_, N_finalR, N_R_, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_psiR_, N_finalR, N_R_, extraPct, stream_);

	// derived rigid fields and neighbor storage keep nothing, they are rewritten before being read
	ReserveParticleFieldWithExtra(d_xPosR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yPosR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zPosR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xVelR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yVelR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zVelR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xVelPredR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yVelPredR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zVelPredR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_xForceR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_yForceR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_zForceR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_particleLocalIdxsR_ByBody_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountFF_, N_finalF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountFB_, N_finalF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountFR_, N_finalF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkMaxCountFF_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkMaxCountFB_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkMaxCountFR_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdxFF_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdxFB_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdxFR_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdx2FF_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkFormatFF_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkFormatFB_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkFormatFR_, N_finalChunksF, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkOffsetsFF_, N_finalChunksF + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkOffsetsFB_, N_finalChunksF + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkOffsetsFR_, N_finalChunksF + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountRF_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountRB_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrCountRR_, N_finalR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkMaxCountRF_, N_finalChunksR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkMaxCountRB_, N_finalChunksR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkMaxCountRR_, N_finalChunksR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdxRF_, N_finalChunksR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdxRB_, N_finalChunksR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkBaseIdxRR_, N_finalChunksR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkFormatRF_, N_finalChunksR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkFormatRB_, N_finalChunksR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkFormatRR_, N_finalChunksR, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkOffsetsRF_, N_finalChunksR + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkOffsetsRB_, N_finalChunksR + 1ull, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_nbrChunkOffsetsRR_, N_finalChunksR + 1ull, 0, extraPct, stream_);

	// compact retained fluid particles into a dense prefix, filling its holes with particles from the old tail
	GPU::Launch_CompactFluidParticles(
		payloadsF.compactionMoves.Data(), payloadsF.N_compactionMoves, stream_,
		d_idF_.Data(),
		d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
		d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
		d_xVelPredF_.Data(), d_yVelPredF_.Data(), d_zVelPredF_.Data(),
		d_xAccPressF_.Data(), d_yAccPressF_.Data(), d_zAccPressF_.Data(),
		d_sourceTermF_.Data(),
		d_diagElemF_.Data(),
		d_pressureF_.Data(),
		d_densityF_.Data());

	if (redistributeParticlesB)
	{
		// compact retained boundary particles into a dense prefix, filling its holes with particles from the old tail
		GPU::Launch_CompactBoundaryParticles(
			payloadsB.compactionMoves.Data(), payloadsB.N_compactionMoves, stream_,
			d_idB_.Data(),
			d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
			d_volB_.Data(),
			d_psiB_.Data());
	}

	// compact retained rigid fields together
	GPU::Launch_CompactRigidParticles(
		payloadsR.compactionMoves.Data(), payloadsR.N_compactionMoves, stream_,
		d_idR_.Data(),
		d_bodyIdR_.Data(),
		d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
		d_volR_.Data(),
		d_psiR_.Data());

	N_F_ = N_finalF;
	if (redistributeParticlesB) { N_B_ = N_finalB; }
	N_R_ = N_finalR;

	// append received owners, local halos, and received halos after the retained fluid prefix
	const uint32_t fluidAppendBegin = mutationF.N_retained;
	uint32_t fluidAppendLocalIdx = fluidAppendBegin;
	const auto appendFluidPayloadSegment = [&](const uint64_t* ids, const float* fields, const uint32_t N)
	{
		GPU::Launch_AppendFluidPayloadSegment(
			ids, fields, N, fluidAppendLocalIdx, stream_,
			d_idF_.Data(),
			d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(),
			d_xVelF_.Data(), d_yVelF_.Data(), d_zVelF_.Data(),
			d_pressureF_.Data());
		fluidAppendLocalIdx += N;
	};
	const auto appendFluidRecvSegments = [&](const uint32_t beginSegmentIdx, const uint32_t endSegmentIdx)
	{
		for (uint32_t segmentIdx = beginSegmentIdx; segmentIdx != endSegmentIdx; segmentIdx++)
		{
			const uint32_t segmentBegin = payloadsF.h_recvSegmentBegins[segmentIdx];
			appendFluidPayloadSegment(
				payloadsF.RecvIdsAt(segmentBegin), payloadsF.RecvFieldsOf(segmentIdx),
				payloadsF.h_recvSegmentBegins[segmentIdx + 1] - segmentBegin);
		}
	};
	appendFluidRecvSegments(0, payloadsF.N_recvSegments() / 2);
	appendFluidPayloadSegment(
		payloadsF.sendIds.Data() + payloadsF.LocalHaloBegin(),
		payloadsF.sendFields.Data() + N_FLUID_PAYLOAD_FIELDS * static_cast<uint64_t>(payloadsF.LocalHaloBegin()),
		payloadsF.N_localHalo());
	appendFluidRecvSegments(payloadsF.N_recvSegments() / 2, payloadsF.N_recvSegments());

	// velPred, accPress, sourceTerm, diagElem, and density are not transferred, the next solver step writes them first
	// (zeroed to keep reallocated device memory defined)
	GPU::MemsetZero(d_xVelPredF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_yVelPredF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_zVelPredF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_xAccPressF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_yAccPressF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_zAccPressF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_sourceTermF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_diagElemF_.Data() + fluidAppendBegin, N_appendedF, stream_);
	GPU::MemsetZero(d_densityF_.Data() + fluidAppendBegin, N_appendedF, stream_);

	if (redistributeParticlesB)
	{
		// append received owners, local halos, and received halos after the retained boundary prefix
		uint32_t boundaryAppendLocalIdx = mutationB->N_retained;
		const auto appendBoundaryPayloadSegment = [&](const uint64_t* ids, const float* fields, const uint32_t N)
		{
			GPU::Launch_AppendBoundaryPayloadSegment(
				ids, fields, N, boundaryAppendLocalIdx, stream_,
				d_idB_.Data(),
				d_xPosB_.Data(), d_yPosB_.Data(), d_zPosB_.Data(),
				d_volB_.Data(), d_psiB_.Data());
			boundaryAppendLocalIdx += N;
		};
		const auto appendBoundaryRecvSegments = [&](const uint32_t beginSegmentIdx, const uint32_t endSegmentIdx)
		{
			for (uint32_t segmentIdx = beginSegmentIdx; segmentIdx != endSegmentIdx; segmentIdx++)
			{
				const uint32_t segmentBegin = payloadsB.h_recvSegmentBegins[segmentIdx];
				appendBoundaryPayloadSegment(
					payloadsB.RecvIdsAt(segmentBegin), payloadsB.RecvFieldsOf(segmentIdx),
					payloadsB.h_recvSegmentBegins[segmentIdx + 1] - segmentBegin);
			}
		};
		appendBoundaryRecvSegments(0, payloadsB.N_recvSegments() / 2);
		appendBoundaryPayloadSegment(
			payloadsB.sendIds.Data() + payloadsB.LocalHaloBegin(),
			payloadsB.sendFields.Data() + N_BOUNDARY_PAYLOAD_FIELDS * static_cast<uint64_t>(payloadsB.LocalHaloBegin()),
			payloadsB.N_localHalo());
		appendBoundaryRecvSegments(payloadsB.N_recvSegments() / 2, payloadsB.N_recvSegments());
	}

	// append received owners, local halos, and received halos after the retained rigid prefix
	uint32_t rigidAppendLocalIdx = mutationR.N_retained;
	const auto appendRigidPayloadSegment = [&](const uint64_t* ids, const float* fields, const uint32_t N)
	{
		GPU::Launch_AppendRigidPayloadSegment(
			ids, fields, N, rigidAppendLocalIdx, stream_,
			d_idR_.Data(),
			d_bodyIdR_.Data(),
			d_xPosRelR_.Data(), d_yPosRelR_.Data(), d_zPosRelR_.Data(),
			d_volR_.Data(), d_psiR_.Data());
		rigidAppendLocalIdx += N;
	};
	const auto appendRigidRecvSegments = [&](const uint32_t beginSegmentIdx, const uint32_t endSegmentIdx)
	{
		for (uint32_t segmentIdx = beginSegmentIdx; segmentIdx != endSegmentIdx; segmentIdx++)
		{
			const uint32_t segmentBegin = payloadsR.h_recvSegmentBegins[segmentIdx];
			appendRigidPayloadSegment(
				payloadsR.RecvIdsAt(segmentBegin), payloadsR.RecvFieldsOf(segmentIdx),
				payloadsR.h_recvSegmentBegins[segmentIdx + 1] - segmentBegin);
		}
	};
	appendRigidRecvSegments(0, payloadsR.N_recvSegments() / 2);
	appendRigidPayloadSegment(
		payloadsR.sendIds.Data() + payloadsR.LocalHaloBegin(),
		payloadsR.sendFields.Data() + N_RIGID_PAYLOAD_FIELDS * static_cast<uint64_t>(payloadsR.LocalHaloBegin()),
		payloadsR.N_localHalo());
	appendRigidRecvSegments(payloadsR.N_recvSegments() / 2, payloadsR.N_recvSegments());

	// rebuild body membership of the owned rigid particles, which carry the rigid forces of a distributed step
	// (the body attachments of the appended rigid particles are checked first)
	const uint32_t N_ownedR = mutationR.N_owned;
	if (GPU::Launch_CountInvalidRigidBodyAttachments(
		d_bodyIdR_.Data() + mutationR.N_retained, N_R_ - mutationR.N_retained, N_RB_, stream_) > 0)
	{
		throw std::runtime_error("Invalid GPU rigid particle attachment.");
	}
	neighborSearch_->InvalidateReusableCellIds();
	const uint64_t membershipScratchBytes = GPU::QueryBuildRigidParticleIndicesByBodyScratchBytes(N_ownedR, N_RB_);
	EnsureNsSharedScratchCapacity(membershipScratchBytes);
	GPU::Launch_BuildRigidParticleIndicesByBody(
		d_bodyIdR_.Data(), N_ownedR, N_RB_, stream_,
		d_nsSharedScratch_.Data(), membershipScratchBytes,
		d_particleOffsetsR_ByBody_.Data(), d_particleLocalIdxsR_ByBody_.Data());
	UpdateRigidParticles();

	// publish the rebuilt [ owned ][ halo ] layout and clear step work configured for the old one
	useDistributedParticleLayout_ = true;
	N_ownedF_ = mutationF.N_owned;
	if (redistributeParticlesB) { N_ownedB_ = mutationB->N_owned; }
	N_ownedR_ = mutationR.N_owned;
	N_solverSyncSendLocalIdxsF_[0] = 0;
	N_solverSyncSendLocalIdxsF_[1] = 0;
	N_solverSyncRecvLocalIdxsF_[0] = 0;
	N_solverSyncRecvLocalIdxsF_[1] = 0;
	N_outerF_ = 0;
	N_outerFluidChunks_ = 0;
	N_innerFluidChunks_ = 0;
	N_pressureAccChunks_ = 0;
	useDistributedStepWork_ = false;

	// (host sources of the uploads stay valid until the stream finished them)
	GPU::StreamSync(stream_);
}

void SimBackend_GPU::CopyRigidBodyStateTo(
	Sync::RigidBodies& rigidBodies) const
{
	rigidBodies.N_ = N_RB_;
	rigidBodies.xCM.resize(N_RB_); rigidBodies.yCM.resize(N_RB_); rigidBodies.zCM.resize(N_RB_);
	rigidBodies.xVel.resize(N_RB_); rigidBodies.yVel.resize(N_RB_); rigidBodies.zVel.resize(N_RB_);
	rigidBodies.xOmega.resize(N_RB_); rigidBodies.yOmega.resize(N_RB_); rigidBodies.zOmega.resize(N_RB_);
	rigidBodies.xAngMom.resize(N_RB_); rigidBodies.yAngMom.resize(N_RB_); rigidBodies.zAngMom.resize(N_RB_);
	rigidBodies.a00.resize(N_RB_); rigidBodies.a01.resize(N_RB_); rigidBodies.a02.resize(N_RB_);
	rigidBodies.a10.resize(N_RB_); rigidBodies.a11.resize(N_RB_); rigidBodies.a12.resize(N_RB_);
	rigidBodies.a20.resize(N_RB_); rigidBodies.a21.resize(N_RB_); rigidBodies.a22.resize(N_RB_);
	rigidBodies.stopTimeLeft.resize(N_RB_);
	if (N_RB_ == 0) { return; }

	GPU::Copy_DeviceToHost(rigidBodies.xCM.data(), d_xCMRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.yCM.data(), d_yCMRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.zCM.data(), d_zCMRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.xVel.data(), d_xVelRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.yVel.data(), d_yVelRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.zVel.data(), d_zVelRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.xOmega.data(), d_xOmegaRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.yOmega.data(), d_yOmegaRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.zOmega.data(), d_zOmegaRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.xAngMom.data(), d_xAngMomRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.yAngMom.data(), d_yAngMomRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.zAngMom.data(), d_zAngMomRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a00.data(), d_a00RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a01.data(), d_a01RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a02.data(), d_a02RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a10.data(), d_a10RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a11.data(), d_a11RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a12.data(), d_a12RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a20.data(), d_a20RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a21.data(), d_a21RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.a22.data(), d_a22RB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(rigidBodies.stopTimeLeft.data(), d_stopTimeLeftRB_.Data(), N_RB_, stream_);
	GPU::StreamSync(stream_);
}

bool SimBackend_GPU::ApplyRigidBodyStateFrom(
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
	if (N_RB_ == 0) { return true; }

	GPU::Copy_HostToDevice(d_xCMRB_.Data(), rigidBodies.xCM.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yCMRB_.Data(), rigidBodies.yCM.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zCMRB_.Data(), rigidBodies.zCM.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_xVelRB_.Data(), rigidBodies.xVel.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yVelRB_.Data(), rigidBodies.yVel.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zVelRB_.Data(), rigidBodies.zVel.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_xOmegaRB_.Data(), rigidBodies.xOmega.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yOmegaRB_.Data(), rigidBodies.yOmega.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zOmegaRB_.Data(), rigidBodies.zOmega.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_xAngMomRB_.Data(), rigidBodies.xAngMom.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yAngMomRB_.Data(), rigidBodies.yAngMom.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zAngMomRB_.Data(), rigidBodies.zAngMom.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a00RB_.Data(), rigidBodies.a00.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a01RB_.Data(), rigidBodies.a01.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a02RB_.Data(), rigidBodies.a02.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a10RB_.Data(), rigidBodies.a10.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a11RB_.Data(), rigidBodies.a11.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a12RB_.Data(), rigidBodies.a12.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a20RB_.Data(), rigidBodies.a20.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a21RB_.Data(), rigidBodies.a21.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_a22RB_.Data(), rigidBodies.a22.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_stopTimeLeftRB_.Data(), rigidBodies.stopTimeLeft.data(), N_RB_, stream_);
	UpdateRigidParticles();
	GPU::StreamSync(stream_);
	return true;
}

bool SimBackend_GPU::ConfigureDistributedParticleLayout(
	const uint32_t N_ownedF,
	const uint32_t N_ownedB,
	const uint32_t N_ownedR)
{
	if (N_ownedF > N_F_ || N_ownedB > N_B_ || N_ownedR > N_R_)
	{
		SPDLOG_ERROR(
			"Invalid GPU distributed particle layout (owned fluid={}, boundary={}, rigid={}).",
			N_ownedF, N_ownedB, N_ownedR);
		return false;
	}

	N_ownedF_ = N_ownedF;
	N_ownedB_ = N_ownedB;
	N_ownedR_ = N_ownedR;
	useDistributedParticleLayout_ = true;
	return true;
}

bool SimBackend_GPU::BuildFluidSolverSyncLists(
	const Dist::FluidSolverSyncListInput& input,
	Dist::FluidSolverSyncListOutput& output,
	std::string* failMsg)
{
	const auto fail = [failMsg](const char* message)
	{
		if (failMsg) { *failMsg = message; }
		return false;
	};
	if (domainDecomp_ != &input.domainDecomp)
	{
		return fail("Fluid solver sync lists require the domain decomp set on the backend.");
	}
	if (input.N_localF != N_F_ || input.N_ownedF > input.N_localF)
	{
		return fail("Fluid particle layout does not match the backend fluid particle count.");
	}

	// lists are rebuilt in place, a failed build stops the run
	const uint32_t N_peers = static_cast<uint32_t>(input.peerRanks.size());
	const uint32_t N_ownedF = input.N_ownedF;
	const uint32_t N_haloF = input.N_localF - input.N_ownedF;
	for (Dist::FluidSolverSyncPeerSlices& slices : output.peerSlices)
	{
		slices.sendOffsets_ByPeer.assign(N_peers + 1, 0);
		slices.recvOffsets_ByPeer.assign(N_peers + 1, 0);
		slices.sendParticleIds.clear();
		slices.recvParticleIds.clear();
	}
	N_solverSyncSendLocalIdxsF_ = {};
	N_solverSyncRecvLocalIdxsF_ = {};
	N_outerF_ = 0;
	output.N_outerF = 0;
	if (N_peers == 0)
	{
		return N_haloF == 0 || fail("Remote fluid particle owner is not a neighboring rank.");
	}

	// upload the peer lookup and the send bounds, 6 floats per peer and halo extent
	const bool useDoubleHalo = input.distHaloMode == Base::DistHaloMode::DoubleHalo;
	const float extraPct = particleFieldExtraAllocCapacityPct_;
	h_syncBounds_.resize(12 * static_cast<uint64_t>(N_peers));
	for (uint32_t peerIdx = 0; peerIdx != N_peers; peerIdx++)
	{
		const Dist::AABB& singleBounds = input.sendSingleBounds_ByPeer[peerIdx];
		float* const single = h_syncBounds_.data() + 6 * peerIdx;
		single[0] = singleBounds.min.x; single[1] = singleBounds.min.y; single[2] = singleBounds.min.z;
		single[3] = singleBounds.max.x; single[4] = singleBounds.max.y; single[5] = singleBounds.max.z;
		if (useDoubleHalo)
		{
			const Dist::AABB& doubleBounds = input.sendDoubleBounds_ByPeer[peerIdx];
			float* const dbl = h_syncBounds_.data() + 6 * (N_peers + peerIdx);
			dbl[0] = doubleBounds.min.x; dbl[1] = doubleBounds.min.y; dbl[2] = doubleBounds.min.z;
			dbl[3] = doubleBounds.max.x; dbl[4] = doubleBounds.max.y; dbl[5] = doubleBounds.max.z;
		}
	}
	ReserveParticleFieldWithExtra(d_syncPeerIdx_ByRank_, input.peerIdx_ByRank.size(), 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncSendSingleBounds_ByPeer_, 6 * N_peers, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncSendDoubleBounds_ByPeer_, 6 * N_peers, 0, extraPct, stream_);
	GPU::Copy_HostToDevice(d_syncPeerIdx_ByRank_.Data(), input.peerIdx_ByRank.data(), input.peerIdx_ByRank.size(), stream_);
	GPU::Copy_HostToDevice(d_syncSendSingleBounds_ByPeer_.Data(), h_syncBounds_.data(), 6 * N_peers, stream_);
	if (useDoubleHalo)
	{
		GPU::Copy_HostToDevice(d_syncSendDoubleBounds_ByPeer_.Data(), h_syncBounds_.data() + 6 * N_peers, 6 * N_peers, stream_);
	}

	const Dist::AABB& recvSingleBounds = input.recvSingleBounds;
	const GPU::FluidSolverSyncListDevice syncList
	{
		.domainDecomp = domainDecompLookup_,
		.useDoubleHalo = useDoubleHalo,
		.N_peers = N_peers,
		.N_peerIdx_ByRank = static_cast<uint32_t>(input.peerIdx_ByRank.size()),
		.peerIdx_ByRank = d_syncPeerIdx_ByRank_.Data(),
		.sendSingleBounds_ByPeer = d_syncSendSingleBounds_ByPeer_.Data(),
		.sendDoubleBounds_ByPeer = d_syncSendDoubleBounds_ByPeer_.Data(),
		.recvSingleBounds =
		{
			recvSingleBounds.min.x, recvSingleBounds.min.y, recvSingleBounds.min.z,
			recvSingleBounds.max.x, recvSingleBounds.max.y, recvSingleBounds.max.z
		},
		.rank = input.rank,
		.singleHaloRadius = input.singleHaloRadius
	};

	// the per-particle entry counts and ends use the shared particle count scratch
	const uint32_t N_countedMax = std::max(N_ownedF, N_haloF);
	neighborSearch_->InvalidateReusableCellIds();
	EnsureNsSharedScratchCapacity(2ull * N_countedMax * sizeof(uint32_t));
	uint32_t* const d_particleCountsScratch = reinterpret_cast<uint32_t*>(d_nsSharedScratch_.Data());
	uint32_t* const d_particleCountEndsScratch = d_particleCountsScratch + N_countedMax;

	// send side, outer particles are the owned ones with at least one send entry
	GPU::Launch_CountFluidSyncSendEntries(
		syncList, d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF, stream_,
		d_particleCountsScratch);
	uint32_t N_outerF = 0;
	GPU::Launch_CountOuterFluidParticles(d_particleCountsScratch, N_ownedF, stream_, N_outerF);
	ReserveParticleFieldWithExtra(d_outerFluidParticleLocalIdxs_, N_outerF, 0, extraPct, stream_);
	GPU::Launch_CollectOuterFluidParticles(
		d_particleCountsScratch, N_ownedF, stream_, d_outerFluidParticleLocalIdxs_.Data());
	N_outerF_ = N_outerF;
	output.N_outerF = N_outerF;

	uint32_t N_sendEntries = 0;
	GPU::Launch_ScanCountsAtLocalIdxs(
		d_particleCountsScratch, d_outerFluidParticleLocalIdxs_.Data(), N_outerF, stream_,
		d_particleCountEndsScratch, N_sendEntries);
	ReserveParticleFieldWithExtra(d_syncEntryBuckets_, N_sendEntries, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncEntryIds_, N_sendEntries, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncEntryLocalIdxs_, N_sendEntries, 0, extraPct, stream_);
	GPU::Launch_FillFluidSyncSendEntries(
		syncList, d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), d_idF_.Data(),
		d_outerFluidParticleLocalIdxs_.Data(), N_outerF, d_particleCountEndsScratch, stream_,
		d_syncEntryBuckets_.Data(), d_syncEntryIds_.Data(), d_syncEntryLocalIdxs_.Data());
	if (!BuildFluidSolverSyncSideLists(N_sendEntries, N_peers, true, output))
	{
		return fail("Fluid solver synchronization plan contains duplicate particle IDs.");
	}

	// receive side, every halo particle is owned by a peer
	ReserveParticleFieldWithExtra(d_syncFailFlags_, 1, 0, extraPct, stream_);
	GPU::Launch_CountFluidSyncRecvEntries(
		syncList, d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), N_ownedF, N_haloF, stream_,
		d_particleCountsScratch, d_syncFailFlags_.Data());
	uint32_t failFlags = 0;
	GPU::Copy_DeviceToHost(&failFlags, d_syncFailFlags_.Data(), 1, stream_);
	GPU::StreamSync(stream_);
	if ((failFlags & GPU::FLUID_SYNC_FAIL_NOT_NEIGHBOR) != 0)
	{
		return fail("Remote fluid particle owner is not a neighboring rank.");
	}
	if ((failFlags & GPU::FLUID_SYNC_FAIL_OUTSIDE_SINGLE_HALO) != 0)
	{
		return fail("Single-halo fluid particle lies outside the single halo extent.");
	}

	uint32_t N_recvEntries = 0;
	GPU::Launch_ScanCounts(
		d_particleCountsScratch, N_haloF, stream_, d_particleCountEndsScratch, N_recvEntries);
	ReserveParticleFieldWithExtra(d_syncEntryBuckets_, N_recvEntries, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncEntryIds_, N_recvEntries, 0, extraPct, stream_);
	ReserveParticleFieldWithExtra(d_syncEntryLocalIdxs_, N_recvEntries, 0, extraPct, stream_);
	GPU::Launch_FillFluidSyncRecvEntries(
		syncList, d_xPosF_.Data(), d_yPosF_.Data(), d_zPosF_.Data(), d_idF_.Data(),
		N_ownedF, N_haloF, d_particleCountEndsScratch, stream_,
		d_syncEntryBuckets_.Data(), d_syncEntryIds_.Data(), d_syncEntryLocalIdxs_.Data());
	if (!BuildFluidSolverSyncSideLists(N_recvEntries, N_peers, false, output))
	{
		return fail("Fluid solver synchronization plan contains duplicate particle IDs.");
	}

	return true;
}

bool SimBackend_GPU::BuildFluidSolverSyncSideLists(
	const uint32_t N_entries,
	const uint32_t N_peers,
	const bool isSendSide,
	Dist::FluidSolverSyncListOutput& output)
{
	const uint32_t N_buckets = Dist::N_HALO_EXTENTS * N_peers;
	ReserveParticleFieldWithExtra(d_syncBucketCounts_, N_buckets + 1, 0, particleFieldExtraAllocCapacityPct_, stream_);
	GPU::Launch_SortFluidSyncEntries(
		N_entries, N_buckets, stream_,
		d_syncEntryBuckets_.Data(), d_syncEntryIds_.Data(), d_syncEntryLocalIdxs_.Data(),
		d_syncBucketCounts_.Data());
	h_syncBucketCounts_.resize(N_buckets + 1);
	GPU::Copy_DeviceToHost(h_syncBucketCounts_.data(), d_syncBucketCounts_.Data(), N_buckets + 1, stream_);
	GPU::StreamSync(stream_);
	if (h_syncBucketCounts_[N_buckets] != 0) { return false; }

	// each halo extent's list is one contiguous, peer-major range of the sorted entries
	uint64_t extentBegin = 0;
	for (uint32_t haloExtentIdx = 0; haloExtentIdx != Dist::N_HALO_EXTENTS; haloExtentIdx++)
	{
		Dist::FluidSolverSyncPeerSlices& slices = output.peerSlices[haloExtentIdx];
		std::vector<uint64_t>& offsets_ByPeer = isSendSide ? slices.sendOffsets_ByPeer : slices.recvOffsets_ByPeer;
		for (uint32_t peerIdx = 0; peerIdx != N_peers; peerIdx++)
		{
			offsets_ByPeer[peerIdx + 1] = offsets_ByPeer[peerIdx] + h_syncBucketCounts_[haloExtentIdx * N_peers + peerIdx];
		}

		const uint32_t N_listed = static_cast<uint32_t>(offsets_ByPeer.back());
		DeviceBuffer<uint32_t>& d_localIdxs = isSendSide
			? d_solverSyncSendLocalIdxsF_[haloExtentIdx] : d_solverSyncRecvLocalIdxsF_[haloExtentIdx];
		(isSendSide ? N_solverSyncSendLocalIdxsF_ : N_solverSyncRecvLocalIdxsF_)[haloExtentIdx] = N_listed;
		ReserveParticleFieldWithExtra(d_localIdxs, N_listed, 0, particleFieldExtraAllocCapacityPct_, stream_);
		if (N_listed > 0)
		{
			GPU::Check(cudaMemcpyAsync(
				d_localIdxs.Data(), d_syncEntryLocalIdxs_.Data() + extentBegin, N_listed * sizeof(uint32_t),
				cudaMemcpyDeviceToDevice, stream_), "cudaMemcpyAsync() D to D");
		}
		#if defined(_DEBUG)
		std::vector<uint64_t>& particleIds = isSendSide ? slices.sendParticleIds : slices.recvParticleIds;
		particleIds.resize(N_listed);
		GPU::Copy_DeviceToHost(particleIds.data(), d_syncEntryIds_.Data() + extentBegin, N_listed, stream_);
		#endif
		extentBegin += N_listed;
	}
	GPU::StreamSync(stream_);
	return true;
}

bool SimBackend_GPU::ConfigureDistributedStep(
	I_DistributedFluidSolverSync& distributedFluidSolverSync)
{
	if (!useDistributedParticleLayout_)
	{
		SPDLOG_ERROR("GPU distributed step work requires a configured particle layout.");
		return false;
	}

	distributedFluidSolverSync_ = &distributedFluidSolverSync;
	useDistributedStepWork_ = true;
	return true;
}

bool SimBackend_GPU::GetRigidBodyForceTorque(
	RigidBodyForceTorque& dst) const
{
	dst.Resize(N_RB_);
	if (N_RB_ == 0) { return true; }

	GPU::Copy_DeviceToHost(dst.xForce.data(), d_xForceRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.yForce.data(), d_yForceRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.zForce.data(), d_zForceRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.xTorque.data(), d_xTorqueRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.yTorque.data(), d_yTorqueRB_.Data(), N_RB_, stream_);
	GPU::Copy_DeviceToHost(dst.zTorque.data(), d_zTorqueRB_.Data(), N_RB_, stream_);
	GPU::StreamSync(stream_);
	return true;
}

bool SimBackend_GPU::ApplyRigidBodyForceTorque(
	const RigidBodyForceTorque& forceTorque,
	const float timeStep)
{
	const auto bodySizeValid = [this](const auto& values)
	{
		return values.size() == N_RB_;
	};

	if (!bodySizeValid(forceTorque.xForce) ||
		!bodySizeValid(forceTorque.yForce) ||
		!bodySizeValid(forceTorque.zForce) ||
		!bodySizeValid(forceTorque.xTorque) ||
		!bodySizeValid(forceTorque.yTorque) ||
		!bodySizeValid(forceTorque.zTorque))
	{
		return false;
	}
	if (N_RB_ == 0) { return true; }

	GPU::Copy_HostToDevice(d_xForceRB_.Data(), forceTorque.xForce.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yForceRB_.Data(), forceTorque.yForce.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zForceRB_.Data(), forceTorque.zForce.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_xTorqueRB_.Data(), forceTorque.xTorque.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_yTorqueRB_.Data(), forceTorque.yTorque.data(), N_RB_, stream_);
	GPU::Copy_HostToDevice(d_zTorqueRB_.Data(), forceTorque.zTorque.data(), N_RB_, stream_);

	benchmarksTracker_.StartBench(Bench::BenchOp::Rigid_StateUpdate);
	PredictRigidBodies(timeStep);
	IntegrateRigidBodies(timeStep);
	UpdateRigidParticles();
	GPU::StreamSync(stream_);
	benchmarksTracker_.StopBench(Bench::BenchOp::Rigid_StateUpdate);
	return true;
}

void SimBackend_GPU::ReserveFluidParticleFieldsForRedistribution()
{
	const uint32_t N_reservedF = static_cast<uint32_t>(Sim::CheckedCapacityWithSlack(
		N_F_,
		Base::ExtraPercent(N_F_, particleFieldExtraAllocCapacityPct_),
		Sim::MaxLocalParticleCount,
		"GPU particle reserve"));
	ReserveParticleFieldWithExtra(d_idF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_xPosF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_yPosF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_zPosF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_xVelF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_yVelF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_zVelF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_xVelPredF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_yVelPredF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_zVelPredF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_xAccPressF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_yAccPressF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_zAccPressF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_sourceTermF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_diagElemF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_pressureF_, N_reservedF, N_F_, 0.0f, stream_);
	ReserveParticleFieldWithExtra(d_densityF_, N_reservedF, N_F_, 0.0f, stream_);
}

void SimBackend_GPU::ApplyLastParticleReOrderToDistributedFluidParticleLocalIdxs(
	const bool computeFirstHaloLayerPressAcc)
{
	if (!useDistributedStepWork_) { return; }
	if (d_newFluidLocalIdx_FromOldLocalIdx_ == nullptr &&
		(N_outerF_ > 0 ||
		 N_solverSyncSendLocalIdxsF_[0] > 0 || N_solverSyncSendLocalIdxsF_[1] > 0 ||
		 N_solverSyncRecvLocalIdxsF_[0] > 0 || N_solverSyncRecvLocalIdxsF_[1] > 0))
	{
		throw std::runtime_error("GPU solver sync lists require the inverted re-order of the latest particle re-order.");
	}

	// the neighbor search kept the inverted re-order, since the solver sync lists depend on it
	GPU::Launch_RemapFluidParticleLocalIdxs(
		d_newFluidLocalIdx_FromOldLocalIdx_, N_outerF_, stream_,
		d_outerFluidParticleLocalIdxs_.Data());
	for (uint32_t haloExtentIdx = 0; haloExtentIdx != N_solverSyncSendLocalIdxsF_.size(); haloExtentIdx++)
	{
		GPU::Launch_RemapFluidParticleLocalIdxs(
			d_newFluidLocalIdx_FromOldLocalIdx_,
			N_solverSyncSendLocalIdxsF_[haloExtentIdx], stream_,
			d_solverSyncSendLocalIdxsF_[haloExtentIdx].Data());
		GPU::Launch_RemapFluidParticleLocalIdxs(
			d_newFluidLocalIdx_FromOldLocalIdx_,
			N_solverSyncRecvLocalIdxsF_[haloExtentIdx], stream_,
			d_solverSyncRecvLocalIdxsF_[haloExtentIdx].Data());
	}

	BuildDistributedSolverChunkIdxs(computeFirstHaloLayerPressAcc);

	// the neighbor search construction overwrites the inverted re-order next
	d_newFluidLocalIdx_FromOldLocalIdx_ = nullptr;
}

void SimBackend_GPU::BuildDistributedSolverChunkIdxs(
	const bool computeFirstHaloLayerPressAcc)
{
	const uint32_t N_chunks = GPU::SellChunkNumTotal(N_F_);
	const uint32_t N_ownedChunks = GPU::SellChunkNumTotal(N_ownedF_);
	ReserveParticleFieldWithExtra(d_chunkFlagsScratch_, computeFirstHaloLayerPressAcc ? N_chunks : N_ownedChunks,
		0, particleFieldExtraAllocCapacityPct_, stream_);
	ReserveParticleFieldWithExtra(d_outerFluidChunkIdxs_, N_ownedChunks, 0, particleFieldExtraAllocCapacityPct_, stream_);
	ReserveParticleFieldWithExtra(d_innerFluidChunkIdxs_, N_ownedChunks, 0, particleFieldExtraAllocCapacityPct_, stream_);

	// pressure acceleration covers the owned prefix plus the single-halo receive list in DoubleHalo mode
	// (SingleHalo mode exchanges the pressure accelerations instead and builds neither list)
	N_pressureAccChunks_ = 0;
	if (computeFirstHaloLayerPressAcc)
	{
		const uint8_t singleHaloIdx = Base::GetIdx(Base::DistHaloMode::SingleHalo);
		ReserveParticleFieldWithExtra(d_pressureAccFluidParticleFlags_, N_F_, 0, particleFieldExtraAllocCapacityPct_, stream_);
		ReserveParticleFieldWithExtra(d_pressureAccChunkIdxs_, N_chunks, 0, particleFieldExtraAllocCapacityPct_, stream_);
		GPU::Launch_BuildPressureAccelerationChunkIdxs(
			d_solverSyncRecvLocalIdxsF_[singleHaloIdx].Data(),
			N_solverSyncRecvLocalIdxsF_[singleHaloIdx], N_ownedF_, N_F_, stream_,
			d_chunkFlagsScratch_.Data(),
			d_pressureAccFluidParticleFlags_.Data(), d_pressureAccChunkIdxs_.Data(), N_pressureAccChunks_);
	}

	GPU::Launch_BuildDistributedSolverChunkIdxs(
		d_outerFluidParticleLocalIdxs_.Data(), N_outerF_, N_ownedF_, stream_,
		d_chunkFlagsScratch_.Data(),
		d_outerFluidChunkIdxs_.Data(), d_innerFluidChunkIdxs_.Data(),
		N_outerFluidChunks_, N_innerFluidChunks_);
}

void SimBackend_GPU::BeginFluidFieldSync(
	const std::array<float*, 3>& fields,
	const uint32_t N_fields,
	const Base::DistHaloMode haloExtent,
	const FluidSolverSyncPhase phase)
{
	const uint8_t haloExtentIdx = Base::GetIdx(haloExtent);
	const uint32_t N_sendLocalIdxs = N_solverSyncSendLocalIdxsF_[haloExtentIdx];
	const uint32_t N_recvLocalIdxs = N_solverSyncRecvLocalIdxsF_[haloExtentIdx];
	const uint64_t N_sendValues = static_cast<uint64_t>(N_fields) * N_sendLocalIdxs;
	const uint64_t N_recvValues = static_cast<uint64_t>(N_fields) * N_recvLocalIdxs;

	benchmarksTracker_.StartBench(Bench::BenchOp::Dist_HaloFieldExchange);
	ReserveParticleFieldWithExtra(d_solverSyncSendPayloadF_, N_sendValues, 0, particleFieldExtraAllocCapacityPct_, stream_);
	ReserveParticleFieldWithExtra(d_solverSyncRecvPayloadF_, N_recvValues, 0, particleFieldExtraAllocCapacityPct_, stream_);

	// fields are interleaved per particle, so every peer slice stays one contiguous range
	GPU::Launch_PackFluidSyncPayload(
		d_solverSyncSendLocalIdxsF_[haloExtentIdx].Data(), N_sendLocalIdxs,
		fields[0], fields[1], fields[2], N_fields, stream_,
		d_solverSyncSendPayloadF_.Data());
	GPU::StreamSync(stream_);

	// CUDA-aware MPI reads and writes the device payloads
	distributedFluidSolverSync_->BeginFluidHaloExchange(
		std::as_bytes(std::span<const float>(d_solverSyncSendPayloadF_.Data(), N_sendValues)),
		std::as_writable_bytes(std::span<float>(d_solverSyncRecvPayloadF_.Data(), N_recvValues)),
		haloExtent,
		phase);
	solverSyncPendingFieldsF_ = fields;
	N_solverSyncPendingFields_ = N_fields;
	solverSyncPendingHaloExtent_ = haloExtent;
	GPU::Check(cudaEventRecord(solverSyncInnerBegin_, stream_), "cudaEventRecord()");
	solverSyncInnerBeginHost_ = std::chrono::steady_clock::now();
	benchmarksTracker_.StopBench(Bench::BenchOp::Dist_HaloFieldExchange);
}

void SimBackend_GPU::EndFluidFieldSync(const Bench::BenchOp innerOp)
{
	const auto wallBegin = std::chrono::steady_clock::now();
	GPU::Check(cudaEventRecord(solverSyncInnerEnd_, stream_), "cudaEventRecord()");
	distributedFluidSolverSync_->EndFluidHaloExchange();
	const auto mpiEnd = std::chrono::steady_clock::now();

	// every halo slot is owned by exactly one peer, so the writes are disjoint
	const uint8_t haloExtentIdx = Base::GetIdx(solverSyncPendingHaloExtent_);
	const uint32_t N_recvLocalIdxs = N_solverSyncRecvLocalIdxsF_[haloExtentIdx];
	const uint32_t N_fields = N_solverSyncPendingFields_;
	GPU::Launch_UnpackFluidSyncPayload(
		d_solverSyncRecvLocalIdxsF_[haloExtentIdx].Data(), N_recvLocalIdxs,
		d_solverSyncRecvPayloadF_.Data(), N_fields, stream_,
		solverSyncPendingFieldsF_[0], solverSyncPendingFieldsF_[1], solverSyncPendingFieldsF_[2]);
	GPU::StreamSync(stream_);
	solverSyncPendingFieldsF_ = {};
	N_solverSyncPendingFields_ = 0;

	// inner kernel time on the device goes to its own operation, the exchange keeps the remaining wall time
	float innerMs = 0.0f;
	GPU::Check(cudaEventElapsedTime(&innerMs, solverSyncInnerBegin_, solverSyncInnerEnd_), "cudaEventElapsedTime()");
	const uint64_t wallNs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		std::chrono::steady_clock::now() - wallBegin).count());
	const uint64_t innerDeviceNs = static_cast<uint64_t>(std::max(0.0, static_cast<double>(innerMs) * 1e6));
	const uint64_t innerNs = std::min(wallNs, innerDeviceNs);
	benchmarksTracker_.AddTimingSample(innerOp, innerNs);
	benchmarksTracker_.AddTimingSample(Bench::BenchOp::Dist_HaloFieldExchange, wallNs - innerNs);

	// time blocked in MPI, minus the inner kernels running under it
	const auto innerEndHost = solverSyncInnerBeginHost_ + std::chrono::nanoseconds(innerDeviceNs);
	const auto overlap = std::max(std::chrono::steady_clock::duration::zero(),
		std::min(mpiEnd, innerEndHost) - std::max(wallBegin, solverSyncInnerBeginHost_));
	benchmarksTracker_.AddTimingSample(Bench::BenchOp::Dist_RankMpi, static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(mpiEnd - wallBegin - overlap).count()));
}

void SimBackend_GPU::SynchronizeFluidParticleFlagsToHalos(
	std::vector<uint8_t>& flags,
	const Base::DistHaloMode haloExtent,
	I_DistributedFluidSolverSync& distributedFluidSolverSync) const
{
	// the current local indices live on the device, since they follow every re-order
	const uint8_t haloExtentIdx = Base::GetIdx(haloExtent);
	const uint64_t N_sendLocalIdxs = N_solverSyncSendLocalIdxsF_[haloExtentIdx];
	const uint64_t N_recvLocalIdxs = N_solverSyncRecvLocalIdxsF_[haloExtentIdx];
	std::vector<uint32_t>& localIdxs = h_solverSyncLocalIdxsScratch_;
	Base::ResizeGrowScratchVector(solverSyncSendFlagsF_, N_sendLocalIdxs);
	Base::ResizeGrowScratchVector(solverSyncRecvFlagsF_, N_recvLocalIdxs);

	Base::ResizeGrowScratchVector(localIdxs, N_sendLocalIdxs);
	GPU::Copy_DeviceToHost(localIdxs.data(), d_solverSyncSendLocalIdxsF_[haloExtentIdx].Data(), N_sendLocalIdxs, stream_);
	GPU::StreamSync(stream_);
	for (uint64_t i = 0; i != N_sendLocalIdxs; i++)
	{
		solverSyncSendFlagsF_[i] = flags[localIdxs[i]];
	}

	distributedFluidSolverSync.BeginFluidHaloExchange(
		std::as_bytes(std::span<const uint8_t>(solverSyncSendFlagsF_.data(), N_sendLocalIdxs)),
		std::as_writable_bytes(std::span<uint8_t>(solverSyncRecvFlagsF_.data(), N_recvLocalIdxs)),
		haloExtent,
		FluidSolverSyncPhase::ExportSurfaceFlags);
	distributedFluidSolverSync.EndFluidHaloExchange();

	Base::ResizeGrowScratchVector(localIdxs, N_recvLocalIdxs);
	GPU::Copy_DeviceToHost(localIdxs.data(), d_solverSyncRecvLocalIdxsF_[haloExtentIdx].Data(), N_recvLocalIdxs, stream_);
	GPU::StreamSync(stream_);
	for (uint64_t i = 0; i != N_recvLocalIdxs; i++)
	{
		flags[localIdxs[i]] = solverSyncRecvFlagsF_[i];
	}
}
