// dist_kernels.cuh
#pragma once

// external
#include <cuda_runtime.h>
#include <cstdint>

// internal
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/distributed/domain_decomp_lookup.h"
#include "source/simulation/distributed/repartition_profile.h"
#include "source/simulation/sync/state_sim.h"



namespace GPU
{
	// device view of a domain decomp lookup, passed to kernels by value
	// (halo extents as 6 floats per rank, min x, y, z, then max x, y, z)
	struct DomainDecompLookupDevice
	{
		Base::DomainDecompMethod method = Base::DomainDecompMethod::AABB_Slabs;
		int N_ranks = 0;

		// slabs
		int splitAxis = 0;
		int N_splitPositions = 0;
		const float* splitPositions = nullptr;

		// ORB
		const Dist::DomainDecompLookupOrbNode* orbNodes = nullptr;

		// SFC: cube cell grid and the first Hilbert key of every rank
		float sfcOrigin[3] = {};
		float sfcCellLengthInv = 0.0f;
		uint32_t N_sfcCells_ByAxis[3] = { 1, 1, 1 };
		uint32_t sfcKeyBits = 1;
		float sfcStoredHaloRadius = 0.0f;
		const uint64_t* sfcFirstKey_ByRank = nullptr;

		// halo destinations
		const float* haloExtentBounds_ByRank = nullptr;
		const uint32_t* neighborRankOffsets_ByRank = nullptr;
		const int* neighborRanks = nullptr;
	};

	// decides the new owner rank and the halo destination count of every owned particle
	// (owner -1 marks a position the domain decomp cannot route, outer particles have at least one halo destination)
	// (particles inside ownedExtentAABB, lower faces inclusive, keep rank, an empty box disables this)
	void Launch_ClassifyOwnedParticleRoutes(
		const DomainDecompLookupDevice& domainDecomp,
		const float* xPos, const float* yPos, const float* zPos,
		uint32_t N_owned,
		int rank,
		const Dist::AABB& ownedExtentAABB,
		const Dist::AABB& innerExtentAABB,
		cudaStream_t stream,
		// destinations
		int* ownerRank_ByOwnedIdx,
		uint32_t* haloDstCount_ByOwnedIdx);

	// counts the owned particles leaving this rank, the outer owned particles, and the unroutable ones
	void Launch_CountOwnedParticleRoutes(
		const int* ownerRank_ByOwnedIdx,
		const uint32_t* haloDstCount_ByOwnedIdx,
		uint32_t N_owned,
		int rank,
		cudaStream_t stream,
		// destinations
		uint32_t& N_departing,
		uint32_t& N_outer,
		uint32_t& N_unroutable);

	// counts the particles with a non-finite position coordinate
	uint32_t Launch_CountNonFinitePositions(
		const float* xPos, const float* yPos, const float* zPos,
		uint32_t N,
		cudaStream_t stream);

	// adds the particle weights to their bins of the repartition profile, matching Dist::AccumulateRepartitionProfile
	// (positions must be finite, neighbor counts on the device)
	void Launch_AccumulateRepartitionProfile(
		const float* xPos, const float* yPos, const float* zPos,
		uint32_t N,
		const Dist::ParticleWeightView& weights,
		const Dist::DomainDecompProfileBinning& binning,
		cudaStream_t stream,
		// destinations
		uint64_t* profileByUnit);

	// adds the particle weights to the node histograms of one ORB level query, matching Dist::AccumulateOrbLevelProfile
	// (the query arrays plus neighbor counts on the device, indexed like Dist::OrbLevelProfileQuery)
	void Launch_AccumulateOrbLevelProfile(
		const float* xPos, const float* yPos, const float* zPos,
		uint32_t N,
		const Dist::DomainDecompLookupOrbNode* nodes,
		const uint8_t* depth_ByNode,
		uint32_t level,
		const int32_t* slot_ByNode,
		const float* binMin_BySlotAxis,
		const float* binWidthInv_BySlotAxis,
		uint32_t N_binsPerAxis,
		const Dist::ParticleWeightView& weights,
		cudaStream_t stream,
		// destinations
		uint64_t* weightBySlotAxisBin);

	// sums the neighbor counts of the first N source particles of one neighbor list
	// (syncs the stream)
	uint64_t Launch_SumNeighborCounts(
		const uint16_t* nbrCounts,
		uint32_t N,
		cudaStream_t stream);

	// lists the owned particles leaving this rank with their new owner, and the outer owned particles, both ascending
	void Launch_CollectOwnedParticleRoutes(
		const int* ownerRank_ByOwnedIdx,
		const uint32_t* haloDstCount_ByOwnedIdx,
		uint32_t N_owned,
		int rank,
		cudaStream_t stream,
		// destinations
		uint32_t* departingLocalIdxs,
		int* departingOwnerRanks,
		uint32_t* outerLocalIdxs);

	// prefixes the counts at the given local indices, ending each one's range
	void Launch_ScanCountsAtLocalIdxs(
		const uint32_t* counts_ByLocalIdx,
		const uint32_t* localIdxs,
		uint32_t N_localIdxs,
		cudaStream_t stream,
		// destinations
		uint32_t* countEnds,
		uint32_t& N_total);

	// writes the halo destination rank and local index of every outer owned particle, in outer and neighbor order
	void Launch_FillOwnedParticleHaloRoutes(
		const DomainDecompLookupDevice& domainDecomp,
		const float* xPos, const float* yPos, const float* zPos,
		const int* ownerRank_ByOwnedIdx,
		const uint32_t* outerLocalIdxs,
		uint32_t N_outer,
		const uint32_t* haloRouteEnd_ByOuterIdx,
		cudaStream_t stream,
		// destinations
		int* haloDstRanks,
		uint32_t* haloLocalIdxs);

	// scratch bytes of the route grouping, for the segment keys with their radix sort
	uint64_t QueryGroupOwnedParticleRoutesScratchBytes(uint32_t N_routes, int N_ranks);

	// groups departing, halo routes into send segments, per destination rank owned then halo, the local halos last,
	// keeping owned index order within every segment (segment begins hold 2 * N_ranks + 2 entries)
	void Launch_GroupOwnedParticleRoutesBySegment(
		const uint32_t* departingLocalIdxs, const int* departingOwnerRanks, uint32_t N_departing,
		const uint32_t* haloLocalIdxs, const int* haloDstRanks, uint32_t N_haloRoutes,
		int rank, int N_ranks,
		cudaStream_t stream,
		// scratch
		void* scratch,
		uint64_t scratchBytes,
		// destinations
		uint32_t* segmentLocalIdxs,
		uint32_t* segmentBegins);

	// builds the moves filling departing holes inside the retained prefix with the old tail's retained particles,
	// writes the move count on the device (departing local indices ascending, up to N_departing moves)
	void Launch_BuildCompactionMoves(
		const uint32_t* departingLocalIdxs, uint32_t N_departing, uint32_t N_oldOwned,
		cudaStream_t stream,
		// destinations
		Sync::ParticleCompactionMove* compactionMoves,
		uint32_t* N_compactionMoves);

	// device view of the solver sync list input, passed to kernels by value
	// (bounds as 6 floats each, min x, y, z, then max x, y, z)
	struct FluidSolverSyncListDevice
	{
		DomainDecompLookupDevice domainDecomp{};
		bool useDoubleHalo = false;
		uint32_t N_peers = 0;
		uint32_t N_peerIdx_ByRank = 0;
		const int* peerIdx_ByRank = nullptr;
		const float* sendSingleBounds_ByPeer = nullptr;
		const float* sendDoubleBounds_ByPeer = nullptr;
		float recvSingleBounds[6] = {};

		// this rank and the single halo radius, for the cell regions of the SFC decomp
		int rank = 0;
		float singleHaloRadius = 0.0f;
	};

	// solver sync entry buckets are haloExtentIdx * N_peers + peerIdx, so each extent's list is peer-major
	// receive failures are flagged per bit
	inline constexpr uint32_t FLUID_SYNC_FAIL_NOT_NEIGHBOR = 1u;
	inline constexpr uint32_t FLUID_SYNC_FAIL_OUTSIDE_SINGLE_HALO = 2u;

	// counts the send entries of every owned particle per peer and halo extent
	void Launch_CountFluidSyncSendEntries(
		const FluidSolverSyncListDevice& syncList,
		const float* xPosF, const float* yPosF, const float* zPosF,
		uint32_t N_ownedF,
		cudaStream_t stream,
		// destinations
		uint32_t* sendEntryCount_ByOwnedIdx);

	// counts the owned particles with at least one send entry
	void Launch_CountOuterFluidParticles(
		const uint32_t* sendEntryCount_ByOwnedIdx,
		uint32_t N_ownedF,
		cudaStream_t stream,
		// destinations
		uint32_t& N_outerF);

	// lists the owned particles with at least one send entry, ascending
	void Launch_CollectOuterFluidParticles(
		const uint32_t* sendEntryCount_ByOwnedIdx,
		uint32_t N_ownedF,
		cudaStream_t stream,
		// destinations
		uint32_t* outerLocalIdxs);

	// writes the bucket, global ID, and local index of every send entry of the outer particles
	void Launch_FillFluidSyncSendEntries(
		const FluidSolverSyncListDevice& syncList,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint64_t* idF,
		const uint32_t* outerLocalIdxs,
		uint32_t N_outerF,
		const uint32_t* entryEnd_ByOuterIdx,
		cudaStream_t stream,
		// destinations
		uint32_t* entryBuckets,
		uint64_t* entryIds,
		uint32_t* entryLocalIdxs);

	// counts the receive entries of every halo particle, flagging halos of non-neighbors or outside the single halo extent
	void Launch_CountFluidSyncRecvEntries(
		const FluidSolverSyncListDevice& syncList,
		const float* xPosF, const float* yPosF, const float* zPosF,
		uint32_t N_ownedF,
		uint32_t N_haloF,
		cudaStream_t stream,
		// destinations
		uint32_t* recvEntryCount_ByHaloIdx,
		uint32_t* failFlags);

	// prefixes dense counts, ending each one's range
	void Launch_ScanCounts(
		const uint32_t* counts,
		uint32_t N_counts,
		cudaStream_t stream,
		// destinations
		uint32_t* countEnds,
		uint32_t& N_total);

	// writes the bucket, global ID, and local index of every receive entry of the halo particles
	void Launch_FillFluidSyncRecvEntries(
		const FluidSolverSyncListDevice& syncList,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const uint64_t* idF,
		uint32_t N_ownedF,
		uint32_t N_haloF,
		const uint32_t* entryEnd_ByHaloIdx,
		cudaStream_t stream,
		// destinations
		uint32_t* entryBuckets,
		uint64_t* entryIds,
		uint32_t* entryLocalIdxs);

	// sorts the entries by bucket and global ID and counts them per bucket
	// (bucketCounts holds N_buckets + 1 slots, the last one counts duplicate IDs within a bucket)
	void Launch_SortFluidSyncEntries(
		uint32_t N_entries,
		uint32_t N_buckets,
		cudaStream_t stream,
		// sorted in place
		uint32_t* entryBuckets,
		uint64_t* entryIds,
		uint32_t* entryLocalIdxs,
		// destinations
		uint32_t* bucketCounts);

	// gathers the ids and payload fields of consecutive segments, each segment's ids then its payload field blocks
	// (segment begins count particles, N_segments + 1 of them, a segment's fields start at N_FLUID_PAYLOAD_FIELDS times its begin)
	void Launch_PackFluidPayloadSegments(
		const uint32_t* localIdxs,
		uint32_t N_localIdxs,
		const uint32_t* segmentBegins,
		uint32_t N_segments,
		const uint64_t* idF,
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const float* pressureF,
		cudaStream_t stream,
		// destinations
		uint64_t* ids,
		float* fieldValues);

	// writes one payload segment into the local fluid particles from the given local index on
	void Launch_AppendFluidPayloadSegment(
		const uint64_t* ids,
		const float* fieldValues,
		uint32_t N,
		uint32_t appendBegin,
		cudaStream_t stream,
		// destinations
		uint64_t* idF,
		float* xPosF, float* yPosF, float* zPosF,
		float* xVelF, float* yVelF, float* zVelF,
		float* pressureF);

	// boundary counterpart of the fluid payload segment gather
	void Launch_PackBoundaryPayloadSegments(
		const uint32_t* localIdxs,
		uint32_t N_localIdxs,
		const uint32_t* segmentBegins,
		uint32_t N_segments,
		const uint64_t* idB,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volB,
		const float* psiB,
		cudaStream_t stream,
		// destinations
		uint64_t* ids,
		float* fieldValues);

	// writes one payload segment into the local boundary particles from the given local index on
	void Launch_AppendBoundaryPayloadSegment(
		const uint64_t* ids,
		const float* fieldValues,
		uint32_t N,
		uint32_t appendBegin,
		cudaStream_t stream,
		// destinations
		uint64_t* idB,
		float* xPosB, float* yPosB, float* zPosB,
		float* volB,
		float* psiB);

	// rigid counterpart of the fluid payload segment gather (the body IDs travel as uint32 bits in the first field block)
	void Launch_PackRigidPayloadSegments(
		const uint32_t* localIdxs,
		uint32_t N_localIdxs,
		const uint32_t* segmentBegins,
		uint32_t N_segments,
		const uint64_t* idR,
		const uint32_t* bodyIdR,
		const float* xPosRelR, const float* yPosRelR, const float* zPosRelR,
		const float* volR,
		const float* psiR,
		cudaStream_t stream,
		// destinations
		uint64_t* ids,
		float* fieldValues);

	// writes one payload segment into the local rigid particles from the given local index on
	void Launch_AppendRigidPayloadSegment(
		const uint64_t* ids,
		const float* fieldValues,
		uint32_t N,
		uint32_t appendBegin,
		cudaStream_t stream,
		// destinations
		uint64_t* idR,
		uint32_t* bodyIdR,
		float* xPosRelR, float* yPosRelR, float* zPosRelR,
		float* volR,
		float* psiR);

	// counts the rigid particles attached to a body index outside [ 0, N_bodies )
	uint32_t Launch_CountInvalidRigidBodyAttachments(
		const uint32_t* bodyIdR,
		uint32_t N,
		uint32_t N_bodies,
		cudaStream_t stream);

	// scratch bytes of the rigid body membership rebuild, for the sorted body indices with their radix sort
	uint64_t QueryBuildRigidParticleIndicesByBodyScratchBytes(uint32_t N, uint32_t N_bodies);

	// groups the rigid particle local indices by body, ascending within each body, matching Sync::BuildRigidParticleIndicesByBody
	// (body indices must be valid, the sorted body indices go to the scratch)
	void Launch_BuildRigidParticleIndicesByBody(
		const uint32_t* bodyIdR,
		uint32_t N,
		uint32_t N_bodies,
		cudaStream_t stream,
		// scratch
		void* scratch,
		uint64_t scratchBytes,
		// destinations
		uint32_t* particleOffsetsR_ByBody,
		uint32_t* particleLocalIdxsR_ByBody);

	// compact retained particles into a dense prefix, filling its holes with particles from the old tail
	// (one thread per move, all fields of a moved particle together)
	void Launch_CompactFluidParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idF,
		float* xPosF, float* yPosF, float* zPosF,
		float* xVelF, float* yVelF, float* zVelF,
		float* xVelPredF, float* yVelPredF, float* zVelPredF,
		float* xAccPressF, float* yAccPressF, float* zAccPressF,
		float* sourceTermF,
		float* diagElemF,
		float* pressureF,
		float* densityF);

	void Launch_CompactBoundaryParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idB,
		float* xPosB, float* yPosB, float* zPosB,
		float* volB,
		float* psiB);

	void Launch_CompactRigidParticles(
		const Sync::ParticleCompactionMove* compactionMoves,
		uint32_t N_moves,
		cudaStream_t stream,
		// destinations (compacted in place)
		uint64_t* idR,
		uint32_t* bodyIdR,
		float* xPosRelR, float* yPosRelR, float* zPosRelR,
		float* volR,
		float* psiR);

	// inverts the latest fluid re-order (old local index per new local index) for direct index remapping
	void Launch_InvertFluidParticleReOrder(
		const uint32_t* oldLocalIdx_FromNewLocalIdx,
		uint32_t N_F,
		cudaStream_t stream,
		// destinations
		uint32_t* newLocalIdx_FromOldLocalIdx);

	// remaps local indices of the old particle order into the latest re-order
	void Launch_RemapFluidParticleLocalIdxs(
		const uint32_t* newLocalIdx_FromOldLocalIdx,
		uint32_t N_localIdxs,
		cudaStream_t stream,
		// destinations (remapped in place)
		uint32_t* localIdxs);

	// packs up to three fields of the send slots, interleaved per particle
	// (unused trailing fields are null)
	void Launch_PackFluidSyncPayload(
		const uint32_t* sendLocalIdxs,
		uint32_t N_sendLocalIdxs,
		const float* field0, const float* field1, const float* field2,
		uint32_t N_fields,
		cudaStream_t stream,
		// destinations
		float* sendPayload);

	// writes received values, interleaved per particle, into the halo slots
	void Launch_UnpackFluidSyncPayload(
		const uint32_t* recvLocalIdxs,
		uint32_t N_recvLocalIdxs,
		const float* recvPayload,
		uint32_t N_fields,
		cudaStream_t stream,
		// destinations
		float* field0, float* field1, float* field2);

	// packs the flags of the send slots
	void Launch_PackFluidSyncFlags(
		const uint32_t* sendLocalIdxs,
		uint32_t N_sendLocalIdxs,
		const uint8_t* flags,
		cudaStream_t stream,
		// destinations
		uint8_t* sendFlags);

	// writes received flags into the halo slots
	void Launch_UnpackFluidSyncFlags(
		const uint32_t* recvLocalIdxs,
		uint32_t N_recvLocalIdxs,
		const uint8_t* recvFlags,
		cudaStream_t stream,
		// destinations
		uint8_t* flags);

	// flags the owned particles plus the listed halo particles, and lists the SELL32 chunks holding any of them, ascending
	void Launch_BuildPressureAccelerationChunkIdxs(
		const uint32_t* haloLocalIdxs,
		uint32_t N_haloLocalIdxs,
		uint32_t N_ownedF,
		uint32_t N_F,
		cudaStream_t stream,
		// scratch
		uint8_t* chunkFlags,
		// destinations
		uint8_t* particleFlags,
		uint32_t* chunkIdxs,
		uint32_t& N_chunkIdxs);

	// splits the owned SELL32 chunks into those holding at least one outer particle and the rest, both ascending
	void Launch_BuildDistributedSolverChunkIdxs(
		const uint32_t* outerLocalIdxs,
		uint32_t N_outerLocalIdxs,
		uint32_t N_ownedF,
		cudaStream_t stream,
		// scratch
		uint8_t* chunkFlags,
		// destinations
		uint32_t* outerChunkIdxs,
		uint32_t* innerChunkIdxs,
		uint32_t& N_outerChunkIdxs,
		uint32_t& N_innerChunkIdxs);

} // namespace GPU
