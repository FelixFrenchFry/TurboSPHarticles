// fluid_solver_sync_lists.h
#pragma once

// external
#include <array>
#include <atomic>
#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <glm/vec3.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>

// internal
#include "source/base/enum_hub.h"
#include "source/base/parallel_checks.h"
#include "domain_decomp.h"
#include "parallel_utils.h"



namespace Dist
{
	// owned and halo particles classified per chunk, so workers fill disjoint plan ranges
	// TODO: fine-tune chunk size by trying out 2048, 4096, 8192, 16384?
	inline constexpr uint32_t FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE = 4096;

	// one exchange plan and work schedule per halo extent mode
	inline constexpr uint32_t N_HALO_EXTENTS = 2;

	// neighbor data a backend builds the solver sync lists of its current local layout from
	struct FluidSolverSyncListInput
	{
		const IDomainDecomp& domainDecomp;
		Base::DistHaloMode distHaloMode = Base::DistHaloMode::SingleHalo;
		uint32_t N_ownedF = 0;
		uint32_t N_localF = 0;

		// neighboring ranks in ascending order and the compact rank-to-peer lookup
		std::span<const int> peerRanks;
		std::span<const int> peerIdx_ByRank;

		// send bounds of every peer per halo extent (the double ones in DoubleHalo mode only)
		std::span<const AABB> sendSingleBounds_ByPeer;
		std::span<const AABB> sendDoubleBounds_ByPeer;

		// single halo extent of this rank, which holds the first halo layer
		AABB recvSingleBounds;

		// this rank and the single halo radius, for the cell regions of the SFC decomp
		int rank = 0;
		float singleHaloRadius = 0.0f;
	};

	// peer slices of the send and receive lists of one halo extent, offsets indexed by [peerIdx] up to N_peers (inclusive)
	// (global IDs of the listed particles, sorted within each slice, are filled in debug builds at least)
	struct FluidSolverSyncPeerSlices
	{
		std::vector<uint64_t> sendOffsets_ByPeer;
		std::vector<uint64_t> recvOffsets_ByPeer;
		std::vector<uint64_t> sendParticleIds;
		std::vector<uint64_t> recvParticleIds;
	};

	// outer particle count and per halo extent peer slices of the latest solver sync list build
	struct FluidSolverSyncListOutput
	{
		uint32_t N_outerF = 0;
		std::array<FluidSolverSyncPeerSlices, N_HALO_EXTENTS> peerSlices;
	};

	// reusable scratch for the parallel host build of the solver sync lists
	struct FluidSolverSyncListWorkBuffers
	{
		// per chunk bucket counts and write offsets,
		// indexed by [chunkIdx * N_buckets + bucketIdx]
		std::vector<uint32_t> sendCounts_ByChunkBucket;
		std::vector<uint32_t> sendWriteOffsets_ByChunkBucket;
		std::vector<uint32_t> sendTotals;
		std::vector<uint32_t> recvCounts_ByChunkBucket;
		std::vector<uint32_t> recvWriteOffsets_ByChunkBucket;
		std::vector<uint32_t> recvTotals;

		// owner peer selected during the receive count pass
		std::vector<int> recvPeerIdx_ByHaloIdx;

		// global ID and local index pairs of one peer slice during sorting
		std::vector<std::pair<uint64_t, uint32_t>> peerIdxSortScratch;
	};

	// one peer slice of a peer-major list
	template <typename Values>
	auto FluidSolverSyncPeerSlice(Values& values, const std::vector<uint64_t>& offsets_ByPeer, const uint32_t peerIdx)
	{
		return std::span(values).subspan(
			offsets_ByPeer[peerIdx], offsets_ByPeer[peerIdx + 1] - offsets_ByPeer[peerIdx]);
	}

	// sort local indices into the global ID order shared by both peer plans
	inline void SortFluidSolverSyncPeerSlice(
		const std::span<uint32_t> localIdxs,
		const std::span<uint64_t> particleIds,
		std::vector<std::pair<uint64_t, uint32_t>>& idxPairs)
	{
		if (localIdxs.empty())
		{
			idxPairs.clear();
			return;
		}

		const uint32_t N_indices = static_cast<uint32_t>(localIdxs.size());
		idxPairs.resize(N_indices);

		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_indices),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t i = range.begin(); i != range.end(); i++)
			{
				idxPairs[i] = { particleIds[i], localIdxs[i] };
			}
		});

		tbb::parallel_sort(idxPairs.begin(), idxPairs.end());

		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_indices),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t i = range.begin(); i != range.end(); i++)
			{
				particleIds[i] = idxPairs[i].first;
				localIdxs[i] = idxPairs[i].second;
			}
		});
	}

	// duplicate global IDs indicate an invalid one-to-one exchange plan
	inline bool HasDuplicateFluidSolverSyncParticleIds(const std::span<const uint64_t> particleIds)
	{
		return Check::CountAdjacentViolations(
			0,
			static_cast<uint32_t>(particleIds.size()),
			[&](const uint32_t previousIdx, const uint32_t currentIdx)
			{
				return particleIds[previousIdx] == particleIds[currentIdx];
			}) != 0;
	}

	// bounds whose strict interior lies outside the send bounds of every peer
	// (the single halo extent of this rank, with every send bound clipped off along the axis that removes the least)
	inline AABB FluidSolverSyncInnerBounds(const FluidSolverSyncListInput& input)
	{
		// cell regions have no box interior
		if (input.domainDecomp.SfcHilbertCellLookup()) { return AABB{}; }

		AABB innerBounds = input.recvSingleBounds;
		const auto clipOff = [&innerBounds](const AABB& sendBounds)
		{
			int clipAxis = 0;
			bool clipLower = true;
			float minRemoved = sendBounds.max[0] - innerBounds.min[0];
			for (int axis = 0; axis != 3; axis++)
			{
				const float removedLower = sendBounds.max[axis] - innerBounds.min[axis];
				const float removedUpper = innerBounds.max[axis] - sendBounds.min[axis];
				if (removedLower < minRemoved) { minRemoved = removedLower; clipAxis = axis; clipLower = true; }
				if (removedUpper < minRemoved) { minRemoved = removedUpper; clipAxis = axis; clipLower = false; }
			}

			if (clipLower) { innerBounds.min[clipAxis] = std::max(innerBounds.min[clipAxis], sendBounds.max[clipAxis]); }
			else { innerBounds.max[clipAxis] = std::min(innerBounds.max[clipAxis], sendBounds.min[clipAxis]); }
		};

		const bool useDoubleHalo = input.distHaloMode == Base::DistHaloMode::DoubleHalo;
		for (uint64_t peerIdx = 0; peerIdx != input.peerRanks.size(); peerIdx++)
		{
			clipOff(input.sendSingleBounds_ByPeer[peerIdx]);
			if (useDoubleHalo) { clipOff(input.sendDoubleBounds_ByPeer[peerIdx]); }
		}
		return innerBounds;
	}

	// strict on every face, so a particle on a clipped face is not inside
	inline bool IsStrictlyInsideFluidSolverSyncInnerBounds(const AABB& innerBounds, const glm::vec3& position)
	{
		return position.x > innerBounds.min.x && position.x < innerBounds.max.x
			&& position.y > innerBounds.min.y && position.y < innerBounds.max.y
			&& position.z > innerBounds.min.z && position.z < innerBounds.max.z;
	}

	// builds the outer list and the peer-major send and receive lists of both halo extents on the host,
	// sorted by global particle ID within each peer slice
	// (outer owned particles are the ones with at least one send entry, in ascending local order,
	// owned particles strictly inside the inner bounds have none and skip the peer tests)
	inline bool BuildFluidSolverSyncLists_Parallel(
		const FluidSolverSyncListInput& input,
		const std::span<const uint64_t> particleIds,
		const std::span<const float> xPos, const std::span<const float> yPos, const std::span<const float> zPos,
		std::vector<uint32_t>& outerLocalIdxs,
		std::array<std::vector<uint32_t>, N_HALO_EXTENTS>& sendLocalIdxs,
		std::array<std::vector<uint32_t>, N_HALO_EXTENTS>& recvLocalIdxs,
		std::array<FluidSolverSyncPeerSlices, N_HALO_EXTENTS>& peerSlices,
		FluidSolverSyncListWorkBuffers& workBuffers,
		std::string* failMsg)
	{
		const auto fail = [failMsg](const char* message)
		{
			if (failMsg) { *failMsg = message; }
			return false;
		};

		// plan buckets are indexed by compact peer index and halo extent, the last send bucket lists the outer particles
		constexpr uint32_t singleHaloIdx = Base::GetIdx(Base::DistHaloMode::SingleHalo);
		constexpr uint32_t doubleHaloIdx = Base::GetIdx(Base::DistHaloMode::DoubleHalo);
		const bool useDoubleHalo = input.distHaloMode == Base::DistHaloMode::DoubleHalo;
		const uint32_t N_peers = static_cast<uint32_t>(input.peerRanks.size());
		const uint32_t N_buckets = N_peers * N_HALO_EXTENTS;
		const uint32_t outerBucketIdx = N_buckets;
		const uint32_t N_sendBuckets = N_buckets + 1;
		const uint32_t N_owned = input.N_ownedF;
		const uint32_t N_halo = input.N_localF - input.N_ownedF;
		const uint32_t N_sendChunks = (N_peers != 0 && N_owned > 0)
			? 1 + (N_owned - 1) / FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE
			: 0;
		const uint32_t N_recvChunks = (N_peers != 0 && N_halo > 0)
			? 1 + (N_halo - 1) / FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE
			: 0;
		const uint64_t N_sendChunkBuckets =
			static_cast<uint64_t>(N_sendChunks) * N_sendBuckets;
		const uint64_t N_recvChunkBuckets =
			static_cast<uint64_t>(N_recvChunks) * N_buckets;

		// lists are rebuilt in place, a failed build stops the run
		outerLocalIdxs.clear();
		for (uint32_t haloExtentIdx = 0; haloExtentIdx != N_HALO_EXTENTS; haloExtentIdx++)
		{
			sendLocalIdxs[haloExtentIdx].clear();
			recvLocalIdxs[haloExtentIdx].clear();
			peerSlices[haloExtentIdx].sendParticleIds.clear();
			peerSlices[haloExtentIdx].recvParticleIds.clear();
			peerSlices[haloExtentIdx].sendOffsets_ByPeer.assign(N_peers + 1, 0);
			peerSlices[haloExtentIdx].recvOffsets_ByPeer.assign(N_peers + 1, 0);
		}
		if (N_peers == 0)
		{
			return N_halo == 0 || fail("Remote fluid particle owner is not a neighboring rank.");
		}

		workBuffers.sendCounts_ByChunkBucket.resize(N_sendChunkBuckets);
		workBuffers.sendWriteOffsets_ByChunkBucket.resize(N_sendChunkBuckets);
		workBuffers.sendTotals.resize(N_sendBuckets);
		workBuffers.recvCounts_ByChunkBucket.resize(N_recvChunkBuckets);
		workBuffers.recvWriteOffsets_ByChunkBucket.resize(N_recvChunkBuckets);
		workBuffers.recvTotals.resize(N_buckets);
		workBuffers.recvPeerIdx_ByHaloIdx.resize(N_halo);
		std::fill(
			workBuffers.recvPeerIdx_ByHaloIdx.begin(),
			workBuffers.recvPeerIdx_ByHaloIdx.end(), -1);

		// first failure seen by the parallel plan construction passes
		std::atomic<const char*> planFailMsg{ nullptr };

		const AABB innerBounds = FluidSolverSyncInnerBounds(input);

		// cell regions replace the send and receive boxes
		const SfcHilbertCells* const sfcCells = input.domainDecomp.SfcHilbertCellLookup();

		// count the send entries of every owned particle per peer and halo extent, and the outer owned particles
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_sendChunks),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t chunkIdx = range.begin(); chunkIdx != range.end(); chunkIdx++)
			{
				const uint32_t beginLocalIdx =
					chunkIdx * FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE;
				const uint32_t endLocalIdx =
					beginLocalIdx + std::min(
						FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE,
						N_owned - beginLocalIdx);
				uint32_t* const chunkCounts =
					workBuffers.sendCounts_ByChunkBucket.data() +
					static_cast<uint64_t>(chunkIdx) * N_sendBuckets;
				std::fill(chunkCounts, chunkCounts + N_sendBuckets, uint32_t{ 0 });
				SfcCellOwnerCache sfcCache;

				for (uint32_t localIdx = beginLocalIdx; localIdx != endLocalIdx; localIdx++)
				{
					const glm::vec3 position{ xPos[localIdx], yPos[localIdx], zPos[localIdx] };
					if (IsStrictlyInsideFluidSolverSyncInnerBounds(innerBounds, position)) { continue; }

					bool isOuterOwned = false;
					if (sfcCells)
					{
						std::array<int, SFC_HILBERT_MAX_NEAR_RANKS> nearRanks{};
						std::array<bool, SFC_HILBERT_MAX_NEAR_RANKS> isSingleNear{};
						const uint32_t N_near = SfcNearRanks(
							*sfcCells, position, input.rank, input.singleHaloRadius, sfcCache, nearRanks, isSingleNear);
						for (uint32_t nearIdx = 0; nearIdx != N_near; nearIdx++)
						{
							// (destinations outside the peers are skipped)
							const int peerIdx = input.peerIdx_ByRank[nearRanks[nearIdx]];
							if (peerIdx < 0) { continue; }

							const uint32_t bucketBase = static_cast<uint32_t>(peerIdx) * N_HALO_EXTENTS;
							if (isSingleNear[nearIdx]) { chunkCounts[bucketBase + singleHaloIdx]++; }
							if (useDoubleHalo) { chunkCounts[bucketBase + doubleHaloIdx]++; }
							isOuterOwned = isOuterOwned || isSingleNear[nearIdx] || useDoubleHalo;
						}
						if (isOuterOwned) { chunkCounts[outerBucketIdx]++; }
						continue;
					}
					for (uint32_t peerIdx = 0; peerIdx != N_peers; peerIdx++)
					{
						const uint32_t bucketBase = peerIdx * N_HALO_EXTENTS;
						if (input.sendSingleBounds_ByPeer[peerIdx].Contains(position))
						{
							chunkCounts[bucketBase + singleHaloIdx]++;
							isOuterOwned = true;
						}
						if (useDoubleHalo &&
							input.sendDoubleBounds_ByPeer[peerIdx].Contains(position))
						{
							chunkCounts[bucketBase + doubleHaloIdx]++;
							isOuterOwned = true;
						}
					}
					if (isOuterOwned) { chunkCounts[outerBucketIdx]++; }
				}
			}
		});

		PrefixCountsByChunkAndBucket_ParallelScan(
			workBuffers.sendCounts_ByChunkBucket,
			workBuffers.sendWriteOffsets_ByChunkBucket,
			workBuffers.sendTotals,
			N_sendChunks,
			N_sendBuckets);

		// peer slices follow each other in peer order within each halo extent
		for (uint32_t haloExtentIdx = 0; haloExtentIdx != N_HALO_EXTENTS; haloExtentIdx++)
		{
			FluidSolverSyncPeerSlices& slices = peerSlices[haloExtentIdx];
			for (uint32_t peerIdx = 0; peerIdx != N_peers; peerIdx++)
			{
				slices.sendOffsets_ByPeer[peerIdx + 1] = slices.sendOffsets_ByPeer[peerIdx] +
					workBuffers.sendTotals[peerIdx * N_HALO_EXTENTS + haloExtentIdx];
			}
			sendLocalIdxs[haloExtentIdx].resize(slices.sendOffsets_ByPeer.back());
			slices.sendParticleIds.resize(slices.sendOffsets_ByPeer.back());
		}
		outerLocalIdxs.resize(workBuffers.sendTotals[outerBucketIdx]);

		// scatter owned particles into disjoint ranges, preserving local order within each bucket
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_sendChunks),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t chunkIdx = range.begin(); chunkIdx != range.end(); chunkIdx++)
			{
				const uint32_t beginLocalIdx =
					chunkIdx * FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE;
				const uint32_t endLocalIdx =
					beginLocalIdx + std::min(
						FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE,
						N_owned - beginLocalIdx);
				uint32_t* const chunkWriteIdxs =
					workBuffers.sendWriteOffsets_ByChunkBucket.data() +
					static_cast<uint64_t>(chunkIdx) * N_sendBuckets;
				SfcCellOwnerCache sfcCache;

				for (uint32_t localIdx = beginLocalIdx; localIdx != endLocalIdx; localIdx++)
				{
					const glm::vec3 position{ xPos[localIdx], yPos[localIdx], zPos[localIdx] };
					if (IsStrictlyInsideFluidSolverSyncInnerBounds(innerBounds, position)) { continue; }

					const uint64_t particleId = particleIds[localIdx];
					bool isOuterOwned = false;
					if (sfcCells)
					{
						std::array<int, SFC_HILBERT_MAX_NEAR_RANKS> nearRanks{};
						std::array<bool, SFC_HILBERT_MAX_NEAR_RANKS> isSingleNear{};
						const uint32_t N_near = SfcNearRanks(
							*sfcCells, position, input.rank, input.singleHaloRadius, sfcCache, nearRanks, isSingleNear);
						for (uint32_t nearIdx = 0; nearIdx != N_near; nearIdx++)
						{
							const int peerIdx = input.peerIdx_ByRank[nearRanks[nearIdx]];
							if (peerIdx < 0) { continue; }

							const uint32_t bucketBase = static_cast<uint32_t>(peerIdx) * N_HALO_EXTENTS;
							if (isSingleNear[nearIdx])
							{
								FluidSolverSyncPeerSlices& slices = peerSlices[singleHaloIdx];
								const uint64_t writeIdx = slices.sendOffsets_ByPeer[peerIdx] +
									chunkWriteIdxs[bucketBase + singleHaloIdx]++;
								sendLocalIdxs[singleHaloIdx][writeIdx] = localIdx;
								slices.sendParticleIds[writeIdx] = particleId;
								isOuterOwned = true;
							}
							if (useDoubleHalo)
							{
								FluidSolverSyncPeerSlices& slices = peerSlices[doubleHaloIdx];
								const uint64_t writeIdx = slices.sendOffsets_ByPeer[peerIdx] +
									chunkWriteIdxs[bucketBase + doubleHaloIdx]++;
								sendLocalIdxs[doubleHaloIdx][writeIdx] = localIdx;
								slices.sendParticleIds[writeIdx] = particleId;
								isOuterOwned = true;
							}
						}
						if (isOuterOwned) { outerLocalIdxs[chunkWriteIdxs[outerBucketIdx]++] = localIdx; }
						continue;
					}
					for (uint32_t peerIdx = 0; peerIdx != N_peers; peerIdx++)
					{
						const uint32_t bucketBase = peerIdx * N_HALO_EXTENTS;
						if (input.sendSingleBounds_ByPeer[peerIdx].Contains(position))
						{
							FluidSolverSyncPeerSlices& slices = peerSlices[singleHaloIdx];
							const uint64_t writeIdx = slices.sendOffsets_ByPeer[peerIdx] +
								chunkWriteIdxs[bucketBase + singleHaloIdx]++;
							sendLocalIdxs[singleHaloIdx][writeIdx] = localIdx;
							slices.sendParticleIds[writeIdx] = particleId;
							isOuterOwned = true;
						}
						if (useDoubleHalo &&
							input.sendDoubleBounds_ByPeer[peerIdx].Contains(position))
						{
							FluidSolverSyncPeerSlices& slices = peerSlices[doubleHaloIdx];
							const uint64_t writeIdx = slices.sendOffsets_ByPeer[peerIdx] +
								chunkWriteIdxs[bucketBase + doubleHaloIdx]++;
							sendLocalIdxs[doubleHaloIdx][writeIdx] = localIdx;
							slices.sendParticleIds[writeIdx] = particleId;
							isOuterOwned = true;
						}
					}
					if (isOuterOwned) { outerLocalIdxs[chunkWriteIdxs[outerBucketIdx]++] = localIdx; }
				}
			}
		});

		// count halo particles by their owning peer and halo extent
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_recvChunks),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t chunkIdx = range.begin(); chunkIdx != range.end(); chunkIdx++)
			{
				const uint32_t beginHaloIdx =
					chunkIdx * FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE;
				const uint32_t endHaloIdx =
					beginHaloIdx + std::min(
						FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE,
						N_halo - beginHaloIdx);
				uint32_t* const chunkCounts =
					workBuffers.recvCounts_ByChunkBucket.data() +
					static_cast<uint64_t>(chunkIdx) * N_buckets;
				std::fill(chunkCounts, chunkCounts + N_buckets, uint32_t{ 0 });
				SfcCellOwnerCache sfcCache;

				for (uint32_t haloIdx = beginHaloIdx;
					 haloIdx != endHaloIdx;
					 haloIdx++)
				{
					const uint32_t localIdx = N_owned + haloIdx;
					const glm::vec3 position{ xPos[localIdx], yPos[localIdx], zPos[localIdx] };
					const int ownerRank = sfcCells
						? SfcOwnerRank(*sfcCells, position, sfcCache)
						: input.domainDecomp.OwnerRank(position);
					int peerIdx = -1;
					if (ownerRank >= 0 &&
						static_cast<uint64_t>(ownerRank) < input.peerIdx_ByRank.size())
					{
						peerIdx = input.peerIdx_ByRank[ownerRank];
					}
					if (peerIdx < 0)
					{
						planFailMsg.store(
							"Remote fluid particle owner is not a neighboring rank.",
							std::memory_order_relaxed);
						continue;
					}

					workBuffers.recvPeerIdx_ByHaloIdx[haloIdx] = peerIdx;
					const uint32_t bucketBase =
						static_cast<uint32_t>(peerIdx) * N_HALO_EXTENTS;
					const bool isSingleHalo = sfcCells
						? SfcTouchesRank(*sfcCells, position, input.singleHaloRadius, input.rank, sfcCache)
						: input.recvSingleBounds.Contains(position);
					if (isSingleHalo)
					{
						chunkCounts[bucketBase + singleHaloIdx]++;
					}
					else if (!useDoubleHalo)
					{
						planFailMsg.store(
							"Single-halo fluid particle lies outside the single halo extent.",
							std::memory_order_relaxed);
						continue;
					}

					if (useDoubleHalo)
					{
						chunkCounts[bucketBase + doubleHaloIdx]++;
					}
				}
			}
		});

		PrefixCountsByChunkAndBucket_ParallelScan(
			workBuffers.recvCounts_ByChunkBucket,
			workBuffers.recvWriteOffsets_ByChunkBucket,
			workBuffers.recvTotals,
			N_recvChunks,
			N_buckets);

		for (uint32_t haloExtentIdx = 0; haloExtentIdx != N_HALO_EXTENTS; haloExtentIdx++)
		{
			FluidSolverSyncPeerSlices& slices = peerSlices[haloExtentIdx];
			for (uint32_t peerIdx = 0; peerIdx != N_peers; peerIdx++)
			{
				slices.recvOffsets_ByPeer[peerIdx + 1] = slices.recvOffsets_ByPeer[peerIdx] +
					workBuffers.recvTotals[peerIdx * N_HALO_EXTENTS + haloExtentIdx];
			}
			recvLocalIdxs[haloExtentIdx].resize(slices.recvOffsets_ByPeer.back());
			slices.recvParticleIds.resize(slices.recvOffsets_ByPeer.back());
		}

		// scatter halo particles into disjoint ranges, preserving input order within each bucket
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, N_recvChunks),
			[&](const tbb::blocked_range<uint32_t>& range)
		{
			for (uint32_t chunkIdx = range.begin(); chunkIdx != range.end(); chunkIdx++)
			{
				const uint32_t beginHaloIdx =
					chunkIdx * FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE;
				const uint32_t endHaloIdx =
					beginHaloIdx + std::min(
						FLUID_SOLVER_SYNC_PLAN_CHUNK_SIZE,
						N_halo - beginHaloIdx);
				uint32_t* const chunkWriteIdxs =
					workBuffers.recvWriteOffsets_ByChunkBucket.data() +
					static_cast<uint64_t>(chunkIdx) * N_buckets;
				SfcCellOwnerCache sfcCache;

				for (uint32_t haloIdx = beginHaloIdx;
					 haloIdx != endHaloIdx;
					 haloIdx++)
				{
					const int peerIdx =
						workBuffers.recvPeerIdx_ByHaloIdx[haloIdx];
					if (peerIdx < 0) { continue; }

					const uint32_t localIdx = N_owned + haloIdx;
					const uint64_t particleId = particleIds[localIdx];
					const glm::vec3 position{ xPos[localIdx], yPos[localIdx], zPos[localIdx] };
					const uint32_t bucketBase =
						static_cast<uint32_t>(peerIdx) * N_HALO_EXTENTS;
					const bool isSingleHalo = sfcCells
						? SfcTouchesRank(*sfcCells, position, input.singleHaloRadius, input.rank, sfcCache)
						: input.recvSingleBounds.Contains(position);

					if (isSingleHalo)
					{
						FluidSolverSyncPeerSlices& slices = peerSlices[singleHaloIdx];
						const uint64_t writeIdx = slices.recvOffsets_ByPeer[peerIdx] +
							chunkWriteIdxs[bucketBase + singleHaloIdx]++;
						recvLocalIdxs[singleHaloIdx][writeIdx] = localIdx;
						slices.recvParticleIds[writeIdx] = particleId;
					}
					else if (!useDoubleHalo)
					{
						continue;
					}

					if (useDoubleHalo)
					{
						FluidSolverSyncPeerSlices& slices = peerSlices[doubleHaloIdx];
						const uint64_t writeIdx = slices.recvOffsets_ByPeer[peerIdx] +
							chunkWriteIdxs[bucketBase + doubleHaloIdx]++;
						recvLocalIdxs[doubleHaloIdx][writeIdx] = localIdx;
						slices.recvParticleIds[writeIdx] = particleId;
					}
				}
			}
		});

		if (const char* const planFail = planFailMsg.load(std::memory_order_relaxed))
		{
			return fail(planFail);
		}

		// sort both plans by global ID and reject duplicate entries before exchanging them
		bool hasDuplicateIds = false;
		for (uint32_t peerIdx = 0; peerIdx != N_peers; peerIdx++)
		{
			for (uint32_t haloExtentIdx = 0; haloExtentIdx != N_HALO_EXTENTS; haloExtentIdx++)
			{
				FluidSolverSyncPeerSlices& slices = peerSlices[haloExtentIdx];
				const std::span<uint64_t> sendParticleIds =
					FluidSolverSyncPeerSlice(slices.sendParticleIds, slices.sendOffsets_ByPeer, peerIdx);
				const std::span<uint64_t> recvParticleIds =
					FluidSolverSyncPeerSlice(slices.recvParticleIds, slices.recvOffsets_ByPeer, peerIdx);
				SortFluidSolverSyncPeerSlice(
					FluidSolverSyncPeerSlice(sendLocalIdxs[haloExtentIdx], slices.sendOffsets_ByPeer, peerIdx),
					sendParticleIds, workBuffers.peerIdxSortScratch);
				SortFluidSolverSyncPeerSlice(
					FluidSolverSyncPeerSlice(recvLocalIdxs[haloExtentIdx], slices.recvOffsets_ByPeer, peerIdx),
					recvParticleIds, workBuffers.peerIdxSortScratch);
				hasDuplicateIds = hasDuplicateIds ||
					HasDuplicateFluidSolverSyncParticleIds(sendParticleIds) ||
					HasDuplicateFluidSolverSyncParticleIds(recvParticleIds);
			}
		}
		if (hasDuplicateIds)
		{
			return fail("Fluid solver synchronization plan contains duplicate particle IDs.");
		}

		return true;
	}

} // namespace Dist
