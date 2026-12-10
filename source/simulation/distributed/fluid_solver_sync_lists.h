// fluid_solver_sync_lists.h
#pragma once

// external
#include <array>
#include <cstdint>
#include <span>
#include <vector>

// internal
#include "source/base/enum_hub.h"
#include "domain_decomp.h"



namespace Dist
{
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

	// one peer slice of a peer-major list
	template <typename Values>
	auto FluidSolverSyncPeerSlice(Values& values, const std::vector<uint64_t>& offsets_ByPeer, const uint32_t peerIdx)
	{
		return std::span(values).subspan(
			offsets_ByPeer[peerIdx], offsets_ByPeer[peerIdx + 1] - offsets_ByPeer[peerIdx]);
	}

} // namespace Dist
