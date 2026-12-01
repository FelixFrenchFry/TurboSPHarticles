// decomp_sfc_hilbert.cpp

// external
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

// internal
#include "decomp_sfc_hilbert.h"

using namespace Dist;



void Decomp_SFC_Hilbert::Build(const DomainDecompInput& input)
{
	if (!input.globalBounds.IsValid())
	{
		throw std::runtime_error(
			"Cannot build Decomp_SFC_Hilbert with invalid global domain bounds.");
	}
	if (input.haloRadius <= 0.0f)
	{
		throw std::runtime_error(
			"Cannot build Decomp_SFC_Hilbert with a non-positive halo radius.");
	}
	if (input.N_ranks <= 0)
	{
		throw std::runtime_error(
			"Cannot build Decomp_SFC_Hilbert for non-positive rank count.");
	}

	const SfcHilbertGrid grid = MakeSfcHilbertGrid(input.globalBounds, input.haloRadius);

	// the smallest cube blocks that keep the profile within the bin limit
	blockBits_ = 0;
	while (true)
	{
		uint64_t N_blocks = 1;
		for (int axis = 0; axis < 3; axis++)
		{
			N_blocks_ByAxis_[axis] = ((grid.N_cells_ByAxis[axis] - 1) >> blockBits_) + 1;
			N_blocks *= N_blocks_ByAxis_[axis];
		}
		if (N_blocks <= PROFILE_BLOCK_COUNT_MAX) { break; }
		blockBits_++;
	}

	// blocks in curve order, the top bits of a cell key are the key of its block
	const uint32_t blockKeyBits = std::max(1u, grid.keyBits - std::min(grid.keyBits, blockBits_));
	const uint64_t N_blocks = static_cast<uint64_t>(N_blocks_ByAxis_[0]) * N_blocks_ByAxis_[1] * N_blocks_ByAxis_[2];
	if (N_blocks < static_cast<uint64_t>(input.N_ranks))
	{
		throw std::runtime_error(
			"Cannot build Decomp_SFC_Hilbert with more ranks than profile blocks.");
	}
	std::vector<uint64_t> blockKey_ByBlockIdx(N_blocks);
	for (uint32_t blockX = 0; blockX != N_blocks_ByAxis_[0]; blockX++)
	{
		for (uint32_t blockY = 0; blockY != N_blocks_ByAxis_[1]; blockY++)
		{
			for (uint32_t blockZ = 0; blockZ != N_blocks_ByAxis_[2]; blockZ++)
			{
				const uint64_t blockIdx =
					(static_cast<uint64_t>(blockX) * N_blocks_ByAxis_[1] + blockY) * N_blocks_ByAxis_[2] + blockZ;
				blockKey_ByBlockIdx[blockIdx] = SfcHilbertKey(blockX, blockY, blockZ, blockKeyBits);
			}
		}
	}
	blockIdx_ByCurveIdx_.resize(N_blocks);
	std::iota(blockIdx_ByCurveIdx_.begin(), blockIdx_ByCurveIdx_.end(), 0u);
	std::sort(blockIdx_ByCurveIdx_.begin(), blockIdx_ByCurveIdx_.end(),
		[&](const uint32_t a, const uint32_t b) { return blockKey_ByBlockIdx[a] < blockKey_ByBlockIdx[b]; });
	blockKey_ByCurveIdx_.resize(N_blocks);
	for (uint64_t curveIdx = 0; curveIdx != N_blocks; curveIdx++)
	{
		blockKey_ByCurveIdx_[curveIdx] = blockKey_ByBlockIdx[blockIdx_ByCurveIdx_[curveIdx]];
	}

	// equal block counts along the curve until the first repartition
	std::vector<uint64_t> firstKey_ByRank(static_cast<uint64_t>(input.N_ranks), 0);
	for (int rank = 1; rank < input.N_ranks; rank++)
	{
		const uint64_t curveIdx = static_cast<uint64_t>(rank) * N_blocks / static_cast<uint64_t>(input.N_ranks);
		firstKey_ByRank[rank] = blockKey_ByCurveIdx_[curveIdx] << (3 * blockBits_);
	}

	sfcLayout_.Build(input.globalBounds, input.haloRadius, firstKey_ByRank);
}

const AABB& Decomp_SFC_Hilbert::GlobalExtentAABB() const
{
	return sfcLayout_.GlobalExtentAABB();
}

int Decomp_SFC_Hilbert::OwnerRank(const glm::vec3& position) const
{
	return sfcLayout_.OwnerRank(position);
}

const std::vector<int>& Decomp_SFC_Hilbert::NeighborRanks(const int rank) const
{
	return sfcLayout_.NeighborRanks(rank);
}

AABB Decomp_SFC_Hilbert::OwnedExtentAABB(const int rank) const
{
	return sfcLayout_.OwnedExtentAABB(rank);
}

AABB Decomp_SFC_Hilbert::HaloExtentAABB(const int rank) const
{
	return sfcLayout_.HaloExtentAABB(rank);
}

bool Decomp_SFC_Hilbert::IsValidForRankCount(const int N_ranks) const
{
	return sfcLayout_.IsValidForRankCount(N_ranks);
}

void Decomp_SFC_Hilbert::FillProfileBinning(DomainDecompProfileBinning& binning) const
{
	// one bin per block of the cell grid, the blocks may reach past the global domain
	const SfcHilbertGrid& grid = sfcLayout_.Cells().grid;
	const float blockLength = grid.cellLength * static_cast<float>(1u << blockBits_);
	binning = {};
	binning.globalBounds.min = grid.origin;
	for (int axis = 0; axis < 3; axis++)
	{
		binning.globalBounds.max[axis] = grid.origin[axis] + blockLength * static_cast<float>(N_blocks_ByAxis_[axis]);
	}
	binning.binCountByAxis = N_blocks_ByAxis_;
	binning.isCellGrid = true;
	binning.cellLengthInv = grid.cellLengthInv;
	binning.N_cells_ByAxis = grid.N_cells_ByAxis;
	binning.cellBlockBits = blockBits_;
}

void Decomp_SFC_Hilbert::Repartition(
	const DomainDecompRepartitionProfile& profile,
	const std::span<const double> loadByRank,
	const Base::LoadBalanceWeightModel weightModel)
{
	// validate rank loads against the current key ranges
	const int N_ranks = static_cast<int>(loadByRank.size());
	if (!sfcLayout_.IsValidForRankCount(N_ranks))
	{
		throw std::runtime_error(
			"Cannot repartition Decomp_SFC_Hilbert with a rank load count that "
			"does not match the current layout.");
	}

	// validate rank loads supplied to the trigger
	for (const double load : loadByRank)
	{
		if (!std::isfinite(load) || load < 0.0)
		{
			throw std::runtime_error(
				"Cannot repartition Decomp_SFC_Hilbert with invalid rank loads.");
		}
	}

	const uint64_t N_blocks = blockIdx_ByCurveIdx_.size();
	if (profile.ownedFluidByUnit.size() != N_blocks ||
		profile.ownedBoundaryByUnit.size() != N_blocks ||
		profile.ownedRigidByUnit.size() != N_blocks)
	{
		throw std::runtime_error(
			"Cannot repartition Decomp_SFC_Hilbert with an invalid particle weight profile.");
	}

	// fluid, boundary, and rigid particles weighted by the load balance weight model
	const std::vector<uint64_t> weightByBin = WeightedProfileBins(profile, ParticleTypeWeightsOf(weightModel));

	// keep the current layout when the profile has no weight to balance
	double totalWeight = 0.0;
	for (const uint64_t binWeight : weightByBin) { totalWeight += static_cast<double>(binWeight); }
	if (totalWeight == 0.0) { return; }

	// cut where the weight along the curve reaches each rank share
	// (inside a block at the nearest key in proportion to its weight)
	const uint64_t keyEnd = uint64_t{ 1 } << (3 * sfcLayout_.Cells().grid.keyBits);
	const uint64_t keysPerBlock = uint64_t{ 1 } << (3 * blockBits_);
	std::vector<uint64_t> firstKey_ByRank(static_cast<uint64_t>(N_ranks), keyEnd);
	firstKey_ByRank[0] = 0;
	double weightBefore = 0.0;
	int nextRank = 1;
	for (uint64_t curveIdx = 0; curveIdx != N_blocks && nextRank < N_ranks; curveIdx++)
	{
		const double blockWeight = static_cast<double>(weightByBin[blockIdx_ByCurveIdx_[curveIdx]]);
		while (nextRank < N_ranks && blockWeight > 0.0 &&
			weightBefore + blockWeight >= totalWeight * nextRank / N_ranks)
		{
			const double fraction = (totalWeight * nextRank / N_ranks - weightBefore) / blockWeight;
			firstKey_ByRank[nextRank] = (blockKey_ByCurveIdx_[curveIdx] << (3 * blockBits_)) +
				std::min(keysPerBlock, static_cast<uint64_t>(fraction * static_cast<double>(keysPerBlock) + 0.5));
			nextRank++;
		}
		weightBefore += blockWeight;
	}

	// every rank keeps a non-empty key range
	for (int rank = 1; rank < N_ranks; rank++)
	{
		firstKey_ByRank[rank] = std::max(firstKey_ByRank[rank], firstKey_ByRank[rank - 1] + 1);
	}
	for (int rank = N_ranks - 1; rank > 0; rank--)
	{
		firstKey_ByRank[rank] = std::min(firstKey_ByRank[rank], keyEnd - static_cast<uint64_t>(N_ranks - rank));
	}

	sfcLayout_.Rebuild(firstKey_ByRank);
}

void Decomp_SFC_Hilbert::FillLookupData(DomainDecompLookupData& data) const
{
	data = {};
	data.method = Base::DomainDecompMethod::SFC_Hilbert;
	sfcLayout_.FillOwnerLookupData(data);
	FillHaloLookupData(*this, sfcLayout_.RankCount(), data);
}
