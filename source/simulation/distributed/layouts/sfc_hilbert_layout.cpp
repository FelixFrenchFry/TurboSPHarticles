// sfc_hilbert_layout.cpp

// external
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>

// internal
#include "sfc_hilbert_layout.h"

using namespace Dist;



namespace
{
	// Skilling 2004, Hilbert key to the axes of its cell
	void SfcHilbertCellOfKey(const uint64_t key, const uint32_t keyBits, std::array<uint32_t, 3>& cell)
	{
		uint32_t cell_ByAxis[3] = { 0, 0, 0 };
		int keyBit = 3 * static_cast<int>(keyBits) - 1;
		for (int bit = static_cast<int>(keyBits) - 1; bit >= 0; bit--)
		{
			for (int axis = 0; axis < 3; axis++, keyBit--)
			{
				cell_ByAxis[axis] |= static_cast<uint32_t>((key >> keyBit) & 1u) << bit;
			}
		}

		const uint32_t endBitMask = 2u << (keyBits - 1);
		const uint32_t grayBits = cell_ByAxis[2] >> 1;
		cell_ByAxis[2] ^= cell_ByAxis[1];
		cell_ByAxis[1] ^= cell_ByAxis[0];
		cell_ByAxis[0] ^= grayBits;
		for (uint32_t bitMask = 2; bitMask != endBitMask; bitMask <<= 1)
		{
			const uint32_t lowerBitsMask = bitMask - 1;
			for (int axis = 2; axis >= 0; axis--)
			{
				if (cell_ByAxis[axis] & bitMask) { cell_ByAxis[0] ^= lowerBitsMask; }
				else
				{
					const uint32_t swapBits = (cell_ByAxis[0] ^ cell_ByAxis[axis]) & lowerBitsMask;
					cell_ByAxis[0] ^= swapBits;
					cell_ByAxis[axis] ^= swapBits;
				}
			}
		}
		cell = { cell_ByAxis[0], cell_ByAxis[1], cell_ByAxis[2] };
	}

	// bits per axis that cover the cell count
	uint32_t SfcKeyBitsFor(const uint32_t N_cells)
	{
		return N_cells < 2 ? 1u : static_cast<uint32_t>(std::bit_width(N_cells - 1));
	}

	// marks the owners of the cells of an aligned cube that lie in the one-cell shell around a core cube, listing new ones
	void MarkShellOwners(
		const SfcHilbertCells& cells,
		const std::array<int64_t, 3>& corner,
		const uint32_t level,
		const std::array<int64_t, 3>& coreMin,
		const std::array<int64_t, 3>& coreMax,
		std::vector<uint8_t>& isOwner_ByRank,
		std::vector<int>& markedOwners)
	{
		const int64_t size = int64_t{ 1 } << level;
		bool isInsideCore = true;
		for (int axis = 0; axis < 3; axis++)
		{
			if (corner[axis] >= static_cast<int64_t>(cells.grid.N_cells_ByAxis[axis])) { return; }
			if (corner[axis] + size <= coreMin[axis] - 1 || corner[axis] >= coreMax[axis] + 1) { return; }
			isInsideCore = isInsideCore && corner[axis] >= coreMin[axis] && corner[axis] + size <= coreMax[axis];
		}
		if (isInsideCore) { return; }

		// an aligned cube is one key range
		const uint64_t firstKey = SfcHilbertKey(
			static_cast<uint32_t>(corner[0]), static_cast<uint32_t>(corner[1]), static_cast<uint32_t>(corner[2]),
			cells.grid.keyBits) >> (3 * level) << (3 * level);
		const int firstOwner = SfcOwnerOfKey(cells, firstKey);
		const int lastOwner = SfcOwnerOfKey(cells, firstKey + (uint64_t{ 1 } << (3 * level)) - 1);
		if (firstOwner == lastOwner || level == 0)
		{
			for (int owner = firstOwner; owner <= lastOwner; owner++)
			{
				if (isOwner_ByRank[owner] != 0) { continue; }
				isOwner_ByRank[owner] = 1;
				markedOwners.push_back(owner);
			}
			return;
		}

		const int64_t half = size / 2;
		for (int child = 0; child < 8; child++)
		{
			const std::array<int64_t, 3> childCorner = {
				corner[0] + ((child & 1) ? half : 0),
				corner[1] + ((child & 2) ? half : 0),
				corner[2] + ((child & 4) ? half : 0) };
			MarkShellOwners(cells, childCorner, level - 1, coreMin, coreMax, isOwner_ByRank, markedOwners);
		}
	}

} // namespace anonymous

SfcHilbertGrid Dist::MakeSfcHilbertGrid(const AABB& globalBounds, const float haloRadius)
{
	SfcHilbertGrid grid{};
	grid.origin = globalBounds.min;
	grid.cellLength = 2.0f * haloRadius;
	grid.cellLengthInv = 1.0f / grid.cellLength;
	grid.storedHaloRadius = haloRadius;

	const glm::vec3 extents = globalBounds.Extents();
	uint32_t N_cellsMax = 1;
	for (int axis = 0; axis < 3; axis++)
	{
		const double N_cells = std::ceil(static_cast<double>(extents[axis]) / static_cast<double>(grid.cellLength));
		if (N_cells > static_cast<double>(1u << SFC_HILBERT_MAX_KEY_BITS))
		{
			throw std::runtime_error(
				"Cannot build SfcHilbertLayout with more cells per axis than the Hilbert key holds.");
		}
		grid.N_cells_ByAxis[axis] = std::max(1u, static_cast<uint32_t>(N_cells));
		N_cellsMax = std::max(N_cellsMax, grid.N_cells_ByAxis[axis]);
	}
	grid.keyBits = SfcKeyBitsFor(N_cellsMax);
	return grid;
}

void SfcHilbertLayout::Build(
	const AABB& globalBounds,
	const float haloRadius,
	const std::vector<uint64_t>& firstKey_ByRank)
{
	globalBounds_ = globalBounds;
	cells_.grid = MakeSfcHilbertGrid(globalBounds, haloRadius);
	Rebuild(firstKey_ByRank);
}

void SfcHilbertLayout::Rebuild(const std::vector<uint64_t>& firstKey_ByRank)
{
	const int N_ranks = static_cast<int>(firstKey_ByRank.size());
	firstKey_ByRank_ = firstKey_ByRank;
	cells_.firstKey_ByRank = firstKey_ByRank_.data();
	cells_.N_ranks = N_ranks;

	const SfcHilbertGrid& grid = cells_.grid;
	const uint32_t keyBits = grid.keyBits;
	const uint64_t keyEnd = uint64_t{ 1 } << (3 * keyBits);
	const std::array<int64_t, 3> N_cells = {
		grid.N_cells_ByAxis[0], grid.N_cells_ByAxis[1], grid.N_cells_ByAxis[2] };

	ownedExtent_ByRank_.assign(static_cast<uint64_t>(N_ranks), AABB{ grid.origin, grid.origin });
	neighborRanks_ByRank_.assign(static_cast<uint64_t>(N_ranks), {});

	// owners of the cells around one rank, flagged in one vector cleared after each rank
	std::vector<uint8_t> isShellOwner_ByRank(static_cast<uint64_t>(N_ranks), 0);
	std::vector<int> shellOwners;

	for (int rank = 0; rank < N_ranks; rank++)
	{
		shellOwners.clear();
		const uint64_t keyBegin = firstKey_ByRank_[rank];
		const uint64_t keyStop = rank + 1 < N_ranks ? std::min(firstKey_ByRank_[rank + 1], keyEnd) : keyEnd;

		// aligned cubes of the key range, with their bounding cells and the owners of the cells around them
		std::array<int64_t, 3> cellMin = { N_cells[0], N_cells[1], N_cells[2] };
		std::array<int64_t, 3> cellMax = { -1, -1, -1 };
		for (uint64_t key = keyBegin; key < keyStop;)
		{
			uint32_t level = 0;
			while (level < keyBits &&
				(key & ((uint64_t{ 1 } << (3 * (level + 1))) - 1)) == 0 &&
				key + (uint64_t{ 1 } << (3 * (level + 1))) <= keyStop)
			{
				level++;
			}
			const int64_t size = int64_t{ 1 } << level;
			std::array<uint32_t, 3> cell{};
			SfcHilbertCellOfKey(key, keyBits, cell);
			std::array<int64_t, 3> coreMin{};
			std::array<int64_t, 3> coreMax{};
			bool isInGrid = true;
			for (int axis = 0; axis < 3; axis++)
			{
				coreMin[axis] = static_cast<int64_t>(cell[axis]) & ~(size - 1);
				coreMax[axis] = coreMin[axis] + size;
				isInGrid = isInGrid && coreMin[axis] < N_cells[axis];
			}
			key += uint64_t{ 1 } << (3 * level);
			if (!isInGrid) { continue; }

			for (int axis = 0; axis < 3; axis++)
			{
				cellMin[axis] = std::min(cellMin[axis], coreMin[axis]);
				cellMax[axis] = std::max(cellMax[axis], std::min(coreMax[axis], N_cells[axis]) - 1);
			}
			for (int dx = -1; dx <= 1; dx++)
			{
				for (int dy = -1; dy <= 1; dy++)
				{
					for (int dz = -1; dz <= 1; dz++)
					{
						if (dx == 0 && dy == 0 && dz == 0) { continue; }
						const std::array<int64_t, 3> corner = {
							coreMin[0] + dx * size, coreMin[1] + dy * size, coreMin[2] + dz * size };
						if (corner[0] < 0 || corner[1] < 0 || corner[2] < 0) { continue; }
						MarkShellOwners(cells_, corner, level, coreMin, coreMax, isShellOwner_ByRank, shellOwners);
					}
				}
			}
		}

		// neighbors in either direction
		for (const int owner : shellOwners)
		{
			isShellOwner_ByRank[owner] = 0;
			if (owner == rank) { continue; }
			neighborRanks_ByRank_[rank].push_back(owner);
			neighborRanks_ByRank_[owner].push_back(rank);
		}

		// bounding box of the cells inside the grid, bounded by the global domain
		if (cellMax[0] >= 0)
		{
			AABB& extent = ownedExtent_ByRank_[rank];
			for (int axis = 0; axis < 3; axis++)
			{
				extent.min[axis] = grid.origin[axis] + grid.cellLength * static_cast<float>(cellMin[axis]);
				extent.max[axis] = cellMax[axis] + 1 == N_cells[axis]
					? globalBounds_.max[axis]
					: grid.origin[axis] + grid.cellLength * static_cast<float>(cellMax[axis] + 1);
			}
		}
	}

	// ranks found from both sides are listed twice
	for (std::vector<int>& neighborRanks : neighborRanks_ByRank_)
	{
		std::sort(neighborRanks.begin(), neighborRanks.end());
		neighborRanks.erase(std::unique(neighborRanks.begin(), neighborRanks.end()), neighborRanks.end());
	}
}

const AABB& SfcHilbertLayout::GlobalExtentAABB() const
{
	return globalBounds_;
}

int SfcHilbertLayout::OwnerRank(const glm::vec3& position) const
{
	const SfcHilbertGrid& grid = cells_.grid;
	if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z)) { return -1; }

	return SfcOwnerOfKey(cells_, SfcHilbertKey(
		SfcCellCoordinate(position.x, grid.origin.x, grid.cellLengthInv, grid.N_cells_ByAxis[0]),
		SfcCellCoordinate(position.y, grid.origin.y, grid.cellLengthInv, grid.N_cells_ByAxis[1]),
		SfcCellCoordinate(position.z, grid.origin.z, grid.cellLengthInv, grid.N_cells_ByAxis[2]),
		grid.keyBits));
}

void SfcHilbertLayout::FillOwnerLookupData(DomainDecompLookupData& data) const
{
	data.sfcGrid = cells_.grid;
	data.sfcFirstKey_ByRank = firstKey_ByRank_;
}

const std::vector<int>& SfcHilbertLayout::NeighborRanks(const int rank) const
{
	return neighborRanks_ByRank_[rank];
}

AABB SfcHilbertLayout::OwnedExtentAABB(const int rank) const
{
	return ownedExtent_ByRank_[rank];
}

AABB SfcHilbertLayout::HaloExtentAABB(const int rank) const
{
	return ownedExtent_ByRank_[rank].ExtendedAtGlobalBounds(globalBounds_).Expanded(cells_.grid.storedHaloRadius);
}

bool SfcHilbertLayout::IsValidForRankCount(const int N_ranks) const
{
	if (N_ranks <= 0 || RankCount() != N_ranks) { return false; }
	if (firstKey_ByRank_.front() != 0) { return false; }
	for (int rank = 1; rank < N_ranks; rank++)
	{
		if (firstKey_ByRank_[rank] <= firstKey_ByRank_[rank - 1]) { return false; }
	}
	return true;
}
