// sfc_hilbert_cells.h
#pragma once

// external
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/vec3.hpp>
#include <vector>

// internal
#include "source/base/host_device.h"
#include "owner_lookup.h"



namespace Dist
{
	// bits per axis of the Hilbert key, 3 bits per level fit into 64 bits
	inline constexpr uint32_t SFC_HILBERT_MAX_KEY_BITS = 21;

	// ranks near one position, the halo box touches up to 3 cells per axis under float rounding
	inline constexpr uint32_t SFC_HILBERT_MAX_NEAR_RANKS = 27;

	// cube cell grid over the global domain, the stored halo radius fits twice into one cell
	struct SfcHilbertGrid
	{
		glm::vec3 origin = glm::vec3(0.0f);
		float cellLength = 0.0f;
		float cellLengthInv = 0.0f;
		std::array<uint32_t, 3> N_cells_ByAxis{ 1, 1, 1 };
		uint32_t keyBits = 1;
		float storedHaloRadius = 0.0f;
	};

	// cell grid and the key ranges of all ranks, each rank owns the keys from its first key up to the next rank's
	struct SfcHilbertCells
	{
		SfcHilbertGrid grid;
		const uint64_t* firstKey_ByRank = nullptr;
		int N_ranks = 0;
	};

	// Skilling 2004, axes to the transposed Hilbert index, interleaved into one key
	TSP_HOST_DEVICE inline uint64_t SfcHilbertKey(const uint32_t cellX, const uint32_t cellY, const uint32_t cellZ, const uint32_t keyBits)
	{
		uint32_t X[3] = { cellX, cellY, cellZ };
		const uint32_t M = 1u << (keyBits - 1);
		for (uint32_t Q = M; Q > 1; Q >>= 1)
		{
			const uint32_t P = Q - 1;
			for (int i = 0; i < 3; i++)
			{
				if (X[i] & Q) { X[0] ^= P; }
				else
				{
					const uint32_t t = (X[0] ^ X[i]) & P;
					X[0] ^= t;
					X[i] ^= t;
				}
			}
		}
		X[1] ^= X[0];
		X[2] ^= X[1];
		uint32_t t = 0;
		for (uint32_t Q = M; Q > 1; Q >>= 1)
		{
			if (X[2] & Q) { t ^= Q - 1; }
		}
		X[0] ^= t;
		X[1] ^= t;
		X[2] ^= t;

		uint64_t key = 0;
		for (int bit = static_cast<int>(keyBits) - 1; bit >= 0; bit--)
		{
			key = (key << 3) |
				(static_cast<uint64_t>((X[0] >> bit) & 1u) << 2) |
				(static_cast<uint64_t>((X[1] >> bit) & 1u) << 1) |
				static_cast<uint64_t>((X[2] >> bit) & 1u);
		}
		return key;
	}

	// cell on one axis, positions outside the grid fall into the nearest cell
	TSP_HOST_DEVICE inline uint32_t SfcCellCoordinate(
		const float position,
		const float origin,
		const float cellLengthInv,
		const uint32_t N_cells)
	{
		const float cell = Base::Floor((position - origin) * cellLengthInv);
		if (!(cell > 0.0f)) { return 0; }
		return cell < static_cast<float>(N_cells - 1) ? static_cast<uint32_t>(cell) : N_cells - 1;
	}

	// rank whose key range holds the key
	TSP_HOST_DEVICE inline int SfcOwnerOfKey(const uint64_t* firstKey_ByRank, const int N_ranks, const uint64_t key)
	{
		return UpperBoundIdx(firstKey_ByRank, N_ranks, key) - 1;
	}

	inline int SfcOwnerOfKey(const SfcHilbertCells& cells, const uint64_t key)
	{
		return SfcOwnerOfKey(cells.firstKey_ByRank, cells.N_ranks, key);
	}

	// direct-mapped owners of recently queried cells, one per worker, cleared on first use
	struct SfcCellOwnerCache
	{
		static constexpr uint32_t N_SLOTS = 256;
		std::array<uint64_t, N_SLOTS> cellIdx_BySlot;
		std::array<int, N_SLOTS> owner_BySlot;
		bool isCleared = false;
	};

	// rank that owns the cell, from the cache or the Hilbert key of the cell
	inline int SfcCellOwnerRank(
		const SfcHilbertCells& cells,
		const uint32_t cellX, const uint32_t cellY, const uint32_t cellZ,
		SfcCellOwnerCache& cache)
	{
		const SfcHilbertGrid& grid = cells.grid;
		const uint64_t cellIdx =
			(static_cast<uint64_t>(cellX) * grid.N_cells_ByAxis[1] + cellY) * grid.N_cells_ByAxis[2] + cellZ;
		if (!cache.isCleared)
		{
			cache.cellIdx_BySlot.fill(~0ull);
			cache.isCleared = true;
		}
		const uint32_t slot = static_cast<uint32_t>((cellIdx * 0x9E3779B97F4A7C15ull) >> 56);
		if (cache.cellIdx_BySlot[slot] == cellIdx) { return cache.owner_BySlot[slot]; }

		const int owner = SfcOwnerOfKey(cells, SfcHilbertKey(cellX, cellY, cellZ, grid.keyBits));
		cache.cellIdx_BySlot[slot] = cellIdx;
		cache.owner_BySlot[slot] = owner;
		return owner;
	}

	inline int SfcOwnerRank(const SfcHilbertCells& cells, const glm::vec3& position, SfcCellOwnerCache& cache)
	{
		const SfcHilbertGrid& grid = cells.grid;
		if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z)) { return -1; }

		return SfcCellOwnerRank(cells,
			SfcCellCoordinate(position.x, grid.origin.x, grid.cellLengthInv, grid.N_cells_ByAxis[0]),
			SfcCellCoordinate(position.y, grid.origin.y, grid.cellLengthInv, grid.N_cells_ByAxis[1]),
			SfcCellCoordinate(position.z, grid.origin.z, grid.cellLengthInv, grid.N_cells_ByAxis[2]),
			cache);
	}

	// cell range on every axis touched by the box of half width radius around the position
	inline void SfcBoxCells(
		const SfcHilbertGrid& grid,
		const glm::vec3& position,
		const float radius,
		std::array<uint32_t, 3>& lowerCells,
		std::array<uint32_t, 3>& upperCells)
	{
		for (int axis = 0; axis < 3; axis++)
		{
			lowerCells[axis] = SfcCellCoordinate(position[axis] - radius,
				grid.origin[axis], grid.cellLengthInv, grid.N_cells_ByAxis[axis]);
			upperCells[axis] = SfcCellCoordinate(position[axis] + radius,
				grid.origin[axis], grid.cellLengthInv, grid.N_cells_ByAxis[axis]);
		}
	}

	// ranks other than the owner with a cell touched by the box of half width storedHaloRadius around the position,
	// flagged when the box of half width singleHaloRadius touches one of their cells too
	// (at most SFC_HILBERT_MAX_NEAR_RANKS ranks)
	inline uint32_t SfcNearRanks(
		const SfcHilbertCells& cells,
		const glm::vec3& position,
		const int ownerRank,
		const float singleHaloRadius,
		SfcCellOwnerCache& cache,
		std::array<int, SFC_HILBERT_MAX_NEAR_RANKS>& nearRanks,
		std::array<bool, SFC_HILBERT_MAX_NEAR_RANKS>& isSingleNear)
	{
		std::array<uint32_t, 3> lower{};
		std::array<uint32_t, 3> upper{};
		std::array<uint32_t, 3> singleLower{};
		std::array<uint32_t, 3> singleUpper{};
		SfcBoxCells(cells.grid, position, cells.grid.storedHaloRadius, lower, upper);
		SfcBoxCells(cells.grid, position, singleHaloRadius, singleLower, singleUpper);

		uint32_t N_near = 0;
		for (uint32_t cellX = lower[0]; cellX <= upper[0]; cellX++)
		{
			for (uint32_t cellY = lower[1]; cellY <= upper[1]; cellY++)
			{
				for (uint32_t cellZ = lower[2]; cellZ <= upper[2]; cellZ++)
				{
					const int rank = SfcCellOwnerRank(cells, cellX, cellY, cellZ, cache);
					if (rank == ownerRank) { continue; }

					const bool isSingle =
						cellX >= singleLower[0] && cellX <= singleUpper[0] &&
						cellY >= singleLower[1] && cellY <= singleUpper[1] &&
						cellZ >= singleLower[2] && cellZ <= singleUpper[2];
					uint32_t nearIdx = 0;
					while (nearIdx != N_near && nearRanks[nearIdx] != rank) { nearIdx++; }
					if (nearIdx == N_near)
					{
						nearRanks[N_near] = rank;
						isSingleNear[N_near] = isSingle;
						N_near++;
					}
					else
					{
						isSingleNear[nearIdx] = isSingleNear[nearIdx] || isSingle;
					}
				}
			}
		}
		return N_near;
	}

	// whether the box of half width radius around the position touches a cell of the rank
	inline bool SfcTouchesRank(
		const SfcHilbertCells& cells,
		const glm::vec3& position,
		const float radius,
		const int rank,
		SfcCellOwnerCache& cache)
	{
		std::array<uint32_t, 3> lower{};
		std::array<uint32_t, 3> upper{};
		SfcBoxCells(cells.grid, position, radius, lower, upper);
		for (uint32_t cellX = lower[0]; cellX <= upper[0]; cellX++)
		{
			for (uint32_t cellY = lower[1]; cellY <= upper[1]; cellY++)
			{
				for (uint32_t cellZ = lower[2]; cellZ <= upper[2]; cellZ++)
				{
					if (SfcCellOwnerRank(cells, cellX, cellY, cellZ, cache) == rank) { return true; }
				}
			}
		}
		return false;
	}

	// whether the key range of the rank reaches into the aligned cube of 2^level cells per axis that holds the cell
	inline bool SfcRankOwnsKeyInCube(
		const SfcHilbertCells& cells,
		const uint32_t cellX, const uint32_t cellY, const uint32_t cellZ,
		const uint32_t level,
		const int rank)
	{
		const uint64_t cubeBegin = SfcHilbertKey(cellX, cellY, cellZ, cells.grid.keyBits) >> (3 * level) << (3 * level);
		const uint64_t cubeEnd = cubeBegin + (uint64_t{ 1 } << (3 * level));
		const uint64_t rankBegin = cells.firstKey_ByRank[rank];
		const uint64_t rankEnd = rank + 1 < cells.N_ranks
			? cells.firstKey_ByRank[rank + 1]
			: uint64_t{ 1 } << (3 * cells.grid.keyBits);
		return rankBegin < cubeEnd && cubeBegin < rankEnd;
	}

	// positions whose box of half width radius touches a cell of the rank, like SfcTouchesRank
	// (for a radius of at most a few cells, positions far from the rank are rejected by aligned cubes of cells,
	// remembered per cube, called from one thread)
	class SfcRegionFilter
	{
	public:

		SfcRegionFilter(const SfcHilbertCells& cells, const int rank, const float radius)
			: cells_(&cells),
			rank_(rank),
			radius_(radius),
			cubeLevel_(std::min(MAX_CUBE_LEVEL, cells.grid.keyBits)),
			cubeIdx_BySlot_(N_SLOTS, ~0ull),
			isNear_BySlot_(N_SLOTS, 0)
		{
		}

		bool Contains(const glm::vec3& position)
		{
			const SfcHilbertGrid& grid = cells_->grid;
			const uint32_t cubeX = SfcCellCoordinate(position.x,
				grid.origin.x, grid.cellLengthInv, grid.N_cells_ByAxis[0]) >> cubeLevel_;
			const uint32_t cubeY = SfcCellCoordinate(position.y,
				grid.origin.y, grid.cellLengthInv, grid.N_cells_ByAxis[1]) >> cubeLevel_;
			const uint32_t cubeZ = SfcCellCoordinate(position.z,
				grid.origin.z, grid.cellLengthInv, grid.N_cells_ByAxis[2]) >> cubeLevel_;
			const uint64_t cubeIdx = (static_cast<uint64_t>(cubeX) << 42) | (static_cast<uint64_t>(cubeY) << 21) | cubeZ;
			const uint32_t slot = static_cast<uint32_t>((cubeIdx * 0x9E3779B97F4A7C15ull) >> (64 - SLOT_BITS));
			if (cubeIdx_BySlot_[slot] != cubeIdx)
			{
				// the box stays inside the 27 cubes around the cube of the position
				const int64_t N_cubes = int64_t{ 1 } << (grid.keyBits - cubeLevel_);
				bool isNear = false;
				for (int64_t x = static_cast<int64_t>(cubeX) - 1; x <= static_cast<int64_t>(cubeX) + 1; x++)
				{
					for (int64_t y = static_cast<int64_t>(cubeY) - 1; y <= static_cast<int64_t>(cubeY) + 1; y++)
					{
						for (int64_t z = static_cast<int64_t>(cubeZ) - 1; z <= static_cast<int64_t>(cubeZ) + 1; z++)
						{
							if (x < 0 || y < 0 || z < 0 || x >= N_cubes || y >= N_cubes || z >= N_cubes) { continue; }
							isNear = isNear || SfcRankOwnsKeyInCube(*cells_,
								static_cast<uint32_t>(x) << cubeLevel_,
								static_cast<uint32_t>(y) << cubeLevel_,
								static_cast<uint32_t>(z) << cubeLevel_,
								cubeLevel_, rank_);
						}
					}
				}
				cubeIdx_BySlot_[slot] = cubeIdx;
				isNear_BySlot_[slot] = isNear ? 1 : 0;
			}
			return isNear_BySlot_[slot] != 0 && SfcTouchesRank(*cells_, position, radius_, rank_, cache_);
		}

	private:

		// cubes of 8 cells per axis, in a direct-mapped table like SfcCellOwnerCache
		static constexpr uint32_t MAX_CUBE_LEVEL = 3;
		static constexpr uint32_t SLOT_BITS = 12;
		static constexpr uint32_t N_SLOTS = 1u << SLOT_BITS;

		const SfcHilbertCells* cells_;
		int rank_;
		float radius_;
		uint32_t cubeLevel_;
		std::vector<uint64_t> cubeIdx_BySlot_;
		std::vector<uint8_t> isNear_BySlot_;
		SfcCellOwnerCache cache_;
	};

} // namespace Dist
