// domain_decomp_host_device.h
#pragma once

// external
#include <cstdint>

// internal
#include "source/base/host_device.h"



// owner lookups, SFC key math, repartition profile bins over plain values, shared by the host decomp code with the device kernels
namespace Dist
{
	TSP_HOST_DEVICE inline float AxisCoordinate(const float x, const float y, const float z, const int axis)
	{
		return axis == 0 ? x : axis == 1 ? y : z;
	}

	// index of the first value greater than the given one, like std::upper_bound
	template <typename T>
	TSP_HOST_DEVICE inline int UpperBoundIdx(const T* values, const int N_values, const T value)
	{
		int first = 0;
		int count = N_values;
		while (count > 0)
		{
			const int step = count / 2;
			if (!(value < values[first + step]))
			{
				first += step + 1;
				count -= step + 1;
			}
			else
			{
				count = step;
			}
		}
		return first;
	}

	// owner of a slab layout from its walls along the split axis
	TSP_HOST_DEVICE inline int SlabOwnerRank(
		const float* splitPositions,
		const int N_splitPositions,
		const float splitCoordinate)
	{
		const int N_ranks = N_splitPositions - 1;
		if (N_ranks <= 0) { return -1; }

		// only the split axis decides ownership, so it is the one coordinate that has to be usable
		if (!Base::IsFinite(splitCoordinate)) { return -1; }

		// split positions tile the split axis, so shared faces go to the higher rank
		const int ownerRank = UpperBoundIdx(splitPositions, N_splitPositions, splitCoordinate) - 1;

		// particles that left the global domain stay owned by the nearest slab
		return Base::Clamp(ownerRank, 0, N_ranks - 1);
	}

	// owner of an ORB layout from its bisection tree, root first
	template <typename OrbNode>
	TSP_HOST_DEVICE inline int OrbOwnerRank(const OrbNode* nodes, const float x, const float y, const float z)
	{
		// shared faces belong to the upper child
		int nodeIdx = 0;
		while (nodes[nodeIdx].lowerNode >= 0)
		{
			const OrbNode& node = nodes[nodeIdx];

			const float splitCoordinate = AxisCoordinate(x, y, z, node.splitAxis);
			if (!Base::IsFinite(splitCoordinate)) { return -1; }

			nodeIdx = splitCoordinate < node.splitPosition ? node.lowerNode : node.upperNode;
		}

		// positions outside the global domain end in the nearest leaf
		return nodes[nodeIdx].rankBegin;
	}

	// node of an ORB tree level holding the position, -1 when it ends in a leaf above the level
	template <typename OrbNode>
	TSP_HOST_DEVICE inline int OrbLevelNodeAtPosition(
		const OrbNode* nodes,
		const uint8_t* depth_ByNode,
		const uint32_t level,
		const float x, const float y, const float z)
	{
		int nodeIdx = 0;
		while (depth_ByNode[nodeIdx] < level)
		{
			const OrbNode& node = nodes[nodeIdx];
			if (node.lowerNode < 0) { return -1; }

			nodeIdx = AxisCoordinate(x, y, z, node.splitAxis) < node.splitPosition ? node.lowerNode : node.upperNode;
		}
		return nodeIdx;
	}

	// bin of a coordinate in one axis histogram of an ORB tree level node, positions outside the node in its edge bins
	TSP_HOST_DEVICE inline uint32_t OrbLevelBinAtCoordinate(
		const float coordinate,
		const float binMin,
		const float binWidthInv,
		const uint32_t N_binsPerAxis)
	{
		const float binPosition = (coordinate - binMin) * binWidthInv;
		if (!(binPosition > 0.0f)) { return 0; }
		return binPosition < static_cast<float>(N_binsPerAxis - 1) ? static_cast<uint32_t>(binPosition) : N_binsPerAxis - 1;
	}

	// Skilling 2004, axes to the transposed Hilbert index, interleaved into one key
	TSP_HOST_DEVICE inline uint64_t SfcHilbertKey(const uint32_t cellX, const uint32_t cellY, const uint32_t cellZ, const uint32_t keyBits)
	{
		uint32_t cell_ByAxis[3] = { cellX, cellY, cellZ };
		const uint32_t topBitMask = 1u << (keyBits - 1);
		for (uint32_t bitMask = topBitMask; bitMask > 1; bitMask >>= 1)
		{
			const uint32_t lowerBitsMask = bitMask - 1;
			for (int axis = 0; axis < 3; axis++)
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
		cell_ByAxis[1] ^= cell_ByAxis[0];
		cell_ByAxis[2] ^= cell_ByAxis[1];
		uint32_t invertBits = 0;
		for (uint32_t bitMask = topBitMask; bitMask > 1; bitMask >>= 1)
		{
			if (cell_ByAxis[2] & bitMask) { invertBits ^= bitMask - 1; }
		}
		cell_ByAxis[0] ^= invertBits;
		cell_ByAxis[1] ^= invertBits;
		cell_ByAxis[2] ^= invertBits;

		uint64_t key = 0;
		for (int bit = static_cast<int>(keyBits) - 1; bit >= 0; bit--)
		{
			key = (key << 3) |
				(static_cast<uint64_t>((cell_ByAxis[0] >> bit) & 1u) << 2) |
				(static_cast<uint64_t>((cell_ByAxis[1] >> bit) & 1u) << 1) |
				static_cast<uint64_t>((cell_ByAxis[2] >> bit) & 1u);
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

	// profile bin containing the coordinate on one axis
	TSP_HOST_DEVICE inline uint32_t ProfileBinAtPosition(
		const float position,
		const float axisMin,
		const float axisExtent,
		const uint32_t binCountPerAxis)
	{
		// positions outside the global domain fall into the nearest bin
		const double normalizedCoordinate = Base::Clamp(
			static_cast<double>(position - axisMin) / static_cast<double>(axisExtent), 0.0, 1.0);

		return Base::Min(
			static_cast<uint32_t>(normalizedCoordinate * binCountPerAxis),
			binCountPerAxis - 1);
	}

	// profile bin of the cell grid containing the coordinate on one axis
	// (the block of the cell from SfcCellCoordinate)
	TSP_HOST_DEVICE inline uint32_t ProfileCellBinAtPosition(
		const float position,
		const float axisMin,
		const float cellLengthInv,
		const uint32_t N_cells,
		const uint32_t cellBlockBits)
	{
		return SfcCellCoordinate(position, axisMin, cellLengthInv, N_cells) >> cellBlockBits;
	}

	// weights of the particles of one type, a base weight plus one weight per neighbor of each type
	// (a nullptr count array adds nothing)
	struct ParticleWeightView
	{
		uint64_t weight = 0;
		uint64_t weightPerNbrF = 0;
		uint64_t weightPerNbrB = 0;
		uint64_t weightPerNbrR = 0;
		const uint16_t* nbrCountF = nullptr;
		const uint16_t* nbrCountB = nullptr;
		const uint16_t* nbrCountR = nullptr;

		TSP_HOST_DEVICE uint64_t WeightOf(const uint64_t i) const
		{
			uint64_t particleWeight = weight;
			if (nbrCountF) { particleWeight += weightPerNbrF * nbrCountF[i]; }
			if (nbrCountB) { particleWeight += weightPerNbrB * nbrCountB[i]; }
			if (nbrCountR) { particleWeight += weightPerNbrR * nbrCountR[i]; }
			return particleWeight;
		}

		TSP_HOST_DEVICE bool IsZero() const
		{
			return weight == 0 &&
				(!nbrCountF || weightPerNbrF == 0) &&
				(!nbrCountB || weightPerNbrB == 0) &&
				(!nbrCountR || weightPerNbrR == 0);
		}
	};

} // namespace Dist
