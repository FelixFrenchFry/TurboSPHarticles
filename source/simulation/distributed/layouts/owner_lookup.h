// owner_lookup.h
#pragma once

// external
#include <cstdint>

// internal
#include "source/base/host_device.h"



// owner lookups of the box layouts over plain arrays, shared by the layouts with the device kernels
namespace Dist
{
	TSP_HOST_DEVICE inline float AxisCoordinate(const float x, const float y, const float z, const int axis)
	{
		return axis == 0 ? x : axis == 1 ? y : z;
	}

	TSP_HOST_DEVICE inline int ClampIdx(const int idx, const int minIdx, const int maxIdx)
	{
		return idx < minIdx ? minIdx : idx > maxIdx ? maxIdx : idx;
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
		return ClampIdx(ownerRank, 0, N_ranks - 1);
	}

	// section of one row of column walls
	TSP_HOST_DEVICE inline int ColumnSectionAtSplitPositions(
		const float* splitPositions,
		const uint64_t rowBegin,
		const int N_sections,
		const float coordinate)
	{
		// shared faces go to the higher section
		const int section = UpperBoundIdx(splitPositions + rowBegin, N_sections + 1, coordinate) - 1;

		// positions outside the global domain fall into the nearest section
		return ClampIdx(section, 0, N_sections - 1);
	}

	// owner of a column layout from its X walls, then the Z walls of every X section
	TSP_HOST_DEVICE inline int ColumnOwnerRank(
		const float* xSplitPositions,
		const float* zSplitPositions,
		const int N_sectionsX,
		const int N_sectionsZ,
		const float x, const float z)
	{
		// only the X and Z axes decide ownership, so they are the coordinates that have to be usable
		if (!Base::IsFinite(x) || !Base::IsFinite(z)) { return -1; }

		// the Z walls depend on the X section, while the Y axis is never split
		const int sectionX = ColumnSectionAtSplitPositions(xSplitPositions, 0, N_sectionsX, x);
		const int sectionZ = ColumnSectionAtSplitPositions(
			zSplitPositions,
			static_cast<uint64_t>(sectionX) * (static_cast<uint64_t>(N_sectionsZ) + 1),
			N_sectionsZ,
			z);

		return sectionX * N_sectionsZ + sectionZ;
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

} // namespace Dist
