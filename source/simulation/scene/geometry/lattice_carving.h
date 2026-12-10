// lattice_carving.h
#pragma once

// external
#include <array>
#include <cstdint>
#include <glm/vec3.hpp>
#include <utility>
#include <vector>

// internal
#include "triangle_surface.h"



namespace Scene
{
	// lattice sites inside closed meshes or closer than a clearance to their surfaces
	// (site index times step plus offset along each axis from origin, rows run along axis 0, ordered by kw, then jv)
	struct LatticeCarving
	{
		using Interval = std::pair<uint32_t, uint32_t>; // half-open index range along axis 0

		// window of rows that can hold removed sites
		uint32_t jvBegin = 0;
		uint32_t jvEnd = 0;
		uint32_t kwBegin = 0;
		uint32_t kwEnd = 0;

		// sorted, disjoint removed intervals per window row, ordered by kw, then jv
		std::vector<std::vector<Interval>> rowIntervals;

		// exclusive prefix of the removed counts per window row
		std::vector<uint64_t> removedPrefix;

		uint64_t RemovedCount() const { return removedPrefix.empty() ? 0 : removedPrefix.back(); }

		// removed sites of all rows before row (jv, kw)
		uint64_t RemovedCountBeforeRow(uint32_t jv, uint32_t kw) const;

		// sorted, disjoint removed intervals of row (jv, kw)
		const std::vector<Interval>& RemovedIntervals(uint32_t jv, uint32_t kw) const;
	};

	// carves the lattice with world-space meshes, the axes must be orthonormal
	// (throws if a lattice row crosses a mesh surface an unpaired number of times)
	LatticeCarving CarveLattice(
		const glm::vec3& origin,
		const std::array<glm::vec3, 3>& axes,
		const std::array<float, 3>& offsets,
		float step,
		const std::array<uint32_t, 3>& counts,
		const std::vector<TriangleSurfaceMesh>& meshes,
		float clearance);

} // namespace Scene
