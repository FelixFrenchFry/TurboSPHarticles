// mesh_carving.h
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
	// fluid lattice of a box, site (iu, jv, kw) lies at origin plus axes[d] * (offsets[d] + index[d] * step)
	struct FluidLattice
	{
		glm::vec3 origin{ 0.0f };
		std::array<glm::vec3, 3> axes{};
		std::array<float, 3> offsets{};
		float step = 0.0f;
		std::array<uint32_t, 3> counts{};
	};

	// removed lattice sites as a half-open index range along u within row kw * N_v + jv
	struct CarvedRange
	{
		uint64_t row;
		uint32_t begin;
		uint32_t end;
	};

	// removed lattice sites of the rows holding any, rows ascending, ranges per row sorted without overlap
	struct LatticeCarving
	{
		using Range = std::pair<uint32_t, uint32_t>;

		std::vector<uint64_t> rows;
		std::vector<uint64_t> rangeBegin; // first range of each listed row, plus the range count
		std::vector<Range> ranges;
		std::vector<uint64_t> removedBefore; // removed sites of the listed rows before each, plus the total

		uint64_t RemovedCount() const { return removedBefore.empty() ? 0 : removedBefore.back(); }

		// walks the removed ranges of one row in ascending u, counting the removed sites before each site
		struct Cursor
		{
			uint64_t removedBefore = 0;
			const Range* next = nullptr;
			const Range* end = nullptr;

			// advances past the ranges below site iu, false if the site is removed
			bool Keep(const uint32_t iu)
			{
				while (next != end && next->second <= iu)
				{
					removedBefore += next->second - next->first;
					next++;
				}
				return next == end || iu < next->first;
			}
		};

		Cursor RowCursor(uint64_t row) const;
	};

	// appends the sites inside a closed world-space mesh or closer than the clearance to it
	// (throws if a lattice row crosses the mesh surface an unpaired number of times)
	void CarveLattice(const FluidLattice& lattice, const TriangleSurfaceMesh& mesh, float clearance,
					  std::vector<CarvedRange>& carved);

	// merges carved ranges of any order or overlap into a lattice carving
	LatticeCarving MergeLatticeCarving(std::vector<CarvedRange> carved);

} // namespace Scene
