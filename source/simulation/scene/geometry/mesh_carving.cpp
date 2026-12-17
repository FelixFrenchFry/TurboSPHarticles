// mesh_carving.cpp

// external
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/vec2.hpp>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>
#include <utility>
#include <vector>

// internal
#include "mesh_carving.h"



namespace
{
	using Scene::CarvedRange;

	// edge function of (a, b) at p, with a sign that decides zeros as if p moved by (eps, eps^2)
	struct EdgeValue
	{
		double value;
		int sign;
	};

	// evaluates the edge from its lexicographically lower endpoint in either direction
	EdgeValue Edge(const glm::dvec2& a, const glm::dvec2& b, const glm::dvec2& p)
	{
		const bool flip = (b.x < a.x) || (b.x == a.x && b.y < a.y);
		const glm::dvec2& lo = flip ? b : a;
		const glm::dvec2& hi = flip ? a : b;

		const double value = (hi.x - lo.x) * (p.y - lo.y) - (hi.y - lo.y) * (p.x - lo.x);
		int sign = (value > 0.0) ? 1 : ((value < 0.0) ? -1 : 0);
		if (sign == 0)
		{
			sign = (hi.y != lo.y) ? (hi.y < lo.y ? 1 : -1) : (hi.x > lo.x ? 1 : 0);
		}

		return flip ? EdgeValue{ -value, -sign } : EdgeValue{ value, sign };
	}

	// squared point to triangle distance (closest feature regions, "Real-Time Collision Detection" Ericson 2005)
	double DistanceSqu(const glm::dvec3& p, const glm::dvec3& a, const glm::dvec3& b, const glm::dvec3& c)
	{
		const auto LengthSqu = [](const glm::dvec3& d) { return glm::dot(d, d); };

		const glm::dvec3 ab = b - a;
		const glm::dvec3 ac = c - a;
		const glm::dvec3 ap = p - a;
		const double d1 = glm::dot(ab, ap);
		const double d2 = glm::dot(ac, ap);
		if (d1 <= 0.0 && d2 <= 0.0) { return LengthSqu(ap); }

		const glm::dvec3 bp = p - b;
		const double d3 = glm::dot(ab, bp);
		const double d4 = glm::dot(ac, bp);
		if (d3 >= 0.0 && d4 <= d3) { return LengthSqu(bp); }

		const double vc = d1 * d4 - d3 * d2;
		if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
		{
			return LengthSqu(p - (a + ab * (d1 / (d1 - d3))));
		}

		const glm::dvec3 cp = p - c;
		const double d5 = glm::dot(ab, cp);
		const double d6 = glm::dot(ac, cp);
		if (d6 >= 0.0 && d5 <= d6) { return LengthSqu(cp); }

		const double vb = d5 * d2 - d1 * d6;
		if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
		{
			return LengthSqu(p - (a + ac * (d2 / (d2 - d6))));
		}

		const double va = d3 * d6 - d5 * d4;
		if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0)
		{
			return LengthSqu(p - (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))));
		}

		const double sum = va + vb + vc;
		if (!(sum > 0.0))
		{
			return std::min({ LengthSqu(ap), LengthSqu(bp), LengthSqu(cp) });
		}
		return LengthSqu(p - (a + ab * (vb / sum) + ac * (vc / sum)));
	}

	// inclusive index range of the sites within [lo, hi], clamped to [0, count)
	std::pair<int64_t, int64_t> IndexRange(const double lo, const double hi, const uint32_t count)
	{
		const double first = std::max(0.0, std::ceil(lo));
		const double last = std::min(static_cast<double>(count) - 1.0, std::floor(hi));
		if (!(first <= last)) { return { 0, -1 }; }
		return { static_cast<int64_t>(first), static_cast<int64_t>(last) };
	}

	// signed surface crossing of a lattice row at u
	struct Crossing
	{
		uint64_t row;
		double u;
		int sign;
	};

	// sorts the ranges, then merges overlapping or touching ranges of the same row
	void SortAndMerge(std::vector<CarvedRange>& carved)
	{
		tbb::parallel_sort(carved.begin(), carved.end(), [](const CarvedRange& a, const CarvedRange& b)
			{
				return a.row < b.row || (a.row == b.row && a.begin < b.begin);
			});

		size_t N_kept = 0;
		for (size_t i = 0; i < carved.size(); i++)
		{
			const CarvedRange range = carved[i];
			if (N_kept > 0 && carved[N_kept - 1].row == range.row && range.begin <= carved[N_kept - 1].end)
			{
				carved[N_kept - 1].end = std::max(carved[N_kept - 1].end, range.end);
				continue;
			}
			carved[N_kept++] = range;
		}
		carved.resize(N_kept);
	}

} // namespace anonymous

namespace Scene
{
	LatticeCarving::Cursor LatticeCarving::RowCursor(const uint64_t row) const
	{
		Cursor cursor;
		if (rows.empty()) { return cursor; }

		const size_t i = static_cast<size_t>(std::lower_bound(rows.begin(), rows.end(), row) - rows.begin());
		cursor.removedBefore = removedBefore[i];
		if (i < rows.size() && rows[i] == row)
		{
			cursor.next = ranges.data() + rangeBegin[i];
			cursor.end = ranges.data() + rangeBegin[i + 1];
		}
		return cursor;
	}

	void CarveLattice(const FluidLattice& lattice, const TriangleSurfaceMesh& mesh, const float clearance,
					  std::vector<CarvedRange>& carved)
	{
		const uint32_t N_u = lattice.counts[0];
		const uint32_t N_v = lattice.counts[1];
		const uint32_t N_w = lattice.counts[2];
		if (N_u == 0 || N_v == 0 || N_w == 0 || mesh.triangles.empty()) { return; }
		if (!std::isfinite(clearance) || clearance <= 0.0f || !(lattice.step > 0.0f))
		{
			throw std::runtime_error("Lattice carving needs a clearance > 0 and a lattice step > 0.");
		}

		// vertices in lattice index coordinates, where site (iu, jv, kw) lies at (iu, jv, kw)
		std::vector<glm::dvec3> vertices(mesh.vertices.size());
		for (size_t i = 0; i < mesh.vertices.size(); i++)
		{
			const glm::dvec3 fromOrigin = glm::dvec3(mesh.vertices[i]) - glm::dvec3(lattice.origin);
			for (glm::length_t axis = 0; axis < 3; axis++)
			{
				const double coord = glm::dot(fromOrigin, glm::dvec3(lattice.axes[axis]));
				vertices[i][axis] = (coord - lattice.offsets[axis]) / lattice.step;
			}
		}
		const double latticeClearance = static_cast<double>(clearance) / lattice.step;
		const double latticeClearanceSqu = latticeClearance * latticeClearance;

		struct Local
		{
			std::vector<Crossing> crossings;
			std::vector<CarvedRange> ranges;
		};
		tbb::enumerable_thread_specific<Local> locals;

		tbb::parallel_for(
			tbb::blocked_range<size_t>(0, mesh.triangles.size()),
			[&](const tbb::blocked_range<size_t>& r)
			{
				Local& local = locals.local();
				for (size_t triangleIdx = r.begin(); triangleIdx != r.end(); triangleIdx++)
				{
					const glm::dvec3& a = vertices[mesh.triangles[triangleIdx].x];
					const glm::dvec3& b = vertices[mesh.triangles[triangleIdx].y];
					const glm::dvec3& c = vertices[mesh.triangles[triangleIdx].z];
					const glm::dvec3 lo = glm::min(glm::min(a, b), c);
					const glm::dvec3 hi = glm::max(glm::max(a, b), c);

					// signed crossings of the rows through the triangle
					const auto [jv0, jv1] = IndexRange(lo.y, hi.y, N_v);
					const auto [kw0, kw1] = IndexRange(lo.z, hi.z, N_w);
					for (int64_t kw = kw0; kw <= kw1; kw++)
					{
						for (int64_t jv = jv0; jv <= jv1; jv++)
						{
							const glm::dvec2 p(static_cast<double>(jv), static_cast<double>(kw));
							const EdgeValue ea = Edge({ b.y, b.z }, { c.y, c.z }, p);
							const EdgeValue eb = Edge({ c.y, c.z }, { a.y, a.z }, p);
							const EdgeValue ec = Edge({ a.y, a.z }, { b.y, b.z }, p);
							if (ea.sign == 0 || ea.sign != eb.sign || ea.sign != ec.sign) { continue; }

							const double sum = ea.value + eb.value + ec.value;
							const double u = (sum != 0.0)
								? (ea.value * a.x + eb.value * b.x + ec.value * c.x) / sum
								: (a.x + b.x + c.x) / 3.0;
							const uint64_t row = static_cast<uint64_t>(kw) * N_v + static_cast<uint64_t>(jv);
							local.crossings.push_back({ row, u, ea.sign });
						}
					}

					// sites closer than the clearance, searched within the slab around the triangle plane
					glm::dvec3 normal = glm::cross(b - a, c - a);
					const double normalLength = glm::length(normal);
					if (normalLength > 0.0) { normal /= normalLength; }

					const auto [cjv0, cjv1] = IndexRange(lo.y - latticeClearance, hi.y + latticeClearance, N_v);
					const auto [ckw0, ckw1] = IndexRange(lo.z - latticeClearance, hi.z + latticeClearance, N_w);
					for (int64_t kw = ckw0; kw <= ckw1; kw++)
					{
						for (int64_t jv = cjv0; jv <= cjv1; jv++)
						{
							double uLo = lo.x - latticeClearance;
							double uHi = hi.x + latticeClearance;
							if (normalLength > 0.0)
							{
								const double planeU = glm::dot(normal, a)
									- normal.y * static_cast<double>(jv) - normal.z * static_cast<double>(kw);
								if (std::abs(normal.x) > 1e-12)
								{
									const double halfWidth = latticeClearance / std::abs(normal.x);
									uLo = std::max(uLo, planeU / normal.x - halfWidth);
									uHi = std::min(uHi, planeU / normal.x + halfWidth);
								}
								else if (std::abs(planeU) >= latticeClearance) { continue; }
							}

							const uint64_t row = static_cast<uint64_t>(kw) * N_v + static_cast<uint64_t>(jv);
							const auto [iu0, iu1] = IndexRange(uLo, uHi, N_u);
							int64_t runBegin = -1;
							for (int64_t iu = iu0; iu <= iu1; iu++)
							{
								const glm::dvec3 site(
									static_cast<double>(iu), static_cast<double>(jv), static_cast<double>(kw));
								const bool isNear = DistanceSqu(site, a, b, c) < latticeClearanceSqu;
								if (isNear && runBegin < 0) { runBegin = iu; }
								if (!isNear && runBegin >= 0)
								{
									local.ranges.push_back(
										{ row, static_cast<uint32_t>(runBegin), static_cast<uint32_t>(iu) });
									runBegin = -1;
								}
							}
							if (runBegin >= 0)
							{
								local.ranges.push_back(
									{ row, static_cast<uint32_t>(runBegin), static_cast<uint32_t>(iu1 + 1) });
							}
						}
					}
				}
			},
			tbb::auto_partitioner{}
		);

		std::vector<Crossing> crossings;
		std::vector<CarvedRange> ranges;
		for (Local& local : locals)
		{
			SortAndMerge(local.ranges);
			crossings.insert(crossings.end(), local.crossings.begin(), local.crossings.end());
			ranges.insert(ranges.end(), local.ranges.begin(), local.ranges.end());
		}

		// sites between crossings with a nonzero winding number lie inside
		tbb::parallel_sort(crossings.begin(), crossings.end(), [](const Crossing& a, const Crossing& b)
			{
				return a.row < b.row || (a.row == b.row && (a.u < b.u || (a.u == b.u && a.sign < b.sign)));
			});
		for (size_t i = 0; i < crossings.size();)
		{
			const uint64_t row = crossings[i].row;
			int winding = 0;
			double insideBegin = 0.0;
			for (; i < crossings.size() && crossings[i].row == row; i++)
			{
				const int before = winding;
				winding += crossings[i].sign;
				if (before == 0 && winding != 0) { insideBegin = crossings[i].u; }
				if (before != 0 && winding == 0)
				{
					const double first = std::max(0.0, std::ceil(insideBegin));
					const double last = std::min(static_cast<double>(N_u), std::ceil(crossings[i].u));
					if (first < last)
					{
						ranges.push_back({ row, static_cast<uint32_t>(first), static_cast<uint32_t>(last) });
					}
				}
			}
			if (winding != 0)
			{
				throw std::runtime_error(
					"A carving mesh crosses a fluid lattice row an unpaired number of times, carving meshes must be closed.");
			}
		}

		SortAndMerge(ranges);
		carved.insert(carved.end(), ranges.begin(), ranges.end());
	}

	LatticeCarving MergeLatticeCarving(std::vector<CarvedRange> carved)
	{
		SortAndMerge(carved);

		LatticeCarving carving;
		uint64_t N_removed = 0;
		for (size_t i = 0; i < carved.size(); i++)
		{
			if (i == 0 || carved[i].row != carved[i - 1].row)
			{
				carving.rows.push_back(carved[i].row);
				carving.rangeBegin.push_back(carving.ranges.size());
				carving.removedBefore.push_back(N_removed);
			}
			carving.ranges.emplace_back(carved[i].begin, carved[i].end);
			N_removed += carved[i].end - carved[i].begin;
		}
		carving.rangeBegin.push_back(carving.ranges.size());
		carving.removedBefore.push_back(N_removed);

		return carving;
	}

} // namespace Scene
