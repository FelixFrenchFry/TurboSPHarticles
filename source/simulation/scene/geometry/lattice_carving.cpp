// lattice_carving.cpp

// external
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/geometric.hpp>
#include <glm/vec3.hpp>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

// internal
#include "lattice_carving.h"



namespace
{
	using Interval = Scene::LatticeCarving::Interval;

	// signed doubled area spanned by an edge with a row point in the jv-kw plane
	struct EdgeTest
	{
		double value = 0.0;
		int side = 0; // sign of value, exact zeros decided as if the point moved by (eps, eps^2)
	};

	// side of the row point relative to an edge, computed from its lower endpoint in either direction
	EdgeTest TestEdge(const glm::dvec3& p0, const glm::dvec3& p1, const double jv, const double kw)
	{
		const bool isSwapped = std::tie(p1.y, p1.z) < std::tie(p0.y, p0.z);
		const glm::dvec3& lo = isSwapped ? p1 : p0;
		const glm::dvec3& hi = isSwapped ? p0 : p1;
		const double dy = hi.y - lo.y;
		const double dz = hi.z - lo.z;

		EdgeTest test;
		test.value = dy * (kw - lo.z) - dz * (jv - lo.y);
		test.side = (test.value > 0.0) - (test.value < 0.0);
		if (test.side == 0)
		{
			test.side = (dz != 0.0) ? ((dz > 0.0) ? -1 : 1) : ((dy > 0.0) - (dy < 0.0));
		}

		if (isSwapped)
		{
			test.value = -test.value;
			test.side = -test.side;
		}
		return test;
	}

	double LengthSqu(const glm::dvec3& value)
	{
		return glm::dot(value, value);
	}

	// squared distance from a point to a non-degenerate triangle
	// (closest feature regions from "Real-Time Collision Detection" Ericson 2005)
	double DistanceSquToTriangle(
		const glm::dvec3& p, const glm::dvec3& a, const glm::dvec3& b, const glm::dvec3& c)
	{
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
			return LengthSqu(ap - ab * (d1 / (d1 - d3)));
		}

		const glm::dvec3 cp = p - c;
		const double d5 = glm::dot(ab, cp);
		const double d6 = glm::dot(ac, cp);
		if (d6 >= 0.0 && d5 <= d6) { return LengthSqu(cp); }

		const double vb = d5 * d2 - d1 * d6;
		if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
		{
			return LengthSqu(ap - ac * (d2 / (d2 - d6)));
		}

		const double va = d3 * d6 - d5 * d4;
		if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0)
		{
			return LengthSqu(bp - (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
		}

		const double denomInv = 1.0 / (va + vb + vc);
		return LengthSqu(ap - ab * (vb * denomInv) - ac * (vc * denomInv));
	}

	// half-open range of lattice indices within [lo, hi], clamped to [0, count)
	Interval IndexRange(const double lo, const double hi, const uint32_t count)
	{
		const double countD = static_cast<double>(count);
		const uint32_t begin = static_cast<uint32_t>(std::clamp(std::ceil(lo), 0.0, countD));
		const uint32_t end = static_cast<uint32_t>(std::clamp(std::floor(hi) + 1.0, 0.0, countD));
		return { begin, std::max(begin, end) };
	}

} // namespace anonymous

namespace Scene
{
	LatticeCarving CarveLattice(
		const glm::vec3& origin,
		const std::array<glm::vec3, 3>& axes,
		const std::array<float, 3>& offsets,
		const float step,
		const std::array<uint32_t, 3>& counts,
		const std::vector<TriangleSurfaceMesh>& meshes,
		const float clearance)
	{
		if (meshes.empty() || counts[0] == 0 || counts[1] == 0 || counts[2] == 0) { return {}; }
		if (!std::isfinite(step) || step <= 0.0f || !std::isfinite(clearance) || clearance < 0.0f)
		{
			throw std::runtime_error("Lattice carving needs a positive step and a non-negative clearance.");
		}
		for (int axis = 0; axis < 3; axis++)
		{
			for (int otherAxis = 0; otherAxis < 3; otherAxis++)
			{
				const float expected = (axis == otherAxis) ? 1.0f : 0.0f;
				if (std::abs(glm::dot(axes[axis], axes[otherAxis]) - expected) > 1e-4f)
				{
					throw std::runtime_error("Lattice carving needs orthonormal lattice axes.");
				}
			}
		}

		// triangles in lattice index coordinates, where site (iu, jv, kw) lies at (iu, jv, kw)
		std::vector<std::array<glm::dvec3, 3>> triangles;
		for (const TriangleSurfaceMesh& mesh : meshes)
		{
			// shared vertices keep identical coordinates in all their triangles
			std::vector<glm::dvec3> indexVertices(mesh.vertices.size());
			for (size_t i = 0; i < mesh.vertices.size(); i++)
			{
				const glm::dvec3 rel = glm::dvec3(mesh.vertices[i]) - glm::dvec3(origin);
				for (int axis = 0; axis < 3; axis++)
				{
					indexVertices[i][axis] = (glm::dot(rel, glm::dvec3(axes[axis])) - offsets[axis]) / step;
				}
			}
			for (const glm::uvec3& triangle : mesh.triangles)
			{
				triangles.push_back({ indexVertices[triangle.x], indexVertices[triangle.y], indexVertices[triangle.z] });
			}
		}

		const double reach = static_cast<double>(clearance) / step;
		const double reachSqu = reach * reach;

		// rows each triangle can affect, padded by the clearance
		const auto TriangleRows = [&](const std::array<glm::dvec3, 3>& t)
			{
				const double yMin = std::min({ t[0].y, t[1].y, t[2].y });
				const double yMax = std::max({ t[0].y, t[1].y, t[2].y });
				const double zMin = std::min({ t[0].z, t[1].z, t[2].z });
				const double zMax = std::max({ t[0].z, t[1].z, t[2].z });
				return std::pair{
					IndexRange(yMin - reach, yMax + reach, counts[1]),
					IndexRange(zMin - reach, zMax + reach, counts[2]) };
			};

		// window spanning the rows of all triangles
		LatticeCarving carving;
		carving.jvBegin = counts[1];
		carving.kwBegin = counts[2];
		for (const auto& t : triangles)
		{
			const auto [jvRange, kwRange] = TriangleRows(t);
			if (jvRange.first == jvRange.second || kwRange.first == kwRange.second) { continue; }
			carving.jvBegin = std::min(carving.jvBegin, jvRange.first);
			carving.jvEnd = std::max(carving.jvEnd, jvRange.second);
			carving.kwBegin = std::min(carving.kwBegin, kwRange.first);
			carving.kwEnd = std::max(carving.kwEnd, kwRange.second);
		}
		if (carving.jvBegin >= carving.jvEnd || carving.kwBegin >= carving.kwEnd)
		{
			return {};
		}
		const size_t N_windowRowsJv = carving.jvEnd - carving.jvBegin;
		const size_t N_rows = N_windowRowsJv * (carving.kwEnd - carving.kwBegin);

		// triangles per window row, as offsets into a flat list
		std::vector<uint64_t> rowTriangleBegins(N_rows + 1, 0);
		for (const auto& t : triangles)
		{
			const auto [jvRange, kwRange] = TriangleRows(t);
			for (uint32_t kw = kwRange.first; kw < kwRange.second; kw++)
			{
				for (uint32_t jv = jvRange.first; jv < jvRange.second; jv++)
				{
					rowTriangleBegins[(kw - carving.kwBegin) * N_windowRowsJv + (jv - carving.jvBegin) + 1]++;
				}
			}
		}
		for (size_t row = 0; row < N_rows; row++)
		{
			rowTriangleBegins[row + 1] += rowTriangleBegins[row];
		}
		std::vector<uint32_t> rowTriangles(rowTriangleBegins.back());
		std::vector<uint64_t> rowTriangleEnds(rowTriangleBegins.begin(), rowTriangleBegins.end() - 1);
		for (uint32_t triangleIdx = 0; triangleIdx < triangles.size(); triangleIdx++)
		{
			const auto [jvRange, kwRange] = TriangleRows(triangles[triangleIdx]);
			for (uint32_t kw = kwRange.first; kw < kwRange.second; kw++)
			{
				for (uint32_t jv = jvRange.first; jv < jvRange.second; jv++)
				{
					rowTriangles[rowTriangleEnds[(kw - carving.kwBegin) * N_windowRowsJv + (jv - carving.jvBegin)]++] = triangleIdx;
				}
			}
		}

		// removed intervals of each window row
		carving.rowIntervals.resize(N_rows);
		carving.removedPrefix.assign(N_rows + 1, 0);
		tbb::parallel_for(
			tbb::blocked_range<size_t>(0, N_rows),
			[&](const tbb::blocked_range<size_t>& r)
			{
				std::vector<std::pair<double, int>> crossings;
				std::vector<Interval> intervals;

				for (size_t row = r.begin(); row != r.end(); row++)
				{
					const double jv = static_cast<double>(carving.jvBegin + row % N_windowRowsJv);
					const double kw = static_cast<double>(carving.kwBegin + row / N_windowRowsJv);
					crossings.clear();
					intervals.clear();

					for (uint64_t i = rowTriangleBegins[row]; i < rowTriangleBegins[row + 1]; i++)
					{
						const auto& [a, b, c] = triangles[rowTriangles[i]];

						// signed surface crossing of the row line
						const EdgeTest testA = TestEdge(b, c, jv, kw);
						const EdgeTest testB = TestEdge(c, a, jv, kw);
						const EdgeTest testC = TestEdge(a, b, jv, kw);
						const double weightSum = testA.value + testB.value + testC.value;
						if (testA.side != 0 && testA.side == testB.side && testA.side == testC.side && weightSum != 0.0)
						{
							const double iu = (testA.value * a.x + testB.value * b.x + testC.value * c.x) / weightSum;
							crossings.emplace_back(iu, testA.side);
						}

						// sites closer than the clearance, searched within the slab around the triangle plane
						const glm::dvec3 normal = glm::cross(b - a, c - a);
						const double normalLen = glm::length(normal);
						if (reach <= 0.0 || normalLen <= 0.0) { continue; }

						double iuLo = std::min({ a.x, b.x, c.x }) - reach;
						double iuHi = std::max({ a.x, b.x, c.x }) + reach;
						const double planeOffset = normal.y * (jv - a.y) + normal.z * (kw - a.z);
						if (normal.x != 0.0)
						{
							const double iu0 = a.x + (-reach * normalLen - planeOffset) / normal.x;
							const double iu1 = a.x + (reach * normalLen - planeOffset) / normal.x;
							iuLo = std::max(iuLo, std::min(iu0, iu1));
							iuHi = std::min(iuHi, std::max(iu0, iu1));
						}
						else if (std::abs(planeOffset) > reach * normalLen) { continue; }

						const Interval candidates = IndexRange(iuLo, iuHi, counts[0]);
						for (uint32_t iu = candidates.first; iu < candidates.second; iu++)
						{
							if (DistanceSquToTriangle(glm::dvec3(static_cast<double>(iu), jv, kw), a, b, c) < reachSqu)
							{
								intervals.emplace_back(iu, iu + 1);
							}
						}
					}

					// sites between crossings with a nonzero winding number lie inside
					std::sort(crossings.begin(), crossings.end());
					int winding = 0;
					double insideBegin = 0.0;
					for (const auto& [iu, side] : crossings)
					{
						const int windingPrev = winding;
						winding += side;
						if (windingPrev == 0 && winding != 0) { insideBegin = iu; }
						else if (windingPrev != 0 && winding == 0)
						{
							const Interval inside = IndexRange(insideBegin, iu, counts[0]);
							if (inside.first < inside.second) { intervals.push_back(inside); }
						}
					}
					if (winding != 0)
					{
						throw std::runtime_error(
							"Lattice carving found unpaired mesh surface crossings, carved meshes must be closed.");
					}

					// merge into sorted, disjoint intervals
					std::sort(intervals.begin(), intervals.end());
					std::vector<Interval>& merged = carving.rowIntervals[row];
					for (const Interval& interval : intervals)
					{
						if (!merged.empty() && interval.first <= merged.back().second)
						{
							merged.back().second = std::max(merged.back().second, interval.second);
						}
						else { merged.push_back(interval); }
					}

					uint64_t N_removed = 0;
					for (const Interval& interval : merged) { N_removed += interval.second - interval.first; }
					carving.removedPrefix[row + 1] = N_removed;
				}
			},
			tbb::auto_partitioner{}
		);

		for (size_t row = 0; row < N_rows; row++)
		{
			carving.removedPrefix[row + 1] += carving.removedPrefix[row];
		}
		if (carving.RemovedCount() == 0) { return {}; }
		return carving;
	}

	uint64_t LatticeCarving::RemovedCountBeforeRow(const uint32_t jv, const uint32_t kw) const
	{
		if (removedPrefix.empty() || kw < kwBegin) { return 0; }
		if (kw >= kwEnd) { return removedPrefix.back(); }

		const size_t N_windowRowsJv = jvEnd - jvBegin;
		const size_t rowsBefore = (kw - kwBegin) * N_windowRowsJv + (std::clamp(jv, jvBegin, jvEnd) - jvBegin);
		return removedPrefix[rowsBefore];
	}

	const std::vector<LatticeCarving::Interval>& LatticeCarving::RemovedIntervals(
		const uint32_t jv, const uint32_t kw) const
	{
		static const std::vector<Interval> noIntervals;
		if (rowIntervals.empty() ||
			jv < jvBegin || jv >= jvEnd ||
			kw < kwBegin || kw >= kwEnd)
		{
			return noIntervals;
		}

		const size_t N_windowRowsJv = jvEnd - jvBegin;
		return rowIntervals[(kw - kwBegin) * N_windowRowsJv + (jv - jvBegin)];
	}

} // namespace Scene
