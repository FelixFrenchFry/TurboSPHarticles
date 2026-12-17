// mesh_carving.cpp

// external
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <glm/geometric.hpp>
#include <glm/mat3x3.hpp>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// internal
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/sync/state_sim.h"
#include "source/simulation/scene/builder.h"
#include "source/simulation/scene/geometry/mesh_carving.h"



namespace
{
	// particle size with exact binary lattice positions, so meshes can pass exactly through sites
	Sim::SimParams MakeParams()
	{
		Sim::SimParams params;
		params.particleSizeF = 0.5f;
		return params;
	}

	// fluid block of 24 x 20 x 16 sites at 0.25 + 0.5 * index along its axes
	Scene::OBB MakeBlock(const glm::vec3& origin = glm::vec3(0.0f), const glm::mat3& orientation = glm::mat3(1.0f))
	{
		return Scene::OBB
		{
			.origin = origin,
			.uHat = orientation[0],
			.vHat = orientation[1],
			.wHat = orientation[2],
			.uLen = 12.0f,
			.vLen = 10.0f,
			.wLen = 8.0f,
		};
	}

	// rotation by the first angle around z after the second angle around x, in radians
	glm::mat3 MakeOrientation(const float angleZ, const float angleX)
	{
		const glm::mat3 aroundZ
		{
			{ std::cos(angleZ), std::sin(angleZ), 0.0f },
			{ -std::sin(angleZ), std::cos(angleZ), 0.0f },
			{ 0.0f, 0.0f, 1.0f },
		};
		const glm::mat3 aroundX
		{
			{ 1.0f, 0.0f, 0.0f },
			{ 0.0f, std::cos(angleX), std::sin(angleX) },
			{ 0.0f, -std::sin(angleX), std::cos(angleX) },
		};
		return aroundZ * aroundX;
	}

	// closed box with consistently oriented triangles, two per face in the order -x, +x, -y, +y, -z, +z
	Scene::TriangleSurfaceMesh MakeBox(const glm::vec3& center, const glm::vec3& halfExtents,
		const glm::mat3& orientation = glm::mat3(1.0f))
	{
		Scene::TriangleSurfaceMesh mesh;
		for (uint32_t corner = 0; corner < 8; corner++)
		{
			const glm::vec3 local(
				(corner & 1u) ? halfExtents.x : -halfExtents.x,
				(corner & 2u) ? halfExtents.y : -halfExtents.y,
				(corner & 4u) ? halfExtents.z : -halfExtents.z);
			mesh.vertices.push_back(center + orientation * local);
		}
		mesh.triangles = {
			{ 0, 4, 6 }, { 0, 6, 2 }, { 1, 3, 7 }, { 1, 7, 5 },
			{ 0, 1, 5 }, { 0, 5, 4 }, { 2, 6, 7 }, { 2, 7, 3 },
			{ 0, 2, 3 }, { 0, 3, 1 }, { 4, 5, 7 }, { 4, 7, 6 } };
		return mesh;
	}

	// closed tetrahedron with consistently oriented triangles
	Scene::TriangleSurfaceMesh MakeTetrahedron(const std::array<glm::vec3, 4>& corners)
	{
		Scene::TriangleSurfaceMesh mesh;
		mesh.vertices.assign(corners.begin(), corners.end());
		mesh.triangles = { { 0, 2, 1 }, { 0, 1, 3 }, { 1, 2, 3 }, { 2, 0, 3 } };
		return mesh;
	}

	// single mesh holding the triangles of all parts
	Scene::TriangleSurfaceMesh Join(const std::vector<Scene::TriangleSurfaceMesh>& parts)
	{
		Scene::TriangleSurfaceMesh mesh;
		for (const Scene::TriangleSurfaceMesh& part : parts)
		{
			const glm::uvec3 base(static_cast<uint32_t>(mesh.vertices.size()));
			mesh.vertices.insert(mesh.vertices.end(), part.vertices.begin(), part.vertices.end());
			for (const glm::uvec3& triangle : part.triangles)
			{
				mesh.triangles.push_back(triangle + base);
			}
		}
		return mesh;
	}

	// carves the lattice by the parts with one particle size of clearance, as one mesh or one mesh per part
	Scene::LatticeCarving Carve(const Scene::FluidLattice& lattice,
		const std::vector<Scene::TriangleSurfaceMesh>& parts, const bool joinParts)
	{
		std::vector<Scene::CarvedRange> carved;
		if (joinParts)
		{
			Scene::CarveLattice(lattice, Join(parts), lattice.step, carved);
		}
		else
		{
			for (const Scene::TriangleSurfaceMesh& part : parts)
			{
				Scene::CarveLattice(lattice, part, lattice.step, carved);
			}
		}
		return Scene::MergeLatticeCarving(std::move(carved));
	}

	uint64_t SiteCount(const Scene::FluidLattice& lattice)
	{
		return static_cast<uint64_t>(lattice.counts[0]) * lattice.counts[1] * lattice.counts[2];
	}

	// world position of a lattice site
	glm::dvec3 SitePosition(const Scene::FluidLattice& lattice, const uint32_t iu, const uint32_t jv, const uint32_t kw)
	{
		const std::array<uint32_t, 3> index{ iu, jv, kw };
		glm::dvec3 position(lattice.origin);
		for (size_t axis = 0; axis < 3; axis++)
		{
			position += glm::dvec3(lattice.axes[axis]) *
				(static_cast<double>(lattice.offsets[axis]) + static_cast<double>(index[axis]) * lattice.step);
		}
		return position;
	}

	// removed flag of every site in row order, read through the row cursors
	// (also checks that the cursors count the removed sites before each kept site)
	std::vector<bool> RemovedSites(const Scene::FluidLattice& lattice, const Scene::LatticeCarving& carving)
	{
		const uint32_t N_u = lattice.counts[0];
		const uint64_t N_rows = static_cast<uint64_t>(lattice.counts[1]) * lattice.counts[2];

		std::vector<bool> removed;
		removed.reserve(N_rows * N_u);
		uint64_t N_removed = 0;
		size_t N_wrongCounts = 0;
		for (uint64_t row = 0; row < N_rows; row++)
		{
			Scene::LatticeCarving::Cursor cursor = carving.RowCursor(row);
			for (uint32_t iu = 0; iu < N_u; iu++)
			{
				const bool keep = cursor.Keep(iu);
				if (keep && cursor.removedBefore != N_removed) { N_wrongCounts++; }
				if (!keep) { N_removed++; }
				removed.push_back(!keep);
			}
		}
		EXPECT_EQ(N_wrongCounts, 0u);
		EXPECT_EQ(N_removed, carving.RemovedCount());
		return removed;
	}

	double SegmentDistance(const glm::dvec3& p, const glm::dvec3& a, const glm::dvec3& b)
	{
		const glm::dvec3 ab = b - a;
		const double t = std::clamp(glm::dot(p - a, ab) / glm::dot(ab, ab), 0.0, 1.0);
		return glm::length(p - (a + ab * t));
	}

	// plane distance where the point projects into the triangle, otherwise the distance to the nearest edge
	double TriangleDistance(const glm::dvec3& p, const glm::dvec3& a, const glm::dvec3& b, const glm::dvec3& c)
	{
		const glm::dvec3 normal = glm::cross(b - a, c - a);
		const bool projectsInside =
			glm::dot(glm::cross(b - a, p - a), normal) >= 0.0 &&
			glm::dot(glm::cross(c - b, p - b), normal) >= 0.0 &&
			glm::dot(glm::cross(a - c, p - c), normal) >= 0.0;
		if (projectsInside) { return std::abs(glm::dot(p - a, normal)) / glm::length(normal); }

		return std::min({ SegmentDistance(p, a, b), SegmentDistance(p, b, c), SegmentDistance(p, c, a) });
	}

	// distance from a point to a convex solid, zero for a point inside the solid
	// (inside means on the centroid side of every triangle plane in any orientation)
	double SolidDistance(const glm::dvec3& p, const Scene::TriangleSurfaceMesh& mesh)
	{
		glm::dvec3 centroid(0.0);
		for (const glm::vec3& vertex : mesh.vertices) { centroid += glm::dvec3(vertex); }
		centroid /= static_cast<double>(mesh.vertices.size());

		bool inside = true;
		double distance = std::numeric_limits<double>::infinity();
		for (const glm::uvec3& triangle : mesh.triangles)
		{
			const glm::dvec3 a(mesh.vertices[triangle.x]);
			const glm::dvec3 b(mesh.vertices[triangle.y]);
			const glm::dvec3 c(mesh.vertices[triangle.z]);
			const glm::dvec3 normal = glm::cross(b - a, c - a);
			inside = inside && glm::dot(normal, p - a) * glm::dot(normal, centroid - a) >= 0.0;
			distance = std::min(distance, TriangleDistance(p, a, b, c));
		}
		return inside ? 0.0 : distance;
	}

	// compares the carved sites against every site's distance to the convex parts
	// (skips sites within a tolerance of the clearance, where rounding decides)
	void ExpectMatchesReference(const Scene::FluidLattice& lattice,
		const std::vector<Scene::TriangleSurfaceMesh>& parts, const bool joinParts)
	{
		const Scene::LatticeCarving carving = Carve(lattice, parts, joinParts);
		const std::vector<bool> removed = RemovedSites(lattice, carving);

		const double clearance = lattice.step;
		const double tolerance = 1e-3 * lattice.step;
		size_t N_wrong = 0;
		size_t N_expectedRemoved = 0;
		size_t N_expectedKept = 0;
		size_t site = 0;
		for (uint32_t kw = 0; kw < lattice.counts[2]; kw++)
		{
			for (uint32_t jv = 0; jv < lattice.counts[1]; jv++)
			{
				for (uint32_t iu = 0; iu < lattice.counts[0]; iu++, site++)
				{
					const glm::dvec3 position = SitePosition(lattice, iu, jv, kw);
					double distance = std::numeric_limits<double>::infinity();
					for (const Scene::TriangleSurfaceMesh& part : parts)
					{
						distance = std::min(distance, SolidDistance(position, part));
					}
					if (std::abs(distance - clearance) < tolerance) { continue; }

					const bool expectRemoved = distance < clearance;
					(expectRemoved ? N_expectedRemoved : N_expectedKept)++;
					if (removed[site] != expectRemoved) { N_wrong++; }
				}
			}
		}
		EXPECT_EQ(N_wrong, 0u);
		EXPECT_GT(N_expectedRemoved, 0u);
		EXPECT_GT(N_expectedKept, 0u);
	}

	// checks rotated meshes, one of them reaching out of the lattice on two sides
	TEST(MeshCarvingTests, MatchesBruteForceForRotatedMeshes)
	{
		Scene::ScenarioMgr scenarioMgr;
		const Scene::FluidLattice lattice = scenarioMgr.FluidLatticeOf(MakeBlock(), MakeParams());
		ASSERT_EQ(lattice.counts, (std::array<uint32_t, 3>{ 24u, 20u, 16u }));
		ASSERT_EQ(lattice.offsets, (std::array<float, 3>{ 0.25f, 0.25f, 0.25f }));

		ExpectMatchesReference(lattice,
			{
				MakeBox({ 4.1f, 5.2f, 3.9f }, { 1.7f, 2.3f, 1.2f }, MakeOrientation(0.44f, 0.7f)),
				MakeTetrahedron({ glm::vec3{ 7.3f, 1.1f, 1.4f }, glm::vec3{ 13.4f, 2.2f, 2.1f },
					glm::vec3{ 8.2f, 6.7f, 2.6f }, glm::vec3{ 8.9f, 3.1f, 9.5f } }),
			},
			false);
	}

	// checks a cube with faces, edges, corners or face diagonals passing exactly through lattice sites
	TEST(MeshCarvingTests, HandlesSurfacesThroughLatticeSites)
	{
		Scene::ScenarioMgr scenarioMgr;
		const Scene::FluidLattice lattice = scenarioMgr.FluidLatticeOf(MakeBlock(), MakeParams());

		// corners at site 4 or 12 of every axis
		ExpectMatchesReference(lattice, { MakeBox(glm::vec3(4.25f), glm::vec3(2.0f)) }, false);
	}

	// checks a lattice rotated against the world axes
	TEST(MeshCarvingTests, MatchesBruteForceInRotatedLattices)
	{
		Scene::ScenarioMgr scenarioMgr;
		const glm::vec3 origin{ 1.0f, 2.0f, 3.0f };
		const glm::mat3 orientation = MakeOrientation(-0.6f, 0.35f);
		const Scene::FluidLattice lattice = scenarioMgr.FluidLatticeOf(MakeBlock(origin, orientation), MakeParams());

		const glm::vec3 center = origin + orientation * glm::vec3{ 6.0f, 5.0f, 4.0f };
		ExpectMatchesReference(lattice,
			{ MakeBox(center, { 2.1f, 1.6f, 2.4f }, MakeOrientation(0.9f, -0.2f)) }, false);
	}

	// checks overlapping boxes, carved one by one or as a single mesh with a winding number of two
	TEST(MeshCarvingTests, MergesOverlappingMeshes)
	{
		Scene::ScenarioMgr scenarioMgr;
		const Scene::FluidLattice lattice = scenarioMgr.FluidLatticeOf(MakeBlock(), MakeParams());

		const std::vector<Scene::TriangleSurfaceMesh> parts
		{
			MakeBox({ 4.0f, 5.0f, 4.0f }, glm::vec3(1.5f), MakeOrientation(0.17f, 0.35f)),
			MakeBox({ 5.5f, 5.5f, 4.5f }, { 1.5f, 1.2f, 1.4f }, MakeOrientation(0.87f, -0.26f)),
		};
		ExpectMatchesReference(lattice, parts, false);
		ExpectMatchesReference(lattice, parts, true);
	}

	// checks boxes sharing a face plane through lattice sites, where rows leave one box as they enter the other
	TEST(MeshCarvingTests, MergesTouchingMeshes)
	{
		Scene::ScenarioMgr scenarioMgr;
		const Scene::FluidLattice lattice = scenarioMgr.FluidLatticeOf(MakeBlock(), MakeParams());

		// sites 4 to 8 along u next to sites 8 to 14, with a smaller extent along v
		const std::vector<Scene::TriangleSurfaceMesh> parts
		{
			MakeBox({ 3.25f, 4.25f, 4.25f }, { 1.0f, 2.0f, 2.0f }),
			MakeBox({ 5.75f, 4.25f, 4.25f }, { 1.5f, 1.0f, 2.0f }),
		};
		ExpectMatchesReference(lattice, parts, false);
		ExpectMatchesReference(lattice, parts, true);
	}

	// rejects a box without its +x face, which leaves the rows through it with an unpaired crossing
	TEST(MeshCarvingTests, RejectsOpenMeshes)
	{
		Scene::ScenarioMgr scenarioMgr;
		const Scene::FluidLattice lattice = scenarioMgr.FluidLatticeOf(MakeBlock(), MakeParams());

		Scene::TriangleSurfaceMesh mesh = MakeBox({ 4.1f, 5.2f, 3.9f }, glm::vec3(1.5f));
		mesh.triangles.erase(mesh.triangles.begin() + 2, mesh.triangles.begin() + 4);

		std::vector<Scene::CarvedRange> carved;
		EXPECT_THROW(Scene::CarveLattice(lattice, mesh, lattice.step, carved), std::runtime_error);
	}

	// checks that a block inside a carving mesh builds no particles
	TEST(MeshCarvingTests, BuildsNothingForFullyCarvedBlocks)
	{
		Scene::ScenarioMgr scenarioMgr;
		const Sim::SimParams params = MakeParams();
		const Scene::OBB block = MakeBlock();
		const Scene::FluidLattice lattice = scenarioMgr.FluidLatticeOf(block, params);

		const Scene::LatticeCarving carving =
			Carve(lattice, { MakeBox({ 6.0f, 5.0f, 4.0f }, glm::vec3(10.0f)) }, false);
		EXPECT_EQ(carving.RemovedCount(), SiteCount(lattice));

		Sync::UniversalSimState state;
		scenarioMgr.BuildFluidBlock_OBB(block, state, params, &carving);
		EXPECT_EQ(state.particlesF.N_, 0u);
	}

	// checks that a carved block numbers its kept sites densely in row order,
	// with build regions reproducing each ID at its position of the unrestricted build
	TEST(MeshCarvingTests, KeepsDenseParticleIdsInBuildRegions)
	{
		Scene::ScenarioMgr scenarioMgr;
		const Sim::SimParams params = MakeParams();
		const Scene::OBB block = MakeBlock();
		const Scene::FluidLattice lattice = scenarioMgr.FluidLatticeOf(block, params);

		const Scene::LatticeCarving carving = Carve(lattice,
			{ MakeBox({ 6.3f, 5.2f, 3.9f }, { 2.7f, 2.3f, 1.2f }, MakeOrientation(0.44f, 0.7f)) }, false);
		const std::vector<bool> removed = RemovedSites(lattice, carving);
		ASSERT_GT(carving.RemovedCount(), 0u);
		ASSERT_LT(carving.RemovedCount(), SiteCount(lattice));

		Sync::UniversalSimState whole;
		scenarioMgr.BuildFluidBlock_OBB(block, whole, params, &carving);
		const Sync::FluidParticles& F = whole.particlesF;
		ASSERT_EQ(F.N_, SiteCount(lattice) - carving.RemovedCount());

		// the kept sites in row order hold the IDs 0, 1, 2, ...
		size_t N_wrongIds = 0;
		size_t N_wrongSites = 0;
		size_t site = 0;
		uint32_t kept = 0;
		for (uint32_t kw = 0; kw < lattice.counts[2]; kw++)
		{
			for (uint32_t jv = 0; jv < lattice.counts[1]; jv++)
			{
				for (uint32_t iu = 0; iu < lattice.counts[0]; iu++, site++)
				{
					if (removed[site]) { continue; }
					ASSERT_LT(kept, F.N_);

					const glm::dvec3 position = SitePosition(lattice, iu, jv, kw);
					const glm::dvec3 built(F.xPos[kept], F.yPos[kept], F.zPos[kept]);
					if (F.id[kept] != kept) { N_wrongIds++; }
					if (glm::length(built - position) > 1e-4) { N_wrongSites++; }
					kept++;
				}
			}
		}
		EXPECT_EQ(kept, F.N_);
		EXPECT_EQ(N_wrongIds, 0u);
		EXPECT_EQ(N_wrongSites, 0u);

		// two regions split along x between neighboring site planes
		const float split = 6.1f;
		const std::array<std::pair<glm::vec3, glm::vec3>, 2> regions
		{ {
			{ glm::vec3(-100.0f), glm::vec3(split, 100.0f, 100.0f) },
			{ glm::vec3(split, -100.0f, -100.0f), glm::vec3(100.0f) },
		} };
		std::vector<uint32_t> N_seen(F.N_, 0u);
		size_t N_misplaced = 0;
		for (const auto& [regionMin, regionMax] : regions)
		{
			Sync::UniversalSimState region;
			scenarioMgr.BeginBuildRegion(regionMin, regionMax);
			scenarioMgr.BuildFluidBlock_OBB(block, region, params, &carving);
			EXPECT_EQ(scenarioMgr.GetBuiltGlobalFluidParticleCount(), F.N_);
			scenarioMgr.EndBuildRegion();

			const Sync::FluidParticles& regionF = region.particlesF;
			EXPECT_GT(regionF.N_, 0u);
			for (uint32_t i = 0; i < regionF.N_; i++)
			{
				const uint64_t id = regionF.id[i];
				ASSERT_LT(id, F.N_);
				N_seen[id]++;

				if (std::abs(regionF.xPos[i] - F.xPos[id]) > 1e-5f ||
					std::abs(regionF.yPos[i] - F.yPos[id]) > 1e-5f ||
					std::abs(regionF.zPos[i] - F.zPos[id]) > 1e-5f)
				{
					N_misplaced++;
				}
			}
		}
		EXPECT_EQ(N_misplaced, 0u);
		EXPECT_EQ(static_cast<uint32_t>(std::count(N_seen.begin(), N_seen.end(), 1u)), F.N_);
	}
}
