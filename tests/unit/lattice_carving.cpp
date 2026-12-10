// lattice_carving.cpp

// external
#include <array>
#include <cstdint>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

// internal
#include "source/simulation/scene/geometry/lattice_carving.h"



namespace
{
	// closed, outward oriented axis-aligned cube
	Scene::TriangleSurfaceMesh MakeCube(const glm::vec3& lo, const glm::vec3& hi)
	{
		Scene::TriangleSurfaceMesh mesh;
		for (uint32_t i = 0; i < 8; i++)
		{
			mesh.vertices.push_back({
				(i & 1) ? hi.x : lo.x,
				(i & 2) ? hi.y : lo.y,
				(i & 4) ? hi.z : lo.z });
		}
		mesh.triangles = {
			{ 0, 2, 3 }, { 0, 3, 1 }, { 4, 5, 7 }, { 4, 7, 6 },
			{ 0, 1, 5 }, { 0, 5, 4 }, { 2, 6, 7 }, { 2, 7, 3 },
			{ 0, 4, 6 }, { 0, 6, 2 }, { 1, 3, 7 }, { 1, 7, 5 } };
		return mesh;
	}

	// unit lattice with site (iu, jv, kw) at world position (iu, jv, kw)
	Scene::LatticeCarving CarveUnitLattice(
		const std::vector<Scene::TriangleSurfaceMesh>& meshes, const float clearance)
	{
		return Scene::CarveLattice(
			glm::vec3{ 0.0f },
			{ glm::vec3{ 1.0f, 0.0f, 0.0f }, glm::vec3{ 0.0f, 1.0f, 0.0f }, glm::vec3{ 0.0f, 0.0f, 1.0f } },
			{ 0.0f, 0.0f, 0.0f },
			1.0f,
			{ 10u, 10u, 10u },
			meshes,
			clearance);
	}

	// checks the removed sites, their rows, and the removed counts before rows of a cube between sites
	TEST(LatticeCarvingTests, RemovesSitesInsideMesh)
	{
		const Scene::LatticeCarving carving =
			CarveUnitLattice({ MakeCube(glm::vec3{ 2.5f }, glm::vec3{ 6.5f }) }, 0.0f);

		// sites 3 to 6 along every axis
		EXPECT_EQ(carving.RemovedCount(), 64u);

		const auto& intervals = carving.RemovedIntervals(4, 4);
		ASSERT_EQ(intervals.size(), 1u);
		EXPECT_EQ(intervals[0].first, 3u);
		EXPECT_EQ(intervals[0].second, 7u);
		EXPECT_TRUE(carving.RemovedIntervals(2, 4).empty());
		EXPECT_TRUE(carving.RemovedIntervals(4, 7).empty());

		// rows are ordered by kw, then jv
		EXPECT_EQ(carving.RemovedCountBeforeRow(9, 2), 0u);
		EXPECT_EQ(carving.RemovedCountBeforeRow(3, 3), 0u);
		EXPECT_EQ(carving.RemovedCountBeforeRow(4, 3), 4u);
		EXPECT_EQ(carving.RemovedCountBeforeRow(0, 4), 16u);
		EXPECT_EQ(carving.RemovedCountBeforeRow(9, 6), 64u);
		EXPECT_EQ(carving.RemovedCountBeforeRow(0, 9), 64u);
	}

	// checks that rows through mesh edges and vertices pair their crossings and count each site once
	TEST(LatticeCarvingTests, PairsCrossingsOnMeshEdges)
	{
		const Scene::LatticeCarving carving =
			CarveUnitLattice({ MakeCube(glm::vec3{ 2.0f }, glm::vec3{ 6.0f }) }, 0.0f);

		// rows on the lower jv and kw faces count as inside, rows on the upper ones as outside,
		// sites on the iu faces lie inside
		EXPECT_EQ(carving.RemovedCount(), 4u * 4u * 5u);
		EXPECT_EQ(carving.RemovedIntervals(2, 2).size(), 1u);
		EXPECT_TRUE(carving.RemovedIntervals(6, 2).empty());
		EXPECT_TRUE(carving.RemovedIntervals(2, 6).empty());
	}

	// checks that sites outside a mesh but closer than the clearance are removed
	TEST(LatticeCarvingTests, RemovesSitesWithinClearance)
	{
		const std::vector<Scene::TriangleSurfaceMesh> meshes = { MakeCube(glm::vec3{ 4.4f }, glm::vec3{ 4.6f }) };

		// the eight nearest sites lie about 0.69 from the cube corners
		EXPECT_EQ(CarveUnitLattice(meshes, 0.0f).RemovedCount(), 0u);
		EXPECT_EQ(CarveUnitLattice(meshes, 0.65f).RemovedCount(), 0u);
		EXPECT_EQ(CarveUnitLattice(meshes, 0.75f).RemovedCount(), 8u);
	}

	// checks that a surface with an unpaired crossing is rejected
	TEST(LatticeCarvingTests, RejectsOpenMeshes)
	{
		Scene::TriangleSurfaceMesh mesh;
		mesh.vertices = { { 4.5f, 2.5f, 2.5f }, { 4.5f, 6.5f, 2.5f }, { 4.5f, 2.5f, 6.5f } };
		mesh.triangles = { { 0, 1, 2 } };

		EXPECT_THROW(CarveUnitLattice({ mesh }, 0.0f), std::runtime_error);
	}
}
