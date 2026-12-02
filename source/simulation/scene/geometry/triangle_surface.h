// triangle_surface.h
#pragma once

// external
#include <glm/vec3.hpp>
#include <vector>



namespace Scene
{
	// backend-agnostic indexed triangle surface
	struct TriangleSurfaceMesh
	{
		std::vector<glm::vec3> vertices;
		std::vector<glm::uvec3> triangles;
	};

	// scales the mesh uniformly to the target extent and returns its bounding box center
	glm::vec3 ScaleToTargetExtent(TriangleSurfaceMesh& mesh, float targetExtent);

	// splits triangles at the midpoint of their longest edge until no edge exceeds the given length
	// (keeps order and winding, split vertices are unshared, triangles with zero-area halves stay whole)
	void SubdivideLongTriangles(TriangleSurfaceMesh& mesh, float maxEdgeLength);

} // namespace Scene
