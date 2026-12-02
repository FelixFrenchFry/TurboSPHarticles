// triangle_surface.cpp

// external
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <glm/geometric.hpp>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// internal
#include "triangle_surface.h"



namespace Scene
{
	glm::vec3 ScaleToTargetExtent(TriangleSurfaceMesh& mesh, const float targetExtent)
	{
		if (!std::isfinite(targetExtent) || targetExtent <= 0.0f)
		{
			throw std::runtime_error("Mesh model target extent must be > 0.");
		}
		if (mesh.vertices.empty())
		{
			throw std::runtime_error("Cannot scale an empty triangle surface.");
		}

		// compute the raw model bounds
		glm::vec3 modelMin = mesh.vertices.front();
		glm::vec3 modelMax = mesh.vertices.front();
		for (const glm::vec3& vertex : mesh.vertices)
		{
			modelMin.x = std::min(modelMin.x, vertex.x);
			modelMin.y = std::min(modelMin.y, vertex.y);
			modelMin.z = std::min(modelMin.z, vertex.z);
			modelMax.x = std::max(modelMax.x, vertex.x);
			modelMax.y = std::max(modelMax.y, vertex.y);
			modelMax.z = std::max(modelMax.z, vertex.z);
		}

		const glm::vec3 modelExtent = modelMax - modelMin;
		const float rawModelExtent = std::max(
			modelExtent.x,
			std::max(modelExtent.y, modelExtent.z));
		if (!std::isfinite(rawModelExtent) || rawModelExtent <= 0.0f)
		{
			throw std::runtime_error("Mesh model extent must be > 0.");
		}

		// derive a uniform scale from the largest model extent
		const float modelScale = targetExtent / rawModelExtent;
		if (!std::isfinite(modelScale) || modelScale <= 0.0f)
		{
			throw std::runtime_error("Mesh model scale must be > 0.");
		}

		for (glm::vec3& vertex : mesh.vertices)
		{
			vertex *= modelScale;
		}

		return 0.5f * (modelMin + modelMax) * modelScale;
	}

	void SubdivideLongTriangles(TriangleSurfaceMesh& mesh, const float maxEdgeLength)
	{
		if (!std::isfinite(maxEdgeLength) || maxEdgeLength <= 0.0f)
		{
			throw std::runtime_error("Triangle subdivision edge length must be finite and positive.");
		}
		const float maxEdgeLengthSqu = maxEdgeLength * maxEdgeLength;

		// area test of the surface sampler, which rejects triangles without area
		const auto hasArea = [](const glm::vec3& v0, const glm::vec3& v1, const glm::vec3& v2)
		{
			return 0.5f * glm::length(glm::cross(v1 - v0, v2 - v0)) > 0.0f;
		};

		const std::vector<glm::uvec3> sourceTriangles = std::move(mesh.triangles);
		mesh.triangles.clear();
		mesh.triangles.reserve(sourceTriangles.size());
		std::vector<glm::uvec3> pending;
		for (const glm::uvec3& sourceTriangle : sourceTriangles)
		{
			if (sourceTriangle.x >= mesh.vertices.size() ||
				sourceTriangle.y >= mesh.vertices.size() ||
				sourceTriangle.z >= mesh.vertices.size())
			{
				throw std::runtime_error("Triangle surface references a missing vertex.");
			}
			pending.push_back(sourceTriangle);
			while (!pending.empty())
			{
				const glm::uvec3 triangle = pending.back();
				pending.pop_back();

				// edge k runs from corner k to corner k + 1
				uint32_t longestEdge = 0;
				float longestEdgeSqu = 0.0f;
				for (uint32_t k = 0; k < 3; k++)
				{
					const glm::vec3 edge = mesh.vertices[triangle[(k + 1) % 3]] - mesh.vertices[triangle[k]];
					const float edgeSqu = glm::dot(edge, edge);
					if (edgeSqu > longestEdgeSqu)
					{
						longestEdgeSqu = edgeSqu;
						longestEdge = k;
					}
				}
				if (!(longestEdgeSqu > maxEdgeLengthSqu))
				{
					mesh.triangles.push_back(triangle);
					continue;
				}
				if (mesh.vertices.size() >= std::numeric_limits<uint32_t>::max())
				{
					throw std::runtime_error("Triangle subdivision exceeds the uint32 vertex limit.");
				}

				// halves pop in edge order, the half at corner a first
				const uint32_t a = triangle[longestEdge];
				const uint32_t b = triangle[(longestEdge + 1) % 3];
				const uint32_t c = triangle[(longestEdge + 2) % 3];
				const uint32_t midpoint = static_cast<uint32_t>(mesh.vertices.size());
				const glm::vec3 midpointPos = 0.5f * (mesh.vertices[a] + mesh.vertices[b]);

				// a triangle whose halves would have no area stays whole
				if (!hasArea(mesh.vertices[a], midpointPos, mesh.vertices[c]) ||
					!hasArea(midpointPos, mesh.vertices[b], mesh.vertices[c]))
				{
					mesh.triangles.push_back(triangle);
					continue;
				}
				mesh.vertices.push_back(midpointPos);
				pending.push_back(glm::uvec3(midpoint, b, c));
				pending.push_back(glm::uvec3(a, midpoint, c));
			}
		}
	}

} // namespace Scene
