// domain_geometry.h
#pragma once

// external
#include <algorithm>
#include <glm/vec3.hpp>



namespace Dist
{
	// axis-aligned bounding box used by domain decomp
	struct AABB
	{
		glm::vec3 min = glm::vec3(0.0f);
		glm::vec3 max = glm::vec3(0.0f);

		[[nodiscard]] bool IsValid() const;
		[[nodiscard]] glm::vec3 Extents() const;
		[[nodiscard]] AABB Expanded(float radius) const;

		// extends outer faces for particle filtering, matching ownership beyond the global domain
		// (call on bounded owned extents before adding a halo radius)
		[[nodiscard]] AABB ExtendedAtGlobalBounds(const AABB& globalBounds) const;

		// shrinks one face past the other box, along the axis and side that removes the least
		// (inline for the backends, which build without the distributed sources when MPI is off)
		[[nodiscard]] AABB ClippedOff(const AABB& other) const
		{
			int clipAxis = 0;
			bool clipLower = true;
			float minRemoved = other.max[0] - min[0];
			for (int axis = 0; axis != 3; axis++)
			{
				const float removedLower = other.max[axis] - min[axis];
				const float removedUpper = max[axis] - other.min[axis];
				if (removedLower < minRemoved) { minRemoved = removedLower; clipAxis = axis; clipLower = true; }
				if (removedUpper < minRemoved) { minRemoved = removedUpper; clipAxis = axis; clipLower = false; }
			}

			AABB bounds = *this;
			if (clipLower) { bounds.min[clipAxis] = std::max(min[clipAxis], other.max[clipAxis]); }
			else { bounds.max[clipAxis] = std::min(max[clipAxis], other.min[clipAxis]); }
			return bounds;
		}

		// called per particle and halo destination by the particle routing
		// (link-time optimization is off in CUDA builds)
		[[nodiscard]] bool Contains(const glm::vec3& point) const
		{
			return point.x >= min.x && point.x <= max.x
				&& point.y >= min.y && point.y <= max.y
				&& point.z >= min.z && point.z <= max.z;
		}

		// excludes the upper faces, matching owner lookups that give shared faces to the upper box
		[[nodiscard]] bool ContainsHalfOpen(const glm::vec3& point) const
		{
			return point.x >= min.x && point.x < max.x
				&& point.y >= min.y && point.y < max.y
				&& point.z >= min.z && point.z < max.z;
		}

		// excludes every face, matching regions whose faces were clipped off at other boxes
		[[nodiscard]] bool ContainsStrictly(const glm::vec3& point) const
		{
			return point.x > min.x && point.x < max.x
				&& point.y > min.y && point.y < max.y
				&& point.z > min.z && point.z < max.z;
		}
	};

} // namespace Dist
