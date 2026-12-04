// mesh_sampling_split.h
#pragma once

// external
#include <cstddef>
#include <cstdint>
#include <glm/vec3.hpp>
#include <vector>



namespace Scene
{
	// part of one mesh's sampling cost taken by one rank, as fractions of the mesh cost
	struct MeshSamplingPiece
	{
		int rank = -1;
		double costBegin = 0.0;
		double costEnd = 0.0;
	};

	// splits one mesh's sampling cost among ranks, with all meshes end to end on one cost line in build order
	// (every rank takes an equal share, an end piece below minPieceShare of a rank share joins its neighbor)
	std::vector<MeshSamplingPiece> PlanMeshSamplingPieces(
		const std::vector<double>& meshCosts, size_t meshIdx, int N_ranks, double minPieceShare);

	// triangles of one mesh piece, split by recursive weighted centroid bisection along the longest axis
	// (pieceCuts holds the cumulative piece weight fractions from 0 to 1, result in ascending triangle order)
	std::vector<uint32_t> SelectTrianglePiece(
		const std::vector<glm::vec3>& centroids,
		const std::vector<double>& weights,
		const std::vector<double>& pieceCuts,
		size_t pieceIdx);

} // namespace Scene
