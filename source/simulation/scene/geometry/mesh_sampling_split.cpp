// mesh_sampling_split.cpp

// external
#include <algorithm>
#include <cmath>
#include <glm/common.hpp>
#include <numeric>
#include <stdexcept>

// internal
#include "mesh_sampling_split.h"



namespace Scene
{
	std::vector<MeshSamplingPiece> PlanMeshSamplingPieces(
		const std::vector<double>& meshCosts,
		const size_t meshIdx,
		const int N_ranks,
		const double minPieceShare)
	{
		if (meshIdx >= meshCosts.size() || N_ranks < 1)
		{
			throw std::invalid_argument("Mesh sampling plan needs a valid mesh index and at least one rank.");
		}

		// position of the mesh on the cost line
		double costBegin = 0.0;
		double costTotal = 0.0;
		for (size_t otherMeshIdx = 0; otherMeshIdx < meshCosts.size(); otherMeshIdx++)
		{
			if (otherMeshIdx < meshIdx) { costBegin += meshCosts[otherMeshIdx]; }
			costTotal += meshCosts[otherMeshIdx];
		}
		const double cost = meshCosts[meshIdx];
		if (!(cost > 0.0) || !(costTotal > 0.0))
		{
			return { { .rank = 0, .costBegin = 0.0, .costEnd = 1.0 } };
		}
		const double costEnd = costBegin + cost;
		const double share = costTotal / N_ranks;

		// one piece per rank share the mesh overlaps
		const int firstRank = std::clamp(static_cast<int>(std::floor(costBegin / share)), 0, N_ranks - 1);
		const int lastRank = std::clamp(static_cast<int>(std::ceil(costEnd / share)) - 1, firstRank, N_ranks - 1);
		std::vector<MeshSamplingPiece> pieces;
		for (int rank = firstRank; rank <= lastRank; rank++)
		{
			const double begin = std::max(costBegin, rank * share);
			const double end = rank == lastRank ? costEnd : std::min(costEnd, (rank + 1) * share);
			pieces.push_back({ .rank = rank, .costBegin = (begin - costBegin) / cost, .costEnd = (end - costBegin) / cost });
		}

		// small end pieces join their neighbor
		const double minFraction = minPieceShare * share / cost;
		if (pieces.size() > 1 && pieces.front().costEnd - pieces.front().costBegin < minFraction)
		{
			pieces.erase(pieces.begin());
		}
		if (pieces.size() > 1 && pieces.back().costEnd - pieces.back().costBegin < minFraction)
		{
			pieces.pop_back();
		}
		pieces.front().costBegin = 0.0;
		pieces.back().costEnd = 1.0;
		return pieces;
	}

	std::vector<uint32_t> SelectTrianglePiece(
		const std::vector<glm::vec3>& centroids,
		const std::vector<double>& weights,
		const std::vector<double>& pieceCuts,
		const size_t pieceIdx)
	{
		if (weights.size() != centroids.size() || pieceCuts.size() < 2 || pieceIdx + 1 >= pieceCuts.size())
		{
			throw std::invalid_argument("Triangle piece selection needs one weight per centroid and a valid piece.");
		}

		std::vector<uint32_t> triangleIdxs(centroids.size());
		std::iota(triangleIdxs.begin(), triangleIdxs.end(), 0u);

		// bisect the piece range until only the selected piece remains
		size_t pieceBegin = 0;
		size_t pieceEnd = pieceCuts.size() - 1;
		while (pieceEnd - pieceBegin > 1 && !triangleIdxs.empty())
		{
			const size_t pieceMid = (pieceBegin + pieceEnd) / 2;

			// order the centroids along the longest axis of their bounds
			glm::vec3 boundsMin = centroids[triangleIdxs.front()];
			glm::vec3 boundsMax = boundsMin;
			for (const uint32_t triangleIdx : triangleIdxs)
			{
				boundsMin = glm::min(boundsMin, centroids[triangleIdx]);
				boundsMax = glm::max(boundsMax, centroids[triangleIdx]);
			}
			const glm::vec3 extent = boundsMax - boundsMin;
			const int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : (extent.y >= extent.z ? 1 : 2);
			std::sort(triangleIdxs.begin(), triangleIdxs.end(), [&](const uint32_t a, const uint32_t b)
				{
					const float coordA = centroids[a][axis];
					const float coordB = centroids[b][axis];
					return coordA < coordB || (coordA == coordB && a < b);
				});

			// split where the cumulative weight is closest to the weight of the lower pieces
			double weightTotal = 0.0;
			for (const uint32_t triangleIdx : triangleIdxs) { weightTotal += weights[triangleIdx]; }
			const double cutRange = pieceCuts[pieceEnd] - pieceCuts[pieceBegin];
			const double weightTarget = cutRange > 0.0
				? weightTotal * (pieceCuts[pieceMid] - pieceCuts[pieceBegin]) / cutRange
				: 0.0;
			size_t splitIdx = 0;
			double weightPrefix = 0.0;
			while (splitIdx < triangleIdxs.size() &&
				weightPrefix + 0.5 * weights[triangleIdxs[splitIdx]] < weightTarget)
			{
				weightPrefix += weights[triangleIdxs[splitIdx]];
				splitIdx++;
			}

			if (pieceIdx < pieceMid)
			{
				triangleIdxs.resize(splitIdx);
				pieceEnd = pieceMid;
			}
			else
			{
				triangleIdxs.erase(triangleIdxs.begin(), triangleIdxs.begin() + static_cast<std::ptrdiff_t>(splitIdx));
				pieceBegin = pieceMid;
			}
		}

		std::sort(triangleIdxs.begin(), triangleIdxs.end());
		return triangleIdxs;
	}

} // namespace Scene
