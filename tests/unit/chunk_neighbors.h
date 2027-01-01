// chunk_neighbors.h
#pragma once

// external
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

// internal
#include "source/simulation/cpu_simd/backend/neighbor_lists.h"



namespace Tests
{
	// neighbors of each particle
	using NeighborRows = std::vector<std::vector<uint32_t>>;

	// distinct neighbors of a chunk in first-use order
	inline std::vector<uint32_t> DistinctChunkNeighbors(const NeighborRows& rows, const uint32_t chunk)
	{
		std::vector<uint32_t> distinct;
		const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
		for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH && begin + lane < rows.size(); lane++)
		{
			for (const uint32_t j : rows[begin + lane])
			{
				if (std::find(distinct.begin(), distinct.end(), j) == distinct.end()) { distinct.push_back(j); }
			}
		}
		return distinct;
	}

	// lanes of a chunk that have neighbor j
	inline uint32_t ChunkLaneMask(const NeighborRows& rows, const uint32_t chunk, const uint32_t j)
	{
		uint32_t laneMask = 0;
		const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
		for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH && begin + lane < rows.size(); lane++)
		{
			const auto& neighbors = rows[begin + lane];
			if (std::find(neighbors.begin(), neighbors.end(), j) != neighbors.end()) { laneMask |= 1u << lane; }
		}
		return laneMask;
	}

	// neighbors of one chunk in the form the query passes them to the lists
	struct ChunkNeighbors
	{
		std::array<uint32_t, CPU::N_SIMD_WIDTH> counts{};
		uint32_t minRef = std::numeric_limits<uint32_t>::max();
		uint32_t maxRef = 0;
		std::vector<uint32_t> distinct;
		std::vector<uint32_t> laneMasks;

		ChunkNeighbors(const NeighborRows& rows, const uint32_t chunk)
			: distinct(DistinctChunkNeighbors(rows, chunk))
		{
			const uint32_t begin = chunk * CPU::N_SIMD_WIDTH;
			for (uint32_t lane = 0; lane < CPU::N_SIMD_WIDTH && begin + lane < rows.size(); lane++)
			{
				counts[lane] = static_cast<uint32_t>(rows[begin + lane].size());
			}
			for (const uint32_t j : distinct)
			{
				minRef = std::min(minRef, j);
				maxRef = std::max(maxRef, j);
				laneMasks.push_back(ChunkLaneMask(rows, chunk, j));
			}
		}

		Sim::ChunkedDictNeighborResult Result() const
		{
			return { counts.data(), minRef, maxRef,
				static_cast<uint32_t>(distinct.size()), distinct.data(), laneMasks.data() };
		}
	};

	inline void WriteFluidChunk(Sim::NeighborLists_ChunkedDict_CPU_SIMD& lists, const uint32_t chunk,
		const NeighborRows& rowsFF, const NeighborRows& rowsFB, const NeighborRows& rowsFR)
	{
		const ChunkNeighbors nbrsFF(rowsFF, chunk);
		const ChunkNeighbors nbrsFB(rowsFB, chunk);
		const ChunkNeighbors nbrsFR(rowsFR, chunk);
		lists.WriteFluidChunk(chunk, nbrsFF.Result(), nbrsFB.Result(), nbrsFR.Result());
	}

	inline void WriteRigidChunk(Sim::NeighborLists_ChunkedDict_CPU_SIMD& lists, const uint32_t chunk,
		const NeighborRows& rowsRF, const NeighborRows& rowsRB, const NeighborRows& rowsRR)
	{
		const ChunkNeighbors nbrsRF(rowsRF, chunk);
		const ChunkNeighbors nbrsRB(rowsRB, chunk);
		const ChunkNeighbors nbrsRR(rowsRR, chunk);
		lists.WriteRigidChunk(chunk, nbrsRF.Result(), nbrsRB.Result(), nbrsRR.Result());
	}

	// lists with neighbors of fluid particles only, in fluid, boundary, rigid order
	inline void BuildFluidLists(Sim::NeighborLists_ChunkedDict_CPU_SIMD& lists,
		const std::array<NeighborRows, 3>& neighbors, const uint32_t N_B, const uint32_t N_R)
	{
		lists.Resize(static_cast<uint32_t>(neighbors[0].size()), N_B, N_R);
		lists.PrepareQueryWrite(true);
		for (uint32_t chunk = 0; chunk < lists.ChunkNumTotal(); chunk++)
		{
			WriteFluidChunk(lists, chunk, neighbors[0], neighbors[1], neighbors[2]);
		}
		for (uint32_t chunk = 0; chunk < lists.ChunkNumTotalRigid(); chunk++) { WriteRigidChunk(lists, chunk, {}, {}, {}); }
	}
} // namespace Tests
