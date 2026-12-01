// surface_sampling.cpp

// external
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <glm/geometric.hpp>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/parallel_scan.h>
#include <tbb/parallel_sort.h>
#include <tuple>
#include <utility>
#include <vector>

// internal
#include "source/simulation/core/particle_types.h"
#include "surface_sampling.h"



namespace
{
	// preprocessed triangle geometry shared by all sampling stages
	struct TriangleData
	{
		glm::vec3 v0{ 0.0f };
		glm::vec3 v1{ 0.0f };
		glm::vec3 v2{ 0.0f };
		float area = 0.0f; // triangle area before cumulative prefix
		double cumulativeArea = 0.0;
		float longestEdge = 0.0f;
	};

	// integer coordinate used by the temporary sample spatial hash
	struct CellCoord
	{
		int32_t x = 0;
		int32_t y = 0;
		int32_t z = 0;

		bool operator==(const CellCoord&) const = default;
	};

	// per-coordinate mixed hash for the linear-probing cell table
	struct CellCoordHash
	{
		// splitmix64 finalizer
		static uint64_t Mix(uint64_t h) noexcept
		{
			h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
			h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
			return h ^ (h >> 31);
		}

		uint64_t operator()(const CellCoord& cell) const noexcept
		{
			uint64_t h = Mix(static_cast<uint64_t>(cell.x));
			h = Mix(h ^ static_cast<uint64_t>(cell.y));
			return Mix(h ^ static_cast<uint64_t>(cell.z));
		}
	};

	// marks a cell without an entry in the sample cell table
	constexpr uint32_t InvalidCellEntryIdx = std::numeric_limits<uint32_t>::max();

	// stores cell values in contiguous entries with an index-only hash table
	template<typename Value>
	class SampleCellTable
	{
	public:

		void Reserve(const uint32_t N)
		{
			const uint64_t N_slots = std::max<uint64_t>(16ull, static_cast<uint64_t>(N) + N / 2ull + 1ull);
			if (N_slots > slots_.max_size())
			{
				throw std::runtime_error("Surface sample cell table exceeds allocation limits.");
			}

			entries_.reserve(N);
			if (N_slots <= slots_.size()) { return; }

			// rehash entry indices without copying cell values
			std::vector<uint32_t> slots(static_cast<size_t>(N_slots), InvalidCellEntryIdx);
			for (uint32_t entryIdx = 0; entryIdx < entries_.size(); entryIdx++)
			{
				size_t slotIdx = CellCoordHash{}(entries_[entryIdx].cell) % slots.size();
				while (slots[slotIdx] != InvalidCellEntryIdx)
				{
					if (++slotIdx == slots.size()) { slotIdx = 0; }
				}
				slots[slotIdx] = entryIdx;
			}
			slots_.swap(slots);
		}

		const Value* Find(const CellCoord& cell) const
		{
			if (slots_.empty()) { return nullptr; }
			const uint32_t entryIdx = slots_[FindSlot(cell)];
			return entryIdx == InvalidCellEntryIdx ? nullptr : &entries_[entryIdx].value;
		}

		Value& GetOrInsert(const CellCoord& cell)
		{
			if (slots_.empty()) { Reserve(1); }
			size_t slotIdx = FindSlot(cell);
			if (slots_[slotIdx] != InvalidCellEntryIdx) { return entries_[slots_[slotIdx]].value; }

			const uint64_t N_entries = entries_.size() + 1ull;
			if (N_entries > std::numeric_limits<uint32_t>::max())
			{
				throw std::runtime_error("Surface sample cell count exceeds uint32 limits.");
			}

			// grow before insertion to keep the hash load near two thirds
			if (N_entries > entries_.capacity() ||
				N_entries > slots_.size() - slots_.size() / 3)
			{
				const uint32_t N_reserve = static_cast<uint32_t>(std::min<uint64_t>(
					std::numeric_limits<uint32_t>::max(),
					std::max<uint64_t>(16ull, N_entries + N_entries / 2ull)));
				Reserve(N_reserve);
				slotIdx = FindSlot(cell);
			}

			const uint32_t entryIdx = static_cast<uint32_t>(entries_.size());
			entries_.push_back(Entry{ .cell = cell });
			slots_[slotIdx] = entryIdx;
			return entries_.back().value;
		}

		uint32_t Size() const { return static_cast<uint32_t>(entries_.size()); }

		// entry index of a cell, InvalidCellEntryIdx for a cell without an entry
		uint32_t FindEntryIdx(const CellCoord& cell) const
		{
			return slots_.empty() ? InvalidCellEntryIdx : slots_[FindSlot(cell)];
		}

		Value& EntryValue(const uint32_t entryIdx) { return entries_[entryIdx].value; }

		// appends unlinked entries up to N cells, each linked by one LinkEntry call
		void ResizeEntries(const uint32_t N)
		{
			// grow before insertion to keep the hash load near two thirds
			if (N > entries_.capacity() ||
				N > slots_.size() - slots_.size() / 3)
			{
				const uint32_t N_reserve = static_cast<uint32_t>(std::min<uint64_t>(
					std::numeric_limits<uint32_t>::max(),
					std::max<uint64_t>(16ull, static_cast<uint64_t>(N) + N / 2ull)));
				Reserve(N_reserve);
			}
			entries_.resize(N);
		}

		// writes the entry of a new cell and claims its slot, concurrent calls take different cells
		void LinkEntry(const uint32_t entryIdx, const CellCoord& cell, const Value& value)
		{
			entries_[entryIdx] = Entry{ .cell = cell, .value = value };

			size_t slotIdx = CellCoordHash{}(cell) % slots_.size();
			for (;;)
			{
				uint32_t expected = InvalidCellEntryIdx;
				if (std::atomic_ref<uint32_t>(slots_[slotIdx]).compare_exchange_strong(expected, entryIdx)) { return; }
				if (++slotIdx == slots_.size()) { slotIdx = 0; }
			}
		}

	private:

		struct Entry
		{
			CellCoord cell;
			Value value{};
		};

		size_t FindSlot(const CellCoord& cell) const
		{
			size_t slotIdx = CellCoordHash{}(cell) % slots_.size();
			while (slots_[slotIdx] != InvalidCellEntryIdx && entries_[slots_[slotIdx]].cell != cell)
			{
				if (++slotIdx == slots_.size()) { slotIdx = 0; }
			}
			return slotIdx;
		}

		std::vector<Entry> entries_;
		std::vector<uint32_t> slots_;
	};

	bool IsFinite(const glm::vec3& value)
	{
		return std::isfinite(value.x) &&
			std::isfinite(value.y) &&
			std::isfinite(value.z);
	}

	// splitmix64 output at a position of the seeded stream, mapped to [0, 1)
	double Random01(const uint64_t seed, const uint64_t streamIdx)
	{
		const uint64_t h = CellCoordHash::Mix(seed + (streamIdx + 1ull) * 0x9e3779b97f4a7c15ull);
		return static_cast<double>(h >> 11) * 0x1.0p-53;
	}

	float DistanceEpsilon(const float distance)
	{
		return 32.0f * std::numeric_limits<float>::epsilon() *
			std::max(std::abs(distance), std::numeric_limits<float>::min());
	}

	CellCoord MakeCellCoord(const glm::vec3& pos, const float cellSizeInv)
	{
		const auto makeAxis = [cellSizeInv](const float value) -> int32_t
			{
				const long double scaled = std::floor(
					static_cast<long double>(value) * static_cast<long double>(cellSizeInv));
				if (!std::isfinite(scaled) ||
					scaled < std::numeric_limits<int32_t>::min() ||
					scaled > std::numeric_limits<int32_t>::max())
				{
					throw std::runtime_error("Surface sample grid coordinate exceeds int32 limits.");
				}
				return static_cast<int32_t>(scaled);
			};

		return CellCoord
		{
			.x = makeAxis(pos.x),
			.y = makeAxis(pos.y),
			.z = makeAxis(pos.z),
		};
	}

	// cell parity classes, same-class cells lie outside each other's 3x3x3 query
	constexpr uint32_t N_phaseGroups = 8;

	uint32_t PhaseGroup(const CellCoord& cell)
	{
		return static_cast<uint32_t>((cell.x & 1) | ((cell.y & 1) << 1) | ((cell.z & 1) << 2));
	}

	// divisor of the estimated sample count giving the selection batch size
	constexpr uint32_t SelectionBatchDivisor = 16;

	// cells tested and collected by one task of a phase group sweep
	constexpr uint32_t N_selectionBlock = 16;

	// smallest accepted candidate count of a sweep inserted in parallel
	constexpr uint32_t N_parallelInsertMin = 256;

	// min distances sampled beyond a sampling region
	constexpr float RegionMarginMinDistances = 16.0f;

	// world-space sampling bounds including the margin, tested with mesh-local positions
	struct RegionFilter
	{
		bool isActive = false;
		glm::vec3 min{ 0.0f };
		glm::vec3 max{ 0.0f };
		glm::vec3 meshCenter{ 0.0f };
		glm::mat3 meshOrientation{ 1.0f };

		bool Contains(const glm::vec3& meshLocalPos) const
		{
			if (!isActive) { return true; }

			const glm::vec3 pos = meshCenter + meshOrientation * meshLocalPos;
			return pos.x >= min.x && pos.x <= max.x
				&& pos.y >= min.y && pos.y <= max.y
				&& pos.z >= min.z && pos.z <= max.z;
		}
	};

	float SurfaceDistance(
		const glm::vec3& sampleA,
		const glm::vec3& sampleB)
	{
		return glm::distance(sampleA, sampleB);
	}

	glm::vec3 MakeSurfacePoint(
		const TriangleData& triangle,
		const glm::vec3& barycentric)
	{
		return triangle.v0 * barycentric.x
			+ triangle.v1 * barycentric.y
			+ triangle.v2 * barycentric.z;
	}

	// temporary spatial index for nearby accepted sample queries
	class SampleSpatialHash
	{
	public:

		SampleSpatialHash(
			const float cellSize,
			const std::vector<glm::vec3>& acceptedSamples)
			:
			cellSize_(cellSize),
			cellSizeInv_(1.0f / cellSize),
			acceptedSamples_(acceptedSamples)
		{
			if (!std::isfinite(cellSizeInv_) || cellSizeInv_ <= 0.0f)
			{
				throw std::runtime_error("Surface sample grid inverse cell size must be finite and positive.");
			}
		}

		void Reserve(const uint32_t N)
		{
			cellBuckets_.Reserve(N);
			nextSampleIdx_.reserve(N);
		}

		void Insert(const uint32_t sampleIdx)
		{
			const CellCoord cell = MakeCellCoord(acceptedSamples_[sampleIdx], cellSizeInv_);
			CellBucket& bucket = cellBuckets_.GetOrInsert(cell);
			nextSampleIdx_.push_back(InvalidSampleIdx);

			// append samples in their original per-cell order
			if (bucket.lastSampleIdx != InvalidSampleIdx) { nextSampleIdx_[bucket.lastSampleIdx] = sampleIdx; }
			else { bucket.firstSampleIdx = sampleIdx; }
			bucket.lastSampleIdx = sampleIdx;
		}

		uint32_t CellCount() const { return cellBuckets_.Size(); }

		// cell of a position in the sample grid
		CellCoord CellOf(const glm::vec3& pos) const { return MakeCellCoord(pos, cellSizeInv_); }

		// entry index of the cell's bucket, InvalidCellEntryIdx for a cell without samples
		uint32_t FindCellEntry(const CellCoord& cell) const
		{
			return cellBuckets_.FindEntryIdx(cell);
		}

		// grows the cell table and sample links ahead of InsertConcurrent calls
		void ResizeForInsert(const uint32_t N_samples, const uint32_t N_cells)
		{
			cellBuckets_.ResizeEntries(N_cells);
			nextSampleIdx_.resize(N_samples, InvalidSampleIdx);
		}

		// appends a sample to its cell, concurrent calls take samples of different cells
		void InsertConcurrent(
			const uint32_t sampleIdx,
			const CellCoord& cell,
			const uint32_t cellEntryIdx,
			const bool isNewCell)
		{
			if (isNewCell)
			{
				cellBuckets_.LinkEntry(cellEntryIdx, cell, CellBucket
					{
						.firstSampleIdx = sampleIdx,
						.lastSampleIdx = sampleIdx,
					});
				return;
			}

			CellBucket& bucket = cellBuckets_.EntryValue(cellEntryIdx);
			nextSampleIdx_[bucket.lastSampleIdx] = sampleIdx;
			bucket.lastSampleIdx = sampleIdx;
		}

		template<typename Func>
		bool AnyNearby(const glm::vec3& pos, const float queryRadius, Func&& func) const
		{
			const double cellQueryReachD = std::ceil(
				static_cast<double>(queryRadius) / static_cast<double>(cellSize_));
			if (!std::isfinite(cellQueryReachD) || cellQueryReachD < 0.0 ||
				cellQueryReachD >= std::numeric_limits<int32_t>::max())
			{
				throw std::runtime_error("Surface sample grid query exceeds int32 limits.");
			}
			const int64_t cellQueryReach = std::max<int64_t>(
				1,
				static_cast<int64_t>(cellQueryReachD));

			constexpr int64_t cellMin = std::numeric_limits<int32_t>::min();
			constexpr int64_t cellMax = std::numeric_limits<int32_t>::max();
			const auto makeBaseCell = [&](const float value, int64_t& baseCell) -> bool
				{
					const long double scaled = std::floor(
						static_cast<long double>(value) * static_cast<long double>(cellSizeInv_));
					if (!std::isfinite(scaled))
					{
						throw std::runtime_error("Surface sample grid query coordinate must be finite.");
					}
					if (scaled < cellMin - cellQueryReach || scaled > cellMax + cellQueryReach)
					{
						return false;
					}
					baseCell = static_cast<int64_t>(scaled);
					return true;
				};
			int64_t cxBase = 0;
			int64_t cyBase = 0;
			int64_t czBase = 0;
			if (!makeBaseCell(pos.x, cxBase) || !makeBaseCell(pos.y, cyBase) ||
				!makeBaseCell(pos.z, czBase))
			{
				return false;
			}

			// visit the query cell first, then shells of growing cell distance around it
			for (int64_t shell = 0; shell <= cellQueryReach; shell++)
			{
				for (int64_t dz = -shell; dz <= shell; dz++)
				{
					const int64_t cz = czBase + dz;
					if (cz < cellMin || cz > cellMax) { continue; }

					for (int64_t dy = -shell; dy <= shell; dy++)
					{
						const int64_t cy = cyBase + dy;
						if (cy < cellMin || cy > cellMax) { continue; }

						// rows inside the shell hold only its two end cells
						const bool isShellRow = dz == -shell || dz == shell || dy == -shell || dy == shell;
						const int64_t dxStep = isShellRow ? 1 : 2 * shell;
						for (int64_t dx = -shell; dx <= shell; dx += dxStep)
						{
							const int64_t cx = cxBase + dx;
							if (cx < cellMin || cx > cellMax) { continue; }

							const CellCoord cell
							{
								.x = static_cast<int32_t>(cx),
								.y = static_cast<int32_t>(cy),
								.z = static_cast<int32_t>(cz),
							};
							const CellBucket* bucket = cellBuckets_.Find(cell);
							if (!bucket) { continue; }

							for (uint32_t sampleIdx = bucket->firstSampleIdx;
								sampleIdx != InvalidSampleIdx;
								sampleIdx = nextSampleIdx_[sampleIdx])
							{
								if (func(sampleIdx)) { return true; }
							}
						}
					}
				}
			}

			return false;
		}

	private:

		static constexpr uint32_t InvalidSampleIdx = std::numeric_limits<uint32_t>::max();

		struct CellBucket
		{
			uint32_t firstSampleIdx = InvalidSampleIdx;
			uint32_t lastSampleIdx = InvalidSampleIdx;
		};

		float cellSize_ = 0.0f;
		float cellSizeInv_ = 0.0f;
		const std::vector<glm::vec3>& acceptedSamples_;
		SampleCellTable<CellBucket> cellBuckets_;
		std::vector<uint32_t> nextSampleIdx_;
	};

	uint64_t SurfaceCandidateCount(
		const double N_estimatedSamplesD,
		const uint32_t candidateMultiplier)
	{
		// the reserve estimate stays uint32, while the product requires uint64
		if (!std::isfinite(N_estimatedSamplesD) || N_estimatedSamplesD < 0.0 ||
			N_estimatedSamplesD > std::numeric_limits<uint32_t>::max())
		{
			throw std::runtime_error("Surface estimated sample count exceeds uint32 limits.");
		}

		return std::max<uint64_t>(1,
			static_cast<uint64_t>(N_estimatedSamplesD) * candidateMultiplier);
	}

	uint32_t SurfaceSamplingBatchSize(const uint64_t N_remaining, const uint32_t N_maxBatch)
	{
		return static_cast<uint32_t>(std::min<uint64_t>(N_maxBatch, N_remaining));
	}

	uint32_t SurfaceCoverageSubdivisions(const float longestEdge, const float probeSpacing)
	{
		// keep the float division used by probe generation for both passes
		const double N_subdivisionsD = std::ceil(longestEdge / probeSpacing);
		if (!std::isfinite(N_subdivisionsD) ||
			N_subdivisionsD >= std::numeric_limits<uint32_t>::max())
		{
			throw std::runtime_error("Surface probe subdivision count exceeds uint32 loop limits.");
		}

		return std::max<uint32_t>(1, static_cast<uint32_t>(N_subdivisionsD));
	}

	// barycentric lattice position of a coverage probe
	struct ProbeLatticePoint
	{
		uint32_t triangleIdx = 0;
		uint32_t N_subdivisions = 1;
		uint32_t i = 0;
		uint32_t j = 0;
	};

	// first lattice index of barycentric row i, rows shrink from N_subdivisions + 1 points
	uint64_t ProbeRowBegin(const uint32_t N_subdivisions, const uint32_t i)
	{
		return static_cast<uint64_t>(i) * (2ull * N_subdivisions + 3ull - i) / 2ull;
	}

	glm::vec3 MakeProbe(const TriangleData& triangle, const ProbeLatticePoint& point)
	{
		const float N_subdivisionsInv = 1.0f / static_cast<float>(point.N_subdivisions);
		const uint32_t k = point.N_subdivisions - point.i - point.j;
		const glm::vec3 barycentric
		{
			static_cast<float>(point.i) * N_subdivisionsInv,
			static_cast<float>(point.j) * N_subdivisionsInv,
			static_cast<float>(k) * N_subdivisionsInv,
		};
		return MakeSurfacePoint(triangle, barycentric);
	}

	uint64_t AddSurfaceCoverageProbes(const uint64_t N_probes, const uint32_t N_subdivisions)
	{
		const uint64_t factorA = static_cast<uint64_t>(N_subdivisions) + 1ull;
		const uint64_t factorB = static_cast<uint64_t>(N_subdivisions) + 2ull;
		if (factorA > std::numeric_limits<uint64_t>::max() / factorB)
		{
			throw std::runtime_error("Surface coverage probe count exceeds uint64 limits.");
		}

		const uint64_t N_triangleProbes = factorA * factorB / 2ull;
		if (N_triangleProbes > std::numeric_limits<uint64_t>::max() - N_probes)
		{
			throw std::runtime_error("Surface coverage probe count exceeds uint64 limits.");
		}
		return N_probes + N_triangleProbes;
	}

} // namespace anonymous

namespace Scene

{
	// owns preprocessed mesh data and temporary sampling buffers
	struct SurfaceSampler::Storage
	{
		double surfaceArea = 0.0;
		std::vector<TriangleData> triangles;
		std::vector<glm::vec3> acceptedSamples;
		std::vector<uint64_t> sampleKeys; // candidate stream index, or candidate count plus probe index of a repair
		RegionFilter regionFilter;
		std::optional<SampleSpatialHash> spatialHash; // shared by selection and coverage repair
		SurfaceSamplingStats stats;
	};

	void SurfaceSampler::PreprocessMesh(const TriangleSurfaceMesh& mesh)
	{
		const Sim::SimParams& params = params_;
		auto& triangles = storage_->triangles;
		double& surfaceArea = storage_->surfaceArea;

		// validate mesh structure and count limits
		if (mesh.vertices.empty() || mesh.triangles.empty())
		{
			throw std::runtime_error("Cannot sample an empty triangle surface.");
		}
		if (mesh.vertices.size() > std::numeric_limits<uint32_t>::max() ||
			mesh.triangles.size() > std::numeric_limits<uint32_t>::max())
		{
			throw std::runtime_error("Triangle surface vertex or triangle count exceeds uint32 limits.");
		}

		// validate SPH particle scales used by the sampling policy
		if (!std::isfinite(params.particleSizeF) || params.particleSizeF <= 0.0f)
		{
			throw std::runtime_error("Surface sampling requires a finite positive fluid particle size.");
		}

		// prevent boundary sampling from becoming coarser than the fluid
		const float particleSizeEpsilon = DistanceEpsilon(params.particleSizeF);
		if (maxDistance_ > params.particleSizeF + particleSizeEpsilon)
		{
			throw std::runtime_error("Surface sampling is coarser than the fluid spacing.");
		}

		// validate sampling distance constraints
		if (!std::isfinite(minDistance_) || minDistance_ <= 0.0f)
		{
			throw std::runtime_error("Surface sample minimum distance must be finite and positive.");
		}
		if (!std::isfinite(maxDistance_) || maxDistance_ < minDistance_)
		{
			throw std::runtime_error("Surface sample maximum distance must be finite and not smaller than the minimum distance.");
		}
		if (!std::isfinite(coverageProbeSpacing_) || coverageProbeSpacing_ <= 0.0f)
		{
			throw std::runtime_error("Surface coverage probe spacing must be finite and positive.");
		}

		const float distanceEpsilon = DistanceEpsilon(maxDistance_);
		if (maxDistance_ + distanceEpsilon <
			minDistance_ + coverageProbeSpacing_)
		{
			throw std::runtime_error("Surface coverage maximum distance must be at least the minimum distance plus the probe spacing.");
		}

		// validate candidate controls
		if (params.surfaceSamplingCandidateMultiplier == 0)
		{
			throw std::runtime_error("Surface sampling candidate multiplier must be positive.");
		}

		// validate source positions before computing triangle geometry
		for (const glm::vec3& vertex : mesh.vertices)
		{
			if (!IsFinite(vertex))
			{
				throw std::runtime_error("Triangle surface contains a non-finite vertex.");
			}
		}

		// validate triangle vertex references
		for (const glm::uvec3& indices : mesh.triangles)
		{
			if (indices.x >= mesh.vertices.size() ||
				indices.y >= mesh.vertices.size() ||
				indices.z >= mesh.vertices.size())
			{
				throw std::runtime_error("Triangle surface contains an invalid vertex index.");
			}
		}

		// precompute triangle geometry
		triangles.clear();
		triangles.resize(mesh.triangles.size());
		surfaceArea = 0.0;

		// compute per-triangle geometry in parallel
		tbb::parallel_for(
			tbb::blocked_range<uint32_t>(0, static_cast<uint32_t>(mesh.triangles.size())),
			[&](const tbb::blocked_range<uint32_t>& r)
			{
				for (uint32_t triangleIdx = r.begin(); triangleIdx != r.end(); triangleIdx++)
				{
					const glm::uvec3 indices = mesh.triangles[triangleIdx];
					const glm::vec3 v0 = mesh.vertices[indices.x];
					const glm::vec3 v1 = mesh.vertices[indices.y];
					const glm::vec3 v2 = mesh.vertices[indices.z];
					const glm::vec3 cross = glm::cross(v1 - v0, v2 - v0);
					const float crossLength = glm::length(cross);
					const float area = 0.5f * crossLength;

					triangles[triangleIdx] = TriangleData
					{
						.v0 = v0,
						.v1 = v1,
						.v2 = v2,
						.area = area,
						.cumulativeArea = 0.0,
						.longestEdge = std::max(
							glm::distance(v0, v1),
							std::max(glm::distance(v1, v2), glm::distance(v2, v0))),
					};
				}
			},
			tbb::auto_partitioner{}
		);

		// assign cumulative areas in stable triangle order
		for (uint32_t triangleIdx = 0;
			triangleIdx < static_cast<uint32_t>(triangles.size());
			triangleIdx++)
		{
			const float area = triangles[triangleIdx].area;
			if (!std::isfinite(area) || area <= 0.0f)
			{
				throw std::runtime_error("Triangle surface contains a degenerate triangle.");
			}

			surfaceArea += static_cast<double>(area);
			if (!std::isfinite(surfaceArea) ||
				surfaceArea > std::numeric_limits<float>::max())
			{
				throw std::runtime_error("Triangle surface area exceeds float limits.");
			}

			triangles[triangleIdx].cumulativeArea = surfaceArea;
		}
	}

	void SurfaceSampler::SelectPoissonSamples()
	{
		const auto& triangles = storage_->triangles;
		const double surfaceArea = storage_->surfaceArea;
		const Sim::SimParams& params = params_;
		auto& acceptedSamples = storage_->acceptedSamples;
		auto& sampleKeys = storage_->sampleKeys;
		const RegionFilter& regionFilter = storage_->regionFilter;
		uint64_t& N_candidates = storage_->stats.N_candidates;

		// derive candidate and estimated sample counts from surface area
		const double N_estimatedSamplesD = std::ceil(
			surfaceArea /
			(static_cast<double>(minDistance_) * static_cast<double>(minDistance_)));
		N_candidates = SurfaceCandidateCount(
			N_estimatedSamplesD, params.surfaceSamplingCandidateMultiplier);
		const uint32_t N_estimatedSamples = std::max<uint32_t>(
			1,
			static_cast<uint32_t>(N_estimatedSamplesD));

		SampleSpatialHash& spatialHash = storage_->spatialHash.emplace(minDistance_, acceptedSamples);

		// generate and select candidate batches in stable global order
		const uint32_t N_candidateBatch = SurfaceSamplingBatchSize(N_candidates, std::min(
			N_samplingBatch,
			std::max<uint32_t>(1, N_estimatedSamples / SelectionBatchDivisor)));
		std::vector<glm::vec3> candidates(N_candidateBatch);
		std::vector<CellCoord> candidateCells(N_candidateBatch);
		std::vector<uint8_t> isCandidateKept(N_candidateBatch);
		std::vector<uint32_t> cellCandidateIdxs(N_candidateBatch);
		std::vector<uint32_t> cellCandidateBegins(N_candidateBatch + 1);
		std::vector<uint32_t> cellEntryIdxs(N_candidateBatch);
		std::vector<uint32_t> acceptedCellIdxs(N_candidateBatch);
		const uint32_t N_maxBlocks = N_candidateBatch / N_selectionBlock + 1;
		std::vector<uint32_t> blockSampleBegins(N_maxBlocks + 1);
		std::vector<uint32_t> blockCellBegins(N_maxBlocks + 1);

		for (uint64_t candidateBegin = 0; candidateBegin < N_candidates;)
		{
			const uint32_t N_batch = SurfaceSamplingBatchSize(
				N_candidates - candidateBegin, N_candidateBatch);

			// resolve candidates independently into preallocated slots
			tbb::parallel_for(
				tbb::blocked_range<uint32_t>(0, N_batch),
				[&](const tbb::blocked_range<uint32_t>& r)
				{
					for (uint32_t batchIdx = r.begin(); batchIdx != r.end(); batchIdx++)
					{
						// draw three random inputs at the candidate's position in the seeded stream
						const uint64_t streamIdx = 3ull * (candidateBegin + batchIdx);
						const double areaTarget = Random01(params.surfaceSamplingSeed, streamIdx) * surfaceArea;
						const float barycentricScale = std::sqrt(
							static_cast<float>(Random01(params.surfaceSamplingSeed, streamIdx + 1)));
						const float barycentricOffset = static_cast<float>(
							Random01(params.surfaceSamplingSeed, streamIdx + 2));

						// choose a triangle proportional to its surface area
						const auto triangleIt = std::lower_bound(
							triangles.begin(),
							triangles.end(),
							areaTarget,
							[](const TriangleData& triangle, const double target)
							{
								return triangle.cumulativeArea < target;
							});
						const uint32_t triangleIdx = triangleIt == triangles.end()
							? static_cast<uint32_t>(triangles.size() - 1)
							: static_cast<uint32_t>(triangleIt - triangles.begin());

						// sample a uniform position on the selected triangle
						const float b1 = barycentricScale * (1.0f - barycentricOffset);
						const glm::vec3 barycentric
						{
							1.0f - barycentricScale,
							b1,
							barycentricScale - b1,
						};
						candidates[batchIdx] = MakeSurfacePoint(
							triangles[triangleIdx],
							barycentric);
						candidateCells[batchIdx] = spatialHash.CellOf(candidates[batchIdx]);
						isCandidateKept[batchIdx] = static_cast<uint8_t>(regionFilter.Contains(candidates[batchIdx]));
					}
				},
				tbb::auto_partitioner{}
			);

			// collect the candidates inside the sampled region, in candidate order
			const uint32_t N_kept = tbb::parallel_scan(
				tbb::blocked_range<uint32_t>(0, N_batch),
				uint32_t{ 0 },
				[&](const tbb::blocked_range<uint32_t>& r,
					const uint32_t prefix,
					const bool isFinalScan)
				{
					uint32_t keptIdx = prefix;
					for (uint32_t batchIdx = r.begin(); batchIdx != r.end(); batchIdx++)
					{
						if (isCandidateKept[batchIdx] == 0u) { continue; }
						if (isFinalScan) { cellCandidateIdxs[keptIdx] = batchIdx; }
						keptIdx++;
					}
					return keptIdx;
				},
				[](const uint32_t lhs, const uint32_t rhs)
				{
					return lhs + rhs;
				},
				tbb::auto_partitioner{}
			);

			// reserve persistent selection state from the estimated sample count of the sampled region
			if (candidateBegin == 0)
			{
				const uint32_t N_reserve = static_cast<uint32_t>(std::max<uint64_t>(
					1ull,
					static_cast<uint64_t>(N_estimatedSamples) * N_kept / N_batch));
				acceptedSamples.reserve(N_reserve);
				sampleKeys.reserve(N_reserve);
				spatialHash.Reserve(N_reserve);
			}

			// group candidates by phase group and cell, in candidate order within each cell
			tbb::parallel_sort(
				cellCandidateIdxs.begin(),
				cellCandidateIdxs.begin() + N_kept,
				[&](const uint32_t batchIdxA, const uint32_t batchIdxB)
				{
					const CellCoord& cellA = candidateCells[batchIdxA];
					const CellCoord& cellB = candidateCells[batchIdxB];
					return std::make_tuple(PhaseGroup(cellA), cellA.z, cellA.y, cellA.x, batchIdxA) <
						std::make_tuple(PhaseGroup(cellB), cellB.z, cellB.y, cellB.x, batchIdxB);
				});

			// find per-cell candidate ranges with a parallel scan over cell starts
			const auto isCellBegin = [&](const uint32_t sortedIdx)
				{
					return sortedIdx == 0 ||
						candidateCells[cellCandidateIdxs[sortedIdx]] != candidateCells[cellCandidateIdxs[sortedIdx - 1]];
				};
			const uint32_t N_batchCells = tbb::parallel_scan(
				tbb::blocked_range<uint32_t>(0, N_kept),
				uint32_t{ 0 },
				[&](const tbb::blocked_range<uint32_t>& r,
					const uint32_t prefix,
					const bool isFinalScan)
				{
					uint32_t cellIdx = prefix;
					for (uint32_t sortedIdx = r.begin(); sortedIdx != r.end(); sortedIdx++)
					{
						if (!isCellBegin(sortedIdx)) { continue; }
						if (isFinalScan) { cellCandidateBegins[cellIdx] = sortedIdx; }
						cellIdx++;
					}
					return cellIdx;
				},
				[](const uint32_t lhs, const uint32_t rhs)
				{
					return lhs + rhs;
				},
				tbb::auto_partitioner{}
			);
			cellCandidateBegins[N_batchCells] = N_kept;

			// find per-phase-group cell ranges by binary search over the phase-group-major cell order
			std::array<uint32_t, N_phaseGroups + 1> phaseGroupCellBegins{};
			for (uint32_t phaseGroup = 0; phaseGroup <= N_phaseGroups; phaseGroup++)
			{
				phaseGroupCellBegins[phaseGroup] = static_cast<uint32_t>(std::lower_bound(
					cellCandidateBegins.begin(),
					cellCandidateBegins.begin() + N_batchCells,
					phaseGroup,
					[&](const uint32_t sortedIdx, const uint32_t targetPhaseGroup)
					{
						return PhaseGroup(candidateCells[cellCandidateIdxs[sortedIdx]]) < targetPhaseGroup;
					}) - cellCandidateBegins.begin());
			}

			// find the largest per-cell candidate count of the batch
			const uint32_t N_maxCellCandidates = tbb::parallel_reduce(
				tbb::blocked_range<uint32_t>(0, N_batchCells),
				uint32_t{ 0 },
				[&](const tbb::blocked_range<uint32_t>& r, uint32_t N_max)
				{
					for (uint32_t cellIdx = r.begin(); cellIdx != r.end(); cellIdx++)
					{
						N_max = std::max(N_max, cellCandidateBegins[cellIdx + 1] - cellCandidateBegins[cellIdx]);
					}
					return N_max;
				},
				[](const uint32_t lhs, const uint32_t rhs)
				{
					return std::max(lhs, rhs);
				},
				tbb::auto_partitioner{}
			);

			// select one candidate per cell and round, sweeping phase groups in alternating order per batch
			const bool isPhaseGroupOrderReversed = (candidateBegin / N_candidateBatch) % 2 == 1;
			for (uint32_t candidateRound = 0; candidateRound < N_maxCellCandidates; candidateRound++)
			{
				for (uint32_t phaseGroupStep = 0; phaseGroupStep < N_phaseGroups; phaseGroupStep++)
				{
					const uint32_t phaseGroup = isPhaseGroupOrderReversed
						? N_phaseGroups - 1 - phaseGroupStep
						: phaseGroupStep;

					const uint32_t sweepBegin = phaseGroupCellBegins[phaseGroup];
					const uint32_t sweepEnd = phaseGroupCellBegins[phaseGroup + 1];
					const uint32_t N_blocks = (sweepEnd - sweepBegin + N_selectionBlock - 1) / N_selectionBlock;

					// test one phase group in parallel against the read-only sample hash,
					// every block collects its accepted cells in stable cell order
					tbb::parallel_for(
						tbb::blocked_range<uint32_t>(0, N_blocks),
						[&](const tbb::blocked_range<uint32_t>& r)
						{
							for (uint32_t blockIdx = r.begin(); blockIdx != r.end(); blockIdx++)
							{
								const uint32_t blockBegin = sweepBegin + blockIdx * N_selectionBlock;
								const uint32_t blockEnd = std::min(sweepEnd, blockBegin + N_selectionBlock);
								uint32_t N_blockAccepted = 0;
								uint32_t N_blockNewCells = 0;

								for (uint32_t sweepIdx = blockBegin; sweepIdx < blockEnd; sweepIdx++)
								{
									const uint32_t cellIdx = sweepIdx;
									const uint32_t sortedIdx = cellCandidateBegins[cellIdx] + candidateRound;
									if (sortedIdx >= cellCandidateBegins[cellIdx + 1]) { continue; }

									const uint32_t batchIdx = cellCandidateIdxs[sortedIdx];
									const glm::vec3& candidate = candidates[batchIdx];
									const bool hasDistanceConflict = spatialHash.AnyNearby(
										candidate,
										minDistance_,
										[&](const uint32_t sampleIdx)
										{
											return SurfaceDistance(
												candidate,
												acceptedSamples[sampleIdx]) < minDistance_;
										});
									if (hasDistanceConflict) { continue; }

									cellEntryIdxs[cellIdx] = spatialHash.FindCellEntry(candidateCells[batchIdx]);
									if (cellEntryIdxs[cellIdx] == InvalidCellEntryIdx) { N_blockNewCells++; }
									acceptedCellIdxs[blockBegin - sweepBegin + N_blockAccepted] = cellIdx;
									N_blockAccepted++;
								}

								blockSampleBegins[blockIdx + 1] = N_blockAccepted;
								blockCellBegins[blockIdx + 1] = N_blockNewCells;
							}
						},
						tbb::auto_partitioner{}
					);

					// turn the per-block counts into sample and new cell entry offsets
					blockSampleBegins[0] = 0;
					blockCellBegins[0] = 0;
					for (uint32_t blockIdx = 0; blockIdx < N_blocks; blockIdx++)
					{
						blockSampleBegins[blockIdx + 1] += blockSampleBegins[blockIdx];
						blockCellBegins[blockIdx + 1] += blockCellBegins[blockIdx];
					}

					const uint32_t N_accepted = blockSampleBegins[N_blocks];
					if (N_accepted == 0) { continue; }

					const uint32_t sampleBegin = static_cast<uint32_t>(acceptedSamples.size());
					const uint32_t N_cellsBegin = spatialHash.CellCount();
					if (N_accepted > Sim::MaxLocalParticleCount - sampleBegin)
					{
						throw std::runtime_error("Surface sample count exceeds the local particle limit.");
					}
					acceptedSamples.resize(sampleBegin + N_accepted);
					sampleKeys.resize(sampleBegin + N_accepted);
					spatialHash.ResizeForInsert(sampleBegin + N_accepted, N_cellsBegin + blockCellBegins[N_blocks]);

					// inserts the accepted candidates of one block, each into a different cell
					const auto insertBlock = [&](const uint32_t blockIdx)
						{
							const uint32_t N_blockAccepted =
								blockSampleBegins[blockIdx + 1] - blockSampleBegins[blockIdx];
							uint32_t sampleIdx = sampleBegin + blockSampleBegins[blockIdx];
							uint32_t newCellEntryIdx = N_cellsBegin + blockCellBegins[blockIdx];

							for (uint32_t acceptedIdx = 0; acceptedIdx < N_blockAccepted; acceptedIdx++)
							{
								const uint32_t cellIdx = acceptedCellIdxs[blockIdx * N_selectionBlock + acceptedIdx];
								const uint32_t batchIdx =
									cellCandidateIdxs[cellCandidateBegins[cellIdx] + candidateRound];
								const bool isNewCell = cellEntryIdxs[cellIdx] == InvalidCellEntryIdx;

								acceptedSamples[sampleIdx] = candidates[batchIdx];
								sampleKeys[sampleIdx] = candidateBegin + batchIdx;
								spatialHash.InsertConcurrent(
									sampleIdx,
									candidateCells[batchIdx],
									isNewCell ? newCellEntryIdx++ : cellEntryIdxs[cellIdx],
									isNewCell);
								sampleIdx++;
							}
						};

					// insert the accepted candidates, in parallel for a large enough count
					if (N_accepted < N_parallelInsertMin)
					{
						for (uint32_t blockIdx = 0; blockIdx < N_blocks; blockIdx++) { insertBlock(blockIdx); }
						continue;
					}
					tbb::parallel_for(
						tbb::blocked_range<uint32_t>(0, N_blocks),
						[&](const tbb::blocked_range<uint32_t>& r)
						{
							for (uint32_t blockIdx = r.begin(); blockIdx != r.end(); blockIdx++)
							{
								insertBlock(blockIdx);
							}
						},
						tbb::auto_partitioner{}
					);
				}
			}

			candidateBegin += N_batch;
		}

		storage_->stats.N_initialSamples = static_cast<uint32_t>(acceptedSamples.size());
	}

	SurfaceSampler::SurfaceSampler(
		const TriangleSurfaceMesh& mesh,
		const Sim::SimParams& params,
		const float minDistance,
		const float maxDistance,
		const float coverageProbeSpacing)
		:
		storage_(std::make_unique<Storage>())
		, params_(params)
		, minDistance_(minDistance)
		, maxDistance_(maxDistance)
		, coverageProbeSpacing_(coverageProbeSpacing)
	{
		PreprocessMesh(mesh);
	}

	SurfaceSampler::~SurfaceSampler() = default;

	void SurfaceSampler::RepairCoverage()
	{
		const auto& triangles = storage_->triangles;
		auto& acceptedSamples = storage_->acceptedSamples;
		auto& sampleKeys = storage_->sampleKeys;
		const RegionFilter& regionFilter = storage_->regionFilter;
		const uint64_t N_candidates = storage_->stats.N_candidates;

		// count barycentric coverage probes per triangle with checked uint64 totals
		std::vector<uint32_t> triangleSubdivisions(triangles.size());
		std::vector<uint64_t> triangleProbeBegins(triangles.size() + 1, 0);
		for (uint32_t triangleIdx = 0;
			triangleIdx < static_cast<uint32_t>(triangles.size());
			triangleIdx++)
		{
			triangleSubdivisions[triangleIdx] = SurfaceCoverageSubdivisions(
				triangles[triangleIdx].longestEdge, coverageProbeSpacing_);
			triangleProbeBegins[triangleIdx + 1] = AddSurfaceCoverageProbes(
				triangleProbeBegins[triangleIdx], triangleSubdivisions[triangleIdx]);
		}
		const uint64_t N_probes = triangleProbeBegins.back();
		storage_->stats.N_coverageProbes = N_probes;

		// reserve probe spacing as the continuous coverage error budget
		const float probeTargetDistance = std::max(
			minDistance_,
			maxDistance_ - coverageProbeSpacing_);
		uint32_t& N_repairs = storage_->stats.N_coverageRepairs;
		N_repairs = 0;

		// query and extend the spatial hash built by the Poisson selection
		SampleSpatialHash& spatialHash = *storage_->spatialHash;

		// locates a probe in stable triangle and barycentric lattice order
		const auto locateProbe = [&](const uint64_t probeIdx) -> ProbeLatticePoint
			{
				ProbeLatticePoint point;
				point.triangleIdx = static_cast<uint32_t>(std::upper_bound(
					triangleProbeBegins.begin(),
					triangleProbeBegins.end(),
					probeIdx) - triangleProbeBegins.begin() - 1);
				point.N_subdivisions = triangleSubdivisions[point.triangleIdx];

				// binary search for the last row starting at or before the lattice index
				const uint64_t latticeIdx = probeIdx - triangleProbeBegins[point.triangleIdx];
				uint32_t rowHigh = point.N_subdivisions;
				while (point.i < rowHigh)
				{
					const uint32_t rowMid = point.i + (rowHigh - point.i + 1) / 2;
					if (ProbeRowBegin(point.N_subdivisions, rowMid) <= latticeIdx) { point.i = rowMid; }
					else { rowHigh = rowMid - 1; }
				}
				point.j = static_cast<uint32_t>(latticeIdx - ProbeRowBegin(point.N_subdivisions, point.i));
				return point;
			};

		// tests a probe against the accepted samples within the probe target distance
		const auto isProbeCovered = [&](const glm::vec3& probe)
			{
				return spatialHash.AnyNearby(
					probe,
					probeTargetDistance,
					[&](const uint32_t sampleIdx)
					{
						return SurfaceDistance(
							probe,
							acceptedSamples[sampleIdx]) <= probeTargetDistance;
					});
			};

		// generate and repair coverage probes in bounded batches
		tbb::enumerable_thread_specific<std::vector<uint64_t>> uncoveredProbeIdxsLocal;
		std::vector<uint64_t> uncoveredProbeIdxs;
		for (uint64_t probeBegin = 0; probeBegin < N_probes;)
		{
			const uint64_t probeEnd = probeBegin + SurfaceSamplingBatchSize(
				N_probes - probeBegin, N_samplingBatch);

			// generate and query one probe batch in parallel against the read-only sample hash
			tbb::parallel_for(
				tbb::blocked_range<uint64_t>(probeBegin, probeEnd),
				[&](const tbb::blocked_range<uint64_t>& r)
				{
					std::vector<uint64_t>& uncoveredProbeIdxsThread = uncoveredProbeIdxsLocal.local();
					ProbeLatticePoint point = locateProbe(r.begin());

					for (uint64_t probeIdx = r.begin(); probeIdx != r.end(); probeIdx++)
					{
						const glm::vec3 probe = MakeProbe(triangles[point.triangleIdx], point);
						if (regionFilter.Contains(probe) && !isProbeCovered(probe))
						{
							uncoveredProbeIdxsThread.push_back(probeIdx);
						}

						// advance to the next lattice point, row, or triangle
						if (++point.j <= point.N_subdivisions - point.i) { continue; }
						point.j = 0;
						if (++point.i <= point.N_subdivisions) { continue; }
						point.i = 0;
						if (++point.triangleIdx < static_cast<uint32_t>(triangles.size()))
						{
							point.N_subdivisions = triangleSubdivisions[point.triangleIdx];
						}
					}
				},
				tbb::auto_partitioner{}
			);

			// collect uncovered probes of the batch in stable probe order
			uncoveredProbeIdxs.clear();
			for (std::vector<uint64_t>& uncoveredProbeIdxsThread : uncoveredProbeIdxsLocal)
			{
				uncoveredProbeIdxs.insert(
					uncoveredProbeIdxs.end(),
					uncoveredProbeIdxsThread.begin(),
					uncoveredProbeIdxsThread.end());
				uncoveredProbeIdxsThread.clear();
			}
			tbb::parallel_sort(uncoveredProbeIdxs.begin(), uncoveredProbeIdxs.end());

			// recheck and insert repairs in stable probe order
			for (const uint64_t probeIdx : uncoveredProbeIdxs)
			{
				const ProbeLatticePoint point = locateProbe(probeIdx);
				const glm::vec3 probe = MakeProbe(triangles[point.triangleIdx], point);
				if (isProbeCovered(probe)) { continue; }
				if (acceptedSamples.size() >= Sim::MaxLocalParticleCount)
				{
					throw std::runtime_error("Repaired surface sample count exceeds the local particle limit.");
				}

				const uint32_t sampleIdx = static_cast<uint32_t>(acceptedSamples.size());
				acceptedSamples.push_back(probe);
				sampleKeys.push_back(N_candidates + probeIdx);
				spatialHash.Insert(sampleIdx);
				N_repairs++;
			}

			probeBegin = probeEnd;
		}
	}

	void SurfaceSampler::ValidateSamples()
	{
		const auto& acceptedSamples = storage_->acceptedSamples;

		// validate the final sample count and generated sample data
		if (acceptedSamples.empty() && !storage_->regionFilter.isActive)
		{
			throw std::runtime_error("Surface sampling produced no samples.");
		}
		if (acceptedSamples.size() > Sim::MaxLocalParticleCount)
		{
			throw std::runtime_error("Surface sample count exceeds the local particle limit.");
		}

		// validate generated sample positions
		for (const glm::vec3& sample : acceptedSamples)
		{
			if (!IsFinite(sample))
			{
				throw std::runtime_error("Surface sampling produced a non-finite sample position.");
			}
		}
	}

	SurfaceSamplingResult SurfaceSampler::Sample(const SurfaceSamplingRegion* const region)
	{
		storage_->stats = {};
		storage_->stats.surfaceArea = static_cast<float>(storage_->surfaceArea);
		storage_->acceptedSamples.clear();
		storage_->sampleKeys.clear();

		// grow the sampling region by the margin
		storage_->regionFilter = {};
		if (region)
		{
			const float margin = RegionMarginMinDistances * minDistance_;
			storage_->regionFilter = RegionFilter
			{
				.isActive = true,
				.min = region->min - margin,
				.max = region->max + margin,
				.meshCenter = region->meshCenter,
				.meshOrientation = region->meshOrientation,
			};
		}

		// generate and select the initial Poisson sample set
		SelectPoissonSamples();

		// detect and repair remaining surface coverage gaps
		RepairCoverage();
		storage_->spatialHash.reset();
		ValidateSamples();

		SurfaceSamplingResult result;
		result.stats = storage_->stats;
		result.acceptedSamples = std::move(storage_->acceptedSamples);
		result.sampleKeys = std::move(storage_->sampleKeys);
		result.N_sampleKeys = result.stats.N_candidates + result.stats.N_coverageProbes;
		return result;
	}

} // namespace Scene
