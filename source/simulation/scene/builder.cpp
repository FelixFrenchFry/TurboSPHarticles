// builder.cpp

// external
#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <glm/geometric.hpp>
#include <glm/mat3x3.hpp>
#include <glm/matrix.hpp>
#include <glm/vec3.hpp>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include <tbb/blocked_range.h>
#include <tbb/blocked_range3d.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>

// internal
#include "source/base/helpers.h"
#include "source/simulation/core/solver_constants.h"
#include "geometry/surface_sampling.h"
#include "builder.h"
#include "scenario_json.h"



using namespace Scene;

namespace
{
	// longest triangle edge in fluid particle sizes before distributed mesh sampling splits it
	constexpr float MESH_SAMPLING_MAX_TRIANGLE_EDGE_PARTICLE_SIZES = 64.0f;

	// uniform fallback when coefficient pass cannot compute a valid sum
	float DefaultBoundaryPsiB(const Sim::SimParams& params)
	{
		return params.massB;
	}

	float DefaultBoundaryVolB(const Sim::SimParams& params)
	{
		return params.restDensity > 0.0f
			? (DefaultBoundaryPsiB(params) / params.restDensity)
			: 0.0f;
	}

	// scalar kernel weight for boundary coefficient sums
	float KernelWeight_CubicSpline(
		const float dx, const float dy, const float dz,
		const float particleSizeInvF, const float kernelRadiusSqu,
		const float cubicSplineAlpha)
	{
		constexpr float ZERO_EQU_LIM_F = 1e-7f;

		const float distSqu = std::fmaf(dx, dx, std::fmaf(dy, dy, dz * dz));

		if (distSqu >= kernelRadiusSqu) [[unlikely]]
		{
			return 0.0f;
		}

		if (distSqu < ZERO_EQU_LIM_F) [[unlikely]]
		{
			return 4.0f * cubicSplineAlpha;
		}

		const float dist = std::sqrt(distSqu);
		const float distNorm = dist * particleSizeInvF;

		const float t1 = std::max(1.0f - distNorm, 0.0f);
		const float t2 = std::max(2.0f - distNorm, 0.0f);
		const float t1_2 = t1 * t1;
		const float t2_2 = t2 * t2;
		const float t1_3 = t1_2 * t1;
		const float t2_3 = t2_2 * t2;

		return cubicSplineAlpha * (t2_3 - 4.0f * t1_3);
	}

	float Dot(
		const glm::vec3& a,
		const glm::vec3& b)
	{
		return a.x * b.x + a.y * b.y + a.z * b.z;
	}

	bool IsFinite(const glm::vec3& value)
	{
		return std::isfinite(value.x) &&
			std::isfinite(value.y) &&
			std::isfinite(value.z);
	}

	bool IsFinite(const glm::mat3& value)
	{
		for (uint32_t column = 0; column < 3; column++)
		{
			if (!IsFinite(value[column])) { return false; }
		}
		return true;
	}

	bool IsRotationMatrix(const glm::mat3& orientation)
	{
		constexpr float tolerance = 1e-4f;
		const glm::vec3 xAxis = orientation[0];
		const glm::vec3 yAxis = orientation[1];
		const glm::vec3 zAxis = orientation[2];

		return std::abs(glm::dot(xAxis, xAxis) - 1.0f) <= tolerance &&
			std::abs(glm::dot(yAxis, yAxis) - 1.0f) <= tolerance &&
			std::abs(glm::dot(zAxis, zAxis) - 1.0f) <= tolerance &&
			std::abs(glm::dot(xAxis, yAxis)) <= tolerance &&
			std::abs(glm::dot(xAxis, zAxis)) <= tolerance &&
			std::abs(glm::dot(yAxis, zAxis)) <= tolerance &&
			std::abs(glm::dot(glm::cross(xAxis, yAxis), zAxis) - 1.0f) <= tolerance;
	}

	uint64_t ParticleCountBox(
		const uint32_t N_u,
		const uint32_t N_v,
		const uint32_t N_w,
		const char* const context)
	{
		return Sim::CheckedParticleMultiply(
			Sim::CheckedParticleMultiply(N_u, N_v, context),
			N_w,
			context);
	}

} // namespace anonymous

uint64_t Scene::GlobalLatticeParticleId(
	const uint64_t base,
	const uint32_t N_u,
	const uint32_t N_v,
	const uint32_t iu,
	const uint32_t jv,
	const uint32_t kw,
	const char* const context)
{
	const uint64_t row = Sim::CheckedParticleAdd(
		Sim::CheckedParticleMultiply(N_v, kw, context), jv, context);
	const uint64_t localIdx = Sim::CheckedParticleAdd(
		Sim::CheckedParticleMultiply(row, N_u, context), iu, context);
	return Sim::CheckedParticleId(base, localIdx, context);
}

void ScenarioMgr::ComputeBoundaryCoefficients(
	Sync::BoundaryParticles& particlesB,
	const Sim::SimParams& params,
	const uint32_t beginB,
	const uint32_t endB)
{
	ComputeParticleCoefficients(
		particlesB.xPos, particlesB.yPos, particlesB.zPos,
		particlesB.volB, particlesB.psiB, particlesB.N_,
		params, beginB, endB);
}

void ScenarioMgr::ComputeRigidCoefficients(
	Sync::RigidParticles& particlesR,
	const Sim::SimParams& params,
	const uint32_t beginR,
	const uint32_t endR)
{
	ComputeParticleCoefficients(
		particlesR.xPosRel, particlesR.yPosRel, particlesR.zPosRel,
		particlesR.volR, particlesR.psiR, particlesR.N_,
		params, beginR, endR);
}

void ScenarioMgr::ComputeParticleCoefficients(
	const std::vector<float>& xPos,
	const std::vector<float>& yPos,
	const std::vector<float>& zPos,
	std::vector<float>& vol,
	std::vector<float>& psi,
	const uint32_t N,
	const Sim::SimParams& params,
	const uint32_t begin,
	const uint32_t end)
{
	// temp cell coordinate of the sorted boundary neighbor search
	struct CellCoord
	{
		int32_t x = 0;
		int32_t y = 0;
		int32_t z = 0;

		bool operator==(const CellCoord&) const = default;
	};

	const auto makeCellCoord =
		[](const float x, const float y, const float z, const float cellSizeInv) -> CellCoord
		{
			return CellCoord
			{
				.x = static_cast<int32_t>(std::floor(x * cellSizeInv)),
				.y = static_cast<int32_t>(std::floor(y * cellSizeInv)),
				.z = static_cast<int32_t>(std::floor(z * cellSizeInv)),
			};
		};

	assert(begin <= end);
	assert(end <= N);
	if (begin == end) { return; }

	const float defaultVol = DefaultBoundaryVolB(params);
	const float defaultPsi = DefaultBoundaryPsiB(params);
	vol.resize(N);
	psi.resize(N);

	// keep coefficients valid if params are incomplete
	if (params.particleSizeF <= 0.0f ||
		params.particleSizeInvF <= 0.0f ||
		params.kernelRadius <= 0.0f ||
		params.kernelRadiusSqu <= 0.0f ||
		params.gridCellSizeRatio <= 0.0f ||
		params.restDensity <= 0.0f)
	{
		std::fill(vol.begin() + begin, vol.begin() + end, defaultVol);
		std::fill(psi.begin() + begin, psi.begin() + end, defaultPsi);
		return;
	}

	const float cellSize = params.kernelRadius * params.gridCellSizeRatio;
	if (cellSize <= 0.0f)
	{
		std::fill(vol.begin() + begin, vol.begin() + end, defaultVol);
		std::fill(psi.begin() + begin, psi.begin() + end, defaultPsi);
		return;
	}

	// same cell-reach rule as cell-linked list neighbor search
	const float querySpanCells = params.kernelRadius / cellSize;
	const int32_t cellQueryReach = std::max<int32_t>(
		1,
		static_cast<int32_t>(std::ceil(std::max(0.0f, querySpanCells - 1e-6f))));
	const float cellSizeInv = 1.0f / cellSize;
	const uint32_t N_compute = end - begin;
	const Sim::SolverConstants solverConstants = Sim::BuildSolverConstants(params.particleSizeF, params.restDensity);

	std::vector<CellCoord> cellCoords(N_compute);
	std::vector<uint32_t> sortedLocalIdxs(N_compute);

	// compute particle cells in parallel
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_compute),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			for (uint32_t localIdx = r.begin(); localIdx != r.end(); localIdx++)
			{
				const uint32_t i = begin + localIdx;
				cellCoords[localIdx] = makeCellCoord(
					xPos[i],
					yPos[i],
					zPos[i],
					cellSizeInv);
				sortedLocalIdxs[localIdx] = localIdx;
			}
		},
		tbb::auto_partitioner{}
	);

	// sort particles by z, y, x cell, in particle order within each cell
	const auto isCellLess = [](const CellCoord& cellA, const CellCoord& cellB)
		{
			return std::tie(cellA.z, cellA.y, cellA.x) < std::tie(cellB.z, cellB.y, cellB.x);
		};
	tbb::parallel_sort(
		sortedLocalIdxs.begin(),
		sortedLocalIdxs.end(),
		[&](const uint32_t localIdxA, const uint32_t localIdxB)
		{
			const CellCoord& cellA = cellCoords[localIdxA];
			const CellCoord& cellB = cellCoords[localIdxB];
			return std::tie(cellA.z, cellA.y, cellA.x, localIdxA) <
				std::tie(cellB.z, cellB.y, cellB.x, localIdxB);
		});

	// finds the contiguous range of an x row of cells in the sorted particle order
	const auto findCellRowRange =
		[&](const CellCoord& firstCell, const CellCoord& lastCell) -> std::pair<uint32_t, uint32_t>
		{
			const auto first = std::lower_bound(
				sortedLocalIdxs.begin(),
				sortedLocalIdxs.end(),
				firstCell,
				[&](const uint32_t localIdx, const CellCoord& target)
				{
					return isCellLess(cellCoords[localIdx], target);
				});
			const auto last = std::upper_bound(
				first,
				sortedLocalIdxs.end(),
				lastCell,
				[&](const CellCoord& target, const uint32_t localIdx)
				{
					return isCellLess(target, cellCoords[localIdx]);
				});
			return {
				static_cast<uint32_t>(first - sortedLocalIdxs.begin()),
				static_cast<uint32_t>(last - sortedLocalIdxs.begin()) };
		};

	// compute non-uniform boundary contribution coefficients for all boundary particles
	tbb::parallel_for(
		tbb::blocked_range<uint32_t>(0, N_compute),
		[&](const tbb::blocked_range<uint32_t>& r)
		{
			// neighbor cell row ranges, reused across consecutive particles of the same cell
			std::vector<std::pair<uint32_t, uint32_t>> nbrRowRanges;
			CellCoord nbrRangesCell{};

			for (uint32_t sortedIdx = r.begin(); sortedIdx != r.end(); sortedIdx++)
			{
				const uint32_t i = begin + sortedLocalIdxs[sortedIdx];
				const CellCoord baseCell = cellCoords[sortedLocalIdxs[sortedIdx]];
				if (nbrRowRanges.empty() || baseCell != nbrRangesCell)
				{
					nbrRowRanges.clear();
					for (int32_t dz = -cellQueryReach; dz <= cellQueryReach; dz++)
					{
						for (int32_t dy = -cellQueryReach; dy <= cellQueryReach; dy++)
						{
							nbrRowRanges.push_back(findCellRowRange(
								CellCoord
								{
									.x = baseCell.x - cellQueryReach,
									.y = baseCell.y + dy,
									.z = baseCell.z + dz,
								},
								CellCoord
								{
									.x = baseCell.x + cellQueryReach,
									.y = baseCell.y + dy,
									.z = baseCell.z + dz,
								}));
						}
					}
					nbrRangesCell = baseCell;
				}

				float sumW = 0.0f;
				for (const auto& [nbrSortedBegin, nbrSortedEnd] : nbrRowRanges)
				{
					for (uint32_t nbrSortedIdx = nbrSortedBegin; nbrSortedIdx < nbrSortedEnd; nbrSortedIdx++)
					{
						const uint32_t j = begin + sortedLocalIdxs[nbrSortedIdx];
						sumW += KernelWeight_CubicSpline(
							xPos[i] - xPos[j],
							yPos[i] - yPos[j],
							zPos[i] - zPos[j],
							solverConstants.sizeInvF, params.kernelRadiusSqu,
							solverConstants.cubicSplineAlpha);
					}
				}

				if (sumW > 0.0f && std::isfinite(sumW))
				{
					// boundary volume from inverse boundary sample density
					vol[i] = 1.0f / sumW;
					psi[i] = params.restDensity * vol[i];
				}
				else
				{
					vol[i] = defaultVol;
					psi[i] = defaultPsi;
				}
			}
		},
		tbb::auto_partitioner{}
	);
}

void ScenarioMgr::BeginBuildRegion(
	const glm::vec3& min, const glm::vec3& max,
	std::function<bool(const glm::vec3&)> regionFilter,
	MeshSamplingRouting samplingRouting)
{
	buildRegionMin_ = min;
	buildRegionMax_ = max;
	buildRegionFilter_ = std::move(regionFilter);
	samplingRouting_ = std::move(samplingRouting);
	hasBuildRegion_ = true;

	N_builtGlobalF_ = 0;
	N_builtGlobalB_ = 0;
	N_builtGlobalR_ = 0;

	meshIdBeginB_.reset();
}

void ScenarioMgr::EndBuildRegion()
{
	hasBuildRegion_ = false;
	buildRegionFilter_ = {};
	samplingRouting_ = {};
}

void ScenarioMgr::FinalizeBuild(Sync::UniversalSimState& state, const Sim::SimParams& params)
{
	// derive per-particle volume and pseudo-mass for all boundary particles
	ComputeBoundaryCoefficients(state.particlesB, params, 0, state.particlesB.N_);

	if (!hasBuildRegion_)
	{
		N_builtGlobalF_ = state.particlesF.N_;
		N_builtGlobalB_ = state.particlesB.N_;
		N_builtGlobalR_ = state.particlesR.N_;
	}
}

bool ScenarioMgr::IsInsideBuildRegion(const glm::vec3& pos) const
{
	if (!hasBuildRegion_) { return true; }

	return pos.x >= buildRegionMin_.x && pos.x <= buildRegionMax_.x
		&& pos.y >= buildRegionMin_.y && pos.y <= buildRegionMax_.y
		&& pos.z >= buildRegionMin_.z && pos.z <= buildRegionMax_.z
		&& (!buildRegionFilter_ || buildRegionFilter_(pos));
}

std::array<std::pair<uint32_t, uint32_t>, 3> ScenarioMgr::BuildRegionLatticeRanges(
	const glm::vec3& origin,
	const std::array<glm::vec3, 3>& axes,
	const std::array<float, 3>& offsets,
	const float step,
	const float margin,
	const std::array<uint32_t, 3>& counts) const
{
	std::array<std::pair<uint32_t, uint32_t>, 3> ranges{};
	for (int axis = 0; axis < 3; axis++) { ranges[axis] = { 0u, counts[axis] }; }
	if (!hasBuildRegion_ || !(step > 0.0f)) { return ranges; }

	// the generator applies no jitter for a nonpositive amplitude
	const double reach = std::max(0.0f, margin);

	const glm::dmat3 latticeToWorld{ glm::dvec3{ axes[0] }, glm::dvec3{ axes[1] }, glm::dvec3{ axes[2] } };
	const double determinant = glm::determinant(latticeToWorld);
	if (!std::isfinite(determinant) || std::abs(determinant) < 1e-12) { return ranges; }
	const glm::dmat3 worldToLattice = glm::inverse(latticeToWorld);

	// world bounds of the lattice, padded by the margin and one step
	glm::dvec3 latticeMin(std::numeric_limits<double>::infinity());
	glm::dvec3 latticeMax(-std::numeric_limits<double>::infinity());
	for (int corner = 0; corner < 8; corner++)
	{
		glm::dvec3 world(origin);
		for (int axis = 0; axis < 3; axis++)
		{
			const double pad = reach + static_cast<double>(step);
			const double coord = (corner & (1 << axis))
				? offsets[axis] + (static_cast<double>(counts[axis]) - 1.0) * step + pad
				: offsets[axis] - pad;
			world += glm::dvec3(axes[axis]) * coord;
		}
		latticeMin = glm::min(latticeMin, world);
		latticeMax = glm::max(latticeMax, world);
	}

	// the region clamped to the lattice bounds, finite also where the region is open at the global domain faces
	const glm::dvec3 regionMin = glm::max(glm::dvec3(buildRegionMin_), latticeMin);
	const glm::dvec3 regionMax = glm::min(glm::dvec3(buildRegionMax_), latticeMax);
	if (regionMin.x > regionMax.x || regionMin.y > regionMax.y || regionMin.z > regionMax.z)
	{
		// the lattice lies outside the region
		for (int axis = 0; axis < 3; axis++) { ranges[axis] = { 0u, 0u }; }
		return ranges;
	}

	// lattice coordinates of the region corners, the region maps into their bounding box
	glm::dvec3 coordMin(std::numeric_limits<double>::infinity());
	glm::dvec3 coordMax(-std::numeric_limits<double>::infinity());
	for (int corner = 0; corner < 8; corner++)
	{
		const glm::dvec3 world(
			(corner & 1) ? regionMax.x : regionMin.x,
			(corner & 2) ? regionMax.y : regionMin.y,
			(corner & 4) ? regionMax.z : regionMin.z);
		const glm::dvec3 coord = worldToLattice * (world - glm::dvec3(origin));
		coordMin = glm::min(coordMin, coord);
		coordMax = glm::max(coordMax, coord);
	}

	// one extra index per side covers clamped positions and rounding
	for (int axis = 0; axis < 3; axis++)
	{
		const double first = std::floor((coordMin[axis] - reach - offsets[axis]) / step) - 1.0;
		const double last = std::ceil((coordMax[axis] + reach - offsets[axis]) / step) + 1.0;
		if (!std::isfinite(first) || !std::isfinite(last)) { continue; }

		const double count = static_cast<double>(counts[axis]);
		const uint32_t begin = static_cast<uint32_t>(std::clamp(first, 0.0, count));
		const uint32_t end = static_cast<uint32_t>(std::clamp(last + 1.0, 0.0, count));
		ranges[axis] = { begin, std::max(begin, end) };
	}
	return ranges;
}

void ScenarioMgr::BuildBoundaryContainer_OBB(const OBB& box,
											 Sync::UniversalSimState& dst,
											 const Sim::SimParams& params)
{
	if (params.boundaryLayers <= 0) { return; }

	const float sizeB = params.particleSizeB;
	const float radiusB = params.particleSizeB * 0.5f;

	// max normal offset of the outermost layer
	const float pad = radiusB + (static_cast<float>(params.boundaryLayers) - 1.0f) * sizeB;

	// helper for extending a face in the tangential directions
	auto ExtendFaceUV = [](OBBFace f, float padU, float padV) -> OBBFace
		{
			f.origin -= f.uHat * padU + f.vHat * padV;
			f.uLen += 2.0f * padU;
			f.vLen += 2.0f * padV;
			return f;
		};

	auto faces = GetFacesFromOBB(box);

	// zMin (0), zMax (1) -> no extension
	// xMin (2), xMax (3) -> extended in BOTH tangential directions (u and v)
	faces[2] = ExtendFaceUV(faces[2], pad, pad);
	faces[3] = ExtendFaceUV(faces[3], pad, pad);

	// yMin (4), yMax (5) -> extended ONLY along face.vHat (z for these faces)
	faces[4] = ExtendFaceUV(faces[4], 0.0f, pad);
	faces[5] = ExtendFaceUV(faces[5], 0.0f, pad);

	for (const auto& face : faces)
	{
		BuildBoundaryLayersOnFace(face, dst, params);
	}
}

FluidLattice ScenarioMgr::FluidLatticeOf(const OBB& box, const Sim::SimParams& params) const
{
	const float size = params.particleSizeF;
	const float radius = params.particleSizeF * 0.5f;

	FluidLattice lattice;
	lattice.origin = box.origin;
	lattice.axes = { box.uHat, box.vHat, box.wHat };
	lattice.step = size;

	// inner lengths for centers (shrink by one radius per side)
	const float uLen_i = box.uLen - 2.0f * radius;
	const float vLen_i = box.vLen - 2.0f * radius;
	const float wLen_i = box.wLen - 2.0f * radius;
	if (uLen_i <= 0.0f || vLen_i <= 0.0f || wLen_i <= 0.0f) { return lattice; }

	// number of particles in each direction (inside inner OBB)
	const uint32_t N_u = TilesCount(uLen_i, size);
	const uint32_t N_v = TilesCount(vLen_i, size);
	const uint32_t N_w = TilesCount(wLen_i, size);
	if (N_u <= 0 || N_v <= 0 || N_w <= 0) { return lattice; }
	lattice.counts = { N_u, N_v, N_w };

	// offsets from box planes
	lattice.offsets = {
		radius + StartOffset(uLen_i, size, static_cast<int>(N_u)),
		radius + StartOffset(vLen_i, size, static_cast<int>(N_v)),
		radius + StartOffset(wLen_i, size, static_cast<int>(N_w)) };

	return lattice;
}

void ScenarioMgr::BuildFluidBlock_OBB(const OBB& box,
									  Sync::UniversalSimState& dst,
									  const Sim::SimParams& params,
									  const LatticeCarving* carving)
{
	const float size = params.particleSizeF;
	const float radius = params.particleSizeF * 0.5f;

	const FluidLattice lattice = FluidLatticeOf(box, params);
	const uint32_t N_u = lattice.counts[0];
	const uint32_t N_v = lattice.counts[1];
	const uint32_t N_w = lattice.counts[2];
	if (N_u == 0 || N_v == 0 || N_w == 0) { return; }
	auto& F = dst.particlesF;

	// dense generation index of the first particle, so IDs stay the global scenario indices
	const uint64_t N_base = hasBuildRegion_ ? N_builtGlobalF_ : F.N_;
	const uint64_t N_removed = carving ? carving->RemovedCount() : 0;
	const uint64_t N_add = ParticleCountBox(N_u, N_v, N_w, "Fluid lattice") - N_removed;
	N_builtGlobalF_ = Sim::CheckedParticleAdd(N_base, N_add, "Fluid lattice");

	// offsets from box planes
	const float uOff = lattice.offsets[0];
	const float vOff = lattice.offsets[1];
	const float wOff = lattice.offsets[2];

	// cursor over the carved sites of a row, empty without carving
	const auto RowCursor = [&](const uint32_t jv, const uint32_t kw)
	{
		return carving ? carving->RowCursor(static_cast<uint64_t>(kw) * N_v + jv) : LatticeCarving::Cursor{};
	};

	const float jitAmp = params.jitterFracF * params.particleSizeF;

	// world position of one generated particle, so the region passes below stay consistent
	const auto ParticlePosition = [&](const uint32_t iu, const uint32_t jv,
									  const uint32_t kw, const uint64_t idx) -> glm::vec3
	{
		// position components
		float u = uOff + static_cast<float>(iu) * size;
		float v = vOff + static_cast<float>(jv) * size;
		float w = wOff + static_cast<float>(kw) * size;

		// optionally apply jittering
		if (jitAmp > 0.0f)
		{
			// use (idx * 3 + {0,1,2}) as unique keys for x,y,z jitter
			const uint64_t baseSeed = static_cast<uint64_t>(params.jitterSeedF);

			u += Jitter3D(baseSeed, static_cast<uint64_t>(idx) * 3ull + 0ull, jitAmp);
			v += Jitter3D(baseSeed, static_cast<uint64_t>(idx) * 3ull + 1ull, jitAmp);
			w += Jitter3D(baseSeed, static_cast<uint64_t>(idx) * 3ull + 2ull, jitAmp);
		}

		// clamp to make edge particles remain fully inside the box
		u = std::clamp(u, radius, box.uLen - radius);
		v = std::clamp(v, radius, box.vLen - radius);
		w = std::clamp(w, radius, box.wLen - radius);

		return box.origin
			 + box.uHat * u
			 + box.vHat * v
			 + box.wHat * w;
	};

	// writes one particle into its storage slot, tagged with its global scenario index
	const auto WriteParticle = [&](const uint32_t outIdx, const uint64_t idx, const glm::vec3& pos)
	{
		F.id[outIdx] = idx;

		// use pos for new particle
		F.xPos[outIdx] = pos.x;
		F.yPos[outIdx] = pos.y;
		F.zPos[outIdx] = pos.z;

		// no velocity by default
		F.xVel[outIdx] = 0.0f;
		F.yVel[outIdx] = 0.0f;
		F.zVel[outIdx] = 0.0f;
		F.xVelPred[outIdx] = 0.0f;
		F.yVelPred[outIdx] = 0.0f;
		F.zVelPred[outIdx] = 0.0f;

		// no acceleration by default
		F.xAccPress[outIdx] = 0.0f;
		F.yAccPress[outIdx] = 0.0f;
		F.zAccPress[outIdx] = 0.0f;

		// default pressure, density, etc...
		F.sourceTerm[outIdx] = 0.0f;
		F.diagElem[outIdx] = 0.0f;
		F.pressure[outIdx] = 0.0f;
		F.density[outIdx] = params.restDensity;
	};

	// keep only the generated particles inside the build region
	if (hasBuildRegion_)
	{
		const auto [uRange, vRange, wRange] = BuildRegionLatticeRanges(
			box.origin, { box.uHat, box.vHat, box.wHat }, { uOff, vOff, wOff }, size, jitAmp, { N_u, N_v, N_w });

		// first pass, determine how many particles to keep
		uint64_t N_keep = 0;
		for (uint32_t kw = wRange.first; kw < wRange.second; kw++) // depth
		{
			for (uint32_t jv = vRange.first; jv < vRange.second; jv++) // height
			{
				LatticeCarving::Cursor cursor = RowCursor(jv, kw);
				for (uint32_t iu = uRange.first; iu < uRange.second; iu++) // width
				{
					if (!cursor.Keep(iu)) { continue; }
					const uint64_t idx = GlobalLatticeParticleId(
						N_base, N_u, N_v, iu, jv, kw, "Fluid lattice ID") - cursor.removedBefore;

					if (IsInsideBuildRegion(ParticlePosition(iu, jv, kw, idx)))
					{
						N_keep = Sim::CheckedParticleAdd(N_keep, 1, "Local fluid count");
					}
				}
			}
		}
		if (N_keep == 0) { return; }

		// resize fluid particle data structures according to the kept particle count
		const uint32_t N_localBase = F.N_;
		dst.ResizeFluid(Sim::CheckedParticleAdd(N_localBase, N_keep, "Local fluid append"));

		// second pass, actually add particles
		uint32_t outIdx = N_localBase;
		for (uint32_t kw = wRange.first; kw < wRange.second; kw++) // depth
		{
			for (uint32_t jv = vRange.first; jv < vRange.second; jv++) // height
			{
				LatticeCarving::Cursor cursor = RowCursor(jv, kw);
				for (uint32_t iu = uRange.first; iu < uRange.second; iu++) // width
				{
					if (!cursor.Keep(iu)) { continue; }
					const uint64_t idx = GlobalLatticeParticleId(
						N_base, N_u, N_v, iu, jv, kw, "Fluid lattice ID") - cursor.removedBefore;
					const glm::vec3 pos = ParticlePosition(iu, jv, kw, idx);

					// skip erroneous particles
					if (!IsInsideBuildRegion(pos)) { continue; }

					WriteParticle(outIdx, idx, pos);
					outIdx++;
				}
			}
		}

		return;
	}

	// resize fluid particle data structures according to the new total particle count
	const uint32_t N_localBase = F.N_;
	dst.ResizeFluid(Sim::CheckedParticleAdd(N_localBase, N_add, "Local fluid append"));

	// add particles
	// TODO: remove the condition?
	if (N_w > 0 && N_v > 0 && N_u > 0)
	{
		tbb::parallel_for(
			tbb::blocked_range3d<int>(
				0, static_cast<int>(N_w),
				0, static_cast<int>(N_v),
				0, static_cast<int>(N_u)),
			[&](const tbb::blocked_range3d<int>& r)
			{
				for (int kw = r.pages().begin(); kw != r.pages().end(); kw++) // depth
				{
					for (int jv = r.rows().begin(); jv != r.rows().end(); jv++) // height
					{
						LatticeCarving::Cursor cursor = RowCursor(static_cast<uint32_t>(jv), static_cast<uint32_t>(kw));
						for (int iu = r.cols().begin(); iu != r.cols().end(); iu++) // width
						{
							if (!cursor.Keep(static_cast<uint32_t>(iu))) { continue; }

							// get global index of currently handled particle
							const uint64_t idx = GlobalLatticeParticleId(
								N_base, N_u, N_v,
								static_cast<uint32_t>(iu),
								static_cast<uint32_t>(jv),
								static_cast<uint32_t>(kw),
								"Fluid lattice ID") - cursor.removedBefore;
							const uint32_t localIdx = Sim::CheckedLocalParticleCount(
								idx - N_base, "Fluid lattice local slot");

							WriteParticle(N_localBase + localIdx, idx, ParticlePosition(
								static_cast<uint32_t>(iu),
								static_cast<uint32_t>(jv),
								static_cast<uint32_t>(kw),
								idx));
						}
					}
				}
			},
			tbb::auto_partitioner{}
		);
	}
}

void ScenarioMgr::BuildFluidBlock_OBB_Filtered(const OBB& box,
											   Sync::UniversalSimState& dst,
											   const Sim::SimParams& params,
											   const ParticleKeepPredicate& keep)
{
	const float size = params.particleSizeF;
	const float radius = params.particleSizeF * 0.5f;

	// inner lengths for centers (shrink by one radius per side)
	const float uLen_i = box.uLen - 2.0f * radius;
	const float vLen_i = box.vLen - 2.0f * radius;
	const float wLen_i = box.wLen - 2.0f * radius;
	if (uLen_i <= 0.0f || vLen_i <= 0.0f || wLen_i <= 0.0f) { return; }

	// number of particles in each direction (inside inner OBB)
	const uint32_t N_u = TilesCount(uLen_i, size);
	const uint32_t N_v = TilesCount(vLen_i, size);
	const uint32_t N_w = TilesCount(wLen_i, size);
	if (N_u <= 0 || N_v <= 0 || N_w <= 0) { return; }

	const uint64_t N_candidates = ParticleCountBox(N_u, N_v, N_w, "Filtered fluid lattice");

	// offsets from box planes
	const float uOff = radius + StartOffset(uLen_i, size, static_cast<int>(N_u));
	const float vOff = radius + StartOffset(vLen_i, size, static_cast<int>(N_v));
	const float wOff = radius + StartOffset(wLen_i, size, static_cast<int>(N_w));

	auto& F = dst.particlesF;

	// dense generation index of the first particle, so IDs stay the global scenario indices
	const uint64_t N_base = hasBuildRegion_ ? N_builtGlobalF_ : F.N_;
	(void)N_candidates;
	const float jitAmp = params.jitterFracF * params.particleSizeF;

	// world position of one generated particle, so the region passes below stay consistent
	const auto ParticlePosition = [&](const uint32_t iu, const uint32_t jv,
		const uint32_t kw, const uint64_t idx) -> glm::vec3
	{
		float u = uOff + static_cast<float>(iu) * size;
		float v = vOff + static_cast<float>(jv) * size;
		float w = wOff + static_cast<float>(kw) * size;

		if (jitAmp > 0.0f)
		{
			// use (idx * 3 + {0,1,2}) as unique keys for x,y,z jitter
			const uint64_t baseSeed = static_cast<uint64_t>(params.jitterSeedF);

			u += Jitter3D(baseSeed, static_cast<uint64_t>(idx) * 3ull + 0ull, jitAmp);
			v += Jitter3D(baseSeed, static_cast<uint64_t>(idx) * 3ull + 1ull, jitAmp);
			w += Jitter3D(baseSeed, static_cast<uint64_t>(idx) * 3ull + 2ull, jitAmp);
		}

		u = std::clamp(u, radius, box.uLen - radius);
		v = std::clamp(v, radius, box.vLen - radius);
		w = std::clamp(w, radius, box.wLen - radius);

		return box.origin
			+ box.uHat * u
			+ box.vHat * v
			+ box.wHat * w;
	};

	// first pass, determine both the global filtered count and the local region count
	uint64_t N_keepGlobal = 0;
	uint64_t N_keepLocal = 0;
	for (uint32_t kw = 0; kw < N_w; kw++) // depth
	{
		for (uint32_t jv = 0; jv < N_v; jv++) // height
		{
			for (uint32_t iu = 0; iu < N_u; iu++) // width
			{
				// position components
				float u = uOff + static_cast<float>(iu) * size;
				float v = vOff + static_cast<float>(jv) * size;
				float w = wOff + static_cast<float>(kw) * size;

				// clamp to make edge particles remain fully inside the box
				u = std::clamp(u, radius, box.uLen - radius);
				v = std::clamp(v, radius, box.vLen - radius);
				w = std::clamp(w, radius, box.wLen - radius);

				// apply filter
				if (keep && !keep(u, v, w)) { continue; }

				const uint64_t globalIdx = Sim::CheckedParticleId(
					N_base, N_keepGlobal, "Filtered fluid ID");
				N_keepGlobal = Sim::CheckedParticleAdd(
					N_keepGlobal, 1, "Filtered global fluid count");
				if (!hasBuildRegion_ || IsInsideBuildRegion(
					ParticlePosition(iu, jv, kw, globalIdx)))
				{
					N_keepLocal = Sim::CheckedParticleAdd(
						N_keepLocal, 1, "Filtered local fluid count");
				}
			}
		}
	}
	if (N_keepGlobal == 0) { return; }

	// advance the global count on every rank, even if this rank has no particles in the region
	N_builtGlobalF_ = Sim::CheckedParticleAdd(N_base, N_keepGlobal, "Global fluid count");
	if (N_keepLocal == 0) { return; }

	// resize fluid particle data structures
	const uint32_t N_localBase = F.N_;
	dst.ResizeFluid(Sim::CheckedParticleAdd(N_localBase, N_keepLocal, "Local fluid append"));
	uint32_t outIdx = N_localBase;
	uint64_t acceptedGlobalCount = 0;

	// second pass, actually add particles
	for (uint32_t kw = 0; kw < N_w; kw++) // depth
	{
		for (uint32_t jv = 0; jv < N_v; jv++) // height
		{
			for (uint32_t iu = 0; iu < N_u; iu++) // width
			{
				// position components
				float u = uOff + static_cast<float>(iu) * size;
				float v = vOff + static_cast<float>(jv) * size;
				float w = wOff + static_cast<float>(kw) * size;

				u = std::clamp(u, radius, box.uLen - radius);
				v = std::clamp(v, radius, box.vLen - radius);
				w = std::clamp(w, radius, box.wLen - radius);

				// apply filter
				if (keep && !keep(u, v, w)) { continue; }

				const uint64_t particleId = Sim::CheckedParticleId(
					N_base, acceptedGlobalCount, "Filtered fluid ID");
				const glm::vec3 pos = ParticlePosition(iu, jv, kw, particleId);
				if (hasBuildRegion_ && !IsInsideBuildRegion(pos))
				{
					acceptedGlobalCount++;
					continue;
				}

				F.id[outIdx] = particleId;

				// use pos for new particle
				F.xPos[outIdx] = pos.x;
				F.yPos[outIdx] = pos.y;
				F.zPos[outIdx] = pos.z;

				// no velocity by default
				F.xVel[outIdx] = 0.0f;
				F.yVel[outIdx] = 0.0f;
				F.zVel[outIdx] = 0.0f;
				F.xVelPred[outIdx] = 0.0f;
				F.yVelPred[outIdx] = 0.0f;
				F.zVelPred[outIdx] = 0.0f;

				// no acceleration by default
				F.xAccPress[outIdx] = 0.0f;
				F.yAccPress[outIdx] = 0.0f;
				F.zAccPress[outIdx] = 0.0f;

				// default pressure, density, etc...
				F.sourceTerm[outIdx] = 0.0f;
				F.diagElem[outIdx] = 0.0f;
				F.pressure[outIdx] = 0.0f;
				F.density[outIdx] = params.restDensity;

				outIdx++;
				acceptedGlobalCount++;
			}
		}
	}
	assert(acceptedGlobalCount == N_keepGlobal);
}

void ScenarioMgr::BuildBoundaryBlock_OBB_Hollow(const OBB& box,
											    Sync::UniversalSimState& dst,
											    const Sim::SimParams& params)
{
	if (hasBuildRegion_)
	{
		throw std::runtime_error(
			"Hollow boundary blocks do not support regional generation.");
	}

	const float size = params.particleSizeB;
	const float radius = params.particleSizeB * 0.5f;
	const uint32_t layers = params.boundaryLayers;

	// shrink OBB lengths by radius in all directions, resulting in "inner" lengths
	const float uLen_i = box.uLen - 2.0f * radius;
	const float vLen_i = box.vLen - 2.0f * radius;
	const float wLen_i = box.wLen - 2.0f * radius;
	if (uLen_i <= 0.0f || vLen_i <= 0.0f || wLen_i <= 0.0f) { return; }

	const glm::vec3 origin_i = box.origin
							 + box.uHat * radius
							 + box.vHat * radius
							 + box.wHat * radius;

	// number of particles in each direction
	// (along the shrunken "inner" OBB)
	const uint32_t N_u = TilesCount(uLen_i, size);
	const uint32_t N_v = TilesCount(vLen_i, size);
	const uint32_t N_w = TilesCount(wLen_i, size);

	// compute number of particles we keep to make the box hollow
	const uint64_t N_keep = ParticleCountHollowBox(N_u, N_v, N_w, layers);
	if (N_keep <= 0) { return; }
	if (meshIdBeginB_)
	{
		throw std::runtime_error("Non-mesh boundary particles must be built before boundary meshes.");
	}

	auto& B = dst.particlesB;

	// resize boundary particle data structures
	const uint32_t N_base = B.N_;
	const uint32_t N_add = Sim::CheckedLocalParticleCount(N_keep, "Hollow boundary block");
	const uint32_t N_final = Sim::CheckedLocalParticleCount(
		Sim::CheckedParticleAdd(N_base, N_add, "Boundary append"), "Boundary append");
	dst.ResizeBoundary(N_final);

	// jittering params
	const float jitAmp = params.jitterFracB * params.particleSizeB;
	std::mt19937_64 rng(params.jitterSeedB);
	std::uniform_real_distribution<float> uniformDist(-jitAmp, +jitAmp);

	uint32_t idx = N_base;

	for (uint32_t kw = 0; kw < N_w; kw++) // depth
	{
		// interior particle beyond layers in w, and clamp to prevent drift
		const bool wInside = (kw >= layers) && (kw <= N_w - 1 - layers);
		float w = std::min(wLen_i, static_cast<float>(kw) * size);

		for (uint32_t jv = 0; jv < N_v; jv++) // height
		{
			// interior particle beyond layers in v, and clamp to prevent drift
			const bool vInside = (jv >= layers) && (jv <= N_v - 1 - layers);
			float v = std::min(vLen_i, static_cast<float>(jv) * size);

			for (uint32_t iu = 0; iu < N_u; iu++) // width
			{
				// interior particle beyond layers in u, and clamp to prevent drift
				const bool uInside = (iu >= layers) && (iu <= N_u - 1 - layers);
				float u = std::min(uLen_i, static_cast<float>(iu) * size);

				// inside all three axes -> interior hollow, skip
				if (uInside && vInside && wInside) { continue; }

				// optionally apply jittering
				if (jitAmp > 0.0f)
				{
					u += uniformDist(rng);
					v += uniformDist(rng);
					w += uniformDist(rng);
				}

				// clamp to make edge particles remain inside the box
				u = std::clamp(u, 0.0f, uLen_i);
				v = std::clamp(v, 0.0f, vLen_i);
				w = std::clamp(w, 0.0f, wLen_i);

				const glm::vec3 pos = origin_i
									+ box.uHat * u
									+ box.vHat * v
									+ box.wHat * w;

				B.id[idx] = Sim::CheckedParticleId(N_base, idx - N_base, "Hollow boundary ID");

				// use pos for new particle
				B.xPos[idx] = pos.x;
				B.yPos[idx] = pos.y;
				B.zPos[idx] = pos.z;

				idx++;
			}
		}
	}
	assert(idx == (N_base + N_add));
}

uint32_t ScenarioMgr::BuildRigidBody_OBB_Hollow(
	const OBB& box,
	Sync::UniversalSimState& dst,
	const Sim::SimParams& params,
	const float rigidDensity)
{
	const float size = params.particleSizeB;
	const float radius = params.particleSizeB * 0.5f;
	const uint32_t layers = params.boundaryLayers;

	// shrink OBB lengths by radius in all directions, resulting in "inner" lengths
	const float uLen_i = box.uLen - 2.0f * radius;
	const float vLen_i = box.vLen - 2.0f * radius;
	const float wLen_i = box.wLen - 2.0f * radius;
	if (uLen_i <= 0.0f || vLen_i <= 0.0f || wLen_i <= 0.0f)
	{
		return Sync::InvalidRigidBodyId;
	}

	const glm::vec3 origin_i = box.origin
							 + box.uHat * radius
							 + box.vHat * radius
							 + box.wHat * radius;

	const uint32_t N_u = TilesCount(uLen_i, size);
	const uint32_t N_v = TilesCount(vLen_i, size);
	const uint32_t N_w = TilesCount(wLen_i, size);
	const uint64_t N_keep = ParticleCountHollowBox(N_u, N_v, N_w, layers);
	if (N_keep <= 0) { return Sync::InvalidRigidBodyId; }

	auto& R = dst.particlesR;
	auto& RB = dst.rigidBodies;

	if (RB.N_ == std::numeric_limits<uint32_t>::max())
	{
		throw std::length_error("Rigid body count exceeds uint32_t range.");
	}

	const uint32_t bodyIdx = RB.N_;
	const uint32_t N_localBase = R.N_;
	const uint64_t N_base = hasBuildRegion_ ? N_builtGlobalR_ : R.N_;
	const uint32_t N_add = Sim::CheckedLocalParticleCount(N_keep, "Hollow rigid body");
	const uint64_t N_globalEnd = Sim::CheckedParticleAdd(N_base, N_add, "Rigid append");

	const glm::vec3 center = box.origin
						   + box.uHat * (0.5f * box.uLen)
						   + box.vHat * (0.5f * box.vLen)
						   + box.wHat * (0.5f * box.wLen);

	// repeat the same generation sequence so region filtering does not change jitter or IDs
	const auto VisitParticles = [&](const auto& visit)
	{
		// jittering params
		const float jitAmp = params.jitterFracB * params.particleSizeB;
		std::mt19937_64 rng(params.jitterSeedB);
		std::uniform_real_distribution<float> uniformDist(-jitAmp, +jitAmp);

		uint32_t sampleIdx = 0;

		for (uint32_t kw = 0; kw < N_w; kw++) // depth
		{
			// interior particle beyond layers in w, and clamp to prevent drift
			const bool wInside = (kw >= layers) && (kw <= N_w - 1 - layers);
			float w = std::min(wLen_i, static_cast<float>(kw) * size);

			for (uint32_t jv = 0; jv < N_v; jv++) // height
			{
				// interior particle beyond layers in v, and clamp to prevent drift
				const bool vInside = (jv >= layers) && (jv <= N_v - 1 - layers);
				float v = std::min(vLen_i, static_cast<float>(jv) * size);

				for (uint32_t iu = 0; iu < N_u; iu++) // width
				{
					// interior particle beyond layers in u, and clamp to prevent drift
					const bool uInside = (iu >= layers) && (iu <= N_u - 1 - layers);
					float u = std::min(uLen_i, static_cast<float>(iu) * size);

					if (uInside && vInside && wInside) { continue; }

					if (jitAmp > 0.0f)
					{
						u += uniformDist(rng);
						v += uniformDist(rng);
						w += uniformDist(rng);
					}

					u = std::clamp(u, 0.0f, uLen_i);
					v = std::clamp(v, 0.0f, vLen_i);
					w = std::clamp(w, 0.0f, wLen_i);

					const glm::vec3 pos = origin_i
										+ box.uHat * u
										+ box.vHat * v
										+ box.wHat * w;
					const glm::vec3 rel = pos - center;

					const glm::vec3 localPos{ Dot(rel, box.uHat), Dot(rel, box.vHat), Dot(rel, box.wHat) };
					visit(sampleIdx, pos, localPos);
					sampleIdx++;
				}
			}
		}
		assert(sampleIdx == N_add);
	};

	uint32_t N_localAdd = N_add;
	if (hasBuildRegion_)
	{
		N_localAdd = 0;
		VisitParticles([&](const uint32_t, const glm::vec3& pos, const glm::vec3&)
		{
			if (IsInsideBuildRegion(pos)) { N_localAdd++; }
		});
	}
	const uint32_t N_localEnd = Sim::CheckedLocalParticleCount(
		Sim::CheckedParticleAdd(N_localBase, N_localAdd, "Local rigid append"), "Local rigid append");
	N_builtGlobalR_ = N_globalEnd;
	dst.ResizeRigidBodies(bodyIdx + 1);
	dst.ResizeRigid(N_localEnd);

	const float volume = box.uLen * box.vLen * box.wLen;
	const float bodyMass = rigidDensity > 0.0f ? rigidDensity * volume : 0.0f;
	const float bodyMassInv = bodyMass > 0.0f ? 1.0f / bodyMass : 0.0f;

	RB.id[bodyIdx] = bodyIdx;
	RB.xCM[bodyIdx] = center.x;
	RB.yCM[bodyIdx] = center.y;
	RB.zCM[bodyIdx] = center.z;
	RB.rigidParticleCount[bodyIdx] = N_add;
	RB.mass[bodyIdx] = bodyMass;
	RB.massInv[bodyIdx] = bodyMassInv;

	RB.a00[bodyIdx] = box.uHat.x; RB.a01[bodyIdx] = box.vHat.x; RB.a02[bodyIdx] = box.wHat.x;
	RB.a10[bodyIdx] = box.uHat.y; RB.a11[bodyIdx] = box.vHat.y; RB.a12[bodyIdx] = box.wHat.y;
	RB.a20[bodyIdx] = box.uHat.z; RB.a21[bodyIdx] = box.vHat.z; RB.a22[bodyIdx] = box.wHat.z;

	RB.iBodyInv00[bodyIdx] = bodyMass > 0.0f
		? 12.0f / (bodyMass * (box.vLen * box.vLen + box.wLen * box.wLen))
		: 0.0f;
	RB.iBodyInv11[bodyIdx] = bodyMass > 0.0f
		? 12.0f / (bodyMass * (box.uLen * box.uLen + box.wLen * box.wLen))
		: 0.0f;
	RB.iBodyInv22[bodyIdx] = bodyMass > 0.0f
		? 12.0f / (bodyMass * (box.uLen * box.uLen + box.vLen * box.vLen))
		: 0.0f;

	uint32_t rigidParticleIdx = N_localBase;
	VisitParticles([&](const uint32_t sampleIdx, const glm::vec3& pos, const glm::vec3& localPos)
	{
		if (!IsInsideBuildRegion(pos)) { return; }
		R.id[rigidParticleIdx] = Sim::CheckedParticleId(N_base, sampleIdx, "Hollow rigid ID");
		R.bodyId[rigidParticleIdx] = bodyIdx;
		R.xPosRel[rigidParticleIdx] = localPos.x;
		R.yPosRel[rigidParticleIdx] = localPos.y;
		R.zPosRel[rigidParticleIdx] = localPos.z;
		rigidParticleIdx++;
	});
	assert(rigidParticleIdx == N_localEnd);

	ComputeRigidCoefficients(R, params, N_localBase, N_localEnd);

	return bodyIdx;
}

MeshSurfaceSamples ScenarioMgr::SampleMeshSurface(
	TriangleSurfaceMesh mesh,
	const glm::vec3& origin,
	const glm::mat3& orientation,
	const Sim::SimParams& params,
	const float minDistance,
	const float maxDistance,
	const float coverageProbeSpacing)
{
	MeshSurfaceSamples samples;
	if (!samplingRouting_.assignSampleIdxs)
	{
		SurfaceSampler sampler(mesh, params, minDistance, maxDistance, coverageProbeSpacing);
		samples.positions = std::move(sampler.Sample().acceptedSamples);
		samples.N_global = samples.positions.size();
		samples.sampleIdxs.resize(samples.positions.size());
		for (size_t localIdx = 0; localIdx < samples.sampleIdxs.size(); localIdx++)
		{
			samples.sampleIdxs[localIdx] = localIdx;
		}
		return samples;
	}

	// sample the triangles the routing assigns to this rank
	std::exception_ptr localError;
	uint64_t N_triangles = 0;
	uint64_t N_ownedTriangles = 0;
	try
	{
		SubdivideLongTriangles(mesh, MESH_SAMPLING_MAX_TRIANGLE_EDGE_PARTICLE_SIZES * params.particleSizeF);
		N_triangles = mesh.triangles.size();
		if (mesh.triangles.size() > std::numeric_limits<uint32_t>::max())
		{
			throw std::length_error("Mesh surface sampling exceeds the uint32 triangle limit.");
		}

		// keep the per-triangle selection data scoped to the selection
		{
			std::vector<glm::vec3> centroids(mesh.triangles.size());
			std::vector<float> areas(mesh.triangles.size());
			for (size_t triangleIdx = 0; triangleIdx < mesh.triangles.size(); triangleIdx++)
			{
				const glm::uvec3& triangle = mesh.triangles[triangleIdx];
				const glm::vec3& v0 = mesh.vertices[triangle.x];
				const glm::vec3& v1 = mesh.vertices[triangle.y];
				const glm::vec3& v2 = mesh.vertices[triangle.z];
				centroids[triangleIdx] = origin + orientation * ((v0 + v1 + v2) / 3.0f);
				areas[triangleIdx] = 0.5f * glm::length(glm::cross(v1 - v0, v2 - v0));
			}
			const std::vector<uint32_t> ownedTriangleIdxs = samplingRouting_.selectOwnedTriangles(centroids, areas);

			std::vector<glm::uvec3> ownedTriangles;
			ownedTriangles.reserve(ownedTriangleIdxs.size());
			for (const uint32_t triangleIdx : ownedTriangleIdxs)
			{
				ownedTriangles.push_back(mesh.triangles[triangleIdx]);
			}
			mesh.triangles = std::move(ownedTriangles);
		}
		N_ownedTriangles = mesh.triangles.size();

		if (!mesh.triangles.empty())
		{
			SurfaceSampler sampler(mesh, params, minDistance, maxDistance, coverageProbeSpacing);
			samples.positions = std::move(sampler.Sample().acceptedSamples);
		}
	}
	catch (...)
	{
		localError = std::current_exception();
		samples.positions.clear();
	}
	mesh = {};

	// mesh-wide indices continue after the samples of lower ranks
	uint64_t N_lowerRanks = 0;
	try
	{
		N_lowerRanks = samplingRouting_.assignSampleIdxs(
			samples.positions.size(), N_ownedTriangles, N_triangles, !localError, samples.N_global);
	}
	catch (...)
	{
		if (localError) { std::rethrow_exception(localError); }
		throw;
	}
	samples.sampleIdxs.resize(samples.positions.size());
	for (size_t localIdx = 0; localIdx < samples.sampleIdxs.size(); localIdx++)
	{
		samples.sampleIdxs[localIdx] = N_lowerRanks + localIdx;
	}

	samplingRouting_.exchange(samples, origin, orientation);
	return samples;
}

uint32_t ScenarioMgr::BuildRigidBody_FromSurfaceSamples(
	MeshSurfaceSamples bodyLocalSamples,
	const glm::vec3& centerOfMass,
	const glm::mat3& orientation,
	const float mass,
	const glm::mat3& bodyInertiaInv,
	Sync::UniversalSimState& dst,
	const Sim::SimParams& params)
{
	// validate supplied samples and rigid body properties
	const std::vector<glm::vec3>& samplePositions = bodyLocalSamples.positions;
	if (bodyLocalSamples.N_global == 0) { return Sync::InvalidRigidBodyId; }
	if (samplePositions.size() > Sim::MaxLocalParticleCount)
	{
		throw std::length_error("Rigid surface sample count exceeds the local particle limit.");
	}
	if (bodyLocalSamples.sampleIdxs.size() != samplePositions.size())
	{
		throw std::runtime_error("Rigid surface sample indices do not match the sample positions.");
	}
	if (!IsFinite(centerOfMass) || !IsFinite(orientation) || !IsRotationMatrix(orientation) ||
		!IsFinite(bodyInertiaInv) ||
		!std::isfinite(mass) || mass < 0.0f)
	{
		throw std::runtime_error("Rigid surface body properties are invalid.");
	}

	for (const glm::vec3& sample : samplePositions)
	{
		if (!IsFinite(sample))
		{
			throw std::runtime_error("Rigid surface contains a non-finite sample position.");
		}
	}

	// validate state growth before resizing any arrays
	auto& R = dst.particlesR;
	auto& RB = dst.rigidBodies;
	const uint32_t N_add = Sim::CheckedLocalParticleCount(
		bodyLocalSamples.N_global, "Rigid surface sample count");
	if (RB.N_ == std::numeric_limits<uint32_t>::max())
	{
		throw std::length_error("Rigid surface state exceeds the local particle limit.");
	}

	const uint32_t bodyIdx = RB.N_;
	const uint32_t N_localBase = R.N_;
	const uint64_t N_base = hasBuildRegion_ ? N_builtGlobalR_ : R.N_;
	const uint64_t N_globalEnd = Sim::CheckedParticleAdd(N_base, N_add, "Rigid append");
	const auto ParticlePosition = [&](const glm::vec3& localPos)
	{
		return centerOfMass + orientation * localPos;
	};
	uint32_t N_localAdd = N_add;
	if (hasBuildRegion_)
	{
		N_localAdd = 0;
		for (const glm::vec3& sample : samplePositions)
		{
			if (IsInsideBuildRegion(ParticlePosition(sample))) { N_localAdd++; }
		}
	}
	const uint32_t N_localEnd = Sim::CheckedLocalParticleCount(
		Sim::CheckedParticleAdd(N_localBase, N_localAdd, "Local rigid append"), "Local rigid append");
	N_builtGlobalR_ = N_globalEnd;

	// append the rigid body and its local particles
	dst.ResizeRigidBodies(bodyIdx + 1);
	dst.ResizeRigid(N_localEnd);

	RB.id[bodyIdx] = bodyIdx;
	RB.rigidParticleCount[bodyIdx] = N_add;
	RB.xCM[bodyIdx] = centerOfMass.x;
	RB.yCM[bodyIdx] = centerOfMass.y;
	RB.zCM[bodyIdx] = centerOfMass.z;

	// store local-to-world orientation in row-major solver layout
	RB.a00[bodyIdx] = orientation[0][0];
	RB.a01[bodyIdx] = orientation[1][0];
	RB.a02[bodyIdx] = orientation[2][0];
	RB.a10[bodyIdx] = orientation[0][1];
	RB.a11[bodyIdx] = orientation[1][1];
	RB.a12[bodyIdx] = orientation[2][1];
	RB.a20[bodyIdx] = orientation[0][2];
	RB.a21[bodyIdx] = orientation[1][2];
	RB.a22[bodyIdx] = orientation[2][2];

	RB.mass[bodyIdx] = mass;
	RB.massInv[bodyIdx] = mass > 0.0f ? 1.0f / mass : 0.0f;

	// store inverse inertia in body frame
	RB.iBodyInv00[bodyIdx] = bodyInertiaInv[0][0];
	RB.iBodyInv01[bodyIdx] = bodyInertiaInv[1][0];
	RB.iBodyInv02[bodyIdx] = bodyInertiaInv[2][0];
	RB.iBodyInv10[bodyIdx] = bodyInertiaInv[0][1];
	RB.iBodyInv11[bodyIdx] = bodyInertiaInv[1][1];
	RB.iBodyInv12[bodyIdx] = bodyInertiaInv[2][1];
	RB.iBodyInv20[bodyIdx] = bodyInertiaInv[0][2];
	RB.iBodyInv21[bodyIdx] = bodyInertiaInv[1][2];
	RB.iBodyInv22[bodyIdx] = bodyInertiaInv[2][2];

	// append rigid particle ownership and body-local positions
	uint32_t rigidParticleIdx = N_localBase;
	for (size_t localIdx = 0; localIdx < samplePositions.size(); localIdx++)
	{
		const glm::vec3 localPos = samplePositions[localIdx];
		if (!IsInsideBuildRegion(ParticlePosition(localPos))) { continue; }

		R.id[rigidParticleIdx] = Sim::CheckedParticleId(
			N_base, bodyLocalSamples.sampleIdxs[localIdx], "Rigid surface ID");
		R.bodyId[rigidParticleIdx] = bodyIdx;
		R.xPosRel[rigidParticleIdx] = localPos.x;
		R.yPosRel[rigidParticleIdx] = localPos.y;
		R.zPosRel[rigidParticleIdx] = localPos.z;
		rigidParticleIdx++;
	}
	assert(rigidParticleIdx == N_localEnd);

	// free samples before computing coefficients
	bodyLocalSamples = {};

	// derive per-particle volume and pseudo-mass for the rigid particles in the sampled surface
	ComputeRigidCoefficients(R, params, N_localBase, N_localEnd);
	return bodyIdx;
}

void ScenarioMgr::BuildBoundary_FromSurfaceSamples(
	MeshSurfaceSamples meshLocalSamples,
	const glm::vec3& centerOfPosition,
	const glm::mat3& orientation,
	Sync::UniversalSimState& dst,
	const Sim::SimParams& params)
{
	// validate supplied samples and boundary surface pose
	const std::vector<glm::vec3>& samplePositions = meshLocalSamples.positions;
	if (meshLocalSamples.N_global == 0) { return; }
	if (samplePositions.size() > Sim::MaxLocalParticleCount)
	{
		throw std::length_error("Boundary surface sample count exceeds the local particle limit.");
	}
	if (meshLocalSamples.sampleIdxs.size() != samplePositions.size())
	{
		throw std::runtime_error("Boundary surface sample indices do not match the sample positions.");
	}
	if (!IsFinite(centerOfPosition) || !IsFinite(orientation) || !IsRotationMatrix(orientation))
	{
		throw std::runtime_error("Boundary surface pose is invalid.");
	}

	for (const glm::vec3& sample : samplePositions)
	{
		if (!IsFinite(sample))
		{
			throw std::runtime_error("Boundary surface contains a non-finite sample position.");
		}
	}

	// validate state growth before appending any particles
	auto& B = dst.particlesB;
	const uint32_t N_add = Sim::CheckedLocalParticleCount(
		samplePositions.size(), "Boundary surface sample count");
	const uint64_t N_base = hasBuildRegion_
		? N_builtGlobalB_
		: B.xPos.size();
	const uint64_t N_end = Sim::CheckedParticleAdd(
		N_base, meshLocalSamples.N_global, "Boundary surface");

	// pre-reserve memory for all samples, unless a build region discards part of them
	if (!hasBuildRegion_)
	{
		dst.ReserveBoundaryAdditional(N_add);
	}

	// append boundary particle IDs and world positions
	const float defaultVolB = DefaultBoundaryVolB(params);
	const float defaultPsiB = DefaultBoundaryPsiB(params);

	for (uint32_t localIdx = 0; localIdx < N_add; localIdx++)
	{
		const glm::vec3 pos = centerOfPosition + orientation * samplePositions[localIdx];
		const uint64_t particleId = Sim::CheckedParticleId(
			N_base, meshLocalSamples.sampleIdxs[localIdx], "Boundary surface ID");

		if (!IsInsideBuildRegion(pos)) { continue; }
		(void)Sim::CheckedLocalParticleCount(
			Sim::CheckedParticleAdd(B.xPos.size(), 1, "Boundary append"), "Boundary append");

		B.id.push_back(particleId);
		B.xPos.push_back(pos.x);
		B.yPos.push_back(pos.y);
		B.zPos.push_back(pos.z);
		B.volB.push_back(defaultVolB);
		B.psiB.push_back(defaultPsiB);
	}
	N_builtGlobalB_ = N_end;

	// record the first mesh boundary ID across all boundary meshes
	if (!meshIdBeginB_) { meshIdBeginB_ = N_base; }

	// update boundary particle count
	B.N_ = Sim::CheckedLocalParticleCount(B.xPos.size(), "Boundary particle count");
}

glm::mat3 ScenarioMgr::MakeOrientation_FromEulerAngles(
	const float yawDeg,
	const float pitchDeg,
	const float rollDeg) const
{
	if (!std::isfinite(yawDeg) ||
		!std::isfinite(pitchDeg) ||
		!std::isfinite(rollDeg))
	{
		throw std::runtime_error("Rigid body Euler angles must be finite.");
	}

	constexpr float DEG_TO_RAD = std::numbers::pi_v<float> / 180.0f;
	const float yaw = yawDeg * DEG_TO_RAD;
	const float pitch = pitchDeg * DEG_TO_RAD;
	const float roll = rollDeg * DEG_TO_RAD;

	const float cosYaw = std::cos(yaw);
	const float sinYaw = std::sin(yaw);
	const float cosPitch = std::cos(pitch);
	const float sinPitch = std::sin(pitch);
	const float cosRoll = std::cos(roll);
	const float sinRoll = std::sin(roll);

	// yaw around world Y
	const glm::mat3 yawRotation
	{
		{ cosYaw, 0.0f, -sinYaw },
		{ 0.0f, 1.0f, 0.0f },
		{ sinYaw, 0.0f, cosYaw },
	};

	// pitch around local Z
	const glm::mat3 pitchRotation
	{
		{ cosPitch, sinPitch, 0.0f },
		{ -sinPitch, cosPitch, 0.0f },
		{ 0.0f, 0.0f, 1.0f },
	};

	// roll around local X
	const glm::mat3 rollRotation
	{
		{ 1.0f, 0.0f, 0.0f },
		{ 0.0f, cosRoll, sinRoll },
		{ 0.0f, -sinRoll, cosRoll },
	};

	return yawRotation * pitchRotation * rollRotation;
}

OBB ScenarioMgr::MakeOBB_FromAxes(glm::vec3 origin,
								  glm::vec3 uDir, float uLen,
								  glm::vec3 vDir, float vLen,
								  glm::vec3 wDir, float wLen)
{
	// any dir that is zero is set to a default axis
	if (Base::ApproxEqu(uDir, glm::vec3(0))) { uDir = { 1, 0, 0 }; }
	if (Base::ApproxEqu(vDir, glm::vec3(0))) { vDir = { 0, 1, 0 }; }
	if (Base::ApproxEqu(wDir, glm::vec3(0))) { wDir = { 0, 0, 1 }; }

	// TODO: normalization?

	return OBB{ origin, uDir, vDir, wDir, uLen, vLen, wLen };
}

std::array<OBBFace, 6> inline ScenarioMgr::GetFacesFromOBB(const OBB& box)
{
	std::array<OBBFace, 6> faces{};

	// near (zMin)
	faces[0] = { box.origin, box.uHat, box.vHat, -box.wHat, box.uLen, box.vLen };
	// far (zMax)
	faces[1] = { box.origin + box.wHat * box.wLen, box.uHat, box.vHat, +box.wHat, box.uLen, box.vLen };
	// left (xMin)
	faces[2] = { box.origin, box.wHat, box.vHat, -box.uHat, box.wLen, box.vLen };
	// right (xMax)
	faces[3] = { box.origin + box.uHat * box.uLen, box.wHat, box.vHat, +box.uHat, box.wLen, box.vLen };
	// bottom (yMin)
	faces[4] = { box.origin, box.uHat, box.wHat, -box.vHat, box.uLen, box.wLen };
	// top (yMax)
	faces[5] = { box.origin + box.vHat * box.vLen, box.uHat, box.wHat, +box.vHat, box.uLen, box.wLen };

	return faces;
}

OBB ScenarioMgr::ParseOBBFromJson(const json& j, ScenarioMgr& scenarioMgr,
	const std::string& context)
{
	const glm::vec3 origin = ReadScenarioVector<3>(j, "origin", context);
	const glm::vec3 uDir = ReadScenarioVector<3>(j, "uDir", context);
	const glm::vec3 vDir = ReadScenarioVector<3>(j, "vDir", context);
	const glm::vec3 wDir = ReadScenarioVector<3>(j, "wDir", context);
	const float uLen = ReadScenarioFloat(j, "uLen", context);
	const float vLen = ReadScenarioFloat(j, "vLen", context);
	const float wLen = ReadScenarioFloat(j, "wLen", context);

	if (Base::ApproxEqu(uDir, glm::vec3(0)))
	{
		throw std::runtime_error(context + ".uDir must be nonzero.");
	}
	if (Base::ApproxEqu(vDir, glm::vec3(0)))
	{
		throw std::runtime_error(context + ".vDir must be nonzero.");
	}
	if (Base::ApproxEqu(wDir, glm::vec3(0)))
	{
		throw std::runtime_error(context + ".wDir must be nonzero.");
	}
	return scenarioMgr.MakeOBB_FromAxes(origin, uDir, uLen, vDir, vLen, wDir, wLen);
}

void ScenarioMgr::BuildBoundaryLayersOnFace(const OBBFace& face,
											Sync::UniversalSimState& dst,
											const Sim::SimParams& params)
{
	const float size = params.particleSizeB;
	const uint32_t N_u = TilesCount(face.uLen, size); // num particles in u direction
	const uint32_t N_v = TilesCount(face.vLen, size); // num particles in v direction
	if (N_u <= 0 || N_v <= 0) { return; }
	const uint64_t N_face = Sim::CheckedParticleMultiply(
		Sim::CheckedParticleMultiply(N_u, N_v, "Boundary face"),
		params.boundaryLayers, "Boundary face");
	if (N_face > 0 && meshIdBeginB_)
	{
		throw std::runtime_error("Non-mesh boundary particles must be built before boundary meshes.");
	}

	const float defaultVolB = DefaultBoundaryVolB(params);
	const float defaultPsiB = DefaultBoundaryPsiB(params);

	auto& B = dst.particlesB;
	const uint64_t N_base = hasBuildRegion_
		? N_builtGlobalB_
		: B.xPos.size();
	const uint64_t N_end = Sim::CheckedParticleAdd(
		N_base, N_face, "Boundary face");

	// pre-reserve memory for new particles
	// (a build region keeps only a slice of the face, so its storage grows on demand instead)
	if (!hasBuildRegion_)
	{
		dst.ReserveBoundaryAdditional(N_face);
	}

	const auto [uRange, vRange, layerRange] = BuildRegionLatticeRanges(
		face.origin, { face.uHat, face.vHat, face.nHat }, { 0.0f, 0.0f, params.particleSizeB * 0.5f },
		size, 0.0f, { N_u, N_v, params.boundaryLayers });

	for (uint32_t layer = layerRange.first; layer < layerRange.second; layer++)
	{
		const float outOffset = params.particleSizeB * 0.5f
							  + static_cast<float>(layer) * size;

		for (uint32_t i = uRange.first; i < uRange.second; i++)
		{
			const float su = std::min(static_cast<float>(i) * size, face.uLen);
			const glm::vec3 bu = face.uHat * su;

			for (uint32_t j = vRange.first; j < vRange.second; j++)
			{
				const float sv = std::min(static_cast<float>(j) * size, face.vLen);
				const glm::vec3 bv = face.vHat * sv;

				const glm::vec3 pos = face.origin + bu + bv + face.nHat * outOffset;

				// TODO: add jittering?

				// dense generation index of the first particle, so IDs stay the global scenario indices
				const uint64_t faceRow = Sim::CheckedParticleAdd(
					Sim::CheckedParticleMultiply(layer, N_u, "Boundary face ID"),
					i, "Boundary face ID");
				const uint64_t faceIdx = Sim::CheckedParticleAdd(
					Sim::CheckedParticleMultiply(faceRow, N_v, "Boundary face ID"),
					j, "Boundary face ID");
				const uint64_t particleId = Sim::CheckedParticleId(
					N_base, faceIdx, "Boundary face ID");

				if (!IsInsideBuildRegion(pos)) { continue; }
				(void)Sim::CheckedLocalParticleCount(
					Sim::CheckedParticleAdd(B.xPos.size(), 1, "Boundary append"), "Boundary append");

				B.id.push_back(particleId);

				// use pos for new particle
				B.xPos.push_back(pos.x);
				B.yPos.push_back(pos.y);
				B.zPos.push_back(pos.z);
				B.volB.push_back(defaultVolB);
				B.psiB.push_back(defaultPsiB);

			}
		}
	}
	N_builtGlobalB_ = N_end;

	// update boundary particle count
	dst.particlesB.N_ = Sim::CheckedLocalParticleCount(
		dst.particlesB.xPos.size(), "Boundary particle count");
}

// deterministic hash-based jitter, safe for parallel use
inline float ScenarioMgr::Jitter3D(uint64_t baseSeed, uint64_t key, float amp)
{
	// using SplitMix64-style hash
	uint64_t x = baseSeed + key * 0x9E3779B97F4A7C15ull;
	x ^= x >> 30;
	x *= 0xBF58476D1CE4E5B9ull;
	x ^= x >> 27;
	x *= 0x94D049BB133111EBull;
	x ^= x >> 31;

	// map to [0,1)
	const double u01 = (x >> 11) * (1.0 / 9007199254740992.0); // 2^53

	// map to [-amp, +amp]
	return static_cast<float>((u01 * 2.0 - 1.0) * amp);
}

inline float ScenarioMgr::StartOffset(float length, float spacing, int N, bool centerToFit)
{
	if (!centerToFit || N <= 1) { return 0.0f; }

	const float covered = (N - 1) * spacing;
	return 0.5f * fmaxf(0.0f, length - covered);
}

inline uint32_t ScenarioMgr::TilesCount(float length, float spacing)
{
	if (spacing <= 0.0f) { return 0; }

	const float intervals = std::floor(length / spacing);
	const double count = static_cast<double>(intervals) + 1.0;
	if (!std::isfinite(intervals) ||
		count < static_cast<double>(std::numeric_limits<int>::min()) ||
		count > static_cast<double>(std::numeric_limits<int>::max()))
	{
		throw std::length_error("Particle lattice axis exceeds the signed iteration range.");
	}

	return static_cast<uint32_t>(std::max(1, static_cast<int>(count)));
}

inline uint64_t ScenarioMgr::ParticleCountHollowBox(
	uint32_t N_u, uint32_t N_v, uint32_t N_w, uint32_t layers)
{
	// total particle count of "outer" box
	const uint64_t N_total = ParticleCountBox(N_u, N_v, N_w, "Hollow box outer lattice");
	const uint64_t layerWidth = static_cast<uint64_t>(layers) * 2;
	// compute particle count in each direction for "inner" box
	const uint32_t N_u_i = layerWidth < N_u ? N_u - static_cast<uint32_t>(layerWidth) : 0;
	const uint32_t N_v_i = layerWidth < N_v ? N_v - static_cast<uint32_t>(layerWidth) : 0;
	const uint32_t N_w_i = layerWidth < N_w ? N_w - static_cast<uint32_t>(layerWidth) : 0;
	const uint64_t N_inner = ParticleCountBox(N_u_i, N_v_i, N_w_i, "Hollow box inner lattice");

	return N_total - N_inner;
}
