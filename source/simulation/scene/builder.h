// builder.h
#pragma once

// external
#include <array>
#include <cstdint>
#include <functional>
#include <glm/mat3x3.hpp>
#include <glm/vec3.hpp>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// internal
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/sync/state_sim.h"
#include "source/simulation/scene/geometry/mesh_carving.h"
#include "source/simulation/scene/geometry/triangle_surface.h"



using json = nlohmann::json;
using ParticleKeepPredicate = std::function<bool(float u, float v, float w)>;

namespace Scene
{
	uint64_t GlobalLatticeParticleId(
		uint64_t base,
		uint32_t N_u,
		uint32_t N_v,
		uint32_t iu,
		uint32_t jv,
		uint32_t kw,
		const char* context);

	struct OBB
	{
		glm::vec3 origin; // near-left-bottom (xMin, yMin, zMin)
		glm::vec3 uHat;   // unit vec along x
		glm::vec3 vHat;   // unit vec along y
		glm::vec3 wHat;   // unit vec along z
		float uLen;		  // width (along uHat)
		float vLen;		  // height (along vHat)
		float wLen;		  // depth (along wHat)
	};

	struct OBBFace
	{
		glm::vec3 origin; // near-left-bottom (xMin, yMin, zMin)
		glm::vec3 uHat;   // unit vec along x
		glm::vec3 vHat;   // unit vec along y
		glm::vec3 nHat;   // face normal (outward)
		float uLen;		  // width (along uHat)
		float vLen;		  // height (along vHat)
	};

	// surface samples of one mesh held by this rank, positions in the mesh frame
	struct MeshSurfaceSamples
	{
		std::vector<glm::vec3> positions;
		std::vector<uint64_t> sampleIdxs; // index among the samples of the whole mesh
		uint64_t N_global = 0; // samples of the whole mesh over all ranks
	};

	// splits the surface sampling of each mesh among distributed ranks
	// (every rank calls selectOwnedTriangles, assignSampleIdxs and exchange once per mesh, in the same mesh order)
	struct MeshSamplingRouting
	{
		// indices of the triangles this rank samples, from the world-space centroids and areas of all triangles
		std::function<std::vector<uint32_t>(
			const std::vector<glm::vec3>& centroids, const std::vector<float>& areas)> selectOwnedTriangles;

		// first mesh-wide index of this rank's samples, N_global receives the count of all ranks
		// (throws on every rank if any rank reports a failed sampling or the ranks do not own every triangle once)
		std::function<uint64_t(uint64_t N_local, uint64_t N_ownedTriangles, uint64_t N_triangles,
			bool isLocalOk, uint64_t& N_global)> assignSampleIdxs;

		// replaces this rank's samples by the samples of all ranks inside its build region, ordered by index
		// (world position = origin + orientation * mesh-frame position)
		std::function<void(MeshSurfaceSamples& samples, const glm::vec3& origin, const glm::mat3& orientation)> exchange;
	};

	class ScenarioMgr
	{
	public:

		ScenarioMgr() = default;

		// restricts F/B/R particle generation to the given world-space region,
		// distributed ranks build their own regions while particle IDs stay the global scenario indices
		// (filter narrows the region from one thread, routing splits mesh sampling among the ranks)
		void BeginBuildRegion(
			const glm::vec3& min, const glm::vec3& max,
			std::function<bool(const glm::vec3&)> regionFilter = {},
			MeshSamplingRouting samplingRouting = {});
		void EndBuildRegion();

		// computes the boundary coefficients and generated particle counts after a scenario build
		void FinalizeBuild(Sync::UniversalSimState& state, const Sim::SimParams& params);

		// unfiltered particle counts of the build region session, identical on every rank
		// because the generated particle set does not depend on the region
		uint64_t GetBuiltGlobalFluidParticleCount() const { return N_builtGlobalF_; }
		uint64_t GetBuiltGlobalBoundaryParticleCount() const { return N_builtGlobalB_; }
		uint64_t GetBuiltGlobalRigidParticleCount() const { return N_builtGlobalR_; }

		// builds a box-shaped boundary container around a given OBB
		// (boundary particle layers grow outwards by default)
		void BuildBoundaryContainer_OBB(const OBB& box,
										Sync::UniversalSimState& dst,
										const Sim::SimParams& params);

		// fluid lattice that BuildFluidBlock_OBB fills inside a given OBB
		FluidLattice FluidLatticeOf(const OBB& box, const Sim::SimParams& params) const;

		// builds a block of fluid particles inside a given OBB, leaving out the carved lattice sites
		void BuildFluidBlock_OBB(const OBB& box,
								 Sync::UniversalSimState& dst,
								 const Sim::SimParams& params,
								 const LatticeCarving* carving = nullptr);

		// builds a block of fluid particles inside a given OBB,
		// but only keeps particles for which the given predicate is true
		void BuildFluidBlock_OBB_Filtered(const OBB& box,
										  Sync::UniversalSimState& dst,
										  const Sim::SimParams& params,
										  const ParticleKeepPredicate& keep);

		// TODO: builds a sphere of fluid particles inside a given hollow sphere of boundary particles

		// builds a hollow block of boundary particles inside a given OBB
		// (thickness given boundary layers param)
		void BuildBoundaryBlock_OBB_Hollow(const OBB& box,
										   Sync::UniversalSimState& dst,
										   const Sim::SimParams& params);

		// builds a hollow rigid body sampled by boundary particles
		uint32_t BuildRigidBody_OBB_Hollow(const OBB& box,
										   Sync::UniversalSimState& dst,
										   const Sim::SimParams& params,
										   float rigidDensity);

		// samples a mesh surface given in its own frame, placed at origin + orientation * position
		// (with a sampling routing, this rank samples its owned triangles and receives its build region)
		MeshSurfaceSamples SampleMeshSurface(
			TriangleSurfaceMesh mesh,
			const glm::vec3& origin,
			const glm::mat3& orientation,
			const Sim::SimParams& params,
			float minDistance,
			float maxDistance,
			float coverageProbeSpacing);

		// consumes body-local surface samples into the existing rigid particle state
		uint32_t BuildRigidBody_FromSurfaceSamples(
			MeshSurfaceSamples bodyLocalSamples,
			const glm::vec3& centerOfMass,
			const glm::mat3& orientation,
			float mass,
			const glm::mat3& bodyInertiaInv,
			Sync::UniversalSimState& dst,
			const Sim::SimParams& params);

		// consumes mesh-local surface samples as a single layer into the existing boundary particle state
		void BuildBoundary_FromSurfaceSamples(
			MeshSurfaceSamples meshLocalSamples,
			const glm::vec3& centerOfPosition,
			const glm::mat3& orientation,
			Sync::UniversalSimState& dst,
			const Sim::SimParams& params);

		// first global ID of the surface-sampled boundary mesh particles, empty without boundary meshes
		// (boundary meshes are built after regular boundaries, so all later boundary IDs belong to meshes)
		std::optional<uint64_t> GetBoundaryMeshParticleIdBegin() const { return meshIdBeginB_; }
		void ResetBoundaryMeshParticleIdBegin() { meshIdBeginB_.reset(); }

		// builds a local-to-world orientation from yaw, pitch, and roll angles
		glm::mat3 MakeOrientation_FromEulerAngles(
			float yawDeg,
			float pitchDeg,
			float rollDeg) const;

		OBB MakeOBB_FromAxes(glm::vec3 origin,
							 glm::vec3 uDir, float uLen,
							 glm::vec3 vDir, float vLen,
							 glm::vec3 wDir, float wLen);

		std::array<OBBFace, 6> inline GetFacesFromOBB(const OBB& box);

		static OBB ParseOBBFromJson(const json& j, ScenarioMgr& scenarioMgr,
			const std::string& context = "OBB");

	private:

		// tests a world-space particle position against the current build region
		// (always true while no build region is active)
		bool IsInsideBuildRegion(const glm::vec3& pos) const;

		// half-open index ranges per lattice axis that can reach the build region, all indices without one
		// (lattice point k along axis a lies within margin of offsets[a] + k * step along axes[a] from origin)
		std::array<std::pair<uint32_t, uint32_t>, 3> BuildRegionLatticeRanges(
			const glm::vec3& origin,
			const std::array<glm::vec3, 3>& axes,
			const std::array<float, 3>& offsets,
			float step,
			float margin,
			const std::array<uint32_t, 3>& counts) const;

		// builds a slab of boundary particles on a given OBB face
		void BuildBoundaryLayersOnFace(const OBBFace& face,
									   Sync::UniversalSimState& dst,
									   const Sim::SimParams& params);

		// computes the non-uniform boundary contribution coefficients ("pseudo-mass") for boundary particles
		// (inspired by "Versatile Rigid-Fluid Coupling for Incompressible SPH" Akinci et al. 2012)
		static void ComputeBoundaryCoefficients(
			Sync::BoundaryParticles& particlesB,
			const Sim::SimParams& params,
			uint32_t beginB,
			uint32_t endB);

		static void ComputeRigidCoefficients(
			Sync::RigidParticles& particlesR,
			const Sim::SimParams& params,
			uint32_t beginR,
			uint32_t endR);

		static void ComputeParticleCoefficients(
			const std::vector<float>& xPos,
			const std::vector<float>& yPos,
			const std::vector<float>& zPos,
			std::vector<float>& vol,
			std::vector<float>& psi,
			uint32_t N,
			const Sim::SimParams& params,
			uint32_t begin,
			uint32_t end);

		static inline float Jitter3D(uint64_t baseSeed, uint64_t key, float amp);

		static inline float StartOffset(float length, float spacing, int N, bool centerToFit = true);

		static inline uint32_t TilesCount(float length, float spacing);

		static inline uint64_t ParticleCountHollowBox(
			uint32_t N_u, uint32_t N_v, uint32_t N_w, uint32_t layers);

		// build region state, reset by every BeginBuildRegion() call
		glm::vec3 buildRegionMin_{ 0.0f };
		glm::vec3 buildRegionMax_{ 0.0f };
		std::function<bool(const glm::vec3&)> buildRegionFilter_;
		MeshSamplingRouting samplingRouting_;
		bool hasBuildRegion_ = false;
		// total F/B/R particles generated during build, before the region filter
		uint64_t N_builtGlobalF_ = 0;
		uint64_t N_builtGlobalB_ = 0;
		uint64_t N_builtGlobalR_ = 0;
		// boundary mesh classification
		std::optional<uint64_t> meshIdBeginB_{};
	};

} // namespace Scene
