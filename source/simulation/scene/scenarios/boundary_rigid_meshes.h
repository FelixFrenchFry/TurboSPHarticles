// boundary_rigid_meshes.h
#pragma once

// external
#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// internal
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/sync/state_sim.h"
#include "source/simulation/scene/builder.h"
#include "source/simulation/scene/boundary_mesh_helpers.h"
#include "source/simulation/scene/rigid_mesh_helpers.h"
#include "source/simulation/scene/scenario_sim.h"
#include "source/simulation/scene/scenario_json.h"
#include "source/simulation/scene/scenario_loader.h"



namespace Scene
{
	struct BoundaryRigidMeshesConfig
	{
		// outer boundary container
		OBB container;

		// fluid blocks placed inside
		std::vector<OBB> fluid;

		// fluid cylinders along v, each filling the circle inscribed in its square u-w face
		std::vector<OBB> fluidCylinders;

		// static single-layer sampled mesh boundaries
		std::vector<BoundaryMeshEntryConfig> boundaryBodies;

		// independently simulated sampled mesh bodies
		std::vector<RigidMeshEntryConfig> rigidBodies;
	};

	class BoundaryRigidMeshesScene final : public ISimScenario
	{
	public:

		BoundaryRigidMeshesScene(ScenarioMgr& scenarioMgr, BoundaryRigidMeshesConfig cfg)
			: scenarioMgr_(scenarioMgr), cfg_(std::move(cfg)) {}

		const char* Name() const override { return "Boundary Rigid Meshes"; }

		void Build(Sync::UniversalSimState& dst, const Sim::SimParams& params) const override
		{
			scenarioMgr_.BuildBoundaryContainer_OBB(cfg_.container, dst, params);

			ObjMeshCache meshCache;

			// leave out the fluid lattice sites inside or near the carving meshes
			{
				std::vector<FluidLattice> lattices;
				for (const OBB& fluid : cfg_.fluid)
				{
					lattices.push_back(scenarioMgr_.FluidLatticeOf(fluid, params));
				}
				std::vector<std::vector<CarvedRange>> carved(cfg_.fluid.size());
				const auto Carve = [&](const TriangleSurfaceMesh& mesh)
					{
						for (size_t i = 0; i < lattices.size(); i++)
						{
							CarveLattice(lattices[i], mesh, params.particleSizeF, carved[i]);
						}
					};

				for (const BoundaryMeshEntryConfig& boundaryMesh : cfg_.boundaryBodies)
				{
					if (!boundaryMesh.carveFluid) { continue; }
					Carve(LoadBoundaryMeshInWorld(scenarioMgr_, boundaryMesh, cfg_.container, meshCache));
				}
				for (const RigidMeshEntryConfig& rigidMesh : cfg_.rigidBodies)
				{
					if (!rigidMesh.carveFluid) { continue; }
					Carve(LoadRigidMeshInWorld(scenarioMgr_, rigidMesh, meshCache));
				}

				for (size_t i = 0; i < cfg_.fluid.size(); i++)
				{
					const LatticeCarving carving = MergeLatticeCarving(std::move(carved[i]));
					scenarioMgr_.BuildFluidBlock_OBB(cfg_.fluid[i], dst, params, &carving);
				}
			}

			for (const OBB& cylinder : cfg_.fluidCylinders)
			{
				// keep particle centers one radius inside the cylinder wall
				const float radius = 0.5f * cylinder.uLen;
				const float effRadius = std::max(0.0f, radius - params.particleSizeF * 0.5f);
				const float effRadiusSqu = effRadius * effRadius;
				auto keep = [&](float u, float, float w) -> bool
					{
						const float du = u - radius;
						const float dw = w - radius;
						return (du * du + dw * dw) <= effRadiusSqu;
					};

				scenarioMgr_.BuildFluidBlock_OBB_Filtered(cylinder, dst, params, keep);
			}

			for (const BoundaryMeshEntryConfig& boundaryMesh : cfg_.boundaryBodies)
			{
				BuildBoundaryMesh(scenarioMgr_, boundaryMesh, cfg_.container, dst, params, meshCache);
			}

			for (const RigidMeshEntryConfig& rigidMesh : cfg_.rigidBodies)
			{
				BuildRigidMesh(scenarioMgr_, rigidMesh, dst, params, meshCache);
			}
		}

		std::vector<OBB> GetBoundaryBoxes() const override
		{
			return { cfg_.container };
		}

	private:

		ScenarioMgr& scenarioMgr_;
		BoundaryRigidMeshesConfig cfg_;
	};

	inline BoundaryRigidMeshesConfig LoadBoundaryRigidMeshesConfigFromJson(
		const nlohmann::json& j, ScenarioMgr& scenarioMgr)
	{
		ValidateScenarioType(j, "BoundaryRigidMeshes");
		BoundaryRigidMeshesConfig cfg{};

		cfg.container = ScenarioMgr::ParseOBBFromJson(
			ReadScenarioObject(j, "container", "BoundaryRigidMeshes"), scenarioMgr, "BoundaryRigidMeshes.container");
		// fluid holds one block object or a non-empty array of block objects
		if (ReadScenarioField(j, "fluid", "BoundaryRigidMeshes").is_array())
		{
			const auto& fluidBlocks = ReadScenarioNonEmptyArray(j, "fluid", "BoundaryRigidMeshes");
			for (size_t i = 0; i < fluidBlocks.size(); i++)
			{
				cfg.fluid.push_back(ScenarioMgr::ParseOBBFromJson(
					fluidBlocks[i], scenarioMgr, "BoundaryRigidMeshes.fluid[" + std::to_string(i) + "]"));
			}
		}
		else
		{
			cfg.fluid.push_back(ScenarioMgr::ParseOBBFromJson(
				ReadScenarioObject(j, "fluid", "BoundaryRigidMeshes"), scenarioMgr, "BoundaryRigidMeshes.fluid"));
		}

		// optional, absent means no fluid cylinders
		if (j.contains("fluidCylinders"))
		{
			const auto& cylinders = ReadScenarioNonEmptyArray(j, "fluidCylinders", "BoundaryRigidMeshes");
			for (size_t i = 0; i < cylinders.size(); i++)
			{
				const std::string name = "BoundaryRigidMeshes.fluidCylinders[" + std::to_string(i) + "]";
				OBB cylinder = ScenarioMgr::ParseOBBFromJson(cylinders[i], scenarioMgr, name);
				if (cylinder.uLen != cylinder.wLen)
				{
					throw std::runtime_error(name + " needs equal 'uLen' and 'wLen'.");
				}
				cfg.fluidCylinders.push_back(cylinder);
			}
		}

		cfg.boundaryBodies = LoadBoundaryMeshEntriesFromJson(j, "BoundaryRigidMeshes");
		cfg.rigidBodies = LoadRigidMeshEntriesFromJson(j, "BoundaryRigidMeshes");

		// sanitize fluid lengths
		for (OBB& fluid : cfg.fluid)
		{
			fluid.uLen = std::min(std::max(0.0f, fluid.uLen), cfg.container.uLen);
			fluid.vLen = std::min(std::max(0.0f, fluid.vLen), cfg.container.vLen);
			fluid.wLen = std::min(std::max(0.0f, fluid.wLen), cfg.container.wLen);
		}

		return cfg;
	}

	inline BoundaryRigidMeshesConfig LoadBoundaryRigidMeshesConfigFromProfile(
		const std::string& profile, const std::vector<std::string>& sceneOverrides, ScenarioMgr& scenarioMgr)
	{
		return LoadScenarioConfigFromProfile<BoundaryRigidMeshesConfig>(profile, sceneOverrides, "BoundaryRigidMeshes",
			[&](const nlohmann::json& j)
			{
				BoundaryRigidMeshesConfig cfg = LoadBoundaryRigidMeshesConfigFromJson(j, scenarioMgr);
				ResolveBoundaryMeshModels(cfg.boundaryBodies, "BoundaryRigidMeshes");
				ResolveRigidMeshModels(cfg.rigidBodies, "BoundaryRigidMeshes");
				return cfg;
			});
	}

} // namespace Scene
