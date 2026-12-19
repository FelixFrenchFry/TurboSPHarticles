// rigid_mesh_helpers.h
#pragma once

// external
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/mat3x3.hpp>
#include <glm/vec3.hpp>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// internal
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/sync/state_sim.h"
#include "geometry/obj_loading.h"
#include "geometry/rigid_body_properties.h"
#include "builder.h"
#include "scenario_json.h"



namespace Scene
{
	struct RigidMeshEntryConfig
	{
		// model asset nickname and resolved OBJ file
		std::string modelName;
		std::string modelFile;
		float modelTargetExtent; // target length of the largest local bounding box extent
		glm::mat3 modelSourceToCanonical{ 1.0f }; // local to canonical body orientation
		glm::vec3 modelCenterOfMassOffset{ 0.0f }; // canonical offset relative to target extent
		glm::vec3 modelInertiaScale{ 1.0f }; // inertia factors around canonical X, Y, Z (roll, yaw, pitch)

		// initial rigid body pose
		glm::vec3 rigidBodyCenterOfPosition; // world position of the volume centroid
		float rigidBodyYawDeg; // turn around world Y
		float rigidBodyPitchDeg; // tilt around local Z
		float rigidBodyRollDeg; // tilt around local X

		// rigid body material and motion
		float rigidDensity;
		glm::vec3 rigidInitVel;
		glm::vec3 rigidInitOmega;
		bool rigidKinematic = false; // scripted motion, keeps the initial velocity and spin or eases to a target velocity
		float rigidKinematicStopTime = 0.0f; // time until a kinematic body stops or ends its eased motion, 0 never stops
		uint32_t rigidThrustAxis = 0; // world axis of the target velocity (1 x, 2 y, 3 z), 0 none
		float rigidTargetVel = 0.0f; // target world velocity along the thrust axis, the peak of an eased kinematic body
		float rigidMaxThrustAccel = 0.0f; // largest thrust acceleration of a dynamic body, 0 unlimited
		bool carveFluid = false; // leaves out the fluid lattice sites inside or near the initial pose
	};

	// sets the initial linear and angular motion of a built rigid body
	inline void ApplyInitialRigidBodyState(
		Sync::RigidBodies& rigidBodies,
		const uint32_t bodyIdx,
		const RigidMeshEntryConfig& cfg)
	{
		auto& RB = rigidBodies;

		RB.xVel[bodyIdx] = cfg.rigidInitVel.x;
		RB.yVel[bodyIdx] = cfg.rigidInitVel.y;
		RB.zVel[bodyIdx] = cfg.rigidInitVel.z;

		RB.xOmega[bodyIdx] = cfg.rigidInitOmega.x;
		RB.yOmega[bodyIdx] = cfg.rigidInitOmega.y;
		RB.zOmega[bodyIdx] = cfg.rigidInitOmega.z;

		glm::mat3 orientation{ 1.0f };
		orientation[0] =
			{ RB.a00[bodyIdx], RB.a10[bodyIdx], RB.a20[bodyIdx] };
		orientation[1] =
			{ RB.a01[bodyIdx], RB.a11[bodyIdx], RB.a21[bodyIdx] };
		orientation[2] =
			{ RB.a02[bodyIdx], RB.a12[bodyIdx], RB.a22[bodyIdx] };

		glm::mat3 bodyInertiaInv{ 0.0f };
		bodyInertiaInv[0] =
			{ RB.iBodyInv00[bodyIdx], RB.iBodyInv10[bodyIdx], RB.iBodyInv20[bodyIdx] };
		bodyInertiaInv[1] =
			{ RB.iBodyInv01[bodyIdx], RB.iBodyInv11[bodyIdx], RB.iBodyInv21[bodyIdx] };
		bodyInertiaInv[2] =
			{ RB.iBodyInv02[bodyIdx], RB.iBodyInv12[bodyIdx], RB.iBodyInv22[bodyIdx] };

		const glm::vec3 omegaWorld = cfg.rigidInitOmega;
		const glm::vec3 omegaBody = glm::transpose(orientation) * omegaWorld;
		const glm::vec3 angMomBody = glm::inverse(bodyInertiaInv) * omegaBody;
		const glm::vec3 angMomWorld = orientation * angMomBody;

		RB.xAngMom[bodyIdx] = angMomWorld.x;
		RB.yAngMom[bodyIdx] = angMomWorld.y;
		RB.zAngMom[bodyIdx] = angMomWorld.z;
	}

	// loads a scaled rigid mesh in its effective center-of-mass frame
	inline TriangleSurfaceMesh LoadRigidMeshInBodyFrame(
		const RigidMeshEntryConfig& cfg,
		ObjMeshCache& meshCache,
		RigidBodyPhysicalProperties& properties)
	{
		const std::filesystem::path modelDirectory =
			std::filesystem::path(TSP_CONFIG_DIR).parent_path() /
			"assets" / "models" / "rigid_meshes";
		TriangleSurfaceMesh mesh = meshCache.Load(modelDirectory, cfg.modelFile);

		// scale the model before computing mass and inertia
		ScaleToTargetExtent(mesh, cfg.modelTargetExtent);

		RigidBodyPropertyComputer propertyComputer;
		properties = propertyComputer.Compute(mesh, cfg.rigidDensity,
			cfg.modelInertiaScale, cfg.modelSourceToCanonical);

		// the center offset leaves the effective centroidal inertia unchanged
		const glm::vec3 centerOfMassOffset =
			glm::transpose(cfg.modelSourceToCanonical) *
			(cfg.modelCenterOfMassOffset * cfg.modelTargetExtent);
		const glm::vec3 centerOfMass = properties.centerOfMass + centerOfMassOffset;

		// shift the sampled model into its effective center-of-mass frame
		for (glm::vec3& vertex : mesh.vertices)
		{
			vertex -= centerOfMass;
		}

		return mesh;
	}

	// loads a rigid mesh at its initial pose in world space
	inline TriangleSurfaceMesh LoadRigidMeshInWorld(
		ScenarioMgr& scenarioMgr,
		const RigidMeshEntryConfig& cfg,
		ObjMeshCache& meshCache)
	{
		const glm::mat3 scenarioOrientation =
			scenarioMgr.MakeOrientation_FromEulerAngles(
				cfg.rigidBodyYawDeg,
				cfg.rigidBodyPitchDeg,
				cfg.rigidBodyRollDeg);
		const glm::mat3 rigidBodyOrientation =
			scenarioOrientation * cfg.modelSourceToCanonical;

		const glm::vec3 rigidBodyCenterOfMass = cfg.rigidBodyCenterOfPosition +
			scenarioOrientation * (cfg.modelCenterOfMassOffset * cfg.modelTargetExtent);

		RigidBodyPhysicalProperties properties;
		TriangleSurfaceMesh mesh = LoadRigidMeshInBodyFrame(cfg, meshCache, properties);
		for (glm::vec3& vertex : mesh.vertices)
		{
			vertex = rigidBodyCenterOfMass + rigidBodyOrientation * vertex;
		}

		return mesh;
	}

	// loads, scales, centers, and samples a rigid mesh into a rigid body of single-layer rigid particles
	inline void BuildRigidMesh(
		ScenarioMgr& scenarioMgr,
		const RigidMeshEntryConfig& cfg,
		Sync::UniversalSimState& dst,
		const Sim::SimParams& params,
		ObjMeshCache& meshCache)
	{
		const glm::mat3 scenarioOrientation =
			scenarioMgr.MakeOrientation_FromEulerAngles(
				cfg.rigidBodyYawDeg,
				cfg.rigidBodyPitchDeg,
				cfg.rigidBodyRollDeg);
		const glm::mat3 rigidBodyOrientation =
			scenarioOrientation * cfg.modelSourceToCanonical;

		const glm::vec3 rigidBodyCenterOfMass = cfg.rigidBodyCenterOfPosition +
			scenarioOrientation * (cfg.modelCenterOfMassOffset * cfg.modelTargetExtent);

		RigidBodyPhysicalProperties properties;
		MeshSurfaceSamples sampling;

		// keep the working copy of the mesh scoped to sampling
		{
			TriangleSurfaceMesh mesh = LoadRigidMeshInBodyFrame(cfg, meshCache, properties);

			SPDLOG_INFO("Sampling rigid model '{}' surfaces...", cfg.modelName);
			sampling = scenarioMgr.SampleMeshSurface(std::move(mesh),
				rigidBodyCenterOfMass,
				rigidBodyOrientation,
				params,
				params.surfaceSamplingMinDistanceR,
				params.surfaceSamplingMaxDistanceR,
				params.surfaceSamplingCoverageProbeSpacingR);
		}

		const uint32_t bodyIdx = scenarioMgr.BuildRigidBody_FromSurfaceSamples(
			std::move(sampling),
			rigidBodyCenterOfMass,
			rigidBodyOrientation,
			properties.mass,
			properties.bodyInertiaInv,
			dst,
			params);
		if (bodyIdx == Sync::InvalidRigidBodyId)
		{
			throw std::runtime_error(
				"Rigid model '" + cfg.modelName + "' produced no rigid surface samples.");
		}

		ApplyInitialRigidBodyState(dst.rigidBodies, bodyIdx, cfg);

		// zero inverse mass marks a kinematic body
		if (cfg.rigidKinematic) { dst.rigidBodies.massInv[bodyIdx] = 0.0f; }
		dst.rigidBodies.stopTimeLeft[bodyIdx] = cfg.rigidKinematicStopTime;
		dst.rigidBodies.thrustAxis[bodyIdx] = cfg.rigidThrustAxis;
		dst.rigidBodies.targetVel[bodyIdx] = cfg.rigidTargetVel;
		dst.rigidBodies.maxThrustAccel[bodyIdx] = cfg.rigidMaxThrustAccel;
	}

	// reads one rigid mesh entry (model, target extent, pose, material, and motion)
	inline RigidMeshEntryConfig LoadRigidMeshEntryConfigFromJson(
		const nlohmann::json& j, const std::string& scenarioName)
	{
		RigidMeshEntryConfig cfg{};
		cfg.modelName = ReadScenarioString(j, "model", scenarioName);
		cfg.modelTargetExtent = ReadScenarioFloat(j, "modelTargetExtent", scenarioName);

		const auto& rigidBody = ReadScenarioObject(j, "rigidBody", scenarioName);
		const std::string pose = scenarioName + ".rigidBody";
		cfg.rigidBodyCenterOfPosition = ReadScenarioVector<3>(rigidBody, "centerOfPosition", pose);
		cfg.rigidBodyYawDeg = ReadScenarioFloat(rigidBody, "yawDeg", pose);
		cfg.rigidBodyPitchDeg = ReadScenarioFloat(rigidBody, "pitchDeg", pose);
		cfg.rigidBodyRollDeg = ReadScenarioFloat(rigidBody, "rollDeg", pose);
		cfg.rigidDensity = ReadScenarioFloat(j, "rigidDensity", scenarioName);
		cfg.rigidInitVel = ReadScenarioVector<3>(j, "rigidInitVel", scenarioName);
		cfg.rigidInitOmega = ReadScenarioVector<3>(j, "rigidInitOmega", scenarioName);

		// optional, absent means the fluid lattice ignores the body
		if (const auto it = j.find("carveFluid"); it != j.end())
		{
			if (!it->is_boolean())
			{
				throw std::runtime_error(scenarioName + ".carveFluid must be true or false.");
			}
			cfg.carveFluid = it->get<bool>();
		}

		// optional, absent means a dynamic body
		if (const auto it = j.find("rigidKinematic"); it != j.end())
		{
			if (!it->is_boolean())
			{
				throw std::runtime_error(scenarioName + ".rigidKinematic must be true or false.");
			}
			cfg.rigidKinematic = it->get<bool>();
		}

		// optional, absent means a kinematic body never stops
		if (const auto it = j.find("rigidKinematicStopTime"); it != j.end())
		{
			if (!it->is_number() || !std::isfinite(it->get<float>()) || it->get<float>() < 0.0f || !cfg.rigidKinematic)
			{
				throw std::runtime_error(scenarioName + ".rigidKinematicStopTime must be a finite non-negative number on a kinematic body.");
			}
			cfg.rigidKinematicStopTime = it->get<float>();
		}

		// optional, absent means no thrust, the one number picks the thrust axis
		// (a kinematic body instead eases from rest to the target velocity and back to rest over its stop time)
		if (const auto it = j.find("rigidTargetVel"); it != j.end())
		{
			const std::string path = scenarioName + ".rigidTargetVel";
			const std::string error = path + " must be one number with two nulls, on a kinematic body only with a stop time and no initial motion.";
			const bool kinematicInvalid = cfg.rigidKinematic && (cfg.rigidKinematicStopTime <= 0.0f ||
				cfg.rigidInitVel != glm::vec3(0.0f) || cfg.rigidInitOmega != glm::vec3(0.0f));
			if (!it->is_array() || it->size() != 3 || kinematicInvalid) { throw std::runtime_error(error); }
			for (uint32_t axis = 0; axis < 3; axis++)
			{
				if ((*it)[axis].is_null()) { continue; }
				if (cfg.rigidThrustAxis != 0) { throw std::runtime_error(error); }
				cfg.rigidTargetVel = ParseScenarioFloat((*it)[axis], path + "[" + std::to_string(axis) + "]");
				cfg.rigidThrustAxis = axis + 1;
			}
			if (cfg.rigidThrustAxis == 0) { throw std::runtime_error(error); }
		}

		// optional, absent means unlimited thrust
		if (const auto it = j.find("rigidMaxThrustAccel"); it != j.end())
		{
			if (!it->is_number() || !std::isfinite(it->get<float>()) || it->get<float>() <= 0.0f || cfg.rigidThrustAxis == 0 || cfg.rigidKinematic)
			{
				throw std::runtime_error(scenarioName + ".rigidMaxThrustAccel must be a finite positive number on a dynamic body with a target velocity.");
			}
			cfg.rigidMaxThrustAccel = it->get<float>();
		}

		return cfg;
	}

	// try to resolve a rigid model nickname from a parsed catalog to a file path, optional
	// source-to-canonical orientation, and optional mass properties
	inline bool TryResolveRigidMeshModelFromCatalog(
		const nlohmann::json& root,
		RigidMeshEntryConfig& cfg,
		const std::string& scenarioName)
	{
		if (!root.contains("models") || !root["models"].is_object())
		{
			return false;
		}

		const auto& models = root["models"];
		if (!models.contains(cfg.modelName) || !models[cfg.modelName].is_object())
		{
			return false;
		}

		const auto& model = models[cfg.modelName];
		if (!model.contains("file") || !model["file"].is_string())
		{
			return false;
		}
		cfg.modelFile = model["file"].get<std::string>();
		cfg.modelSourceToCanonical = glm::mat3{ 1.0f };
		cfg.modelCenterOfMassOffset = glm::vec3{ 0.0f };
		cfg.modelInertiaScale = glm::vec3{ 1.0f };

		if (auto it = model.find("sourceToCanonical"); it != model.end())
		{
			if (!it->is_object())
			{
				throw std::runtime_error(
					scenarioName + " rigid model '" + cfg.modelName +
					"' sourceToCanonical must be an object.");
			}

			auto ReadAxis = [&](const char* axisName) -> glm::vec3
				{
					if (!it->contains(axisName) ||
						!(*it)[axisName].is_array() ||
						(*it)[axisName].size() != 3)
					{
						throw std::runtime_error(
							scenarioName + " rigid model '" + cfg.modelName +
							"' sourceToCanonical '" + axisName +
							"' must contain 3 values.");
					}

					const auto& axis = (*it)[axisName];
					const glm::vec3 value
					{
						axis[0].get<float>(),
						axis[1].get<float>(),
						axis[2].get<float>(),
					};
					if (!std::isfinite(value.x) ||
						!std::isfinite(value.y) ||
						!std::isfinite(value.z))
					{
						throw std::runtime_error(
							scenarioName + " rigid model '" + cfg.modelName +
							"' sourceToCanonical values must be finite.");
					}
					return value;
				};

			cfg.modelSourceToCanonical = glm::mat3(
				ReadAxis("uDir"),
				ReadAxis("vDir"),
				ReadAxis("wDir"));
		}

		if (auto it = model.find("massProperties"); it != model.end())
		{
			if (!it->is_object())
			{
				throw std::runtime_error(
					scenarioName + " rigid model '" + cfg.modelName +
					"' massProperties must be an object.");
			}

			if (auto offset = it->find("centerOfMassOffset"); offset != it->end())
			{
				if (!offset->is_array() || offset->size() != 3 ||
					!(*offset)[0].is_number() ||
					!(*offset)[1].is_number() ||
					!(*offset)[2].is_number())
				{
					throw std::runtime_error(
						scenarioName + " rigid model '" + cfg.modelName +
						"' centerOfMassOffset must contain 3 values.");
				}

				cfg.modelCenterOfMassOffset =
				{
					(*offset)[0].get<float>(),
					(*offset)[1].get<float>(),
					(*offset)[2].get<float>(),
				};
				if (!std::isfinite(cfg.modelCenterOfMassOffset.x) ||
					!std::isfinite(cfg.modelCenterOfMassOffset.y) ||
					!std::isfinite(cfg.modelCenterOfMassOffset.z))
				{
					throw std::runtime_error(
						scenarioName + " rigid model '" + cfg.modelName +
						"' centerOfMassOffset values must be finite.");
				}
			}

			if (it->contains("inertiaScale"))
			{
				const std::string context =
					scenarioName + " rigid model '" + cfg.modelName + "'.massProperties";
				cfg.modelInertiaScale = ReadScenarioVector<3>(*it, "inertiaScale", context);
				if (cfg.modelInertiaScale.x <= 0.0f ||
					cfg.modelInertiaScale.y <= 0.0f ||
					cfg.modelInertiaScale.z <= 0.0f)
				{
					throw std::runtime_error(context + ".inertiaScale values must be positive.");
				}
			}
		}

		return true;
	}

	// try to resolve a rigid model nickname after reading the catalog file
	inline bool TryResolveRigidMeshModel(
		const std::filesystem::path& modelsFile,
		RigidMeshEntryConfig& cfg,
		const std::string& scenarioName)
	{
		nlohmann::json root;
		if (!TryReadJsonFile(modelsFile, root)) { return false; }
		return TryResolveRigidMeshModelFromCatalog(root, cfg, scenarioName);
	}

	// reads independently placed mesh entries from a non-empty body array
	inline std::vector<RigidMeshEntryConfig> LoadRigidMeshEntriesFromJson(
		const nlohmann::json& j, const std::string& scenarioName)
	{
		const auto& rigidBodies = ReadScenarioNonEmptyArray(j, "rigidBodies", scenarioName);
		std::vector<RigidMeshEntryConfig> entries;
		entries.reserve(rigidBodies.size());
		for (size_t i = 0; i < rigidBodies.size(); i++)
		{
			entries.push_back(LoadRigidMeshEntryConfigFromJson(rigidBodies[i],
				scenarioName + ".rigidBodies[" + std::to_string(i) + "]"));
		}
		return entries;
	}

	// resolves mesh model nicknames using the existing asset catalog
	inline void ResolveRigidMeshModels(
		std::vector<RigidMeshEntryConfig>& rigidBodies, const std::string& scenarioName)
	{
		const std::filesystem::path modelCatalogPath =
			std::filesystem::path(TSP_CONFIG_DIR).parent_path() /
			"assets" / "models" / "rigid_models.json";

		// one catalog read serves every entry, an unreadable catalog resolves none of them
		nlohmann::json modelCatalog;
		TryReadJsonFile(modelCatalogPath, modelCatalog);
		for (RigidMeshEntryConfig& rigidMesh : rigidBodies)
		{
			if (TryResolveRigidMeshModelFromCatalog(modelCatalog, rigidMesh, scenarioName)) { continue; }

			throw std::runtime_error(
				scenarioName + " rigid model '" + rigidMesh.modelName +
				"' is not defined in the rigid model catalog '" + modelCatalogPath.string() + "'.");
		}
	}

} // namespace Scene
