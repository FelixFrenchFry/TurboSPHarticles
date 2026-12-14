// obj_loading.h
#pragma once

// external
#include <filesystem>
#include <string>

// internal
#include "triangle_surface.h"



namespace Scene
{
	// loads triangle positions and faces from an OBJ model asset
	class ObjMeshLoader
	{
	public:

		explicit ObjMeshLoader(std::filesystem::path modelDirectory);

		TriangleSurfaceMesh Load(const std::string& modelFile) const;

	private:

		std::filesystem::path modelDirectory_;
	};

	// last loaded mesh of one scenario build, consecutive entries of one model file parse it once
	class ObjMeshCache
	{
	public:

		const TriangleSurfaceMesh& Load(const std::filesystem::path& modelDirectory, const std::string& modelFile);

	private:

		std::string key_;
		TriangleSurfaceMesh mesh_;
	};

} // namespace Scene
