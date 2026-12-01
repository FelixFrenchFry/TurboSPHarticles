// helpers.cpp

// external
#include <exception>
#include <filesystem>
#include <fstream>
#include <spdlog/spdlog.h>
#include <utility>

// internal
#include "helpers.h"



namespace Base
{
	std::string ParamsPathForProfile(const std::string& profile)
	{
		return profile == "default" ? "params_def.json" : profile + "/params.json";
	}

	std::string ScenariosPathForProfile(const std::string& profile)
	{
		return profile == "default" ? "scenarios_def.json" : profile + "/scenarios.json";
	}

	bool LoadJsonObjectFromFile(
		const std::string& fileName,
		nlohmann::json& out)
	{
		const std::filesystem::path path = std::filesystem::path(TSP_CONFIG_DIR) / fileName;
		std::ifstream in(path);
		if (!in)
		{
			SPDLOG_ERROR("Failed to open JSON file '{}'.",
				path.string());
			return false;
		}

		try
		{
			in >> out;
		}
		catch (const std::exception& ex)
		{
			SPDLOG_ERROR("Failed to parse JSON file '{}': {}",
				path.string(), ex.what());
			return false;
		}

		return true;
	}

	bool ApplySceneOverrides(
		nlohmann::json& scenario,
		const std::string& scenarioName,
		const std::vector<std::string>& overrides,
		std::string& error)
	{
		// integers and floats count as the same type
		const auto SameType = [](const nlohmann::json& a, const nlohmann::json& b)
		{
			return (a.is_number() && b.is_number()) || a.type() == b.type();
		};

		for (const std::string& rawOverride : overrides)
		{
			const size_t iEq = rawOverride.find('=');
			if (iEq == std::string::npos)
			{
				error = "Invalid '--scene' override '" + rawOverride + "'. Expected <scenario>.<key>=<value>.";
				return false;
			}

			const std::string path = rawOverride.substr(0, iEq);
			const std::string valueText = rawOverride.substr(iEq + 1);

			nlohmann::json value{};
			try
			{
				// supports numbers, booleans, arrays/objects and quoted strings
				value = nlohmann::json::parse(valueText);
			}
			catch (const std::exception&)
			{
				// fallback for unquoted strings like CorvetteShip
				value = valueText;
			}

			// the first path segment names the scenario, the rest walks into its object
			size_t iDot = path.find('.');
			if (iDot == std::string::npos)
			{
				error = "Invalid '--scene' override '" + rawOverride + "'. Expected <scenario>.<key>=<value>.";
				return false;
			}
			if (path.substr(0, iDot) != scenarioName)
			{
				error = "Invalid '--scene' override '" + rawOverride
					+ "'. The path has to start with the active scenario '" + scenarioName + "'.";
				return false;
			}

			nlohmann::json* cursor = &scenario;
			while (iDot != std::string::npos)
			{
				const size_t begin = iDot + 1;
				iDot = path.find('.', begin);
				const std::string key = path.substr(begin,
					iDot == std::string::npos ? std::string::npos : iDot - begin);
				if (!cursor->is_object() || !cursor->contains(key))
				{
					error = "Invalid '--scene' override '" + rawOverride
						+ "'. The path does not exist in scenario '" + scenarioName + "'.";
					return false;
				}
				cursor = &(*cursor)[key];
			}

			if (!SameType(*cursor, value))
			{
				error = "Invalid '--scene' override '" + rawOverride
					+ "'. The value type differs from the current value " + cursor->dump() + ".";
				return false;
			}

			*cursor = std::move(value);
		}

		return true;
	}

} // namespace Base
