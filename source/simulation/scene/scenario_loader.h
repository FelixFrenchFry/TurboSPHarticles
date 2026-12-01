// scenario_loader.h
#pragma once

// external
#include <nlohmann/json.hpp>
#include <optional>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <string>
#include <vector>

// internal
#include "source/base/helpers.h"



namespace Scene
{
	// loads a scenario from the chosen profile, with the default profile as fallback,
	// and applies the '--scene' overrides before parsing it
	template <typename Config, typename LoadConfig>
	inline Config LoadScenarioConfigFromProfile(
		const std::string& profile, const std::vector<std::string>& sceneOverrides,
		const std::string& scenarioName, LoadConfig loadConfig)
	{
		auto TryLoadFromScenarioFile = [&](const std::string& scenariosFile)
			-> std::optional<Config>
			{
				nlohmann::json root;
				if (!Base::LoadJsonObjectFromFile(scenariosFile, root))
				{
					return std::nullopt;
				}

				// expect root["scenarios"] object
				if (!root.contains("scenarios") || !root["scenarios"].is_object())
				{
					return std::nullopt;
				}

				const auto& scenarios = root["scenarios"];
				if (!scenarios.contains(scenarioName))
				{
					return std::nullopt;
				}

				nlohmann::json scenario = scenarios[scenarioName];
				std::string error{};
				if (!Base::ApplySceneOverrides(scenario, scenarioName, sceneOverrides, error))
				{
					throw std::runtime_error(error);
				}

				return loadConfig(scenario);
			};

		// try chosen profile
		if (auto cfg = TryLoadFromScenarioFile(Base::ScenariosPathForProfile(profile))) { return *cfg; }
		SPDLOG_WARN("Could not load {} from '/{}'.", scenarioName, Base::ScenariosPathForProfile(profile));

		// fallback to default profile
		if (profile != "default")
		{
			if (auto cfg = TryLoadFromScenarioFile(Base::ScenariosPathForProfile("default"))) { return *cfg; }
			SPDLOG_WARN("Could not load {} from '/{}'.", scenarioName, Base::ScenariosPathForProfile("default"));
		}

		throw std::runtime_error(
			scenarioName + " is not defined in profile '" + profile + "' or the default profile.");
	}

} // namespace Scene
