// metrics_logger.cpp

// external
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <spdlog/spdlog.h>
#include <sstream>
#include <system_error>

// internal
#include "metrics_logger.h"
#include "source/base/helpers.h"
#include "source/simulation/core/build_config.h"



namespace
{
	bool LoadJsonObjectFromFile_Silent(
		const std::string& relPath,
		nlohmann::json& out)
	{
		namespace fs = std::filesystem;

		const fs::path base{ TSP_CONFIG_DIR };
		const fs::path full = base / relPath;

		std::ifstream in(full);
		if (!in) { return false; }

		try
		{
			in >> out;
		}
		catch (const std::exception&)
		{
			return false;
		}

		return out.is_object();
	}

	std::string MakeCompactRunDirString(
		const std::filesystem::path& runDir,
		const std::filesystem::path& baseDir)
	{
		namespace fs = std::filesystem;

		const fs::path base = baseDir.lexically_normal();
		const fs::path logsName = base.filename();
		const fs::path runName = runDir.lexically_normal().lexically_relative(base);

		if (!logsName.empty() && !runName.empty())
		{
			return (fs::path("...") / logsName / runName).generic_string();
		}

		return runDir.lexically_normal().generic_string();
	}

} // namespace anonymous

namespace Export
{
	bool LoggingMgr::BeginRun(
		const std::string& configProfile,
		const std::string& paramsFile,
		const std::string& scenariosFile,
		const Sim::SimParams& simParams,
		const nlohmann::json& cliOverrides,
		const std::vector<std::string>& sceneOverrides,
		const bool logStatus,
		uint64_t runIdx)
	{
		EndRun();

		// non-distributed runs reserve their own run directory
		if (runIdx == 0)
		{
			runIdx = ReserveNextRunIdx();
			if (runIdx == 0) { return false; }
		}

		if (!CreateRunDirectory(runIdx))
		{
			return false;
		}

		if (!WriteRunMeta(configProfile, paramsFile, scenariosFile, simParams, cliOverrides, sceneOverrides))
		{
			SPDLOG_ERROR("Failed to write run metadata for '{}'.",
				runDir_.string());
			Disable();
			return false;
		}
		runMetaWritten_ = true;

		if (!OpenMemoryMetricsCsv())
		{
			SPDLOG_ERROR("Failed to open memory metrics CSV for '{}'.",
				runDir_.string());
			Disable();
			return false;
		}

		if (!OpenBenchmarkMetricsCsv())
		{
			SPDLOG_ERROR("Failed to open benchmark metrics CSV for '{}'.",
				runDir_.string());
			Disable();
			return false;
		}

		WriteMemoryMetricsHeader();
		if (!memoryMetricsCsv_.good())
		{
			SPDLOG_ERROR("Failed to write memory metrics CSV header for '{}'.",
				runDir_.string());
			Disable();
			return false;
		}

		WriteBenchmarkMetricsHeader();
		if (!benchmarkMetricsCsv_.good())
		{
			SPDLOG_ERROR("Failed to write benchmark metrics CSV header for '{}'.",
				runDir_.string());
			Disable();
			return false;
		}

		if (loggingOptions_.N_mpiRanks > 0)
		{
			if (!OpenDistParticleMetricsCsv())
			{
				SPDLOG_ERROR("Failed to open distributed particle metrics CSV for '{}'.",
					runDir_.string());
				Disable();
				return false;
			}

			WriteDistParticleMetricsHeader();
			if (!distParticleMetricsCsv_.good())
			{
				SPDLOG_ERROR("Failed to write distributed particle metrics CSV header for '{}'.",
					runDir_.string());
				Disable();
				return false;
			}
		}

		// statistics are reduced over all ranks, rank 0 writes them once
		if (loggingOptions_.mpiRank == 0)
		{
			if (!OpenStatisticsMetricsCsv())
			{
				SPDLOG_ERROR("Failed to open statistics metrics CSV for '{}'.",
					runDir_.string());
				Disable();
				return false;
			}

			WriteStatisticsMetricsHeader();
			if (!statisticsMetricsCsv_.good())
			{
				SPDLOG_ERROR("Failed to write statistics metrics CSV header for '{}'.",
					runDir_.string());
				Disable();
				return false;
			}
		}

		active_ = true;

		if (logStatus)
		{
			SPDLOG_INFO("Writing run logs to '{}'",
				MakeCompactRunDirString(runDir_, loggingOptions_.baseDir));
		}

		return true;
	}

	void LoggingMgr::EndRun()
	{
		if (memoryMetricsCsv_.is_open())
		{
			memoryMetricsCsv_.flush();
			memoryMetricsCsv_.close();
		}
		if (benchmarkMetricsCsv_.is_open())
		{
			benchmarkMetricsCsv_.flush();
			benchmarkMetricsCsv_.close();
		}
		if (distParticleMetricsCsv_.is_open())
		{
			distParticleMetricsCsv_.flush();
			distParticleMetricsCsv_.close();
		}
		if (statisticsMetricsCsv_.is_open())
		{
			statisticsMetricsCsv_.flush();
			statisticsMetricsCsv_.close();
		}

		active_ = false;
		runMetaWritten_ = false;
		runDir_.clear();
	}

	void LoggingMgr::AppendBenchmarkRecord(
		const Bench::BenchRecordStep& record)
	{
		if (!active_ || !benchmarkMetricsCsv_.is_open()) { return; }

		benchmarkMetricsCsv_ << record.simStep << ','
							 << std::setprecision(17) << record.simTime;

		for (const uint64_t timeNs : record.time)
		{
			benchmarkMetricsCsv_ << ','
								 << std::setprecision(17) << static_cast<double>(timeNs) * 1e-6;
		}

		benchmarkMetricsCsv_ << '\n';
		benchmarkMetricsCsv_.flush();

		if (!benchmarkMetricsCsv_.good())
		{
			SPDLOG_ERROR("Failed while appending benchmark metrics to '{}'.",
				(runDir_ / "benchmark_metrics.csv").string());
			Disable();
		}
	}

	void LoggingMgr::AppendMemoryRecord(
		const Mem::MemRecordStep& record)
	{
		if (!active_ || !memoryMetricsCsv_.is_open()) { return; }

		memoryMetricsCsv_ << record.simStep << ','
						  << std::setprecision(17) << record.simTime;

		for (uint8_t s = 0; s < Mem::GetIdx(Mem::MemSpace::Count); s++)
		{
			uint64_t totalUsed = 0;
			uint64_t totalAlloc = 0;

			for (uint8_t i = 0; i < Mem::GetIdx(Mem::MemBucket::Count); i++)
			{
				const Mem::MemUsage& usage = record.mem[s][i];

				totalUsed += usage.N_usedBytes;
				totalAlloc += usage.N_allocBytes;

				memoryMetricsCsv_ << ','
								  << usage.N_usedBytes << ','
								  << usage.N_allocBytes;
			}

			memoryMetricsCsv_ << ','
							  << totalUsed << ','
							  << totalAlloc;
		}

		memoryMetricsCsv_ << ','
						  << record.process.N_residentBytes << ','
						  << record.process.N_peakResidentBytes << ','
						  << record.device.N_residentBytes << ','
						  << record.device.N_peakResidentBytes << ','
						  << record.device.N_allocBytes << ','
						  << record.device.N_peakAllocBytes
						  << '\n';
		memoryMetricsCsv_.flush();

		if (!memoryMetricsCsv_.good())
		{
			SPDLOG_ERROR("Failed while appending memory metrics to '{}'.",
				(runDir_ / "memory_metrics.csv").string());
			Disable();
		}
	}

	void LoggingMgr::AppendDistParticleRecord(
		const DistParticleRecordStep& record)
	{
		if (!active_ || !distParticleMetricsCsv_.is_open()) { return; }

		distParticleMetricsCsv_ << record.simStep << ','
								<< std::setprecision(17) << record.simTime << ','
								<< record.N_ownedF << ','
								<< record.N_outerF << ','
								<< record.N_haloF << ','
								<< record.N_ownedB << ','
								<< record.N_haloB << ','
								<< record.N_ownedR << ','
								<< record.N_haloR << ','
								<< record.N_sentMigratedF << ','
								<< record.N_recvMigratedF << ','
								<< record.N_sentMigratedB << ','
								<< record.N_recvMigratedB << ','
								<< record.N_sentMigratedR << ','
								<< record.N_recvMigratedR << ','
								<< record.N_sentHaloF << ','
								<< record.N_recvHaloF << ','
								<< record.N_sentHaloB << ','
								<< record.N_recvHaloB << ','
								<< record.N_sentHaloR << ','
								<< record.N_recvHaloR << ','
								<< record.redistRoutePackNs / 1000 << ','
								<< record.redistCountExchangeNs / 1000 << ','
								<< record.redistPayloadExchangeNs / 1000 << ','
								<< record.redistRebuildNs / 1000 << ','
								<< record.redistAgreementNs / 1000
								<< '\n';
		distParticleMetricsCsv_.flush();

		if (!distParticleMetricsCsv_.good())
		{
			SPDLOG_ERROR("Failed while appending distributed particle metrics to '{}'.",
				(runDir_ / "dist_particle_metrics.csv").string());
			Disable();
		}
	}

	void LoggingMgr::AppendStatisticsRecord(
		const Stats::StatRecordStep& record,
		const Sim::SimParams& simParams)
	{
		if (!active_ || !statisticsMetricsCsv_.is_open()) { return; }

		statisticsMetricsCsv_ << record.simStep << ','
							  << std::setprecision(17) << record.simTime;

		for (const auto& def : Stats::Definitions)
		{
			statisticsMetricsCsv_ << ',';

			if (def.group == Stats::StatGroup::Count || simParams.statGroupsEnabled[Stats::GetIdx(def.group)])
			{
				statisticsMetricsCsv_ << std::setprecision(17) << Stats::Get(record, def.metric);
			}
		}

		statisticsMetricsCsv_ << '\n';
		statisticsMetricsCsv_.flush();

		if (!statisticsMetricsCsv_.good())
		{
			SPDLOG_ERROR("Failed while appending statistics metrics to '{}'.",
				(runDir_ / "statistics_metrics.csv").string());
			Disable();
		}
	}

	uint64_t LoggingMgr::ReserveNextRunIdx() const
	{
		namespace fs = std::filesystem;

		std::error_code ec;
		fs::create_directories(loggingOptions_.baseDir, ec);
		if (ec)
		{
			SPDLOG_ERROR("Failed to create logs base directory '{}': {}.",
				loggingOptions_.baseDir.string(), ec.message());
			return 0;
		}

		uint64_t nextIdx = 1;
		// unreadable directory entries fail the reservation
		try
		{
			for (const auto& entry : fs::directory_iterator(loggingOptions_.baseDir))
			{
				if (!entry.is_directory()) { continue; }

				const std::string name = entry.path().filename().string();
				if (name.empty()) { continue; }
				if (!std::all_of(name.begin(), name.end(),
					[](const char ch)
					{
						return std::isdigit(static_cast<unsigned char>(ch)) != 0;
					}))
				{
					continue;
				}

				try
				{
					const uint64_t idx = std::stoull(name);
					nextIdx = std::max(nextIdx, idx + 1);
				}
				catch (const std::exception&)
				{
					// ignore malformed directory names
				}
			}
		}
		catch (const std::exception& ex)
		{
			SPDLOG_ERROR("Failed to iterate logs directory '{}': {}.",
				loggingOptions_.baseDir.string(), ex.what());
			return 0;
		}

		for (uint64_t idx = nextIdx; ; idx++)
		{
			const fs::path candidate = loggingOptions_.baseDir / std::to_string(idx);
			ec.clear();

			if (fs::create_directory(candidate, ec))
			{
				return idx;
			}

			if (ec)
			{
				SPDLOG_ERROR("Failed to create run directory '{}': {}.",
					candidate.string(), ec.message());
				return 0;
			}
		}
	}

	bool LoggingMgr::CreateRunDirectory(const uint64_t runIdx)
	{
		namespace fs = std::filesystem;

		runDir_ = loggingOptions_.baseDir / std::to_string(runIdx);
		if (!loggingOptions_.rankSubDir.empty())
		{
			runDir_ /= loggingOptions_.rankSubDir;
		}

		std::error_code ec;
		fs::create_directories(runDir_, ec);
		if (ec)
		{
			SPDLOG_ERROR("Failed to create run directory '{}': {}.",
				runDir_.string(), ec.message());
			runDir_.clear();
			return false;
		}

		return true;
	}

	bool LoggingMgr::OpenMemoryMetricsCsv()
	{
		const std::filesystem::path csvPath = runDir_ / "memory_metrics.csv";

		memoryMetricsCsv_.open(csvPath, std::ios::out | std::ios::trunc);
		if (!memoryMetricsCsv_.is_open())
		{
			return false;
		}

		memoryMetricsCsv_.imbue(std::locale::classic());

		return true;
	}

	bool LoggingMgr::OpenBenchmarkMetricsCsv()
	{
		const std::filesystem::path csvPath = runDir_ / "benchmark_metrics.csv";

		benchmarkMetricsCsv_.open(csvPath, std::ios::out | std::ios::trunc);
		if (!benchmarkMetricsCsv_.is_open())
		{
			return false;
		}

		benchmarkMetricsCsv_.imbue(std::locale::classic());

		return true;
	}

	bool LoggingMgr::OpenDistParticleMetricsCsv()
	{
		const std::filesystem::path csvPath = runDir_ / "dist_particle_metrics.csv";

		distParticleMetricsCsv_.open(csvPath, std::ios::out | std::ios::trunc);
		if (!distParticleMetricsCsv_.is_open())
		{
			return false;
		}

		distParticleMetricsCsv_.imbue(std::locale::classic());

		return true;
	}

	bool LoggingMgr::OpenStatisticsMetricsCsv()
	{
		const std::filesystem::path csvPath = runDir_ / "statistics_metrics.csv";

		statisticsMetricsCsv_.open(csvPath, std::ios::out | std::ios::trunc);
		if (!statisticsMetricsCsv_.is_open())
		{
			return false;
		}

		statisticsMetricsCsv_.imbue(std::locale::classic());

		return true;
	}

	bool LoggingMgr::WriteRunMeta(
		const std::string& configProfile,
		const std::string& paramsFile,
		const std::string& scenariosFile,
		const Sim::SimParams& simParams,
		const nlohmann::json& cliOverrides,
		const std::vector<std::string>& sceneOverrides) const
	{
		nlohmann::json paramsJson = nullptr;
		nlohmann::json scenariosJson = nullptr;
		std::string resolvedParamsFile{};
		std::string resolvedScenariosFile{};

		const bool hasParamsJson = TryLoadConfigJson(
			paramsFile, paramsJson, resolvedParamsFile);
		const bool hasScenariosJson = TryLoadConfigJson(
			scenariosFile, scenariosJson, resolvedScenariosFile);

		// record the active scenario as the simulation built it
		const std::string scenarioName = Base::ToCString(simParams.scenarioType);
		if (!sceneOverrides.empty() && hasScenariosJson &&
			scenariosJson.contains("scenarios") && scenariosJson["scenarios"].contains(scenarioName))
		{
			nlohmann::json& scenario = scenariosJson["scenarios"][scenarioName];
			nlohmann::json patchedScenario = scenario;
			std::string error{};
			if (Base::ApplySceneOverrides(patchedScenario, scenarioName, sceneOverrides, error))
			{
				scenario = std::move(patchedScenario);
			}
			else
			{
				SPDLOG_WARN("Run metadata keeps the unpatched scenario. {}", error);
			}
		}

		nlohmann::json meta{};
		meta["configProfile"] = configProfile;
		meta["createdAt"] = MakeTimestampString();
		meta["runDir"] = runDir_.string();

		// omitted entirely for non-distributed runs
		if (loggingOptions_.N_mpiRanks > 0)
		{
			meta["mpi"] =
			{
				{ "rank", loggingOptions_.mpiRank },
				{ "size", loggingOptions_.N_mpiRanks }
			};
		}

		meta["buildConfig"] =
		{
			{ "gitCommitHash", Sim::BuildConfig::gitCommitHash },
			{ "buildType", Sim::BuildConfig::buildType },
			{ "compilerId", Sim::BuildConfig::cxxCompilerId },
			{ "compilerVersion", Sim::BuildConfig::cxxCompilerVersion },
			{ "cpuSimd",
				{
					{ "arch", Sim::BuildConfig::cpuSimdArch },
					{ "width", Sim::BuildConfig::cpuSimdWidth }
				}
			},
			{ "cpuIsaCompilerFlags", Sim::BuildConfig::cpuIsaCompilerFlags }
		};

		meta["paramsConfig"] =
		{
			{ "requestedFile", paramsFile },
			{ "resolvedFile", resolvedParamsFile },
			{ "found", hasParamsJson },
			{ "json", paramsJson }
		};

		meta["scenariosConfig"] =
		{
			{ "requestedFile", scenariosFile },
			{ "resolvedFile", resolvedScenariosFile },
			{ "found", hasScenariosJson },
			{ "json", scenariosJson }
		};

		meta["simParams"] = Sim::ToJson(simParams);
		meta["cliOverrides"] = cliOverrides;
		meta["sceneOverrides"] = sceneOverrides;

		const std::filesystem::path metaPath = runDir_ / "run_meta.json";
		std::ofstream out(metaPath, std::ios::out | std::ios::trunc);
		if (!out.is_open())
		{
			return false;
		}

		out.imbue(std::locale::classic());
		out << std::setw(4) << meta << '\n';
		out.close();
		if (!out)
		{
			return false;
		}

		return true;
	}

	void LoggingMgr::CopyRunMetaToExportDir(const std::string& exportDir) const
	{
		if (!runMetaWritten_)
		{
			SPDLOG_WARN("No completed run metadata is available for export to '{}'.", exportDir);
			return;
		}

		// use the metadata captured at run startup
		const std::filesystem::path metaPath = loggingOptions_.exportBaseDir / exportDir / "run_meta.json";
		std::error_code ec;
		std::filesystem::copy_file(
			runDir_ / "run_meta.json",
			metaPath, ec);
		if (ec)
		{
			SPDLOG_WARN("Failed to copy run metadata to '{}': {}.", metaPath.string(), ec.message());
		}
	}

	void LoggingMgr::WriteMemoryMetricsHeader()
	{
		if (!memoryMetricsCsv_.is_open()) { return; }

		memoryMetricsCsv_ << "simStep,simTime";

		for (const auto& spaceDef : Mem::SpaceDefinitions)
		{
			const std::string spaceKey = SanitizeCsvKey(spaceDef.key);

			for (const auto& def : Mem::Definitions)
			{
				const std::string key = spaceKey + "_" + SanitizeCsvKey(def.name);

				memoryMetricsCsv_ << ','
								  << key << "_usedBytes"
								  << ','
								  << key << "_allocBytes";
			}

			memoryMetricsCsv_ << ','
							  << spaceKey << "_total_usedBytes"
							  << ','
							  << spaceKey << "_total_allocBytes";
		}

		memoryMetricsCsv_ << ",process_residentBytes"
						  << ",process_peakResidentBytes"
						  << ",device_residentBytes"
						  << ",device_peakResidentBytes"
						  << ",device_allocBytes"
						  << ",device_peakAllocBytes\n";
	}

	void LoggingMgr::WriteBenchmarkMetricsHeader()
	{
		if (!benchmarkMetricsCsv_.is_open()) { return; }

		benchmarkMetricsCsv_ << "simStep,simTime";

		for (const auto& def : Bench::Definitions)
		{
			benchmarkMetricsCsv_ << ',' << SanitizeCsvKey(def.name) << "_ms";
		}

		benchmarkMetricsCsv_ << '\n';
	}

	void LoggingMgr::WriteDistParticleMetricsHeader()
	{
		if (!distParticleMetricsCsv_.is_open()) { return; }

		distParticleMetricsCsv_
			<< "simStep,simTime,"
			<< "ownedF,outerF,haloF,ownedB,haloB,ownedR,haloR,"
			<< "sentMigratedF,recvMigratedF,sentMigratedB,recvMigratedB,sentMigratedR,recvMigratedR,"
			<< "sentHaloF,recvHaloF,sentHaloB,recvHaloB,sentHaloR,recvHaloR,"
			<< "redistRoutePackUs,redistCountExchangeUs,redistPayloadExchangeUs,redistRebuildUs,redistAgreementUs\n";
	}

	void LoggingMgr::WriteStatisticsMetricsHeader()
	{
		if (!statisticsMetricsCsv_.is_open()) { return; }

		statisticsMetricsCsv_ << "simStep,simTime";

		for (const auto& def : Stats::Definitions)
		{
			statisticsMetricsCsv_ << ',' << SanitizeCsvKey(def.name);

			// percent metrics hold fractions
			if (def.unit == "%") { statisticsMetricsCsv_ << "_frac"; }
		}

		statisticsMetricsCsv_ << '\n';
	}

	void LoggingMgr::Disable()
	{
		if (memoryMetricsCsv_.is_open())
		{
			memoryMetricsCsv_.close();
		}
		if (benchmarkMetricsCsv_.is_open())
		{
			benchmarkMetricsCsv_.close();
		}
		if (distParticleMetricsCsv_.is_open())
		{
			distParticleMetricsCsv_.close();
		}
		if (statisticsMetricsCsv_.is_open())
		{
			statisticsMetricsCsv_.close();
		}

		active_ = false;
	}

	bool LoggingMgr::TryLoadConfigJson(
		const std::string& requestedRelPath,
		nlohmann::json& out,
		std::string& resolvedRelPath)
	{
		out = nullptr;
		resolvedRelPath.clear();

		if (LoadJsonObjectFromFile_Silent(requestedRelPath, out))
		{
			resolvedRelPath = requestedRelPath;
			return true;
		}

		const std::filesystem::path requestedPath{ requestedRelPath };
		const std::string fileName = requestedPath.filename().string();
		std::string fallbackRelPath{};
		if (fileName == "params.json")
		{
			fallbackRelPath = Base::ParamsPathForProfile("default");
		}
		else if (fileName == "scenarios.json")
		{
			fallbackRelPath = Base::ScenariosPathForProfile("default");
		}

		if (!fallbackRelPath.empty() && fallbackRelPath != requestedRelPath)
		{
			if (LoadJsonObjectFromFile_Silent(fallbackRelPath, out))
			{
				resolvedRelPath = fallbackRelPath;
				return true;
			}
		}

		return false;
	}

	std::string LoggingMgr::MakeTimestampString()
	{
		const auto now = std::chrono::system_clock::now();
		const std::time_t t = std::chrono::system_clock::to_time_t(now);

		std::tm tm{};
	#if defined(_WIN32)
		localtime_s(&tm, &t);
	#else
		localtime_r(&t, &tm);
	#endif

		std::ostringstream oss;
		oss << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
		return oss.str();
	}

	std::string LoggingMgr::SanitizeCsvKey(
		std::string_view src)
	{
		std::string out{};
		out.reserve(src.size());

		bool prevUnderscore = false;

		for (const char ch : src)
		{
			if (std::isalnum(static_cast<unsigned char>(ch)))
			{
				out.push_back(static_cast<char>(
					std::tolower(static_cast<unsigned char>(ch))));
				prevUnderscore = false;
			}
			else if (!prevUnderscore)
			{
				out.push_back('_');
				prevUnderscore = true;
			}
		}

		while (!out.empty() && out.front() == '_')
		{
			out.erase(out.begin());
		}
		while (!out.empty() && out.back() == '_')
		{
			out.pop_back();
		}

		return out;
	}

} // namespace Export
