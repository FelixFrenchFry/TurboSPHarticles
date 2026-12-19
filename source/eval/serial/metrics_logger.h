// metrics_logger.h
#pragma once

// external
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// internal
#include "source/eval/bench/operations.h"
#include "source/eval/memory/categories.h"
#include "source/eval/stats/metrics.h"
#include "source/simulation/core/parameters_sim.h"



namespace Export
{
	struct LoggingOptions
	{
	#ifdef TSP_LOGS_DIR
		std::filesystem::path baseDir = TSP_LOGS_DIR;
	#else
		std::filesystem::path baseDir = "logs";
	#endif

	#ifdef TSP_EXPORT_DIR
		std::filesystem::path exportBaseDir = TSP_EXPORT_DIR;
	#else
		std::filesystem::path exportBaseDir = "exports";
	#endif

		// rank directory below the run directory, empty for non-distributed runs
		std::filesystem::path rankSubDir{};

		// a zero rank count marks a non-distributed run
		int mpiRank = 0;
		int N_mpiRanks = 0;
	};

	// rank-local particle counts, migrations, halo volumes of one distributed sim step
	struct DistParticleRecordStep
	{
		uint64_t simStep = 0;
		double simTime = 0.0;

		uint64_t N_ownedF = 0;
		uint64_t N_outerF = 0;
		uint64_t N_haloF = 0;
		uint64_t N_ownedB = 0;
		uint64_t N_haloB = 0;
		uint64_t N_ownedR = 0;
		uint64_t N_haloR = 0;

		uint64_t N_sentMigratedF = 0;
		uint64_t N_recvMigratedF = 0;
		uint64_t N_sentMigratedB = 0;
		uint64_t N_recvMigratedB = 0;
		uint64_t N_sentMigratedR = 0;
		uint64_t N_recvMigratedR = 0;

		uint64_t N_sentHaloF = 0;
		uint64_t N_recvHaloF = 0;
		uint64_t N_sentHaloB = 0;
		uint64_t N_recvHaloB = 0;
		uint64_t N_sentHaloR = 0;
		uint64_t N_recvHaloR = 0;

		uint64_t redistRoutePackNs = 0;
		uint64_t redistCountExchangeNs = 0;
		uint64_t redistPayloadExchangeNs = 0;
		uint64_t redistRebuildNs = 0;
		uint64_t redistAgreementNs = 0;
	};

	class LoggingMgr
	{
	public:

		explicit LoggingMgr(LoggingOptions opt = {})
			: loggingOptions_{ std::move(opt) } {}

		// claims the next free run directory below the logs base directory
		// (returns zero on failure, valid run indices start at one)
		uint64_t ReserveNextRunIdx() const;

		// a zero run index reserves one, distributed runs pass a broadcast index
		bool BeginRun(const std::string& configProfile,
					  const std::string& paramsFile,
					  const std::string& scenariosFile,
					  const Sim::SimParams& simParams,
					  const nlohmann::json& cliOverrides,
					  const std::vector<std::string>& sceneOverrides,
					  bool logStatus = true,
					  uint64_t runIdx = 0);

		void EndRun();

		void AppendBenchmarkRecord(const Bench::BenchRecordStep& record);

		void AppendMemoryRecord(const Mem::MemRecordStep& record);

		void AppendDistParticleRecord(const DistParticleRecordStep& record);

		// leaves the cells of disabled stat groups empty
		void AppendStatisticsRecord(const Stats::StatRecordStep& record, const Sim::SimParams& simParams);

		bool IsActive() const { return active_; }

		const std::filesystem::path& GetRunDir() const { return runDir_; }

		// copy startup metadata after the simulation reserves its export directory
		void CopyRunMetaToExportDir(const std::string& exportDir) const;

	private:

		LoggingOptions loggingOptions_;

		std::filesystem::path runDir_{};

		std::ofstream memoryMetricsCsv_{};
		std::ofstream benchmarkMetricsCsv_{};
		std::ofstream distParticleMetricsCsv_{};
		std::ofstream statisticsMetricsCsv_{};

		bool active_ = false;
		bool runMetaWritten_ = false;

		bool CreateRunDirectory(uint64_t runIdx);
		bool OpenBenchmarkMetricsCsv();
		bool OpenMemoryMetricsCsv();
		bool OpenDistParticleMetricsCsv();
		bool OpenStatisticsMetricsCsv();
		bool WriteRunMeta(const std::string& configProfile,
						  const std::string& paramsFile,
						  const std::string& scenariosFile,
						  const Sim::SimParams& simParams,
						  const nlohmann::json& cliOverrides,
						  const std::vector<std::string>& sceneOverrides) const;
		void WriteBenchmarkMetricsHeader();
		void WriteMemoryMetricsHeader();
		void WriteDistParticleMetricsHeader();
		void WriteStatisticsMetricsHeader();
		void Disable();

		static bool TryLoadConfigJson(const std::string& requestedRelPath,
									  nlohmann::json& out,
									  std::string& resolvedRelPath);
		static std::string MakeTimestampString();
		static std::string SanitizeCsvKey(std::string_view src);
	};

} // namespace Export
