// diagnostics.cpp

// external
#include <algorithm>
#include <cinttypes>
#include <chrono>
#include <cstdio>
#include <spdlog/spdlog.h>
#include <string>
#ifdef _WIN32
	#include <io.h>
	#include <windows.h>
#else
	#include <unistd.h>
#endif

// internal
#include "build_config.h"
#include "diagnostics.h"
#include "source/base/helpers.h"
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/core/simulation.h"
#include "source/eval/bench/benchmarks.h"



namespace
{
	using steady_clock = std::chrono::steady_clock;

	constexpr int N_CLI_SIM_PARAM_LABEL_CHARS = 38;

	struct ProgressState
	{
		bool initialized = false;
		uint64_t startStep = 0;
		uint64_t lastStep = 0;
		steady_clock::time_point startSteady{};
		steady_clock::time_point pauseStart{};
		bool running = false;
		int N_lastLines = 0;
		std::size_t lastProgressLen = 0;
		std::string lastProgressLine{};
	};

	ProgressState& GetProgressState()
	{
		static ProgressState state{};
		return state;
	}

	bool IsStdoutTerminal()
	{
		#ifdef _WIN32
		return _isatty(_fileno(stdout)) != 0;
		#else
		return isatty(fileno(stdout)) != 0;
		#endif
	}

	std::string FormatMemoryUsage(
		const uint64_t N_residentBytes,
		const uint64_t N_peakResidentBytes,
		const uint64_t N_deviceResidentBytes,
		const uint64_t N_peakDeviceResidentBytes)
	{
		char buffer[128];
		std::snprintf(buffer, sizeof(buffer), " | RSS/HWM %.2f/%.2f GB",
			Mem::ConvertFromBytes(Mem::ByteUnit::GB, N_residentBytes),
			Mem::ConvertFromBytes(Mem::ByteUnit::GB, N_peakResidentBytes));
		std::string label = buffer;

		// device memory stays out of the line when no backend reports any
		if (N_deviceResidentBytes > 0ull || N_peakDeviceResidentBytes > 0ull)
		{
			std::snprintf(buffer, sizeof(buffer), " | VRSS/VHWM %.2f/%.2f GB",
				Mem::ConvertFromBytes(Mem::ByteUnit::GB, N_deviceResidentBytes),
				Mem::ConvertFromBytes(Mem::ByteUnit::GB, N_peakDeviceResidentBytes));
			label += buffer;
		}

		return label;
	}

	std::string MakeDisplayExportDir(const std::string& exportDir)
	{
		if (exportDir.empty()) { return "/"; }
		if (exportDir[0] == '/' || exportDir[0] == '\\') { return exportDir; }
		if (exportDir.size() >= 2 && exportDir[1] == ':') { return exportDir; }

		return "/" + exportDir;
	}

} // namespace anonymous

namespace Sim
{
	void DiagnosticsMgr::PrintCliSeparator()
	{
		std::printf("%s\n", CLI_SEPARATOR.c_str());
	}

	void DiagnosticsMgr::PrintCliSectionHeader(const char* title)
	{
		int N_chars = std::printf("--- [ %s ] ", title);
		N_chars = std::max(0, N_chars);

		for (int i = N_chars; i < N_CLI_TABLE_CHARS; i++)
		{
			std::putchar('-');
		}

		std::putchar('\n');
	}

	bool DiagnosticsMgr::ShouldOverwriteProgress(
		const Base::ProgressReportMode mode)
	{
		switch (mode)
		{
		case Base::ProgressReportMode::Auto:
			return IsStdoutTerminal();
		case Base::ProgressReportMode::Overwrite:
			return true;
		case Base::ProgressReportMode::Append:
			return false;
		}
		return false;
	}

	void DiagnosticsMgr::ResetProgress(const uint64_t step)
	{
		ProgressState& state = GetProgressState();
		state = ProgressState{};
		state.initialized = true;
		state.startStep = step;
		state.lastStep = step;
		state.startSteady = steady_clock::now();
		state.pauseStart = state.startSteady;
	}

	void DiagnosticsMgr::SetProgressRunning(const bool running)
	{
		ProgressState& state = GetProgressState();
		if (state.running == running) { return; }

		const auto now = steady_clock::now();
		if (running)
		{
			state.startSteady += now - state.pauseStart;
		}
		else
		{
			state.pauseStart = now;
		}
		state.running = running;
	}

	void DiagnosticsMgr::PrintFinalProgressPeakRam(
		const uint64_t N_residentBytes,
		const uint64_t N_peakResidentBytes,
		const uint64_t N_deviceResidentBytes,
		const uint64_t N_peakDeviceResidentBytes)
	{
		ProgressState& state = GetProgressState();
		if (state.lastProgressLine.empty()) { return; }

		const std::string marker = " | RSS/HWM ";
		const std::size_t markerPos = state.lastProgressLine.find(marker);
		if (markerPos == std::string::npos) { return; }

		std::string line = state.lastProgressLine.substr(0, markerPos);
		line += FormatMemoryUsage(N_residentBytes, N_peakResidentBytes,
			N_deviceResidentBytes, N_peakDeviceResidentBytes);
		SPDLOG_INFO("Final progress report:");
		std::printf("\n%s\n\n", line.c_str());
		std::fflush(stdout);
	}

	void DiagnosticsMgr::PrintBuildConfig()
	{
		printf("\n");
		PrintCliSectionHeader("build configuration");
		PrintCliSeparator();

		printf("%-30s = %s\n", "git revision",
            BuildConfig::gitCommitHash);
		printf("%-30s = %s\n", "build type",
            BuildConfig::buildType);
		printf("%-30s = %s %s\n", "compiler",
			BuildConfig::cxxCompilerId,
			BuildConfig::cxxCompilerVersion);
		printf("%-30s = %s (%u lanes)\n", "cpu simd arch",
			BuildConfig::cpuSimdArch,
			BuildConfig::cpuSimdWidth);
		printf("%-30s = %s\n", "cpu isa compiler flags",
			BuildConfig::cpuIsaCompilerFlags);
	}

    void DiagnosticsMgr::PrintHardwareSpecs(uint32_t N_totalThreads,
											uint32_t N_simThreads,
											uint32_t N_visThreads)
    {
        printf("\n");
		PrintCliSectionHeader("hardware specifications");
		PrintCliSeparator();

        // hostname
        char hostname[256] = "unknown";
		#if defined(_WIN32)
			// windows version
			DWORD size = sizeof(hostname);
			GetComputerNameA(hostname, &size);
		#else
			// linux version
			gethostname(hostname, sizeof(hostname));
		#endif

        printf("%-30s = %s\n", "host name", hostname);
        printf("%-30s = %u\n", "avail threads", N_totalThreads);
        printf("%-30s = %u\n", "sim budget", N_simThreads);
        printf("%-30s = %u\n", "vis budget", N_visThreads);
        printf("\n");
    }

    void DiagnosticsMgr::PrintSimParams(const SimParams& params)
    {
        printf("\n");
		PrintCliSectionHeader("simulation parameters");
		PrintCliSeparator();

        // print table with aligned columns of sim parameters
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "timeStep", params.timeStep);
        printf("%-*s = [ %.6f / %.6f ]\n", N_CLI_SIM_PARAM_LABEL_CHARS, "particleSize [F / B]",
			params.particleSizeF, params.particleSizeB);
        printf("%-*s = [ %.6f / %.6f ]\n", N_CLI_SIM_PARAM_LABEL_CHARS, "particleSizeInv [F / B]",
			params.particleSizeInvF, params.particleSizeInvB);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "kernelSuppRatio", params.kernelSuppRatio);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "kernelRadius", params.kernelRadius);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "kernelRadiusSqu", params.kernelRadiusSqu);
        printf("%-*s = [ %u / %u ]\n", N_CLI_SIM_PARAM_LABEL_CHARS, "expctdNbrCountSoftMax [FF / FB]",
			params.expctdNbrCountSoftMax_FF, params.expctdNbrCountSoftMax_FB);
        printf("%-*s = [ %u / %u ]\n", N_CLI_SIM_PARAM_LABEL_CHARS, "expctdNbrCountHardMax [FF / FB]",
			params.expctdNbrCountHardMax_FF, params.expctdNbrCountHardMax_FB);
        printf("%-*s = [ %u / %u ]\n", N_CLI_SIM_PARAM_LABEL_CHARS, "expctdAvgNbrCountHardMax [FF / FB]",
			params.expctdAvgNbrCountHardMax_FF, params.expctdAvgNbrCountHardMax_FB);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "restDensity",
			params.restDensity);
        printf("%-*s = [ %.6f / %.6f ]\n", N_CLI_SIM_PARAM_LABEL_CHARS, "mass [F / B]",
			params.massF, params.massB);
        printf("%-*s = [ %.6f / %.6f ]\n", N_CLI_SIM_PARAM_LABEL_CHARS, "viscosity [F / B]",
			params.viscosityF, params.viscosityB);
        printf("%-*s = (%.3f, %.3f, %.3f)\n", N_CLI_SIM_PARAM_LABEL_CHARS, "gravity",
            params.gravity.x, params.gravity.y, params.gravity.z);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "pressGamma", params.pressGamma);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "jacobiOmega", params.jacobiOmega);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "jacobiWarmStart", params.jacobiWarmStart);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "densityDevTarget", params.densityDevTarget);
        printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS, "fixedIters", params.fixedIters);
        printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS, "minSolverIters", params.minSolverIters);
        printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS, "maxSolverIters", params.maxSolverIters);
        printf("%-*s = %s\n", N_CLI_SIM_PARAM_LABEL_CHARS, "solverTerminationCond",
            Base::ToCString(params.solverTerminationCond));
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "rigidContactDensityDevTarget",
            params.rigidContactDensityDevTarget);
        printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS, "rigidContactMaxSolverIters",
            params.rigidContactMaxSolverIters);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "rigidContactFriction",
            params.rigidContactFriction);
        printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "gridCellSizeRatio", params.gridCellSizeRatio);
        printf("%-*s = [ %.6f / %.6f ]\n", N_CLI_SIM_PARAM_LABEL_CHARS, "jitterFrac [F / B]",
			params.jitterFracF, params.jitterFracB);
		printf("%-*s = [ %" PRId64 " / %" PRId64 " ]\n", N_CLI_SIM_PARAM_LABEL_CHARS, "jitterSeed [F / B]",
			params.jitterSeedF, params.jitterSeedB);
		printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS, "boundaryLayers", params.boundaryLayers);
		printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"loadBalanceCooldownSteps", params.loadBalanceCooldownSteps);
		printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"loadBalanceForceSteps", params.loadBalanceForceSteps);
		printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"loadBalanceIntervalSteps", params.loadBalanceIntervalSteps);
		printf("%-*s = %s\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"loadBalanceCutFeedback", params.loadBalanceCutFeedback ? "true" : "false");
		printf("%-*s = %s\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"loadBalanceMemoryLimit", params.loadBalanceMemoryLimit ? "true" : "false");
		printf("%-*s = %.6f\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"loadBalanceThreshold", params.loadBalanceThreshold);
		printf("%-*s = [ %.3f / %.3f / %.3f ]\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"sampling B ratio [min/max/probe]",
			params.surfaceSamplingMinDistanceRatioB,
			params.surfaceSamplingMaxDistanceRatioB,
			params.surfaceSamplingCoverageProbeSpacingRatioB);
		printf("%-*s = [ %.6f / %.6f / %.6f ]\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"sampling B dist [min/max/probe]",
			params.surfaceSamplingMinDistanceB,
			params.surfaceSamplingMaxDistanceB,
			params.surfaceSamplingCoverageProbeSpacingB);
		printf("%-*s = [ %.3f / %.3f / %.3f ]\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"sampling R ratio [min/max/probe]",
			params.surfaceSamplingMinDistanceRatioR,
			params.surfaceSamplingMaxDistanceRatioR,
			params.surfaceSamplingCoverageProbeSpacingRatioR);
		printf("%-*s = [ %.6f / %.6f / %.6f ]\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"sampling R dist [min/max/probe]",
			params.surfaceSamplingMinDistanceR,
			params.surfaceSamplingMaxDistanceR,
			params.surfaceSamplingCoverageProbeSpacingR);
		printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"sampling candidates",
			params.surfaceSamplingCandidateMultiplier);
		printf("%-*s = %" PRIu64 "\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"sampling seed", params.surfaceSamplingSeed);

		printf("%-*s = %s\n", N_CLI_SIM_PARAM_LABEL_CHARS, "exportEnabled", params.exportEnabled ? "true" : "false");
		printf("%-*s = %s\n", N_CLI_SIM_PARAM_LABEL_CHARS, "saveFinalState", params.saveFinalState ? "true" : "false");
		const std::string exportDir = MakeDisplayExportDir(params.exportDir);
        printf("%-*s = %s\n", N_CLI_SIM_PARAM_LABEL_CHARS, "exportDir", exportDir.c_str());
		printf("%-*s = %u\n", N_CLI_SIM_PARAM_LABEL_CHARS, "exportInterval", params.exportInterval);
		printf("%-*s = %" PRId64 "\n", N_CLI_SIM_PARAM_LABEL_CHARS, "exportFullStep", params.exportFullStep);
		printf("%-*s = %.3f\n", N_CLI_SIM_PARAM_LABEL_CHARS, "checkpointTime [s]", params.checkpointTime);
		printf("%-*s = [ %.3f / %u ]\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"surface nbr [ratio/count]",
			params.surfaceNbrCountRatio,
			params.surfaceNbrCountThreshold);
		printf("%-*s = %s\n", N_CLI_SIM_PARAM_LABEL_CHARS,
			"progressReportMode", Base::ToCString(params.progressReportMode));
    }

    void DiagnosticsMgr::PrintSimSetup(const Sim::SimulationMgr& simMgr,
									   const SimParams& params)
    {
        printf("\n");
		PrintCliSectionHeader("simulation setup");
		PrintCliSeparator();

        // modes
		printf("%-30s = %s\n", "sim backend",
			Base::ToCString(params.backendType));
        printf("%-30s = %s\n", "sim scenario",
            Base::ToCString(params.scenarioType));

		// TODO: re-enable this output later (temporarily disabled)
		// printf("%-30s = %s\n", "rigid coupling mode",
		// 	Base::ToCString(params.rigidCouplingMode));
		// printf("%-30s = %s\n", "rigid contact diagonal",
		// 	Base::ToCString(params.rigidContactDiagonal));

        // particle counts
        printf("%-30s = [ %u / %u / %u ]\n", "particles [F / B / R]",
            simMgr.simBackend_->GetNumFluidParticles(),
            simMgr.simBackend_->GetNumBoundaryParticles(),
            simMgr.simBackend_->GetNumRigidParticles());
    }

    void DiagnosticsMgr::PrintLatestPerformanceSummaryAndProgress(
        const Bench::BenchmarksTracker& benchmarksTracker,
        const Bench::BenchOpList& benchOps,
        Bench::TimeUnit unit,
        const Base::ProgressReportMode progressReportMode,
        uint64_t step,
        int64_t maxSteps,
        const uint64_t N_residentBytes,
        const uint64_t N_peakResidentBytes,
        const uint64_t N_deviceResidentBytes,
        const uint64_t N_peakDeviceResidentBytes)
    {
        ProgressState& state = GetProgressState();
        const bool overwriteProgress =
            ShouldOverwriteProgress(progressReportMode);

        const bool hasTotal = (maxSteps > 0);
        const uint64_t maxStepsU = hasTotal ? static_cast<uint64_t>(maxSteps) : 0;
        const auto now = steady_clock::now();

        // restart progress timing when the simulation step is reset
        if (!state.initialized || step == 0 || step < state.lastStep)
        {
            const bool wasRunning = state.running;
            ResetProgress(step);
            SetProgressRunning(wasRunning);
        }

        if (step <= state.lastStep) { return; }
        state.lastStep = step;

        // cumulative running time, excluding startup and pauses
        const auto end = state.running ? now : state.pauseStart;
        double elapsedS = std::chrono::duration<double>(end - state.startSteady).count();
        elapsedS = std::max(elapsedS, 1e-14);

        const double stepsPerSec = static_cast<double>(step - state.startStep) / elapsedS;

        // remaining time based on total simulation speed (only if total steps known)
        double remainingS = 0.0;
        if (hasTotal && stepsPerSec > 1e-14 && step < maxStepsU)
        {
            remainingS = static_cast<double>(maxStepsU - step) / stepsPerSec;
        }

        auto fmt_hms = [](double seconds, int& h, int& m, int& s)
            {
                seconds = std::max(seconds, 0.0);
                int N_totalSeconds = static_cast<int>(seconds + 0.5);
                h = N_totalSeconds / 3600;
                m = (N_totalSeconds % 3600) / 60;
                s = N_totalSeconds % 60;
            };

        int elH, elM, elS;
        int etaH = 0, etaM = 0, etaS = 0;
        fmt_hms(elapsedS, elH, elM, elS);
        if (hasTotal)
        {
            fmt_hms(remainingS, etaH, etaM, etaS);
        }

        double percent = 0.0;
        if (hasTotal)
        {
            double progress = std::min(1.0, std::max(0.0,
                static_cast<double>(step) / static_cast<double>(maxStepsU)));
            percent = progress * 100.0;
        }

        // move cursor up to overwrite previous block
        if (overwriteProgress && state.N_lastLines > 0)
        {
            std::printf("\x1b[%dA\r", state.N_lastLines);
        }

        int N_lines = 0;

        // per-operation timing
        std::vector<uint64_t> opLatest(benchOps.size(), 0);
        std::vector<uint64_t> opAvg(benchOps.size(), 0);

        // sum of displayed non-total rows, used to derive unaccounted time
        uint64_t accountedNsLatest = 0;
        uint64_t accountedNsAvg = 0;
        int totalIdx = -1;

        auto SaturatingSubtract = [](const uint64_t a, const uint64_t b)
        {
            return a > b ? a - b : 0;
        };

        for (uint32_t i = 0; i < benchOps.size(); i++)
        {
            const Bench::BenchOp op = benchOps[i];
            const uint64_t opNsLatest = benchmarksTracker.GetBench_Latest(op);
            const uint64_t opNsAvg = benchmarksTracker.GetBench_Avg_OverAll(op);

            opLatest[i] = opNsLatest;
            opAvg[i] = opNsAvg;

            if (op == Bench::BenchOp::Total)
            {
                totalIdx = static_cast<int>(i);
            }
            else
            {
                accountedNsLatest += opNsLatest;
                accountedNsAvg += opNsAvg;
            }
        }

        const uint64_t totalLatestNs = totalIdx >= 0
            ? opLatest[static_cast<std::size_t>(totalIdx)]
            : accountedNsLatest;
        const uint64_t totalAvgNs = totalIdx >= 0
            ? opAvg[static_cast<std::size_t>(totalIdx)]
            : accountedNsAvg;

        const char* unitStr = Bench::UnitLabel(unit);

        char latestLabel[32];
        char avgLabel[32];
        snprintf(latestLabel, sizeof(latestLabel), "cur [%s]", unitStr);
        snprintf(avgLabel, sizeof(avgLabel), "avg [%s]", unitStr);

        std::printf("\n");
        N_lines++;
        // header
        printf("%-*.*s | %12s  %8s | %12s  %8s\n",
            N_CLI_BENCH_LABEL_CHARS, N_CLI_BENCH_LABEL_CHARS, "benchmark summary", latestLabel, "% total", avgLabel, "% total");
        N_lines++;
		PrintCliSeparator();
        N_lines++;

        auto PrintTimingRow =
            [&](const char* name,
                const uint64_t nsLatest,
                const uint64_t nsAvg,
                const bool isTotal)
            {
                const double t_latest = Bench::ConvertFromNs(unit, nsLatest);
                const double t_avg = Bench::ConvertFromNs(unit, nsAvg);

                double pctLatest = 0.0;
                double pctAvg = 0.0;

                if (!isTotal)
                {
                    if (totalLatestNs > 0)
                    {
                        pctLatest = 100.0 * static_cast<double>(nsLatest)
                            / static_cast<double>(totalLatestNs);
                    }
                    if (totalAvgNs > 0)
                    {
                        pctAvg = 100.0 * static_cast<double>(nsAvg)
                            / static_cast<double>(totalAvgNs);
                    }
                }

                if (isTotal)
                {
                    std::printf("%-*.*s | %12.2f  %8s | %12.2f  %8s\n",
                        N_CLI_BENCH_LABEL_CHARS, N_CLI_BENCH_LABEL_CHARS, name, t_latest, "---", t_avg, "---");
                }
                else
                {
					char pctLatestLabel[16];
					char pctAvgLabel[16];
					std::snprintf(pctLatestLabel, sizeof(pctLatestLabel),
						"%.1f %%", pctLatest);
					std::snprintf(pctAvgLabel, sizeof(pctAvgLabel),
						"%.1f %%", pctAvg);

                    std::printf("%-*.*s | %12.2f  %8s | %12.2f  %8s\n",
                        N_CLI_BENCH_LABEL_CHARS, N_CLI_BENCH_LABEL_CHARS, name, t_latest, pctLatestLabel, t_avg, pctAvgLabel);
                }

                N_lines++;
            };

        auto PrintRow = [&](const uint32_t i, const bool isTotal)
            {
                const Bench::BenchOp op = benchOps[i];
                const auto& def = Bench::Definitions[Bench::GetIdx(op)];
                const char* name = isTotal ? "total" : def.name.data();

                PrintTimingRow(name, opLatest[i], opAvg[i], isTotal);
            };

        // regular rows
        for (uint32_t i = 0; i < benchOps.size(); i++)
        {
            if (static_cast<int>(i) == totalIdx) { continue; }
            PrintRow(i, false);
        }

        // total row last
        if (totalIdx >= 0)
        {
            const uint64_t otherLatestNs = SaturatingSubtract(totalLatestNs, accountedNsLatest);
            const uint64_t otherAvgNs = SaturatingSubtract(totalAvgNs, accountedNsAvg);

            PrintTimingRow("other", otherLatestNs, otherAvgNs, false);
			PrintCliSeparator();
            N_lines++;
            PrintRow(static_cast<uint32_t>(totalIdx), true);
        }

        // blank line separating table and progress line
        printf("\n");
        N_lines++;

        // progress line, using printf and padding to overwrite old text cleanly
        char buf[512];

        if (hasTotal)
        {
            snprintf(
                buf, sizeof(buf),
                "%02d:%02d:%02d | %" PRIu64 "/%" PRId64 " steps (%.1f %%) | %.3f steps/s",
                elH, elM, elS,
                step,
                maxSteps,
                percent,
                stepsPerSec
            );
        }
        else
        {
            snprintf(
                buf, sizeof(buf),
                "%02d:%02d:%02d | %" PRIu64 " steps | %.3f steps/s",
                elH, elM, elS,
                step,
                stepsPerSec
            );
        }

		std::string line(buf);
		line += FormatMemoryUsage(N_residentBytes, N_peakResidentBytes,
			N_deviceResidentBytes, N_peakDeviceResidentBytes);
		if (overwriteProgress && line.size() < state.lastProgressLen)
		{
			line.append(state.lastProgressLen - line.size(), ' ');
		}
		state.lastProgressLen = overwriteProgress ? line.size() : 0;
		state.lastProgressLine = line;

        printf("%s\n", line.c_str());
        N_lines++;

        fflush(stdout);

        // remember how many lines were printed
        state.N_lastLines = overwriteProgress ? N_lines : 0;
    }

	void DiagnosticsMgr::PrintMemorySummary_Standalone(
        const Mem::MemoryTracker& memTracker,
        Mem::ByteUnit unit,
        Base::BackendType backendType)
    {
        // pack snapshot
        Sync::MemSnapshot snap{};
        memTracker.PackMemSnapshot(snap);

        constexpr uint8_t BUCKET_COUNT = Mem::GetIdx(Mem::MemBucket::Count);

        const char* unitStr = Mem::UnitLabel(unit);

        char usedLabel[32];
        char allocLabel[32];
        std::snprintf(usedLabel, sizeof(usedLabel), "used [%s]", unitStr);
        std::snprintf(allocLabel, sizeof(allocLabel), "alloc [%s]", unitStr);

		auto PrintSpaceTable = [&](const Mem::MemSpace space,
								   const char* title,
								   const char* totalLabel)
			{
				const uint8_t spaceIdx = Mem::GetIdx(space);

				const Mem::NeighborListMemMax maxNeighborLists = snap.maxNeighborLists[spaceIdx];
				uint64_t N_totalMaxUsedBytes = maxNeighborLists.total.N_usedBytes;
				uint64_t N_totalMaxAllocBytes = maxNeighborLists.total.N_allocBytes;
				for (uint8_t i = 0; i < BUCKET_COUNT; i++)
				{
					if (Mem::IsNeighborListStorage(static_cast<Mem::MemBucket>(i))) { continue; }
					N_totalMaxUsedBytes += snap.max[spaceIdx][i].N_usedBytes;
					N_totalMaxAllocBytes += snap.max[spaceIdx][i].N_allocBytes;
				}

				std::printf("\n");
				std::printf("%-*.*s | %12s  %8s | %12s  %8s\n",
					N_CLI_BENCH_LABEL_CHARS, N_CLI_BENCH_LABEL_CHARS, title, usedLabel, "% fluid", allocLabel, "% fluid");
				PrintCliSeparator();

				auto GetMemBytes = [&](const Mem::MemBucket bucket, const bool alloc)
					{
						const auto& mem = snap.max[spaceIdx][Mem::GetIdx(bucket)];
						return alloc ? mem.N_allocBytes : mem.N_usedBytes;
					};

				auto PrintMemRow = [&](const char* name,
									   const uint64_t N_maxUsedBytes,
									   const char* pctUsedLabel,
									   const uint64_t N_maxAllocBytes,
									   const char* pctAllocLabel)
					{
						const double vMaxUsed = Mem::ConvertFromBytes(unit, N_maxUsedBytes);
						const double vMaxAlloc = Mem::ConvertFromBytes(unit, N_maxAllocBytes);

						std::printf("%-*.*s | %12.2f  %8s | %12.2f  %8s\n",
							N_CLI_BENCH_LABEL_CHARS, N_CLI_BENCH_LABEL_CHARS, name, vMaxUsed, pctUsedLabel, vMaxAlloc, pctAllocLabel);
					};

				auto PrintParticleClassMem = [&](const char* name,
											 const Mem::MemBucket bucketF,
											 const Mem::MemBucket bucketB,
											 const Mem::MemBucket bucketR)
					{
						const bool isNeighborLists = Mem::IsNeighborListStorage(bucketF);
						const uint64_t N_maxUsedBytesF = isNeighborLists
							? maxNeighborLists.fluid.N_usedBytes : GetMemBytes(bucketF, false);
						const uint64_t N_maxUsedBytesB = GetMemBytes(bucketB, false);
						const uint64_t N_maxUsedBytesR = GetMemBytes(bucketR, false);
						const uint64_t N_maxAllocBytesF = isNeighborLists
							? maxNeighborLists.fluid.N_allocBytes : GetMemBytes(bucketF, true);
						const uint64_t N_maxAllocBytesB = GetMemBytes(bucketB, true);
						const uint64_t N_maxAllocBytesR = GetMemBytes(bucketR, true);

						const uint64_t N_maxUsedBytes = isNeighborLists
							? maxNeighborLists.total.N_usedBytes
							: N_maxUsedBytesF + N_maxUsedBytesB + N_maxUsedBytesR;
						const uint64_t N_maxAllocBytes = isNeighborLists
							? maxNeighborLists.total.N_allocBytes
							: N_maxAllocBytesF + N_maxAllocBytesB + N_maxAllocBytesR;

						char pctUsedLabel[16];
						char pctAllocLabel[16];
						if (N_maxUsedBytes > 0ull)
						{
							const double pctUsed = 100.0 * static_cast<double>(N_maxUsedBytesF)
								/ static_cast<double>(N_maxUsedBytes);
							std::snprintf(pctUsedLabel, sizeof(pctUsedLabel),
								"%.1f %%", pctUsed);
						}
						else
						{
							std::snprintf(pctUsedLabel, sizeof(pctUsedLabel), "---");
						}
						if (N_maxAllocBytes > 0ull)
						{
							const double pctAlloc = 100.0 * static_cast<double>(N_maxAllocBytesF)
								/ static_cast<double>(N_maxAllocBytes);
							std::snprintf(pctAllocLabel, sizeof(pctAllocLabel),
								"%.1f %%", pctAlloc);
						}
						else
						{
							std::snprintf(pctAllocLabel, sizeof(pctAllocLabel), "---");
						}

						PrintMemRow(name, N_maxUsedBytes, pctUsedLabel, N_maxAllocBytes, pctAllocLabel);
					};

				// combine particle class buckets for concise CLI output
				PrintParticleClassMem("particle properties",
					Mem::MemBucket::ParticlePropertiesF,
					Mem::MemBucket::ParticlePropertiesB,
					Mem::MemBucket::ParticlePropertiesR);
				PrintParticleClassMem("neighbor search data struct",
					Mem::MemBucket::Neighbors_SearchDataStructF,
					Mem::MemBucket::Neighbors_SearchDataStructB,
					Mem::MemBucket::Neighbors_SearchDataStructR);
				PrintParticleClassMem("neighbor list storage",
					Mem::MemBucket::Neighbors_ListStorageF,
					Mem::MemBucket::Neighbors_ListStorageB,
					Mem::MemBucket::Neighbors_ListStorageR);
				PrintMemRow("misc",
					GetMemBytes(Mem::MemBucket::Misc, false),
					"---",
					GetMemBytes(Mem::MemBucket::Misc, true),
					"---");

				PrintCliSeparator();

				const double tMaxUsed = Mem::ConvertFromBytes(unit, N_totalMaxUsedBytes);
				const double tMaxAlloc = Mem::ConvertFromBytes(unit, N_totalMaxAllocBytes);

				char totalUsedValueLabel[32];
				char totalAllocValueLabel[32];
				std::snprintf(totalUsedValueLabel, sizeof(totalUsedValueLabel), "> %.2f", tMaxUsed);
				std::snprintf(totalAllocValueLabel, sizeof(totalAllocValueLabel), "> %.2f", tMaxAlloc);
				std::printf("%-*.*s | %12s  %8s | %12s  %8s\n",
					N_CLI_BENCH_LABEL_CHARS, N_CLI_BENCH_LABEL_CHARS, totalLabel, totalUsedValueLabel, "---", totalAllocValueLabel, "---");
			};

		switch (backendType)
		{
		case Base::BackendType::GPU_CUDA:
			PrintSpaceTable(Mem::MemSpace::VRAM, "memory usage (VRAM)", "total (VRAM)");
			break;
		case Base::BackendType::CPU_SIMD:
			[[fallthrough]];
		default:
			PrintSpaceTable(Mem::MemSpace::RAM, "memory usage (RAM)", "total (RAM)");
			break;
		}

        std::fflush(stdout);
    }

} // namespace Sim
