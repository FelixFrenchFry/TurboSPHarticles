// main_distributed.cpp

// external
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <optional>
#include <spdlog/spdlog.h>
#include <tbb/global_control.h>

// internal
#include "apps/app_runtime.h"
#include "source/simulation/core/parameters_sim.h"
#include "source/simulation/cpu_simd/simd.h"
#include "source/simulation/distributed/dist_diagnostics.h"
#include "source/simulation/distributed/dist_helpers.h"
#include "source/simulation/distributed/dist_simulation.h"
#include "source/simulation/distributed/mpi_context.h"



int main(int argc, char** argv)
{
	// denormal floats slow down the solver, set before the first TBB call
	CPU::FlushDenormalsToZero();

	App::SetupLogging();

	// outlives the try block, so a failing rank can abort the MPI job from the catch blocks
	std::optional<Dist::MpiContext> mpiContextStorage;

	try // application setup
	{
		// init of MPI context
		Dist::MpiContext& mpiContext = mpiContextStorage.emplace(argc, argv);

		if (mpiContext.IsRoot())
		{
			App::PrintPlatformBanner();
			std::fflush(stdout);
		}
		SPDLOG_INFO_MPI("Launching TSP (distributed application)...", mpiContext);

		auto parse = App::ParseMainOptions(argc, argv, "TSP Distributed", mpiContext.IsRoot());
		if (parse.shouldExit) { return parse.exitCode; }

		std::string profile = parse.options.profile;
		const auto& simOverrides = parse.options.simOverrides;

		// --- [ initialization of manager systems ] -----------------------------------------------

		Sim::SimParamsMgr simParamsMgr{};
		std::string threadBudgetProfile = profile;
		if (!mpiContext.AllTrue(App::LoadSimParams(
			simParamsMgr, threadBudgetProfile, simOverrides, mpiContext.IsRoot())))
		{
			return EXIT_FAILURE;
		}

		// --- [ hardware budgets ] ----------------------------------------------------------------

		const App::ThreadBudget threadBudget = App::ResolveThreadBudget(
			simParamsMgr.SnapshotParams().first.maxThreadsSim, 0);

		Dist::DistDiagnosticsMgr::PrintBuildConfig(mpiContext);
		Dist::DistDiagnosticsMgr::PrintHardwareSpecs(
			mpiContext,
			threadBudget.N_totalThreads,
			threadBudget.N_simThreads,
			threadBudget.N_visThreads);

		// limit TBB to the simulation thread budget on each MPI rank
		tbb::global_control gc(tbb::global_control::max_allowed_parallelism, threadBudget.N_simThreads);

		// main systems
		Dist::DistSimulationMgr distSimulationMgr{
			mpiContext,
			simParamsMgr};

		if (!distSimulationMgr.Init(profile, simOverrides, parse.options.sceneOverrides, false, parse.options.restartCheckpoint))
		{
			return EXIT_FAILURE;
		}
		Dist::DistDiagnosticsMgr::PrintSimParams(
			mpiContext, simParamsMgr.SnapshotParams().first);

		// --- [ main loop ] -----------------------------------------------------------------------

		distSimulationMgr.RunStartupCheck();

		App::AppStopWatcher stopWatcher{};
		stopWatcher.Start([&]()
			{
				distSimulationMgr.RequestStop();
			});

		// simulation runs on the configured simulation thread budget
		const bool runOk = distSimulationMgr.RunSim();
		stopWatcher.Stop();

        // --- [ shutdown ] ------------------------------------------------------------------------

		distSimulationMgr.Shutdown();
		if (!runOk) { return EXIT_FAILURE; }
	}
	catch (const std::exception& ex)
	{
		if (mpiContextStorage) { mpiContextStorage->Abort(ex.what()); }
		SPDLOG_ERROR("Fatal error: {}", ex.what());
		return EXIT_FAILURE;
	}
	catch (...)
	{
		if (mpiContextStorage) { mpiContextStorage->Abort("Unknown exception"); }
		SPDLOG_ERROR("Fatal error: Unknown exception.");
		return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}
