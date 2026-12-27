// dist_snapshots.h
#pragma once

// external
#include <cstdint>
#include <string>
#include <vector>

// internal
#include "source/simulation/sync/snapshots.h"
#include "source/simulation/sync/state_sim.h"



namespace Export
{
	class SerializationMgr;
}

namespace Dist
{
	class MpiContext;

	// collective snapshot output and per-rank F/B/R counts for XDMF
	bool SaveDistributedExportSnapshot(
		const Sync::ExportSnapshot& exportSnap,
		const Export::SerializationMgr& serializationMgr,
		const std::string& dir,
		bool includeB,
		bool fullExport,
		const MpiContext& mpiContext,
		std::vector<uint64_t>& rankCounts);

} // namespace Dist
