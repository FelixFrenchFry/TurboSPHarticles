// snapshot_format.cpp

// external
#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

// internal
#include "source/eval/serial/snapshot_format.h"



namespace
{
	// empty snapshots contain only the header, with no space reserved for absent arrays
	TEST(SnapshotFormatTests, EmptyPopulationsContainOnlyHeader)
	{
		const Export::ExportSnapshotBinInfo info;
		const auto offsets = Export::ComputeExportSnapshotOffsets(info);
		const auto boundary = Export::ComputeStaticBoundaryOffsets(info);

		EXPECT_EQ(offsets.posF, 80u);
		EXPECT_EQ(offsets.vF, 80u);
		EXPECT_EQ(offsets.rankF, 80u);
		EXPECT_EQ(offsets.posR, 80u);
		EXPECT_EQ(offsets.volR, 80u);
		EXPECT_EQ(offsets.bodyIdR, 80u);
		EXPECT_EQ(offsets.rankR, 80u);
		EXPECT_EQ(offsets.cmRB, 80u);
		EXPECT_EQ(offsets.aRB, 80u);
		EXPECT_EQ(offsets.totalBytes, 80u);
		EXPECT_EQ(boundary.posB, 80u);
		EXPECT_EQ(boundary.volB, 80u);
		EXPECT_EQ(boundary.isMeshB, 80u);
		EXPECT_EQ(boundary.totalBytes, 80u);
	}

	// packs two fluid particles, three rigid particles, and their rank IDs in wire order
	TEST(SnapshotFormatTests, ComputesMixedPopulationOffsets)
	{
		Export::ExportSnapshotBinInfo info;
		info.N_F = 2;
		info.N_rankF = 2;
		info.N_R = 3;
		info.N_rankR = 3;

		const auto offsets = Export::ComputeExportSnapshotOffsets(info);

		EXPECT_EQ(offsets.posF, 80u);
		EXPECT_EQ(offsets.vF, 104u);
		EXPECT_EQ(offsets.rankF, 112u);
		EXPECT_EQ(offsets.posR, 116u);
		EXPECT_EQ(offsets.volR, 152u);
		EXPECT_EQ(offsets.bodyIdR, 164u);
		EXPECT_EQ(offsets.rankR, 176u);
		EXPECT_EQ(offsets.totalBytes, 182u);
	}

	// omitting rank IDs moves the rigid fields directly after the fluid fields
	TEST(SnapshotFormatTests, OmitsAbsentRankStorage)
	{
		Export::ExportSnapshotBinInfo info;
		info.N_F = 2;
		info.N_R = 3;

		const auto offsets = Export::ComputeExportSnapshotOffsets(info);

		EXPECT_EQ(offsets.posR, 112u);
		EXPECT_EQ(offsets.volR, 148u);
		EXPECT_EQ(offsets.bodyIdR, 160u);
		EXPECT_EQ(offsets.totalBytes, 172u);
	}

	// places the body centers of mass and row-major orientations after the rigid particle fields
	TEST(SnapshotFormatTests, AppendsRigidBodyPoses)
	{
		Export::ExportSnapshotBinInfo info;
		info.N_R = 3;
		info.N_RB = 2;

		const auto offsets = Export::ComputeExportSnapshotOffsets(info);

		EXPECT_EQ(offsets.posR, 80u);
		EXPECT_EQ(offsets.volR, 116u);
		EXPECT_EQ(offsets.bodyIdR, 128u);
		EXPECT_EQ(offsets.cmRB, 140u);
		EXPECT_EQ(offsets.aRB, 164u);
		EXPECT_EQ(offsets.totalBytes, 236u);
	}

	// packs boundary positions, volumes, and one-byte mesh flags without gaps
	TEST(SnapshotFormatTests, ComputesStaticBoundaryOffsets)
	{
		Export::ExportSnapshotBinInfo info;
		info.N_B = 5;

		const auto offsets = Export::ComputeStaticBoundaryOffsets(info);

		EXPECT_EQ(offsets.posB, 80u);
		EXPECT_EQ(offsets.volB, 140u);
		EXPECT_EQ(offsets.isMeshB, 160u);
		EXPECT_EQ(offsets.totalBytes, 165u);
	}

	// retains offsets above 4 GiB without allocating particle arrays
	TEST(SnapshotFormatTests, KeepsOffsetsWiderThan32Bits)
	{
		Export::ExportSnapshotBinInfo info;
		info.N_F = 268'435'456;

		const auto offsets = Export::ComputeExportSnapshotOffsets(info);

		EXPECT_EQ(offsets.vF, 3'221'225'552ull);
		EXPECT_EQ(offsets.posR, 4'294'967'376ull);
		EXPECT_EQ(offsets.totalBytes, 4'294'967'376ull);
	}

	// rejects counts whose individual fields overflow the byte-size representation
	TEST(SnapshotFormatTests, RejectsFieldSizeOverflow)
	{
		Export::ExportSnapshotBinInfo info;
		info.N_F = std::numeric_limits<uint64_t>::max();
		info.N_B = std::numeric_limits<uint64_t>::max();

		EXPECT_THROW(Export::ComputeExportSnapshotOffsets(info), std::runtime_error);
		EXPECT_THROW(Export::ComputeStaticBoundaryOffsets(info), std::runtime_error);
	}

	// rejects a combined snapshot size that overflows even though each field fits
	TEST(SnapshotFormatTests, RejectsCombinedSizeOverflow)
	{
		Export::ExportSnapshotBinInfo info;
		info.N_F = std::numeric_limits<uint64_t>::max() / 16;

		EXPECT_THROW(Export::ComputeExportSnapshotOffsets(info), std::runtime_error);
	}

	// computes per-population totals and rank offsets for uneven and empty partitions
	TEST(SnapshotFormatTests, ComputesDistributedPopulationLayout)
	{
		const std::vector<uint64_t> rankCounts{ 2, 1, 0, 0, 3, 1, 4, 0, 2 };
		const std::array<uint64_t, 3> expectedTotals{ 6, 4, 3 };
		const std::array<uint64_t, 3> expectedMaxima{ 4, 3, 2 };
		const std::array<std::array<uint64_t, 3>, 3> expectedBegins = {{
			{ 0, 0, 0 }, { 2, 1, 0 }, { 2, 4, 1 }
		}};

		for (int rank = 0; rank < 3; rank++)
		{
			SCOPED_TRACE(rank);
			const auto layout = Export::ComputeDistributedExportLayout(rankCounts, rank);

			EXPECT_EQ(layout.N_total, expectedTotals);
			EXPECT_EQ(layout.N_max, expectedMaxima);
			EXPECT_EQ(layout.beginIdx, expectedBegins[rank]);
		}
	}

	// rejects missing populations and ranks outside the supplied count table
	TEST(SnapshotFormatTests, RejectsMalformedDistributedTables)
	{
		EXPECT_THROW(Export::ComputeDistributedExportLayout({}, 0), std::runtime_error);
		EXPECT_THROW(Export::ComputeDistributedExportLayout({ 1, 2 }, 0), std::runtime_error);
		EXPECT_THROW(Export::ComputeDistributedExportLayout({ 1, 2, 3 }, -1), std::runtime_error);
		EXPECT_THROW(Export::ComputeDistributedExportLayout({ 1, 2, 3 }, 1), std::runtime_error);
	}

	// accepts the largest rank ID representable by the 16-bit snapshot field
	TEST(SnapshotFormatTests, AcceptsMaximumRankId)
	{
		const std::vector<uint64_t> rankCounts(3u * 65'536u, 0);

		EXPECT_NO_THROW(Export::ComputeDistributedExportLayout(rankCounts, 65'535));
	}

	// rejects rank tables that exceed the 16-bit rank-ID range
	TEST(SnapshotFormatTests, RejectsTooManyRanks)
	{
		const std::vector<uint64_t> rankCounts(3u * 65'537u, 0);

		EXPECT_THROW(Export::ComputeDistributedExportLayout(rankCounts, 0), std::runtime_error);
	}

	// rejects rank-local counts above the signed 32-bit particle limit
	TEST(SnapshotFormatTests, RejectsOversizedRankCounts)
	{
		EXPECT_THROW(Export::ComputeDistributedExportLayout({ 2'147'483'648ull, 0, 0 }, 0),
			std::length_error);
	}
}
