// neighbor_search.cu

// external
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/gather.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>
#include <thrust/tuple.h>

// internal
#include "common.cuh"
#include "distributed/dist_kernels.cuh"
#include "neighbor_search.cuh"
#include "neighbor_search_kernels.cuh"
#include "source/base/helpers.h"
#include "source/simulation/gpu_cuda/gpu_utils.h"



using namespace Sim;

namespace
{
	struct SellChunkPitchIfFormat
	{
		explicit SellChunkPitchIfFormat(const uint8_t targetFormat)
			: targetFormat_{ targetFormat } {}

		__host__ __device__ uint64_t operator()(
			const thrust::tuple<uint16_t, uint8_t>& t) const
		{
			if (thrust::get<1>(t) != targetFormat_) { return 0u; }

			return static_cast<uint64_t>(GPU::SellChunkStoredPitch(thrust::get<0>(t))) * GPU::N_SELL_WIDTH;
		}

		uint8_t targetFormat_;
	};

	inline uint32_t QueryCellSlotCount(const uint32_t cellQueryReach)
	{
		const uint64_t N_queryWidth =
			2ull * static_cast<uint64_t>(cellQueryReach) + 1ull;
		constexpr uint64_t N_maxSlots =
			static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
		if (N_queryWidth > N_maxSlots / N_queryWidth ||
			N_queryWidth * N_queryWidth > N_maxSlots / N_queryWidth) [[unlikely]]
		{
			throw std::runtime_error("GPU compact CLL query-cell cache slot count overflow.");
		}

		const uint64_t N_slots = N_queryWidth * N_queryWidth * N_queryWidth;
		return static_cast<uint32_t>(N_slots);
	}

	inline uint64_t AlignUpBytes(const uint64_t offset, const uint64_t align)
	{
		if (align == 0 || offset > std::numeric_limits<uint64_t>::max() - (align - 1u))
		{
			throw std::length_error("GPU scratch alignment size overflow.");
		}
		return (offset + align - 1u) & ~(align - 1u);
	}

	template <typename T>
	inline uint64_t ReserveScratchElems(uint64_t& cursor, const uint64_t N_elements)
	{
		cursor = AlignUpBytes(cursor, alignof(T));
		const uint64_t offset = cursor;
		if (N_elements > (std::numeric_limits<uint64_t>::max() - cursor) / sizeof(T))
		{
			throw std::length_error("GPU scratch element size overflow.");
		}
		cursor += N_elements * sizeof(T);

		return offset;
	}

	// neighbor list totals collected on the device by the finalize step
	struct NbrListTotals
	{
		// list entries per chunk format, indexed by GPU::NbrChunkFormat
		uint64_t N_formatEntriesFF[2];
		uint64_t N_formatEntriesFB[2];
		uint64_t N_formatEntriesFR[2];
		uint64_t N_formatEntriesRF[2];
		uint64_t N_formatEntriesRB[2];
		uint64_t N_formatEntriesRR[2];
		uint64_t N_totalFF;
		uint64_t N_totalFB;
		uint64_t N_totalFR;
		uint64_t N_totalRF;
		uint64_t N_totalRB;
		uint64_t N_totalRR;
	};

	struct NeighborSearch_FinalizeScratchLayout
	{
		uint64_t chunkOffsetsScratch = 0;
		uint64_t finalizeTotals = 0;
		uint64_t N_totalBytes = 0;
	};

	struct NeighborSearch_CompactBuildScratchLayout
	{
		uint64_t cellId = 0;
		uint64_t sortAltKeys = 0;
		uint64_t sortCubTemp = 0;
		uint64_t cubTempBytes = 0;
		uint64_t sortAltValues = 0;
		uint64_t N_totalBytes = 0;
	};

	struct NeighborSearch_CompactQueryScratchLayout
	{
		uint64_t queryCellRefAnyByCellF = 0;
		uint64_t queryCellRefAnyByCellR = 0;
		uint64_t N_totalBytes = 0;
	};

	// temp storage for radix sorting N pairs with CUB, queried over the full key width
	inline uint64_t QueryCubSortTempStorageBytes(const uint32_t N)
	{
		if (N <= 1u) { return 0; }

		cub::DoubleBuffer<uint64_t> keys;
		cub::DoubleBuffer<uint32_t> values;
		size_t tempBytes = 0;

		GPU::Check(cub::DeviceRadixSort::SortPairs(
			nullptr, tempBytes, keys, values, static_cast<int>(N), 0, 64));

		return tempBytes;
	}

	// device scratch for one radix sort of cell ID / particle index pairs
	struct NeighborSearch_SortScratch
	{
		uint64_t* d_altKeys = nullptr;
		uint32_t* d_altValues = nullptr;
		void* d_cubTemp = nullptr;
		uint64_t cubTempBytes = 0;
		int activeBits = 0;
	};

	inline void SortPairsByCellId(
		uint64_t* const d_cellId,
		uint32_t* const d_particleIdx,
		const NeighborSearch_SortScratch& scratch,
		const uint32_t N,
		cudaStream_t stream)
	{
		if (N <= 1u) { return; }

		cub::DoubleBuffer<uint64_t> keys(d_cellId, scratch.d_altKeys);
		cub::DoubleBuffer<uint32_t> values(d_particleIdx, scratch.d_altValues);
		if (scratch.cubTempBytes > std::numeric_limits<size_t>::max())
		{
			throw std::length_error("CUB temporary storage byte size overflow.");
		}
		size_t tempBytes = static_cast<size_t>(scratch.cubTempBytes);

		GPU::Check(cub::DeviceRadixSort::SortPairs(
			scratch.d_cubTemp, tempBytes, keys, values,
			static_cast<int>(N), 0, scratch.activeBits, stream));

		// an odd pass count leaves both results in the alternate buffers
		if (keys.Current() != d_cellId)
		{
			GPU::Check(cudaMemcpyAsync(
				d_cellId, keys.Current(),
				static_cast<size_t>(N) * sizeof(uint64_t),
				cudaMemcpyDeviceToDevice, stream));
			GPU::Check(cudaMemcpyAsync(
				d_particleIdx, values.Current(),
				static_cast<size_t>(N) * sizeof(uint32_t),
				cudaMemcpyDeviceToDevice, stream));
		}
	}

	// inclusive prefix sum on the stream, with CUB temp storage that persists between calls
	template <typename InputIt, typename OutputIt>
	inline void InclusiveSum_Device(
		InputIt d_in, OutputIt d_out, const uint32_t N,
		DeviceBuffer<uint8_t>& d_tempStorage,
		cudaStream_t stream)
	{
		size_t tempBytes = 0;
		GPU::Check(cub::DeviceScan::InclusiveSum(
			nullptr, tempBytes, d_in, d_out, static_cast<int>(N), stream));
		if (d_tempStorage.Size() < tempBytes)
		{
			GPU::StreamSync(stream);
			d_tempStorage.Resize(tempBytes);
		}

		GPU::Check(cub::DeviceScan::InclusiveSum(
			d_tempStorage.Data(), tempBytes, d_in, d_out, static_cast<int>(N), stream));
	}

	// chunk offset scratch for the larger of the F list scans or the R list scans, which run one after another
	inline NeighborSearch_FinalizeScratchLayout BuildFinalizeScratchLayout(const uint32_t N_F, const uint32_t N_R)
	{
		NeighborSearch_FinalizeScratchLayout layout{};
		uint64_t cursor = 0;
		const uint32_t N_chunks = GPU::SellChunkNumTotal(std::max(N_F, N_R));

		layout.chunkOffsetsScratch = ReserveScratchElems<uint64_t>(
			cursor, static_cast<uint64_t>(N_chunks) + 1ull);
		layout.finalizeTotals = ReserveScratchElems<NbrListTotals>(cursor, 1ull);
		layout.N_totalBytes = cursor;

		return layout;
	}

	inline NeighborSearch_CompactBuildScratchLayout BuildCompactBuildScratchLayout(
		const uint32_t N_F, const uint32_t N_B, const uint32_t N_R)
	{
		NeighborSearch_CompactBuildScratchLayout layout{};
		uint64_t cursor = 0;
		const uint32_t N_sortMax = std::max({ N_F, N_B, N_R });

		layout.cellId = ReserveScratchElems<uint64_t>(cursor, N_sortMax);
		layout.sortAltKeys = ReserveScratchElems<uint64_t>(cursor, N_sortMax);
		layout.cubTempBytes = QueryCubSortTempStorageBytes(N_sortMax);
		layout.sortCubTemp = ReserveScratchElems<uint8_t>(cursor, layout.cubTempBytes);
		layout.sortAltValues = ReserveScratchElems<uint32_t>(cursor, N_sortMax);
		layout.N_totalBytes = cursor;

		return layout;
	}

	// query phase scratch, overlays the build scratch once all sorts and cell lists are done
	// (behind the finalize chunk offsets, which are written between count and fill)
	inline NeighborSearch_CompactQueryScratchLayout BuildCompactQueryScratchLayout(
		const uint32_t N_F, const uint32_t N_R,
		const uint32_t N_nonEmptyCellsF, const uint32_t N_nonEmptyCellsR, const uint32_t N_queryCellSlots)
	{
		NeighborSearch_CompactQueryScratchLayout layout{};
		uint64_t cursor = BuildFinalizeScratchLayout(N_F, N_R).N_totalBytes;

		layout.queryCellRefAnyByCellF = ReserveScratchElems<uint32_t>(cursor,
			static_cast<uint64_t>(N_nonEmptyCellsF) * N_queryCellSlots);
		layout.queryCellRefAnyByCellR = ReserveScratchElems<uint32_t>(cursor,
			static_cast<uint64_t>(N_nonEmptyCellsR) * N_queryCellSlots);
		layout.N_totalBytes = cursor;

		return layout;
	}

	template <typename T>
	inline T* ScratchPtr(DeviceBuffer<uint8_t>& arena, const uint64_t offsetBytes) noexcept
	{
		if (arena.Size() == 0) { return nullptr; }
		return reinterpret_cast<T*>(arena.Data() + offsetBytes);
	}

	template <typename T>
	inline const T* ScratchPtr(const DeviceBuffer<uint8_t>& arena, const uint64_t offsetBytes) noexcept
	{
		if (arena.Size() == 0) { return nullptr; }
		return reinterpret_cast<const T*>(arena.Data() + offsetBytes);
	}

	// thrust temp storage from a device buffer kept between calls, one live allocation at a time
	// (further allocations while it is in use fall back to cudaMalloc)
	struct KeptTempAllocator
	{
		using value_type = char;

		DeviceBuffer<uint8_t>& d_tempStorage;
		cudaStream_t stream;
		bool inUse = false;

		char* allocate(const std::ptrdiff_t N_bytes)
		{
			if (inUse)
			{
				char* ptr = nullptr;
				GPU::Check(cudaMalloc(&ptr, static_cast<size_t>(N_bytes)), "cudaMalloc() thrust temp storage");
				return ptr;
			}

			if (d_tempStorage.Size() < static_cast<uint64_t>(N_bytes))
			{
				GPU::StreamSync(stream);
				d_tempStorage.Resize(static_cast<uint64_t>(N_bytes));
			}
			inUse = true;
			return reinterpret_cast<char*>(d_tempStorage.Data());
		}

		void deallocate(char* ptr, size_t)
		{
			if (ptr == reinterpret_cast<char*>(d_tempStorage.Data())) { inUse = false; }
			else { GPU::Check(cudaFree(ptr), "cudaFree() thrust temp storage"); }
		}
	};

	// union of two sorted unique cell ID lists, returns the merged cell count
	inline uint64_t UnionUniqueCellIds(
		const uint64_t* const d_uniqueCellIdFirst,
		const uint32_t N_cellsFirst,
		const uint64_t* const d_uniqueCellIdSecond,
		const uint32_t N_cellsSecond,
		DeviceBuffer<uint8_t>& d_tempStorage,
		cudaStream_t stream,
		uint64_t* const d_uniqueCellIdOut)
	{
		const auto beginFirst = thrust::device_pointer_cast(d_uniqueCellIdFirst);
		const auto beginSecond = thrust::device_pointer_cast(d_uniqueCellIdSecond);
		const auto beginOut = thrust::device_pointer_cast(d_uniqueCellIdOut);
		auto endOut = beginOut;

		if (N_cellsFirst == 0)
		{
			endOut = thrust::copy(
				thrust::cuda::par_nosync.on(stream),
				beginSecond, beginSecond + N_cellsSecond,
				beginOut);
		}
		else if (N_cellsSecond == 0)
		{
			endOut = thrust::copy(
				thrust::cuda::par_nosync.on(stream),
				beginFirst, beginFirst + N_cellsFirst,
				beginOut);
		}
		else
		{
			KeptTempAllocator alloc{ d_tempStorage, stream };
			endOut = thrust::set_union(
				thrust::cuda::par(alloc).on(stream),
				beginFirst, beginFirst + N_cellsFirst,
				beginSecond, beginSecond + N_cellsSecond,
				beginOut);
		}

		return static_cast<uint64_t>(endOut - beginOut);
	}

	#if defined(_DEBUG)
	inline void CheckNbrListErrorFlag(
		const DeviceBuffer<uint32_t>& d_errorFlag,
		cudaStream_t stream,
		const char* context)
	{
		uint32_t errorFlag = 0u;
		GPU::Copy_DeviceToHost(&errorFlag, d_errorFlag.Data(), 1, stream);
		GPU::StreamSync(stream);

		if (errorFlag == 0u) { return; }

		std::string msg = std::string(context)
			+ " failed while building compressed SELL32 neighbor lists";
		if (errorFlag & GPU::NbrListError_FillOverflow)
		{
			msg += "; fill count exceeded chunk pitch";
		}
		if (errorFlag & GPU::NbrListError_InvalidChunkFormat)
		{
			msg += "; invalid compressed SELL32 chunk format";
		}
		if (errorFlag & GPU::NbrListError_DeltaRangeOverflow)
		{
			msg += "; neighbor index does not fit selected delta format";
		}

		throw std::runtime_error(msg + ".");
	}
	#endif

	__global__ void K_SelectChunkOffsetsByFormat(
		const uint64_t* __restrict__ offsetsByFormat,
		const uint8_t* __restrict__ chunkFormat,
		const uint8_t targetFormat,
		const uint32_t N_chunks,
		// destinations
		uint64_t* __restrict__ chunkOffsets)
	{
		const uint32_t chunk = blockIdx.x * blockDim.x + threadIdx.x;
		if (chunk >= N_chunks) { return; }

		if (chunkFormat[chunk] == targetFormat)
		{
			chunkOffsets[chunk] = offsetsByFormat[chunk];
		}
	}

	// sums the neighbor counts of the three lists of one source species
	__global__ void K_SumSELLNeighborCounts3(
		const uint16_t* __restrict__ nbrCount0,
		const uint16_t* __restrict__ nbrCount1,
		const uint16_t* __restrict__ nbrCount2,
		const uint32_t N,
		// destinations
		uint64_t* __restrict__ N_total0,
		uint64_t* __restrict__ N_total1,
		uint64_t* __restrict__ N_total2)
	{
		uint64_t sum0 = 0u;
		uint64_t sum1 = 0u;
		uint64_t sum2 = 0u;

		const uint32_t stride = gridDim.x * blockDim.x;
		for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride)
		{
			sum0 += static_cast<uint64_t>(nbrCount0[i]);
			sum1 += static_cast<uint64_t>(nbrCount1[i]);
			sum2 += static_cast<uint64_t>(nbrCount2[i]);
		}

		for (uint32_t offset = 16u; offset > 0u; offset >>= 1u)
		{
			sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
			sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
			sum2 += __shfl_down_sync(0xffffffffu, sum2, offset);
		}

		if ((threadIdx.x & 31u) == 0u)
		{
			atomicAdd(reinterpret_cast<unsigned long long*>(N_total0), static_cast<unsigned long long>(sum0));
			atomicAdd(reinterpret_cast<unsigned long long*>(N_total1), static_cast<unsigned long long>(sum1));
			atomicAdd(reinterpret_cast<unsigned long long*>(N_total2), static_cast<unsigned long long>(sum2));
		}
	}

	template <typename T>
	inline Mem::MemUsage MemUsageOf_DeviceBuffer(
		const DeviceBuffer<T>& src) noexcept
	{
		const uint64_t N_bytes = static_cast<uint64_t>(src.Size()) * sizeof(T);

		return Mem::MemUsage{ N_bytes, N_bytes };
	}

	// gathers into raw scratch storage (at least N elements), then copies the gathered data back
	template <typename T>
	inline void ApplyPermutation_DeviceBuffer(
		const uint32_t* d_perm, const uint32_t N,
		DeviceBuffer<T>& d_src, T* d_tmp,
		cudaStream_t stream)
	{
		if (N == 0) { return; }

		thrust::gather(
			thrust::cuda::par_nosync.on(stream),
			thrust::device_pointer_cast(d_perm),
			thrust::device_pointer_cast(d_perm + N),
			thrust::device_pointer_cast(d_src.Data()),
			thrust::device_pointer_cast(d_tmp));

		thrust::copy(
			thrust::cuda::par_nosync.on(stream),
			thrust::device_pointer_cast(d_tmp),
			thrust::device_pointer_cast(d_tmp + N),
			thrust::device_pointer_cast(d_src.Data()));
	}

	template <typename T>
	inline void ApplyPermutation_DeviceBuffer(
		const uint32_t* d_perm, const uint32_t N,
		DeviceBuffer<T>& d_src, DeviceBuffer<T>& d_tmp,
		cudaStream_t stream)
	{
		if (N == 0) { return; }

		// copy back when scratch capacity differs from the source buffer
		if (d_src.Size() != d_tmp.Size())
		{
			ApplyPermutation_DeviceBuffer(d_perm, N, d_src, d_tmp.Data(), stream);
			return;
		}

		thrust::gather(
			thrust::cuda::par_nosync.on(stream),
			thrust::device_pointer_cast(d_perm),
			thrust::device_pointer_cast(d_perm + N),
			thrust::device_pointer_cast(d_src.Data()),
			thrust::device_pointer_cast(d_tmp.Data()));

		// equal-sized buffers exchange their storage instead of copying the gathered data back
		d_src.Swap(d_tmp);
	}

} // namespace anonymous

void SimBackend_GPU_CUDA::FinalizeNeighborLists_Count()
{
	const uint32_t N_chunks = GPU::SellChunkNumTotal(N_F_);
	const uint32_t N_chunksR = GPU::SellChunkNumTotal(N_R_);
	const NeighborSearch_FinalizeScratchLayout scratchLayout = BuildFinalizeScratchLayout(N_F_, N_R_);
	EnsureNsSharedScratchCapacity(scratchLayout.N_totalBytes);
	uint64_t* const d_nbrChunkOffsetsScratch = ScratchPtr<uint64_t>(d_nsSharedScratch_, scratchLayout.chunkOffsetsScratch);
	NbrListTotals* const d_finalizeTotals =
		ScratchPtr<NbrListTotals>(d_nsSharedScratch_, scratchLayout.finalizeTotals);

	// the SELL32 totals are collected on the device and read back together
	GPU::MemsetZero(d_finalizeTotals, 1, stream_);

	const uint32_t N_BLOCK_SIZE = GPU::N_DEFAULT_BLOCK_SIZE;
	const auto scanSELL = [&](
		const char* label,
		const uint32_t N_chunksList,
		const auto& d_nbrChunkMaxCount,
		const auto& d_nbrChunkFormat,
		auto& d_nbrChunkOffsets,
		uint64_t* const d_formatTotalsOut)
	{
		const uint32_t N_GRID_SIZE = (N_chunksList + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		for (uint8_t format = 0; format < 2; format++)
		{
			GPU::MemsetZero(d_nbrChunkOffsetsScratch, 1, stream_);
			InclusiveSum_Device(
				thrust::make_transform_iterator(
					thrust::make_zip_iterator(thrust::make_tuple(
						d_nbrChunkMaxCount.Data(), d_nbrChunkFormat.Data())),
					SellChunkPitchIfFormat(format)),
				d_nbrChunkOffsetsScratch + 1, N_chunksList,
				d_scanTempStorage_, stream_);
			K_SelectChunkOffsetsByFormat<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream_>>>(
				d_nbrChunkOffsetsScratch, d_nbrChunkFormat.Data(), format,
				N_chunksList, d_nbrChunkOffsets.Data());
			GPU::CheckLastKernel(label);
			GPU::Check(
				cudaMemcpyAsync(
					&d_formatTotalsOut[format], d_nbrChunkOffsetsScratch + N_chunksList,
					sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream_),
				"cudaMemcpyAsync() SELL32 total");
		}
	};

	if (N_F_ == 0)
	{
		N_totalFF_ = N_totalFB_ = N_totalFR_ = 0;
		N_packedFF_ = N_packedFB_ = N_packedFR_ = 0;
		N_delta16FF_ = N_delta16FB_ = N_delta16FR_ = 0;
		N_abs32FF_ = N_abs32FB_ = N_abs32FR_ = 0;
		GPU::MemsetZero(d_nbrChunkOffsetsFF_.Data(), 1, stream_);
		GPU::MemsetZero(d_nbrChunkOffsetsFB_.Data(), 1, stream_);
		GPU::MemsetZero(d_nbrChunkOffsetsFR_.Data(), 1, stream_);
	}
	else
	{
		// the FF query placed its lists already
		GPU::Check(
			cudaMemcpyAsync(
				d_finalizeTotals->N_formatEntriesFF, d_nbrListEntriesFF_.Data(),
				2 * sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream_),
			"cudaMemcpyAsync() FF list entries");
		scanSELL("Finalize SELL32 FB", N_chunks, d_nbrChunkMaxCountFB_, d_nbrChunkFormatFB_,
			d_nbrChunkOffsetsFB_, d_finalizeTotals->N_formatEntriesFB);
		scanSELL("Finalize SELL32 FR", N_chunks, d_nbrChunkMaxCountFR_, d_nbrChunkFormatFR_,
			d_nbrChunkOffsetsFR_, d_finalizeTotals->N_formatEntriesFR);

		const uint32_t N_sumGrid = std::min((N_F_ + N_BLOCK_SIZE - 1u) / N_BLOCK_SIZE, 1024u);
		K_SumSELLNeighborCounts3<<<N_sumGrid, N_BLOCK_SIZE, 0, stream_>>>(
			d_nbrCountFF_.Data(), d_nbrCountFB_.Data(), d_nbrCountFR_.Data(), N_F_,
			&d_finalizeTotals->N_totalFF, &d_finalizeTotals->N_totalFB, &d_finalizeTotals->N_totalFR);
		GPU::CheckLastKernel("K_SumSELLNeighborCounts3()");
	}

	if (N_R_ == 0)
	{
		N_totalRF_ = N_totalRB_ = N_totalRR_ = 0;
		N_packedRF_ = N_packedRB_ = N_packedRR_ = 0;
		N_delta16RF_ = N_delta16RB_ = N_delta16RR_ = 0;
		N_abs32RF_ = N_abs32RB_ = N_abs32RR_ = 0;
		GPU::MemsetZero(d_nbrChunkOffsetsRF_.Data(), 1, stream_);
		GPU::MemsetZero(d_nbrChunkOffsetsRB_.Data(), 1, stream_);
		GPU::MemsetZero(d_nbrChunkOffsetsRR_.Data(), 1, stream_);
	}
	else
	{
		scanSELL("Finalize SELL32 RF", N_chunksR, d_nbrChunkMaxCountRF_, d_nbrChunkFormatRF_,
			d_nbrChunkOffsetsRF_, d_finalizeTotals->N_formatEntriesRF);
		scanSELL("Finalize SELL32 RB", N_chunksR, d_nbrChunkMaxCountRB_, d_nbrChunkFormatRB_,
			d_nbrChunkOffsetsRB_, d_finalizeTotals->N_formatEntriesRB);
		scanSELL("Finalize SELL32 RR", N_chunksR, d_nbrChunkMaxCountRR_, d_nbrChunkFormatRR_,
			d_nbrChunkOffsetsRR_, d_finalizeTotals->N_formatEntriesRR);

		const uint32_t N_sumGrid = std::min((N_R_ + N_BLOCK_SIZE - 1u) / N_BLOCK_SIZE, 1024u);
		K_SumSELLNeighborCounts3<<<N_sumGrid, N_BLOCK_SIZE, 0, stream_>>>(
			d_nbrCountRF_.Data(), d_nbrCountRB_.Data(), d_nbrCountRR_.Data(), N_R_,
			&d_finalizeTotals->N_totalRF, &d_finalizeTotals->N_totalRB, &d_finalizeTotals->N_totalRR);
		GPU::CheckLastKernel("K_SumSELLNeighborCounts3()");
	}

	// single host readback for all SELL32 totals
	NbrListTotals h_totals{};
	if (N_F_ > 0 || N_R_ > 0)
	{
		GPU::Copy_DeviceToHost(&h_totals, d_finalizeTotals, 1, stream_);
		GPU::StreamSync(stream_);
	}

	const auto growSELL = [&](auto& buffer, const uint64_t required)
	{
		if (required <= buffer.Size()) { return; }
		buffer.Resize(Sim::CheckedCapacityWithSlack(
			required,
			Base::ExtraPercent(required, extraAllocCapacityPct_),
			std::numeric_limits<uint64_t>::max(),
			"GPU SELL reserve"));
	};

	const auto applySELLTotals = [&](
		const uint64_t delta16Total, const uint64_t abs32Total, const uint64_t countTotal,
		auto& d_nbrListDelta16, auto& d_nbrListAbs32,
		uint64_t& N_total, uint64_t& N_packed, uint64_t& N_delta16, uint64_t& N_abs32)
	{
		N_total = countTotal;
		N_delta16 = delta16Total;
		N_abs32 = abs32Total;
		N_packed = Sim::CheckedParticleAdd(
			Sim::CheckedParticleMultiply(
				N_delta16, sizeof(uint16_t), "GPU SELL packed bytes"),
			Sim::CheckedParticleMultiply(
				N_abs32, sizeof(uint32_t), "GPU SELL packed bytes"),
			"GPU SELL packed bytes");
		growSELL(d_nbrListDelta16, N_delta16);
		growSELL(d_nbrListAbs32, N_abs32);
	};

	const uint8_t idxDelta16 = static_cast<uint8_t>(GPU::NbrChunkFormat::Delta16);
	const uint8_t idxAbs32 = static_cast<uint8_t>(GPU::NbrChunkFormat::Abs32);
	if (N_F_ > 0)
	{
		nbrListsFitFF_ =
			h_totals.N_formatEntriesFF[idxDelta16] <= d_nbrListDelta16FF_.Size() &&
			h_totals.N_formatEntriesFF[idxAbs32] <= d_nbrListAbs32FF_.Size();
		applySELLTotals(
			h_totals.N_formatEntriesFF[idxDelta16], h_totals.N_formatEntriesFF[idxAbs32], h_totals.N_totalFF,
			d_nbrListDelta16FF_, d_nbrListAbs32FF_, N_totalFF_, N_packedFF_, N_delta16FF_, N_abs32FF_);
		applySELLTotals(
			h_totals.N_formatEntriesFB[idxDelta16], h_totals.N_formatEntriesFB[idxAbs32], h_totals.N_totalFB,
			d_nbrListDelta16FB_, d_nbrListAbs32FB_, N_totalFB_, N_packedFB_, N_delta16FB_, N_abs32FB_);
		applySELLTotals(
			h_totals.N_formatEntriesFR[idxDelta16], h_totals.N_formatEntriesFR[idxAbs32], h_totals.N_totalFR,
			d_nbrListDelta16FR_, d_nbrListAbs32FR_, N_totalFR_, N_packedFR_, N_delta16FR_, N_abs32FR_);
	}
	if (N_R_ > 0)
	{
		applySELLTotals(
			h_totals.N_formatEntriesRF[idxDelta16], h_totals.N_formatEntriesRF[idxAbs32], h_totals.N_totalRF,
			d_nbrListDelta16RF_, d_nbrListAbs32RF_, N_totalRF_, N_packedRF_, N_delta16RF_, N_abs32RF_);
		applySELLTotals(
			h_totals.N_formatEntriesRB[idxDelta16], h_totals.N_formatEntriesRB[idxAbs32], h_totals.N_totalRB,
			d_nbrListDelta16RB_, d_nbrListAbs32RB_, N_totalRB_, N_packedRB_, N_delta16RB_, N_abs32RB_);
		applySELLTotals(
			h_totals.N_formatEntriesRR[idxDelta16], h_totals.N_formatEntriesRR[idxAbs32], h_totals.N_totalRR,
			d_nbrListDelta16RR_, d_nbrListAbs32RR_, N_totalRR_, N_packedRR_, N_delta16RR_, N_abs32RR_);
	}
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::Init()
{
	cellSize_ = 0.0f;
	cellSizeInv_ = 0.0f;
	cellQueryReach_ = 1;
	cellFrame_ = {};
	N_nonEmptyCellsF_ = 0;
	N_nonEmptyCellsB_ = 0;
	N_nonEmptyCellsR_ = 0;
	N_nonEmptyCellsAny_ = 0;
	N_queryCellSlots_ = 0;
	cellPrefixShift_ = 0;
	N_cellPrefixBuckets_ = N_CELL_PREFIX_BUCKETS;
	particlesMatchCurrentCellOrder_ = false;
	cellIdsAvailableForReuse_ = false;
	InvalidateStaticBoundary();

	d_uniqueCellIdF_.Release();
	d_cellStartIdxF_.Release();
	d_sortedParticleIdxF_.Release();
	d_uniqueCellIdB_.Release();
	d_cellStartIdxB_.Release();
	d_uniqueCellIdR_.Release();
	d_cellStartIdxR_.Release();
	d_sortedParticleIdxR_.Release();
	d_uniqueCellIdAny_.Release();
	d_cellPrefixStartIdxAny_.Release();
	d_cellPrefixStartIdxHaloAny_.Release();
	d_cellRangeByAny_.Release();
	d_cellRangeRByAny_.Release();
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::UpdateStaticBoundaryState()
{
	const bool sameBoundary = !be_.useDistributedParticleLayout_ &&
		staticBoundaryCellSize_ == cellSize_ &&
		std::memcmp(&staticBoundaryCellFrame_, &cellFrame_, sizeof(CellCoordFrame)) == 0;
	if (sameBoundary) { return; }

	InvalidateStaticBoundary();
	staticBoundaryCellSize_ = cellSize_;
	staticBoundaryCellFrame_ = cellFrame_;
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::UpdateCellFrame()
{
	cellFrame_ = {};

	if (!be_.simDomainBoundsValid_ || Base::ApproxEqu(cellSize_, 0.0f))
	{
		throw std::runtime_error(
			"GPU compact CLL requires valid simulation-domain bounds and cell size.");
	}

	const int64_t cxMin = static_cast<int64_t>(
		std::floor(be_.simDomainMin_.x * cellSizeInv_));
	const int64_t cyMin = static_cast<int64_t>(
		std::floor(be_.simDomainMin_.y * cellSizeInv_));
	const int64_t czMin = static_cast<int64_t>(
		std::floor(be_.simDomainMin_.z * cellSizeInv_));
	const int64_t cxMax = static_cast<int64_t>(
		std::floor(be_.simDomainMax_.x * cellSizeInv_));
	const int64_t cyMax = static_cast<int64_t>(
		std::floor(be_.simDomainMax_.y * cellSizeInv_));
	const int64_t czMax = static_cast<int64_t>(
		std::floor(be_.simDomainMax_.z * cellSizeInv_));

	// include the query reach to make every stencil cell stays inside the frame
	const int64_t frameMargin = static_cast<int64_t>(cellQueryReach_);
	const int64_t frameOrigX = cxMin - frameMargin;
	const int64_t frameOrigY = cyMin - frameMargin;
	const int64_t frameOrigZ = czMin - frameMargin;
	const int64_t frameMaxX = cxMax + frameMargin;
	const int64_t frameMaxY = cyMax + frameMargin;
	const int64_t frameMaxZ = czMax + frameMargin;

	CellCoordFrame nextFrame{};
	if (!TryBuildCellCoordFrame(
		frameOrigX, frameOrigY, frameOrigZ,
		frameMaxX, frameMaxY, frameMaxZ,
		nextFrame))
	{
		throw std::runtime_error(
			"GPU compact CLL cell frame [" + std::to_string(frameMaxX - frameOrigX + 1) + ", "
			+ std::to_string(frameMaxY - frameOrigY + 1) + ", " + std::to_string(frameMaxZ - frameOrigZ + 1)
			+ "] exceeds the supported range (signed 32-bit coordinates and up to "
			+ std::to_string(N_MAX_CELL_FRAME_AXIS_CELLS) + " cells per axis).");
	}

	cellFrame_ = nextFrame;
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::Construct(const SimParams& params)
{
	const uint32_t N_F = be_.N_F_;
	const uint32_t N_B = be_.N_B_;
	const uint32_t N_R = be_.N_R_;
	const uint32_t N_ownedF = be_.useDistributedParticleLayout_ ? be_.N_ownedF_ : N_F;
	const uint32_t N_ownedB = be_.useDistributedParticleLayout_ ? be_.N_ownedB_ : N_B;
	const uint32_t N_ownedR = be_.useDistributedParticleLayout_ ? be_.N_ownedR_ : N_R;

	if (N_F == 0 && N_B == 0 && N_R == 0)
	{
		std::cerr << "Warning: Cannot construct neighbor search for an empty simulation.\n";

		N_nonEmptyCellsF_ = 0;
		N_nonEmptyCellsB_ = 0;
		N_nonEmptyCellsR_ = 0;
		N_nonEmptyCellsAny_ = 0;
		N_queryCellSlots_ = 0;
		cellPrefixShift_ = 0;
		N_cellPrefixBuckets_ = N_CELL_PREFIX_BUCKETS;
		particlesMatchCurrentCellOrder_ = false;
		cellIdsAvailableForReuse_ = false;
		InvalidateStaticBoundary();

		d_uniqueCellIdF_.Release();
		d_cellStartIdxF_.Release();
		d_sortedParticleIdxF_.Release();
		d_uniqueCellIdB_.Release();
		d_cellStartIdxB_.Release();
		d_uniqueCellIdR_.Release();
		d_cellStartIdxR_.Release();
		d_sortedParticleIdxR_.Release();
		d_uniqueCellIdAny_.Release();
		d_cellPrefixStartIdxAny_.Release();
		d_cellPrefixStartIdxHaloAny_.Release();
		d_cellRangeByAny_.Release();
		d_cellRangeRByAny_.Release();

		return;
	}

	cellSize_ = params.kernelRadius * params.gridCellSizeRatio;
	cellSizeInv_ = Base::ApproxEqu(cellSize_, 0.0f) ? 0.0f : (1.0f / cellSize_);
	const float querySpanCells = Base::ApproxEqu(cellSize_, 0.0f)
		? 0.0f : (params.kernelRadius / cellSize_);
	cellQueryReach_ = Base::ApproxEqu(cellSize_, 0.0f)
		? 1u : std::max<uint32_t>(1u,
			static_cast<uint32_t>(std::ceil(std::max(0.0f, querySpanCells - 1e-6f))));
	UpdateCellFrame();
	UpdateStaticBoundaryState();

	const uint32_t N_spatialCellIdBits = CellIdBits(cellFrame_);
	// sort keys carry the out-of-frame flag, plus the halo flag with the distributed layout
	const uint32_t N_cellIdFlagBits = be_.useDistributedParticleLayout_ ? 2u : 1u;
	// owned and halo particles of a cell sit in separate cells with the distributed layout
	const uint32_t N_cellIdPartitions = be_.useDistributedParticleLayout_ ? 2u : 1u;
	EnsureStorageAllocation();
	const NeighborSearch_CompactBuildScratchLayout scratchLayout =
		BuildCompactBuildScratchLayout(N_F, N_B, N_R);
	uint64_t* const d_cellId = ScratchPtr<uint64_t>(be_.d_nsSharedScratch_, scratchLayout.cellId);
	const NeighborSearch_SortScratch sortScratch{
		ScratchPtr<uint64_t>(be_.d_nsSharedScratch_, scratchLayout.sortAltKeys),
		ScratchPtr<uint32_t>(be_.d_nsSharedScratch_, scratchLayout.sortAltValues),
		ScratchPtr<uint8_t>(be_.d_nsSharedScratch_, scratchLayout.sortCubTemp),
		scratchLayout.cubTempBytes,
		static_cast<int>(N_spatialCellIdBits + N_cellIdFlagBits) };

	GPU::NeighborSearch_ReloadConstants(
		be_.N_F_, be_.N_B_, be_.N_R_, params.kernelRadius, cellSize_, cellQueryReach_,
		0.0f, 0.0f, 0.0f,
		cellFrame_, 0u, 0u,
		N_spatialCellIdBits, N_cellIdPartitions,
		be_.stream_);

	// if DataReOrder() already computed and permuted the per-particle cell IDs for this step,
	// then they can be reused directly here and no re-computation is needed
	const bool canReuseCellIds = particlesMatchCurrentCellOrder_ && cellIdsAvailableForReuse_;

	if (!canReuseCellIds)
	{
		cellIdsAvailableForReuse_ = false;

		// --- [ cell coordinates and indices for fluid particles ] ----------------------------------

		if (N_F > 0) // fluid
		{
			GPU::Launch_FillCellIdAndInitParticleIdx(
				be_.d_xPosF_.Data(), be_.d_yPosF_.Data(), be_.d_zPosF_.Data(),
				N_F, N_ownedF, be_.stream_, d_cellId, d_sortedParticleIdxF_.Data());

			// --- [ sort particle indices by cell IDs ] ---------------------------------------------

			SortPairsByCellId(
				d_cellId, d_sortedParticleIdxF_.Data(), sortScratch, N_F, be_.stream_);
		}
	}

	// --- [ build compact cell list and fill in cell start indices ] --------------------------------

	if (N_F > 0) // fluid
	{
		BuildCompactCellList(d_uniqueCellIdF_, d_cellStartIdxF_, d_sortedParticleIdxF_.Data(),
			d_cellId, N_F, N_nonEmptyCellsF_);
	}
	else
	{
		N_nonEmptyCellsF_ = 0;
	}

	// reuse d_cellId and d_sortedParticleIdxF_ sequentially for B and R cell lists
	if (N_B > 0 && !staticBoundaryCellListBuilt_) // B
	{
		uint32_t* const d_permB = d_sortedParticleIdxF_.Data();
		GPU::Launch_FillCellIdAndInitParticleIdx(
			be_.d_xPosB_.Data(), be_.d_yPosB_.Data(), be_.d_zPosB_.Data(),
			N_B, N_ownedB, be_.stream_, d_cellId, d_permB);

		// DataReOrder() already sorted B particles for this step, only check/sort standalone
		if (!canReuseCellIds)
		{
			const bool isSortedB = (N_B <= 1u) || thrust::is_sorted(
				thrust::cuda::par.on(be_.stream_),
				thrust::device_pointer_cast(d_cellId),
				thrust::device_pointer_cast(d_cellId + N_B));
			if (!isSortedB)
			{
				SortPairsByCellId(d_cellId, d_permB, sortScratch, N_B, be_.stream_);
			}
		}

		BuildCompactCellList(d_uniqueCellIdB_, d_cellStartIdxB_, d_permB,
			d_cellId, N_B, N_nonEmptyCellsB_);
		staticBoundaryCellListBuilt_ = staticBoundarySorted_;
	}
	else if (N_B == 0)
	{
		N_nonEmptyCellsB_ = 0;
	}

	// R particles are stored in cell order by DataReOrder(), only their cell keys are rebuilt
	if (N_R > 0) // R
	{
		GPU::Launch_FillCellIdAndInitParticleIdx(
			be_.d_xPosR_.Data(), be_.d_yPosR_.Data(), be_.d_zPosR_.Data(),
			N_R, N_ownedR, be_.stream_, d_cellId, d_sortedParticleIdxR_.Data());

		BuildCompactCellList(d_uniqueCellIdR_, d_cellStartIdxR_, d_sortedParticleIdxF_.Data(),
			d_cellId, N_R, N_nonEmptyCellsR_);
	}
	else
	{
		N_nonEmptyCellsR_ = 0;
	}

	BuildMergedCompactCellRanges();

	// query phase scratch overlays the build scratch, which is dead from here on
	// (the halo stencil cells get slots of their own behind the owned ones)
	N_queryCellSlots_ = QueryCellSlotCount(cellQueryReach_) * N_cellIdPartitions;
	be_.EnsureNsSharedScratchCapacity(BuildCompactQueryScratchLayout(
		N_F, N_R, N_nonEmptyCellsF_, N_nonEmptyCellsR_, N_queryCellSlots_).N_totalBytes);

	BuildCellPrefixStartIdx();
	BuildQueryCellRefCache();

	// the compact cell IDs live in shared scratch and are no longer considered reusable
	// after construction completes, since later query/finalize phases alias that storage
	cellIdsAvailableForReuse_ = false;
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::QueryFluidNeighborBlocks(
	const uint32_t N_ownedF, const uint8_t* particleFlagsF)
{
	const NeighborSearch_CompactQueryScratchLayout scratchLayout = BuildCompactQueryScratchLayout(
		be_.N_F_, be_.N_R_, N_nonEmptyCellsF_, N_nonEmptyCellsR_, N_queryCellSlots_);

	GPU::MemsetZero(be_.d_nbrListEntriesFF_.Data(), 2, be_.stream_);
	GPU::Launch_CellLinkedList_Compact_Query_FF(
		be_.d_xPosF_.Data(), be_.d_yPosF_.Data(), be_.d_zPosF_.Data(),
		d_cellRangeByAny_.Data(),
		d_sortedParticleIdxF_.Data(),
		ScratchPtr<uint32_t>(be_.d_nsSharedScratch_, scratchLayout.queryCellRefAnyByCellF),
		N_queryCellSlots_, be_.N_F_, N_ownedF, particleFlagsF,
		be_.d_nbrListDelta16FF_.Size(), be_.d_nbrListAbs32FF_.Size(), be_.stream_,
		be_.d_nbrListEntriesFF_.Data(), be_.d_nbrCountFF_.Data(),
		be_.d_nbrChunkBlockCountFF_.Data(),
		be_.d_nbrChunkBaseIdxFF_.Data(), be_.d_nbrChunkBaseIdx2FF_.Data(),
		be_.d_nbrChunkFormatFF_.Data(), be_.d_nbrChunkOffsetsFF_.Data(),
		be_.d_nbrListDelta16FF_.Data(), be_.d_nbrListAbs32FF_.Data());
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::Query_Count(const SimParams& params)
{
	// distributed steps only build neighbor lists for the owned particles,
	// plus the first halo layer in DoubleHalo mode, which computes its own pressure accelerations
	const bool useSelectedFluidCenters = be_.useDistributedStepWork_;
	const uint32_t N_ownedF = useSelectedFluidCenters ? be_.N_ownedF_ : be_.N_F_;
	const uint32_t N_ownedR = useSelectedFluidCenters ? be_.N_ownedR_ : be_.N_R_;
	const uint8_t* const particleFlagsF =
		(useSelectedFluidCenters && params.distHaloMode == Base::DistHaloMode::DoubleHalo)
		? be_.d_pressureAccFluidParticleFlags_.Data() : nullptr;

	if (!particlesMatchCurrentCellOrder_)
	{
		throw std::runtime_error(
			"GPU compact CLL query requires particle arrays to match the compact cell ordering");
	}

	// (no count reset needed, query overwrites every per-particle count)

	const NeighborSearch_CompactQueryScratchLayout scratchLayout = BuildCompactQueryScratchLayout(
		be_.N_F_, be_.N_R_, N_nonEmptyCellsF_, N_nonEmptyCellsR_, N_queryCellSlots_);

	if (be_.N_F_ > 0)
	{
		QueryFluidNeighborBlocks(N_ownedF, particleFlagsF);

		GPU::Launch_CellLinkedList_Compact_Query_Count_FB_FR(
			be_.d_xPosF_.Data(), be_.d_yPosF_.Data(), be_.d_zPosF_.Data(),
			be_.d_xPosB_.Data(), be_.d_yPosB_.Data(), be_.d_zPosB_.Data(),
			be_.d_xPosR_.Data(), be_.d_yPosR_.Data(), be_.d_zPosR_.Data(),
			d_cellRangeByAny_.Data(),
			d_sortedParticleIdxF_.Data(),
			ScratchPtr<uint32_t>(be_.d_nsSharedScratch_, scratchLayout.queryCellRefAnyByCellF),
			d_cellRangeRByAny_.Data(),
			N_queryCellSlots_, be_.N_F_, be_.N_B_, be_.N_R_,
			N_ownedF, particleFlagsF, be_.stream_,
			be_.d_nbrCountFB_.Data(), be_.d_nbrCountFR_.Data(),
			be_.d_nbrChunkMaxCountFB_.Data(),
			be_.d_nbrChunkMaxCountFR_.Data(),
			be_.d_nbrChunkBaseIdxFB_.Data(),
			be_.d_nbrChunkBaseIdxFR_.Data(),
			be_.d_nbrChunkFormatFB_.Data(),
			be_.d_nbrChunkFormatFR_.Data());
	}

	GPU::Launch_CellLinkedList_Compact_Query_Count_RF_RB_RR(
		be_.d_xPosF_.Data(), be_.d_yPosF_.Data(), be_.d_zPosF_.Data(),
		be_.d_xPosB_.Data(), be_.d_yPosB_.Data(), be_.d_zPosB_.Data(),
		be_.d_xPosR_.Data(), be_.d_yPosR_.Data(), be_.d_zPosR_.Data(),
		be_.d_bodyIdR_.Data(),
		d_cellRangeByAny_.Data(),
		d_sortedParticleIdxR_.Data(),
		ScratchPtr<uint32_t>(be_.d_nsSharedScratch_, scratchLayout.queryCellRefAnyByCellR),
		d_cellRangeRByAny_.Data(),
		N_queryCellSlots_, be_.N_F_, be_.N_B_, be_.N_R_, N_ownedR, be_.stream_,
		be_.d_nbrCountRF_.Data(), be_.d_nbrCountRB_.Data(), be_.d_nbrCountRR_.Data(),
		be_.d_nbrChunkMaxCountRF_.Data(), be_.d_nbrChunkMaxCountRB_.Data(), be_.d_nbrChunkMaxCountRR_.Data(),
		be_.d_nbrChunkBaseIdxRF_.Data(), be_.d_nbrChunkBaseIdxRB_.Data(), be_.d_nbrChunkBaseIdxRR_.Data(),
		be_.d_nbrChunkFormatRF_.Data(), be_.d_nbrChunkFormatRB_.Data(), be_.d_nbrChunkFormatRR_.Data());
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::Query_Fill(const SimParams& params)
{
	// distributed steps only build neighbor lists for the owned particles,
	// plus the first halo layer in DoubleHalo mode, which computes its own pressure accelerations
	const bool useSelectedFluidCenters = be_.useDistributedStepWork_;
	const uint32_t N_ownedF = useSelectedFluidCenters ? be_.N_ownedF_ : be_.N_F_;
	const uint32_t N_ownedR = useSelectedFluidCenters ? be_.N_ownedR_ : be_.N_R_;
	const uint8_t* const particleFlagsF =
		(useSelectedFluidCenters && params.distHaloMode == Base::DistHaloMode::DoubleHalo)
		? be_.d_pressureAccFluidParticleFlags_.Data() : nullptr;

	if (!particlesMatchCurrentCellOrder_)
	{
		throw std::runtime_error(
			"GPU compact CLL query requires particle arrays to match the compact cell ordering");
	}

	// reset overflow before filling packed SELL32 lists
	GPU::MemsetZero(be_.d_nbrOverflowFlag_.Data(), 1, be_.stream_);

	const NeighborSearch_CompactQueryScratchLayout scratchLayout = BuildCompactQueryScratchLayout(
		be_.N_F_, be_.N_R_, N_nonEmptyCellsF_, N_nonEmptyCellsR_, N_queryCellSlots_);

	if (be_.N_F_ > 0)
	{
		// FF lists without enough space were only counted
		if (!be_.nbrListsFitFF_) { QueryFluidNeighborBlocks(N_ownedF, particleFlagsF); }

		GPU::Launch_CellLinkedList_Compact_Query_Fill_FB_FR(
			be_.d_xPosF_.Data(), be_.d_yPosF_.Data(), be_.d_zPosF_.Data(),
			be_.d_xPosB_.Data(), be_.d_yPosB_.Data(), be_.d_zPosB_.Data(),
			be_.d_xPosR_.Data(), be_.d_yPosR_.Data(), be_.d_zPosR_.Data(),
			d_cellRangeByAny_.Data(),
			d_sortedParticleIdxF_.Data(),
			ScratchPtr<uint32_t>(be_.d_nsSharedScratch_, scratchLayout.queryCellRefAnyByCellF),
			d_cellRangeRByAny_.Data(),
			N_queryCellSlots_, be_.N_F_, be_.N_B_, be_.N_R_,
			N_ownedF, particleFlagsF, be_.stream_,
			be_.d_nbrChunkMaxCountFB_.Data(),
			be_.d_nbrChunkMaxCountFR_.Data(),
			be_.d_nbrChunkOffsetsFB_.Data(),
			be_.d_nbrChunkOffsetsFR_.Data(),
			be_.d_nbrChunkBaseIdxFB_.Data(),
			be_.d_nbrChunkBaseIdxFR_.Data(),
			be_.d_nbrChunkFormatFB_.Data(),
			be_.d_nbrChunkFormatFR_.Data(),
			be_.d_nbrListDelta16FB_.Data(),
			be_.d_nbrListDelta16FR_.Data(),
			be_.d_nbrListAbs32FB_.Data(),
			be_.d_nbrListAbs32FR_.Data(),
			be_.d_nbrOverflowFlag_.Data());
	}

	GPU::Launch_CellLinkedList_Compact_Query_Fill_RF_RB_RR(
		be_.d_xPosF_.Data(), be_.d_yPosF_.Data(), be_.d_zPosF_.Data(),
		be_.d_xPosB_.Data(), be_.d_yPosB_.Data(), be_.d_zPosB_.Data(),
		be_.d_xPosR_.Data(), be_.d_yPosR_.Data(), be_.d_zPosR_.Data(),
		be_.d_bodyIdR_.Data(),
		d_cellRangeByAny_.Data(),
		d_sortedParticleIdxR_.Data(),
		ScratchPtr<uint32_t>(be_.d_nsSharedScratch_, scratchLayout.queryCellRefAnyByCellR),
		d_cellRangeRByAny_.Data(),
		N_queryCellSlots_, be_.N_F_, be_.N_B_, be_.N_R_, N_ownedR, be_.stream_,
		be_.d_nbrChunkMaxCountRF_.Data(), be_.d_nbrChunkMaxCountRB_.Data(), be_.d_nbrChunkMaxCountRR_.Data(),
		be_.d_nbrChunkOffsetsRF_.Data(), be_.d_nbrChunkOffsetsRB_.Data(), be_.d_nbrChunkOffsetsRR_.Data(),
		be_.d_nbrChunkBaseIdxRF_.Data(), be_.d_nbrChunkBaseIdxRB_.Data(), be_.d_nbrChunkBaseIdxRR_.Data(),
		be_.d_nbrChunkFormatRF_.Data(), be_.d_nbrChunkFormatRB_.Data(), be_.d_nbrChunkFormatRR_.Data(),
		be_.d_nbrListDelta16RF_.Data(), be_.d_nbrListDelta16RB_.Data(), be_.d_nbrListDelta16RR_.Data(),
		be_.d_nbrListAbs32RF_.Data(), be_.d_nbrListAbs32RB_.Data(), be_.d_nbrListAbs32RR_.Data(),
		be_.d_nbrOverflowFlag_.Data());

	#if defined(_DEBUG)
	CheckNbrListErrorFlag(be_.d_nbrOverflowFlag_, be_.stream_,
		"GPU compact CLL SELL32 fill-query");
	#endif
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::DataReOrder(const SimParams& params)
{
	ReOrderParticleData(params, true);
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::DataReOrder_SolverStep(const SimParams& params)
{
	ReOrderParticleData(params, false);
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::ReOrderParticleData(
	const SimParams& params,
	const bool permuteSolverFields)
{
	const uint32_t N_F = be_.N_F_;
	const uint32_t N_B = be_.N_B_;
	const uint32_t N_R = be_.N_R_;
	const uint32_t N_ownedF = be_.useDistributedParticleLayout_ ? be_.N_ownedF_ : N_F;
	const uint32_t N_ownedB = be_.useDistributedParticleLayout_ ? be_.N_ownedB_ : N_B;
	const uint32_t N_ownedR = be_.useDistributedParticleLayout_ ? be_.N_ownedR_ : N_R;

	if (N_F == 0 && N_B == 0 && N_R == 0)
	{
		particlesMatchCurrentCellOrder_ = true;
		cellIdsAvailableForReuse_ = false;
		N_queryCellSlots_ = 0;
		return;
	}

	particlesMatchCurrentCellOrder_ = false;
	cellIdsAvailableForReuse_ = false;

	cellSize_ = params.kernelRadius * params.gridCellSizeRatio;
	cellSizeInv_ = Base::ApproxEqu(cellSize_, 0.0f) ? 0.0f : (1.0f / cellSize_);
	const float querySpanCells = Base::ApproxEqu(cellSize_, 0.0f)
		? 0.0f : (params.kernelRadius / cellSize_);
	cellQueryReach_ = Base::ApproxEqu(cellSize_, 0.0f)
		? 1u : std::max<uint32_t>(1u,
		static_cast<uint32_t>(std::ceil(std::max(0.0f, querySpanCells - 1e-6f))));
	UpdateCellFrame();
	UpdateStaticBoundaryState();

	const uint32_t N_spatialCellIdBits = CellIdBits(cellFrame_);
	// sort keys carry the out-of-frame flag, plus the halo flag with the distributed layout
	const uint32_t N_cellIdFlagBits = be_.useDistributedParticleLayout_ ? 2u : 1u;
	// owned and halo particles of a cell sit in separate cells with the distributed layout
	const uint32_t N_cellIdPartitions = be_.useDistributedParticleLayout_ ? 2u : 1u;
	EnsureStorageAllocation();
	const NeighborSearch_CompactBuildScratchLayout scratchLayout =
		BuildCompactBuildScratchLayout(N_F, N_B, be_.N_R_);
	uint64_t* const d_cellId = ScratchPtr<uint64_t>(be_.d_nsSharedScratch_, scratchLayout.cellId);
	const NeighborSearch_SortScratch sortScratch{
		ScratchPtr<uint64_t>(be_.d_nsSharedScratch_, scratchLayout.sortAltKeys),
		ScratchPtr<uint32_t>(be_.d_nsSharedScratch_, scratchLayout.sortAltValues),
		ScratchPtr<uint8_t>(be_.d_nsSharedScratch_, scratchLayout.sortCubTemp),
		scratchLayout.cubTempBytes,
		static_cast<int>(N_spatialCellIdBits + N_cellIdFlagBits) };

	GPU::NeighborSearch_ReloadConstants(
		be_.N_F_, be_.N_B_, be_.N_R_, params.kernelRadius, cellSize_, cellQueryReach_,
		0.0f, 0.0f, 0.0f,
		cellFrame_, 0u, 0u,
		N_spatialCellIdBits, N_cellIdPartitions,
		be_.stream_);

	// re-order B particles sequentially before F re-ordering uses the shared build scratch
	if (N_B > 0 && !staticBoundarySorted_)
	{
		uint32_t* const d_permB = d_sortedParticleIdxF_.Data();
		GPU::Launch_FillCellIdAndInitParticleIdx(
			be_.d_xPosB_.Data(), be_.d_yPosB_.Data(), be_.d_zPosB_.Data(),
			N_B, N_ownedB, be_.stream_, d_cellId, d_permB);

		const bool isSortedB = (N_B <= 1u) || thrust::is_sorted(
			thrust::cuda::par.on(be_.stream_),
			thrust::device_pointer_cast(d_cellId),
			thrust::device_pointer_cast(d_cellId + N_B));

		if (!isSortedB)
		{
			SortPairsByCellId(d_cellId, d_permB, sortScratch, N_B, be_.stream_);

			ApplyPermutation_DeviceBuffer(d_permB, N_B, be_.d_idB_, sortScratch.d_altKeys, be_.stream_);

			// reuse sortAltKeys (uint64_t[>= N_B]) as float[N_B] gather scratch after idB finishes
			float* const d_floatScratchB = ScratchPtr<float>(
				be_.d_nsSharedScratch_, scratchLayout.sortAltKeys);
			ApplyPermutation_DeviceBuffer(d_permB, N_B, be_.d_xPosB_, d_floatScratchB, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permB, N_B, be_.d_yPosB_, d_floatScratchB, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permB, N_B, be_.d_zPosB_, d_floatScratchB, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permB, N_B, be_.d_volB_, d_floatScratchB, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permB, N_B, be_.d_psiB_, d_floatScratchB, be_.stream_);
		}
		staticBoundarySorted_ = true;
	}

	// re-order R particles sequentially before F re-ordering uses the shared build scratch
	if (N_R > 0)
	{
		uint32_t* const d_permR = d_sortedParticleIdxR_.Data();
		GPU::Launch_FillCellIdAndInitParticleIdx(
			be_.d_xPosR_.Data(), be_.d_yPosR_.Data(), be_.d_zPosR_.Data(),
			N_R, N_ownedR, be_.stream_, d_cellId, d_permR);

		SortPairsByCellId(d_cellId, d_permR, sortScratch, N_R, be_.stream_);

		// the solver step rewrites the other R particle fields before reading them
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_idR_, sortScratch.d_altKeys, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_bodyIdR_, sortScratch.d_altValues, be_.stream_);

		// WARN: the velPred buffers are stale here and used as work buffers
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_xPosR_, be_.d_xVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_yPosR_, be_.d_yVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_zPosR_, be_.d_zVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_xPosRelR_, be_.d_xVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_yPosRelR_, be_.d_yVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_zPosRelR_, be_.d_zVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_xVelR_, be_.d_xVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_yVelR_, be_.d_yVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_zVelR_, be_.d_zVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_volR_, be_.d_xVelPredR_, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permR, N_R, be_.d_psiR_, be_.d_xVelPredR_, be_.stream_);

		// the rigid body index lists name the old local indices, rebuilt in the shared build scratch
		if (be_.N_RB_ > 0)
		{
			GPU::Launch_BuildRigidParticleIndicesByBody(
				be_.d_bodyIdR_.Data(), N_ownedR, be_.N_RB_, be_.stream_,
				be_.d_nsSharedScratch_.Data(), be_.d_nsSharedScratch_.Size(),
				be_.d_particleOffsetsR_ByBody_.Data(), be_.d_particleLocalIdxsR_ByBody_.Data());
		}
	}

	// build the exact compact-CLL cell IDs and particle permutation for F particles
	if (N_F > 0)
	{
		GPU::Launch_FillCellIdAndInitParticleIdx(
			be_.d_xPosF_.Data(), be_.d_yPosF_.Data(), be_.d_zPosF_.Data(),
			N_F, N_ownedF, be_.stream_, d_cellId, d_sortedParticleIdxF_.Data());

		SortPairsByCellId(
			d_cellId, d_sortedParticleIdxF_.Data(), sortScratch, N_F, be_.stream_);
	}

	// density array as temp scratch storage (only needed after the particle arrays are re-ordered),
	// unless it is permuted itself below and needs a scratch buffer of its own
	DeviceBuffer<float> d_solverFieldScratch;
	if (permuteSolverFields && N_F > 0) { d_solverFieldScratch.Resize(N_F); }
	DeviceBuffer<float>& d_reorderScratch =
		permuteSolverFields ? d_solverFieldScratch : be_.d_densityF_;

	// particle IDs gather through the alternate sort keys, free after the F sort
	uint64_t* const d_reorderIdScratch = sortScratch.d_altKeys;

	// re-order fluid SoA arrays according to sorted F indices
	if (N_F > 0)
	{
		const uint32_t* d_permF = d_sortedParticleIdxF_.Data();

		ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_idF_, d_reorderIdScratch, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_xPosF_, d_reorderScratch, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_yPosF_, d_reorderScratch, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_zPosF_, d_reorderScratch, be_.stream_);

		ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_xVelF_, d_reorderScratch, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_yVelF_, d_reorderScratch, be_.stream_);
		ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_zVelF_, d_reorderScratch, be_.stream_);

		// the remaining F particle fields only need to be permuted after backend-only neighbor searches,
		// because a following full solver step re-initializes them (TODO: update if solver step behavior changes)
		if (permuteSolverFields)
		{
			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_xAccPressF_, d_reorderScratch, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_yAccPressF_, d_reorderScratch, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_zAccPressF_, d_reorderScratch, be_.stream_);

			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_xVelPredF_, d_reorderScratch, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_yVelPredF_, d_reorderScratch, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_zVelPredF_, d_reorderScratch, be_.stream_);

			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_sourceTermF_, d_reorderScratch, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_diagElemF_, d_reorderScratch, be_.stream_);
			// without a warm start, pressure is re-initialized by the source-term kernel
			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_pressureF_, d_reorderScratch, be_.stream_);
			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_densityF_, d_reorderScratch, be_.stream_);
		}
		else if (params.jacobiWarmStart > 0.0f)
		{
			ApplyPermutation_DeviceBuffer(d_permF, N_F, be_.d_pressureF_, d_reorderScratch, be_.stream_);
		}

		// keep the inverted re-order for the distributed solver sync lists, before it is reset below
		if (be_.useDistributedStepWork_)
		{
			// (into the alternate sort keys, free after the particle ID gather and until the next sort)
			be_.d_newFluidLocalIdx_FromOldLocalIdx_ = reinterpret_cast<uint32_t*>(sortScratch.d_altKeys);
			GPU::Launch_InvertFluidParticleReOrder(
				d_permF, N_F, be_.stream_, be_.d_newFluidLocalIdx_FromOldLocalIdx_);
		}

		// F arrays are now in sorted order, so sorted particle index becomes identity
		thrust::sequence(
			thrust::cuda::par_nosync.on(be_.stream_),
			thrust::device_pointer_cast(d_sortedParticleIdxF_.Data()),
			thrust::device_pointer_cast(d_sortedParticleIdxF_.Data() + N_F),
			0u);
	}

	// keep the exact compact-CLL cell IDs in sync with the re-ordered particle arrays,
	// so Construct() can reuse them instead of re-computing them right away
	particlesMatchCurrentCellOrder_ = true;
	cellIdsAvailableForReuse_ = true;

	// sync before destroying local d_solverFieldScratch when permuting all solver fields
	if (permuteSolverFields && N_F > 0)
	{
		GPU::StreamSync(be_.stream_);
	}
}

Mem::ParticleClassMemUsage NeighborSearch_CellLinkedList_Compact_GPU_CUDA::GetMemUsage() const
{
	Mem::MemUsage usageF{};
	Mem::MemUsage usageB{};
	Mem::MemUsage usageR{};

	// fluid
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(d_uniqueCellIdF_));
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(d_cellStartIdxF_));
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(d_sortedParticleIdxF_));

	// boundary
	Mem::Add(usageB, MemUsageOf_DeviceBuffer(d_uniqueCellIdB_));
	Mem::Add(usageB, MemUsageOf_DeviceBuffer(d_cellStartIdxB_));
	Mem::Add(usageR, MemUsageOf_DeviceBuffer(d_uniqueCellIdR_));

	// rigid
	Mem::Add(usageR, MemUsageOf_DeviceBuffer(d_cellStartIdxR_));
	Mem::Add(usageR, MemUsageOf_DeviceBuffer(d_sortedParticleIdxR_));

	// shared merged lookup metadata is accounted in the fluid bucket to avoid double-counting
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(d_uniqueCellIdAny_));
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(d_cellPrefixStartIdxAny_));
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(d_cellPrefixStartIdxHaloAny_));
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(d_cellRangeByAny_));
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(d_cellRangeRByAny_));
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(be_.d_nsSharedScratch_));
	Mem::Add(usageF, MemUsageOf_DeviceBuffer(be_.d_scanTempStorage_));

	return { usageF, usageB, usageR };
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::EnsureStorageAllocation()
{
	const uint32_t N_F = be_.N_F_;
	const uint32_t N_B = be_.N_B_;
	const uint32_t N_R = be_.N_R_;

	const uint32_t N_sortedIdxMin = std::max({ (N_F > 0) ? (N_F + 1u) : 0u, N_B, N_R });
	if (N_sortedIdxMin > 0)
	{
		// keep capacity once allocated and only grow when needed
		// (to avoid repeated device alloc/free between steps)
		if (d_sortedParticleIdxF_.Size() < N_sortedIdxMin) { d_sortedParticleIdxF_.Resize(N_sortedIdxMin); }
	}

	if (N_R > 0)
	{
		if (d_sortedParticleIdxR_.Size() < N_R) { d_sortedParticleIdxR_.Resize(N_R); }
	}

	be_.EnsureNsSharedScratchCapacity(std::max({
		BuildFinalizeScratchLayout(N_F, N_R).N_totalBytes,
		BuildCompactBuildScratchLayout(N_F, N_B, N_R).N_totalBytes,
		GPU::QueryBuildRigidParticleIndicesByBodyScratchBytes(N_R, be_.N_RB_) }));
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::BuildCompactCellList(
	DeviceBuffer<uint64_t>& d_uniqueCellId,
	DeviceBuffer<uint32_t>& d_cellStartIdx,
	uint32_t* d_markerScanScratch,
	const uint64_t* d_cellIdSorted,
	uint32_t N, uint32_t& N_nonEmptyCells)
{
	if (N == 0)
	{
		N_nonEmptyCells = 0;
		return;
	}

	// mark cell starts in the caller-provided marker/scan scratch buffer
	GPU::Launch_MarkCellStarts(
		d_cellIdSorted, N, be_.stream_, d_markerScanScratch);

	// inclusive scan in-place to get cell indices for each particle
	InclusiveSum_Device(d_markerScanScratch, d_markerScanScratch, N,
		be_.d_scanTempStorage_, be_.stream_);

	// get last scan value to determine number of unique cells
	uint32_t lastScan = 0;
	GPU::Check(cudaMemcpyAsync(&lastScan,
		d_markerScanScratch + (N - 1),
		sizeof(uint32_t),
		cudaMemcpyDeviceToHost,
		be_.stream_));
	GPU::StreamSync(be_.stream_);
	N_nonEmptyCells = lastScan;

	// grow cell metadata by occupied cells, with one extra start index for the sentinel
	const uint64_t N_cells = N_nonEmptyCells;
	const uint64_t N_cellStarts = Sim::CheckedParticleAdd(
		N_cells, 1, "GPU compact cell start count");
	if (d_uniqueCellId.Size() < N_cells || d_cellStartIdx.Size() < N_cellStarts)
	{
		const uint64_t capTarget = Sim::CheckedCapacityWithSlack(
			N_cells,
			Base::ExtraPercent(N_cells, be_.extraAllocCapacityPct_),
			N,
			"GPU compact cell reserve");
		const uint64_t startCapTarget = Sim::CheckedParticleAdd(
			capTarget, 1, "GPU compact cell start reserve");
		if (d_uniqueCellId.Size() < N_cells) { d_uniqueCellId.Resize(capTarget); }
		if (d_cellStartIdx.Size() < N_cellStarts)
		{
			d_cellStartIdx.Resize(startCapTarget);
		}
	}

	// fill in cell-related data
	// (write only first N_NonEmptyCells entries and one sentinel entry)
	GPU::Launch_FillUniqueCellIdAndCellStartIdx(
		d_cellIdSorted, d_markerScanScratch,
		N, N_nonEmptyCells, be_.stream_,
		d_uniqueCellId.Data(), d_cellStartIdx.Data());
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::BuildMergedCompactCellRanges()
{
	N_nonEmptyCellsAny_ = 0;

	if (N_nonEmptyCellsF_ == 0 && N_nonEmptyCellsB_ == 0 && N_nonEmptyCellsR_ == 0) { return; }

	// the union has at most the sum of the three occupied-cell counts
	const uint64_t N_cellsFB = Sim::CheckedParticleAdd(
		N_nonEmptyCellsF_, N_nonEmptyCellsB_, "GPU merged cell directory count");
	const uint64_t N_cellsMax = Sim::CheckedParticleAdd(
		N_cellsFB, N_nonEmptyCellsR_, "GPU merged cell directory count");
	(void)Sim::CheckedLocalIndexCount(N_cellsMax, "GPU merged cell directory count");
	if (d_uniqueCellIdAny_.Size() < N_cellsMax)
	{
		const uint64_t N_particlesMax = Sim::CheckedParticleAdd(
			Sim::CheckedParticleAdd(be_.N_F_, be_.N_B_, "GPU merged particle directory count"),
			be_.N_R_, "GPU merged particle directory count");
		(void)Sim::CheckedLocalIndexCount(
			N_particlesMax, "GPU merged particle directory count");
		const uint64_t capTarget = Sim::CheckedCapacityWithSlack(
			N_cellsMax,
			Base::ExtraPercent(N_cellsMax, be_.extraAllocCapacityPct_),
			N_particlesMax,
			"GPU merged cell directory reserve");
		d_uniqueCellIdAny_.Resize(capTarget);
	}

	uint64_t N_cellsAny = 0;
	if (N_nonEmptyCellsR_ == 0)
	{
		N_cellsAny = UnionUniqueCellIds(
			d_uniqueCellIdF_.Data(), N_nonEmptyCellsF_,
			d_uniqueCellIdB_.Data(), N_nonEmptyCellsB_,
			be_.d_scanTempStorage_, be_.stream_, d_uniqueCellIdAny_.Data());
	}
	else
	{
		// fluid/boundary union first, into the build scratch that is dead after the rigid cell list
		be_.EnsureNsSharedScratchCapacity(N_cellsFB * sizeof(uint64_t));
		uint64_t* const d_uniqueCellIdFB = ScratchPtr<uint64_t>(be_.d_nsSharedScratch_, 0u);

		const uint32_t N_cellsUnionFB = Sim::CheckedLocalIndexCount(
			UnionUniqueCellIds(
				d_uniqueCellIdF_.Data(), N_nonEmptyCellsF_,
				d_uniqueCellIdB_.Data(), N_nonEmptyCellsB_,
				be_.d_scanTempStorage_, be_.stream_, d_uniqueCellIdFB),
			"GPU merged cell directory count");
		N_cellsAny = UnionUniqueCellIds(
			d_uniqueCellIdFB, N_cellsUnionFB,
			d_uniqueCellIdR_.Data(), N_nonEmptyCellsR_,
			be_.d_scanTempStorage_, be_.stream_, d_uniqueCellIdAny_.Data());
	}

	N_nonEmptyCellsAny_ = Sim::CheckedLocalIndexCount(
		N_cellsAny, "GPU merged cell directory count");

	if (N_nonEmptyCellsAny_ == 0) { return; }

	// keep capacity once allocated and only grow when needed
	// (to avoid repeated device alloc/free between steps)
	if (d_cellRangeByAny_.Size() < N_nonEmptyCellsAny_)
	{
		const uint64_t capTarget = Sim::CheckedCapacityWithSlack(
			N_nonEmptyCellsAny_,
			Base::ExtraPercent(N_nonEmptyCellsAny_, be_.extraAllocCapacityPct_),
			Sim::MaxLocalIndexCount,
			"GPU merged cell range reserve");

		d_cellRangeByAny_.Resize(capTarget);
	}

	// (rigid ranges are only stored when rigid cells exist)
	if (N_nonEmptyCellsR_ > 0 && d_cellRangeRByAny_.Size() < N_nonEmptyCellsAny_)
	{
		const uint64_t capTarget = Sim::CheckedCapacityWithSlack(
			N_nonEmptyCellsAny_,
			Base::ExtraPercent(N_nonEmptyCellsAny_, be_.extraAllocCapacityPct_),
			Sim::MaxLocalIndexCount,
			"GPU merged rigid cell range reserve");

		d_cellRangeRByAny_.Resize(capTarget);
	}

	GPU::Launch_FillMergedCompactCellRanges(
		d_uniqueCellIdAny_.Data(), N_nonEmptyCellsAny_,
		d_uniqueCellIdF_.Data(), d_uniqueCellIdB_.Data(), d_uniqueCellIdR_.Data(),
		d_cellStartIdxF_.Data(), d_cellStartIdxB_.Data(), d_cellStartIdxR_.Data(),
		N_nonEmptyCellsF_, N_nonEmptyCellsB_, N_nonEmptyCellsR_, be_.stream_,
		d_cellRangeByAny_.Data(), d_cellRangeRByAny_.Data());
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::BuildCellPrefixStartIdx()
{
	// the Hilbert cell IDs reach every cell of the cube around the frame
	const uint32_t N_cellIdBits = CellIdBits(cellFrame_);
	cellPrefixShift_ = N_cellIdBits > N_CELL_PREFIX_BITS ? N_cellIdBits - N_CELL_PREFIX_BITS : 0u;
	N_cellPrefixBuckets_ = 1u << (N_cellIdBits - cellPrefixShift_);

	const auto buildTable = [&](DeviceBuffer<uint32_t>& d_cellPrefixStartIdx, const uint64_t cellIdFlags)
	{
		if (d_cellPrefixStartIdx.Size() < N_cellPrefixBuckets_ + 1u)
		{
			d_cellPrefixStartIdx.Resize(N_cellPrefixBuckets_ + 1u);
		}

		GPU::Launch_FillCellPrefixStartIdx(
			d_uniqueCellIdAny_.Data(), N_nonEmptyCellsAny_,
			cellPrefixShift_, N_cellPrefixBuckets_, cellIdFlags, be_.stream_,
			d_cellPrefixStartIdx.Data());
	};

	buildTable(d_cellPrefixStartIdxAny_, 0u);

	// halo cells sort behind all owned cells and have a table of their own
	if (be_.useDistributedParticleLayout_)
	{
		buildTable(d_cellPrefixStartIdxHaloAny_, Sim::CELL_ID_HALO);
	}
}

void NeighborSearch_CellLinkedList_Compact_GPU_CUDA::BuildQueryCellRefCache()
{
	if (N_nonEmptyCellsAny_ == 0)
	{
		return;
	}

	const NeighborSearch_CompactQueryScratchLayout scratchLayout =
		BuildCompactQueryScratchLayout(
			be_.N_F_, be_.N_R_, N_nonEmptyCellsF_, N_nonEmptyCellsR_, N_queryCellSlots_);

	if (N_nonEmptyCellsF_ > 0) // fluid
	{
		GPU::Launch_FillQueryCellRefsByCell(
			be_.d_xPosF_.Data(), be_.d_yPosF_.Data(), be_.d_zPosF_.Data(),
			d_cellStartIdxF_.Data(), d_uniqueCellIdAny_.Data(),
			d_cellPrefixStartIdxAny_.Data(), d_cellPrefixStartIdxHaloAny_.Data(), cellPrefixShift_,
			N_nonEmptyCellsF_, N_queryCellSlots_, be_.stream_,
			d_sortedParticleIdxF_.Data(),
			ScratchPtr<uint32_t>(be_.d_nsSharedScratch_, scratchLayout.queryCellRefAnyByCellF));
	}

	if (N_nonEmptyCellsR_ > 0) // R
	{
		GPU::Launch_FillQueryCellRefsByCell(
			be_.d_xPosR_.Data(), be_.d_yPosR_.Data(), be_.d_zPosR_.Data(),
			d_cellStartIdxR_.Data(), d_uniqueCellIdAny_.Data(),
			d_cellPrefixStartIdxAny_.Data(), d_cellPrefixStartIdxHaloAny_.Data(), cellPrefixShift_,
			N_nonEmptyCellsR_, N_queryCellSlots_, be_.stream_,
			d_sortedParticleIdxR_.Data(),
			ScratchPtr<uint32_t>(be_.d_nsSharedScratch_, scratchLayout.queryCellRefAnyByCellR));
	}
}
