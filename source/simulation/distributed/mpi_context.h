// mpi_context.h
#pragma once

// external
#include <chrono>
#include <cstdint>
#include <mpi.h>
#include <span>
#include <string>
#include <string_view>
#include <vector>



namespace Dist
{
	inline constexpr uint64_t MPI_CONTEXT_BYTE_CHUNK_SIZE =
		256ull * 1024ull * 1024ull; // ~ 256 MiB

	struct MpiWaitConfig
	{
		std::chrono::milliseconds warningTimeout = std::chrono::minutes(5);
		std::chrono::milliseconds abortTimeout = std::chrono::minutes(30);
	};

	enum class MpiRequestDirection : uint8_t
	{
		Receive,
		Send,
	};

	struct MpiRequestInfo
	{
		int peerRank = -1;
		int tag = -1;
		uint64_t N_bytes = 0;
		MpiRequestDirection direction = MpiRequestDirection::Receive;
	};

	class MpiContext final
	{
	public:

		// initializes MPI if needed, otherwise attaches to the existing MPI lifetime
		MpiContext(
			int& argc,
			char**& argv,
			int requestedThreadSupport = MPI_THREAD_FUNNELED,
			MpiWaitConfig waitConfig = {});
		~MpiContext();

		MpiContext(const MpiContext&) = delete;
		MpiContext& operator=(const MpiContext&) = delete;
		MpiContext(MpiContext&&) = delete;
		MpiContext& operator=(MpiContext&&) = delete;

		// metadata about MPI environment
		int Rank() const { return rank_; }
		int Size() const { return N_ranks_; }
		int RootRank() const { return rootRank_; }
		int ThreadSupport() const { return threadSupport_; }
		bool IsRoot() const { return rank_ == rootRank_; }
		const std::string& ProcessorName() const { return processorName_; }

		// rank and rank count among the ranks sharing this node
		int LocalRank() const { return localRank_; }
		int LocalSize() const { return N_localRanks_; }

		// node of every rank, named by the lowest rank sharing it
		const std::vector<int>& NodeId_ByRank() const { return nodeId_ByRank_; }

		// time this rank spent completing MPI requests since construction, in nanoseconds
		uint64_t WaitNs() const { return waitNs_; }

		// collectives for MPI communication
		void Barrier() const;
		void BroadcastInt(int& value, int root = 0) const;
		void BroadcastUint64(uint64_t& value, int root = 0) const;
		void BroadcastFloats(std::vector<float>& values, int root = 0) const;
		void BroadcastString(std::string& value, int root = 0) const noexcept;

		bool AllTrue(bool localValue, const char* context = nullptr) const;
		uint64_t AllReduceSumUint64(uint64_t value) const;
		void AllReduceSumUint64s(std::span<uint64_t> values) const;
		void AllReduceSumUint64s(std::vector<uint64_t>& values) const;
		void AllReduceSumDoubles(std::span<double> values, const char* context = nullptr) const;
		void AllReduceMaxUint32s(std::span<uint32_t> values) const;
		void AllReduceMaxSumUint64s(std::span<uint64_t> maxValues, std::span<uint64_t> sumValues) const;
		float AllReduceMinFloat(float value) const;
		float AllReduceMaxFloat(float value) const;
		void AllGatherDouble(double localValue, std::vector<double>& values) const;
		void GatherBytesToRoot(const void* sendBytes, int N_bytes, void* recvBytes, const char* context) const;
		void AllReduceSumUint32s(std::vector<uint32_t>& values) const;
		void AllReduceSumFloats(std::vector<float>& values) const;
		void AllToAllInts(const std::vector<int>& sendValues, std::vector<int>& recvValues, int N_valuesPerRank = 1) const;
		void SparseAllToAllInts(const std::vector<int>& sendValues, std::vector<int>& recvValues, int N_valuesPerRank = 1) const;

		// collective file operations, called in the same order by every rank
		// (empty ranks participate too, but with zero-byte writes)
		MPI_File OpenFileForWrite(const std::string& path, uint64_t N_bytes) const;
		void WriteFileBytesAtAll(
			MPI_File file,
			uint64_t offset,
			const void* data,
			int N_bytes,
			const char* context) const;
		void CloseFile(MPI_File& file, bool syncToDisk) const;

		// point-to-point helpers for neighbor communication
		void IRecvBytes(
			void* recvData,
			int N_recvBytes,
			int peerRank,
			int tag,
			MPI_Request& request) const;
		void ISendBytes(
			const void* sendData,
			int N_sendBytes,
			int peerRank,
			int tag,
			MPI_Request& request) const;
		void IRecvBytesChunked(
			void* recvData,
			uint64_t N_recvBytes,
			int peerRank,
			int tag,
			std::vector<MPI_Request>& requests,
			std::vector<MpiRequestInfo>* requestInfos = nullptr) const;
		void ISendBytesChunked(
			const void* sendData,
			uint64_t N_sendBytes,
			int peerRank,
			int tag,
			std::vector<MPI_Request>& requests,
			std::vector<MpiRequestInfo>* requestInfos = nullptr) const;
		bool TestAll(
			std::vector<MPI_Request>& requests,
			const char* context = nullptr) const noexcept;
		void WaitAll(
			std::vector<MPI_Request>& requests,
			const char* context = nullptr,
			const std::vector<MpiRequestInfo>* requestInfos = nullptr) const noexcept;

		// aborts all ranks without allocating diagnostic strings
		// (pass a fixed message when handling allocation failure)
		[[noreturn]] void Abort(
			std::string_view reason = {},
			int errorCode = MPI_SUCCESS) const noexcept;

		// helpers
		static const char* ThreadSupportName(int threadSupport);

	private:

		static void CheckMpiResult(int result, const char* opName);
		// uses MPI's tuned blocking reduction, which gives up the hang warning of Wait()
		void AllReduceInPlace(void* values, int N_values, MPI_Datatype type, MPI_Op op, const char* context) const;
		void Wait(
			MPI_Request* requests,
			uint64_t N_requests,
			const char* context,
			const MpiRequestInfo* requestInfos) const noexcept;
		// aborts all ranks with the first failed request among the statuses of the latest request test
		[[noreturn]] void AbortFailedRequests(
			int result,
			uint64_t N_requests,
			const char* opName) const noexcept;

		int rank_ = 0;
		int N_ranks_ = 1;
		int localRank_ = 0;
		int N_localRanks_ = 1;
		std::vector<int> nodeId_ByRank_;
		int rootRank_ = 0;
		int threadSupport_ = MPI_THREAD_SINGLE;
		std::string processorName_ = "unknown";
		int64_t processId_ = 0;
		MPI_Errhandler previousErrorHandler_ = MPI_ERRHANDLER_NULL;
		MpiWaitConfig waitConfig_{};
		// only the context that called MPI_Init_thread is allowed to call MPI_Finalize
		bool ownsMpiLifetime_ = false;
		// reused by timed waits, so request-status diagnostics do not allocate per exchange
		mutable std::vector<MPI_Status> waitStatuses_;
		// summed wall time of the completed waits
		mutable uint64_t waitNs_ = 0;
		// sparse all-to-all calls so far, alternating its tag, plus its reused send requests
		mutable uint64_t N_sparseAllToAllCalls_ = 0;
		mutable std::vector<MPI_Request> sparseSendRequests_;
	};

} // namespace Dist
