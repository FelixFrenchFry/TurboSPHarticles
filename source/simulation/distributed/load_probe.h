// load_probe.h
#pragma once

// external
#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <span>
#include <vector>

// internal
#include "repartition_profile.h"



namespace Dist
{
	// contiguous segments each fluid chunk list (outer, inner, source query) splits into on a probe step, each timed apart
	// (segments keep the chunk order of a normal step, the spatial curve gives them different particle mixes)
	inline constexpr uint32_t LOAD_PROBE_SEGMENTS_PER_LIST = 16;
	inline constexpr uint32_t LOAD_PROBE_QUERY_SEGMENT_OFFSET = 2 * LOAD_PROBE_SEGMENTS_PER_LIST;
	inline constexpr uint32_t N_LOAD_PROBE_SEGMENTS = 3 * LOAD_PROBE_SEGMENTS_PER_LIST;

	// timed solver kernel runs over the fluid chunks of one segment in a probe step
	struct LoadProbeSegmentSample
	{
		uint64_t N_lanes = 0;
		uint64_t N_nbrsFF = 0;
		uint64_t N_nbrsFB = 0;
		uint64_t N_nbrsFR = 0;
		uint64_t stepNs = 0;   // density, non-pressure acceleration, source term
		uint64_t solverNs = 0; // pressure acceleration plus Jacobi update of all solver iterations
		uint64_t queryNs = 0;  // neighbor count plus fill queries of the fluid sources
	};

	// segment samples of the latest probe step of a backend, the outer list segments first, the query segments last
	struct LoadProbeSamples
	{
		std::array<LoadProbeSegmentSample, N_LOAD_PROBE_SEGMENTS> segments{};
		uint64_t rigidNs = 0;       // source queries plus force accumulation of the R particles
		uint32_t N_solverIters = 0; // Jacobi loop iterations of the probe step
		bool valid = false;
	};

	// timed chunk lists of a probe step, in the order of their segment samples
	enum class LoadProbeList : uint32_t { Outer = 0, Inner = 1, Query = 2 };

	// probe step state of a backend, times its chunk lists segment by segment plus its R work as one block
	class LoadProbeRecorder
	{
	public:

		// first list position of a segment, segments hold equal shares of the list positions
		static uint32_t SegmentBegin(const uint32_t N_positions, const uint32_t seg)
		{
			return static_cast<uint32_t>(uint64_t{ N_positions } * seg / LOAD_PROBE_SEGMENTS_PER_LIST);
		}

		// makes the next step a probe step, or stops doing so
		void Request(const bool probeStep) { requested_ = probeStep; }

		// clears the samples, the step probes if requested plus allowed
		void BeginStep(const bool allowed)
		{
			active_ = requested_ && allowed;
			samples_ = {};
		}

		// the samples stay valid if the step probed
		void EndStep()
		{
			samples_.valid = active_;
			active_ = false;
		}

		bool Active() const { return active_; }
		const LoadProbeSamples& Samples() const { return samples_; }

		LoadProbeSegmentSample& Segment(const LoadProbeList list, const uint32_t seg)
		{
			return samples_.segments[static_cast<uint32_t>(list) * LOAD_PROBE_SEGMENTS_PER_LIST + seg];
		}

		// runs work over list positions [begin, end), on probe steps segment by segment
		// with each segment's time added to the given field of its sample
		void RunSegments(
			const LoadProbeList list,
			const uint32_t N_positions,
			uint64_t LoadProbeSegmentSample::* sampleNs,
			const std::function<void(uint32_t begin, uint32_t end)>& work)
		{
			if (!active_)
			{
				work(0, N_positions);
				return;
			}
			for (uint32_t seg = 0; seg != LOAD_PROBE_SEGMENTS_PER_LIST; seg++)
			{
				const auto segmentBegin = std::chrono::steady_clock::now();
				work(SegmentBegin(N_positions, seg), SegmentBegin(N_positions, seg + 1));
				Segment(list, seg).*sampleNs += NsSince(segmentBegin);
			}
		}

		// runs R particle work, on probe steps adding its time to the R sample
		void RunRigid(const std::function<void()>& work)
		{
			const auto workBegin = std::chrono::steady_clock::now();
			work();
			if (active_) { samples_.rigidNs += NsSince(workBegin); }
		}

		void CountSolverIteration() { if (active_) { samples_.N_solverIters++; } }

	private:

		static uint64_t NsSince(const std::chrono::steady_clock::time_point begin)
		{
			return static_cast<uint64_t>(
				std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count());
		}

		bool requested_ = false;
		bool active_ = false; // the current step probes
		LoadProbeSamples samples_{};
	};

	// one rank's probe step as gathered on the root rank, plain data
	struct LoadProbeRankSample
	{
		std::array<LoadProbeSegmentSample, N_LOAD_PROBE_SEGMENTS> segments{};
		uint64_t N_ownedF = 0;
		uint64_t N_nbrsFF = 0;
		uint64_t N_nbrsFB = 0;
		uint64_t N_nbrsFR = 0;
		uint64_t N_ownedB = 0;
		uint64_t N_ownedR = 0;
		uint64_t N_nbrsRF = 0;
		uint64_t N_nbrsRB = 0;
		uint64_t N_nbrsRR = 0;
		uint64_t N_haloF = 0;
		uint64_t rigidNs = 0;
		uint64_t remainderNs = 0; // step compute time outside the timed segment runs plus R work
		uint32_t N_solverIters = 0;
		uint32_t valid = 0;
	};

	// fitted costs of the latest fit, for logging
	struct LoadProbeFitReport
	{
		uint64_t N_segmentRows = 0;
		uint64_t N_segmentRowsKept = 0;
		uint64_t N_rankRows = 0;
		double segmentRelRms = 0.0; // weighted relative residual of the segment fits
		double rankRelRms = 0.0;    // relative residual of the remainder fit
		double speedSpread = 0.0;   // spread of the speeds of the rank samples around their mean of 1
		std::array<double, 5> stepNsPerFeature{};   // per lane, FF, FB, FR, outer lane
		std::array<double, 5> solverNsPerFeature{}; // per lane, FF, FB, FR, outer lane, one iteration
		std::array<double, 5> queryNsPerFeature{};  // per lane, FF, FB, FR
		double remainderPerStepCost = 0.0; // remainder ns per ns of segment step cost of the F particles
		std::array<double, 4> rigidNsPerFeature{}; // per R, RF, RB, RR
		double remainderNsPerB = 0.0;
		double remainderNsPerPriorUnitR = 0.0;
		double remainderNsPerHaloF = 0.0;
		uint32_t N_solverIters = 0;
	};

	// weights in tenths of a nanosecond
	inline constexpr double LOAD_PROBE_WEIGHT_UNITS_PER_NS = 10.0;

	// probe steps in the fit window
	inline constexpr uint32_t LOAD_PROBE_WINDOW = 8;

	// fits the compute cost per particle type from the probe steps of all ranks, root rank only
	class LoadProbeFit
	{
	public:

		// clears the window, the prior weights give the cost ratios the rank remainder is pulled toward
		void Reset(const ParticleTypeWeights& priorWeights);

		// adds the gathered rank samples of one probe step, the oldest probe step leaves a full window
		void AddProbe(std::span<const LoadProbeRankSample> rankSamples);

		// false while the window holds no segment sample with fluid lanes
		bool Fit(ParticleTypeWeights& weights, LoadProbeFitReport& report) const;

	private:

		ParticleTypeWeights priorWeights_{};
		std::deque<std::vector<LoadProbeRankSample>> probes_;
	};

} // namespace Dist
