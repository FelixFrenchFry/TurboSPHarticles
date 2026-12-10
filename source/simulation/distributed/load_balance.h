// load_balance.h
#pragma once

// external
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// internal
#include "source/base/enum_hub.h"
#include "source/eval/memory/categories.h"
#include "domain_decomp.h"



namespace Sim
{
	struct SimParams;
	class I_DistributedParticleBackend;
}

namespace Dist
{
	class MpiContext;

	// rank-local load observations, weighted into the rank load by the load balance weight model
	struct RankLoadSample
	{
		uint64_t step = 0;

		uint32_t N_ownedF = 0;
		uint32_t N_ownedB = 0;
		uint32_t N_ownedR = 0;
		uint32_t N_haloF = 0;
		uint32_t N_haloB = 0;
		uint32_t N_haloR = 0;

		// backend step time minus the halo field exchange, previous step
		uint64_t computeTimeNs = 0;

		// particle redistribution time, previous step
		uint64_t redistributionTimeNs = 0;
	};

	// time measured profile bin factor (fixed point), compute time per weighted load
	// relative to the global one, clamped to [1/2, 2] (one without time or load)
	inline constexpr uint64_t TIME_PROFILE_SCALE_ONE = 1024;
	uint64_t ComputeTimeCalibratedProfileScale(
		double computeTimeNs,
		double weightedLoad,
		double globalComputeTimeNs,
		double globalWeightedLoad);

	// globally visible load state used by rebalance triggers
	struct LoadBalanceSnapshot
	{
		uint64_t step = 0;

		double meanLoad = 0.0;
		double maxLoad = 0.0;
		double relativeImbalance = 0.0;

		// mean rank compute time of the previous step, plus the wall time of the latest rebalance
		double meanComputeTimeNs = 0.0;
		double rebalanceCostNs = 0.0;
	};

	class IRebalanceTrigger
	{
	public:

		virtual ~IRebalanceTrigger() = default;

		virtual const char* Name() const = 0;
		virtual bool ShouldRebalance(const LoadBalanceSnapshot& snapshot) = 0;
	};

	// decides to rebalance the load based on fixed step intervals
	class PeriodicTrigger final : public IRebalanceTrigger
	{
	public:

		explicit PeriodicTrigger(uint32_t intervalSteps);

		const char* Name() const override;
		bool ShouldRebalance(const LoadBalanceSnapshot& snapshot) override;

	private:

		uint32_t intervalSteps_ = 1;
	};

	// decides to rebalance the load based on consecutive imbalanced steps, followed by a cooldown
	class SustainedImbalanceTrigger final : public IRebalanceTrigger
	{
	public:

		SustainedImbalanceTrigger(
			double imbalanceThreshold,
			uint32_t sustainSteps,
			uint32_t cooldownSteps);

		const char* Name() const override;
		bool ShouldRebalance(const LoadBalanceSnapshot& snapshot) override;

	private:

		double imbalanceThreshold_ = 0.0;
		uint32_t sustainSteps_ = 1;
		uint32_t cooldownSteps_ = 0;
		uint32_t badStepCount_ = 0;
		uint32_t cooldownRemaining_ = 0;
	};

	// decides to rebalance once the time lost to imbalance above the threshold or the floor exceeds the rebalance cost
	class CostBenefitTrigger final : public IRebalanceTrigger
	{
	public:

		CostBenefitTrigger(
			double imbalanceThreshold,
			uint32_t floorSteps,
			uint32_t cooldownSteps);

		const char* Name() const override;
		bool ShouldRebalance(const LoadBalanceSnapshot& snapshot) override;

	private:

		double imbalanceThreshold_ = 0.0;
		uint32_t floorSteps_ = 0; // steps after a rebalance that only measure the imbalance floor
		uint32_t cooldownSteps_ = 0;

		double lostTimeNs_ = 0.0; // time lost to imbalance above the threshold or the floor since the last rebalance
		uint32_t stepsSinceRebalance_ = 0;
		bool hasRebalanced_ = false;
		double imbalanceFloor_ = 0.0; // lowest imbalance since the last rebalance, zero before the first one
	};

	std::unique_ptr<IRebalanceTrigger> MakeRebalanceTrigger(
		Base::LoadBalanceTrigger method,
		uint32_t intervalSteps,
		double imbalanceThreshold,
		uint32_t sustainSteps,
		uint32_t cooldownSteps);

	class LoadBalanceMgr final
	{
	public:

		bool Configure(
			const Sim::SimParams& params,
			std::string* failMsg = nullptr);

		// [ rank-reduced ] reduces the weighted rank loads as integers, then every rank evaluates the trigger
		bool EvaluateRebalanceTrigger(
			const RankLoadSample& localSample,
			const MpiContext& mpiContext,
			bool& shouldRebalance,
			std::string* failMsg = nullptr);

		// [ rank-reduced ] builds a global particle profile and repartitions the domain
		// (the backend bins its owned particles into the local profile, scaled by measured time under ComputeTimeCalibrated)
		bool Rebalance(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			uint32_t N_ownedF, uint32_t N_ownedB, uint32_t N_ownedR,
			IDomainDecomp& domainDecomp,
			const MpiContext& mpiContext,
			std::string* failMsg = nullptr);

		bool Enabled() const { return weightModel_ != Base::LoadBalanceWeightModel::Disabled; }

		Mem::MemUsage GetScratchMemoryUsage() const;

	private:

		std::unique_ptr<IRebalanceTrigger> rebalanceTrigger_{ nullptr };
		Base::LoadBalanceWeightModel weightModel_ =
			Base::LoadBalanceWeightModel::Disabled;

		// wall time of the latest rebalance on this rank, plus the excess of the redistribution that followed it
		uint64_t lastRebalanceNs_ = 0;

		// moving average of the redistribution time outside the steps that follow a rebalance
		double redistributionAvgNs_ = 0.0;
		uint32_t N_redistributionSamples_ = 0; // samples in the moving average
		uint32_t evaluationsUntilFollowUp_ = 0; // evaluations until the one that sees the follow-up redistribution

		// moving averages of the compute time and the weighted load of the same steps
		double computeTimeAvgNs_ = 0.0;
		double weightedLoadAvg_ = 0.0;
		uint32_t N_computeTimeSamples_ = 0; // samples in the moving averages
		double prevWeightedLoad_ = 0.0; // weighted load of the previous step

		// mean load per rank (the repartitions only validate it), plus the reusable spatial particle profile
		std::vector<double> loadByRank_;
		DomainDecompRepartitionProfile repartitionProfile_;
	};

} // namespace Dist
