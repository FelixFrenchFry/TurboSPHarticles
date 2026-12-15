// load_balance.h
#pragma once

// external
#include <array>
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

		// neighbor counts of the owned particles, from the last neighbor search
		OwnedNeighborCountSums ownedNbrCounts{};

		// backend step time minus the halo field exchange, previous step
		uint64_t computeTimeNs = 0;

		// particle redistribution time, previous step
		uint64_t redistributionTimeNs = 0;
	};

	// globally visible load state used by rebalance triggers
	struct LoadBalanceSnapshot
	{
		uint64_t step = 0;

		double meanLoad = 0.0;
		double maxLoad = 0.0;
		double relativeImbalance = 0.0;

		// mean rank compute time of the previous step, plus the averaged rebalance cost (zero before the first one)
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

	// imbalance growth since the last rebalance, the median of the latest three steps minus the
	// imbalance of the first step after the rebalance (zero baseline before the first rebalance)
	class ImbalanceGrowthTracker
	{
	public:

		// false until three steps since the last rebalance are known
		bool Update(double relativeImbalance, double& imbalanceGrowth);
		void Restart();

	private:

		std::array<double, 3> latestImbalances_{}; // oldest first
		uint32_t N_latestImbalances_ = 0;
		double baselineImbalance_ = 0.0;
		bool hasRebalanced_ = false;
	};

	// decides to rebalance outside the cooldown once the imbalance grew above the threshold since the last
	// rebalance, or once the force steps passed without a rebalance (more force steps than cooldown steps)
	class ImbalanceTrigger final : public IRebalanceTrigger
	{
	public:

		ImbalanceTrigger(
			double imbalanceThreshold,
			uint32_t cooldownSteps,
			uint32_t forceSteps);

		const char* Name() const override;
		bool ShouldRebalance(const LoadBalanceSnapshot& snapshot) override;

	private:

		// clears the step count plus the imbalance growth for the next rebalance cycle
		void Restart();

		double imbalanceThreshold_ = 0.0;
		uint32_t cooldownSteps_ = 0;
		uint32_t forceSteps_ = 0; // steps without a rebalance that force one (zero never forces)

		uint32_t stepsSinceRebalance_ = 0;
		ImbalanceGrowthTracker imbalanceGrowthTracker_{};
	};

	// decides to rebalance outside the cooldown once the time lost to imbalance growth covers the rebalance cost (Menon)
	// or the latest step loses more than the cycle average with the cost (Boulmier), or once the force steps passed
	class CostBenefitTrigger final : public IRebalanceTrigger
	{
	public:

		CostBenefitTrigger(
			uint32_t cooldownSteps,
			uint32_t forceSteps);

		const char* Name() const override;
		bool ShouldRebalance(const LoadBalanceSnapshot& snapshot) override;

	private:

		// clears the lost time plus the imbalance growth for the next rebalance cycle
		void Restart();

		uint32_t cooldownSteps_ = 0;
		uint32_t forceSteps_ = 0; // steps without a rebalance that force one (zero never forces)

		double lostTimeNs_ = 0.0; // time lost to imbalance growth since the last rebalance, floored at zero
		uint32_t N_lostTimeSteps_ = 0; // steps adding to the lost time since it was last zero
		uint32_t stepsSinceRebalance_ = 0;
		ImbalanceGrowthTracker imbalanceGrowthTracker_{};
	};

	// creates the trigger of the method, none for Never
	std::unique_ptr<IRebalanceTrigger> MakeRebalanceTrigger(
		Base::LoadBalanceTrigger method,
		uint32_t intervalSteps,
		double imbalanceThreshold,
		uint32_t cooldownSteps,
		uint32_t forceSteps);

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
		// (the backend bins its owned particles into the local profile)
		bool Rebalance(
			Sim::I_DistributedParticleBackend& distParticleBackend,
			uint32_t N_ownedF, uint32_t N_ownedB, uint32_t N_ownedR,
			IDomainDecomp& domainDecomp,
			const MpiContext& mpiContext,
			std::string* failMsg = nullptr);

		bool Enabled() const { return rebalanceTrigger_ != nullptr; }

		// particle weights of the configured weight model
		const ParticleTypeWeights& Weights() const { return weights_; }

		Mem::MemUsage GetScratchMemoryUsage() const;

	private:

		std::unique_ptr<IRebalanceTrigger> rebalanceTrigger_{ nullptr };
		ParticleTypeWeights weights_ = MEMORY_PARTICLE_WEIGHTS_CPU;

		// cut feedback state, this rank's compute time summed since the last rebalance plus every rank's mean of it
		// (the first sample after a rebalance still belongs to the old layout, the benchmarks are one step old)
		bool cutFeedback_ = false;
		double computeTimeSinceRebalanceNs_ = 0.0;
		double computeTimeSquaresSinceRebalance_ = 0.0;
		uint32_t N_computeTimeSamples_ = 0;
		std::vector<double> meanComputeTimeNs_ByRank_;
		std::vector<double> meanComputeTimeErrorNs_ByRank_;

		// memory limit state, the memory this rank's node may use, this rank's latest load plus every rank's sample
		bool memoryLimit_ = false;
		uint64_t memoryCapacityBytes_ = 0;
		double latestLocalLoad_ = 0.0;
		std::vector<double> memoryBytes_ByRank_;
		std::vector<double> latestLoad_ByRank_;
		std::vector<double> poolBudgetBytes_ByRank_;

		// wall time of the latest rebalance on this rank
		uint64_t lastRebalanceNs_ = 0;

		// moving average of the slowest rank's redistribution time outside the steps that follow a rebalance
		double redistributionAvgNs_ = 0.0;
		uint32_t N_redistributionSamples_ = 0; // samples in the moving average
		uint32_t evaluationsUntilFollowUp_ = 0; // evaluations until the one that sees the follow-up redistribution

		// moving average of the rebalance cost, the slowest rank's rebalance time plus the redistribution excess after it
		double rebalanceCostAvgNs_ = 0.0;
		uint32_t N_rebalanceCostSamples_ = 0; // samples in the moving average

		// mean load per rank (the repartitions only validate it), plus the reusable spatial particle profile
		std::vector<double> loadByRank_;
		DomainDecompRepartitionProfile repartitionProfile_;
	};

} // namespace Dist
