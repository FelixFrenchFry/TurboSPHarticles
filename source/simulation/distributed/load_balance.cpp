// load_balance.cpp

// external
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>
#include <spdlog/spdlog.h>

// internal
#include "source/simulation/core/backend_sim.h"
#include "source/simulation/core/parameters_sim.h"
#include "load_balance.h"
#include "mpi_context.h"



using namespace Dist;

namespace
{
	// weight of the latest step in the time measured moving averages
	constexpr double TIME_AVERAGE_STEP_WEIGHT = 1.0 / 32.0;

	// weight of the latest rebalance in the moving average of the rebalance cost
	constexpr double REBALANCE_COST_AVERAGE_WEIGHT = 1.0 / 4.0;

	// evaluation after a rebalance that sees the redistribution into the new layout (the benchmarks are one step old)
	constexpr uint32_t REBALANCE_FOLLOW_UP_EVALUATION = 2;

	// share of a memory pool's capacity its ranks may fill
	constexpr double MEMORY_BUDGET_SHARE = 0.9;
}

PeriodicTrigger::PeriodicTrigger(const uint32_t intervalSteps)
	: intervalSteps_(intervalSteps)
{
	if (intervalSteps_ == 0)
	{
		throw std::runtime_error("Periodic load balance interval must be greater than zero.");
	}
}

const char* PeriodicTrigger::Name() const
{
	return "Periodic";
}

bool PeriodicTrigger::ShouldRebalance(const LoadBalanceSnapshot& snapshot)
{
	return snapshot.step > 0 && snapshot.step % intervalSteps_ == 0;
}

bool ImbalanceGrowthTracker::Update(const double relativeImbalance, double& imbalanceGrowth)
{
	// the first step on the new layout sets the baseline
	if (hasRebalanced_ && N_latestImbalances_ == 0) { baselineImbalance_ = relativeImbalance; }

	latestImbalances_[0] = latestImbalances_[1];
	latestImbalances_[1] = latestImbalances_[2];
	latestImbalances_[2] = relativeImbalance;
	N_latestImbalances_ = std::min(N_latestImbalances_ + 1, static_cast<uint32_t>(latestImbalances_.size()));
	if (N_latestImbalances_ < latestImbalances_.size()) { return false; }

	// the median of three ignores a single outlier step
	const double medianImbalance = std::max(
		std::min(latestImbalances_[0], latestImbalances_[1]),
		std::min(std::max(latestImbalances_[0], latestImbalances_[1]), latestImbalances_[2]));
	imbalanceGrowth = medianImbalance - baselineImbalance_;
	return true;
}

void ImbalanceGrowthTracker::Restart()
{
	N_latestImbalances_ = 0;
	hasRebalanced_ = true;
}

ImbalanceTrigger::ImbalanceTrigger(
	const double imbalanceThreshold,
	const uint32_t cooldownSteps,
	const uint32_t forceSteps)
	: imbalanceThreshold_(imbalanceThreshold)
	, cooldownSteps_(cooldownSteps)
	, forceSteps_(forceSteps)
{
	if (!std::isfinite(imbalanceThreshold_) || imbalanceThreshold_ < 0.0)
	{
		throw std::runtime_error(
			"Load balance imbalance threshold must be finite and non-negative.");
	}
	if (forceSteps_ != 0 && forceSteps_ <= cooldownSteps_)
	{
		throw std::runtime_error(
			"Load balance force steps must exceed the cooldown steps.");
	}
}

const char* ImbalanceTrigger::Name() const
{
	return "Imbalance";
}

bool ImbalanceTrigger::ShouldRebalance(const LoadBalanceSnapshot& snapshot)
{
	stepsSinceRebalance_ += 1;

	double imbalanceGrowth = 0.0;
	const bool hasImbalanceGrowth = imbalanceGrowthTracker_.Update(snapshot.relativeImbalance, imbalanceGrowth);

	// the force steps without a rebalance force one, regardless of the imbalance growth
	if (forceSteps_ > 0 && stepsSinceRebalance_ >= forceSteps_)
	{
		Restart();
		return true;
	}

	if (!hasImbalanceGrowth ||
		stepsSinceRebalance_ <= cooldownSteps_ ||
		imbalanceGrowth <= imbalanceThreshold_)
	{
		return false;
	}

	Restart();
	return true;
}

void ImbalanceTrigger::Restart()
{
	stepsSinceRebalance_ = 0;
	imbalanceGrowthTracker_.Restart();
}

CostBenefitTrigger::CostBenefitTrigger(
	const uint32_t cooldownSteps,
	const uint32_t forceSteps)
	: cooldownSteps_(cooldownSteps)
	, forceSteps_(forceSteps)
{
	if (forceSteps_ != 0 && forceSteps_ <= cooldownSteps_)
	{
		throw std::runtime_error(
			"Load balance force steps must exceed the cooldown steps.");
	}
}

const char* CostBenefitTrigger::Name() const
{
	return "CostBenefit";
}

bool CostBenefitTrigger::ShouldRebalance(const LoadBalanceSnapshot& snapshot)
{
	stepsSinceRebalance_ += 1;

	double imbalanceGrowth = 0.0;
	const bool hasImbalanceGrowth = imbalanceGrowthTracker_.Update(snapshot.relativeImbalance, imbalanceGrowth);

	// the force steps without a rebalance force one, regardless of the lost time
	if (forceSteps_ > 0 && stepsSinceRebalance_ >= forceSteps_)
	{
		Restart();
		return true;
	}

	// a step without a known imbalance growth or measured compute times has no lost time to weigh against a cost
	if (!hasImbalanceGrowth || !(snapshot.meanComputeTimeNs > 0.0)) { return false; }

	// imbalance growth costs its share of every mean step, steps below the baseline cancel lost time down to zero
	const double lostStepTimeNs = imbalanceGrowth * snapshot.meanComputeTimeNs;
	lostTimeNs_ = std::max(lostTimeNs_ + lostStepTimeNs, 0.0);
	N_lostTimeSteps_ = lostTimeNs_ > 0.0 ? N_lostTimeSteps_ + 1 : 0;

	// one mean step stands in for the cost before the first measured rebalance
	const double rebalanceCostNs = snapshot.rebalanceCostNs > 0.0
		? snapshot.rebalanceCostNs
		: snapshot.meanComputeTimeNs;

	// the lost time covers the cost (Menon), or the latest step loses more than the cycle average with the cost (Boulmier)
	const bool lostTimeCoversCost = lostTimeNs_ >= rebalanceCostNs;
	const bool stepExceedsCycleAverage =
		static_cast<double>(N_lostTimeSteps_) * lostStepTimeNs - lostTimeNs_ >= rebalanceCostNs;
	if (stepsSinceRebalance_ <= cooldownSteps_ ||
		lostStepTimeNs <= 0.0 ||
		(!lostTimeCoversCost && !stepExceedsCycleAverage))
	{
		return false;
	}

	Restart();
	return true;
}

void CostBenefitTrigger::Restart()
{
	lostTimeNs_ = 0.0;
	N_lostTimeSteps_ = 0;
	stepsSinceRebalance_ = 0;
	imbalanceGrowthTracker_.Restart();
}

std::unique_ptr<IRebalanceTrigger> Dist::MakeRebalanceTrigger(
	const Base::LoadBalanceTrigger method,
	const uint32_t intervalSteps,
	const double imbalanceThreshold,
	const uint32_t cooldownSteps,
	const uint32_t forceSteps)
{
	switch (method)
	{
	case Base::LoadBalanceTrigger::Never:
		return nullptr;
	case Base::LoadBalanceTrigger::Periodic:
		return std::make_unique<PeriodicTrigger>(intervalSteps);
	case Base::LoadBalanceTrigger::Imbalance:
		return std::make_unique<ImbalanceTrigger>(
			imbalanceThreshold,
			cooldownSteps,
			forceSteps);
	case Base::LoadBalanceTrigger::CostBenefit:
		return std::make_unique<CostBenefitTrigger>(
			cooldownSteps,
			forceSteps);
	case Base::LoadBalanceTrigger::Experimental:
		throw std::runtime_error("Experimental load balance trigger is not implemented.");
	}

	throw std::runtime_error("Unsupported load balance trigger requested.");
}

bool LoadBalanceMgr::Configure(
	const Sim::SimParams& params,
	std::string* failMsg)
{
	if (failMsg) { failMsg->clear(); }

	// reset selected policies and the time measured averages
	rebalanceTrigger_.reset();
	weights_ = ParticleTypeWeightsOf(params.loadBalanceWeightModel, params.backendType);
	cutFeedback_ = params.loadBalanceCutFeedback && params.domainDecompMethod == Base::DomainDecompMethod::AABB_Orb;
	memoryLimit_ = params.loadBalanceMemoryLimit && params.domainDecompMethod == Base::DomainDecompMethod::AABB_Orb;
	memoryCapacityBytes_ = memoryLimit_ ? Mem::QueryMemoryCapacityBytes() : 0;
	latestLocalLoad_ = 0.0;
	computeTimeSinceRebalanceNs_ = 0.0;
	computeTimeSquaresSinceRebalance_ = 0.0;
	N_computeTimeSamples_ = 0;
	lastRebalanceNs_ = 0;
	redistributionAvgNs_ = 0.0;
	N_redistributionSamples_ = 0;
	evaluationsUntilFollowUp_ = 0;
	rebalanceCostAvgNs_ = 0.0;
	N_rebalanceCostSamples_ = 0;

	try
	{

		// create trigger with the configured limits (none never rebalances)
		rebalanceTrigger_ = MakeRebalanceTrigger(
			params.loadBalanceTrigger,
			params.loadBalanceIntervalSteps,
			params.loadBalanceThreshold,
			params.loadBalanceCooldownSteps,
			params.loadBalanceForceSteps);
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		rebalanceTrigger_.reset();
		return false;
	}

	return true;
}

bool LoadBalanceMgr::EvaluateRebalanceTrigger(
	const RankLoadSample& localSample,
	const MpiContext& mpiContext,
	bool& shouldRebalance,
	std::string* failMsg)
{
	shouldRebalance = false;
	if (failMsg) { failMsg->clear(); }
	if (!Enabled()) { return true; }

	// the cut feedback averages this rank's compute time over the steps of the current layout
	if (cutFeedback_ && localSample.computeTimeNs > 0 && evaluationsUntilFollowUp_ != REBALANCE_FOLLOW_UP_EVALUATION)
	{
		const double computeTimeNs = static_cast<double>(localSample.computeTimeNs);
		computeTimeSinceRebalanceNs_ += computeTimeNs;
		computeTimeSquaresSinceRebalance_ += computeTimeNs * computeTimeNs;
		N_computeTimeSamples_ += 1;
	}

	// evaluate and validate load of this rank
	bool localOk = true;
	double localLoad = 0.0;
	try
	{
		// owned particles weighted like the repartition profile bins
		localLoad = OwnedParticleWeight(
			weights_, localSample.N_ownedF, localSample.N_ownedB, localSample.N_ownedR, localSample.ownedNbrCounts);
		if (!std::isfinite(localLoad) || localLoad < 0.0)
		{
			throw std::runtime_error("Load balance weight model produced an invalid rank load.");
		}
		latestLocalLoad_ = localLoad;
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		localOk = false;
	}

	// integer loads plus times reduce exactly in any order, identical on every rank
	// (the last maximum flags a failed evaluation on any rank)
	std::array<uint64_t, 4> maxValues
	{
		localOk ? static_cast<uint64_t>(std::llround(localLoad)) : 0,
		lastRebalanceNs_,
		localSample.redistributionTimeNs,
		localOk ? 0u : 1u
	};
	std::array<uint64_t, 2> sumValues
	{
		maxValues[0],
		localSample.computeTimeNs
	};
	mpiContext.AllReduceMaxSumUint64s(maxValues, sumValues);
	if (maxValues[3] != 0)
	{
		if (failMsg && failMsg->empty())
		{
			*failMsg = "Load evaluation failed on another rank.";
		}
		return false;
	}

	// the slowest rank's redistribution into a new layout adds its excess over the average redistribution to the rebalance cost
	const bool isRebalanceFollowUp = evaluationsUntilFollowUp_ == 1;
	if (evaluationsUntilFollowUp_ > 0) { evaluationsUntilFollowUp_ -= 1; }
	const double redistributionNs = static_cast<double>(maxValues[2]);
	if (isRebalanceFollowUp)
	{
		// plain mean over the first rebalances, until its weight falls to the moving one
		N_rebalanceCostSamples_ += 1;
		const double rebalanceWeight =
			std::max(REBALANCE_COST_AVERAGE_WEIGHT, 1.0 / static_cast<double>(N_rebalanceCostSamples_));
		const double rebalanceCostNs =
			static_cast<double>(maxValues[1]) + std::max(redistributionNs - redistributionAvgNs_, 0.0);
		rebalanceCostAvgNs_ += rebalanceWeight * (rebalanceCostNs - rebalanceCostAvgNs_);
	}
	else if (redistributionNs > 0.0)
	{
		// plain mean over the first samples, until its step weight falls to the moving one
		N_redistributionSamples_ += 1;
		const double stepWeight =
			std::max(TIME_AVERAGE_STEP_WEIGHT, 1.0 / static_cast<double>(N_redistributionSamples_));
		redistributionAvgNs_ += stepWeight * (redistributionNs - redistributionAvgNs_);
	}

	// build trigger inputs from the reduced loads plus times
	const double N_ranks = static_cast<double>(mpiContext.Size());
	const double meanLoad = static_cast<double>(sumValues[0]) / N_ranks;
	const double maxLoad = static_cast<double>(maxValues[0]);
	const double relativeImbalance = meanLoad > 0.0
		? maxLoad / meanLoad - 1.0
		: 0.0;
	loadByRank_.assign(static_cast<uint64_t>(mpiContext.Size()), meanLoad);

	const LoadBalanceSnapshot snapshot
	{
		.step = localSample.step,
		.meanLoad = meanLoad,
		.maxLoad = maxLoad,
		.relativeImbalance = relativeImbalance,
		.meanComputeTimeNs = static_cast<double>(sumValues[1]) / N_ranks,
		.rebalanceCostNs = rebalanceCostAvgNs_
	};

	// every rank evaluates the trigger on the same reduced values, without a broadcast
	try
	{
		shouldRebalance = rebalanceTrigger_->ShouldRebalance(snapshot);
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		return false;
	}
	return true;
}

bool LoadBalanceMgr::Rebalance(
	Sim::I_DistributedParticleBackend& distParticleBackend,
	const uint32_t N_ownedF, const uint32_t N_ownedB, const uint32_t N_ownedR,
	IDomainDecomp& domainDecomp,
	const MpiContext& mpiContext,
	std::string* failMsg)
{
	if (failMsg) { failMsg->clear(); }
	bool localOk = true;
	const std::vector<double>& loadByRank = loadByRank_;
	const auto rebalanceStart = std::chrono::steady_clock::now();

	// reduces the domain repartition result across ranks, recording the rebalance time
	const auto FinishRebalance = [&](const bool repartitionOk)
	{
		const bool ok = mpiContext.AllTrue(repartitionOk);
		lastRebalanceNs_ = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			std::chrono::steady_clock::now() - rebalanceStart).count());
		evaluationsUntilFollowUp_ = REBALANCE_FOLLOW_UP_EVALUATION;
		return ok;
	};

	// the cut feedback hands every rank's mean compute time of the current layout to the level repartition
	std::span<const double> computeTimeNs_ByRank{};
	std::span<const double> computeTimeErrorNs_ByRank{};
	if (cutFeedback_)
	{
		// standard error of the mean from the step to step spread (a rank below two steps sends a zero mean)
		const double N_times = static_cast<double>(N_computeTimeSamples_);
		const double meanComputeTimeNs = N_times > 1.0 ? computeTimeSinceRebalanceNs_ / N_times : 0.0;
		const double variance = N_times > 1.0
			? std::max(computeTimeSquaresSinceRebalance_ / N_times - meanComputeTimeNs * meanComputeTimeNs, 0.0) *
				N_times / (N_times - 1.0)
			: 0.0;
		mpiContext.AllGatherDouble(meanComputeTimeNs, meanComputeTimeNs_ByRank_);
		mpiContext.AllGatherDouble(N_times > 1.0 ? std::sqrt(variance / N_times) : 0.0, meanComputeTimeErrorNs_ByRank_);

		// the cuts stay uncorrected unless every rank timed two steps (identical on every rank)
		if (std::ranges::all_of(meanComputeTimeNs_ByRank_, [](const double timeNs) { return timeNs > 0.0; }))
		{
			computeTimeNs_ByRank = meanComputeTimeNs_ByRank_;
			computeTimeErrorNs_ByRank = meanComputeTimeErrorNs_ByRank_;
		}
		computeTimeSinceRebalanceNs_ = 0.0;
		computeTimeSquaresSinceRebalance_ = 0.0;
		N_computeTimeSamples_ = 0;
	}

	// ORB keeps every cut between whole memory pools within their budgets, a pool per compute node whose ranks
	// are numbered contiguously, else a pool per rank with its share of the node
	std::vector<RankMemorySample> memory_ByRank;
	if (memoryLimit_)
	{
		const std::vector<int>& nodeId_ByRank = mpiContext.NodeId_ByRank();
		const bool nodePools = mpiContext.LocalSize() == mpiContext.Size() || !NodeBeginRanksOf(nodeId_ByRank).empty();
		const double poolBudgetBytes = MEMORY_BUDGET_SHARE * static_cast<double>(memoryCapacityBytes_) /
			(nodePools ? 1.0 : static_cast<double>(mpiContext.LocalSize()));
		mpiContext.AllGatherDouble(static_cast<double>(Mem::QueryProcessResidentBytes()), memoryBytes_ByRank_);
		mpiContext.AllGatherDouble(latestLocalLoad_, latestLoad_ByRank_);
		mpiContext.AllGatherDouble(poolBudgetBytes, poolBudgetBytes_ByRank_);
		memory_ByRank.resize(memoryBytes_ByRank_.size());
		for (int rank = 0; rank != mpiContext.Size(); rank++)
		{
			memory_ByRank[rank] = {
				.memoryBytes = memoryBytes_ByRank_[rank],
				.load = latestLoad_ByRank_[rank],
				.poolId = nodePools ? nodeId_ByRank[rank] : rank,
				.poolBudgetBytes = poolBudgetBytes_ByRank_[rank] };
		}
	}

	// strategies with levels place every cut on histograms over its own node, summed across ranks level by level
	bool repartitionedByLevels = false;
	try
	{
		repartitionedByLevels = domainDecomp.RepartitionByLevels(
			[&](const OrbLevelProfileQuery& query, std::vector<uint64_t>& weightBySlotAxisBin)
		{
			OrbLevelProfileQuery weightedQuery = query;
			weightedQuery.weights = weights_;

			bool levelOk = true;
			try
			{
				distParticleBackend.AccumulateOrbLevelProfile(
					weightedQuery, N_ownedF, N_ownedB, N_ownedR, weightBySlotAxisBin);
			}
			catch (const std::exception& ex)
			{
				if (failMsg) { *failMsg = ex.what(); }
				levelOk = false;
			}
			if (!mpiContext.AllTrue(levelOk))
			{
				throw std::runtime_error("Load balancing level profile failed on a rank.");
			}
			mpiContext.AllReduceSumUint64s(weightBySlotAxisBin);
		}, computeTimeNs_ByRank, computeTimeErrorNs_ByRank, memory_ByRank);
		if (repartitionedByLevels)
		{
			if (!domainDecomp.IsValidForRankCount(mpiContext.Size()))
			{
				throw std::runtime_error("Load balancing produced an invalid domain decomposition.");
			}
			distParticleBackend.SetDomainDecomp(domainDecomp, mpiContext.Rank(), mpiContext.Size());
		}
	}
	catch (const std::exception& ex)
	{
		if (failMsg && failMsg->empty()) { *failMsg = ex.what(); }
		localOk = false;
	}
	if (repartitionedByLevels || !localOk) { return FinishRebalance(localOk); }

	// build and combine the strategy-defined spatial particle profile
	DomainDecompRepartitionProfile& profile = repartitionProfile_;
	try
	{
		DomainDecompProfileBinning binning{};
		domainDecomp.FillProfileBinning(binning);
		distParticleBackend.BuildOwnedRepartitionProfile(binning, weights_, N_ownedF, N_ownedB, N_ownedR, profile);
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		localOk = false;
	}
	if (!mpiContext.AllTrue(localOk)) { return false; }

	try
	{
		mpiContext.AllReduceSumUint64s(profile.ownedWeightByUnitF);
		mpiContext.AllReduceSumUint64s(profile.ownedWeightByUnitB);
		mpiContext.AllReduceSumUint64s(profile.ownedWeightByUnitR);

		domainDecomp.Repartition(profile, loadByRank);
		if (!domainDecomp.IsValidForRankCount(mpiContext.Size()))
		{
			throw std::runtime_error("Load balancing produced an invalid domain decomposition.");
		}
		distParticleBackend.SetDomainDecomp(domainDecomp, mpiContext.Rank(), mpiContext.Size());
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		localOk = false;
	}

	return FinishRebalance(localOk);
}

Mem::MemUsage LoadBalanceMgr::GetScratchMemoryUsage() const
{
	Mem::MemUsage usage{};

	Mem::Add(usage, Mem::MemUsageOf_Vector(loadByRank_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(repartitionProfile_.ownedWeightByUnitF));
	Mem::Add(usage, Mem::MemUsageOf_Vector(repartitionProfile_.ownedWeightByUnitB));
	Mem::Add(usage, Mem::MemUsageOf_Vector(repartitionProfile_.ownedWeightByUnitR));

	return usage;
}
