// load_balance.cpp

// external
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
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
	// bounds of the time measured profile bin factor
	constexpr double TIME_PROFILE_FACTOR_MIN = 0.5;
	constexpr double TIME_PROFILE_FACTOR_MAX = 2.0;
}

uint64_t Dist::ComputeTimeCalibratedProfileScale(
	const double computeTimeNs,
	const double weightedLoad,
	const double globalComputeTimeNs,
	const double globalWeightedLoad)
{
	if (!(computeTimeNs > 0.0) || !(weightedLoad > 0.0) ||
		!(globalComputeTimeNs > 0.0) || !(globalWeightedLoad > 0.0))
	{
		return TIME_PROFILE_SCALE_ONE;
	}

	const double factor = (computeTimeNs / weightedLoad) / (globalComputeTimeNs / globalWeightedLoad);
	return static_cast<uint64_t>(std::llround(
		std::clamp(factor, TIME_PROFILE_FACTOR_MIN, TIME_PROFILE_FACTOR_MAX) * static_cast<double>(TIME_PROFILE_SCALE_ONE)));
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

SustainedImbalanceTrigger::SustainedImbalanceTrigger(
	const double imbalanceThreshold,
	const uint32_t sustainSteps,
	const uint32_t cooldownSteps)
	: imbalanceThreshold_(imbalanceThreshold)
	, sustainSteps_(sustainSteps)
	, cooldownSteps_(cooldownSteps)
{
	if (!std::isfinite(imbalanceThreshold_) || imbalanceThreshold_ < 0.0)
	{
		throw std::runtime_error(
			"Sustained load balance threshold must be finite and non-negative.");
	}
	if (sustainSteps_ == 0)
	{
		throw std::runtime_error(
			"Sustained load balance step count must be greater than zero.");
	}
}

const char* SustainedImbalanceTrigger::Name() const
{
	return "SustainedImbalance";
}

bool SustainedImbalanceTrigger::ShouldRebalance(const LoadBalanceSnapshot& snapshot)
{
	// skip trigger evaluation during cooldown
	if (cooldownRemaining_ > 0)
	{
		cooldownRemaining_ -= 1;
		badStepCount_ = 0;
		return false;
	}

	// reset the streak when imbalance is within the threshold
	if (snapshot.relativeImbalance <= imbalanceThreshold_)
	{
		badStepCount_ = 0;
		return false;
	}

	badStepCount_ += 1;
	if (badStepCount_ < sustainSteps_) { return false; }

	// reset the streak and begin cooldown after triggering
	badStepCount_ = 0;
	cooldownRemaining_ = cooldownSteps_;
	return true;
}

std::unique_ptr<IRebalanceTrigger> Dist::MakeRebalanceTrigger(
	const Base::LoadBalanceTrigger method,
	const uint32_t intervalSteps,
	const double imbalanceThreshold,
	const uint32_t sustainSteps,
	const uint32_t cooldownSteps)
{
	switch (method)
	{
	case Base::LoadBalanceTrigger::Periodic:
		return std::make_unique<PeriodicTrigger>(intervalSteps);
	case Base::LoadBalanceTrigger::SustainedImbalance:
		return std::make_unique<SustainedImbalanceTrigger>(
			imbalanceThreshold,
			sustainSteps,
			cooldownSteps);
	}

	throw std::runtime_error("Unsupported load balance trigger requested.");
}

bool LoadBalanceMgr::Configure(
	const Sim::SimParams& params,
	std::string* failMsg)
{
	if (failMsg) { failMsg->clear(); }

	// reset selected policies
	rebalanceTrigger_.reset();
	weightModel_ = params.loadBalanceWeightModel;
	if (!Enabled()) { return true; }

	try
	{

		// create trigger with the configured limits
		rebalanceTrigger_ = MakeRebalanceTrigger(
			params.loadBalanceTrigger,
			params.loadBalanceIntervalSteps,
			params.loadBalanceThreshold,
			params.loadBalanceSustainSteps,
			params.loadBalanceCooldownSteps);
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		weightModel_ = Base::LoadBalanceWeightModel::Disabled;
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

	// evaluate and validate load of this rank
	bool localOk = rebalanceTrigger_ != nullptr;
	double localLoad = 0.0;
	if (localOk)
	{
		try
		{
			// owned particles weighted like the repartition profile bins
			const ParticleTypeWeights weights = ParticleTypeWeightsOf(weightModel_);
			localLoad =
				static_cast<double>(weights.weightF) * localSample.N_ownedF +
				static_cast<double>(weights.weightB) * localSample.N_ownedB +
				static_cast<double>(weights.weightR) * localSample.N_ownedR;

			// time measured balances the mean compute time since the last repartition
			if (weightModel_ == Base::LoadBalanceWeightModel::ComputeTimeCalibrated && localSample.computeTimeNs > 0)
			{
				computeTimeSumNs_ += static_cast<double>(localSample.computeTimeNs);
				weightedLoadSum_ += localLoad;
				N_computeTimeSamples_ += 1;
			}
			if (N_computeTimeSamples_ > 0) { localLoad = computeTimeSumNs_ / N_computeTimeSamples_; }
			if (!std::isfinite(localLoad) || localLoad < 0.0)
			{
				throw std::runtime_error("Load balance weight model produced an invalid rank load.");
			}
		}
		catch (const std::exception& ex)
		{
			if (failMsg) { *failMsg = ex.what(); }
			localOk = false;
		}
	}
	else if (failMsg)
	{
		*failMsg = "Load balance manager has no rebalance trigger.";
	}
	// negative loads signal failed evaluation
	std::vector<double>& loadByRank = loadByRank_;
	mpiContext.AllGatherDouble(localOk ? localLoad : -1.0, loadByRank);
	if (std::any_of(loadByRank.begin(), loadByRank.end(),
		[](const double load) { return load < 0.0; }))
	{
		if (failMsg && failMsg->empty())
		{
			*failMsg = "Load evaluation failed on another rank.";
		}
		return false;
	}

	// build trigger inputs from the gathered loads
	const double totalLoad = std::accumulate(loadByRank.begin(), loadByRank.end(), 0.0);
	const double meanLoad = totalLoad / static_cast<double>(loadByRank.size());
	const double maxLoad = *std::max_element(loadByRank.begin(), loadByRank.end());
	const double relativeImbalance = meanLoad > 0.0
		? maxLoad / meanLoad - 1.0
		: 0.0;

	const LoadBalanceSnapshot snapshot
	{
		.step = localSample.step,
		.loadByRank = loadByRank,
		.meanLoad = meanLoad,
		.maxLoad = maxLoad,
		.relativeImbalance = relativeImbalance
	};

	// evaluate the trigger on root and broadcast its decision
	int rootDecision = 0;
	if (mpiContext.IsRoot())
	{
		try
		{
			rootDecision = rebalanceTrigger_->ShouldRebalance(snapshot) ? 1 : 0;
		}
		catch (const std::exception& ex)
		{
			if (failMsg) { *failMsg = ex.what(); }
			rootDecision = -1;
		}
	}
	mpiContext.BroadcastInt(rootDecision, mpiContext.RootRank());
	if (rootDecision < 0)
	{
		if (failMsg && failMsg->empty())
		{
			*failMsg = "Load balance trigger failed on root.";
		}
		return false;
	}
	shouldRebalance = rootDecision == 1;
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

	// build and combine the strategy-defined spatial particle profile
	DomainDecompRepartitionProfile& profile = repartitionProfile_;
	try
	{
		DomainDecompProfileBinning binning{};
		domainDecomp.FillProfileBinning(binning);
		distParticleBackend.BuildOwnedRepartitionProfile(binning, N_ownedF, N_ownedB, N_ownedR, profile);
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		localOk = false;
	}
	if (!mpiContext.AllTrue(localOk)) { return false; }

	try
	{
		// time measured scales each rank's bins by its compute time per weighted load
		if (weightModel_ == Base::LoadBalanceWeightModel::ComputeTimeCalibrated)
		{
			const double meanComputeTimeNs = N_computeTimeSamples_ > 0
				? computeTimeSumNs_ / N_computeTimeSamples_
				: 0.0;
			const double meanWeightedLoad = N_computeTimeSamples_ > 0
				? weightedLoadSum_ / N_computeTimeSamples_
				: 0.0;
			std::array<double, 2> globalSums{ meanComputeTimeNs, meanWeightedLoad };
			mpiContext.AllReduceSumDoubles(globalSums);

			const uint64_t scale = ComputeTimeCalibratedProfileScale(
				meanComputeTimeNs, meanWeightedLoad, globalSums[0], globalSums[1]);
			for (std::vector<uint64_t>* bins :
				{ &profile.ownedFluidByUnit, &profile.ownedBoundaryByUnit, &profile.ownedRigidByUnit })
			{
				for (uint64_t& bin : *bins) { bin *= scale; }
			}

			std::vector<double> scaleByRank;
			mpiContext.AllGatherDouble(static_cast<double>(scale), scaleByRank);
			if (mpiContext.IsRoot())
			{
				const auto [minScale, maxScale] = std::minmax_element(scaleByRank.begin(), scaleByRank.end());
				SPDLOG_INFO("Load balance time factors min/max = {:.2f}/{:.2f}.",
					*minScale / TIME_PROFILE_SCALE_ONE, *maxScale / TIME_PROFILE_SCALE_ONE);
			}
		}
		computeTimeSumNs_ = 0.0;
		weightedLoadSum_ = 0.0;
		N_computeTimeSamples_ = 0;

		mpiContext.AllReduceSumUint64s(profile.ownedFluidByUnit);
		mpiContext.AllReduceSumUint64s(profile.ownedBoundaryByUnit);
		mpiContext.AllReduceSumUint64s(profile.ownedRigidByUnit);

		domainDecomp.Repartition(profile, loadByRank, weightModel_);
		if (!domainDecomp.IsValidForRankCount(mpiContext.Size()))
		{
			throw std::runtime_error("Load balancing produced an invalid domain decomposition.");
		}
	}
	catch (const std::exception& ex)
	{
		if (failMsg) { *failMsg = ex.what(); }
		localOk = false;
	}

	// reduce the domain repartition result across ranks
	return mpiContext.AllTrue(localOk);
}

Mem::MemUsage LoadBalanceMgr::GetScratchMemoryUsage() const
{
	Mem::MemUsage usage{};

	Mem::Add(usage, Mem::MemUsageOf_Vector(loadByRank_));
	Mem::Add(usage, Mem::MemUsageOf_Vector(repartitionProfile_.ownedFluidByUnit));
	Mem::Add(usage, Mem::MemUsageOf_Vector(repartitionProfile_.ownedBoundaryByUnit));
	Mem::Add(usage, Mem::MemUsageOf_Vector(repartitionProfile_.ownedRigidByUnit));

	return usage;
}
