// load_probe.cpp

// external
#include <algorithm>
#include <cmath>
#include <limits>

// internal
#include "load_probe.h"



using namespace Dist;

namespace
{
	// segment runs with fewer lanes are too short to time
	constexpr uint64_t SEGMENT_MIN_LANES = 256;

	// segment rows whose scaled residual exceeds this many robust deviations are left out of the refit
	constexpr double SEGMENT_TRIM_DEVIATIONS = 4.0;

	// relative spread of every fitted cost around its prior value
	// (the outer lane cost spreads by this share of the prior cost per lane around 0)
	constexpr double PRIOR_SPREAD = 0.5;

	// prior remainder cost of the F particles per ns of their segment step cost
	constexpr double REMAINDER_PRIOR_PER_STEP_COST = 0.5;

	// prior remainder cost of the R particles per ns of the prior R cost scaled to the F particles
	constexpr double REMAINDER_PRIOR_R_SHARE = 0.25;

	// prior halo F cost per ns of the mean segment step cost of an owned F particle
	constexpr double REMAINDER_PRIOR_HALO_PER_STEP_COST = 0.1;

	// ridge solves, each with the residual noise of the solve before (the first with the noise of the prior)
	constexpr uint32_t RIDGE_PASSES = 8;

	// alternating solves for the segment costs plus the group speeds
	constexpr uint32_t SPEED_PASSES = 6;

	// segment features, per lane, FF, FB, FR, outer lane (the last one costs per rank layout, not per particle)
	constexpr uint32_t N_SEGMENT_FEATURES = 5;
	constexpr uint32_t N_PARTICLE_FEATURES = 4;
	using SegmentFeatures = std::array<double, N_SEGMENT_FEATURES>;

	// solves the K x K system in place by Gaussian elimination with partial pivoting, false if singular
	template <uint32_t K>
	bool SolveLinear(std::array<std::array<double, K>, K> a, std::array<double, K> b, std::array<double, K>& x)
	{
		for (uint32_t col = 0; col != K; col++)
		{
			uint32_t pivot = col;
			for (uint32_t row = col + 1; row != K; row++)
			{
				if (std::abs(a[row][col]) > std::abs(a[pivot][col])) { pivot = row; }
			}
			if (std::abs(a[pivot][col]) < 1e-12) { return false; }
			std::swap(a[pivot], a[col]);
			std::swap(b[pivot], b[col]);
			for (uint32_t row = col + 1; row != K; row++)
			{
				const double factor = a[row][col] / a[col][col];
				for (uint32_t k = col; k != K; k++) { a[row][k] -= factor * a[col][k]; }
				b[row] -= factor * b[col];
			}
		}
		for (uint32_t col = K; col-- != 0;)
		{
			double sum = b[col];
			for (uint32_t k = col + 1; k != K; k++) { sum -= a[col][k] * x[k]; }
			x[col] = sum / a[col][col];
		}
		return true;
	}

	struct SegmentRow
	{
		SegmentFeatures features{};
		double y = 0.0;
		double weight = 0.0; // inverse lane count, time noise grows with the run length
		uint32_t group = 0;  // rank sample of one probe step, whose segment runs share the speed of that rank
	};

	double Predict(const SegmentFeatures& coef, const SegmentFeatures& features)
	{
		double sum = 0.0;
		for (uint32_t k = 0; k != N_SEGMENT_FEATURES; k++) { sum += coef[k] * features[k]; }
		return sum;
	}

	// pull of the segment fit toward the prior costs, its pull per feature the noise over the squared spread
	struct SegmentPrior
	{
		SegmentFeatures costs{};
		SegmentFeatures spread{};
		double noiseVariance = 0.0;
	};

	// non-negative weighted least squares over every subset of the features, pulled toward the prior,
	// columns scaled to unit size (features without a nonzero entry keep a zero coefficient)
	bool FitNonNegative(const std::vector<SegmentRow>& rows, const SegmentPrior& prior, SegmentFeatures& coef)
	{
		constexpr uint32_t K = N_SEGMENT_FEATURES;
		SegmentFeatures scale{};
		for (const SegmentRow& row : rows)
		{
			for (uint32_t k = 0; k != K; k++) { scale[k] = std::max(scale[k], row.features[k]); }
		}
		if (scale[0] <= 0.0) { return false; }

		// scaled normal equations
		std::array<std::array<double, K>, K> xtx{};
		SegmentFeatures xty{};
		double yty = 0.0;
		for (const SegmentRow& row : rows)
		{
			SegmentFeatures f{};
			for (uint32_t k = 0; k != K; k++) { f[k] = scale[k] > 0.0 ? row.features[k] / scale[k] : 0.0; }
			for (uint32_t i = 0; i != K; i++)
			{
				for (uint32_t j = 0; j != K; j++) { xtx[i][j] += row.weight * f[i] * f[j]; }
				xty[i] += row.weight * f[i] * row.y;
			}
			yty += row.weight * row.y * row.y;
		}
		for (uint32_t k = 0; k != K; k++)
		{
			if (scale[k] <= 0.0 || prior.spread[k] <= 0.0) { continue; }
			const double spreadScaled = prior.spread[k] * scale[k];
			const double pull = prior.noiseVariance / (spreadScaled * spreadScaled);
			xtx[k][k] += pull;
			xty[k] += pull * prior.costs[k] * scale[k];
			yty += pull * prior.costs[k] * scale[k] * prior.costs[k] * scale[k];
		}

		double bestRss = std::numeric_limits<double>::infinity();
		SegmentFeatures best{};
		for (uint32_t mask = 1; mask != (1u << K); mask++)
		{
			bool usable = true;
			for (uint32_t k = 0; k != K; k++)
			{
				if ((mask & (1u << k)) != 0 && scale[k] <= 0.0) { usable = false; }
			}
			if (!usable) { continue; }

			// the active subset as a dense system, inactive coefficients stay zero
			std::array<std::array<double, K>, K> a{};
			SegmentFeatures b{};
			for (uint32_t i = 0; i != K; i++)
			{
				const bool activeI = (mask & (1u << i)) != 0;
				b[i] = activeI ? xty[i] : 0.0;
				for (uint32_t j = 0; j != K; j++)
				{
					const bool activeJ = (mask & (1u << j)) != 0;
					a[i][j] = activeI && activeJ ? xtx[i][j] : (i == j ? 1.0 : 0.0);
				}
			}
			SegmentFeatures x{};
			if (!SolveLinear<K>(a, b, x)) { continue; }
			bool feasible = true;
			for (uint32_t k = 0; k != K; k++) { if (x[k] < 0.0) { feasible = false; } }
			if (!feasible) { continue; }

			double rss = yty;
			for (uint32_t i = 0; i != K; i++)
			{
				rss -= 2.0 * x[i] * xty[i];
				for (uint32_t j = 0; j != K; j++) { rss += x[i] * xtx[i][j] * x[j]; }
			}
			if (rss < bestRss)
			{
				bestRss = rss;
				best = x;
			}
		}
		if (!std::isfinite(bestRss)) { return false; }
		for (uint32_t k = 0; k != K; k++) { coef[k] = scale[k] > 0.0 ? best[k] / scale[k] : 0.0; }
		return true;
	}

	// fit with every row's time divided by the speed of its group, then refit without the rows
	// far outside the robust spread of the scaled residuals
	bool FitSegmentCostsAtSpeeds(
		const std::vector<SegmentRow>& measuredRows, const std::vector<double>& speed_ByGroup, const SegmentPrior& prior,
		SegmentFeatures& coef, uint64_t& N_kept, double& relRms, double& noiseVariance)
	{
		std::vector<SegmentRow> rows = measuredRows;
		for (SegmentRow& row : rows) { row.y /= speed_ByGroup[row.group]; }
		if (!FitNonNegative(rows, prior, coef)) { return false; }

		std::vector<double> absDev(rows.size());
		for (uint64_t i = 0; i != rows.size(); i++)
		{
			absDev[i] = std::abs(rows[i].y - Predict(coef, rows[i].features)) * std::sqrt(rows[i].weight);
		}
		std::vector<double> sortedDev = absDev;
		std::nth_element(sortedDev.begin(), sortedDev.begin() + sortedDev.size() / 2, sortedDev.end());
		const double limit = SEGMENT_TRIM_DEVIATIONS * 1.4826 * sortedDev[sortedDev.size() / 2];

		std::vector<SegmentRow> kept;
		kept.reserve(rows.size());
		for (uint64_t i = 0; i != rows.size(); i++)
		{
			if (limit <= 0.0 || absDev[i] <= limit) { kept.push_back(rows[i]); }
		}
		if (kept.size() != rows.size() && !FitNonNegative(kept, prior, coef)) { return false; }

		N_kept = kept.size();
		double rss = 0.0;
		double yy = 0.0;
		for (const SegmentRow& row : kept)
		{
			const double r = row.y - Predict(coef, row.features);
			rss += row.weight * r * r;
			yy += row.weight * row.y * row.y;
		}
		relRms = yy > 0.0 ? std::sqrt(rss / yy) : 0.0;
		noiseVariance = rss / static_cast<double>(std::max<uint64_t>(N_kept, N_SEGMENT_FEATURES + 1) - N_SEGMENT_FEATURES);
		return true;
	}

	// median of the values, the lower middle one for an even count
	double Median(std::vector<double>& values)
	{
		if (values.empty()) { return 1.0; }
		std::nth_element(values.begin(), values.begin() + (values.size() - 1) / 2, values.end());
		return values[(values.size() - 1) / 2];
	}

	// alternates between the costs at fixed group speeds and the speed of each group at fixed costs
	// (a group's speed is the median of its measured over predicted times, the median speed stays 1)
	// the costs are pulled toward the prior cost ratios, scaled to the data by a first fit of the scale alone
	bool FitSegmentCosts(
		const std::vector<SegmentRow>& rows, const uint32_t N_groups, const SegmentFeatures& priorRatios,
		SegmentFeatures& coef, uint64_t& N_kept, double& relRms, double& speedSpread, const bool fitSpeeds = true)
	{
		// scale of the prior ratios from the least squares of the times on the prior prediction
		double num = 0.0, den = 0.0;
		for (const SegmentRow& row : rows)
		{
			const double predicted = Predict(priorRatios, row.features);
			num += row.weight * row.y * predicted;
			den += row.weight * predicted * predicted;
		}
		if (den <= 0.0) { return false; }
		SegmentPrior prior{};
		double rss = 0.0;
		for (const SegmentRow& row : rows)
		{
			const double r = row.y - num / den * Predict(priorRatios, row.features);
			rss += row.weight * r * r;
		}
		for (uint32_t k = 0; k != N_SEGMENT_FEATURES; k++)
		{
			prior.costs[k] = num / den * priorRatios[k];
			prior.spread[k] = PRIOR_SPREAD * (k < N_PARTICLE_FEATURES ? prior.costs[k] : prior.costs[0]);
		}
		prior.noiseVariance = rss / static_cast<double>(std::max<uint64_t>(rows.size(), N_SEGMENT_FEATURES + 1) - N_SEGMENT_FEATURES);

		std::vector<double> speed_ByGroup(N_groups, 1.0);
		for (uint32_t pass = 0; pass != SPEED_PASSES; pass++)
		{
			// the noise of each fit sets the pull of the next one
			double noiseVariance = 0.0;
			if (!FitSegmentCostsAtSpeeds(rows, speed_ByGroup, prior, coef, N_kept, relRms, noiseVariance)) { return false; }
			prior.noiseVariance = noiseVariance;
			if (pass + 1 == SPEED_PASSES) { break; }
			if (!fitSpeeds) { continue; }

			std::vector<std::vector<double>> ratios_ByGroup(N_groups);
			for (const SegmentRow& row : rows)
			{
				const double predicted = Predict(coef, row.features);
				if (predicted > 0.0) { ratios_ByGroup[row.group].push_back(row.y / predicted); }
			}
			std::vector<double> speeds;
			for (uint32_t g = 0; g != N_groups; g++)
			{
				speed_ByGroup[g] = Median(ratios_ByGroup[g]);
				if (!ratios_ByGroup[g].empty()) { speeds.push_back(speed_ByGroup[g]); }
			}
			const double speedMedian = Median(speeds);
			for (double& speed : speed_ByGroup) { speed /= speedMedian > 0.0 ? speedMedian : 1.0; }
		}

		double sq = 0.0;
		for (const double speed : speed_ByGroup) { sq += (speed - 1.0) * (speed - 1.0); }
		speedSpread = N_groups > 0 ? std::sqrt(sq / N_groups) : 0.0;
		return true;
	}

	// remainder time of a rank from its remainder costs plus features
	double RemainderOf(const std::array<double, 4>& theta, const std::array<double, 4>& features)
	{
		return theta[0] * features[0] + theta[1] * features[1] + theta[2] * features[2] + theta[3] * features[3];
	}

	// particle cost of a rank's F particles from per lane, FF, FB, FR costs
	double PredictParticles(const SegmentFeatures& coef, const std::array<double, N_PARTICLE_FEATURES>& features)
	{
		double sum = 0.0;
		for (uint32_t k = 0; k != N_PARTICLE_FEATURES; k++) { sum += coef[k] * features[k]; }
		return sum;
	}

} // namespace anonymous

void LoadProbeFit::Reset(const ParticleTypeWeights& priorWeights)
{
	priorWeights_ = priorWeights;
	probes_.clear();
}

void LoadProbeFit::AddProbe(const std::span<const LoadProbeRankSample> rankSamples)
{
	probes_.emplace_back(rankSamples.begin(), rankSamples.end());
	while (probes_.size() > LOAD_PROBE_WINDOW) { probes_.pop_front(); }
}

bool LoadProbeFit::Fit(ParticleTypeWeights& weights, LoadProbeFitReport& report) const
{
	report = {};

	// segment rows of the whole window, the latest probe sets the solver iterations
	std::vector<SegmentRow> stepRows;
	std::vector<SegmentRow> solverRows;
	std::vector<SegmentRow> queryRows;
	uint32_t N_solverIters = 0;
	uint32_t N_groups = 0;
	for (const std::vector<LoadProbeRankSample>& probe : probes_)
	{
		for (const LoadProbeRankSample& sample : probe)
		{
			if (sample.valid == 0) { continue; }
			N_solverIters = sample.N_solverIters;
			const uint32_t group = N_groups++;
			for (uint32_t seg = 0; seg != N_LOAD_PROBE_SEGMENTS; seg++)
			{
				const LoadProbeSegmentSample& segment = sample.segments[seg];
				if (segment.N_lanes < SEGMENT_MIN_LANES) { continue; }
				const bool outer = seg < LOAD_PROBE_SEGMENTS_PER_LIST;
				SegmentRow row{};
				row.features = {
					static_cast<double>(segment.N_lanes), static_cast<double>(segment.N_nbrsFF),
					static_cast<double>(segment.N_nbrsFB), static_cast<double>(segment.N_nbrsFR),
					outer ? static_cast<double>(segment.N_lanes) : 0.0 };
				row.weight = 1.0 / static_cast<double>(segment.N_lanes);
				row.group = group;
				if (seg >= LOAD_PROBE_QUERY_SEGMENT_OFFSET)
				{
					row.y = static_cast<double>(segment.queryNs);
					queryRows.push_back(row);
					continue;
				}
				row.y = static_cast<double>(segment.stepNs);
				stepRows.push_back(row);
				if (sample.N_solverIters > 0)
				{
					row.y = static_cast<double>(segment.solverNs) / sample.N_solverIters;
					solverRows.push_back(row);
				}
			}
		}
	}
	// R rows from the ranks with R particles, one per rank sample, without speeds (each would fit its row exactly)
	std::vector<SegmentRow> rigidRows;
	for (const std::vector<LoadProbeRankSample>& probe : probes_)
	{
		for (const LoadProbeRankSample& sample : probe)
		{
			if (sample.valid == 0 || sample.N_ownedR == 0) { continue; }
			SegmentRow row{};
			row.features = {
				static_cast<double>(sample.N_ownedR), static_cast<double>(sample.N_nbrsRF),
				static_cast<double>(sample.N_nbrsRB), static_cast<double>(sample.N_nbrsRR), 0.0 };
			row.weight = 1.0 / static_cast<double>(sample.N_ownedR);
			row.group = static_cast<uint32_t>(rigidRows.size());
			row.y = static_cast<double>(sample.rigidNs);
			rigidRows.push_back(row);
		}
	}
	report.N_segmentRows = stepRows.size();
	report.N_solverIters = N_solverIters;
	if (stepRows.empty()) { return false; }

	SegmentFeatures stepCoef{};
	SegmentFeatures solverCoef{};
	SegmentFeatures queryCoef{};
	uint64_t N_keptStep = 0;
	uint64_t N_keptSolver = 0;
	double relRmsStep = 0.0;
	double relRmsSolver = 0.0;
	double speedSpreadStep = 0.0;
	double speedSpreadSolver = 0.0;
	// the prior weights of the F particles give the cost ratios both segment fits are pulled toward
	const SegmentFeatures priorRatios{
		static_cast<double>(priorWeights_.weightF), static_cast<double>(priorWeights_.weightFF),
		static_cast<double>(priorWeights_.weightFB), static_cast<double>(priorWeights_.weightFR), 0.0 };
	if (!FitSegmentCosts(stepRows, N_groups, priorRatios, stepCoef, N_keptStep, relRmsStep, speedSpreadStep)) { return false; }
	if (!solverRows.empty() &&
		!FitSegmentCosts(solverRows, N_groups, priorRatios, solverCoef, N_keptSolver, relRmsSolver, speedSpreadSolver)) { return false; }
	uint64_t N_keptQuery = 0;
	double relRmsQuery = 0.0;
	double speedSpreadQuery = 0.0;
	if (!queryRows.empty() &&
		!FitSegmentCosts(queryRows, N_groups, priorRatios, queryCoef, N_keptQuery, relRmsQuery, speedSpreadQuery)) { return false; }
	report.queryNsPerFeature = queryCoef;
	SegmentFeatures rigidCoef{};
	const SegmentFeatures priorRatiosR{
		static_cast<double>(priorWeights_.weightR), static_cast<double>(priorWeights_.weightRF),
		static_cast<double>(priorWeights_.weightRB), static_cast<double>(priorWeights_.weightRR), 0.0 };
	uint64_t N_keptRigid = 0;
	double relRmsRigid = 0.0;
	double speedSpreadRigid = 0.0;
	if (!rigidRows.empty() &&
		!FitSegmentCosts(rigidRows, static_cast<uint32_t>(rigidRows.size()), priorRatiosR,
			rigidCoef, N_keptRigid, relRmsRigid, speedSpreadRigid, false)) { return false; }
	for (uint32_t k = 0; k != 4; k++) { report.rigidNsPerFeature[k] = rigidCoef[k]; }
	report.speedSpread = std::max(speedSpreadStep, speedSpreadSolver);
	report.N_segmentRowsKept = N_keptStep;
	report.segmentRelRms = std::max(relRmsStep, relRmsSolver);
	report.stepNsPerFeature = stepCoef;
	report.solverNsPerFeature = solverCoef;

	// global means per owned F particle, for the prior scale of the remainder costs
	double N_F = 0.0, N_FF = 0.0, N_FB = 0.0, N_FR = 0.0;
	const std::vector<LoadProbeRankSample>& latest = probes_.back();
	for (const LoadProbeRankSample& sample : latest)
	{
		N_F += static_cast<double>(sample.N_ownedF);
		N_FF += static_cast<double>(sample.N_nbrsFF);
		N_FB += static_cast<double>(sample.N_nbrsFB);
		N_FR += static_cast<double>(sample.N_nbrsFR);
	}
	if (N_F <= 0.0) { return false; }
	const std::array<double, N_PARTICLE_FEATURES> meanPerF{ 1.0, N_FF / N_F, N_FB / N_F, N_FR / N_F };
	const double stepCostPerF = PredictParticles(stepCoef, meanPerF);
	const double solverCostPerF = PredictParticles(solverCoef, meanPerF) * N_solverIters;
	const double priorUnitsPerF =
		static_cast<double>(priorWeights_.weightF) + static_cast<double>(priorWeights_.weightFF) * meanPerF[1] +
		static_cast<double>(priorWeights_.weightFB) * meanPerF[2] + static_cast<double>(priorWeights_.weightFR) * meanPerF[3];
	const double queryCostPerF = PredictParticles(queryCoef, meanPerF);
	const double nsPerPriorUnit = priorUnitsPerF > 0.0
		? (stepCostPerF * (1.0 + REMAINDER_PRIOR_PER_STEP_COST) + solverCostPerF + queryCostPerF) / priorUnitsPerF
		: 0.0;

	// remainder = kappa * segment step cost of the F particles + beta * B + rho * prior R cost + eta * halo F
	// (the R work outside the timed one, mostly the rigid body solver)
	const std::array<double, 4> prior{
		REMAINDER_PRIOR_PER_STEP_COST,
		static_cast<double>(priorWeights_.weightB) * nsPerPriorUnit,
		REMAINDER_PRIOR_R_SHARE * nsPerPriorUnit,
		REMAINDER_PRIOR_HALO_PER_STEP_COST * stepCostPerF };
	std::array<double, 4> spread{};
	for (uint32_t k = 0; k != 4; k++) { spread[k] = std::max(PRIOR_SPREAD * prior[k], 1e-9); }

	std::array<std::array<double, 4>, 4> xtx{};
	std::array<double, 4> xty{};
	std::vector<std::pair<std::array<double, 4>, double>> rankRows;
	for (const std::vector<LoadProbeRankSample>& probe : probes_)
	{
		for (const LoadProbeRankSample& sample : probe)
		{
			if (sample.valid == 0) { continue; }
			const std::array<double, N_PARTICLE_FEATURES> perRank{
				static_cast<double>(sample.N_ownedF), static_cast<double>(sample.N_nbrsFF),
				static_cast<double>(sample.N_nbrsFB), static_cast<double>(sample.N_nbrsFR) };
			const double priorCostR =
				static_cast<double>(priorWeights_.weightR) * static_cast<double>(sample.N_ownedR) +
				static_cast<double>(priorWeights_.weightRF) * static_cast<double>(sample.N_nbrsRF) +
				static_cast<double>(priorWeights_.weightRB) * static_cast<double>(sample.N_nbrsRB) +
				static_cast<double>(priorWeights_.weightRR) * static_cast<double>(sample.N_nbrsRR);
			const std::array<double, 4> f{
				PredictParticles(stepCoef, perRank), static_cast<double>(sample.N_ownedB), priorCostR, static_cast<double>(sample.N_haloF) };
			rankRows.emplace_back(f, static_cast<double>(sample.remainderNs));
			for (uint32_t i = 0; i != 4; i++)
			{
				for (uint32_t j = 0; j != 4; j++) { xtx[i][j] += f[i] * f[j]; }
				xty[i] += f[i] * static_cast<double>(sample.remainderNs);
			}
		}
	}
	report.N_rankRows = rankRows.size();

	// ridge toward the prior, its strength from the residual noise of the latest solution
	const auto ResidualVariance = [&](const std::array<double, 4>& theta)
	{
		double rss = 0.0;
		for (const auto& [f, y] : rankRows)
		{
			const double r = y - RemainderOf(theta, f);
			rss += r * r;
		}
		return rankRows.empty() ? 0.0 : rss / static_cast<double>(std::max<uint64_t>(rankRows.size(), 5) - 4);
	};
	const auto SolveRidge = [&](const double noiseVariance, std::array<double, 4>& theta)
	{
		std::array<std::array<double, 4>, 4> a = xtx;
		std::array<double, 4> b = xty;
		for (uint32_t k = 0; k != 4; k++)
		{
			const double pull = noiseVariance / (spread[k] * spread[k]);
			a[k][k] += pull;
			b[k] += pull * prior[k];
		}
		if (!SolveLinear<4>(a, b, theta)) { theta = prior; }
		for (uint32_t k = 0; k != 4; k++) { theta[k] = std::max(theta[k], 0.0); }
	};
	std::array<double, 4> theta = prior;
	if (!rankRows.empty())
	{
		for (uint32_t pass = 0; pass != RIDGE_PASSES; pass++)
		{
			SolveRidge(std::max(ResidualVariance(theta), 1.0), theta);
		}
		double rss = 0.0, yy = 0.0;
		for (const auto& [f, y] : rankRows)
		{
			const double r = y - RemainderOf(theta, f);
			rss += r * r;
			yy += y * y;
		}
		report.rankRelRms = yy > 0.0 ? std::sqrt(rss / yy) : 0.0;
	}
	report.remainderPerStepCost = theta[0];
	report.remainderNsPerB = theta[1];
	report.remainderNsPerPriorUnitR = theta[2];
	report.remainderNsPerHaloF = theta[3];

	// per particle cost = segment step cost scaled by the remainder share + solver cost of all iterations + query cost
	const auto ToUnits = [](const double ns) { return static_cast<uint64_t>(std::llround(std::max(ns, 0.0) * LOAD_PROBE_WEIGHT_UNITS_PER_NS)); };
	const double stepScale = 1.0 + theta[0];
	const double iters = static_cast<double>(N_solverIters);
	weights = {};
	weights.weightF = std::max<uint64_t>(ToUnits(stepScale * stepCoef[0] + iters * solverCoef[0] + queryCoef[0]), 1);
	weights.weightFF = ToUnits(stepScale * stepCoef[1] + iters * solverCoef[1] + queryCoef[1]);
	weights.weightFB = ToUnits(stepScale * stepCoef[2] + iters * solverCoef[2] + queryCoef[2]);
	weights.weightFR = ToUnits(stepScale * stepCoef[3] + iters * solverCoef[3] + queryCoef[3]);
	weights.weightB = ToUnits(theta[1]);
	weights.weightR = ToUnits(rigidCoef[0] + theta[2] * static_cast<double>(priorWeights_.weightR));
	weights.weightRF = ToUnits(rigidCoef[1] + theta[2] * static_cast<double>(priorWeights_.weightRF));
	weights.weightRB = ToUnits(rigidCoef[2] + theta[2] * static_cast<double>(priorWeights_.weightRB));
	weights.weightRR = ToUnits(rigidCoef[3] + theta[2] * static_cast<double>(priorWeights_.weightRR));
	return true;
}
