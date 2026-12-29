// rigid_solver.cpp

// external
#include <cmath>
#include <cstdint>
#include <glm/vec3.hpp>
#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <tbb/global_control.h>
#include <utility>
#include <vector>

// internal
#include "source/eval/bench/benchmarks.h"
#include "source/simulation/cpu_simd/backend/cpu_simd_backend.h"
#include "tests/unit/rigid_contact_scene.h"



namespace
{
	// the rigid contact scene without the floor, the upper plate resting far above the lower one
	Sync::UniversalSimState MakeSeparatePlateScene()
	{
		Sync::UniversalSimState state = Tests::MakeRigidContactScene();
		state.ResizeBoundary(0);
		state.rigidBodies.yCM[1] = 3.0f;
		state.rigidBodies.yVel[1] = 0.0f;
		return state;
	}

	class RigidSolverTests : public testing::Test
	{
	protected:
		void SetUp() override
		{
			params_.timeStep = 0.001f;
			params_.particleSizeF = 0.5f;
			params_.particleSizeB = 0.5f;
			params_.particleSizeInvF = 2.0f;
			params_.particleSizeInvB = 2.0f;
			params_.kernelRadius = 1.0f;
			params_.kernelRadiusSqu = 1.0f;
			params_.massF = 125.0f;
			params_.massB = 125.0f;
			params_.expctdAvgNbrCountHardMax_FF = 0;
			params_.expctdAvgNbrCountHardMax_FB = 0;
			params_.statGroupsEnabled.fill(true);
			benchmarks_ = std::make_unique<Bench::BenchmarksTracker>(params_);
		}

		std::unique_ptr<Sim::SimBackend_CPU_SIMD> MakeBackend(Sync::UniversalSimState state)
		{
			auto backend = std::make_unique<Sim::SimBackend_CPU_SIMD>(*benchmarks_);
			backend->SetSimDomainBounds(glm::vec3{ -4.0f }, glm::vec3{ 4.0f });
			backend->PullFromUniversalSimState(state, params_);
			return backend;
		}

		// runs full steps, then returns the body state
		Sync::RigidBodies Run(Sim::SimBackend_CPU_SIMD& backend, const uint32_t N_steps)
		{
			for (uint32_t step = 0; step < N_steps; step++) { backend.ExecuteFullSimStep(params_, 1); }
			Sync::RigidBodies bodies;
			backend.CopyRigidBodyStateTo(bodies);
			return bodies;
		}

		// velocity change of a free body under gravity alone
		float FreeFallVel(const uint32_t N_steps) const
		{
			return params_.gravity.y * params_.timeStep * static_cast<float>(N_steps);
		}

		Sim::SimParams params_;
		std::unique_ptr<Bench::BenchmarksTracker> benchmarks_;
	};

	// unlimited thrust reaches the target velocity within one step, leaving the other axes to gravity
	TEST_F(RigidSolverTests, DrivesVelocityToThrustTargetInOneStep)
	{
		auto state = MakeSeparatePlateScene();
		state.rigidBodies.thrustAxis[0] = 1;
		state.rigidBodies.targetVel[0] = 2.0f;
		auto backend = MakeBackend(std::move(state));

		constexpr uint32_t N_steps = 3;
		const Sync::RigidBodies bodies = Run(*backend, N_steps);
		const float dt = params_.timeStep;
		EXPECT_NEAR(bodies.xVel[0], 2.0f, 1e-5f);
		EXPECT_NEAR(bodies.xCM[0], 2.0f * dt * N_steps, 1e-6f);
		EXPECT_NEAR(bodies.zVel[0], 0.0f, 1e-6f);

		// the body without thrust falls freely next to it
		EXPECT_EQ(bodies.xVel[1], 0.0f);
		for (uint32_t bodyIdx = 0; bodyIdx < 2; bodyIdx++)
		{
			SCOPED_TRACE(bodyIdx);
			EXPECT_NEAR(bodies.yVel[bodyIdx], FreeFallVel(N_steps), 1e-5f);
			EXPECT_NEAR(bodies.zOmega[bodyIdx], 0.0f, 1e-6f);
		}
	}

	// capped thrust changes the velocity by the max acceleration per step in either direction, then holds the target
	TEST_F(RigidSolverTests, LimitsThrustToMaxAcceleration)
	{
		auto state = MakeSeparatePlateScene();
		state.rigidBodies.thrustAxis[0] = 1;
		state.rigidBodies.targetVel[0] = 0.2f;
		state.rigidBodies.maxThrustAccel[0] = 50.0f;
		state.rigidBodies.thrustAxis[1] = 3;
		state.rigidBodies.zVel[1] = 1.0f;
		state.rigidBodies.targetVel[1] = 0.0f;
		state.rigidBodies.maxThrustAccel[1] = 100.0f;
		auto backend = MakeBackend(std::move(state));
		const float dt = params_.timeStep;

		Sync::RigidBodies bodies = Run(*backend, 2);
		EXPECT_NEAR(bodies.xVel[0], 0.1f, 1e-5f);
		EXPECT_NEAR(bodies.zVel[1], 0.8f, 1e-5f);

		bodies = Run(*backend, 10);
		EXPECT_NEAR(bodies.xVel[0], 0.2f, 1e-5f);
		EXPECT_NEAR(bodies.zVel[1], 0.0f, 1e-5f);
		EXPECT_NEAR(bodies.xCM[0], dt * (0.05f + 0.1f + 0.15f + 9.0f * 0.2f), 1e-5f);
		EXPECT_NEAR(bodies.zCM[1], dt * 4.5f, 1e-5f);
		for (uint32_t bodyIdx = 0; bodyIdx < 2; bodyIdx++)
		{
			SCOPED_TRACE(bodyIdx);
			EXPECT_NEAR(bodies.yVel[bodyIdx], FreeFallVel(12), 1e-5f);
		}
	}

	// contact forces between movable plates cancel in pairs, so only gravity changes the summed momentum
	TEST_F(RigidSolverTests, KeepsLinearMomentumInRigidContacts)
	{
		constexpr uint32_t N_steps = 5;
		static constexpr float mass[2] = { 2.0f, 4.0f };
		const auto run = [this](const float frictionCoeff)
		{
			auto state = Tests::MakeRigidContactScene();
			state.ResizeBoundary(0);
			state.rigidBodies.mass[1] = mass[1];
			state.rigidBodies.massInv[1] = 1.0f / mass[1];
			state.rigidBodies.xVel[0] = 1.0f;
			params_.rigidContactFriction = frictionCoeff;
			return Run(*MakeBackend(std::move(state)), N_steps);
		};

		const Sync::RigidBodies frictionless = run(0.0f);
		const Sync::RigidBodies friction = run(0.5f);
		for (const Sync::RigidBodies* bodies : { &frictionless, &friction })
		{
			SCOPED_TRACE(bodies == &frictionless ? "frictionless" : "friction");
			const auto momentum = [](const std::vector<float>& vel) { return mass[0] * vel[0] + mass[1] * vel[1]; };
			EXPECT_NEAR(momentum(bodies->xVel), mass[0], 1e-4f);
			EXPECT_NEAR(momentum(bodies->yVel), -mass[1] + (mass[0] + mass[1]) * FreeFallVel(N_steps), 1e-4f);
			EXPECT_NEAR(momentum(bodies->zVel), 0.0f, 1e-4f);

			// the contact pushes the plates apart
			EXPECT_LT(bodies->yVel[0], FreeFallVel(N_steps) - 0.1f);
			EXPECT_GT(bodies->yVel[1], -1.0f + FreeFallVel(N_steps) + 0.1f);
		}

		// friction drags the upper plate along, the lower one stays the faster one
		EXPECT_GT(friction.xVel[1], frictionless.xVel[1] + 0.02f);
		EXPECT_GT(friction.xVel[0], friction.xVel[1]);
	}

	// a kinematic plate keeps its motion under a plate landing on it, which it still pushes back
	TEST_F(RigidSolverTests, KinematicBodyIgnoresContactLoads)
	{
		constexpr uint32_t N_steps = 5;
		auto state = Tests::MakeRigidContactScene();
		state.ResizeBoundary(0);
		state.rigidBodies.massInv[0] = 0.0f;
		state.rigidBodies.xVel[0] = 0.5f;
		auto backend = MakeBackend(std::move(state));

		const Sync::RigidBodies bodies = Run(*backend, N_steps);
		EXPECT_EQ(bodies.xVel[0], 0.5f);
		EXPECT_EQ(bodies.yVel[0], 0.0f);
		EXPECT_EQ(bodies.zVel[0], 0.0f);
		EXPECT_EQ(bodies.yCM[0], 0.5f);
		EXPECT_EQ(bodies.xOmega[0], 0.0f);
		EXPECT_EQ(bodies.yOmega[0], 0.0f);
		EXPECT_EQ(bodies.zOmega[0], 0.0f);
		EXPECT_EQ(bodies.a00[0], 1.0f);
		EXPECT_EQ(bodies.a11[0], 1.0f);
		EXPECT_GT(bodies.yVel[1], -1.0f + FreeFallVel(N_steps) + 0.1f);
	}

	// a kinematic target velocity eases in from rest, peaks halfway through the stop time, then eases back to rest
	TEST_F(RigidSolverTests, KinematicTargetVelocityEasesInAndOut)
	{
		auto state = MakeSeparatePlateScene();
		state.rigidBodies.massInv[0] = 0.0f;
		state.rigidBodies.thrustAxis[0] = 1;
		state.rigidBodies.targetVel[0] = 2.0f;
		state.rigidBodies.stopTimeLeft[0] = 0.02f;
		const float xStart = state.rigidBodies.xCM[0];
		auto backend = MakeBackend(std::move(state));

		Sync::RigidBodies bodies = Run(*backend, 10);
		EXPECT_NEAR(bodies.xVel[0], 2.0f, 1e-4f);

		bodies = Run(*backend, 10);
		EXPECT_NEAR(bodies.xVel[0], 0.0f, 1e-5f);
		EXPECT_NEAR(bodies.xCM[0] - xStart, 0.5f * 2.0f * 0.02f, 1e-5f);
		EXPECT_EQ(bodies.yVel[0], 0.0f);
		EXPECT_EQ(bodies.zVel[0], 0.0f);

		bodies = Run(*backend, 5);
		EXPECT_NEAR(bodies.xVel[0], 0.0f, 1e-6f);
		EXPECT_NEAR(bodies.xCM[0] - xStart, 0.5f * 2.0f * 0.02f, 1e-5f);
	}

	// a plate placed at its resting height on the floor stays there without drifting or turning
	TEST_F(RigidSolverTests, RestsOnBoundaryFloor)
	{
		constexpr float restHeight = 0.547f;
		auto state = Tests::MakeRigidContactScene();
		state.rigidBodies.yCM[0] = restHeight;
		state.rigidBodies.yCM[1] = 3.0f;
		state.rigidBodies.yVel[1] = 0.0f;
		auto backend = MakeBackend(std::move(state));

		for (uint32_t sample = 0; sample < 3; sample++)
		{
			SCOPED_TRACE(sample);
			const Sync::RigidBodies bodies = Run(*backend, 40);
			EXPECT_NEAR(bodies.yCM[0], restHeight, 0.01f);
			EXPECT_NEAR(bodies.xVel[0], 0.0f, 1e-3f);
			EXPECT_NEAR(bodies.zVel[0], 0.0f, 1e-3f);
			EXPECT_NEAR(bodies.xOmega[0], 0.0f, 1e-3f);
			EXPECT_NEAR(bodies.yOmega[0], 0.0f, 1e-3f);
			EXPECT_NEAR(bodies.zOmega[0], 0.0f, 1e-3f);
		}
	}

	// a plate sliding at its resting height keeps its speed without friction, with friction every landing slows it down,
	// by the Coulomb deceleration on average
	TEST_F(RigidSolverTests, SlowsSlidingPlateByFriction)
	{
		constexpr uint32_t N_samples = 3;
		constexpr uint32_t N_stepsPerSample = 40;
		constexpr float restHeight = 0.547f;
		constexpr float friction = 0.5f;
		struct Samples { float xVel[N_samples]; float yCM[N_samples]; };
		const auto run = [this](const float frictionCoeff)
		{
			auto state = Tests::MakeRigidContactScene();
			state.rigidBodies.yCM[0] = restHeight;
			state.rigidBodies.xVel[0] = 1.0f;
			state.rigidBodies.yCM[1] = 3.0f;
			state.rigidBodies.yVel[1] = 0.0f;
			params_.rigidContactFriction = frictionCoeff;
			auto backend = MakeBackend(std::move(state));
			Samples samples{};
			for (uint32_t sample = 0; sample < N_samples; sample++)
			{
				const Sync::RigidBodies bodies = Run(*backend, N_stepsPerSample);
				samples.xVel[sample] = bodies.xVel[0];
				samples.yCM[sample] = bodies.yCM[0];
			}
			return samples;
		};

		const Samples frictionless = run(0.0f);
		const Samples withFriction = run(friction);

		float xVelPrev = 1.0f;
		for (uint32_t sample = 0; sample < N_samples; sample++)
		{
			SCOPED_TRACE(sample);
			EXPECT_GT(frictionless.xVel[sample], 0.98f);
			EXPECT_NEAR(withFriction.yCM[sample], restHeight, 0.01f);
			EXPECT_LT(withFriction.xVel[sample], xVelPrev - 0.05f);
			xVelPrev = withFriction.xVel[sample];
		}

		// the speed lost over all landings matches the Coulomb deceleration
		const float coulombLoss = friction * -params_.gravity.y * params_.timeStep * static_cast<float>(N_samples * N_stepsPerSample);
		EXPECT_NEAR(1.0f - withFriction.xVel[N_samples - 1], coulombLoss, 0.4f * coulombLoss);
	}

	// without fluid, interlinked coupling with fixed iterations solves the contacts like sequential coupling
	// with as many contact iterations, ignoring the contact error (one thread keeps the sums in the same order)
	TEST_F(RigidSolverTests, MatchesSequentialContactsWithInterlinkedFixedIters)
	{
		const tbb::global_control oneThread(tbb::global_control::max_allowed_parallelism, 1);
		constexpr uint32_t N_steps = 20;
		static constexpr uint32_t N_iters = 4;
		params_.rigidContactDensityDevTarget = 1e-12f;
		params_.rigidContactMaxSolverIters = N_iters;
		params_.solverTerminationCond = Base::SolverTerminationCond::FixedIters;
		params_.fixedIters = N_iters + 1;
		params_.minSolverIters = 1;
		params_.maxSolverIters = 50;
		const auto run = [this](const Base::RigidCouplingMode mode)
		{
			params_.rigidCouplingMode = mode;
			auto state = Tests::MakeRigidContactScene();
			state.rigidBodies.yCM[0] = 0.547f;
			state.rigidBodies.xVel[0] = 1.0f;
			state.rigidBodies.yCM[1] = 3.0f;
			state.rigidBodies.yVel[1] = 0.0f;
			auto backend = MakeBackend(std::move(state));
			const Sync::RigidBodies bodies = Run(*backend, N_steps);
			EXPECT_EQ(backend->GetRigidContactReport().N_solverIters, N_iters);
			return bodies;
		};

		const Sync::RigidBodies sequential = run(Base::RigidCouplingMode::Sequential);
		const Sync::RigidBodies interlinked = run(Base::RigidCouplingMode::Interlinked);
		EXPECT_LT(sequential.xVel[0], 0.99f);
		EXPECT_EQ(interlinked.xCM, sequential.xCM);
		EXPECT_EQ(interlinked.yCM, sequential.yCM);
		EXPECT_EQ(interlinked.zCM, sequential.zCM);
		EXPECT_EQ(interlinked.xVel, sequential.xVel);
		EXPECT_EQ(interlinked.yVel, sequential.yVel);
		EXPECT_EQ(interlinked.zVel, sequential.zVel);
		EXPECT_EQ(interlinked.xOmega, sequential.xOmega);
		EXPECT_EQ(interlinked.yOmega, sequential.yOmega);
		EXPECT_EQ(interlinked.zOmega, sequential.zOmega);
	}

	// interlinked coupling also waits for the rigid contacts within the fluid iteration limits,
	// the contact iteration limit only applies to sequential coupling
	TEST_F(RigidSolverTests, StopsInterlinkedCouplingWithRigidContacts)
	{
		params_.rigidCouplingMode = Base::RigidCouplingMode::Interlinked;
		params_.solverTerminationCond = Base::SolverTerminationCond::RelDensityError_Abs;
		params_.minSolverIters = 2;
		params_.maxSolverIters = 6;
		params_.rigidContactMaxSolverIters = 3;
		const auto run = [this](const float contactTarget)
		{
			params_.rigidContactDensityDevTarget = contactTarget;
			auto backend = MakeBackend(Tests::MakeRigidContactScene());
			(void)Run(*backend, 1);
			return backend->GetRigidContactReport();
		};

		const CPU::RigidContactReport unreachable = run(1e-12f);
		EXPECT_EQ(unreachable.N_solverIters, 5u);
		EXPECT_FALSE(unreachable.converged);

		const CPU::RigidContactReport reached = run(1e3f);
		EXPECT_EQ(reached.N_solverIters, 1u);
		EXPECT_TRUE(reached.converged);
	}

	// the fluid pressure pushes the plate as hard as the plate pushes the fluid back, with either coupling
	TEST_F(RigidSolverTests, KeepsLinearMomentumBetweenFluidAndPlate)
	{
		constexpr uint32_t N_steps = 5;
		params_.gravity = glm::vec3{ 0.0f };
		params_.viscosityF = 0.0f;
		params_.viscosityB = 0.0f;
		for (const auto mode : { Base::RigidCouplingMode::Sequential, Base::RigidCouplingMode::Interlinked })
		{
			SCOPED_TRACE(Base::ToCString(mode));
			params_.rigidCouplingMode = mode;
			const Sync::UniversalSimState scene = Tests::MakeRigidFluidScene();
			auto backend = MakeBackend(scene);
			const Sync::RigidBodies bodies = Run(*backend, N_steps);
			const auto fluid = backend->GetFluidParticleView();
			const auto momentum = [&](const std::span<const float> velF, const std::vector<float>& velRB)
			{
				double sum = 0.0;
				for (const float vel : velF) { sum += params_.massF * vel; }
				for (uint32_t bodyIdx = 0; bodyIdx < 2; bodyIdx++) { sum += scene.rigidBodies.mass[bodyIdx] * velRB[bodyIdx]; }
				return sum;
			};
			ASSERT_EQ(fluid.yVel.size(), 9u);

			const double startMomentumY = -9.0 * params_.massF;
			EXPECT_NEAR(momentum(fluid.xVel, bodies.xVel), 0.0, 1e-4 * -startMomentumY);
			EXPECT_NEAR(momentum(fluid.yVel, bodies.yVel), startMomentumY, 1e-4 * -startMomentumY);
			EXPECT_NEAR(momentum(fluid.zVel, bodies.zVel), 0.0, 1e-4 * -startMomentumY);
			EXPECT_LT(bodies.yVel[0], -1e-3f);
		}
	}
}
