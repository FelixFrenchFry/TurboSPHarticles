// rigid_contact_scene.h
#pragma once

// external
#include <cstdint>

// internal
#include "source/simulation/sync/state_sim.h"



namespace Tests
{
	// two stacked 3x3 rigid plates above a boundary floor, the upper one moving down, all of them overlapping
	inline Sync::UniversalSimState MakeRigidContactScene()
	{
		Sync::UniversalSimState state;
		state.ResizeBoundary(25);
		for (uint32_t i = 0; i < 25; i++)
		{
			state.particlesB.id[i] = 900 + i;
			state.particlesB.xPos[i] = 0.5f * static_cast<float>(i % 5) - 1.0f;
			state.particlesB.zPos[i] = 0.5f * static_cast<float>(i / 5) - 1.0f;
			state.particlesB.volB[i] = 0.5f;
			state.particlesB.psiB[i] = 1000.0f;
		}

		state.ResizeRigidBodies(2);
		state.ResizeRigid(18);
		for (uint32_t i = 0; i < 18; i++)
		{
			const uint32_t bodyIdx = i / 9;
			state.particlesR.id[i] = 500 + i;
			state.particlesR.bodyId[i] = bodyIdx;
			state.particlesR.xPosRel[i] = 0.5f * static_cast<float>(i % 3) - 0.5f;
			state.particlesR.zPosRel[i] = 0.5f * static_cast<float>((i % 9) / 3) - 0.5f;
			state.particlesR.volR[i] = 0.5f;
			state.particlesR.psiR[i] = 1000.0f;
			state.rigidBodies.rigidParticleCount[bodyIdx]++;
		}
		for (uint32_t bodyIdx = 0; bodyIdx < 2; bodyIdx++)
		{
			state.rigidBodies.id[bodyIdx] = bodyIdx;
			state.rigidBodies.mass[bodyIdx] = 2.0f;
			state.rigidBodies.massInv[bodyIdx] = 0.5f;
			state.rigidBodies.iBodyInv00[bodyIdx] = 1.0f;
			state.rigidBodies.iBodyInv11[bodyIdx] = 2.0f;
			state.rigidBodies.iBodyInv22[bodyIdx] = 4.0f;
		}
		state.rigidBodies.yCM = { 0.5f, 1.0f };
		state.rigidBodies.xCM[1] = 0.25f;
		state.rigidBodies.yVel[1] = -1.0f;
		return state;
	}

	// a fluid layer falling onto the heavy lower plate of the rigid contact scene, without the floor or the upper plate
	inline Sync::UniversalSimState MakeRigidFluidScene()
	{
		Sync::UniversalSimState state = MakeRigidContactScene();
		state.ResizeBoundary(0);
		state.rigidBodies.mass[0] = 1000.0f;
		state.rigidBodies.massInv[0] = 0.001f;
		state.rigidBodies.iBodyInv00[0] = 0.001f;
		state.rigidBodies.iBodyInv11[0] = 0.002f;
		state.rigidBodies.iBodyInv22[0] = 0.004f;
		state.rigidBodies.yCM[1] = -3.0f;
		state.rigidBodies.yVel[1] = 0.0f;

		state.ResizeFluid(9);
		for (uint32_t i = 0; i < 9; i++)
		{
			state.particlesF.id[i] = 100 + i;
			state.particlesF.xPos[i] = 0.5f * static_cast<float>(i % 3) - 0.5f;
			state.particlesF.yPos[i] = 0.7f;
			state.particlesF.zPos[i] = 0.5f * static_cast<float>(i / 3) - 0.5f;
			state.particlesF.yVel[i] = -1.0f;
		}
		return state;
	}
}
