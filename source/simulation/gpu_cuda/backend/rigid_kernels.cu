// rigid_kernels.cu

// external
#include <cuda_runtime.h>
#include <cmath>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform_scan.h>

// internal
#include "common.cuh"
#include "rigid_kernels.cuh"
#include "source/simulation/gpu_cuda/gpu_utils.h"



namespace GPU
{
	static constexpr float RigidOrthonormalEps = 1e-12f;

	__device__ __forceinline__
	float Dot3(
		const float ax, const float ay, const float az,
		const float bx, const float by, const float bz)
	{
		return fmaf(ax, bx, fmaf(ay, by, az * bz));
	}

	__device__ __forceinline__
	bool Normalize3(float& x, float& y, float& z)
	{
		const float lenSqu = Dot3(x, y, z, x, y, z);
		if (lenSqu <= RigidOrthonormalEps) { return false; }

		const float lenInv = rsqrtf(lenSqu);
		x *= lenInv;
		y *= lenInv;
		z *= lenInv;

		return true;
	}

	__device__ __forceinline__
	void ReOrthonormalizeBody(
		const uint32_t bodyIdx,
		float* __restrict__ a00RB, float* __restrict__ a01RB, float* __restrict__ a02RB,
		float* __restrict__ a10RB, float* __restrict__ a11RB, float* __restrict__ a12RB,
		float* __restrict__ a20RB, float* __restrict__ a21RB, float* __restrict__ a22RB)
	{
		// use Gram-Schmidt algo on orientation columns
		float b1x = a00RB[bodyIdx];
		float b1y = a10RB[bodyIdx];
		float b1z = a20RB[bodyIdx];
		if (!Normalize3(b1x, b1y, b1z))
		{
			a00RB[bodyIdx] = 1.0f; a01RB[bodyIdx] = 0.0f; a02RB[bodyIdx] = 0.0f;
			a10RB[bodyIdx] = 0.0f; a11RB[bodyIdx] = 1.0f; a12RB[bodyIdx] = 0.0f;
			a20RB[bodyIdx] = 0.0f; a21RB[bodyIdx] = 0.0f; a22RB[bodyIdx] = 1.0f;
			return;
		}

		float b2x = a01RB[bodyIdx];
		float b2y = a11RB[bodyIdx];
		float b2z = a21RB[bodyIdx];
		const float b1DotA2 = Dot3(b1x, b1y, b1z, b2x, b2y, b2z);
		b2x -= b1DotA2 * b1x;
		b2y -= b1DotA2 * b1y;
		b2z -= b1DotA2 * b1z;
		if (!Normalize3(b2x, b2y, b2z))
		{
			a00RB[bodyIdx] = 1.0f; a01RB[bodyIdx] = 0.0f; a02RB[bodyIdx] = 0.0f;
			a10RB[bodyIdx] = 0.0f; a11RB[bodyIdx] = 1.0f; a12RB[bodyIdx] = 0.0f;
			a20RB[bodyIdx] = 0.0f; a21RB[bodyIdx] = 0.0f; a22RB[bodyIdx] = 1.0f;
			return;
		}

		float b3x = a02RB[bodyIdx];
		float b3y = a12RB[bodyIdx];
		float b3z = a22RB[bodyIdx];
		const float b1DotA3 = Dot3(b1x, b1y, b1z, b3x, b3y, b3z);
		const float b2DotA3 = Dot3(b2x, b2y, b2z, b3x, b3y, b3z);
		b3x -= b1DotA3 * b1x + b2DotA3 * b2x;
		b3y -= b1DotA3 * b1y + b2DotA3 * b2y;
		b3z -= b1DotA3 * b1z + b2DotA3 * b2z;
		if (!Normalize3(b3x, b3y, b3z))
		{
			a00RB[bodyIdx] = 1.0f; a01RB[bodyIdx] = 0.0f; a02RB[bodyIdx] = 0.0f;
			a10RB[bodyIdx] = 0.0f; a11RB[bodyIdx] = 1.0f; a12RB[bodyIdx] = 0.0f;
			a20RB[bodyIdx] = 0.0f; a21RB[bodyIdx] = 0.0f; a22RB[bodyIdx] = 1.0f;
			return;
		}

		a00RB[bodyIdx] = b1x; a01RB[bodyIdx] = b2x; a02RB[bodyIdx] = b3x;
		a10RB[bodyIdx] = b1y; a11RB[bodyIdx] = b2y; a12RB[bodyIdx] = b3y;
		a20RB[bodyIdx] = b1z; a21RB[bodyIdx] = b2z; a22RB[bodyIdx] = b3z;
	}

	__device__ __forceinline__
	void ComputeWorldInertiaInv(
		const uint32_t bodyIdx,
		const float* __restrict__ a00RB, const float* __restrict__ a01RB, const float* __restrict__ a02RB,
		const float* __restrict__ a10RB, const float* __restrict__ a11RB, const float* __restrict__ a12RB,
		const float* __restrict__ a20RB, const float* __restrict__ a21RB, const float* __restrict__ a22RB,
		const float* __restrict__ iBodyInv00RB, const float* __restrict__ iBodyInv01RB, const float* __restrict__ iBodyInv02RB,
		const float* __restrict__ iBodyInv10RB, const float* __restrict__ iBodyInv11RB, const float* __restrict__ iBodyInv12RB,
		const float* __restrict__ iBodyInv20RB, const float* __restrict__ iBodyInv21RB, const float* __restrict__ iBodyInv22RB,
		float& i00, float& i01, float& i02,
		float& i10, float& i11, float& i12,
		float& i20, float& i21, float& i22)
	{
		const float a00 = a00RB[bodyIdx], a01 = a01RB[bodyIdx], a02 = a02RB[bodyIdx];
		const float a10 = a10RB[bodyIdx], a11 = a11RB[bodyIdx], a12 = a12RB[bodyIdx];
		const float a20 = a20RB[bodyIdx], a21 = a21RB[bodyIdx], a22 = a22RB[bodyIdx];

		const float b00 = iBodyInv00RB[bodyIdx], b01 = iBodyInv01RB[bodyIdx], b02 = iBodyInv02RB[bodyIdx];
		const float b10 = iBodyInv10RB[bodyIdx], b11 = iBodyInv11RB[bodyIdx], b12 = iBodyInv12RB[bodyIdx];
		const float b20 = iBodyInv20RB[bodyIdx], b21 = iBodyInv21RB[bodyIdx], b22 = iBodyInv22RB[bodyIdx];

		const float t00 = a00 * b00 + a01 * b10 + a02 * b20;
		const float t01 = a00 * b01 + a01 * b11 + a02 * b21;
		const float t02 = a00 * b02 + a01 * b12 + a02 * b22;
		const float t10 = a10 * b00 + a11 * b10 + a12 * b20;
		const float t11 = a10 * b01 + a11 * b11 + a12 * b21;
		const float t12 = a10 * b02 + a11 * b12 + a12 * b22;
		const float t20 = a20 * b00 + a21 * b10 + a22 * b20;
		const float t21 = a20 * b01 + a21 * b11 + a22 * b21;
		const float t22 = a20 * b02 + a21 * b12 + a22 * b22;

		i00 = t00 * a00 + t01 * a01 + t02 * a02;
		i01 = t00 * a10 + t01 * a11 + t02 * a12;
		i02 = t00 * a20 + t01 * a21 + t02 * a22;
		i10 = t10 * a00 + t11 * a01 + t12 * a02;
		i11 = t10 * a10 + t11 * a11 + t12 * a12;
		i12 = t10 * a20 + t11 * a21 + t12 * a22;
		i20 = t20 * a00 + t21 * a01 + t22 * a02;
		i21 = t20 * a10 + t21 * a11 + t22 * a12;
		i22 = t20 * a20 + t21 * a21 + t22 * a22;
	}

	__device__ __forceinline__
	void KernelGradient_CubicSpline(
		const float dx, const float dy, const float dz,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		float& gx, float& gy, float& gz)
	{
		const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
		if (distSqu >= kernelRadiusSqu)
		{
			gx = 0.0f;
			gy = 0.0f;
			gz = 0.0f;
			return;
		}

		const float dist = sqrtf(distSqu);
		const float distNorm = dist * particleSizeInvF;
		float commonFac = 0.0f;
		if (distNorm < 1.0f)
		{
			// factor q * (9q - 12) and cancel q / dist to avoid cancellation near zero
			commonFac = cubicSplineAlpha * particleSizeInvF * particleSizeInvF
				* fmaf(9.0f, distNorm, -12.0f);
		}
		else
		{
			// only the (2 - q) piece contributes for q >= 1
			const float t2 = fmaxf(2.0f - distNorm, 0.0f);
			commonFac = cubicSplineAlpha
				* (-3.0f * t2 * t2)
				* (particleSizeInvF / dist);
		}

		gx = commonFac * dx;
		gy = commonFac * dy;
		gz = commonFac * dz;
	}

	template<class Function>
	__device__ __forceinline__
	void ForEachContactNeighbor(const bool boundary, const uint32_t i,
		const RigidBoundaryContactNeighbors& contactNeighbors,
		const Function& function)
	{
		if (boundary)
		{
			// BR contact neighbors
			const uint64_t begin = contactNeighbors.offsetsBR[i];
			const uint64_t end = contactNeighbors.offsetsBR[i + 1];
			for (uint64_t k = begin; k < end; k++) { function(contactNeighbors.indicesBR[k], false); }
			return;
		}

		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = i % N_SELL_WIDTH;
		const uint64_t baseRR = contactNeighbors.nbrChunkOffsetsRR[chunk];
		const uint32_t baseIdxRR = contactNeighbors.nbrChunkBaseIdxRR[chunk];
		const uint8_t formatRR = contactNeighbors.nbrChunkFormatRR[chunk];
		// RR chunks never split, their second base index sits 0x8000 above the first
		const uint32_t baseIdx2RR = baseIdxRR + 0x8000u;
		const uint32_t countRR = static_cast<uint32_t>(contactNeighbors.nbrCountRR[i]);

		// RR contact neighbors
		ComputeForEachNeighbor_SELL32(
			baseRR, baseIdxRR, baseIdx2RR, formatRR, lane, countRR,
			contactNeighbors.nbrListDelta16RR, contactNeighbors.nbrListAbs32RR,
			[&](const uint32_t j) { function(j, false); });

		// RB contact neighbors
		const uint64_t beginRB = contactNeighbors.offsetsRB[i];
		const uint32_t N_nbrsRB = contactNeighbors.nbrCountRB[i];
		for (uint32_t k = 0; k < N_nbrsRB; k++) { function(contactNeighbors.indicesRB[beginRB + k], true); }
	}

	__device__ __forceinline__
	float ContactKernel(const float dx, const float dy, const float dz,
		const float particleSizeInvF, const float kernelRadiusSqu, const float cubicSplineAlpha,
		float& xkg, float& ykg, float& zkg)
	{
		const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
		if (distSqu >= kernelRadiusSqu) { return 0.0f; }
		const float q = sqrtf(distSqu) * particleSizeInvF;
		const float t1 = fmaxf(1.0f - q, 0.0f);
		const float t2 = fmaxf(2.0f - q, 0.0f);
		KernelGradient_CubicSpline(dx, dy, dz, particleSizeInvF,
			kernelRadiusSqu, cubicSplineAlpha, xkg, ykg, zkg);
		return cubicSplineAlpha * (t2 * t2 * t2 - 4.0f * t1 * t1 * t1);
	}

	static constexpr uint32_t N_MAX_CONTACT_BODIES = 16u;

	struct BodyGradient
	{
		uint32_t bodyIdx;
		float x, y, z;
		float tx, ty, tz;
	};

	// (returns false if the particle touches more bodies than the gradients hold)
	__device__ __forceinline__
	bool AddBodyGradient(BodyGradient* gradients, uint32_t& N_gradients, const uint32_t bodyIdx,
		const float x, const float y, const float z, const float rx, const float ry, const float rz)
	{
		uint32_t k = 0;
		while (k < N_gradients && gradients[k].bodyIdx != bodyIdx) { k++; }
		if (k == N_gradients)
		{
			if (N_gradients == N_MAX_CONTACT_BODIES) { return false; }
			gradients[k] = { bodyIdx, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
			N_gradients++;
		}
		BodyGradient& gradient = gradients[k];
		gradient.x += x; gradient.y += y; gradient.z += z;
		gradient.tx += ry * z - rz * y;
		gradient.ty += rz * x - rx * z;
		gradient.tz += rx * y - ry * x;
		return true;
	}

	// ------------------------------------------------------------------------------------------------
	// --- [ kernels launched by host ] ---------------------------------------------------------------
	// ------------------------------------------------------------------------------------------------

	__global__
	void K_UpdateRigidParticles(
		const uint32_t* __restrict__ bodyIdR,
		const float* __restrict__ xPosRelR,
		const float* __restrict__ yPosRelR,
		const float* __restrict__ zPosRelR,
		const float* __restrict__ xCMRB,
		const float* __restrict__ yCMRB,
		const float* __restrict__ zCMRB,
		const float* __restrict__ xVelRB,
		const float* __restrict__ yVelRB,
		const float* __restrict__ zVelRB,
		const float* __restrict__ xOmegaRB,
		const float* __restrict__ yOmegaRB,
		const float* __restrict__ zOmegaRB,
		const float* __restrict__ a00RB, const float* __restrict__ a01RB, const float* __restrict__ a02RB,
		const float* __restrict__ a10RB, const float* __restrict__ a11RB, const float* __restrict__ a12RB,
		const float* __restrict__ a20RB, const float* __restrict__ a21RB, const float* __restrict__ a22RB,
		const bool predicted,
		const uint32_t N_R, const uint32_t N_RB,
		// destinations
		float* __restrict__ xPosR,
		float* __restrict__ yPosR,
		float* __restrict__ zPosR,
		float* __restrict__ xVelR,
		float* __restrict__ yVelR,
		float* __restrict__ zVelR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		const uint32_t bodyIdx = bodyIdR[i];
		if (bodyIdx >= N_RB) { return; }

		const float lx = xPosRelR[i];
		const float ly = yPosRelR[i];
		const float lz = zPosRelR[i];
		const float rx = fmaf(a00RB[bodyIdx], lx, fmaf(a01RB[bodyIdx], ly, a02RB[bodyIdx] * lz));
		const float ry = fmaf(a10RB[bodyIdx], lx, fmaf(a11RB[bodyIdx], ly, a12RB[bodyIdx] * lz));
		const float rz = fmaf(a20RB[bodyIdx], lx, fmaf(a21RB[bodyIdx], ly, a22RB[bodyIdx] * lz));

		if (!predicted)
		{
			xPosR[i] = xCMRB[bodyIdx] + rx;
			yPosR[i] = yCMRB[bodyIdx] + ry;
			zPosR[i] = zCMRB[bodyIdx] + rz;
		}

		const float wx = xOmegaRB[bodyIdx];
		const float wy = yOmegaRB[bodyIdx];
		const float wz = zOmegaRB[bodyIdx];
		xVelR[i] = xVelRB[bodyIdx] + wy * rz - wz * ry;
		yVelR[i] = yVelRB[bodyIdx] + wz * rx - wx * rz;
		zVelR[i] = zVelRB[bodyIdx] + wx * ry - wy * rx;
	}

	__global__
	void K_ClearRigidForcesAndAddGravity(
		const float* __restrict__ massRB,
		const float* __restrict__ massInvRB,
		const float xGravity, const float yGravity, const float zGravity,
		const float* __restrict__ xVelRB,
		const float* __restrict__ yVelRB,
		const float* __restrict__ zVelRB,
		const uint32_t* __restrict__ thrustAxisRB, const float* __restrict__ targetVelRB, const float* __restrict__ maxThrustAccelRB,
		const bool addThrust, const float timeStep,
		const uint32_t N_RB,
		// destinations
		float* __restrict__ xForceRB,
		float* __restrict__ yForceRB,
		float* __restrict__ zForceRB,
		float* __restrict__ xTorqueRB,
		float* __restrict__ yTorqueRB,
		float* __restrict__ zTorqueRB)
	{
		const uint32_t bodyIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (bodyIdx >= N_RB) { return; }

		xForceRB[bodyIdx] = 0.0f;
		yForceRB[bodyIdx] = 0.0f;
		zForceRB[bodyIdx] = 0.0f;
		xTorqueRB[bodyIdx] = 0.0f;
		yTorqueRB[bodyIdx] = 0.0f;
		zTorqueRB[bodyIdx] = 0.0f;

		if (massInvRB[bodyIdx] <= 0.0f || massRB[bodyIdx] <= 0.0f) { return; }

		const float mass = massRB[bodyIdx];
		xForceRB[bodyIdx] = mass * xGravity;
		yForceRB[bodyIdx] = mass * yGravity;
		zForceRB[bodyIdx] = mass * zGravity;

		// thrust drives the step-start velocity toward the target along the thrust axis, capped by the max acceleration if set
		const uint32_t thrustAxis = thrustAxisRB[bodyIdx];
		if (!addThrust || thrustAxis == 0) { return; }
		const float vel = thrustAxis == 1 ? xVelRB[bodyIdx] : thrustAxis == 2 ? yVelRB[bodyIdx] : zVelRB[bodyIdx];
		const float maxThrustAccel = maxThrustAccelRB[bodyIdx];
		float thrustAccel = (targetVelRB[bodyIdx] - vel) / timeStep;
		if (maxThrustAccel > 0.0f) { thrustAccel = fminf(fmaxf(thrustAccel, -maxThrustAccel), maxThrustAccel); }
		float* const forceRB = thrustAxis == 1 ? xForceRB : thrustAxis == 2 ? yForceRB : zForceRB;
		forceRB[bodyIdx] += mass * thrustAccel;
	}

	__global__
	void K_AccumulateRigidParticleNonPressureForces(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ xVelF,
		const float* __restrict__ yVelF,
		const float* __restrict__ zVelF,
		const float* __restrict__ xVelR,
		const float* __restrict__ yVelR,
		const float* __restrict__ zVelR,
		const float* __restrict__ volR,
		const uint16_t* __restrict__ nbrCountRF,
		const uint64_t* __restrict__ nbrChunkOffsetsRF,
		const uint32_t* __restrict__ nbrChunkBaseIdxRF,
		const uint8_t* __restrict__ nbrChunkFormatRF,
		const uint16_t* __restrict__ nbrListDelta16RF,
		const uint32_t* __restrict__ nbrListAbs32RF,
		const float particleSizeInvF,
		const float particleSizeSquF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float massF,
		const float viscosityB,
		const uint32_t N_R,
		// destinations
		float* __restrict__ xForceR,
		float* __restrict__ yForceR,
		float* __restrict__ zForceR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		float xForce = 0.0f;
		float yForce = 0.0f;
		float zForce = 0.0f;

		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = i % N_SELL_WIDTH;
		const uint64_t baseRF = nbrChunkOffsetsRF[chunk];
		const uint32_t baseIdxRF = nbrChunkBaseIdxRF[chunk];
		const uint8_t formatRF = nbrChunkFormatRF[chunk];
		// RF chunks never split, their second base index sits 0x8000 above the first
		const uint32_t baseIdx2RF = baseIdxRF + 0x8000u;
		const uint32_t countRF = static_cast<uint32_t>(nbrCountRF[i]);

		// RF viscosity reaction force
		ComputeForEachNeighbor_SELL32(
			baseRF, baseIdxRF, baseIdx2RF, formatRF, lane, countRF,
			nbrListDelta16RF, nbrListAbs32RF,
			[&](const uint32_t j)
			{
				const float dx = xPosF[j] - xPosR[i];
				const float dy = yPosF[j] - yPosR[i];
				const float dz = zPosF[j] - zPosR[i];

				const float dvx = xVelF[j] - xVelR[i];
				const float dvy = yVelF[j] - yVelR[i];
				const float dvz = zVelF[j] - zVelR[i];

				float xkg = 0.0f, ykg = 0.0f, zkg = 0.0f;
				KernelGradient_CubicSpline(
					dx, dy, dz, particleSizeInvF, kernelRadiusSqu,
					cubicSplineAlpha, xkg, ykg, zkg);

				const float dot = fmaf(dvx, dx, fmaf(dvy, dy, dvz * dz));
				const float distSqu = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
				const float accCoeff = volR[i] * dot / (distSqu + 0.01f * particleSizeSquF);
				const float forceCoeff = -massF * 10.0f * viscosityB * accCoeff;

				xForce = fmaf(forceCoeff, xkg, xForce);
				yForce = fmaf(forceCoeff, ykg, yForce);
				zForce = fmaf(forceCoeff, zkg, zForce);
			});
		xForceR[i] = xForce;
		yForceR[i] = yForce;
		zForceR[i] = zForce;
	}

	__global__
	void K_AccumulateRigidParticlePressureForces(
		const float* __restrict__ xPosF,
		const float* __restrict__ yPosF,
		const float* __restrict__ zPosF,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ pressureF,
		const float* __restrict__ psiR,
		const uint16_t* __restrict__ nbrCountRF,
		const uint64_t* __restrict__ nbrChunkOffsetsRF,
		const uint32_t* __restrict__ nbrChunkBaseIdxRF,
		const uint8_t* __restrict__ nbrChunkFormatRF,
		const uint16_t* __restrict__ nbrListDelta16RF,
		const uint32_t* __restrict__ nbrListAbs32RF,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float restDensity,
		const float massF,
		const float pressGamma,
		const uint32_t N_R,
		// destinations
		float* __restrict__ xForceR,
		float* __restrict__ yForceR,
		float* __restrict__ zForceR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		float xForce = 0.0f;
		float yForce = 0.0f;
		float zForce = 0.0f;
		const float densityInvSqu = 1.0f / (restDensity * restDensity);

		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = i % N_SELL_WIDTH;
		const uint64_t baseRF = nbrChunkOffsetsRF[chunk];
		const uint32_t baseIdxRF = nbrChunkBaseIdxRF[chunk];
		const uint8_t formatRF = nbrChunkFormatRF[chunk];
		// RF chunks never split, their second base index sits 0x8000 above the first
		const uint32_t baseIdx2RF = baseIdxRF + 0x8000u;
		const uint32_t countRF = static_cast<uint32_t>(nbrCountRF[i]);

		// RF pressure reaction force
		ComputeForEachNeighbor_SELL32(
			baseRF, baseIdxRF, baseIdx2RF, formatRF, lane, countRF,
			nbrListDelta16RF, nbrListAbs32RF,
			[&](const uint32_t j)
			{
				const float dx = xPosF[j] - xPosR[i];
				const float dy = yPosF[j] - yPosR[i];
				const float dz = zPosF[j] - zPosR[i];

				float xkg = 0.0f, ykg = 0.0f, zkg = 0.0f;
				KernelGradient_CubicSpline(
					dx, dy, dz, particleSizeInvF, kernelRadiusSqu,
					cubicSplineAlpha, xkg, ykg, zkg);

				const float forceCoeff = massF * pressGamma * 2.0f
					* psiR[i] * pressureF[j] * densityInvSqu;

				xForce = fmaf(forceCoeff, xkg, xForce);
				yForce = fmaf(forceCoeff, ykg, yForce);
				zForce = fmaf(forceCoeff, zkg, zForce);
			});
		xForceR[i] += xForce;
		yForceR[i] += yForce;
		zForceR[i] += zForce;
	}

	// first body whose by-body index range ends after the given position
	__device__ __forceinline__
	uint32_t FirstRigidBodyEndingAfter(
		const uint32_t* __restrict__ particleOffsetsR_ByBody,
		const uint32_t N_RB,
		const uint32_t position)
	{
		uint32_t lo = 0;
		uint32_t hi = N_RB;

		while (lo < hi)
		{
			const uint32_t mid = lo + ((hi - lo) >> 1u);
			if (particleOffsetsR_ByBody[mid + 1u] <= position)
			{
				lo = mid + 1u;
			}
			else
			{
				hi = mid;
			}
		}

		return lo;
	}

	__global__
	void K_ReduceRigidParticleForceChunks(
		const uint32_t* __restrict__ particleOffsetsR_ByBody,
		const uint32_t* __restrict__ particleLocalIdxsR_ByBody,
		const float* __restrict__ xPosRelR,
		const float* __restrict__ yPosRelR,
		const float* __restrict__ zPosRelR,
		const float* __restrict__ xForceR,
		const float* __restrict__ yForceR,
		const float* __restrict__ zForceR,
		const float* __restrict__ a00RB, const float* __restrict__ a01RB, const float* __restrict__ a02RB,
		const float* __restrict__ a10RB, const float* __restrict__ a11RB, const float* __restrict__ a12RB,
		const float* __restrict__ a20RB, const float* __restrict__ a21RB, const float* __restrict__ a22RB,
		const uint32_t N_RB,
		const uint32_t N_slots,
		// destinations
		float* __restrict__ partials)
	{
		const uint32_t chunkIdx = blockIdx.x;
		const uint32_t tid = threadIdx.x;
		const uint32_t chunkBegin = chunkIdx * N_RIGID_REDUCE_CHUNK_SIZE;
		const uint32_t chunkEnd = min(chunkBegin + N_RIGID_REDUCE_CHUNK_SIZE, particleOffsetsR_ByBody[N_RB]);
		if (chunkBegin >= chunkEnd) { return; }

		extern __shared__ float shared[];
		float* sXForce = shared;
		float* sYForce = sXForce + blockDim.x;
		float* sZForce = sYForce + blockDim.x;
		float* sXTorque = sZForce + blockDim.x;
		float* sYTorque = sXTorque + blockDim.x;
		float* sZTorque = sYTorque + blockDim.x;

		for (uint32_t bodyIdx = FirstRigidBodyEndingAfter(particleOffsetsR_ByBody, N_RB, chunkBegin);
			 bodyIdx < N_RB && particleOffsetsR_ByBody[bodyIdx] < chunkEnd;
			 bodyIdx++)
		{
			const uint32_t begin = max(particleOffsetsR_ByBody[bodyIdx], chunkBegin);
			const uint32_t end = min(particleOffsetsR_ByBody[bodyIdx + 1], chunkEnd);
			if (begin >= end) { continue; }

			float sumXForce = 0.0f;
			float sumYForce = 0.0f;
			float sumZForce = 0.0f;
			float sumXTorque = 0.0f;
			float sumYTorque = 0.0f;
			float sumZTorque = 0.0f;

			for (uint32_t workIdx = begin + tid;
				 workIdx < end;
				 workIdx += blockDim.x)
			{
				const uint32_t i = particleLocalIdxsR_ByBody[workIdx];
				const float lx = xPosRelR[i];
				const float ly = yPosRelR[i];
				const float lz = zPosRelR[i];

				const float xForce = xForceR[i];
				const float yForce = yForceR[i];
				const float zForce = zForceR[i];

				const float rx = fmaf(a00RB[bodyIdx], lx, fmaf(a01RB[bodyIdx], ly, a02RB[bodyIdx] * lz));
				const float ry = fmaf(a10RB[bodyIdx], lx, fmaf(a11RB[bodyIdx], ly, a12RB[bodyIdx] * lz));
				const float rz = fmaf(a20RB[bodyIdx], lx, fmaf(a21RB[bodyIdx], ly, a22RB[bodyIdx] * lz));

				sumXForce += xForce;
				sumYForce += yForce;
				sumZForce += zForce;
				sumXTorque += ry * zForce - rz * yForce;
				sumYTorque += rz * xForce - rx * zForce;
				sumZTorque += rx * yForce - ry * xForce;
			}

			sXForce[tid] = sumXForce;
			sYForce[tid] = sumYForce;
			sZForce[tid] = sumZForce;
			sXTorque[tid] = sumXTorque;
			sYTorque[tid] = sumYTorque;
			sZTorque[tid] = sumZTorque;
			__syncthreads();

			for (uint32_t stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u)
			{
				if (tid < stride)
				{
					sXForce[tid] += sXForce[tid + stride];
					sYForce[tid] += sYForce[tid + stride];
					sZForce[tid] += sZForce[tid + stride];
					sXTorque[tid] += sXTorque[tid + stride];
					sYTorque[tid] += sYTorque[tid + stride];
					sZTorque[tid] += sZTorque[tid + stride];
				}
				__syncthreads();
			}

			if (tid == 0u)
			{
				const uint32_t slotIdx = chunkIdx + bodyIdx;
				partials[slotIdx] = sXForce[0];
				partials[N_slots + slotIdx] = sYForce[0];
				partials[2u * N_slots + slotIdx] = sZForce[0];
				partials[3u * N_slots + slotIdx] = sXTorque[0];
				partials[4u * N_slots + slotIdx] = sYTorque[0];
				partials[5u * N_slots + slotIdx] = sZTorque[0];
			}
			__syncthreads();
		}
	}

	__global__
	void K_FinalizeRigidParticleForces(
		const uint32_t* __restrict__ particleOffsetsR_ByBody,
		const float* __restrict__ partials,
		const uint32_t N_RB,
		const uint32_t N_slots,
		// destinations
		float* __restrict__ xForceRB,
		float* __restrict__ yForceRB,
		float* __restrict__ zForceRB,
		float* __restrict__ xTorqueRB,
		float* __restrict__ yTorqueRB,
		float* __restrict__ zTorqueRB)
	{
		const uint32_t bodyIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (bodyIdx >= N_RB) { return; }

		const uint32_t begin = particleOffsetsR_ByBody[bodyIdx];
		const uint32_t end = particleOffsetsR_ByBody[bodyIdx + 1];
		if (begin >= end) { return; }

		float sumXForce = 0.0f;
		float sumYForce = 0.0f;
		float sumZForce = 0.0f;
		float sumXTorque = 0.0f;
		float sumYTorque = 0.0f;
		float sumZTorque = 0.0f;
		for (uint32_t chunkIdx = begin / N_RIGID_REDUCE_CHUNK_SIZE; chunkIdx <= (end - 1u) / N_RIGID_REDUCE_CHUNK_SIZE; chunkIdx++)
		{
			const uint32_t slotIdx = chunkIdx + bodyIdx;
			sumXForce += partials[slotIdx];
			sumYForce += partials[N_slots + slotIdx];
			sumZForce += partials[2u * N_slots + slotIdx];
			sumXTorque += partials[3u * N_slots + slotIdx];
			sumYTorque += partials[4u * N_slots + slotIdx];
			sumZTorque += partials[5u * N_slots + slotIdx];
		}

		xForceRB[bodyIdx] += sumXForce;
		yForceRB[bodyIdx] += sumYForce;
		zForceRB[bodyIdx] += sumZForce;
		xTorqueRB[bodyIdx] += sumXTorque;
		yTorqueRB[bodyIdx] += sumYTorque;
		zTorqueRB[bodyIdx] += sumZTorque;
	}

	__global__
	void K_PredictRigidBodies(
		const float* __restrict__ xVelRB,
		const float* __restrict__ yVelRB,
		const float* __restrict__ zVelRB,
		const float* __restrict__ xOmegaRB,
		const float* __restrict__ yOmegaRB,
		const float* __restrict__ zOmegaRB,
		const float* __restrict__ xAngMomRB,
		const float* __restrict__ yAngMomRB,
		const float* __restrict__ zAngMomRB,
		const float* __restrict__ xForceRB,
		const float* __restrict__ yForceRB,
		const float* __restrict__ zForceRB,
		const float* __restrict__ xTorqueRB,
		const float* __restrict__ yTorqueRB,
		const float* __restrict__ zTorqueRB,
		const float* __restrict__ a00RB, const float* __restrict__ a01RB, const float* __restrict__ a02RB,
		const float* __restrict__ a10RB, const float* __restrict__ a11RB, const float* __restrict__ a12RB,
		const float* __restrict__ a20RB, const float* __restrict__ a21RB, const float* __restrict__ a22RB,
		const float* __restrict__ massInvRB, const float* __restrict__ stopTimeLeftRB,
		const uint32_t* __restrict__ thrustAxisRB, const float* __restrict__ targetVelRB, const float stepEndTime,
		const float* __restrict__ iBodyInv00RB, const float* __restrict__ iBodyInv01RB, const float* __restrict__ iBodyInv02RB,
		const float* __restrict__ iBodyInv10RB, const float* __restrict__ iBodyInv11RB, const float* __restrict__ iBodyInv12RB,
		const float* __restrict__ iBodyInv20RB, const float* __restrict__ iBodyInv21RB, const float* __restrict__ iBodyInv22RB,
		const float timeStep,
		const uint32_t N_RB,
		// destinations
		float* __restrict__ xVelPredRB,
		float* __restrict__ yVelPredRB,
		float* __restrict__ zVelPredRB,
		float* __restrict__ xOmegaPredRB,
		float* __restrict__ yOmegaPredRB,
		float* __restrict__ zOmegaPredRB,
		float* __restrict__ xAngMomPredRB,
		float* __restrict__ yAngMomPredRB,
		float* __restrict__ zAngMomPredRB)
	{
		const uint32_t bodyIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (bodyIdx >= N_RB) { return; }

		// predict from current state to avoid accumulating impulses across iterations
		const float massInv = massInvRB[bodyIdx];

		// kinematic bodies with a target velocity ease from rest to it along the thrust axis and back over their stop time
		const uint32_t thrustAxis = thrustAxisRB[bodyIdx];
		if (!(massInv > 0.0f) && thrustAxis != 0)
		{
			const float duration = stepEndTime - timeStep + stopTimeLeftRB[bodyIdx];
			const float phase = stepEndTime < duration ? stepEndTime / duration : 0.0f;
			const float wave = sinpif(phase);
			const float vel = targetVelRB[bodyIdx] * wave * wave;
			xVelPredRB[bodyIdx] = thrustAxis == 1 ? vel : 0.0f;
			yVelPredRB[bodyIdx] = thrustAxis == 2 ? vel : 0.0f;
			zVelPredRB[bodyIdx] = thrustAxis == 3 ? vel : 0.0f;
			xAngMomPredRB[bodyIdx] = xAngMomRB[bodyIdx];
			yAngMomPredRB[bodyIdx] = yAngMomRB[bodyIdx];
			zAngMomPredRB[bodyIdx] = zAngMomRB[bodyIdx];
			xOmegaPredRB[bodyIdx] = xOmegaRB[bodyIdx];
			yOmegaPredRB[bodyIdx] = yOmegaRB[bodyIdx];
			zOmegaPredRB[bodyIdx] = zOmegaRB[bodyIdx];
			return;
		}

		// kinematic bodies with a stop time slow down linearly until they stop
		const float stopTimeLeft = stopTimeLeftRB[bodyIdx];
		const float slowdown = stopTimeLeft > 0.0f ? fmaxf(0.0f, stopTimeLeft - timeStep) / stopTimeLeft : 1.0f;

		xVelPredRB[bodyIdx] = (xVelRB[bodyIdx] + timeStep * xForceRB[bodyIdx] * massInv) * slowdown;
		yVelPredRB[bodyIdx] = (yVelRB[bodyIdx] + timeStep * yForceRB[bodyIdx] * massInv) * slowdown;
		zVelPredRB[bodyIdx] = (zVelRB[bodyIdx] + timeStep * zForceRB[bodyIdx] * massInv) * slowdown;

		// kinematic bodies (zero inverse mass) keep their angular momentum and angular velocity
		if (!(massInv > 0.0f))
		{
			xAngMomPredRB[bodyIdx] = xAngMomRB[bodyIdx];
			yAngMomPredRB[bodyIdx] = yAngMomRB[bodyIdx];
			zAngMomPredRB[bodyIdx] = zAngMomRB[bodyIdx];
			xOmegaPredRB[bodyIdx] = xOmegaRB[bodyIdx] * slowdown;
			yOmegaPredRB[bodyIdx] = yOmegaRB[bodyIdx] * slowdown;
			zOmegaPredRB[bodyIdx] = zOmegaRB[bodyIdx] * slowdown;
			return;
		}

		const float lx = xAngMomRB[bodyIdx] + timeStep * xTorqueRB[bodyIdx];
		const float ly = yAngMomRB[bodyIdx] + timeStep * yTorqueRB[bodyIdx];
		const float lz = zAngMomRB[bodyIdx] + timeStep * zTorqueRB[bodyIdx];
		xAngMomPredRB[bodyIdx] = lx;
		yAngMomPredRB[bodyIdx] = ly;
		zAngMomPredRB[bodyIdx] = lz;

		float i00, i01, i02;
		float i10, i11, i12;
		float i20, i21, i22;
		ComputeWorldInertiaInv(
			bodyIdx,
			a00RB, a01RB, a02RB,
			a10RB, a11RB, a12RB,
			a20RB, a21RB, a22RB,
			iBodyInv00RB, iBodyInv01RB, iBodyInv02RB,
			iBodyInv10RB, iBodyInv11RB, iBodyInv12RB,
			iBodyInv20RB, iBodyInv21RB, iBodyInv22RB,
			i00, i01, i02,
			i10, i11, i12,
			i20, i21, i22);

		xOmegaPredRB[bodyIdx] = fmaf(i00, lx, fmaf(i01, ly, i02 * lz));
		yOmegaPredRB[bodyIdx] = fmaf(i10, lx, fmaf(i11, ly, i12 * lz));
		zOmegaPredRB[bodyIdx] = fmaf(i20, lx, fmaf(i21, ly, i22 * lz));
	}

	__global__
	void K_IntegrateRigidBodies(
		const float* __restrict__ xVelPredRB,
		const float* __restrict__ yVelPredRB,
		const float* __restrict__ zVelPredRB,
		const float* __restrict__ xOmegaPredRB,
		const float* __restrict__ yOmegaPredRB,
		const float* __restrict__ zOmegaPredRB,
		const float* __restrict__ xAngMomPredRB,
		const float* __restrict__ yAngMomPredRB,
		const float* __restrict__ zAngMomPredRB,
		const float timeStep,
		const uint32_t N_RB,
		// destinations
		float* __restrict__ xCMRB,
		float* __restrict__ yCMRB,
		float* __restrict__ zCMRB,
		float* __restrict__ xVelRB,
		float* __restrict__ yVelRB,
		float* __restrict__ zVelRB,
		float* __restrict__ xOmegaRB,
		float* __restrict__ yOmegaRB,
		float* __restrict__ zOmegaRB,
		float* __restrict__ xAngMomRB,
		float* __restrict__ yAngMomRB,
		float* __restrict__ zAngMomRB,
		float* __restrict__ a00RB, float* __restrict__ a01RB, float* __restrict__ a02RB,
		float* __restrict__ a10RB, float* __restrict__ a11RB, float* __restrict__ a12RB,
		float* __restrict__ a20RB, float* __restrict__ a21RB, float* __restrict__ a22RB,
		float* __restrict__ stopTimeLeftRB)
	{
		const uint32_t bodyIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (bodyIdx >= N_RB) { return; }

		xVelRB[bodyIdx] = xVelPredRB[bodyIdx];
		yVelRB[bodyIdx] = yVelPredRB[bodyIdx];
		zVelRB[bodyIdx] = zVelPredRB[bodyIdx];
		xAngMomRB[bodyIdx] = xAngMomPredRB[bodyIdx];
		yAngMomRB[bodyIdx] = yAngMomPredRB[bodyIdx];
		zAngMomRB[bodyIdx] = zAngMomPredRB[bodyIdx];
		stopTimeLeftRB[bodyIdx] = fmaxf(0.0f, stopTimeLeftRB[bodyIdx] - timeStep);

		xCMRB[bodyIdx] += timeStep * xVelRB[bodyIdx];
		yCMRB[bodyIdx] += timeStep * yVelRB[bodyIdx];
		zCMRB[bodyIdx] += timeStep * zVelRB[bodyIdx];

		const float wx = xOmegaPredRB[bodyIdx];
		const float wy = yOmegaPredRB[bodyIdx];
		const float wz = zOmegaPredRB[bodyIdx];

		xOmegaRB[bodyIdx] = wx;
		yOmegaRB[bodyIdx] = wy;
		zOmegaRB[bodyIdx] = wz;

		const float a00 = a00RB[bodyIdx], a01 = a01RB[bodyIdx], a02 = a02RB[bodyIdx];
		const float a10 = a10RB[bodyIdx], a11 = a11RB[bodyIdx], a12 = a12RB[bodyIdx];
		const float a20 = a20RB[bodyIdx], a21 = a21RB[bodyIdx], a22 = a22RB[bodyIdx];

		a00RB[bodyIdx] += timeStep * (-wz * a10 + wy * a20);
		a01RB[bodyIdx] += timeStep * (-wz * a11 + wy * a21);
		a02RB[bodyIdx] += timeStep * (-wz * a12 + wy * a22);
		a10RB[bodyIdx] += timeStep * ( wz * a00 - wx * a20);
		a11RB[bodyIdx] += timeStep * ( wz * a01 - wx * a21);
		a12RB[bodyIdx] += timeStep * ( wz * a02 - wx * a22);
		a20RB[bodyIdx] += timeStep * (-wy * a00 + wx * a10);
		a21RB[bodyIdx] += timeStep * (-wy * a01 + wx * a11);
		a22RB[bodyIdx] += timeStep * (-wy * a02 + wx * a12);

		ReOrthonormalizeBody(
			bodyIdx,
			a00RB, a01RB, a02RB,
			a10RB, a11RB, a12RB,
			a20RB, a21RB, a22RB);
	}

	__global__
	void K_CountRigidBoundaryNeighbors(
		const uint16_t* __restrict__ nbrCountRB,
		const uint64_t* __restrict__ nbrChunkOffsetsRB,
		const uint32_t* __restrict__ nbrChunkBaseIdxRB,
		const uint8_t* __restrict__ nbrChunkFormatRB,
		const uint16_t* __restrict__ nbrListDelta16RB,
		const uint32_t* __restrict__ nbrListAbs32RB,
		const uint32_t N_R,
		// destinations
		uint32_t* __restrict__ countsB)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = i % N_SELL_WIDTH;
		const uint64_t baseRB = nbrChunkOffsetsRB[chunk];
		const uint32_t baseIdxRB = nbrChunkBaseIdxRB[chunk];
		const uint8_t formatRB = nbrChunkFormatRB[chunk];
		// RB chunks never split, their second base index sits 0x8000 above the first
		const uint32_t baseIdx2RB = baseIdxRB + 0x8000u;
		const uint32_t countRB = static_cast<uint32_t>(nbrCountRB[i]);

		ComputeForEachNeighbor_SELL32(
			baseRB, baseIdxRB, baseIdx2RB, formatRB, lane, countRB,
			nbrListDelta16RB, nbrListAbs32RB,
			[&](const uint32_t j) { atomicAdd(&countsB[j], 1u); });
	}

	__global__
	void K_CompactRigidBoundaryNeighbors(
		const uint32_t* __restrict__ countsB,
		const uint32_t* __restrict__ contactIdxsB,
		const uint32_t N_B,
		// destinations
		uint32_t* __restrict__ localIdxsB,
		uint64_t* __restrict__ offsetsBR)
	{
		const uint32_t localIdxB = blockIdx.x * blockDim.x + threadIdx.x;
		if (localIdxB >= N_B || countsB[localIdxB] == 0u) { return; }

		const uint32_t contactIdxB = contactIdxsB[localIdxB];
		localIdxsB[contactIdxB] = localIdxB;
		offsetsBR[contactIdxB] = countsB[localIdxB];
	}

	__global__
	void K_FillRigidBoundaryNeighbors(
		const uint16_t* __restrict__ nbrCountRB,
		const uint64_t* __restrict__ nbrChunkOffsetsRB,
		const uint32_t* __restrict__ nbrChunkBaseIdxRB,
		const uint8_t* __restrict__ nbrChunkFormatRB,
		const uint16_t* __restrict__ nbrListDelta16RB,
		const uint32_t* __restrict__ nbrListAbs32RB,
		const uint64_t* __restrict__ offsetsRB,
		const uint32_t* __restrict__ contactIdxsB,
		const uint32_t N_R,
		// destinations
		uint32_t* __restrict__ indicesRB,
		uint32_t* __restrict__ indicesBR,
		uint32_t* __restrict__ sortKeysBR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		const uint32_t chunk = i / N_SELL_WIDTH;
		const uint32_t lane = i % N_SELL_WIDTH;
		const uint64_t baseRB = nbrChunkOffsetsRB[chunk];
		const uint32_t baseIdxRB = nbrChunkBaseIdxRB[chunk];
		const uint8_t formatRB = nbrChunkFormatRB[chunk];
		// RB chunks never split, their second base index sits 0x8000 above the first
		const uint32_t baseIdx2RB = baseIdxRB + 0x8000u;
		const uint32_t countRB = static_cast<uint32_t>(nbrCountRB[i]);

		uint64_t k = offsetsRB[i];
		ComputeForEachNeighbor_SELL32(
			baseRB, baseIdxRB, baseIdx2RB, formatRB, lane, countRB,
			nbrListDelta16RB, nbrListAbs32RB,
			[&](const uint32_t j)
			{
				const uint32_t contactIdxB = contactIdxsB[j];
				indicesRB[k] = contactIdxB;
				sortKeysBR[k] = contactIdxB;
				indicesBR[k] = i;
				k++;
			});
	}

	__global__
	void K_RigidContactGeometryBodies(
		const float* __restrict__ massInvRB,
		const float* __restrict__ a00RB, const float* __restrict__ a01RB, const float* __restrict__ a02RB,
		const float* __restrict__ a10RB, const float* __restrict__ a11RB, const float* __restrict__ a12RB,
		const float* __restrict__ a20RB, const float* __restrict__ a21RB, const float* __restrict__ a22RB,
		const float* __restrict__ iBodyInv00RB, const float* __restrict__ iBodyInv01RB, const float* __restrict__ iBodyInv02RB,
		const float* __restrict__ iBodyInv10RB, const float* __restrict__ iBodyInv11RB, const float* __restrict__ iBodyInv12RB,
		const float* __restrict__ iBodyInv20RB, const float* __restrict__ iBodyInv21RB, const float* __restrict__ iBodyInv22RB,
		const uint32_t N_RB,
		// destinations
		float* __restrict__ iWorldInv00RB, float* __restrict__ iWorldInv01RB, float* __restrict__ iWorldInv02RB,
		float* __restrict__ iWorldInv10RB, float* __restrict__ iWorldInv11RB, float* __restrict__ iWorldInv12RB,
		float* __restrict__ iWorldInv20RB, float* __restrict__ iWorldInv21RB, float* __restrict__ iWorldInv22RB)
	{
		const uint32_t bodyIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (bodyIdx >= N_RB) { return; }

		// kinematic bodies (zero inverse mass) do not turn from contact loads
		float i00 = 0.0f, i01 = 0.0f, i02 = 0.0f;
		float i10 = 0.0f, i11 = 0.0f, i12 = 0.0f;
		float i20 = 0.0f, i21 = 0.0f, i22 = 0.0f;
		if (massInvRB[bodyIdx] > 0.0f)
		{
			ComputeWorldInertiaInv(
				bodyIdx,
				a00RB, a01RB, a02RB,
				a10RB, a11RB, a12RB,
				a20RB, a21RB, a22RB,
				iBodyInv00RB, iBodyInv01RB, iBodyInv02RB,
				iBodyInv10RB, iBodyInv11RB, iBodyInv12RB,
				iBodyInv20RB, iBodyInv21RB, iBodyInv22RB,
				i00, i01, i02,
				i10, i11, i12,
				i20, i21, i22);
		}
		iWorldInv00RB[bodyIdx] = i00; iWorldInv01RB[bodyIdx] = i01; iWorldInv02RB[bodyIdx] = i02;
		iWorldInv10RB[bodyIdx] = i10; iWorldInv11RB[bodyIdx] = i11; iWorldInv12RB[bodyIdx] = i12;
		iWorldInv20RB[bodyIdx] = i20; iWorldInv21RB[bodyIdx] = i21; iWorldInv22RB[bodyIdx] = i22;
	}

	__global__
	void K_RigidContactGeometryParticles(
		const float* __restrict__ xPosRelR,
		const float* __restrict__ yPosRelR,
		const float* __restrict__ zPosRelR,
		const uint32_t* __restrict__ bodyIdR,
		const float* __restrict__ a00RB, const float* __restrict__ a01RB, const float* __restrict__ a02RB,
		const float* __restrict__ a10RB, const float* __restrict__ a11RB, const float* __restrict__ a12RB,
		const float* __restrict__ a20RB, const float* __restrict__ a21RB, const float* __restrict__ a22RB,
		const uint32_t N_R,
		// destinations
		float* __restrict__ xPosRelWorldR,
		float* __restrict__ yPosRelWorldR,
		float* __restrict__ zPosRelWorldR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		const uint32_t bodyIdx = bodyIdR[i];
		const float lx = xPosRelR[i], ly = yPosRelR[i], lz = zPosRelR[i];
		xPosRelWorldR[i] = fmaf(a00RB[bodyIdx], lx, fmaf(a01RB[bodyIdx], ly, a02RB[bodyIdx] * lz));
		yPosRelWorldR[i] = fmaf(a10RB[bodyIdx], lx, fmaf(a11RB[bodyIdx], ly, a12RB[bodyIdx] * lz));
		zPosRelWorldR[i] = fmaf(a20RB[bodyIdx], lx, fmaf(a21RB[bodyIdx], ly, a22RB[bodyIdx] * lz));
	}

	__global__
	void K_RigidContactDensityAndDiagonal(
		const bool boundary,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ volR,
		const float* __restrict__ volB,
		const float* __restrict__ xPosRelWorldR,
		const float* __restrict__ yPosRelWorldR,
		const float* __restrict__ zPosRelWorldR,
		const uint32_t* __restrict__ bodyIdR,
		const float* __restrict__ massInvRB,
		const float* __restrict__ iWorldInv00RB, const float* __restrict__ iWorldInv01RB, const float* __restrict__ iWorldInv02RB,
		const float* __restrict__ iWorldInv10RB, const float* __restrict__ iWorldInv11RB, const float* __restrict__ iWorldInv12RB,
		const float* __restrict__ iWorldInv20RB, const float* __restrict__ iWorldInv21RB, const float* __restrict__ iWorldInv22RB,
		const RigidBoundaryContactNeighbors contactNeighbors,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float timeStep,
		const uint32_t N,
		// destinations
		float* __restrict__ density,
		float* __restrict__ diagonal,
		float* __restrict__ pressure,
		float* __restrict__ source,
		float* __restrict__ omega,
		uint32_t* __restrict__ errorFlags)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N) { return; }

		const float* xPos = boundary ? xPosB : xPosR;
		const float* yPos = boundary ? yPosB : yPosR;
		const float* zPos = boundary ? zPosB : zPosR;
		const float* vol = boundary ? volB : volR;
		const uint32_t localIdx = boundary ? contactNeighbors.localIdxsB[i] : i;
		const float volRest = RIGID_CONTACT_VOLUME_FACTOR * vol[localIdx];
		float rho = RIGID_CONTACT_VOLUME_FACTOR;
		bool hasContact = false;
		BodyGradient gradients[N_MAX_CONTACT_BODIES];
		uint32_t N_gradients = 0;
		bool gradientsFit = true;
		ForEachContactNeighbor(boundary, i, contactNeighbors,
			[&](const uint32_t j, const bool neighborBoundary)
			{
				const uint32_t nbrLocalIdx = neighborBoundary ? contactNeighbors.localIdxsB[j] : j;
				float xkg, ykg, zkg;
				const float weight = ContactKernel(
					xPos[localIdx] - (neighborBoundary ? xPosB[nbrLocalIdx] : xPosR[j]),
					yPos[localIdx] - (neighborBoundary ? yPosB[nbrLocalIdx] : yPosR[j]),
					zPos[localIdx] - (neighborBoundary ? zPosB[nbrLocalIdx] : zPosR[j]),
					particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, xkg, ykg, zkg);
				if (!(weight > 0.0f)) { return; }
				hasContact = true;
				const float neighborVolume = RIGID_CONTACT_VOLUME_FACTOR * (neighborBoundary ? volB[nbrLocalIdx] : volR[j]);
				rho += neighborVolume * weight;
				xkg *= neighborVolume; ykg *= neighborVolume; zkg *= neighborVolume;
				if (!boundary)
				{
					gradientsFit &= AddBodyGradient(gradients, N_gradients, bodyIdR[i], xkg, ykg, zkg,
						xPosRelWorldR[i], yPosRelWorldR[i], zPosRelWorldR[i]);
				}
				if (!neighborBoundary)
				{
					gradientsFit &= AddBodyGradient(gradients, N_gradients, bodyIdR[j], -xkg, -ykg, -zkg,
						xPosRelWorldR[j], yPosRelWorldR[j], zPosRelWorldR[j]);
				}
			});
		if (!gradientsFit) { atomicOr(errorFlags, RigidContactError_TooManyBodies); }

		// combine each body's gradients before applying its inverse mass and inertia
		double diag = 0.0;
		for (uint32_t k = 0; k < N_gradients; k++)
		{
			const BodyGradient& g = gradients[k];
			const uint32_t b = g.bodyIdx;
			const float wx = iWorldInv00RB[b] * g.tx + iWorldInv01RB[b] * g.ty + iWorldInv02RB[b] * g.tz;
			const float wy = iWorldInv10RB[b] * g.tx + iWorldInv11RB[b] * g.ty + iWorldInv12RB[b] * g.tz;
			const float wz = iWorldInv20RB[b] * g.tx + iWorldInv21RB[b] * g.ty + iWorldInv22RB[b] * g.tz;
			diag += massInvRB[b] * (g.x * g.x + g.y * g.y + g.z * g.z)
				+ g.tx * wx + g.ty * wy + g.tz * wz;
		}
		diagonal[i] = static_cast<float>(timeStep * static_cast<double>(timeStep) * volRest / (rho * rho) * diag);
		if (!isfinite(diagonal[i]) || diagonal[i] < 0.0f)
		{
			atomicOr(errorFlags, RigidContactError_InvalidDiagonal);
		}
		density[i] = rho;
		pressure[i] = 0.0f;
		source[i] = rho - 1.0f;
		omega[i] = hasContact && diagonal[i] > 0.0f ? 0.5f : 0.0f;
	}

	__global__
	void K_CountRigidContactsR(
		const uint32_t* __restrict__ bodyIdR,
		const float* __restrict__ jacobiOmegaContactR,
		const uint32_t N_R,
		// destinations
		uint32_t* __restrict__ N_contactsR_ByBody,
		unsigned long long* __restrict__ N_contacts)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		const bool contact = i < N_R && jacobiOmegaContactR[i] > 0.0f;
		const uint32_t bodyIdx = contact ? bodyIdR[i] : 0xffffffffu;

		// one atomic per body among the warp's contact particles
		const uint32_t peers = __match_any_sync(0xffffffffu, bodyIdx);
		if (contact && (threadIdx.x & 31u) == static_cast<uint32_t>(__ffs(peers) - 1))
		{
			const uint32_t count = static_cast<uint32_t>(__popc(peers));
			atomicAdd(&N_contactsR_ByBody[bodyIdx], count);
			atomicAdd(N_contacts, static_cast<unsigned long long>(count));
		}
	}

	__global__
	void K_RigidContactRelaxationR(
		const uint32_t* __restrict__ bodyIdR,
		const uint32_t* __restrict__ N_contactsR_ByBody,
		const uint32_t N_R,
		// destinations
		float* __restrict__ jacobiOmegaContactR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		const uint32_t count = N_contactsR_ByBody[bodyIdR[i]];
		if (count > 0) { jacobiOmegaContactR[i] /= count; }
	}

	__global__
	void K_CountRigidContactsB(
		const uint32_t* __restrict__ bodyIdR,
		const float* __restrict__ massInvRB,
		const uint64_t* __restrict__ offsetsBR,
		const uint32_t* __restrict__ indicesBR,
		const float* __restrict__ diagElemContactB,
		const float* __restrict__ jacobiOmegaContactB,
		const uint32_t N_B,
		// destinations
		uint32_t* __restrict__ N_contactsB_ByBody,
		unsigned long long* __restrict__ N_contacts)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_B || jacobiOmegaContactB[i] <= 0.0f) { return; }
		atomicAdd(N_contacts, 1ull);
		if (diagElemContactB[i] <= 0.0f) { return; }

		// BR count contacts per movable body
		const uint64_t begin = offsetsBR[i];
		const uint64_t end = offsetsBR[i + 1];
		for (uint64_t k = begin; k < end; k++)
		{
			const uint32_t bodyIdx = bodyIdR[indicesBR[k]];
			if (massInvRB[bodyIdx] <= 0.0f) { continue; }

			// count each boundary particle once per movable rigid body
			bool counted = false;
			for (uint64_t k2 = begin; k2 < k && !counted; k2++) { counted = bodyIdR[indicesBR[k2]] == bodyIdx; }
			if (!counted) { atomicAdd(&N_contactsB_ByBody[bodyIdx], 1u); }
		}
	}

	__global__
	void K_RigidContactRelaxationB(
		const uint32_t* __restrict__ bodyIdR,
		const uint64_t* __restrict__ offsetsBR,
		const uint32_t* __restrict__ indicesBR,
		const float* __restrict__ diagElemContactB,
		const uint32_t* __restrict__ N_contactsB_ByBody,
		const uint32_t N_B,
		// destinations
		float* __restrict__ jacobiOmegaContactB)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_B || jacobiOmegaContactB[i] <= 0.0f || diagElemContactB[i] <= 0.0f) { return; }
		uint32_t N_maxContactsB = 0;

		// BR find the largest contact count
		for (uint64_t k = offsetsBR[i]; k < offsetsBR[i + 1]; k++)
		{
			N_maxContactsB = max(N_maxContactsB, N_contactsB_ByBody[bodyIdR[indicesBR[k]]]);
		}
		if (N_maxContactsB > 0) { jacobiOmegaContactB[i] /= N_maxContactsB; }
	}

	__global__
	void K_RigidContactPressureForces(
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ volR,
		const float* __restrict__ volB,
		const float* __restrict__ densityContactR,
		const float* __restrict__ densityContactB,
		const float* __restrict__ pressureContactR,
		const float* __restrict__ pressureContactB,
		const RigidBoundaryContactNeighbors contactNeighbors,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const uint32_t N_R,
		// destinations
		float* __restrict__ xForceContactR,
		float* __restrict__ yForceContactR,
		float* __restrict__ zForceContactR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		float fx = 0.0f, fy = 0.0f, fz = 0.0f;
		const float pi = pressureContactR[i] / (densityContactR[i] * densityContactR[i]);
		ForEachContactNeighbor(false, i, contactNeighbors,
			[&](const uint32_t j, const bool boundary)
			{
				const uint32_t nbrLocalIdx = boundary ? contactNeighbors.localIdxsB[j] : j;
				float xkg, ykg, zkg;
				const float weight = ContactKernel(
					xPosR[i] - (boundary ? xPosB[nbrLocalIdx] : xPosR[j]),
					yPosR[i] - (boundary ? yPosB[nbrLocalIdx] : yPosR[j]),
					zPosR[i] - (boundary ? zPosB[nbrLocalIdx] : zPosR[j]),
					particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, xkg, ykg, zkg);
				if (!(weight > 0.0f)) { return; }
				const float rho = boundary ? densityContactB[j] : densityContactR[j];
				const float pj = (boundary ? pressureContactB[j] : pressureContactR[j]) / (rho * rho);
				const float forceCoeff = -RIGID_CONTACT_VOLUME_FACTOR * volR[i]
					* RIGID_CONTACT_VOLUME_FACTOR * (boundary ? volB[nbrLocalIdx] : volR[j]) * (pi + pj);
				fx += forceCoeff * xkg; fy += forceCoeff * ykg; fz += forceCoeff * zkg;
			});
		xForceContactR[i] = fx; yForceContactR[i] = fy; zForceContactR[i] = fz;
	}

	__global__
	void K_RigidContactParticleVelocities(
		const float* __restrict__ xPosRelWorldR,
		const float* __restrict__ yPosRelWorldR,
		const float* __restrict__ zPosRelWorldR,
		const uint32_t* __restrict__ bodyIdR,
		const float* __restrict__ massInvRB,
		const float* __restrict__ iWorldInv00RB, const float* __restrict__ iWorldInv01RB, const float* __restrict__ iWorldInv02RB,
		const float* __restrict__ iWorldInv10RB, const float* __restrict__ iWorldInv11RB, const float* __restrict__ iWorldInv12RB,
		const float* __restrict__ iWorldInv20RB, const float* __restrict__ iWorldInv21RB, const float* __restrict__ iWorldInv22RB,
		const float* __restrict__ xForceContactRB,
		const float* __restrict__ yForceContactRB,
		const float* __restrict__ zForceContactRB,
		const float* __restrict__ xTorqueContactRB,
		const float* __restrict__ yTorqueContactRB,
		const float* __restrict__ zTorqueContactRB,
		const float timeStep,
		const uint32_t N_R,
		// destinations
		float* __restrict__ xVelContactR,
		float* __restrict__ yVelContactR,
		float* __restrict__ zVelContactR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		const uint32_t b = bodyIdR[i];
		const float tx = xTorqueContactRB[b], ty = yTorqueContactRB[b], tz = zTorqueContactRB[b];
		const float wx = iWorldInv00RB[b] * tx + iWorldInv01RB[b] * ty + iWorldInv02RB[b] * tz;
		const float wy = iWorldInv10RB[b] * tx + iWorldInv11RB[b] * ty + iWorldInv12RB[b] * tz;
		const float wz = iWorldInv20RB[b] * tx + iWorldInv21RB[b] * ty + iWorldInv22RB[b] * tz;
		const float rx = xPosRelWorldR[i], ry = yPosRelWorldR[i], rz = zPosRelWorldR[i];
		xVelContactR[i] = timeStep * (massInvRB[b] * xForceContactRB[b] + wy * rz - wz * ry);
		yVelContactR[i] = timeStep * (massInvRB[b] * yForceContactRB[b] + wz * rx - wx * rz);
		zVelContactR[i] = timeStep * (massInvRB[b] * zForceContactRB[b] + wx * ry - wy * rx);
	}

	__global__
	void K_RigidParticlePressureAccelerations(
		const float* __restrict__ xVelContactR,
		const float* __restrict__ yVelContactR,
		const float* __restrict__ zVelContactR,
		const float timeStepInv,
		const uint32_t N_R,
		// destinations
		float* __restrict__ xAccPressR,
		float* __restrict__ yAccPressR,
		float* __restrict__ zAccPressR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		xAccPressR[i] = xVelContactR[i] * timeStepInv;
		yAccPressR[i] = yVelContactR[i] * timeStepInv;
		zAccPressR[i] = zVelContactR[i] * timeStepInv;
	}

	__global__
	void K_RigidContactDensityError(
		const bool boundary,
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ volR,
		const float* __restrict__ volB,
		const float* __restrict__ xVelR,
		const float* __restrict__ yVelR,
		const float* __restrict__ zVelR,
		const float* __restrict__ source,
		const float* __restrict__ pressure,
		const float* __restrict__ diagonal,
		const RigidBoundaryContactNeighbors contactNeighbors,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float timeStep,
		const uint32_t N,
		// destinations
		float* __restrict__ error,
		double* __restrict__ partialErrorSums,
		uint32_t* __restrict__ errorFlags)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

		double sum = 0.0;
		if (i < N)
		{
			const float* xPos = boundary ? xPosB : xPosR;
			const float* yPos = boundary ? yPosB : yPosR;
			const float* zPos = boundary ? zPosB : zPosR;
			const uint32_t localIdx = boundary ? contactNeighbors.localIdxsB[i] : i;
			const float vx = boundary ? 0.0f : xVelR[i];
			const float vy = boundary ? 0.0f : yVelR[i];
			const float vz = boundary ? 0.0f : zVelR[i];
			float residual = source[i];
			ForEachContactNeighbor(boundary, i, contactNeighbors,
				[&](const uint32_t j, const bool neighborBoundary)
				{
					const uint32_t nbrLocalIdx = neighborBoundary ? contactNeighbors.localIdxsB[j] : j;
					float xkg, ykg, zkg;
					const float weight = ContactKernel(
						xPos[localIdx] - (neighborBoundary ? xPosB[nbrLocalIdx] : xPosR[j]),
						yPos[localIdx] - (neighborBoundary ? yPosB[nbrLocalIdx] : yPosR[j]),
						zPos[localIdx] - (neighborBoundary ? zPosB[nbrLocalIdx] : zPosR[j]),
						particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, xkg, ykg, zkg);
					if (!(weight > 0.0f)) { return; }
					const float dvx = (neighborBoundary ? 0.0f : xVelR[j]) - vx;
					const float dvy = (neighborBoundary ? 0.0f : yVelR[j]) - vy;
					const float dvz = (neighborBoundary ? 0.0f : zVelR[j]) - vz;
					const float divergence = timeStep * (dvx * xkg + dvy * ykg + dvz * zkg);
					residual -= RIGID_CONTACT_VOLUME_FACTOR * (neighborBoundary ? volB[nbrLocalIdx] : volR[j]) * divergence;
				});
			if (!isfinite(residual)) { atomicOr(errorFlags, RigidContactError_NonFiniteDensityError); }
			error[i] = residual;
			// skip contacts no pressure can resolve (only immovable bodies and boundaries involved)
			if (diagonal[i] > 0.0f)
			{
				// also release excess pressure when a contact separates
				sum = pressure[i] > 0.0f ? fabsf(residual) : fmaxf(residual, 0.0f);
			}
		}

		// reduce within each warp, then over the warps of the block in a fixed order
		for (uint32_t offset = 16u; offset > 0u; offset >>= 1u)
		{
			sum += __shfl_down_sync(0xffffffffu, sum, offset);
		}

		__shared__ double sSum[N_DEFAULT_BLOCK_SIZE / 32u];
		const uint32_t warpIdx = threadIdx.x / 32u;
		if (threadIdx.x % 32u == 0u) { sSum[warpIdx] = sum; }
		__syncthreads();

		if (threadIdx.x == 0u)
		{
			double out = 0.0;
			for (uint32_t w = 0; w < blockDim.x / 32u; w++) { out += sSum[w]; }
			partialErrorSums[blockIdx.x] = out;
		}
	}

	__global__
	void K_FinalizeRigidContactDensityError(
		const double* __restrict__ partialErrorSums,
		const uint32_t N_partials,
		double* __restrict__ errorSum)
	{
		const uint32_t tid = threadIdx.x;

		// each thread sums a fixed strided subset of the block partials
		double sum = 0.0;
		for (uint32_t partialIdx = tid; partialIdx < N_partials; partialIdx += blockDim.x)
		{
			sum += partialErrorSums[partialIdx];
		}

		// reduce within each warp, then over the warps of the block in a fixed order
		for (uint32_t offset = 16u; offset > 0u; offset >>= 1u)
		{
			sum += __shfl_down_sync(0xffffffffu, sum, offset);
		}

		__shared__ double sSum[N_DEFAULT_BLOCK_SIZE / 32u];
		const uint32_t warpIdx = tid / 32u;
		if (tid % 32u == 0u) { sSum[warpIdx] = sum; }
		__syncthreads();

		if (tid == 0u)
		{
			double out = 0.0;
			for (uint32_t w = 0; w < blockDim.x / 32u; w++) { out += sSum[w]; }
			*errorSum = out;
		}
	}

	__global__
	void K_RigidContactPressureRelaxedJacobi(
		const float* __restrict__ densityErrorContact,
		const float* __restrict__ diagElemContact,
		const float* __restrict__ jacobiOmegaContact,
		const uint32_t N,
		// destinations
		float* __restrict__ pressureContact,
		uint32_t* __restrict__ errorFlags)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N || !(diagElemContact[i] > 0.0f)) { return; }

		const float pressure = pressureContact[i] + jacobiOmegaContact[i] * densityErrorContact[i] / diagElemContact[i];
		if (!isfinite(pressure)) { atomicOr(errorFlags, RigidContactError_NonFinitePressure); }
		pressureContact[i] = fmaxf(0.0f, pressure);
	}

	__global__
	void K_RigidContactFrictionForces(
		const float* __restrict__ xPosR,
		const float* __restrict__ yPosR,
		const float* __restrict__ zPosR,
		const float* __restrict__ xPosB,
		const float* __restrict__ yPosB,
		const float* __restrict__ zPosB,
		const float* __restrict__ volR,
		const float* __restrict__ volB,
		const float* __restrict__ densityContactR,
		const float* __restrict__ densityContactB,
		const float* __restrict__ pressureContactR,
		const float* __restrict__ pressureContactB,
		const float* __restrict__ xVelPredR,
		const float* __restrict__ yVelPredR,
		const float* __restrict__ zVelPredR,
		const float* __restrict__ xVelContactR,
		const float* __restrict__ yVelContactR,
		const float* __restrict__ zVelContactR,
		const float* __restrict__ xPosRelWorldR,
		const float* __restrict__ yPosRelWorldR,
		const float* __restrict__ zPosRelWorldR,
		const uint32_t* __restrict__ bodyIdR,
		const float* __restrict__ massInvRB,
		const float* __restrict__ iWorldInv00RB, const float* __restrict__ iWorldInv01RB, const float* __restrict__ iWorldInv02RB,
		const float* __restrict__ iWorldInv10RB, const float* __restrict__ iWorldInv11RB, const float* __restrict__ iWorldInv12RB,
		const float* __restrict__ iWorldInv20RB, const float* __restrict__ iWorldInv21RB, const float* __restrict__ iWorldInv22RB,
		const float* __restrict__ jacobiOmegaContactR,
		const RigidBoundaryContactNeighbors contactNeighbors,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float frictionCoeff,
		const float timeStep,
		const uint32_t N_R,
		// destinations
		float* __restrict__ xForceContactR,
		float* __restrict__ yForceContactR,
		float* __restrict__ zForceContactR)
	{
		const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
		if (i >= N_R) { return; }

		// inverse effective mass of a rigid particle's body at the particle along a unit direction
		const auto massInvAlong = [&](const uint32_t k, const float ex, const float ey, const float ez)
		{
			const uint32_t b = bodyIdR[k];
			const float rx = xPosRelWorldR[k], ry = yPosRelWorldR[k], rz = zPosRelWorldR[k];
			const float tx = ry * ez - rz * ey, ty = rz * ex - rx * ez, tz = rx * ey - ry * ex;
			const float wx = iWorldInv00RB[b] * tx + iWorldInv01RB[b] * ty + iWorldInv02RB[b] * tz;
			const float wy = iWorldInv10RB[b] * tx + iWorldInv11RB[b] * ty + iWorldInv12RB[b] * tz;
			const float wz = iWorldInv20RB[b] * tx + iWorldInv21RB[b] * ty + iWorldInv22RB[b] * tz;
			return massInvRB[b] + tx * wx + ty * wy + tz * wz;
		};

		float fx = 0.0f, fy = 0.0f, fz = 0.0f;
		if (jacobiOmegaContactR[i] > 0.0f && massInvRB[bodyIdR[i]] > 0.0f)
		{
			const float pi = pressureContactR[i] / (densityContactR[i] * densityContactR[i]);
			const float volRest = RIGID_CONTACT_VOLUME_FACTOR * volR[i];
			ForEachContactNeighbor(false, i, contactNeighbors,
				[&](const uint32_t j, const bool boundary)
				{
					const uint32_t nbrLocalIdx = boundary ? contactNeighbors.localIdxsB[j] : j;
					const float dx = xPosR[i] - (boundary ? xPosB[nbrLocalIdx] : xPosR[j]);
					const float dy = yPosR[i] - (boundary ? yPosB[nbrLocalIdx] : yPosR[j]);
					const float dz = zPosR[i] - (boundary ? zPosB[nbrLocalIdx] : zPosR[j]);
					float xkg, ykg, zkg;
					const float weight = ContactKernel(dx, dy, dz,
						particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, xkg, ykg, zkg);
					if (!(weight > 0.0f)) { return; }

					// take the pressure force of the pair as its normal load
					const float rho = boundary ? densityContactB[j] : densityContactR[j];
					const float pj = (boundary ? pressureContactB[j] : pressureContactR[j]) / (rho * rho);
					const float neighborVolume = RIGID_CONTACT_VOLUME_FACTOR * (boundary ? volB[nbrLocalIdx] : volR[j]);
					const float normalForce = volRest * neighborVolume * (pi + pj) * sqrtf(xkg * xkg + ykg * ykg + zkg * zkg);
					const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
					if (!(normalForce > 0.0f) || !(dist > 0.0f)) { return; }

					// project the velocity relative to the neighbor onto the contact plane
					// (boundary particles rest)
					const float nx = dx / dist, ny = dy / dist, nz = dz / dist;
					const float vx = xVelPredR[i] + xVelContactR[i] - (boundary ? 0.0f : xVelPredR[j] + xVelContactR[j]);
					const float vy = yVelPredR[i] + yVelContactR[i] - (boundary ? 0.0f : yVelPredR[j] + yVelContactR[j]);
					const float vz = zVelPredR[i] + zVelContactR[i] - (boundary ? 0.0f : zVelPredR[j] + zVelContactR[j]);
					const float vn = vx * nx + vy * ny + vz * nz;
					const float vtx = vx - vn * nx, vty = vy - vn * ny, vtz = vz - vn * nz;
					const float vt = sqrtf(vtx * vtx + vty * vty + vtz * vtz);
					if (!(vt > 0.0f)) { return; }
					const float ex = vtx / vt, ey = vty / vt, ez = vtz / vt;

					// split the particle's share 1 / contact particles of its body by the neighbor's part of its contact density
					// (a movable neighbor limits the share to its own, adds the inverse effective mass of its body)
					float share = 2.0f * jacobiOmegaContactR[i] * neighborVolume * weight
						/ (densityContactR[i] - RIGID_CONTACT_VOLUME_FACTOR);
					float massInvT = massInvAlong(i, ex, ey, ez);
					if (!boundary && massInvRB[bodyIdR[j]] > 0.0f)
					{
						share = fminf(share, 2.0f * jacobiOmegaContactR[j] * volRest * weight
							/ (densityContactR[j] - RIGID_CONTACT_VOLUME_FACTOR));
						massInvT += massInvAlong(j, ex, ey, ez);
					}

					// cap the force where it stops the pair's share of the relative tangential velocity
					// (both sides of a pair compute the same force size)
					const float force = fminf(frictionCoeff * normalForce, share * vt / (timeStep * massInvT));
					fx -= force * ex; fy -= force * ey; fz -= force * ez;
				});
		}
		xForceContactR[i] = fx; yForceContactR[i] = fy; zForceContactR[i] = fz;
	}

	__global__
	void K_AddRigidContactLoads(
		const float* __restrict__ xForceContactRB,
		const float* __restrict__ yForceContactRB,
		const float* __restrict__ zForceContactRB,
		const float* __restrict__ xTorqueContactRB,
		const float* __restrict__ yTorqueContactRB,
		const float* __restrict__ zTorqueContactRB,
		const uint32_t N_RB,
		// destinations
		float* __restrict__ xForceRB,
		float* __restrict__ yForceRB,
		float* __restrict__ zForceRB,
		float* __restrict__ xTorqueRB,
		float* __restrict__ yTorqueRB,
		float* __restrict__ zTorqueRB)
	{
		const uint32_t bodyIdx = blockIdx.x * blockDim.x + threadIdx.x;
		if (bodyIdx >= N_RB) { return; }

		xForceRB[bodyIdx] += xForceContactRB[bodyIdx];
		yForceRB[bodyIdx] += yForceContactRB[bodyIdx];
		zForceRB[bodyIdx] += zForceContactRB[bodyIdx];
		xTorqueRB[bodyIdx] += xTorqueContactRB[bodyIdx];
		yTorqueRB[bodyIdx] += yTorqueContactRB[bodyIdx];
		zTorqueRB[bodyIdx] += zTorqueContactRB[bodyIdx];
	}

} // namespace GPU

// -------------------------------------------------------------------------------------------------
// --- [ kernel launchers ] ------------------------------------------------------------------------
// -------------------------------------------------------------------------------------------------

namespace GPU
{
	void Launch_UpdateRigidParticles(
		const uint32_t* bodyIdR,
		const float* xPosRelR, const float* yPosRelR, const float* zPosRelR,
		const float* xCMRB, const float* yCMRB, const float* zCMRB,
		const float* xVelRB, const float* yVelRB, const float* zVelRB,
		const float* xOmegaRB, const float* yOmegaRB, const float* zOmegaRB,
		const float* a00RB, const float* a01RB, const float* a02RB,
		const float* a10RB, const float* a11RB, const float* a12RB,
		const float* a20RB, const float* a21RB, const float* a22RB,
		const bool predicted,
		const uint32_t N_R, const uint32_t N_RB, cudaStream_t stream,
		// destinations
		float* xPosR, float* yPosR, float* zPosR,
		float* xVelR, float* yVelR, float* zVelR)
	{
		if (N_R == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_UpdateRigidParticles<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			bodyIdR, xPosRelR, yPosRelR, zPosRelR,
			xCMRB, yCMRB, zCMRB, xVelRB, yVelRB, zVelRB, xOmegaRB, yOmegaRB, zOmegaRB,
			a00RB, a01RB, a02RB, a10RB, a11RB, a12RB, a20RB, a21RB, a22RB,
			predicted, N_R, N_RB,
			xPosR, yPosR, zPosR, xVelR, yVelR, zVelR);

		GPU::CheckLastKernel("K_UpdateRigidParticles()");
	}

	void Launch_ClearRigidForcesAndAddGravity(
		const float* massRB,
		const float* massInvRB,
		const float xGravity, const float yGravity, const float zGravity,
		const float* xVelRB, const float* yVelRB, const float* zVelRB,
		const uint32_t* thrustAxisRB, const float* targetVelRB, const float* maxThrustAccelRB,
		const bool addThrust, const float timeStep,
		const uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xForceRB, float* yForceRB, float* zForceRB,
		float* xTorqueRB, float* yTorqueRB, float* zTorqueRB)
	{
		if (N_RB == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_RB + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_ClearRigidForcesAndAddGravity<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			massRB, massInvRB,
			xGravity, yGravity, zGravity,
			xVelRB, yVelRB, zVelRB,
			thrustAxisRB, targetVelRB, maxThrustAccelRB,
			addThrust, timeStep,
			N_RB,
			xForceRB, yForceRB, zForceRB,
			xTorqueRB, yTorqueRB, zTorqueRB);

		GPU::CheckLastKernel("K_ClearRigidForcesAndAddGravity()");
	}

	void Launch_AccumulateRigidParticleNonPressureForces(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xVelF, const float* yVelF, const float* zVelF,
		const float* xVelR, const float* yVelR, const float* zVelR,
		const float* volR,
		const uint16_t* nbrCountRF,
		const uint64_t* nbrChunkOffsetsRF,
		const uint32_t* nbrChunkBaseIdxRF,
		const uint8_t* nbrChunkFormatRF,
		const uint16_t* nbrListDelta16RF,
		const uint32_t* nbrListAbs32RF,
		const float particleSizeInvF,
		const float particleSizeSquF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float massF,
		const float viscosityB,
		const uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xForceR, float* yForceR, float* zForceR)
	{
		if (N_R == 0) { return; }
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_AccumulateRigidParticleNonPressureForces<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosR, yPosR, zPosR,
			xVelF, yVelF, zVelF, xVelR, yVelR, zVelR, volR,
			nbrCountRF, nbrChunkOffsetsRF, nbrChunkBaseIdxRF, nbrChunkFormatRF,
			nbrListDelta16RF, nbrListAbs32RF,
			particleSizeInvF, particleSizeSquF, kernelRadiusSqu, cubicSplineAlpha,
			massF, viscosityB, N_R, xForceR, yForceR, zForceR);
		GPU::CheckLastKernel("K_AccumulateRigidParticleNonPressureForces()");
	}

	void Launch_AccumulateRigidParticlePressureForces(
		const float* xPosF, const float* yPosF, const float* zPosF,
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* pressureF,
		const float* psiR,
		const uint16_t* nbrCountRF,
		const uint64_t* nbrChunkOffsetsRF,
		const uint32_t* nbrChunkBaseIdxRF,
		const uint8_t* nbrChunkFormatRF,
		const uint16_t* nbrListDelta16RF,
		const uint32_t* nbrListAbs32RF,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float restDensity,
		const float massF,
		const float pressGamma,
		const uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xForceR, float* yForceR, float* zForceR)
	{
		if (N_R == 0) { return; }
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_AccumulateRigidParticlePressureForces<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosF, yPosF, zPosF, xPosR, yPosR, zPosR, pressureF, psiR,
			nbrCountRF, nbrChunkOffsetsRF, nbrChunkBaseIdxRF, nbrChunkFormatRF,
			nbrListDelta16RF, nbrListAbs32RF,
			particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha,
			restDensity, massF, pressGamma, N_R, xForceR, yForceR, zForceR);
		GPU::CheckLastKernel("K_AccumulateRigidParticlePressureForces()");
	}

	void Launch_ReduceRigidParticleForces(
		const uint32_t* particleOffsetsR_ByBody,
		const uint32_t* particleLocalIdxsR_ByBody,
		const float* xPosRelR,
		const float* yPosRelR,
		const float* zPosRelR,
		const float* xForceR,
		const float* yForceR,
		const float* zForceR,
		const float* a00RB, const float* a01RB, const float* a02RB,
		const float* a10RB, const float* a11RB, const float* a12RB,
		const float* a20RB, const float* a21RB, const float* a22RB,
		const uint32_t N_RB,
		const uint32_t N_R,
		cudaStream_t stream,
		float* reducePartials,
		// destinations
		float* xForceRB, float* yForceRB, float* zForceRB,
		float* xTorqueRB, float* yTorqueRB, float* zTorqueRB)
	{
		if (N_RB == 0 || N_R == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_chunks = (N_R + N_RIGID_REDUCE_CHUNK_SIZE - 1u) / N_RIGID_REDUCE_CHUNK_SIZE;
		const uint32_t N_slots = N_chunks + N_RB;
		const uint32_t N_sharedBytes = 6u * N_BLOCK_SIZE * static_cast<uint32_t>(sizeof(float));

		K_ReduceRigidParticleForceChunks<<<N_chunks, N_BLOCK_SIZE, N_sharedBytes, stream>>>(
			particleOffsetsR_ByBody,
			particleLocalIdxsR_ByBody,
			xPosRelR,
			yPosRelR,
			zPosRelR,
			xForceR,
			yForceR,
			zForceR,
			a00RB, a01RB, a02RB,
			a10RB, a11RB, a12RB,
			a20RB, a21RB, a22RB,
			N_RB,
			N_slots,
			reducePartials);
		GPU::CheckLastKernel("K_ReduceRigidParticleForceChunks()");

		K_FinalizeRigidParticleForces<<<(N_RB + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			particleOffsetsR_ByBody,
			reducePartials,
			N_RB,
			N_slots,
			xForceRB, yForceRB, zForceRB,
			xTorqueRB, yTorqueRB, zTorqueRB);
		GPU::CheckLastKernel("K_FinalizeRigidParticleForces()");
	}

	uint32_t RigidReducePartialCount(const uint32_t N_R, const uint32_t N_RB)
	{
		return 6u * ((N_R + N_RIGID_REDUCE_CHUNK_SIZE - 1u) / N_RIGID_REDUCE_CHUNK_SIZE + N_RB);
	}

	void Launch_PredictRigidBodies(
		const float* xVelRB, const float* yVelRB, const float* zVelRB,
		const float* xOmegaRB, const float* yOmegaRB, const float* zOmegaRB,
		const float* xAngMomRB, const float* yAngMomRB, const float* zAngMomRB,
		const float* xForceRB, const float* yForceRB, const float* zForceRB,
		const float* xTorqueRB, const float* yTorqueRB, const float* zTorqueRB,
		const float* a00RB, const float* a01RB, const float* a02RB,
		const float* a10RB, const float* a11RB, const float* a12RB,
		const float* a20RB, const float* a21RB, const float* a22RB,
		const float* massInvRB, const float* stopTimeLeftRB,
		const uint32_t* thrustAxisRB, const float* targetVelRB, const float stepEndTime,
		const float* iBodyInv00RB, const float* iBodyInv01RB, const float* iBodyInv02RB,
		const float* iBodyInv10RB, const float* iBodyInv11RB, const float* iBodyInv12RB,
		const float* iBodyInv20RB, const float* iBodyInv21RB, const float* iBodyInv22RB,
		const float timeStep,
		const uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xVelPredRB, float* yVelPredRB, float* zVelPredRB,
		float* xOmegaPredRB, float* yOmegaPredRB, float* zOmegaPredRB,
		float* xAngMomPredRB, float* yAngMomPredRB, float* zAngMomPredRB)
	{
		if (N_RB == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_RB + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_PredictRigidBodies<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xVelRB, yVelRB, zVelRB,
			xOmegaRB, yOmegaRB, zOmegaRB,
			xAngMomRB, yAngMomRB, zAngMomRB,
			xForceRB, yForceRB, zForceRB,
			xTorqueRB, yTorqueRB, zTorqueRB,
			a00RB, a01RB, a02RB,
			a10RB, a11RB, a12RB,
			a20RB, a21RB, a22RB,
			massInvRB, stopTimeLeftRB,
			thrustAxisRB, targetVelRB, stepEndTime,
			iBodyInv00RB, iBodyInv01RB, iBodyInv02RB,
			iBodyInv10RB, iBodyInv11RB, iBodyInv12RB,
			iBodyInv20RB, iBodyInv21RB, iBodyInv22RB,
			timeStep,
			N_RB,
			xVelPredRB, yVelPredRB, zVelPredRB,
			xOmegaPredRB, yOmegaPredRB, zOmegaPredRB,
			xAngMomPredRB, yAngMomPredRB, zAngMomPredRB);

		GPU::CheckLastKernel("K_PredictRigidBodies()");
	}

	void Launch_IntegrateRigidBodies(
		const float* xVelPredRB, const float* yVelPredRB, const float* zVelPredRB,
		const float* xOmegaPredRB, const float* yOmegaPredRB, const float* zOmegaPredRB,
		const float* xAngMomPredRB, const float* yAngMomPredRB, const float* zAngMomPredRB,
		const float timeStep,
		const uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xCMRB, float* yCMRB, float* zCMRB,
		float* xVelRB, float* yVelRB, float* zVelRB,
		float* xOmegaRB, float* yOmegaRB, float* zOmegaRB,
		float* xAngMomRB, float* yAngMomRB, float* zAngMomRB,
		float* a00RB, float* a01RB, float* a02RB,
		float* a10RB, float* a11RB, float* a12RB,
		float* a20RB, float* a21RB, float* a22RB,
		float* stopTimeLeftRB)
	{
		if (N_RB == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_GRID_SIZE = (N_RB + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;

		K_IntegrateRigidBodies<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xVelPredRB, yVelPredRB, zVelPredRB,
			xOmegaPredRB, yOmegaPredRB, zOmegaPredRB,
			xAngMomPredRB, yAngMomPredRB, zAngMomPredRB,
			timeStep,
			N_RB,
			xCMRB, yCMRB, zCMRB,
			xVelRB, yVelRB, zVelRB,
			xOmegaRB, yOmegaRB, zOmegaRB,
			xAngMomRB, yAngMomRB, zAngMomRB,
			a00RB, a01RB, a02RB,
			a10RB, a11RB, a12RB,
			a20RB, a21RB, a22RB,
			stopTimeLeftRB);

		GPU::CheckLastKernel("K_IntegrateRigidBodies()");
	}

	struct ToUInt64
	{
		__host__ __device__ uint64_t operator()(const uint16_t count) const { return static_cast<uint64_t>(count); }
	};

	struct IsReferencedBoundaryParticle
	{
		__host__ __device__ uint32_t operator()(const uint32_t count) const { return count > 0u ? 1u : 0u; }
	};

	uint32_t Launch_CountRigidBoundaryNeighbors(
		const uint16_t* nbrCountRB,
		const uint64_t* nbrChunkOffsetsRB,
		const uint32_t* nbrChunkBaseIdxRB,
		const uint8_t* nbrChunkFormatRB,
		const uint16_t* nbrListDelta16RB,
		const uint32_t* nbrListAbs32RB,
		const uint32_t N_R, const uint32_t N_B,
		cudaStream_t stream,
		// destinations
		uint32_t* countsB, uint32_t* contactIdxsB)
	{
		if (N_R == 0 || N_B == 0) { return 0u; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		GPU::MemsetZero(countsB, N_B, stream);
		K_CountRigidBoundaryNeighbors<<<(N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			nbrCountRB, nbrChunkOffsetsRB, nbrChunkBaseIdxRB, nbrChunkFormatRB,
			nbrListDelta16RB, nbrListAbs32RB, N_R, countsB);
		GPU::CheckLastKernel("K_CountRigidBoundaryNeighbors()");

		// RB assign contact indices to boundary particles referenced by rigid neighbors
		const thrust::device_ptr<const uint32_t> beginCountsB = thrust::device_pointer_cast(countsB);
		thrust::transform_exclusive_scan(
			thrust::cuda::par.on(stream),
			beginCountsB, beginCountsB + N_B,
			thrust::device_pointer_cast(contactIdxsB),
			IsReferencedBoundaryParticle{}, 0u, thrust::plus<uint32_t>());

		uint32_t lastContactIdxB = 0;
		uint32_t lastCountB = 0;
		GPU::Copy_DeviceToHost(&lastContactIdxB, contactIdxsB + (N_B - 1), 1, stream);
		GPU::Copy_DeviceToHost(&lastCountB, countsB + (N_B - 1), 1, stream);
		GPU::StreamSync(stream);
		return lastContactIdxB + (lastCountB > 0u ? 1u : 0u);
	}

	void Launch_BuildRigidBoundaryNeighbors(
		const uint16_t* nbrCountRB,
		const uint64_t* nbrChunkOffsetsRB,
		const uint32_t* nbrChunkBaseIdxRB,
		const uint8_t* nbrChunkFormatRB,
		const uint16_t* nbrListDelta16RB,
		const uint32_t* nbrListAbs32RB,
		const uint32_t* countsB, const uint32_t* contactIdxsB,
		const uint32_t N_R, const uint32_t N_B, const uint32_t N_contactB, const uint64_t N_totalRB,
		cudaStream_t stream,
		// destinations
		uint64_t* offsetsRB, uint32_t* localIdxsB, uint32_t* indicesRB, uint64_t* offsetsBR, uint32_t* indicesBR,
		uint32_t* sortKeysBR)
	{
		if (N_contactB == 0) { return; }

		// RB start of each rigid particle's boundary contact indices
		const thrust::device_ptr<const uint16_t> beginCountsRB = thrust::device_pointer_cast(nbrCountRB);
		thrust::transform_exclusive_scan(
			thrust::cuda::par.on(stream),
			beginCountsRB, beginCountsRB + N_R,
			thrust::device_pointer_cast(offsetsRB),
			ToUInt64{}, uint64_t{ 0 }, thrust::plus<uint64_t>());

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		GPU::MemsetZero(offsetsBR + N_contactB, 1, stream);
		K_CompactRigidBoundaryNeighbors<<<(N_B + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			countsB, contactIdxsB, N_B, localIdxsB, offsetsBR);
		GPU::CheckLastKernel("K_CompactRigidBoundaryNeighbors()");
		const thrust::device_ptr<uint64_t> beginOffsetsBR = thrust::device_pointer_cast(offsetsBR);
		thrust::exclusive_scan(
			thrust::cuda::par.on(stream),
			beginOffsetsBR, beginOffsetsBR + (static_cast<uint64_t>(N_contactB) + 1),
			beginOffsetsBR);

		// BR build the reverse rigid-to-boundary neighbor list
		K_FillRigidBoundaryNeighbors<<<(N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			nbrCountRB, nbrChunkOffsetsRB, nbrChunkBaseIdxRB, nbrChunkFormatRB,
			nbrListDelta16RB, nbrListAbs32RB,
			offsetsRB, contactIdxsB, N_R, indicesRB, indicesBR, sortKeysBR);
		GPU::CheckLastKernel("K_FillRigidBoundaryNeighbors()");
		const thrust::device_ptr<uint32_t> beginSortKeysBR = thrust::device_pointer_cast(sortKeysBR);
		thrust::stable_sort_by_key(
			thrust::cuda::par.on(stream),
			beginSortKeysBR, beginSortKeysBR + N_totalRB,
			thrust::device_pointer_cast(indicesBR));
	}

	void Launch_RigidContactGeometry(
		const float* xPosRelR, const float* yPosRelR, const float* zPosRelR,
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const float* a00RB, const float* a01RB, const float* a02RB,
		const float* a10RB, const float* a11RB, const float* a12RB,
		const float* a20RB, const float* a21RB, const float* a22RB,
		const float* iBodyInv00RB, const float* iBodyInv01RB, const float* iBodyInv02RB,
		const float* iBodyInv10RB, const float* iBodyInv11RB, const float* iBodyInv12RB,
		const float* iBodyInv20RB, const float* iBodyInv21RB, const float* iBodyInv22RB,
		const uint32_t N_R,
		const uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xPosRelWorldR, float* yPosRelWorldR, float* zPosRelWorldR,
		float* iWorldInv00RB, float* iWorldInv01RB, float* iWorldInv02RB,
		float* iWorldInv10RB, float* iWorldInv11RB, float* iWorldInv12RB,
		float* iWorldInv20RB, float* iWorldInv21RB, float* iWorldInv22RB)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		if (N_RB > 0)
		{
			K_RigidContactGeometryBodies<<<(N_RB + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				massInvRB,
				a00RB, a01RB, a02RB, a10RB, a11RB, a12RB, a20RB, a21RB, a22RB,
				iBodyInv00RB, iBodyInv01RB, iBodyInv02RB,
				iBodyInv10RB, iBodyInv11RB, iBodyInv12RB,
				iBodyInv20RB, iBodyInv21RB, iBodyInv22RB,
				N_RB,
				iWorldInv00RB, iWorldInv01RB, iWorldInv02RB,
				iWorldInv10RB, iWorldInv11RB, iWorldInv12RB,
				iWorldInv20RB, iWorldInv21RB, iWorldInv22RB);
			GPU::CheckLastKernel("K_RigidContactGeometryBodies()");
		}
		if (N_R > 0)
		{
			K_RigidContactGeometryParticles<<<(N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				xPosRelR, yPosRelR, zPosRelR, bodyIdR,
				a00RB, a01RB, a02RB, a10RB, a11RB, a12RB, a20RB, a21RB, a22RB,
				N_R,
				xPosRelWorldR, yPosRelWorldR, zPosRelWorldR);
			GPU::CheckLastKernel("K_RigidContactGeometryParticles()");
		}
	}

	void Launch_RigidContactDensityAndDiagonal(
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volR,
		const float* volB,
		const float* xPosRelWorldR, const float* yPosRelWorldR, const float* zPosRelWorldR,
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const float* iWorldInv00RB, const float* iWorldInv01RB, const float* iWorldInv02RB,
		const float* iWorldInv10RB, const float* iWorldInv11RB, const float* iWorldInv12RB,
		const float* iWorldInv20RB, const float* iWorldInv21RB, const float* iWorldInv22RB,
		const RigidBoundaryContactNeighbors& contactNeighbors,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float timeStep,
		const uint32_t N_R,
		const uint32_t N_B,
		cudaStream_t stream,
		// destinations
		float* densityContactR,
		float* densityContactB,
		float* diagElemContactR,
		float* diagElemContactB,
		float* pressureContactR,
		float* pressureContactB,
		float* sourceTermContactR,
		float* sourceTermContactB,
		float* jacobiOmegaContactR,
		float* jacobiOmegaContactB,
		uint32_t* errorFlags)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		if (N_R > 0)
		{
			K_RigidContactDensityAndDiagonal<<<(N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				false,
				xPosR, yPosR, zPosR, xPosB, yPosB, zPosB, volR, volB,
				xPosRelWorldR, yPosRelWorldR, zPosRelWorldR,
				bodyIdR, massInvRB,
				iWorldInv00RB, iWorldInv01RB, iWorldInv02RB,
				iWorldInv10RB, iWorldInv11RB, iWorldInv12RB,
				iWorldInv20RB, iWorldInv21RB, iWorldInv22RB,
				contactNeighbors,
				particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, timeStep, N_R,
				densityContactR, diagElemContactR, pressureContactR, sourceTermContactR, jacobiOmegaContactR,
				errorFlags);
			GPU::CheckLastKernel("K_RigidContactDensityAndDiagonal()");
		}
		if (N_B > 0)
		{
			K_RigidContactDensityAndDiagonal<<<(N_B + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
				true,
				xPosR, yPosR, zPosR, xPosB, yPosB, zPosB, volR, volB,
				xPosRelWorldR, yPosRelWorldR, zPosRelWorldR,
				bodyIdR, massInvRB,
				iWorldInv00RB, iWorldInv01RB, iWorldInv02RB,
				iWorldInv10RB, iWorldInv11RB, iWorldInv12RB,
				iWorldInv20RB, iWorldInv21RB, iWorldInv22RB,
				contactNeighbors,
				particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, timeStep, N_B,
				densityContactB, diagElemContactB, pressureContactB, sourceTermContactB, jacobiOmegaContactB,
				errorFlags);
			GPU::CheckLastKernel("K_RigidContactDensityAndDiagonal()");
		}
	}

	void Launch_RigidContactRelaxation(
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const uint64_t* offsetsBR,
		const uint32_t* indicesBR,
		const float* diagElemContactB,
		const uint32_t N_R,
		const uint32_t N_RB,
		const uint32_t N_B,
		cudaStream_t stream,
		// destinations
		float* jacobiOmegaContactR,
		float* jacobiOmegaContactB,
		uint32_t* N_contactsR_ByBody,
		uint32_t* N_contactsB_ByBody,
		unsigned long long* N_contacts)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		GPU::MemsetZero(N_contacts, 1, stream);
		if (N_RB > 0 && N_R > 0)
		{
			const uint32_t N_GRID_SIZE_R = (N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
			GPU::MemsetZero(N_contactsR_ByBody, N_RB, stream);
			K_CountRigidContactsR<<<N_GRID_SIZE_R, N_BLOCK_SIZE, 0, stream>>>(
				bodyIdR, jacobiOmegaContactR, N_R,
				N_contactsR_ByBody, N_contacts);
			GPU::CheckLastKernel("K_CountRigidContactsR()");
			K_RigidContactRelaxationR<<<N_GRID_SIZE_R, N_BLOCK_SIZE, 0, stream>>>(
				bodyIdR, N_contactsR_ByBody, N_R,
				jacobiOmegaContactR);
			GPU::CheckLastKernel("K_RigidContactRelaxationR()");
		}
		if (N_B == 0) { return; }

		GPU::MemsetZero(N_contactsB_ByBody, N_RB, stream);
		const uint32_t N_GRID_SIZE = (N_B + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		K_CountRigidContactsB<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			bodyIdR, massInvRB, offsetsBR, indicesBR, diagElemContactB, jacobiOmegaContactB, N_B,
			N_contactsB_ByBody, N_contacts);
		GPU::CheckLastKernel("K_CountRigidContactsB()");

		// use the largest contact count for boundary particles shared by multiple bodies
		K_RigidContactRelaxationB<<<N_GRID_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			bodyIdR, offsetsBR, indicesBR, diagElemContactB, N_contactsB_ByBody, N_B,
			jacobiOmegaContactB);
		GPU::CheckLastKernel("K_RigidContactRelaxationB()");
	}

	void Launch_RigidContactPressureForces(
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volR,
		const float* volB,
		const float* densityContactR,
		const float* densityContactB,
		const float* pressureContactR,
		const float* pressureContactB,
		const RigidBoundaryContactNeighbors& contactNeighbors,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xForceContactR, float* yForceContactR, float* zForceContactR)
	{
		if (N_R == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		K_RigidContactPressureForces<<<(N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosR, yPosR, zPosR, xPosB, yPosB, zPosB, volR, volB,
			densityContactR, densityContactB, pressureContactR, pressureContactB,
			contactNeighbors,
			particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, N_R,
			xForceContactR, yForceContactR, zForceContactR);
		GPU::CheckLastKernel("K_RigidContactPressureForces()");
	}

	void Launch_RigidContactParticleVelocities(
		const float* xPosRelWorldR, const float* yPosRelWorldR, const float* zPosRelWorldR,
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const float* iWorldInv00RB, const float* iWorldInv01RB, const float* iWorldInv02RB,
		const float* iWorldInv10RB, const float* iWorldInv11RB, const float* iWorldInv12RB,
		const float* iWorldInv20RB, const float* iWorldInv21RB, const float* iWorldInv22RB,
		const float* xForceContactRB, const float* yForceContactRB, const float* zForceContactRB,
		const float* xTorqueContactRB, const float* yTorqueContactRB, const float* zTorqueContactRB,
		const float timeStep,
		const uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xVelContactR, float* yVelContactR, float* zVelContactR)
	{
		if (N_R == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		K_RigidContactParticleVelocities<<<(N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosRelWorldR, yPosRelWorldR, zPosRelWorldR, bodyIdR, massInvRB,
			iWorldInv00RB, iWorldInv01RB, iWorldInv02RB,
			iWorldInv10RB, iWorldInv11RB, iWorldInv12RB,
			iWorldInv20RB, iWorldInv21RB, iWorldInv22RB,
			xForceContactRB, yForceContactRB, zForceContactRB,
			xTorqueContactRB, yTorqueContactRB, zTorqueContactRB,
			timeStep, N_R,
			xVelContactR, yVelContactR, zVelContactR);
		GPU::CheckLastKernel("K_RigidContactParticleVelocities()");
	}

	void Launch_RigidParticlePressureAccelerations(
		const float* xVelContactR, const float* yVelContactR, const float* zVelContactR,
		const float timeStepInv,
		const uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xAccPressR, float* yAccPressR, float* zAccPressR)
	{
		if (N_R == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		K_RigidParticlePressureAccelerations<<<(N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xVelContactR, yVelContactR, zVelContactR, timeStepInv, N_R,
			xAccPressR, yAccPressR, zAccPressR);
		GPU::CheckLastKernel("K_RigidParticlePressureAccelerations()");
	}

	uint32_t RigidContactDensityErrorPartialCount(const uint32_t N_R, const uint32_t N_B)
	{
		return (N_R + N_DEFAULT_BLOCK_SIZE - 1u) / N_DEFAULT_BLOCK_SIZE
			+ (N_B + N_DEFAULT_BLOCK_SIZE - 1u) / N_DEFAULT_BLOCK_SIZE;
	}

	void Launch_RigidContactDensityError(
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volR,
		const float* volB,
		const float* xVelR, const float* yVelR, const float* zVelR,
		const float* sourceTermContactR,
		const float* sourceTermContactB,
		const float* pressureContactR,
		const float* pressureContactB,
		const float* diagElemContactR,
		const float* diagElemContactB,
		const RigidBoundaryContactNeighbors& contactNeighbors,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float timeStep,
		const uint32_t N_R,
		const uint32_t N_B,
		cudaStream_t stream,
		// destinations
		float* densityErrorContactR,
		float* densityErrorContactB,
		double* partialErrorSums,
		double* errorSum,
		uint32_t* errorFlags)
	{
		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		const uint32_t N_partialsR = (N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		const uint32_t N_partialsB = (N_B + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE;
		if (N_partialsR > 0)
		{
			K_RigidContactDensityError<<<N_partialsR, N_BLOCK_SIZE, 0, stream>>>(
				false,
				xPosR, yPosR, zPosR, xPosB, yPosB, zPosB, volR, volB, xVelR, yVelR, zVelR,
				sourceTermContactR, pressureContactR, diagElemContactR,
				contactNeighbors,
				particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, timeStep, N_R,
				densityErrorContactR, partialErrorSums, errorFlags);
			GPU::CheckLastKernel("K_RigidContactDensityError()");
		}
		if (N_partialsB > 0)
		{
			K_RigidContactDensityError<<<N_partialsB, N_BLOCK_SIZE, 0, stream>>>(
				true,
				xPosR, yPosR, zPosR, xPosB, yPosB, zPosB, volR, volB, xVelR, yVelR, zVelR,
				sourceTermContactB, pressureContactB, diagElemContactB,
				contactNeighbors,
				particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, timeStep, N_B,
				densityErrorContactB, partialErrorSums + N_partialsR, errorFlags);
			GPU::CheckLastKernel("K_RigidContactDensityError()");
		}

		// reduce the block partials on device and leave only the final sum for the host
		K_FinalizeRigidContactDensityError<<<1, N_BLOCK_SIZE, 0, stream>>>(
			partialErrorSums, N_partialsR + N_partialsB, errorSum);
		GPU::CheckLastKernel("K_FinalizeRigidContactDensityError()");
	}

	void Launch_RigidContactPressureRelaxedJacobi(
		const float* densityErrorContact,
		const float* diagElemContact,
		const float* jacobiOmegaContact,
		const uint32_t N,
		cudaStream_t stream,
		// destinations
		float* pressureContact,
		uint32_t* errorFlags)
	{
		if (N == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		K_RigidContactPressureRelaxedJacobi<<<(N + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			densityErrorContact, diagElemContact, jacobiOmegaContact, N, pressureContact, errorFlags);
		GPU::CheckLastKernel("K_RigidContactPressureRelaxedJacobi()");
	}

	void Launch_RigidContactFrictionForces(
		const float* xPosR, const float* yPosR, const float* zPosR,
		const float* xPosB, const float* yPosB, const float* zPosB,
		const float* volR,
		const float* volB,
		const float* densityContactR,
		const float* densityContactB,
		const float* pressureContactR,
		const float* pressureContactB,
		const float* xVelPredR, const float* yVelPredR, const float* zVelPredR,
		const float* xVelContactR, const float* yVelContactR, const float* zVelContactR,
		const float* xPosRelWorldR, const float* yPosRelWorldR, const float* zPosRelWorldR,
		const uint32_t* bodyIdR,
		const float* massInvRB,
		const float* iWorldInv00RB, const float* iWorldInv01RB, const float* iWorldInv02RB,
		const float* iWorldInv10RB, const float* iWorldInv11RB, const float* iWorldInv12RB,
		const float* iWorldInv20RB, const float* iWorldInv21RB, const float* iWorldInv22RB,
		const float* jacobiOmegaContactR,
		const RigidBoundaryContactNeighbors& contactNeighbors,
		const float particleSizeInvF,
		const float kernelRadiusSqu,
		const float cubicSplineAlpha,
		const float frictionCoeff,
		const float timeStep,
		const uint32_t N_R,
		cudaStream_t stream,
		// destinations
		float* xForceContactR, float* yForceContactR, float* zForceContactR)
	{
		if (N_R == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		K_RigidContactFrictionForces<<<(N_R + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xPosR, yPosR, zPosR, xPosB, yPosB, zPosB, volR, volB,
			densityContactR, densityContactB, pressureContactR, pressureContactB,
			xVelPredR, yVelPredR, zVelPredR,
			xVelContactR, yVelContactR, zVelContactR,
			xPosRelWorldR, yPosRelWorldR, zPosRelWorldR,
			bodyIdR, massInvRB,
			iWorldInv00RB, iWorldInv01RB, iWorldInv02RB,
			iWorldInv10RB, iWorldInv11RB, iWorldInv12RB,
			iWorldInv20RB, iWorldInv21RB, iWorldInv22RB,
			jacobiOmegaContactR,
			contactNeighbors,
			particleSizeInvF, kernelRadiusSqu, cubicSplineAlpha, frictionCoeff, timeStep, N_R,
			xForceContactR, yForceContactR, zForceContactR);
		GPU::CheckLastKernel("K_RigidContactFrictionForces()");
	}

	void Launch_AddRigidContactLoads(
		const float* xForceContactRB, const float* yForceContactRB, const float* zForceContactRB,
		const float* xTorqueContactRB, const float* yTorqueContactRB, const float* zTorqueContactRB,
		const uint32_t N_RB,
		cudaStream_t stream,
		// destinations
		float* xForceRB, float* yForceRB, float* zForceRB,
		float* xTorqueRB, float* yTorqueRB, float* zTorqueRB)
	{
		if (N_RB == 0) { return; }

		const uint32_t N_BLOCK_SIZE = N_DEFAULT_BLOCK_SIZE;
		K_AddRigidContactLoads<<<(N_RB + N_BLOCK_SIZE - 1) / N_BLOCK_SIZE, N_BLOCK_SIZE, 0, stream>>>(
			xForceContactRB, yForceContactRB, zForceContactRB,
			xTorqueContactRB, yTorqueContactRB, zTorqueContactRB,
			N_RB,
			xForceRB, yForceRB, zForceRB,
			xTorqueRB, yTorqueRB, zTorqueRB);
		GPU::CheckLastKernel("K_AddRigidContactLoads()");
	}

} // namespace GPU
