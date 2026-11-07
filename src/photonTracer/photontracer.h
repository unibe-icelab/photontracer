// This source code is licensed under the BSD-3 license found in the LICENSE file in the root directory of this source tree.
// © 2024-2026, University of Bern, Space Research and Planetary Sciences, Physics Institute, Rafael Ottersberg

#include <cstdint>
#include <vector>
#include <string>
#include "portable_math.h"
#include "materials.h"
#include "launch_types.h"
#pragma once

enum GeometryType
{
    MESH,
    MESH_INSTANCED,
};

/// Random number generator of the ray tracing kernels
enum class RandomNumberGenerator
{
    PCG32,     ///< default
    MRG32K3A, ///< curand's MRG32k3a, as in the 1.0 releases (CUDA only)
};

enum LengthUnit
{
    MICRO_METER,
    MILLI_METER,
    METER
};


struct InputParameters
{
    unsigned int numberOfRays;
    float4 stokesVector;             // Stokes vector: [I, Q, U, V]
    float3 qMinusAxisSeed;           // Q- axis seed for the Stokes vector
    unsigned int maxScatteringCount; // Maximum scatteringCount for ray tracing; if 0, no limit
    unsigned int initSeed;
    bool useComplexFresnel;
    GeometryType geometryType;
    float lengthScale;
    uint64_t handle; // OptiX traversable handle; other backends do not use it
    RayGeneratorType rayGeneratorType;
    RayGeneratorData rayGeneratorData;
    DeviceOutputBuffers deviceOutputBuffers;
    uint32_t outputFlags;
    uint32_t healpixNside;
    uint32_t healpixBinCount;
    uint32_t numberOfMaterials; // row length of the MEDIUM_PATH_LENGTH buffer
    TraceParams trace;
};

struct InputParametersSampleDensity
{
    unsigned int numberOfRays;
    unsigned int initSeed;
    float3 boxMin;
    float3 boxMax;
    uint64_t handle; // OptiX traversable handle; other backends do not use it
    int32_t *intersectionCountBuffer;
};

struct RayGenData
{
    // No data needed
};

struct MissData
{
    // No data needed
};


struct HitGroupDataDensity
{
    // No data needed
};