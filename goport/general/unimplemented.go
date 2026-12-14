// Copyright (c) 2010-2025, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

package general

// Unimplemented names public entry points in MFEM general/ that only call
// CUDA, HIP, OCCA, RAJA, Umpire, Enzyme, ADIOS2, or tinyxml2. They are not
// ported. Device loops run on the CPU through ForAll.
var Unimplemented = []string{
	// CUDA runtime, general/cuda.hpp, and the CUDA forall wrappers.
	"mfem_cuda_error",
	"CuMemAlloc",
	"CuMallocManaged",
	"CuMemAllocHostPinned",
	"CuMemFree",
	"CuMemFreeHostPinned",
	"CuMemcpyHtoD",
	"CuMemcpyHtoDAsync",
	"CuMemcpyDtoD",
	"CuMemcpyDtoDAsync",
	"CuMemcpyDtoH",
	"CuMemcpyDtoHAsync",
	"CuCheckLastError",
	"CuGetDeviceCount",
	"CuWrap1D",
	"CuWrap2D",
	"CuWrap3D",

	// HIP runtime, general/hip.hpp, and the HIP forall wrappers.
	"mfem_hip_error",
	"HipMemAlloc",
	"HipMallocManaged",
	"HipMemAllocHostPinned",
	"HipMemFree",
	"HipMemFreeHostPinned",
	"HipMemcpyHtoD",
	"HipMemcpyHtoDAsync",
	"HipMemcpyDtoD",
	"HipMemcpyDtoDAsync",
	"HipMemcpyDtoH",
	"HipMemcpyDtoHAsync",
	"HipCheckLastError",
	"HipGetDeviceCount",
	"HipWrap1D",
	"HipWrap2D",
	"HipWrap3D",

	// OCCA, general/occa.hpp.
	"OccaDev",
	"OccaMemoryWrap",
	"OccaMemoryRead",
	"OccaMemoryWrite",
	"OccaMemoryReadWrite",
	"DeviceCanUseOcca",

	// RAJA kernels in general/forall.hpp. They are compiled only when RAJA is enabled.
	"RajaCuWrap1D",
	"RajaCuWrap2D",
	"RajaCuWrap3D",
	"RajaHipWrap1D",
	"RajaHipWrap2D",
	"RajaHipWrap3D",
	"RajaOmpWrap",
	"RajaOmpWrap2D",
	"RajaOmpWrap3D",
	"RajaSeqWrap",

	// Enzyme automatic differentiation, general/enzyme.hpp.
	"__enzyme_autodiff",
	"__enzyme_fwddiff",

	// ADIOS2 stream, general/adios2stream.hpp.
	"adios2stream",
	"adios2stream::SetParameters",
	"adios2stream::SetParameter",
	"adios2stream::BeginStep",
	"adios2stream::EndStep",
	"adios2stream::SetTime",
	"adios2stream::SetCycle",
	"adios2stream::SetRefinementLevel",
	"adios2stream::CurrentStep",
	"adios2stream::Close",

	// Umpire allocator names, general/mem_manager.hpp.
	"MemoryManager::SetUmpireHostAllocatorName",
	"MemoryManager::SetUmpireDeviceAllocatorName",
	"MemoryManager::SetUmpireDevice2AllocatorName",
	"MemoryManager::GetUmpireHostAllocatorName",
	"MemoryManager::GetUmpireDeviceAllocatorName",
	"MemoryManager::GetUmpireDevice2AllocatorName",

	// tinyxml2, general/tinyxml2.h. The bundled XML parser is not ported.
	"tinyxml2::XMLDocument::LoadFile",
	"tinyxml2::XMLDocument::SaveFile",
	"tinyxml2::XMLDocument::Parse",
}
