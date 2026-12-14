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

package algorithms

// Skipped C++ sources. Each filename is a string constant. Nothing in this
// package calls into these files. libCEED, moonolith, GSLIB, the tensor
// partial-assembly kernels, multigrid, DG mass inversion, restriction
// operators, the full NonlinearForm, Kelly and ZZ estimators, and the TMOP
// metric table other than the scalar formula of metric 001 are not run.
const (
	SkipNonlinearForm          = "fem/nonlinearform.cpp"
	SkipNonlinearFormHeader    = "fem/nonlinearform.hpp"
	SkipNonlinearFormExt       = "fem/nonlinearform_ext.cpp"
	SkipNonlinearFormExtHeader = "fem/nonlinearform_ext.hpp"
	SkipEstimators             = "fem/estimators.cpp"
	SkipEstimatorsHeader       = "fem/estimators.hpp"
	SkipTransfer               = "fem/transfer.cpp"
	SkipTransferHeader         = "fem/transfer.hpp"
	SkipRestriction            = "fem/restriction.cpp"
	SkipRestrictionHeader      = "fem/restriction.hpp"
	SkipTMOPHeader             = "fem/tmop.hpp"
	SkipTMOP                   = "fem/tmop.cpp"
	SkipTMOPAMR                = "fem/tmop_amr.cpp"
	SkipTMOPAMRHeader          = "fem/tmop_amr.hpp"
	SkipTMOPTools              = "fem/tmop_tools.cpp"
	SkipTMOPToolsHeader        = "fem/tmop_tools.hpp"
	SkipTMOPMetric002          = "fem/tmop/metrics/002.cpp"
	SkipTMOPMetric007          = "fem/tmop/metrics/007.cpp"
	SkipTMOPMetric056          = "fem/tmop/metrics/056.cpp"
	SkipTMOPMetric077          = "fem/tmop/metrics/077.cpp"
	SkipTMOPMetric080          = "fem/tmop/metrics/080.cpp"
	SkipTMOPMetric094          = "fem/tmop/metrics/094.cpp"
	SkipTMOPMetric302          = "fem/tmop/metrics/302.cpp"
	SkipTMOPMetric303          = "fem/tmop/metrics/303.cpp"
	SkipTMOPMetric315          = "fem/tmop/metrics/315.cpp"
	SkipTMOPMetric318          = "fem/tmop/metrics/318.cpp"
	SkipTMOPMetric321          = "fem/tmop/metrics/321.cpp"
	SkipTMOPMetric332          = "fem/tmop/metrics/332.cpp"
	SkipTMOPMetric338          = "fem/tmop/metrics/338.cpp"
	SkipQuadInterpolator       = "fem/quadinterpolator.cpp"
	SkipQuadInterpolatorHeader = "fem/quadinterpolator.hpp"
	SkipQuadInterpolatorFace   = "fem/quadinterpolator_face.cpp"
	SkipQuadInterpolatorFaceH  = "fem/quadinterpolator_face.hpp"
	SkipMultigrid              = "fem/multigrid.cpp"
	SkipMultigridHeader        = "fem/multigrid.hpp"
	SkipDGMassInv              = "fem/dgmassinv.cpp"
	SkipDGMassInvHeader        = "fem/dgmassinv.hpp"
	SkipDGMassInvKernels       = "fem/dgmassinv_kernels.hpp"
	SkipDiffusionPAKernel      = "fem/integ/bilininteg_diffusion_kernels.hpp"
	SkipLibCEED                = "fem/ceed/interface/ceed.hpp"
	SkipLibCEEDDiffusion       = "fem/ceed/integrators/diffusion/diffusion.cpp"
	SkipLibCEEDDiffusionHeader = "fem/ceed/integrators/diffusion/diffusion.hpp"
	SkipGSLIB                  = "fem/gslib.cpp"
	SkipGSLIBHeader            = "fem/gslib.hpp"
	SkipMoonolithTransfer      = "fem/moonolith/transfer.cpp"
	SkipMoonolithTransferH     = "fem/moonolith/transfer.hpp"
)

// Unimplemented lists the skipped C++ filenames. Metric 001, the Schur
// complement, the scalar Newton update, the centroid L2 norm, order-1 H1
// prolongation, the triangle diffusion matvec, and partial assembly of that
// operator on a triangle mesh are implemented and are not in this list.
var Unimplemented = []string{
	SkipNonlinearForm,
	SkipNonlinearFormHeader,
	SkipNonlinearFormExt,
	SkipNonlinearFormExtHeader,
	SkipEstimators,
	SkipEstimatorsHeader,
	SkipTransfer,
	SkipTransferHeader,
	SkipRestriction,
	SkipRestrictionHeader,
	SkipTMOPHeader,
	SkipTMOP,
	SkipTMOPAMR,
	SkipTMOPAMRHeader,
	SkipTMOPTools,
	SkipTMOPToolsHeader,
	SkipTMOPMetric002,
	SkipTMOPMetric007,
	SkipTMOPMetric056,
	SkipTMOPMetric077,
	SkipTMOPMetric080,
	SkipTMOPMetric094,
	SkipTMOPMetric302,
	SkipTMOPMetric303,
	SkipTMOPMetric315,
	SkipTMOPMetric318,
	SkipTMOPMetric321,
	SkipTMOPMetric332,
	SkipTMOPMetric338,
	SkipQuadInterpolator,
	SkipQuadInterpolatorHeader,
	SkipQuadInterpolatorFace,
	SkipQuadInterpolatorFaceH,
	SkipMultigrid,
	SkipMultigridHeader,
	SkipDGMassInv,
	SkipDGMassInvHeader,
	SkipDGMassInvKernels,
	SkipDiffusionPAKernel,
	SkipLibCEED,
	SkipLibCEEDDiffusion,
	SkipLibCEEDDiffusionHeader,
	SkipGSLIB,
	SkipGSLIBHeader,
	SkipMoonolithTransfer,
	SkipMoonolithTransferH,
}
