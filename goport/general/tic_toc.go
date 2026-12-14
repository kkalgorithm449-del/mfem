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

import "time"

// TicToc measures elapsed wall time. It follows StopWatch in general/tic_toc.hpp:
// Start does not clear accumulated time, a second Start while running is ignored,
// and Stop while already stopped is ignored. Elapsed includes a running interval.
type TicToc struct {
	running bool
	start   time.Time
	elapsed time.Duration
}

// Start begins timing. Accumulated time is kept. A start that is already
// running does nothing.
func (t *TicToc) Start() {
	if t.running {
		return
	}
	t.start = time.Now()
	t.running = true
}

// Stop ends the current interval and adds it to the accumulated time.
func (t *TicToc) Stop() {
	if !t.running {
		return
	}
	t.elapsed += time.Since(t.start)
	t.running = false
}

// Elapsed returns the accumulated time, including the interval since Start
// when the timer is running.
func (t *TicToc) Elapsed() time.Duration {
	if t == nil {
		return 0
	}
	if t.running {
		return t.elapsed + time.Since(t.start)
	}
	return t.elapsed
}

// Clear sets the accumulated time to zero. A running timer keeps running
// and its start is moved to now.
func (t *TicToc) Clear() {
	t.elapsed = 0
	if t.running {
		t.start = time.Now()
	}
}
