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

package linalg

// ODEFunc evaluates y' = f(t, y) and writes the derivative into dydt.
type ODEFunc func(t float64, y, dydt *Vector)

// ForwardEuler is the classical forward Euler method from ode.hpp:
//
//	y <- y + dt * f(t, y), then t <- t + dt.
type ForwardEuler struct {
	F    ODEFunc
	dxdt *Vector
}

// Step advances y by one forward Euler step and returns the new time.
func (s *ForwardEuler) Step(y *Vector, t, dt float64) float64 {
	if s.F == nil {
		panic("linalg: ForwardEuler: nil ODE function")
	}
	if s.dxdt == nil || s.dxdt.Size() != y.Size() {
		s.dxdt = NewVector(y.Size())
	}
	s.F(t, y, s.dxdt)
	y.Add(dt, s.dxdt)
	return t + dt
}

// RK4 is the classical explicit fourth-order Runge-Kutta method.
// One step follows RK4Solver::Step:
//
//	k1 = f(t, y)
//	k2 = f(t + dt/2, y + dt/2 k1)
//	k3 = f(t + dt/2, y + dt/2 k2)
//	k4 = f(t + dt, y + dt k3)
//	y  <- y + dt (k1/6 + k2/3 + k3/3 + k4/6)
type RK4 struct {
	F    ODEFunc
	y, k *Vector
	z    *Vector
}

// Step advances y by one classical RK4 step and returns the new time.
func (s *RK4) Step(x *Vector, t, dt float64) float64 {
	if s.F == nil {
		panic("linalg: RK4: nil ODE function")
	}
	n := x.Size()
	if s.y == nil || s.y.Size() != n {
		s.y = NewVector(n)
		s.k = NewVector(n)
		s.z = NewVector(n)
	}
	s.F(t, x, s.k)
	for i := 0; i < n; i++ {
		s.y.Data[i] = x.Data[i] + (dt/2)*s.k.Data[i]
		s.z.Data[i] = x.Data[i] + (dt/6)*s.k.Data[i]
	}
	s.F(t+dt/2, s.y, s.k)
	for i := 0; i < n; i++ {
		s.y.Data[i] = x.Data[i] + (dt/2)*s.k.Data[i]
		s.z.Data[i] += (dt / 3) * s.k.Data[i]
	}
	s.F(t+dt/2, s.y, s.k)
	for i := 0; i < n; i++ {
		s.y.Data[i] = x.Data[i] + dt*s.k.Data[i]
		s.z.Data[i] += (dt / 3) * s.k.Data[i]
	}
	s.F(t+dt, s.y, s.k)
	for i := 0; i < n; i++ {
		x.Data[i] = s.z.Data[i] + (dt/6)*s.k.Data[i]
	}
	return t + dt
}
