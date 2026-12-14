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

import "math"

// Vector is a dense host vector. Data is zero filled by NewVector.
type Vector struct {
	Data []float64
}

func NewVector(n int) *Vector {
	return &Vector{Data: make([]float64, n)}
}

func (v *Vector) Size() int { return len(v.Data) }

func (v *Vector) At(i int) float64 { return v.Data[i] }

func (v *Vector) Set(i int, x float64) { v.Data[i] = x }

func (v *Vector) SetAll(x float64) {
	for i := range v.Data {
		v.Data[i] = x
	}
}

func (v *Vector) Scale(a float64) {
	for i := range v.Data {
		v.Data[i] *= a
	}
}

func (v *Vector) Dot(other *Vector) float64 {
	if v.Size() != other.Size() {
		panic("linalg: Vector.Dot: size mismatch")
	}
	var s float64
	for i := range v.Data {
		s += v.Data[i] * other.Data[i]
	}
	return s
}

func (v *Vector) Norml2() float64 {
	return math.Sqrt(v.Dot(v))
}

// Add sets v += alpha * other.
func (v *Vector) Add(alpha float64, other *Vector) {
	if v.Size() != other.Size() {
		panic("linalg: Vector.Add: size mismatch")
	}
	for i := range v.Data {
		v.Data[i] += alpha * other.Data[i]
	}
}

func (v *Vector) Copy() *Vector {
	out := NewVector(v.Size())
	copy(out.Data, v.Data)
	return out
}
