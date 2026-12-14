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

import "fmt"

// BlockVector stores one contiguous vector split into segments.
// offsets has length NumBlocks()+1, starts at 0, and is nondecreasing.
// Block i is Data[offsets[i]:offsets[i+1]] and aliases Data.
type BlockVector struct {
	Data    []float64
	offsets []int
}

func NewBlockVector(offsets []int) *BlockVector {
	off := copyOffsets(offsets)
	return &BlockVector{
		Data:    make([]float64, off[len(off)-1]),
		offsets: off,
	}
}

func (b *BlockVector) NumBlocks() int { return len(b.offsets) - 1 }

func (b *BlockVector) BlockSize(i int) int {
	b.checkBlock(i)
	return b.offsets[i+1] - b.offsets[i]
}

// Block returns a vector that shares storage with segment i.
func (b *BlockVector) Block(i int) *Vector {
	b.checkBlock(i)
	return &Vector{Data: b.Data[b.offsets[i]:b.offsets[i+1]]}
}

// AsVector returns the whole contiguous vector, sharing Data.
func (b *BlockVector) AsVector() *Vector {
	return &Vector{Data: b.Data}
}

func (b *BlockVector) checkBlock(i int) {
	if i < 0 || i >= b.NumBlocks() {
		panic(fmt.Sprintf("linalg: BlockVector block %d outside 0..%d", i, b.NumBlocks()-1))
	}
}

// BlockOperator applies a block matrix. Unset blocks contribute nothing.
// Offsets mark the start of each row and column block and follow the same
// rules as BlockVector. The square constructor uses one offset array for both.
type BlockOperator struct {
	rowOffsets []int
	colOffsets []int
	op         []Operator
	coef       []float64
	nCol       int
}

func NewBlockOperator(offsets []int) *BlockOperator {
	off := copyOffsets(offsets)
	n := len(off) - 1
	return &BlockOperator{
		rowOffsets: off,
		colOffsets: append([]int(nil), off...),
		op:         make([]Operator, n*n),
		coef:       make([]float64, n*n),
		nCol:       n,
	}
}

func (b *BlockOperator) Height() int { return b.rowOffsets[len(b.rowOffsets)-1] }

func (b *BlockOperator) Width() int { return b.colOffsets[len(b.colOffsets)-1] }

func (b *BlockOperator) NumRowBlocks() int { return len(b.rowOffsets) - 1 }

func (b *BlockOperator) NumColBlocks() int { return b.nCol }

// SetDiagonalBlock inserts op at (i, i) with coefficient 1.
func (b *BlockOperator) SetDiagonalBlock(i int, op Operator) {
	b.SetBlock(i, i, op, 1)
}

// SetBlock inserts op at (i, j), scaled by c when the operator is applied.
func (b *BlockOperator) SetBlock(i, j int, op Operator, c float64) {
	if op == nil {
		panic("linalg: BlockOperator.SetBlock: nil operator")
	}
	if i < 0 || i >= b.NumRowBlocks() || j < 0 || j >= b.nCol {
		panic(fmt.Sprintf("linalg: BlockOperator.SetBlock: block (%d, %d) outside %d x %d", i, j, b.NumRowBlocks(), b.nCol))
	}
	rows := b.rowOffsets[i+1] - b.rowOffsets[i]
	cols := b.colOffsets[j+1] - b.colOffsets[j]
	if op.Height() != rows || op.Width() != cols {
		panic(fmt.Sprintf("linalg: BlockOperator.SetBlock: operator is %d x %d, block is %d x %d", op.Height(), op.Width(), rows, cols))
	}
	b.op[i*b.nCol+j] = op
	b.coef[i*b.nCol+j] = c
}

// Mult overwrites y with the sum of the set blocks applied to x.
func (b *BlockOperator) Mult(x, y *Vector) {
	if x.Size() != b.Width() || y.Size() != b.Height() {
		panic("linalg: BlockOperator.Mult: vector sizes do not match the operator")
	}
	y.SetAll(0)
	nRow := b.NumRowBlocks()
	for iRow := 0; iRow < nRow; iRow++ {
		rs, re := b.rowOffsets[iRow], b.rowOffsets[iRow+1]
		rowN := re - rs
		if rowN == 0 {
			continue
		}
		yb := &Vector{Data: y.Data[rs:re]}
		tmp := NewVector(rowN)
		for jCol := 0; jCol < b.nCol; jCol++ {
			slot := iRow*b.nCol + jCol
			op := b.op[slot]
			c := b.coef[slot]
			if op == nil || c == 0 {
				continue
			}
			cs, ce := b.colOffsets[jCol], b.colOffsets[jCol+1]
			xb := &Vector{Data: x.Data[cs:ce]}
			op.Mult(xb, tmp)
			yb.Add(c, tmp)
		}
	}
}

func copyOffsets(offsets []int) []int {
	if len(offsets) < 2 {
		panic("linalg: block offsets must have length at least 2")
	}
	if offsets[0] != 0 {
		panic("linalg: block offsets must start at 0")
	}
	for i := 1; i < len(offsets); i++ {
		if offsets[i] < offsets[i-1] {
			panic("linalg: block offsets must be nondecreasing")
		}
	}
	off := make([]int, len(offsets))
	copy(off, offsets)
	return off
}
