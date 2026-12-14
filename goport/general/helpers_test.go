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

import (
	"bytes"
	"math"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestErrorfDoesNotAbort(t *testing.T) {
	err := Errorf("unknown geometry type: %d", 9)
	if err == nil {
		t.Fatal("nil error")
	}
	if err.Error() != "unknown geometry type: 9" {
		t.Fatalf("message %q", err.Error())
	}
}

func TestTicToc(t *testing.T) {
	var sw TicToc
	if sw.Elapsed() != 0 {
		t.Fatal("zero elapsed")
	}
	sw.Stop()
	if sw.Elapsed() != 0 {
		t.Fatal("stop while stopped")
	}

	sw.Start()
	time.Sleep(5 * time.Millisecond)
	sw.Start() // ignored while running, so both sleeps accumulate
	time.Sleep(5 * time.Millisecond)
	sw.Stop()
	got := sw.Elapsed()
	if got < 8*time.Millisecond {
		t.Fatalf("elapsed %s, want at least 8ms", got)
	}
	if sw.Elapsed() != got {
		t.Fatal("stopped timer changed")
	}

	sw.Start()
	time.Sleep(5 * time.Millisecond)
	sw.Stop()
	if sw.Elapsed() <= got {
		t.Fatalf("second interval did not accumulate: %s then %s", got, sw.Elapsed())
	}

	sw.Clear()
	if sw.Elapsed() != 0 {
		t.Fatalf("clear left %s", sw.Elapsed())
	}
}

func TestForAll(t *testing.T) {
	var got []int
	ForAll(4, func(i int) { got = append(got, i) })
	mustInts(t, got, []int{0, 1, 2, 3})

	sum := 0
	ForAll(0, func(i int) { sum += i })
	ForAll(-1, func(i int) { sum += 1 })
	ForAll(3, nil)
	if sum != 0 {
		t.Fatalf("sum = %d", sum)
	}
}

func TestUnimplementedList(t *testing.T) {
	need := []string{
		"CuMemAlloc",
		"HipMemAlloc",
		"OccaDev",
		"RajaSeqWrap",
		"__enzyme_autodiff",
		"adios2stream",
		"MemoryManager::SetUmpireHostAllocatorName",
		"tinyxml2::XMLDocument::LoadFile",
	}
	for _, name := range need {
		if !slices.Contains(Unimplemented, name) {
			t.Fatalf("missing %s", name)
		}
	}
	for _, name := range []string{"ForAll", "Table", "PairHash", "Stable3D"} {
		if slices.Contains(Unimplemented, name) {
			t.Fatalf("%s should be implemented", name)
		}
	}
}

func TestSortPairsAndTriples(t *testing.T) {
	pairs := []Pair[int, int]{{3, 0}, {1, 9}, {2, -1}, {1, 4}}
	orig := append([]Pair[int, int](nil), pairs...)
	SortPairs(pairs)
	ones := make([]int, len(pairs))
	for i, p := range pairs {
		ones[i] = p.One
	}
	mustInts(t, ones, []int{1, 1, 2, 3})
	if !sameIntPairs(pairs, orig) {
		t.Fatalf("sort dropped a pair: %v", pairs)
	}
	if !PairEqual(Pair[int, string]{1, "a"}, Pair[int, string]{1, "b"}) {
		t.Fatal("PairEqual ignored the second field")
	}
	if PairEqual(Pair[int, int]{1, 2}, Pair[int, int]{2, 2}) {
		t.Fatal("PairEqual matched different first fields")
	}

	triples := []Triple[int, int, int]{
		{1, 2, 3},
		{1, 1, 9},
		{0, 5, 5},
		{1, 2, 1},
	}
	SortTriples(triples)
	want := []Triple[int, int, int]{
		{0, 5, 5},
		{1, 1, 9},
		{1, 2, 1},
		{1, 2, 3},
	}
	if !slices.Equal(triples, want) {
		t.Fatalf("got %v, want %v", triples, want)
	}
}

func sameIntPairs(a, b []Pair[int, int]) bool {
	if len(a) != len(b) {
		return false
	}
	used := make([]bool, len(b))
	for _, p := range a {
		found := false
		for i, q := range b {
			if !used[i] && p == q {
				used[i] = true
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func TestBinaryIORoundTrip(t *testing.T) {
	var buf bytes.Buffer
	values := []int{0, 1, -1, 42, math.MinInt64, math.MaxInt64}
	floats := []float64{0, 1, -0.5, math.Pi, -math.Pi}
	for _, v := range values {
		if err := WriteInt(&buf, v); err != nil {
			t.Fatal(err)
		}
	}
	for _, v := range floats {
		if err := WriteFloat64(&buf, v); err != nil {
			t.Fatal(err)
		}
	}
	r := bytes.NewReader(buf.Bytes())
	for _, want := range values {
		got, err := ReadInt(r)
		if err != nil || got != want {
			t.Fatalf("int %d: got %d, %v", want, got, err)
		}
	}
	for _, want := range floats {
		got, err := ReadFloat64(r)
		if err != nil || got != want {
			t.Fatalf("float %v: got %v, %v", want, got, err)
		}
	}
	if _, err := ReadInt(r); err == nil {
		t.Fatal("read past end returned nil error")
	}

	var one bytes.Buffer
	if err := WriteInt(&one, 1); err != nil {
		t.Fatal(err)
	}
	mustBytes(t, one.Bytes(), []byte{0, 0, 0, 0, 0, 0, 0, 1})
	var fone bytes.Buffer
	if err := WriteFloat64(&fone, 1); err != nil {
		t.Fatal(err)
	}
	mustBytes(t, fone.Bytes(), []byte{0x3f, 0xf0, 0, 0, 0, 0, 0, 0})

	raw := []byte("hello")
	var b64 bytes.Buffer
	if err := WriteBase64(&b64, raw); err != nil {
		t.Fatal(err)
	}
	if b64.String() != "aGVsbG8=" {
		t.Fatalf("base64 %q", b64.String())
	}
	decoded, err := DecodeBase64([]byte("aGVs bG8=\n"))
	if err != nil {
		t.Fatal(err)
	}
	if string(decoded) != "hello" {
		t.Fatalf("decoded %q", decoded)
	}
	if NumBase64Chars(0) != 0 || NumBase64Chars(1) != 4 || NumBase64Chars(3) != 4 || NumBase64Chars(4) != 8 {
		t.Fatalf("NumBase64Chars %d %d %d %d", NumBase64Chars(0), NumBase64Chars(1), NumBase64Chars(3), NumBase64Chars(4))
	}
}

func mustBytes(t *testing.T, got, want []byte) {
	t.Helper()
	if !bytes.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestGLVisWriter(t *testing.T) {
	mesh := "MFEM mesh v1.0\n\ndimension\n2\n"
	w := NewGLVisWriter()
	if err := w.Solution(mesh, "H1_2D_P1", 1, 0, []float64{0, 1.0 / 12.0, 0.5}); err != nil {
		t.Fatal(err)
	}
	if err := w.Keys("rRjl"); err != nil {
		t.Fatal(err)
	}
	text := w.String()
	wantHead := "solution\n" + mesh +
		"FiniteElementSpace\n" +
		"FiniteElementCollection: H1_2D_P1\n" +
		"VDim: 1\n" +
		"Ordering: 0\n" +
		"\n"
	if !strings.HasPrefix(text, wantHead) {
		t.Fatalf("header:\n%s", text)
	}
	if !strings.HasSuffix(text, "keys rRjl\n") {
		t.Fatalf("keys missing:\n%s", text)
	}
	body := strings.TrimSuffix(strings.TrimPrefix(text, wantHead), "keys rRjl\n")
	lines := strings.Split(strings.TrimSuffix(body, "\n"), "\n")
	if len(lines) != 3 || lines[0] != "0" || lines[1] != "0.083333333" || lines[2] != "0.5" {
		t.Fatalf("values %q", lines)
	}
	// The writer only fills a buffer.
	if strings.Contains(text, "localhost") || strings.Contains(text, "19916") {
		t.Fatal("protocol text names a host")
	}
}
