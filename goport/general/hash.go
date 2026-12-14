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

// Hash constants from HashTable::Hash in general/hash.hpp.
// They mix the two halves of an int64 key into a bin index.
const (
	hashMix1 = uint64(984120265)
	hashMix2 = uint64(125965121)
)

// HashTable maps int64 keys to dense ids. It is the int64-key table from
// general/hash.hpp. Unordered vertex pairs stay on PairHash.
//
// Get inserts a missing key and returns its id. Find returns -1 when the key
// is absent. Deleted ids are reused. The bin count doubles when the number of
// allocated ids exceeds twice the number of bins, matching CheckRehash.
type HashTable struct {
	mask   int
	bins   []int
	keys   []int64
	next   []int
	unused []int
}

// NewHashTable returns an empty table. initHashSize is rounded up to a power
// of two. The C++ constructor aborts when the size is not a power of two;
// rounding keeps the same bin masking without aborting.
func NewHashTable(initHashSize int) *HashTable {
	size := nextPow2(initHashSize)
	bins := make([]int, size)
	for i := range bins {
		bins[i] = -1
	}
	return &HashTable{mask: size - 1, bins: bins}
}

func nextPow2(n int) int {
	if n <= 2 {
		return 2
	}
	n--
	n |= n >> 1
	n |= n >> 2
	n |= n >> 4
	n |= n >> 8
	n |= n >> 16
	n |= n >> 32
	n++
	return n
}

func (h *HashTable) hash(key int64) int {
	u := uint64(key)
	p1 := uint64(uint32(u))
	p2 := uint64(uint32(u >> 32))
	return int((hashMix1*p1 + hashMix2*p2) & uint64(h.mask))
}

// Size returns the number of keys currently stored.
func (h *HashTable) Size() int {
	if h == nil {
		return 0
	}
	return len(h.keys) - len(h.unused)
}

// NumIds returns the number of ids ever issued, including deleted ones.
func (h *HashTable) NumIds() int {
	if h == nil {
		return 0
	}
	return len(h.keys)
}

// IdExists reports whether id is currently stored.
func (h *HashTable) IdExists(id int) bool {
	if h == nil || id < 0 || id >= len(h.keys) {
		return false
	}
	return h.next[id] != -2
}

// Find returns the id of key, or -1 when it is absent.
func (h *HashTable) Find(key int64) int {
	if h == nil || len(h.bins) == 0 {
		return -1
	}
	for id := h.bins[h.hash(key)]; id >= 0; id = h.next[id] {
		if h.keys[id] == key {
			return id
		}
	}
	return -1
}

// Get returns the id of key, inserting it when it is not already present.
func (h *HashTable) Get(key int64) int {
	if id := h.Find(key); id >= 0 {
		return id
	}
	idx := h.hash(key)
	var id int
	if n := len(h.unused); n > 0 {
		id = h.unused[n-1]
		h.unused = h.unused[:n-1]
		h.keys[id] = key
	} else {
		id = len(h.keys)
		h.keys = append(h.keys, key)
		h.next = append(h.next, -1)
	}
	h.next[id] = h.bins[idx]
	h.bins[idx] = id
	h.checkRehash()
	return id
}

// Delete removes the item with the given id and makes that id available for
// reuse. It returns an error when id is not in the table.
func (h *HashTable) Delete(id int) error {
	if h == nil || id < 0 || id >= len(h.keys) || h.next[id] == -2 {
		return Errorf("HashTable.Delete: id %d not found", id)
	}
	idx := h.hash(h.keys[id])
	prev := -1
	cur := h.bins[idx]
	for cur >= 0 {
		if cur == id {
			if prev < 0 {
				h.bins[idx] = h.next[cur]
			} else {
				h.next[prev] = h.next[cur]
			}
			h.next[id] = -2
			h.unused = append(h.unused, id)
			return nil
		}
		prev = cur
		cur = h.next[cur]
	}
	return Errorf("HashTable.Delete: id %d not found", id)
}

func (h *HashTable) checkRehash() {
	const fillFactor = 2
	if len(h.keys) > (h.mask+1)*fillFactor {
		h.rehash()
	}
}

func (h *HashTable) rehash() {
	size := 2 * (h.mask + 1)
	bins := make([]int, size)
	for i := range bins {
		bins[i] = -1
	}
	h.bins = bins
	h.mask = size - 1
	for id := range h.keys {
		if h.next[id] == -2 {
			continue
		}
		idx := h.hash(h.keys[id])
		h.next[id] = h.bins[idx]
		h.bins[idx] = id
	}
}
