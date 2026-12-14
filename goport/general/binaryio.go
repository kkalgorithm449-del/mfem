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
	"encoding/base64"
	"encoding/binary"
	"io"
	"math"
)

// WriteInt writes v as an 8-byte big-endian two's-complement integer.
// general/binaryio.hpp writes host-endian bytes. This port uses big-endian
// so a round trip does not depend on the machine byte order. The width is 8
// bytes because Go int values used by this package are 64-bit.
func WriteInt(w io.Writer, v int) error {
	var buf [8]byte
	binary.BigEndian.PutUint64(buf[:], uint64(int64(v)))
	_, err := w.Write(buf[:])
	return err
}

// ReadInt reads an 8-byte big-endian integer written by WriteInt.
func ReadInt(r io.Reader) (int, error) {
	var buf [8]byte
	if _, err := io.ReadFull(r, buf[:]); err != nil {
		return 0, err
	}
	return int(int64(binary.BigEndian.Uint64(buf[:]))), nil
}

// WriteFloat64 writes v as an 8-byte big-endian IEEE-754 binary64 value.
func WriteFloat64(w io.Writer, v float64) error {
	var buf [8]byte
	binary.BigEndian.PutUint64(buf[:], math.Float64bits(v))
	_, err := w.Write(buf[:])
	return err
}

// ReadFloat64 reads an 8-byte big-endian IEEE-754 value written by WriteFloat64.
func ReadFloat64(r io.Reader) (float64, error) {
	var buf [8]byte
	if _, err := io.ReadFull(r, buf[:]); err != nil {
		return 0, err
	}
	return math.Float64frombits(binary.BigEndian.Uint64(buf[:])), nil
}

// WriteBase64 writes the standard base64 encoding of data, with no newlines.
// This matches bin_io::WriteBase64 for byte strings that use the standard alphabet.
func WriteBase64(w io.Writer, data []byte) error {
	dst := make([]byte, base64.StdEncoding.EncodedLen(len(data)))
	base64.StdEncoding.Encode(dst, data)
	_, err := w.Write(dst)
	return err
}

// DecodeBase64 decodes a standard base64 string. ASCII whitespace is ignored,
// matching the invalid-character skip in bin_io::DecodeBase64 for spaces and newlines.
func DecodeBase64(src []byte) ([]byte, error) {
	filtered := make([]byte, 0, len(src))
	for _, c := range src {
		if c == ' ' || c == '\n' || c == '\r' || c == '\t' {
			continue
		}
		filtered = append(filtered, c)
	}
	dst := make([]byte, base64.StdEncoding.DecodedLen(len(filtered)))
	n, err := base64.StdEncoding.Decode(dst, filtered)
	if err != nil {
		return nil, err
	}
	return dst[:n], nil
}

// NumBase64Chars returns the number of characters needed to encode nbytes,
// rounded up to a multiple of 4. This matches bin_io::NumBase64Chars.
func NumBase64Chars(nbytes int) int {
	if nbytes <= 0 {
		return 0
	}
	return ((4 * nbytes / 3) + 3) &^ 3
}
