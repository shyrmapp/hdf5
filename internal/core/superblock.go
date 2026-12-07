// Package core provides low-level HDF5 file format parsing and generation.
// It handles superblocks, object headers, messages, and other HDF5 structures
// without CGo dependencies.
package core

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
)

// HDF5 file signature and supported superblock versions.
const (
	Signature = "\x89HDF\r\n\x1a\n"
	Version0  = 0
	Version2  = 2
	Version3  = 3
)

// Superblock represents the HDF5 file superblock containing file-level metadata.
type Superblock struct {
	Version        uint8
	OffsetSize     uint8
	LengthSize     uint8
	BaseAddress    uint64
	RootGroup      uint64
	Endianness     binary.ByteOrder
	SuperExtension uint64
	DriverInfo     uint64

	// V0-specific: Cached symbol table info for root group
	// These are only used when Version == 0
	RootBTreeAddr uint64 // B-tree address for root group (v0 only)
	RootHeapAddr  uint64 // Local heap address for root group (v0 only)
}

// ErrNoSignature reports that no HDF5 signature was found at any address the
// format allows.
var ErrNoSignature = errors.New("HDF5 signature not found")

// locateSuperblock finds the signature at address 0 or at a power of two from
// 512 on, as H5FD_locate_signature does. Any bytes before it are a user block.
func locateSuperblock(r io.ReaderAt) (uint64, error) {
	sig := make([]byte, len(Signature))
	for addr := uint64(0); addr <= math.MaxInt64; {
		if _, err := r.ReadAt(sig, int64(addr)); err != nil {
			break // past the end of the file
		}
		if string(sig) == Signature {
			return addr, nil
		}
		if addr == 0 {
			addr = 512
		} else {
			addr <<= 1
		}
	}
	return 0, ErrNoSignature
}

// ReadSuperblock reads and parses the HDF5 superblock from the file.
// It supports versions 0, 2, and 3 of the superblock format.
//
// BaseAddress is set to the superblock's position: every other address in the
// file is relative to it.
func ReadSuperblock(r io.ReaderAt) (*Superblock, error) {
	base, err := locateSuperblock(r)
	if err != nil {
		return nil, err
	}

	buf := make([]byte, 128)

	n, err := r.ReadAt(buf, int64(base)) //nolint:gosec // G115: base <= MaxInt64, checked by locateSuperblock
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("superblock read failed: %w", err)
	}
	if n < 48 {
		return nil, errors.New("file too small to contain a superblock")
	}

	version := buf[8]
	if version != Version0 && version != Version2 && version != Version3 {
		return nil, fmt.Errorf("unsupported superblock version: %d (only 0, 2, 3 supported)", version)
	}

	// Endianness and size handling depends on version
	var endianness binary.ByteOrder
	var offsetSize, lengthSize uint8

	if version == Version0 {
		// For v0: sizes in bytes 13-14, endianness presumably little-endian (check spec)
		offsetSize = buf[13]
		lengthSize = buf[14]
		endianness = binary.LittleEndian // v0 files are typically little-endian
	} else {
		// v2/v3 (spec): byte 9 = size of offsets, byte 10 = size of lengths,
		// byte 11 = consistency flags. HDF5 metadata is always little-endian.
		offsetSize = buf[9]
		lengthSize = buf[10]
		endianness = binary.LittleEndian
	}

	// Handle zero sizes (in test files)
	if offsetSize == 0 {
		offsetSize = 8
	}
	if lengthSize == 0 {
		lengthSize = 8
	}

	validSizes := map[uint8]bool{1: true, 2: true, 4: true, 8: true}
	if !validSizes[offsetSize] || !validSizes[lengthSize] {
		return nil, fmt.Errorf("invalid sizes for version %d: offset=%d, length=%d",
			version, offsetSize, lengthSize)
	}

	// Helper function to read variable-sized values
	readValue := func(offset int, size uint8) (uint64, error) {
		if offset < 0 || offset+int(size) > n {
			return 0, fmt.Errorf("buffer overflow: offset=%d, size=%d", offset, size)
		}

		data := buf[offset : offset+int(size)]
		switch size {
		case 1:
			return uint64(data[0]), nil
		case 2:
			return uint64(endianness.Uint16(data)), nil
		case 4:
			return uint64(endianness.Uint32(data)), nil
		case 8:
			return endianness.Uint64(data), nil
		default:
			return 0, fmt.Errorf("unsupported size: %d", size)
		}
	}

	sb := &Superblock{
		Version:    version,
		OffsetSize: offsetSize,
		LengthSize: lengthSize,
		Endianness: endianness,
	}

	if version == Version0 {
		// Version 0 superblock structure:
		// Offset 24-31: Base address
		// Offset 32-39: Free space index
		// Offset 40-47: End-of-File address (NOT root group!)
		// Offset 48-55: Driver info block
		// Offset 56-95: Root group symbol table entry (40 bytes total):
		//   56-63: Link name offset (8 bytes)
		//   64-71: Object header address (8 bytes)
		//   72-75: Cache type (4 bytes) - 1 = H5G_CACHED_STAB
		//   76-79: Reserved (4 bytes)
		//   80-87: B-tree address (8 bytes) - for cached symbol table
		//   88-95: Local heap address (8 bytes) - for cached symbol table

		// Fields after byte 23 are offsetSize wide: base address, free-space
		// index, EOF, driver info, then the root symbol
		// table entry: name offset (lengthSize), object header address, cache type (4),
		// reserved (4), scratch pad (B-tree address, heap address).
		sb.BaseAddress, err = readValue(24, offsetSize)
		if err != nil {
			return nil, fmt.Errorf("base address read failed: %w", err)
		}
		entry := 24 + 4*int(offsetSize)

		sb.RootGroup, err = readValue(entry+int(lengthSize), offsetSize)
		if err != nil {
			return nil, fmt.Errorf("root group address read failed: %w", err)
		}

		// ALWAYS read cached B-tree and Heap addresses for v0 files
		// These are stored in the scratch-pad area when cache type = 1 (H5G_CACHED_STAB)
		// Even if object header address is non-zero, the symbol table may use these
		scratch := entry + int(lengthSize) + int(offsetSize) + 8
		sb.RootBTreeAddr, err = readValue(scratch, offsetSize)
		if err != nil {
			return nil, fmt.Errorf("b-tree address read failed: %w", err)
		}

		sb.RootHeapAddr, err = readValue(scratch+int(offsetSize), offsetSize)
		if err != nil {
			return nil, fmt.Errorf("heap address read failed: %w", err)
		}
	} else {
		// For v2 and v3, fields start at byte 12
		current := 12

		sb.BaseAddress, err = readValue(current, offsetSize)
		if err != nil {
			return nil, fmt.Errorf("base address read failed: %w", err)
		}
		current += int(offsetSize)

		sb.SuperExtension, err = readValue(current, offsetSize)
		if err != nil {
			return nil, fmt.Errorf("super extension read failed: %w", err)
		}
		current += int(offsetSize)

		// Skip end-of-file address
		current += int(offsetSize)

		sb.RootGroup, err = readValue(current, offsetSize)
		if err != nil {
			return nil, fmt.Errorf("root group address read failed: %w", err)
		}
		// Note: v2 and v3 have checksum at bytes 44-47, but we don't validate it during read
		// The HDF5 C library also doesn't enforce checksum validation on read
	}

	// The stored base address is ignored in favor of where the superblock
	// actually is, as the C library does (H5Fsuper.c).
	sb.BaseAddress = base

	return sb, nil
}
