package structures

import (
	"encoding/binary"
	"fmt"
	"io"

	"github.com/shyrmapp/hdf5/internal/core"
)

// SymbolTableNode represents a Symbol Table Node (SNOD structure).
// This is different from SymbolTable - it contains actual entries, not addresses.
type SymbolTableNode struct {
	Version    uint8
	NumSymbols uint16
	Entries    []SymbolTableEntry
}

// ParseSymbolTableNode parses a Symbol Table Node (SNOD).
// Format:
// - 4 bytes: Signature ("SNOD").
// - 1 byte: Version (1).
// - 1 byte: Reserved (0).
// - 2 bytes: Number of symbols.
// - Then symbol table entries follow (each entry is lengthSize + offsetSize + 8 + 16 bytes).
func ParseSymbolTableNode(r io.ReaderAt, address uint64, sb *core.Superblock) (*SymbolTableNode, error) {
	// Read header (8 bytes).
	header := make([]byte, 8)

	//nolint:gosec // G115: HDF5 addresses fit in int64 for io.ReaderAt interface
	if _, err := r.ReadAt(header, int64(address)); err != nil {
		return nil, fmt.Errorf("SNOD header read failed: %w", err)
	}

	// Check signature.
	sig := string(header[0:4])
	if sig != "SNOD" {
		return nil, fmt.Errorf("invalid SNOD signature: %q", sig)
	}

	version := header[4]
	if version != 1 {
		return nil, fmt.Errorf("unsupported SNOD version: %d", version)
	}

	numSymbols := sb.Endianness.Uint16(header[6:8])

	// Note: Symbol table nodes have a fixed capacity of 2*K entries.
	// Per C reference (H5Fprivate.h:200): default K=4, so capacity=8.
	// When parsing, we don't know the original capacity if numSymbols=0.
	// Use default capacity (8) matching H5F_CRT_SYM_LEAF_DEF = 4.
	capacity := uint16(8) // Default capacity (2*K where K=4)
	if numSymbols > capacity {
		capacity = numSymbols // Increase if needed (for files with larger K)
	}

	entrySize := int(sb.LengthSize) + int(sb.OffsetSize) + 4 + 4 + 16
	dataSize := int(numSymbols) * entrySize
	if uint64(dataSize) > core.BlockLimit(r, address+8) { //nolint:gosec // G115: non-negative
		return nil, fmt.Errorf("SNOD claims %d entries, past the end of the file", numSymbols)
	}

	node := &SymbolTableNode{
		Version:    version,
		NumSymbols: numSymbols,
		Entries:    make([]SymbolTableEntry, 0, capacity),
	}

	if numSymbols == 0 {
		return node, nil
	}

	// Each symbol table entry format:
	// - lengthSize bytes: Link name offset in local heap.
	// - offsetSize bytes: Object header address.
	// - 4 bytes: Cache type.
	// - 4 bytes: Reserved.
	// - 16 bytes: Scratch-pad (cache-type specific).

	// Read all entries.
	data := make([]byte, dataSize)

	//nolint:gosec // G115: HDF5 addresses fit in int64 for io.ReaderAt interface
	entryOffset := int64(address) + 8 // After header.
	if _, err := r.ReadAt(data, entryOffset); err != nil {
		return nil, fmt.Errorf("SNOD entries read failed: %w", err)
	}

	// Parse entries.
	offset := 0
	for i := uint16(0); i < numSymbols; i++ {
		if offset+entrySize > len(data) {
			return nil, fmt.Errorf("SNOD data truncated at entry %d", i)
		}

		// Read link name offset.
		linkOffset := readAddressFromBytes(data[offset:], int(sb.LengthSize), sb.Endianness)
		offset += int(sb.LengthSize)

		// Read object header address.
		objAddr := readAddressFromBytes(data[offset:], int(sb.OffsetSize), sb.Endianness)
		offset += int(sb.OffsetSize)

		// Read cache type.
		cacheType := sb.Endianness.Uint32(data[offset : offset+4])
		offset += 4

		// Read reserved.
		reserved := sb.Endianness.Uint32(data[offset : offset+4])
		offset += 4

		// Read scratch-pad (16 bytes).
		// CacheType 1 (H5G_CACHED_STAB): cached B-tree and heap addresses.
		// CacheType 2 (H5G_CACHED_SLINK): 4-byte offset of the soft-link
		// target path in the group's local heap.
		var cachedBTree, cachedHeap uint64
		var cachedSoftLink uint32
		switch cacheType {
		case 1:
			cachedBTree = readAddressFromBytes(data[offset:], int(sb.OffsetSize), sb.Endianness)
			cachedHeap = readAddressFromBytes(data[offset+int(sb.OffsetSize):], int(sb.OffsetSize), sb.Endianness)
		case CacheTypeSoftLink:
			cachedSoftLink = sb.Endianness.Uint32(data[offset : offset+4])
		}
		offset += 16

		node.Entries = append(node.Entries, SymbolTableEntry{
			LinkNameOffset:       linkOffset,
			ObjectAddress:        objAddr,
			CacheType:            cacheType,
			Reserved:             reserved,
			CachedBTreeAddr:      cachedBTree,
			CachedHeapAddr:       cachedHeap,
			CachedSoftLinkOffset: cachedSoftLink,
		})
	}

	return node, nil
}

// readAddressFromBytes reads a variable-sized address from byte slice.
func readAddressFromBytes(data []byte, size int, endianness binary.ByteOrder) uint64 {
	if size > len(data) {
		size = len(data)
	}

	switch size {
	case 1:
		return uint64(data[0])
	case 2:
		return uint64(endianness.Uint16(data[:2]))
	case 4:
		return uint64(endianness.Uint32(data[:4]))
	case 8:
		return endianness.Uint64(data[:8])
	default:
		// Pad to 8 bytes.
		var buf [8]byte
		copy(buf[:], data[:size])
		return endianness.Uint64(buf[:])
	}
}
