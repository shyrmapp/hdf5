package structures

import (
	"fmt"
	"io"

	"github.com/shyrmapp/hdf5/internal/core"
	"github.com/shyrmapp/hdf5/internal/utils"
)

// ReadGroupBTreeEntries reads entries from a "TREE" format B-tree (type 0 - group symbol table).
// This is the v1 B-tree format used in v0 and some v1 HDF5 files for indexing group entries.
//
// For group B-trees, the leaf nodes contain:
// - Keys: heap offsets (for sorting/searching)
// - Children: addresses of Symbol Table Nodes (SNODs)
//
// The function follows child pointers to SNODs and collects all entries from them.
func ReadGroupBTreeEntries(r io.ReaderAt, address uint64, sb *core.Superblock) ([]BTreeEntry, error) {
	w := &groupBTreeWalk{r: r, sb: sb, seenNode: map[uint64]bool{}, seenSNOD: map[uint64]bool{}}
	w.size, w.sized = core.ReaderSize(r)
	if err := w.node(address, -1); err != nil {
		return nil, err
	}
	return w.entries, nil
}

// groupBTreeWalk collects SNOD entries below a group B-tree root. Each child's
// level must be its parent's minus one, so depth is bounded by the root level
// and cycles are impossible; revisited nodes and the byte budget bound the rest.
type groupBTreeWalk struct {
	r        io.ReaderAt
	sb       *core.Superblock
	seenNode map[uint64]bool
	seenSNOD map[uint64]bool // repeated pointers would re-read (and re-emit) one SNOD
	bytes    uint64          // summed node sizes; disjoint nodes cannot exceed the file
	size     uint64
	sized    bool
	entries  []BTreeEntry
}

func (w *groupBTreeWalk) spend(n uint64) error {
	w.bytes += n
	if w.sized && w.bytes > w.size {
		return fmt.Errorf("group b-tree nodes total %d bytes, exceeding file size %d", w.bytes, w.size)
	}
	return nil
}

// node reads the "TREE" node at address; wantLevel < 0 accepts any level (the root).
func (w *groupBTreeWalk) node(address uint64, wantLevel int) error {
	sb := w.sb
	// Header: "TREE", type, level, entries used, left and right sibling addresses.
	headerSize := 4 + 1 + 1 + 2 + int(sb.OffsetSize)*2
	header := make([]byte, headerSize)

	//nolint:gosec // G115: HDF5 addresses fit in int64 for io.ReaderAt interface
	if _, err := w.r.ReadAt(header, int64(address)); err != nil {
		return fmt.Errorf("b-tree node header read failed: %w", err)
	}
	if sig := string(header[0:4]); sig != "TREE" {
		return fmt.Errorf("invalid B-tree signature: %q (expected TREE)", sig)
	}
	if header[4] != 0 {
		return fmt.Errorf("expected group B-tree (type 0), got type %d", header[4])
	}
	level := int(header[5])
	if wantLevel >= 0 && level != wantLevel {
		return fmt.Errorf("b-tree child at 0x%x has level %d, expected %d", address, level, wantLevel)
	}
	if w.seenNode[address] {
		return fmt.Errorf("b-tree node at 0x%x visited twice", address)
	}
	w.seenNode[address] = true

	entriesUsed := int(sb.Endianness.Uint16(header[6:8]))
	if entriesUsed == 0 {
		return nil
	}

	// Interleaved: Key[0], Child[0], ..., Key[N-1], Child[N-1], Key[N].
	keySize := int(sb.LengthSize)
	offSize := int(sb.OffsetSize)
	dataSize := entriesUsed*(keySize+offSize) + keySize
	if err := w.spend(uint64(headerSize) + uint64(dataSize)); err != nil { //nolint:gosec // G115: non-negative
		return err
	}
	data := make([]byte, dataSize)

	//nolint:gosec // G115: HDF5 addresses fit in int64 for io.ReaderAt interface
	if _, err := w.r.ReadAt(data, int64(address)+int64(headerSize)); err != nil {
		return fmt.Errorf("b-tree data read failed: %w", err)
	}

	pos := 0
	for i := 0; i < entriesUsed; i++ {
		pos += keySize // keys (heap offsets) are not needed for enumeration
		childAddr := utils.ReadUint(data[pos:], offSize, sb.Endianness)
		pos += offSize
		if childAddr == 0 || childAddr == 0xFFFFFFFFFFFFFFFF {
			continue
		}
		if level > 0 {
			if err := w.node(childAddr, level-1); err != nil {
				return err
			}
			continue
		}
		if w.seenSNOD[childAddr] {
			continue
		}
		w.seenSNOD[childAddr] = true
		if err := w.snod(childAddr); err != nil {
			return err
		}
	}
	return nil
}

func (w *groupBTreeWalk) snod(address uint64) error {
	snodNode, err := ParseSymbolTableNode(w.r, address, w.sb)
	if err != nil {
		return fmt.Errorf("SNOD at 0x%x: %w", address, err)
	}
	entrySize := uint64(w.sb.LengthSize) + uint64(w.sb.OffsetSize) + 4 + 4 + 16
	if err := w.spend(8 + uint64(len(snodNode.Entries))*entrySize); err != nil {
		return err
	}
	for _, entry := range snodNode.Entries {
		w.entries = append(w.entries, BTreeEntry{
			LinkNameOffset:       entry.LinkNameOffset,
			ObjectAddress:        entry.ObjectAddress,
			CacheType:            entry.CacheType,
			Reserved:             0,
			CachedBTreeAddr:      entry.CachedBTreeAddr,
			CachedHeapAddr:       entry.CachedHeapAddr,
			CachedSoftLinkOffset: entry.CachedSoftLinkOffset,
		})
	}
	return nil
}

// BTreeNodeV1 represents a B-tree version 1 node for group symbol tables.
// This is the "TREE" format used for indexing symbol table nodes.
//
// Format:
// - 4 bytes: Signature ("TREE")
// - 1 byte: Node type (0 = group B-tree)
// - 1 byte: Node level (0 = leaf, 1+ = internal)
// - 2 bytes: Number of entries used
// - offsetSize bytes: Left sibling address (0xFFFFFFFFFFFFFFFF for none)
// - offsetSize bytes: Right sibling address (0xFFFFFFFFFFFFFFFF for none)
// - Then: 2K+1 keys (each offsetSize bytes) alternating with 2K child addresses
//
// Simplifications (single node):
// - Only leaf nodes (level = 0)
// - Only one child pointer (to symbol table node)
// - Left/right siblings are undefined.
type BTreeNodeV1 struct {
	Signature     [4]byte  // "TREE"
	NodeType      uint8    // 0 = group symbol table
	NodeLevel     uint8    // 0 = leaf
	EntriesUsed   uint16   // Number of entries
	LeftSibling   uint64   // Address of left sibling (UNDEF for none)
	RightSibling  uint64   // Address of right sibling (UNDEF for none)
	Keys          []uint64 // Link name offsets in heap (2K+1 for full node)
	ChildPointers []uint64 // Child node addresses (2K for full node, or symbol table node addresses for leaf)
}
