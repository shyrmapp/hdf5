package core

import (
	"bytes"
	"testing"

	"github.com/stretchr/testify/require"
)

// fhib is a one-row indirect block (width 4, 4-byte heap offsets) at any address.
func fhib(nrows int, width int) []byte {
	body := cat([]byte("FHIB"), []byte{0}, le64(64), []byte{0, 0, 0, 0}, make([]byte, nrows*width*8))
	return withChecksum(body)
}

// A block cached as an indirect block must not be served as a direct block (or at another size).
func TestFractalHeapCacheKindAliasing(t *testing.T) {
	buf := denseBlob(1, 4, 65536, 65536, 0)
	const at = 0x20000
	buf = append(buf, make([]byte, at+0x20000-len(buf))...)
	copy(buf[at:], fhib(1, 4))
	h, err := openFractalHeap(bytes.NewReader(buf), 64, hostileSB())
	require.NoError(t, err)
	_, err = h.indirectBlock(at, 1)
	require.NoError(t, err)
	err = guard(t, func() error { _, e := h.direct(at, 65536, 0, 100, 10); return e })
	require.Error(t, err)
	_, err = h.indirectBlock(at, 2)
	require.Error(t, err) // 2 rows is a different (and here invalid) block, not the cached 1-row one
}

// width*startBlock > 2*maxDirect makes the child indirect row count negative.
func TestFractalHeapChildRowsUnderflow(t *testing.T) {
	buf := denseBlob(1, 64, 2, 2, 3)
	const root = 0x10000 // blockAddr of denseBlob
	ib := make([]byte, 5+8+4+3*64*8)
	copy(ib, "FHIB")
	// row 2, col 0 -> child at 0x18000
	copy(ib[5+8+4+(2*64)*8:], le64(0x18000))
	copy(buf[root:], withChecksum(ib))
	h, err := openFractalHeap(bytes.NewReader(buf), 64, hostileSB())
	require.NoError(t, err)
	err = guard(t, func() error { _, e := h.managed(256, 1); return e })
	require.ErrorContains(t, err, "doubling table")
}

func TestHugeHeapIDBoundedByFile(t *testing.T) {
	buf := denseBlob(1, 4, 65536, 65536, 0)
	h, err := openFractalHeap(bytes.NewReader(buf), 64, hostileSB())
	require.NoError(t, err)
	id := cat([]byte{0x10}, le64(0), le64(1<<29))
	var e error
	alloc := allocDelta(func() { _, e = h.object(id) })
	require.Error(t, e)
	require.Less(t, alloc, uint64(1<<20))
}

func eaInfo(t *testing.T) *extArrayInfo {
	info, err := newExtArrayInfo(0, 8, 32, 0, 2, 2, 10)
	require.NoError(t, err)
	return info
}

func eadb(nelmts int) []byte {
	return withChecksum(cat([]byte("EADB"), []byte{0, 0}, le64(0), le32(0), make([]byte, nelmts*8)))
}

// Index-block slots 0 (2 elements) and 1 (4 elements) both point at one 2-element data block.
func TestExtArrayDataBlockAliasing(t *testing.T) {
	info := eaInfo(t)
	const at = 1024
	iblk := make([]byte, 6+8+(info.nDblkAddrs+info.nSblkAddrs)*8+4)
	copy(iblk[14:], le64(at))
	copy(iblk[22:], le64(at))
	buf := make([]byte, 4096)
	copy(buf[at:], eadb(2))
	w := newExtArrayWalker(bytes.NewReader(buf), hostileSB(), info, iblk)
	require.NoError(t, guard(t, func() error { _, _, e := w.element(0); return e }))
	require.Error(t, guard(t, func() error { _, _, e := w.element(5); return e }))
}

// Super block slots 0 (2 data blocks) and 2 (4 data blocks) both point at one EASB.
func TestExtArraySuperBlockAliasing(t *testing.T) {
	info := eaInfo(t)
	const at = 1024
	iblk := make([]byte, 6+8+(info.nDblkAddrs+info.nSblkAddrs)*8+4)
	for i := range 30 {
		copy(iblk[30+i*8:], le64(^uint64(0)))
	}
	copy(iblk[30:], le64(at))
	copy(iblk[46:], le64(at))
	buf := make([]byte, 4096)
	copy(buf[at:], withChecksum(cat([]byte("EASB"), []byte{0, 0}, le64(0), le32(0), le64(0), le64(0))))
	w := newExtArrayWalker(bytes.NewReader(buf), hostileSB(), info, iblk)
	require.NoError(t, guard(t, func() error { _, _, e := w.superBlockDataBlockAddress(2, 0); return e }))
	require.Error(t, guard(t, func() error { _, _, e := w.superBlockDataBlockAddress(4, 3); return e }))
}

func TestExtArrayInfoGeometryGuards(t *testing.T) {
	// maxNelmtsBits+1 < log2(dmin): nsblks underflows.
	require.Error(t, guard(t, func() error { _, e := newExtArrayInfo(0, 8, 1, 0, 128, 2, 10); return e }))
	// pageBits >= 64 wraps the shift.
	require.Error(t, guard(t, func() error { _, e := newExtArrayInfo(0, 8, 32, 0, 2, 2, 64); return e }))
}

func TestFixedArrayPagedNpagesOverflow(t *testing.T) {
	hdr := withChecksum(cat([]byte("FAHD"), []byte{0, 0, 8, 1}, le64(^uint64(0)), le64(256)))
	buf := make([]byte, 1024)
	copy(buf, hdr)
	copy(buf[256:], withChecksum(cat([]byte("FADB"), []byte{0, 0}, le64(0))))
	layout := &DataLayoutMessage{DataAddress: 0}
	err := guard(t, func() error {
		_, e := fixedArrayChunkEntries(bytes.NewReader(buf), layout, hostileSB(), []uint64{4})
		return e
	})
	require.Error(t, err)
}

// Every node read is charged to the walk's byte budget.
func TestBTreeV2ByteBudget(t *testing.T) {
	const recSize = 11
	leaf := withChecksum(cat([]byte("BTLF"), []byte{0, 5}, make([]byte, 10*recSize)))
	buf := make([]byte, 4096)
	copy(buf[0x100:], leaf)
	b := &btreeV2{r: bytes.NewReader(buf), sb: hostileSB(), recType: 5, rootAddr: 0x100, rootRecs: 10, totalRecs: 10, visited: map[uint64]bool{}}
	var err error
	b.geo, err = newBTreeV2Geometry(4096, recSize, 0, 8)
	require.NoError(t, err)
	b.budget = &byteBudget{left: uint64(len(leaf) - 1)}
	_, err = b.heapIDs()
	require.ErrorContains(t, err, "budget")
	b.visited = map[uint64]bool{}
	b.budget = &byteBudget{left: uint64(len(leaf))}
	_, err = b.heapIDs()
	require.NoError(t, err)
}

// A name of 65529..65535 bytes pads to 65536; uint16 arithmetic wrapped that to 0.
func TestAttributeV1NamePaddingNoWrap(t *testing.T) {
	const nameSize = 65529
	msg := cat([]byte{1, 0}, le16(nameSize), le16(8), le16(8),
		make([]byte, 65536),
		[]byte{0x00, 0x10, 0, 0}, le32(4), // int32 datatype
		[]byte{1, 0, 0, 0, 0, 0, 0, 0}, // scalar dataspace
		le32(42))
	a, err := ParseAttributeMessage(msg, hostileSB().Endianness)
	require.NoError(t, err)
	require.Equal(t, []byte{42, 0, 0, 0}, a.Data)
}

// N refs to one heap object must not yield N copies beyond the file's size.
func TestAttributeVLenStringBudget(t *testing.T) {
	const n = 10000
	obj := bytes.Repeat([]byte("x"), 1000)
	gcol := cat([]byte("GCOL"), []byte{1, 0, 0, 0}, le64(16+16+1000+16+8), // header, size
		le16(1), le16(1), le32(0), le64(1000), obj)
	file := padTo(cat(make([]byte, 256), gcol), 4096)
	ref := cat(le32(1000), le64(256), le32(1))
	a := &Attribute{
		Datatype:   &DatatypeMessage{Class: DatatypeVarLen, ClassBitField: 1, Size: 16},
		Dataspace:  &DataspaceMessage{Type: DataspaceSimple, Dimensions: []uint64{n}},
		Data:       bytes.Repeat(ref, n),
		reader:     bytes.NewReader(file),
		offsetSize: 8,
		lengthSize: 8,
	}
	err := guard(t, func() error { _, e := a.ReadValue(); return e })
	require.ErrorContains(t, err, "budget")
}
