package hdf5

import (
	"bytes"
	"encoding/binary"
	"runtime/debug"
	"testing"

	"github.com/shyrmapp/hdf5/internal/core"
	"github.com/stretchr/testify/require"
)

// cyclicSNODFile builds a v0-style image: root header (symbol table message)
// at 0, local heap at 0x100 holding "x", and a single-entry SNOD at 0x300
// named "x" whose object address is addr.
func cyclicSNODFile(addr uint64, nsym int) *File {
	le := binary.LittleEndian
	b := make([]byte, 0x400)
	// v1 object header: version, reserved, 1 message, refcount, size 24.
	b[0] = 1
	le.PutUint16(b[2:], 1)
	le.PutUint32(b[4:], 1)
	le.PutUint32(b[8:], 24)
	le.PutUint16(b[16:], uint16(core.MsgSymbolTable))
	le.PutUint16(b[18:], 16)
	le.PutUint64(b[24:], 0x200) // btree (unused)
	le.PutUint64(b[32:], 0x100) // heap
	copy(b[0x100:], "HEAP")
	le.PutUint64(b[0x108:], 8)
	le.PutUint64(b[0x110:], 1)
	le.PutUint64(b[0x118:], 0x180)
	copy(b[0x180:], "x\x00")
	copy(b[0x300:], "SNOD")
	b[0x304] = 1
	le.PutUint16(b[0x306:], uint16(nsym))
	for i := 0; i < nsym; i++ {
		le.PutUint64(b[0x308+i*40:], 0)    // name offset
		le.PutUint64(b[0x310+i*40:], addr) // object address
	}
	sb := &core.Superblock{Version: core.Version0, OffsetSize: 8, LengthSize: 8, Endianness: le, RootGroup: 0}
	return &File{reader: bytes.NewReader(b), sb: sb,
		loadingBTrees: map[uint64]bool{}, loadingGroups: map[uint64]bool{},
		groupCache: map[uint64]*Group{}, groupLoading: map[uint64]bool{}}
}

// A self-pointing single-entry SNOD redirected forever (fatal stack overflow).
func TestLoadObject_SelfPointingSNODRedirect(t *testing.T) {
	_, err := loadObject(cyclicSNODFile(0x300, 1), 0x300, "x")
	require.Error(t, err)
}

// A traditional group whose children point back at itself must cut the cycle.
func TestLoadObject_TraditionalGroupCycle(t *testing.T) {
	obj, err := loadObject(cyclicSNODFile(0x300, 2), 0x300, "x")
	require.NoError(t, err)
	require.NotNil(t, obj)
}

// A long chain of distinct single-entry SNOD redirects (a cycle guard does not
// stop it) must not recurse to its length: a file of a few MiB would overflow
// the goroutine stack, which is fatal, not an error.
func TestLoadObject_LongSNODRedirectChain(t *testing.T) {
	const n, base, step = 100_000, 0x300, 48
	f := cyclicSNODFile(0x300, 1)
	img := make([]byte, base+n*step+0x40)
	r := f.reader.(*bytes.Reader)
	_, err := r.ReadAt(img[:0x400], 0)
	require.NoError(t, err)
	le := binary.LittleEndian
	for i := 0; i < n; i++ {
		o := base + i*step
		copy(img[o:], "SNOD")
		img[o+4] = 1
		le.PutUint16(img[o+6:], 1)
		le.PutUint64(img[o+8:], 0) // name "x"
		next := uint64(base + (i+1)*step)
		if i == n-1 {
			next = base + n*step // a copy of the root header
		}
		le.PutUint64(img[o+16:], next)
	}
	copy(img[base+n*step:], img[:0x40])
	copy(img[0x200:], "TREE") // empty group B-tree for the terminal group
	f.reader = bytes.NewReader(img)
	defer debug.SetMaxStack(debug.SetMaxStack(8 << 20)) // 100k frames would not fit
	obj, err := loadObject(f, base, "x")
	require.NoError(t, err)
	require.NotNil(t, obj)
}
