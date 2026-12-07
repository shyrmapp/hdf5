package core

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/stretchr/testify/require"
)

// vlen datatype message (v1, class 9, string) with a hostile element size and a
// 1-byte-base-type property block.
func vlenHeader(size uint32, rows uint64, layout []byte) *ObjectHeader {
	dt := []byte{0x19, 0x01, 0, 0}
	dt = binary.LittleEndian.AppendUint32(dt, size)
	dt = append(dt, 0x10, 0, 0, 0, 1, 0, 8, 0, 0, 0, 0, 0) // base: fixed uint8
	return &ObjectHeader{Messages: []*HeaderMessage{
		{Type: MsgDatatype, Data: dt},
		{Type: MsgDataspace, Data: binary.LittleEndian.AppendUint64([]byte{1, 1, 0, 0, 0, 0, 0, 0}, rows)},
		{Type: MsgDataLayout, Data: layout},
	}}
}

// An element size below the 4-byte length prefix used to slice rawData[4:size].
func TestVLenBytesElementSizeTooSmall(t *testing.T) {
	sb := &Superblock{OffsetSize: 8, LengthSize: 8, Endianness: binary.LittleEndian}
	layout := []byte{3, byte(LayoutCompact), 8, 0, 1, 2, 3, 4, 5, 6, 7, 8}
	for _, size := range []uint32{1, 3, 15} {
		err := guard(t, func() error {
			_, e := ReadDatasetVLenBytes(&emptyReaderAt{}, vlenHeader(size, 2, layout), sb, 0)
			return e
		})
		require.Error(t, err)
	}
}

// A zero-length array dimension made (n-1)*24 wrap to a huge cost; huge dims
// must saturate rather than wrap to a tiny one.
func TestCompoundRowCostNoWrap(t *testing.T) {
	base := &DatatypeMessage{Class: DatatypeFixed, Size: 4}
	zero := &CompoundType{Members: []CompoundMember{{Type: base, Dims: []uint32{0}}}}
	require.Less(t, compoundRowCost(zero), uint64(1<<10))

	huge := &CompoundType{Members: []CompoundMember{{Type: base, Dims: []uint32{1 << 31, 1 << 31, 1 << 31}}}}
	require.Greater(t, compoundRowCost(huge), uint64(1<<40))
}

// Many refs to one big heap object must not copy it N times past the file size.
func TestCompoundVLenStringBudget(t *testing.T) {
	obj := bytes.Repeat([]byte("x"), 1000)
	gcol := cat([]byte("GCOL"), []byte{1, 0, 0, 0}, le64(16+16+1000+16+8),
		le16(1), le16(1), le32(0), le64(1000), obj)
	file := padTo(cat(make([]byte, 256), gcol), 4096)
	ref := cat(le32(1000), le64(256), le32(1))
	sb := hostileSB()
	r := bytes.NewReader(file)
	vr := newVlenReads(r)
	var err error
	for range 100 {
		if _, err = readVariableString(r, ref, sb, vr); err != nil {
			break
		}
	}
	require.ErrorContains(t, err, "budget")
}
