package core

import (
	"bytes"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

// Chunk dims may exceed the dataspace; the read cap must still apply to them.
func TestReadChunkRejectsChunkOverMaxBytes(t *testing.T) {
	r := bytes.NewReader(make([]byte, 64))
	_, err := ReadChunk(r, nil, nil, ChunkLocation{Address: 0, NBytes: 8}, []uint64{1 << 20}, []uint64{1}, 1<<20, 1024)
	require.ErrorContains(t, err, "byte limit")
	_, err = ReadChunk(r, nil, nil, ChunkLocation{Address: 0, NBytes: 2048}, []uint64{8}, []uint64{8}, 8, 1024)
	require.ErrorContains(t, err, "byte limit")
}

// A chunk coordinate past the dataset edge underflowed dataDims-startPos.
func TestCopyNDChunkRejectsOutOfRangeChunk(t *testing.T) {
	err := copyNDChunk(make([]byte, 8), make([]byte, 8), []uint64{5}, []uint64{4}, []uint64{8}, 1)
	require.Error(t, err)
	err = copyNDChunk(make([]byte, 8), make([]byte, 8), []uint64{math.MaxUint64}, []uint64{4}, []uint64{8}, 1)
	require.Error(t, err)
}

// addr+totalBytes-1 wrapped uint64, defeating the end-of-file probe.
func TestReadContiguousDataAddressWrap(t *testing.T) {
	r := bytes.NewReader(make([]byte, 64))
	_, err := readContiguousData(r, math.MaxUint64-3, 8, 1, 1<<20, 8, nil)
	require.Error(t, err)
	require.NotContains(t, err.Error(), "failed to read contiguous data")
}

// A final backreference may not push output past maxOutput.
func TestLZFFinalBackrefOvershoot(t *testing.T) {
	// literal 'a', then long backref (offset 1, 264 bytes)
	in := []byte{0x00, 'a', 0xE0, 0x00, 255}
	_, err := lzfDecompress(in, 10)
	require.Error(t, err)
}
