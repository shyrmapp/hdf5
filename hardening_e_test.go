package hdf5

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/shyrmapp/hdf5/internal/core"
	"github.com/stretchr/testify/require"
)

// patternReader serves float64(2.5) at every 8-byte slot of an 8 GiB file.
type patternReader struct{}

func (patternReader) ReadAt(p []byte, off int64) (int, error) {
	var v [8]byte
	binary.LittleEndian.PutUint64(v[:], math.Float64bits(2.5))
	for i := range p {
		p[i] = v[(off+int64(i))%8]
	}
	return len(p), nil
}

// A huge stride between two elements must not allocate the whole span.
func TestContiguousHugeStrideBoundedAlloc(t *testing.T) {
	ds := blobDataset(nil, 1<<20)
	ds.file.reader = patternReader{}
	dims := []uint64{1 << 30}
	sel := &HyperslabSelection{Start: []uint64{0}, Count: []uint64{2}, Stride: []uint64{1 << 29}, Block: []uint64{1}}
	layout := &core.DataLayoutMessage{DataAddress: 0}

	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	got, err := ds.readHyperslabContiguous(sel, floatType(),
		&core.DataspaceMessage{Type: core.DataspaceSimple, Dimensions: dims}, layout, nil)
	runtime.ReadMemStats(&after)
	require.NoError(t, err)
	require.Equal(t, []float64{2.5, 2.5}, got)
	require.Less(t, after.TotalAlloc-before.TotalAlloc, uint64(64<<20))
}

// ReadHyperslab must leave the caller's selection untouched.
func TestReadHyperslabDoesNotMutateSelection(t *testing.T) {
	f, err := Open(filepath.Join("testdata", "simple_float64.h5"))
	require.NoError(t, err)
	defer f.Close()
	var ds *Dataset
	f.Walk(func(_ string, obj Object) {
		if d, ok := obj.(*Dataset); ok && ds == nil {
			ds = d
		}
	})
	require.NotNil(t, ds)
	dims := []uint64{0}
	if ds.file != nil {
		hd, herr := core.ReadObjectHeader(ds.file.reader, ds.address, ds.file.sb)
		require.NoError(t, herr)
		for _, m := range hd.Messages {
			if m.Type == core.MsgDataspace {
				dsp, perr := core.ParseDataspaceMessage(m.Data)
				require.NoError(t, perr)
				dims = dsp.Dimensions
			}
		}
	}
	sel := &HyperslabSelection{Start: make([]uint64, len(dims)), Count: make([]uint64, len(dims))}
	for i := range sel.Count {
		sel.Count[i] = 1
	}
	_, err = ds.ReadHyperslab(sel)
	require.NoError(t, err)
	require.Nil(t, sel.Stride)
	require.Nil(t, sel.Block)
}

// ChunkDims matches ChunkIterator().ChunkDims() for each chunk index type and
// errors for non-chunked datasets.
func TestDatasetChunkDims(t *testing.T) {
	check := func(t *testing.T, f *File) (chunked int) {
		f.Walk(func(path string, obj Object) {
			ds, ok := obj.(*Dataset)
			if !ok {
				return
			}
			got, err := ds.ChunkDims()
			iter, ierr := ds.ChunkIterator()
			if ierr != nil {
				require.Error(t, err, path)
				return
			}
			require.NoError(t, err, path)
			require.Equal(t, iter.ChunkDims(), got, path)
			chunked++
		})
		return chunked
	}
	for _, name := range []string{
		"layout_v4/v4_fixed.h5", "layout_v4/v4_ext.h5", "layout_v4/v4_btree2.h5",
		"layout_v4/v4_implicit.h5", "layout_v4/v4_single_gz.h5",
		"c_interop/chunks_cases.h5", "gzip_test.h5", "simple.h5",
	} {
		t.Run(name, func(t *testing.T) {
			f, err := Open(filepath.Join("testdata", name))
			require.NoError(t, err)
			defer f.Close()
			n := check(t, f)
			if name != "simple.h5" {
				require.Positive(t, n, "fixture has no chunked dataset")
			}
		})
	}
	t.Run("written v1 b-tree", func(t *testing.T) {
		f, err := Open(createChunkedTestFile(t))
		require.NoError(t, err)
		defer f.Close()
		require.Positive(t, check(t, f))
	})
}

// With a limit below one chunk's size, reading one element of that chunk must
// fail on the public path.
func TestReadSliceHonorsSmallLimit(t *testing.T) {
	f, err := Open(createChunkedTestFile(t), WithMaxReadBytes(100))
	require.NoError(t, err)
	defer f.Close()
	obj, err := f.Resolve("/chunked_data")
	require.NoError(t, err)
	ds := obj.(*Dataset)

	_, err = ds.ReadSlice([]uint64{0, 0}, []uint64{1, 1})
	require.Error(t, err)
	require.Contains(t, err.Error(), "limit")
	_, err = ds.Read()
	require.Error(t, err)
}
