package hdf5

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"
)

// Fixtures come from testdata/c_interop/gen_fill.c.
const (
	fillV3     = "testdata/c_interop/fill_v3.h5"
	fillLatest = "testdata/c_interop/fill_latest.h5"
)

func openDS(t *testing.T, path, name string, opts ...OpenOption) *Dataset {
	t.Helper()
	f, err := Open(path, opts...)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	obj, err := f.Resolve("/" + name)
	require.NoError(t, err)
	return obj.(*Dataset)
}

func full(n int, v float64) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = v
	}
	return out
}

func TestFillValues(t *testing.T) {
	partial := full(16, -999)
	partial[0], partial[1], partial[4], partial[5] = 1, 2, 3, 4
	nc := full(16, float64(float32(9.96921e36)))
	nc[0], nc[1], nc[4], nc[5] = 1.5, 2.5, 3.5, 4.5

	for _, file := range []string{fillV3, fillLatest} {
		cases := []struct {
			name string
			want []float64
		}{
			{"partial", partial},
			{"unwritten_chunked", full(16, 7)},
			{"unwritten_chunked_unlim", full(16, 7)},
			{"nc_fill", nc},
			{"unwritten_contig", full(6, 5)},
		}
		for _, c := range cases {
			t.Run(file+"/"+c.name, func(t *testing.T) {
				ds := openDS(t, file, c.name)
				got, err := Read[float64](ds)
				require.NoError(t, err)
				require.Equal(t, c.want, got)

				n := uint64(len(c.want))
				if n == 16 {
					s, err := ReadSlice[float64](ds, []uint64{0, 0}, []uint64{4, 4})
					require.NoError(t, err)
					require.Equal(t, c.want, s)
					s, err = ReadSlice[float64](ds, []uint64{1, 1}, []uint64{3, 3})
					require.NoError(t, err)
					require.Equal(t, []float64{c.want[5], c.want[6], c.want[7], c.want[9], c.want[10], c.want[11], c.want[13], c.want[14], c.want[15]}, s)
				} else {
					s, err := ReadSlice[float64](ds, []uint64{1}, []uint64{n - 1})
					require.NoError(t, err)
					require.Equal(t, c.want[1:], s)
				}
			})
		}
	}
}

func TestEmptyUnlimitedRead(t *testing.T) {
	for _, file := range []string{fillV3, fillLatest} {
		got, err := Read[float64](openDS(t, file, "empty_unlim"))
		require.NoError(t, err)
		require.Empty(t, got)
	}
}

func TestFillValueHelperEncodings(t *testing.T) {
	// ReadSlice on the partial dataset exercises layout v3 + B-tree; the
	// message variants are covered in internal/core.
	ds := openDS(t, fillV3, "partial")
	got, err := ReadSlice[float64](ds, []uint64{2, 2}, []uint64{2, 2})
	require.NoError(t, err)
	require.Equal(t, full(4, -999), got)
}

// TestSliceMatchesRead compares ReadSlice with a naive reference built from
// Read() (value == linear index) for contiguous and chunked layouts, rank 1-3.
func TestSliceMatchesRead(t *testing.T) {
	shapes := map[string][]uint64{"1d": {30}, "2d": {5, 6}, "3d": {4, 5, 6}}
	for _, layout := range []string{"contig", "chunk"} {
		for rank, dims := range shapes {
			name := layout + rank
			ds := openDS(t, fillV3, name)
			all, err := Read[float64](ds)
			require.NoError(t, err)

			for _, sel := range selectionsFor(dims) {
				t.Run(fmt.Sprintf("%s/%v", name, sel), func(t *testing.T) {
					got, err := ReadSlice[float64](ds, sel.Start, sel.Count)
					require.NoError(t, err)
					require.Equal(t, naive(all, dims, sel), got)
				})
			}
		}
	}

	// The cases from the bug report.
	ds := openDS(t, fillV3, "contig3d")
	got, err := ReadSlice[float64](ds, []uint64{0, 1, 0}, []uint64{2, 2, 6})
	require.NoError(t, err)
	want := append(seq(6, 18), seq(36, 48)...)
	require.Equal(t, want, got)
}

func seq(lo, hi int) []float64 {
	var out []float64
	for i := lo; i < hi; i++ {
		out = append(out, float64(i))
	}
	return out
}

// selectionsFor generates a spread of selections for dims: full, full rows
// and partial rows in each dimension.
func selectionsFor(dims []uint64) []hyperslabSelection {
	n := len(dims)
	var out []hyperslabSelection
	add := func(s, c, st, b []uint64) {
		out = append(out, hyperslabSelection{Start: s, Count: c, Stride: st, Block: b})
	}
	// Full dataset, then each leading-dimension variation.
	full := make([]uint64, n)
	zero := make([]uint64, n)
	ones := make([]uint64, n)
	for i := range dims {
		full[i], ones[i] = dims[i], 1
	}
	add(zero, full, ones, ones)
	// One row/plane in the first dimension, rest full.
	c := append([]uint64(nil), full...)
	c[0] = 1
	st := append([]uint64(nil), zero...)
	st[0] = 1
	add(st, c, ones, ones)
	// Two leading rows starting at 1, rest full (linear run for contiguous).
	c = append([]uint64(nil), full...)
	c[0] = 2
	add(st, c, ones, ones)
	// Partial in the middle dimension / last dimension.
	for d := 0; d < n; d++ {
		s := append([]uint64(nil), zero...)
		c := append([]uint64(nil), full...)
		s[d], c[d] = 1, 2
		add(s, c, ones, ones)
	}
	return out
}

// naive builds the expected selection from the full row-major data.
func naive(all []float64, dims []uint64, s hyperslabSelection) []float64 {
	coords := make([][]uint64, len(dims))
	for i := range dims {
		for c := uint64(0); c < s.Count[i]; c++ {
			for b := uint64(0); b < s.Block[i]; b++ {
				coords[i] = append(coords[i], s.Start[i]+c*s.Stride[i]+b)
			}
		}
	}
	var out []float64
	var rec func(d int, off uint64)
	rec = func(d int, off uint64) {
		if d == len(dims) {
			out = append(out, all[off])
			return
		}
		stride := uint64(1)
		for _, x := range dims[d+1:] {
			stride *= x
		}
		for _, c := range coords[d] {
			rec(d+1, off+c*stride)
		}
	}
	rec(0, 0)
	return out
}

func TestReadSliceOverflow(t *testing.T) {
	for _, name := range []string{"contig1d", "chunk1d"} {
		ds := openDS(t, fillV3, name)
		require.NotPanics(t, func() {
			_, err := ReadSlice[float64](ds, []uint64{math.MaxUint64 - 1}, []uint64{4})
			require.Error(t, err)
			_, err = ReadSlice[float64](ds, []uint64{2}, []uint64{math.MaxUint64})
			require.Error(t, err)
		})
	}
}

// TestReadLimitBeforeAllocation patches a tiny file to declare 4 Gi int8
// elements and checks that a full-range ReadSlice fails against a 1 MiB
// limit without having allocated anything close to the declared size.
func TestReadLimitBeforeAllocation(t *testing.T) {
	data, err := os.ReadFile("testdata/c_interop/fill_v3.h5")
	require.NoError(t, err)
	// Dataspace v1 body with rank 1, dims {30}, maxdims {30}; patch both to 4 Gi.
	hdr := []byte{1, 1, 1, 0, 0, 0, 0, 0, 30, 0, 0, 0, 0, 0, 0, 0, 30, 0, 0, 0, 0, 0, 0, 0}
	patched := 0
	for i := 0; i+len(hdr) <= len(data); i++ {
		if bytes.Equal(data[i:i+len(hdr)], hdr) {
			data[i+8], data[i+12], data[i+16], data[i+20] = 0, 1, 0, 1
			patched++
		}
	}
	require.Positive(t, patched)
	path := t.TempDir() + "/huge.h5"
	require.NoError(t, os.WriteFile(path, data, 0o600))

	for _, name := range []string{"contig1d", "chunk1d"} {
		ds := openDS(t, path, name, WithMaxReadBytes(1<<20))
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		_, err := ReadSlice[float64](ds, []uint64{0}, []uint64{1 << 32})
		runtime.ReadMemStats(&after)
		require.Error(t, err, name)
		require.Contains(t, err.Error(), "limit")
		require.Less(t, after.TotalAlloc-before.TotalAlloc, uint64(64<<20), name)
	}
}
