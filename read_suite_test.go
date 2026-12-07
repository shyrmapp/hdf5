package hdf5

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// readSuite holds libhdf5-written fixtures for read paths whose tests used to
// build their input with this package's own (deleted) writer.
// Generator: testdata/c_interop/gen_read_suite.c.
const readSuite = "testdata/c_interop/read_suite.h5"

func openReadSuite(t *testing.T) *File {
	t.Helper()
	f, err := Open(readSuite)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	return f
}

func TestReadSuite_Links(t *testing.T) {
	f := openReadSuite(t)

	for _, path := range []string{"/g1/g2/nested", "/soft", "/soft_chain", "/soft_group/g2/nested"} {
		obj, err := f.Resolve(path)
		require.NoError(t, err, path)
		ds, ok := obj.(*Dataset)
		require.True(t, ok, "%s resolved to %T", path, obj)
		got, err := ds.Read()
		require.NoError(t, err, path)
		require.Equal(t, []float64{7, 8, 9}, got, path)
	}

	for path, want := range map[string]string{
		"/dangling":       "",
		"/loop":           "cycle",
		"/g1/relative":    "relative soft link",
		"/ext/x":          "external links are not followed",
		"/g1/g2/nested/x": "",
		"relative/path":   "absolute",
	} {
		_, err := f.Resolve(path)
		require.Error(t, err, path)
		require.ErrorContains(t, err, want, path)
	}

	// An external link is returned as metadata and never opened.
	obj, err := f.Resolve("/ext")
	require.NoError(t, err)
	ext, ok := obj.(*ExternalLink)
	require.True(t, ok, "got %T", obj)
	require.Equal(t, "ext", ext.Name())
	require.Equal(t, "/etc/passwd", ext.FileName())
	require.Equal(t, "/x", ext.ObjectPath())

	// Walk lists soft links as links, the committed datatype as a datatype.
	kinds := map[string]string{}
	f.Walk(func(p string, o Object) {
		switch v := o.(type) {
		case *SoftLink:
			kinds[p] = "soft:" + v.Target()
		case *NamedDatatype:
			require.NotNil(t, v.Datatype())
			kinds[p] = "datatype"
		}
	})
	require.Equal(t, "soft:/g1/g2/nested", kinds["/soft"])
	require.Equal(t, "datatype", kinds["/dtype"])
}

func TestReadSuite_Attributes(t *testing.T) {
	obj, err := openReadSuite(t).Resolve("/g1/g2/nested")
	require.NoError(t, err)
	ds := obj.(*Dataset)

	names, err := ds.ListAttributes()
	require.NoError(t, err)
	require.ElementsMatch(t, []string{"units", "scale"}, names)

	v, err := ds.ReadAttribute("scale")
	require.NoError(t, err)
	require.Equal(t, 0.5, v)
	v, err = ds.ReadAttribute("units")
	require.NoError(t, err)
	require.Equal(t, "dBZ", v)
	_, err = ds.ReadAttribute("missing")
	require.Error(t, err)
}

func chunkedData(t *testing.T) *Dataset {
	t.Helper()
	obj, err := openReadSuite(t).Resolve("/chunked_data")
	require.NoError(t, err)
	return obj.(*Dataset)
}

// chunked_data[r][c] = 100*r + c, so every value names its own position.
func TestReadSuite_Hyperslab(t *testing.T) {
	ds := chunkedData(t)

	got, err := ds.ReadHyperslab(&HyperslabSelection{
		Start: []uint64{5, 7}, Count: []uint64{3, 2},
		Stride: []uint64{20, 30}, Block: []uint64{2, 2},
	})
	require.NoError(t, err)
	want := make([]float64, 0, 24)
	for _, r := range []uint64{5, 6, 25, 26, 45, 46} {
		for _, c := range []uint64{7, 8, 37, 38} {
			want = append(want, float64(100*r+c))
		}
	}
	require.Equal(t, want, got)

	slice, err := ds.ReadSlice([]uint64{98, 9}, []uint64{2, 3}) // spans chunk edges
	require.NoError(t, err)
	require.Equal(t, []float64{9809, 9810, 9811, 9909, 9910, 9911}, slice)

	for name, sel := range map[string]*HyperslabSelection{
		"start rank":  {Start: []uint64{0}, Count: []uint64{1, 1}},
		"count rank":  {Start: []uint64{0, 0}, Count: []uint64{1}},
		"stride rank": {Start: []uint64{0, 0}, Count: []uint64{1, 1}, Stride: []uint64{1}},
		"block rank":  {Start: []uint64{0, 0}, Count: []uint64{1, 1}, Block: []uint64{1}},
		"past end":    {Start: []uint64{99, 0}, Count: []uint64{2, 1}},
		"zero stride": {Start: []uint64{0, 0}, Count: []uint64{2, 1}, Stride: []uint64{0, 1}},
	} {
		_, err := ds.ReadHyperslab(sel)
		require.Error(t, err, name)
	}
}

func TestReadSuite_ChunkIterator(t *testing.T) {
	ds := chunkedData(t)
	it, err := ds.ChunkIterator()
	require.NoError(t, err)
	require.Equal(t, []uint64{100, 100}, it.DatasetDims())
	require.Equal(t, []uint64{10, 10}, it.ChunkDims())
	require.Nil(t, it.ChunkCoords(), "no current chunk before Next")

	var calls int
	it.OnProgress(func(_, total int) { calls++; require.Equal(t, 100, total) })
	var sum float64
	for it.Next() {
		c := it.ChunkCoords()
		data, err := it.Chunk()
		require.NoError(t, err)
		vals := data.([]float64)
		require.Len(t, vals, 100)
		require.Equal(t, float64(1000*c[0]+10*c[1]), vals[0], "chunk %v", c)
		for _, v := range vals {
			sum += v
		}
	}
	require.NoError(t, it.Err())
	require.Equal(t, 100, calls)
	require.Equal(t, float64(9999*10000/2), sum)
	cur, total := it.Progress()
	require.Equal(t, 100, total)
	require.GreaterOrEqual(t, cur, 100)

	it.Reset()
	require.True(t, it.Next())
	require.Equal(t, 101, calls, "OnProgress fires again after Reset")
}
