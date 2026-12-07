package hdf5

import (
	"fmt"
	"testing"

	"github.com/shyrmapp/hdf5/internal/core"
	"github.com/stretchr/testify/require"
)

// Value tests over libhdf5-written fixtures (testdata/c_interop/gen_read_values.c),
// ported from the read tests that built their input with the deleted writer.
// Every test runs against the earliest and the latest file format.
var readValuesFiles = []string{
	"testdata/c_interop/read_values_v0.h5",
	"testdata/c_interop/read_values_latest.h5",
}

func forEachFormat(t *testing.T, fn func(t *testing.T, f *File)) {
	t.Helper()
	for _, path := range readValuesFiles {
		t.Run(path[len("testdata/c_interop/"):], func(t *testing.T) {
			f, err := Open(path)
			require.NoError(t, err)
			t.Cleanup(func() { _ = f.Close() })
			fn(t, f)
		})
	}
}

func mustDataset(t *testing.T, f *File, path string) *Dataset {
	t.Helper()
	obj, err := f.Resolve(path)
	require.NoError(t, err, path)
	ds, ok := obj.(*Dataset)
	require.True(t, ok, "%s is %T", path, obj)
	return ds
}

func mustGroup(t *testing.T, f *File, path string) *Group {
	t.Helper()
	obj, err := f.Resolve(path)
	require.NoError(t, err, path)
	g, ok := obj.(*Group)
	require.True(t, ok, "%s is %T", path, obj)
	return g
}

func floats(n int, fn func(i int) float64) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = fn(i)
	}
	return out
}

func slice(t *testing.T, ds *Dataset, start, count []uint64) []float64 {
	t.Helper()
	v, err := ReadSlice[float64](ds, start, count)
	require.NoError(t, err)
	return v
}

func TestReadValues_Slices(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		d1 := mustDataset(t, f, "/hs/i32_1d")
		require.Equal(t, floats(50, func(i int) float64 { return float64(20 + i) }), slice(t, d1, []uint64{20}, []uint64{50}))
		require.Equal(t, floats(10, func(i int) float64 { return float64(90 + i) }), slice(t, d1, []uint64{90}, []uint64{10}))
		require.Equal(t, []float64{50}, slice(t, d1, []uint64{50}, []uint64{1}))

		d2 := mustDataset(t, f, "/hs/i32_2d") // r*100 + c
		at := func(r, c int) float64 { return float64(r*100 + c) }
		block := func(r0, c0, rows, cols int) []float64 {
			return floats(rows*cols, func(i int) float64 { return at(r0+i/cols, c0+i%cols) })
		}
		require.Equal(t, block(20, 30, 50, 50), slice(t, d2, []uint64{20, 30}, []uint64{50, 50}))
		require.Equal(t, block(50, 25, 1, 50), slice(t, d2, []uint64{50, 25}, []uint64{1, 50}))
		require.Equal(t, block(10, 75, 10, 1), slice(t, d2, []uint64{10, 75}, []uint64{10, 1}))

		for name, sel := range map[string][2][]uint64{
			"past end":    {{150, 0}, {10, 10}},
			"overhang":    {{90, 90}, {20, 20}},
			"rank 1 on 2": {{50}, {10}},
			"rank 3 on 2": {{0, 0, 0}, {10, 10, 10}},
		} {
			_, err := ReadSlice[float64](d2, sel[0], sel[1])
			require.Error(t, err, name)
		}
	})
}

// value[i] per /typed dataset, i = r*30 + c over [20,30] chunked [5,10].
var typedValues = map[string]func(i int) float64{
	"int8":    func(i int) float64 { return float64(i%200 - 100) },
	"uint8":   func(i int) float64 { return float64(i % 256) },
	"int16":   func(i int) float64 { return float64(i - 300) },
	"uint16":  func(i int) float64 { return float64(i * 7) },
	"int32":   func(i int) float64 { return float64(i*100000 - 30000000) },
	"uint32":  func(i int) float64 { return float64(i * 100000) },
	"int64":   func(i int) float64 { return float64(i*1000000 - 300000000) },
	"uint64":  func(i int) float64 { return float64(i * 1000000) },
	"float32": func(i int) float64 { return float64(float32(i)*0.5 - 100) },
	"float64": func(i int) float64 { return float64(i)*0.25 - 50 },
}

func widen[T Numeric](v []T, err error) ([]float64, error) {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out, err
}

// readNative reads ds through the Go type named kind (its on-disk type),
// whole when start is nil, and widens to float64 for comparison.
func readNative(ds *Dataset, kind string, start, count []uint64) ([]float64, error) {
	if start == nil {
		switch kind {
		case "int8":
			return widen(Read[int8](ds))
		case "uint8":
			return widen(Read[uint8](ds))
		case "int16":
			return widen(Read[int16](ds))
		case "uint16":
			return widen(Read[uint16](ds))
		case "int32":
			return widen(Read[int32](ds))
		case "uint32":
			return widen(Read[uint32](ds))
		case "int64":
			return widen(Read[int64](ds))
		case "uint64":
			return widen(Read[uint64](ds))
		case "float32":
			return widen(Read[float32](ds))
		}
		return Read[float64](ds)
	}
	switch kind {
	case "int8":
		return widen(ReadSlice[int8](ds, start, count))
	case "uint8":
		return widen(ReadSlice[uint8](ds, start, count))
	case "int16":
		return widen(ReadSlice[int16](ds, start, count))
	case "uint16":
		return widen(ReadSlice[uint16](ds, start, count))
	case "int32":
		return widen(ReadSlice[int32](ds, start, count))
	case "uint32":
		return widen(ReadSlice[uint32](ds, start, count))
	case "int64":
		return widen(ReadSlice[int64](ds, start, count))
	case "uint64":
		return widen(ReadSlice[uint64](ds, start, count))
	case "float32":
		return widen(ReadSlice[float32](ds, start, count))
	}
	return ReadSlice[float64](ds, start, count)
}

func TestReadValues_ChunkedTypes(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		check := func(path, kind string, val func(int) float64) {
			ds := mustDataset(t, f, path)
			all, err := readNative(ds, kind, nil, nil)
			require.NoError(t, err, path)
			require.Equal(t, floats(600, val), all, path)
			band := floats(12*20, func(i int) float64 { return val((i/20+3)*30 + i%20 + 5) })
			got, err := readNative(ds, kind, []uint64{3, 5}, []uint64{12, 20})
			require.NoError(t, err, path)
			require.Equal(t, band, got, path)
			if kind != "int64" && kind != "uint64" {
				// Every narrower type widens to float64 exactly.
				wide, err := Read[float64](ds)
				require.NoError(t, err, path)
				require.Equal(t, all, wide, path)
			}
		}
		for name, val := range typedValues {
			check("/typed/"+name, name, val)
		}
		for _, name := range []string{"int16", "uint32", "float32", "float64"} {
			check("/be/"+name, name, typedValues[name])
		}
	})
}

func TestReadValues_IntegerExtremes(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		for name, want := range map[string][]float64{
			"int8":   {-128, -1, 0, 1, 127},
			"int16":  {-32768, -1, 0, 1, 32767},
			"int32":  {-(1 << 30), -1, 0, 1, (1 << 30) - 1},
			"uint8":  {0, 1, 127, 200, 255},
			"uint16": {0, 1, 32768, 65535},
			"uint32": {0, 1, 1 << 31, 4294967295},
		} {
			got, err := Read[float64](mustDataset(t, f, "/edge/"+name))
			require.NoError(t, err, name)
			require.Equal(t, want, got, name)
		}
		i64, err := Read[int64](mustDataset(t, f, "/edge/int64"))
		require.NoError(t, err)
		require.Equal(t, []int64{-(1 << 60), -1, 0, 1, (1 << 60) - 1}, i64)
		u64, err := Read[uint64](mustDataset(t, f, "/edge/uint64"))
		require.NoError(t, err)
		require.Equal(t, []uint64{0, 1, 1 << 40, (1 << 53) - 1}, u64)
		got, err := Read[float64](mustDataset(t, f, "/edge/classes"))
		require.NoError(t, err)
		require.Equal(t, floats(256, func(i int) float64 { return []float64{0, 1, 2, 255}[i%4] }), got)
	})
}

func TestReadValues_Shapes(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		sl := func(path string, start, count []uint64) []float64 {
			return slice(t, mustDataset(t, f, "/shape/"+path), start, count)
		}
		sl64 := func(path string, start, count []uint64) []float64 {
			v, err := readNative(mustDataset(t, f, "/shape/"+path), "int64", start, count)
			require.NoError(t, err, path)
			return v
		}
		require.Equal(t, floats(50, func(i int) float64 { return float64(float32(10+i) * 1.5) }),
			sl("float32_data", []uint64{10}, []uint64{50}))
		require.Equal(t, floats(12, func(i int) float64 { return float64(float32((i/4+2)*10+i%4+3) * 0.25) }),
			sl("f32_matrix", []uint64{2, 3}, []uint64{3, 4}))
		require.Equal(t, floats(50, func(i int) float64 { return float64((25 + i) * 1000) }),
			sl64("int64_data", []uint64{25}, []uint64{50}))
		require.Equal(t, floats(50, func(i int) float64 { return float64((i - 25) * 100) }),
			sl64("neg_data", []uint64{0}, []uint64{50}))
		// [2,3,4] out of [4,5,6] = x*100 + y*10 + z, both x planes.
		require.Equal(t, floats(24, func(i int) float64 { return float64(i/12*100 + (i/4%3)*10 + i%4) }),
			sl("data_3d", []uint64{0, 0, 0}, []uint64{2, 3, 4}))
		require.Equal(t, floats(12, func(i int) float64 { return float64(i) }),
			sl("data_4d", []uint64{0, 0, 0, 0}, []uint64{1, 1, 2, 6}))
		require.Equal(t, floats(25, func(i int) float64 { return float64(float32((i/5)*100+i%5) * 0.5) }),
			sl("chunked_f32_2d", []uint64{0, 0}, []uint64{5, 5}))
		require.Equal(t, floats(25, func(i int) float64 { return float64((i/5)*1000 + (i%5)*7) }),
			sl64("chunked_i64_2d", []uint64{0, 0}, []uint64{5, 5}))
		require.Equal(t, floats(32, func(i int) float64 { return float64(24 + i) }),
			sl("full_last", []uint64{3, 0}, []uint64{4, 8}))
		require.Equal(t, floats(15, func(i int) float64 { return float64(((i/5)*15 + i%5) * 3) }),
			sl("i32_matrix", []uint64{0, 0}, []uint64{3, 5}))
	})
}

func TestReadValues_ReadLimit(t *testing.T) {
	for _, path := range readValuesFiles {
		f, err := Open(path, WithMaxReadBytes(1024))
		require.NoError(t, err)
		_, err = Read[float64](mustDataset(t, f, "/shape/remote")) // 1024 int32 = 4096 bytes on disk
		require.ErrorContains(t, err, "WithMaxReadBytes", path)
		_ = f.Close()
	}
}

func TestReadValues_StringsAndCompounds(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		for path, want := range map[string][]string{
			"/str/words": {"alpha", "beta", "gamma", "delta"},
			"/str/empty": {"", "", ""},
			"/str/mixed": {"a", "hello world", "Go"},
		} {
			got, err := mustDataset(t, f, path).ReadStrings()
			require.NoError(t, err, path)
			require.Equal(t, want, got, path)
		}

		rows, err := mustDataset(t, f, "/cmp/records").ReadCompound()
		require.NoError(t, err)
		require.Len(t, rows, 3)
		for i, r := range rows {
			require.Equal(t, int32(10*(i+1)), r["id"])
			require.Equal(t, float32(i)+1.5, r["value"])
		}

		rows, err = mustDataset(t, f, "/cmp/mixed_compound").ReadCompound()
		require.NoError(t, err)
		require.Equal(t, []any{int32(42), 3.14, int64(1)}, []any{rows[0]["count"], rows[0]["weight"], rows[0]["flag"]})
		require.Equal(t, []any{int32(99), 2.718, int64(7)}, []any{rows[1]["count"], rows[1]["weight"], rows[1]["flag"]})

		rows, err = mustDataset(t, f, "/cmp/weather").ReadCompound()
		require.NoError(t, err)
		require.Len(t, rows, 3)
		for i, want := range []struct {
			temp float64
			id   int32
			name string
		}{{21.5, 1, "berlin"}, {18.25, 2, "oslo"}, {-3.5, 3, "tromso"}} {
			require.Equal(t, want.temp, rows[i]["temp"])
			require.Equal(t, want.id, rows[i]["id"])
			require.Equal(t, want.name, rows[i]["name"])
		}
	})
}

func TestReadValues_VLenBytes(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		read := func(path string) [][]byte {
			v, err := mustDataset(t, f, path).ReadVLenBytes()
			require.NoError(t, err, path)
			return v
		}
		require.Equal(t, [][]byte{{1, 2, 3}, {0xFF}, {0, 0xAB, 0xCD, 0xEF}}, read("/vlen/bytes"))
		mixed := read("/vlen/mixed")
		require.Len(t, mixed, 5)
		for i, want := range [][]byte{{}, {42, 43}, {}, {1}, {}} {
			require.Equal(t, len(want), len(mixed[i]), "element %d", i)
			if len(want) > 0 {
				require.Equal(t, want, mixed[i])
			}
		}
		large := read("/vlen/large")
		require.Len(t, large, 150)
		for i, b := range large {
			require.Len(t, b, i)
			for j, v := range b {
				require.Equal(t, byte(i+j), v)
			}
		}
	})
}

func TestReadValues_Tree(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		names := func(g *Group) map[string]string {
			out := map[string]string{}
			for _, c := range g.Children() {
				out[c.Name()] = fmt.Sprintf("%T", c)
			}
			return out
		}
		require.Equal(t, map[string]string{
			"ds_a": "*hdf5.Dataset", "ds_b": "*hdf5.Dataset", "ds_c": "*hdf5.Dataset",
			"ds_d": "*hdf5.Dataset", "ds_e": "*hdf5.Dataset",
		}, names(mustGroup(t, f, "/tree/five")))
		require.Equal(t, map[string]string{"grp1": "*hdf5.Group", "grp2": "*hdf5.Group", "dataset1": "*hdf5.Dataset"},
			names(mustGroup(t, f, "/tree/mixed")))
		require.Empty(t, mustGroup(t, f, "/tree/plain").Children())
		attrs, err := mustGroup(t, f, "/tree/plain").Attributes()
		require.NoError(t, err)
		require.Empty(t, attrs)

		e, err := Read[float64](mustDataset(t, f, "/tree/science/physics/energy"))
		require.NoError(t, err)
		require.Equal(t, []float64{9.8, 3.14, 2.71}, e)
		d, err := Read[float64](mustDataset(t, f, "/tree/a/b/c/data"))
		require.NoError(t, err)
		require.Equal(t, []float64{1, 2, 3, 4, 5}, d)

		var paths []string
		f.Walk(func(p string, _ Object) { paths = append(paths, p) })
		require.Subset(t, paths, []string{"/", "/tree/", "/tree/science/", "/tree/science/physics/",
			"/tree/science/physics/energy", "/tree/a/b/c/data"})
	})
}

// attrValues renders every attribute value with fmt.Sprint: exact for every
// width, without pinning which Go type the reader picks for it.
func attrValues(t *testing.T, attrs []*core.Attribute) map[string]string {
	t.Helper()
	out := map[string]string{}
	for _, a := range attrs {
		v, err := a.ReadValue()
		require.NoError(t, err, a.Name)
		out[a.Name] = fmt.Sprint(v)
	}
	return out
}

func TestReadValues_Attributes(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		group := func(path string) map[string]string {
			attrs, err := mustGroup(t, f, path).Attributes()
			require.NoError(t, err, path)
			return attrValues(t, attrs)
		}
		require.Equal(t, map[string]string{
			"int8_val": "-10", "int16_val": "-1000", "int32_val": "-100000", "int64_val": "-10000000",
			"uint8_val": "200", "uint16_val": "50000", "uint32_val": "3000000000", "uint64_val": "10000000000",
			"float32_val": "3.14159", "float64_val": "2.718281828", "string_val": "Hello HDF5",
			"fixed_val": "Temperature measurements",
		}, group("/attrs/scalars"))
		require.Equal(t, map[string]string{
			"int8_slice": "[-1 0 1 127]", "uint8_slice": "[0 128 255]",
			"int16_slice": "[-32768 0 32767]", "uint16_slice": "[0 1000 65535]",
			"int32_slice": "[-100000 0 100000]", "uint32_slice": "[0 3000000000]",
			"int64_slice": "[-10000000000 10000000000]", "uint64_slice": "[0 18446744073709551615]",
			"float32_slice": "[1.5 2.5 3.5]", "float64_slice": "[1.1 2.2 3.3]",
		}, group("/attrs/arrays"))
		require.Equal(t, map[string]string{
			"topics": "[camera_front camera_back lidar]",
			"single": "only_one", // a one-element array reads as a scalar
			"mixed":  "[hello  world]",
		}, group("/attrs/vlen"))

		many := group("/attrs/many")
		require.Len(t, many, 10)
		for i := range 10 {
			require.Equal(t, fmt.Sprint(i), many[fmt.Sprintf("attr_%02d", i)])
		}
		require.Len(t, mustGroup(t, f, "/attrs/many").Children(), 20)

		ds := mustDataset(t, f, "/attrs/data")
		attrs, err := ds.Attributes()
		require.NoError(t, err)
		got := attrValues(t, attrs)
		require.Equal(t, "[x_axis y_axis z_axis]", got["labels"])
		require.Len(t, got, 11)
		for i := range 10 {
			require.Equal(t, fmt.Sprint(float64(i)*0.1), got[fmt.Sprintf("meta_%02d", i)])
		}
		v, err := Read[float64](ds)
		require.NoError(t, err)
		require.Equal(t, []float64{1, 2, 3}, v)
	})
}

func TestReadValues_Links(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		targets := map[string]string{}
		var ext *ExternalLink
		f.Walk(func(p string, o Object) {
			switch v := o.(type) {
			case *SoftLink:
				targets[p] = v.Target()
			case *ExternalLink:
				ext = v
			}
		})
		require.Equal(t, map[string]string{
			"/links/soft": "/links/data", "/links/dangling": "/links/missing",
			"/links/cycle_a": "/links/cycle_b", "/links/cycle_b": "/links/cycle_a",
		}, targets)
		require.NotNil(t, ext)
		require.Equal(t, []string{"ext", "target.h5", "/remote"}, []string{ext.Name(), ext.FileName(), ext.ObjectPath()})

		for _, p := range []string{"/links/soft", "/links/data", "/links/data_alias"} {
			v, err := Read[float64](mustDataset(t, f, p))
			require.NoError(t, err, p)
			require.Equal(t, []float64{1.5, 2.5, 3.5}, v, p)
		}
		_, err := f.Resolve("/links/dangling")
		require.ErrorContains(t, err, "not found")
		_, err = f.Resolve("/links/cycle_a")
		require.ErrorContains(t, err, "cycle")
		_, err = f.Resolve("links/data")
		require.ErrorContains(t, err, "absolute")
	})
}

// Reads convert only where every on-disk value survives: a producer that
// widens its type must fail loudly, not be truncated.
func TestReadValues_LosslessOnly(t *testing.T) {
	forEachFormat(t, func(t *testing.T, f *File) {
		typed := func(name string) *Dataset { return mustDataset(t, f, "/typed/"+name) }
		ok := func(_ any, err error) { t.Helper(); require.NoError(t, err) }
		lossy := func(_ any, err error) { t.Helper(); require.ErrorContains(t, err, "without loss") }

		ok(Read[int32](typed("uint16")))   // unsigned into wider signed
		ok(Read[uint64](typed("uint32")))  // same kind, wider
		ok(Read[float32](typed("int16")))  // 16-bit integer fits float32's mantissa
		ok(Read[float64](typed("uint32"))) // 32-bit integer fits float64's mantissa
		ok(Read[float64](typed("float32")))
		lossy(Read[uint8](typed("uint16")))
		lossy(Read[int16](typed("uint16")))
		lossy(Read[uint32](typed("int32")))
		lossy(Read[float32](typed("uint32")))
		lossy(Read[float64](typed("int64")))
		lossy(Read[float32](typed("float64")))
		lossy(Read[int64](typed("float32")))
		lossy(ReadSlice[uint8](typed("uint16"), []uint64{0, 0}, []uint64{1, 1}))
		_, err := Read[float64](mustDataset(t, f, "/str/words"))
		require.ErrorContains(t, err, "not numeric")
	})
}
