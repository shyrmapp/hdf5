package hdf5

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// Fixture sizes_o4_l8.h5 (testdata/c_interop/gen_sizes48.c): 4-byte offsets,
// 8-byte lengths. Global heap sizes are length-sized; oracle is h5dump.
func TestVLenStrings_Offset4Length8(t *testing.T) {
	f, err := Open("testdata/c_interop/sizes_o4_l8.h5")
	require.NoError(t, err)
	defer func() { _ = f.Close() }()

	var ds *Dataset
	for _, c := range f.Root().Children() {
		if d, ok := c.(*Dataset); ok && d.Name() == "vs" {
			ds = d
		}
	}
	require.NotNil(t, ds)

	got, err := ds.ReadVLenBytes()
	require.NoError(t, err)
	require.Len(t, got, 3)
	for i, w := range []string{"alpha", "bravo-longer-string", "c"} {
		require.Equal(t, w, string(got[i]))
	}

	v, err := ds.ReadAttribute("va")
	require.NoError(t, err)
	require.Equal(t, "attr-value", v)
}
