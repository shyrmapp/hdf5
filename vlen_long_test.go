package hdf5

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A VLen string's bytes live inside its global heap collection: charging both
// the collection and the copied string against one file-size budget rejected
// small files whose strings outweigh everything else (a long `history`
// attribute, a compound row with a long string). libhdf5-written fixture.
func TestVLenLongStringsInSmallFile(t *testing.T) {
	want := strings.Repeat("x", 3000)

	f, err := Open("testdata/c_interop/vlen_long_attr.h5")
	require.NoError(t, err)
	defer f.Close()
	attrs, err := f.Root().Attributes()
	require.NoError(t, err)
	require.Len(t, attrs, 1)
	v, err := attrs[0].ReadValue()
	require.NoError(t, err)
	assert.Equal(t, want, v)

	rows, err := openDS(t, "testdata/c_interop/vlen_long_cmpd.h5", "t").ReadCompound()
	require.NoError(t, err)
	require.Len(t, rows, 1)
	assert.EqualValues(t, 7, rows[0]["id"])
	assert.Equal(t, want, rows[0]["name"])
}
