package hdf5

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// Fixture made by `h5repack -l CHUNK=2x3 -f FLET -f GZIP=4 matrix_2x3.h5`:
// Deflate emits chunk+4 bytes (the checksum) before Fletcher32 strips them.
func TestReadFletcher32ThenDeflate(t *testing.T) {
	file, err := Open("testdata/flet_gzip_chunked.h5")
	require.NoError(t, err)
	defer file.Close()
	obj, err := file.Resolve("/matrix")
	require.NoError(t, err)
	ds, ok := obj.(*Dataset)
	require.True(t, ok)
	data, err := Read[float64](ds)
	require.NoError(t, err)
	require.Len(t, data, 6)
}
