package hdf5

import (
	"fmt"
	"sort"
	"testing"

	"github.com/stretchr/testify/require"
)

// walkPaths opens path and returns every walked object path.
func walkPaths(t *testing.T, path string) []string {
	t.Helper()
	f, err := Open(path, WithMaxReadBytes(256<<20))
	require.NoError(t, err)
	defer func() { _ = f.Close() }()
	var got []string
	f.Walk(func(p string, _ Object) { got = append(got, p) })
	sort.Strings(got)
	return got
}

// TestSymbolTableGroupSizes: traditional (symbol-table) groups in files with
// 4-byte offsets used to be mis-decoded (the Symbol Table message was read as
// two 8-byte addresses). Fixtures written by libhdf5 (stab_gen.c.txt); h5dump
// lists grp/d00000..d00004.
func TestSymbolTableGroupSizes(t *testing.T) {
	for _, fn := range []string{"stab_o4l4.h5", "stab_o4l8.h5"} {
		t.Run(fn, func(t *testing.T) {
			got := walkPaths(t, "testdata/c_interop/"+fn)
			want := []string{"/", "/grp/"}
			for i := 0; i < 5; i++ {
				want = append(want, fmt.Sprintf("/grp/d%05d", i))
			}
			require.Equal(t, want, got)
		})
	}
}

// TestMultiLevelGroupBTree: 400 links in an old-style group force a level-1
// group B-tree (verified in the fixture: root TREE level 1, 4 leaves).
func TestMultiLevelGroupBTree(t *testing.T) {
	for _, fn := range []string{"stab_multilevel_o8.h5", "stab_multilevel_o4.h5"} {
		t.Run(fn, func(t *testing.T) {
			got := walkPaths(t, "testdata/c_interop/"+fn)
			require.Len(t, got, 403) // root + grp + d00000 + 400 soft links
		})
	}
}

// TestSymbolTableUncachedSizes: when the parent's SNOD entry carries no cached
// symbol table (CacheType 0; libhdf5 writes them cached, so the fixtures were
// patched with the entry's cache cleared; h5dump still lists all 5 datasets),
// the group is decoded from the Symbol Table message in its object header,
// whose two addresses are Offset-sized.
func TestSymbolTableUncachedSizes(t *testing.T) {
	for _, fn := range []string{"stab_uncached_o4l4.h5", "stab_uncached_o4l8.h5", "stab_uncached_o8l8.h5"} {
		t.Run(fn, func(t *testing.T) {
			require.Equal(t, []string{"/", "/late/", "/late/d00000", "/late/d00001", "/late/d00002", "/late/d00003", "/late/d00004"},
				walkPaths(t, "testdata/c_interop/"+fn))
		})
	}
}
