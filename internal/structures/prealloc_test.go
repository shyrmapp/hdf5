package structures

import (
	"bytes"
	"encoding/binary"
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"
)

// allocated returns the bytes fn allocated in total (not live).
func allocated(fn func()) uint64 {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	fn()
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc
}

// A tiny file whose SNOD / local heap header claims a huge body must be
// rejected before the body buffer is allocated.
func TestSizeClaimsCheckedBeforeAlloc(t *testing.T) {
	sb := createMockSuperblock()

	snod := make([]byte, 64)
	copy(snod, "SNOD")
	snod[4] = 1
	binary.LittleEndian.PutUint16(snod[6:8], 0xFFFF)

	heap := make([]byte, 64)
	copy(heap, "HEAP")
	binary.LittleEndian.PutUint64(heap[8:], 8<<20) // data segment size
	binary.LittleEndian.PutUint64(heap[24:], 0x20) // data segment address

	cases := map[string]func() error{
		"snod": func() error { _, err := ParseSymbolTableNode(bytes.NewReader(snod), 0, sb); return err },
		"heap": func() error { _, err := LoadLocalHeap(bytes.NewReader(heap), 0, sb); return err },
	}
	for name, fn := range cases {
		t.Run(name, func(t *testing.T) {
			var err error
			n := allocated(func() { err = fn() })
			require.Error(t, err)
			require.Less(t, n, uint64(1<<20), "allocated before checking the claim against the file size")
		})
	}
}
