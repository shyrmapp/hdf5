package core

import (
	"encoding/binary"
	"testing"

	"github.com/shyrmapp/hdf5/internal/utils"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestParseLinkInfoMessage tests decoding of Link Info messages.
func TestParseLinkInfoMessage(t *testing.T) {
	tests := []struct {
		name        string
		data        []byte
		sb          *Superblock
		want        *LinkInfoMessage
		wantErr     bool
		errContains string
	}{
		{
			name: "basic message without creation order",
			data: []byte{
				0x00, // version
				0x00, // flags
				// Fractal heap address (8 bytes, little-endian)
				0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				// Name B-tree address (8 bytes, little-endian)
				0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			want: &LinkInfoMessage{
				Version:            0,
				Flags:              0,
				MaxCreationOrder:   0,
				FractalHeapAddress: 0x1000,
				NameBTreeAddress:   0x2000,
			},
			wantErr: false,
		},
		{
			name: "message with creation order tracking",
			data: []byte{
				0x00, // version
				0x01, // flags (track creation order)
				// Max creation order (8 bytes, int64, little-endian)
				0x2A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 42
				// Fractal heap address
				0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				// Name B-tree address
				0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			want: &LinkInfoMessage{
				Version:            0,
				Flags:              LinkInfoTrackCreationOrder,
				MaxCreationOrder:   42,
				FractalHeapAddress: 0x1000,
				NameBTreeAddress:   0x2000,
			},
			wantErr: false,
		},
		{
			name: "message with creation order indexing",
			data: []byte{
				0x00, // version
				0x02, // flags (index creation order)
				// Fractal heap address
				0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				// Name B-tree address
				0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				// Creation order B-tree address
				0x00, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			want: &LinkInfoMessage{
				Version:                   0,
				Flags:                     LinkInfoIndexCreationOrder,
				MaxCreationOrder:          0,
				FractalHeapAddress:        0x1000,
				NameBTreeAddress:          0x2000,
				CreationOrderBTreeAddress: 0x3000,
			},
			wantErr: false,
		},
		{
			name: "message with both tracking and indexing",
			data: []byte{
				0x00, // version
				0x03, // flags (track + index creation order)
				// Max creation order
				0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 100
				// Fractal heap address
				0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				// Name B-tree address
				0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				// Creation order B-tree address
				0x00, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			want: &LinkInfoMessage{
				Version:                   0,
				Flags:                     LinkInfoTrackCreationOrder | LinkInfoIndexCreationOrder,
				MaxCreationOrder:          100,
				FractalHeapAddress:        0x1000,
				NameBTreeAddress:          0x2000,
				CreationOrderBTreeAddress: 0x3000,
			},
			wantErr: false,
		},
		{
			name: "message with 4-byte offsets",
			data: []byte{
				0x00, // version
				0x00, // flags
				// Fractal heap address (4 bytes)
				0x00, 0x10, 0x00, 0x00,
				// Name B-tree address (4 bytes)
				0x00, 0x20, 0x00, 0x00,
			},
			sb: &Superblock{
				OffsetSize: 4,
				Endianness: binary.LittleEndian,
			},
			want: &LinkInfoMessage{
				Version:            0,
				Flags:              0,
				MaxCreationOrder:   0,
				FractalHeapAddress: 0x1000,
				NameBTreeAddress:   0x2000,
			},
			wantErr: false,
		},
		{
			name: "too short (less than 2 bytes)",
			data: []byte{0x00},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			wantErr:     true,
			errContains: "too short",
		},
		{
			name: "invalid version",
			data: []byte{
				0x01, // invalid version
				0x00, // flags
				0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			wantErr:     true,
			errContains: "version",
		},
		{
			name: "invalid flags (reserved bits set)",
			data: []byte{
				0x00, // version
				0x04, // invalid flags (bit 2 set)
				0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			wantErr:     true,
			errContains: "flags",
		},
		{
			name: "truncated (missing max creation order)",
			data: []byte{
				0x00, // version
				0x01, // flags (track creation order)
				// Missing max creation order!
				0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			wantErr:     true,
			errContains: "truncated",
		},
		{
			name: "truncated (missing fractal heap address)",
			data: []byte{
				0x00, // version
				0x00, // flags
				// Missing addresses!
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			wantErr:     true,
			errContains: "truncated",
		},
		{
			name: "truncated (missing creation order B-tree address)",
			data: []byte{
				0x00, // version
				0x02, // flags (index creation order)
				0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				// Missing creation order B-tree address!
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			wantErr:     true,
			errContains: "truncated",
		},
		{
			name: "negative max creation order (validation error)",
			data: []byte{
				0x00, // version
				0x01, // flags (track creation order)
				// Max creation order (8 bytes, int64, little-endian) = -1
				0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
				// Fractal heap address
				0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
				// Name B-tree address
				0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
			},
			sb: &Superblock{
				OffsetSize: 8,
				Endianness: binary.LittleEndian,
			},
			wantErr:     true,
			errContains: "invalid max creation order",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ParseLinkInfoMessage(tt.data, tt.sb)

			if tt.wantErr {
				require.Error(t, err)
				if tt.errContains != "" {
					assert.Contains(t, err.Error(), tt.errContains)
				}
				return
			}

			require.NoError(t, err)
			require.NotNil(t, got)

			assert.Equal(t, tt.want.Version, got.Version)
			assert.Equal(t, tt.want.Flags, got.Flags)
			assert.Equal(t, tt.want.MaxCreationOrder, got.MaxCreationOrder)
			assert.Equal(t, tt.want.FractalHeapAddress, got.FractalHeapAddress)
			assert.Equal(t, tt.want.NameBTreeAddress, got.NameBTreeAddress)
			assert.Equal(t, tt.want.CreationOrderBTreeAddress, got.CreationOrderBTreeAddress)
		})
	}
}

// TestLinkInfoMessageFlags tests flag helper methods.
func TestLinkInfoMessageFlags(t *testing.T) {
	tests := []struct {
		name                   string
		flags                  uint8
		wantTrackCreationOrder bool
		wantIndexCreationOrder bool
	}{
		{
			name:                   "no flags",
			flags:                  0,
			wantTrackCreationOrder: false,
			wantIndexCreationOrder: false,
		},
		{
			name:                   "track creation order only",
			flags:                  LinkInfoTrackCreationOrder,
			wantTrackCreationOrder: true,
			wantIndexCreationOrder: false,
		},
		{
			name:                   "index creation order only",
			flags:                  LinkInfoIndexCreationOrder,
			wantTrackCreationOrder: false,
			wantIndexCreationOrder: true,
		},
		{
			name:                   "both flags set",
			flags:                  LinkInfoTrackCreationOrder | LinkInfoIndexCreationOrder,
			wantTrackCreationOrder: true,
			wantIndexCreationOrder: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			msg := &LinkInfoMessage{Flags: tt.flags}

			assert.Equal(t, tt.wantTrackCreationOrder, msg.HasCreationOrderTracking())
			assert.Equal(t, tt.wantIndexCreationOrder, msg.HasCreationOrderIndex())
		})
	}
}

// TestLinkInfoMessageAddressHelpers tests address helper methods.
func TestLinkInfoMessageAddressHelpers(t *testing.T) {
	tests := []struct {
		name               string
		msg                *LinkInfoMessage
		wantHasFractalHeap bool
		wantHasNameBTree   bool
	}{
		{
			name: "no addresses",
			msg: &LinkInfoMessage{
				FractalHeapAddress:        0,
				NameBTreeAddress:          0,
				CreationOrderBTreeAddress: 0,
			},
			wantHasFractalHeap: false,
			wantHasNameBTree:   false,
		},
		{
			name: "fractal heap only",
			msg: &LinkInfoMessage{
				FractalHeapAddress:        0x1000,
				NameBTreeAddress:          0,
				CreationOrderBTreeAddress: 0,
			},
			wantHasFractalHeap: true,
			wantHasNameBTree:   false,
		},
		{
			name: "all addresses",
			msg: &LinkInfoMessage{
				FractalHeapAddress:        0x1000,
				NameBTreeAddress:          0x2000,
				CreationOrderBTreeAddress: 0x3000,
			},
			wantHasFractalHeap: true,
			wantHasNameBTree:   true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.wantHasFractalHeap, tt.msg.HasFractalHeap())
			assert.Equal(t, tt.wantHasNameBTree, tt.msg.HasNameBTree())
		})
	}
}

// TestReadUint64Helper tests the readUint64 helper function.
func TestReadUint64Helper(t *testing.T) {
	tests := []struct {
		name       string
		buf        []byte
		size       int
		endianness binary.ByteOrder
		want       uint64
	}{
		{
			name:       "1 byte",
			buf:        []byte{0x42},
			size:       1,
			endianness: binary.LittleEndian,
			want:       0x42,
		},
		{
			name:       "2 bytes little-endian",
			buf:        []byte{0x34, 0x12},
			size:       2,
			endianness: binary.LittleEndian,
			want:       0x1234,
		},
		{
			name:       "2 bytes big-endian",
			buf:        []byte{0x12, 0x34},
			size:       2,
			endianness: binary.BigEndian,
			want:       0x1234,
		},
		{
			name:       "4 bytes little-endian",
			buf:        []byte{0x78, 0x56, 0x34, 0x12},
			size:       4,
			endianness: binary.LittleEndian,
			want:       0x12345678,
		},
		{
			name:       "4 bytes big-endian",
			buf:        []byte{0x12, 0x34, 0x56, 0x78},
			size:       4,
			endianness: binary.BigEndian,
			want:       0x12345678,
		},
		{
			name:       "8 bytes little-endian",
			buf:        []byte{0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01},
			size:       8,
			endianness: binary.LittleEndian,
			want:       0x0102030405060708,
		},
		{
			name:       "8 bytes big-endian",
			buf:        []byte{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08},
			size:       8,
			endianness: binary.BigEndian,
			want:       0x0102030405060708,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := utils.ReadUint(tt.buf, tt.size, tt.endianness)
			assert.Equal(t, tt.want, got)
		})
	}
}
