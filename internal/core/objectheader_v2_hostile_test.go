package core

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/stretchr/testify/require"
)

// v2Chunk builds an OHDR (flags=2: 4-byte chunk size) over msgs plus the
// checksum, followed by tail (unchecksummed bytes).
func v2Chunk(msgs, tail []byte) []byte {
	b := append([]byte("OHDR\x02\x02"), binary.LittleEndian.AppendUint32(nil, uint32(len(msgs)))...)
	b = append(b, msgs...)
	b = binary.LittleEndian.AppendUint32(b, JenkinsChecksum(b))
	return append(b, tail...)
}

func TestParseV2Header_MessageMustStayInChecksummedBlock(t *testing.T) {
	// Header claims 200 data bytes but the block holds 4: the rest is past the checksum.
	msg := []byte{byte(MsgDatatype), 200, 0, 0, 1, 2, 3, 4}
	b := v2Chunk(msg, make([]byte, 300))
	_, _, err := parseV2Header(bytes.NewReader(b), 0, 2, nil, false)
	require.Error(t, err)
}

func TestParseV2Header_MessageCapCountsEmptyMessages(t *testing.T) {
	b := v2Chunk(make([]byte, 4*(maxHeaderMessages+10)), nil)
	_, _, err := parseV2Header(bytes.NewReader(b), 0, 2, nil, false)
	require.Error(t, err)
}

func v2OCHK(msgs []byte) []byte {
	b := append([]byte("OCHK"), msgs...)
	return binary.LittleEndian.AppendUint32(b, JenkinsChecksum(b))
}

func TestParseV2ContinuationBlock_Hostile(t *testing.T) {
	t.Run("message past block", func(t *testing.T) {
		b := append(v2OCHK([]byte{byte(MsgDatatype), 200, 0, 0, 1, 2, 3, 4}), make([]byte, 300)...)
		_, _, err := parseV2ContinuationBlock(bytes.NewReader(b), 0, 16, 0, false)
		require.Error(t, err)
	})
	t.Run("trailing padding shorter than a header", func(t *testing.T) {
		// 4-byte message header + 2-byte data + 3 pad bytes
		msgs := []byte{byte(MsgDatatype), 2, 0, 0, 9, 9, 0, 0x10, 0}
		b := append(v2OCHK(msgs), make([]byte, 64)...)
		m, _, err := parseV2ContinuationBlock(bytes.NewReader(b), 0, uint64(len(msgs))+8, 0, false)
		require.NoError(t, err)
		require.Len(t, m, 1)
	})
	t.Run("message cap", func(t *testing.T) {
		b := v2OCHK(make([]byte, 4*(maxHeaderMessages+10)))
		_, _, err := parseV2ContinuationBlock(bytes.NewReader(b), 0, uint64(len(b)), 0, false)
		require.Error(t, err)
	})
}

func TestParseV1Header_ZeroSizeMessagesCapped(t *testing.T) {
	sb := &Superblock{Version: Version0, OffsetSize: 8, LengthSize: 8, Endianness: binary.LittleEndian}
	b := make([]byte, 16+8*(maxHeaderMessages+10))
	b[0] = 1
	binary.LittleEndian.PutUint16(b[2:], 1)
	binary.LittleEndian.PutUint32(b[8:], 0xFFFFFFF0) // declared size far past the file
	msgs, _, _, err := parseV1Header(bytes.NewReader(b), 0, sb)
	require.Error(t, err)
	require.Nil(t, msgs)
}

// The checksummed block is parsed in place: peak allocation is about one block,
// not the block plus a copy of every message.
func TestParseV2Header_NoSecondCopyOfBlock(t *testing.T) {
	var msgs []byte
	for i := 0; i < 32; i++ {
		msgs = append(msgs, byte(MsgDatatype), 0x60, 0xEA, 0) // 60000 data bytes
		msgs = append(msgs, make([]byte, 60000)...)
	}
	b := v2Chunk(msgs, nil)
	var m []*HeaderMessage
	var err error
	n := allocatedBytes(func() { m, _, err = parseV2Header(bytes.NewReader(b), 0, 2, nil, false) })
	require.NoError(t, err)
	require.Len(t, m, 32)
	require.Less(t, n, uint64(len(b))*3/2)
}
