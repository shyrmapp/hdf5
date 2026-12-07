package core

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestParseV2ContinuationBlock verifies that V2 OCHK blocks can be read back.
func TestParseV2ContinuationBlock(t *testing.T) {
	// "OCHK" + (type, size, flags, data) per message + Jenkins checksum.
	buf := []byte("OCHK")
	buf = append(buf, byte(MsgAttribute), 3, 0, 0, 0xAA, 0xBB, 0xCC,
		byte(MsgDataspace), 2, 0, 0, 0x11, 0x22)
	buf = binary.LittleEndian.AppendUint32(buf, JenkinsChecksum(buf))
	addr, size := uint64(0), uint64(len(buf))

	// Now parse it back using the reader.
	r := bytes.NewReader(buf)
	parsedMsgs, name, err := parseV2ContinuationBlock(r, addr, size, 0, false)
	require.NoError(t, err)
	assert.Empty(t, name)
	require.Len(t, parsedMsgs, 2)

	assert.Equal(t, MsgAttribute, parsedMsgs[0].Type)
	assert.Equal(t, []byte{0xAA, 0xBB, 0xCC}, parsedMsgs[0].Data)

	assert.Equal(t, MsgDataspace, parsedMsgs[1].Type)
	assert.Equal(t, []byte{0x11, 0x22}, parsedMsgs[1].Data)
}

// TestParseV2ContinuationBlock_TooSmall tests error on tiny OCHK blocks.
func TestParseV2ContinuationBlock_TooSmall(t *testing.T) {
	buf := []byte("OCHK")
	r := bytes.NewReader(buf)
	_, _, err := parseV2ContinuationBlock(r, 0, 4, 0, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "too small")
}

// TestParseV2ContinuationBlock_BadSignature tests error on invalid OCHK signature.
func TestParseV2ContinuationBlock_BadSignature(t *testing.T) {
	buf := make([]byte, 16)
	copy(buf, "XXXX")
	r := bytes.NewReader(buf)
	_, _, err := parseV2ContinuationBlock(r, 0, 16, 0, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid OCHK signature")
}
