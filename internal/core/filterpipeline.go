package core

import (
	"bytes"
	"compress/bzip2"
	"compress/gzip"
	"compress/zlib"
	"encoding/binary"
	"errors"
	"fmt"
	"io"

	"github.com/shyrmapp/hdf5/internal/utils"
)

// FilterID represents HDF5 filter identifiers.
type FilterID uint16

// Filter identifier constants define compression and processing filters for datasets.
const (
	FilterDeflate     FilterID = 1     // GZIP compression.
	FilterShuffle     FilterID = 2     // Shuffle filter.
	FilterFletcher    FilterID = 3     // Fletcher32 checksum.
	FilterSZIP        FilterID = 4     // SZIP compression.
	FilterNBit        FilterID = 5     // N-bit compression.
	FilterScaleOffset FilterID = 6     // Scale-offset filter.
	FilterBZIP2       FilterID = 307   // BZIP2 compression.
	FilterLZF         FilterID = 32000 // LZF compression (PyTables/h5py).
)

// Human-readable filter labels. Extracted as constants so goconst doesn't
// flag the string-literal duplication across source + helper tests.
const (
	filterGZIPName = "GZIP"
	filterSZIPName = "SZIP"
)

// FilterPipelineMessage represents the filter pipeline for a dataset.
type FilterPipelineMessage struct {
	Version    uint8
	NumFilters uint8
	Filters    []Filter
}

// Filter represents a single filter in the pipeline.
type Filter struct {
	ID            FilterID
	NameLength    uint16
	Flags         uint16
	NumClientData uint16
	Name          string
	ClientData    []uint32
}

// ParseFilterPipelineMessage parses filter pipeline message (type 0x000B).
func ParseFilterPipelineMessage(data []byte) (*FilterPipelineMessage, error) {
	if len(data) < 2 {
		return nil, errors.New("filter pipeline message too short")
	}

	version := data[0]
	numFilters := data[1]

	// Support version 1 and 2.
	if version < 1 || version > 2 {
		return nil, fmt.Errorf("unsupported filter pipeline version: %d", version)
	}

	pipeline := &FilterPipelineMessage{
		Version:    version,
		NumFilters: numFilters,
		Filters:    make([]Filter, 0, numFilters),
	}

	offset := 2

	// Version 1 has 6 bytes reserved after num filters.
	if version == 1 {
		offset += 6
	}

	// Parse each filter.
	for i := uint8(0); i < numFilters; i++ {
		// v1: id, name length, flags, count (8 bytes).
		// v2: id, [name length only if id >= 256], flags, count (6 or 8 bytes).
		if offset+6 > len(data) {
			return nil, fmt.Errorf("filter pipeline truncated at filter %d", i)
		}

		filter := Filter{}

		// Filter ID (2 bytes).
		filter.ID = FilterID(binary.LittleEndian.Uint16(data[offset : offset+2]))
		offset += 2

		var nameLength uint16
		if version == 1 || filter.ID >= 256 {
			if offset+6 > len(data) {
				return nil, fmt.Errorf("filter pipeline truncated at filter %d", i)
			}
			nameLength = binary.LittleEndian.Uint16(data[offset : offset+2])
			offset += 2
		}
		filter.NameLength = nameLength

		// Flags (2 bytes).
		filter.Flags = binary.LittleEndian.Uint16(data[offset : offset+2])
		offset += 2

		// Number of client data values (2 bytes).
		filter.NumClientData = binary.LittleEndian.Uint16(data[offset : offset+2])
		offset += 2

		// Filter name: v1 pads it to an 8-byte boundary, v2 does not.
		if nameLength > 0 {
			padded := int(nameLength)
			if version == 1 && padded%8 != 0 {
				padded += 8 - (padded % 8)
			}

			if offset+padded > len(data) {
				return nil, fmt.Errorf("filter name truncated at filter %d", i)
			}

			// Extract name (up to first null).
			nameBytes := data[offset : offset+int(nameLength)]
			for idx, b := range nameBytes {
				if b == 0 {
					filter.Name = string(nameBytes[:idx])
					break
				}
			}
			if filter.Name == "" {
				filter.Name = string(nameBytes)
			}

			offset += padded
		}

		// Client data (array of uint32).
		if filter.NumClientData > 0 {
			dataSize := int(filter.NumClientData) * 4
			if offset+dataSize > len(data) {
				return nil, fmt.Errorf("filter client data truncated at filter %d", i)
			}

			filter.ClientData = make([]uint32, filter.NumClientData)
			for j := uint16(0); j < filter.NumClientData; j++ {
				filter.ClientData[j] = binary.LittleEndian.Uint32(data[offset : offset+4])
				offset += 4
			}

			// Version 1: client data is padded to 8-byte boundary.
			if version == 1 {
				if dataSize%8 != 0 {
					offset += 8 - (dataSize % 8)
				}
			}
		}

		pipeline.Filters = append(pipeline.Filters, filter)
	}

	return pipeline, nil
}

// ApplyFilters applies filter pipeline to decompress/decode chunk data.
// filterMask is the chunk's filter exclusion mask: bit i set means pipeline
// filter i was skipped at write time (H5Z semantics), e.g. an optional
// compression filter that did not shrink the chunk.
// maxOutput bounds what any single decompression step may produce. HDF5 chunks
// are fixed-size — even edge chunks are stored full-size — so the caller knows
// exactly how many bytes a chunk must decompress to, and anything beyond that
// is a malformed or hostile file rather than legitimate data. Pass 0 when the
// expected size is genuinely unknown and MaxChunkSize is used instead.
func (fp *FilterPipelineMessage) ApplyFilters(data []byte, filterMask uint32, maxOutput uint64) ([]byte, error) {
	if maxOutput == 0 || maxOutput > utils.MaxChunkSize {
		maxOutput = utils.MaxChunkSize
	}
	if fp == nil || len(fp.Filters) == 0 {
		return data, nil
	}

	// Filters are applied in REVERSE order during decompression.
	// (they were applied forward during compression).
	result := data

	for i := len(fp.Filters) - 1; i >= 0; i-- {
		filter := fp.Filters[i]

		if filterMask&(1<<uint(i)) != 0 {
			// Filter was skipped when the chunk was written.
			continue
		}

		// A Fletcher32 earlier in the pipeline was applied before this
		// filter, so this stage's output still carries its 4-byte checksum.
		stageMax := maxOutput
		for j := 0; j < i; j++ {
			if fp.Filters[j].ID == FilterFletcher && filterMask&(1<<uint(j)) == 0 {
				stageMax += 4
			}
		}

		filtered, err := applyFilter(filter, result, stageMax)
		if err != nil {
			return nil, fmt.Errorf("filter %d (%s) failed: %w", filter.ID, filterName(filter.ID), err)
		}
		result = filtered

		// LZF filter: ensure output matches expected size from cd_values[2].
		// The HDF5 LZF filter stores the expected uncompressed chunk size in cd_values[2].
		// If decompression produces less data than expected, pad with zeros.
		// This can happen with sparse chunks or chunks at dataset boundaries.
		if filter.ID == FilterLZF && len(filter.ClientData) >= 3 && filter.ClientData[2] > 0 {
			expectedSize := int(min(uint64(filter.ClientData[2]), maxOutput))
			if len(result) < expectedSize {
				// Pad with zeros to match expected size
				padded := make([]byte, expectedSize)
				copy(padded, result)
				result = padded
			}
		}
	}

	return result, nil
}

// applyFilter applies a single filter.
func applyFilter(filter Filter, data []byte, maxOutput uint64) ([]byte, error) {
	switch filter.ID {
	case FilterDeflate:
		return applyDeflate(data, maxOutput)

	case FilterShuffle:
		return applyShuffle(data, filter.ClientData)

	case FilterFletcher:
		// Fletcher32 is a checksum - just verify and strip it.
		return applyFletcher32(data)

	case FilterBZIP2:
		return applyBZIP2(data, maxOutput)

	case FilterLZF:
		// LZF filter: check if data is actually uncompressed.
		// HDF5 stores data uncompressed if compression doesn't help.
		// cd_values[2] contains the expected uncompressed chunk size.
		if len(filter.ClientData) >= 3 && filter.ClientData[2] > 0 {
			expectedSize := int(filter.ClientData[2])
			if len(data) == expectedSize {
				// Data is already uncompressed (compression didn't help)
				return data, nil
			}
		}
		return applyLZF(data, maxOutput)

	case FilterSZIP:
		return applySZIP(filter.ClientData, data, maxOutput)

	default:
		return nil, fmt.Errorf("unsupported filter ID: %d", filter.ID)
	}
}

// applyDeflate decompresses GZIP/deflate compressed data.
// HDF5 uses raw deflate (zlib), not gzip format.
//
// Compatibility fallback: releases of this library up to v0.14 wrote
// gzip-wrapped (RFC 1952) streams instead of zlib (RFC 1950). Sniff the
// gzip magic so those files stay readable.
func applyDeflate(data []byte, maxOutput uint64) ([]byte, error) {
	var reader io.ReadCloser
	var err error
	if len(data) >= 2 && data[0] == 0x1f && data[1] == 0x8b {
		reader, err = gzip.NewReader(bytes.NewReader(data))
		if err != nil {
			return nil, fmt.Errorf("gzip reader creation failed: %w", err)
		}
	} else {
		reader, err = zlib.NewReader(bytes.NewReader(data))
		if err != nil {
			return nil, fmt.Errorf("zlib reader creation failed: %w", err)
		}
	}
	defer func() { _ = reader.Close() }()

	// Deflate expands at most 1032:1, so the hint never exceeds what this
	// input can produce, however large a chunk the file claims.
	decompressed, err := readAllBounded(reader, maxOutput, uint64(len(data))*1032)
	if err != nil {
		return nil, fmt.Errorf("deflate decompression failed: %w", err)
	}

	return decompressed, nil
}

// applyShuffle reverses shuffle filter.
// Shuffle reorders bytes to improve compression.
func applyShuffle(data []byte, clientData []uint32) ([]byte, error) {
	if len(clientData) == 0 {
		return nil, errors.New("shuffle filter missing element size")
	}

	elementSize := int(clientData[0])
	if elementSize <= 0 || elementSize > len(data) {
		return nil, fmt.Errorf("invalid shuffle element size: %d", elementSize)
	}

	numElements := len(data) / elementSize
	if len(data)%elementSize != 0 {
		return nil, errors.New("data size not multiple of element size")
	}

	result := make([]byte, len(data))

	// Reverse shuffle: data is organized as [all byte0][all byte1]...[all byteN].
	// We need to interleave them back.
	for elemIdx := 0; elemIdx < numElements; elemIdx++ {
		for byteIdx := 0; byteIdx < elementSize; byteIdx++ {
			srcPos := byteIdx*numElements + elemIdx
			dstPos := elemIdx*elementSize + byteIdx
			result[dstPos] = data[srcPos]
		}
	}

	return result, nil
}

// applyFletcher32 verifies and strips the Fletcher32 checksum (the last 4
// bytes of the stored chunk).
func applyFletcher32(data []byte) ([]byte, error) {
	if len(data) < 4 {
		return nil, errors.New("data too short for Fletcher32 checksum")
	}
	payload, stored := data[:len(data)-4], data[len(data)-4:]
	// The checksum is stored little-endian. Releases of this library up to
	// v0.14 computed it differently (little-endian words, true mod 65535);
	// accept that variant so their files stay readable.
	sum := binary.LittleEndian.Uint32(stored)
	if sum != fletcher32(payload) && sum != legacyFletcher32(payload) {
		return nil, errors.New("fletcher32 checksum mismatch: chunk is corrupt")
	}
	return payload, nil
}

// fletcher32 is H5_checksum_fletcher32: Fletcher-32 over big-endian 16-bit
// words (an odd trailing byte is the high byte of a final word). The folding
// reduction (x&0xffff)+(x>>16), not a true mod 65535, is part of the format:
// the two differ when a sum lands on 65535.
func fletcher32(data []byte) uint32 {
	fold := func(x uint32) uint32 { return x&0xffff + x>>16 }
	var sum1, sum2 uint32
	words := len(data) / 2
	for i := 0; words > 0; {
		n := min(words, 360) // 360 words cannot overflow uint32
		words -= n
		for ; n > 0; n-- {
			sum1 += uint32(data[i])<<8 | uint32(data[i+1])
			sum2 += sum1
			i += 2
		}
		sum1, sum2 = fold(sum1), fold(sum2)
	}
	if len(data)%2 != 0 {
		sum1 += uint32(data[len(data)-1]) << 8
		sum2 += sum1
		sum1, sum2 = fold(sum1), fold(sum2)
	}
	sum1, sum2 = fold(sum1), fold(sum2)
	return sum2<<16 | sum1
}

// legacyFletcher32 is the variant earlier releases of this library wrote.
func legacyFletcher32(data []byte) uint32 {
	var sum1, sum2 uint32
	i := 0
	for ; i+1 < len(data); i += 2 {
		sum1 = (sum1 + (uint32(data[i]) | uint32(data[i+1])<<8)) % 65535
		sum2 = (sum2 + sum1) % 65535
	}
	if i < len(data) {
		sum1 = (sum1 + uint32(data[i])) % 65535
		sum2 = (sum2 + sum1) % 65535
	}
	return sum2<<16 | sum1
}

// applyBZIP2 decompresses BZIP2-compressed data.
// BZIP2 is a high-compression algorithm providing better compression than GZIP.
// Uses stdlib compress/bzip2 for decompression.
func applyBZIP2(data []byte, maxOutput uint64) ([]byte, error) {
	reader := bzip2.NewReader(bytes.NewReader(data))

	decompressed, err := readAllBounded(reader, maxOutput, 0)
	if err != nil {
		return nil, fmt.Errorf("bzip2 decompression failed: %w", err)
	}

	return decompressed, nil
}

// applyLZF decompresses LZF-compressed data.
// LZF is a very fast compression algorithm used by PyTables and h5py.
func applyLZF(data []byte, maxOutput uint64) ([]byte, error) {
	if len(data) == 0 {
		return data, nil
	}

	decompressed, err := lzfDecompress(data, maxOutput)
	if err != nil {
		return nil, fmt.Errorf("lzf decompression failed: %w", err)
	}
	return decompressed, nil
}

// lzfDecompress decompresses LZF-compressed data.
// LZF format consists of segments:
//   - Literal run (000LLLLL): L+1 bytes of uncompressed data
//   - Short backref (RRROXXXX XXXXXXXX): 3-8 bytes from offset 1-8192
//   - Long backref (111OXXXX XXXXXXXX RRRRRRRR): 9-264 bytes from offset 1-8192
func lzfDecompress(input []byte, maxOutput uint64) ([]byte, error) {
	inLen := len(input)
	if inLen == 0 {
		return input, nil
	}
	if maxOutput == 0 || maxOutput > utils.MaxChunkSize {
		maxOutput = utils.MaxChunkSize
	}

	// Pre-allocate output buffer (LZF typically achieves 40-50% compression).
	output := make([]byte, 0, min(uint64(inLen)*2, maxOutput))
	inPos := 0

	for inPos < inLen {
		// Compression-bomb guard: LZF backreferences can each expand up to 264
		// bytes, so a small input can drive an unbounded output loop.
		if uint64(len(output)) > maxOutput {
			return nil, fmt.Errorf(
				"lzf: decompressed data exceeds the %d byte chunk size", maxOutput)
		}
		// Read control byte.
		ctrl := input[inPos]
		inPos++

		// Check segment type based on top 3 bits.
		if (ctrl & 0xE0) == 0 {
			// Literal run: 000LLLLL
			runLen := int(ctrl) + 1

			if inPos+runLen > inLen {
				return nil, errors.New("lzf: truncated literal run")
			}

			output = append(output, input[inPos:inPos+runLen]...)
			inPos += runLen
		} else {
			// Backreference (short or long).
			if inPos >= inLen {
				return nil, errors.New("lzf: truncated backreference")
			}

			// Read offset (13 bits across 2 bytes).
			offsetHigh := int(ctrl & 0x1F)
			offsetLow := int(input[inPos]) //nolint:gosec // G602: inPos < inLen == len(input) checked above
			inPos++

			offset := (offsetHigh << 8) | offsetLow
			offset++ // Offset is 1-based in encoding

			// Determine run length.
			var runLen int
			if (ctrl & 0xE0) == 0xE0 {
				// Long backreference: 111OXXXX XXXXXXXX RRRRRRRR
				if inPos >= inLen {
					return nil, errors.New("lzf: truncated long backreference")
				}
				runLen = int(input[inPos]) + 9 //nolint:gosec // G602: inPos < inLen == len(input) checked above
				inPos++
			} else {
				// Short backreference: RRROXXXX XXXXXXXX
				runBits := (ctrl >> 5) & 0x07
				runLen = int(runBits) + 2
			}

			// Validate offset.
			if offset > len(output) {
				return nil, fmt.Errorf("lzf: invalid offset %d (output size: %d)", offset, len(output))
			}

			// Copy from earlier position in output.
			srcPos := len(output) - offset
			for i := 0; i < runLen; i++ {
				output = append(output, output[srcPos+i])
			}
		}
	}

	// The loop-top guard runs before each segment, so the last one can overshoot.
	if uint64(len(output)) > maxOutput {
		return nil, fmt.Errorf("lzf: decompressed data exceeds the %d byte chunk size", maxOutput)
	}
	return output, nil
}

// filterName returns human-readable filter name.
func filterName(id FilterID) string {
	switch id {
	case FilterDeflate:
		return filterGZIPName
	case FilterShuffle:
		return "Shuffle"
	case FilterFletcher:
		return "Fletcher32"
	case FilterBZIP2:
		return "BZIP2"
	case FilterLZF:
		return "LZF"
	case FilterSZIP:
		return filterSZIPName
	case FilterNBit:
		return "N-bit"
	case FilterScaleOffset:
		return "Scale-Offset"
	default:
		return fmt.Sprintf("Unknown-%d", id)
	}
}

// readAllBounded reads r to EOF, refusing to buffer more than limit bytes.
//
// This is the compression-bomb guard: a chunk of a few KiB can declare
// gigabytes of output, and io.ReadAll would faithfully allocate all of it.
// Reading one byte past the limit is enough to tell "exactly at the limit"
// from "over it".
//
// sizeHint, if nonzero, pre-sizes the buffer (capped at limit+1) so a chunk
// of known size decompresses without io.ReadAll's grow-and-copy; callers
// bound it by what the compressed input can actually produce.
func readAllBounded(r io.Reader, limit, sizeHint uint64) ([]byte, error) {
	// Normalize here rather than at the call sites: a helper where an
	// unspecified limit silently means "unbounded" is a footgun.
	if limit == 0 || limit > utils.MaxChunkSize {
		limit = utils.MaxChunkSize
	}

	out := make([]byte, 0, max(min(sizeHint, limit)+1, 512))
	lr := io.LimitReader(r, int64(limit)+1)
	for {
		n, err := lr.Read(out[len(out):cap(out)])
		out = out[:len(out)+n]
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, err
		}
		if len(out) == cap(out) {
			out = append(out, 0)[:len(out)] // grow
		}
	}
	if uint64(len(out)) > limit {
		return nil, fmt.Errorf(
			"decompressed data exceeds the %d byte chunk size; refusing to continue", limit)
	}
	return out, nil
}
