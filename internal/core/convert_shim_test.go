package core

import "io"

// Shims keeping the float64-era conversion tests pointed at ConvertInto.
func convertToFloat64(raw []byte, datatype *DatatypeMessage, n, maxBytes uint64) ([]float64, error) {
	if err := checkReadSize(n, 8, maxBytes, "dataset"); err != nil {
		return nil, err
	}
	out := make([]float64, n)
	if err := ConvertInto(out, raw, datatype); err != nil {
		return nil, err
	}
	return out, nil
}

func ReadDatasetFloat64(r io.ReaderAt, header *ObjectHeader, sb *Superblock, maxBytes uint64) ([]float64, error) {
	raw, datatype, n, err := readDatasetRaw(r, header, sb, maxBytes)
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return []float64{}, nil
	}
	return convertToFloat64(raw, datatype, n, maxBytes)
}
