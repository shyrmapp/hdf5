package core

import (
	"errors"
	"fmt"
	"io"
	"math"
	"reflect"
)

// Numeric is the set of element types a dataset can be read into.
type Numeric interface {
	~int8 | ~int16 | ~int32 | ~int64 |
		~uint8 | ~uint16 | ~uint32 | ~uint64 |
		~float32 | ~float64
}

// CheckLossless reports an error unless every value of datatype converts to
// T exactly: same-kind widenings, unsigned into a wider signed type, and
// integers into a float whose mantissa holds them (float32: up to 16 bits,
// float64: up to 32). A producer that changes its on-disk type then fails
// loudly instead of being silently truncated.
func CheckLossless[T Numeric](datatype *DatatypeMessage) error {
	t := reflect.TypeFor[T]()
	size := uint64(t.Size())
	stored := uint64(datatype.Size)
	var ok bool
	switch k := t.Kind(); {
	case datatype.Class == DatatypeFloat:
		ok = (k == reflect.Float32 || k == reflect.Float64) && size >= stored
	case datatype.Class != DatatypeFixed:
		return fmt.Errorf("datatype %s is not numeric", datatype)
	case k == reflect.Float32 || k == reflect.Float64:
		ok = stored*2 <= size
	case datatype.IsSignedFixedPoint():
		ok = isSignedKind(k) && size >= stored
	default: // unsigned
		ok = (!isSignedKind(k) && size >= stored) || (isSignedKind(k) && size > stored)
	}
	if !ok {
		return fmt.Errorf("cannot read %s into %s without loss", datatype, t)
	}
	return nil
}

func isSignedKind(k reflect.Kind) bool {
	return k == reflect.Int8 || k == reflect.Int16 || k == reflect.Int32 || k == reflect.Int64
}

// ConvertInto decodes len(dst) elements of datatype from raw into dst. The
// caller checks CheckLossless first; raw must hold len(dst) elements.
func ConvertInto[T Numeric](dst []T, raw []byte, datatype *DatatypeMessage) error {
	n := len(dst)
	if uint64(len(raw)) < uint64(n)*uint64(datatype.Size) {
		return errors.New("data truncated")
	}
	bo := datatype.GetByteOrder()
	switch {
	case datatype.IsFloat64():
		for i := range dst {
			dst[i] = T(math.Float64frombits(bo.Uint64(raw[i*8:])))
		}
	case datatype.IsFloat32():
		for i := range dst {
			dst[i] = T(math.Float32frombits(bo.Uint32(raw[i*4:])))
		}
	case datatype.IsFloat16():
		for i := range dst {
			dst[i] = T(float16ToFloat64(bo.Uint16(raw[i*2:])))
		}
	case datatype.IsFixedPoint():
		return convertFixed(dst, raw, datatype)
	default:
		return fmt.Errorf("unsupported datatype for numeric read: %s", datatype)
	}
	return nil
}

// ReadDatasetRaw is readDatasetRaw for the typed public readers: the
// dataset's raw element bytes, its datatype and element count.
func ReadDatasetRaw(r io.ReaderAt, header *ObjectHeader, sb *Superblock, maxBytes uint64) ([]byte, *DatatypeMessage, uint64, error) {
	return readDatasetRaw(r, header, sb, maxBytes)
}

//nolint:gocognit,gocyclo,cyclop // flat width x sign dispatch; one tight loop per case keeps the hot path branch-free
func convertFixed[T Numeric](dst []T, raw []byte, datatype *DatatypeMessage) error {
	bo := datatype.GetByteOrder()
	signed := datatype.IsSignedFixedPoint()
	//nolint:gosec // G115: two's-complement reinterpretation of the stored bits
	switch {
	case datatype.Size == 1 && signed:
		for i := range dst {
			dst[i] = T(int8(raw[i]))
		}
	case datatype.Size == 1:
		for i := range dst {
			dst[i] = T(raw[i])
		}
	case datatype.Size == 2 && signed:
		for i := range dst {
			dst[i] = T(int16(bo.Uint16(raw[i*2:])))
		}
	case datatype.Size == 2:
		for i := range dst {
			dst[i] = T(bo.Uint16(raw[i*2:]))
		}
	case datatype.Size == 4 && signed:
		for i := range dst {
			dst[i] = T(int32(bo.Uint32(raw[i*4:])))
		}
	case datatype.Size == 4:
		for i := range dst {
			dst[i] = T(bo.Uint32(raw[i*4:]))
		}
	case datatype.Size == 8 && signed:
		for i := range dst {
			dst[i] = T(int64(bo.Uint64(raw[i*8:])))
		}
	case datatype.Size == 8:
		for i := range dst {
			dst[i] = T(bo.Uint64(raw[i*8:]))
		}
	default:
		return fmt.Errorf("unsupported fixed-point width %d bytes", datatype.Size)
	}
	return nil
}
