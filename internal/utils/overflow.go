// Package utils provides overflow-checked arithmetic and size validation
// shared by the HDF5 parsers.
package utils

import (
	"fmt"
	"math"
)

// CheckMultiplyOverflow checks if multiplying two uint64 values would overflow.
// Returns an error if overflow would occur.
func CheckMultiplyOverflow(a, b uint64) error {
	if a == 0 || b == 0 {
		return nil // No overflow when either is zero
	}

	if a > math.MaxUint64/b {
		return fmt.Errorf("multiplication overflow: %d * %d exceeds uint64 max", a, b)
	}

	return nil
}

// SafeMultiply multiplies two uint64 values and returns the result if no overflow occurs.
// Returns 0 and an error if overflow would occur.
func SafeMultiply(a, b uint64) (uint64, error) {
	if err := CheckMultiplyOverflow(a, b); err != nil {
		return 0, err
	}
	return a * b, nil
}

// ValidateBufferSize validates that a buffer size is within reasonable limits.
// maxSize parameter allows different limits for different use cases.
func ValidateBufferSize(size, maxSize uint64, description string) error {
	if size == 0 {
		return fmt.Errorf("%s: size cannot be zero", description)
	}

	if size > maxSize {
		return fmt.Errorf("%s: size %d exceeds maximum %d", description, size, maxSize)
	}

	return nil
}

// Common buffer size limits.
const (
	// MaxChunkSize limits chunk size to 1GB (reasonable for in-memory processing).
	MaxChunkSize = 1024 * 1024 * 1024 // 1GB

	// MaxAttributeSize limits attribute size to 64MB.
	MaxAttributeSize = 64 * 1024 * 1024 // 64MB

	// MaxStringSize limits string size to 16MB.
	MaxStringSize = 16 * 1024 * 1024 // 16MB

	// MaxHyperslabElements limits hyperslab selection to 1 billion elements.
	MaxHyperslabElements = 1_000_000_000
)
