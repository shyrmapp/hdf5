package hdf5

import (
	"errors"
	"fmt"

	"github.com/shyrmapp/hdf5/internal/core"
)

// ChunkDims returns the chunk dimensions of a chunked dataset (one per dataset
// dimension) by reading only the
// layout and dataspace messages; the chunk index is not walked.
//
// Returns an error if the dataset is not chunked.
func (d *Dataset) ChunkDims() ([]uint64, error) {
	header, err := core.ReadObjectHeader(d.file.reader, d.address, d.file.sb)
	if err != nil {
		return nil, fmt.Errorf("failed to read object header: %w", err)
	}
	var layoutMsg, dataspaceMsg *core.HeaderMessage
	for _, msg := range header.Messages {
		switch msg.Type {
		case core.MsgDataLayout:
			layoutMsg = msg
		case core.MsgDataspace:
			dataspaceMsg = msg
		}
	}
	if layoutMsg == nil {
		return nil, errors.New("data layout message not found")
	}
	if dataspaceMsg == nil {
		return nil, errors.New("dataspace message not found")
	}
	layout, err := core.ParseDataLayoutMessage(layoutMsg.Data, d.file.sb)
	if err != nil {
		return nil, fmt.Errorf("failed to parse layout: %w", err)
	}
	if !layout.IsChunked() {
		return nil, errors.New("ChunkDims only supports chunked datasets")
	}
	dataspace, err := core.ParseDataspaceMessage(dataspaceMsg.Data)
	if err != nil {
		return nil, fmt.Errorf("failed to parse dataspace: %w", err)
	}
	if err := layout.ValidateChunkDims(len(dataspace.Dimensions), 0); err != nil {
		return nil, err
	}
	// Drop the trailing element-size pseudo-dimension.
	dims := layout.ChunkSize
	if len(dims) > len(dataspace.Dimensions) {
		dims = dims[:len(dataspace.Dimensions)]
	}
	return dims, nil
}
