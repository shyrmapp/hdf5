package hdf5

import (
	"errors"
	"fmt"

	"github.com/shyrmapp/hdf5/internal/core"
	"github.com/shyrmapp/hdf5/internal/structures"
	"github.com/shyrmapp/hdf5/internal/utils"
)

// HDF5 signature constants.
const (
	SignatureSNOD = "SNOD" // Symbol table node signature.
)

// Object represents any HDF5 object (Group or Dataset) that can be accessed in the file structure.
type Object interface {
	Name() string
}

// Dataset represents an HDF5 dataset containing multidimensional array data.
type Dataset struct {
	file    *File
	name    string
	address uint64 // Address of object header.
}

// NamedDatatype represents an HDF5 committed (named) datatype.
// A named datatype is a datatype stored as a first-class object in the file,
// allowing it to be shared by multiple datasets.
type NamedDatatype struct {
	file     *File
	name     string
	address  uint64                // Address of object header.
	datatype *core.DatatypeMessage // The stored datatype definition.
}

// Name returns the named datatype's name.
func (n *NamedDatatype) Name() string {
	return n.name
}

// Datatype returns the underlying datatype definition.
func (n *NamedDatatype) Datatype() *core.DatatypeMessage {
	return n.datatype
}

// Name returns the dataset's name.
func (d *Dataset) Name() string {
	return d.name
}

// Address returns the object header address (for internal/debugging use).
func (d *Dataset) Address() uint64 {
	return d.address
}

// Attributes returns all attributes attached to this dataset.
func (d *Dataset) Attributes() ([]*core.Attribute, error) {
	header, err := core.ReadObjectHeader(d.file.reader, d.address, d.file.sb)
	if err != nil {
		return nil, err
	}
	if header.AttributesErr != nil {
		return nil, fmt.Errorf("failed to read attributes: %w", header.AttributesErr)
	}
	return header.Attributes, nil
}

// ListAttributes returns the names of all attributes attached to this dataset.
func (d *Dataset) ListAttributes() ([]string, error) {
	attrs, err := d.Attributes()
	if err != nil {
		return nil, err
	}

	names := make([]string, len(attrs))
	for i, attr := range attrs {
		names[i] = attr.Name
	}
	return names, nil
}

// ReadAttribute reads a single attribute by name.
func (d *Dataset) ReadAttribute(name string) (interface{}, error) {
	attrs, err := d.Attributes()
	if err != nil {
		return nil, err
	}

	for _, attr := range attrs {
		if attr.Name == name {
			// Parse and return typed value
			return attr.ReadValue()
		}
	}

	return nil, fmt.Errorf("attribute %q not found", name)
}

// Read reads the dataset values and returns them as float64 array.
// Currently supports float64, float32, int32, int64 datatypes.
// All values are converted to float64 for convenience.
func (d *Dataset) Read() ([]float64, error) {
	// Read object header for this dataset.
	header, err := core.ReadObjectHeader(d.file.reader, d.address, d.file.sb)
	if err != nil {
		return nil, err
	}

	// Use the dataset reader to get values.
	return core.ReadDatasetFloat64(d.file.reader, header, d.file.sb, d.file.maxReadBytes)
}

// ReadComplex reads a complex-number dataset (HDF5 2.0 datatype class 11)
// and returns values as complex128. Both complex128 (float64 parts) and
// complex64 (float32 parts) storage are supported.
func (d *Dataset) ReadComplex() ([]complex128, error) {
	header, err := core.ReadObjectHeader(d.file.reader, d.address, d.file.sb)
	if err != nil {
		return nil, err
	}
	return core.ReadDatasetComplex(d.file.reader, header, d.file.sb, d.file.maxReadBytes)
}

// ReadStrings reads string dataset values and returns them as string array.
// Supports fixed-length strings (null-terminated, null-padded, space-padded).
// Variable-length strings are not supported by this method; use ReadVLenBytes.
func (d *Dataset) ReadStrings() ([]string, error) {
	// Read object header for this dataset.
	header, err := core.ReadObjectHeader(d.file.reader, d.address, d.file.sb)
	if err != nil {
		return nil, err
	}

	// Use the string dataset reader.
	return core.ReadDatasetStrings(d.file.reader, header, d.file.sb, d.file.maxReadBytes)
}

// ReadCompound reads compound dataset values and returns them as array of maps.
// Each map represents one compound structure instance with field names as keys.
// Supports nested compound types, numeric types, and fixed-length strings.
func (d *Dataset) ReadCompound() ([]core.CompoundValue, error) {
	// Read object header for this dataset.
	header, err := core.ReadObjectHeader(d.file.reader, d.address, d.file.sb)
	if err != nil {
		return nil, err
	}

	// Use the compound dataset reader.
	return core.ReadDatasetCompound(d.file.reader, header, d.file.sb, d.file.maxReadBytes)
}

// ReadVLenBytes reads a variable-length dataset and returns values as [][]byte.
// Each element in the outer slice corresponds to one dataset element; each inner
// slice contains the raw bytes of that variable-length sequence.
//
// This works for any VLen datatype (VLenUint8, VLenInt32, VLenString, etc.).
// For typed sequences the caller must interpret the returned bytes according
// to the base element type and byte order.
func (d *Dataset) ReadVLenBytes() ([][]byte, error) {
	// Read object header for this dataset.
	header, err := core.ReadObjectHeader(d.file.reader, d.address, d.file.sb)
	if err != nil {
		return nil, err
	}

	// Use the variable-length dataset reader.
	return core.ReadDatasetVLenBytes(d.file.reader, header, d.file.sb, d.file.maxReadBytes)
}

// Info returns metadata about the dataset without reading actual values.
func (d *Dataset) Info() (string, error) {
	header, err := core.ReadObjectHeader(d.file.reader, d.address, d.file.sb)
	if err != nil {
		return "", err
	}

	info, err := core.ReadDatasetInfo(header, d.file.sb)
	if err != nil {
		return "", err
	}

	return info.String(), nil
}

// Group represents an HDF5 group that can contain other groups and datasets.
type Group struct {
	file        *File
	name        string
	address     uint64 // Address of object header (0 if traditional/SNOD format)
	children    []Object
	symbolTable *structures.SymbolTable
	localHeap   *structures.LocalHeap
}

// Name returns the group's name.
func (g *Group) Name() string {
	return g.name
}

// Children returns all child objects (groups and datasets) within this group.
func (g *Group) Children() []Object {
	return g.children
}

// Attributes returns all attributes attached to this group.
// Note: For groups loaded via traditional format (SNOD), the address may be 0,
// and attributes cannot be retrieved (traditional format doesn't have attributes).
func (g *Group) Attributes() ([]*core.Attribute, error) {
	// Traditional format groups (SNOD) don't support attributes.
	if g.address == 0 {
		return []*core.Attribute{}, nil
	}

	// Read object header to get attributes.
	header, err := core.ReadObjectHeader(g.file.reader, g.address, g.file.sb)
	if err != nil {
		return nil, fmt.Errorf("failed to read object header: %w", err)
	}

	if header.AttributesErr != nil {
		return nil, fmt.Errorf("failed to read attributes: %w", header.AttributesErr)
	}

	// Ensure we return an empty slice instead of nil if no attributes exist.
	if header.Attributes == nil {
		return []*core.Attribute{}, nil
	}

	return header.Attributes, nil
}

// sharedGroup loads the group at address once per File. Later paths to the
// same address (hard-link aliases) get a shell that shares the already-loaded
// children, so a link diamond costs one load per group, not one per path. A
// group still being loaded (an ancestor cycle) bypasses the cache so its
// childless cut-off result is never stored. Groups cached while inside a cycle
// keep that cycle cut wherever they are reached later.
func sharedGroup(file *File, address uint64, load func() (*Group, error)) (*Group, error) {
	if g, ok := file.groupCache[address]; ok {
		shell := *g
		return &shell, nil
	}
	if file.groupLoading[address] {
		return load()
	}
	file.groupLoading[address] = true
	g, err := load()
	delete(file.groupLoading, address)
	if err == nil {
		shell := *g
		file.groupCache[address] = &shell
	}
	return g, err
}

func loadGroup(file *File, address uint64) (*Group, error) {
	if address == 0 {
		return nil, errors.New("invalid group address: 0")
	}
	return sharedGroup(file, address, func() (*Group, error) { return loadGroupUncached(file, address) })
}

func loadGroupUncached(file *File, address uint64) (*Group, error) {
	// Check signature to determine group format.
	sig := readSignature(file.reader, address)

	// SNOD always means traditional format.
	if sig == SignatureSNOD {
		return loadTraditionalGroup(file, address)
	}

	// For OHDR or v1 headers (no signature), try loading as modern group.
	// ReadObjectHeader will handle both v1 and v2 formats.
	return loadModernGroup(file, address)
}

func loadModernGroup(file *File, address uint64) (*Group, error) {
	r := file.reader
	sb := file.sb

	header, err := core.ReadObjectHeader(r, address, sb)
	if err != nil {
		return nil, fmt.Errorf("object header read failed: %w", err)
	}

	group := &Group{
		file:    file,
		name:    header.Name,
		address: address, // Store address for later Attributes() access
	}

	// Hard-link cycles are legal HDF5 (a group may link to an ancestor or
	// itself). If this group is already being loaded further up the call
	// stack, return it childless instead of recursing forever. Tracking the
	// current load path (not all visited groups) keeps diamond-shaped links
	// (same group reachable twice without a cycle) fully populated.
	if file.loadingGroups[address] {
		return group, nil
	}
	file.loadingGroups[address] = true
	defer delete(file.loadingGroups, address)

	// Load children only for groups.
	// Note: For v0 files, the root group may have ObjectTypeUnknown because
	// it has no messages (symbol table info is cached in superblock).
	isGroup := header.Type == core.ObjectTypeGroup ||
		(header.Type == core.ObjectTypeUnknown && sb.Version == core.Version0)
	if isGroup {
		// First, try to parse Link messages (modern format).
		hasLinkMessages := false
		for _, msg := range header.Messages {
			if msg.Type == core.MsgLinkMessage {
				hasLinkMessages = true

				// Parse the link message.
				linkMsg, err := structures.ParseLinkMessage(msg.Data, sb)
				if err != nil {
					return nil, fmt.Errorf("link message parse failed: %w", err)
				}

				// Process based on link type.
				switch {
				case linkMsg.IsHardLink():
					// Load the object that this link points to.
					child, err := loadObject(file, linkMsg.ObjectAddress, linkMsg.Name)
					if err != nil {
						return nil, fmt.Errorf("load child %q failed: %w", linkMsg.Name, err)
					}
					group.children = append(group.children, child)
				case linkMsg.IsSoftLink():
					// Soft links surface as unresolved *SoftLink children;
					// File.Resolve follows them on explicit access.
					group.children = append(group.children,
						&SoftLink{name: linkMsg.Name, target: linkMsg.TargetPath})
				case linkMsg.IsExternalLink():
					group.children = append(group.children,
						&ExternalLink{name: linkMsg.Name, fileName: linkMsg.FileName, objectPath: linkMsg.ObjectPath, maxReadBytes: file.maxReadBytes})
				}
			}
		}

		// Dense link storage (HDF5 1.8+): when a group has too many links to
		// store inline as Link messages, the names are kept in a v2 B-tree
		// addressed by name hash and the link message bodies in a fractal
		// heap. The OHDR carries a Link Info message (type 0x0002) holding
		// both addresses. This is the layout MET Norway's NORDRAD NetCDF-4
		// output uses for the root group.
		if !hasLinkMessages {
			for _, msg := range header.Messages {
				if msg.Type != core.MsgLinkInfo {
					continue
				}
				linkInfo, err := core.ParseLinkInfoMessage(msg.Data, sb)
				if err != nil {
					return nil, fmt.Errorf("link info parse failed: %w", err)
				}
				if !linkInfo.HasFractalHeap() || !linkInfo.HasNameBTree() {
					continue
				}
				heapObjects, err := core.ReadDenseHeapObjects(file.reader,
					linkInfo.NameBTreeAddress,
					linkInfo.FractalHeapAddress,
					sb,
				)
				if err != nil {
					return nil, fmt.Errorf("dense link read failed: %w", err)
				}
				for _, raw := range heapObjects {
					linkMsg, err := structures.ParseLinkMessage(raw, sb)
					if err != nil {
						return nil, fmt.Errorf("dense link message parse failed: %w", err)
					}
					if linkMsg.IsSoftLink() {
						group.children = append(group.children,
							&SoftLink{name: linkMsg.Name, target: linkMsg.TargetPath})
						continue
					}
					if linkMsg.IsExternalLink() {
						group.children = append(group.children,
							&ExternalLink{name: linkMsg.Name, fileName: linkMsg.FileName, objectPath: linkMsg.ObjectPath, maxReadBytes: file.maxReadBytes})
						continue
					}
					if !linkMsg.IsHardLink() {
						continue
					}
					child, err := loadObject(file, linkMsg.ObjectAddress, linkMsg.Name)
					if err != nil {
						return nil, fmt.Errorf("load child %q failed: %w", linkMsg.Name, err)
					}
					group.children = append(group.children, child)
				}
				hasLinkMessages = true
				break
			}
		}

		// Fallback to symbol table if no link messages found (older format).
		if !hasLinkMessages {
			// First check for Symbol Table message in object header
			for _, msg := range header.Messages {
				if msg.Type == core.MsgSymbolTable {
					// Symbol table message: B-tree address, then local heap address (Offset-sized).
					if btreeAddr, heapAddr, ok := symbolTableAddrs(msg.Data, sb); ok {

						group.symbolTable = &structures.SymbolTable{
							Version:      1,
							BTreeAddress: btreeAddr,
							HeapAddress:  heapAddr,
						}
					}
				}
			}

			// For v0 superblocks: if no symbol table message found in object header,
			// use cached B-tree and Heap addresses from superblock.
			// This is ONLY valid for the ROOT GROUP - superblock cached addresses point to root's symbol table.
			// For nested groups, symbol table addresses come from parent SNOD entry (CacheType=1).
			if group.symbolTable == nil && sb.Version == core.Version0 && address == sb.RootGroup {
				// Check if superblock has cached addresses
				if sb.RootBTreeAddr != 0 && sb.RootHeapAddr != 0 {
					group.symbolTable = &structures.SymbolTable{
						Version:      1,
						BTreeAddress: sb.RootBTreeAddr,
						HeapAddress:  sb.RootHeapAddr,
					}
				}
			}

			if group.symbolTable != nil {
				if err := group.loadChildren(); err != nil {
					return nil, fmt.Errorf("load children failed: %w", err)
				}
			}
		}
	}

	return group, nil
}

// symbolTableAddrs decodes a Symbol Table message: B-tree then local heap address, each Offset-sized.
func symbolTableAddrs(data []byte, sb *core.Superblock) (btree, heap uint64, ok bool) {
	n := int(sb.OffsetSize)
	if n == 0 || len(data) < 2*n {
		return 0, 0, false
	}
	return utils.ReadUint(data, n, sb.Endianness), utils.ReadUint(data[n:], n, sb.Endianness), true
}

func loadTraditionalGroup(file *File, address uint64) (*Group, error) {
	// Hard-link cycle: this SNOD is already being loaded further up the stack.
	if file.loadingGroups[address] {
		return &Group{file: file, name: "/"}, nil
	}
	file.loadingGroups[address] = true
	defer delete(file.loadingGroups, address)

	// Parse the Symbol Table Node (SNOD).
	node, err := structures.ParseSymbolTableNode(file.reader, address, file.sb)
	if err != nil {
		return nil, fmt.Errorf("symbol table node parse failed: %w", err)
	}

	// For traditional format, we need the local heap address.
	// The heap address should be in the root group's object header Symbol Table Message.
	// For now, we'll get it from the root group's symbol table message.
	// This is a bit of a chicken-and-egg problem for nested groups.

	// For root group, get heap from the symbol table message in object header.
	// For nested groups loaded via B-tree, we need to pass heap from parent.

	// TEMPORARY: Try to find heap address from root group's symbol table message.
	// This is a workaround - proper solution would pass heap address explicitly.
	var heap *structures.LocalHeap

	// Read root object header to get heap address.
	rootHeader, err := core.ReadObjectHeader(file.reader, file.sb.RootGroup, file.sb)
	if err == nil {
		// Find symbol table message.
		for _, msg := range rootHeader.Messages {
			if _, heapAddr, ok := symbolTableAddrs(msg.Data, file.sb); msg.Type == core.MsgSymbolTable && ok {
				heap, err = structures.LoadLocalHeap(file.reader, heapAddr, file.sb)
				if err != nil {
					return nil, fmt.Errorf("local heap load failed: %w", err)
				}
				break
			}
		}
	}

	if heap == nil {
		return nil, errors.New("could not find local heap for traditional group")
	}

	// Create group.
	group := &Group{
		file:      file,
		name:      "/",
		localHeap: heap,
	}

	// Load children from SNOD entries.
	for _, entry := range node.Entries {
		// Soft links have CacheType=2 and ObjectAddress=HADDR_UNDEF; the
		// target path lives in the local heap. Surface them as unresolved
		// *SoftLink children (File.Resolve follows them on access).
		if entry.IsSoftLink() {
			link, err := softLinkFromHeap(heap, entry.LinkNameOffset, uint64(entry.CachedSoftLinkOffset))
			if err != nil {
				return nil, err
			}
			group.children = append(group.children, link)
			continue
		}

		linkName, err := heap.GetString(entry.LinkNameOffset)
		if err != nil {
			return nil, fmt.Errorf("link name read failed: %w", err)
		}

		child, err := loadObject(file, entry.ObjectAddress, linkName)
		if err != nil {
			return nil, fmt.Errorf("child load failed: %w", err)
		}

		group.children = append(group.children, child)
	}

	return group, nil
}

func (g *Group) loadChildren() error {
	if g.symbolTable == nil {
		return errors.New("symbol table is nil")
	}

	// Cycle protection: only cut a B-tree that is on the current load path.
	btreeAddr := g.symbolTable.BTreeAddress
	if g.file.loadingBTrees[btreeAddr] {
		// This B-tree is already being loaded further up the call stack:
		// a true ancestor cycle. Aliased (non-ancestor) groups load fully.
		return nil
	}
	g.file.loadingBTrees[btreeAddr] = true
	defer delete(g.file.loadingBTrees, btreeAddr)

	heap, err := structures.LoadLocalHeap(g.file.reader, g.symbolTable.HeapAddress, g.file.sb)
	if err != nil {
		return fmt.Errorf("local heap load failed: %w", err)
	}

	// Detect B-tree format by reading signature.
	btreeSig := readSignature(g.file.reader, btreeAddr)

	var entries []structures.BTreeEntry
	switch btreeSig {
	case "TREE": //nolint:goconst // HDF5 B-tree signature used across multiple packages
		// v1 B-tree format (used in v0 files and some v1 files).
		entries, err = structures.ReadGroupBTreeEntries(g.file.reader, btreeAddr, g.file.sb)
	case "BTRE":
		// Modern B-tree format.
		entries, err = structures.ReadBTreeEntries(g.file.reader, btreeAddr, g.file.sb)
	default:
		return fmt.Errorf("unknown B-tree signature: %q at address 0x%X", btreeSig, btreeAddr)
	}

	if err != nil {
		return fmt.Errorf("b-tree read failed: %w", err)
	}

	for _, entry := range entries {
		// Soft links are stored in the old symbol table format with
		// CacheType=2 and ObjectAddress=HADDR_UNDEF (0xFFFFFFFFFFFFFFFF);
		// the target path is in the local heap at CachedSoftLinkOffset.
		// Like the C library, we don't resolve them during file open —
		// they surface as *SoftLink children for explicit access.
		if entry.IsSoftLink() {
			link, err := softLinkFromHeap(heap, entry.LinkNameOffset, uint64(entry.CachedSoftLinkOffset))
			if err != nil {
				return fmt.Errorf("soft link load failed: %w", err)
			}
			g.children = append(g.children, link)
			continue
		}

		// Check if this is an unnamed SNOD (offset 0 AND object is SNOD) - means we should inline its children.
		// Note: offset 0 alone is NOT sufficient - it's a valid offset for the first string in the heap!
		// We must verify the object at the address is actually a SNOD, not a regular object with name at offset 0.
		sig := readSignature(g.file.reader, entry.ObjectAddress)
		if entry.LinkNameOffset == 0 && sig == SignatureSNOD {
			// This is an unnamed SNOD container - load its children directly.
			node, err := structures.ParseSymbolTableNode(g.file.reader, entry.ObjectAddress, g.file.sb)
			if err != nil {
				return fmt.Errorf("SNOD parse failed: %w", err)
			}

			// Add each entry from the SNOD to this group.
			for _, snodEntry := range node.Entries {
				// Soft links in SNOD entries surface as children (same as above).
				if snodEntry.IsSoftLink() {
					link, err := softLinkFromHeap(heap, snodEntry.LinkNameOffset, uint64(snodEntry.CachedSoftLinkOffset))
					if err != nil {
						return fmt.Errorf("SNOD soft link load failed: %w", err)
					}
					g.children = append(g.children, link)
					continue
				}

				childName, err := heap.GetString(snodEntry.LinkNameOffset)
				if err != nil {
					return fmt.Errorf("SNOD child name read failed: %w", err)
				}

				// For nested groups with CacheType=1, pass cached symbol table addresses.
				var child Object
				if snodEntry.CacheType == structures.CacheTypeSymbolTable && snodEntry.CachedBTreeAddr != 0 {
					child, err = loadGroupWithCachedSymbolTable(g.file, snodEntry.ObjectAddress, childName,
						snodEntry.CachedBTreeAddr, snodEntry.CachedHeapAddr)
				} else {
					child, err = loadObject(g.file, snodEntry.ObjectAddress, childName)
				}
				if err != nil {
					return fmt.Errorf("SNOD child load failed: %w", err)
				}

				g.children = append(g.children, child)
			}
			continue
		}

		linkName, err := heap.GetString(entry.LinkNameOffset)
		if err != nil {
			return fmt.Errorf("link name read failed: %w", err)
		}

		// For nested groups with CacheType=1 (H5G_CACHED_STAB), use cached symbol table addresses.
		// This is critical for v0 files where nested groups store their symbol table info in the parent SNOD entry.
		var child Object
		if entry.CacheType == structures.CacheTypeSymbolTable && entry.CachedBTreeAddr != 0 {
			child, err = loadGroupWithCachedSymbolTable(g.file, entry.ObjectAddress, linkName,
				entry.CachedBTreeAddr, entry.CachedHeapAddr)
		} else {
			child, err = loadObject(g.file, entry.ObjectAddress, linkName)
		}
		if err != nil {
			return fmt.Errorf("child load failed: %w", err)
		}

		g.children = append(g.children, child)
	}

	return nil
}

// softLinkFromHeap materializes a soft-link symbol table entry: both the
// link name and the target path are stored in the group's local heap.
func softLinkFromHeap(heap *structures.LocalHeap, nameOffset, targetOffset uint64) (*SoftLink, error) {
	name, err := heap.GetString(nameOffset)
	if err != nil {
		return nil, fmt.Errorf("soft link name read failed: %w", err)
	}
	target, err := heap.GetString(targetOffset)
	if err != nil {
		return nil, fmt.Errorf("soft link target read failed: %w", err)
	}
	return &SoftLink{name: name, target: target}, nil
}

// linkFromWrapperHeader detects standalone link objects: CreateExternalLink
// stores an external link as its own object header holding a single Link
// message named after the link itself (symbol-table groups cannot hold
// external links directly). Returns the materialized link, or nil if the
// header is a regular group.
func linkFromWrapperHeader(file *File, header *core.ObjectHeader, name string) Object {
	var linkMsg *structures.LinkMessage
	count := 0
	for _, msg := range header.Messages {
		if msg.Type != core.MsgLinkMessage {
			continue
		}
		count++
		if count > 1 {
			return nil // Multiple links: a genuine new-style group.
		}
		parsed, err := structures.ParseLinkMessage(msg.Data, file.sb)
		if err != nil {
			return nil
		}
		linkMsg = parsed
	}

	// A wrapper holds exactly one non-hard link named like the object itself.
	if linkMsg == nil || linkMsg.IsHardLink() || linkMsg.Name != name {
		return nil
	}
	if linkMsg.IsSoftLink() {
		return &SoftLink{name: linkMsg.Name, target: linkMsg.TargetPath}
	}
	if linkMsg.IsExternalLink() {
		return &ExternalLink{name: linkMsg.Name, fileName: linkMsg.FileName, objectPath: linkMsg.ObjectPath, maxReadBytes: file.maxReadBytes}
	}
	return nil
}

func loadObject(file *File, address uint64, name string) (Object, error) {
	// Redirect SNODs are followed in a loop: a chain of distinct ones must not
	// recurse to its length (a stack overflow is fatal). They stay marked in
	// loadingGroups until this call returns, so a chain that loops back errors.
	var onPath []uint64
	defer func() {
		for _, a := range onPath {
			delete(file.loadingGroups, a)
		}
	}()

	// Check signature first - SNOD means traditional group format.
	for readSignature(file.reader, address) == SignatureSNOD {
		// SNOD is a symbol table node - it might be:
		// 1. A true group with multiple children.
		// 2. A redirect node with single entry (v0 files).

		node, err := structures.ParseSymbolTableNode(file.reader, address, file.sb)
		if err != nil {
			return nil, err
		}

		// If SNOD has single entry, it's likely a redirect - load the target directly.
		if len(node.Entries) == 1 {
			// Get heap from root to read the name.
			rootHeader, err := core.ReadObjectHeader(file.reader, file.sb.RootGroup, file.sb)
			if err != nil {
				return nil, err
			}

			var heap *structures.LocalHeap
			for _, msg := range rootHeader.Messages {
				if _, heapAddr, ok := symbolTableAddrs(msg.Data, file.sb); msg.Type == core.MsgSymbolTable && ok {
					heap, err = structures.LoadLocalHeap(file.reader, heapAddr, file.sb)
					if err != nil {
						return nil, err
					}
					break
				}
			}

			if heap != nil {
				entry := node.Entries[0]
				linkName, err := heap.GetString(entry.LinkNameOffset)
				if err == nil && linkName == name {
					// This is a redirect node - load the target object directly.
					// A redirect chain that returns to a SNOD on the path never ends.
					if file.loadingGroups[address] {
						return nil, fmt.Errorf("SNOD redirect cycle at 0x%x", address)
					}
					file.loadingGroups[address] = true
					onPath = append(onPath, address)
					address = entry.ObjectAddress
					continue
				}
			}
		}

		// Otherwise, treat as a real group.
		group, err := sharedGroup(file, address, func() (*Group, error) { return loadTraditionalGroup(file, address) })
		if err != nil {
			return nil, err
		}
		// Override name if provided.
		if name != "" {
			group.name = name
		}
		return group, nil
	}

	// Try reading object header (works for both v1 and v2).
	header, err := core.ReadObjectHeader(file.reader, address, file.sb)
	if err != nil {
		return nil, err
	}

	switch header.Type {
	case core.ObjectTypeGroup:
		// Standalone soft/external link objects carry a single Link message
		// and classify as groups; materialize them as link objects instead.
		if link := linkFromWrapperHeader(file, header, name); link != nil {
			return link, nil
		}
		group, err := loadGroup(file, address)
		if err != nil {
			return nil, err
		}
		// Override name if provided (but keep stored address).
		if name != "" {
			group.name = name
		}
		return group, nil
	case core.ObjectTypeDataset:
		return &Dataset{
			file:    file,
			name:    name,
			address: address, // Store address for later reading.
		}, nil
	case core.ObjectTypeDatatype:
		// Named (committed) datatype - a datatype stored as a first-class object.
		// Extract the datatype from the object header's Datatype message.
		var datatype *core.DatatypeMessage
		for _, msg := range header.Messages {
			if msg.Type == core.MsgDatatype {
				dt, err := core.ParseDatatypeMessage(msg.Data)
				if err != nil {
					return nil, fmt.Errorf("failed to parse named datatype: %w", err)
				}
				datatype = dt
				break
			}
		}
		return &NamedDatatype{
			file:     file,
			name:     name,
			address:  address,
			datatype: datatype,
		}, nil
	case core.ObjectTypeUnknown:
		// For v0 files, groups may have no messages and thus ObjectTypeUnknown.
		// Try loading as a group first.
		if file.sb.Version == core.Version0 {
			group, err := loadGroup(file, address)
			if err == nil {
				if name != "" {
					group.name = name
				}
				return group, nil
			}
			// If loading as group fails, fall through to error
		}
		return nil, fmt.Errorf("unsupported object type: %d", header.Type)
	default:
		return nil, fmt.Errorf("unsupported object type: %d", header.Type)
	}
}

// loadGroupWithCachedSymbolTable loads a group using cached symbol table addresses.
// This is used for v0 files where nested groups have their symbol table info cached
// in the parent SNOD entry (CacheType=1, H5G_CACHED_STAB).
func loadGroupWithCachedSymbolTable(file *File, address uint64, name string, btreeAddr, heapAddr uint64) (*Group, error) {
	group, err := sharedGroup(file, address, func() (*Group, error) {
		g := &Group{
			file:    file,
			name:    name,
			address: address,
			symbolTable: &structures.SymbolTable{
				Version:      1,
				BTreeAddress: btreeAddr,
				HeapAddress:  heapAddr,
			},
		}
		// Load children using the cached symbol table addresses.
		if err := g.loadChildren(); err != nil {
			return nil, fmt.Errorf("load children with cached symbol table failed: %w", err)
		}
		return g, nil
	})
	if err != nil {
		return nil, err
	}
	group.name = name
	return group, nil
}
