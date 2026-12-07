# HDF5 Go Library

> Pure Go implementation of the HDF5 file format — no CGo required

[![Version](https://img.shields.io/github/v/tag/shyrmapp/hdf5?style=flat-square&logo=github&color=blue&label=version)](https://github.com/shyrmapp/hdf5/tags)
[![Go Version](https://img.shields.io/github/go-mod/go-version/shyrmapp/hdf5?style=flat-square&logo=go)](https://go.dev)
[![CI](https://img.shields.io/github/actions/workflow/status/shyrmapp/hdf5/test.yml?branch=main&style=flat-square&logo=github&label=tests)](https://github.com/shyrmapp/hdf5/actions)
[![License](https://img.shields.io/github/license/shyrmapp/hdf5?style=flat-square&color=blue)](https://github.com/shyrmapp/hdf5/blob/main/LICENSE)

Reads files written by HDF5 1.x and 2.x libraries, including the 2.x "latest"
format (data layout v4/v5 with modern chunk indexes), complex datatypes, and
float16. Read-only: the write API was removed in v0.20.0 (v0.19.0 is the last
release that writes).

This is the maintained hard fork of [scigolib/hdf5](https://github.com/scigolib/hdf5).

## Quick Start

```bash
go get github.com/shyrmapp/hdf5
```

```go
package main

import (
    "fmt"
    "log"
    "github.com/shyrmapp/hdf5"
)

func main() {
    file, err := hdf5.Open("data.h5")
    if err != nil {
        log.Fatal(err)
    }
    defer file.Close()

    file.Walk(func(path string, obj hdf5.Object) {
        switch v := obj.(type) {
        case *hdf5.Group:
            fmt.Printf("group   %s (%d children)\n", path, len(v.Children()))
        case *hdf5.Dataset:
            fmt.Printf("dataset %s\n", path)
        }
    })
}
```

## Features

**Reading**

- Superblocks v0/v2/v3, object headers v1/v2, traditional and dense groups
- All layouts: compact, contiguous, chunked (v1 B-tree and v4/v5 chunk
  indexes: single chunk, implicit, fixed/extensible array, v2 B-tree)
- Typed reads: `hdf5.Read[T]` and `hdf5.ReadSlice[T]` (rectangular block,
  reads only the chunks it touches) into any Go numeric type the on-disk
  type converts to without loss
- Datatypes: fixed-point (every width + sign), float16/32/64, complex
  (HDF5 2.0 class 11), fixed and variable-length strings, compounds,
  arrays, enums, references, opaque
- Compression: GZIP, LZF, SZIP (via [shyrmapp/aec](https://github.com/shyrmapp/aec)), BZIP2; Shuffle and Fletcher32 filters
- Attributes (compact and dense), hard and soft link resolution. External
  links are reported (`*ExternalLink`) but never followed: an untrusted file
  cannot make the reader open other paths.

**Not supported**: writing, SWMR, parallel I/O. Concurrent
access to the same `File` requires caller synchronization; separate `File`
instances are independent. See [ROADMAP.md](ROADMAP.md).

## Reading files you did not produce

Set a read limit sized to your data:

```go
f, err := hdf5.Open(name, hdf5.WithMaxReadBytes(256<<20))
```

How big a dataset is comes from the file itself, and a 6 KiB file can
legitimately claim to hold tens of gigabytes. Go treats memory exhaustion as a
fatal runtime error rather than a recoverable panic, so the claim is checked
before anything is allocated — `WithMaxReadBytes` is what that check compares
against. The default is 1 GiB.

Size the limit from the largest dataset you expect, not from the machine's RAM:
a limit derived from available memory makes the same file succeed on one host
and fail on another. For data legitimately larger than the limit, `ReadSlice`
reads in pieces and is bounded per piece.

See [SECURITY.md](SECURITY.md) for the full threat model and known gaps.

## Validation

- Tested against the official HDF5 test corpus (433 files;
  [documented exclusions](testdata/hdf5_official/KNOWN_FAILURES.md) for
  multi-file and intentionally corrupt inputs)
- Fixtures written by the C library (`testdata/c_interop/gen_*.c`), not by
  this package
- Fuzzed on every CI build (`FuzzRead`) over the whole read surface
- Defenses against malformed files: overflow-checked allocation, size
  limits, security regression tests

## Documentation

- [API Reference](https://pkg.go.dev/github.com/shyrmapp/hdf5)

## Development

Requires Go 1.27+. Pure-Go dependencies only (no CGo).

```bash
go test ./...          # run tests
go test -race ./...    # with race detector
go build ./cmd/...     # build tools
```

Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[issue tracker](https://github.com/shyrmapp/hdf5/issues).

## Resources

- [HDF5 Format Specification](https://docs.hdfgroup.org/documentation/hdf5/latest/_f_m_t3.html)
- [Official HDF5 Library](https://github.com/HDFGroup/hdf5)

## License

MIT — see [LICENSE](LICENSE). Forked from
[scigolib/hdf5](https://github.com/scigolib/hdf5); original work by the
scigolib contributors.
