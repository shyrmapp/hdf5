# HDF5 Go Library - Development Roadmap

**Current version**: see [CHANGELOG.md](CHANGELOG.md) for release history

## 🎯 Vision

A pure-Go HDF5 library: no CGo, cross-platform, verified against the official
C library. Read support covers the default HDF5 format produced by any 1.x/2.x
release. Read-only since v0.20.0: no write API, no external-link following.

## 📅 Planned

### Shipped in v0.15 / v0.16

- ✅ float16 read (`H5T_IEEE_F16LE/BE`)
- ✅ Soft link resolution (`File.Resolve`, `SoftLink`/`ExternalLink`
  objects, cycle detection)
- ✅ Data layout v4/v5 read with all five modern chunk indexes — files
  written under `H5F_LIBVER_LATEST` (h5py `libver="latest"`) now read
- ✅ Complex datatype read (`Dataset.ReadComplex`)

### Remaining gaps (v0.18.x candidates)

- Paged fixed/extensible-array data blocks; v2 B-tree chunk index depth > 1
- float16/complex in attributes and hyperslab selections

### v1.0.0 — Long-term support

- API freeze after community validation of the v0.15/v0.16 features.
- Multi-level B-tree v2 (node splits/merges) if dense-group workloads
  demand it — deliberately deferred while trees fit one leaf.

## ❌ Not planned

- **Writing** — removed in v0.20.0; v0.19.0 is the last release that writes.
- **Following external links** — removed in v0.20.0; an untrusted file must
  not steer the reader to other paths on disk.

## 📚 Resources

- [CHANGELOG.md](CHANGELOG.md) — full release history
- [UPSTREAM.md](UPSTREAM.md) — format-spec and C-library version tracking
- [GitHub Discussions](https://github.com/shyrmapp/hdf5/discussions) — support
