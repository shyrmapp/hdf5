/* rebuild: cd testdata/c_interop && h5cc -o /tmp/gen_read_values gen_read_values.c && /tmp/gen_read_values
 *
 * Value fixtures for read tests whose input the deleted Go writer used to
 * build. Written twice with the same content: read_values_v0.h5 (earliest
 * format: superblock v0, symbol-table groups, v1 B-tree chunks) and
 * read_values_latest.h5 (superblock v3, link-info groups, v4 chunk indexes),
 * and read_values_test.go runs every assertion against both. */
#include <hdf5.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { if ((x) < 0) { fprintf(stderr, "failed: %s\n", #x); exit(1); } } while (0)

static hid_t grp(hid_t loc, const char *name) {
    hid_t g = H5Gcreate2(loc, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    CK(g);
    return g;
}

/* chunk == NULL: contiguous. */
static void ds(hid_t loc, const char *name, hid_t ftype, hid_t mtype, int rank,
               const hsize_t *dims, const hsize_t *chunk, const void *buf) {
    hid_t sp = H5Screate_simple(rank, dims, NULL);
    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    if (chunk) CK(H5Pset_chunk(dcpl, rank, chunk));
    hid_t d = H5Dcreate2(loc, name, ftype, sp, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    CK(d);
    CK(H5Dwrite(d, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf));
    H5Dclose(d); H5Pclose(dcpl); H5Sclose(sp);
}

static void ds1(hid_t loc, const char *name, hid_t ftype, hid_t mtype, hsize_t n, const void *buf) {
    ds(loc, name, ftype, mtype, 1, &n, NULL, buf);
}

/* n == 0: scalar dataspace. */
static void attr(hid_t loc, const char *name, hid_t ftype, hid_t mtype, hsize_t n, const void *buf) {
    hid_t sp = n ? H5Screate_simple(1, &n, NULL) : H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, ftype, sp, H5P_DEFAULT, H5P_DEFAULT);
    CK(a);
    CK(H5Awrite(a, mtype, buf));
    H5Aclose(a); H5Sclose(sp);
}

static hid_t fixed_str(size_t n) {
    hid_t t = H5Tcopy(H5T_C_S1);
    CK(H5Tset_size(t, n));
    CK(H5Tset_strpad(t, H5T_STR_NULLPAD));
    return t;
}

static hid_t vlen_str(void) {
    hid_t t = H5Tcopy(H5T_C_S1);
    CK(H5Tset_size(t, H5T_VARIABLE));
    return t;
}

/* Contiguous int32 grids for ReadSlice / ReadHyperslab. */
static void hyperslab(hid_t file) {
    hid_t g = grp(file, "hs");
    int a[100], *b = malloc(sizeof(int) * 10000);
    for (int i = 0; i < 100; i++) a[i] = i;
    for (int i = 0; i < 10000; i++) b[i] = i; /* = r*100 + c */
    ds1(g, "i32_1d", H5T_STD_I32LE, H5T_NATIVE_INT, 100, a);
    hsize_t d2[2] = {100, 100};
    ds(g, "i32_2d", H5T_STD_I32LE, H5T_NATIVE_INT, 2, d2, NULL, b);
    free(b); H5Gclose(g);
}

/* [20,30] chunked [5,10], one dataset per type; value formulas mirrored in Go.
 * /be holds big-endian copies of four of them. */
static void typed(hid_t file) {
    hid_t g = grp(file, "typed"), be = grp(file, "be");
    hsize_t dims[2] = {20, 30}, chunk[2] = {5, 10};
    int8_t i8[600]; uint8_t u8[600]; int16_t i16[600]; uint16_t u16[600];
    int32_t i32[600], s32[600]; uint32_t u32[600]; int64_t i64[600]; uint64_t u64[600];
    float f32[600]; double f64[600];
    for (int i = 0; i < 600; i++) {
        i8[i] = i % 200 - 100; u8[i] = i % 256; i16[i] = i - 300; u16[i] = i * 7;
        i32[i] = i * 100000 - 30000000; u32[i] = (uint32_t)i * 100000;
        i64[i] = (int64_t)i * 1000000 - 300000000; u64[i] = (uint64_t)i * 1000000;
        f32[i] = i * 0.5f - 100; f64[i] = i * 0.25 - 50;
        s32[i] = i; /* r*30 + c */
    }
    ds(g, "int8", H5T_STD_I8LE, H5T_NATIVE_INT8, 2, dims, chunk, i8);
    ds(g, "uint8", H5T_STD_U8LE, H5T_NATIVE_UINT8, 2, dims, chunk, u8);
    ds(g, "int16", H5T_STD_I16LE, H5T_NATIVE_INT16, 2, dims, chunk, i16);
    ds(g, "uint16", H5T_STD_U16LE, H5T_NATIVE_UINT16, 2, dims, chunk, u16);
    ds(g, "int32", H5T_STD_I32LE, H5T_NATIVE_INT32, 2, dims, chunk, i32);
    ds(g, "uint32", H5T_STD_U32LE, H5T_NATIVE_UINT32, 2, dims, chunk, u32);
    ds(g, "int64", H5T_STD_I64LE, H5T_NATIVE_INT64, 2, dims, chunk, i64);
    ds(g, "uint64", H5T_STD_U64LE, H5T_NATIVE_UINT64, 2, dims, chunk, u64);
    ds(g, "float32", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, 2, dims, chunk, f32);
    ds(g, "float64", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 2, dims, chunk, f64);
    ds(g, "strided_i32", H5T_STD_I32LE, H5T_NATIVE_INT32, 2, dims, chunk, s32);
    ds(be, "int16", H5T_STD_I16BE, H5T_NATIVE_INT16, 2, dims, chunk, i16);
    ds(be, "uint32", H5T_STD_U32BE, H5T_NATIVE_UINT32, 2, dims, chunk, u32);
    ds(be, "float32", H5T_IEEE_F32BE, H5T_NATIVE_FLOAT, 2, dims, chunk, f32);
    ds(be, "float64", H5T_IEEE_F64BE, H5T_NATIVE_DOUBLE, 2, dims, chunk, f64);
    H5Gclose(be); H5Gclose(g);
}

/* Integer extremes, contiguous 1-D. */
static void edge(hid_t file) {
    hid_t g = grp(file, "edge");
    int8_t i8[] = {-128, -1, 0, 1, 127};
    int16_t i16[] = {-32768, -1, 0, 1, 32767};
    int32_t i32[] = {-(1 << 30), -1, 0, 1, (1 << 30) - 1};
    int64_t i64[] = {-(1LL << 60), -1, 0, 1, (1LL << 60) - 1};
    uint8_t u8[] = {0, 1, 127, 200, 255};
    uint16_t u16[] = {0, 1, 32768, 65535};
    uint32_t u32[] = {0, 1, 1u << 31, 4294967295u};
    uint64_t u64[] = {0, 1, 1ULL << 40, (1ULL << 53) - 1};
    ds1(g, "int8", H5T_STD_I8LE, H5T_NATIVE_INT8, 5, i8);
    ds1(g, "int16", H5T_STD_I16LE, H5T_NATIVE_INT16, 5, i16);
    ds1(g, "int32", H5T_STD_I32LE, H5T_NATIVE_INT32, 5, i32);
    ds1(g, "int64", H5T_STD_I64LE, H5T_NATIVE_INT64, 5, i64);
    ds1(g, "uint8", H5T_STD_U8LE, H5T_NATIVE_UINT8, 5, u8);
    ds1(g, "uint16", H5T_STD_U16LE, H5T_NATIVE_UINT16, 4, u16);
    ds1(g, "uint32", H5T_STD_U32LE, H5T_NATIVE_UINT32, 4, u32);
    ds1(g, "uint64", H5T_STD_U64LE, H5T_NATIVE_UINT64, 4, u64);
    uint8_t cls[256];
    for (int i = 0; i < 256; i++) cls[i] = (uint8_t[]){0, 1, 2, 255}[i % 4];
    hsize_t d[2] = {16, 16}, c[2] = {4, 4};
    ds(g, "classes", H5T_STD_U8LE, H5T_NATIVE_UINT8, 2, d, c, cls);
    H5Gclose(g);
}

/* Ranks 1-4, float32/int64, contiguous and chunked. */
static void shapes(hid_t file) {
    hid_t g = grp(file, "shape");
    float f100[100], f10x10[100], cf[600];
    int64_t i100[100], neg[50], ci[600];
    double *d3 = malloc(sizeof(double) * 512), d456[120], d4[360], ms[400], fl[80];
    int32_t m[150];
    for (int i = 0; i < 100; i++) { f100[i] = i * 1.5f; f10x10[i] = i * 0.25f; i100[i] = i * 1000LL; }
    for (int i = 0; i < 50; i++) neg[i] = (i - 25) * 100LL;
    for (int x = 0; x < 4; x++) for (int y = 0; y < 5; y++) for (int z = 0; z < 6; z++)
        d456[(x * 5 + y) * 6 + z] = x * 100 + y * 10 + z;
    for (int x = 0; x < 8; x++) for (int y = 0; y < 8; y++) for (int z = 0; z < 8; z++)
        d3[(x * 8 + y) * 8 + z] = x * 100 + y * 10 + z;
    for (int i = 0; i < 360; i++) d4[i] = i;
    for (int r = 0; r < 20; r++) for (int c = 0; c < 20; c++) ms[r * 20 + c] = r * 100 + c;
    for (int r = 0; r < 20; r++) for (int c = 0; c < 30; c++) {
        cf[r * 30 + c] = (r * 100 + c) * 0.5f; ci[r * 30 + c] = r * 1000LL + c * 7;
    }
    for (int i = 0; i < 80; i++) fl[i] = i;
    for (int i = 0; i < 150; i++) m[i] = i * 3;
    ds1(g, "float32_data", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, 100, f100);
    hsize_t s10[2] = {10, 10}, s456[3] = {4, 5, 6}, s888[3] = {8, 8, 8}, s4[4] = {3, 4, 5, 6};
    hsize_t s20[2] = {20, 20}, s2030[2] = {20, 30}, c10[2] = {10, 10}, s108[2] = {10, 8}, s1015[2] = {10, 15};
    ds(g, "f32_matrix", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, 2, s10, NULL, f10x10);
    ds1(g, "int64_data", H5T_STD_I64LE, H5T_NATIVE_INT64, 100, i100);
    ds1(g, "neg_data", H5T_STD_I64LE, H5T_NATIVE_INT64, 50, neg);
    ds(g, "data_3d", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, s456, NULL, d456);
    ds(g, "data_3d_stride", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, s888, NULL, d3);
    ds(g, "matrix_stride", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 2, s20, NULL, ms);
    ds(g, "data_4d", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 4, s4, NULL, d4);
    ds(g, "chunked_f32_2d", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, 2, s2030, c10, cf);
    ds(g, "chunked_i64_2d", H5T_STD_I64LE, H5T_NATIVE_INT64, 2, s2030, c10, ci);
    ds(g, "full_last", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 2, s108, NULL, fl);
    ds(g, "i32_matrix", H5T_STD_I32LE, H5T_NATIVE_INT32, 2, s1015, NULL, m);
    double c100[100];
    for (int i = 0; i < 100; i++) c100[i] = i;
    ds1(g, "contiguous_data", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 100, c100);
    int32_t zeros[1024] = {0};
    ds1(g, "remote", H5T_STD_I32LE, H5T_NATIVE_INT32, 1024, zeros);
    free(d3); H5Gclose(g);
}

static void strings_and_compounds(hid_t file) {
    hid_t g = grp(file, "str");
    hid_t s12 = fixed_str(12), s8 = fixed_str(8), s16 = fixed_str(16);
    ds1(g, "words", s12, s12, 4, "alpha\0\0\0\0\0\0\0beta\0\0\0\0\0\0\0\0gamma\0\0\0\0\0\0\0delta\0\0\0\0\0\0\0");
    char empty[24] = {0};
    ds1(g, "empty", s8, s8, 3, empty);
    char mixed[48] = {0};
    strcpy(mixed, "a"); strcpy(mixed + 16, "hello world"); strcpy(mixed + 32, "Go");
    ds1(g, "mixed", s16, s16, 3, mixed);
    H5Tclose(s12); H5Tclose(s8); H5Tclose(s16); H5Gclose(g);

    g = grp(file, "cmp");
    struct { int32_t id; float value; } rec[3] = {{10, 1.5f}, {20, 2.5f}, {30, 3.5f}};
    hid_t t = H5Tcreate(H5T_COMPOUND, 8);
    CK(H5Tinsert(t, "id", 0, H5T_STD_I32LE));
    CK(H5Tinsert(t, "value", 4, H5T_IEEE_F32LE));
    ds1(g, "records", t, t, 3, rec);
    H5Tclose(t);

    unsigned char mc[40];
    int32_t cnt[2] = {42, 99}; double w[2] = {3.14, 2.718}; int64_t fl[2] = {1, 7};
    for (int i = 0; i < 2; i++) {
        memcpy(mc + i * 20, &cnt[i], 4); memcpy(mc + i * 20 + 4, &w[i], 8); memcpy(mc + i * 20 + 12, &fl[i], 8);
    }
    t = H5Tcreate(H5T_COMPOUND, 20);
    CK(H5Tinsert(t, "count", 0, H5T_STD_I32LE));
    CK(H5Tinsert(t, "weight", 4, H5T_IEEE_F64LE));
    CK(H5Tinsert(t, "flag", 12, H5T_STD_I64LE));
    ds1(g, "mixed_compound", t, t, 2, mc);
    H5Tclose(t);

    unsigned char wx[60] = {0};
    double temp[3] = {21.5, 18.25, -3.5}; int32_t id[3] = {1, 2, 3};
    const char *name[3] = {"berlin", "oslo", "tromso"};
    for (int i = 0; i < 3; i++) {
        memcpy(wx + i * 20, &temp[i], 8); memcpy(wx + i * 20 + 8, &id[i], 4);
        memcpy(wx + i * 20 + 12, name[i], strlen(name[i]));
    }
    hid_t s = fixed_str(8);
    t = H5Tcreate(H5T_COMPOUND, 20);
    CK(H5Tinsert(t, "temp", 0, H5T_IEEE_F64LE));
    CK(H5Tinsert(t, "id", 8, H5T_STD_I32LE));
    CK(H5Tinsert(t, "name", 12, s));
    ds1(g, "weather", t, t, 3, wx);
    H5Tclose(t); H5Tclose(s); H5Gclose(g);
}

/* Each test asserts on its own subgroup's children. */
static void tree(hid_t file) {
    hid_t t = grp(file, "tree");
    hid_t sci = grp(t, "science"), phy = grp(sci, "physics");
    double e[3] = {9.8, 3.14, 2.71};
    ds1(phy, "energy", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, e);
    H5Gclose(phy); H5Gclose(sci);
    H5Gclose(grp(t, "plain"));
    hid_t five = grp(t, "five");
    int32_t two[2] = {1, 2};
    const char *names[] = {"ds_a", "ds_b", "ds_c", "ds_d", "ds_e"};
    for (int i = 0; i < 5; i++) ds1(five, names[i], H5T_STD_I32LE, H5T_NATIVE_INT32, 2, two);
    H5Gclose(five);
    hid_t mix = grp(t, "mixed");
    H5Gclose(grp(mix, "grp1")); H5Gclose(grp(mix, "grp2"));
    double d2[2] = {1, 2};
    ds1(mix, "dataset1", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 2, d2);
    H5Gclose(mix);
    hid_t a = grp(t, "a"), b = grp(a, "b"), c = grp(b, "c");
    int32_t v5[5] = {1, 2, 3, 4, 5};
    ds1(c, "data", H5T_STD_I32LE, H5T_NATIVE_INT32, 5, v5);
    H5Gclose(c); H5Gclose(b); H5Gclose(a); H5Gclose(t);
}

static void attributes(hid_t file) {
    hid_t g = grp(file, "attrs");
    hid_t vs = vlen_str(), s24 = fixed_str(24);

    hid_t x = grp(g, "scalars");
    int8_t a8 = -10; int16_t a16 = -1000; int32_t a32 = -100000; int64_t a64 = -10000000;
    uint8_t b8 = 200; uint16_t b16 = 50000; uint32_t b32 = 3000000000u; uint64_t b64 = 10000000000ULL;
    float f = 3.14159f; double d = 2.718281828;
    const char *hello = "Hello HDF5";
    attr(x, "int8_val", H5T_STD_I8LE, H5T_NATIVE_INT8, 0, &a8);
    attr(x, "int16_val", H5T_STD_I16LE, H5T_NATIVE_INT16, 0, &a16);
    attr(x, "int32_val", H5T_STD_I32LE, H5T_NATIVE_INT32, 0, &a32);
    attr(x, "int64_val", H5T_STD_I64LE, H5T_NATIVE_INT64, 0, &a64);
    attr(x, "uint8_val", H5T_STD_U8LE, H5T_NATIVE_UINT8, 0, &b8);
    attr(x, "uint16_val", H5T_STD_U16LE, H5T_NATIVE_UINT16, 0, &b16);
    attr(x, "uint32_val", H5T_STD_U32LE, H5T_NATIVE_UINT32, 0, &b32);
    attr(x, "uint64_val", H5T_STD_U64LE, H5T_NATIVE_UINT64, 0, &b64);
    attr(x, "float32_val", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, 0, &f);
    attr(x, "float64_val", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 0, &d);
    attr(x, "string_val", vs, vs, 0, &hello);
    char fixed[24] = "Temperature measurements";
    attr(x, "fixed_val", s24, s24, 0, fixed);
    H5Gclose(x);

    x = grp(g, "arrays");
    int8_t ai8[] = {-1, 0, 1, 127}; uint8_t au8[] = {0, 128, 255};
    int16_t ai16[] = {-32768, 0, 32767}; uint16_t au16[] = {0, 1000, 65535};
    int32_t ai32[] = {-100000, 0, 100000}; uint32_t au32[] = {0, 3000000000u};
    int64_t ai64[] = {-10000000000LL, 10000000000LL}; uint64_t au64[] = {0, 18446744073709551615ULL};
    float af[] = {1.5f, 2.5f, 3.5f}; double ad[] = {1.1, 2.2, 3.3};
    attr(x, "int8_slice", H5T_STD_I8LE, H5T_NATIVE_INT8, 4, ai8);
    attr(x, "uint8_slice", H5T_STD_U8LE, H5T_NATIVE_UINT8, 3, au8);
    attr(x, "int16_slice", H5T_STD_I16LE, H5T_NATIVE_INT16, 3, ai16);
    attr(x, "uint16_slice", H5T_STD_U16LE, H5T_NATIVE_UINT16, 3, au16);
    attr(x, "int32_slice", H5T_STD_I32LE, H5T_NATIVE_INT32, 3, ai32);
    attr(x, "uint32_slice", H5T_STD_U32LE, H5T_NATIVE_UINT32, 2, au32);
    attr(x, "int64_slice", H5T_STD_I64LE, H5T_NATIVE_INT64, 2, ai64);
    attr(x, "uint64_slice", H5T_STD_U64LE, H5T_NATIVE_UINT64, 2, au64);
    attr(x, "float32_slice", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, 3, af);
    attr(x, "float64_slice", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, ad);
    H5Gclose(x);

    x = grp(g, "vlen");
    const char *topics[] = {"camera_front", "camera_back", "lidar"};
    const char *only[] = {"only_one"};
    const char *mixed[] = {"hello", "", "world"};
    attr(x, "topics", vs, vs, 3, topics);
    attr(x, "single", vs, vs, 1, only);
    attr(x, "mixed", vs, vs, 3, mixed);
    H5Gclose(x);

    /* Many attributes plus children: compact attributes on an earliest-format
     * header overflow into continuation blocks; on latest they go dense. */
    x = grp(g, "many");
    char nm[16];
    for (int i = 0; i < 20; i++) { snprintf(nm, sizeof nm, "topic_%02d", i); H5Gclose(grp(x, nm)); }
    for (uint64_t i = 0; i < 10; i++) {
        snprintf(nm, sizeof nm, "attr_%02d", (int)i);
        attr(x, nm, H5T_STD_U64LE, H5T_NATIVE_UINT64, 0, &i);
    }
    H5Gclose(x);

    double dv[3] = {1, 2, 3};
    ds1(g, "data", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, dv);
    hid_t dd = H5Dopen2(g, "data", H5P_DEFAULT);
    const char *labels[] = {"x_axis", "y_axis", "z_axis"};
    attr(dd, "labels", vs, vs, 3, labels);
    for (int i = 0; i < 10; i++) {
        double m = i * 0.1;
        snprintf(nm, sizeof nm, "meta_%02d", i);
        attr(dd, nm, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 0, &m);
    }
    H5Dclose(dd);
    H5Tclose(vs); H5Tclose(s24); H5Gclose(g);
}

static void vlen_bytes(hid_t file) {
    hid_t g = grp(file, "vlen");
    hid_t t = H5Tvlen_create(H5T_STD_U8LE);
    unsigned char b0[] = {1, 2, 3}, b1[] = {0xFF}, b2[] = {0, 0xAB, 0xCD, 0xEF}, m1[] = {42, 43}, m3[] = {1};
    hvl_t bytes[3] = {{3, b0}, {1, b1}, {4, b2}};
    hvl_t mixed[5] = {{0, NULL}, {2, m1}, {0, NULL}, {1, m3}, {0, NULL}};
    ds1(g, "bytes", t, t, 3, bytes);
    ds1(g, "mixed", t, t, 5, mixed);
    hvl_t large[150];
    unsigned char *pool = malloc(150 * 150);
    for (int i = 0; i < 150; i++) {
        for (int j = 0; j < i; j++) pool[i * 150 + j] = (unsigned char)(i + j);
        large[i].len = i; large[i].p = pool + i * 150;
    }
    ds1(g, "large", t, t, 150, large);
    free(pool); H5Tclose(t); H5Gclose(g);
}

static void links(hid_t file) {
    hid_t g = grp(file, "links");
    double v[3] = {1.5, 2.5, 3.5};
    ds1(g, "data", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 3, v);
    CK(H5Lcreate_soft("/links/data", g, "soft", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_soft("/links/missing", g, "dangling", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_soft("/links/cycle_b", g, "cycle_a", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_soft("/links/cycle_a", g, "cycle_b", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_external("target.h5", "/remote", g, "ext", H5P_DEFAULT, H5P_DEFAULT));
    /* A second hard link: on latest-format headers the count lives in a refcount message. */
    CK(H5Lcreate_hard(g, "data", g, "data_alias", H5P_DEFAULT, H5P_DEFAULT));
    H5Gclose(g);
}

static void write_file(const char *name, H5F_libver_t low) {
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    CK(H5Pset_libver_bounds(fapl, low, H5F_LIBVER_LATEST));
    hid_t file = H5Fcreate(name, H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
    CK(file);
    hyperslab(file); typed(file); edge(file); shapes(file);
    strings_and_compounds(file); tree(file); attributes(file); vlen_bytes(file); links(file);
    CK(H5Fclose(file)); H5Pclose(fapl);
}

int main(void) {
    write_file("read_values_v0.h5", H5F_LIBVER_EARLIEST);
    write_file("read_values_latest.h5", H5F_LIBVER_LATEST);
    return 0;
}
