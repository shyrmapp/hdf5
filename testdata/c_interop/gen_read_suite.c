/* rebuild: cd testdata/c_interop && h5cc -o /tmp/gen_read_suite gen_read_suite.c && /tmp/gen_read_suite read_suite.h5
 *
 * Read-path fixtures that the deleted Go writer used to build at test time.
 * Default libver bounds: superblock v0, symbol-table groups, v1 B-tree chunks. */
#include <hdf5.h>
#include <stdio.h>
#include <stdlib.h>

#define CK(x) do { if ((x) < 0) { fprintf(stderr, "failed: %s\n", #x); exit(1); } } while (0)

/* float64 100x100 = i, 10x10 chunks: 100 chunks under a v1 B-tree. */
static void chunked_data(hid_t file) {
    hsize_t dims[2] = {100, 100}, chunk[2] = {10, 10};
    double *buf = malloc(sizeof(double) * 100 * 100);
    for (int i = 0; i < 100 * 100; i++) buf[i] = i;
    hid_t sp = H5Screate_simple(2, dims, NULL);
    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    CK(H5Pset_chunk(dcpl, 2, chunk));
    hid_t ds = H5Dcreate2(file, "chunked_data", H5T_IEEE_F64LE, sp, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    CK(ds);
    CK(H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf));
    H5Dclose(ds); H5Pclose(dcpl); H5Sclose(sp); free(buf);
}

/* /g1/g2/nested = {7, 8, 9} carrying attributes "units" (string) and "scale"
 * (float64); soft links (absolute, chained, relative, dangling, self-cyclic),
 * an external link that must never be followed, and a committed datatype. */
static void links_and_attrs(hid_t file) {
    hid_t g1 = H5Gcreate2(file, "g1", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t g2 = H5Gcreate2(g1, "g2", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    CK(g1); CK(g2);
    hsize_t dims[1] = {3};
    int vals[3] = {7, 8, 9};
    hid_t sp = H5Screate_simple(1, dims, NULL);
    hid_t ds = H5Dcreate2(g2, "nested", H5T_STD_I32LE, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    CK(ds);
    CK(H5Dwrite(ds, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals));

    hid_t str = H5Tcopy(H5T_C_S1);
    CK(H5Tset_size(str, 3));
    CK(H5Tset_strpad(str, H5T_STR_NULLPAD));
    hid_t scalar = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(ds, "units", str, scalar, H5P_DEFAULT, H5P_DEFAULT);
    CK(H5Awrite(a, str, "dBZ"));
    H5Aclose(a);
    double scale = 0.5;
    a = H5Acreate2(ds, "scale", H5T_IEEE_F64LE, scalar, H5P_DEFAULT, H5P_DEFAULT);
    CK(H5Awrite(a, H5T_NATIVE_DOUBLE, &scale));
    H5Aclose(a);

    CK(H5Lcreate_soft("/g1/g2/nested", file, "soft", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_soft("/soft", file, "soft_chain", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_soft("/g1", file, "soft_group", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_soft("g2/nested", g1, "relative", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_soft("/nowhere", file, "dangling", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_soft("/loop", file, "loop", H5P_DEFAULT, H5P_DEFAULT));
    CK(H5Lcreate_external("/etc/passwd", "/x", file, "ext", H5P_DEFAULT, H5P_DEFAULT));

    hid_t committed = H5Tcopy(H5T_STD_U16LE);
    CK(H5Tcommit2(file, "dtype", committed, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));

    H5Tclose(committed); H5Tclose(str); H5Sclose(scalar);
    H5Dclose(ds); H5Sclose(sp); H5Gclose(g2); H5Gclose(g1);
}

int main(int argc, char **argv) {
    const char *name = argc > 1 ? argv[1] : "read_suite.h5";
    hid_t file = H5Fcreate(name, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    CK(file);
    chunked_data(file);
    links_and_attrs(file);
    CK(H5Fclose(file));
    return 0;
}
