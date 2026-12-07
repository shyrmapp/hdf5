/* Rebuild: cd testdata/c_interop && h5cc -o /tmp/gen_sizes48 gen_sizes48.c && /tmp/gen_sizes48
 * 4-byte offsets, 8-byte lengths: VLen string dataset + attribute (global heap length-size regression). */
#include "hdf5.h"
#include <stdlib.h>
#define CHK(x) do { if ((x) < 0) { fprintf(stderr, "failed: %s\n", #x); exit(1); } } while (0)
int main(void) {
    hid_t fcpl = H5Pcreate(H5P_FILE_CREATE);
    CHK(H5Pset_sizes(fcpl, 4, 8));
    hid_t f = H5Fcreate("sizes_o4_l8.h5", H5F_ACC_TRUNC, fcpl, H5P_DEFAULT);
    CHK(f);
    hid_t st = H5Tcopy(H5T_C_S1);
    CHK(H5Tset_size(st, H5T_VARIABLE));
    hsize_t n = 3;
    hid_t sp = H5Screate_simple(1, &n, NULL);
    const char *vals[3] = {"alpha", "bravo-longer-string", "c"};
    hid_t d = H5Dcreate2(f, "vs", st, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    CHK(d);
    CHK(H5Dwrite(d, st, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals));
    hid_t sc = H5Screate(H5S_SCALAR);
    const char *av = "attr-value";
    hid_t a = H5Acreate2(d, "va", st, sc, H5P_DEFAULT, H5P_DEFAULT);
    CHK(a);
    CHK(H5Awrite(a, st, &av));
    H5Aclose(a); H5Dclose(d); H5Sclose(sc); H5Sclose(sp); H5Tclose(st); H5Fclose(f);
    return 0;
}
