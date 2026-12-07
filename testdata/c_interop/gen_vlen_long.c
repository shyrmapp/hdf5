/* vlen_long_attr.h5 / vlen_long_cmpd.h5: small files whose VLen strings outweigh the non-heap bytes
 * (a long `history`-style string attribute, a compound row with a long string).
 * Build: h5cc gen_vlen_long.c -o /tmp/gen && /tmp/gen */
#include <hdf5.h>
#include <string.h>
typedef struct { int id; char *name; } row_t;
int main(void) {
  static char buf[3001];
  memset(buf, 'x', 3000);
  buf[3000] = 0;
  hid_t str = H5Tcopy(H5T_C_S1);
  H5Tset_size(str, H5T_VARIABLE);
  hid_t f = H5Fcreate("vlen_long_attr.h5", H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  hid_t scalar = H5Screate(H5S_SCALAR);
  char *p = buf;
  hid_t a = H5Acreate2(f, "history", str, scalar, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(a, str, &p);
  H5Aclose(a);
  H5Fclose(f);
  f = H5Fcreate("vlen_long_cmpd.h5", H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  hid_t ct = H5Tcreate(H5T_COMPOUND, sizeof(row_t));
  H5Tinsert(ct, "id", HOFFSET(row_t, id), H5T_NATIVE_INT);
  H5Tinsert(ct, "name", HOFFSET(row_t, name), str);
  hsize_t d = 1;
  hid_t sp = H5Screate_simple(1, &d, NULL);
  row_t row = {7, buf};
  hid_t ds = H5Dcreate2(f, "t", ct, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  H5Dwrite(ds, ct, H5S_ALL, H5S_ALL, H5P_DEFAULT, &row);
  H5Dclose(ds);
  H5Fclose(f);
  return 0;
}
