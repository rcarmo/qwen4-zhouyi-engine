/*
 * Opt-in M1 hardware smoke test: /dev/aipu capability query + buffer alloc/mmap/free round-trip.
 */

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "zhouyi.h"

static int check(zhouyi_dev *dev, zhouyi_buf *buf, size_t nbytes, int type, const char *name) {
    if (zhouyi_req_buf(dev, buf, nbytes, type) != 0) {
        fprintf(stderr, "%s: REQ_BUF failed: %s\n", name, strerror(errno));
        return 1;
    }
    uint32_t *w = buf->va;
    for (size_t i = 0; i < nbytes / 4; i++) w[i] = (uint32_t) (i * 2654435761u ^ (uintptr_t) buf->pa);
    int bad = 0;
    for (size_t i = 0; i < nbytes / 4; i++) {
        uint32_t want = (uint32_t) (i * 2654435761u ^ (uintptr_t) buf->pa);
        if (w[i] != want) { bad = 1; break; }
    }
    uint32_t da = 0;
    if (zhouyi_dev_addr_checked(dev, buf, &da) != 0) bad = 1;
    printf("%s: %zu B pa=0x%llx dev_addr=0x%08x %s\n", name, nbytes,
           (unsigned long long) buf->pa, da, bad ? "MISMATCH" : "ok");
    if (zhouyi_free_buf(dev, buf) != 0) bad = 1;
    return bad;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/dev/aipu";
    zhouyi_dev dev;
    if (zhouyi_open(&dev, path) != 0) {
        fprintf(stderr, "open %s failed: %s\n", path, strerror(errno));
        return 1;
    }
    printf("isa_version=%u clusters=%u cores=%u tec=%u asid0=0x%llx grid=%d\n",
           dev.isa_version, dev.cluster_cnt, dev.core_cnt, dev.tec_cnt,
           (unsigned long long) dev.asid0, dev.grid_id);

    int rc = 0;
    zhouyi_buf b[3];
    rc |= check(&dev, &b[0], 64 << 10, AIPU_MM_DATA_TYPE_REUSE, "reuse");
    rc |= check(&dev, &b[1], 64 << 10, AIPU_MM_DATA_TYPE_STACK, "stack");
    rc |= check(&dev, &b[2], 4 << 10,  AIPU_MM_DATA_TYPE_TCB,   "tcb");

    if (zhouyi_close(&dev) != 0) rc = 1;
    printf(rc ? "M1 FAIL\n" : "M1 PASS\n");
    return rc;
}
