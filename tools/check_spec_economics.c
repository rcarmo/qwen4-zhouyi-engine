#include "spec_economics.h"
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)
int main(void) {
    spec_economics s;
    spec_econ_init(&s, 2);
    for (int i = 0; i < 4; ++i) {
        spec_econ_choice c = spec_econ_begin(&s);
        CHECK(c.force_plain && !c.ngram && !c.mtp);
        spec_econ_observe(&s, SPEC_ECON_PLAIN, 1, 100.0, 1, 0, 0);
    }
    CHECK(s.plain == 100.0 && s.depth == 1);
    for (int i = 0; i < 3; ++i)
        spec_econ_observe(&s, SPEC_ECON_MTP, 0, 200.0, 1, 1, 0);
    CHECK(s.arm[SPEC_ECON_MTP].parked && s.arm[SPEC_ECON_MTP].remaining == 12);
    for (int i = 0; i < 11; ++i) CHECK(!spec_econ_begin(&s).mtp);
    spec_econ_choice due = spec_econ_begin(&s);
    CHECK(due.mtp && !due.ngram);
    spec_econ_observe(&s, SPEC_ECON_MTP, 0, 200.0, 1, 1, 0);
    CHECK(s.arm[2].parked && s.arm[2].remaining == 24 && s.arm[2].interval == 24);
    for (int i = 0; i < 24; ++i) (void)spec_econ_begin(&s);
    CHECK(s.arm[2].remaining == 0);
    spec_econ_miss(&s, SPEC_ECON_MTP);
    CHECK(s.arm[2].remaining == 48 && s.arm[2].interval == 48);
    CHECK(spec_econ_begin(&s).ngram);
    for (int i = 0; i < 47; ++i) (void)spec_econ_begin(&s);
    CHECK(s.arm[2].remaining == 0);
    spec_econ_observe(&s, SPEC_ECON_MTP, 0, 120.0, 2, 1, 1);
    CHECK(!s.arm[2].parked && s.arm[2].interval == 12);
    for (int i = 0; i < 3; ++i) spec_econ_observe(&s, SPEC_ECON_MTP, 0, 120.0, 2, 1, 1);
    CHECK(s.depth == 2);
    for (int i = 0; i < 3; ++i) spec_econ_observe(&s, SPEC_ECON_MTP, 0, 200.0, 1, 2, 0);
    CHECK(s.depth == 1);
    spec_econ_init(&s, 2);
    for (int i = 0; i < 4; ++i) { (void)spec_econ_begin(&s); spec_econ_observe(&s, 0, 1, 100, 1, 0, 0); }
    for (int i = 0; i < 3; ++i) spec_econ_observe(&s, SPEC_ECON_NGRAM, 0, 200, 1, 1, 0);
    CHECK(s.arm[1].parked && !s.arm[2].parked);
    double old = s.plain;
    spec_econ_observe(&s, 0, 1, -1, 1, 0, 0);
    spec_econ_observe(&s, 0, 1, NAN, 1, 0, 0);
    CHECK(s.plain == old);
    puts("PASS portable speculation economics, park/reprobe and MTP hysteresis");
    return 0;
}
