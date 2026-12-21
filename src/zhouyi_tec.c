#include "zhouyi_tec.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Zhouyi X2 VLIW TEC Instruction Encoder (32-bit words, 4-word 16-B bundles)
 * ============================================================================ */

#define TEC_NOP 0x400C7FFFu

/* Named GPR aliases */
enum {
    R_CP   = 23,
    R_TCBP = 24,
    R_PP   = 25,
    R_SDP  = 26,
    R_DP   = 27,
    R_LP   = 28,
    R_SP   = 29,
    R_ZERO = 31,
};

/* Slot classes (bitmask of legal slots 0..3; bit 4 marks two-word DMA/AIFF) */
enum {
    SC_A    = (1u << 0) | (1u << 1), /* ALU / VEC_A */
    SC_B    = (1u << 1),             /* slot-1 only ALU */
    SC_C    = (1u << 0),             /* control */
    SC_M    = (1u << 2) | (1u << 3), /* load/store */
    SC_S2   = (1u << 2),             /* slot-2 only (mov, vst, zip, shift, logic) */
    SC_P    = (1u << 3),             /* slot-3 only (movh pN, mov4, bcast) */
    SC_DMA2 = (1u << 4),             /* two-word DMA in slots 0+1 */
};

typedef struct {
    uint32_t slots;
    uint32_t w0;
    uint32_t w1;
} tec_op;

typedef struct {
    uint32_t w[4];
} tec_bundle;

typedef struct {
    tec_bundle *b;
    size_t      len;
    size_t      cap;
    int         err;
} tec_prog;

static void prog_init(tec_prog *p) {
    memset(p, 0, sizeof(*p));
}

static void prog_free(tec_prog *p) {
    free(p->b);
    memset(p, 0, sizeof(*p));
}

static int prog_reserve(tec_prog *p, size_t add) {
    if (p->err) return -1;
    if (p->len + add <= p->cap) return 0;
    size_t ncap = p->cap ? p->cap * 2u : 256u;
    while (ncap < p->len + add) ncap *= 2u;
    tec_bundle *nb = realloc(p->b, ncap * sizeof(*nb));
    if (!nb) { p->err = 1; return -1; }
    p->b = nb;
    p->cap = ncap;
    return 0;
}

static int pack_bundle(const tec_op *ops, size_t nops, tec_bundle *out) {
    out->w[0] = TEC_NOP;
    out->w[1] = TEC_NOP;
    out->w[2] = TEC_NOP;
    out->w[3] = TEC_NOP;
    if (nops == 1 && (ops[0].slots & SC_DMA2)) {
        out->w[0] = ops[0].w0;
        out->w[1] = ops[0].w1;
        return 0;
    }
    uint32_t used = 0;
    for (size_t i = 0; i < nops; i++) {
        if (ops[i].slots & SC_DMA2) return -1;
        int placed = 0;
        for (uint32_t s = 0; s < 4; s++) {
            if ((ops[i].slots & (1u << s)) && !(used & (1u << s))) {
                used |= (1u << s);
                out->w[s] = ops[i].w0;
                placed = 1;
                break;
            }
        }
        if (!placed) return -1;
    }
    out->w[3] |= 0x80000000u;
    return 0;
}

static void emit_n(tec_prog *p, const tec_op *ops, size_t nops) {
    if (prog_reserve(p, 1) != 0) return;
    if (pack_bundle(ops, nops, &p->b[p->len]) != 0) {
        p->err = 1;
        return;
    }
    p->len++;
}

static void emit0(tec_prog *p) { emit_n(p, NULL, 0); }
static void emit1(tec_prog *p, tec_op a) { emit_n(p, &a, 1); }
static void emit2(tec_prog *p, tec_op a, tec_op b) { tec_op o[2] = {a, b}; emit_n(p, o, 2); }
static void emit3(tec_prog *p, tec_op a, tec_op b, tec_op c) { tec_op o[3] = {a, b, c}; emit_n(p, o, 3); }
static void emit4(tec_prog *p, tec_op a, tec_op b, tec_op c, tec_op d) { tec_op o[4] = {a, b, c, d}; emit_n(p, o, 4); }

static void prog_append(tec_prog *dst, const tec_prog *src) {
    if (src->err) { dst->err = 1; return; }
    if (src->len == 0) return;
    if (prog_reserve(dst, src->len) != 0) return;
    memcpy(dst->b + dst->len, src->b, src->len * sizeof(tec_bundle));
    dst->len += src->len;
}

/* ---- Instruction constructors ---- */
static uint32_t s_mask(int32_t v, int bits) {
    return (uint32_t) v & ((1u << bits) - 1u);
}

static tec_op op_add_r(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return (tec_op){SC_A, 0x40000000u | rd | (rs1 << 5) | (rs2 << 10), 0};
}
static tec_op op_add_i(uint32_t rd, uint32_t rs1, uint32_t imm10) {
    return (tec_op){SC_A, 0x40400000u | rd | (rs1 << 5) | ((imm10 & 0x3FFu) << 10), 0};
}
static tec_op op_sub_r(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return (tec_op){SC_A, 0x40008000u | rd | (rs1 << 5) | (rs2 << 10), 0};
}
static tec_op op_sub_i(uint32_t rd, uint32_t rs1, uint32_t imm10) {
    return (tec_op){SC_A, 0x40500000u | rd | (rs1 << 5) | ((imm10 & 0x3FFu) << 10), 0};
}
static tec_op op_mul_r(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return (tec_op){SC_A, 0x40080000u | rd | (rs1 << 5) | (rs2 << 10), 0};
}
static tec_op op_xor_r(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return (tec_op){SC_B, 0x400D0000u | rd | (rs1 << 5) | (rs2 << 10), 0};
}
static tec_op op_or_r(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return (tec_op){SC_B, 0x400C8000u | rd | (rs1 << 5) | (rs2 << 10), 0};
}
static tec_op op_andl(uint32_t rd, uint32_t rs1, uint32_t imm5) {
    return (tec_op){SC_B, 0x40100000u | rd | (rs1 << 5) | ((imm5 & 0x1Fu) << 10), 0};
}
static tec_op op_orl(uint32_t rd, uint32_t rs1, uint32_t imm5) {
    return (tec_op){SC_B, 0x40108000u | rd | (rs1 << 5) | ((imm5 & 0x1Fu) << 10), 0};
}
static tec_op op_bfs(uint32_t rd, uint32_t rs, uint32_t p1, uint32_t p2) {
    return (tec_op){SC_B, 0x41E00000u | rd | (rs << 5) | ((p1 & 0x1Fu) << 10) | ((p2 & 0x1Fu) << 15), 0};
}
static tec_op op_ld(uint32_t rd, uint32_t base, int32_t off) {
    return (tec_op){SC_M, 0x70100000u | rd | (base << 5) | (s_mask(off, 9) << 10), 0};
}
static tec_op op_vld(uint32_t vd, uint32_t base, uint32_t off) {
    return (tec_op){SC_M, 0x70780000u | vd | (base << 5) | ((off & 0x1FFu) << 10), 0};
}
static tec_op op_vst(uint32_t vs, uint32_t base, uint32_t off) {
    return (tec_op){SC_S2, 0x30780000u | vs | (base << 5) | ((off & 0x1FFu) << 10), 0};
}
static tec_op op_mov(uint32_t rd, int32_t imm16) {
    return (tec_op){SC_S2, 0x00C00000u | rd | (s_mask(imm16, 16) << 5), 0};
}
static tec_op op_movh(uint32_t rd, int32_t imm16) {
    return (tec_op){SC_S2, 0x00E00000u | rd | (s_mask(imm16, 16) << 5), 0};
}
static tec_op op_movh_p7(uint32_t imm5) {
    return (tec_op){SC_P, 0x7DF60000u | (16u + 7u) | ((imm5 & 0x1Fu) << 5), 0};
}
static tec_op op_mov4(uint32_t td, int32_t imm8) {
    const uint32_t base = 0x7DF00063u ^ (3u | (3u << 5));
    return (tec_op){SC_P, base | td | (s_mask(imm8, 8) << 5), 0};
}
static tec_op op_bcast(uint32_t td, uint32_t rs) {
    return (tec_op){SC_P, 0x7DC14000u | td | (rs << 5), 0};
}
static tec_op op_mma(uint32_t vd, uint32_t vx, uint32_t vy) {
    return (tec_op){SC_A, 0x63C30000u | vd | (vx << 5) | (vy << 10), 0};
}
static uint32_t vfields(uint32_t rd, uint32_t rs1, uint32_t rs2, uint32_t p) {
    return rd | (rs1 << 5) | (rs2 << 10) | (p << 19);
}
static tec_op op_vaddf(uint32_t td, uint32_t ta, uint32_t tb) {
    return (tec_op){SC_A, 0x62800000u | vfields(td, ta, tb, 7u), 0};
}
static tec_op op_vaddf16(uint32_t td, uint32_t ta, uint32_t tb) {
    return (tec_op){SC_A, 0x62810000u | vfields(td, ta, tb, 7u), 0};
}
static tec_op op_vsubf16(uint32_t td, uint32_t ta, uint32_t tb) {
    return (tec_op){SC_A, 0x62830000u | vfields(td, ta, tb, 7u), 0};
}
static tec_op op_vmulf16(uint32_t td, uint32_t ta, uint32_t tb) {
    return (tec_op){SC_A, 0x63810000u | vfields(td, ta, tb, 7u), 0};
}
static tec_op op_zipl(uint32_t td, uint32_t ta, uint32_t tb, uint32_t sz) {
    const uint32_t rr = 3u | (5u << 5) | (9u << 10);
    const uint32_t base = 0x044824A3u ^ rr;
    return (tec_op){SC_S2, base | (sz << 15) | vfields(td, ta, tb, 0), 0};
}
static tec_op op_ziph(uint32_t td, uint32_t ta, uint32_t tb, uint32_t sz) {
    const uint32_t rr = 3u | (5u << 5) | (9u << 10);
    const uint32_t base = 0x044A24A3u ^ rr;
    return (tec_op){SC_S2, base | (sz << 15) | vfields(td, ta, tb, 0), 0};
}
static tec_op op_vand_w(uint32_t td, uint32_t ta, uint32_t tb) {
    const uint32_t rr = 3u | (5u << 5) | (9u << 10);
    const uint32_t base = 0x040024A3u ^ rr;
    return (tec_op){SC_S2, base | (2u << 15) | vfields(td, ta, tb, 0), 0};
}
static tec_op op_vlsri_h(uint32_t td, uint32_t ta, uint32_t imm4) {
    const uint32_t ri = 3u | (5u << 5) | (3u << 10);
    const uint32_t base = (0x3C818CA3u ^ ri) & ~(7u << 13);
    const uint32_t hi = 1u << (3u + 1u); /* sz=1 (.h) -> hi=16 */
    return (tec_op){SC_S2, base | vfields(td, ta, 0, 0) | ((hi | (imm4 & 0xFu)) << 10), 0};
}
static tec_op op_b(int32_t delta_bundles) {
    return (tec_op){SC_C, 0x01800000u | (s_mask(delta_bundles * 2, 20) & 0xFFFFFu), 0};
}
static tec_op op_loop(uint32_t rs) {
    return (tec_op){SC_C, 0x01500000u | rs, 0};
}
static tec_op op_loopend(void) {
    return (tec_op){SC_C, 0x01508000u, 0};
}
static tec_op op_cbnz(uint32_t rs, int32_t delta_bundles) {
    return (tec_op){SC_C, 0x01700000u | rs | (s_mask(delta_bundles, 14) << 6), 0};
}
static tec_op op_wfe(uint32_t rs, uint32_t mode) {
    return (tec_op){SC_C, 0x014C0000u | rs | ((mode & 0x1Fu) << 5), 0};
}
static tec_op op_exit(void) {
    return (tec_op){SC_C, 0x014F8000u, 0};
}
static tec_op op_mfctrl0(uint32_t rd, uint32_t idx) {
    return (tec_op){SC_C, 0x01040000u | rd | ((idx & 0x3FFu) << 5), 0};
}
static tec_op op_mtctrl0(uint32_t rs, uint32_t idx) {
    return (tec_op){SC_C, 0x01000000u | rs | ((idx & 0x3FFu) << 5), 0};
}
static tec_op op_mfctrl1(uint32_t rd, uint32_t idx) {
    return (tec_op){SC_C, 0x01048000u | rd | ((idx & 0x3FFu) << 5), 0};
}
static tec_op op_mtctrl1(uint32_t rs, uint32_t idx) {
    return (tec_op){SC_C, 0x01008000u | rs | ((idx & 0x3FFu) << 5), 0};
}
static tec_op op_dma(uint32_t rsync, uint32_t int_base, uint32_t ext_base,
                     uint32_t dir, uint32_t desp, uint32_t int_addr, uint32_t ext_addr) {
    uint32_t w0 = 0x80000000u | ((int_base & 0xFu) << 23) | ((ext_base & 0xFu) << 19) |
                  ((dir & 1u) << 18) | (desp << 10) | (int_addr << 5) | ext_addr;
    uint32_t w1 = 0x40010000u | rsync;
    return (tec_op){SC_DMA2, w0, w1};
}

/* ---- Composite sequence helpers matching kern_tpc.py / image.py ---- */
static void emit_mov32(tec_prog *p, uint32_t reg, uint32_t val) {
    int32_t lo = (int32_t)(val & 0xFFFFu);
    int32_t hi = (int32_t)((val >> 16) & 0xFFFFu);
    if (lo >= 0x8000) lo -= 0x10000;
    if (hi >= 0x8000) hi -= 0x10000;
    emit1(p, op_mov(reg, lo));
    emit1(p, op_movh(reg, hi));
}

static void emit_lsram_base(tec_prog *p, uint32_t reg) {
    emit1(p, op_mov(reg, 0));
    emit1(p, op_movh(reg, -1536)); /* 0xFA000000 */
}

static void emit_add_imm(tec_prog *p, uint32_t rd, uint32_t ra, uint32_t imm) {
    if (imm > 1023u) {
        emit_mov32(p, 7u, imm);
        emit1(p, op_add_r(rd, ra, 7u));
    } else {
        emit1(p, op_add_i(rd, ra, imm));
    }
}

static void emit_sync_flag(tec_prog *p, uint32_t flag) {
    int32_t w = (int32_t)(((flag & 3u) << 8) | (flag & 3u));
    emit1(p, op_mov(7u, w));
}

static void emit_wait_flag(tec_prog *p, uint32_t flag) {
    uint32_t m = 1u << (flag & 3u);
    emit1(p, op_sub_i(7u, R_ZERO, m + 1u));
    emit1(p, op_wfe(7u, 1u));
}

static void emit_dma_in(tec_prog *p, uint32_t sync_reg, uint32_t desc_reg,
                        uint32_t lsram_reg, uint32_t ddr_reg) {
    emit1(p, op_dma(sync_reg, 4u /* LSRAM */, 0u /* GLOBAL */, 1u /* EXT2INT */,
                    desc_reg, lsram_reg, ddr_reg));
}

static void emit_ifz(tec_prog *p, const tec_prog *test,
                     const tec_prog *then_p, const tec_prog *else_p) {
    prog_append(p, test);
    emit1(p, op_cbnz(7u, (int32_t) then_p->len + 2));
    prog_append(p, then_p);
    emit1(p, op_b((int32_t) else_p->len + 1));
    prog_append(p, else_p);
}

static void emit_vector_table_and_prologue(tec_prog *p, int nargs) {
    /* 16 exception vectors + .Lhang spin */
    emit1(p, op_b(17));
    for (int i = 1; i < 16; i++) emit1(p, op_b(16 - i));
    emit1(p, op_b(0));

    /* fp_enable(scratch = r9) */
    emit1(p, op_mfctrl1(9u, 2u));
    emit1(p, op_bfs(9u, 9u, 31u, 0u));
    emit1(p, op_mtctrl1(9u, 2u));
    emit1(p, op_mfctrl1(9u, 0x10u));
    emit1(p, op_bfs(9u, 9u, 31u, 0u));
    emit1(p, op_mtctrl1(9u, 0x10u));

    /* task prologue */
    emit4(p, op_xor_r(R_SDP, R_SDP, R_SDP),
             op_mov(R_LP, -32768),
             op_movh_p7(0u),
             op_mfctrl0(R_TCBP, 20u));
    emit3(p, op_movh(R_LP, -1536),
             op_bfs(R_SDP, R_SDP, 27u, 4u),
             op_ld(R_SP, R_TCBP, 52));
    emit1(p, op_ld(R_PP, R_TCBP, 56));
    for (int i = 0; i < nargs; i += 2) {
        if (i + 1 < nargs) {
            emit2(p, op_ld((uint32_t) i, R_PP, i * 4),
                     op_ld((uint32_t)(i + 1), R_PP, (i + 1) * 4));
        } else {
            emit1(p, op_ld((uint32_t) i, R_PP, i * 4));
        }
    }
    emit2(p, op_ld(R_DP, R_TCBP, 60), op_ld(R_CP, R_TCBP, 64));
}

static void emit_epilogue(tec_prog *p) {
    emit1(p, op_mfctrl0(2u, 0x82u));
    emit1(p, op_orl(2u, 2u, 4u));
    emit1(p, op_mtctrl0(2u, 0x82u));
    emit1(p, op_mfctrl0(3u, 0x90u));
    emit1(p, op_movh(3u, 381));
    emit1(p, op_mtctrl0(3u, 0x90u));
    emit1(p, op_mfctrl0(2u, 0x82u));
    emit1(p, op_andl(2u, 2u, 4u));
    emit1(p, op_cbnz(2u, -2));
    emit1(p, op_wfe(0u, 0u));
    emit1(p, op_exit());
}

/* ---- Expanders for Q8F (Q8_0) and Q2K (2-bit Q2_K) ---- */
static void emit_expand_q8f(tec_prog *p, uint32_t src_reg, uint32_t bh, uint32_t ns, uint32_t ks) {
    const uint32_t nb = (4u * ks) / 32u; /* 4 scale blocks per 128-weight slice */
    emit1(p, op_mov4(0u, 0x64));
    emit_mov32(p, 7u, 0x64806480u);
    emit1(p, op_bcast(1u, 7u));
    emit_add_imm(p, 13u, src_reg, 0u);
    emit_add_imm(p, 12u, src_reg, bh);
    emit_add_imm(p, 14u, 25u, 0u);

    const uint32_t sc[4] = {14u, 15u, 16u, 17u};
    for (uint32_t sb = 0; sb < ns * nb; sb++) {
        emit1(p, op_vld(18u, 12u, 32u * sb));
        emit1(p, op_zipl(19u, 18u, 18u, 1u));
        emit1(p, op_ziph(20u, 18u, 18u, 1u));
        emit1(p, op_zipl(sc[0], 19u, 19u, 2u));
        emit1(p, op_ziph(sc[1], 19u, 19u, 2u));
        emit1(p, op_zipl(sc[2], 20u, 20u, 2u));
        emit1(p, op_ziph(sc[3], 20u, 20u, 2u));
        emit1(p, op_mov(10u, 3)); /* qb/8 - 1 = 3 */
        emit1(p, op_loop(10u));

        emit2(p, op_vld(2u, 13u, 0u),  op_vld(3u, 13u, 32u));
        emit2(p, op_vld(4u, 13u, 64u), op_vld(5u, 13u, 96u));
        for (uint32_t v = 0; v < 4; v++) {
            emit1(p, op_zipl(6u + 2u * v, 2u + v, 0u, 0u));
            if (v == 3) {
                emit2(p, op_ziph(6u + 2u * v + 1u, 2u + v, 0u, 0u),
                         op_add_i(13u, 13u, 128u));
            } else {
                emit1(p, op_ziph(6u + 2u * v + 1u, 2u + v, 0u, 0u));
            }
        }
        for (uint32_t j = 0; j < 8; j += 2) {
            emit2(p, op_vsubf16(6u + j, 6u + j, 1u),
                     op_vsubf16(6u + j + 1u, 6u + j + 1u, 1u));
        }
        for (uint32_t j = 0; j < 8; j += 2) {
            emit2(p, op_vmulf16(6u + j, 6u + j, sc[j % 4u]),
                     op_vmulf16(6u + j + 1u, 6u + j + 1u, sc[(j + 1u) % 4u]));
        }
        for (uint32_t j = 0; j < 8; j++) {
            if (j == 7) {
                emit2(p, op_vst(6u + j, 14u, 32u * j), op_add_i(14u, 14u, 256u));
            } else {
                emit1(p, op_vst(6u + j, 14u, 32u * j));
            }
        }
        emit1(p, op_loopend());
    }
}

static void emit_widen16(tec_prog *p, uint32_t src_v, const uint32_t dst[4]) {
    emit1(p, op_zipl(18u, src_v, src_v, 1u));
    emit1(p, op_ziph(19u, src_v, src_v, 1u));
    emit1(p, op_zipl(dst[0], 18u, 18u, 2u));
    emit1(p, op_ziph(dst[1], 18u, 18u, 2u));
    emit1(p, op_zipl(dst[2], 19u, 19u, 2u));
    emit1(p, op_ziph(dst[3], 19u, 19u, 2u));
}

static void emit_expand_q2k(tec_prog *p, uint32_t src_reg, uint32_t bh, uint32_t ns) {
    /* True 2-bit Q2_K codes (1,536 B) + 8 x 16-weight sub-blocks of [a | b] FP16 (1,536 B) */
    emit1(p, op_mov4(0u, 0x64));       /* high byte 0x64 -> FP16 1024.0 + u */
    emit_mov32(p, 7u, 0x64036403u);
    emit1(p, op_bcast(1u, 7u));        /* mask low 2 bits -> exact 1024.0 + (u & 3) */
    emit_mov32(p, 7u, 0x64006400u);
    emit1(p, op_bcast(2u, 7u));        /* FP16 1024.0 */
    emit_add_imm(p, 13u, src_reg, 0u);
    emit_add_imm(p, 12u, src_reg, bh);
    emit_add_imm(p, 14u, 25u, 0u);

    const uint32_t A[4]  = {4u, 5u, 6u, 7u};
    const uint32_t BV[4] = {12u, 13u, 14u, 15u};
    const uint32_t Y[4]  = {20u, 9u, 10u, 11u};
    const uint32_t F[4]  = {22u, 23u, 24u, 25u};
    const uint32_t H[4]  = {26u, 27u, 28u, 29u};

    for (uint32_t sb = 0; sb < ns * 8u; sb++) {
        emit2(p, op_vld(16u, 12u, 0u), op_vld(17u, 12u, 32u));
        emit_add_imm(p, 12u, 12u, 64u);
        emit_widen16(p, 16u, A);
        emit_widen16(p, 17u, BV);
        emit1(p, op_mov(10u, 1)); /* 2 passes of 2 k-steps = 4 k-steps (16 weights) */
        emit1(p, op_loop(10u));

        emit2(p, op_vld(20u, 13u, 0u), op_add_i(13u, 13u, 32u));
        emit0(p);
        emit0(p);
        emit1(p, op_vlsri_h(9u,  20u, 2u));
        emit1(p, op_vlsri_h(10u, 20u, 4u));
        emit1(p, op_vlsri_h(11u, 20u, 6u));
        for (uint32_t j = 0; j < 4; j++) {
            emit1(p, op_zipl(F[j], Y[j], 0u, 0u));
            emit1(p, op_ziph(H[j], Y[j], 0u, 0u));
        }
        for (uint32_t j = 0; j < 4; j++) {
            emit1(p, op_vand_w(F[j], F[j], 1u));
            emit1(p, op_vand_w(H[j], H[j], 1u));
        }
        for (uint32_t j = 0; j < 4; j++) emit2(p, op_vsubf16(F[j], F[j], 2u), op_vsubf16(H[j], H[j], 2u));
        for (uint32_t j = 0; j < 4; j++) emit2(p, op_vmulf16(F[j], F[j], A[j]), op_vmulf16(H[j], H[j], A[j]));
        for (uint32_t j = 0; j < 4; j++) emit2(p, op_vaddf16(F[j], F[j], BV[j]), op_vaddf16(H[j], H[j], BV[j]));
        for (uint32_t j = 0; j < 4; j++) emit1(p, op_vst(F[j], 14u, 32u * j));
        for (uint32_t j = 0; j < 4; j++) {
            if (j == 3) emit2(p, op_vst(H[j], 14u, 128u + 32u * j), op_add_i(14u, 14u, 256u));
            else        emit1(p, op_vst(H[j], 14u, 128u + 32u * j));
        }
        emit1(p, op_loopend());
    }
}

/* ---- Core k_gemm_gs inner loop & strips (ks=32, ns=3, nrb=2, kw=4, drain=dma) ---- */
static tec_op ld_ab_op(int is_a, int idx, int kstep, int rebased) {
    uint32_t vreg = is_a ? (24u + (uint32_t) idx) : (27u + (uint32_t) idx);
    uint32_t base = is_a ? 8u : 13u;
    uint32_t off  = (rebased ? 0u : (is_a ? 96u : 128u) * (uint32_t) kstep) + 32u * (uint32_t) idx;
    return op_vld(vreg, base, off);
}

static tec_op mma_ij(int i, int j) {
    uint32_t c = (uint32_t)(2 * (4 * i + j));
    return op_mma(c, 24u + (uint32_t) i, 27u + (uint32_t) j);
}

static void build_kbody(tec_prog *kbody) {
    static const int ORD[12][2] = {
        {0,0},{0,2},{1,0},{1,2},{0,1},{0,3},
        {2,0},{2,2},{1,1},{1,3},{2,1},{2,3}
    };
    const int kw = 4;
    for (int k = 0; k < kw; k++) {
        for (int b = 0; b < 6; b++) {
            if (k == kw - 1 && b == 4) {
                emit2(kbody, op_add_i(8u, 8u, 96u * 4u), op_add_i(13u, 13u, 128u * 4u));
            }
            tec_op ops[4];
            size_t n = 0;
            ops[n++] = mma_ij(ORD[2 * b][0], ORD[2 * b][1]);
            ops[n++] = mma_ij(ORD[2 * b + 1][0], ORD[2 * b + 1][1]);
            if (b == 0) {
                ops[n++] = ld_ab_op(0, 1, k, 0);
                ops[n++] = ld_ab_op(0, 3, k, 0);
            } else if (b == 1) {
                ops[n++] = ld_ab_op(1, 2, k, 0);
            } else if (b == 3) {
                ops[n++] = ld_ab_op(1, 0, k + 1, 0);
            } else if (b == 4) {
                int reb = (k + 1 == kw);
                ops[n++] = ld_ab_op(0, 0, k + 1, reb);
                ops[n++] = ld_ab_op(0, 2, k + 1, reb);
            } else if (b == 5) {
                int reb = (k + 1 == kw);
                ops[n++] = ld_ab_op(1, 1, k + 1, reb);
            }
            emit_n(kbody, ops, n);
        }
    }
}

static void emit_strips(tec_prog *out, uint32_t half_reg, uint32_t stg_off,
                        int bscale, uint32_t bh, uint32_t scl_step) {
    const uint32_t ns = 3u, ks = 32u, kw = 4u, nc = 24u;
    tec_prog blk, body, tail, kbody;
    prog_init(&blk); prog_init(&body); prog_init(&tail); prog_init(&kbody);
    build_kbody(&kbody);

    emit_add_imm(&blk, 13u, 25u, 0u);
    emit1(&blk, op_mov(27u, (int32_t) ns));
    if (bscale) emit_add_imm(&blk, 30u, 20u, bh);
    emit_mov32(&blk, 7u, stg_off);
    emit1(&blk, op_add_r(3u, 25u, 7u));
    emit1(&blk, op_sub_r(12u, 15u, 29u));
    emit1(&blk, op_add_r(12u, 12u, 2u));

    emit_add_imm(&body, 14u, 15u, 512u);

    tec_prog first_sl, last_sl, zc, lds;
    prog_init(&first_sl); prog_init(&last_sl); prog_init(&zc); prog_init(&lds);
    emit1(&first_sl, op_sub_r(7u, 18u, 4u));
    emit1(&last_sl,  op_sub_i(7u, 18u, 1u));
    for (uint32_t t = 0; t < nc; t++) emit1(&zc, op_mov4(t, 0));
    for (uint32_t t = 0; t < nc; t += 2) {
        uint32_t b0 = t < 16u ? 15u : 14u, o0 = (t < 16u ? t : t - 16u) * 32u;
        uint32_t b1 = (t + 1u) < 16u ? 15u : 14u, o1 = ((t + 1u) < 16u ? (t + 1u) : (t + 1u - 16u)) * 32u;
        emit2(&lds, op_vld(t, b0, o0), op_vld(t + 1u, b1, o1));
    }
    if (bscale) prog_append(&body, &zc);
    else        emit_ifz(&body, &first_sl, &zc, &lds);

    emit_add_imm(&body, 8u, half_reg, 0u);
    emit2(&body, ld_ab_op(0, 0, 0, 0), ld_ab_op(0, 2, 0, 0));
    emit1(&body, ld_ab_op(1, 0, 0, 0));
    emit1(&body, ld_ab_op(1, 1, 0, 0));
    emit1(&body, op_mov(10u, (int32_t)(ks / kw - 1u)));
    emit1(&body, op_loop(10u));
    prog_append(&body, &kbody);
    emit1(&body, op_loopend());

    if (bscale) {
        tec_prog empty_p, adds;
        prog_init(&empty_p); prog_init(&adds);
        for (uint32_t c0 = 0; c0 < nc; c0 += 6u) {
            for (uint32_t p = 0; p < 6u; p += 2u) {
                uint32_t t0 = c0 + p, t1 = c0 + p + 1u;
                uint32_t b0 = t0 < 16u ? 15u : 14u, o0 = (t0 < 16u ? t0 : t0 - 16u) * 32u;
                uint32_t b1 = t1 < 16u ? 15u : 14u, o1 = (t1 < 16u ? t1 : t1 - 16u) * 32u;
                emit2(&adds, op_vld(24u + p, b0, o0), op_vld(24u + p + 1u, b1, o1));
            }
            for (uint32_t p = 0; p < 6u; p += 2u) {
                emit2(&adds, op_vaddf(c0 + p, c0 + p, 24u + p),
                             op_vaddf(c0 + p + 1u, c0 + p + 1u, 24u + p + 1u));
            }
        }
        emit_ifz(&body, &first_sl, &empty_p, &adds);
        emit_add_imm(&body, 30u, 30u, scl_step);
        prog_free(&empty_p); prog_free(&adds);
    }

    tec_prog stg_p, stores_p;
    prog_init(&stg_p); prog_init(&stores_p);
    emit_add_imm(&stg_p, 14u, 3u, 512u);
    for (uint32_t t = 0; t < 24u; t++) {
        uint32_t b_ = t < 16u ? 3u : 14u, o_ = (t < 16u ? t : t - 16u) * 32u;
        emit1(&stg_p, op_vst(t, b_, o_));
    }
    emit_add_imm(&stg_p, 3u, 3u, 768u);
    for (uint32_t t = 0; t < nc; t++) {
        uint32_t b_ = t < 16u ? 15u : 14u, o_ = (t < 16u ? t : t - 16u) * 32u;
        emit1(&stores_p, op_vst(t, b_, o_));
    }
    emit_ifz(&body, &last_sl, &stg_p, &stores_p);
    emit_add_imm(&body, 15u, 15u, 768u);
    emit1(&body, op_sub_i(27u, 27u, 1u));
    emit1(&body, op_cbnz(27u, -(int32_t) body.len));

    tec_prog dr, empty2;
    prog_init(&dr); prog_init(&empty2);
    emit_wait_flag(&dr, 3u);
    emit_mov32(&dr, 7u, stg_off);
    emit1(&dr, op_add_r(3u, 25u, 7u));
    emit1(&dr, op_add_i(14u, 23u, 64u));
    emit1(&dr, op_mov(7u, 771));
    emit1(&dr, op_dma(7u, 4u /* LSRAM */, 0u /* GLOBAL */, 0u /* INT2EXT */, 14u, 3u, 12u));
    emit_ifz(&tail, &last_sl, &dr, &empty2);

    prog_append(out, &blk);
    prog_append(out, &body);
    prog_append(out, &tail);

    prog_free(&blk); prog_free(&body); prog_free(&tail); prog_free(&kbody);
    prog_free(&first_sl); prog_free(&last_sl); prog_free(&zc); prog_free(&lds);
    prog_free(&stg_p); prog_free(&stores_p); prog_free(&dr); prog_free(&empty2);
}

/* ---- DMA descriptor helper (`dma.py:desc_words`) ---- */
static void write_desc_slot(uint8_t *slot32, uint32_t size) {
    uint32_t w = size < 32u ? size : (size < 512u ? 32u : (size < 32768u ? size : 32768u));
    uint32_t es = w, ins = w;
    uint32_t words[6] = {
        (w << 16) | (es & 0xFFFFu),
        (1u << 24) | size,
        (es & 0xFFFF0000u) << 8,
        (ins & 0xFFFF0000u) << 8,
        (w << 16) | (ins & 0xFFFFu),
        (1u << 24) | size,
    };
    memset(slot32, 0, 32);
    memcpy(slot32, words, sizeof(words));
}

int zhouyi_tec_build_gemm_gs(zhouyi_kern_kind kind, uint32_t c_stride,
                             uint8_t **out_text, size_t *out_text_len,
                             uint8_t out_desc[ZHOUYI_DESC_MAX_BYTES],
                             size_t *out_desc_len) {
    if (!out_text || !out_text_len || !out_desc || !out_desc_len) {
        errno = EINVAL;
        return -1;
    }
    const uint32_t ks = 32u, ns = 3u, a_rb_stride = ks * 96u; /* 3072 */
    const uint32_t crow = ns * 768u;                          /* 2304 */
    const uint32_t breg = 0u;
    const uint32_t a0   = ns * ks * 128u;                     /* 12288 */
    const uint32_t a1   = a0 + ks * 96u;                      /* 15360 */
    const uint32_t stg0 = a1 + ks * 96u;                      /* 18432 */
    const uint32_t stg1 = stg0 + crow;                        /* 20736 */
    const uint32_t cb0  = stg1 + crow;                        /* 23040 */

    int bscale = (kind != ZHOUYI_KERN_F16);
    uint32_t bh = 0, sclb = 0;
    if (kind == ZHOUYI_KERN_F16) {
        bh = ns * ks * 128u; /* 12288 */
        sclb = 0u;
    } else if (kind == ZHOUYI_KERN_Q8F) {
        bh = ns * ks * 64u;  /* 6144 */
        sclb = ns * 4u * 32u;/* 384 */
    } else if (kind == ZHOUYI_KERN_Q2K) {
        bh = ns * ks * 16u;  /* 1536 */
        sclb = ns * 8u * 64u;/* 1536 */
    } else {
        errno = EINVAL;
        return -1;
    }
    const uint32_t cbb = bh + sclb;
    const int bpf = bscale && (32704u - cb0 - cbb - 16u >= cbb);
    const uint32_t cb1 = bpf ? (cb0 + cbb) : 0u;

    /* Build DMA descriptor table */
    memset(out_desc, 0, ZHOUYI_DESC_MAX_BYTES);
    write_desc_slot(out_desc + 0u,  ks * 96u);
    write_desc_slot(out_desc + 32u, ns * ks * (bscale ? 64u : 128u));
    write_desc_slot(out_desc + 64u, crow);
    if (bscale) {
        write_desc_slot(out_desc + 96u,  sclb);
        write_desc_slot(out_desc + 128u, cbb);
        *out_desc_len = 160u;
    } else {
        *out_desc_len = 96u;
    }

    tec_prog head, grp, sl, rb, full;
    prog_init(&head); prog_init(&grp); prog_init(&sl); prog_init(&rb); prog_init(&full);

    /* body_head */
    emit1(&head, op_cbnz(4u, 2));
    size_t skip_idx = head.len;
    emit1(&head, op_b(0)); /* patched below */
    emit1(&head, op_add_i(29u, 7u, 0u));
    emit1(&head, op_add_i(19u, 8u, 0u));
    emit_lsram_base(&head, 12u);
    emit_add_imm(&head, 25u, 12u, breg);
    emit_add_imm(&head, 9u,  12u, a0);
    emit_add_imm(&head, 11u, 12u, a1);
    emit_add_imm(&head, 23u, 3u,  0u);
    emit_add_imm(&head, 24u, 3u,  32u);
    if (bscale) {
        emit_add_imm(&head, 20u, 12u, cb0);
        emit_add_imm(&head, 26u, 3u,  128u);
        if (bpf) {
            emit_mov32(&head, 7u, cb1);
            emit1(&head, op_add_r(21u, 12u, 7u));
            emit_dma_in(&head, R_ZERO, 26u, 21u, 1u);
        }
    }

    /* .Lgroup */
    emit1(&grp, op_mov4(0u, 0));
    emit_add_imm(&grp, 15u, 29u, 0u);
    emit_add_imm(&grp, 16u, 5u,  0u);
    emit_add_imm(&grp, 18u, 4u,  0u);
    emit_add_imm(&grp, 22u, 0u,  0u);

    /* .Lslice */
    if (!bscale) {
        emit_dma_in(&sl, R_ZERO, 24u, 25u, 1u);
        emit_wait_flag(&sl, 0u);
        emit_add_imm(&sl, 1u, 1u, bh);
        emit_add_imm(&sl, 16u, 5u,  0u);
        emit_add_imm(&sl, 17u, 22u, 0u);
        emit_add_imm(&sl, 15u, 29u, 0u);
        emit_sync_flag(&sl, 1u);
        emit_dma_in(&sl, 7u, 23u, 9u, 17u);
        emit_add_imm(&sl, 17u, 17u, a_rb_stride);
    } else {
        if (bpf) {
            emit1(&sl, op_add_i(7u,  20u, 0u));
            emit1(&sl, op_add_i(20u, 21u, 0u));
            emit1(&sl, op_add_i(21u, 7u,  0u));
            emit_wait_flag(&sl, 0u);
            emit_add_imm(&sl, 1u, 1u, cbb);
            tec_prog t_last, empty_p, req_b;
            prog_init(&t_last); prog_init(&empty_p); prog_init(&req_b);
            emit1(&t_last, op_sub_i(7u,  18u, 1u));
            emit1(&t_last, op_sub_i(10u, 19u, 1u));
            emit1(&t_last, op_or_r(7u, 7u, 10u));
            emit_dma_in(&req_b, R_ZERO, 26u, 21u, 1u);
            emit_ifz(&sl, &t_last, &empty_p, &req_b);
            prog_free(&t_last); prog_free(&empty_p); prog_free(&req_b);
        } else {
            emit_dma_in(&sl, R_ZERO, 26u, 20u, 1u);
            emit_add_imm(&sl, 1u, 1u, cbb);
        }
        emit_add_imm(&sl, 16u, 5u,  0u);
        emit_add_imm(&sl, 17u, 22u, 0u);
        emit_add_imm(&sl, 15u, 29u, 0u);
        emit_sync_flag(&sl, 1u);
        emit_dma_in(&sl, 7u, 23u, 9u, 17u);
        emit_add_imm(&sl, 17u, 17u, a_rb_stride);
        if (!bpf) emit_wait_flag(&sl, 0u);
        if (kind == ZHOUYI_KERN_Q8F) emit_expand_q8f(&sl, 20u, bh, ns, ks);
        else                         emit_expand_q2k(&sl, 20u, bh, ns);
    }

    /* .Lrb (two row blocks per loop iteration) */
    emit1(&rb, op_sub_i(16u, 16u, 2u));
    emit_wait_flag(&rb, 1u);
    emit_sync_flag(&rb, 2u);
    emit_dma_in(&rb, 7u, 23u, 11u, 17u);
    emit_add_imm(&rb, 17u, 17u, a_rb_stride);
    emit_strips(&rb, 9u, stg0 - breg, bscale, bh, sclb / ns);
    emit_wait_flag(&rb, 2u);
    {
        tec_prog req_pf;
        prog_init(&req_pf);
        emit_sync_flag(&req_pf, 1u);
        emit_dma_in(&req_pf, 7u, 23u, 9u, 17u);
        emit_add_imm(&req_pf, 17u, 17u, a_rb_stride);
        emit1(&rb, op_cbnz(16u, 2));
        emit1(&rb, op_b((int32_t) req_pf.len + 1));
        prog_append(&rb, &req_pf);
        prog_free(&req_pf);
    }
    emit_strips(&rb, 11u, stg1 - breg, bscale, bh, sclb / ns);
    emit1(&rb, op_cbnz(16u, -(int32_t) rb.len));

    prog_append(&sl, &rb);
    emit1(&sl, op_add_r(22u, 22u, 6u));
    emit1(&sl, op_sub_i(18u, 18u, 1u));
    emit1(&sl, op_cbnz(18u, -(int32_t) sl.len));

    prog_append(&grp, &sl);
    if (c_stride > 0u) {
        emit_add_imm(&grp, 2u, 2u, c_stride);
    } else {
        /* Dynamic nrb = r5 (even 2..28 -> up to 336 rows/launch): c_stride = r5 * crow */
        emit_mov32(&grp, 7u, crow);
        emit1(&grp, op_mul_r(7u, 5u, 7u));
        emit1(&grp, op_add_r(2u, 2u, 7u));
    }
    emit1(&grp, op_sub_i(19u, 19u, 1u));
    emit1(&grp, op_cbnz(19u, -(int32_t) grp.len));

    prog_append(&head, &grp);
    emit_wait_flag(&head, 3u);
    {
        tec_op skip_op = op_b((int32_t)(head.len - skip_idx));
        if (pack_bundle(&skip_op, 1, &head.b[skip_idx]) != 0) head.err = 1;
    }

    emit_vector_table_and_prologue(&full, 9);
    prog_append(&full, &head);
    emit_epilogue(&full);

    int rc = -1;
    if (!full.err && full.len > 0) {
        size_t nbytes = full.len * 16u;
        uint8_t *buf = malloc(nbytes);
        if (buf) {
            memcpy(buf, full.b, nbytes);
            *out_text = buf;
            *out_text_len = nbytes;
            rc = 0;
        }
    }

    prog_free(&head); prog_free(&grp); prog_free(&sl); prog_free(&rb); prog_free(&full);
    return rc;
}
