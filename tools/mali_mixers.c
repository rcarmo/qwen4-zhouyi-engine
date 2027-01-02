/* Hardware-only projected fixtures: do not count CPU fallback as GPU success. */
#include "layers.c"
#include <time.h>
#define REQUIRE(x) do { if (!(x)) {fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1;} } while (0)

static unsigned seed = 13;
static float sample(void) {
    seed = seed*1664525u + 1013904223u;
    return (float)(seed >> 8) / 8388608.f - 1.f;
}
static int compare(const float *a, const float *b, size_t n, const char *label) {
    double err = 0, ref = 0, peak = 0;
    for (size_t i=0; i<n; ++i) {
        double d = a[i]-b[i];
        if (!isfinite(d)) return 1;
        err += d*d;
        ref += (double)b[i]*b[i];
        peak = fmax(peak, fabs(d));
    }
    double rel = sqrt(err/fmax(ref, 1e-30));
    printf("%s nrmse=%.4g maxabs=%.4g\n", label, rel, peak);
    return rel > 2e-5 || peak > 2e-5;
}

static int check_gdn(void) {
    enum { T=355, S=QWEN4_SSM_DELTA_FLOATS };
    static float x[T*8192], g[T*32], b[T*32], init[S], state[S], want[S];
    static float out[T*4096], ref[T*4096], first[S], second[S], boundary[S], result[S];
    float *snap[] = {first, second, NULL};
    int at[] = {17, 63, T-1};
    for (int i=0;i<S;i++) init[i]=sample()*0.125f;
    for (int i=0;i<T*8192;i++) x[i]=sample()*(i%8192<4096 ? 0.14f : 1.f);
    for (int i=0;i<T*32;i++) { g[i]=0.94f+0.055f*sample(); b[i]=0.5f+0.45f*sample(); }
    memcpy(want, init, sizeof(init));
    double start=omp_get_wtime();
    for (int t=0;t<T;t++) {
#pragma omp parallel for schedule(static)
        for (int row=0;row<4096;row++) {
            int h=row/128;
            const float *q=x+t*8192+(h%16)*128, *k=q+2048;
            float *s=want+row*128;
            float proj=cpu_gdn_scale_dot_cow_128(s,s,k,g[t*32+h],1);
            float delta=(x[t*8192+4096+row]-proj)*b[t*32+h];
            ref[t*4096+row]=cpu_gdn_mad_dot_128(s,k,delta,q,1)/sqrtf(128.f);
        }
        if(t==17) memcpy(state,want,sizeof(state));
        if(t==63) memcpy(boundary,want,sizeof(boundary));
    }
    printf("GDN %d rows CPU direct recurrence (not WY) %.3f ms\n",T,1000*(omp_get_wtime()-start));
    for (int pass=0;pass<3;pass++) {
        float *dest = pass==2 ? init : result; /* final pass exercises in-place CoW */
        start=omp_get_wtime();
        REQUIRE(!gpu_gdn(x,g,b,init,dest,out,T,3,at,snap));
        printf("GDN GPU pass=%d %.3f ms\n",pass,1000*(omp_get_wtime()-start));
        REQUIRE(!compare(out,ref,T*4096,"core"));
        REQUIRE(!compare(first,state,S,"interior"));
        REQUIRE(!compare(second,boundary,S,"boundary"));
        REQUIRE(!compare(dest,want,S,"final"));
    }
    return 0;
}

static int check_sparse(int pos) {
    enum { rows=97 };
    int split = gpu_sparse_rows(pos, rows, 1);
    REQUIRE(split > 0 && split <= rows);
    REQUIRE(gpu_sparse_rows(pos, rows, 0) == 0);
    attention_ctx ctx={.indexer_kpool=4,.indexer_top_k=2048,.indexer_dim=128,.indexer_heads=4};
    int cells=pos+rows;
    qwen4_attention_state *st=qwen4_attention_state_create(cells);
    REQUIRE(st && !attention_ensure_scratch(&ctx,rows));
    for(int i=0;i<cells*512;i++) {
        st->k[i]=q4k_f32_to_f16(sample());
        st->v[i]=q4k_f32_to_f16(sample());
    }
    for(int i=0;i<cells/4*128;i++) st->index_pooled[i]=sample();
    for(int i=0;i<rows*512;i++) ctx.scratch_iq[i]=i<512 ? 0 : sample();
    for(int i=0;i<rows*8192;i++) ctx.scratch_qfull[i]=sample()*2;
    static float ref[rows*4096];
    static int selection[rows][2052];
    double start=omp_get_wtime();
    REQUIRE(!attention_cpu_range(&ctx,st,pos,rows,0,0,1,0));
    printf("QSA pos=%d rows=%d CPU %.3f ms\n",pos,rows,1000*(omp_get_wtime()-start));
    memcpy(ref,ctx.scratch_attnflat,sizeof(ref));
    for(int pass=0;pass<3;pass++) {
        memset(ctx.scratch_attnflat,0xff,sizeof(ref));
        start=omp_get_wtime();
        int bad=0;
#pragma omp parallel for reduction(|:bad)
        for(int t=0;t<split;t++) {
            int *s=selection[t];
            if (attention_indexer_select(&ctx,st,pos+t,ctx.scratch_iq+t*512,s+1,s) || *s!=2048+(pos+t+1)%4) bad=1;
        }
        REQUIRE(!bad);
        attention_tail tail={&ctx,st,pos,rows,split};
        REQUIRE(!gpu_sparse(ctx.scratch_qfull,st->k,st->v,&selection[0][0],split,pos+split,
                            ctx.scratch_attnflat,attention_cpu_tail,&tail));
        printf("QSA pos=%d split=%d pass=%d %.3f ms\n",pos,split,pass,1000*(omp_get_wtime()-start));
        REQUIRE(!compare(ctx.scratch_attnflat,ref,rows*4096,"sparse"));
    }
    uint64_t before = qwen4_vk_mix_count(VK_MIX_SPARSE);
    memset(ctx.scratch_attnflat,0xff,sizeof(ref));
    REQUIRE(!attention_mix(&ctx, st, pos, rows, 0, 0)); /* decode: CPU only */
    REQUIRE(qwen4_vk_mix_count(VK_MIX_SPARSE) == before);
    REQUIRE(!compare(ctx.scratch_attnflat,ref,rows*4096,"decode CPU sparse"));
    memset(ctx.scratch_attnflat,0xff,sizeof(ref));
    REQUIRE(!attention_mix(&ctx, st, pos, rows, 0, 1)); /* prefill: sparse GPU */
    REQUIRE(qwen4_vk_mix_count(VK_MIX_SPARSE) == before + 1);
    REQUIRE(!compare(ctx.scratch_attnflat,ref,rows*4096,"integrated sparse"));
    attention_cleanup(&ctx);
    qwen4_attention_state_free(st);
    return 0;
}

int main(int argc, char **argv) {
    (void)argc;
    qwen4_setup_omp_topology(argv,"300000");
    setenv("QWEN4_COMPACT_HC","1",1);
    qwen4_refresh_compact_hc();
    setenv("QWEN4_MALI_QSA","1",1);
    REQUIRE(!qwen4_xe_enable());
    REQUIRE(!check_gdn());
    REQUIRE(!check_sparse(8192));
    REQUIRE(gpu_sparse_rows(2044, 8, 1) == 1);
    REQUIRE(gpu_sparse_rows(2043, 8, 1) == 0);
    REQUIRE(gpu_sparse_rows(2044, 8, 0) == 0);
    REQUIRE(gpu_sparse_rows(8192, 1, 0) == 0);
    REQUIRE(gpu_sparse_rows(8192, 8, 0) == 0);
    REQUIRE(gpu_sparse_rows(8192, 9, 0) == 0);
    REQUIRE(gpu_sparse_rows(8192, 128, 0) == 0);
    REQUIRE(gpu_sparse_rows(8192, 128, 1) > 0);
    setenv("QWEN4_MALI_GDN","1",1);
    REQUIRE(gpu_wants_gdn(32, 1));
    REQUIRE(!gpu_wants_gdn(32, 0));
    REQUIRE(!gpu_wants_gdn(128, 0));
    REQUIRE(gpu_wants_gdn(128, 1));
    REQUIRE(!check_sparse(32768));
    puts("PASS: Mali GDN and 8K/32K sparse attention");
    return 0;
}
