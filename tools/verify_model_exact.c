/* Opt-in, CPU-only model verification. Never launches or controls a service. */
#define _GNU_SOURCE
#include "engine.h"
#include "verify_metrics.h"
#include "gguf.h"
#include <fcntl.h>
#include <math.h>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Evidence includes activations, logits, and recurrent state. Never inherit
 * a permissive umask or overwrite/follow an existing name. */
static FILE *new_evidence(const char *path) {
    int fd = open(path, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return NULL;
    FILE *f = fdopen(fd, "w+b");
    if (!f) close(fd);
    return f;
}

static int negative_control;
#define NEED(x) do { if (!(x)) { if (!negative_control) fprintf(stderr,"FAIL %s:%d %s\n",__FILE__,__LINE__,#x); return -1; } } while (0)
typedef struct { FILE *f; int write; size_t fields, bytes; } stream;
/* A bounded, schema-bearing byte comparator: names, lengths and content all match. */
static int field(stream *s, const char *name, const void *p, size_t n) {
    size_t len = strlen(name) + 1, sizes[2] = {len, n};
    NEED(len < 128 && (p || !n));
    if (s->write) {
        NEED(fwrite(sizes, sizeof(size_t), 2, s->f) == 2);
        NEED(fwrite(name, 1, len, s->f) == len);
        NEED(!n || fwrite(p, 1, n, s->f) == n);
    } else {
        size_t got[2]; char label[128]; unsigned char buf[65536];
        NEED(fread(got, sizeof(size_t), 2, s->f) == 2 && got[0] == len && got[1] == n);
        NEED(fread(label, 1, len, s->f) == len && !memcmp(label, name, len));
        for (size_t off = 0; off < n;) {
            size_t count = n - off < sizeof(buf) ? n - off : sizeof(buf);
            NEED(fread(buf, 1, count, s->f) == count);
            if (memcmp(buf, (const unsigned char *)p + off, count)) {
                if (!negative_control) fprintf(stderr,"FAIL field %s at chunk offset %zu\n", name, off);
                return -1;
            }
            off += count;
        }
    }
    s->fields++; s->bytes += n; return 0;
}
static int end_compare(stream *s) { return fgetc(s->f) == EOF && feof(s->f) && !ferror(s->f) ? 0 : -1; }
static int audit(int b, size_t rows, const float *in, const int *ids, const float *weights, void *user) {
    stream *s = user; char name[80];
    NEED(b >= 0 && (size_t)b == (s->fields / 4) % QWEN4_N_BLOCKS && rows > 0 && rows <= 15);
#define PART(key, p, n) do { snprintf(name,sizeof(name),"block.%d.%s",b,key); if (field(s,name,p,n)) return -1; } while (0)
    PART("rows", &rows, sizeof(rows)); PART("input", in, rows * QWEN4_N_EMBD * sizeof(float));
    PART("routes", ids, rows * QWEN4_TOP_K * sizeof(int));
    PART("weights", weights, rows * QWEN4_TOP_K * sizeof(float));
#undef PART
    return 0;
}
static int checkpoint(stream *s, const qwen4_state_checkpoint *c) {
    NEED(c->valid && c->pos >= 0 && c->has_head_streams && c->in_live_kv);
    NEED(!field(s,"ckpt.pos",&c->pos,sizeof(c->pos)));
    NEED(!field(s,"ckpt.head",c->mtp_pending_h,sizeof(c->mtp_pending_h)));
    NEED(!field(s,"ckpt.ple.conv",c->ple.ple_conv_history,sizeof(c->ple.ple_conv_history)));
    NEED(!field(s,"ckpt.ple.tokens",c->ple.ple_prev_tokens,sizeof(c->ple.ple_prev_tokens)));
    NEED(!field(s,"ckpt.ple.count",&c->ple.ple_prev_count,sizeof(c->ple.ple_prev_count)));
    for (int i=0;i<QWEN4_N_SSM_BLOCKS;i++) {
        const qwen4_ssm_snapshot *x=&c->ssm[i]; char name[64];
        NEED(x->owner && x->slab_idx >= 0 && x->slab_idx < QWEN4_SSM_COW_SLABS && x->owner->refcnt[x->slab_idx] && x->owner->slabs[x->slab_idx]);
        snprintf(name,sizeof(name),"ckpt.%d.conv",i); NEED(!field(s,name,x->conv_history,sizeof(x->conv_history)));
        snprintf(name,sizeof(name),"ckpt.%d.delta",i); NEED(!field(s,name,x->owner->slabs[x->slab_idx],QWEN4_SSM_DELTA_FLOATS*sizeof(float)));
    }
    return 0;
}
static int state(stream *s, const forward_pass_ctx *e) {
    NEED(!field(s,"pos",&e->pos,sizeof(e->pos)) && e->pos >= 0);
    for (int b=0;b<QWEN4_N_BLOCKS;b++) {
        char name[80];
#define STATE(key,p,n) do { snprintf(name,sizeof(name),"block.%d.%s",b,key); NEED(!field(s,name,p,n)); } while (0)
        if (e->blocks[b].is_qsa) {
            const qwen4_attention_state *a=e->kv_cache[b]; size_t pos=(size_t)e->pos;
            NEED(a && a->n_tokens == pos && pos <= a->capacity && a->mrope_end == 0 && a->rope_delta == 0);
            STATE("k",a->k,pos*QWEN4_ATTN_KV_WIDTH*sizeof(uint16_t));
            STATE("v",a->v,pos*QWEN4_ATTN_KV_WIDTH*sizeof(uint16_t));
            STATE("index_raw",a->index_raw,pos*QWEN4_INDEXER_DIM*sizeof(float));
            STATE("index_pooled",a->index_pooled,(pos/4)*QWEN4_INDEXER_DIM*sizeof(float));
        } else {
            const qwen4_recurrent_state *r=e->ssm_state[b];
            NEED(r && r->active_slab >= 0 && r->active_slab < QWEN4_SSM_COW_SLABS &&
                 r->refcnt[r->active_slab] && r->slabs[r->active_slab]);
            STATE("delta",r->slabs[r->active_slab],QWEN4_SSM_DELTA_FLOATS*sizeof(float));
            STATE("conv",r->conv_history,sizeof(r->conv_history));
            if (e->blocks[b].ple.enabled) {
                STATE("ple.conv",r->ple_conv_history,sizeof(r->ple_conv_history));
                STATE("ple.tokens",r->ple_prev_tokens,sizeof(r->ple_prev_tokens));
                STATE("ple.count",&r->ple_prev_count,sizeof(r->ple_prev_count));
            }
        }
#undef STATE
    }
    return 0;
}
static int greedy(stream *s, const char *name, const float *logits, size_t rows, size_t vocab) {
    int ids[4]; NEED(rows > 0 && rows <= 4 && vocab > 0);
    for (size_t r=0; r<rows; r++) {
        size_t best=0;
        for (size_t v=0; v<vocab; v++) {
            NEED(isfinite(logits[r*vocab+v]));
            if (logits[r*vocab+v] > logits[r*vocab+best]) best=v;
        }
        ids[r]=(int)best;
    }
    return field(s,name,ids,rows*sizeof(*ids));
}
static double ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1000.0+t.tv_nsec*1e-6; }
static void report(const char *mode, const char *pass, int on, double elapsed, qwen4_verify_metrics x) {
    printf("mode=%s pass=%s reuse=%s verify_ms=%.3f blocks=%zu assigns=%zu unique_block_sum=%zu small_group=%zu other_group=%zu group_assignments=%zu per_row=%zu eligible=%zu per_row_assignments=%zu per_row_executed=%zu skipped=%zu scratch_failures=%zu\n",
           mode,pass,on?"on":"off",elapsed,x.blocks,x.assignments,x.unique_sum,x.small_group_blocks,x.other_group_blocks,x.group_assignments,x.per_row_blocks,x.eligible_blocks,x.per_row_assignments,x.per_row_executed,x.skipped,x.scratch_failures);
}
/* Equal empty audit streams would otherwise pass comparison if the observer
 * stopped running. Require a complete accounting for every routed row. */
static int complete(qwen4_verify_metrics x, size_t rows, int on) {
    size_t grouped = x.small_group_blocks + x.other_group_blocks;
    return rows >= 2 && rows <= 15 && x.blocks == QWEN4_N_BLOCKS && x.blocks == grouped + x.per_row_blocks &&
           x.assignments == x.blocks * rows * QWEN4_TOP_K &&
           x.unique_sum >= x.blocks * QWEN4_TOP_K && x.unique_sum <= x.assignments &&
           x.group_assignments == grouped * rows * QWEN4_TOP_K &&
           x.per_row_assignments == x.per_row_blocks * rows * QWEN4_TOP_K &&
           x.per_row_executed + x.skipped == x.per_row_assignments &&
           x.eligible_blocks <= x.per_row_blocks && !x.scratch_failures &&
           x.skipped <= x.eligible_blocks * (rows-1) * QWEN4_TOP_K &&
           x.skipped <= x.assignments - x.unique_sum && (on || !x.skipped);
}
static int compare_selftest(const char *dir) {
    qwen4_verify_metrics m = {0};
    NEED(!complete(m, 4, 0));
    m.blocks = m.per_row_blocks = m.eligible_blocks = QWEN4_N_BLOCKS;
    m.assignments = m.per_row_assignments = m.per_row_executed = m.unique_sum = 4 * QWEN4_TOP_K * m.blocks;
    NEED(complete(m, 4, 0) && !complete(m, 3, 0));
    m.per_row_executed--; NEED(!complete(m, 4, 1));
    m.skipped++; NEED(!complete(m, 4, 1)); /* cannot skip any of the distinct experts */
    m.unique_sum--; NEED(complete(m, 4, 1) && !complete(m, 4, 0));
    m.scratch_failures++; NEED(!complete(m, 4, 1));
    char path[4096]; int n = snprintf(path,sizeof(path),"%s/verify-compare-XXXXXX",dir);
    NEED(n > 0 && (size_t)n < sizeof(path));
    int fd=mkstemp(path); NEED(fd>=0 && !close(fd) && !unlink(path));
    FILE *f=new_evidence(path); NEED(f && !new_evidence(path) && !setvbuf(f,NULL,_IONBF,0));
    fd=fileno(f); struct stat info;
    NEED(!fstat(fd, &info) && !(info.st_mode & 0077));
    unsigned char x[]={0,1,2,255}, bad[]={0,1,3,255};
    stream s={f,1,0,0}; NEED(!field(&s,"x",x,sizeof(x)) && !fflush(f));
    rewind(f); s=(stream){f,0,0,0}; NEED(!field(&s,"x",x,sizeof(x)) && !end_compare(&s));
    negative_control=1;
    rewind(f); s=(stream){f,0,0,0}; NEED(field(&s,"x",bad,sizeof(bad)) != 0);
    rewind(f); s=(stream){f,0,0,0}; NEED(field(&s,"y",x,sizeof(x)) != 0);
    NEED(!fseek(f,0,SEEK_END) && fputc(9,f) != EOF); rewind(f);
    s=(stream){f,0,0,0}; NEED(!field(&s,"x",x,sizeof(x)) && end_compare(&s));
    NEED(!ftruncate(fd,1)); rewind(f); s=(stream){f,0,0,0}; NEED(field(&s,"x",x,sizeof(x)) != 0);
    NEED(!ftruncate(fd,0)); rewind(f);
    float in[QWEN4_N_EMBD]={0}, w[QWEN4_TOP_K]={0}; int ids[QWEN4_TOP_K]={0};
    s=(stream){f,1,0,0}; NEED(!audit(0,1,in,ids,w,&s)); rewind(f);
    s=(stream){f,0,0,0}; NEED(!audit(0,1,in,ids,w,&s) && !end_compare(&s));
    rewind(f); s=(stream){f,0,0,0}; NEED(audit(1,1,in,ids,w,&s));
    float nonfinite[] = {1, NAN}; NEED(greedy(&s,"bad",nonfinite,1,2));
    in[1]=1; rewind(f); s=(stream){f,0,0,0}; NEED(audit(0,1,in,ids,w,&s)); in[1]=0;
    ids[0]=1; rewind(f); s=(stream){f,0,0,0}; NEED(audit(0,1,in,ids,w,&s)); ids[0]=0;
    w[0]=1; rewind(f); s=(stream){f,0,0,0}; NEED(audit(0,1,in,ids,w,&s));
    negative_control=0;
    NEED(!fclose(f) && !unlink(path)); puts("PASS comparator and audit reject incomplete metrics, changed bytes, schema, truncation, activations, routes and weights"); return 0;
}
static int run(const char *mode, const char *auditpath, const char *statepath, char **shards) {
    int constrained = !strcmp(mode,"constrained");
    NEED(constrained || !strcmp(mode,"ordinary"));
    FILE *af=new_evidence(auditpath); NEED(af);
    FILE *sf=new_evidence(statepath); NEED(sf);
    stream a={af,1,0,0}, st={sf,1,0,0};
    gguf_model_set set; const char *paths[]={shards[0],shards[1],shards[2]}; NEED(!gguf_set_open(&set,paths,3));
    forward_pass_ctx *e=calloc(1,sizeof(*e)); qwen4_state_checkpoint *start=calloc(1,sizeof(*start)), *snap=calloc(1,sizeof(*snap));
    NEED(e && start && snap);
    /* Exactly eight experts fit; this is a labeled proof configuration only. */
    NEED(!forward_pass_init(e,&set,constrained?24:0,constrained?12u*1024u*1024u:0));
    NEED(!e->npu_prefill && !e->output_q2h && e->output_type == GGML_T_Q8_0 && e->context_len == 1024);
    for (int b=0;b<QWEN4_N_BLOCKS;b++) {
        const qwen4_block_ctx *blk=&e->blocks[b];
        NEED(blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K &&
             blk->down_exp_type == GGML_T_Q4_K);
    }
    const int prefix[]={42,43,44,45,46,47,48,49}, draft[]={50,51,52,53};
    /* The simple prefill API requires an output buffer. This prefix needs only state. */
    NEED(!forward_pass_run_prefill_multi_ex(e,prefix,8,0,NULL,NULL,0,NULL,NULL));
    NEED(e->pos == 8 && !qwen4_checkpoint_save(e,NULL,start));
    size_t hits = 0;
    size_t logits_bytes=4u*(size_t)e->vocab_size*sizeof(float);
    float *logits=malloc(logits_bytes); NEED(logits);
    for (int on=0;on<2;on++) {
        NEED(!qwen4_checkpoint_restore(e,NULL,start)); qwen4_checkpoint_release(snap);
        NEED(on ? !setenv("QWEN4_VERIFY_EXPERT_REUSE","1",1) : !unsetenv("QWEN4_VERIFY_EXPERT_REUSE"));
        if (on) {
            NEED(!fflush(af) && !fflush(sf) && !fseek(af,0,SEEK_SET) && !fseek(sf,0,SEEK_SET));
            a=(stream){af,0,0,0}; st=(stream){sf,0,0,0};
        }
        NEED(!state(&st,e)); /* same restored live checkpoint before either mode */
        qwen4_verify_observe(audit,&a); qwen4_verify_metrics_reset();
        double t=ms(); NEED(!forward_pass_run_ex(e,draft,4,1,logits,NULL,0,snap)); t=ms()-t;
        qwen4_verify_metrics metrics=qwen4_verify_metrics_read();
        report(mode,"verify-audited",on,t,metrics);
        NEED(complete(metrics,4,on) && a.fields == 4u*QWEN4_N_BLOCKS && e->pos == 12 && snap->pos == 9);
        hits += metrics.skipped;
        NEED(!field(&st,"verify.logits",logits,logits_bytes) && !greedy(&st,"verify.greedy",logits,4,(size_t)e->vocab_size) && !state(&st,e) && !checkpoint(&st,snap));
        NEED(!qwen4_checkpoint_restore(e,NULL,snap));
        qwen4_state_checkpoint *replay=calloc(1,sizeof(*replay)); NEED(replay);
        qwen4_verify_metrics_reset(); t=ms(); NEED(!forward_pass_run_ex(e,draft+1,3,1,logits,NULL,0,replay)); t=ms()-t;
        metrics=qwen4_verify_metrics_read();
        report(mode,"checkpoint-replay-audited",on,t,metrics);
        NEED(complete(metrics,3,on) && a.fields == 8u*QWEN4_N_BLOCKS && e->pos == 12 && replay->pos == 10);
        hits += metrics.skipped;
        NEED(!field(&st,"replay.logits",logits,3u*(size_t)e->vocab_size*sizeof(float)) && !greedy(&st,"replay.greedy",logits,3,(size_t)e->vocab_size) && !state(&st,e) && !checkpoint(&st,replay));
        qwen4_checkpoint_release(replay); free(replay);
        qwen4_verify_observe(NULL,NULL);
        /* Separate wall timing without auditing or profiling: still only one
         * ordered sample per variant, not a performance conclusion. */
        NEED(!qwen4_checkpoint_restore(e,NULL,start)); qwen4_checkpoint_release(snap);
        t=ms(); NEED(!forward_pass_run_ex(e,draft,4,1,logits,NULL,0,snap)); t=ms()-t;
        printf("mode=%s pass=verify-uninstrumented reuse=%s verify_ms=%.3f\n",mode,on?"on":"off",t);
        NEED(e->pos == 12 && snap->pos == 9);
        NEED(!field(&st,"timing.logits",logits,logits_bytes) && !state(&st,e) && !checkpoint(&st,snap));
        if (on) NEED(!end_compare(&a) && !end_compare(&st));
    }
    NEED(!fclose(af) && !fclose(sf));
    printf("PASS parity mode=%s byte-exact audited routes/input/weights, logits, live state, inline checkpoint and replay; route_bytes=%zu state_bytes=%zu reuse_exercised=%s\n",mode,a.bytes,st.bytes,hits ? "yes" : "no");
    qwen4_checkpoint_release(snap); qwen4_checkpoint_release(start); forward_pass_cleanup(e);
    free(start); free(snap); free(e); free(logits); gguf_set_close(&set);
    return 0;
}
int main(int argc,char **argv) {
    if (argc==3 && !strcmp(argv[1],"--self-test")) return compare_selftest(argv[2]) != 0;
    if (argc != 10 || strcmp(argv[1],"--cpu-only") || strcmp(argv[2],"--confirm-isolated") || strcmp(argv[3],"--mode")) {
        fprintf(stderr,"usage: %s --self-test TMPDIR | --cpu-only --confirm-isolated --mode ordinary|constrained AUDIT STATE SHARD1 SHARD2 SHARD3\n",argv[0]); return 2;
    }
#ifndef QWEN4_VERIFY_MODEL_CPU_ONLY
    fprintf(stderr,"ABORT: model run requires a no-GPU/no-NPU binary\n"); return 2;
#endif
    if (!getenv("QWEN4_EXACT_VERIFY_GUARDED") || strcmp(getenv("QWEN4_EXACT_VERIFY_GUARDED"),"1")) {
        fprintf(stderr,"ABORT: requires an approved isolated resource guard; this tool never stops the service\n"); return 2;
    }
    return run(argv[4],argv[5],argv[6],argv+7) != 0;
}
