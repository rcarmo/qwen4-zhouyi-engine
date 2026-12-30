/* Failed empty-model forward calls test real pass trace emission, not inference. */
#include "engine.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    forward_pass_ctx *ctx = calloc(1, sizeof(*ctx));
    qwen4_state_checkpoint *ckpt = calloc(1, sizeof(*ckpt));
    int tok[3] = {0, 0, 0}, snap = 0;
    float unused = 0;
    if (!ctx || !ckpt || expert_cache_init(&ctx->expert_cache, 2, 168)) return 1;
    int rc1 = forward_pass_run_multi_ex(ctx, tok, 1, 0, NULL, NULL, 0, NULL, NULL);
    int rc2 = forward_pass_run_prefill_multi_ex(ctx, tok, 1, 0, NULL, NULL, 0, NULL, NULL);
    qwen4_state_checkpoint *snaps[1] = {ckpt};
    int rc3 = forward_pass_run_multi_ex(ctx, tok, 1, 0, NULL, NULL, 1, &snap, snaps);
    int rc4 = forward_pass_run_tree2_ex(ctx, tok, &unused, NULL, ckpt);
    /* The API ignores invalid or absent snapshots. They cannot enable a scan. */
    snap = 1;
    int rc5 = forward_pass_run_multi_ex(ctx, tok, 1, 0, NULL, NULL, 1, &snap, snaps);
    snap = 0;
    snaps[0] = NULL;
    int rc6 = forward_pass_run_multi_ex(ctx, tok, 1, 0, NULL, NULL, 1, &snap, snaps);
    int bad = rc1 != -1 || rc2 != -1 || rc3 != -1 || rc4 != -1 || rc5 != -1 || rc6 != -1 ||
              ctx->expert_cache.raw_profile_active;
    forward_pass_cleanup(ctx);
    free(ckpt); free(ctx);
    if (bad) { fputs("raw trace fixture failed\n", stderr); return 1; }
    return 0;
}
