/* Private generic implementation; included by the shared module. */
#pragma once

static inline int cpu_spec_madd(float *dst, const float *src, float w) {
    return cpu_madd_check_2048(dst, src, w);
}

static inline int cpu_scan_candidates(const float *logits, int vocab_size, int K, float min_logit,
                                      tok_cand_t *top) {
    int ids[256];
    float scores[256];
    int n = cpu_spec_topk_scan(logits, vocab_size, K, min_logit, ids, scores);
    for (int i = 0; i < n; ++i) top[i] = (tok_cand_t){.id = ids[i], .logit = scores[i]};
    return n;
}
