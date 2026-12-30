#define PARITY_ALIGN_TEST 1
#include "parity_align.c"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "parity-align: failed line %d\n", __LINE__); return 1; } } while (0)
int main(void) {
    char *args[] = {"parity_align", "--cpu-only", "--parity-align", "--confirm-isolated",
                    "--align", "off", "--mode", "plain", "/prompt", "/1", "/2", "/3", "/4"};
    int fd = memfd_create("stdout", 0), pipes[2];
    CHECK(fd >= 0 && anonymous_output(fd) && !close(fd));
    CHECK(!pipe(pipes) && !anonymous_output(pipes[1]));
    CHECK(!close(pipes[0]) && !close(pipes[1]));
    int align, spec;
    CHECK(!unsetenv("QWEN4_QSA_ALIGN_64"));
    CHECK(options(13, args, &align, &spec) && options(11, args, &align, &spec));
    args[5] = "1"; CHECK(options(12, args, &align, &spec));
    args[5] = "on"; args[6] = "--align"; CHECK(options(12, args, &align, &spec)); args[6] = "--mode";
    for (int i = 0; i < 3; i++) {
        CHECK(!setenv("QWEN4_QSA_ALIGN_64", i == 0 ? "" : i == 1 ? "0" : "1", 1));
        CHECK(options(12, args, &align, &spec) && configure(1) && configure(0));
    }
    static float q[3*8192], iq[3*QWEN4_INDEXER_Q_WIDTH], mix[3*4096];
    static uint16_t k[65*512], v[65*512];
    attention_ctx a = {.block_idx=3, .indexer_kpool=4, .indexer_top_k=2048, .indexer_heads=4,
        .indexer_dim=128, .scratch_seq_cap=3, .scratch_qfull=q, .scratch_iq=iq, .scratch_attnflat=mix};
    qwen4_attention_state st = {.capacity=65, .n_tokens=62, .max_touched=65, .k=k, .v=v};
    int ids[LIMIT] = {0};
    for (int i = 0; i < 4; i++) {
        CHECK(!unsetenv("QWEN4_QSA_ALIGN_64"));
        args[5] = i >= 2 ? "on" : "off"; args[7] = i%2 ? "spec" : "plain";
        CHECK(!options(12+i%2, args, &align, &spec) && align == i/2 && spec == i%2 && !configure(align));
        for (int r = 0; r < 2; r++) {
            mixed = applied = 0;
            qwen4_generate_result g = {.prompt_tokens=62, .cached_tokens=61*r, .evaluated_prompt_tokens=62-61*r,
                .generated_tokens=64, .decode_tokens=63, .target_passes=63, .mtp_offered=spec};
            char *text = NULL; size_t len = 0;
            FILE *f = open_memstream(&text, &len); CHECK(f);
            CHECK(!attention_mix(&a, &st, 62, 3, 0, 1) && !mixed);
            CHECK(!attention_mix(&a, &st, 60, 3, 0, 0) && !mixed);
            if (spec) CHECK(emit_round(f, r, align, spec, ids, &g));
            CHECK(!attention_mix(&a, &st, 62, spec ? 3 : 1, spec && r, 0));
            CHECK(mixed == spec && applied == spec*align);
            CHECK(!emit_round(f, r, align, spec, ids, &g));
            CHECK(strstr(text, align ? "effective=on" : "effective=off"));
            CHECK(emit_round(f, r, !align, spec, ids, &g));
            ids[63] = -1; CHECK(emit_round(f, r, align, spec, ids, &g)); ids[63] = 0;
            mixed++; CHECK(emit_round(f, r, align, spec, ids, &g));
            CHECK(!fclose(f)); free(text);
        }
    }
    puts("PASS: parity-align argv, inherited flags, effective marker, real mixed and nonmixed dispatch, missing/duplicate probes and last ID");
    return 0;
}
