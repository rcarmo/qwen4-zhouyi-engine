#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "agent_tools.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

#define AGENT_READ_MAX_LINES      2000
#define AGENT_READ_MAX_BYTES      (50u * 1024u)
#define AGENT_READ_MAX_BASE64_SRC (5u * 1024u * 1024u)
#define AGENT_EDIT_MAX_FILE_BYTES (8u * 1024u * 1024u)
#define AGENT_WRITE_MAX_BYTES     (8u * 1024u * 1024u)
#define AGENT_BASH_MAX_BYTES      (50u * 1024u)
#define AGENT_BASH_MAX_LINES      2000
#define AGENT_BASH_DEFAULT_SEC    30
#define AGENT_BASH_MAX_SEC        120
#define AGENT_DIFF_CONTEXT_LINES  3
#define AGENT_DIFF_MAX_OUT_LINES  120

/* ============================================================================
 * 1. Minimal Growable String / JSON Builder
 * ============================================================================ */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    int    oom;
} sbuf;

static void sb_init(sbuf *b) {
    memset(b, 0, sizeof(*b));
}

static void sb_free(sbuf *b) {
    free(b->data);
    memset(b, 0, sizeof(*b));
}

static int sb_reserve(sbuf *b, size_t extra) {
    if (b->oom) return -1;
    if (extra > SIZE_MAX - b->len - 1u) { b->oom = 1; return -1; }
    size_t need = b->len + extra + 1u;
    if (need <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : 256u;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) { ncap = need; break; }
        ncap *= 2u;
    }
    char *p = realloc(b->data, ncap);
    if (!p) { b->oom = 1; return -1; }
    b->data = p;
    b->cap = ncap;
    return 0;
}

static void sb_append_n(sbuf *b, const char *s, size_t n) {
    if (!s || n == 0) return;
    if (sb_reserve(b, n) != 0) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sb_append(sbuf *b, const char *s) {
    if (s) sb_append_n(b, s, strlen(s));
}

static void sb_printf(sbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void sb_printf(sbuf *b, const char *fmt, ...) {
    if (b->oom) return;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0 || sb_reserve(b, (size_t) n) != 0) {
        va_end(ap2);
        b->oom = 1;
        return;
    }
    vsnprintf(b->data + b->len, (size_t) n + 1u, fmt, ap2);
    va_end(ap2);
    b->len += (size_t) n;
}

static void sb_append_json_str_n(sbuf *b, const char *s, size_t n) {
    sb_append_n(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char) s[i];
        switch (c) {
            case '"':  sb_append(b, "\\\""); break;
            case '\\': sb_append(b, "\\\\"); break;
            case '\b': sb_append(b, "\\b");  break;
            case '\f': sb_append(b, "\\f");  break;
            case '\n': sb_append(b, "\\n");  break;
            case '\r': sb_append(b, "\\r");  break;
            case '\t': sb_append(b, "\\t");  break;
            default:
                if (c < 0x20u) {
                    sb_printf(b, "\\u%04x", (unsigned) c);
                } else {
                    char ch = (char) c;
                    sb_append_n(b, &ch, 1);
                }
                break;
        }
    }
    sb_append_n(b, "\"", 1);
}

static void sb_append_json_str(sbuf *b, const char *s) {
    sb_append_json_str_n(b, s ? s : "", s ? strlen(s) : 0u);
}

static char *json_plain_text_n(const char *text, size_t n) {
    sbuf b;
    sb_init(&b);
    sb_append(&b, "{\"plain_text_response\":");
    sb_append_json_str_n(&b, text ? text : "", n);
    sb_append(&b, "}");
    if (b.oom) { sb_free(&b); return NULL; }
    return b.data;
}

static char *json_error_fmt(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static char *json_error_fmt(const char *fmt, ...) {
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    sbuf b;
    sb_init(&b);
    sb_append(&b, "{\"error\":");
    sb_append_json_str(&b, msg);
    sb_append(&b, "}");
    if (b.oom) { sb_free(&b); return NULL; }
    return b.data;
}

/* ============================================================================
 * 2. Linux Landlock LSM + Canonical O_NOFOLLOW Sandbox Containment
 * ============================================================================ */
#if defined(__linux__)
#ifndef __NR_landlock_create_ruleset
#define __NR_landlock_create_ruleset 444
#endif
#ifndef __NR_landlock_add_rule
#define __NR_landlock_add_rule 445
#endif
#ifndef __NR_landlock_restrict_self
#define __NR_landlock_restrict_self 446
#endif

#define QWEN4_LL_CREATE_VERSION          (1U << 0)
#define QWEN4_LL_RULE_PATH_BENEATH       1U

#define QWEN4_LL_FS_EXECUTE              (1ULL << 0)
#define QWEN4_LL_FS_WRITE_FILE           (1ULL << 1)
#define QWEN4_LL_FS_READ_FILE            (1ULL << 2)
#define QWEN4_LL_FS_READ_DIR             (1ULL << 3)
#define QWEN4_LL_FS_REMOVE_DIR           (1ULL << 4)
#define QWEN4_LL_FS_REMOVE_FILE          (1ULL << 5)
#define QWEN4_LL_FS_MAKE_CHAR            (1ULL << 6)
#define QWEN4_LL_FS_MAKE_DIR             (1ULL << 7)
#define QWEN4_LL_FS_MAKE_REG             (1ULL << 8)
#define QWEN4_LL_FS_MAKE_SOCK            (1ULL << 9)
#define QWEN4_LL_FS_MAKE_FIFO            (1ULL << 10)
#define QWEN4_LL_FS_MAKE_BLOCK           (1ULL << 11)
#define QWEN4_LL_FS_MAKE_SYM             (1ULL << 12)
#define QWEN4_LL_FS_REFER                (1ULL << 13)
#define QWEN4_LL_FS_TRUNCATE             (1ULL << 14)

#define QWEN4_LL_SCOPE_SIGNAL            (1ULL << 1)

struct qwen4_ll_ruleset_attr {
    uint64_t handled_access_fs;
    uint64_t handled_access_net;
    uint64_t scoped;
};

struct qwen4_ll_path_beneath_attr {
    uint64_t allowed_access;
    int32_t  parent_fd;
} __attribute__((packed));

static int query_landlock_abi(void) {
    long abi = syscall(__NR_landlock_create_ruleset, NULL, 0, QWEN4_LL_CREATE_VERSION);
    return abi > 0 ? (int) abi : 0;
}

static int apply_landlock_write_sandbox(const qwen4_agent_sandbox *sb) {
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) return -1;
    int abi = query_landlock_abi();
    if (abi < 3) return -1;

    uint64_t handled = QWEN4_LL_FS_EXECUTE | QWEN4_LL_FS_WRITE_FILE |
                       QWEN4_LL_FS_READ_FILE | QWEN4_LL_FS_READ_DIR |
                       QWEN4_LL_FS_REMOVE_DIR | QWEN4_LL_FS_REMOVE_FILE |
                       QWEN4_LL_FS_MAKE_CHAR | QWEN4_LL_FS_MAKE_DIR |
                       QWEN4_LL_FS_MAKE_REG | QWEN4_LL_FS_MAKE_SOCK |
                       QWEN4_LL_FS_MAKE_FIFO | QWEN4_LL_FS_MAKE_BLOCK |
                       QWEN4_LL_FS_MAKE_SYM;
    if (abi >= 2) handled |= QWEN4_LL_FS_REFER;
    if (abi >= 3) handled |= QWEN4_LL_FS_TRUNCATE;

    struct qwen4_ll_ruleset_attr rattr;
    memset(&rattr, 0, sizeof(rattr));
    rattr.handled_access_fs = handled;
    size_t attr_sz = sizeof(uint64_t); /* ABI 1..3: only handled_access_fs */
    if (abi >= 6) {
        rattr.scoped = QWEN4_LL_SCOPE_SIGNAL;
        attr_sz = sizeof(rattr);
    }

    int ruleset_fd = (int) syscall(__NR_landlock_create_ruleset, &rattr, attr_sz, 0);
    if (ruleset_fd < 0) return -1;

    int rc = -1;
    int root_fd = open("/", O_PATH | O_CLOEXEC);
    int sbox_fd = open(sb->root, O_PATH | O_CLOEXEC);
    int null_fd = open("/dev/null", O_PATH | O_CLOEXEC);
    if (root_fd < 0 || sbox_fd < 0) goto out;

    /* 1. Read + execute everywhere on `/` (no write/create/delete/rename/truncate). */
    {
        struct qwen4_ll_path_beneath_attr pb = {
            .allowed_access = (QWEN4_LL_FS_EXECUTE | QWEN4_LL_FS_READ_FILE | QWEN4_LL_FS_READ_DIR) & handled,
            .parent_fd      = root_fd,
        };
        if (syscall(__NR_landlock_add_rule, ruleset_fd, QWEN4_LL_RULE_PATH_BENEATH, &pb, 0) != 0)
            goto out;
    }

    /* 2. Full read + write + create + delete + rename + truncate beneath `sb->root`. */
    {
        struct qwen4_ll_path_beneath_attr pb = {
            .allowed_access = handled,
            .parent_fd      = sbox_fd,
        };
        if (syscall(__NR_landlock_add_rule, ruleset_fd, QWEN4_LL_RULE_PATH_BENEATH, &pb, 0) != 0)
            goto out;
    }

    /* 3. Allow `>/dev/null` and `2>/dev/null` (file-only rights on character device). */
    if (null_fd >= 0) {
        struct qwen4_ll_path_beneath_attr pb = {
            .allowed_access = (QWEN4_LL_FS_READ_FILE | QWEN4_LL_FS_WRITE_FILE | QWEN4_LL_FS_TRUNCATE) & handled,
            .parent_fd      = null_fd,
        };
        if (syscall(__NR_landlock_add_rule, ruleset_fd, QWEN4_LL_RULE_PATH_BENEATH, &pb, 0) != 0)
            goto out;
    }

    if (syscall(__NR_landlock_restrict_self, ruleset_fd, 0) == 0) {
        rc = 0;
    }

out:
    if (null_fd >= 0) close(null_fd);
    if (sbox_fd >= 0) close(sbox_fd);
    if (root_fd >= 0) close(root_fd);
    close(ruleset_fd);
    return rc;
}
#else
static int query_landlock_abi(void) { return 0; }
static int apply_landlock_write_sandbox(const qwen4_agent_sandbox *sb) {
    (void)sb;
    return -1;
}
#endif

static int mkdir_p_path(const char *dir) {
    if (!dir || !dir[0]) return -1;
    char tmp[PATH_MAX];
    size_t len = strlen(dir);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, dir, len + 1u);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int is_forbidden_sandbox_root(const char *rp) {
    if (!rp || rp[0] != '/') return 1;
    if (strcmp(rp, "/") == 0) return 1;
    /* Reject single-component top-level OS directories (`/etc`, `/usr`, `/var`, `/home`, `/tmp`, ...). */
    const char *second_slash = strchr(rp + 1, '/');
    if (!second_slash) return 1;
    return 0;
}

int qwen4_agent_sandbox_init(qwen4_agent_sandbox *sb, const char *requested_dir) {
    if (!sb) return -1;
    memset(sb, 0, sizeof(*sb));

    char chosen[PATH_MAX];
    const char *env_dir = getenv("QWEN4_AGENT_SANDBOX");
    if (requested_dir && requested_dir[0]) {
        if (snprintf(chosen, sizeof(chosen), "%s", requested_dir) >= (int) sizeof(chosen)) return -1;
    } else if (env_dir && env_dir[0]) {
        if (snprintf(chosen, sizeof(chosen), "%s", env_dir) >= (int) sizeof(chosen)) return -1;
    } else {
        const char *ws = getenv("PICLAW_WORKSPACE");
        struct stat st;
        if (ws && ws[0] && stat(ws, &st) == 0 && S_ISDIR(st.st_mode)) {
            if (snprintf(chosen, sizeof(chosen), "%s/tmp/qwen4-zhouyi-engine/agent-sandbox", ws) >= (int) sizeof(chosen))
                return -1;
        } else {
            char cwd[PATH_MAX];
            if (!getcwd(cwd, sizeof(cwd))) return -1;
            if (snprintf(chosen, sizeof(chosen), "%s/tmp/qwen4-zhouyi-engine/agent-sandbox", cwd) >= (int) sizeof(chosen))
                return -1;
        }
    }

    if (mkdir_p_path(chosen) != 0) return -1;
    if (!realpath(chosen, sb->root)) return -1;
    sb->root_len = strlen(sb->root);
    while (sb->root_len > 1 && sb->root[sb->root_len - 1] == '/') {
        sb->root[--sb->root_len] = '\0';
    }
    if (is_forbidden_sandbox_root(sb->root)) {
        fprintf(stderr, "agent_tools: refusing unsafe top-level sandbox root '%s'\n", sb->root);
        return -1;
    }
    if (snprintf(sb->tmp_dir, sizeof(sb->tmp_dir), "%s/.tmp", sb->root) >= (int) sizeof(sb->tmp_dir))
        return -1;
    if (mkdir_p_path(sb->tmp_dir) != 0) return -1;

    sb->landlock_abi = query_landlock_abi();
    sb->require_landlock = 1;
    return 0;
}

/* Lexically collapse `.` and `..` on an absolute path (`in_abs` starts with `/`). */
static int normalize_abs_lexical(const char *in_abs, char out_abs[PATH_MAX]) {
    if (!in_abs || in_abs[0] != '/') return -1;
    const char *segs[256];
    size_t lens[256];
    size_t nseg = 0;

    const char *p = in_abs;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != '/') p++;
        size_t slen = (size_t)(p - start);
        if (slen == 1 && start[0] == '.') {
            continue;
        } else if (slen == 2 && start[0] == '.' && start[1] == '.') {
            if (nseg > 0) nseg--;
        } else {
            if (nseg >= 256) return -1;
            segs[nseg] = start;
            lens[nseg] = slen;
            nseg++;
        }
    }

    if (nseg == 0) {
        strcpy(out_abs, "/");
        return 0;
    }
    size_t pos = 0;
    for (size_t i = 0; i < nseg; i++) {
        if (pos + 1u + lens[i] + 1u > PATH_MAX) return -1;
        out_abs[pos++] = '/';
        memcpy(out_abs + pos, segs[i], lens[i]);
        pos += lens[i];
    }
    out_abs[pos] = '\0';
    return 0;
}

static void resolve_base_cwd(const qwen4_agent_sandbox *sb, const char *cwd_opt, char out_cwd[PATH_MAX]) {
    if (cwd_opt && cwd_opt[0]) {
        char cand[PATH_MAX];
        if (cwd_opt[0] == '~' && (cwd_opt[1] == '\0' || cwd_opt[1] == '/')) {
            if (snprintf(cand, sizeof(cand), "%s%s", sb->root, cwd_opt + 1) < (int) sizeof(cand) &&
                realpath(cand, out_cwd)) {
                return;
            }
        } else if (cwd_opt[0] == '/') {
            if (realpath(cwd_opt, out_cwd)) return;
        } else {
            if (snprintf(cand, sizeof(cand), "%s/%s", sb->root, cwd_opt) < (int) sizeof(cand) &&
                realpath(cand, out_cwd)) {
                return;
            }
        }
    }
    memcpy(out_cwd, sb->root, sb->root_len + 1u);
}

static int build_candidate_abs(const qwen4_agent_sandbox *sb, const char *cwd_opt,
                               const char *raw_path, char out_abs[PATH_MAX]) {
    if (!raw_path || !raw_path[0]) return -1;
    char joined[PATH_MAX];
    if (raw_path[0] == '~' && (raw_path[1] == '\0' || raw_path[1] == '/')) {
        if (snprintf(joined, sizeof(joined), "%s%s", sb->root, raw_path + 1) >= (int) sizeof(joined))
            return -1;
    } else if (raw_path[0] == '/') {
        if (snprintf(joined, sizeof(joined), "%s", raw_path) >= (int) sizeof(joined))
            return -1;
    } else {
        char base[PATH_MAX];
        resolve_base_cwd(sb, cwd_opt, base);
        if (snprintf(joined, sizeof(joined), "%s/%s", base, raw_path) >= (int) sizeof(joined))
            return -1;
    }
    return normalize_abs_lexical(joined, out_abs);
}

/* Open parent directory fd inside `sb->root` using step-by-step `O_NOFOLLOW` traversal,
 * rejecting any path outside `sb->root` or any symlink along the path or at the leaf. */
static int open_sandbox_parent_nofollow(const qwen4_agent_sandbox *sb, const char *cwd_opt,
                                        const char *raw_path, int create_parents,
                                        int *out_dirfd, char out_leaf[NAME_MAX + 1],
                                        char out_display[PATH_MAX], char *err_buf, size_t err_cap) {
    char abs_path[PATH_MAX];
    if (build_candidate_abs(sb, cwd_opt, raw_path, abs_path) != 0) {
        snprintf(err_buf, err_cap, "invalid path '%s'", raw_path ? raw_path : "");
        return -1;
    }
    if (strncmp(abs_path, sb->root, sb->root_len) != 0 || abs_path[sb->root_len] != '/' ||
        abs_path[sb->root_len + 1] == '\0') {
        snprintf(err_buf, err_cap,
                 "write sandbox violation: '%.120s' resolves to '%.140s' outside allowed sandbox '%.140s'",
                 raw_path, abs_path, sb->root);
        return -1;
    }

    const char *rel = abs_path + sb->root_len + 1u;
    snprintf(out_display, PATH_MAX, "%s", rel);

    int dirfd = open(sb->root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd < 0) {
        snprintf(err_buf, err_cap, "failed to open sandbox root '%.240s': %s", sb->root, strerror(errno));
        return -1;
    }

    const char *p = rel;
    while (*p) {
        const char *slash = strchr(p, '/');
        size_t clen = slash ? (size_t)(slash - p) : strlen(p);
        if (clen == 0 || clen > NAME_MAX) {
            close(dirfd);
            snprintf(err_buf, err_cap, "invalid path component in '%s'", raw_path);
            return -1;
        }
        char comp[NAME_MAX + 1];
        memcpy(comp, p, clen);
        comp[clen] = '\0';

        if (!slash) {
            /* Final leaf component: verify it is neither a symlink nor a directory. */
            struct stat st;
            if (fstatat(dirfd, comp, &st, AT_SYMLINK_NOFOLLOW) == 0) {
                if (S_ISLNK(st.st_mode)) {
                    close(dirfd);
                    snprintf(err_buf, err_cap,
                             "write sandbox violation: refusing to write through symlink '%s'", raw_path);
                    return -1;
                }
                if (S_ISDIR(st.st_mode)) {
                    close(dirfd);
                    snprintf(err_buf, err_cap, "target '%s' is a directory", raw_path);
                    return -1;
                }
            } else if (errno != ENOENT) {
                int e = errno;
                close(dirfd);
                snprintf(err_buf, err_cap, "cannot stat '%s': %s", raw_path, strerror(e));
                return -1;
            }
            memcpy(out_leaf, comp, clen + 1u);
            *out_dirfd = dirfd;
            return 0;
        }

        /* Intermediate directory component: create if requested, then open with O_NOFOLLOW. */
        int next_fd = openat(dirfd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next_fd < 0 && errno == ENOENT && create_parents) {
            if (mkdirat(dirfd, comp, 0755) == 0 || errno == EEXIST) {
                next_fd = openat(dirfd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            }
        }
        if (next_fd < 0) {
            int e = errno;
            close(dirfd);
            if (e == ELOOP || e == ENOTDIR) {
                snprintf(err_buf, err_cap,
                         "write sandbox violation: symlink or non-directory component '%s' in '%s'",
                         comp, raw_path);
            } else {
                snprintf(err_buf, err_cap, "cannot access directory '%s' in '%s': %s",
                         comp, raw_path, strerror(e));
            }
            return -1;
        }
        close(dirfd);
        dirfd = next_fd;
        p = slash + 1;
    }

    close(dirfd);
    snprintf(err_buf, err_cap, "empty target filename in '%s'", raw_path);
    return -1;
}

static int atomic_write_at(int dirfd, const char *leaf, const char *data, size_t len,
                           mode_t mode, char *err_buf, size_t err_cap) {
    char tmp_name[NAME_MAX + 1];
    unsigned int seed = (unsigned int) getpid() ^ (unsigned int) time(NULL) ^ (unsigned int)(uintptr_t) data;
    int tfd = -1;
    for (int attempt = 0; attempt < 16; attempt++) {
        snprintf(tmp_name, sizeof(tmp_name), ".qwen4-tmp-%08x-%d", seed + (unsigned) attempt, attempt);
        tfd = openat(dirfd, tmp_name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
        if (tfd >= 0) break;
        if (errno != EEXIST) {
            snprintf(err_buf, err_cap, "failed to create temporary file: %s", strerror(errno));
            return -1;
        }
    }
    if (tfd < 0) {
        snprintf(err_buf, err_cap, "failed to allocate temporary file in sandbox");
        return -1;
    }

    size_t off = 0;
    while (off < len) {
        ssize_t w = write(tfd, data + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            close(tfd);
            (void) unlinkat(dirfd, tmp_name, 0);
            snprintf(err_buf, err_cap, "write failed: %s", strerror(e));
            return -1;
        }
        off += (size_t) w;
    }
    (void) fchmod(tfd, mode);
    if (close(tfd) != 0) {
        int e = errno;
        (void) unlinkat(dirfd, tmp_name, 0);
        snprintf(err_buf, err_cap, "close failed: %s", strerror(e));
        return -1;
    }
    if (renameat(dirfd, tmp_name, dirfd, leaf) != 0) {
        int e = errno;
        (void) unlinkat(dirfd, tmp_name, 0);
        snprintf(err_buf, err_cap, "rename failed: %s", strerror(e));
        return -1;
    }
    return 0;
}

/* ============================================================================
 * 3. Tool Definitions (`GET /tools`)
 * ============================================================================ */
int qwen4_agent_tool_supports_stream(const char *tool_name) {
    if (!tool_name) return 0;
    return strcmp(tool_name, "bash") == 0 || strcmp(tool_name, "exec_shell_command") == 0;
}

int qwen4_agent_tool_is_known(const char *tool_name) {
    if (!tool_name) return 0;
    return strcmp(tool_name, "bash") == 0 ||
           strcmp(tool_name, "read") == 0 ||
           strcmp(tool_name, "write") == 0 ||
           strcmp(tool_name, "edit") == 0 ||
           strcmp(tool_name, "exec_shell_command") == 0 ||
           strcmp(tool_name, "read_file") == 0 ||
           strcmp(tool_name, "write_file") == 0 ||
           strcmp(tool_name, "edit_file") == 0;
}

char *qwen4_agent_tools_list_json(void) {
    static const char k_tools_json[] =
        "["
        "{"
          "\"display_name\":\"Bash\","
          "\"tool\":\"bash\","
          "\"type\":\"server\","
          "\"permissions\":{\"write\":true},"
          "\"uses_cwd\":true,"
          "\"definition\":{"
            "\"type\":\"function\","
            "\"function\":{"
              "\"name\":\"bash\","
              "\"description\":\"Execute a bash command in the sandbox working directory. Returns combined stdout and stderr (truncated to 2000 lines or 50 KB). Filesystem writes outside the sandbox directory are kernel-blocked.\","
              "\"parameters\":{"
                "\"type\":\"object\","
                "\"properties\":{"
                  "\"command\":{\"type\":\"string\",\"description\":\"Shell command to execute\"},"
                  "\"timeout\":{\"type\":\"integer\",\"description\":\"Optional timeout in seconds (default: 30, max: 120)\"}"
                "},"
                "\"required\":[\"command\"]"
              "}"
            "}"
          "}"
        "},"
        "{"
          "\"display_name\":\"Read\","
          "\"tool\":\"read\","
          "\"type\":\"server\","
          "\"permissions\":{\"write\":false},"
          "\"uses_cwd\":true,"
          "\"definition\":{"
            "\"type\":\"function\","
            "\"function\":{"
              "\"name\":\"read\","
              "\"description\":\"Read the contents of a text file. Output is truncated to 2000 lines or 50 KB; use offset and limit to page through large files.\","
              "\"parameters\":{"
                "\"type\":\"object\","
                "\"properties\":{"
                  "\"path\":{\"type\":\"string\",\"description\":\"Path to the file to read (relative to sandbox or absolute)\"},"
                  "\"offset\":{\"type\":\"integer\",\"description\":\"1-indexed line number to start reading from (default: 1)\"},"
                  "\"limit\":{\"type\":\"integer\",\"description\":\"Maximum number of lines to read (default: 2000)\"}"
                "},"
                "\"required\":[\"path\"]"
              "}"
            "}"
          "}"
        "},"
        "{"
          "\"display_name\":\"Write\","
          "\"tool\":\"write\","
          "\"type\":\"server\","
          "\"permissions\":{\"write\":true},"
          "\"uses_cwd\":true,"
          "\"definition\":{"
            "\"type\":\"function\","
            "\"function\":{"
              "\"name\":\"write\","
              "\"description\":\"Write content to a file inside the sandbox directory. Creates the file or overwrites it and creates missing parent directories automatically. Paths outside the sandbox are rejected.\","
              "\"parameters\":{"
                "\"type\":\"object\","
                "\"properties\":{"
                  "\"path\":{\"type\":\"string\",\"description\":\"Sandbox-relative or in-sandbox path to write\"},"
                  "\"content\":{\"type\":\"string\",\"description\":\"Full content to write to the file\"}"
                "},"
                "\"required\":[\"path\",\"content\"]"
              "}"
            "}"
          "}"
        "},"
        "{"
          "\"display_name\":\"Edit\","
          "\"tool\":\"edit\","
          "\"type\":\"server\","
          "\"permissions\":{\"write\":true},"
          "\"uses_cwd\":true,"
          "\"definition\":{"
            "\"type\":\"function\","
            "\"function\":{"
              "\"name\":\"edit\","
              "\"description\":\"Edit a single file inside the sandbox using exact text replacement and return a line-numbered +/- diff summary. Every edits[].oldText must match a unique, non-overlapping region of the original file. Merge nearby changes into one edit.\","
              "\"parameters\":{"
                "\"type\":\"object\","
                "\"properties\":{"
                  "\"path\":{\"type\":\"string\",\"description\":\"Sandbox-relative or in-sandbox path to edit\"},"
                  "\"edits\":{"
                    "\"type\":\"array\","
                    "\"description\":\"One or more targeted exact replacements matched against the original file\","
                    "\"items\":{"
                      "\"type\":\"object\","
                      "\"properties\":{"
                        "\"oldText\":{\"type\":\"string\",\"description\":\"Exact unique text to replace\"},"
                        "\"newText\":{\"type\":\"string\",\"description\":\"Replacement text\"}"
                      "},"
                      "\"required\":[\"oldText\",\"newText\"]"
                    "}"
                  "}"
                "},"
                "\"required\":[\"path\",\"edits\"]"
              "}"
            "}"
          "}"
        "}"
        "]";
    return strdup(k_tools_json);
}

/* ============================================================================
 * 4. `read` Tool Implementation
 * ============================================================================ */
static char *encode_base64_json(const uint8_t *src, size_t len) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t b64_len = ((len + 2u) / 3u) * 4u;
    char *b64 = malloc(b64_len + 1u);
    if (!b64) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < len; i += 3u) {
        uint32_t v = (uint32_t) src[i] << 16;
        if (i + 1u < len) v |= (uint32_t) src[i + 1u] << 8;
        if (i + 2u < len) v |= (uint32_t) src[i + 2u];
        b64[o++] = tbl[(v >> 18) & 63u];
        b64[o++] = tbl[(v >> 12) & 63u];
        b64[o++] = (i + 1u < len) ? tbl[(v >> 6) & 63u] : '=';
        b64[o++] = (i + 2u < len) ? tbl[v & 63u] : '=';
    }
    b64[o] = '\0';

    sbuf sb;
    sb_init(&sb);
    sb_printf(&sb, "{\"base64\":\"%s\",\"size_bytes\":%zu}", b64, len);
    free(b64);
    if (sb.oom) { sb_free(&sb); return NULL; }
    return sb.data;
}

char *qwen4_agent_exec_read(const qwen4_agent_sandbox *sb, const qwen4_agent_call *call) {
    if (!sb || !call || !call->path || !call->path[0]) {
        return json_error_fmt("read: missing required 'path' parameter");
    }

    char abs_path[PATH_MAX];
    if (build_candidate_abs(sb, call->cwd, call->path, abs_path) != 0) {
        return json_error_fmt("read: invalid path '%s'", call->path);
    }

    int fd = open(abs_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return json_error_fmt("read: cannot open '%s': %s", call->path, strerror(errno));
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        return json_error_fmt("read: cannot stat '%s': %s", call->path, strerror(e));
    }
    if (S_ISDIR(st.st_mode)) {
        close(fd);
        return json_error_fmt("read: '%s' is a directory", call->path);
    }
    if (!S_ISREG(st.st_mode)) {
        close(fd);
        return json_error_fmt("read: '%s' is not a regular file", call->path);
    }

    if (call->resp_type && strcmp(call->resp_type, "base64") == 0) {
        if ((uint64_t) st.st_size > AGENT_READ_MAX_BASE64_SRC) {
            close(fd);
            return json_error_fmt("read: file '%s' too large for base64 (%lld bytes)",
                                  call->path, (long long) st.st_size);
        }
        size_t sz = (size_t) st.st_size;
        uint8_t *buf = malloc(sz ? sz : 1u);
        if (!buf) { close(fd); return json_error_fmt("read: out of memory"); }
        size_t got = 0;
        while (got < sz) {
            ssize_t r = read(fd, buf + got, sz - got);
            if (r < 0) { if (errno == EINTR) continue; break; }
            if (r == 0) break;
            got += (size_t) r;
        }
        close(fd);
        char *res = encode_base64_json(buf, got);
        free(buf);
        return res ? res : json_error_fmt("read: out of memory");
    }

    const int start_line = call->offset > 0 ? call->offset : 1;
    const int max_lines  = (call->limit > 0 && call->limit < AGENT_READ_MAX_LINES)
                         ? call->limit : AGENT_READ_MAX_LINES;

    FILE *fp = fdopen(fd, "rb");
    if (!fp) {
        close(fd);
        return json_error_fmt("read: fdopen failed on '%s'", call->path);
    }

    sbuf out;
    sb_init(&out);
    char *line = NULL;
    size_t lcap = 0;
    ssize_t llen;
    int lineno = 0;
    int emitted_lines = 0;
    int truncated = 0;
    int next_offset = 0;

    while ((llen = getline(&line, &lcap, fp)) >= 0) {
        lineno++;
        if (lineno < start_line) continue;
        if (emitted_lines >= max_lines || out.len + (size_t) llen > AGENT_READ_MAX_BYTES) {
            if (!truncated) {
                truncated = 1;
                next_offset = lineno;
            }
            /* Continue counting remaining lines so footer reports exact total! */
            continue;
        }
        sb_append_n(&out, line, (size_t) llen);
        emitted_lines++;
    }
    free(line);
    fclose(fp);

    if (truncated && next_offset > 0) {
        int remaining = lineno - next_offset + 1;
        sb_printf(&out, "\n[%d more lines in file. Use offset=%d to continue.]",
                  remaining, next_offset);
    }

    if (out.oom) {
        sb_free(&out);
        return json_error_fmt("read: out of memory");
    }
    char *resp = json_plain_text_n(out.data ? out.data : "", out.len);
    sb_free(&out);
    return resp;
}

/* ============================================================================
 * 5. `write` Tool Implementation
 * ============================================================================ */
char *qwen4_agent_exec_write(const qwen4_agent_sandbox *sb, const qwen4_agent_call *call) {
    if (!sb || !call || !call->path || !call->path[0]) {
        return json_error_fmt("write: missing required 'path' parameter");
    }
    if (!call->content) {
        return json_error_fmt("write: missing required 'content' parameter");
    }
    size_t clen = strlen(call->content);
    if (clen > AGENT_WRITE_MAX_BYTES) {
        return json_error_fmt("write: content exceeds 8 MiB limit (%zu bytes)", clen);
    }

    int dirfd = -1;
    char leaf[NAME_MAX + 1];
    char display[PATH_MAX];
    char err[512];
    if (open_sandbox_parent_nofollow(sb, call->cwd, call->path, 1,
                                     &dirfd, leaf, display, err, sizeof(err)) != 0) {
        return json_error_fmt("%s", err);
    }

    mode_t mode = 0644;
    struct stat st;
    if (fstatat(dirfd, leaf, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(st.st_mode)) {
        mode = st.st_mode & 0777;
    }

    if (atomic_write_at(dirfd, leaf, call->content, clen, mode, err, sizeof(err)) != 0) {
        close(dirfd);
        return json_error_fmt("write: %s", err);
    }
    close(dirfd);

    size_t lines = 0;
    for (size_t i = 0; i < clen; i++) if (call->content[i] == '\n') lines++;
    if (clen > 0 && call->content[clen - 1] != '\n') lines++;

    char summary[PATH_MAX + 224];
    int sn = snprintf(summary, sizeof(summary),
                      "Successfully wrote %zu bytes (%zu line%s) to %s. "
                      "[File saved; do not re-write or re-answer if you already replied to the user above.]",
                      clen, lines, lines == 1 ? "" : "s", display);
    size_t slen = sn <= 0 ? 0u : ((size_t) sn >= sizeof(summary) ? sizeof(summary) - 1u : (size_t) sn);
    return json_plain_text_n(summary, slen);
}

/* ============================================================================
 * 6. `edit` Tool Implementation (with PiClaw-style Line-Numbered +/- Diff)
 * ============================================================================ */
typedef struct {
    size_t      orig_idx;
    size_t      start;
    size_t      end;
    const char *new_text;
    size_t      new_len;
} matched_edit;

static int cmp_matched_edit(const void *a, const void *b) {
    const matched_edit *ea = (const matched_edit *) a;
    const matched_edit *eb = (const matched_edit *) b;
    return (ea->start > eb->start) - (ea->start < eb->start);
}

static int read_all_at(int dirfd, const char *leaf, char **out_buf, size_t *out_len,
                       mode_t *out_mode, char *err_buf, size_t err_cap) {
    int fd = openat(dirfd, leaf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        snprintf(err_buf, err_cap, "cannot open '%s': %s", leaf, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        snprintf(err_buf, err_cap, "'%s' is not a regular file", leaf);
        return -1;
    }
    if ((uint64_t) st.st_size > AGENT_EDIT_MAX_FILE_BYTES) {
        close(fd);
        snprintf(err_buf, err_cap, "file '%s' exceeds 8 MiB edit limit", leaf);
        return -1;
    }
    size_t sz = (size_t) st.st_size;
    char *buf = malloc(sz + 1u);
    if (!buf) {
        close(fd);
        snprintf(err_buf, err_cap, "out of memory");
        return -1;
    }
    size_t got = 0;
    while (got < sz) {
        ssize_t r = read(fd, buf + got, sz - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            free(buf);
            close(fd);
            snprintf(err_buf, err_cap, "read failed: %s", strerror(e));
            return -1;
        }
        if (r == 0) break;
        got += (size_t) r;
    }
    buf[got] = '\0';
    close(fd);
    *out_buf = buf;
    *out_len = got;
    *out_mode = st.st_mode & 0777;
    return 0;
}

static size_t find_exact_matches(const char *hay, size_t hay_len,
                                 const char *needle, size_t needle_len,
                                 size_t *first_pos) {
    if (needle_len == 0 || needle_len > hay_len) return 0;
    size_t count = 0;
    for (size_t i = 0; i + needle_len <= hay_len; i++) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, needle_len) == 0) {
            if (count == 0) *first_pos = i;
            count++;
            /* Count non-overlapping occurrences to match standard edit semantics */
            i += needle_len - 1u;
        }
    }
    return count;
}

/* Split buffer `[0..len)` into line spans (excluding `\n` and optional `\r`). */
typedef struct {
    const char **starts;
    size_t      *lens;
    size_t       count;
} line_table;

static int split_lines(const char *buf, size_t len, line_table *lt) {
    memset(lt, 0, sizeof(*lt));
    size_t cap = 64u;
    for (size_t i = 0; i < len; i++) if (buf[i] == '\n') cap++;
    lt->starts = malloc(cap * sizeof(*lt->starts));
    lt->lens   = malloc(cap * sizeof(*lt->lens));
    if (!lt->starts || !lt->lens) {
        free(lt->starts);
        free(lt->lens);
        memset(lt, 0, sizeof(*lt));
        return -1;
    }
    if (len == 0) return 0;
    size_t p = 0;
    while (p < len) {
        const char *nl = memchr(buf + p, '\n', len - p);
        size_t end = nl ? (size_t)(nl - buf) : len;
        size_t slen = end - p;
        if (slen > 0 && buf[p + slen - 1u] == '\r') slen--;
        lt->starts[lt->count] = buf + p;
        lt->lens[lt->count]   = slen;
        lt->count++;
        if (!nl) break;
        p = end + 1u;
    }
    return 0;
}

static void free_line_table(line_table *lt) {
    free(lt->starts);
    free(lt->lens);
    memset(lt, 0, sizeof(*lt));
}

/* Map byte offset in `buf` to 0-based line index in `lt`. */
static size_t byte_to_line_idx(const char *buf, const line_table *lt, size_t byte_off) {
    if (lt->count == 0) return 0;
    size_t lo = 0, hi = lt->count - 1u;
    const char *target = buf + byte_off;
    while (lo < hi) {
        size_t mid = lo + (hi - lo + 1u) / 2u;
        if (lt->starts[mid] <= target) lo = mid;
        else hi = mid - 1u;
    }
    return lo;
}

static void format_edit_diff_summary(sbuf *out, const char *display_path,
                                     const char *orig_buf, size_t orig_len,
                                     const char *new_buf, size_t new_len,
                                     const matched_edit *medits, size_t n_edits) {
    line_table olt, nlt;
    if (split_lines(orig_buf, orig_len, &olt) != 0 ||
        split_lines(new_buf,  new_len,  &nlt) != 0) {
        free_line_table(&olt);
        free_line_table(&nlt);
        sb_printf(out, "Successfully replaced %zu block(s) in %s.", n_edits, display_path);
        return;
    }

    /* Compute per-edit old & new line spans and total +/- line counts. */
    typedef struct {
        size_t old_l0, old_l1; /* [old_l0, old_l1] inclusive, or old_l1 < old_l0 if empty */
        size_t new_l0, new_l1;
    } edit_lspan;

    edit_lspan *spans = calloc(n_edits, sizeof(*spans));
    if (!spans) {
        free_line_table(&olt);
        free_line_table(&nlt);
        sb_printf(out, "Successfully replaced %zu block(s) in %s.", n_edits, display_path);
        return;
    }

    size_t total_added = 0, total_removed = 0;
    ssize_t byte_delta = 0;
    for (size_t i = 0; i < n_edits; i++) {
        size_t o_start = medits[i].start;
        size_t o_end   = medits[i].end > o_start ? (medits[i].end - 1u) : o_start;
        size_t n_start = (size_t)((ssize_t) o_start + byte_delta);
        size_t n_end_excl = n_start + medits[i].new_len;

        spans[i].old_l0 = olt.count ? byte_to_line_idx(orig_buf, &olt, o_start) : 0u;
        spans[i].old_l1 = olt.count ? byte_to_line_idx(orig_buf, &olt, o_end)   : 0u;
        total_removed += olt.count ? (spans[i].old_l1 - spans[i].old_l0 + 1u) : 0u;

        if (medits[i].new_len == 0 || nlt.count == 0) {
            spans[i].new_l0 = 1u;
            spans[i].new_l1 = 0u; /* empty */
        } else {
            size_t n_last = (n_end_excl > n_start && new_buf[n_end_excl - 1u] == '\n' && n_end_excl - 1u > n_start)
                          ? (n_end_excl - 2u) : (n_end_excl - 1u);
            spans[i].new_l0 = byte_to_line_idx(new_buf, &nlt, n_start);
            spans[i].new_l1 = byte_to_line_idx(new_buf, &nlt, n_last);
            total_added += (spans[i].new_l1 - spans[i].new_l0 + 1u);
        }
        byte_delta += (ssize_t) medits[i].new_len - (ssize_t)(medits[i].end - medits[i].start);
    }

    sb_printf(out, "Successfully replaced %zu block(s) in %s (+%zu -%zu lines).\n",
              n_edits, display_path, total_added, total_removed);

    size_t diff_lines_emitted = 0;
    size_t prev_ctx_end = 0;
    int    have_prev = 0;

    for (size_t i = 0; i < n_edits && diff_lines_emitted < AGENT_DIFF_MAX_OUT_LINES; i++) {
        size_t ctx_before = spans[i].old_l0 > AGENT_DIFF_CONTEXT_LINES
                          ? (spans[i].old_l0 - AGENT_DIFF_CONTEXT_LINES) : 0u;
        if (have_prev && ctx_before > prev_ctx_end + 1u) {
            sb_append(out, "      ...\n");
            diff_lines_emitted++;
        } else if (!have_prev && ctx_before > 0u) {
            sb_append(out, "      ...\n");
            diff_lines_emitted++;
        }
        if (have_prev && ctx_before <= prev_ctx_end) {
            ctx_before = prev_ctx_end + 1u;
        }

        for (size_t l = ctx_before; l < spans[i].old_l0 && l < olt.count &&
             diff_lines_emitted < AGENT_DIFF_MAX_OUT_LINES; l++) {
            sb_printf(out, "  %4zu ", l + 1u);
            sb_append_n(out, olt.starts[l], olt.lens[l]);
            sb_append_n(out, "\n", 1);
            diff_lines_emitted++;
        }
        for (size_t l = spans[i].old_l0; olt.count && l <= spans[i].old_l1 && l < olt.count &&
             diff_lines_emitted < AGENT_DIFF_MAX_OUT_LINES; l++) {
            sb_printf(out, "- %4zu ", l + 1u);
            sb_append_n(out, olt.starts[l], olt.lens[l]);
            sb_append_n(out, "\n", 1);
            diff_lines_emitted++;
        }
        if (spans[i].new_l1 >= spans[i].new_l0) {
            for (size_t l = spans[i].new_l0; l <= spans[i].new_l1 && l < nlt.count &&
                 diff_lines_emitted < AGENT_DIFF_MAX_OUT_LINES; l++) {
                sb_printf(out, "+ %4zu ", l + 1u);
                sb_append_n(out, nlt.starts[l], nlt.lens[l]);
                sb_append_n(out, "\n", 1);
                diff_lines_emitted++;
            }
        }

        size_t next_edit_old_l0 = (i + 1u < n_edits) ? spans[i + 1u].old_l0 : olt.count;
        size_t ctx_after_end = spans[i].old_l1 + AGENT_DIFF_CONTEXT_LINES;
        if (ctx_after_end >= olt.count) ctx_after_end = olt.count ? (olt.count - 1u) : 0u;
        if (i + 1u < n_edits && ctx_after_end >= next_edit_old_l0) {
            ctx_after_end = next_edit_old_l0 > 0u ? (next_edit_old_l0 - 1u) : 0u;
        }
        for (size_t l = spans[i].old_l1 + 1u; olt.count && l <= ctx_after_end && l < olt.count &&
             diff_lines_emitted < AGENT_DIFF_MAX_OUT_LINES; l++) {
            sb_printf(out, "  %4zu ", l + 1u);
            sb_append_n(out, olt.starts[l], olt.lens[l]);
            sb_append_n(out, "\n", 1);
            diff_lines_emitted++;
        }
        prev_ctx_end = ctx_after_end;
        have_prev = 1;
    }

    if (diff_lines_emitted >= AGENT_DIFF_MAX_OUT_LINES) {
        sb_append(out, "[Diff excerpt limited.]");
    } else if (have_prev && olt.count > 0 && prev_ctx_end + 1u < olt.count) {
        sb_append(out, "      ...");
    }

    free(spans);
    free_line_table(&olt);
    free_line_table(&nlt);
}

char *qwen4_agent_exec_edit(const qwen4_agent_sandbox *sb, const char *cwd_opt,
                            const char *path, const qwen4_agent_edit_op *edits, size_t n_edits) {
    if (!sb || !path || !path[0]) {
        return json_error_fmt("edit: missing required 'path' parameter");
    }
    if (!edits || n_edits == 0) {
        return json_error_fmt("edit: 'edits' must be a non-empty array of {oldText, newText}");
    }

    int dirfd = -1;
    char leaf[NAME_MAX + 1];
    char display[PATH_MAX];
    char err[512];
    if (open_sandbox_parent_nofollow(sb, cwd_opt, path, 0,
                                     &dirfd, leaf, display, err, sizeof(err)) != 0) {
        return json_error_fmt("%s", err);
    }

    char *orig = NULL;
    size_t orig_len = 0;
    mode_t mode = 0644;
    if (read_all_at(dirfd, leaf, &orig, &orig_len, &mode, err, sizeof(err)) != 0) {
        close(dirfd);
        return json_error_fmt("edit: %s", err);
    }

    matched_edit *medits = calloc(n_edits, sizeof(*medits));
    if (!medits) {
        free(orig);
        close(dirfd);
        return json_error_fmt("edit: out of memory");
    }

    for (size_t i = 0; i < n_edits; i++) {
        if (!edits[i].old_text || edits[i].old_text[0] == '\0') {
            free(medits);
            free(orig);
            close(dirfd);
            return json_error_fmt("edit: edits[%zu].oldText must not be empty", i);
        }
        const char *nt = edits[i].new_text ? edits[i].new_text : "";
        size_t olen = strlen(edits[i].old_text);
        size_t first_pos = 0;
        size_t hits = find_exact_matches(orig, orig_len, edits[i].old_text, olen, &first_pos);
        if (hits == 0) {
            /* Provide a compact line-numbered excerpt around the closest matching line (or tail)
             * of `orig` so the model can immediately quote exact text instead of blind-retrying! */
            sbuf hint;
            sb_init(&hint);
            sb_printf(&hint,
                      "edit: could not find exact match for edits[%zu].oldText in %s. "
                      "Do not retry the same oldText; use exact text from the current file excerpt below (or call read/write):\n",
                      i, display);
            line_table lt = {0};
            if (orig_len > 0 && split_lines(orig, orig_len, &lt) == 0 && lt.count > 0) {
                /* Pick anchor line: probe first non-whitespace 16-char substring of `oldText`, else file tail */
                const char *probe = edits[i].old_text;
                while (*probe == ' ' || *probe == '\t' || *probe == '\r' || *probe == '\n') probe++;
                size_t plen = 0;
                while (probe[plen] && probe[plen] != '\r' && probe[plen] != '\n' && plen < 24u) plen++;
                while (plen > 0 && (probe[plen - 1u] == ' ' || probe[plen - 1u] == '\t')) plen--;
                size_t center = lt.count - 1u;
                if (plen >= 4u) {
                    for (size_t l = 0; l < lt.count; l++) {
                        if (lt.lens[l] >= plen) {
                            for (size_t c = 0; c + plen <= lt.lens[l]; c++) {
                                if (memcmp(lt.starts[l] + c, probe, plen) == 0) {
                                    center = l;
                                    l = lt.count;
                                    break;
                                }
                            }
                        }
                    }
                }
                size_t l0 = (lt.count <= 32u) ? 0u : (center > 16u ? center - 16u : 0u);
                size_t l1 = l0 + 32u;
                if (l1 > lt.count) l1 = lt.count;
                size_t emitted_bytes = 0;
                for (size_t l = l0; l < l1 && emitted_bytes < 1600u; l++) {
                    size_t slen = lt.lens[l] > 160u ? 160u : lt.lens[l];
                    sb_printf(&hint, "%4zu | ", l + 1u);
                    sb_append_n(&hint, lt.starts[l], slen);
                    if (lt.lens[l] > slen) sb_append(&hint, "...");
                    sb_append_n(&hint, "\n", 1);
                    emitted_bytes += slen + 8u;
                }
            }
            free_line_table(&lt);
            free(medits);
            free(orig);
            close(dirfd);
            char *res_json = json_error_fmt("%s", hint.data ? hint.data : "edit: oldText not found");
            sb_free(&hint);
            return res_json;
        }
        if (hits > 1) {
            free(medits);
            free(orig);
            close(dirfd);
            return json_error_fmt("edit: found %zu occurrences of edits[%zu].oldText in %s; oldText must be unique",
                                  hits, i, display);
        }
        medits[i].orig_idx = i;
        medits[i].start    = first_pos;
        medits[i].end      = first_pos + olen;
        medits[i].new_text = nt;
        medits[i].new_len  = strlen(nt);
    }

    qsort(medits, n_edits, sizeof(*medits), cmp_matched_edit);
    for (size_t i = 1; i < n_edits; i++) {
        if (medits[i - 1u].end > medits[i].start) {
            size_t a = medits[i - 1u].orig_idx;
            size_t b = medits[i].orig_idx;
            free(medits);
            free(orig);
            close(dirfd);
            return json_error_fmt("edit: edits[%zu] and edits[%zu] overlap in %s; merge nearby changes into one edit",
                                  a, b, display);
        }
    }

    sbuf updated;
    sb_init(&updated);
    size_t cursor = 0;
    for (size_t i = 0; i < n_edits; i++) {
        sb_append_n(&updated, orig + cursor, medits[i].start - cursor);
        sb_append_n(&updated, medits[i].new_text, medits[i].new_len);
        cursor = medits[i].end;
    }
    sb_append_n(&updated, orig + cursor, orig_len - cursor);

    if (updated.oom || updated.len > AGENT_WRITE_MAX_BYTES) {
        sb_free(&updated);
        free(medits);
        free(orig);
        close(dirfd);
        return json_error_fmt("edit: updated file exceeds 8 MiB limit or out of memory");
    }

    const char *new_data = updated.data ? updated.data : "";
    if (updated.len == orig_len && memcmp(new_data, orig, orig_len) == 0) {
        sb_free(&updated);
        free(medits);
        free(orig);
        close(dirfd);
        return json_error_fmt("edit: replacement produced identical content in %s", display);
    }

    if (atomic_write_at(dirfd, leaf, new_data, updated.len, mode, err, sizeof(err)) != 0) {
        sb_free(&updated);
        free(medits);
        free(orig);
        close(dirfd);
        return json_error_fmt("edit: %s", err);
    }
    close(dirfd);

    sbuf diff;
    sb_init(&diff);
    format_edit_diff_summary(&diff, display, orig, orig_len, new_data, updated.len, medits, n_edits);

    sb_free(&updated);
    free(medits);
    free(orig);

    sb_append(&diff, "\n[Edit saved; do not repeat this edit or re-write your reply if you already answered above.]");
    if (diff.oom) {
        sb_free(&diff);
        return json_error_fmt("edit: out of memory formatting diff");
    }
    char *resp = json_plain_text_n(diff.data ? diff.data : "", diff.len);
    sb_free(&diff);
    return resp;
}

/* ============================================================================
 * 7. `bash` Tool Implementation (Landlock Write-Sandboxed Process Group)
 * ============================================================================ */
static int64_t monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000LL);
}

char *qwen4_agent_exec_bash(const qwen4_agent_sandbox *sb, const qwen4_agent_call *call,
                            qwen4_agent_stream_cb stream_cb, qwen4_agent_stop_cb stop_cb, void *cb_user,
                            char **out_err_msg) {
    if (out_err_msg) *out_err_msg = NULL;
    if (!sb || !call || !call->command || !call->command[0]) {
        if (out_err_msg) *out_err_msg = strdup("bash: missing required 'command' parameter");
        return json_error_fmt("bash: missing required 'command' parameter");
    }

    if (sb->landlock_abi < 3) {
        const char *why = "bash requires Landlock ABI 3 or later";
        if (out_err_msg) *out_err_msg = strdup(why);
        return json_error_fmt("%s", why);
    }
    int timeout_s = call->timeout_sec > 0 ? call->timeout_sec : AGENT_BASH_DEFAULT_SEC;
    if (timeout_s > AGENT_BASH_MAX_SEC) timeout_s = AGENT_BASH_MAX_SEC;

    char run_cwd[PATH_MAX];
    resolve_base_cwd(sb, call->cwd, run_cwd);

    int pipefd[2];
#if defined(__linux__)
    if (pipe2(pipefd, O_CLOEXEC) != 0) {
#else
    if (pipe(pipefd) != 0) {
#endif
        if (out_err_msg) *out_err_msg = strdup("bash: pipe() failed");
        return json_error_fmt("bash: pipe() failed: %s", strerror(errno));
    }
#if !defined(__linux__)
    (void) fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
    (void) fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);
#endif

    pid_t pid = fork();
    if (pid < 0) {
        int e = errno;
        close(pipefd[0]);
        close(pipefd[1]);
        if (out_err_msg) *out_err_msg = strdup("bash: fork() failed");
        return json_error_fmt("bash: fork() failed: %s", strerror(e));
    }

    if (pid == 0) {
        /* Child: isolate process group, reset inherited signal dispositions, redirect stdio,
         * enforce Landlock write sandbox, exec bash */
        (void) setpgid(0, 0);
        signal(SIGPIPE, SIG_DFL);
        signal(SIGINT,  SIG_DFL);
        signal(SIGTERM, SIG_DFL);
        close(pipefd[0]);

        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            (void) dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) close(devnull);
        }
        (void) dup2(pipefd[1], STDOUT_FILENO);
        (void) dup2(pipefd[1], STDERR_FILENO);
        if (pipefd[1] > STDERR_FILENO) close(pipefd[1]);

        if (chdir(run_cwd) != 0) _exit(126);
        setenv("TMPDIR", sb->tmp_dir, 1);
        setenv("TMP",    sb->tmp_dir, 1);
        setenv("TEMP",   sb->tmp_dir, 1);
        setenv("QWEN4_SANDBOX_ROOT", sb->root, 1);

        if (apply_landlock_write_sandbox(sb) != 0) {
            const char *msg = "bash: failed to apply Landlock filesystem write sandbox\n";
            ssize_t wr = write(STDERR_FILENO, msg, strlen(msg));
            (void) wr;
            _exit(126);
        }

        char *const args_bash[] = { (char *) "bash", (char *) "-c", (char *) call->command, NULL };
        execvp("bash", args_bash);
        char *const args_sh[] = { (char *) "sh", (char *) "-c", (char *) call->command, NULL };
        execvp("sh", args_sh);
        _exit(127);
    }

    /* Parent */
    (void) setpgid(pid, pid);
    close(pipefd[1]);
    int fl = fcntl(pipefd[0], F_GETFL, 0);
    if (fl >= 0) (void) fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK);

    sbuf out;
    sb_init(&out);
    size_t line_count = 0;
    int truncated = 0;
    int timed_out = 0;
    int aborted   = 0;
    const int64_t deadline_ms = monotonic_ms() + (int64_t) timeout_s * 1000LL;

    for (;;) {
        int64_t now = monotonic_ms();
        if (now >= deadline_ms) {
            timed_out = 1;
            break;
        }
        if (stop_cb && stop_cb(cb_user)) {
            aborted = 1;
            break;
        }
        int wait_ms = (int)(deadline_ms - now);
        if (wait_ms > 100) wait_ms = 100;

        struct pollfd pfd = { .fd = pipefd[0], .events = POLLIN | POLLHUP, .revents = 0 };
        int prc = poll(&pfd, 1, wait_ms);
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (prc == 0) continue;

        char buf[4096];
        ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n > 0) {
            if (!truncated) {
                size_t keep = (size_t) n;
                if (out.len + keep > AGENT_BASH_MAX_BYTES) {
                    keep = AGENT_BASH_MAX_BYTES - out.len;
                    truncated = 1;
                }
                for (size_t i = 0; i < keep; i++) {
                    if (buf[i] == '\n' && ++line_count >= AGENT_BASH_MAX_LINES) {
                        keep = i + 1u;
                        truncated = 1;
                        break;
                    }
                }
                if (keep > 0) {
                    sb_append_n(&out, buf, keep);
                    if (stream_cb && stream_cb(buf, keep, cb_user) != 0) {
                        aborted = 1;
                        break;
                    }
                }
            }
        } else if (n == 0) {
            break;
        } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            break;
        }
    }

    close(pipefd[0]);
    /* EOF only means that stdout/stderr closed. A silent command can still
     * be running. Keep the same deadline and cancellation checks until exit. */
    int status = 0;
    while (!timed_out && !aborted) {
        pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == pid) break;
        if (done < 0 && errno != EINTR) {
            sb_free(&out);
            if (out_err_msg) *out_err_msg = strdup("bash: waitpid failed");
            return json_error_fmt("bash: waitpid failed");
        }
        int64_t left = deadline_ms - monotonic_ms();
        if (left <= 0) timed_out = 1;
        else if (stop_cb && stop_cb(cb_user)) aborted = 1;
        else (void) poll(NULL, 0, left < 10 ? (int) left : 10);
    }
    if (timed_out || aborted) {
        (void) kill(-pid, SIGKILL);
        (void) kill(pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    } else {
        /* Reap any backgrounded grandchildren remaining in the isolated process group. */
        (void) kill(-pid, SIGKILL);
    }

    if (truncated) {
        const char *tmsg = "\n[Output truncated at 2000 lines / 50 KB]";
        sb_append(&out, tmsg);
        if (stream_cb && !aborted) (void) stream_cb(tmsg, strlen(tmsg), cb_user);
    }
    if (timed_out) {
        char tbuf[96];
        int tn = snprintf(tbuf, sizeof(tbuf), "\n\nCommand timed out after %ds", timeout_s);
        if (tn > 0) {
            size_t tlen = (size_t) tn >= sizeof(tbuf) ? sizeof(tbuf) - 1u : (size_t) tn;
            sb_append_n(&out, tbuf, tlen);
            if (stream_cb && !aborted) (void) stream_cb(tbuf, tlen, cb_user);
        }
    } else if (!aborted) {
        int code = WIFEXITED(status) ? WEXITSTATUS(status)
                 : (WIFSIGNALED(status) ? (128 + WTERMSIG(status)) : -1);
        if (code != 0) {
            char ebuf[96];
            int en = snprintf(ebuf, sizeof(ebuf), "\n\nCommand exited with code %d", code);
            if (en > 0) {
                size_t elen = (size_t) en >= sizeof(ebuf) ? sizeof(ebuf) - 1u : (size_t) en;
                sb_append_n(&out, ebuf, elen);
                if (stream_cb) (void) stream_cb(ebuf, elen, cb_user);
            }
        }
    }

    if (out.oom) {
        sb_free(&out);
        if (out_err_msg) *out_err_msg = strdup("bash: out of memory");
        return json_error_fmt("bash: out of memory");
    }
    char *resp = json_plain_text_n(out.data ? out.data : "", out.len);
    sb_free(&out);
    return resp;
}
