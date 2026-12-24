#ifndef QWEN4_AGENT_TOOLS_H
#define QWEN4_AGENT_TOOLS_H

#include <limits.h>
#include <stddef.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

typedef struct {
    char   root[PATH_MAX];      /* Canonical realpath of writable sandbox directory */
    char   tmp_dir[PATH_MAX];   /* <root>/.tmp for bash here-docs & tempfiles */
    size_t root_len;
    int    landlock_abi;        /* >0 when Linux Landlock LSM is active, 0 if unsupported */
    int    require_landlock;    /* 1: fail bash tool if Landlock is unavailable */
} qwen4_agent_sandbox;

/* Stream callback for `POST /tools` with `"stream": true` (returns 0 to continue, nonzero on client disconnect). */
typedef int (*qwen4_agent_stream_cb)(const char *chunk, size_t len, void *user);
typedef int (*qwen4_agent_stop_cb)(void *user);

typedef struct {
    const char *path;
    const char *content;
    const char *command;
    int         timeout_sec;    /* <= 0 -> default 30s */
    int         offset;         /* 1-based start line for read (<= 0 -> 1) */
    int         limit;          /* max lines for read (<= 0 -> 2000) */
    const char *resp_type;      /* optional "base64" from x-resp-type header */
    const char *cwd;            /* optional x-tool-cwd header */
} qwen4_agent_call;

typedef struct {
    const char *old_text;
    const char *new_text;
} qwen4_agent_edit_op;

/* Initialize and validate canonical write-sandbox directory (`requested_dir` may be NULL for default). */
int qwen4_agent_sandbox_init(qwen4_agent_sandbox *sb, const char *requested_dir);

/* Build the `GET /tools` JSON array string (`malloc`'d, caller frees) advertising bash, read, write, edit. */
char *qwen4_agent_tools_list_json(void);

/* Execute individual tools, returning a `malloc`'d JSON response body (`{"plain_text_response":...}` or `{"error":...}`). */
char *qwen4_agent_exec_read(const qwen4_agent_sandbox *sb, const qwen4_agent_call *call);
char *qwen4_agent_exec_write(const qwen4_agent_sandbox *sb, const qwen4_agent_call *call);
char *qwen4_agent_exec_edit(const qwen4_agent_sandbox *sb, const char *cwd_opt,
                            const char *path, const qwen4_agent_edit_op *edits, size_t n_edits);
char *qwen4_agent_exec_bash(const qwen4_agent_sandbox *sb, const qwen4_agent_call *call,
                            qwen4_agent_stream_cb stream_cb, qwen4_agent_stop_cb stop_cb, void *cb_user,
                            char **out_err_msg);

/* Returns 1 if `tool_name` supports SSE streaming (`bash` / `exec_shell_command`), 0 otherwise. */
int qwen4_agent_tool_supports_stream(const char *tool_name);

/* Returns 1 if `tool_name` is a known built-in tool (`bash`, `read`, `write`, `edit` or UI aliases). */
int qwen4_agent_tool_is_known(const char *tool_name);

#endif /* QWEN4_AGENT_TOOLS_H */
