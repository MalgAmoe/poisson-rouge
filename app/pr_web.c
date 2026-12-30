#define _DARWIN_C_SOURCE 1

#include "pr_web.h"
#include "pr_tools.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define PR_WEB_DEFAULT_PORT 9333
#define PR_WEB_CDP_TIMEOUT_MS 18000

struct PrWeb {
    int            port;
    char           profile_dir[512];
    bool           session_allowed;
    int            next_id;
    PrWebApproveFn approve;
    void          *approve_ud;
    PrWebCancelFn  is_cancelled;
    void          *cancel_ud;
};

static void web_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static bool web_cancelled(const PrWeb *w) {
    return w && w->is_cancelled && w->is_cancelled(w->cancel_ud);
}

static double web_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int tcp_connect_local(int port, int timeout_ms) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    int rc = connect(fd, (struct sockaddr *)&addr, sizeof(addr));
    if (rc != 0 && errno != EINPROGRESS) {
        close(fd);
        return -1;
    }
    if (rc != 0) {
        struct pollfd pfd = { .fd = fd, .events = POLLOUT };
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr <= 0) { close(fd); return -1; }
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 || so_err != 0) {
            close(fd);
            return -1;
        }
    }
    fcntl(fd, F_SETFL, fl); /* blocking mode for simplicity + poll() before reads */
    return fd;
}

static bool write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, p + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        sent += (size_t)n;
    }
    return true;
}

static bool read_exact_poll(const PrWeb *w, int fd, void *buf, size_t len, double deadline_ms) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        if (web_cancelled(w)) return false;
        double rem = deadline_ms - web_now_ms();
        if (rem <= 0.0) return false;
        int wait = (rem > 100.0) ? 100 : (int)rem;
        struct pollfd pfd = { .fd = fd, .events = POLLIN };
        int pr = poll(&pfd, 1, wait);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) continue;
        ssize_t n = read(fd, p + got, len - got);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        got += (size_t)n;
    }
    return true;
}

static char *http_local_request(const PrWeb *w, const char *method, const char *path,
                                char *err, size_t err_cap) {
    int fd = tcp_connect_local(w->port, 2000);
    if (fd < 0) {
        web_err(err, err_cap, "cannot connect to local Chrome CDP on port %d", w->port);
        return NULL;
    }

    PrBuf req = {0};
    pr_buf_printf(&req, "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                  method, path, w->port);
    bool ok = write_all(fd, req.data, req.len);
    pr_buf_free(&req);
    if (!ok) {
        close(fd);
        web_err(err, err_cap, "HTTP write failed");
        return NULL;
    }

    PrBuf resp = {0};
    double deadline = web_now_ms() + 5000.0;
    char tmp[4096];
    for (;;) {
        if (web_cancelled(w)) { close(fd); pr_buf_free(&resp); web_err(err, err_cap, "cancelled"); return NULL; }
        double rem = deadline - web_now_ms();
        if (rem <= 0.0) break;
        struct pollfd pfd = { .fd = fd, .events = POLLIN };
        int pr = poll(&pfd, 1, 100);
        if (pr < 0 && errno != EINTR) break;
        if (pr == 0) continue;
        ssize_t n = read(fd, tmp, sizeof(tmp));
        if (n <= 0) break;
        pr_buf_append(&resp, tmp, (size_t)n);
        if (resp.len > 512 * 1024) break;
    }
    close(fd);

    if (!resp.data) {
        web_err(err, err_cap, "empty HTTP response");
        return NULL;
    }
    char *sep = strstr(resp.data, "\r\n\r\n");
    if (!sep) {
        pr_buf_free(&resp);
        web_err(err, err_cap, "malformed HTTP response");
        return NULL;
    }
    char *body = strdup(sep + 4);
    pr_buf_free(&resp);
    return body;
}

static void url_encode(const char *s, PrBuf *out) {
    static const char HEX[] = "0123456789ABCDEF";
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            pr_buf_append(out, (const char *)&c, 1);
        } else {
            char esc[3] = { '%', HEX[c >> 4], HEX[c & 0x0Fu] };
            pr_buf_append(out, esc, 3);
        }
    }
}

/* ---------- Isolated Chrome Discovery & Launch ---------- */

static const char *find_chrome_binary(void) {
    const char *env = getenv("PR_CHROME_BIN");
    if (env && env[0] && access(env, X_OK) == 0) return env;
    static const char *CANDS[] = {
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Arc.app/Contents/MacOS/Arc",
    };
    for (size_t i = 0; i < sizeof(CANDS) / sizeof(CANDS[0]); i++) {
        if (access(CANDS[i], X_OK) == 0) return CANDS[i];
    }
    return NULL;
}

static bool ensure_browser(PrWeb *w, char *err, size_t err_cap) {
    char ping_err[128] = {0};
    char *ver = http_local_request(w, "GET", "/json/version", ping_err, sizeof(ping_err));
    if (ver) {
        free(ver);
        return true;
    }

    const char *bin = find_chrome_binary();
    if (!bin) {
        web_err(err, err_cap, "No Chromium/Chrome browser found in /Applications (set PR_CHROME_BIN to override)");
        return false;
    }

    (void)mkdir(w->profile_dir, 0700);

    char port_arg[64], prof_arg[600];
    snprintf(port_arg, sizeof(port_arg), "--remote-debugging-port=%d", w->port);
    snprintf(prof_arg, sizeof(prof_arg), "--user-data-dir=%s", w->profile_dir);

    /* Double-fork so Chromium is reparented to init/launchd and never becomes a zombie */
    pid_t pid = fork();
    if (pid == 0) {
        setsid();
        pid_t grand = fork();
        if (grand > 0) _exit(0);
        if (grand < 0) _exit(127);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            close(dn);
        }
        execl(bin, bin,
              port_arg,
              prof_arg,
              "--no-first-run",
              "--no-default-browser-check",
              "--disable-background-networking",
              "--window-size=1280,900",
              "about:blank",
              (char *)NULL);
        _exit(127);
    }
    if (pid < 0) {
        web_err(err, err_cap, "failed to fork browser process");
        return false;
    }
    (void)waitpid(pid, NULL, 0);

    /* Wait up to 8 seconds for CDP HTTP endpoint to respond */
    double deadline = web_now_ms() + 8000.0;
    while (web_now_ms() < deadline) {
        if (web_cancelled(w)) {
            web_err(err, err_cap, "cancelled");
            return false;
        }
        ver = http_local_request(w, "GET", "/json/version", ping_err, sizeof(ping_err));
        if (ver) {
            free(ver);
            return true;
        }
        usleep(120000);
    }
    web_err(err, err_cap, "timed out waiting for Chrome CDP on port %d", w->port);
    return false;
}

/* ---------- Minimal RFC 6455 WebSocket Client over 127.0.0.1 ---------- */

static int ws_connect_path(const PrWeb *w, const char *ws_path, char *err, size_t err_cap) {
    int fd = tcp_connect_local(w->port, 3000);
    if (fd < 0) {
        web_err(err, err_cap, "WebSocket TCP connect failed");
        return -1;
    }

    PrBuf req = {0};
    pr_buf_printf(&req,
                  "GET %s HTTP/1.1\r\n"
                  "Host: 127.0.0.1:%d\r\n"
                  "Upgrade: websocket\r\n"
                  "Connection: Upgrade\r\n"
                  "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                  "Sec-WebSocket-Version: 13\r\n\r\n",
                  ws_path, w->port);
    bool ok = write_all(fd, req.data, req.len);
    pr_buf_free(&req);
    if (!ok) {
        close(fd);
        web_err(err, err_cap, "WebSocket handshake write failed");
        return -1;
    }

    /* Read until \r\n\r\n */
    char hdr[4096];
    hdr[0] = '\0';
    size_t hlen = 0;
    double deadline = web_now_ms() + 4000.0;
    while (hlen + 1 < sizeof(hdr)) {
        char c = 0;
        if (!read_exact_poll(w, fd, &c, 1, deadline)) {
            close(fd);
            web_err(err, err_cap, "WebSocket handshake timeout");
            return -1;
        }
        hdr[hlen++] = c;
        hdr[hlen] = '\0';
        if (hlen >= 4 && strcmp(hdr + hlen - 4, "\r\n\r\n") == 0) break;
    }
    if (!strstr(hdr, " 101 ")) {
        close(fd);
        web_err(err, err_cap, "WebSocket upgrade rejected");
        return -1;
    }
    return fd;
}

static bool ws_send_text(int fd, const char *msg, size_t len) {
    uint8_t hdr[14];
    size_t hlen = 0;
    hdr[hlen++] = 0x81u; /* FIN | text */
    if (len < 126) {
        hdr[hlen++] = (uint8_t)(0x80u | len);
    } else if (len <= 0xFFFFu) {
        hdr[hlen++] = 0x80u | 126u;
        hdr[hlen++] = (uint8_t)((len >> 8) & 0xFFu);
        hdr[hlen++] = (uint8_t)(len & 0xFFu);
    } else {
        hdr[hlen++] = 0x80u | 127u;
        uint64_t l64 = (uint64_t)len;
        for (int i = 7; i >= 0; i--) hdr[hlen++] = (uint8_t)((l64 >> (i * 8)) & 0xFFu);
    }
    uint8_t mask[4] = { 0x37, 0xFA, 0x21, 0x3D };
    memcpy(hdr + hlen, mask, 4);
    hlen += 4;

    if (!write_all(fd, hdr, hlen)) return false;
    uint8_t *masked = malloc(len ? len : 1);
    if (!masked) return false;
    for (size_t i = 0; i < len; i++) masked[i] = (uint8_t)msg[i] ^ mask[i & 3u];
    bool ok = write_all(fd, masked, len);
    free(masked);
    return ok;
}

static bool ws_recv_text(const PrWeb *w, int fd, PrBuf *out, double deadline_ms) {
    pr_buf_clear(out);
    for (;;) {
        uint8_t h2[2];
        if (!read_exact_poll(w, fd, h2, 2, deadline_ms)) return false;
        bool fin = (h2[0] & 0x80u) != 0;
        uint8_t opcode = h2[0] & 0x0Fu;
        bool masked = (h2[1] & 0x80u) != 0;
        uint64_t plen = h2[1] & 0x7Fu;
        if (plen == 126u) {
            uint8_t ext[2];
            if (!read_exact_poll(w, fd, ext, 2, deadline_ms)) return false;
            plen = ((uint64_t)ext[0] << 8) | ext[1];
        } else if (plen == 127u) {
            uint8_t ext[8];
            if (!read_exact_poll(w, fd, ext, 8, deadline_ms)) return false;
            plen = 0;
            for (int i = 0; i < 8; i++) plen = (plen << 8) | ext[i];
        }
        uint8_t mask[4] = {0};
        if (masked && !read_exact_poll(w, fd, mask, 4, deadline_ms)) return false;
        if (plen > 8 * 1024 * 1024) return false;

        char *payload = malloc((size_t)plen + 1);
        if (!payload) return false;
        if (plen > 0 && !read_exact_poll(w, fd, payload, (size_t)plen, deadline_ms)) {
            free(payload);
            return false;
        }
        if (masked) {
            for (size_t i = 0; i < (size_t)plen; i++) payload[i] ^= (char)mask[i & 3u];
        }
        payload[plen] = '\0';

        if (opcode == 0x8u) { /* close */
            free(payload);
            return false;
        }
        if (opcode == 0x9u) { /* ping -> send pong */
            uint8_t pong[6] = { 0x8Au, 0x80u, 0, 0, 0, 0 };
            (void)write_all(fd, pong, 6);
            free(payload);
            continue;
        }
        if (opcode == 0xAu) { /* pong */
            free(payload);
            continue;
        }
        pr_buf_append(out, payload, (size_t)plen);
        free(payload);
        if (fin) return true;
    }
}

static char *cdp_call(PrWeb *w, int ws_fd, const char *method, const char *params_json,
                      char *err, size_t err_cap) {
    int cid = w->next_id++;
    PrBuf cmd = {0};
    pr_buf_printf(&cmd, "{\"id\":%d,\"method\":\"%s\",\"params\":%s}",
                  cid, method, (params_json && params_json[0]) ? params_json : "{}");
    bool sent = ws_send_text(ws_fd, cmd.data, cmd.len);
    pr_buf_free(&cmd);
    if (!sent) {
        web_err(err, err_cap, "CDP send failed (%s)", method);
        return NULL;
    }

    double deadline = web_now_ms() + PR_WEB_CDP_TIMEOUT_MS;
    PrBuf frame = {0};
    for (;;) {
        if (!ws_recv_text(w, ws_fd, &frame, deadline)) {
            pr_buf_free(&frame);
            web_err(err, err_cap, web_cancelled(w) ? "cancelled" : "CDP timeout (%s)", method);
            return NULL;
        }
        int rid = -1;
        if (frame.data && pr_json_get_int(frame.data, "id", &rid) && rid == cid) {
            char *ret = frame.data;
            frame.data = NULL;
            return ret;
        }
    }
}

static char *cdp_eval_str(PrWeb *w, int ws_fd, const char *js, char *err, size_t err_cap) {
    PrBuf params = {0};
    pr_buf_puts(&params, "{\"expression\":");
    pr_buf_json_str(&params, js, strlen(js));
    pr_buf_puts(&params, ",\"returnByValue\":true,\"awaitPromise\":true}");
    char *resp = cdp_call(w, ws_fd, "Runtime.evaluate", params.data, err, err_cap);
    pr_buf_free(&params);
    if (!resp) return NULL;

    /* Extract nested result.result.value string */
    const char *vpos = strstr(resp, "\"value\"");
    if (!vpos) {
        free(resp);
        return strdup("");
    }
    /* Create mini wrapper so pr_json_get_str sees depth 1 */
    PrBuf mini = {0};
    pr_buf_puts(&mini, "{");
    pr_buf_puts(&mini, vpos);
    PrBuf val = {0};
    pr_json_get_str(mini.data, "value", &val);
    pr_buf_free(&mini);
    free(resp);
    char *out = val.data ? val.data : strdup("");
    val.data = NULL;
    return out;
}

/* ---------- Page Extraction JS (inspired by antirez/ds4_web.c) ---------- */

static const char *JS_EXTRACT_SEARCH =
"(() => {"
"const clean=s=>(s||'').replace(/\\s+/g,' ').trim();"
"const esc=s=>clean(s).replace(/\\[|\\]/g,' ');"
"const bad=h=>(/(^|\\.)google\\./.test(h)||/(^|\\.)gstatic\\./.test(h)||/(^|\\.)googleusercontent\\./.test(h));"
"const lines=['# Search Results','',`URL: ${location.href}`,'','## Links'];"
"const seen=new Set();"
"for(const a of document.querySelectorAll('a[href]')){"
"let href=a.href||'';try{const u=new URL(href);if(u.pathname==='/url'&&u.searchParams.get('q'))href=u.searchParams.get('q');}catch{}"
"let u;try{u=new URL(href);}catch{continue;}if(!/^https?:$/.test(u.protocol)||bad(u.hostname))continue;"
"const t=esc(a.innerText||a.textContent);if(t.length<3||seen.has(u.href))continue;seen.add(u.href);"
"lines.push(`- [${t.slice(0,180)}](${u.href})`);if(seen.size>=20)break;}"
"lines.push('','## Snippet',clean(document.body?document.body.innerText:'').slice(0,1800));"
"return lines.join('\\n');"
"})()";

static const char *JS_EXTRACT_PAGE =
"(() => {"
"const clean=s=>(s||'').replace(/\\s+/g,' ').trim();"
"const lines=[`# ${clean(document.title)||location.href}`,'',`URL: ${location.href}`,'','## Content'];"
"const blocks=[...(document.body?document.body.querySelectorAll('h1,h2,h3,h4,p,li,pre,blockquote,td,th'):[])];"
"const seen=new Set();let tot=0;"
"for(const el of blocks){const r=el.getBoundingClientRect();if(r.width<=0||r.height<=0)continue;"
"const tag=el.tagName;let s=clean(el.innerText||el.textContent);"
"if(!s||seen.has(s))continue;seen.add(s);"
"if(/^H[1-4]$/.test(tag))s='#'.repeat(Number(tag[1]))+' '+s;"
"else if(tag==='LI')s='- '+s;"
"else if(tag==='PRE')s='```\\n'+(el.innerText||'').trimEnd()+'\\n```';"
"else if(tag==='BLOCKQUOTE')s='> '+s;"
"lines.push('',s);tot+=s.length;if(tot>24000)break;}"
"if(tot<120&&document.body){lines.push('',clean(document.body.innerText).slice(0,6000));}"
"lines.push('','## Visible links');const ls=new Set();"
"for(const a of document.querySelectorAll('a[href]')){const t=clean(a.innerText||a.textContent);"
"if(t.length<3)continue;let u;try{u=new URL(a.href);}catch{continue;}"
"if(!/^https?:$/.test(u.protocol)||ls.has(u.href))continue;ls.add(u.href);"
"lines.push(`- [${t.slice(0,140)}](${u.href})`);if(ls.size>=35)break;}"
"return lines.join('\\n');"
"})()";

static int count_json_page_targets(const char *json) {
    if (!json) return 0;
    int cnt = 0;
    const char *p = json;
    while ((p = strstr(p, "\"type\"")) != NULL) {
        p += 6;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p != ':') continue;
        p++;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (strncmp(p, "\"page\"", 6) == 0) {
            cnt++;
            p += 6;
        }
    }
    return cnt;
}

static char *run_page_extract(PrWeb *w, const char *action, const char *target,
                              const char *url, const char *js, char *err, size_t err_cap) {
    if (!w->session_allowed) {
        if (!w->approve) {
            web_err(err, err_cap, "web access requires user approval");
            return NULL;
        }
        PrWebDecision dec = w->approve(w->approve_ud, action, target);
        if (dec == PR_WEB_DENY) {
            web_err(err, err_cap, "denied by user");
            return NULL;
        }
        if (dec == PR_WEB_ALLOW_SESSION) w->session_allowed = true;
    }

    if (!ensure_browser(w, err, err_cap)) return NULL;

    /* Create a fresh tab via PUT /json/new?about%3Ablank (modern Chrome compatible) */
    char *tab_json = http_local_request(w, "PUT", "/json/new?about%3Ablank", err, err_cap);
    if (!tab_json) return NULL;
    PrBuf tid = {0};
    pr_json_get_str(tab_json, "id", &tid);
    free(tab_json);
    if (!tid.data || !tid.data[0]) {
        pr_buf_free(&tid);
        web_err(err, err_cap, "Chrome did not return a tab id");
        return NULL;
    }

    char ws_path[256];
    snprintf(ws_path, sizeof(ws_path), "/devtools/page/%s", tid.data);
    int ws_fd = ws_connect_path(w, ws_path, err, err_cap);
    if (ws_fd < 0) {
        pr_buf_free(&tid);
        return NULL;
    }

    char *r0 = cdp_call(w, ws_fd, "Page.enable", "{}", err, err_cap);
    free(r0);

    PrBuf nav_p = {0};
    pr_buf_puts(&nav_p, "{\"url\":");
    pr_buf_json_str(&nav_p, url, strlen(url));
    pr_buf_puts(&nav_p, "}");
    char *r1 = cdp_call(w, ws_fd, "Page.navigate", nav_p.data, err, err_cap);
    pr_buf_free(&nav_p);
    if (!r1) {
        close(ws_fd);
        pr_buf_free(&tid);
        return NULL;
    }
    free(r1);

    /* Wait up to 8s for document.readyState === 'complete' and non-blank URL */
    double wait_end = web_now_ms() + 8000.0;
    while (web_now_ms() < wait_end && !web_cancelled(w)) {
        char st_err[64] = {0};
        char *rs = cdp_eval_str(w, ws_fd, "document.readyState + '|' + location.href", st_err, sizeof(st_err));
        bool ready = (rs && strncmp(rs, "complete|", 9) == 0 && strstr(rs, "about:blank") == NULL);
        free(rs);
        if (ready) break;
        usleep(180000);
    }
    /* Brief settle for dynamic JS rendering */
    usleep(350000);

    char *out = cdp_eval_str(w, ws_fd, js, err, err_cap);
    close(ws_fd);

    /* Close tab if more than 1 page target remains (keep 1 alive so Chrome stays open) */
    char cerr[64] = {0};
    char *list_j = http_local_request(w, "GET", "/json/list", cerr, sizeof(cerr));
    int page_cnt = count_json_page_targets(list_j);
    free(list_j);
    if (page_cnt > 1) {
        char cpath[256];
        snprintf(cpath, sizeof(cpath), "/json/close/%s", tid.data);
        char *cr = http_local_request(w, "GET", cpath, cerr, sizeof(cerr));
        free(cr);
    }
    pr_buf_free(&tid);
    return out;
}

/* ---------- Public API ---------- */

PrWeb *pr_web_create(const PrWebConfig *cfg) {
    PrWeb *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->port = (cfg && cfg->port > 0) ? cfg->port : PR_WEB_DEFAULT_PORT;
    snprintf(w->profile_dir, sizeof(w->profile_dir), "%s",
             (cfg && cfg->profile_dir && cfg->profile_dir[0]) ? cfg->profile_dir : "/tmp/poisson-rouge-browser");
    w->next_id = 1;
    if (cfg) {
        w->approve = cfg->approve;
        w->approve_ud = cfg->approve_ud;
        w->is_cancelled = cfg->is_cancelled;
        w->cancel_ud = cfg->cancel_ud;
    }
    return w;
}

void pr_web_destroy(PrWeb *w) {
    /* Leave Chrome alive across restarts (antirez ds4_web.c pattern) */
    free(w);
}

char *pr_web_google_search(PrWeb *w, const char *query, char *err, size_t err_cap) {
    if (!w || !query || !query[0]) {
        web_err(err, err_cap, "google_search requires a query");
        return NULL;
    }
    PrBuf url = {0};
    pr_buf_puts(&url, "https://www.google.com/search?q=");
    url_encode(query, &url);
    char *out = run_page_extract(w, "google_search", query, url.data, JS_EXTRACT_SEARCH, err, err_cap);
    pr_buf_free(&url);
    return out;
}

char *pr_web_visit_page(PrWeb *w, const char *url, char *err, size_t err_cap) {
    if (!w || !url || !url[0]) {
        web_err(err, err_cap, "visit_page requires a URL");
        return NULL;
    }
    if (strncmp(url, "http://", 7) != 0 && strncmp(url, "https://", 8) != 0) {
        web_err(err, err_cap, "URL must start with http:// or https://");
        return NULL;
    }
    return run_page_extract(w, "visit_page", url, url, JS_EXTRACT_PAGE, err, err_cap);
}
