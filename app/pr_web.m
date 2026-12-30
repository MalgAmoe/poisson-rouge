// Poisson Rouge — Native macOS Web Search & Page Fetcher (Zero Chrome, Pure NSURLSession)

#import <Foundation/Foundation.h>

#include "pr_web.h"
#include "pr_tools.h"

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PR_WEB_TIMEOUT_SEC    12.0
#define PR_WEB_MAX_BODY_BYTES (2 * 1024 * 1024)
#define PR_WEB_MAX_MD_CHARS   24000
#define PR_WEB_MAX_LINKS      30
#define PR_WEB_MAX_RESULTS    10

struct PrWeb {
    PrWebApproveFn approve;
    void          *approve_ud;
    PrWebCancelFn  is_cancelled;
    void          *cancel_ud;
    bool           session_allowed;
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

static bool web_check_approval(PrWeb *w, const char *action, const char *target,
                               char *err, size_t err_cap) {
    if (w->session_allowed) return true;
    if (!w->approve) {
        web_err(err, err_cap, "web access requires user approval");
        return false;
    }
    PrWebDecision dec = w->approve(w->approve_ud, action, target);
    if (dec == PR_WEB_DENY) {
        web_err(err, err_cap, "denied by user");
        return false;
    }
    if (dec == PR_WEB_ALLOW_SESSION) w->session_allowed = true;
    return true;
}

static NSString *url_encode_query(const char *s) {
    if (!s) return @"";
    NSString *ns = [NSString stringWithUTF8String:s];
    if (!ns) return @"";
    NSCharacterSet *allowed = [NSCharacterSet characterSetWithCharactersInString:
        @"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.~"];
    NSString *enc = [ns stringByAddingPercentEncodingWithAllowedCharacters:allowed];
    return enc ? enc : @"";
}

/* ---------- Synchronous Cancellable NSURLSession Fetch ---------- */

typedef struct {
    char  *body;
    size_t len;
    int    status_code;
    char   content_type[128];
    char   final_url[1024];
} WebFetchResult;

static void web_fetch_free(WebFetchResult *r) {
    if (!r) return;
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static bool web_http_fetch(const PrWeb *w, NSString *urlStr,
                           NSDictionary<NSString *, NSString *> *extraHeaders,
                           WebFetchResult *out, char *err, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    NSURL *url = [NSURL URLWithString:urlStr];
    if (!url || (![url.scheme.lowercaseString isEqualToString:@"http"] &&
                 ![url.scheme.lowercaseString isEqualToString:@"https"])) {
        web_err(err, err_cap, "invalid HTTP(S) URL");
        return false;
    }

    NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
    cfg.timeoutIntervalForRequest = PR_WEB_TIMEOUT_SEC;
    cfg.timeoutIntervalForResource = PR_WEB_TIMEOUT_SEC + 4.0;
    cfg.HTTPMaximumConnectionsPerHost = 2;

    NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:url];
    req.HTTPMethod = @"GET";
    [req setValue:@"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15"
forHTTPHeaderField:@"User-Agent"];
    [req setValue:@"text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,*/*;q=0.7"
forHTTPHeaderField:@"Accept"];
    [req setValue:@"en-US,en;q=0.9" forHTTPHeaderField:@"Accept-Language"];
    for (NSString *k in extraHeaders) {
        [req setValue:extraHeaders[k] forHTTPHeaderField:k];
    }

    NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg];
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    __block NSData *respData = nil;
    __block NSURLResponse *respObj = nil;
    __block NSError *respErr = nil;

    NSURLSessionDataTask *task =
        [session dataTaskWithRequest:req
                   completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
            respData = data;
            respObj = response;
            respErr = error;
            dispatch_semaphore_signal(sem);
        }];
    [task resume];

    /* Poll every 50ms so user cancel aborts immediately */
    bool cancelled = false;
    for (;;) {
        dispatch_time_t wt = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(50 * NSEC_PER_MSEC));
        if (dispatch_semaphore_wait(sem, wt) == 0) break;
        if (web_cancelled(w)) {
            cancelled = true;
            [task cancel];
            dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(500 * NSEC_PER_MSEC)));
            break;
        }
    }
    [session invalidateAndCancel];

    if (cancelled) {
        web_err(err, err_cap, "cancelled");
        return false;
    }
    if (respErr) {
        web_err(err, err_cap, "%s", respErr.localizedDescription.UTF8String ?: "network error");
        return false;
    }

    if ([respObj isKindOfClass:[NSHTTPURLResponse class]]) {
        NSHTTPURLResponse *h = (NSHTTPURLResponse *)respObj;
        out->status_code = (int)h.statusCode;
        NSString *ct = h.allHeaderFields[@"Content-Type"] ?: h.allHeaderFields[@"content-type"] ?: h.MIMEType ?: @"";
        snprintf(out->content_type, sizeof(out->content_type), "%s", ct.UTF8String ?: "");
    }
    NSString *furl = respObj.URL.absoluteString ?: urlStr;
    snprintf(out->final_url, sizeof(out->final_url), "%s", furl.UTF8String ?: "");

    size_t n = respData ? (size_t)respData.length : 0;
    if (n > PR_WEB_MAX_BODY_BYTES) n = PR_WEB_MAX_BODY_BYTES;
    out->body = (char *)malloc(n + 1);
    if (!out->body) {
        web_err(err, err_cap, "out of memory");
        return false;
    }
    if (n > 0) memcpy(out->body, respData.bytes, n);
    out->body[n] = '\0';
    out->len = n;
    return true;
}

/* ---------- HTML Entity Decoding & Minimal HTML -> Markdown ---------- */

static void append_utf8_cp(PrBuf *out, uint32_t cp) {
    char b[4];
    if (cp == 0 || cp > 0x10FFFFu) return;
    if (cp < 0x80u) {
        b[0] = (char)cp;
        pr_buf_append(out, b, 1);
    } else if (cp < 0x800u) {
        b[0] = (char)(0xC0u | (cp >> 6));
        b[1] = (char)(0x80u | (cp & 0x3Fu));
        pr_buf_append(out, b, 2);
    } else if (cp < 0x10000u) {
        b[0] = (char)(0xE0u | (cp >> 12));
        b[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        b[2] = (char)(0x80u | (cp & 0x3Fu));
        pr_buf_append(out, b, 3);
    } else {
        b[0] = (char)(0xF0u | (cp >> 18));
        b[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        b[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        b[3] = (char)(0x80u | (cp & 0x3Fu));
        pr_buf_append(out, b, 4);
    }
}

static size_t decode_entity_at(const char *s, size_t rem, PrBuf *out) {
    if (rem < 3 || s[0] != '&') return 0;
    const char *semi = memchr(s + 1, ';', rem < 12 ? rem - 1 : 11);
    if (!semi) return 0;
    size_t elen = (size_t)(semi - (s + 1));
    const char *e = s + 1;
    if (elen >= 2 && e[0] == '#') {
        uint32_t cp = 0;
        if ((e[1] == 'x' || e[1] == 'X') && elen >= 3) {
            for (size_t i = 2; i < elen; i++) {
                char c = e[i];
                if (c >= '0' && c <= '9') cp = (cp << 4) | (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') cp = (cp << 4) | (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') cp = (cp << 4) | (uint32_t)(c - 'A' + 10);
                else return 0;
            }
        } else {
            for (size_t i = 1; i < elen; i++) {
                if (e[i] < '0' || e[i] > '9') return 0;
                cp = cp * 10u + (uint32_t)(e[i] - '0');
            }
        }
        append_utf8_cp(out, cp);
        return elen + 2;
    }
    if (elen == 3 && strncasecmp(e, "amp", 3) == 0)   { pr_buf_puts(out, "&"); return elen + 2; }
    if (elen == 2 && strncasecmp(e, "lt", 2) == 0)    { pr_buf_puts(out, "<"); return elen + 2; }
    if (elen == 2 && strncasecmp(e, "gt", 2) == 0)    { pr_buf_puts(out, ">"); return elen + 2; }
    if (elen == 4 && strncasecmp(e, "quot", 4) == 0)  { pr_buf_puts(out, "\""); return elen + 2; }
    if (elen == 4 && strncasecmp(e, "apos", 4) == 0)  { pr_buf_puts(out, "'"); return elen + 2; }
    if (elen == 4 && strncasecmp(e, "nbsp", 4) == 0)  { pr_buf_puts(out, " "); return elen + 2; }
    if (elen == 5 && strncasecmp(e, "mdash", 5) == 0) { pr_buf_puts(out, "—"); return elen + 2; }
    if (elen == 5 && strncasecmp(e, "ndash", 5) == 0) { pr_buf_puts(out, "–"); return elen + 2; }
    if (elen == 6 && strncasecmp(e, "hellip", 6) == 0){ pr_buf_puts(out, "..."); return elen + 2; }
    return 0;
}

static void decode_html_text_clean(const char *src, size_t len, PrBuf *out) {
    bool last_sp = true;
    for (size_t i = 0; i < len; i++) {
        if (src[i] == '&') {
            PrBuf tmp = {0};
            size_t adv = decode_entity_at(src + i, len - i, &tmp);
            if (adv > 0) {
                for (size_t k = 0; k < tmp.len; k++) {
                    unsigned char c = (unsigned char)tmp.data[k];
                    if (isspace(c)) {
                        if (!last_sp) { pr_buf_append(out, " ", 1); last_sp = true; }
                    } else {
                        pr_buf_append(out, (const char *)&c, 1);
                        last_sp = false;
                    }
                }
                pr_buf_free(&tmp);
                i += adv - 1;
                continue;
            }
            pr_buf_free(&tmp);
        }
        unsigned char c = (unsigned char)src[i];
        if (isspace(c)) {
            if (!last_sp) { pr_buf_append(out, " ", 1); last_sp = true; }
        } else {
            pr_buf_append(out, (const char *)&c, 1);
            last_sp = false;
        }
    }
    while (out->len > 0 && out->data[out->len - 1] == ' ') out->len--;
    if (out->data) out->data[out->len] = '\0';
}

/* Extract attribute value (e.g. href="..." or class='...') from a raw tag slice [tag..end). */
static bool extract_html_attr(const char *tag, size_t tag_len, const char *attr_name, PrBuf *out) {
    pr_buf_clear(out);
    size_t alen = strlen(attr_name);
    for (size_t i = 0; i + alen + 1 < tag_len; i++) {
        if (i > 0 && !isspace((unsigned char)tag[i - 1])) continue;
        if (strncasecmp(tag + i, attr_name, alen) != 0) continue;
        size_t j = i + alen;
        while (j < tag_len && isspace((unsigned char)tag[j])) j++;
        if (j >= tag_len || tag[j] != '=') continue;
        j++;
        while (j < tag_len && isspace((unsigned char)tag[j])) j++;
        if (j >= tag_len) return false;
        char q = 0;
        if (tag[j] == '"' || tag[j] == '\'') { q = tag[j++]; }
        size_t start = j;
        while (j < tag_len) {
            if (q ? (tag[j] == q) : (isspace((unsigned char)tag[j]) || tag[j] == '>')) break;
            j++;
        }
        decode_html_text_clean(tag + start, j - start, out);
        return out->len > 0;
    }
    return false;
}

static bool tag_is_skip_block(const char *name) {
    return strcasecmp(name, "script") == 0 || strcasecmp(name, "style") == 0 ||
           strcasecmp(name, "noscript") == 0 || strcasecmp(name, "svg") == 0 ||
           strcasecmp(name, "template") == 0 || strcasecmp(name, "nav") == 0 ||
           strcasecmp(name, "header") == 0 || strcasecmp(name, "footer") == 0 ||
           strcasecmp(name, "aside") == 0;
}

static void ensure_newlines(PrBuf *b, int count) {
    if (b->len == 0) return;
    while (b->len > 0 && b->data[b->len - 1] == ' ') b->len--;
    int have = 0;
    for (size_t i = b->len; i > 0 && b->data[i - 1] == '\n'; i--) have++;
    while (have < count) { pr_buf_append(b, "\n", 1); have++; }
}

static char *html_to_markdown(const char *html, size_t len, const char *base_url_str) {
    NSURL *baseURL = base_url_str && base_url_str[0]
        ? [NSURL URLWithString:[NSString stringWithUTF8String:base_url_str]]
        : nil;

    PrBuf title = {0}, body = {0};
    NSMutableArray<NSString *> *links = [NSMutableArray array];
    NSMutableSet<NSString *> *seenLinks = [NSMutableSet set];

    bool in_title = false, in_pre = false, in_a = false;
    int skip_depth = 0;
    char skip_tag[24] = {0};
    PrBuf a_href = {0}, a_text = {0};
    bool pending_space = false;

    for (size_t i = 0; i < len && body.len < PR_WEB_MAX_MD_CHARS; i++) {
        if (html[i] == '<') {
            /* HTML comment */
            if (i + 3 < len && strncmp(html + i, "<!--", 4) == 0) {
                const char *endc = strstr(html + i + 4, "-->");
                if (!endc) break;
                i = (size_t)(endc - html) + 2;
                continue;
            }
            const char *gt = memchr(html + i + 1, '>', len - i - 1);
            if (!gt) break;
            const char *tstart = html + i + 1;
            size_t tlen = (size_t)(gt - tstart);
            i = (size_t)(gt - html);

            /* Parse tag name */
            size_t p = 0;
            while (p < tlen && isspace((unsigned char)tstart[p])) p++;
            bool closing = false;
            if (p < tlen && tstart[p] == '/') { closing = true; p++; }
            while (p < tlen && isspace((unsigned char)tstart[p])) p++;
            char tname[24];
            size_t tn = 0;
            while (p < tlen && tn + 1 < sizeof(tname) &&
                   (isalnum((unsigned char)tstart[p]) || tstart[p] == '-')) {
                tname[tn++] = (char)tolower((unsigned char)tstart[p++]);
            }
            tname[tn] = '\0';
            if (tn == 0) continue;

            if (skip_depth > 0) {
                if (strcasecmp(tname, skip_tag) == 0) {
                    if (closing) skip_depth--;
                    else         skip_depth++;
                }
                continue;
            }
            if (!closing && tag_is_skip_block(tname)) {
                /* Skip self-closing tags like <svg .../> */
                bool self_close = (tlen > 0 && tstart[tlen - 1] == '/');
                if (!self_close) {
                    snprintf(skip_tag, sizeof(skip_tag), "%s", tname);
                    skip_depth = 1;
                }
                continue;
            }

            if (strcmp(tname, "title") == 0) {
                in_title = !closing;
                continue;
            }
            if (strcmp(tname, "pre") == 0) {
                if (!closing) {
                    ensure_newlines(&body, 2);
                    pr_buf_puts(&body, "```\n");
                    in_pre = true;
                } else if (in_pre) {
                    ensure_newlines(&body, 1);
                    pr_buf_puts(&body, "```\n\n");
                    in_pre = false;
                }
                pending_space = false;
                continue;
            }
            if (strcmp(tname, "a") == 0) {
                if (!closing) {
                    pr_buf_clear(&a_href);
                    pr_buf_clear(&a_text);
                    if (extract_html_attr(tstart, tlen, "href", &a_href)) in_a = true;
                } else if (in_a) {
                    in_a = false;
                    if (links.count < PR_WEB_MAX_LINKS && a_href.len > 0 && a_text.len >= 3) {
                        NSString *rawH = [NSString stringWithUTF8String:a_href.data];
                        NSURL *resolved = rawH ? [NSURL URLWithString:rawH relativeToURL:baseURL].absoluteURL : nil;
                        NSString *scheme = resolved.scheme.lowercaseString;
                        if (resolved && ([scheme isEqualToString:@"http"] || [scheme isEqualToString:@"https"])) {
                            NSString *absU = resolved.absoluteString;
                            if (absU && ![seenLinks containsObject:absU]) {
                                [seenLinks addObject:absU];
                                PrBuf cleanT = {0};
                                decode_html_text_clean(a_text.data, a_text.len, &cleanT);
                                if (cleanT.len >= 3) {
                                    for (size_t k = 0; k < cleanT.len; k++) {
                                        if (cleanT.data[k] == '[' || cleanT.data[k] == ']') cleanT.data[k] = ' ';
                                    }
                                    size_t lim = cleanT.len > 140 ? 140 : cleanT.len;
                                    NSString *lt = [[NSString alloc] initWithBytes:cleanT.data
                                                                            length:lim
                                                                          encoding:NSUTF8StringEncoding];
                                    if (lt) [links addObject:[NSString stringWithFormat:@"- [%@](%@)", lt, absU]];
                                }
                                pr_buf_free(&cleanT);
                            }
                        }
                    }
                    pr_buf_clear(&a_href);
                    pr_buf_clear(&a_text);
                }
                continue;
            }

            if (in_pre) continue;

            if (tname[0] == 'h' && tname[1] >= '1' && tname[1] <= '4' && tname[2] == '\0') {
                if (!closing) {
                    ensure_newlines(&body, 2);
                    int lvl = tname[1] - '0';
                    for (int h = 0; h < lvl; h++) pr_buf_append(&body, "#", 1);
                    pr_buf_append(&body, " ", 1);
                } else {
                    ensure_newlines(&body, 2);
                }
                pending_space = false;
            } else if (strcmp(tname, "li") == 0) {
                if (!closing) { ensure_newlines(&body, 1); pr_buf_puts(&body, "- "); }
                else          { ensure_newlines(&body, 1); }
                pending_space = false;
            } else if (strcmp(tname, "blockquote") == 0) {
                if (!closing) { ensure_newlines(&body, 2); pr_buf_puts(&body, "> "); }
                else          { ensure_newlines(&body, 2); }
                pending_space = false;
            } else if (strcmp(tname, "br") == 0) {
                ensure_newlines(&body, 1);
                pending_space = false;
            } else if (strcmp(tname, "p") == 0 || strcmp(tname, "div") == 0 ||
                       strcmp(tname, "section") == 0 || strcmp(tname, "article") == 0 ||
                       strcmp(tname, "tr") == 0) {
                ensure_newlines(&body, (strcmp(tname, "p") == 0) ? 2 : 1);
                pending_space = false;
            } else if (strcmp(tname, "td") == 0 || strcmp(tname, "th") == 0) {
                if (closing) pr_buf_puts(&body, " | ");
                pending_space = false;
            }
            continue;
        }

        if (skip_depth > 0) continue;

        /* Text content (with entity decoding) */
        PrBuf ch = {0};
        if (html[i] == '&') {
            size_t adv = decode_entity_at(html + i, len - i, &ch);
            if (adv > 0) i += adv - 1;
            else         pr_buf_append(&ch, "&", 1);
        } else {
            pr_buf_append(&ch, html + i, 1);
        }

        if (in_title) {
            pr_buf_append(&title, ch.data, ch.len);
        } else if (in_pre) {
            pr_buf_append(&body, ch.data, ch.len);
        } else {
            for (size_t k = 0; k < ch.len; k++) {
                unsigned char c = (unsigned char)ch.data[k];
                if (isspace(c)) {
                    pending_space = true;
                } else {
                    if (pending_space && body.len > 0 &&
                        body.data[body.len - 1] != '\n' && body.data[body.len - 1] != ' ') {
                        pr_buf_append(&body, " ", 1);
                    }
                    pr_buf_append(&body, (const char *)&c, 1);
                    pending_space = false;
                }
            }
            if (in_a && a_text.len < 256) pr_buf_append(&a_text, ch.data, ch.len);
        }
        pr_buf_free(&ch);
    }

    pr_buf_free(&a_href);
    pr_buf_free(&a_text);

    PrBuf clean_title = {0};
    if (title.len > 0) decode_html_text_clean(title.data, title.len, &clean_title);
    pr_buf_free(&title);

    PrBuf out = {0};
    pr_buf_printf(&out, "# %s\n\nURL: %s\n\n## Content\n\n",
                  clean_title.len > 0 ? clean_title.data : (base_url_str ? base_url_str : "Page"),
                  base_url_str ? base_url_str : "");
    pr_buf_free(&clean_title);

    if (body.len > 0) {
        pr_buf_append(&out, body.data, body.len);
        if (body.len < 80) {
            pr_buf_puts(&out, "\n\n(Note: static HTML text was minimal — this page may require JavaScript rendering.)");
        }
    } else {
        pr_buf_puts(&out, "(No static text content found — this page may require JavaScript rendering.)");
    }
    pr_buf_free(&body);

    if (links.count > 0) {
        pr_buf_puts(&out, "\n\n## Links\n");
        for (NSString *ln in links) {
            pr_buf_printf(&out, "%s\n", ln.UTF8String);
        }
    }

    char *res = out.data ? out.data : strdup("");
    out.data = NULL;
    return res;
}

/* ---------- Search Backends: Brave API / SearXNG / DuckDuckGo HTML ---------- */

static NSString *unwrap_ddg_url(NSString *raw) {
    if (!raw || raw.length == 0) return @"";
    if ([raw hasPrefix:@"//"]) raw = [@"https:" stringByAppendingString:raw];
    NSURLComponents *comps = [NSURLComponents componentsWithString:raw];
    if (comps && ([comps.host containsString:@"duckduckgo.com"]) && [comps.path hasPrefix:@"/l/"]) {
        for (NSURLQueryItem *qi in comps.queryItems) {
            if ([qi.name isEqualToString:@"uddg"] && qi.value.length > 0) {
                return qi.value;
            }
        }
    }
    return raw;
}

static char *search_brave_api(const PrWeb *w, const char *query, const char *api_key,
                              char *err, size_t err_cap) {
    NSString *urlStr = [NSString stringWithFormat:
        @"https://api.search.brave.com/res/v1/web/search?q=%@&count=%d",
        url_encode_query(query), PR_WEB_MAX_RESULTS];
    WebFetchResult fr;
    NSDictionary *hdrs = @{
        @"Accept": @"application/json",
        @"X-Subscription-Token": [NSString stringWithUTF8String:api_key],
    };
    if (!web_http_fetch(w, urlStr, hdrs, &fr, err, err_cap)) return NULL;
    if (fr.status_code < 200 || fr.status_code >= 300) {
        web_err(err, err_cap, "Brave Search API returned HTTP %d", fr.status_code);
        web_fetch_free(&fr);
        return NULL;
    }

    NSData *jd = [NSData dataWithBytesNoCopy:fr.body length:fr.len freeWhenDone:NO];
    NSError *jerr = nil;
    id root = [NSJSONSerialization JSONObjectWithData:jd options:0 error:&jerr];
    if (![root isKindOfClass:[NSDictionary class]]) {
        web_err(err, err_cap, "Brave Search API returned invalid JSON");
        web_fetch_free(&fr);
        return NULL;
    }
    NSDictionary *webObj = root[@"web"];
    NSArray *results = [webObj isKindOfClass:[NSDictionary class]] ? webObj[@"results"] : nil;

    PrBuf out = {0};
    pr_buf_printf(&out, "# Search Results: %s\n\nBackend: Brave Search API\n\n", query);
    int n = 0;
    if ([results isKindOfClass:[NSArray class]]) {
        for (id item in results) {
            if (![item isKindOfClass:[NSDictionary class]]) continue;
            NSString *ttl = [item[@"title"] isKindOfClass:[NSString class]] ? item[@"title"] : @"";
            NSString *url = [item[@"url"] isKindOfClass:[NSString class]] ? item[@"url"] : @"";
            NSString *dsc = [item[@"description"] isKindOfClass:[NSString class]] ? item[@"description"] : @"";
            if (url.length == 0) continue;
            n++;
            pr_buf_printf(&out, "%d. **[%s](%s)**\n", n, ttl.length ? ttl.UTF8String : url.UTF8String, url.UTF8String);
            if (dsc.length > 0) pr_buf_printf(&out, "   %s\n", dsc.UTF8String);
            pr_buf_puts(&out, "\n");
            if (n >= PR_WEB_MAX_RESULTS) break;
        }
    }
    web_fetch_free(&fr);
    if (n == 0) pr_buf_puts(&out, "(No results returned.)\n");
    char *ret = out.data ? out.data : strdup("");
    out.data = NULL;
    return ret;
}

static char *search_searxng(const PrWeb *w, const char *query, const char *base_url,
                            char *err, size_t err_cap) {
    NSString *base = [NSString stringWithUTF8String:base_url];
    while ([base hasSuffix:@"/"]) base = [base substringToIndex:base.length - 1];
    NSString *urlStr = [NSString stringWithFormat:@"%@/search?q=%@&format=json",
                        base, url_encode_query(query)];
    WebFetchResult fr;
    if (!web_http_fetch(w, urlStr, @{ @"Accept": @"application/json" }, &fr, err, err_cap)) return NULL;
    if (fr.status_code < 200 || fr.status_code >= 300) {
        web_err(err, err_cap, "SearXNG returned HTTP %d", fr.status_code);
        web_fetch_free(&fr);
        return NULL;
    }

    NSData *jd = [NSData dataWithBytesNoCopy:fr.body length:fr.len freeWhenDone:NO];
    id root = [NSJSONSerialization JSONObjectWithData:jd options:0 error:nil];
    if (![root isKindOfClass:[NSDictionary class]]) {
        web_err(err, err_cap, "SearXNG returned invalid JSON");
        web_fetch_free(&fr);
        return NULL;
    }
    NSArray *results = [root[@"results"] isKindOfClass:[NSArray class]] ? root[@"results"] : nil;

    PrBuf out = {0};
    pr_buf_printf(&out, "# Search Results: %s\n\nBackend: SearXNG\n\n", query);
    int n = 0;
    for (id item in results) {
        if (![item isKindOfClass:[NSDictionary class]]) continue;
        NSString *ttl = [item[@"title"] isKindOfClass:[NSString class]] ? item[@"title"] : @"";
        NSString *url = [item[@"url"] isKindOfClass:[NSString class]] ? item[@"url"] : @"";
        NSString *dsc = [item[@"content"] isKindOfClass:[NSString class]] ? item[@"content"] : @"";
        if (url.length == 0) continue;
        n++;
        pr_buf_printf(&out, "%d. **[%s](%s)**\n", n, ttl.length ? ttl.UTF8String : url.UTF8String, url.UTF8String);
        if (dsc.length > 0) pr_buf_printf(&out, "   %s\n", dsc.UTF8String);
        pr_buf_puts(&out, "\n");
        if (n >= PR_WEB_MAX_RESULTS) break;
    }
    web_fetch_free(&fr);
    if (n == 0) pr_buf_puts(&out, "(No results returned.)\n");
    char *ret = out.data ? out.data : strdup("");
    out.data = NULL;
    return ret;
}

static char *search_ddg_html(const PrWeb *w, const char *query, char *err, size_t err_cap) {
    const char *override = getenv("PR_DDG_HTML_URL");
    NSString *base = (override && override[0])
        ? [NSString stringWithUTF8String:override]
        : @"https://html.duckduckgo.com/html/";
    NSString *sep = [base containsString:@"?"] ? @"&" : @"?";
    NSString *urlStr = [NSString stringWithFormat:@"%@%@q=%@", base, sep, url_encode_query(query)];

    WebFetchResult fr;
    if (!web_http_fetch(w, urlStr, nil, &fr, err, err_cap)) return NULL;
    if (fr.status_code == 202 || fr.status_code == 403 || fr.status_code == 429 ||
        (fr.body && (strstr(fr.body, "anomaly-modal") || strstr(fr.body, "Unfortunately, bots")))) {
        web_err(err, err_cap,
                "DuckDuckGo rate-limited or requested verification (HTTP %d); retry shortly or set PR_BRAVE_API_KEY / PR_SEARXNG_URL",
                fr.status_code);
        web_fetch_free(&fr);
        return NULL;
    }
    if (fr.status_code < 200 || fr.status_code >= 300) {
        web_err(err, err_cap, "DuckDuckGo returned HTTP %d", fr.status_code);
        web_fetch_free(&fr);
        return NULL;
    }

    PrBuf out = {0};
    pr_buf_printf(&out, "# Search Results: %s\n\n", query);

    const char *p = fr.body;
    const char *end = fr.body + fr.len;
    int n = 0;

    while (p < end && n < PR_WEB_MAX_RESULTS) {
        const char *hit = strstr(p, "result__a");
        if (!hit) break;
        /* Walk back to opening '<a' */
        const char *tag_open = hit;
        while (tag_open > p && *tag_open != '<') tag_open--;
        if (*tag_open != '<' || (tag_open[1] != 'a' && tag_open[1] != 'A')) {
            p = hit + 9;
            continue;
        }
        const char *tag_close = memchr(hit, '>', (size_t)(end - hit));
        if (!tag_close) break;
        const char *a_end = strstr(tag_close + 1, "</a>");
        if (!a_end) break;

        PrBuf href = {0}, title = {0};
        extract_html_attr(tag_open + 1, (size_t)(tag_close - (tag_open + 1)), "href", &href);
        /* Strip inner tags like <b> inside title */
        PrBuf raw_t = {0};
        bool in_t = false;
        for (const char *c = tag_close + 1; c < a_end; c++) {
            if (*c == '<') { in_t = true; continue; }
            if (*c == '>') { in_t = false; continue; }
            if (!in_t) pr_buf_append(&raw_t, c, 1);
        }
        decode_html_text_clean(raw_t.data ? raw_t.data : "", raw_t.len, &title);
        pr_buf_free(&raw_t);

        /* Look ahead for result__snippet before the next result__a */
        const char *next_a = strstr(a_end + 4, "result__a");
        const char *snip_lim = next_a ? next_a : end;
        PrBuf snippet = {0};
        const char *sn = strstr(a_end + 4, "result__snippet");
        if (sn && sn < snip_lim) {
            const char *sgt = memchr(sn, '>', (size_t)(snip_lim - sn));
            if (sgt) {
                const char *send = strstr(sgt + 1, "</a>");
                const char *send_div = strstr(sgt + 1, "</div>");
                if (send_div && (!send || send_div < send)) send = send_div;
                if (send && send <= snip_lim) {
                    PrBuf raw_s = {0};
                    bool in_s = false;
                    for (const char *c = sgt + 1; c < send; c++) {
                        if (*c == '<') { in_s = true; continue; }
                        if (*c == '>') { in_s = false; continue; }
                        if (!in_s) pr_buf_append(&raw_s, c, 1);
                    }
                    decode_html_text_clean(raw_s.data ? raw_s.data : "", raw_s.len, &snippet);
                    pr_buf_free(&raw_s);
                }
            }
        }

        if (href.len > 0) {
            NSString *rawU = [NSString stringWithUTF8String:href.data];
            NSString *cleanU = unwrap_ddg_url(rawU);
            if ([cleanU hasPrefix:@"http://"] || [cleanU hasPrefix:@"https://"]) {
                n++;
                for (size_t k = 0; k < title.len; k++) {
                    if (title.data[k] == '[' || title.data[k] == ']') title.data[k] = ' ';
                }
                pr_buf_printf(&out, "%d. **[%s](%s)**\n",
                              n, title.len > 0 ? title.data : cleanU.UTF8String, cleanU.UTF8String);
                if (snippet.len > 0) {
                    pr_buf_printf(&out, "   %s\n", snippet.data);
                }
                pr_buf_puts(&out, "\n");
            }
        }

        pr_buf_free(&href);
        pr_buf_free(&title);
        pr_buf_free(&snippet);
        p = a_end + 4;
    }

    web_fetch_free(&fr);
    if (n == 0) {
        pr_buf_free(&out);
        web_err(err, err_cap,
                "no search results parsed (DuckDuckGo may have rate-limited; retry shortly or set PR_BRAVE_API_KEY / PR_SEARXNG_URL)");
        return NULL;
    }
    char *ret = out.data ? out.data : strdup("");
    out.data = NULL;
    return ret;
}

/* ---------- Public API ---------- */

PrWeb *pr_web_create(const PrWebConfig *cfg) {
    PrWeb *w = (PrWeb *)calloc(1, sizeof(*w));
    if (!w) return NULL;
    if (cfg) {
        w->approve = cfg->approve;
        w->approve_ud = cfg->approve_ud;
        w->is_cancelled = cfg->is_cancelled;
        w->cancel_ud = cfg->cancel_ud;
    }
    return w;
}

void pr_web_destroy(PrWeb *w) {
    free(w);
}

char *pr_web_search(PrWeb *w, const char *query, char *err, size_t err_cap) {
    if (!w || !query || !query[0]) {
        web_err(err, err_cap, "web_search requires a query");
        return NULL;
    }
    if (!web_check_approval(w, "web_search", query, err, err_cap)) return NULL;

    @autoreleasepool {
        const char *brave_key = getenv("PR_BRAVE_API_KEY");
        if (brave_key && brave_key[0]) {
            return search_brave_api(w, query, brave_key, err, err_cap);
        }
        const char *searx = getenv("PR_SEARXNG_URL");
        if (searx && searx[0]) {
            return search_searxng(w, query, searx, err, err_cap);
        }
        return search_ddg_html(w, query, err, err_cap);
    }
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
    if (!web_check_approval(w, "visit_page", url, err, err_cap)) return NULL;

    @autoreleasepool {
        WebFetchResult fr;
        NSString *u = [NSString stringWithUTF8String:url];
        if (!u || !web_http_fetch(w, u, nil, &fr, err, err_cap)) return NULL;
        if (fr.status_code < 200 || fr.status_code >= 300) {
            web_err(err, err_cap, "HTTP %d fetching %s", fr.status_code, fr.final_url[0] ? fr.final_url : url);
            web_fetch_free(&fr);
            return NULL;
        }

        /* Check Content-Type: pass plain text/markdown/json directly, parse HTML, reject binary */
        bool is_html = (fr.content_type[0] == '\0' ||
                        strcasestr(fr.content_type, "html") != NULL ||
                        strcasestr(fr.content_type, "xhtml") != NULL);
        bool is_text = (!is_html && (strcasestr(fr.content_type, "text/") != NULL ||
                                     strcasestr(fr.content_type, "json") != NULL ||
                                     strcasestr(fr.content_type, "xml") != NULL ||
                                     strcasestr(fr.content_type, "javascript") != NULL));
        if (!is_html && !is_text) {
            web_err(err, err_cap, "unsupported non-text Content-Type: %s", fr.content_type);
            web_fetch_free(&fr);
            return NULL;
        }

        char *md = NULL;
        if (is_text) {
            PrBuf out = {0};
            pr_buf_printf(&out, "# %s\n\nURL: %s\n\n", fr.final_url[0] ? fr.final_url : url,
                          fr.final_url[0] ? fr.final_url : url);
            size_t lim = fr.len > PR_WEB_MAX_MD_CHARS ? PR_WEB_MAX_MD_CHARS : fr.len;
            pr_buf_append(&out, fr.body, lim);
            md = out.data ? out.data : strdup("");
            out.data = NULL;
        } else {
            md = html_to_markdown(fr.body, fr.len, fr.final_url[0] ? fr.final_url : url);
        }
        web_fetch_free(&fr);
        return md;
    }
}
