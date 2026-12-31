// Poisson Rouge — Shared Atomic File I/O Primitives

#include "pr_fs.h"

#include <errno.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static atomic_uint g_pr_tmp_seq = 0;

static bool fs_make_tmp_path(const char *abs_path, char *out, size_t cap) {
    unsigned seq = atomic_fetch_add(&g_pr_tmp_seq, 1u) + 1u;
    int tn = snprintf(out, cap, "%s.prtmp.%d.%u", abs_path, (int)getpid(), seq);
    return tn > 0 && (size_t)tn < cap;
}

static bool fs_mkdir_p(const char *path) {
    if (!path || !path[0]) return false;
    char tmp[1024];
    int n = snprintf(tmp, sizeof(tmp), "%s", path);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return false;
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return false;
        *p = '/';
    }
    return mkdir(tmp, 0755) == 0 || errno == EEXIST;
}

bool pr_fs_stat_stamp(const char *abs_path, PrFileStamp *out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!abs_path || !abs_path[0]) return false;
    struct stat st;
    if (stat(abs_path, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (out) {
        out->valid = true;
        out->mtime_sec = st.st_mtime;
        out->mtime_nsec = (int64_t)st.st_mtimespec.tv_nsec;
        out->size = (size_t)st.st_size;
    }
    return true;
}

bool pr_fs_stamp_equal(const PrFileStamp *a, const PrFileStamp *b) {
    if (!a || !b || !a->valid || !b->valid) return false;
    return a->mtime_sec == b->mtime_sec &&
           a->mtime_nsec == b->mtime_nsec &&
           a->size == b->size;
}

PrWriteStatus pr_fs_write_atomic(const char *abs_path,
                                 const void *data, size_t len,
                                 bool create_parents,
                                 const PrFileStamp *expected,
                                 PrFileStamp *out_new_stamp) {
    if (out_new_stamp) memset(out_new_stamp, 0, sizeof(*out_new_stamp));
    if (!abs_path || !abs_path[0]) return PR_WRITE_IO_ERR;
    if (len > 0 && !data) return PR_WRITE_IO_ERR;

    if (create_parents) {
        char parent[1024];
        int pn = snprintf(parent, sizeof(parent), "%s", abs_path);
        if (pn <= 0 || (size_t)pn >= sizeof(parent)) return PR_WRITE_IO_ERR;
        char *sl = strrchr(parent, '/');
        if (sl && sl != parent) {
            *sl = '\0';
            if (!fs_mkdir_p(parent)) return PR_WRITE_IO_ERR;
        }
    }

    struct stat orig_st;
    bool has_orig = (stat(abs_path, &orig_st) == 0 && S_ISREG(orig_st.st_mode));
    if (expected && expected->valid && has_orig) {
        PrFileStamp cur = {
            .valid = true,
            .mtime_sec = orig_st.st_mtime,
            .mtime_nsec = (int64_t)orig_st.st_mtimespec.tv_nsec,
            .size = (size_t)orig_st.st_size,
        };
        if (!pr_fs_stamp_equal(&cur, expected)) {
            return PR_WRITE_CONFLICT;
        }
    }

    char tmp[1160];
    if (!fs_make_tmp_path(abs_path, tmp, sizeof(tmp))) return PR_WRITE_IO_ERR;

    FILE *fp = fopen(tmp, "wb");
    if (!fp) return PR_WRITE_IO_ERR;

    bool ok = (len == 0) || (fwrite(data, 1, len, fp) == len);
    if (fclose(fp) != 0) ok = false;
    if (!ok) {
        int saved_err = errno;
        unlink(tmp);
        errno = saved_err;
        return PR_WRITE_IO_ERR;
    }

    if (has_orig) {
        if (chmod(tmp, orig_st.st_mode & 0777) != 0) {
            int saved_err = errno;
            unlink(tmp);
            errno = saved_err;
            return PR_WRITE_IO_ERR;
        }
    }

    /* Final optimistic conflict check immediately before atomic rename */
    if (expected && expected->valid) {
        PrFileStamp cur;
        if (pr_fs_stat_stamp(abs_path, &cur) && !pr_fs_stamp_equal(&cur, expected)) {
            unlink(tmp);
            return PR_WRITE_CONFLICT;
        }
    }

    if (rename(tmp, abs_path) != 0) {
        int saved_err = errno;
        unlink(tmp);
        errno = saved_err;
        return PR_WRITE_IO_ERR;
    }

    if (out_new_stamp) {
        (void)pr_fs_stat_stamp(abs_path, out_new_stamp);
    }
    return PR_WRITE_OK;
}

bool pr_fs_copy_file_atomic(const char *src_path, const char *dst_path, bool create_parents) {
    if (!src_path || !src_path[0] || !dst_path || !dst_path[0]) return false;

    struct stat st;
    if (stat(src_path, &st) != 0 || !S_ISREG(st.st_mode)) return false;

    if (create_parents) {
        char parent[1024];
        int pn = snprintf(parent, sizeof(parent), "%s", dst_path);
        if (pn <= 0 || (size_t)pn >= sizeof(parent)) return false;
        char *sl = strrchr(parent, '/');
        if (sl && sl != parent) {
            *sl = '\0';
            if (!fs_mkdir_p(parent)) return false;
        }
    }

    char tmp[1160];
    if (!fs_make_tmp_path(dst_path, tmp, sizeof(tmp))) return false;

    FILE *fi = fopen(src_path, "rb");
    if (!fi) return false;
    FILE *fo = fopen(tmp, "wb");
    if (!fo) {
        int saved_err = errno;
        fclose(fi);
        errno = saved_err;
        return false;
    }

    char buf[65536];
    size_t n;
    bool ok = true;
    while ((n = fread(buf, 1, sizeof(buf), fi)) > 0) {
        if (fwrite(buf, 1, n, fo) != n) { ok = false; break; }
    }
    if (ferror(fi)) ok = false;
    fclose(fi);
    if (fclose(fo) != 0) ok = false;
    if (!ok) {
        int saved_err = errno;
        unlink(tmp);
        errno = saved_err;
        return false;
    }

    if (chmod(tmp, st.st_mode & 0777) != 0 || rename(tmp, dst_path) != 0) {
        int saved_err = errno;
        unlink(tmp);
        errno = saved_err;
        return false;
    }
    return true;
}
