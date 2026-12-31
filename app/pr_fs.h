#ifndef PR_FS_H
#define PR_FS_H

/*
 * Poisson Rouge — Shared Atomic File I/O Primitives
 *
 * Enforces project Rules 1-3 at one seam:
 *   - Never overwrite a file that changed on disk since its captured stamp
 *   - Preserve existing file permissions (st_mode & 0777)
 *   - Check every write, close, and atomic rename; clean up temp file on error
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool    valid;
    time_t  mtime_sec;
    int64_t mtime_nsec;
    size_t  size;
} PrFileStamp;

typedef enum {
    PR_WRITE_OK = 0,
    PR_WRITE_CONFLICT, /* target exists on disk and differs from expected stamp */
    PR_WRITE_IO_ERR,   /* mkdir/fopen/fwrite/fclose/chmod/rename failed */
} PrWriteStatus;

/* Capture sub-second mtime + size stamp for an existing regular file.
 * Sets out->valid = false and returns false if the path does not exist or is not a regular file. */
bool pr_fs_stat_stamp(const char *abs_path, PrFileStamp *out);

/* Return true iff two valid stamps match identically. */
bool pr_fs_stamp_equal(const PrFileStamp *a, const PrFileStamp *b);

/* Atomically write `len` bytes to `abs_path` via sibling temp file + rename:
 *   - Creates missing parent directories when `create_parents` is true.
 *   - Preserves existing file mode bits (st_mode & 0777) when overwriting a regular file.
 *   - If `expected != NULL && expected->valid` and target exists on disk with a different
 *     stamp, refuses without modifying disk and returns PR_WRITE_CONFLICT.
 *   - Checks every fwrite(), fclose(), and rename(); unlinks temp file on any error.
 *   - If `out_new_stamp != NULL`, populates it with the post-rename stat stamp on PR_WRITE_OK. */
PrWriteStatus pr_fs_write_atomic(const char *abs_path,
                                 const void *data, size_t len,
                                 bool create_parents,
                                 const PrFileStamp *expected,
                                 PrFileStamp *out_new_stamp);

/* Atomically copy regular file `src_path` to `dst_path` via sibling temp file + rename:
 *   - Creates missing parent directories when `create_parents` is true.
 *   - Checks every read (ferror), fwrite(), fclose(), chmod(), and rename().
 *   - Preserves source file permissions (st_mode & 0777) and never leaves a partial file. */
bool pr_fs_copy_file_atomic(const char *src_path, const char *dst_path, bool create_parents);

#ifdef __cplusplus
}
#endif

#endif /* PR_FS_H */
