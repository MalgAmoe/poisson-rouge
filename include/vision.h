#ifndef POISSON_ROUGE_VISION_H
#define POISSON_ROUGE_VISION_H

/*
 * Native On-Demand Pixtral Vision Encoder (Metal Compute + ImageIO/CoreGraphics)
 *
 * Streams vision.bin (PRTK lossless BF16, 276 tensors) one ViT layer at a time
 * into a single reusable ~108 MiB staging buffer and releases all GPU buffers
 * immediately upon completion (0 MiB steady-state RAM during text decode).
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PR_IMG_TOKEN_ID       10u /* [IMG] */
#define PR_IMG_BREAK_TOKEN_ID 12u /* [IMG_BREAK] */
#define PR_IMG_END_TOKEN_ID   13u /* [IMG_END] */

typedef struct {
    float    *embeddings; /* [n_merged * lm_dim] FP32 embeddings for each [IMG] token */
    uint32_t *tokens;     /* [n_tokens] token IDs: rows of [IMG] + [IMG_BREAK] / [IMG_END] */
    uint32_t  n_merged;   /* grid_h * grid_w (exact count of PR_IMG_TOKEN_ID in tokens[]) */
    uint32_t  n_tokens;   /* grid_h * (grid_w + 1) */
    uint32_t  lm_dim;     /* 3072 */
    uint32_t  img_w;      /* resized width in pixels (multiple of patch_size * merge_size) */
    uint32_t  img_h;      /* resized height in pixels (multiple of patch_size * merge_size) */
    uint32_t  grid_h;     /* merged patch grid height */
    uint32_t  grid_w;     /* merged patch grid width */
    double    encode_ms;  /* total wall-clock encoding time in milliseconds */
} PrVisionResult;

/* Decode an image (PNG/JPEG/WebP/HEIC/etc.) or PDF page (1-based) and run the
 * native Pixtral vision encoder + patch_merger + vision_language_adapter.
 * max_dim == 0 defaults to 896; values are clamped to [28, 1540]. */
bool pr_vision_encode_image(
    const char     *vision_bin_path,
    const char     *image_path,
    int             pdf_page,
    uint32_t        max_dim,
    PrVisionResult *out,
    char           *err_buf,
    size_t          err_cap
);

/* Encode a pre-decoded RGB8 buffer (width * height * 3 bytes, row-major R,G,B).
 * If width and height are already multiples of patch_size*merge_size and <= max_dim,
 * no resampling is performed (useful for exact numerical parity testing). */
bool pr_vision_encode_rgb(
    const char     *vision_bin_path,
    const uint8_t  *rgb,
    uint32_t        width,
    uint32_t        height,
    uint32_t        max_dim,
    PrVisionResult *out,
    char           *err_buf,
    size_t          err_cap
);

void pr_vision_result_free(PrVisionResult *res);

/* Decode an image or PDF page (1-based) to upright RGB8 resized to multiples of `unit`.
 * Caller frees the returned buffer. Exposed for orientation/fill regression testing. */
uint8_t *pr_vision_decode_image_rgb(
    const char *path,
    int         pdf_page,
    uint32_t    unit,
    uint32_t    max_dim,
    uint32_t   *out_w,
    uint32_t   *out_h,
    char       *err_buf,
    size_t      err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* POISSON_ROUGE_VISION_H */
