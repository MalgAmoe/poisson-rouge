#include "vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Vision encoder test CLI:
 *   test_vision rgb   <vision.bin> <rgb.raw> <W> <H> <out_f32.bin>
 *   test_vision image <vision.bin> <image_or_pdf> <page> <max_dim>
 */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage:\n  %s rgb <vision.bin> <rgb.raw> <W> <H> <out_f32.bin>\n"
                        "  %s image <vision.bin> <image_or_pdf> <page> <max_dim>\n", argv[0], argv[0]);
        return 2;
    }

    char err[512] = {0};
    PrVisionResult res = {0};

    if (strcmp(argv[1], "rgb") == 0 && argc >= 7) {
        const char *vbin = argv[2];
        const char *rpath = argv[3];
        uint32_t w = (uint32_t)atoi(argv[4]);
        uint32_t h = (uint32_t)atoi(argv[5]);
        const char *opath = argv[6];

        size_t nbytes = (size_t)w * h * 3u;
        uint8_t *rgb = malloc(nbytes);
        FILE *rf = fopen(rpath, "rb");
        if (!rf || fread(rgb, 1, nbytes, rf) != nbytes) {
            fprintf(stderr, "failed reading %s\n", rpath);
            if (rf) fclose(rf);
            free(rgb);
            return 1;
        }
        fclose(rf);

        if (!pr_vision_encode_rgb(vbin, rgb, w, h, w > h ? w : h, &res, err, sizeof(err))) {
            fprintf(stderr, "pr_vision_encode_rgb failed: %s\n", err);
            free(rgb);
            return 1;
        }
        free(rgb);

        FILE *of = fopen(opath, "wb");
        if (!of) {
            fprintf(stderr, "failed opening %s\n", opath);
            pr_vision_result_free(&res);
            return 1;
        }
        fwrite(res.embeddings, sizeof(float), (size_t)res.n_merged * res.lm_dim, of);
        fclose(of);

        printf("[vision rgb] %ux%u -> grid %ux%u (%u merged, %u tokens, lm_dim=%u) in %.1f ms\n",
               res.img_w, res.img_h, res.grid_w, res.grid_h,
               res.n_merged, res.n_tokens, res.lm_dim, res.encode_ms);
        pr_vision_result_free(&res);
        return 0;
    }

    if (strcmp(argv[1], "decode") == 0 && argc >= 6) {
        const char *ipath = argv[2];
        int page = atoi(argv[3]);
        uint32_t max_dim = (uint32_t)atoi(argv[4]);
        const char *opath = argv[5];

        uint32_t dw = 0, dh = 0;
        uint8_t *rgb = pr_vision_decode_image_rgb(ipath, page, 28u, max_dim, &dw, &dh, err, sizeof(err));
        if (!rgb) {
            fprintf(stderr, "pr_vision_decode_image_rgb failed: %s\n", err);
            return 1;
        }
        FILE *of = fopen(opath, "wb");
        if (!of) { free(rgb); return 1; }
        fwrite(rgb, 1, (size_t)dw * dh * 3u, of);
        fclose(of);
        free(rgb);
        printf("[vision decode] %s -> %ux%u\n", ipath, dw, dh);
        return 0;
    }

    if (strcmp(argv[1], "image") == 0 && argc >= 6) {
        const char *vbin = argv[2];
        const char *ipath = argv[3];
        int page = atoi(argv[4]);
        uint32_t max_dim = (uint32_t)atoi(argv[5]);

        if (!pr_vision_encode_image(vbin, ipath, page, max_dim, &res, err, sizeof(err))) {
            fprintf(stderr, "pr_vision_encode_image failed: %s\n", err);
            return 1;
        }

        size_t total = (size_t)res.n_merged * res.lm_dim;
        double sum_sq = 0.0;
        float mn = 1e30f, mx = -1e30f;
        for (size_t i = 0; i < total; i++) {
            float v = res.embeddings[i];
            if (!isfinite(v)) {
                fprintf(stderr, "FAIL: non-finite vision embedding at %zu\n", i);
                pr_vision_result_free(&res);
                return 1;
            }
            sum_sq += (double)v * v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        /* Validate exact token grid counts */
        uint32_t n_img = 0, n_brk = 0, n_end = 0;
        for (uint32_t i = 0; i < res.n_tokens; i++) {
            if (res.tokens[i] == PR_IMG_TOKEN_ID) n_img++;
            else if (res.tokens[i] == PR_IMG_BREAK_TOKEN_ID) n_brk++;
            else if (res.tokens[i] == PR_IMG_END_TOKEN_ID) n_end++;
        }
        if (n_img != res.n_merged || n_brk != res.grid_h - 1u || n_end != 1u ||
            res.tokens[res.n_tokens - 1u] != PR_IMG_END_TOKEN_ID) {
            fprintf(stderr, "FAIL: invalid token grid (img=%u brk=%u end=%u)\n", n_img, n_brk, n_end);
            pr_vision_result_free(&res);
            return 1;
        }

        double rms = sqrt(sum_sq / (double)total);
        printf("[vision image] %s -> %ux%u (grid %ux%u = %u merged, %u toks) rms=%.4f range=[%.3f, %.3f] in %.1f ms\n",
               ipath, res.img_w, res.img_h, res.grid_w, res.grid_h,
               res.n_merged, res.n_tokens, rms, mn, mx, res.encode_ms);
        pr_vision_result_free(&res);
        return 0;
    }

    fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    return 2;
}
