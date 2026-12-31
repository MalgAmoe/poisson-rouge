/*
 * Native On-Demand Pixtral Vision Encoder (Objective-C ARC + Metal + ImageIO/CoreGraphics)
 *
 * - Runtime-compiles shaders/vision_kernels.metal (zero dependency on xcrun metal CLI).
 * - Decodes PNG/JPEG/WebP/HEIC via ImageIO or PDF pages via CGPDFDocument.
 * - Streams vision.bin one ViT layer (~105 MiB) at a time into a single reusable
 *   Metal weight staging buffer, keeping peak RAM ~160 MiB and steady-state RAM 0 MiB.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>

#include "vision.h"
#include "model_format.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

typedef struct {
    uint32_t M, N, K, add_residual, w_offset_elems;
} VisGemmParams;

typedef struct {
    uint32_t N, D;
    float    eps;
    uint32_t w_offset_elems;
} VisRmsParams;

typedef struct {
    uint32_t h_p, w_p, n_heads, head_dim;
    float    theta;
} VisRopeParams;

typedef struct {
    uint32_t N, n_heads, head_dim;
    float    scale;
} VisAttnParams;

typedef struct {
    uint32_t h_p, w_p, D, s;
} VisMergeParams;

static double now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
}

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static bool pread_all(int fd, void *dst, size_t nbytes, uint64_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, (off_t)(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += (size_t)r;
    }
    return true;
}

static const PrTensorEntry *find_tensor(const PrTensorEntry *entries, uint32_t n, const char *name) {
    /* Binary search — entries in PRTK are sorted lexicographically by name */
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        int cmp = strcmp(entries[mid].name, name);
        if (cmp == 0) return &entries[mid];
        if (cmp < 0) lo = mid + 1u;
        else hi = mid;
    }
    return NULL;
}

static bool load_tensor_into(
    int fd, uint64_t payload_off, const PrTensorEntry *entries, uint32_t n_entries,
    const char *name, uint8_t *staging, size_t staging_cap, size_t *io_cursor,
    uint32_t *out_elem_offset, char *err_buf, size_t err_cap
) {
    const PrTensorEntry *e = find_tensor(entries, n_entries, name);
    if (!e) {
        set_err(err_buf, err_cap, "vision.bin missing tensor '%s'", name);
        return false;
    }
    if (e->dtype != PR_DTYPE_BF16) {
        set_err(err_buf, err_cap, "vision.bin tensor '%s' expected BF16, got dtype %u", name, e->dtype);
        return false;
    }
    size_t aligned = (*io_cursor + 63u) & ~(size_t)63u;
    if (aligned + (size_t)e->nbytes > staging_cap) {
        set_err(err_buf, err_cap, "vision weight staging overflow loading '%s'", name);
        return false;
    }
    if (!pread_all(fd, staging + aligned, (size_t)e->nbytes, payload_off + e->offset)) {
        set_err(err_buf, err_cap, "pread failed for '%s'", name);
        return false;
    }
    *out_elem_offset = (uint32_t)(aligned / sizeof(uint16_t));
    *io_cursor = aligned + (size_t)e->nbytes;
    return true;
}

static NSString *load_vision_shader_source(void) {
    const char *candidates[] = {
        "shaders/vision_kernels.metal",
        "../shaders/vision_kernels.metal",
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        NSString *p = [NSString stringWithUTF8String:candidates[i]];
        NSString *src = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:nil];
        if (src) return src;
    }
    /* Fallback relative to executable path (e.g. build/poisson_rouge -> ../shaders/) */
    NSString *exe = [[NSBundle mainBundle] executablePath];
    if (exe) {
        NSString *dir = [exe stringByDeletingLastPathComponent];
        NSString *p = [[dir stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"shaders/vision_kernels.metal"];
        NSString *src = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:nil];
        if (src) return src;
    }
    return nil;
}

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, char *err_buf, size_t err_cap
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        set_err(err_buf, err_cap, "Metal function '%s' not found", [name UTF8String]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        set_err(err_buf, err_cap, "Metal PSO '%s' failed: %s",
                [name UTF8String], err ? [[err localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    return pso;
}

/* Compute target resized dimensions (multiples of unit = patch_size * merge_size, <= max_dim) */
static void compute_target_dims(
    uint32_t src_w, uint32_t src_h, uint32_t unit, uint32_t max_dim,
    uint32_t *out_w, uint32_t *out_h
) {
    if (max_dim < unit) max_dim = unit;
    max_dim = (max_dim / unit) * unit;
    if (max_dim < unit) max_dim = unit;

    double w = (double)src_w;
    double h = (double)src_h;
    double longest = (w > h) ? w : h;
    if (longest > (double)max_dim) {
        double scale = (double)max_dim / longest;
        w *= scale;
        h *= scale;
    }
    uint32_t tw = (uint32_t)ceil(w / (double)unit) * unit;
    uint32_t th = (uint32_t)ceil(h / (double)unit) * unit;
    if (tw < unit) tw = unit;
    if (th < unit) th = unit;
    if (tw > max_dim) tw = max_dim;
    if (th > max_dim) th = max_dim;
    *out_w = tw;
    *out_h = th;
}

static bool is_pdf_path(const char *path) {
    size_t n = strlen(path);
    return (n >= 4 && strcasecmp(path + n - 4, ".pdf") == 0);
}

/* Decode image or PDF page directly into a resized RGBA8 buffer and convert to RGB8 */
static uint8_t *decode_and_resize_to_rgb(
    const char *path, int pdf_page, uint32_t unit, uint32_t max_dim,
    uint32_t *out_w, uint32_t *out_h, char *err_buf, size_t err_cap
) {
    NSString *nsPath = [NSString stringWithUTF8String:path];
    NSURL *url = [NSURL fileURLWithPath:nsPath];
    if (!url) {
        set_err(err_buf, err_cap, "invalid path '%s'", path);
        return NULL;
    }

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();

    uint32_t tw = 0, th = 0;
    uint8_t *rgba = NULL;

    if (is_pdf_path(path)) {
        CGPDFDocumentRef pdf = CGPDFDocumentCreateWithURL((__bridge CFURLRef)url);
        if (!pdf) {
            CGColorSpaceRelease(cs);
            set_err(err_buf, err_cap, "failed to open PDF '%s'", path);
            return NULL;
        }
        size_t total_pages = CGPDFDocumentGetNumberOfPages(pdf);
        if (total_pages == 0) {
            CGPDFDocumentRelease(pdf);
            CGColorSpaceRelease(cs);
            set_err(err_buf, err_cap, "PDF '%s' has 0 pages", path);
            return NULL;
        }
        size_t pno = (pdf_page < 1) ? 1u : (size_t)pdf_page;
        if (pno > total_pages) pno = total_pages;
        CGPDFPageRef page = CGPDFDocumentGetPage(pdf, pno);
        CGRect media = CGPDFPageGetBoxRect(page, kCGPDFMediaBox);
        int rot = ((CGPDFPageGetRotationAngle(page) % 360) + 360) % 360;
        double eff_w = (rot == 90 || rot == 270) ? media.size.height : media.size.width;
        double eff_h = (rot == 90 || rot == 270) ? media.size.width  : media.size.height;
        /* Render PDFs at high readability (~2x points up to max_dim) */
        uint32_t src_w = (uint32_t)fmax(1.0, round(eff_w * 2.0));
        uint32_t src_h = (uint32_t)fmax(1.0, round(eff_h * 2.0));
        compute_target_dims(src_w, src_h, unit, max_dim, &tw, &th);

        rgba = calloc((size_t)tw * th * 4u, 1);
        if (rgba) {
            CGBitmapInfo bi = (CGBitmapInfo)kCGImageAlphaPremultipliedLast | (CGBitmapInfo)kCGBitmapByteOrder32Big;
            CGContextRef ctx = CGBitmapContextCreate(rgba, tw, th, 8, (size_t)tw * 4u, cs, bi);
            if (ctx) {
                CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
                CGContextFillRect(ctx, CGRectMake(0, 0, tw, th));
                CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
                CGAffineTransform xform = CGPDFPageGetDrawingTransform(
                    page, kCGPDFMediaBox, CGRectMake(0, 0, eff_w, eff_h), 0, true);
                CGContextScaleCTM(ctx, (CGFloat)tw / (CGFloat)eff_w, (CGFloat)th / (CGFloat)eff_h);
                CGContextConcatCTM(ctx, xform);
                CGContextDrawPDFPage(ctx, page);
                CGContextRelease(ctx);
            } else {
                free(rgba);
                rgba = NULL;
            }
        }
        CGPDFDocumentRelease(pdf);
    } else {
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
        if (!src) {
            CGColorSpaceRelease(cs);
            set_err(err_buf, err_cap, "failed to open image '%s'", path);
            return NULL;
        }
        int orient = 1;
        CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
        if (props) {
            CFNumberRef onum = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyOrientation);
            if (onum) CFNumberGetValue(onum, kCFNumberIntType, &orient);
            CFRelease(props);
        }
        if (orient < 1 || orient > 8) orient = 1;

        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) {
            CGColorSpaceRelease(cs);
            set_err(err_buf, err_cap, "failed to decode image '%s'", path);
            return NULL;
        }
        uint32_t raw_w = (uint32_t)CGImageGetWidth(img);
        uint32_t raw_h = (uint32_t)CGImageGetHeight(img);
        if (raw_w == 0 || raw_h == 0) {
            CGImageRelease(img);
            CGColorSpaceRelease(cs);
            set_err(err_buf, err_cap, "image '%s' has empty dimensions", path);
            return NULL;
        }
        bool swapped = (orient >= 5 && orient <= 8);
        uint32_t src_w = swapped ? raw_h : raw_w;
        uint32_t src_h = swapped ? raw_w : raw_h;
        compute_target_dims(src_w, src_h, unit, max_dim, &tw, &th);
        rgba = calloc((size_t)tw * th * 4u, 1);
        if (rgba) {
            CGBitmapInfo bi = (CGBitmapInfo)kCGImageAlphaPremultipliedLast | (CGBitmapInfo)kCGBitmapByteOrder32Big;
            CGContextRef ctx = CGBitmapContextCreate(rgba, tw, th, 8, (size_t)tw * 4u, cs, bi);
            if (ctx) {
                /* White background for transparent PNGs */
                CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
                CGContextFillRect(ctx, CGRectMake(0, 0, tw, th));
                CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
                CGFloat W = (CGFloat)tw, H = (CGFloat)th;
                CGRect draw_rect = swapped ? CGRectMake(0, 0, H, W) : CGRectMake(0, 0, W, H);
                switch (orient) {
                    case 2: /* Flip H */
                        CGContextTranslateCTM(ctx, W, 0);
                        CGContextScaleCTM(ctx, -1.0, 1.0);
                        break;
                    case 3: /* 180 deg */
                        CGContextTranslateCTM(ctx, W, H);
                        CGContextRotateCTM(ctx, M_PI);
                        break;
                    case 4: /* Flip V */
                        CGContextTranslateCTM(ctx, 0, H);
                        CGContextScaleCTM(ctx, 1.0, -1.0);
                        break;
                    case 5: /* Transpose (LeftTop) */
                        CGContextTranslateCTM(ctx, W, H);
                        CGContextScaleCTM(ctx, 1.0, -1.0);
                        CGContextRotateCTM(ctx, M_PI_2);
                        break;
                    case 6: /* 90 deg CW (RightTop — standard phone portrait) */
                        CGContextTranslateCTM(ctx, 0, H);
                        CGContextRotateCTM(ctx, -M_PI_2);
                        break;
                    case 7: /* Transverse (RightBottom) */
                        CGContextScaleCTM(ctx, 1.0, -1.0);
                        CGContextRotateCTM(ctx, -M_PI_2);
                        break;
                    case 8: /* 90 deg CCW (LeftBottom) */
                        CGContextTranslateCTM(ctx, W, 0);
                        CGContextRotateCTM(ctx, M_PI_2);
                        break;
                    default:
                        break;
                }
                CGContextDrawImage(ctx, draw_rect, img);
                CGContextRelease(ctx);
            } else {
                free(rgba);
                rgba = NULL;
            }
        }
        CGImageRelease(img);
    }
    CGColorSpaceRelease(cs);

    if (!rgba) {
        set_err(err_buf, err_cap, "out of memory decoding '%s'", path);
        return NULL;
    }

    uint8_t *rgb = malloc((size_t)tw * th * 3u);
    if (!rgb) {
        free(rgba);
        set_err(err_buf, err_cap, "out of memory allocating RGB buffer");
        return NULL;
    }
    size_t npix = (size_t)tw * th;
    for (size_t i = 0; i < npix; i++) {
        rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
        rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
        rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
    }
    free(rgba);
    *out_w = tw;
    *out_h = th;
    return rgb;
}

uint8_t *pr_vision_decode_image_rgb(
    const char *path,
    int         pdf_page,
    uint32_t    unit,
    uint32_t    max_dim,
    uint32_t   *out_w,
    uint32_t   *out_h,
    char       *err_buf,
    size_t      err_cap
) {
    return decode_and_resize_to_rgb(path, pdf_page, unit, max_dim, out_w, out_h, err_buf, err_cap);
}

static uint8_t *resize_rgb_bilinear(
    const uint8_t *src, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh
) {
    uint8_t *dst = malloc((size_t)dw * dh * 3u);
    if (!dst) return NULL;
    for (uint32_t y = 0; y < dh; y++) {
        float sy = ((float)y + 0.5f) * (float)sh / (float)dh - 0.5f;
        int y0 = (int)floorf(sy);
        int y1 = y0 + 1;
        float fy = sy - (float)y0;
        if (y0 < 0) y0 = 0;
        if (y1 >= (int)sh) y1 = (int)sh - 1;
        for (uint32_t x = 0; x < dw; x++) {
            float sx = ((float)x + 0.5f) * (float)sw / (float)dw - 0.5f;
            int x0 = (int)floorf(sx);
            int x1 = x0 + 1;
            float fx = sx - (float)x0;
            if (x0 < 0) x0 = 0;
            if (x1 >= (int)sw) x1 = (int)sw - 1;
            const uint8_t *p00 = src + ((size_t)y0 * sw + (size_t)x0) * 3u;
            const uint8_t *p01 = src + ((size_t)y0 * sw + (size_t)x1) * 3u;
            const uint8_t *p10 = src + ((size_t)y1 * sw + (size_t)x0) * 3u;
            const uint8_t *p11 = src + ((size_t)y1 * sw + (size_t)x1) * 3u;
            uint8_t *o = dst + ((size_t)y * dw + (size_t)x) * 3u;
            for (int c = 0; c < 3; c++) {
                float top = (1.0f - fx) * p00[c] + fx * p01[c];
                float bot = (1.0f - fx) * p10[c] + fx * p11[c];
                float val = (1.0f - fy) * top + fy * bot;
                int iv = (int)lroundf(val);
                o[c] = (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
            }
        }
    }
    return dst;
}

static void encode_gemm(
    id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
    id<MTLBuffer> A, id<MTLBuffer> W, id<MTLBuffer> C,
    uint32_t M, uint32_t N, uint32_t K, uint32_t add_res, uint32_t w_off_elems
) {
    VisGemmParams gp = { M, N, K, add_res, w_off_elems };
    [enc setComputePipelineState:pso];
    [enc setBuffer:A offset:0 atIndex:0];
    [enc setBuffer:W offset:0 atIndex:1];
    [enc setBuffer:C offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    MTLSize tg  = MTLSizeMake(128, 1, 1);
    MTLSize tgs = MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1);
    [enc dispatchThreadgroups:tgs threadsPerThreadgroup:tg];
}

static void encode_rmsnorm(
    id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
    id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> Y,
    uint32_t N, uint32_t D, float eps, uint32_t w_off_elems
) {
    VisRmsParams rp = { N, D, eps, w_off_elems };
    [enc setComputePipelineState:pso];
    [enc setBuffer:X offset:0 atIndex:0];
    [enc setBuffer:W offset:0 atIndex:1];
    [enc setBuffer:Y offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static bool run_metal_vision(
    int fd, const PrTrunkHeader *hdr, const PrTensorEntry *entries,
    const uint8_t *rgb, uint32_t tw, uint32_t th,
    uint32_t v_dim, uint32_t lm_dim, uint32_t n_layers, uint32_t n_heads,
    uint32_t head_dim, uint32_t patch_size, uint32_t merge_size, uint32_t inter_dim,
    double t0, PrVisionResult *out, char *err_buf, size_t err_cap
) {
    const uint32_t h_p = th / patch_size;
    const uint32_t w_p = tw / patch_size;
    const uint32_t N   = h_p * w_p;
    const uint32_t h_m = h_p / merge_size;
    const uint32_t w_m = w_p / merge_size;
    const uint32_t M   = h_m * w_m;
    const uint32_t patch_elems = 3u * patch_size * patch_size;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_err(err_buf, err_cap, "Metal device unavailable");
            return false;
        }
        NSString *src = load_vision_shader_source();
        if (!src) {
            set_err(err_buf, err_cap, "cannot load shaders/vision_kernels.metal");
            return false;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            set_err(err_buf, err_cap, "Metal vision shader compile failed: %s",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        id<MTLComputePipelineState> pso_gemm   = make_pso(dev, lib, @"vis_bf16_gemm",    err_buf, err_cap);
        id<MTLComputePipelineState> pso_rms    = make_pso(dev, lib, @"vis_rmsnorm",      err_buf, err_cap);
        id<MTLComputePipelineState> pso_rope   = make_pso(dev, lib, @"vis_rope_2d",      err_buf, err_cap);
        id<MTLComputePipelineState> pso_mha    = make_pso(dev, lib, @"vis_mha",          err_buf, err_cap);
        id<MTLComputePipelineState> pso_swiglu = make_pso(dev, lib, @"vis_swiglu",       err_buf, err_cap);
        id<MTLComputePipelineState> pso_unfold = make_pso(dev, lib, @"vis_patch_unfold", err_buf, err_cap);
        id<MTLComputePipelineState> pso_gelu   = make_pso(dev, lib, @"vis_gelu_tanh",    err_buf, err_cap);
        if (!pso_gemm || !pso_rms || !pso_rope || !pso_mha || !pso_swiglu || !pso_unfold || !pso_gelu) {
            return false;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            set_err(err_buf, err_cap, "failed to create Metal command queue");
            return false;
        }

        /* Single reusable staging buffer sized for 1 ViT layer (~105 MiB) */
        size_t layer_bytes = (4u * (size_t)v_dim * v_dim + 3u * (size_t)inter_dim * v_dim + 2u * v_dim) * 2u + 4096u;
        size_t tail_bytes  = ((size_t)v_dim * v_dim * merge_size * merge_size +
                              (size_t)lm_dim * v_dim + (size_t)lm_dim * lm_dim + v_dim) * 2u + 4096u;
        size_t staging_cap = (layer_bytes > tail_bytes ? layer_bytes : tail_bytes) + 65536u;

        id<MTLBuffer> w_stage  = [dev newBufferWithLength:staging_cap options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_pat  = [dev newBufferWithLength:(size_t)N * patch_elems * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x    = [dev newBufferWithLength:(size_t)N * v_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_norm = [dev newBufferWithLength:(size_t)N * v_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_q    = [dev newBufferWithLength:(size_t)N * v_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_k    = [dev newBufferWithLength:(size_t)N * v_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_v    = [dev newBufferWithLength:(size_t)N * v_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_attn = [dev newBufferWithLength:(size_t)N * v_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_gate = [dev newBufferWithLength:(size_t)N * inter_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_up   = [dev newBufferWithLength:(size_t)N * inter_dim * sizeof(float) options:MTLResourceStorageModePrivate];

        size_t merge_in_bytes = (size_t)M * v_dim * merge_size * merge_size * sizeof(float);
        size_t out_bytes      = (size_t)M * lm_dim * sizeof(float);
        id<MTLBuffer> buf_unf  = [dev newBufferWithLength:merge_in_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_mrg  = [dev newBufferWithLength:(size_t)M * v_dim * sizeof(float) options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_hid  = [dev newBufferWithLength:out_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> buf_out  = [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

        if (!w_stage || !buf_pat || !buf_x || !buf_norm || !buf_q || !buf_k || !buf_v ||
            !buf_attn || !buf_gate || !buf_up || !buf_unf || !buf_mrg || !buf_hid || !buf_out) {
            set_err(err_buf, err_cap, "failed allocating Metal buffers for vision encoder");
            return false;
        }

        /* Extract & CLIP-normalize patches into buf_pat[N, 3 * 14 * 14] */
        static const float kMean[3] = { 0.48145466f, 0.4578275f,  0.40821073f };
        static const float kStd[3]  = { 0.26862954f, 0.26130258f, 0.27577711f };
        float *pat = (float *)[buf_pat contents];
        for (uint32_t pr = 0; pr < h_p; pr++) {
            for (uint32_t pc = 0; pc < w_p; pc++) {
                float *dst = pat + (size_t)(pr * w_p + pc) * patch_elems;
                for (uint32_t ch = 0; ch < 3u; ch++) {
                    float inv_std = 1.0f / kStd[ch];
                    float mean_c  = kMean[ch];
                    for (uint32_t dy = 0; dy < patch_size; dy++) {
                        uint32_t y = pr * patch_size + dy;
                        for (uint32_t dx = 0; dx < patch_size; dx++) {
                            uint32_t x = pc * patch_size + dx;
                            float px = (float)rgb[((size_t)y * tw + x) * 3u + ch] * (1.0f / 255.0f);
                            dst[(ch * patch_size + dy) * patch_size + dx] = (px - mean_c) * inv_std;
                        }
                    }
                }
            }
        }

        uint8_t *stg = (uint8_t *)[w_stage contents];

        /* Stem: patch_conv + ln_pre */
        {
            size_t cur = 0;
            uint32_t off_conv = 0, off_lnpre = 0;
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors,
                                  "vision_encoder.patch_conv.weight", stg, staging_cap, &cur, &off_conv, err_buf, err_cap) ||
                !load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors,
                                  "vision_encoder.ln_pre.weight", stg, staging_cap, &cur, &off_lnpre, err_buf, err_cap)) {
                return false;
            }
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gemm(enc, pso_gemm, buf_pat, w_stage, buf_norm, N, v_dim, patch_elems, 0u, off_conv);
            encode_rmsnorm(enc, pso_rms, buf_norm, w_stage, buf_x, N, v_dim, 1e-5f, off_lnpre);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                set_err(err_buf, err_cap, "Metal stem command buffer failed");
                return false;
            }
        }

        /* Stream all ViT layers (one ~105 MiB layer in RAM at a time) */
        for (uint32_t L = 0; L < n_layers; L++) {
            size_t cur = 0;
            char kname[128];
            uint32_t off_an = 0, off_wq = 0, off_wk = 0, off_wv = 0, off_wo = 0;
            uint32_t off_fn = 0, off_w1 = 0, off_w2 = 0, off_w3 = 0;

            snprintf(kname, sizeof(kname), "vision_encoder.transformer.layers.%u.attention_norm.weight", L);
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors, kname, stg, staging_cap, &cur, &off_an, err_buf, err_cap)) return false;
            snprintf(kname, sizeof(kname), "vision_encoder.transformer.layers.%u.attention.wq.weight", L);
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors, kname, stg, staging_cap, &cur, &off_wq, err_buf, err_cap)) return false;
            snprintf(kname, sizeof(kname), "vision_encoder.transformer.layers.%u.attention.wk.weight", L);
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors, kname, stg, staging_cap, &cur, &off_wk, err_buf, err_cap)) return false;
            snprintf(kname, sizeof(kname), "vision_encoder.transformer.layers.%u.attention.wv.weight", L);
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors, kname, stg, staging_cap, &cur, &off_wv, err_buf, err_cap)) return false;
            snprintf(kname, sizeof(kname), "vision_encoder.transformer.layers.%u.attention.wo.weight", L);
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors, kname, stg, staging_cap, &cur, &off_wo, err_buf, err_cap)) return false;
            snprintf(kname, sizeof(kname), "vision_encoder.transformer.layers.%u.ffn_norm.weight", L);
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors, kname, stg, staging_cap, &cur, &off_fn, err_buf, err_cap)) return false;
            snprintf(kname, sizeof(kname), "vision_encoder.transformer.layers.%u.feed_forward.w1.weight", L);
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors, kname, stg, staging_cap, &cur, &off_w1, err_buf, err_cap)) return false;
            snprintf(kname, sizeof(kname), "vision_encoder.transformer.layers.%u.feed_forward.w2.weight", L);
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors, kname, stg, staging_cap, &cur, &off_w2, err_buf, err_cap)) return false;
            snprintf(kname, sizeof(kname), "vision_encoder.transformer.layers.%u.feed_forward.w3.weight", L);
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors, kname, stg, staging_cap, &cur, &off_w3, err_buf, err_cap)) return false;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            encode_rmsnorm(enc, pso_rms, buf_x, w_stage, buf_norm, N, v_dim, 1e-5f, off_an);
            encode_gemm(enc, pso_gemm, buf_norm, w_stage, buf_q, N, v_dim, v_dim, 0u, off_wq);
            encode_gemm(enc, pso_gemm, buf_norm, w_stage, buf_k, N, v_dim, v_dim, 0u, off_wk);
            encode_gemm(enc, pso_gemm, buf_norm, w_stage, buf_v, N, v_dim, v_dim, 0u, off_wv);

            VisRopeParams rp = { h_p, w_p, n_heads, head_dim, 10000.0f };
            [enc setComputePipelineState:pso_rope];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBuffer:buf_k offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(head_dim / 2u, n_heads, N)
                 threadsPerThreadgroup:MTLSizeMake(MIN(head_dim / 2u, 64u), 1, 1)];

            VisAttnParams ap = { N, n_heads, head_dim, 1.0f / sqrtf((float)head_dim) };
            [enc setComputePipelineState:pso_mha];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBuffer:buf_k offset:0 atIndex:1];
            [enc setBuffer:buf_v offset:0 atIndex:2];
            [enc setBuffer:buf_attn offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N, n_heads, 1)
                 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            encode_gemm(enc, pso_gemm, buf_attn, w_stage, buf_x, N, v_dim, v_dim, 1u, off_wo);

            encode_rmsnorm(enc, pso_rms, buf_x, w_stage, buf_norm, N, v_dim, 1e-5f, off_fn);
            encode_gemm(enc, pso_gemm, buf_norm, w_stage, buf_gate, N, inter_dim, v_dim, 0u, off_w1);
            encode_gemm(enc, pso_gemm, buf_norm, w_stage, buf_up,   N, inter_dim, v_dim, 0u, off_w3);

            uint32_t ffn_cnt = N * inter_dim;
            [enc setComputePipelineState:pso_swiglu];
            [enc setBuffer:buf_gate offset:0 atIndex:0];
            [enc setBuffer:buf_up   offset:0 atIndex:1];
            [enc setBytes:&ffn_cnt length:sizeof(ffn_cnt) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(ffn_cnt, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_gemm(enc, pso_gemm, buf_gate, w_stage, buf_x, N, v_dim, inter_dim, 1u, off_w2);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                set_err(err_buf, err_cap, "Metal vision layer %u failed", L);
                return false;
            }
        }

        /* Tail: pre_mm_projector_norm -> patch_merger -> vision_language_adapter (GELU-tanh) */
        {
            size_t cur = 0;
            uint32_t off_prenorm = 0, off_merge = 0, off_win = 0, off_wout = 0;
            if (!load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors,
                                  "pre_mm_projector_norm.weight", stg, staging_cap, &cur, &off_prenorm, err_buf, err_cap) ||
                !load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors,
                                  "patch_merger.merging_layer.weight", stg, staging_cap, &cur, &off_merge, err_buf, err_cap) ||
                !load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors,
                                  "vision_language_adapter.w_in.weight", stg, staging_cap, &cur, &off_win, err_buf, err_cap) ||
                !load_tensor_into(fd, hdr->payload_offset, entries, hdr->n_tensors,
                                  "vision_language_adapter.w_out.weight", stg, staging_cap, &cur, &off_wout, err_buf, err_cap)) {
                return false;
            }

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            encode_rmsnorm(enc, pso_rms, buf_x, w_stage, buf_norm, N, v_dim, 1e-5f, off_prenorm);

            VisMergeParams mp = { h_p, w_p, v_dim, merge_size };
            uint32_t merge_in_dim = v_dim * merge_size * merge_size;
            [enc setComputePipelineState:pso_unfold];
            [enc setBuffer:buf_norm offset:0 atIndex:0];
            [enc setBuffer:buf_unf  offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(merge_in_dim, M, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_gemm(enc, pso_gemm, buf_unf, w_stage, buf_mrg, M, v_dim, merge_in_dim, 0u, off_merge);
            encode_gemm(enc, pso_gemm, buf_mrg, w_stage, buf_hid, M, lm_dim, v_dim, 0u, off_win);

            uint32_t hid_cnt = M * lm_dim;
            [enc setComputePipelineState:pso_gelu];
            [enc setBuffer:buf_hid offset:0 atIndex:0];
            [enc setBytes:&hid_cnt length:sizeof(hid_cnt) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(hid_cnt, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_gemm(enc, pso_gemm, buf_hid, w_stage, buf_out, M, lm_dim, lm_dim, 0u, off_wout);

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                set_err(err_buf, err_cap, "Metal vision projector failed");
                return false;
            }
        }

        /* Copy output embeddings + build Mistral [IMG]/[IMG_BREAK]/[IMG_END] token grid */
        float *embs = malloc(out_bytes);
        uint32_t n_toks = h_m * (w_m + 1u);
        uint32_t *toks = malloc((size_t)n_toks * sizeof(uint32_t));
        if (!embs || !toks) {
            free(embs);
            free(toks);
            set_err(err_buf, err_cap, "out of memory allocating vision output");
            return false;
        }
        memcpy(embs, [buf_out contents], out_bytes);

        uint32_t ti = 0;
        for (uint32_t mr = 0; mr < h_m; mr++) {
            for (uint32_t mc = 0; mc < w_m; mc++) {
                toks[ti++] = PR_IMG_TOKEN_ID;
            }
            toks[ti++] = (mr + 1u < h_m) ? PR_IMG_BREAK_TOKEN_ID : PR_IMG_END_TOKEN_ID;
        }

        out->embeddings = embs;
        out->tokens     = toks;
        out->n_merged   = M;
        out->n_tokens   = n_toks;
        out->lm_dim     = lm_dim;
        out->img_w      = tw;
        out->img_h      = th;
        out->grid_h     = h_m;
        out->grid_w     = w_m;
        out->encode_ms  = now_ms() - t0;
        return true;
    }
}

bool pr_vision_encode_rgb(
    const char     *vision_bin_path,
    const uint8_t  *rgb,
    uint32_t        width,
    uint32_t        height,
    uint32_t        max_dim,
    PrVisionResult *out,
    char           *err_buf,
    size_t          err_cap
) {
    if (!vision_bin_path || !rgb || width == 0 || height == 0 || !out) {
        set_err(err_buf, err_cap, "invalid arguments to pr_vision_encode_rgb");
        return false;
    }
    memset(out, 0, sizeof(*out));
    double t0 = now_ms();

    /* 1. Open vision.bin and parse PRTK header + tensor table */
    int fd = open(vision_bin_path, O_RDONLY);
    if (fd < 0) {
        set_err(err_buf, err_cap, "cannot open vision.bin '%s': %s", vision_bin_path, strerror(errno));
        return false;
    }

    PrTrunkHeader hdr;
    if (!pread_all(fd, &hdr, sizeof(hdr), 0) || hdr.magic != PR_TRUNK_MAGIC || hdr.n_tensors == 0) {
        close(fd);
        set_err(err_buf, err_cap, "invalid vision.bin header in '%s'", vision_bin_path);
        return false;
    }

    const uint32_t v_dim       = hdr.dim;                /* 2048 */
    const uint32_t lm_dim      = hdr.vocab_size;         /* 3072 */
    const uint32_t n_layers    = hdr.n_blocks;           /* 30 */
    const uint32_t n_heads     = hdr.num_experts;        /* 16 */
    const uint32_t patch_size  = hdr.top_k;              /* 14 */
    const uint32_t merge_size  = hdr.expert_latent_dim;  /* 2 */
    const uint32_t inter_dim   = hdr.expert_hidden_dim;  /* 6144 */
    const uint32_t max_img_cfg = hdr.expert_stride;      /* 1540 */
    const uint32_t head_dim    = v_dim / n_heads;        /* 128 */
    const uint32_t unit        = patch_size * merge_size;/* 28 */

    if (v_dim == 0 || lm_dim == 0 || n_layers == 0 || n_heads == 0 || patch_size == 0 || merge_size == 0 || head_dim > 128) {
        close(fd);
        set_err(err_buf, err_cap, "unsupported vision.bin geometry (dim=%u heads=%u head_dim=%u)", v_dim, n_heads, head_dim);
        return false;
    }

    PrTensorEntry *entries = malloc((size_t)hdr.n_tensors * sizeof(PrTensorEntry));
    if (!entries || !pread_all(fd, entries, (size_t)hdr.n_tensors * sizeof(PrTensorEntry), sizeof(hdr))) {
        free(entries);
        close(fd);
        set_err(err_buf, err_cap, "failed reading vision.bin tensor table");
        return false;
    }

    /* 2. Resize RGB if needed so width/height are multiples of unit and <= max_dim */
    uint32_t eff_max = (max_dim == 0) ? 896u : max_dim;
    if (eff_max > max_img_cfg) eff_max = max_img_cfg;
    uint32_t tw = width, th = height;
    uint8_t *owned_rgb = NULL;
    if ((width % unit) != 0 || (height % unit) != 0 || width > eff_max || height > eff_max) {
        compute_target_dims(width, height, unit, eff_max, &tw, &th);
        owned_rgb = resize_rgb_bilinear(rgb, width, height, tw, th);
        if (!owned_rgb) {
            free(entries);
            close(fd);
            set_err(err_buf, err_cap, "out of memory resizing RGB image");
            return false;
        }
        rgb = owned_rgb;
    }

    bool ok = run_metal_vision(fd, &hdr, entries, rgb, tw, th,
                               v_dim, lm_dim, n_layers, n_heads, head_dim,
                               patch_size, merge_size, inter_dim,
                               t0, out, err_buf, err_cap);

    free(owned_rgb);
    free(entries);
    close(fd);
    return ok;
}

bool pr_vision_encode_image(
    const char     *vision_bin_path,
    const char     *image_path,
    int             pdf_page,
    uint32_t        max_dim,
    PrVisionResult *out,
    char           *err_buf,
    size_t          err_cap
) {
    if (!vision_bin_path || !image_path || !out) {
        set_err(err_buf, err_cap, "invalid arguments to pr_vision_encode_image");
        return false;
    }
    uint32_t eff_max = (max_dim == 0) ? 896u : max_dim;
    if (eff_max > 1540u) eff_max = 1540u;

    uint32_t w = 0, h = 0;
    uint8_t *rgb = decode_and_resize_to_rgb(image_path, pdf_page, 28u, eff_max, &w, &h, err_buf, err_cap);
    if (!rgb) return false;

    bool ok = pr_vision_encode_rgb(vision_bin_path, rgb, w, h, eff_max, out, err_buf, err_cap);
    free(rgb);
    return ok;
}

void pr_vision_result_free(PrVisionResult *res) {
    if (!res) return;
    free(res->embeddings);
    free(res->tokens);
    memset(res, 0, sizeof(*res));
}
