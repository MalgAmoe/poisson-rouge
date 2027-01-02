// Poisson Rouge — Native macOS Platform, Metal 2D Renderer & CoreText Glyph Atlas
// Zero third-party dependencies: AppKit + QuartzCore (CAMetalLayer) + Metal + CoreText.

#import <Cocoa/Cocoa.h>
#import <CoreServices/CoreServices.h>
#import <CoreText/CoreText.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <PDFKit/PDFKit.h>
#import <QuartzCore/CAMetalLayer.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pr_platform.h"

#define PR_ATLAS_SIZE      2048
#define PR_GLYPH_TABLE_CAP 8192 /* power of 2 */
#define PR_MAX_EVENTS      256
#define PR_MAX_RECTS       65536
#define PR_INIT_RECT_CAP   4096
#define PR_INFLIGHT_FRAMES 3
#define PR_MAX_FRAME_IMGS  16
#define PR_FONT_CACHE_CAP  32

struct PrImage {
    id<MTLTexture> tex;
    int            w;
    int            h;
};

typedef struct {
    float viewport_size[2];
    float dpi_scale;
    float pad;
} UiUniforms;

typedef struct {
    uint64_t key; /* (font_kind << 48) | (px_10x << 32) | codepoint */
    bool     used;
    float    u0, v0, u1, v1;
    float    bx, by; /* bearing in logical points relative to baseline */
    float    w, h;   /* quad size in logical points */
    float    advance;
} GlyphEntry;

typedef struct {
    PrFontKind    kind;
    int           pt_10x;
    CTFontRef     ct_font;
    PrFontMetrics metrics;
} CachedFont;

@interface PrMetalView : NSView
@property (nonatomic, assign) PrPlatform *plat;
@end

@class PrAppDelegate;

struct PrPlatform {
    NSWindow                  *window;
    PrMetalView               *view;
    PrAppDelegate             *delegate;
    CAMetalLayer              *metal_layer;
    id<MTLDevice>              device;
    id<MTLCommandQueue>        queue;
    id<MTLRenderPipelineState> pipeline;
    id<MTLTexture>             atlas_tex;
    id<MTLTexture>             dummy_tex;
    id<MTLSamplerState>        atlas_sampler;
    id<MTLBuffer>              inst_buf[PR_INFLIGHT_FRAMES];
    size_t                     inst_buf_cap[PR_INFLIGHT_FRAMES];
    int                        inflight_idx;
    dispatch_semaphore_t       inflight_sem;
    id<MTLTexture>             offscreen_tex;
    id<MTLTexture>             frame_imgs[PR_MAX_FRAME_IMGS];
    int                        n_frame_imgs;
    bool                       headless;

    /* Glyph atlas shelf packer */
    int        shelf_x;
    int        shelf_y;
    int        shelf_h;
    GlyphEntry glyphs[PR_GLYPH_TABLE_CAP];

    /* CoreText font cache */
    CachedFont fonts[PR_FONT_CACHE_CAP];
    int        n_fonts;

    /* Per-frame instanced rect batch */
    PrRectInst *rects;
    size_t      n_rects;
    size_t      cap_rects;

    /* Input queue */
    PrEvent  events[PR_MAX_EVENTS];
    size_t   n_events;
    PrVec2   mouse_pos;
    bool     mouse_down[3];
    uint32_t mods;
    PrCursorKind cur_cursor;

    /* Viewport & timing (RAD-style num_frames_requested settle counter -> instant UI, 0% CPU idle) */
    PrVec2          viewport;
    float           dpi_scale;
    double          last_frame_t;
    bool            anim_requested;
    int             frames_requested;
    NSTimer        *anim_timer;
    PrFrameCallback on_frame;
    void           *userdata;
    PrQuitCallback  on_quit;
    void           *quit_userdata;
    bool            quit_ran;

    /* Async native folder picker state */
    bool            picker_open;
    bool            has_picked_folder;
    char            picked_folder[1024];

    /* Live macOS FSEvents watcher (0% idle CPU) */
    FSEventStreamRef fs_stream;
    bool             fs_dirty;
};

/* ---------- High-Res Time ---------- */

double pr_plat_time_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t ns = (mach_absolute_time() * tb.numer) / tb.denom;
    return (double)ns * 1e-9;
}

/* ---------- UTF-8 Decoder ---------- */

static uint32_t utf8_next(const char *s, size_t len, size_t *io_pos) {
    size_t i = *io_pos;
    if (i >= len) return 0;
    uint8_t c = (uint8_t)s[i++];
    uint32_t cp = c;
    if (c < 0x80u) {
        cp = c;
    } else if ((c & 0xE0u) == 0xC0u && i < len) {
        cp = ((uint32_t)(c & 0x1Fu) << 6) | ((uint32_t)s[i++] & 0x3Fu);
    } else if ((c & 0xF0u) == 0xE0u && i + 1 < len) {
        cp = ((uint32_t)(c & 0x0Fu) << 12) |
             (((uint32_t)s[i] & 0x3Fu) << 6) |
             ((uint32_t)s[i + 1] & 0x3Fu);
        i += 2;
    } else if ((c & 0xF8u) == 0xF0u && i + 2 < len) {
        cp = ((uint32_t)(c & 0x07u) << 18) |
             (((uint32_t)s[i] & 0x3Fu) << 12) |
             (((uint32_t)s[i + 1] & 0x3Fu) << 6) |
             ((uint32_t)s[i + 2] & 0x3Fu);
        i += 3;
    } else {
        cp = '?';
    }
    *io_pos = i;
    return cp;
}

/* ---------- CoreText Font & Retina Glyph Atlas ---------- */

static CachedFont *get_cached_font(PrPlatform *p, PrFontKind kind, float pt_size) {
    int pt10 = (int)lrintf(pt_size * 10.0f);
    if (pt10 < 70) pt10 = 70;
    for (int i = 0; i < p->n_fonts; i++) {
        if (p->fonts[i].kind == kind && p->fonts[i].pt_10x == pt10) {
            return &p->fonts[i];
        }
    }
    if (p->n_fonts >= PR_FONT_CACHE_CAP) return &p->fonts[0];

    CGFloat sz = (CGFloat)pt10 / 10.0;
    NSFont *nsfont = nil;
    if (kind == PR_FONT_MONO || kind == PR_FONT_MONO_BOLD) {
        NSFontWeight w = (kind == PR_FONT_MONO_BOLD) ? NSFontWeightSemibold : NSFontWeightRegular;
        nsfont = [NSFont monospacedSystemFontOfSize:sz weight:w];
        if (!nsfont) nsfont = [NSFont fontWithName:@"Menlo" size:sz];
    } else {
        NSFontWeight w = (kind == PR_FONT_UI_BOLD) ? NSFontWeightSemibold : NSFontWeightRegular;
        nsfont = [NSFont systemFontOfSize:sz weight:w];
    }
    CTFontRef cf = (__bridge CTFontRef)nsfont;
    CFRetain(cf);

    CachedFont *f = &p->fonts[p->n_fonts++];
    f->kind = kind;
    f->pt_10x = pt10;
    f->ct_font = cf;
    f->metrics.ascent = (float)CTFontGetAscent(cf);
    f->metrics.descent = (float)CTFontGetDescent(cf);
    float leading = (float)CTFontGetLeading(cf);
    f->metrics.line_height = ceilf(f->metrics.ascent + f->metrics.descent + leading + 3.0f);

    UniChar mch = 'M';
    CGGlyph mg = 0;
    CGSize madv = CGSizeZero;
    if (CTFontGetGlyphsForCharacters(cf, &mch, &mg, 1)) {
        CTFontGetAdvancesForGlyphs(cf, kCTFontOrientationHorizontal, &mg, &madv, 1);
    }
    f->metrics.mono_advance = (madv.width > 0.0) ? (float)madv.width : (pt_size * 0.6f);
    return f;
}

static uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static const GlyphEntry *get_or_rasterize_glyph(PrPlatform *p, CachedFont *f, uint32_t cp) {
    float scale = (p->dpi_scale > 0.5f) ? p->dpi_scale : 2.0f;
    uint64_t key = ((uint64_t)f->kind << 52) | ((uint64_t)(f->pt_10x & 0xFFFF) << 36) |
                   ((uint64_t)((int)lrintf(scale * 10.0f) & 0xFF) << 28) | (uint64_t)(cp & 0xFFFFFFFu);

    uint32_t mask = PR_GLYPH_TABLE_CAP - 1u;
    uint32_t idx = (uint32_t)(hash_u64(key) & mask);
    for (uint32_t probe = 0; probe < PR_GLYPH_TABLE_CAP; probe++) {
        GlyphEntry *e = &p->glyphs[(idx + probe) & mask];
        if (!e->used) {
            /* Rasterize glyph with CoreText + CoreGraphics */
            UniChar chars[2];
            CFIndex n_chars = 1;
            if (cp <= 0xFFFFu) {
                chars[0] = (UniChar)cp;
            } else {
                uint32_t v = cp - 0x10000u;
                chars[0] = (UniChar)(0xD800u + (v >> 10));
                chars[1] = (UniChar)(0xDC00u + (v & 0x3FFu));
                n_chars = 2;
            }

            CTFontRef use_font = f->ct_font;
            bool release_fb = false;
            CGGlyph glyphs[2] = {0, 0};
            if (!CTFontGetGlyphsForCharacters(use_font, chars, glyphs, n_chars)) {
                CFStringRef s = CFStringCreateWithCharacters(kCFAllocatorDefault, chars, n_chars);
                if (s) {
                    CTFontRef fb = CTFontCreateForString(use_font, s, CFRangeMake(0, n_chars));
                    CFRelease(s);
                    if (fb) {
                        if (CTFontGetGlyphsForCharacters(fb, chars, glyphs, n_chars)) {
                            use_font = fb;
                            release_fb = true;
                        } else {
                            CFRelease(fb);
                        }
                    }
                }
            }

            CGGlyph g = glyphs[0];
            CGSize adv = CGSizeZero;
            CGRect bbox = CGRectZero;
            CTFontGetAdvancesForGlyphs(use_font, kCTFontOrientationHorizontal, &g, &adv, 1);
            CTFontGetBoundingRectsForGlyphs(use_font, kCTFontOrientationHorizontal, &g, &bbox, 1);

            e->key = key;
            e->used = true;
            e->advance = (float)adv.width;
            e->w = 0.0f;
            e->h = 0.0f;

            int pad = 2;
            int min_x = (int)floor(bbox.origin.x * scale) - pad;
            int min_y = (int)floor(bbox.origin.y * scale) - pad;
            int max_x = (int)ceil((bbox.origin.x + bbox.size.width) * scale) + pad;
            int max_y = (int)ceil((bbox.origin.y + bbox.size.height) * scale) + pad;
            int gw = max_x - min_x;
            int gh = max_y - min_y;

            if (gw > 0 && gh > 0 && gw < 256 && gh < 256 && cp != ' ') {
                if (p->shelf_x + gw + 1 >= PR_ATLAS_SIZE) {
                    p->shelf_x = 1;
                    p->shelf_y += p->shelf_h + 1;
                    p->shelf_h = 0;
                }
                if (p->shelf_y + gh + 1 < PR_ATLAS_SIZE) {
                    uint8_t *buf = calloc((size_t)gw * (size_t)gh, 1);
                    if (buf) {
                        CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
                        CGContextRef cg = CGBitmapContextCreate(
                            buf, (size_t)gw, (size_t)gh, 8, (size_t)gw, cs, (CGBitmapInfo)kCGImageAlphaNone
                        );
                        if (cg) {
                            CGContextSetShouldAntialias(cg, true);
                            CGContextSetShouldSmoothFonts(cg, false);
                            CGContextSetAllowsFontSmoothing(cg, false);
                            CGContextSetGrayFillColor(cg, 1.0, 1.0);
                            CGContextScaleCTM(cg, scale, scale);
                            CGPoint pos = CGPointMake(-(double)min_x / scale, -(double)min_y / scale);
                            CTFontDrawGlyphs(use_font, &g, &pos, 1, cg);
                            CGContextRelease(cg);

                            MTLRegion reg = MTLRegionMake2D((NSUInteger)p->shelf_x, (NSUInteger)p->shelf_y,
                                                            (NSUInteger)gw, (NSUInteger)gh);
                            [p->atlas_tex replaceRegion:reg mipmapLevel:0 withBytes:buf bytesPerRow:(NSUInteger)gw];

                            e->u0 = (float)p->shelf_x / (float)PR_ATLAS_SIZE;
                            e->v0 = (float)p->shelf_y / (float)PR_ATLAS_SIZE;
                            e->u1 = (float)(p->shelf_x + gw) / (float)PR_ATLAS_SIZE;
                            e->v1 = (float)(p->shelf_y + gh) / (float)PR_ATLAS_SIZE;
                            e->bx = (float)min_x / scale;
                            e->by = (float)max_y / scale; /* top offset above baseline */
                            e->w  = (float)gw / scale;
                            e->h  = (float)gh / scale;

                            p->shelf_x += gw + 1;
                            if (gh > p->shelf_h) p->shelf_h = gh;
                        }
                        CGColorSpaceRelease(cs);
                        free(buf);
                    }
                }
            }
            if (release_fb) CFRelease(use_font);
            return e;
        }
        if (e->key == key) return e;
    }
    return NULL;
}

/* ---------- Event Helpers ---------- */

static uint32_t translate_mods(NSEventModifierFlags f) {
    uint32_t m = 0;
    if (f & NSEventModifierFlagShift)   m |= PR_MOD_SHIFT;
    if (f & NSEventModifierFlagControl) m |= PR_MOD_CTRL;
    if (f & NSEventModifierFlagOption)  m |= PR_MOD_ALT;
    if (f & NSEventModifierFlagCommand) m |= PR_MOD_CMD;
    return m;
}

static PrKey translate_key(unsigned short kc, NSString *chars) {
    switch (kc) {
        case 36: case 76: return PR_KEY_ENTER;
        case 51: return PR_KEY_BACKSPACE;
        case 117: return PR_KEY_DELETE;
        case 48: return PR_KEY_TAB;
        case 53: return PR_KEY_ESCAPE;
        case 123: return PR_KEY_LEFT;
        case 124: return PR_KEY_RIGHT;
        case 126: return PR_KEY_UP;
        case 125: return PR_KEY_DOWN;
        case 115: return PR_KEY_HOME;
        case 119: return PR_KEY_END;
        case 116: return PR_KEY_PAGE_UP;
        case 121: return PR_KEY_PAGE_DOWN;
        default: break;
    }
    if (chars && chars.length > 0) {
        unichar ch = [[chars lowercaseString] characterAtIndex:0];
        switch (ch) {
            case 'a': return PR_KEY_A;
            case 'b': return PR_KEY_B;
            case 'c': return PR_KEY_C;
            case 'e': return PR_KEY_E;
            case 'f': return PR_KEY_F;
            case 'i': return PR_KEY_I;
            case 'k': return PR_KEY_K;
            case 'l': return PR_KEY_L;
            case 'n': return PR_KEY_N;
            case 'o': return PR_KEY_O;
            case 'p': return PR_KEY_P;
            case 'r': return PR_KEY_R;
            case 's': return PR_KEY_S;
            case 'v': return PR_KEY_V;
            case 'w': return PR_KEY_W;
            case 'x': return PR_KEY_X;
            case 'z': return PR_KEY_Z;
            case '1': return PR_KEY_1;
            case '2': return PR_KEY_2;
            case '3': return PR_KEY_3;
            case '4': return PR_KEY_4;
            case '5': return PR_KEY_5;
            default: break;
        }
    }
    return PR_KEY_NONE;
}

static void push_event(PrPlatform *p, PrEvent ev) {
    if (p->n_events < PR_MAX_EVENTS) {
        p->events[p->n_events++] = ev;
    }
}

/* ---------- Metal Frame Rendering ---------- */

static id<MTLCommandBuffer> encode_rects_pass(PrPlatform *p, id<MTLTexture> target_tex,
                                              id<CAMetalDrawable> drawable) {
    dispatch_semaphore_wait(p->inflight_sem, DISPATCH_TIME_FOREVER);
    int slot = p->inflight_idx;
    p->inflight_idx = (p->inflight_idx + 1) % PR_INFLIGHT_FRAMES;

    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = target_tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.051, 0.082, 0.137, 1.0); /* #0D1523 */

    id<MTLCommandBuffer> cb = [p->queue commandBuffer];
    dispatch_semaphore_t sem = p->inflight_sem;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull buf) {
        (void)buf;
        dispatch_semaphore_signal(sem);
    }];

    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];

    if (p->n_rects > 0) {
        size_t count = (p->n_rects > PR_MAX_RECTS) ? PR_MAX_RECTS : p->n_rects;
        if (count > p->inst_buf_cap[slot]) {
            size_t ncap = p->inst_buf_cap[slot] ? p->inst_buf_cap[slot] * 2 : PR_INIT_RECT_CAP;
            while (ncap < count) ncap *= 2;
            if (ncap > PR_MAX_RECTS) ncap = PR_MAX_RECTS;
            p->inst_buf[slot] = [p->device newBufferWithLength:ncap * sizeof(PrRectInst)
                                                       options:MTLResourceStorageModeShared];
            p->inst_buf_cap[slot] = ncap;
        }
        memcpy(p->inst_buf[slot].contents, p->rects, count * sizeof(PrRectInst));

        UiUniforms u = {
            .viewport_size = { p->viewport.x, p->viewport.y },
            .dpi_scale = p->dpi_scale,
            .pad = 0.0f,
        };
        [enc setRenderPipelineState:p->pipeline];
        [enc setVertexBytes:&u length:sizeof(u) atIndex:0];
        [enc setVertexBuffer:p->inst_buf[slot] offset:0 atIndex:1];
        [enc setFragmentTexture:p->atlas_tex atIndex:0];
        [enc setFragmentTexture:p->dummy_tex atIndex:1];
        [enc setFragmentSamplerState:p->atlas_sampler atIndex:0];

        /* Single draw call when no RGBA images are on screen; batch contiguous runs preserving painter order */
        size_t i = 0;
        while (i < count) {
            int img_slot = (p->rects[i].params[2] > 1.5f) ? (int)p->rects[i].params[3] : -1;
            size_t j = i + 1;
            while (j < count) {
                int ns = (p->rects[j].params[2] > 1.5f) ? (int)p->rects[j].params[3] : -1;
                if (ns != img_slot) break;
                j++;
            }
            if (img_slot >= 0 && img_slot < p->n_frame_imgs && p->frame_imgs[img_slot]) {
                [enc setFragmentTexture:p->frame_imgs[img_slot] atIndex:1];
            } else {
                [enc setFragmentTexture:p->dummy_tex atIndex:1];
            }
            [enc setVertexBufferOffset:(NSUInteger)(i * sizeof(PrRectInst)) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip
                    vertexStart:0
                    vertexCount:4
                  instanceCount:(NSUInteger)(j - i)];
            i = j;
        }
    }

    for (int k = 0; k < p->n_frame_imgs; k++) p->frame_imgs[k] = nil;
    p->n_frame_imgs = 0;

    [enc endEncoding];
    if (drawable) [cb presentDrawable:drawable];
    [cb commit];
    return cb;
}

static bool write_bgra_texture_png(id<MTLTexture> tex, const char *path) {
    NSUInteger w = tex.width;
    NSUInteger h = tex.height;
    if (w == 0 || h == 0) return false;
    NSUInteger bpr = w * 4;
    uint8_t *px = malloc(bpr * h);
    if (!px) return false;
    [tex getBytes:px bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGBitmapInfo bi = (CGBitmapInfo)kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
    CGDataProviderRef dp = CGDataProviderCreateWithData(NULL, px, bpr * h, NULL);
    CGImageRef img = CGImageCreate(w, h, 8, 32, bpr, cs, bi, dp, NULL, false, kCGRenderingIntentDefault);
    bool ok = false;
    if (img) {
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, NULL);
        if (dst) {
            CGImageDestinationAddImage(dst, img, NULL);
            ok = CGImageDestinationFinalize(dst);
            CFRelease(dst);
        }
        CGImageRelease(img);
    }
    CGDataProviderRelease(dp);
    CGColorSpaceRelease(cs);
    free(px);
    return ok;
}

static void render_frame(PrPlatform *p) {
    if (!p || !p->metal_layer || !p->pipeline) return;
    @autoreleasepool {
        CGSize bounds = p->view.bounds.size;
        CGFloat scale = p->window.backingScaleFactor;
        if (scale < 1.0) scale = 2.0;
        p->viewport.x = (float)bounds.width;
        p->viewport.y = (float)bounds.height;
        p->dpi_scale  = (float)scale;

        CGSize draw_sz = CGSizeMake(bounds.width * scale, bounds.height * scale);
        if (draw_sz.width < 1.0 || draw_sz.height < 1.0) return;
        if (!CGSizeEqualToSize(p->metal_layer.drawableSize, draw_sz)) {
            p->metal_layer.drawableSize = draw_sz;
            p->metal_layer.contentsScale = scale;
        }

        double now = pr_plat_time_sec();
        float dt = (p->last_frame_t > 0.0) ? (float)(now - p->last_frame_t) : (1.0f / 60.0f);
        if (dt < 0.001f) dt = 0.001f;
        if (dt > 0.1f)   dt = 0.1f;
        p->last_frame_t = now;

        /* RAD Debugger pattern (raddbg_core.c rd_request_frame): any discrete input event
         * requests 3 settle frames so immediate-mode state mutations (folder toggle, drag-drop,
         * modals, menus, scrollbar clamps) paint instantaneously, then drop back to 0% CPU idle. */
        for (size_t i = 0; i < p->n_events; i++) {
            PrEventKind k = p->events[i].kind;
            if (k == PR_EV_MOUSE_DOWN || k == PR_EV_MOUSE_UP ||
                k == PR_EV_KEY_DOWN || k == PR_EV_TEXT || k == PR_EV_SCROLL ||
                k == PR_EV_FILE_DROP) {
                if (p->frames_requested < 3) p->frames_requested = 3;
                break;
            }
        }

        p->n_rects = 0;
        p->anim_requested = false;
        p->cur_cursor = PR_CURSOR_ARROW;

        if (p->on_frame) {
            p->on_frame(p, p->userdata, dt);
        }
        p->n_events = 0;

        /* Apply cursor */
        switch (p->cur_cursor) {
            case PR_CURSOR_IBEAM:     [[NSCursor IBeamCursor] set]; break;
            case PR_CURSOR_POINTER:   [[NSCursor pointingHandCursor] set]; break;
            case PR_CURSOR_RESIZE_EW: [[NSCursor resizeLeftRightCursor] set]; break;
            case PR_CURSOR_RESIZE_NS: [[NSCursor resizeUpDownCursor] set]; break;
            default:                  [[NSCursor arrowCursor] set]; break;
        }

        id<CAMetalDrawable> drawable = [p->metal_layer nextDrawable];
        if (!drawable) return;

        (void)encode_rects_pass(p, drawable.texture, drawable);

        /* Event-driven animation timer + RAD frames_requested settle counter (0% CPU when idle!) */
        if (p->frames_requested > 0) {
            p->frames_requested--;
        }
        if (p->anim_requested && !p->anim_timer) {
            PrMetalView *v = p->view;
            p->anim_timer = [NSTimer scheduledTimerWithTimeInterval:(1.0 / 60.0)
                                                            repeats:YES
                                                              block:^(NSTimer * _Nonnull t) {
                if (!p->anim_requested) {
                    [t invalidate];
                    p->anim_timer = nil;
                    return;
                }
                [v setNeedsDisplay:YES];
            }];
        } else if (!p->anim_requested && p->anim_timer) {
            [p->anim_timer invalidate];
            p->anim_timer = nil;
        }
        if (p->frames_requested > 0 && !p->anim_requested && p->view) {
            pr_plat_wakeup(p);
        }
    }
}

/* ---------- AppKit NSView & NSApplicationDelegate ---------- */

@implementation PrMetalView

- (BOOL)wantsUpdateLayer { return YES; }
- (BOOL)isFlipped { return YES; }
- (BOOL)acceptsFirstResponder { return YES; }

- (CALayer *)makeBackingLayer {
    CAMetalLayer *layer = [CAMetalLayer layer];
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.framebufferOnly = YES;
    layer.displaySyncEnabled = YES;
    return layer;
}

- (void)updateLayer {
    render_frame(self.plat);
}

- (void)displayLayer:(CALayer *)layer {
    (void)layer;
    render_frame(self.plat);
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    render_frame(self.plat);
}

- (void)setFrameSize:(NSSize)newSize {
    [super setFrameSize:newSize];
    [self setNeedsDisplay:YES];
}

- (PrVec2)ptFromEvent:(NSEvent *)e {
    NSPoint lp = [self convertPoint:e.locationInWindow fromView:nil];
    PrVec2 v = { (float)lp.x, (float)lp.y };
    return v;
}

- (void)mouseDown:(NSEvent *)e {
    PrPlatform *p = self.plat;
    p->mouse_pos = [self ptFromEvent:e];
    p->mouse_down[0] = true;
    p->mods = translate_mods(e.modifierFlags);
    PrEvent ev = { .kind = PR_EV_MOUSE_DOWN, .pos = p->mouse_pos, .button = 0, .clicks = (int)e.clickCount, .mods = p->mods };
    push_event(p, ev);
    [self setNeedsDisplay:YES];
}

- (void)mouseUp:(NSEvent *)e {
    PrPlatform *p = self.plat;
    p->mouse_pos = [self ptFromEvent:e];
    p->mouse_down[0] = false;
    p->mods = translate_mods(e.modifierFlags);
    PrEvent ev = { .kind = PR_EV_MOUSE_UP, .pos = p->mouse_pos, .button = 0, .mods = p->mods };
    push_event(p, ev);
    [self setNeedsDisplay:YES];
}

- (void)rightMouseDown:(NSEvent *)e {
    PrPlatform *p = self.plat;
    p->mouse_pos = [self ptFromEvent:e];
    p->mouse_down[1] = true;
    p->mods = translate_mods(e.modifierFlags);
    PrEvent ev = { .kind = PR_EV_MOUSE_DOWN, .pos = p->mouse_pos, .button = 1, .clicks = (int)e.clickCount, .mods = p->mods };
    push_event(p, ev);
    [self setNeedsDisplay:YES];
}

- (void)rightMouseUp:(NSEvent *)e {
    PrPlatform *p = self.plat;
    p->mouse_pos = [self ptFromEvent:e];
    p->mouse_down[1] = false;
    p->mods = translate_mods(e.modifierFlags);
    PrEvent ev = { .kind = PR_EV_MOUSE_UP, .pos = p->mouse_pos, .button = 1, .mods = p->mods };
    push_event(p, ev);
    [self setNeedsDisplay:YES];
}

- (void)mouseMoved:(NSEvent *)e {
    PrPlatform *p = self.plat;
    p->mouse_pos = [self ptFromEvent:e];
    p->mods = translate_mods(e.modifierFlags);
    PrEvent ev = { .kind = PR_EV_MOUSE_MOVE, .pos = p->mouse_pos, .mods = p->mods };
    push_event(p, ev);
    [self setNeedsDisplay:YES];
}

- (void)mouseDragged:(NSEvent *)e {
    [self mouseMoved:e];
}

/* Native macOS Finder drag-and-drop into the Metal workbench window */
- (NSDragOperation)draggingEntered:(id<NSDraggingInfo>)sender {
    if ([sender.draggingPasteboard canReadObjectForClasses:@[[NSURL class]]
                                                   options:@{NSPasteboardURLReadingFileURLsOnlyKey: @YES}]) {
        return NSDragOperationCopy;
    }
    return NSDragOperationNone;
}

- (NSDragOperation)draggingUpdated:(id<NSDraggingInfo>)sender {
    PrPlatform *p = self.plat;
    NSPoint lp = [self convertPoint:sender.draggingLocation fromView:nil];
    p->mouse_pos = (PrVec2){ (float)lp.x, (float)lp.y };
    return [self draggingEntered:sender];
}

- (BOOL)performDragOperation:(id<NSDraggingInfo>)sender {
    PrPlatform *p = self.plat;
    NSArray<NSURL *> *urls = [sender.draggingPasteboard
        readObjectsForClasses:@[[NSURL class]]
                      options:@{NSPasteboardURLReadingFileURLsOnlyKey: @YES}];
    if (!urls || urls.count == 0) return NO;
    NSPoint lp = [self convertPoint:sender.draggingLocation fromView:nil];
    PrVec2 pt = { (float)lp.x, (float)lp.y };
    p->mouse_pos = pt;
    for (NSURL *u in urls) {
        if (!u.isFileURL || !u.path) continue;
        const char *up = u.path.UTF8String;
        if (!up || !up[0]) continue;
        PrEvent ev = { .kind = PR_EV_FILE_DROP, .pos = pt };
        strncpy(ev.path, up, sizeof(ev.path) - 1);
        push_event(p, ev);
    }
    [self setNeedsDisplay:YES];
    return YES;
}

- (void)scrollWheel:(NSEvent *)e {
    PrPlatform *p = self.plat;
    p->mouse_pos = [self ptFromEvent:e];
    p->mods = translate_mods(e.modifierFlags);
    float mul = e.hasPreciseScrollingDeltas ? 1.0f : 14.0f;
    PrEvent ev = {
        .kind = PR_EV_SCROLL,
        .pos = p->mouse_pos,
        .scroll = { (float)e.scrollingDeltaX * mul, (float)e.scrollingDeltaY * mul },
        .mods = p->mods,
    };
    push_event(p, ev);
    [self setNeedsDisplay:YES];
}

- (BOOL)performKeyEquivalent:(NSEvent *)e {
    NSEventModifierFlags flags = e.modifierFlags & NSEventModifierFlagDeviceIndependentFlagsMask;
    if (flags & NSEventModifierFlagCommand) {
        NSString *ch = e.charactersIgnoringModifiers.lowercaseString;
        /* Keep standard macOS app/window shortcuts handled by AppKit/menu bar */
        if ([ch isEqualToString:@"q"] || [ch isEqualToString:@"h"] ||
            [ch isEqualToString:@"m"] || [ch isEqualToString:@"w"]) {
            return [super performKeyEquivalent:e];
        }
        if (self.window.isKeyWindow) {
            [self keyDown:e];
            return YES;
        }
    }
    return [super performKeyEquivalent:e];
}

- (void)keyDown:(NSEvent *)e {
    PrPlatform *p = self.plat;
    p->mods = translate_mods(e.modifierFlags);
    PrKey k = translate_key(e.keyCode, e.charactersIgnoringModifiers);
    if (k != PR_KEY_NONE) {
        PrEvent ev = { .kind = PR_EV_KEY_DOWN, .key = k, .mods = p->mods };
        push_event(p, ev);
    }
    /* Printable UTF-8 text when Cmd/Ctrl is NOT held */
    if (!(p->mods & (PR_MOD_CMD | PR_MOD_CTRL)) && e.characters && e.characters.length > 0) {
        const char *utf8 = e.characters.UTF8String;
        if (utf8 && (unsigned char)utf8[0] >= 0x20u && utf8[0] != 0x7F) {
            /* Skip macOS function-key private-use codepoints (0xF700..0xF8FF) */
            unichar ch0 = [e.characters characterAtIndex:0];
            if (ch0 < 0xF700u || ch0 > 0xF8FFu) {
                PrEvent tev = { .kind = PR_EV_TEXT, .mods = p->mods };
                strncpy(tev.text, utf8, sizeof(tev.text) - 1);
                push_event(p, tev);
            }
        }
    }
    [self setNeedsDisplay:YES];
}

- (void)flagsChanged:(NSEvent *)e {
    self.plat->mods = translate_mods(e.modifierFlags);
}

@end

@interface PrAppDelegate : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property (nonatomic, assign) PrPlatform *plat;
@end

@implementation PrAppDelegate
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    (void)sender;
    return YES;
}
- (void)applicationWillTerminate:(NSNotification *)notification {
    (void)notification;
    if (self.plat && !self.plat->quit_ran) {
        self.plat->quit_ran = true;
        if (self.plat->anim_timer) {
            [self.plat->anim_timer invalidate];
            self.plat->anim_timer = nil;
        }
        self.plat->on_frame = NULL;
        if (self.plat->on_quit) {
            self.plat->on_quit(self.plat->quit_userdata);
        }
    }
}
- (void)windowDidResize:(NSNotification *)notification {
    (void)notification;
    [self.plat->view setNeedsDisplay:YES];
}
- (void)windowDidChangeBackingProperties:(NSNotification *)notification {
    (void)notification;
    [self.plat->view setNeedsDisplay:YES];
}
- (void)windowDidBecomeKey:(NSNotification *)notification {
    (void)notification;
    if (self.plat) {
        self.plat->fs_dirty = true;
        pr_plat_wakeup(self.plat);
    }
}
@end

/* ---------- Public C API ---------- */

static bool init_metal_core(PrPlatform *p, const char *metallib_path) {
    p->cap_rects = PR_MAX_RECTS;
    p->rects = malloc(p->cap_rects * sizeof(PrRectInst));
    if (!p->rects) return false;

    p->device = MTLCreateSystemDefaultDevice();
    if (!p->device) {
        fprintf(stderr, "[pr_ui] Metal device unavailable\n");
        return false;
    }
    p->queue = [p->device newCommandQueue];

    /* Load precompiled ui_rect.metallib if present, else runtime-compile shaders/ui_rect.metal */
    const char *ml_path = metallib_path ? metallib_path : "build/ui_rect.metallib";
    NSError *err = nil;
    id<MTLLibrary> lib = nil;
    NSString *ml_ns = [NSString stringWithUTF8String:ml_path];
    if ([[NSFileManager defaultManager] fileExistsAtPath:ml_ns]) {
        NSURL *ml_url = [NSURL fileURLWithPath:ml_ns];
        lib = [p->device newLibraryWithURL:ml_url error:&err];
    }
    if (!lib) {
        NSArray<NSString *> *src_candidates = @[
            @"shaders/ui_rect.metal",
            [[[NSBundle mainBundle].executablePath stringByDeletingLastPathComponent]
                stringByAppendingPathComponent:@"../shaders/ui_rect.metal"],
        ];
        NSString *src = nil;
        for (NSString *cand in src_candidates) {
            src = [NSString stringWithContentsOfFile:cand encoding:NSUTF8StringEncoding error:nil];
            if (src) break;
        }
        if (src) {
            err = nil;
            lib = [p->device newLibraryWithSource:src options:nil error:&err];
        }
    }
    if (!lib) {
        fprintf(stderr, "[pr_ui] failed to load %s or compile shaders/ui_rect.metal: %s\n", ml_path,
                err ? err.localizedDescription.UTF8String : "not found");
        return false;
    }

    id<MTLFunction> vs = [lib newFunctionWithName:@"ui_rect_vs"];
    id<MTLFunction> fs = [lib newFunctionWithName:@"ui_rect_fs"];
    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = vs;
    pd.fragmentFunction = fs;
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    pd.colorAttachments[0].blendingEnabled = YES;
    pd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    pd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;

    p->pipeline = [p->device newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!p->pipeline) {
        fprintf(stderr, "[pr_ui] pipeline error: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }

    /* R8Unorm glyph atlas */
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                                                  width:PR_ATLAS_SIZE
                                                                                 height:PR_ATLAS_SIZE
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    p->atlas_tex = [p->device newTextureWithDescriptor:td];
    p->shelf_x = 1;
    p->shelf_y = 1;
    p->shelf_h = 0;

    MTLTextureDescriptor *dtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                   width:1 height:1 mipmapped:NO];
    dtd.usage = MTLTextureUsageShaderRead;
    p->dummy_tex = [p->device newTextureWithDescriptor:dtd];
    uint32_t white_px = 0xFFFFFFFFu;
    [p->dummy_tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&white_px bytesPerRow:4];

    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    p->atlas_sampler = [p->device newSamplerStateWithDescriptor:sd];

    p->inflight_sem = dispatch_semaphore_create(PR_INFLIGHT_FRAMES);
    for (int i = 0; i < PR_INFLIGHT_FRAMES; i++) {
        p->inst_buf[i] = [p->device newBufferWithLength:PR_INIT_RECT_CAP * sizeof(PrRectInst)
                                               options:MTLResourceStorageModeShared];
        p->inst_buf_cap[i] = PR_INIT_RECT_CAP;
    }
    return true;
}

static void ensure_offscreen_tex(PrPlatform *p) {
    NSUInteger pw = (NSUInteger)fmaxf(1.0f, roundf(p->viewport.x * p->dpi_scale));
    NSUInteger ph = (NSUInteger)fmaxf(1.0f, roundf(p->viewport.y * p->dpi_scale));
    if (p->offscreen_tex && p->offscreen_tex.width == pw && p->offscreen_tex.height == ph) return;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:pw
                                                                                 height:ph
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    p->offscreen_tex = [p->device newTextureWithDescriptor:td];
}

PrPlatform *pr_plat_create_headless(int width, int height, float dpi_scale, const char *metallib_path) {
    @autoreleasepool {
        PrPlatform *p = calloc(1, sizeof(*p));
        if (!p) return NULL;
        p->headless = true;
        if (!init_metal_core(p, metallib_path)) {
            free(p->rects);
            free(p);
            return NULL;
        }
        p->viewport.x = (float)(width > 0 ? width : 1480);
        p->viewport.y = (float)(height > 0 ? height : 920);
        p->dpi_scale = (dpi_scale >= 1.0f) ? dpi_scale : 2.0f;
        ensure_offscreen_tex(p);
        return p;
    }
}

PrPlatform *pr_plat_create(const PrWindowConfig *cfg) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        /* Minimal menu bar so Cmd+Q works natively */
        NSMenu *menubar = [[NSMenu alloc] init];
        NSMenuItem *appItem = [[NSMenuItem alloc] init];
        [menubar addItem:appItem];
        NSMenu *appMenu = [[NSMenu alloc] init];
        [appMenu addItemWithTitle:@"Quit Poisson Rouge"
                           action:@selector(terminate:)
                    keyEquivalent:@"q"];
        [appItem setSubmenu:appMenu];
        [NSApp setMainMenu:menubar];

        PrPlatform *p = calloc(1, sizeof(*p));
        if (!p) return NULL;
        if (!init_metal_core(p, cfg ? cfg->metallib_path : NULL)) {
            free(p->rects);
            free(p);
            return NULL;
        }

        int w = (cfg && cfg->width > 0) ? cfg->width : 1440;
        int h = (cfg && cfg->height > 0) ? cfg->height : 900;
        NSRect frame = NSMakeRect(0, 0, w, h);
        NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                  NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable |
                                  NSWindowStyleMaskFullSizeContentView;
        p->window = [[NSWindow alloc] initWithContentRect:frame
                                                styleMask:style
                                                  backing:NSBackingStoreBuffered
                                                    defer:NO];
        p->window.title = [NSString stringWithUTF8String:(cfg && cfg->title) ? cfg->title : "Poisson Rouge"];
        p->window.titleVisibility = NSWindowTitleHidden;
        p->window.titlebarAppearsTransparent = YES;
        p->window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
        p->window.backgroundColor = [NSColor colorWithRed:0.051 green:0.082 blue:0.137 alpha:1.0];
        p->window.acceptsMouseMovedEvents = YES;
        p->window.contentMinSize = NSMakeSize(PR_MIN_WINDOW_W, PR_MIN_WINDOW_H);
        [p->window center];
        [p->window setFrameAutosaveName:@"main"]; /* macOS remembers size and position */
        frame = [p->window contentRectForFrameRect:p->window.frame];
        frame.origin = NSZeroPoint;

        p->view = [[PrMetalView alloc] initWithFrame:frame];
        p->view.plat = p;
        p->view.wantsLayer = YES;
        p->view.layerContentsRedrawPolicy = NSViewLayerContentsRedrawOnSetNeedsDisplay;
        [p->view registerForDraggedTypes:@[NSPasteboardTypeFileURL]];
        p->metal_layer = (CAMetalLayer *)p->view.layer;
        p->metal_layer.device = p->device;
        p->window.contentView = p->view;

        p->delegate = [[PrAppDelegate alloc] init];
        p->delegate.plat = p;
        p->window.delegate = p->delegate;
        [NSApp setDelegate:p->delegate];

        /* Set native macOS Dock / App Switcher icon */
        NSString *iconPath = @"assets/app_icon.png";
        if (![[NSFileManager defaultManager] fileExistsAtPath:iconPath]) {
            NSString *exeDir = [[[[NSProcessInfo processInfo] arguments] firstObject] stringByDeletingLastPathComponent];
            iconPath = [exeDir stringByAppendingPathComponent:@"../assets/app_icon.png"];
        }
        NSImage *dockIcon = [[NSImage alloc] initWithContentsOfFile:iconPath];
        if (dockIcon) [NSApp setApplicationIconImage:dockIcon];

        p->viewport.x = (float)frame.size.width;
        p->viewport.y = (float)frame.size.height;
        p->dpi_scale = (float)(p->window.backingScaleFactor >= 1.0 ? p->window.backingScaleFactor : 2.0);
        return p;
    }
}

void pr_plat_set_viewport(PrPlatform *p, float width, float height, float dpi_scale) {
    if (!p) return;
    p->viewport.x = width;
    p->viewport.y = height;
    if (dpi_scale >= 1.0f) p->dpi_scale = dpi_scale;
    if (p->headless) ensure_offscreen_tex(p);
}

void pr_plat_inject_event(PrPlatform *p, PrEvent ev) {
    if (!p) return;
    if (ev.kind == PR_EV_MOUSE_MOVE) {
        p->mouse_pos = ev.pos;
    } else if (ev.kind == PR_EV_MOUSE_DOWN) {
        p->mouse_pos = ev.pos;
        if (ev.button >= 0 && ev.button < 3) p->mouse_down[ev.button] = true;
    } else if (ev.kind == PR_EV_MOUSE_UP) {
        p->mouse_pos = ev.pos;
        if (ev.button >= 0 && ev.button < 3) p->mouse_down[ev.button] = false;
    }
    p->mods = ev.mods;
    push_event(p, ev);
}

bool pr_plat_step_headless(PrPlatform *p, PrFrameCallback on_frame, void *userdata,
                           float dt_sec, const char *save_png_path) {
    if (!p || !p->headless || !p->pipeline) return false;
    @autoreleasepool {
        ensure_offscreen_tex(p);
        p->n_rects = 0;
        p->anim_requested = false;
        p->cur_cursor = PR_CURSOR_ARROW;

        if (on_frame) on_frame(p, userdata, dt_sec > 0.0f ? dt_sec : (1.0f / 60.0f));
        p->n_events = 0;

        id<MTLCommandBuffer> cb = encode_rects_pass(p, p->offscreen_tex, nil);
        [cb waitUntilCompleted];
        if (save_png_path && save_png_path[0]) {
            return write_bgra_texture_png(p->offscreen_tex, save_png_path);
        }
        return true;
    }
}

static void stop_fs_watch(PrPlatform *p) {
    if (!p || !p->fs_stream) return;
    FSEventStreamStop(p->fs_stream);
    FSEventStreamInvalidate(p->fs_stream);
    FSEventStreamRelease(p->fs_stream);
    p->fs_stream = NULL;
}

static void fs_events_cb(ConstFSEventStreamRef streamRef, void *info,
                         size_t numEvents, void *eventPaths,
                         const FSEventStreamEventFlags eventFlags[],
                         const FSEventStreamEventId eventIds[]) {
    (void)streamRef;
    (void)eventFlags;
    (void)eventIds;
    PrPlatform *p = (PrPlatform *)info;
    if (!p || numEvents == 0) return;
    char **paths = (char **)eventPaths;
    bool relevant = false;
    for (size_t i = 0; i < numEvents; i++) {
        const char *path = paths[i];
        if (!path) continue;
        size_t plen = strlen(path);
        if (strstr(path, "/.git/") != NULL || (plen >= 5 && strcmp(path + plen - 5, "/.git") == 0)) continue;
        if (strstr(path, "/.DS_Store") != NULL || strstr(path, ".prtmp.") != NULL) continue;
        relevant = true;
        break;
    }
    if (relevant) {
        p->fs_dirty = true;
        pr_plat_wakeup(p);
    }
}

void pr_plat_watch_dir(PrPlatform *p, const char *abs_dir) {
    if (!p || p->headless) return;
    stop_fs_watch(p);
    if (!abs_dir || !abs_dir[0]) return;
    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:abs_dir];
        if (!nsPath) return;
        CFArrayRef paths = (__bridge CFArrayRef)@[nsPath];
        FSEventStreamContext ctx = {0, p, NULL, NULL, NULL};
        FSEventStreamCreateFlags flags = kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagNoDefer;
        p->fs_stream = FSEventStreamCreate(NULL, fs_events_cb, &ctx, paths,
                                           kFSEventStreamEventIdSinceNow, 0.20, flags);
        if (p->fs_stream) {
            FSEventStreamSetDispatchQueue(p->fs_stream, dispatch_get_main_queue());
            FSEventStreamStart(p->fs_stream);
        }
    }
}

bool pr_plat_take_fs_dirty(PrPlatform *p) {
    if (!p || !p->fs_dirty) return false;
    p->fs_dirty = false;
    return true;
}

void pr_plat_set_quit_handler(PrPlatform *p, PrQuitCallback on_quit, void *userdata) {
    if (!p) return;
    p->on_quit = on_quit;
    p->quit_userdata = userdata;
    p->quit_ran = false;
}

void pr_plat_destroy(PrPlatform *p) {
    if (!p) return;
    if (!p->quit_ran && p->on_quit) {
        p->quit_ran = true;
        p->on_frame = NULL;
        p->on_quit(p->quit_userdata);
    }
    stop_fs_watch(p);
    if (p->anim_timer) {
        [p->anim_timer invalidate];
        p->anim_timer = nil;
    }
    for (int i = 0; i < p->n_fonts; i++) {
        if (p->fonts[i].ct_font) CFRelease(p->fonts[i].ct_font);
    }
    free(p->rects);
    free(p);
}

void pr_plat_run(PrPlatform *p, PrFrameCallback on_frame, void *userdata) {
    if (!p) return;
    p->on_frame = on_frame;
    p->userdata = userdata;
    @autoreleasepool {
        [p->window makeKeyAndOrderFront:nil];
        [p->window makeFirstResponder:p->view];
        [NSApp activateIgnoringOtherApps:YES];
        PrMetalView *v = p->view;
        dispatch_async(dispatch_get_main_queue(), ^{
            [v setNeedsDisplay:YES];
        });
        [NSApp run];
    }
}

void pr_plat_wakeup(PrPlatform *p) {
    if (!p || !p->view) return;
    PrMetalView *v = p->view;
    dispatch_async(dispatch_get_main_queue(), ^{
        [v setNeedsDisplay:YES];
    });
}

void pr_plat_request_anim(PrPlatform *p) {
    if (p) p->anim_requested = true;
}

PrVec2   pr_plat_viewport(const PrPlatform *p) { return p ? p->viewport : (PrVec2){0, 0}; }
float    pr_plat_dpi_scale(const PrPlatform *p) { return p ? p->dpi_scale : 2.0f; }
PrVec2   pr_plat_mouse_pos(const PrPlatform *p) { return p ? p->mouse_pos : (PrVec2){0, 0}; }
bool     pr_plat_mouse_down(const PrPlatform *p, int btn) { return (p && btn >= 0 && btn < 3) ? p->mouse_down[btn] : false; }
void     pr_plat_set_cursor(PrPlatform *p, PrCursorKind c) { if (p) p->cur_cursor = c; }

size_t pr_plat_pop_events(PrPlatform *p, PrEvent *out, size_t max_events) {
    if (!p || !out || max_events == 0) return 0;
    size_t n = (p->n_events < max_events) ? p->n_events : max_events;
    memcpy(out, p->events, n * sizeof(PrEvent));
    p->n_events = 0;
    return n;
}

static inline void set_c4(float dst[4], PrColor c) {
    dst[0] = c.r; dst[1] = c.g; dst[2] = c.b; dst[3] = c.a;
}

void pr_plat_push_rect(
    PrPlatform *p, PrRect rect, PrColor color, PrRect clip,
    float radius, float border_thickness, float softness
) {
    if (!p || p->n_rects >= p->cap_rects) return;
    if (rect.x1 <= rect.x0 || rect.y1 <= rect.y0 || color.a <= 0.001f) return;
    PrRectInst *r = &p->rects[p->n_rects++];
    r->rect[0] = rect.x0; r->rect[1] = rect.y0; r->rect[2] = rect.x1; r->rect[3] = rect.y1;
    r->uv[0] = r->uv[1] = r->uv[2] = r->uv[3] = 0.0f;
    set_c4(r->color_tl, color);
    set_c4(r->color_tr, color);
    set_c4(r->color_bl, color);
    set_c4(r->color_br, color);
    r->clip_rect[0] = clip.x0; r->clip_rect[1] = clip.y0; r->clip_rect[2] = clip.x1; r->clip_rect[3] = clip.y1;
    r->corner_radii[0] = r->corner_radii[1] = r->corner_radii[2] = r->corner_radii[3] = radius;
    r->params[0] = border_thickness;
    r->params[1] = softness;
    r->params[2] = 0.0f;
    r->params[3] = 0.0f;
}

PrFontMetrics pr_plat_font_metrics(PrPlatform *p, PrFontKind kind, float pt_size) {
    CachedFont *f = get_cached_font(p, kind, pt_size);
    return f->metrics;
}

float pr_plat_measure_text(PrPlatform *p, PrFontKind kind, float pt_size, const char *utf8, size_t len) {
    if (!p || !utf8 || len == 0) return 0.0f;
    CachedFont *f = get_cached_font(p, kind, pt_size);
    float x = 0.0f;
    size_t pos = 0;
    while (pos < len) {
        uint32_t cp = utf8_next(utf8, len, &pos);
        if (cp == '\t') { x += f->metrics.mono_advance * 4.0f; continue; }
        if (cp < 0x20u) continue;
        const GlyphEntry *g = get_or_rasterize_glyph(p, f, cp);
        if (g) x += g->advance;
    }
    return x;
}

float pr_plat_draw_text(
    PrPlatform *p, PrFontKind kind, float pt_size, PrVec2 top_left,
    PrColor color, PrRect clip, const char *utf8, size_t len
) {
    if (!p || !utf8 || len == 0) return 0.0f;
    CachedFont *f = get_cached_font(p, kind, pt_size);
    float baseline_y = floorf(top_left.y + f->metrics.ascent + 0.5f);
    float x = top_left.x;

    /* Fast vertical reject */
    if (top_left.y > clip.y1 || top_left.y + f->metrics.line_height < clip.y0) {
        return pr_plat_measure_text(p, kind, pt_size, utf8, len);
    }

    size_t pos = 0;
    while (pos < len) {
        uint32_t cp = utf8_next(utf8, len, &pos);
        if (cp == '\t') { x += f->metrics.mono_advance * 4.0f; continue; }
        if (cp < 0x20u) continue;
        const GlyphEntry *g = get_or_rasterize_glyph(p, f, cp);
        if (!g) continue;
        if (g->w > 0.0f && g->h > 0.0f && p->n_rects < p->cap_rects) {
            float gx0 = floorf((x + g->bx) * p->dpi_scale + 0.5f) / p->dpi_scale;
            float gy0 = floorf((baseline_y - g->by) * p->dpi_scale + 0.5f) / p->dpi_scale;
            float gx1 = gx0 + g->w;
            float gy1 = gy0 + g->h;
            if (gx1 >= clip.x0 && gx0 <= clip.x1) {
                PrRectInst *r = &p->rects[p->n_rects++];
                r->rect[0] = gx0; r->rect[1] = gy0; r->rect[2] = gx1; r->rect[3] = gy1;
                r->uv[0] = g->u0; r->uv[1] = g->v0; r->uv[2] = g->u1; r->uv[3] = g->v1;
                set_c4(r->color_tl, color);
                set_c4(r->color_tr, color);
                set_c4(r->color_bl, color);
                set_c4(r->color_br, color);
                r->clip_rect[0] = clip.x0; r->clip_rect[1] = clip.y0;
                r->clip_rect[2] = clip.x1; r->clip_rect[3] = clip.y1;
                r->corner_radii[0] = r->corner_radii[1] = r->corner_radii[2] = r->corner_radii[3] = 0.0f;
                r->params[0] = 0.0f;
                r->params[1] = 0.5f;
                r->params[2] = 1.0f; /* R8 glyph texture */
                r->params[3] = 0.0f;
            }
        }
        x += g->advance;
    }
    return x - top_left.x;
}

/* ---------- Full-Color RGBA Image & PDF-Page Loader ---------- */

PrImage *pr_plat_load_image(PrPlatform *p, const char *abs_path, int pdf_page,
                             int *out_w, int *out_h, int *out_total_pages) {
    if (!p || !p->device || !abs_path || !abs_path[0]) return NULL;
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:abs_path]];
        CGImageRef cg_img = NULL;
        int total_pages = 1;
        uint8_t *bgra = NULL;
        int iw = 0, ih = 0;

        size_t plen = strlen(abs_path);
        bool is_pdf = (plen > 4 && strcasecmp(abs_path + plen - 4, ".pdf") == 0);
        if (is_pdf) {
            CGPDFDocumentRef doc = CGPDFDocumentCreateWithURL((__bridge CFURLRef)url);
            if (!doc) return NULL;
            total_pages = (int)CGPDFDocumentGetNumberOfPages(doc);
            if (total_pages < 1) { CGPDFDocumentRelease(doc); return NULL; }
            int pg = (pdf_page < 1) ? 1 : (pdf_page > total_pages ? total_pages : pdf_page);
            CGPDFPageRef page = CGPDFDocumentGetPage(doc, (size_t)pg);
            if (!page) { CGPDFDocumentRelease(doc); return NULL; }
            CGRect box = CGPDFPageGetBoxRect(page, kCGPDFMediaBox);
            double scale = 2.0;
            if (box.size.width * scale > 1800.0) scale = 1800.0 / box.size.width;
            if (box.size.height * scale > 1800.0) scale = 1800.0 / box.size.height;
            iw = (int)fmax(1.0, round(box.size.width * scale));
            ih = (int)fmax(1.0, round(box.size.height * scale));
            bgra = calloc((size_t)iw * (size_t)ih * 4u, 1);
            if (bgra) {
                CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                CGBitmapInfo bi = (CGBitmapInfo)kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
                CGContextRef ctx = CGBitmapContextCreate(bgra, (size_t)iw, (size_t)ih, 8, (size_t)iw * 4u, cs, bi);
                if (ctx) {
                    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
                    CGContextFillRect(ctx, CGRectMake(0, 0, iw, ih));
                    CGContextScaleCTM(ctx, scale, scale);
                    CGContextTranslateCTM(ctx, -box.origin.x, -box.origin.y);
                    CGContextDrawPDFPage(ctx, page);
                    CGContextRelease(ctx);
                }
                CGColorSpaceRelease(cs);
            }
            CGPDFDocumentRelease(doc);
        } else {
            CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
            if (!src) return NULL;
            cg_img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
            CFRelease(src);
            if (!cg_img) return NULL;

            iw = (int)CGImageGetWidth(cg_img);
            ih = (int)CGImageGetHeight(cg_img);
            if (iw <= 0 || ih <= 0) { CGImageRelease(cg_img); return NULL; }
            if (iw > 2048 || ih > 2048) {
                double sc = 2048.0 / (double)(iw > ih ? iw : ih);
                iw = (int)fmax(1.0, round(iw * sc));
                ih = (int)fmax(1.0, round(ih * sc));
            }
            bgra = calloc((size_t)iw * (size_t)ih * 4u, 1);
            if (bgra) {
                CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
                CGBitmapInfo bi = (CGBitmapInfo)kCGBitmapByteOrder32Little | (CGBitmapInfo)kCGImageAlphaPremultipliedFirst;
                CGContextRef ctx = CGBitmapContextCreate(bgra, (size_t)iw, (size_t)ih, 8, (size_t)iw * 4u, cs, bi);
                if (ctx) {
                    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
                    CGContextDrawImage(ctx, CGRectMake(0, 0, iw, ih), cg_img);
                    CGContextRelease(ctx);
                }
                CGColorSpaceRelease(cs);
            }
            CGImageRelease(cg_img);
        }

        if (!bgra) return NULL;
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:(NSUInteger)iw
                                                                                     height:(NSUInteger)ih
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [p->device newTextureWithDescriptor:td];
        [tex replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)iw, (NSUInteger)ih)
               mipmapLevel:0
                 withBytes:bgra
               bytesPerRow:(NSUInteger)iw * 4u];
        free(bgra);

        PrImage *img = calloc(1, sizeof(*img));
        if (!img) return NULL;
        img->tex = tex;
        img->w = iw;
        img->h = ih;
        if (out_w) *out_w = iw;
        if (out_h) *out_h = ih;
        if (out_total_pages) *out_total_pages = total_pages;
        return img;
    }
}

void pr_plat_free_image(PrImage *img) {
    if (!img) return;
    img->tex = nil;
    free(img);
}

void pr_plat_push_image(PrPlatform *p, PrImage *img, PrRect rect, PrRect clip, float radius) {
    if (!p || !img || !img->tex || p->n_rects >= p->cap_rects) return;
    if (rect.x1 <= rect.x0 || rect.y1 <= rect.y0) return;

    int img_slot = -1;
    for (int i = 0; i < p->n_frame_imgs; i++) {
        if (p->frame_imgs[i] == img->tex) { img_slot = i; break; }
    }
    if (img_slot < 0) {
        if (p->n_frame_imgs >= PR_MAX_FRAME_IMGS) return;
        img_slot = p->n_frame_imgs++;
        p->frame_imgs[img_slot] = img->tex;
    }

    PrRectInst *r = &p->rects[p->n_rects++];
    r->rect[0] = rect.x0; r->rect[1] = rect.y0; r->rect[2] = rect.x1; r->rect[3] = rect.y1;
    r->uv[0] = 0.0f; r->uv[1] = 0.0f; r->uv[2] = 1.0f; r->uv[3] = 1.0f;
    PrColor white = {1.0f, 1.0f, 1.0f, 1.0f};
    set_c4(r->color_tl, white);
    set_c4(r->color_tr, white);
    set_c4(r->color_bl, white);
    set_c4(r->color_br, white);
    r->clip_rect[0] = clip.x0; r->clip_rect[1] = clip.y0; r->clip_rect[2] = clip.x1; r->clip_rect[3] = clip.y1;
    r->corner_radii[0] = r->corner_radii[1] = r->corner_radii[2] = r->corner_radii[3] = radius;
    r->params[0] = 0.0f;
    r->params[1] = 0.5f;
    r->params[2] = 2.0f; /* > 1.5 -> full-color RGBA image path */
    r->params[3] = (float)img_slot;
}

char *pr_plat_clipboard_get(void) {
    @autoreleasepool {
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        NSString *s = [pb stringForType:NSPasteboardTypeString];
        if (!s) return NULL;
        const char *u = s.UTF8String;
        return u ? strdup(u) : NULL;
    }
}

void pr_plat_clipboard_set(const char *utf8, size_t len) {
    @autoreleasepool {
        if (!utf8) return;
        NSString *s = [[NSString alloc] initWithBytes:utf8 length:len encoding:NSUTF8StringEncoding];
        if (!s) return;
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        [pb clearContents];
        [pb setString:s forType:NSPasteboardTypeString];
    }
}

void pr_plat_open_url(const char *url) {
    if (!url || (strncmp(url, "http://", 7) != 0 && strncmp(url, "https://", 8) != 0)) return;
    @autoreleasepool {
        NSString *ns = [NSString stringWithUTF8String:url];
        if (!ns) return;
        NSURL *u = [NSURL URLWithString:ns];
        if (u) [[NSWorkspace sharedWorkspace] openURL:u];
    }
}

char *pr_plat_pdf_text(const char *abs_path, size_t *out_len) {
    @autoreleasepool {
        PDFDocument *doc = [[PDFDocument alloc] initWithURL:[NSURL fileURLWithFileSystemRepresentation:abs_path isDirectory:NO relativeToURL:nil]];
        if (!doc || doc.isLocked) return NULL;
        NSMutableData *out = [NSMutableData data];
        for (NSUInteger i = 0; i < doc.pageCount; i++) @autoreleasepool {
            NSString *text = [doc pageAtIndex:i].string;
            if (!text.length) text = @"[no text on this page: view_image shows it]";
            NSString *page = [NSString stringWithFormat:@"## Page %lu\n%@\n\n", (unsigned long)i + 1, text];
            [out appendData:[page dataUsingEncoding:NSUTF8StringEncoding allowLossyConversion:YES]];
        }
        char *buf = malloc(out.length + 1);
        if (!buf) return NULL;
        memcpy(buf, out.bytes, out.length);
        buf[out.length] = '\0';
        *out_len = out.length;
        return buf;
    }
}

bool pr_plat_trash_file(const char *abs_path) {
    if (!abs_path || !abs_path[0]) return false;
    @autoreleasepool {
        NSString *ns = [NSString stringWithUTF8String:abs_path];
        if (!ns) return false;
        NSURL *url = [NSURL fileURLWithPath:ns];
        NSError *err = nil;
        return [[NSFileManager defaultManager] trashItemAtURL:url resultingItemURL:nil error:&err] ? true : false;
    }
}

void pr_plat_reveal_in_finder(const char *abs_path) {
    if (!abs_path || !abs_path[0]) return;
    @autoreleasepool {
        NSString *ns = [NSString stringWithUTF8String:abs_path];
        if (!ns) return;
        NSURL *url = [NSURL fileURLWithPath:ns];
        [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[url]];
    }
}

void pr_plat_pick_folder_async(PrPlatform *p, const char *start_dir) {
    if (!p || p->headless || p->picker_open) return;
    p->picker_open = true;
    NSString *initDir = (start_dir && start_dir[0]) ? [NSString stringWithUTF8String:start_dir] : nil;
    NSWindow *win = p->window;

    /* Defer to next main-queue turn so NSOpenPanel never opens inside updateLayer / CATransaction */
    dispatch_async(dispatch_get_main_queue(), ^{
        [NSApp activateIgnoringOtherApps:YES];
        NSOpenPanel *panel = [NSOpenPanel openPanel];
        panel.canChooseFiles = NO;
        panel.canChooseDirectories = YES;
        panel.allowsMultipleSelection = NO;
        panel.canCreateDirectories = YES;
        panel.message = @"Select a folder to open in Poisson Rouge";
        if (initDir) panel.directoryURL = [NSURL fileURLWithPath:initDir];

        void (^finish)(NSModalResponse) = ^(NSModalResponse resp) {
            if (resp == NSModalResponseOK && panel.URL && panel.URL.path) {
                const char *u = panel.URL.path.UTF8String;
                if (u && u[0]) {
                    strncpy(p->picked_folder, u, sizeof(p->picked_folder) - 1);
                    p->picked_folder[sizeof(p->picked_folder) - 1] = '\0';
                    p->has_picked_folder = true;
                }
            }
            p->picker_open = false;
            pr_plat_wakeup(p);
        };

        if (win) {
            [panel beginSheetModalForWindow:win completionHandler:finish];
        } else {
            finish([panel runModal]);
        }
    });
}

bool pr_plat_take_picked_folder(PrPlatform *p, char *out_path, size_t out_cap) {
    if (!p || !out_path || out_cap == 0 || !p->has_picked_folder) return false;
    strncpy(out_path, p->picked_folder, out_cap - 1);
    out_path[out_cap - 1] = '\0';
    p->has_picked_folder = false;
    p->picked_folder[0] = '\0';
    return true;
}
