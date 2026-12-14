/*
 * This file is part of mpv.
 *
 * mpv is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * mpv is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with mpv.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>

#include <drm_fourcc.h>
#include <libavutil/dict.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_drm.h>

#include "video/hwdec.h"
#include "common/msg.h"
#include "options/m_config.h"
#include "options/options.h"
#include "mpv/render_gl.h"
#include "video/out/drm_atomic.h"
#include "video/out/drm_common.h"
#include "video/out/drm_prime.h"
#include "video/out/gpu/hwdec.h"
#include "video/out/vo.h"
#include "video/mp_image.h"

extern const struct m_sub_options drm_conf;

#define MAX_KEPT_HANDLES 64

struct drm_frame {
    struct drm_prime_framebuffer fb;
    struct mp_image *image; // associated mpv image
};

struct priv {
    struct mp_log *log;
    struct mp_hwdec_ctx hwctx;

    struct mp_image_params params;

    struct drm_atomic_context *ctx;
    struct drm_frame current_frame, last_frame, old_frame;

    struct mp_rect src, dst;

    int display_w, display_h;

    struct drm_prime_handle_refs handle_refs;

    // GEM handles of the decoder's frame pool, kept between its frames
    uint32_t kept_handles[MAX_KEPT_HANDLES];
    int num_kept_handles;
    void *kept_pool; // the pool's AVHWFramesContext, as an identity only

    struct mp_rect drawn_before[2]; // of the frames that may still be flipped
};

static drmModeAtomicReq *get_request(struct ra_hwdec *hw)
{
    struct mpv_opengl_drm_params_v2 *drm_params =
        ra_get_native_resource(hw->ra_ctx->ra, "drm_params_v2");
    if (!drm_params || !drm_params->atomic_request_ptr)
        return NULL;
    return *drm_params->atomic_request_ptr;
}

// The VO's atomic context: the request the hwdec writes into is the VO's, and
// queue_flip() reads its draw-plane state from there. NULL when the VO has
// none (another context type then handles the flip).
static struct drm_atomic_context *get_vo_atomic_ctx(struct ra_hwdec *hw)
{
    struct vo *vo = hw->ra_ctx->vo;
    struct priv *p = hw->priv;
    struct drm_atomic_context *ctx;
    if (!vo || !vo->drm)
        return NULL;
    ctx = vo->drm->atomic_context;
    if (!ctx || !ctx->draw_plane || !p->ctx || !p->ctx->draw_plane ||
        ctx->draw_plane->id != p->ctx->draw_plane->id)
        return NULL;
    return ctx;
}

static void set_draw_plane_rect(struct ra_hwdec *hw, drmModeAtomicReq *request,
                                struct mp_rect rc)
{
    struct priv *p = hw->priv;
    struct drm_object *plane = p->ctx->draw_plane;
    struct mpv_opengl_drm_draw_surface_size *size =
        ra_get_native_resource(hw->ra_ctx->ra, "drm_draw_surface_size");
    struct drm_atomic_context *vo_ctx = get_vo_atomic_ctx(hw);
    struct mp_rect full = {0, 0, size->width, size->height};
    int x0 = rc.x0 * (int64_t)p->display_w / size->width;
    int y0 = rc.y0 * (int64_t)p->display_h / size->height;
    int x1 = (rc.x1 * (int64_t)p->display_w + size->width - 1) / size->width;
    int y1 = (rc.y1 * (int64_t)p->display_h + size->height - 1) / size->height;

    drm_object_set_property(request, plane, "SRC_X",  rc.x0 << 16);
    drm_object_set_property(request, plane, "SRC_Y",  rc.y0 << 16);
    drm_object_set_property(request, plane, "SRC_W",  mp_rect_w(rc) << 16);
    drm_object_set_property(request, plane, "SRC_H",  mp_rect_h(rc) << 16);
    drm_object_set_property(request, plane, "CRTC_X", x0);
    drm_object_set_property(request, plane, "CRTC_Y", y0);
    drm_object_set_property(request, plane, "CRTC_W", x1 - x0);
    drm_object_set_property(request, plane, "CRTC_H", y1 - y0);

    if (vo_ctx) {
        vo_ctx->draw_plane_partial = !mp_rect_equals(&rc, &full);
        vo_ctx->draw_plane_rect_sent = true;
        vo_ctx->draw_plane_partial_crtc[0] = x0;
        vo_ctx->draw_plane_partial_crtc[1] = y0;
        vo_ctx->draw_plane_partial_crtc[2] = x1 - x0;
        vo_ctx->draw_plane_partial_crtc[3] = y1 - y0;
    }
}

static void overlay_drawn(struct ra_hwdec *hw, const struct mp_rect *drawn)
{
    struct priv *p = hw->priv;

    // Only the VO's own draw surface holds nothing but the OSD
    if (!hw->ra_ctx->vo || !p->ctx || !p->ctx->draw_plane ||
        !p->display_w || !p->display_h)
        return;

    drmModeAtomicReq *request = get_request(hw);
    struct mpv_opengl_drm_draw_surface_size *size =
        ra_get_native_resource(hw->ra_ctx->ra, "drm_draw_surface_size");
    if (!request || !size)
        return;

    struct drm_atomic_context *vo_ctx = get_vo_atomic_ctx(hw);

    // Partial rects were refused: queue_flip() sends the whole plane.
    if (vo_ctx && vo_ctx->draw_plane_partial_disabled)
        return;

    struct mp_rect full = {0, 0, size->width, size->height};

    struct mp_rect rc = full;
    // drawn_before covers the frames a swapchain of this depth may still flip
    bool history = hw->ra_ctx->vo->opts->swapchain_depth <=
                   (int)MP_ARRAY_SIZE(p->drawn_before) + 1;
    if (drawn && p->current_frame.image && history) {
        rc = *drawn;
        for (int n = 0; n < MP_ARRAY_SIZE(p->drawn_before); n++) {
            if (mp_rect_w(p->drawn_before[n]) > 0 && mp_rect_h(p->drawn_before[n]) > 0) {
                if (mp_rect_w(rc) > 0 && mp_rect_h(rc) > 0)
                    mp_rect_union(&rc, &p->drawn_before[n]);
                else
                    rc = p->drawn_before[n];
            }
        }
        p->drawn_before[1] = p->drawn_before[0];
        p->drawn_before[0] = *drawn;
        if (!mp_rect_intersection(&rc, &full)) {
            rc = (struct mp_rect){0};
        } else {
            rc.x0 = MP_ALIGN_DOWN(rc.x0, 2);
            rc.y0 = MP_ALIGN_DOWN(rc.y0, 2);
            rc.x1 = MPMIN(MP_ALIGN_UP(rc.x1, 2), full.x1);
            rc.y1 = MPMIN(MP_ALIGN_UP(rc.y1, 2), full.y1);
        }
    } else {
        p->drawn_before[0] = p->drawn_before[1] = full;
    }

    set_draw_plane_rect(hw, request, rc);
}

static void drop_kept_handles(struct priv *p, int num)
{
    for (int n = 0; n < num; n++) {
        struct drm_gem_close arg = {.handle = p->kept_handles[n]};
        drm_prime_remove_handle_ref(&p->handle_refs, arg.handle);
        if (!drm_prime_get_handle_ref_count(&p->handle_refs, arg.handle))
            drmIoctl(p->ctx->fd, DRM_IOCTL_GEM_CLOSE, &arg);
    }
    p->num_kept_handles -= num;
    memmove(p->kept_handles, p->kept_handles + num,
            p->num_kept_handles * sizeof(p->kept_handles[0]));
}

static void drop_all_kept_handles(struct priv *p)
{
    if (p->ctx)
        drop_kept_handles(p, p->num_kept_handles);
    p->kept_pool = NULL;
}

static void keep_handles(struct priv *p, struct drm_prime_framebuffer *fb,
                         struct mp_image *image)
{
    void *pool = image->hwctx ? image->hwctx->data : NULL;

    if (pool != p->kept_pool)
        drop_kept_handles(p, p->num_kept_handles);
    p->kept_pool = pool;
    if (!pool)
        return;

    for (int i = 0; i < AV_DRM_MAX_PLANES; i++) {
        uint32_t handle = fb->gem_handles[i];
        bool kept = !handle;
        for (int n = 0; n < p->num_kept_handles && !kept; n++)
            kept = p->kept_handles[n] == handle;
        if (kept)
            continue;
        if (p->num_kept_handles == MAX_KEPT_HANDLES)
            drop_kept_handles(p, 1);
        drm_prime_add_handle_ref(&p->handle_refs, handle);
        p->kept_handles[p->num_kept_handles++] = handle;
    }
}

static void overlay_reset(struct ra_hwdec *hw)
{
    drop_all_kept_handles(hw->priv);
}

static void set_current_frame(struct ra_hwdec *hw, struct drm_frame *frame)
{
    struct priv *p = hw->priv;

    // frame will be on screen after next vsync
    // current_frame is currently the displayed frame and will be replaced
    // by frame after next vsync.
    // We used old frame as triple buffering to make sure that the drm framebuffer
    // is not being displayed when we release it.

    if (p->ctx) {
        drm_prime_destroy_framebuffer(p->log, p->ctx->fd, &p->old_frame.fb, &p->handle_refs);
    }

    mp_image_setrefp(&p->old_frame.image, p->last_frame.image);
    p->old_frame.fb = p->last_frame.fb;

    mp_image_setrefp(&p->last_frame.image, p->current_frame.image);
    p->last_frame.fb = p->current_frame.fb;

    if (frame) {
        p->current_frame.fb = frame->fb;
        mp_image_setrefp(&p->current_frame.image, frame->image);
    } else {
        memset(&p->current_frame.fb, 0, sizeof(p->current_frame.fb));
        mp_image_setrefp(&p->current_frame.image, NULL);
    }
}

static void scale_dst_rect(struct ra_hwdec *hw, int source_w, int source_h, struct mp_rect *src, struct mp_rect *dst)
{
    struct priv *p = hw->priv;

    // drm can allow to have a layer that has a different size from framebuffer
    // we scale here the destination size to video mode
    double hratio = p->display_w / (double)source_w;
    double vratio = p->display_h / (double)source_h;
    double ratio = hratio <= vratio ? hratio : vratio;

    dst->x0 = src->x0 * ratio;
    dst->x1 = src->x1 * ratio;
    dst->y0 = src->y0 * ratio;
    dst->y1 = src->y1 * ratio;

    int offset_x = (p->display_w - ratio * source_w) / 2;
    int offset_y = (p->display_h - ratio * source_h) / 2;

    dst->x0 += offset_x;
    dst->x1 += offset_x;
    dst->y0 += offset_y;
    dst->y1 += offset_y;
}

static void disable_video_plane(struct ra_hwdec *hw)
{
    struct priv *p = hw->priv;
    if (!p->ctx)
        return;

    if (!p->ctx->drmprime_video_plane)
        return;

    // Disabling the drmprime video plane is needed on some devices when using
    // the primary plane for video. Primary buffer can't be active with no
    // framebuffer associated. So we need this function to commit it right away
    // as mpv will free all framebuffers on playback end.
    drmModeAtomicReqPtr request = drmModeAtomicAlloc();
    if (request) {
        drm_object_set_property(request, p->ctx->drmprime_video_plane, "FB_ID", 0);
        drm_object_set_property(request, p->ctx->drmprime_video_plane, "CRTC_ID", 0);

        int ret = drmModeAtomicCommit(p->ctx->fd, request,
                                  0, NULL);

        if (ret)
            MP_ERR(hw, "Failed to commit disable plane request (code %d)", ret);
        drmModeAtomicFree(request);
    }
}

static int overlay_frame(struct ra_hwdec *hw, struct mp_image *hw_image,
                         struct mp_rect *src, struct mp_rect *dst, bool newframe)
{
    struct priv *p = hw->priv;
    AVDRMFrameDescriptor *desc = NULL;
    drmModeAtomicReq *request = NULL;
    struct drm_frame next_frame = {0};
    int ret;

    struct ra *ra = hw->ra_ctx->ra;

    // grab atomic request from native resources
    if (p->ctx) {
        struct mpv_opengl_drm_params_v2 *drm_params;
        drm_params = (mpv_opengl_drm_params_v2 *)ra_get_native_resource(ra, "drm_params_v2");
        if (!drm_params) {
            MP_ERR(hw, "Failed to retrieve drm params from native resources\n");
            return -1;
        }
        if (drm_params->atomic_request_ptr) {
            request = *drm_params->atomic_request_ptr;
        } else {
            MP_ERR(hw, "drm params pointer to atomic request is invalid\n");
            return -1;
        }
    }

    if (hw_image) {

        // grab draw plane windowing info to eventually upscale the overlay
        // as egl windows could be upscaled to draw plane.
        struct mpv_opengl_drm_draw_surface_size *draw_surface_size = ra_get_native_resource(ra, "drm_draw_surface_size");
        if (draw_surface_size) {
            scale_dst_rect(hw, draw_surface_size->width, draw_surface_size->height, dst, &p->dst);
        } else {
            p->dst = *dst;
        }
        p->src = *src;

        next_frame.image = hw_image;
        desc = (AVDRMFrameDescriptor *)hw_image->planes[0];

        if (desc) {
            int srcw = p->src.x1 - p->src.x0;
            int srch = p->src.y1 - p->src.y0;
            int dstw = MP_ALIGN_UP(p->dst.x1 - p->dst.x0, 2);
            int dsth = MP_ALIGN_UP(p->dst.y1 - p->dst.y0, 2);

            if (drm_prime_create_framebuffer(p->log, p->ctx->fd, desc, srcw, srch, &next_frame.fb, &p->handle_refs)) {
                ret = -1;
                goto fail;
            }
            keep_handles(p, &next_frame.fb, hw_image);

            if (request) {
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "FB_ID", next_frame.fb.fb_id);
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "CRTC_ID", p->ctx->crtc->id);
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "SRC_X",   p->src.x0 << 16);
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "SRC_Y",   p->src.y0 << 16);
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "SRC_W",   srcw << 16);
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "SRC_H",   srch << 16);
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "CRTC_X",  MP_ALIGN_DOWN(p->dst.x0, 2));
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "CRTC_Y",  MP_ALIGN_DOWN(p->dst.y0, 2));
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "CRTC_W",  dstw);
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "CRTC_H",  dsth);
                drm_object_set_property(request, p->ctx->drmprime_video_plane, "ZPOS",    0);
            } else {
                ret = drmModeSetPlane(p->ctx->fd, p->ctx->drmprime_video_plane->id, p->ctx->crtc->id, next_frame.fb.fb_id, 0,
                                      MP_ALIGN_DOWN(p->dst.x0, 2), MP_ALIGN_DOWN(p->dst.y0, 2), dstw, dsth,
                                      p->src.x0 << 16, p->src.y0 << 16 , srcw << 16, srch << 16);
                if (ret < 0) {
                    MP_ERR(hw, "Failed to set the drmprime video plane %d (buffer %d).\n",
                           p->ctx->drmprime_video_plane->id, next_frame.fb.fb_id);
                    goto fail;
                }
            }
        }
    } else {
        disable_video_plane(hw);

        while (p->current_frame.image || p->last_frame.image ||
               p->old_frame.image || p->old_frame.fb.fb_id)
          set_current_frame(hw, NULL);
        drop_all_kept_handles(p);
    }

    set_current_frame(hw, &next_frame);
    if (!hw_image)
        overlay_drawn(hw, NULL);
    return 0;

 fail:
    drm_prime_destroy_framebuffer(p->log, p->ctx->fd, &next_frame.fb, &p->handle_refs);
    return ret;
}

static void uninit(struct ra_hwdec *hw)
{
    struct priv *p = hw->priv;

    disable_video_plane(hw);
    while (p->current_frame.image || p->last_frame.image ||
           p->old_frame.image || p->old_frame.fb.fb_id)
      set_current_frame(hw, NULL);
    drop_all_kept_handles(p);

    hwdec_devices_remove(hw->devs, &p->hwctx);
    av_buffer_unref(&p->hwctx.av_device_ref);

    if (p->ctx) {
        drm_atomic_destroy_context(p->ctx);
        p->ctx = NULL;
    }
}

static int pre_init(struct ra_hwdec *hw)
{
    struct priv *p = hw->priv;
    int draw_plane, drmprime_video_plane;

    p->log = hw->log;

    void *tmp = talloc_new(NULL);
    struct drm_opts *opts = mp_get_config_group(tmp, hw->global, &drm_conf);
    draw_plane = opts->draw_plane;
    drmprime_video_plane = opts->drmprime_video_plane;
    talloc_free(tmp);

    struct mpv_opengl_drm_params_v2 *drm_params;

    drm_params = ra_get_native_resource(hw->ra_ctx->ra, "drm_params_v2");
    if (drm_params) {
        p->ctx = drm_atomic_create_context(p->log, drm_params->fd, drm_params->crtc_id,
                                           drm_params->connector_id, draw_plane, drmprime_video_plane);
        if (!p->ctx) {
            mp_err(p->log, "Failed to retrieve DRM atomic context.\n");
            return -1;
        }
        if (!p->ctx->drmprime_video_plane) {
            mp_warn(p->log, "No drmprime video plane. You might need to specify it manually using --drm-drmprime-video-plane\n");
            return -1;
        }
    } else {
        mp_verbose(p->log, "Failed to retrieve DRM fd from native display.\n");
        return -1;
    }

    drmModeCrtcPtr crtc;
    crtc = drmModeGetCrtc(p->ctx->fd, p->ctx->crtc->id);
    if (crtc) {
        p->display_w = crtc->mode.hdisplay;
        p->display_h = crtc->mode.vdisplay;
        drmModeFreeCrtc(crtc);
    }

    uint64_t has_prime;
    if (drmGetCap(p->ctx->fd, DRM_CAP_PRIME, &has_prime) < 0) {
        MP_ERR(hw, "Card does not support prime handles.\n");
        return -1;
    }

    if (has_prime) {
        drm_prime_init_handle_ref_count(p, &p->handle_refs);
    }

    disable_video_plane(hw);

    return 0;
}

static int init_drmprime(struct ra_hwdec *hw)
{
    struct priv *p = hw->priv;

    int ret = pre_init(hw);
    if (ret < 0)
        goto err;

    p->hwctx = (struct mp_hwdec_ctx) {
        .driver_name = hw->driver->name,
        .hw_imgfmt = IMGFMT_DRMPRIME,
    };

    char *device = drmGetDeviceNameFromFd2(p->ctx->fd);
    ret = av_hwdevice_ctx_create(&p->hwctx.av_device_ref,
                                 AV_HWDEVICE_TYPE_DRM, device, NULL, 0);

    if (device)
        free(device);

    if (ret < 0) {
        MP_VERBOSE(hw, "Failed to create hwdevice_ctx: %s\n", av_err2str(ret));
        goto err;
    }

    hwdec_devices_add(hw->devs, &p->hwctx);

    return 0;

err:
    uninit(hw);
    return ret;
}

#if HAVE_V4L2REQUEST
static bool plane_has_format(struct drm_object *plane, uint32_t format,
                             uint64_t modifier)
{
    drmModePropertyBlobPtr blob = drm_object_get_property_blob(plane, "IN_FORMATS");
    bool found = false;

    if (!blob)
        return false;

    struct drm_format_modifier_blob *data = blob->data;
    if (blob->length >= sizeof(*data) &&
        data->formats_offset + (uint64_t)data->count_formats * sizeof(uint32_t) <= blob->length &&
        data->modifiers_offset +
        (uint64_t)data->count_modifiers * sizeof(struct drm_format_modifier) <= blob->length)
    {
        uint32_t *formats = (uint32_t *)((char *)data + data->formats_offset);
        struct drm_format_modifier *mods =
            (struct drm_format_modifier *)((char *)data + data->modifiers_offset);

        for (uint32_t m = 0; m < data->count_modifiers && !found; m++) {
            if (mods[m].modifier != modifier)
                continue;
            for (uint32_t n = 0; n < 64 && !found; n++) {
                uint64_t index = (uint64_t)mods[m].offset + n;
                found = (mods[m].formats & (1ULL << n)) &&
                        index < data->count_formats && formats[index] == format;
            }
        }
    }

    drmModeFreePropertyBlob(blob);
    return found;
}

static int init_v4l2request(struct ra_hwdec *hw)
{
    struct priv *p = hw->priv;

    int ret = pre_init(hw);
    if (ret < 0)
        goto err;

    p->hwctx = (struct mp_hwdec_ctx) {
        .driver_name = hw->driver->name,
        .hw_imgfmt = IMGFMT_DRMPRIME,
    };

    /*
     * AVCodecHWConfig contains a combo of a pixel format and hwdevice type,
     * correct type must be created here or hwaccel will fail.
     *
     * FIXME: Create hwdevice based on type in AVCodecHWConfig
     */
    // The AFBC layout of the decoders' frames (FFmpeg hwcontext_v4l2request).
    uint64_t afbc = DRM_FORMAT_MOD_ARM_AFBC(AFBC_FORMAT_MOD_BLOCK_SIZE_16x16 |
                                            AFBC_FORMAT_MOD_SPARSE |
                                            AFBC_FORMAT_MOD_SPLIT);
    AVDictionary *opts = NULL;
    if (plane_has_format(p->ctx->drmprime_video_plane, DRM_FORMAT_YUV420_8BIT, afbc) &&
        plane_has_format(p->ctx->drmprime_video_plane, DRM_FORMAT_YUV420_10BIT, afbc))
    {
        MP_VERBOSE(hw, "The video plane takes AFBC frames, asking the decoder for them.\n");
        av_dict_set(&opts, "afbc", "1", 0);
    }

    ret = av_hwdevice_ctx_create(&p->hwctx.av_device_ref,
                                 AV_HWDEVICE_TYPE_V4L2REQUEST,
                                 NULL, opts, 0);
    av_dict_free(&opts);
    if (ret < 0) {
        MP_VERBOSE(hw, "Failed to create hwdevice_ctx: %s\n", av_err2str(ret));
        goto err;
    }

    hwdec_devices_add(hw->devs, &p->hwctx);

    return 0;

err:
    uninit(hw);
    return ret;
}
#endif

const struct ra_hwdec_driver ra_hwdec_drmprime_overlay = {
    .name = "drmprime-overlay",
    .priv_size = sizeof(struct priv),
    .imgfmts = {IMGFMT_DRMPRIME, 0},
    .device_type = AV_HWDEVICE_TYPE_DRM,
    .init = init_drmprime,
    .overlay_frame = overlay_frame,
    .uninit = uninit,
};

#if HAVE_V4L2REQUEST
const struct ra_hwdec_driver ra_hwdec_v4l2request_overlay = {
    .name = "v4l2request-overlay",
    .priv_size = sizeof(struct priv),
    .imgfmts = {IMGFMT_DRMPRIME, 0},
    .device_type = AV_HWDEVICE_TYPE_V4L2REQUEST,
    .init = init_v4l2request,
    .overlay_frame = overlay_frame,
    .overlay_drawn = overlay_drawn,
    .overlay_reset = overlay_reset,
    .uninit = uninit,
};
#endif
