#!/usr/bin/env python3
"""
Sync all SoulNoise v1.0 HDAs (COP, SOP, MaterialX) in otls/ with the PBR
output stack, per-map controls, seamless 2D periodic tiling, 4D torus
Jacobian normal projection, torus circular looping, and safe Minkowski math.

Run with Houdini 22 hython:
  hython scripts/sync_all_hdas.py
"""

import os
import re
import hou

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OTLS_DIR = os.path.join(ROOT_DIR, "otls")


def read_text(rel_path):
    p = os.path.join(ROOT_DIR, rel_path)
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def upsert_folder(ptg, folder_template):
    existing = ptg.find(folder_template.name()) or ptg.findFolder(folder_template.label())
    if existing is not None:
        ptg.remove(existing)
    for t in folder_template.parmTemplates():
        if t.name() and ptg.find(t.name()) is not None:
            ptg.remove(t.name())
    ptg.append(folder_template)


def make_scalar_ramp_template(name, label):
    t = hou.RampParmTemplate(name, label, hou.rampParmType.Float, default_value=2)
    return t


COP_STAGE1_KERNEL = r"""
#include "soulnoise_core.h"

// --- Inputs ---
#bind layer !ref?
#bind layer pos? float3 val=0
#bind layer warp? float3 val=0

// --- Outputs ---
#bind layer &!noise float
#bind layer &!grad float3

// --- Parameters ---
#bind parm noise_type int val=13
#bind parm seed int val=42
#bind parm octaves float val=4.0
#bind parm lacunarity float val=2.0
#bind parm gain float val=0.5
#bind parm sub_offset float3 val={0,0,0}

#bind parm coord_space int val=0
#bind parm scale float val=4.0
#bind parm rel_scale float3 val={1,1,1}
#bind parm offset float3 val={0,0,0}
#bind parm rotate float3 val={0,0,0}
#bind parm tile_period float2 val={4,4}
#bind parm ext_warp_amp float val=0.0
#bind parm self_warp float val=0.0

#bind parm cell_metric int val=0
#bind parm jitter float val=1.0
#bind parm minkowski_p float val=1.5
#bind parm voronoi_mode int val=0
#bind parm gabor_dir float3 val={1,0,0}
#bind parm gabor_aniso float val=1.0

#bind parm phase float val=0.0
#bind parm anim_speed float val=1.0
#bind parm do_loop int val=0
#bind parm loop_period float val=5.0

@KERNEL
{
    int has_pos = @pos.bound;
    int use_tile2d = (@coord_space == 2);
    int is_2d = (@coord_space == 1 || (@coord_space == 0 && !has_pos));

    // 1. Coordinate Setup
    float2 uv = ((float2)(@ix, @iy) + 0.5f) / (float2)(max(@xres, 1), max(@yres, 1));
    float3 P = (float3)(uv.x, uv.y, 0.0f);

    if (@coord_space == 0 || @coord_space == 3) {
        P = has_pos ? @pos : (float3)(uv.x, uv.y, 0.0f);
    }

    // 2. External Vector Warp
    if (@warp.bound && @ext_warp_amp != 0.0f) {
        P += (@warp * 2.0f - 1.0f) * @ext_warp_amp;
    }

    // 3. Transform & Center-aware Rotation
    float3 safe_rel = max(@rel_scale, (float3)(0.0001f));
    if (is_2d && !use_tile2d) {
        float3 p_centered = P - (float3)(0.5f, 0.5f, 0.0f);
        float3 p_rot = sn_rotate3D(p_centered, @rotate);
        P = (p_rot + (float3)(0.5f, 0.5f, 0.0f) + @offset) * (@scale / safe_rel);
    } else {
        P = sn_rotate3D(P + @offset, @rotate) * (@scale / safe_rel);
    }

    // 4. Time & Seamless Evaluation (supports circular loop across all spaces)
    float t = @phase * @anim_speed;
    float seed_offset = (float)(@seed) * 17.31f;
    float2 tp = max(@tile_period, (float2)(1.0f));
    int2 tile_per = (int2)(
        clamp((int)round(tp.x * max(@scale, 1e-4f) * 0.5f), 1, 256),
        clamp((int)round(tp.y * max(@scale, 1e-4f) * 0.5f), 1, 256)
    );
    float2 tile_uv = sn_fract2(uv + @offset.xy * 0.1f);
    float r1 = (tp.x * @scale) / 6.2831853f;
    float r2 = (tp.y * @scale) / 6.2831853f;
    float a1 = tile_uv.x * 6.2831853f;
    float a2 = tile_uv.y * 6.2831853f;

    float4 res_ng = (float4)(0.0f);
    float ng_dw = 0.0f;
    int used_uv_space = 0;

    if (@do_loop && @loop_period > 0.001f) {
        float period = @loop_period;
        float t0 = fmod(t, period);
        if (t0 < 0.0f) t0 += period;
        float t1 = t0 - period;
        float blend = 0.5f - 0.5f * cos((t0 / period) * 6.2831853f);

        float dw0 = 0.0f, dw1 = 0.0f;
        int u0 = 0, u1 = 0;
        float4 p0 = use_tile2d
            ? (float4)(r1 * cos(a1), r1 * sin(a1), r2 * cos(a2), r2 * sin(a2) + t0 + seed_offset)
            : (float4)(P, t0 + seed_offset);
        float4 p1 = use_tile2d
            ? (float4)(r1 * cos(a1), r1 * sin(a1), r2 * cos(a2), r2 * sin(a2) + t1 + seed_offset)
            : (float4)(P, t1 + seed_offset);

        float4 ng0 = evaluate_soulnoise_ex(
            @noise_type, p0, tile_uv, tile_per, use_tile2d,
            @octaves, @lacunarity, @gain, @sub_offset,
            @cell_metric, @jitter, @minkowski_p, @self_warp,
            @gabor_dir, @gabor_aniso, @voronoi_mode, use_tile2d ? 0 : is_2d,
            (uint)max(@seed, 0), 0.0f, &dw0, &u0
        );
        float4 ng1 = evaluate_soulnoise_ex(
            @noise_type, p1, tile_uv, tile_per, use_tile2d,
            @octaves, @lacunarity, @gain, @sub_offset,
            @cell_metric, @jitter, @minkowski_p, @self_warp,
            @gabor_dir, @gabor_aniso, @voronoi_mode, use_tile2d ? 0 : is_2d,
            (uint)max(@seed, 0), 0.0f, &dw1, &u1
        );
        res_ng = mix(ng0, ng1, blend);
        ng_dw = mix(dw0, dw1, blend);
        used_uv_space = u0;
    } else if (use_tile2d) {
        float4 P_torus = (float4)(r1 * cos(a1), r1 * sin(a1), r2 * cos(a2), r2 * sin(a2) + t + seed_offset);
        res_ng = evaluate_soulnoise_ex(
            @noise_type, P_torus, tile_uv, tile_per, 1,
            @octaves, @lacunarity, @gain, @sub_offset,
            @cell_metric, @jitter, @minkowski_p, @self_warp,
            @gabor_dir, @gabor_aniso, @voronoi_mode, 0,
            (uint)max(@seed, 0), 0.0f, &ng_dw, &used_uv_space
        );
    } else {
        res_ng = evaluate_soulnoise(
            @noise_type, (float4)(P, t + seed_offset),
            @octaves, @lacunarity, @gain, @sub_offset,
            @cell_metric, @jitter, @minkowski_p, @self_warp,
            @gabor_dir, @gabor_aniso, @voronoi_mode, is_2d
        );
    }

    float v = res_ng.x;
    float3 grad = res_ng.yzw;

    // Project 4D torus gradient (gx, gy, gz, gw) via exact torus Jacobian to (dN/du, dN/dv, 0)
    if (use_tile2d && !used_uv_space) {
        float du = (tp.x * @scale) * (-sin(a1) * grad.x + cos(a1) * grad.y);
        float dv = (tp.y * @scale) * (-sin(a2) * grad.z + cos(a2) * ng_dw);
        grad = (float3)(du, dv, 0.0f);
    }

    @noise.set(v);
    @grad.set(grad);
}
"""

COP_PBR_STAGE_KERNEL = r"""
inline float pbr_fract(float x) { return x - floor(x); }

// --- Inputs ---
#bind layer raw_noise float
#bind layer raw_grad float3
#bind layer min_val float
#bind layer max_val float
#bind layer mask? float val=1.0f

// --- Outputs (7 Synchronized PBR & Utility Channels) ---
#bind layer &!Noise float
#bind layer &!BaseColor float4
#bind layer &!Normal float3
#bind layer &!Grad float3
#bind layer &!Roughness float
#bind layer &!Metalness float
#bind layer &!Height float

// --- Shaping & PBR Parameters ---
#bind parm auto_normalize int val=1
#bind parm do_abs int val=0
#bind parm cycles float val=0.0
#bind parm invert int val=0
#bind parm low_clip float val=0.0
#bind parm high_clip float val=1.0
#bind parm soft_clip float val=0.0
#bind parm brightness float val=0.0
#bind parm contrast float val=0.0
#bind parm gamma float val=1.0
#bind parm range_mode int val=0
#bind parm bump_amp float val=1.0
#bind parm color_mode int val=0
#bind parm color1 float3 val={0,0,0}
#bind parm color2 float3 val={1,1,1}
#bind ramp color_ramp float3

#bind parm color_saturation float val=1.0
#bind parm color_brightness float val=1.0
#bind parm use_roughness_ramp int val=1
#bind parm roughness_min float val=0.2
#bind parm roughness_max float val=0.85
#bind parm roughness_invert int val=0
#bind ramp roughness_ramp float
#bind parm use_metallic_ramp int val=1
#bind parm metallic_min float val=0.0
#bind parm metallic_max float val=1.0
#bind parm metallic_invert int val=0
#bind ramp metallic_ramp float
#bind parm use_height_ramp int val=1
#bind parm height_scale float val=1.0
#bind parm height_bias float val=0.0
#bind parm height_invert int val=0
#bind ramp height_ramp float
#bind parm flip_y int val=0
#bind parm normal_encoded int val=1

@KERNEL
{
    float v = @raw_noise;
    float3 grad = @raw_grad;

    // 1. Canvas Min/Max Auto-Normalization (before post-processing & ramps)
    if (@auto_normalize != 0) {
        float mn = @min_val.bufferIndex((int2)(0, 0));
        float mx = @max_val.bufferIndex((int2)(0, 0));
        float span = mx - mn;
        if (span > 1.0e-5f) {
            float inv_span = 1.0f / span;
            v = clamp((v - mn) * inv_span, 0.0f, 1.0f);
            grad *= inv_span;
        }
    }

    // 2. Post-Processing & Chain-Rule Derivative Propagation
    float d_post = 1.0f;
    if (@do_abs) {
        float s = v * 2.0f - 1.0f;
        d_post *= (s >= 0.0f) ? 2.0f : -2.0f;
        v = fabs(s);
    }
    if (@cycles > 0.0001f) {
        float arg = v * 6.2831853f * @cycles;
        d_post *= (0.5f * 6.2831853f * @cycles * sin(arg));
        v = 0.5f - 0.5f * cos(arg);
    }
    if (@invert) {
        v = 1.0f - v;
        d_post = -d_post;
    }

    float denom = max(@high_clip - @low_clip, 0.0001f);
    float inv_denom = 1.0f / denom;
    float clipped = (v - @low_clip) * inv_denom;
    if (@soft_clip > 0.001f) {
        float c01 = clamp(clipped, 0.0f, 1.0f);
        float sc = smoothstep(0.0f, 1.0f, c01);
        float d_sc = (clipped > 0.0f && clipped < 1.0f) ? (6.0f * c01 * (1.0f - c01)) : 0.0f;
        d_post *= mix(1.0f, d_sc, @soft_clip) * inv_denom;
        v = mix(clipped, sc, @soft_clip);
    } else {
        d_post *= inv_denom;
        v = clipped;
    }

    v = (v - 0.5f) * (1.0f + @contrast) + 0.5f + @brightness;
    d_post *= (1.0f + @contrast);

    if (@gamma != 1.0f && v > 0.0f) {
        float inv_g = 1.0f / max(@gamma, 0.01f);
        d_post *= inv_g * pow(v, inv_g - 1.0f);
        v = pow(v, inv_g);
    } else if (@gamma != 1.0f && v <= 0.0f) {
        d_post = 0.0f;
    }

    if (@range_mode == 0) {
        if (v <= 0.0f || v >= 1.0f) d_post = 0.0f;
        v = clamp(v, 0.0f, 1.0f);
    } else if (@range_mode == 1) {
        float th = tanh((v - 0.5f) * 2.0f);
        d_post *= (1.0f - th * th);
        v = 0.5f + 0.5f * th;
    } else if (@range_mode == 3) {
        v = pbr_fract(v);
    } else if (@range_mode == 4) {
        float f2 = pbr_fract(v * 0.5f) * 2.0f - 1.0f;
        if (f2 < 0.0f) d_post = -d_post;
        v = fabs(f2);
    } else if (@range_mode == 5) {
        v = (v >= 0.5f) ? 1.0f : 0.0f;
        d_post = 0.0f;
    }

    if (@mask.bound) {
        v *= @mask;
        d_post *= @mask;
    }
    grad *= d_post;

    // 3. Write 7 Synchronized PBR & Utility Outputs
    @Noise.set(v);
    @Grad.set(grad);

    float t_ramp = clamp(v, 0.0f, 1.0f);

    float h0 = (@use_height_ramp != 0) ? @height_ramp.getAt(t_ramp) : v;
    if (@height_invert != 0) h0 = 1.0f - h0;
    @Height.set(h0 * @height_scale + @height_bias);

    float d_hr = 1.0f;
    if (@use_height_ramp != 0) {
        float hp = @height_ramp.getAt(clamp(t_ramp + 0.004f, 0.0f, 1.0f));
        float hm = @height_ramp.getAt(clamp(t_ramp - 0.004f, 0.0f, 1.0f));
        d_hr = (hp - hm) * 125.0f;
    }
    if (@height_invert != 0) d_hr = -d_hr;
    float n_gain = @bump_amp * @height_scale * d_hr;
    float2 ng_xy = grad.xy * n_gain;
    if (@flip_y != 0) ng_xy.y = -ng_xy.y;
    float3 nrm = normalize((float3)(-ng_xy.x, -ng_xy.y, 1.0f));
    @Normal.set((@normal_encoded != 0) ? (nrm * 0.5f + 0.5f) : nrm);

    float3 rgb = (@color_mode == 0) ? mix(@color1, @color2, t_ramp) : @color_ramp.getAt(t_ramp);
    float luma = dot(rgb, (float3)(0.2126f, 0.7152f, 0.0722f));
    rgb = mix((float3)(luma), rgb, max(@color_saturation, 0.0f));
    rgb = max(rgb * max(@color_brightness, 0.0f), (float3)(0.0f));
    @BaseColor.set((float4)(rgb.x, rgb.y, rgb.z, 1.0f));

    float r = (@use_roughness_ramp != 0) ? clamp(@roughness_ramp.getAt(t_ramp), 0.0f, 1.0f) : t_ramp;
    if (@roughness_invert != 0) r = 1.0f - r;
    @Roughness.set(clamp(mix(@roughness_min, @roughness_max, r), 0.0f, 1.0f));

    float m = (@use_metallic_ramp != 0) ? clamp(@metallic_ramp.getAt(t_ramp), 0.0f, 1.0f) : t_ramp;
    if (@metallic_invert != 0) m = 1.0f - m;
    @Metalness.set(clamp(mix(@metallic_min, @metallic_max, m), 0.0f, 1.0f));
}
"""


def link_opencl_bindings(cl_node, hda_node, specs):
    cl_node.parm("bindings").set(len(specs))
    for bi, (bname, btype, bdef, kind) in enumerate(specs, start=1):
        cl_node.parm(f"bindings{bi}_name").set(bname)
        cl_node.parm(f"bindings{bi}_type").set(btype)
        if kind == "float":
            p = cl_node.parm(f"bindings{bi}_fval")
            p.deleteAllKeyframes()
            p.set(bdef)
            p.setExpression(f'ch("../{bname}")')
        elif kind == "int":
            p = cl_node.parm(f"bindings{bi}_intval")
            p.deleteAllKeyframes()
            p.set(bdef)
            p.setExpression(f'ch("../{bname}")')
        elif kind == "float3":
            tup = hda_node.parmTuple(bname)
            for k, subp in enumerate(tup):
                vp = cl_node.parm(f"bindings{bi}_v3val{k + 1}")
                vp.deleteAllKeyframes()
                vp.set(bdef[k])
                vp.setExpression(f'ch("../{subp.name()}")')
        elif kind == "ramp_rgb":
            cl_node.parm(f"bindings{bi}_ramptype").set(1)
            cl_node.parm(f"bindings{bi}_rampsize").set(1024)
            rp = cl_node.parm(f"bindings{bi}_ramp_rgb")
            rp.deleteAllKeyframes()
            hou.hscript(
                f"opmultiparm {cl_node.path()} "
                f"'bindings{bi}_ramp_rgb#pos' '../{bname}#pos' "
                f"'bindings{bi}_ramp_rgb#cr' '../{bname}#cr' "
                f"'bindings{bi}_ramp_rgb#cg' '../{bname}#cg' "
                f"'bindings{bi}_ramp_rgb#cb' '../{bname}#cb' "
                f"'bindings{bi}_ramp_rgb#interp' '../{bname}#interp'"
            )
            rp.set(2)
            rp.setExpression(f'ch("../{bname}")')
            for stop in (1, 2):
                for suf in ("pos", "cr", "cg", "cb", "interp"):
                    cl_node.parm(f"bindings{bi}_ramp_rgb{stop}{suf}").setExpression(f'ch("../{bname}{stop}{suf}")')
        elif kind == "ramp_flt":
            cl_node.parm(f"bindings{bi}_ramptype").set(0)
            cl_node.parm(f"bindings{bi}_rampsize").set(1024)
            rp = cl_node.parm(f"bindings{bi}_ramp")
            rp.deleteAllKeyframes()
            hou.hscript(
                f"opmultiparm {cl_node.path()} "
                f"'bindings{bi}_ramp#pos' '../{bname}#pos' "
                f"'bindings{bi}_ramp#value' '../{bname}#value' "
                f"'bindings{bi}_ramp#interp' '../{bname}#interp'"
            )
            rp.set(2)
            rp.setExpression(f'ch("../{bname}")')
            for stop in (1, 2):
                for suf in ("pos", "value", "interp"):
                    cl_node.parm(f"bindings{bi}_ramp{stop}{suf}").setExpression(f'ch("../{bname}{stop}{suf}")')


def sync_cop_hda():
    hda_path = os.path.join(OTLS_DIR, "cop_soulnoise.1.0.hda").replace("\\", "/")
    hou.hda.installFile(hda_path)
    defn = hou.hda.definitionsInFile(hda_path)[0]
    defn.setMaxNumOutputs(7)

    # Update embedded soulnoise_core.h section
    core_h = read_text("ocl/include/soulnoise_core.h")
    defn.addSection("soulnoise_core.h", core_h)

    img = hou.node("/img") or hou.node("/").createNode("cop2", "img_sync_tmp")
    copnet = img.createNode("copnet", "sn_cop_sync_tmp")
    node = copnet.createNode("soulnoise::1.0", "sn_cop")
    node.allowEditingOfContents()

    # 1. Update HDA UI (auto_normalize toggle in tab_main_3 + PBR Maps tab)
    ptg = defn.parmTemplateGroup()
    if ptg.find("auto_normalize") is None:
        an_parm = hou.ToggleParmTemplate("auto_normalize", "Auto Normalize (0..1)", default_value=True)
        ptg.insertBefore("do_abs", an_parm)

    tab_pbr = hou.FolderParmTemplate("tab_pbr", "PBR Maps", folder_type=hou.folderType.Tabs)
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("color_saturation", "Color Saturation", 1, default_value=(1.0,), min=0.0, max=2.0))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("color_brightness", "Color Brightness", 1, default_value=(1.0,), min=0.0, max=3.0))
    tab_pbr.addParmTemplate(hou.SeparatorParmTemplate("pbr_sep1"))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("use_roughness_ramp", "Use Roughness Ramp", default_value=True))
    tab_pbr.addParmTemplate(make_scalar_ramp_template("roughness_ramp", "Roughness Ramp"))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("roughness_min", "Roughness Min", 1, default_value=(0.2,), min=0.0, max=1.0))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("roughness_max", "Roughness Max", 1, default_value=(0.85,), min=0.0, max=1.0))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("roughness_invert", "Invert Roughness", default_value=False))
    tab_pbr.addParmTemplate(hou.SeparatorParmTemplate("pbr_sep2"))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("use_metallic_ramp", "Use Metallic Ramp", default_value=True))
    tab_pbr.addParmTemplate(make_scalar_ramp_template("metallic_ramp", "Metallic Ramp"))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("metallic_min", "Metallic Min", 1, default_value=(0.0,), min=0.0, max=1.0))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("metallic_max", "Metallic Max", 1, default_value=(1.0,), min=0.0, max=1.0))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("metallic_invert", "Invert Metallic", default_value=False))
    tab_pbr.addParmTemplate(hou.SeparatorParmTemplate("pbr_sep3"))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("use_height_ramp", "Use Height Ramp", default_value=True))
    tab_pbr.addParmTemplate(make_scalar_ramp_template("height_ramp", "Height Ramp"))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("height_scale", "Height Scale", 1, default_value=(1.0,), min=0.0, max=5.0))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("height_bias", "Height Bias", 1, default_value=(0.0,), min=-2.0, max=2.0))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("height_invert", "Invert Height", default_value=False))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("flip_y", "Flip Normal Y", default_value=False))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("normal_encoded", "Encode Normal [0..1]", default_value=True))
    upsert_folder(ptg, tab_pbr)

    for rname in ("color_ramp", "roughness_ramp", "metallic_ramp", "height_ramp"):
        rpt = ptg.find(rname)
        if rpt is not None:
            rpt.setScriptCallback("")
            ptg.replace(rname, rpt)
    defn.setParmTemplateGroup(ptg)

    # 2. Configure Stage 1: soulnoise_cl (raw noise + grad)
    inp_node = node.node("inputs")
    sw_node = node.node("size_switch")
    cl = node.node("soulnoise_cl")
    cl.parm("kernelcode").set(COP_STAGE1_KERNEL)
    cl.parm("inputs").set(3)
    for ii, (iname, itype, iopt) in enumerate([("ref", 7, 1), ("pos", 4, 1), ("warp", 4, 1)], start=1):
        cl.parm(f"input{ii}_name").set(iname)
        cl.parm(f"input{ii}_type").set(itype)
        cl.parm(f"input{ii}_optional").set(iopt)
    cl.setInput(0, sw_node, 0)
    cl.setInput(1, inp_node, 0)
    cl.setInput(2, inp_node, 1)
    if len(cl.inputs()) > 3:
        cl.setInput(3, None)

    cl.parm("outputs").set(2)
    cl.parm("output1_name").set("noise")
    cl.parm("output1_type").set(2)
    cl.parm("output1_precision").set(0)
    cl.parm("output2_name").set("grad")
    cl.parm("output2_type").set(4)
    cl.parm("output2_precision").set(0)

    stage1_specs = [
        ("noise_type",   0, 13,               "int"),
        ("seed",         0, 42,               "int"),
        ("octaves",      1, 4.0,              "float"),
        ("lacunarity",   1, 2.0,              "float"),
        ("gain",         1, 0.5,              "float"),
        ("sub_offset",   3, (0.0, 0.0, 0.0),  "float3"),
        ("coord_space",  0, 0,                "int"),
        ("scale",        1, 4.0,              "float"),
        ("rel_scale",    3, (1.0, 1.0, 1.0),  "float3"),
        ("offset",       3, (0.0, 0.0, 0.0),  "float3"),
        ("rotate",       3, (0.0, 0.0, 0.0),  "float3"),
        ("tile_period",  2, (4.0, 4.0),       "float2"),
        ("ext_warp_amp", 1, 0.0,              "float"),
        ("self_warp",    1, 0.0,              "float"),
        ("cell_metric",  0, 0,                "int"),
        ("jitter",       1, 1.0,              "float"),
        ("minkowski_p",  1, 1.5,              "float"),
        ("voronoi_mode", 0, 0,                "int"),
        ("gabor_dir",    3, (1.0, 0.0, 0.0),  "float3"),
        ("gabor_aniso",  1, 1.0,              "float"),
        ("phase",        1, 0.0,              "float"),
        ("anim_speed",   1, 1.0,              "float"),
        ("do_loop",      0, 0,                "int"),
        ("loop_period",  1, 5.0,              "float"),
    ]
    cl.parm("bindings").set(len(stage1_specs))
    for bi, (bname, btype, bdef, kind) in enumerate(stage1_specs, start=1):
        cl.parm(f"bindings{bi}_name").set(bname)
        cl.parm(f"bindings{bi}_type").set(btype)
        if kind == "float":
            p = cl.parm(f"bindings{bi}_fval"); p.deleteAllKeyframes(); p.set(bdef); p.setExpression(f'ch("../{bname}")')
        elif kind == "int":
            p = cl.parm(f"bindings{bi}_intval"); p.deleteAllKeyframes(); p.set(bdef); p.setExpression(f'ch("../{bname}")')
        elif kind == "float2":
            for k, subp in enumerate(node.parmTuple(bname)):
                vp = cl.parm(f"bindings{bi}_v2val{k + 1}"); vp.deleteAllKeyframes(); vp.set(bdef[k]); vp.setExpression(f'ch("../{subp.name()}")')
        elif kind == "float3":
            for k, subp in enumerate(node.parmTuple(bname)):
                vp = cl.parm(f"bindings{bi}_v3val{k + 1}"); vp.deleteAllKeyframes(); vp.set(bdef[k]); vp.setExpression(f'ch("../{subp.name()}")')

    # 3. Rebuild Stage 2 (statistics COP) & Stage 3 (pbr_maps_cl) cleanly
    for old_name in ("noise_stats", "pbr_maps_cl"):
        old_n = node.node(old_name)
        if old_n is not None:
            old_n.destroy()

    st = node.createNode("statistics", "noise_stats")
    st.setInput(0, cl, 0)

    pbr_cl = node.createNode("opencl", "pbr_maps_cl")
    pbr_cl.parm("kernelcode").set(COP_PBR_STAGE_KERNEL)
    pbr_cl.parm("inputs").set(5)
    for ii, (iname, itype, iopt) in enumerate([
        ("raw_noise", 2, 0), ("raw_grad", 4, 0), ("min_val", 2, 0), ("max_val", 2, 0), ("mask", 2, 1)
    ], start=1):
        pbr_cl.parm(f"input{ii}_name").set(iname)
        pbr_cl.parm(f"input{ii}_type").set(itype)
        pbr_cl.parm(f"input{ii}_optional").set(iopt)
    pbr_cl.setInput(0, cl, 0)
    pbr_cl.setInput(1, cl, 1)
    pbr_cl.setInput(2, st, 1)
    pbr_cl.setInput(3, st, 2)
    pbr_cl.setInput(4, inp_node, 2)

    pbr_cl.parm("outputs").set(7)
    for idx, (oname, otype) in enumerate([
        ("Noise", 2), ("BaseColor", 5), ("Normal", 4), ("Grad", 4),
        ("Roughness", 2), ("Metalness", 2), ("Height", 2),
    ], start=1):
        pbr_cl.parm(f"output{idx}_name").set(oname)
        pbr_cl.parm(f"output{idx}_type").set(otype)
        if oname == "Grad":
            pbr_cl.parm(f"output{idx}_precision").set(0)

    stage3_specs = [
        ("auto_normalize",     0, 1,               "int"),
        ("do_abs",             0, 0,               "int"),
        ("cycles",             1, 0.0,             "float"),
        ("invert",             0, 0,               "int"),
        ("low_clip",           1, 0.0,             "float"),
        ("high_clip",          1, 1.0,             "float"),
        ("soft_clip",          1, 0.0,             "float"),
        ("brightness",         1, 0.0,             "float"),
        ("contrast",           1, 0.0,             "float"),
        ("gamma",              1, 1.0,             "float"),
        ("range_mode",         0, 0,               "int"),
        ("bump_amp",           1, 1.0,             "float"),
        ("color_mode",         0, 0,               "int"),
        ("color1",             3, (0.0, 0.0, 0.0), "float3"),
        ("color2",             3, (1.0, 1.0, 1.0), "float3"),
        ("color_ramp",         5, None,            "ramp_rgb"),
        ("color_saturation",   1, 1.0,             "float"),
        ("color_brightness",   1, 1.0,             "float"),
        ("use_roughness_ramp", 0, 1,               "int"),
        ("roughness_min",      1, 0.2,             "float"),
        ("roughness_max",      1, 0.85,            "float"),
        ("roughness_invert",   0, 0,               "int"),
        ("roughness_ramp",     5, None,            "ramp_flt"),
        ("use_metallic_ramp",  0, 1,               "int"),
        ("metallic_min",       1, 0.0,             "float"),
        ("metallic_max",       1, 1.0,             "float"),
        ("metallic_invert",    0, 0,               "int"),
        ("metallic_ramp",      5, None,            "ramp_flt"),
        ("use_height_ramp",    0, 1,               "int"),
        ("height_scale",       1, 1.0,             "float"),
        ("height_bias",        1, 0.0,             "float"),
        ("height_invert",      0, 0,               "int"),
        ("height_ramp",        5, None,            "ramp_flt"),
        ("flip_y",             0, 0,               "int"),
        ("normal_encoded",     0, 1,               "int"),
    ]
    link_opencl_bindings(pbr_cl, node, stage3_specs)

    out_node = node.node("outputs")
    for idx in range(7):
        out_node.setInput(idx, pbr_cl, idx)

    node.layoutChildren()
    defn.updateFromNode(node)
    defn.setMaxNumOutputs(7)

    # 4. Update DialogScript port names & signature
    ds = defn.sections()["DialogScript"].contents()
    ds = re.sub(
        r'(    input\t[^\r\n]+\r?\n)+(    output\t[^\r\n]+\r?\n)+    signature\t[^\r\n]+',
        (
            "    input\tP\tP\n"
            "    input\tWarp\tWarp\n"
            "    input\tMask\tMask\n"
            "    input\tSizeRef\tSizeRef\n"
            "    output\tNoise\tNoise\n"
            "    output\tBaseColor\tBaseColor\n"
            "    output\tNormal\tNormal\n"
            "    output\tGrad\tGrad\n"
            "    output\tRoughness\tRoughness\n"
            "    output\tMetalness\tMetalness\n"
            "    output\tHeight\tHeight\n"
            "    signature\tdefault\tMono\t{ RGB RGB Mono Metadata }\t{ Mono RGBA RGB RGB Mono Mono Mono }"
        ),
        ds,
        count=1,
    )
    defn.addSection("DialogScript", ds)
    defn.save(hda_path)

    # 5. Export Soul Painter SP_Noise HDA alongside other SP_* HDAs
    sp_hda_path = r"H:/My Drive/AssetLib/HDAs/COPs/SP_Noise.hda"
    if os.path.isfile(sp_hda_path):
        os.remove(sp_hda_path)
    defn.copyToHDAFile(sp_hda_path, new_name="SP_Noise", new_menu_name="SP_Noise")
    hou.hda.installFile(sp_hda_path)
    sp_defn = hou.hda.definitionsInFile(sp_hda_path)[0]
    sp_ds = sp_defn.sections()["DialogScript"].contents()
    sp_ds = re.sub(r"    name\t[^\r\n]+", "    name\tSP_Noise", sp_ds, count=1)
    sp_ds = re.sub(r"    script\t[^\r\n]+", "    script\tSP_Noise", sp_ds, count=1)
    sp_ds = re.sub(r"    label\t[^\r\n]+", "    label\tSP_Noise", sp_ds, count=1)
    sp_defn.addSection("DialogScript", sp_ds)
    sp_shelf = """<?xml version="1.0" encoding="UTF-8"?>
<shelfDocument>
  <!-- This file contains definitions of shelves, toolbars, and tools.
 It should not be hand-edited when it is being used by the application.
 Note, that two definitions of the same element are not allowed in
 a single file. -->

  <tool name="$HDA_DEFAULT_TOOL" label="$HDA_LABEL" icon="$HDA_ICON">
    <toolMenuContext name="viewer">
      <contextNetType>COP</contextNetType>
    </toolMenuContext>
    <toolMenuContext name="network">
      <contextOpType>$HDA_TABLE_AND_NAME</contextOpType>
    </toolMenuContext>
    <toolSubmenu>SoulPainter</toolSubmenu>
    <script scriptType="python"><![CDATA[import coptoolutils

coptoolutils.genericTool(kwargs, '$HDA_NAME')]]></script>
  </tool>
</shelfDocument>
"""
    sp_defn.addSection("Tools.shelf", sp_shelf)
    sp_defn.save(sp_hda_path)

    copnet.destroy()
    print(f"[PASS] Synced {hda_path} and exported {sp_hda_path}")


def sync_sop_hda():
    hda_path = os.path.join(OTLS_DIR, "sop_soulnoise.1.0.hda").replace("\\", "/")
    hou.hda.installFile(hda_path)
    defn = hou.hda.definitionsInFile(hda_path)[0]

    # Update embedded soulnoise_core.h section
    vex_h = read_text("vex/include/soulnoise_core.h")
    defn.addSection("soulnoise_core.h", vex_h)

    obj = hou.node("/obj")
    geo = obj.createNode("geo", "sn_sop_sync_tmp")
    node = geo.createNode("soulnoise::1.0", "sn_sop")
    node.allowEditingOfContents()

    ptg = defn.parmTemplateGroup()
    tab_pbr = hou.FolderParmTemplate("tab_pbr", "PBR Maps", folder_type=hou.folderType.Tabs)
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("export_pbr", "Export PBR Attributes (Cd, roughness, metallic, height)", default_value=False))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("color1", "Color 1", 3, default_value=(0.0, 0.0, 0.0), naming_scheme=hou.parmNamingScheme.RGBA, look=hou.parmLook.ColorSquare))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("color2", "Color 2", 3, default_value=(1.0, 1.0, 1.0), naming_scheme=hou.parmNamingScheme.RGBA, look=hou.parmLook.ColorSquare))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("color_saturation", "Color Saturation", 1, default_value=(1.0,), min=0.0, max=2.0))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("color_brightness", "Color Brightness", 1, default_value=(1.0,), min=0.0, max=3.0))
    tab_pbr.addParmTemplate(hou.SeparatorParmTemplate("sop_pbr_sep1"))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("roughness_min", "Roughness Min", 1, default_value=(0.2,), min=0.0, max=1.0))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("roughness_max", "Roughness Max", 1, default_value=(0.85,), min=0.0, max=1.0))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("roughness_invert", "Invert Roughness", default_value=False))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("metallic_min", "Metallic Min", 1, default_value=(0.0,), min=0.0, max=1.0))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("metallic_max", "Metallic Max", 1, default_value=(1.0,), min=0.0, max=1.0))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("metallic_invert", "Invert Metallic", default_value=False))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("height_scale", "Height Scale", 1, default_value=(1.0,), min=0.0, max=5.0))
    tab_pbr.addParmTemplate(hou.FloatParmTemplate("height_bias", "Height Bias", 1, default_value=(0.0,), min=-2.0, max=2.0))
    tab_pbr.addParmTemplate(hou.ToggleParmTemplate("height_invert", "Invert Height", default_value=False))
    upsert_folder(ptg, tab_pbr)
    defn.setParmTemplateGroup(ptg)

    wrangle = node.node("soulnoise_core")
    marker = "\n// --- 6. Synchronized PBR Attribute Export ---"
    base_snippet = wrangle.parm("snippet").eval().split(marker)[0].rstrip()
    pbr_snippet = marker + """
if (chi("../export_pbr") != 0) {
    vector pbr_c1 = chv("../color1");
    vector pbr_c2 = chv("../color2");
    vector out_cd = set(0, 0, 0);
    float out_r = 0.2, out_m = 0.0, out_h = 0.0;
    sn_eval_pbr_maps(
        v, pbr_c1, pbr_c2,
        chf("../color_saturation"), chf("../color_brightness"),
        chf("../roughness_min"), chf("../roughness_max"), chi("../roughness_invert"),
        chf("../metallic_min"), chf("../metallic_max"), chi("../metallic_invert"),
        chf("../height_scale"), chf("../height_bias"), chi("../height_invert"),
        out_cd, out_r, out_m, out_h
    );
    v@Cd = out_cd;
    f@roughness = out_r;
    f@metallic = out_m;
    f@height = out_h;
}
"""
    wrangle.parm("snippet").set(base_snippet + "\n" + pbr_snippet)

    defn.updateFromNode(node)
    defn.save(hda_path)
    geo.destroy()
    print(f"[PASS] Synced {hda_path} (VEX engine + PBR attribute export)")


def sync_mtlx_hda():
    hda_path = os.path.join(OTLS_DIR, "mtlx_soulnoise.1.0.hda").replace("\\", "/")
    hou.hda.installFile(hda_path)
    defn = hou.hda.definitionsInFile(hda_path)[0]
    defn.setMaxNumOutputs(6)

    mat = hou.node("/mat") or hou.node("/obj").createNode("matnet", "sn_mat_sync_tmp")
    node = mat.createNode("mtlx_soulnoise::1.0", "sn_mtlx")
    node.allowEditingOfContents()

    ptg = defn.parmTemplateGroup()
    folder_pbr = hou.FolderParmTemplate("folder_pbr", "PBR Maps", folder_type=hou.folderType.Tabs)
    folder_pbr.addParmTemplate(hou.FloatParmTemplate("roughness_min", "Roughness Min", 1, default_value=(0.2,), min=0.0, max=1.0))
    folder_pbr.addParmTemplate(hou.FloatParmTemplate("roughness_max", "Roughness Max", 1, default_value=(0.85,), min=0.0, max=1.0))
    folder_pbr.addParmTemplate(hou.ToggleParmTemplate("roughness_invert", "Invert Roughness", default_value=False))
    folder_pbr.addParmTemplate(hou.FloatParmTemplate("metallic_min", "Metallic Min", 1, default_value=(0.0,), min=0.0, max=1.0))
    folder_pbr.addParmTemplate(hou.FloatParmTemplate("metallic_max", "Metallic Max", 1, default_value=(1.0,), min=0.0, max=1.0))
    folder_pbr.addParmTemplate(hou.ToggleParmTemplate("metallic_invert", "Invert Metallic", default_value=False))
    folder_pbr.addParmTemplate(hou.FloatParmTemplate("height_scale", "Height Scale", 1, default_value=(1.0,), min=0.0, max=5.0))
    folder_pbr.addParmTemplate(hou.FloatParmTemplate("height_bias", "Height Bias", 1, default_value=(0.0,), min=-2.0, max=2.0))
    folder_pbr.addParmTemplate(hou.ToggleParmTemplate("height_invert", "Invert Height", default_value=False))
    upsert_folder(ptg, folder_pbr)
    defn.setParmTemplateGroup(ptg)

    # Remove any old pbr_* helper nodes for idempotency
    for child in list(node.children()):
        if child.name().startswith("pbr_"):
            child.destroy()

    final_noise = node.node("final_noise")
    subout = node.node("suboutput1")

    def make_inv_branch(prefix, inv_parm):
        inv_node = node.createNode("mtlxinvert", f"{prefix}_inv")
        inv_node.setInput(0, final_noise, 0)
        which_c = node.createNode("mtlxconstant", f"{prefix}_which")
        which_c.parm("signature").set("integer")
        which_c.parm("value").setExpression(f'chi("../{inv_parm}")')
        sw = node.createNode("mtlxswitch", f"{prefix}_sw")
        sw.setInput(0, final_noise, 0)
        sw.setInput(1, inv_node, 0)
        sw.setInput(10, which_c, 0)
        return sw

    # Roughness chain -> suboutput slot 4 (index 7)
    r_sw = make_inv_branch("pbr_rough", "roughness_invert")
    r_remap = node.createNode("mtlxremap", "pbr_rough_remap")
    r_remap.setInput(0, r_sw, 0)
    r_remap.parm("outlow").setExpression('ch("../roughness_min")')
    r_remap.parm("outlow").set(0.2) if False else None
    r_remap.parm("outhigh").setExpression('ch("../roughness_max")')
    r_clamp = node.createNode("mtlxclamp", "pbr_rough_clamp")
    r_clamp.setInput(0, r_remap, 0)

    # Metallic chain -> suboutput slot 5 (index 8)
    m_sw = make_inv_branch("pbr_metal", "metallic_invert")
    m_remap = node.createNode("mtlxremap", "pbr_metal_remap")
    m_remap.setInput(0, m_sw, 0)
    m_remap.parm("outlow").setExpression('ch("../metallic_min")')
    m_remap.parm("outhigh").setExpression('ch("../metallic_max")')
    m_clamp = node.createNode("mtlxclamp", "pbr_metal_clamp")
    m_clamp.setInput(0, m_remap, 0)

    # Height chain -> suboutput slot 6 (index 9)
    h_sw = make_inv_branch("pbr_height", "height_invert")
    h_scale_c = node.createNode("mtlxconstant", "pbr_height_scale_c")
    h_scale_c.parm("value").setExpression('ch("../height_scale")')
    h_mul = node.createNode("mtlxmultiply", "pbr_height_mul")
    h_mul.setInput(0, h_sw, 0)
    h_mul.setInput(1, h_scale_c, 0)
    h_bias_c = node.createNode("mtlxconstant", "pbr_height_bias_c")
    h_bias_c.parm("value").setExpression('ch("../height_bias")')
    h_add = node.createNode("mtlxadd", "pbr_height_add")
    h_add.setInput(0, h_mul, 0)
    h_add.setInput(1, h_bias_c, 0)

    # Connect to suboutput1 starting at 'next' (index 7, then 8, then 9)
    subout.setInput(7, r_clamp, 0)
    subout.parm("name4").set("roughness")
    subout.parm("label4").set("Roughness")
    subout.setInput(8, m_clamp, 0)
    subout.parm("name5").set("metallic")
    subout.parm("label5").set("Metallic")
    subout.setInput(9, h_add, 0)
    subout.parm("name6").set("height")
    subout.parm("label6").set("Height")

    defn.updateFromNode(node)
    defn.setMaxNumOutputs(6)
    defn.save(hda_path)
    node.destroy()
    print(f"[PASS] Synced {hda_path} (MaterialX PBR roughness/metallic/height outputs)")


if __name__ == "__main__":
    sync_cop_hda()
    sync_sop_hda()
    sync_mtlx_hda()
    print("ALL HDA SYNCS COMPLETED.")
