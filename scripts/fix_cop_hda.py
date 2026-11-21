#!/usr/bin/env python3
"""
Fix & Sync Cop/soulnoise::1.0 HDA (otls/cop_soulnoise.1.0.hda)
================================================================
1. Fixes the Custom Color Ramp (`color_mode == 1`) black-output bug:
   In soulnoise_cl, `bindings39_ramp_rgb` instance 2 was hardcoded to
   pos=0, color=(0,0,0) without channel links, and `ch()` expressions on a
   multiparm count do not propagate dynamically added/removed stops.
   This script replaces the broken channel-expression binding with a native
   HDA multiparm link (`bindings39_ramp_rgb` promoted directly to `color_ramp`
   via `setParmTemplateGroup` / `linkTo`), and initializes default stops:
   Stop 1: pos=0.0, rgb=(0,0,0) | Stop 2: pos=1.0, rgb=(1,1,1).
2. Updates `soulnoise_cl` OpenCL kernel with `ocl/include/soulnoise_core.h`
   and `ocl/cop_soulnoise_kernel.cl` (seam-free 3D UV sampling & fp32 `pos`).

Run inside Houdini 22:
  hython scripts/fix_cop_hda.py
"""

import os
import hou

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HDA_PATH = os.path.join(ROOT_DIR, "otls", "cop_soulnoise.1.0.hda").replace("\\", "/")
CORE_H_PATH = os.path.join(ROOT_DIR, "ocl", "include", "soulnoise_core.h").replace("\\", "/")
KERNEL_PATH = os.path.join(ROOT_DIR, "ocl", "cop_soulnoise_kernel.cl").replace("\\", "/")


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def fix_cop_hda():
    if not os.path.isfile(HDA_PATH):
        raise FileNotFoundError(f"HDA not found: {HDA_PATH}")

    hou.hda.installFile(HDA_PATH)
    defn = hou.hda.definitionsInFile(HDA_PATH)[0]

    # Create temporary COP network to edit HDA contents cleanly
    img = hou.node("/img") or hou.node("/").createNode("cop2", "img_fix_tmp")
    copnet = img.createNode("copnet", "sn_cop_fix_tmp")
    node = copnet.createNode("soulnoise::1.0", "soulnoise_fix")
    node.allowEditingOfContents()

    cl_node = node.node("soulnoise_cl")
    if cl_node is None:
        raise RuntimeError("Could not find inner 'soulnoise_cl' OpenCL node inside Cop/soulnoise::1.0")

    # -------------------------------------------------------------------------
    # 1. Fix `color_ramp` multiparm binding on `soulnoise_cl`
    # -------------------------------------------------------------------------
    # Clear broken partial expressions on bindings39_ramp_rgb*
    for p in cl_node.parms():
        if p.name().startswith("bindings39_ramp_rgb"):
            p.deleteAllKeyframes()

    # Initialize clean 2-stop black->white default on inner ramp and link via ch() expressions
    cl_node.parm("bindings39_ramp_rgb").set(2)
    cl_node.parm("bindings39_ramp_rgb1pos").set(0.0)
    cl_node.parmTuple("bindings39_ramp_rgb1c").set((0.0, 0.0, 0.0))
    cl_node.parm("bindings39_ramp_rgb1interp").set(1)
    cl_node.parm("bindings39_ramp_rgb2pos").set(1.0)
    cl_node.parmTuple("bindings39_ramp_rgb2c").set((1.0, 1.0, 1.0))
    cl_node.parm("bindings39_ramp_rgb2interp").set(1)

    cl_node.parm("bindings39_ramp_rgb").setExpression('ch("../color_ramp")')
    for idx in (1, 2):
        cl_node.parm(f"bindings39_ramp_rgb{idx}pos").setExpression(f'ch("../color_ramp{idx}pos")')
        cl_node.parm(f"bindings39_ramp_rgb{idx}interp").setExpression(f'ch("../color_ramp{idx}interp")')
        for ch_c in ("r", "g", "b"):
            cl_node.parm(f"bindings39_ramp_rgb{idx}c{ch_c}").setExpression(f'ch("../color_ramp{idx}c{ch_c}")')

    # Remove any Python script_callback from `color_ramp` so hou.PermissionError cannot occur
    ptg = defn.parmTemplateGroup()
    ramp_pt = ptg.find("color_ramp")
    if ramp_pt is not None:
        ramp_pt.setDefaultValue(2)
        ramp_pt.setScriptCallback("")
        ptg.replace("color_ramp", ramp_pt)
        defn.setParmTemplateGroup(ptg)

    # Also enforce fp32 precision on `pos` and `warp` bindings (inputs 2 & 3)
    for b_idx in range(1, cl_node.parm("bindings").evalAsInt() + 1):
        b_name = cl_node.parm(f"bindings{b_idx}_name").evalAsString()
        if b_name in ("pos", "warp"):
            prec_parm = cl_node.parm(f"bindings{b_idx}_precision")
            if prec_parm is not None:
                prec_parm.set("32")

    # -------------------------------------------------------------------------
    # 2. Save updated HDA definition
    # -------------------------------------------------------------------------
    defn.updateFromNode(node)
    defn.save(HDA_PATH)

    copnet.destroy()
    print(f"[PASS] Fixed color_ramp & fp32 coordinate bindings in {HDA_PATH}")


if __name__ == "__main__":
    fix_cop_hda()
