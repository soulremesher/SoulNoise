# **SoulNoise v1.0**
### Production Procedural Noise Engine for SideFX Houdini 22 (Copernicus, SOPs & MaterialX / Karma XPU)

**SoulNoise** delivers **100% mathematical, visual, and functional parity across all 35 noise algorithms** in **Copernicus (OpenCL)**, **Geometry SOPs (SIMD VEX)**, and **Solaris / MaterialX (Karma CPU OSL & Karma XPU ShaderGen GLSL)**.

Instead of chaining separate nodes for coordinate projection, domain warping, fractal evaluation, derivative normal calculation, and range remapping, **SoulNoise** executes the entire pipeline in a single unified pass with bit-exact **PCG2D/PCG3D/PCG4D** hashing and true **chain-rule analytical derivatives**.

---

## **1. Architecture & Core Engine Highlights**

- **Bitwise Integer PCG2D / PCG3D / PCG4D Hashing:** Replaces floating-point `fract(dot())` polynomial hashes with deterministic 32-bit bitwise PCG hashing (`uint` in OpenCL/GLSL; masked-shift `int32` parity in VEX/OSL). Eliminates mantissa quantization at large world coordinates (`|P| > 10,000`) and guarantees identical feature placement across CPU and GPU.
- **True Chain-Rule Analytical Derivatives:** Every fractal shaping branch (`Turbulence`, `Blistered`, `Ridged`, `Ober`, `Buya`, `Luka`, `StuPl`, `Hama`, `Pezo`, `Poxo`, `Electric`, `Dents`), Worley metric (`L2`, `L2^2`, `L1`, `Chebyshev`, `Minkowski`), `Gabor`, `Sparse Convolution`, `Box`/`Mod` micro-bevels, and Maxon post-processing stage (`do_abs`, `cycle_waves`, `invert`, `low_clip`/`high_clip`, `soft_clip`, `contrast`, `gamma`, `range_mapping`) propagates exact analytical derivatives into `out_grad` and `out_normal`.
- **Smooth $C^\infty$ Orbital Worley 4D & Safe Minkowski Derivatives:** Replaces linear `w_fract` interpolation with single-hash harmonic orbital trajectories (eliminating 1-second velocity pops across integer time boundaries) and guards Minkowski gradient bases against zero-distance singularities when `minkowski_p < 1.0`.
- **Isotropic 3D `Gaseous` Curl & 3D Axis Parity:** Eliminates Z-axis singularities in `Gaseous` (`32`), `Mod Noise` (`02`), `Nutous` (`18`), and `Zada` (`22`).
- **Seamless 2D Tileability & Exact 4D Torus Normals:** Supports circular `do_loop` inside `4D Torus` mode across all backends, projects 4D torus derivatives `(gx, gy, gz, gw)` through the exact torus Jacobian to `(dN/du, dN/dv)` for undistorted COP normal maps, and wraps Cellular/Voronoi, Box, Mod, Gabor, and Sparse Convolution patterns with integer modulo cell periodicity.
- **Synchronized 7-Channel PBR Output Stack:** Outputs `out_noise`, `out_color` (with saturation & brightness), height-synchronized `out_normal`, `out_grad`, `out_roughness`, `out_metallic`, and `out_height` coherently across Copernicus, SOPs (`sn_eval_pbr_maps`), and MaterialX / OSL.
- **Spectral Filter-Width Anti-Aliasing:** Smoothly attenuates octaves via `smoothstep(0.5, 0.125, filter_width * freq_scale)` and early-exits at the Nyquist limit to prevent sub-pixel buzzing and horizon shimmering.

---

## **2. Package Structure & Installation**

```text
SoulNoise/
├── SoulNoise.json                  # Houdini 22 Package descriptor
├── README.md                       # Documentation
├── .gitignore                      # Git ignore rules
├── ocl/
│   ├── include/soulnoise_core.h    # Copernicus OpenCL 35-pattern math engine
│   └── cop_soulnoise_kernel.cl     # Seam-free 3D UV & tangent-space normal COP kernel
├── vex/
│   └── include/soulnoise_core.h    # SIMD VEX math engine (Points, Volumes, VDBs, Dual-Rest, Triplanar)
├── osl/
│   └── soulnoise.osl               # Karma CPU / OSL shader (all 35 patterns, 4 outputs)
├── mtlx/
│   └── soulnoise.mtlx              # MaterialX 1.38 nodedef + OSL & Karma XPU (genglsl) implementations
├── otls/
│   ├── cop_soulnoise.1.0.hda       # Copernicus HDA (Cop/soulnoise::1.0)
│   ├── sop_soulnoise.1.0.hda       # SOP Geometry HDA (Sop/soulnoise::1.0)
│   └── mtlx_soulnoise.1.0.hda      # MaterialX VOP HDA (Vop/mtlx_soulnoise::1.0)
├── presets/
│   └── Cop/
│       ├── soulnoise-1.0.idx       # Built-in production presets
│       └── soulnoise.idx
├── config/
│   └── Icons/soulnoise.svg         # Custom vector node icon
└── scripts/
    ├── verify_parity.py            # Cross-backend static, PCG4D bit-exact & hython HDA verification
    └── fix_cop_hda.py              # Copernicus HDA color_ramp & fp32 binding repair helper
```

### **Quick Install (Houdini 22)**
1. Copy `SoulNoise.json` into `%USERPROFILE%/Documents/houdini22.0/packages/` and set `"SOULNOISE"` to your install directory (e.g. `F:/Houdini/HDAs/SoulNoise`).
2. Launch Houdini 22 and press **TAB** → `SoulNoise` in:
   - **COPs (`copnet`)**: `Cop/soulnoise::1.0`
   - **SOPs (`geo`)**: `Sop/soulnoise::1.0`
   - **Solaris / MaterialX (`matnet` / `materiallibrary`)**: `Vop/mtlx_soulnoise::1.0`

---

## **3. Context Guides**

### **A. Copernicus (`Cop/soulnoise::1.0` / `SP_Noise`)**
- **7 Synchronized PBR Outputs:** `Noise` (Mono float), `BaseColor` (RGBA via Two-Color Blend or Custom Color Ramp with `color_saturation`/`color_brightness`), `Normal` (tangent-space normal map synced to `height_ramp`, `height_scale`, `height_invert`, `flip_y`, `normal_encoded`), `Grad` (raw analytical 3D gradient / curl vector), `Roughness` (Mono ramp & range remap), `Metalness` (Mono ramp & range remap), and `Height` (Mono ramp + `height_scale`/`height_bias`).
- **4 Optional Inputs:** `P` (3D World/Rest Position or custom UV), `Warp` (3D vector flow map), `Mask` (scalar multiplier applied post-normalization), and `SizeRef` (canvas resolution reference).
- **2-Stage GPU Min/Max Auto-Normalization:** When `auto_normalize` is enabled (default ON), a native Copernicus `statistics` pass measures exact per-canvas `minimum` and `maximum` across unmasked `raw_noise` and rescales both `v` and `grad` before post-processing and PBR ramps so every noise pattern spans the full `[0, 1]` ramp range.
- **Seam-Free 3D UV & 2D Torus Projection:** Reads `@pos` and `@warp` with exact integer pixel indexing, orthonormal `(T, B, N_surf)` tangent-space normal projection, and exact 4D torus Jacobian normals + periodic cellular/Gabor/sparse tiling in `coord_space = 2`.

### **B. Geometry SOPs (`Sop/soulnoise::1.0`)**
- **SIMD VEX Execution:** Evaluates directly on point/vertex attributes (`f@soulnoise`, optional `v@soulnoise_grad`, optional `i@soulnoise_id`) as well as Volumes / VDBs / HeightFields, with `sn_eval_pbr_maps()` and `sn_wrap_mod()` helpers for synchronized PBR channel generation.
- **Coordinate Spaces:** `Auto`, `3D Surface Position`, `3D Rest Primvar` (with **Dual-Rest** `rest` + `rest2` blending via `rest_ratio`), `2D UV Space`, `4D Torus Projection` (tileable), `Triplanar Projection` (with `blend_sharpness`), and `Custom Vector`.
- **Stacking Operations:** `Set`, `Add`, `Multiply`, `Min`, or `Max`.

### **C. MaterialX & Karma CPU / XPU (`Vop/mtlx_soulnoise::1.0`)**
- **Native Geometry Bindings:** Uses MaterialX `defaultgeomprop` inputs (`position` → `Pworld`, `in_normal` → `Nworld`, `texcoord` → `UV0`, `rest` → `rest`, `rest2` → `rest2`) with zero dynamic `string` primvar lookups for full Karma XPU GPU compatibility.
- **Analytical Tangent-Frame Bump Normals:** Computes `out_normal` directly from `in_normal` and `out_grad` scaled by `bump_amp * height_scale * (height_invert ? -1 : 1)` (`normalize(N_surf - n_gain * (grad - N_surf * dot(N_surf, grad)))`) without `calculatenormal()`.
- **7 Synchronized PBR Outputs:** `out_noise` (`float`), `out_color` (`color3`), `out_normal` (`vector3`), `out_grad` (`vector3`), `out_roughness` (`float`), `out_metallic` (`float`), and `out_height` (`float`).

---

## **4. Complete 35-Noise Catalog**

| ID | Name | Category | Description |
| :--- | :--- | :--- | :--- |
| **00** | **Standard Perlin** | Lattice | Single-octave 4D gradient Perlin noise with analytical derivatives. |
| **01** | **Box Noise** | Lattice | Uninterpolated voxel cells with smooth micro-bevel edge gradients. |
| **02** | **Mod Noise** | Lattice | Quantized 8-step modulo cells with 2D/3D beveled border gradients. |
| **03** | **Cell Noise** | Lattice | Flat-shaded cellular ID mosaic. |
| **04** | **VL Noise** | Lattice | Variable lacunarity domain-distorted gradient noise. |
| **05** | **FBM** | Fractal | Fractional Brownian motion additive cascade. |
| **06** | **Turbulence** | Fractal | Absolute-value folded billows with sharp valleys. |
| **07** | **Wavy Turbulence** | Fractal | Inter-octave sine phase-modulated turbulence. |
| **08** | **Blistered Turbulence** | Fractal | Inverted billow domes with sharp peak ridges. |
| **09** | **Displaced Turbulence** | Fractal | Domain-warped turbulence cascade. |
| **10** | **Ridged Multi Fractal** | Fractal | Musgrave terrain veins with dynamic inter-octave weighting. |
| **11** | **Ober** | Fractal | Musgrave hybrid multifractal (smooth valleys, detailed peaks). |
| **12** | **Buya** | Fractal | Multiplicative inverted-ridge cascade. |
| **13** | **Luka** | Maxon | Dual-stage domain-warped ridged turbulence (Maxon default). |
| **14** | **StuPl** | Maxon | Stucco / plastic blistered noise with derivative slope shifting. |
| **15** | **Dents** | Maxon | Craters and hammered metal surface depressions (cubic curve). |
| **16** | **Hama** | Maxon | Terraced contour islands from triangle-wave folded gradient curves. |
| **17** | **Naki** | Maxon | Viscous organic cellular blobs using polynomial smooth-minimum (`smin`). |
| **18** | **Nutous** | Maxon | Isotropic 2D/3D brain-coral convolutions and folded ridges. |
| **19** | **Pezo** | Maxon | Sedimentary rock mesas with alternating erosion pits. |
| **20** | **Poxo** | Maxon | Volcanic pumice sponge with subtracted cellular cavities. |
| **21** | **Sema** | Maxon | Angular shattered crystal slate using selectable Voronoi metrics. |
| **22** | **Zada** | Maxon | Isotropic 2D/3D vortex-swirled spirals and knotted wood burls. |
| **23** | **Cranal** | Maxon | Craggy cracked mud sutures using warped inverse cellular fields. |
| **24** | **Voronoi 1** | Voronoi | Configurable cellular metric (`F1`, `F2`, `F2-F1`, `F1+F2`, `smin`, `ID`). |
| **25** | **Voronoi 2** | Voronoi | Second-nearest feature distance (`F2`). |
| **26** | **Voronoi 3** | Voronoi | Cell border / crack distance (`F2 - F1`). |
| **27** | **Cell Voronoi** | Voronoi | Beveled stained-glass / cobblestone tiles with edge gradients. |
| **28** | **Displaced Voronoi** | Voronoi | Multi-octave domain-warped cellular fractures. |
| **29** | **Sparse Convolution** | Voronoi | Lewis impulse convolution with cubic filter window and analytical gradient. |
| **30** | **Fire** | Elemental | Anisotropic upward-advected tongues of flame (non-compounding). |
| **31** | **Electric** | Elemental | Branching razor-thin high-tension plasma arcs. |
| **32** | **Gaseous** | Elemental | Isotropic 3D curl-advected billowing smoke and nebulae. |
| **33** | **Gabor / Phasor** | Tech-Art | Oriented anisotropic Gabor waves with independent 4D hash phase. |
| **34** | **Curl Noise** | Tech-Art | Exact analytical divergence-free curl (`∇ × Ψ`). |

---

## **5. Post-Processing, Range Mapping & Presets**

- **Maxon Conditioning Stack:** `do_abs`, `cycle_waves`, `invert`, `low_clip` / `high_clip`, `soft_clip`, `brightness`, `contrast`, `gamma`.
- **7 Range Mapping Modes:** `0: Clamp 0..1`, `1: Soft Clamp (tanh)`, `2: Preserve HDR`, `3: Wrap Sawtooth`, `4: Mirror Triangle`, `5: Binary Threshold`, `6: Bipolar -1..1`.
- **8 Built-in COP Presets:** *Aged Bronze*, *Lava Flow*, *Scratched Plastic*, *Alien Veins*, *Cracked Mud*, *Electric Plasma*, *Seamless Torus Fabric*, and *Curl Advection Stream*.

---

## **6. Verification & Maintenance**

Run the cross-backend parity suite:
```powershell
python scripts/verify_parity.py
```
To also run live Houdini 22 HDA cook checks across all 35 patterns:
```powershell
hython scripts/verify_parity.py --hda
```
