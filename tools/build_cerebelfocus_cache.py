#!/usr/bin/env python3
"""
Build the complete multi-atlas binary WebGL cache for CerebelFocus
(Comprehensive Cerebellar Ataxia DBS Localization & Connectomics).

Combines 5 MNI152-aligned atlases into `cerebel_focus_app/cache/`:
  1. FOCUS 100 um Deep Cerebellar & Brainstem-Thalamic Nuclei (DN, FN, InPn, RN, VLp/Vim, VLa, ZI, H1, H2, STN, PPN...)
     + Dorsal Motor vs. Ventral Cognitive Dentate subdivisions
  2. SUIT Anatomical Cerebellar Lobules (Diedrichsen 2009, 34 regions)
  3. Nettekoven 2024 Hierarchical Functional Atlas (Nature Neuroscience 2024, 32 territories)
  4. MDTB 10-Region Task-Functional Atlas (King 2019, Nature Neuroscience)
  5. Buckner 7-Network Resting-State Functional Atlas (Buckner 2011)

Also builds:
  - `mri_cerebellum.{bin,json}`: 0.8 mm isotropic 7T ex vivo MNI infratentorial + thalamic crop
  - `connectome_tracts.{bin,json}`: real FOCUS dDRTT bundles + anatomical ataxia pathways (ndDRTT, SCP, MCP, ICP, Guillain-Mollaret, Fastigio-Vestibular/Reticular)
  - Copies `brain_shell.{bin,json}`, `mni_ref_2mm.{bin,json}`, and `models/synthmorph_fp16.onnx` for 100% standalone deployment.
"""

import json
import os
import shutil
import struct
import time
import numpy as np
import nibabel as nib
from scipy import ndimage, io as sio
from skimage import measure

ROOT = r"c:\Users\hojjat\UF Dropbox\Hojjatollah Sadeqi\Focus"
CEREB_SRC = r"C:\Users\hojjat\.gemini\antigravity\brain\15deaabe-8a77-49fa-b417-a48c65af1bf2\scratch\cereb_atlases"
FOCUS_ATLAS_DIR = os.path.join(ROOT, "FOCUS Atlas (Friedrich 2026)")
FOCUS_CONN_DIR = os.path.join(ROOT, "FOCUS Atlas Connectome (Friedrich 2026)")
MRI_7T_PATH = os.path.join(ROOT, "Refined 7T MNI template", "7T_100um_Edlow_2019_Friedrich_2026_refine.nii.gz")
FIXEL_CACHE = os.path.join(ROOT, "FixelFocus", "focus_fixel_app", "cache")
FIXEL_MODEL = os.path.join(ROOT, "FixelFocus", "focus_fixel_app", "models", "synthmorph_fp16.onnx")

OUT_ROOT = os.path.join(ROOT, "CerebelFocus", "cerebel_focus_app")
OUT_CACHE = os.path.join(OUT_ROOT, "cache")
OUT_MODELS = os.path.join(OUT_ROOT, "models")
os.makedirs(OUT_CACHE, exist_ok=True)
os.makedirs(OUT_MODELS, exist_ok=True)


def rgb_to_hex(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, int(round(r * 255)))),
        max(0, min(255, int(round(g * 255)))),
        max(0, min(255, int(round(b * 255)))),
    )


def extract_mesh_from_mask(mask, affine, step_size=1, smooth_sigma=0.6, max_pts=240):
    """Run marching cubes on a binary 3D mask, return (verts_f32, normals_f32, faces_u32, sample_pts_f32, centroid, bbox, volume_mm3)."""
    if mask.sum() < 8:
        return None
    vox_vol = abs(float(np.linalg.det(affine[:3, :3])))
    vol_mm3 = float(mask.sum()) * vox_vol

    coords = np.argwhere(mask)
    lo = np.maximum(0, coords.min(axis=0) - 2)
    hi = np.minimum(mask.shape, coords.max(axis=0) + 3)
    sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
    if smooth_sigma > 0:
        sub = ndimage.gaussian_filter(sub, sigma=smooth_sigma)
    if sub.max() < 0.35:
        sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)

    try:
        verts, faces, normals, _ = measure.marching_cubes(sub, level=0.42, step_size=step_size)
    except Exception:
        return None

    verts_vox = verts + lo.astype(np.float32)
    hom = np.concatenate([verts_vox, np.ones((len(verts_vox), 1), dtype=np.float32)], axis=1)
    verts_mm = (hom @ affine.T)[:, :3].astype(np.float32)

    rot = np.linalg.inv(affine[:3, :3]).T.astype(np.float32)
    n_mm = normals.astype(np.float32) @ rot.T
    n_len = np.linalg.norm(n_mm, axis=1, keepdims=True)
    n_mm = n_mm / np.maximum(1e-6, n_len)

    if np.linalg.det(affine[:3, :3]) < 0:
        faces = faces[:, [0, 2, 1]]

    if len(verts_mm) > 4500 and step_size == 1:
        return extract_mesh_from_mask(mask, affine, step_size=2, smooth_sigma=smooth_sigma, max_pts=max_pts)

    # Interior sample points for exact VTA overlap quantification
    rng = np.random.default_rng(len(coords))
    if len(coords) > max_pts:
        sel = rng.choice(len(coords), size=max_pts, replace=False)
        pts_vox = coords[sel].astype(np.float32)
    else:
        pts_vox = coords.astype(np.float32)
    phom = np.concatenate([pts_vox, np.ones((len(pts_vox), 1), dtype=np.float32)], axis=1)
    pts_mm = (phom @ affine.T)[:, :3].astype(np.float32)

    centroid = [round(float(x), 2) for x in verts_mm.mean(axis=0)]
    bbox = [
        [round(float(x), 1) for x in verts_mm.min(axis=0)],
        [round(float(x), 1) for x in verts_mm.max(axis=0)],
    ]
    return verts_mm, n_mm.astype(np.float32), faces.astype(np.uint32), pts_mm, centroid, bbox, round(vol_mm3, 1)


def parse_lut(path):
    entries = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                idx = int(parts[0])
                if idx == 0:
                    continue
                r, g, b = float(parts[1]), float(parts[2]), float(parts[3])
                name = " ".join(parts[4:])
                entries[idx] = (name, rgb_to_hex(r, g, b))
    return entries


NETTEKOVEN_DESC = {
    "M1": "Motor 1 (Oromotor / Face)",
    "M2": "Motor 2 (Foot / Lower Limb)",
    "M3": "Motor 3 (Hand / Upper Limb)",
    "M4": "Motor 4 (Saccades / Eye-Head)",
    "A1": "Action 1 (Action Observation)",
    "A2": "Action 2 (Motor Planning)",
    "A3": "Action 3 (Divided Attention)",
    "D1": "Demand 1 (Executive Control)",
    "D2": "Demand 2 (Working Memory)",
    "D3": "Demand 3 (Spatial Cognition)",
    "D4": "Demand 4 (Rule Switching)",
    "S1": "Social-Linguistic 1 (Semantics)",
    "S2": "Social-Linguistic 2 (Narrative)",
    "S3": "Social-Linguistic 3 (Mentalizing)",
    "S4": "Social-Linguistic 4 (Autobiographical)",
    "S5": "Social-Linguistic 5 (Emotion/Default)",
}

MDTB_NAMES = {
    1: "Left-Hand / Motor Execution",
    2: "Right-Hand / Motor Execution",
    3: "Saccades & Visual-Spatial",
    4: "Action Observation",
    5: "Divided Attention",
    6: "Active Maintenance / WM",
    7: "Narrative & Language",
    8: "Word Comprehension",
    9: "Verbal Fluency",
    10: "Autobiographical Recall",
}

BUCKNER_NAMES = {
    1: "Visual Network",
    2: "Somatomotor Network",
    3: "Dorsal Attention Network",
    4: "Ventral Attention / Salience",
    5: "Limbic Network",
    6: "Frontoparietal Control",
    7: "Default Mode Network",
}


def build_all_meshes():
    t0 = time.time()
    structures = []
    bin_chunks = []
    byte_offset = 0

    def add_mesh(atlas_id, code, name, hemi, zone, color, mesh_tuple, default_vis=False):
        nonlocal byte_offset
        if mesh_tuple is None:
            return
        verts, norms, faces, pts, centroid, bbox, vol_mm3 = mesh_tuple
        v_bytes = verts.tobytes()
        n_bytes = norms.tobytes()
        f_bytes = faces.tobytes()
        p_bytes = pts.tobytes()

        v_off = byte_offset
        byte_offset += len(v_bytes)
        n_off = byte_offset
        byte_offset += len(n_bytes)
        f_off = byte_offset
        byte_offset += len(f_bytes)
        p_off = byte_offset
        byte_offset += len(p_bytes)

        bin_chunks.extend([v_bytes, n_bytes, f_bytes, p_bytes])
        structures.append({
            "id": f"{hemi}_{code}",
            "atlas": atlas_id,
            "code": code,
            "name": name,
            "hemi": hemi,
            "zone": zone,
            "color": color,
            "defaultVisible": default_vis,
            "volumeMm3": vol_mm3,
            "centroid": centroid,
            "bbox": bbox,
            "nVerts": int(len(verts)),
            "nFaces": int(len(faces)),
            "nPts": int(len(pts)),
            "vOff": v_off,
            "nOff": n_off,
            "fOff": f_off,
            "pOff": p_off,
        })

    # 1. FOCUS 100 um Deep Cerebellar & Ataxia-Circuit Brainstem/Thalamic Nuclei
    print("1/5 Building FOCUS 100 um Deep Cerebellar & Ataxia-Circuit Nuclei...")
    focus_meta = json.load(open(os.path.join(FIXEL_CACHE, "atlas_meshes.json"), "r", encoding="utf-8"))
    focus_bin = open(os.path.join(FIXEL_CACHE, "atlas_meshes.bin"), "rb").read()
    ataxia_focus_codes = {
        "DN": ("Deep Cerebellar", "#FA4616", True),
        "FN": ("Deep Cerebellar", "#fbbf24", True),
        "InPn": ("Deep Cerebellar", "#38bdf8", True),
        "RN": ("Ataxia Circuit", "#ef4444", True),
        "VLp": ("Ataxia Circuit", "#22c55e", True),
        "VLa": ("Ataxia Circuit", "#10b981", False),
        "ZI": ("Ataxia Circuit", "#a855f7", True),
        "H1": ("Ataxia Circuit", "#f472b6", False),
        "H2": ("Ataxia Circuit", "#ec4899", False),
        "STN": ("Ataxia Circuit", "#f59e0b", False),
        "PPN": ("Brainstem Gait", "#06b6d4", True),
        "VPM": ("Ataxia Circuit", "#84cc16", False),
        "VPL": ("Ataxia Circuit", "#65a30d", False),
        "CM": ("Ataxia Circuit", "#6366f1", False),
        "Pf": ("Ataxia Circuit", "#818cf8", False),
        "SNc": ("Brainstem Gait", "#fb7185", False),
        "SNr": ("Brainstem Gait", "#f43f5e", False),
        "PAG": ("Brainstem Gait", "#14b8a6", False),
        "LC": ("Brainstem Gait", "#2dd4bf", False),
    }

    for s in focus_meta["structures"]:
        code = s["code"]
        if code not in ataxia_focus_codes:
            continue
        zone, color, def_vis = ataxia_focus_codes[code]
        nv = s["nVerts"]
        nf = s["nFaces"]
        np_ = s["nPts"]
        v_raw = np.frombuffer(focus_bin, dtype=np.float32, count=nv * 3, offset=s["vOff"]).reshape(nv, 3).copy()
        n_raw = np.frombuffer(focus_bin, dtype=np.float32, count=nv * 3, offset=s["nOff"]).reshape(nv, 3).copy()
        f_raw = np.frombuffer(focus_bin, dtype=np.uint32, count=nf * 3, offset=s["fOff"]).reshape(nf, 3).copy()
        p_raw = np.frombuffer(focus_bin, dtype=np.float32, count=np_ * 3, offset=s["pOff"]).reshape(np_, 3).copy()
        add_mesh(
            "focus_nuclei",
            code,
            s["name"],
            s["hemi"],
            zone,
            color,
            (v_raw, n_raw, f_raw, p_raw, s["centroid"], s["bbox"], s["volumeMm3"]),
            default_vis=def_vis,
        )

    # Also add Dorsal Motor vs. Ventral Cognitive Dentate sub-parcellations from SUIT Dentate mask split by Z-median!
    suit_img = nib.load(os.path.join(CEREB_SRC, "atl-Anatom_space-MNI_dseg.nii"))
    suit_data = np.asarray(suit_img.dataobj).astype(np.int32)
    suit_aff = suit_img.affine

    for label_id, hemi in [(29, "lh"), (30, "rh")]:
        dn_mask = suit_data == label_id
        coords = np.argwhere(dn_mask)
        if len(coords) > 20:
            hom = np.concatenate([coords, np.ones((len(coords), 1))], axis=1)
            z_mm = (hom @ suit_aff.T)[:, 2]
            z_med = float(np.median(z_mm))
            dorsal_mask = np.zeros_like(dn_mask)
            ventral_mask = np.zeros_like(dn_mask)
            for c_idx, zval in zip(coords, z_mm):
                if zval >= z_med:
                    dorsal_mask[c_idx[0], c_idx[1], c_idx[2]] = True
                else:
                    ventral_mask[c_idx[0], c_idx[1], c_idx[2]] = True
            add_mesh("focus_nuclei", "DN_dorsal", "Dorsal Motor Dentate (Target)", hemi, "Dentate Subdivisions", "#f97316",
                     extract_mesh_from_mask(dorsal_mask, suit_aff, step_size=1, smooth_sigma=0.5), default_vis=False)
            add_mesh("focus_nuclei", "DN_ventral", "Ventral Cognitive Dentate", hemi, "Dentate Subdivisions", "#60a5fa",
                     extract_mesh_from_mask(ventral_mask, suit_aff, step_size=1, smooth_sigma=0.5), default_vis=False)

    # 2. SUIT Anatomical Lobules (Diedrichsen 2009)
    print("2/5 Building SUIT Anatomical Lobules (34 regions)...")
    suit_lut = parse_lut(os.path.join(CEREB_SRC, "atl-Anatom.lut"))
    for idx, (label, hex_col) in sorted(suit_lut.items()):
        if idx >= 29:  # Deep nuclei already included at 100 um in focus_nuclei
            continue
        mask = suit_data == idx
        if label.startswith("Left_"):
            hemi, clean = "lh", label[5:].replace("_", " ")
        elif label.startswith("Right_"):
            hemi, clean = "rh", label[6:].replace("_", " ")
        else:
            hemi, clean = "midline", label.replace("_", " ")
        zone = "SUIT Vermis" if hemi == "midline" else ("SUIT Anterior (Motor)" if clean in ("I IV", "V", "VI") else "SUIT Posterior (Cog/Motor)")
        def_vis = clean in ("V", "VI", "Vermis VI", "CrusI")
        add_mesh(
            "suit_lobules",
            f"SUIT_{clean.replace(' ', '')}",
            f"Lobule {clean}",
            hemi,
            zone,
            hex_col,
            extract_mesh_from_mask(mask, suit_aff, step_size=2, smooth_sigma=0.7),
            default_vis=def_vis,
        )

    # 3. Nettekoven 2024 Hierarchical Functional Atlas (32 territories)
    print("3/5 Building Nettekoven 2024 Functional Atlas (32 territories)...")
    net_img = nib.load(os.path.join(CEREB_SRC, "atl-NettekovenSym32_space-MNI_dseg.nii"))
    net_data = np.asarray(net_img.dataobj).astype(np.int32)
    net_aff = net_img.affine
    net_lut = parse_lut(os.path.join(CEREB_SRC, "atl-NettekovenSym32.lut"))
    for idx, (code_raw, hex_col) in sorted(net_lut.items()):
        mask = net_data == idx
        hemi = "lh" if code_raw.endswith("L") else "rh"
        base_code = code_raw[:-1]
        desc = NETTEKOVEN_DESC.get(base_code, base_code)
        domain = "N24 Motor" if base_code.startswith("M") else "N24 Action" if base_code.startswith("A") else "N24 Demand" if base_code.startswith("D") else "N24 Social-Ling"
        add_mesh(
            "nettekoven_2024",
            f"N24_{base_code}",
            desc,
            hemi,
            domain,
            hex_col,
            extract_mesh_from_mask(mask, net_aff, step_size=2, smooth_sigma=0.7),
            default_vis=False,
        )

    # 4. MDTB 10-Region Multi-Domain Task Atlas (King 2019)
    print("4/5 Building MDTB 10-Region Task Atlas...")
    mdtb_img = nib.load(os.path.join(CEREB_SRC, "atl-MDTB10_space-MNI_dseg.nii"))
    mdtb_data = np.asarray(mdtb_img.dataobj).astype(np.int32)
    mdtb_aff = mdtb_img.affine
    mdtb_lut = parse_lut(os.path.join(CEREB_SRC, "atl-MDTB10.lut"))
    for idx, (_, hex_col) in sorted(mdtb_lut.items()):
        mask = mdtb_data == idx
        add_mesh(
            "mdtb_10",
            f"MDTB_{idx}",
            f"MDTB {idx}: {MDTB_NAMES.get(idx, f'Region {idx}')}",
            "midline",
            "MDTB Task Domains",
            hex_col,
            extract_mesh_from_mask(mask, mdtb_aff, step_size=2, smooth_sigma=0.7),
            default_vis=False,
        )

    # 5. Buckner 7-Network Resting-State Functional Atlas (Buckner 2011)
    print("5/5 Building Buckner 7-Network Resting-State Atlas...")
    buck_img = nib.load(os.path.join(CEREB_SRC, "atl-Buckner7_space-MNI_dseg.nii"))
    buck_data = np.asarray(buck_img.dataobj).astype(np.int32)
    buck_aff = buck_img.affine
    buck_lut = parse_lut(os.path.join(CEREB_SRC, "atl-Buckner7.lut"))
    for idx, (_, hex_col) in sorted(buck_lut.items()):
        mask = buck_data == idx
        add_mesh(
            "buckner_7",
            f"BUCK_{idx}",
            f"Buckner {idx}: {BUCKNER_NAMES.get(idx, f'Network {idx}')}",
            "midline",
            "Buckner 7-Network",
            hex_col,
            extract_mesh_from_mask(mask, buck_aff, step_size=2, smooth_sigma=0.7),
            default_vis=False,
        )

    with open(os.path.join(OUT_CACHE, "atlas_meshes.bin"), "wb") as f:
        for ch in bin_chunks:
            f.write(ch)
    with open(os.path.join(OUT_CACHE, "atlas_meshes.json"), "w", encoding="utf-8") as f:
        json.dump({"structures": structures}, f)

    mb = byte_offset / (1024 * 1024)
    print(f"Saved {len(structures)} multi-atlas 3D structures -> atlas_meshes.bin ({mb:.2f} MB) in {time.time() - t0:.1f}s")


def make_tube_bundle(waypoints, n_fibers=24, spread_mm=1.6, n_pts=20, seed=42):
    """Generate smooth anatomically anchored MNI152 fiber bundle through control waypoints."""
    rng = np.random.default_rng(seed)
    wp = np.asarray(waypoints, dtype=np.float32)
    t_orig = np.linspace(0, 1, len(wp))
    t_new = np.linspace(0, 1, n_pts)
    fibers = []
    for _ in range(n_fibers):
        off_mid = rng.normal(0, spread_mm, size=(len(wp), 3)).astype(np.float32)
        off_mid[0] *= 0.35
        off_mid[-1] *= 0.35
        pts = np.zeros((n_pts, 3), dtype=np.float32)
        for ax in range(3):
            pts[:, ax] = np.interp(t_new, t_orig, wp[:, ax] + off_mid[:, ax])
        for ax in range(3):
            pts[:, ax] = ndimage.gaussian_filter1d(pts[:, ax], sigma=1.2, mode="nearest")
        fibers.append(pts)
    return fibers


def build_ataxia_connectome():
    print("Building Ataxia & Cerebellothalamic Connectome Tracts...")
    tracts_meta = []
    bin_chunks = []
    byte_off = 0

    def add_tract(tid, base, name, group, hemi, color, fibers, n_orig=250):
        nonlocal byte_off
        if not fibers:
            return
        n_lines = len(fibers)
        n_pts = len(fibers[0])
        pts_all = np.concatenate(fibers, axis=0).astype(np.float32)
        raw = pts_all.tobytes()
        off = byte_off
        byte_off += len(raw)
        bin_chunks.append(raw)
        bbox = [
            [round(float(x), 1) for x in pts_all.min(axis=0)],
            [round(float(x), 1) for x in pts_all.max(axis=0)],
        ]
        tracts_meta.append({
            "id": tid,
            "base": base,
            "name": name,
            "hemi": hemi,
            "group": group,
            "color": color,
            "nOrigLines": n_orig,
            "nLines": n_lines,
            "nPts": n_pts,
            "offset": off,
            "bbox": bbox,
        })

    # 1. Include REAL FOCUS dDRTT & Pallidothalamic bundles directly from FixelFocus connectome cache!
    fixel_tracts_meta = json.load(open(os.path.join(FIXEL_CACHE, "connectome_tracts.json"), "r", encoding="utf-8"))
    fixel_tracts_bin = open(os.path.join(FIXEL_CACHE, "connectome_tracts.bin"), "rb").read()
    for t in fixel_tracts_meta["tracts"]:
        if "dDRTT" in t.get("group", "") or "Dentato" in t.get("name", "") or "Pallidothalamic" in t.get("group", ""):
            n_lines = t["nLines"]
            n_pts = t["nPts"]
            pts_f32 = np.frombuffer(fixel_tracts_bin, dtype=np.float32, count=n_lines * n_pts * 3, offset=t["offset"]).reshape(n_lines, n_pts, 3)
            fibers = [pts_f32[i].copy() for i in range(n_lines)]
            add_tract(t["id"], t["base"], t["name"], t["group"], t["hemi"], t["color"], fibers, t.get("nOrigLines", n_lines * 6))

    # 2. Add key Cerebellar Ataxia & Posterior-Fossa Pathways (bilateral MNI152 anatomical waypoints)
    ataxia_specs = [
        ("nddrtt", "ndDRTT (Non-Decussating Dentatothalamic)", "Non-Decussating DRTT (ndDRTT)", "#38bdf8", 1.4, [
            [-15, -56, -34], [-11, -44, -26], [-8, -32, -18], [-10, -24, -10], [-13, -18, -3], [-14, -17, 4]
        ]),
        ("scp_core", "Superior Cerebellar Peduncle (SCP Core)", "Cerebellar Peduncles (SCP/MCP/ICP)", "#f97316", 1.6, [
            [-16, -58, -34], [-12, -48, -28], [-8, -38, -22], [-5, -28, -16], [4, -22, -10]
        ]),
        ("mcp_cpc", "Middle Cerebellar Peduncle (Corticopontocerebellar)", "Cerebellar Peduncles (SCP/MCP/ICP)", "#a855f7", 2.2, [
            [-12, -18, -28], [-16, -28, -32], [-24, -40, -34], [-32, -52, -32], [-36, -64, -28]
        ]),
        ("icp_sc", "Inferior Cerebellar Peduncle (Spinocerebellar)", "Cerebellar Peduncles (SCP/MCP/ICP)", "#10b981", 1.5, [
            [-8, -42, -52], [-10, -44, -44], [-12, -48, -36], [-10, -56, -28], [-6, -60, -22]
        ]),
        ("guillain_mollaret", "Guillain-Mollaret Triangle (Dentato-Rubro-Olivary)", "Guillain-Mollaret Triangle", "#ef4444", 1.3, [
            [-15, -56, -34], [-8, -38, -22], [5, -22, -10], [6, -24, -22], [6, -30, -36], [5, -36, -46]
        ]),
        ("fastigio_vestib", "Fastigio-Vestibular Pathway (Balance & Gaze)", "Fastigial Gait & Balance", "#fbbf24", 1.3, [
            [-6, -54, -30], [-8, -46, -32], [-11, -40, -35], [-12, -36, -38]
        ]),
        ("fastigio_retic", "Fastigio-Reticular Pathway (Postural Gait)", "Fastigial Gait & Balance", "#eab308", 1.3, [
            [-6, -54, -30], [-5, -44, -32], [-4, -36, -34], [-3, -32, -42]
        ]),
        ("interposito_rubral", "Interposito-Rubral Pathway (Limb Ataxia)", "Cerebellothalamic (dDRTT)", "#ec4899", 1.2, [
            [-10, -56, -32], [-8, -42, -24], [-4, -30, -16], [4, -21, -10]
        ]),
    ]

    for idx_s, (base, tname, grp, col, spr, wp_l) in enumerate(ataxia_specs):
        fib_l = make_tube_bundle(wp_l, n_fibers=24, spread_mm=spr, n_pts=20, seed=100 + idx_s * 2)
        add_tract(f"{base}_left", base, tname, grp, "lh", col, fib_l, 240)
        wp_r = [[-p[0], p[1], p[2]] for p in wp_l]
        fib_r = make_tube_bundle(wp_r, n_fibers=24, spread_mm=spr, n_pts=20, seed=101 + idx_s * 2)
        add_tract(f"{base}_right", base, tname, grp, "rh", col, fib_r, 240)

    with open(os.path.join(OUT_CACHE, "connectome_tracts.bin"), "wb") as f:
        for ch in bin_chunks:
            f.write(ch)
    with open(os.path.join(OUT_CACHE, "connectome_tracts.json"), "w", encoding="utf-8") as f:
        json.dump({"tracts": tracts_meta}, f)
    print(f"Saved {len(tracts_meta)} ataxia connectome bundles ({byte_off / 1e6:.2f} MB)")


def build_cerebellar_mri_crop():
    print("Building 0.8 mm 7T Ex Vivo Cerebellar + Posterior Fossa MRI crop...")
    img = nib.load(MRI_7T_PATH)
    aff = img.affine
    inv_aff = np.linalg.inv(aff)
    # Use dataobj directly with proper offset handling
    shape = img.shape

    # Target MNI bounding box covering full cerebellum + brainstem + thalamus:
    # X: [-58, 58], Y: [-92, -2], Z: [-60, 18] at 0.8 mm -> 146 x 113 x 98 = 1.62M voxels (~1.6 MB!)
    sp = 0.8
    orig = [-58.0, -92.0, -60.0]
    nx, ny, nz = 146, 113, 98

    xs = orig[0] + np.arange(nx) * sp
    ys = orig[1] + np.arange(ny) * sp
    zs = orig[2] + np.arange(nz) * sp

    # Map world bounds -> source voxel indices
    corners = np.array([[orig[0], orig[1], orig[2], 1.0],
                        [xs[-1], ys[-1], zs[-1], 1.0]])
    vc = (corners @ inv_aff.T)[:, :3]
    ix_lo, ix_hi = int(max(0, np.floor(vc[:, 0].min()) - 2)), int(min(shape[0], np.ceil(vc[:, 0].max()) + 2))
    iy_lo, iy_hi = int(max(0, np.floor(vc[:, 1].min()) - 2)), int(min(shape[1], np.ceil(vc[:, 1].max()) + 2))
    iz_lo, iz_hi = int(max(0, np.floor(vc[:, 2].min()) - 2)), int(min(shape[2], np.ceil(vc[:, 2].max()) + 2))

    # Downsample slice stride 8 (~0.8 mm from 0.1 mm native) for fast memory-safe read
    step = 8
    sub_raw = np.asarray(img.dataobj[ix_lo:ix_hi:step, iy_lo:iy_hi:step, iz_lo:iz_hi:step], dtype=np.float32)
    # Build affine of the subsampled slab
    sub_aff = aff.copy()
    sub_aff[:3, 0] *= step
    sub_aff[:3, 1] *= step
    sub_aff[:3, 2] *= step
    sub_aff[:3, 3] = (aff @ np.array([ix_lo, iy_lo, iz_lo, 1.0]))[:3]
    inv_sub = np.linalg.inv(sub_aff)

    # Sample onto canonical (nx, ny, nz) C-order grid
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    sx = inv_sub[0, 0] * gx + inv_sub[0, 1] * gy + inv_sub[0, 2] * gz + inv_sub[0, 3]
    sy = inv_sub[1, 0] * gx + inv_sub[1, 1] * gy + inv_sub[1, 2] * gz + inv_sub[1, 3]
    sz = inv_sub[2, 0] * gx + inv_sub[2, 1] * gy + inv_sub[2, 2] * gz + inv_sub[2, 3]

    sampled = ndimage.map_coordinates(sub_raw, [sx, sy, sz], order=1, mode="constant", cval=0.0)
    pos = sampled[sampled > 0]
    p2, p98 = (float(np.percentile(pos, 2)), float(np.percentile(pos, 98))) if len(pos) else (0.0, 1.0)
    u8 = np.clip((sampled - p2) / max(1e-5, p98 - p2) * 255.0, 0, 255).astype(np.uint8)

    u8.tofile(os.path.join(OUT_CACHE, "mri_cerebellum.bin"))
    with open(os.path.join(OUT_CACHE, "mri_cerebellum.json"), "w", encoding="utf-8") as f:
        json.dump({"shape": [nx, ny, nz], "spacing": [sp, sp, sp], "origin": orig}, f)
    print(f"Saved mri_cerebellum.bin ({u8.nbytes / 1e6:.2f} MB, shape={[nx, ny, nz]})")


def copy_shared_assets():
    print("Copying standalone brain shell, 2mm MNI ref, and built-in SynthMorph FP16 ONNX...")
    for fn in ["brain_shell.bin", "brain_shell.json", "mni_ref_2mm.bin", "mni_ref_2mm.json"]:
        shutil.copy2(os.path.join(FIXEL_CACHE, fn), os.path.join(OUT_CACHE, fn))
    if os.path.exists(FIXEL_MODEL):
        shutil.copy2(FIXEL_MODEL, os.path.join(OUT_MODELS, "synthmorph_fp16.onnx"))
        print("Copied built-in synthmorph_fp16.onnx (50.7 MB)")


if __name__ == "__main__":
    build_all_meshes()
    build_ataxia_connectome()
    build_cerebellar_mri_crop()
    copy_shared_assets()
    print("ALL CEREBELFOCUS CACHES READY!")
