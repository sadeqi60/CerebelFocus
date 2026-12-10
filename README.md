<div align="center">

# CerebelFocus

### *Comprehensive Cerebellar Ataxia Multi-Atlas DBS Localization, Orientation & Connectomics Studio*

[![Atlases](https://img.shields.io/badge/5_MNI_Atlases-104_3D_Structures-0021A5?style=for-the-badge)](#integrated-cerebellar--ataxia-atlases)
[![WebGPU](https://img.shields.io/badge/Built--in_SynthMorph_v3-WebGPU_FP16-FA4616?style=for-the-badge)](#end-to-end-client-side-pipeline)
[![Privacy](https://img.shields.io/badge/100%25_Client--Side-Zero_PHI_Upload-0d9488?style=for-the-badge)](#privacy--client-side-architecture)
[![marimo](https://img.shields.io/badge/marimo-anywidget-1e293b?style=for-the-badge)](cerebel_focus_notebook.py)

*Standalone WebGL 3D, 7T Ex Vivo Cerebellar MRI & Native-to-MNI Pipeline for Cerebellar Ataxia DBS · Styled in University of Florida & Nature editorial design*

</div>

---

## Integrated Cerebellar & Ataxia Atlases (5 Atlases · 104 3D MNI152 Structures)

| Atlas | Scope | Key Structures for Ataxia DBS | Reference |
|---|---|---|---|
| **FOCUS 100 μm Deep Nuclei** | Deep Cerebellar & Ataxia Circuit | Dentate (`DN`, plus **Dorsal Motor** vs. **Ventral Cognitive** subdivisions), Interposed (`InPn`), Fastigial (`FN`), Red Nucleus (`RN`), `ZI`, `H1/H2`, `VLp/Vim`, `PPN` | Friedrich et al., *Neuron* (2027) |
| **SUIT Anatomical Lobules** | 28 Cerebellar Lobules + Vermis | Anterior Motor (`I–IV`, `V`, `VI`), Posterior (`Crus I/II`, `VIIb–X`), Midline `Vermis VI–X` | Diedrichsen et al., *NeuroImage* (2009) |
| **Nettekoven 2024 Functional** | 32 Hierarchical Functional Territories | Motor (`M1–M4`), Action (`A1–A3`), Executive Demand (`D1–D4`), Social-Linguistic (`S1–S5`) | Nettekoven et al., *Nature Neuroscience* (2024) |
| **MDTB 10 Task Domains** | 10 Multi-Domain Task Regions | Motor Execution, Saccades, Action Observation, Divided Attention, Working Memory, Language | King et al., *Nature Neuroscience* (2019) |
| **Buckner 7 Networks** | 7 Resting-State Cortical Networks | Somatomotor, Dorsal/Ventral Attention, Frontoparietal Control, Default Mode, Visual, Limbic | Buckner et al., *J Neurophysiol* (2011) |

---

## Ataxia Connectome & Clinical Presets

- **34 Cerebellar & Brainstem Pathways**: Real FOCUS **dDRTT** (`ven`, `VL_cau`, `VL_ros`), **ndDRTT** (non-decussating Dentatothalamic), **SCP / MCP / ICP** Cerebellar Peduncles, **Guillain-Mollaret Triangle** (Dentato-Rubro-Olivary), **Fastigio-Vestibular** & **Fastigio-Reticular** gait/balance pathways, and **Interposito-Rubral** limb ataxia bundles.
- **5 Built-In Ataxia DBS Presets**:
  1. *Ataxia — Dentate Nucleus (Bilateral)* (Dorsal Motor Dentate targeting)
  2. *Cerebellar Tremor — Vim / PSA (dDRTT)*
  3. *Holmes Tremor — Dual Dentate + Vim/PSA*
  4. *Gait & Postural Ataxia — Fastigial / InPn*
  5. *Functional Cerebellum — Nettekoven 2024*

---

## End-to-End Client-Side Pipeline

1. **Native NIfTI-1 (`.nii` / `.nii.gz`) Loader** + **1-Click Cerebellar Ataxia Demos** (Post-op CT & Post-op MRI with bilateral Dentate electrodes).
2. **6-DOF Rigid Co-Registration** (Post-op CT/MRI → Pre-op MRI, NMI + metal masking + infratentorial refinement).
3. **Infratentorial / Cerebellar MRI → MNI152 Normalization**: Fast 12-DOF Subcortical/Cerebellar NMI **or** **Built-in WebGPU SynthMorph v3 FP16** (`cerebel_focus_app/models/synthmorph_fp16.onnx`, 50.7 MB, lazy-loaded & cached in RAM).
4. **Mini-WarpDrive** local Gaussian deformation refinement + **Automatic 3D DBS Lead Reconstruction** (CT bright metal & Post-op MRI dark susceptibility void).
5. **Multi-Method Directional Lead Orientation (`Orient` tab)**: **CT DiODe v2 (Streak FFT + COM)**, **CT COM**, **Dual-Plane X-Ray / Fluoroscopy (AP + Lateral)**, and **Manual**, with live perpendicular CT marker slice, 72-bin polar radar, and 3D gold C-marker band.
6. **Publication Exports**: **Atlas SVG**, **Data CSV**, **Multi-Page PDF Report** (with glassy 3D annotations), **JSON**, and **ZIP of All**.

---

## Deploy to Your Own GitHub Repository

```bash
cd CerebelFocus
git init -b main
git add .
git commit -m "Initial commit: CerebelFocus Cerebellar Ataxia Multi-Atlas DBS Studio"
git remote add origin https://github.com/<YOUR_USER>/CerebelFocus.git
git push -u origin main
```
Then enable **Settings → Pages → Source: GitHub Actions** — `.github/workflows/deploy.yml` will automatically deploy `https://<YOUR_USER>.github.io/CerebelFocus/`.

Or run locally as a `marimo` notebook:
```bash
uv run marimo run cerebel_focus_notebook.py
```
