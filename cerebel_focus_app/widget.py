"""CerebelFocus — AnyWidget wrapper for Cerebellar Ataxia Multi-Atlas DBS Localization & Connectomics."""

from pathlib import Path
import json
import anywidget
import traitlets

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
CACHE_DIR = APP_DIR / "cache"


class CerebelFocusWidget(anywidget.AnyWidget):
    _esm = STATIC_DIR / "cerebel_focus_widget.js"
    _css = STATIC_DIR / "cerebel_focus_widget.css"

    meshes_meta = traitlets.Dict().tag(sync=True)
    tracts_meta = traitlets.Dict().tag(sync=True)
    mri_meta = traitlets.Dict().tag(sync=True)
    brain_meta = traitlets.Dict().tag(sync=True)
    mni_ref_meta = traitlets.Dict().tag(sync=True)

    meshes_bin = traitlets.Bytes().tag(sync=True)
    tracts_bin = traitlets.Bytes().tag(sync=True)
    mri_bin = traitlets.Bytes().tag(sync=True)
    brain_bin = traitlets.Bytes().tag(sync=True)
    mni_ref_bin = traitlets.Bytes().tag(sync=True)

    selected_preset = traitlets.Unicode("Ataxia — Dentate Nucleus (Bilateral)").tag(sync=True)
    leads = traitlets.List().tag(sync=True)
    localization_summary = traitlets.Dict().tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.meshes_meta = json.loads((CACHE_DIR / "atlas_meshes.json").read_text(encoding="utf-8"))
        self.tracts_meta = json.loads((CACHE_DIR / "connectome_tracts.json").read_text(encoding="utf-8"))
        self.mri_meta = json.loads((CACHE_DIR / "mri_cerebellum.json").read_text(encoding="utf-8"))
        self.brain_meta = json.loads((CACHE_DIR / "brain_shell.json").read_text(encoding="utf-8"))
        self.mni_ref_meta = json.loads((CACHE_DIR / "mni_ref_2mm.json").read_text(encoding="utf-8"))

        self.meshes_bin = (CACHE_DIR / "atlas_meshes.bin").read_bytes()
        self.tracts_bin = (CACHE_DIR / "connectome_tracts.bin").read_bytes()
        self.mri_bin = (CACHE_DIR / "mri_cerebellum.bin").read_bytes()
        self.brain_bin = (CACHE_DIR / "brain_shell.bin").read_bytes()
        self.mni_ref_bin = (CACHE_DIR / "mni_ref_2mm.bin").read_bytes()

        if not self.leads:
            self.leads = [
                {
                    "id": "left", "label": "Left Lead", "enabled": True,
                    "model": "Boston Vercise Cartesia (1-3-3-1)",
                    "tip": [-13.8, -58.6, -34.7], "ringDeg": 75, "arcDeg": 8, "rotDeg": 35,
                    "activeContacts": ["C1a", "C2a"], "amplitudeMa": 2.5, "vtaRadiusMm": 2.6, "color": "#FA4616",
                },
                {
                    "id": "right", "label": "Right Lead", "enabled": True,
                    "model": "Boston Vercise Cartesia (1-3-3-1)",
                    "tip": [15.0, -58.7, -34.7], "ringDeg": 75, "arcDeg": -8, "rotDeg": -28,
                    "activeContacts": ["C1a", "C2a"], "amplitudeMa": 2.5, "vtaRadiusMm": 2.6, "color": "#38bdf8",
                },
            ]

        self.on_msg(self._handle_frontend_msg)

    def _handle_frontend_msg(self, _widget, content, _buffers):
        if not isinstance(content, dict) or content.get("type") != "state_update":
            return
        if "leads" in content:
            self.leads = content["leads"]
        if "localization_summary" in content:
            self.localization_summary = content["localization_summary"]
        if "selected_preset" in content:
            self.selected_preset = content["selected_preset"]
