import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from pathlib import Path

from workspace_manager import ModelWorkspace
from tab_vectors import VectorsTab
from tab_dataset import DatasetTab
from tab_spectrograms import SpectrogramsTab
from tab_training import TrainingTab
from tab_inference import InferenceTab


class AdjHeartStudioApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("AdjHeart-SynthML Studio")
        self.root.geometry("820x800")

        self.project_root: Path | None = None
        self.workspace: ModelWorkspace | None = None

        self.root_var = tk.StringVar(value="Not selected")
        self.model_var = tk.StringVar(value="None")
        self.tabs = []

        self._build_top_bar()
        self._build_notebook()

    def _build_top_bar(self):
        bar = ttk.LabelFrame(self.root, text="Project & Model Workspace", padding=10)
        bar.pack(fill="x", padx=12, pady=(10, 6))

        ttk.Label(bar, text="Project Root:").grid(row=0, column=0, sticky="w")
        ttk.Label(bar, textvariable=self.root_var, width=62).grid(
            row=0, column=1, padx=8, sticky="w"
        )
        ttk.Button(bar, text="Select Root...", command=self.select_root).grid(
            row=0, column=2
        )

        ttk.Label(bar, text="Active Model:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.cmb_models = ttk.Combobox(
            bar, textvariable=self.model_var, state="disabled", width=38
        )
        self.cmb_models.grid(row=1, column=1, padx=8, pady=(6, 0), sticky="w")
        self.cmb_models.bind("<<ComboboxSelected>>", self._on_model_selected)

        self.btn_new_model = ttk.Button(
            bar, text="+ New Model", command=self.create_model, state="disabled"
        )
        self.btn_new_model.grid(row=1, column=2, pady=(6, 0))

    def _build_notebook(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(4, 12))

        t1 = VectorsTab(self.notebook)
        t2 = DatasetTab(self.notebook)
        t3 = SpectrogramsTab(self.notebook)
        t4 = TrainingTab(self.notebook)
        t5 = InferenceTab(self.notebook)

        self.tabs = [t1, t2, t3, t4, t5]
        self.notebook.add(t1, text=" 1. Vectors Creation ")
        self.notebook.add(t2, text=" 2. Dataset Generator ")
        self.notebook.add(t3, text=" 3. Spectrograms ")
        self.notebook.add(t4, text=" 4. Train Model ")
        self.notebook.add(t5, text=" 5. Inference & Synth ")

    def select_root(self):
        folder = filedialog.askdirectory(title="Select Main AdjHeart-SynthML Project Folder")
        if not folder:
            return
        self.project_root = Path(folder)
        (self.project_root / "Models").mkdir(exist_ok=True)
        self.root_var.set(str(self.project_root))

        self.btn_new_model.config(state="normal")
        self._refresh_model_list()

    def _refresh_model_list(self):
        assert self.project_root is not None
        models_dir = self.project_root / "Models"
        existing = sorted(d.name for d in models_dir.iterdir() if d.is_dir())
        self.cmb_models.config(values=existing, state="readonly" if existing else "disabled")
        if existing:
            self.cmb_models.current(0)
            self._activate_model(existing[0])

    def create_model(self):
        if not self.project_root:
            return
        name = simpledialog.askstring(
            "New Model Workspace",
            "Enter model name (e.g., HammondOrgan, KarplusStrings):",
            parent=self.root,
        )
        if not name or not name.strip():
            return
        clean_name = "".join(c for c in name.strip() if c.isalnum() or c in ("_", "-"))
        if not clean_name:
            messagebox.showerror("Invalid Name", "Use letters, numbers, underscores, or hyphens.")
            return

        ws = ModelWorkspace(self.project_root, clean_name)
        ws.ensure_structure()
        self._refresh_model_list()
        self.cmb_models.set(clean_name)
        self._activate_model(clean_name)

    def _on_model_selected(self, _event=None):
        selected = self.model_var.get()
        if selected and selected != "None":
            self._activate_model(selected)

    def _activate_model(self, model_name: str):
        assert self.project_root is not None
        ws = ModelWorkspace(self.project_root, model_name)
        ws.ensure_structure()
        self.workspace = ws
        for tab in self.tabs:
            tab.set_workspace(ws)


if __name__ == "__main__":
    root = tk.Tk()
    AdjHeartStudioApp(root)
    root.mainloop()
