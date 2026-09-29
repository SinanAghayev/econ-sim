"""Dashboard sidebar: a chart picker and an object explorer with an inspector."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import font as tkfont
from tkinter import ttk
from typing import TYPE_CHECKING

from econsim.viz.model import AI_DEFAULT, ECONOMY_DEFAULT
from econsim.viz.theme import FONT_STACK, Theme
from econsim.viz.tracker import KIND_LABELS

if TYPE_CHECKING:
    from econsim.viz.model import DashboardModel

EntityKey = tuple[str, int]


def pick_font_family(root: tk.Misc) -> str:
    available = set(tkfont.families(root))
    return next((f for f in FONT_STACK if f in available), "TkDefaultFont")


def apply_ttk_theme(root: tk.Misc, theme: Theme, family: str) -> None:
    style = ttk.Style(root)
    style.theme_use("clam")
    base = (family, 10)
    style.configure(
        ".", background=theme.page, foreground=theme.ink, fieldbackground=theme.surface,
        bordercolor=theme.border, lightcolor=theme.border, darkcolor=theme.border,
        troughcolor=theme.page, font=base,
    )  # fmt: skip
    style.configure("TFrame", background=theme.page)
    style.configure("TLabel", background=theme.page, foreground=theme.ink)
    style.configure("Muted.TLabel", foreground=theme.muted, font=(family, 9))
    style.configure("Heading.TLabel", font=(family, 10, "bold"))
    style.configure("Title.TLabel", font=(family, 12, "bold"))
    style.configure(
        "TNotebook", background=theme.page, borderwidth=0, tabmargins=(0, 4, 0, 0)
    )
    style.configure(
        "TNotebook.Tab", background=theme.page, foreground=theme.ink_secondary,
        padding=(14, 6), borderwidth=0,
    )  # fmt: skip
    style.map(
        "TNotebook.Tab",
        background=[("selected", theme.surface)],
        foreground=[("selected", theme.ink)],
    )
    style.configure("TCheckbutton", background=theme.page, foreground=theme.ink)
    style.map(
        "TCheckbutton",
        background=[("active", theme.page)],
        indicatorcolor=[("selected", theme.accent), ("!selected", theme.surface)],
    )
    style.configure(
        "TButton", background=theme.surface, foreground=theme.ink, padding=(8, 3),
        bordercolor=theme.border, focusthickness=0,
    )  # fmt: skip
    style.map("TButton", background=[("active", theme.raised)])
    style.configure("TEntry", fieldbackground=theme.surface, foreground=theme.ink,
                    insertcolor=theme.ink)  # fmt: skip
    style.configure(
        "Treeview", background=theme.surface, fieldbackground=theme.surface,
        foreground=theme.ink, rowheight=22, borderwidth=0,
    )  # fmt: skip
    style.map(
        "Treeview",
        background=[("selected", theme.meter_track)],
        foreground=[("selected", theme.ink)],
    )
    style.configure(
        "Treeview.Heading", background=theme.page, foreground=theme.muted,
        relief="flat", font=(family, 9),
    )  # fmt: skip
    style.configure("TPanedwindow", background=theme.page)
    style.configure(
        "Vertical.TScrollbar", background=theme.page, arrowcolor=theme.muted
    )


# --- Chart picker ------------------------------------------------------------------------


class ChartPicker(ttk.Frame):
    """Checkboxes for every available chart, grouped, plus presets."""

    def __init__(self, master, model: DashboardModel, on_change: Callable[[], None]):
        super().__init__(master, padding=(10, 10))
        self.model = model
        self.on_change = on_change
        self.vars: dict[str, tk.BooleanVar] = {}

        ttk.Label(self, text="Charts in the grid", style="Heading.TLabel").pack(
            anchor="w"
        )
        presets = ttk.Frame(self)
        presets.pack(fill=tk.X, pady=(6, 8))
        for index, (label, keys) in enumerate(
            (
                ("Default", None),
                ("AI", AI_DEFAULT),
                ("Economy", ECONOMY_DEFAULT),
                ("All", "all"),
                ("None", []),
            )
        ):
            ttk.Button(
                presets, text=label, command=lambda k=keys: self.apply_preset(k)
            ).grid(
                row=index // 3, column=index % 3, sticky="ew", padx=(0, 4), pady=(0, 4)
            )
        for column in range(3):
            presets.columnconfigure(column, weight=1)

        holder = ttk.Frame(self)
        holder.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(holder, highlightthickness=0, borderwidth=0)
        scroll = ttk.Scrollbar(holder, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.inner = ttk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        ttk.Label(
            self,
            text="Double-click a chart to enlarge it (Esc goes back).\n"
            "Click a line to inspect what it stands for.",
            style="Muted.TLabel",
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(8, 0))

    def rebuild(self) -> None:
        for child in self.inner.winfo_children():
            child.destroy()
        self.vars = {}
        selected = set(self.model.selected_keys)
        group = None
        for key, spec in self.model.catalog.items():
            if spec.group != group:
                group = spec.group
                ttk.Label(self.inner, text=group, style="Heading.TLabel").pack(
                    anchor="w", pady=(8, 2)
                )
            var = tk.BooleanVar(value=key in selected)
            self.vars[key] = var
            ttk.Checkbutton(
                self.inner, text=_short(spec.title), variable=var, command=self._changed
            ).pack(anchor="w", padx=(6, 0))

    def apply_preset(self, keys) -> None:
        if keys == "all":
            keys = list(self.model.catalog)
        self.model.selected = None if keys is None else list(keys)
        chosen = set(self.model.selected_keys)
        for key, var in self.vars.items():
            var.set(key in chosen)
        self.on_change()

    def _changed(self) -> None:
        self.model.set_selected([k for k, v in self.vars.items() if v.get()])
        self.on_change()

    def set_background(self, color: str) -> None:
        self.canvas.configure(bg=color)


# --- Explorer and inspector -----------------------------------------------------------------


class Explorer(ttk.Frame):
    """A searchable tree of every object, and an inspector for the selected one."""

    def __init__(
        self,
        master,
        model: DashboardModel,
        on_select: Callable[[EntityKey | None], None],
        family: str,
    ):
        super().__init__(master, padding=(10, 10))
        self.model = model
        self.on_select = on_select
        self.family = family
        self.iid_to_key: dict[str, EntityKey] = {}
        self.key_to_iid: dict[EntityKey, str] = {}
        self.selected: EntityKey | None = None
        self._rows: list[tuple[str, str, EntityKey | None]] = []

        self.query = tk.StringVar()
        search = ttk.Entry(self, textvariable=self.query)
        search.pack(fill=tk.X)
        self.query.trace_add("write", lambda *_: self.populate())
        ttk.Label(self, text="Search people, firms, products, countries…",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 6))  # fmt: skip

        panes = ttk.PanedWindow(self, orient=tk.VERTICAL)
        panes.pack(fill=tk.BOTH, expand=True)

        tree_frame = ttk.Frame(panes)
        self.tree = ttk.Treeview(tree_frame, show="tree", selectmode="browse")
        tree_scroll = ttk.Scrollbar(
            tree_frame, orient=tk.VERTICAL, command=self.tree.yview
        )
        self.tree.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._tree_selected)
        panes.add(tree_frame, weight=1)

        inspector = ttk.Frame(panes, padding=(0, 8, 0, 0))
        header = ttk.Frame(inspector)
        header.pack(fill=tk.X)
        self.title = ttk.Label(header, text="Nothing selected", style="Title.TLabel")
        self.title.pack(side=tk.LEFT)
        ttk.Button(
            header, text="Back to charts", command=lambda: self.select(None)
        ).pack(side=tk.RIGHT)
        self.details = ttk.Treeview(inspector, columns=("value",), show="tree headings",
                                    selectmode="browse", height=12)  # fmt: skip
        self.details.heading("#0", text="Property", anchor="w")
        self.details.heading("value", text="Value", anchor="w")
        self.details.column("#0", width=170, stretch=False)
        self.details.column("value", width=140, stretch=True)
        self.details.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.details.bind("<Double-1>", self._follow_link)
        self.details.bind("<Return>", self._follow_link)
        ttk.Label(inspector, text="Double-click a highlighted row to open it.",
                  style="Muted.TLabel").pack(anchor="w", pady=(4, 0))  # fmt: skip
        panes.add(inspector, weight=1)

    # --- Tree -----------------------------------------------------------------------

    def populate(self) -> None:
        """(Re)build the tree, or a flat list of matches when searching."""
        self.tree.delete(*self.tree.get_children())
        self.iid_to_key, self.key_to_iid = {}, {}
        tracker = self.model.tracker
        if tracker is None:
            return
        query = self.query.get().strip().lower()
        if query:
            matches = [
                key for key, obj in tracker.entities.items()
                if query in obj.name.lower() or query in KIND_LABELS[key[0]].lower()
            ]  # fmt: skip
            node = self.tree.insert(
                "", tk.END, text=f"Results ({len(matches)})", open=True
            )
            for key in matches[:500]:
                self._insert_entity(node, key)
        else:
            for label, children in tracker.tree():
                node = self.tree.insert(
                    "", tk.END, text=label, open=label == "AI seller"
                )
                self._insert_children(node, children)
        if self.selected in self.key_to_iid:
            iid = self.key_to_iid[self.selected]
            self.tree.selection_set(iid)
            self.tree.see(iid)

    def _insert_children(self, parent: str, children: list) -> None:
        for child in children:
            if isinstance(child[1], int):  # An entity key
                self._insert_entity(parent, child)
            elif isinstance(child[0], tuple):  # (entity key, children)
                node = self._insert_entity(parent, child[0])
                self._insert_children(node, child[1])
            else:  # (group label, children)
                node = self.tree.insert(parent, tk.END, text=child[0])
                self._insert_children(node, child[1])

    def _insert_entity(self, parent: str, key: EntityKey) -> str:
        tracker = self.model.tracker
        label = tracker.name(key)
        obj = tracker.entities[key]
        if key[0] == "person" and obj.agent_controlled:
            label += "  (AI)"
        elif key[0] == "firm" and obj.agent_controlled:
            label += f"  (AI, {obj.product.name})"
        elif key[0] == "firm":
            label += f"  ({obj.product.name})"
        iid = self.tree.insert(parent, tk.END, text=label)
        self.iid_to_key[iid] = key
        self.key_to_iid.setdefault(key, iid)
        return iid

    def _tree_selected(self, _event=None) -> None:
        selection = self.tree.selection()
        key = self.iid_to_key.get(selection[0]) if selection else None
        if key is not None and key != self.selected:
            self.selected = key
            self.refresh_details(rebuild=True)
            self.on_select(key)

    # --- Selection ------------------------------------------------------------------

    def select(self, key: EntityKey | None) -> None:
        """Select an object (or nothing), revealing it in the tree."""
        self.selected = key
        if key is None:
            self.tree.selection_remove(*self.tree.selection())
            self.refresh_details(rebuild=True)
            self.on_select(None)
            return
        if key not in self.key_to_iid and self.query.get():
            self.query.set("")  # Clear the search so the object is in the tree
        iid = self.key_to_iid.get(key)
        if iid:
            self.tree.selection_set(iid)
            self.tree.see(iid)
        self.refresh_details(rebuild=True)
        self.on_select(key)

    # --- Inspector ------------------------------------------------------------------

    def refresh_details(self, rebuild: bool = False) -> None:
        tracker = self.model.tracker
        key = self.selected
        if tracker is None or key is None or key not in tracker.entities:
            self.title.configure(text="Nothing selected")
            self.details.delete(*self.details.get_children())
            self._rows = []
            return
        rows = tracker.describe(key)
        self.title.configure(text=tracker.name(key))
        same_shape = not rebuild and [r[0] for r in rows] == [r[0] for r in self._rows]
        if same_shape:
            for iid, row in zip(self.details.get_children(), rows):
                if self.details.set(iid, "value") != row[1]:
                    self.details.set(iid, "value", row[1])
        else:
            self.details.delete(*self.details.get_children())
            for label, value, link in rows:
                self.details.insert(
                    "",
                    tk.END,
                    text=label,
                    values=(value,),
                    tags=("link",) if link else (),
                )
        self._rows = rows

    def _follow_link(self, _event=None) -> None:
        selection = self.details.selection()
        if not selection:
            return
        index = self.details.index(selection[0])
        if index < len(self._rows) and self._rows[index][2] is not None:
            self.select(self._rows[index][2])

    def style_links(self, theme: Theme) -> None:
        self.details.tag_configure(
            "link", foreground=theme.accent, font=(self.family, 10, "underline")
        )


def _short(title: str) -> str:
    return title if len(title) <= 42 else title[:40] + "…"
