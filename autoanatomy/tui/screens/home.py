from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Header, Static

from autoanatomy.engine.registry import MUSCLE_TASK_SUMMARY

ROADMAP = [
    ("teeth", "77 classes — individual teeth (FDI notation), pulp, canals, implants"),
    ("head_glands_cavities", "eyes, optic nerves, parotid/submandibular glands, nasal cavity"),
    ("headneck_bones_vessels", "larynx, hyoid, zygomatic arch, carotid/jugular vessels"),
]


class HomeScreen(Screen):
    BINDINGS = [
        ("n", "new_run", "New Segmentation"),
        ("f", "femur_run", "Femur (semi-auto)"),
        ("m", "muscle_run", "Muscles"),
        ("escape", "app.pop_screen", "Back"),
    ]

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(classes="scroll-wrapper"):
            with Vertical(classes="panel"):
                yield Static("AutoAnatomy", classes="title-banner")
                yield Static("What do you want to do?", classes="section-title")
                with Horizontal(id="home-actions"):
                    yield Button("New Segmentation  (n)", id="new-run", variant="primary")
                    yield Button("Femur (semi-auto)  (f)", id="femur-run")
                    yield Button("Settings", id="settings")
                    yield Button("Quit", id="quit", variant="error")

            with Vertical(classes="panel", id="muscle-section"):
                yield Static("Muscle segmentation", classes="section-title")
                yield Static(MUSCLE_TASK_SUMMARY)
                yield Static(
                    "Runs the TotalSegmentator head_muscles model, then smooths the masks "
                    "and exports one STL mesh per muscle.",
                    classes="hint",
                )
                yield Button("Muscle segmentation  (m)", id="muscle-run", variant="primary")

            with Vertical(classes="panel"):
                yield Static("Roadmap — additional craniofacial tasks (coming soon)", classes="section-title")
                with Horizontal():
                    for name, desc in ROADMAP:
                        with Vertical(classes="roadmap-card"):
                            yield Static(name, classes="roadmap-card-title")
                            yield Static(desc)
                            yield Static("[Phase 2]", classes="phase2-badge")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "new-run":
            self.action_new_run()
        elif event.button.id == "femur-run":
            self.action_femur_run()
        elif event.button.id == "muscle-run":
            self.action_muscle_run()
        elif event.button.id == "settings":
            from autoanatomy.tui.screens.settings import SettingsScreen
            self.app.push_screen(SettingsScreen())
        elif event.button.id == "quit":
            self.app.exit()

    def action_new_run(self) -> None:
        from autoanatomy.tui.screens.load_scan import LoadScanScreen
        self.app.push_screen(LoadScanScreen())

    def action_femur_run(self) -> None:
        from autoanatomy.tui.screens.femur_semiauto import FemurPaintScreen
        from autoanatomy.tui.screens.load_scan import LoadScanScreen
        self.app.push_screen(LoadScanScreen(next_screen_factory=FemurPaintScreen))

    def action_muscle_run(self) -> None:
        from autoanatomy.tui.screens.configure_run import ConfigureRunScreen
        from autoanatomy.tui.screens.load_scan import LoadScanScreen
        self.app.push_screen(LoadScanScreen(
            next_screen_factory=lambda: ConfigureRunScreen(muscles_only=True),
        ))
