import asyncio
from pathlib import Path

from textual.app import App
from textual.widgets import Checkbox, Static

from autoanatomy.engine.class_map import class_map
from autoanatomy.engine.registry import MUSCLE_DEFAULT_STRUCTURES, MUSCLE_TASK_SUMMARY, TASKS
from autoanatomy.tui.screens.configure_run import ConfigureRunScreen
from autoanatomy.tui.screens.home import HomeScreen
from autoanatomy.tui.screens.load_scan import LoadScanScreen
from autoanatomy.tui.screens.results import ResultsScreen
from autoanatomy.tui.widgets.slice_viewer import SliceViewer


class _Host(App):
    scan_path = Path("scan.nii.gz")


def test_home_menu_has_a_muscle_section_that_opens_head_muscles_only():
    async def run():
        app = _Host()
        async with app.run_test(size=(120, 48)) as pilot:
            await app.push_screen(HomeScreen())
            statics = [s.render().plain for s in app.screen.query_one("#muscle-section").query(Static)]
            assert statics[0] == "Muscle segmentation"
            assert MUSCLE_TASK_SUMMARY in statics
            assert any("TotalSegmentator head_muscles" in s for s in statics)
            assert not app.screen.query("#auto3dseg-section")
            await pilot.click("#muscle-run")
            assert isinstance(app.screen, LoadScanScreen)
            screen = app.screen.next_screen_factory()
            assert screen.available_tasks == ["head_muscles"]
            await app.push_screen(screen)
            await pilot.pause()
            i = TASKS.index("head_muscles")
            assert screen.query_one(f"#task-enable-{i}", Checkbox).value
            assert len(screen.query(".task-structures Checkbox")) == len(class_map["head_muscles"])
            for name in class_map["head_muscles"].values():
                checked = screen.query_one(f"#struct-{name}", Checkbox).value
                assert checked == (name in MUSCLE_DEFAULT_STRUCTURES), name
            assert screen.query_one("#muscle-refine-checkbox", Checkbox).value
            assert screen.query_one("#muscle-meshes-checkbox", Checkbox).value
    asyncio.run(run())


def test_full_configuration_lists_only_the_three_remaining_tasks():
    async def run():
        app = _Host()
        async with app.run_test(size=(120, 60)) as pilot:
            screen = ConfigureRunScreen()
            await app.push_screen(screen)
            await pilot.pause()
            assert screen.available_tasks == ["dental_segmentator", "individual_teeth", "head_muscles"]
            assert screen.query_one("#section-muscles", Static).render().plain == "Muscles"
    asyncio.run(run())


def test_results_preview_preserves_display_ids_above_255(tmp_path):
    import nibabel as nib
    import numpy as np

    class PreviewHost(App):
        scan_path = tmp_path / "scan.nii.gz"
        selected_tasks = {"individual_teeth": None}
        output_dir = tmp_path
        ml = False

        def compose(self):
            yield SliceViewer(id="slice-viewer")

    data = np.zeros((8, 8, 8), dtype=np.uint8)
    data[3:5, 3:5, 3:5] = 1
    nib.save(nib.Nifti1Image(data, np.eye(4)), PreviewHost.scan_path)
    nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / "tooth_48.nii.gz")

    async def run():
        app = PreviewHost()
        async with app.run_test():
            ResultsScreen._load_preview(app)
            mask = app.query_one(SliceViewer).mask
            assert mask is not None
            assert mask.max() == 532
    asyncio.run(run())


def test_results_screen_counts_saved_muscle_meshes(tmp_path):
    class Host(App):
        selected_tasks = {"head_muscles": ["masseter_right", "masseter_left"]}
        output_dir = tmp_path
        ml = False

    (tmp_path / "masseter_right.stl").write_bytes(b"x")
    (tmp_path / "masseter_left.stl").write_bytes(b"x")
    screen = ResultsScreen.__new__(ResultsScreen)
    type(screen).app = property(lambda self: Host)
    try:
        assert screen._muscle_mesh_count() == 2
        Host.selected_tasks = {"dental_segmentator": None}
        assert screen._muscle_mesh_count() == 0
    finally:
        del type(screen).app
