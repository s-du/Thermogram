import math
import threading
from collections import OrderedDict

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from matplotlib import cm, colors as mcolors

from tools import thermal_tools as tt


MAX_RENDER_POINTS = 2_000_000
FILTER_DEBOUNCE_MS = 150
VOXEL_SIZES = [0, 2, 5, 10, 20]  # 0 means "points"
GEOM_NAME = "thermal_geom"


def _safe_range(tmin, tmax):
    tmin = float(tmin) if np.isfinite(tmin) else 0.0
    tmax = float(tmax) if np.isfinite(tmax) else (tmin + 1.0)
    dt = max(tmax - tmin, 1e-6)
    return tmin, tmax, dt


def _get_colormap(colormap, n_colors, col_high, col_low):
    if colormap in tt.LIST_CUSTOM_NAMES:
        cmap = tt.get_all_custom_cmaps(n_colors)[colormap]
    else:
        cmap = cm.get_cmap(colormap, n_colors)
    if col_high != "c":
        cmap.set_over(col_high)
    if col_low != "c":
        cmap.set_under(col_low)
    return cmap


def _extract_extrema_locations(data_2d):
    flat = np.asarray(data_2d, dtype=np.float32).ravel()
    finite_mask = np.isfinite(flat)
    if not np.any(finite_mask):
        raise ValueError("No finite thermal values in source data.")

    valid_idx = np.flatnonzero(finite_mask)
    valid_vals = flat[valid_idx]
    min_local = int(np.argmin(valid_vals))
    max_local = int(np.argmax(valid_vals))
    min_index = int(valid_idx[min_local])
    max_index = int(valid_idx[max_local])

    _, w = data_2d.shape
    min_row, min_col = divmod(min_index, w)
    max_row, max_col = divmod(max_index, w)
    tmin = float(valid_vals[min_local])
    tmax = float(valid_vals[max_local])
    return (min_row, min_col, tmin), (max_row, max_col, tmax)


def sample_thermal_for_render(source_data, max_render_points=MAX_RENDER_POINTS):
    data = np.asarray(source_data, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError("3D viewer expects a 2D thermal raster.")
    h, w = data.shape
    total_pixels = int(h * w)
    if total_pixels <= 0:
        raise ValueError("Empty thermal raster.")

    step = int(math.ceil(math.sqrt(total_pixels / float(max_render_points))))
    step = max(1, step)

    sampled = np.ascontiguousarray(data[::step, ::step], dtype=np.float32)
    hs, ws = sampled.shape
    count = int(hs * ws)
    if count <= 0:
        raise ValueError("Sampling produced empty render raster.")

    # Coordinates from sampled grid only; no full-res meshgrid.
    x = -np.tile(np.arange(ws, dtype=np.float32), hs)
    y = np.repeat(np.arange(hs, dtype=np.float32), ws)
    temps = np.ascontiguousarray(sampled.reshape(-1), dtype=np.float32)
    valid = np.isfinite(temps)
    if not np.any(valid):
        raise ValueError("Sampled render raster has no finite values.")

    finite_t = temps[valid]
    zmin = float(np.min(finite_t))
    zmax = float(np.max(finite_t))
    _, _, dz = _safe_range(zmin, zmax)
    z_factor = float(ws) / dz / 3.0
    z = np.ascontiguousarray(temps * z_factor, dtype=np.float32)

    points = np.column_stack((x, y, z)).astype(np.float32, copy=False)
    points = np.ascontiguousarray(points, dtype=np.float32)
    return {
        "render_points": points,
        "render_temperatures": temps,
        "render_valid_mask": valid,
        "sampling_step": step,
        "z_factor": z_factor,
    }


def create_colors_for_render(
    render_temperatures,
    valid_mask,
    colormap,
    n_colors,
    col_low,
    col_high,
    tmin_shown,
    tmax_shown,
):
    temps = np.ascontiguousarray(render_temperatures, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    tmin_shown, tmax_shown, dshown = _safe_range(tmin_shown, tmax_shown)
    norm = (temps - tmin_shown) / dshown

    cmap = _get_colormap(colormap, n_colors, col_high, col_low)
    rgba_u8 = cmap(np.clip(norm, 0.0, 1.0), bytes=True)
    rgb_u8 = np.ascontiguousarray(rgba_u8[:, :3], dtype=np.uint8)

    if col_low != "c":
        low_rgb = (np.array(mcolors.to_rgb(col_low), dtype=np.float32) * 255.0).astype(np.uint8)
        rgb_u8[norm < 0.0] = low_rgb
    if col_high != "c":
        high_rgb = (np.array(mcolors.to_rgb(col_high), dtype=np.float32) * 255.0).astype(np.uint8)
        rgb_u8[norm > 1.0] = high_rgb

    rgb_u8[~valid] = np.array([255, 255, 255], dtype=np.uint8)
    return np.ascontiguousarray(rgb_u8.astype(np.float32) / 255.0, dtype=np.float32)


def create_tensor_point_cloud(points: np.ndarray, colors: np.ndarray) -> o3d.t.geometry.PointCloud:
    pts = np.ascontiguousarray(points, dtype=np.float32)
    cols = np.ascontiguousarray(colors, dtype=np.float32)
    pcd = o3d.t.geometry.PointCloud()
    pcd.point["positions"] = o3d.core.Tensor(pts, dtype=o3d.core.Dtype.Float32)
    pcd.point["colors"] = o3d.core.Tensor(cols, dtype=o3d.core.Dtype.Float32)
    return pcd


def create_legacy_point_cloud(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(points, dtype=np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(colors, dtype=np.float64))
    return pcd


class Custom3dView:
    def __init__(self, data, colormap, col_high, col_low, n_colors, tmin_shown, tmax_shown, max_render_points=MAX_RENDER_POINTS):
        self.colormap = colormap
        self.col_high = col_high
        self.col_low = col_low
        self.n_colors = int(max(2, n_colors))
        self.tmin_shown = float(tmin_shown)
        self.tmax_shown = float(tmax_shown)
        self.max_render_points = int(max_render_points)

        self.source_data = np.asarray(data, dtype=np.float32)
        self.render_points = None
        self.render_colors = None
        self.render_temperatures = None
        self.render_valid_mask = None
        self.sampling_step = 1
        self.z_factor = 1.0
        self.current_voxel_size = 0
        self._supports_tensor_scene = True
        self._voxel_cache = OrderedDict()  # cache <= 2
        self._filter_timer = None
        self._filter_lock = threading.Lock()

        app = gui.Application.instance
        self.window = app.create_window("Open3D - Infrared viewer", 1800, 900)
        self.window.set_on_layout(self._on_layout)
        self.widget3d = gui.SceneWidget()
        self.window.add_child(self.widget3d)
        self.info = gui.Label("")
        self.info.visible = False
        self.window.add_child(self.info)

        self.widget3d.scene = rendering.Open3DScene(self.window.renderer)
        self.widget3d.scene.set_background([1, 1, 1, 1])
        self.widget3d.scene.show_axes(True)
        self.widget3d.enable_scene_caching(True)
        self.widget3d.set_on_sun_direction_changed(self._on_sun_dir)
        self.widget3d.set_on_mouse(self._on_mouse_widget3d)

        self.mat = rendering.MaterialRecord()
        self.mat.shader = "defaultUnlit"
        self.mat.point_size = 3 * self.window.scaling
        self.mat_markers = rendering.MaterialRecord()
        self.mat_markers.shader = "defaultUnlit"
        self.mat_markers.point_size = 15 * self.window.scaling

        self.auto_rescale = True
        self._build_layout()
        self._load_source_data()

    def _build_layout(self):
        em = self.window.theme.font_size
        self.layout = gui.Vert(0, gui.Margins(0.25 * em, 0.25 * em, 0.25 * em, 0.25 * em))
        view_ctrls = gui.CollapsableVert("View controls", 0.25 * em, gui.Margins(em, 0, 0, 0))

        camera_but = gui.Button("Reset view")
        camera_but.set_on_clicked(self._on_reset_camera)
        filter_but = gui.Button("Reset temp. filter")
        filter_but.set_on_clicked(self._on_reset_filter)
        rescale_check = gui.Checkbox("Auto rescale colormap")
        rescale_check.checked = True
        rescale_check.set_on_checked(self._on_autoscale)

        self._shader = gui.Combobox()
        self.materials = ["defaultUnlit", "defaultLit", "normals", "depth"]
        for label in ["No light", "Sun light", "Normals", "Depth"]:
            self._shader.add_item(label)
        self._shader.set_on_selection_changed(self._on_shader)

        self._voxel = gui.Combobox()
        self._voxel.add_item("Points")
        for s in VOXEL_SIZES:
            if s > 0:
                self._voxel.add_item(f"Voxel {s}")
        self._voxel.set_on_selection_changed(self._on_voxel)

        self.edit_max = gui.Slider(gui.Slider.DOUBLE)
        self.edit_min = gui.Slider(gui.Slider.DOUBLE)
        self.edit_max.set_on_value_changed(self._on_filter_slider_changed)
        self.edit_min.set_on_value_changed(self._on_filter_slider_changed)

        row_shader = gui.Horiz(0, gui.Margins(0.25 * em, 0.25 * em, 0.25 * em, 0.25 * em))
        row_shader.add_child(gui.Label("Rendering"))
        row_shader.add_child(self._shader)
        row_repr = gui.Horiz(0, gui.Margins(0.25 * em, 0.25 * em, 0.25 * em, 0.25 * em))
        row_repr.add_child(gui.Label("Representation"))
        row_repr.add_child(self._voxel)
        row_min = gui.Horiz()
        row_min.add_child(gui.Label("Min. temp.:"))
        row_min.add_child(self.edit_min)
        row_max = gui.Horiz()
        row_max.add_child(gui.Label("Max. temp.:"))
        row_max.add_child(self.edit_max)

        view_ctrls.add_child(row_shader)
        view_ctrls.add_child(row_repr)
        view_ctrls.add_child(row_min)
        view_ctrls.add_child(row_max)
        view_ctrls.add_child(rescale_check)
        view_ctrls.add_child(filter_but)
        view_ctrls.add_child(camera_but)
        self.layout.add_child(view_ctrls)
        self.window.add_child(self.layout)
        self.window.set_needs_layout()

    def _load_source_data(self):
        pack = sample_thermal_for_render(self.source_data, max_render_points=self.max_render_points)
        self.sampling_step = pack["sampling_step"]
        self.render_points = pack["render_points"]
        self.render_temperatures = pack["render_temperatures"]
        self.render_valid_mask = pack["render_valid_mask"]
        self.z_factor = float(pack["z_factor"])

        self.render_colors = create_colors_for_render(
            self.render_temperatures,
            self.render_valid_mask,
            self.colormap,
            self.n_colors,
            self.col_low,
            self.col_high,
            self.tmin_shown,
            self.tmax_shown,
        )

        finite = self.render_temperatures[self.render_valid_mask]
        self.tmin = float(np.min(finite))
        self.tmax = float(np.max(finite))
        self.min_value = self.tmin
        self.max_value = self.tmax
        self.edit_min.set_limits(self.tmin, self.tmax)
        self.edit_max.set_limits(self.tmin, self.tmax)
        self.edit_min.double_value = self.tmin
        self.edit_max.double_value = self.tmax

        self._rebuild_geometry()
        self._add_extrema_markers()
        self._on_reset_camera()

    def _build_filtered_mask(self):
        t = self.render_temperatures
        mask = self.render_valid_mask.copy()
        mask &= (t >= self.min_value) & (t <= self.max_value)
        return mask

    def _filtered_points_colors(self):
        mask = self._build_filtered_mask()
        return (
            np.ascontiguousarray(self.render_points[mask], dtype=np.float32),
            np.ascontiguousarray(self.render_colors[mask], dtype=np.float32),
        )

    def _set_scene_geometry(self, geom, material):
        try:
            self.widget3d.scene.remove_geometry(GEOM_NAME)
        except Exception:
            pass

        if self._supports_tensor_scene:
            try:
                self.widget3d.scene.add_geometry(GEOM_NAME, geom, material)
                self.widget3d.force_redraw()
                return
            except Exception:
                self._supports_tensor_scene = False

        legacy = geom.to_legacy() if hasattr(geom, "to_legacy") else geom
        self.widget3d.scene.add_geometry(GEOM_NAME, legacy, material)
        self.widget3d.force_redraw()

    def _cache_voxel(self, key, geom):
        self._voxel_cache[key] = geom
        self._voxel_cache.move_to_end(key)
        while len(self._voxel_cache) > 2:
            self._voxel_cache.popitem(last=False)

    def _make_voxel_geom(self, voxel_size, points, colors):
        key = (int(voxel_size), len(points), round(self.min_value, 3), round(self.max_value, 3))
        if key in self._voxel_cache:
            self._voxel_cache.move_to_end(key)
            return self._voxel_cache[key]
        voxel = o3d.geometry.VoxelGrid.create_from_point_cloud(
            create_legacy_point_cloud(points, colors), voxel_size=float(voxel_size)
        )
        self._cache_voxel(key, voxel)
        return voxel

    def _rebuild_geometry(self):
        points, colors = self._filtered_points_colors()
        if points.shape[0] == 0:
            points = np.zeros((1, 3), dtype=np.float32)
            colors = np.zeros((1, 3), dtype=np.float32)

        if self.current_voxel_size <= 0:
            self._set_scene_geometry(create_tensor_point_cloud(points, colors), self.mat)
        else:
            self._set_scene_geometry(self._make_voxel_geom(self.current_voxel_size, points, colors), self.mat)

    def _schedule_filter_update(self):
        with self._filter_lock:
            if self._filter_timer is not None:
                self._filter_timer.cancel()
            delay = FILTER_DEBOUNCE_MS / 1000.0

            def _callback():
                gui.Application.instance.post_to_main_thread(self.window, self._apply_pending_filter)

            self._filter_timer = threading.Timer(delay, _callback)
            self._filter_timer.daemon = True
            self._filter_timer.start()

    def _apply_pending_filter(self):
        self._voxel_cache.clear()
        self._rebuild_geometry()
        self.edit_min.set_limits(self.tmin, self.max_value)
        self.edit_max.set_limits(self.min_value, self.tmax)

    def _on_autoscale(self, status):
        self.auto_rescale = bool(status)

    def _on_reset_filter(self):
        self.min_value = self.tmin
        self.max_value = self.tmax
        self.edit_min.double_value = self.tmin
        self.edit_max.double_value = self.tmax
        self._apply_pending_filter()

    def _on_filter_slider_changed(self, _value):
        self.min_value = float(self.edit_min.double_value)
        self.max_value = float(self.edit_max.double_value)
        if self.max_value < self.min_value:
            self.max_value = self.min_value
        self._schedule_filter_update()

    def _on_voxel(self, _name, index):
        self.current_voxel_size = VOXEL_SIZES[max(0, min(index, len(VOXEL_SIZES) - 1))]
        self._rebuild_geometry()

    def _on_shader(self, _name, index):
        idx = max(0, min(index, len(self.materials) - 1))
        self.mat.shader = self.materials[idx]
        self.widget3d.scene.update_material(self.mat)
        self.widget3d.force_redraw()

    def _on_sun_dir(self, sun_dir):
        self.widget3d.scene.scene.set_sun_light(sun_dir, [1, 1, 1], 100000)
        self.widget3d.force_redraw()

    def _on_layout(self, layout_context):
        r = self.window.content_rect
        self.widget3d.frame = r
        pref = self.info.calc_preferred_size(layout_context, gui.Widget.Constraints())
        width = 17 * layout_context.theme.font_size
        height = min(r.height, self.layout.calc_preferred_size(layout_context, gui.Widget.Constraints()).height)
        self.layout.frame = gui.Rect(r.get_right() - width, r.y, width, height)
        self.info.frame = gui.Rect(r.x, r.get_bottom() - pref.height, pref.width, pref.height)

    def _on_reset_camera(self):
        bounds = self.widget3d.scene.bounding_box
        center = bounds.get_center()
        self.widget3d.setup_camera(30, bounds, center)
        self.widget3d.look_at(center, center + [0, 0, 1200], [0, -1, 0])

    def _add_extrema_markers(self):
        try:
            (min_row, min_col, tmin), (max_row, max_col, tmax) = _extract_extrema_locations(self.source_data)
        except ValueError:
            return

        rmin = max(0, int(min_row // self.sampling_step))
        cmin = max(0, int(min_col // self.sampling_step))
        rmax = max(0, int(max_row // self.sampling_step))
        cmax = max(0, int(max_col // self.sampling_step))

        loc_min = np.array([-float(cmin), float(rmin), float(tmin) * self.z_factor], dtype=np.float32)
        loc_max = np.array([-float(cmax), float(rmax), float(tmax) * self.z_factor], dtype=np.float32)
        marker_pts = np.ascontiguousarray(np.vstack([loc_min, loc_max]), dtype=np.float32)
        marker_cols = np.ascontiguousarray(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32))
        pcd = create_legacy_point_cloud(marker_pts, marker_cols)
        try:
            self.widget3d.scene.remove_geometry("Max/Min")
        except Exception:
            pass
        self.widget3d.scene.add_geometry("Max/Min", pcd, self.mat_markers)
        self.widget3d.add_3d_label(loc_min.astype(np.float64), f"Temp. min.: {tmin:.2f}°C")
        self.widget3d.add_3d_label(loc_max.astype(np.float64), f"Temp. max.: {tmax:.2f}°C")

    def _on_mouse_widget3d(self, event):
        if event.type == gui.MouseEvent.Type.BUTTON_DOWN and event.is_modifier_down(gui.KeyModifier.CTRL):
            def depth_callback(depth_image):
                x = event.x - self.widget3d.frame.x
                y = event.y - self.widget3d.frame.y
                depth = np.asarray(depth_image)[y, x]
                if depth == 1.0:
                    text = ""
                else:
                    world = self.widget3d.scene.camera.unproject(
                        event.x, event.y, depth, self.widget3d.frame.width, self.widget3d.frame.height
                    )
                    text = "({:.3f}, {:.3f}, {:.3f})".format(world[0], world[1], world[2])

                def update_label():
                    self.info.text = text
                    self.info.visible = (text != "")
                    self.window.set_needs_layout()

                gui.Application.instance.post_to_main_thread(self.window, update_label)

            self.widget3d.scene.scene.render_to_depth_image(depth_callback)
            return gui.Widget.EventCallbackResult.HANDLED
        return gui.Widget.EventCallbackResult.IGNORED


def run_viz_app(data, colormap, high, low, n, tmin_shown, tmax_shown):
    app_vis = gui.Application.instance
    app_vis.initialize()
    _ = Custom3dView(
        data,
        colormap,
        high,
        low,
        n,
        tmin_shown,
        tmax_shown,
        max_render_points=MAX_RENDER_POINTS,
    )
    app_vis.run()

