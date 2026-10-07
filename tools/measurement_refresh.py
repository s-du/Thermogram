"""GUI-thread numeric annotation refresh, independent of previews and RGB crops.

Sampling reads Qt geometry but never creates or changes graphics items. Stage
all results before committing so an invalid area cannot leave half an image's
annotations refreshed. Inactive-image callouts are rebuilt lazily when shown.
"""
from copy import copy


def refresh_measurement_data(image, temp_unit='C'):
    raw = getattr(image, 'raw_data_undis', None)
    if raw is None:
        return False
    staged = []
    for field, kind in (
        ('meas_point_list', 'Spot'), ('meas_line_list', 'Line'),
        ('meas_polyline_list', 'Polyline'), ('meas_rect_list', 'Rectangle'),
        ('meas_polygon_list', 'Polygon'),
        ('meas_segmentation_list', 'Polygon'),
    ):
        for annotation in getattr(image, field, []):
            updated = copy(annotation)
            if kind == 'Spot':
                updated.compute_data(raw)
            elif kind in ('Rectangle', 'Polygon'):
                updated.compute_temp_data(updated.get_coord_from_item(updated.main_item), raw)
                updated.compute_highlights(temp_unit=temp_unit)
            else:
                updated.compute_data(raw)
                updated.compute_highlights()
            staged.append((annotation, updated))
    for annotation, updated in staged:
        annotation.__dict__.update(updated.__dict__)
    image._measurement_data_dirty = False
    if staged:
        image._measurement_items_dirty = True
    return True
