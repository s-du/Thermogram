"""Resolution-independent compact legend rendering, also safe in export workers.

Use the bundled TrueType fonts rather than platform font substitution or OpenCV
stroke fonts. Layout is expressed at a reference width and rasterized at the
requested output size, never enlarged from the small on-screen preview.
"""
from functools import lru_cache
from math import ceil
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import to_rgba
from PIL import Image, ImageDraw, ImageFont


def horizontal_legend_width(image_width):
    """Keep the same proportions at native, upscaled and full RGB resolutions."""
    width = max(1, int(image_width))
    return min(width, max(320, round(width * .55)))


@lru_cache(maxsize=64)
def _font(size, bold=False):
    filename = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    path = Path(matplotlib.get_data_path(), 'fonts', 'ttf', filename)
    return ImageFont.truetype(str(path), max(1, size))


def render_compact_legend(colormap, palette_name, tmin, tmax, *, width=370,
                          temp_unit='C', col_low='c', col_high='c',
                          pixel_ratio=1.0, font_size=13):
    """Return an RGBA legend at its final pixel dimensions.

    ``width`` is logical for UI use and native pixels for exports. ``pixel_ratio``
    only increases raster density; it does not change the logical layout. The
    small supersampling pass gives text and rounded borders clean coverage.
    No QApplication, QPixmap or font database access is needed in workers.
    """
    width = max(1, int(width))
    pixel_ratio = max(1.0, float(pixel_ratio))
    scale = width / 370.0
    title_height = ceil(font_size * 1.25)
    value_size = max(8, font_size - 1)
    value_height = ceil(value_size * 1.25)
    bar_top = 10 + title_height + 7
    value_top = bar_top + 18 + 6
    base_height = value_top + value_height + 10
    height = max(1, ceil(base_height * scale))
    output_size = (max(1, ceil(width * pixel_ratio)), max(1, ceil(height * pixel_ratio)))
    # Draw vectors/fonts at twice the final density, then reduce once.
    density = scale * pixel_ratio * 2
    image = Image.new('RGBA', (output_size[0] * 2, output_size[1] * 2))
    draw = ImageDraw.Draw(image)

    def xy(value):
        return round(value * density)

    def rectangle(coords):
        return tuple(xy(value) for value in coords)

    stroke = max(1, xy(1))
    draw.rounded_rectangle((stroke // 2, stroke // 2,
                            image.width - 1 - stroke // 2, image.height - 1 - stroke // 2),
                           radius=xy(7), fill='white', outline='#92969d', width=stroke)
    title_font = _font(max(1, xy(font_size)), True)
    value_font = _font(max(1, xy(value_size)))
    suffix = '°F' if temp_unit == 'F' else '°C'
    title = f'Temperature [{suffix}]'
    draw.text((xy(10), xy(10)), title, font=title_font, fill='#20242a', anchor='lt')
    name = str(palette_name)
    available = xy(370 - 30) - draw.textlength(title, font=title_font)
    while name and draw.textlength(name, font=title_font) > available:
        name = name[:-2].rstrip('…') + '…' if len(name) > 2 else ''
    draw.text((xy(360), xy(10)), name, font=title_font, fill='#5f6670', anchor='rt')

    left, top, right, bottom = rectangle((18, bar_top, 352, bar_top + 18))
    bar_width, bar_height = max(1, right - left), max(1, bottom - top)
    colors = np.round(np.clip(colormap(np.linspace(0., 1., bar_width)), 0., 1.) * 255).astype(np.uint8)
    gradient = Image.fromarray(np.repeat(colors[np.newaxis, :, :], bar_height, axis=0))
    image.paste(gradient, (left, top))

    def limit_color(value, endpoint):
        rgba = colormap(endpoint) if value == 'c' else to_rgba(value)
        return tuple(round(channel * 255) for channel in rgba)

    draw.rectangle(rectangle((10, bar_top, 18, bar_top + 18)), fill=limit_color(col_low, 0.0))
    draw.rectangle(rectangle((352, bar_top, 360, bar_top + 18)), fill=limit_color(col_high, 1.0))
    draw.rectangle(rectangle((10, bar_top, 360, bar_top + 18)), outline='#5f6670', width=stroke)

    decimals = 2 if abs(tmax - tmin) < 10.0 else 1
    for value, x, anchor in ((tmin, 10, 'lt'), ((tmin + tmax) * .5, 185, 'mt'), (tmax, 360, 'rt')):
        shown = value * 9. / 5. + 32. if temp_unit == 'F' else value
        draw.text((xy(x), xy(value_top)), f'{shown:.{decimals}f}{suffix}',
                  font=value_font, fill='#20242a', anchor=anchor)
    return image.resize(output_size, Image.Resampling.LANCZOS)
