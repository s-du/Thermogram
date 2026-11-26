<p align="center">
    <img src="resources/img/misc/title_thermogram.png" alt="Thermogram logo" style="width: 100%;">
</p>

<!-- Tech badges -->
![Latest Tag](https://img.shields.io/github/v/tag/s-du/Thermogram?label=version)
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Platform](https://img.shields.io/badge/Platform-DJI%20Thermal%20IR-orange)
![Stars](https://img.shields.io/github/stars/s-du/Thermogram)


## Overview
Thermogram, our Infrared Laboratory, processes infrared (IR) images from drones
and thermal orthomosaics. DJI Thermal Analysis tool on steroids! It combines
thermal and RGB viewing, measurements, image processing, and export in one GUI.

The app supports Mavic 2 Enterprise, Mavic 3 series (M3T), Matrice 4 series
(M4T), Matrice 5 series (M5T), Matrice 30 (M30T), and Zenmuse H30T imagery.
It also imports thermal orthomosaics, with or without RGB. Tools such as OpenCV
and Pillow support the image workflows, including DJI-to-TIFF conversion for
Agisoft or Pix4D processing.

**The project is still in pre-release, so do not hesitate to send your recommendations or the bugs you encountered!**

![Thermal image processing in Thermogram](docs/anims/anim_fade.gif)
    <i>GUI for thermal image processing</i>

## Last news
- 26/11/2026 : Current development (not yet in the portable release):
    - Import thermal orthomosaics, with optional RGB alignment and a drawn region of interest
    - Save and reopen projects, including annotations and orthomosaic work
    - Flight data map and on-demand historical weather for geotagged DJI photos
    - Smart segmentation with a local SAM2 model, temperature contours, and current-view export
- 16/02/2026 : New functionalities added (not yet in the portable release):
    - Fahrenheit/Celsius option
    - More subtle control of image parameters (ex. 'apply radiometric options to all images')
    - Possibility to optimize the reflective temperature on one image using the previous image as reference (help temperature consistency with some drones)
    - Thumbnails in the image selection menu
    - ...
- 19/01/2026 : New version 0.3 with improved performance and new drone support (DJI M4T, DJI H30T, DJI M30T)

## Features
- Import DJI photo sets or thermal orthomosaics, with optional RGB imagery.
- Inspect IR and RGB views, adjust palettes, and display 3D temperatures or contours.
- Create measurements and compare results across pictures in Analytics.
- Align RGB with IR, build edge overlays, and use optional detection or segmentation tools.
- Save projects and export single views, photo sets, reports, or radiometric TIFFs.
- Explore geotagged photo locations and request historical weather.

## Installation

**Portable release:** [v0.3.1](https://github.com/s-du/Thermogram/releases/tag/v0.3.1).

To run the current source:

```bash
git clone https://github.com/s-du/Thermogram
cd Thermogram
pip install -r requirements.txt
python main.py
```

You can activate a virtual environment before installing the dependencies.

## Usage

Start with a DJI photo folder or an orthomosaic. The sections below follow the
workflow from import and project files through inspection, analysis, and export.

### Smart folder import and mixed cameras

Folder import first asks how your pictures are stored:

- **Original DJI layout**: choose the copied SD-card/flight folder. IR, RGB-wide
  and zoom companions stay together within each flight subfolder.
- **Organized data**: choose the separate IR and RGB folders and, if necessary,
  a separate zoom folder. Uncheck RGB for an IR-only project. Zoom images in the
  RGB folder are detected automatically. Project outputs are placed in a new
  Thermogram folder inside the selected IR folder (or original DJI folder).

The app then scans JPEG headers in the background and opens a review grid.
Each card is a thermal capture with its matching RGB-wide and zoom companions.
Badges distinguish IR-only, RGB + IR, and RGB + IR + zoom stacks, RGB 4K/8K, and
standard/UHD thermal JPEGs. The details pane lists every companion and its actual
dimensions. Group by camera model or capture date, search, and check the captures
to include. Inclusion remains intact when changing groups or filters. RGB/zoom-only,
unsupported and unreadable files are shown for inspection but cannot be imported
without a supported thermal photo. **Change source folders…** returns to the
first step without changing the existing project.

Pairing first uses the shared capture counter: `_0005_T` is thermal, `_0005_W`
or `_0005_V` is wide RGB, and `_0005_Z` is zoom. It also checks capture time,
camera model and aircraft serial when available. The M2EA can use consecutive
RGB and IR counters, such as `DJI_0212_W` with `DJI_0213_T`. Unique metadata
can match renamed files; ambiguous companions stay separate for review.
Original DJI scans keep flight folders separate, while organized scans can pair
across the folders you selected. Zoom files remain source references, not
radiometric data.

Different supported camera models can coexist in one project. Each picture
keeps its own calibration, alignment and source metadata; alignment changes
apply only to the same camera model. UHD JPEGs affect presentation, while
temperature analysis uses the SDK's native thermal raster. Resolution labels
come from actual file dimensions.

Import loads thumbnails and RGB previews on demand instead of creating full-size
crops for every picture. Cancelling a scan or review leaves the current project
open. Batch export skips RGB outputs for IR-only captures and distinguishes
duplicate filenames from different flights.

### Orthomosaic import

Use **File → Load Ortho Folder** to select a folder containing a thermal
orthomosaic. Choose a raw temperature TIFF or a white-hot PNG/TIFF/JPEG; for a
white-hot image, enter its original temperature range in °C. An RGB orthomosaic
is optional. If the two images are not already aligned, place matching points
in the alignment dialog. Then keep the full image or draw a rectangular or
polygon region of interest (ROI). Orthomosaics and DJI photo sets are separate
project types.

Transparent pixels and TIFF NoData values are excluded from thermal measurements,
including after alignment and resizing. Ordinary black or white pixels are kept
as valid data. The selected ROI limits the work area, while an untouched ROI
keeps the full raster. Orthomosaic work can be saved and reopened in a `.tgp`
project.

### Save and reopen projects

Use **File → Save Project** (`Ctrl+S`), **Save Project As…** (`Ctrl+Shift+S`),
or **Load Project…** (`Ctrl+O`). **File → Recent Projects** keeps the ten most
recently saved/opened projects between application launches.

A `.tgp` file is a single versioned ZIP archive containing a readable JSON
manifest, exact measurement arrays, camera calibration snapshots, custom overlays
and orthomosaic work data. It restores all annotation types and visibility,
per-picture radiometric/palette/alignment settings, notes and report inclusion,
the selected picture and annotation, temperature unit, legends/edge options,
thumbnail selection and window/dock/viewer positions. Saves are atomic, and
cancelled or failed operations do not overwrite a saved project. Closing,
resetting or replacing an unsaved session offers Save / Discard / Cancel.

Original DJI photos are **referenced, not embedded**: keep them with the project.
Relative references allow moving a project and its source folders together.
If individual folders have moved, the loader offers **Locate folder…** or
per-file browsing; duplicate filenames require an explicit selection.
Derived RGB crops and thermal previews are regenerated lazily rather than
storing processing caches. On reopening, exported/work images use a persistent
`Thermogram_<project name>_outputs` folder beside the project, separate from the
disposable cache. Finish drawing an annotation before saving; in-progress
gestures and open tool dialogs are not part of the saved session.

### Picture navigation

The **Pictures** dock on the left combines the filename selector and previous/next
arrows with a resizable thumbnail grid. Click a picture to open it. Use Ctrl/Shift
or drag a selection rectangle to select several pictures; gold badges show the
number of spot, line, polyline and area annotations. The current picture is marked **Viewing**.

Right-click the selection and choose **Batch export…**, or use **Export selection…**,
to open the export dialog with those pictures preselected. The toolbar batch export
still selects all pictures by default. Thumbnails load on demand in the background
with a bounded cache, without reading thermal data or creating full-size RGB crops.
Use the size slider to adjust the grid, and **Views → Picture navigation** to restore
the dock if it has been closed.

The collapsible **Summary** pane shows capture time, source dimensions, GPS,
altitude and aircraft serial when available. Capture times come from metadata
or DJI filenames, not file modification dates.

### Flight data and historical weather

Open **Flight data** from the toolbar after importing DJI photos. The **Location**
tab shows geotagged pictures on a map; selecting one or several pictures focuses
their locations. Photos without GPS remain in the list. The map preview uses
PyQt6-WebEngine and Folium, while the picture list and weather tools remain
available if the map preview cannot be shown.

For one picture with GPS and a capture time, choose the camera's timezone on the
**Weather** tab and press **Collect weather data**. The request retrieves hourly
historical estimates for the 24 hours before capture from Open-Meteo, then shows
air temperature, humidity, wind, precipitation and a selectable plot. Weather is
fetched only on request and needs a network connection. The estimates are not
measurements recorded by the drone.

### Analysis visibility and selection

In **Analysis**, the visibility button beside the measurement color button toggles
temperature callouts without hiding measurement outlines, spot locations, or
numbered polyline vertices. Category checkboxes show/hide all their measurements;
individual checkboxes control one measurement. A partly checked category contains
both visible and hidden measurements. Visibility is retained per picture during
the session, including after temperature/palette changes.

Click a measurement in the thermal viewer (with the hand tool active) or select its
row in the list to highlight it in blue. Click empty image space to clear selection.
Panning does not change the selection. Annotated-view exports respect visibility
but do not include the temporary selection highlight or magnifier.

All drawing tools show instructions in the status area. **Esc** cancels the active
tool; completion, cancellation, and image/tab navigation restore
**Waiting for tool selection**. Switching tools updates the instructions.
Dialog-based analysis tools also restore the idle state
when closed.

### Polyline measurements

Select **Polyline meas.** in the toolbar, then left-click the thermal image to add
vertices. Right-click to finish (at least two distinct vertices). **Backspace** or
**Delete** removes the last vertex; **Esc** cancels the unfinished path. Wheel zoom
and middle-button panning remain available while placing points.

The measurement dialog shows numbered vertices on a zoomable image and the
temperature profile along the complete path. Dashed **P1…Pn** boundaries, alternating
segment shading and **S1…Sn** labels identify each segment without introducing false
temperature discontinuities at bends. Select a vertex in the table to highlight
it on both the image and plot. Distances and sampling use native IR pixels,
independently of preview size or zoom; Fahrenheit is a display conversion only.

Saved polylines appear in the annotation tree and thumbnail badges, can be reopened
or deleted like other measurements, and are included in annotated-view exports and
report summaries.

Measurement labels share a semi-transparent background and screen-sized spacing.
Nearby labels are arranged to reduce overlaps while their markers stay at the
actual sample locations. Annotated exports arrange labels for the output
resolution rather than using the current viewer zoom.

With the hand tool selected, hold the right mouse button for the magnifier.
**Ctrl + wheel** changes its diameter; **Shift + wheel** changes magnification.
The lens and temperature readout stay screen-sized and above annotations, and
the temporary magnifier is not included in annotated exports.

### Smart segmentation

The toolbar's **Smart segmentation** action uses a local SAM2 model to turn an
IR or RGB box prompt into a thermal area measurement. The model and its optional
dependencies must be installed separately. See the [setup and workflow](docs/SMART_SEGMENTATION.md)
for model requirements, measurement details and troubleshooting.

### Measurement analytics

The **Analytics** toolbar button (bar-chart icon) combines spot, line, polyline,
rectangle, polygon and smart segmentation measurements from every imported
picture, including hidden ones.
It reports native IR sample counts and array/matrix dimensions, average, minimum,
maximum and population standard deviation in the current temperature unit.
Invalid/NoData temperatures do not contribute to statistics; empty measurements
show a dash instead of a misleading zero. Statistics use current loaded thermal
data when available, without changing annotations or loading unvisited pictures.

Click a column title to sort, or its arrow to select values and set optional
numeric bounds. Filters combine across columns; the search field narrows the
whole table. Ctrl/Shift-select rows, then right-click **Show histogram…** to
compare lines, polylines and areas using shared temperature bins. Spots
remain in the table but are excluded from distributions. Bar heights can show
percentages (default) or sample counts. Full series names and colors appear in
the key below the plot. Double-click a table row to return to its annotation.

**Export CSV** saves the filtered table, selected statistics or selected raw
temperature samples. The histogram dialog also exports its exact bin counts and
percentages. Raw sample CSVs retain matrix row/column and array index, including
invalid entries marked as such. Exports use UTF-8 with BOM for Excel, explicit
units and source paths; work in the background and do not replace an existing
file on failure/cancellation. Closing the exporting dialog cancels an active
export. Ctrl+C copies the selected table rows with headings.

### Temperature contours and current-view export

In the temperature options, choose **Contours**, **Contours blended**,
**Contours soft** or **Isotherms (topographic)** to draw temperature lines. The
blended and soft modes keep the thermal image beneath the lines; the topographic
mode uses rounded temperature spacing. Thermal statistics and radiometric TIFF
values continue to use the underlying temperature raster.

Use **File → Save current view…** to save the displayed thermal view as PNG or
JPEG. It includes visible annotations and the temperature legend when enabled, at
export resolution. This is a visual export; use the batch export options for
raw temperature TIFFs and other output formats.

### Edge Fusion workshop

Open **Create edge mix** beside **Custom overlay** in the toolbar. It starts from
the current Edge Mix parameters and thermal palette. Try **Clean architectural**
for thin, noise-reduced outlines, **Bold outlines**, **Neon glow** (softened edges),
**RGB overlay**, or **Subtle white**,
then adjust the Thermal, Edges and Fusion tabs. The wheel zooms and dragging pans;
the draggable centre divider compares thermal (left) with edge fusion (right).
Toggle **Before / after** for an unobstructed result or **Thermal only** for the
original thermal visualization. Comparison controls never affect the saved fusion.
The legend sits in its own placeholder below the image, or to the left for vertical
styles, and stays readable while zooming.

**Match full RGB crop resolution** detects edges on every native RGB crop pixel and
upscales the thermal visualization to match. This does not add temperature detail.
RGB lens correction follows the folder import setting. The crop is loaded lazily
in the background; importing a dataset does not generate extra full-size crops.

**Save image…** exports PNG, JPEG or a visual colour TIFF. Select **Include temperature
legend** to embed the chosen legend, and **Save reusable recipe** to write settings
beside the image. **Load recipe…** reuses its styling on another image while retaining
that image's temperature range. Radiometric TIFF exports elsewhere remain unchanged.

### Performance and data handling

Viewing uses a **512 MiB memory cache** for thermal rasters, RGB previews and
crops. Cold loads run in the background, and rapid navigation keeps the latest
request. Cached images can be regenerated without losing annotations or settings.
The 3D view uses fewer display samples to stay responsive; measurement statistics
and exports keep the native thermal samples.

The DJI SDK writes temporary RAW data to a private system-temp directory.
Session cache files are removed on reset or close; explicit exports and original
photos are kept. `.tgp` projects save source references, settings, annotations
and custom assets, but not transient cache files.

## Screenshots

<p align="center">
    <img src="docs/screens/capture3.png" alt="Thermogram main window with image controls" style="width: 100%;">

    GUI Overview
</p>

<p align="center">
    <img src="docs/anims/anim_dual.gif" alt="Dual thermal and RGB viewer" style="width: 100%;">

    Dual viewer (easy inspection)
</p>

<p align="center">
    <img src="docs/screens/capture7.png" alt="Temperature measurements in the thermal viewer" style="width: 80%;">

    Standard measurements
</p>

## Files and Structure
- `resources/`: Contains essential resources for the application.
- `tools/`: Contains essential image processing logic for the application.
- `ui/`: The user interface files for the application.
- `main.py`: The main Python script for running the application.
- `gui/`: PyQt6 dialogs, custom viewers/widgets, and project-session UI controllers.
- `utils/`: Shared configuration, UI helpers, logging, and exceptions.
- `docs/`: Architecture and supporting documentation.

Only `main.py` remains at the root as the application entry point. Launch with
`python main.py`; supporting GUI modules are imported through the `gui` package.

## Topics
- Drones
- Infrared Thermography
- Inspection
- Segmentation
- Building pathologies

## Coming next
We plan to implement the following functionalities (in order of importance):
- FLIR data format conversion
- Automatic alignment of color and infrared images
- SAM 3 implementation
- Automatic detection of building pathologies
- Highlighting of sharp temperature increase
- Improved generation of reports

## Contributing
Contributions to the Thermogram App are welcome! If you find any bugs, have suggestions for new features, or would like to contribute enhancements, please follow these steps:

1. Fork the repository.
2. Create a new branch for your feature or bug fix.
3. Make the necessary changes and commit them.
4. Push your changes to your fork.
5. Submit a pull request describing your changes.
