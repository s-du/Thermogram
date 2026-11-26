<p align="center">
    <a href=""><img src="resources/img/misc/title_thermogram.png" alt="Thermogram" border="0" style="width: 100%;"></a>
</p>

<!-- Tech badges -->
![Latest Tag](https://img.shields.io/github/v/tag/s-du/Thermogram?label=version)
![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Platform](https://img.shields.io/badge/Platform-DJI%20Thermal%20IR-orange)
![Stars](https://img.shields.io/github/stars/s-du/Thermogram)


## Overview
Thermogram, our Infrared Laboratory, is an intuitive software designed for processing infrared (IR) images from drones and thermal orthomosaics. DJI Thermal Analysis tool on steroids! This application leverages the capabilities of multiple libraries, such as OpenCV and Pillow, and is compatible with DJI Drones. At the moment, the app includes support for Mavic 2 Enterprise, Mavic 3 series (M3T), Matrice 4 series (M4T), Matrice 5 series (M5T), Matrice 30 (M30T), and Zenmuse H30T imagery. The software features a user-friendly GUI, advanced visualization options, many processing options, and batch export possibilities. It includes some useful scripts such as converting DJI format to Tiff (useful for Agisoft or Pix4D processing).

**The project is still in pre-release, so do not hesitate to send your recommendations or the bugs you encountered!**

![](docs/anims/anim_fade.gif) 
    <i>GUI for thermal image processing</i>

## Last news
- Current development (not yet in the portable release):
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

**PORTABLE VERSION AVAILABLE HERE**: https://github.com/s-du/Thermogram/releases/tag/v0.3.1

## Features
The app offers the following key features:
- Usage and visualization
    - User-friendly GUI 
    - Dual viewer for simultaneous inspection of RGB and IR data
    - 3D-viewer for viewing temperature data as 'voxels'
    - Save and reopen `.tgp` projects with measurements and view settings
    - Flight data map and historical weather for geotagged photos
- Palette and temperature control
    - Includes all DJI palettes plus some custom ones
    - Advanced temperature adjustment controls
    - Advanced thermal image denoising options
    - Temperature contours and topographic-style isotherms
- Compositing
    - Sophisticated edge overlay capabilities
    - Live Edge Fusion workshop with native RGB edges, cleanup filters, artistic blends and reusable recipes
    - Create customized composite images with infrared and color information superimposed
    - Manual and point-to-point RGB/infrared alignment with residual-error feedback
    - Optional calibration-based RGB lens correction during folder import
- Measurement and Analysis
    - Spot, line, polyline, rectangle and polygon measurements
    - Project-wide Analytics table with column filters, histogram comparisons and CSV export
    - Advanced maxima detection (local maxima and minima)
    - Grounded-DINO for object detection
    - Segment Anything (SAM) for object segmentation
    - Optional local SAM2 smart segmentation from an IR or RGB box prompt
- Exporting
    - Batch export functionality, including the ability to export raw data as TIFF files
    - Save the current thermal view as PNG or JPEG with visible annotations and legend
    - 'Picture-in-Picture' export format
    - Upscaling for thermal images
- Importing
    - Review and select captures from original DJI or organized IR/RGB folders
    - Load a thermal orthomosaic alone or with an aligned RGB orthomosaic
- ...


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

Pairing prioritizes the shared capture counter: `_0005_T` is thermal, `_0005_W`
or `_0005_V` is wide RGB, and `_0005_Z` is zoom. A per-camera timestamp before
that counter need not be identical; differences of up to five seconds are
tolerated. Matching also checks camera model and aircraft serial when available.
Dates/times distinguish reused counters from different flights; ambiguous
matches remain separate cards with explanations. Original-layout scans preserve
flight-folder boundaries; organized-layout scans can pair across the explicitly
selected source folders. Organized files with role-specific prefixes still match
by their shared counter. Fully renamed files can use a unique capture-metadata
match, but conflicting counters or known camera models are never overridden by
metadata-only matching. M2EA also supports its per-file numbering scheme: `DJI_0212_W` can
match `DJI_0213_T`. This M2EA-only secondary rule requires consecutive RGB→IR
counters, original `_W`/`_V` and `_T` suffixes, matching camera models, capture
times within five seconds, and compatible aircraft serials. Shared-counter
matches take priority; missing timestamps or ambiguous companions are not
guessed. The Summary pane identifies these matches as **M2EA consecutive counters**.
Unchanged non-numbered names can also match by their common stem. No lists are
paired by sorted file position. Zoom files remain available as source references,
not radiometric data.

Different supported camera models can coexist in one project. Each image retains
its own calibration, alignment and source metadata; calibrations are shared only
between images of the same model. RGB lens correction uses the matching camera
calibration. Default offsets and applied alignments scale between 4K and 8K RGB
sources. Alignment propagation is restricted to the current camera model. UHD
JPEGs are tagged as presentation images: temperature processing still uses the
SDK's native thermal raster. Resolution tags come from actual file dimensions,
not assumed camera capabilities (notably, the M30T wide camera is 4K; its zoom
camera can be 8K, according to [DJI's specifications](https://enterprise.dji.com/matrice-30/specs)).

Import does not generate RGB crops for the entire dataset. Small thumbnails load
only near the visible grid, RGB previews are created in the background for the
visited image, and native-resolution RGB crops remain on demand. Header scanning
seeks past large radiometric blocks rather than loading them into memory. Cancelling a
scan or review does not close the current project. Batch export skips RGB-only
derivatives for IR-only captures, and disambiguates duplicate filenames from
different flights. Only the first selected thermal image is validated at import;
the others are SDK-loaded when needed. Batch export uses bounded worker buffers
instead of retaining raw arrays for every unvisited picture.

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

### Processing cache and responsiveness

Normal viewing, RGB crops and rectangle measurements are RAM-first. Each imported
project shares a thread-safe **512 MiB LRU cache** for native thermal data, lens
remapping tables, RGB previews/native crops and rendered IR images. Keys include
source size/modification time, calibration, radiometric settings and alignment;
editing those settings cannot reuse an incompatible crop or temperature raster.
The active image and stored annotation data are separate from this cache budget.
Previous images release their raw references when navigating; evicted entries
are regenerated on demand, without losing measurements, styles or remarks.

Cold image loading/rendering runs outside the GUI thread. Rapid navigation keeps
only the newest pending request, and the next thermal raster is prefetched (not
an entire dataset of large RGB images). Rectangle statistics use exact native
thermal pixels immediately; full-resolution RGB areas load in the background.
The interactive 3D surface uses at most 48×48 display samples, while statistics,
Analytics, temperature distributions and measurement exports keep all samples.

The DJI SDK's necessary RAW output uses a unique private system-temp directory,
not the original-photo directory. Path-only features (reports, custom overlay,
minima/maxima and polyline viewers) receive lossless files only on demand in a
private session cache, with a 1 GiB disk budget and atomic publication. Session
cache files are removed on project reset/window close; custom compositions and
explicit user exports are kept outside the disposable cache. Original photos and
pre-existing files are never removed. `.tgp` project files save source references,
processing/alignment settings, annotation geometry/data and custom assets, but
not transient cache paths.

The Pictures dock displays model/resolution below thumbnails
and has a collapsible **Summary** pane for capture time, source dimensions, GPS,
altitude and aircraft serial when recorded. Capture times are taken from metadata
or DJI filenames, never the filesystem modification date.
Animation exports normalize differently sized camera frames onto a fixed canvas
without distorting their aspect ratio or silently dropping frames.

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

<p align="center">
    <a href=""><img src="docs/screens/capture3.png" alt="Thermogram" border="0" style="width: 100%;"></a>
    
    GUI Overview
</p>

<p align="center">
    <a href=""><img src="docs/anims/anim_dual.gif" alt="Thermogram" border="0" style="width: 100%;"></a>
    
    Dual viewer (easy inspection)
</p>

<p align="center">
    <a href=""><img src="docs/screens/capture7.png" alt="Thermogram" border="0" style="width: 80%;"></a>
    
    Standard measurements
</p>

<p align="center">
    <a href=""><img src="docs/anims/anim_overlay.gif" alt="Thermogram" border="0" style="width: 100%;"></a>
    
    Thermal image overlay
</p>

<p align="center">
    <a href=""><img src="docs/screens/capture4.png" alt="Thermogram" border="0" style="width: 80%;"></a>
    
    Find maxima
</p>

<p align="center">
    <a href=""><img src="docs/screens/capture5b.png" alt="Thermogram" border="0" style="width: 100%;"></a>
    
    Edge overlay
</p>

<p align="center">
    <a href=""><img src="docs/screens/capture6b.png" alt="Thermogram" border="0" style="width: 100%;"></a>
    
    Denoising
</p>

<p align="center">
    <a href=""><img src="docs/anims/anim_3d.gif" alt="Thermogram" border="0" style="width: 100%;"></a>
    
    3D visualization
</p>


## Files and Structure
- `resources/`: Contains essential resources for the application.
- `tools/`: Contains essential image processing logic for the application.
- `ui/`: The user interface files for the application.
- `main.py`: The main Python script for running the application.
- `gui/`: PyQt6 dialogs, custom viewers/widgets, and project-session UI controllers.
- `utils/`: Shared configuration, UI helpers, logging, and exceptions.
- `tests/`: Automated regression tests (run with `python -m unittest discover -s tests -v`).
- `docs/`: Architecture and supporting documentation.

Only `main.py` remains at the root as the application entry point. Launch with
`python main.py`; supporting GUI modules are imported through the `gui` package.

Smart segmentation uses a local SAM2 checkpoint to turn an IR/RGB box prompt
into a thermal area annotation. See [setup and workflow](docs/SMART_SEGMENTATION.md).

## Topics
- Drones
- Infrared Thermography
- Inspection
- Segmentation
- Building pathologies

## Installation

**PORTABLE VERSION HERE**: [https://github.com/s-du/Thermogram/releases/tag/v0.3.1](https://github.com/s-du/Thermogram/releases/tag/v0.3.1)

OR 

1. Clone the repository:
```
git clone https://github.com/s-du/Thermogram
```

2. Navigate to the app directory:
```
cd Thermogram
```
3. (Optional) Install and activate a virtual environment

   
4. Install the required dependencies:
```
pip install -r requirements.txt
```

5. Run the app:
```
python main.py
```
## Usage

### Open image folder
Choose an original DJI flight folder or separate organized IR/RGB folders in the
import dialog. Review the detected capture stacks, then select the pictures to
include. RGB is optional. The import scans headers first; full thermal and RGB
data are loaded when needed. To open an orthomosaic instead, use **Load Ortho
Folder** as described above.


### Process individual images
Use the temperature and palette controls to adjust the current picture. Add
measurements in **Analysis**, choose a contour mode in the temperature options,
or open the Edge Fusion workshop to combine RGB edges with the thermal view.

### Navigate through images
Use the previous/next arrows or click a thumbnail in the **Pictures** dock.
Ctrl/Shift-select thumbnails to prepare a subset for batch export. Per-picture
settings and annotations stay with their pictures when navigating.

### Batch export function 
**Batch export** opens with the whole photo set selected by default. Use
**Export selection…** or the thumbnail context menu to export only the selected
pictures with the chosen settings. **Save current view…** exports the displayed
thermal view as a single PNG or JPEG.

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


<p align="center">
    <a href=""><img src="resources/img/splash_thermogram.png" alt="Thermogram" border="0" style="width: 100%;"></a>
</p>
