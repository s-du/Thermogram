# Smart segmentation

The toolbar's **Smart segmentation** action opens a SAM2 box-prompt workshop.
Choose infrared or the full-resolution RGB wide image, then drag a box around
the object. Release to segment. Retry with another box or with the full-image
context before clicking **Create measurement**. The usual area summary opens
with statistics, a 3D temperature surface, and the aligned IR/RGB detail viewers.

The default input is the prompt box plus a **150 source-pixel margin** on each
side, clipped to the image. Full-image inference is optional. The candidate mask
with the greatest pixel area is selected, then its largest connected object is
retained. Tiny regions outside the thermal field of view are rejected. CPU is
available when no CUDA GPU is present or GPU memory is insufficient.

## Coordinates and measurements

RGB is read at full resolution, using the project's optional RGB correction.
The mask is inverse-sampled onto the native, undistorted thermal grid through
the current zoom, offsets, and residual lens deformation, using the same mapping
as aligned RGB crops. The 150 px margin is in source pixels, not viewer pixels.
IR segmentation never depends on UHD JPEG dimensions or magnification.

The polygon is a simplified outline. Its exact thermal mask, including holes,
is retained separately and determines area and temperature statistics. Outline
tolerance affects appearance only. Changing radiometric parameters resamples
temperatures inside the saved mask, without rerunning SAM2. Changing camera
alignment later does not move an existing thermal annotation; re-segment if
you want to use the new alignment.

Smart segmentations have their own Analysis category, visibility controls,
selection feedback, delete button, thumbnail count, analytics/histograms, image
exports, report tables, and project save/load. Projects store numeric masks and
metadata; they do not embed the model or require SAM2 to reopen measurements.

## Optional model dependencies

This feature uses the local `models/sam2_hiera_base_plus.pt` checkpoint with
`configs/sam2/sam2_hiera_b+.yaml` from the installed `sam2` package. It never
downloads a checkpoint or silently substitutes another segmentation algorithm.
Model loading and inference happen in a background worker. One model and the
most recent image embedding are reused; SAM2 and its model are not loaded at
application startup. On Windows only, the optional PyTorch runtime is initialized
before Qt to avoid a native DLL initialization conflict. Other platforms keep
PyTorch imports lazy too.

Install PyTorch and TorchVision appropriate for your CPU/CUDA installation, then
install Meta's SAM2 package into the same environment as Thermogram. See the
[official installation guide](https://github.com/facebookresearch/sam2#installation).
SAM2 is optional: other application features continue working without it.

Cancellation discards pending or late results; an already-running PyTorch
inference finishes in the background. The local checkpoint must be trusted.

## Windows c10.dll / WinError 1114

Some Windows PyTorch builds fail if Qt is loaded first. Thermogram now initializes
the optional PyTorch runtime before importing Qt; see the
[upstream issue](https://github.com/pytorch/pytorch/issues/166628).
Completely restart the application after this change. An IDE's existing Python
console may retain the old DLL state: restart the console or launch `python main.py`
in a fresh process. CPU selection does not bypass DLL initialization.

If PyTorch fails even before Qt in a fresh process, check its installation and
the Microsoft Visual C++ x64 runtime. The segmentation dialog preserves the
original loader error and interpreter path. No packages or system DLLs are
automatically installed, copied, or modified by Thermogram.
