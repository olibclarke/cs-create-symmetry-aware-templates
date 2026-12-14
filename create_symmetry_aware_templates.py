#!/usr/bin/env python3
"""Generate CryoSPARC picking templates from symmetry-unique map views."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ImportError:
    np = None


def symmetry_rotations(symmetry):
    """Return the proper rotation matrices of a CryoSPARC point group."""
    from scipy.spatial.transform import Rotation

    symmetry = symmetry.strip().upper()
    if not re.fullmatch(r"[CD][1-9]\d*|[TO]|I[12]?", symmetry):
        raise ValueError(f"Unsupported symmetry {symmetry!r}. Use Cn, Dn, T, O, I, I1 or I2.")
    group = "I" if symmetry in ("I1", "I2") else symmetry
    rotations = Rotation.create_group(group, axis="Z").as_matrix()
    if symmetry.startswith("D"):
        # CryoSPARC places the transverse twofold on Y. SciPy uses X.
        frame = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    elif symmetry == "T":
        # CryoSPARC places a threefold on Z and a twofold in the YZ plane.
        source = np.array([[1, 1, 1], [1, 0, 0]]) / np.sqrt([[3], [1]])
        target = np.array([[0, 0, 1], [0, np.sqrt(2 / 3), 1 / np.sqrt(3)]])
        frame = Rotation.align_vectors(target, source)[0].as_matrix()
    elif symmetry == "I2":
        # CryoSPARC I and I1 match SciPy I. A quarter-turn about X maps
        # their Y twofold and (-phi, 0, 1) fivefold to the I2 axes.
        frame = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    else:
        return rotations
    return frame @ rotations @ frame.T


def fibonacci_sphere(count):
    """Return a deterministic equal-area candidate grid on the unit sphere."""
    index = np.arange(count, dtype=np.float64)
    z = 1.0 - (2.0 * index + 1.0) / count
    azimuth = index * (np.pi * (3.0 - np.sqrt(5.0)))
    radius = np.sqrt(1.0 - z**2)
    return np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z))


def sample_view_directions(count, rotations):
    """Choose exactly count directed views by farthest-point sampling modulo symmetry.

    The first view is along +Z. Remaining views maximize the angular distance to
    the closest earlier view under all proper symmetry operators. The maximization
    is on a dense, deterministic grid, folded into one asymmetric unit.
    """
    from scipy.spatial import cKDTree

    if count < 1:
        raise ValueError("The number of templates must be positive.")
    directions = np.zeros((count, 3), dtype=np.float64)
    directions[0, 2] = 1.0
    if count == 1:
        return directions

    axes = np.eye(3)
    candidates = np.vstack((axes, -axes, fibonacci_sphere(max(2048, 32 * count))))
    # Fold the grid into the Voronoi cell of this generic direction.
    # Rotation preserves the solid angle represented by each candidate.
    anchor = np.array([1.0, np.sqrt(2.0), np.sqrt(3.0)])
    orbit = rotations @ anchor
    _, closest = cKDTree(orbit).query(candidates)
    candidates = np.einsum("ni,nij->nj", candidates, rotations[closest])
    candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)

    tree = cKDTree(candidates)
    nearest_dot = np.full(len(candidates), -1.0)
    radius = 2.0
    for index in range(1, count):
        equivalents = rotations @ directions[index - 1]
        # Axis views can have fewer symmetry mates than the group order.
        _, unique = np.unique(equivalents.round(12), axis=0, return_index=True)
        equivalents = equivalents[unique]
        # A mate outside the previous maximum nearest chord distance cannot
        # improve any candidate's distance to the selected set.
        neighborhoods = tree.query_ball_point(equivalents, radius + 1e-12)
        for mate, neighbors in zip(equivalents, neighborhoods):
            rows = np.asarray(neighbors, dtype=np.intp)
            nearest_dot[rows] = np.maximum(nearest_dot[rows], candidates[rows] @ mate)
        best = int(np.argmin(nearest_dot))
        if nearest_dot[best] >= 1.0 - 1e-12:
            raise ValueError("Could not find the requested number of distinct viewing directions.")
        directions[index] = candidates[best]
        radius = np.sqrt(2.0 - 2.0 * nearest_dot[best])

    return directions


def projection_frame(view_xyz):
    """Return rows for the right-handed image X, image Y, and beam axes in map XYZ."""
    beam = np.asarray(view_xyz, dtype=np.float64)
    if beam.shape != (3,) or not np.all(np.isfinite(beam)):
        raise ValueError("A viewing direction must have three finite XYZ components")
    norm = np.linalg.norm(beam)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("A viewing direction must have a finite, nonzero length")
    beam = beam / norm

    # A common image Y axis keeps the XZ tilt sweep continuous in-plane.
    reference = np.array([0.0, 1.0, 0.0] if abs(beam[1]) < 0.9 else [-1.0, 0.0, 0.0])
    image_y = reference - np.dot(reference, beam) * beam
    image_y /= np.linalg.norm(image_y)
    return np.stack((np.cross(image_y, beam), image_y, beam))


class FourierProjector:
    """Extract central Fourier slices of a centered ZYX volume on the CPU."""

    def __init__(self, volume_zyx, pixel_size, *, lowpass_resolution=None, box_size=None, workers=1):
        from scipy import fft

        volume = np.asarray(volume_zyx)
        if volume.ndim != 3 or min(volume.shape) < 2:
            raise ValueError("The source must be a 3D map with at least two pixels on each axis")
        if not np.isfinite(pixel_size) or pixel_size <= 0:
            raise ValueError("The map pixel size must be finite and positive")
        if lowpass_resolution is not None and (not np.isfinite(lowpass_resolution) or lowpass_resolution <= 0):
            raise ValueError("The low-pass resolution must be finite and positive")

        map_size = max(volume.shape)
        self.box_size = map_size if box_size is None else int(box_size)
        if self.box_size < 2:
            raise ValueError("The projection box size must be at least two pixels")
        self.workers = workers

        # Oversampling lets linear interpolation follow the curved complex spectrum.
        # Limit the padded FFT size so large source maps do not require a 2x cube.
        desired_size = max(map_size, min(2 * map_size, 512))
        self.grid_size = 2 * fft.next_fast_len((desired_size + 1) // 2)
        padded = np.zeros((self.grid_size,) * 3, dtype=np.float32)
        start_z, start_y, start_x = (self.grid_size // 2 - size // 2 for size in volume.shape)
        ny, nx = volume.shape[1:]
        for index, section in enumerate(volume):
            if not np.all(np.isfinite(section)):
                raise ValueError("The source map contains non-finite density values")
            padded[start_z + index, start_y:start_y + ny, start_x:start_x + nx] = section

        self._spectrum = fft.rfftn(padded, workers=workers, overwrite_x=True)
        del padded
        # Shift the Fourier origin to the central voxel without copying the padded map.
        self._spectrum[1::2, :, :] *= -1
        self._spectrum[:, 1::2, :] *= -1
        self._spectrum[:, :, 1::2] *= -1

        # Leave room for density at the corners of a rotated map before cropping.
        support = math.ceil(math.sqrt(sum(size * size for size in volume.shape))) + 2
        plane_size = max(self.grid_size, support, self.box_size)
        self._plane_size = 2 * fft.next_fast_len((plane_size + 1) // 2)
        fy = fft.fftfreq(self._plane_size)
        fx = fft.rfftfreq(self._plane_size)
        radius = np.hypot(fy[:, None], fx[None, :])
        self._active = radius < 0.5
        rows, columns = np.nonzero(self._active)
        self._plane_x = self.grid_size * fx[columns]
        self._plane_y = self.grid_size * fy[rows]

        # Apply a cosine taper at Nyquist and an optional half-amplitude Gaussian low-pass.
        radius = radius[self._active]
        width = max(2.0 / self._plane_size, 0.025)
        taper = np.clip((0.5 - radius) / width, 0.0, 1.0)
        response = 0.5 - 0.5 * np.cos(np.pi * taper)
        if lowpass_resolution is not None:
            response *= np.exp(-np.log(2.0) * (lowpass_resolution * radius / pixel_size) ** 2)
        self._response = response.astype(np.float32)
        start = self._plane_size // 2 - self.box_size // 2
        self._crop = slice(start, start + self.box_size)

    def project(self, view_xyz):
        from scipy import fft, ndimage

        frame = projection_frame(view_xyz)
        image_x, image_y = frame[:2, ::-1]
        coordinates = image_x[:, None] * self._plane_x + image_y[:, None] * self._plane_y
        # The real-input FFT stores only nonnegative kx. Use F(-k)=conj(F(k)).
        reflected = coordinates[2] < 0.0
        coordinates[:, reflected] *= -1
        coefficients = ndimage.map_coordinates(
            self._spectrum, coordinates, order=1, mode="grid-wrap", prefilter=False,
        )
        coefficients[reflected] = coefficients[reflected].conj()
        projection_spectrum = np.zeros(self._active.shape, dtype=np.complex64)
        projection_spectrum[self._active] = coefficients * self._response
        image = fft.fftshift(fft.irfft2(projection_spectrum, workers=self.workers))
        return np.ascontiguousarray(image[self._crop, self._crop])


@dataclass(frozen=True)
class MapSource:
    job_uid: str
    group: str
    path: str
    pixel_size: float | None


def uid(value, prefix):
    match = re.fullmatch(f"{prefix}?([0-9]+)", value.strip(), re.IGNORECASE)
    if match is None:
        raise argparse.ArgumentTypeError(f"Expected an ID such as {prefix}1.")
    return f"{prefix}{int(match[1])}"


def positive_int(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Expected a positive integer.") from None
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def resolution(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Expected a resolution in Å or 0 to disable filtering.") from None
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Expected a resolution in Å or 0 to disable filtering.")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Project a centered map into unique picking views under its point-group symmetry.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Publish into CryoSPARC\n"
            "  python %(prog)s P1 W1 J12:volume\n\n"
            "Write a local stack\n"
            "  python %(prog)s --map map.mrc --output templates.mrcs --symmetry C4\n\n"
            "Install numpy, scipy, and mrcfile. For CryoSPARC jobs, also install\n"
            "cryosparc-tools and matplotlib. Match the cryosparc-tools release to your server.\n"
            "Supply a centered map in the CryoSPARC axis convention for its point group."
        ),
    )
    parser.add_argument("project", nargs="?", help="CryoSPARC project, e.g. P1")
    parser.add_argument("workspace", nargs="?", help="Destination workspace, e.g. W1")
    parser.add_argument("source", nargs="?", help="Reference volume job or JOB:OUTPUT, e.g. J12:volume")
    parser.add_argument("--map", type=Path, help="Input map for local mode")
    parser.add_argument("--output", type=Path, help="New .mrcs stack for local mode")
    parser.add_argument("--symmetry", type=lambda value: value.strip().upper(),
                        help="Override the input job's point group (Cn, Dn, T, O, I, I1, or I2); "
                             "required with --map")
    parser.add_argument("--num-templates", type=positive_int, default=20, metavar="N",
                        help="Number of unique views (default: 20)")
    parser.add_argument("--sampling", choices=("auto", "quotient", "tilt"), default="auto",
                        help="auto chooses between a tilt sweep and full orientation coverage (default); "
                             "quotient spreads views across the unique directions; "
                             "tilt sweeps from side-on to end-on along one meridian for Dn")
    parser.add_argument("--lowpass", type=resolution, default=20.0, metavar="Å",
                        help="Gaussian half-amplitude resolution in Å (default: 20; 0 disables)")
    parser.add_argument("--output-size", type=positive_int, metavar="PX",
                        help="Fourier-resample a cubic map to this box size at the same field of view")
    parser.add_argument("--workers", type=positive_int, default=1, help="CPU FFT workers (default: 1)")
    parser.add_argument("--instance-info", type=Path, default=Path.home() / "instance_info.json",
                        help="CryoSPARC instance JSON (default: ~/instance_info.json)")
    parser.add_argument("--project-dir", type=Path, help="Local path to a mounted CryoSPARC project directory")
    parser.add_argument("--title", help="Title for the CryoSPARC External job")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report the selected map, symmetry, and view count without writing outputs")
    args = parser.parse_args(argv)
    if args.output_size == 1:
        parser.error("--output-size must be at least 2.")
    if args.map is not None:
        if any((args.project, args.workspace, args.source, args.project_dir, args.title)):
            parser.error("Local mode accepts --map and --output without CryoSPARC project or job options.")
        if args.output is None or args.output.suffix.lower() != ".mrcs":
            parser.error("Local mode requires --output ending in .mrcs.")
        if not args.symmetry:
            parser.error("Local mode requires an explicit --symmetry.")
    else:
        if not all((args.project, args.workspace, args.source)) or args.output is not None:
            parser.error("Provide PROJECT WORKSPACE JOB[:OUTPUT], or --map and --output for local mode.")
        try:
            args.project = uid(args.project, "P")
            args.workspace = uid(args.workspace, "W")
            job, sep, group = args.source.partition(":")
            if sep and not group.strip():
                parser.error("Expected a nonempty output name after the source job.")
            args.source = (uid(job, "J"), group.strip())
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    return args


def message(line, job=None):
    try:
        print(f"[{datetime.now():%H:%M:%S}] {line}", flush=True)
    except OSError:
        if job is None:
            raise
    if job is not None:
        job.log(line)


def make_views(args, rotations):
    dihedral = re.fullmatch(r"D([1-9][0-9]*)", args.symmetry)
    if args.sampling == "tilt" and dihedral is None:
        raise ValueError("--sampling tilt requires a dihedral symmetry such as D39.")
    count = args.num_templates
    # The positive hemisphere has a 90° tilt range and a 360°/n azimuth
    # interval. Even at the equator the nearest meridian copy is at most
    # 180°/n away. Use one meridian when tilt spacing is at least that wide.
    use_tilt = args.sampling == "tilt" or (
        args.sampling == "auto" and dihedral is not None and count > 1
        and int(dihedral[1]) > 2 and count - 1 <= int(dihedral[1]) / 2
    )
    if use_tilt:
        tilt = np.radians(np.linspace(0.0, 90.0, count))
        directions = np.column_stack((np.cos(tilt), np.zeros(count), np.sin(tilt)))
        if count > 1:
            directions[-1] = (0.0, 0.0, 1.0)
        return "tilt", directions
    return "quotient", sample_view_directions(count, rotations)


def select_views(args):
    rotations = symmetry_rotations(args.symmetry)
    sampling, views = make_views(args, rotations)
    message(f"Selected {len(views)} views with {args.symmetry} symmetry "
            f"({len(rotations)} rotations, {sampling} sampling).")
    return sampling, views


def load_map(path, expected_pixel_size=None):
    import mrcfile

    open_mrc = mrcfile.open if path.suffix.lower() in {".gz", ".bz2"} else mrcfile.mmap
    with open_mrc(path, mode="r") as mrc:
        if mrc.data is None or mrc.data.ndim != 3 or min(mrc.data.shape) < 2:
            raise ValueError(f"{path}: expected a three-dimensional MRC map.")
        if np.iscomplexobj(mrc.data):
            raise ValueError(f"{path}: expected real-space density.")
        axes = [int(mrc.header[name]) for name in ("maps", "mapr", "mapc")]
        if sorted(axes) != [1, 2, 3]:
            raise ValueError(f"{path}: invalid MRC axis mapping {axes}.")
        spacing = np.array([float(mrc.voxel_size[name]) for name in "xyz"])
        if expected_pixel_size is not None and np.all(spacing == 0):
            spacing[:] = expected_pixel_size
        if not np.isfinite(spacing).all() or spacing.min() <= 0:
            raise ValueError(f"{path}: missing or invalid voxel sizes {spacing}.")
        if not np.allclose(spacing, spacing[0], rtol=1e-5, atol=1e-5):
            raise ValueError(f"{path}: resample anisotropic voxels before projecting ({spacing} Å).")
        if expected_pixel_size is not None and not np.isclose(
                spacing[0], expected_pixel_size, rtol=1e-4, atol=1e-5):
            raise ValueError(
                f"{path}: map pixel size {spacing[0]:g} Å conflicts with "
                f"CryoSPARC's {expected_pixel_size:g} Å."
            )
        order = [axes.index(axis) for axis in (3, 2, 1)]
        data = np.array(mrc.data.transpose(order), dtype=np.float32, order="C", copy=True)
    if not all(np.isfinite(section).all() for section in data) or data.min() == data.max():
        raise ValueError(f"{path}: density must be finite and nonconstant.")
    return data, float(spacing[0])


def resample_map(volume, pixel_size, box, workers):
    """Fourier-resample a cube without moving the central voxel."""
    from scipy import fft, signal

    old_box = volume.shape[0]
    if volume.shape != (old_box,) * 3:
        raise ValueError("--output-size requires a cubic input map.")
    if box == old_box:
        return volume, pixel_size
    center_shift = (old_box % 2 != 0 or box % 2 != 0)
    with fft.set_workers(workers):
        for axis in (2, 1, 0):
            slab_axis = (axis + 1) % 3
            lines = np.moveaxis(volume, (slab_axis, axis), (0, 2))
            result = np.empty((lines.shape[0], lines.shape[1], box), dtype=np.float32)
            # Each transform line is independent. Batch slabs to bound the
            # temporary Fourier arrays on large maps.
            slab_rows = max(1, (16 * 1024**2) // math.prod(lines.shape[1:]))
            for start in range(0, lines.shape[0], slab_rows):
                stop = start + slab_rows
                slab = lines[start:stop]
                if center_shift:
                    slab = fft.ifftshift(slab, axes=-1)
                resized = signal.resample(slab, box, axis=-1)
                if center_shift:
                    resized = fft.fftshift(resized, axes=-1)
                result[start:stop] = resized
            volume = np.moveaxis(result, (0, 2), (slab_axis, axis))
    return volume, pixel_size * old_box / box


def connect(instance_info):
    try:
        from cryosparc.tools import CryoSPARC
    except ImportError:
        raise RuntimeError("Install the cryosparc-tools release that matches your CryoSPARC server.") from None

    path = instance_info.expanduser()
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path} at line {exc.lineno}, column {exc.colno}.") from None
    if not isinstance(info, dict):
        raise ValueError(  # noqa: TRY004 - The configuration file contains an invalid value.
            f"Expected a JSON object with CryoSPARC connection settings in {path}."
        )
    try:
        cs = CryoSPARC(**info)
        connected = cs.test_connection()
    except Exception as exc:  # noqa: BLE001 - Connection errors can include credential-bearing request details.
        raise RuntimeError(f"Could not connect using {path} ({type(exc).__name__}).") from None
    if not connected:
        raise RuntimeError(f"Could not reach CryoSPARC using {path}.")
    return cs


def select_map(job, requested_group):
    candidates = {}
    for name, output in job.outputs.items():
        if requested_group and name != requested_group:
            continue
        if output.type != "volume":
            continue
        if not any(result.name == "map" and np.any(result.num_items) for result in output.results):
            continue
        dataset = job.load_output(name, slots=["map"])
        fields = dataset.fields()
        if len(dataset) != 1 or "map/path" not in fields:
            continue
        value = dataset["map/path"][0]
        if not isinstance(value, (str, bytes, os.PathLike)):
            continue
        path = os.fsdecode(value)
        if not path.strip():
            continue
        pixel_size = None
        if "map/psize_A" in fields:
            try:
                value = float(dataset["map/psize_A"][0])
            except (TypeError, ValueError):
                value = math.nan
            if math.isfinite(value) and value > 0:
                pixel_size = value
        candidates[name] = MapSource(job.uid, name, path, pixel_size)
    if len(candidates) == 1:
        return next(iter(candidates.values()))
    if not candidates:
        selection = f"{job.uid}:{requested_group}" if requested_group else job.uid
        raise ValueError(f"{selection} has no populated volume output with a single map.")
    options = list(candidates)
    references = ", ".join(f"{job.uid}:{name}" for name in options)
    if not sys.stdin.isatty():
        raise ValueError(f"Choose a map output explicitly: {references}")
    print(f"Choose the map from {job.uid}:")
    for index, name in enumerate(options, 1):
        print(f"  {index}. {name}")
    answer = input("Number or output name: ").strip()
    if answer.isdigit() and 1 <= int(answer) <= len(options):
        answer = options[int(answer) - 1]
    if answer not in candidates:
        raise ValueError(f"Choose one of these map outputs: {references}")
    return candidates[answer]


def infer_symmetry(job):
    field = {
        "homo_abinit": "abinit_symmetry",
        "hetero_refine": "multirefine_symmetry",
        "class_3D": "class3D_symmetry",
    }.get(job.type)
    if job.type in {
        "homo_refine", "homo_refine_new", "nonuniform_refine", "nonuniform_refine_new",
        "new_local_refine", "local_refine", "homo_reconstruct",
    }:
        field = "refine_symmetry"
    params = job.params
    read = params.get if isinstance(params, Mapping) else lambda key: getattr(params, key, None)
    symmetry = read(field) if field else None
    if not isinstance(symmetry, str) or not symmetry.strip():
        raise ValueError(f"No point-group symmetry is recorded for {job.uid}. Supply --symmetry.")
    inactive_values = {"", "0", "false", "none", "off"}
    if any(
        str(read(setting)).strip().lower() not in inactive_values
        for setting in ("refine_break_symmetry", "refine_relax_symmetry")
    ):
        raise ValueError(
            f"{job.uid} used symmetry breaking or relaxation. Supply the map's point group with --symmetry."
        )
    return symmetry.strip().upper(), field


def mounted_project(project, override):
    remote = project.dir
    if callable(remote) and not isinstance(remote, (str, os.PathLike)):
        remote = remote()
    remote = PurePosixPath(remote)
    local = override.expanduser().resolve() if override else Path(remote)
    if override and not local.is_dir():
        raise ValueError(f"--project-dir is not a directory: {local}")
    return remote, local if local.is_dir() else None


def map_file(project, source, remote, local, staging):
    relative = PurePosixPath(source.path)
    if relative.is_absolute():
        try:
            relative = relative.relative_to(remote)
        except ValueError:
            if Path(relative).is_file():
                return Path(relative)
            raise ValueError(f"Map path {relative} lies outside the accessible project directory.") from None
    if ".." in relative.parts:
        raise ValueError(f"Invalid project-relative map path: {relative}")
    if local is not None and (local / relative).is_file():
        return local / relative
    message(f"Downloading {relative.name} through CryoSPARC.")
    target = staging / f"source-map{relative.suffix}"
    project.download_file(relative, target)
    return target


def write_views(path, directions, symmetry, sampling):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("index", "view_x", "view_y", "view_z", "polar_deg", "azimuth_deg", "symmetry", "sampling"))
        for index, (x, y, z) in enumerate(directions):
            polar = math.degrees(math.acos(min(1.0, max(-1.0, z))))
            azimuth = math.degrees(math.atan2(y, x)) % 360.0
            writer.writerow((index, f"{x:.12g}", f"{y:.12g}", f"{z:.12g}", f"{polar:.6f}",
                             f"{azimuth:.6f}", symmetry, sampling))


def generate_stack(source, expected_pixel_size, stack, table, directions, sampling, args, job=None):
    import mrcfile

    message(f"Reading {source.name}.", job)
    volume, pixel_size = load_map(source, expected_pixel_size)
    total = len(directions)
    lowpass_label = f"{args.lowpass:g} Å Gaussian" if args.lowpass else "disabled"
    message(f"Map {tuple(volume.shape)} at {pixel_size:g} Å/px. Low-pass {lowpass_label}.", job)
    if args.output_size is not None:
        message(f"Resampling the reference map to {args.output_size} px at the same field of view.", job)
        volume, pixel_size = resample_map(volume, pixel_size, args.output_size, args.workers)
    box = max(volume.shape)
    projector = FourierProjector(volume, pixel_size, lowpass_resolution=args.lowpass or None,
                                 box_size=box, workers=args.workers)
    del volume
    minimum, maximum, total_sum, squared_sum = math.inf, -math.inf, 0.0, 0.0
    with mrcfile.new_mmap(stack, shape=(total, box, box), mrc_mode=2) as mrc:
        mrc.set_image_stack()
        mrc.voxel_size = pixel_size
        progress = job.log(f"Projected 0/{total} views.", name="template_progress") if job else None
        updated = time.monotonic()
        for index, view in enumerate(directions):
            image = projector.project(view)
            if not np.isfinite(image).all() or image.min() == image.max():
                raise ValueError(f"Projection {index} is nonfinite or constant. Check the map and low-pass.")
            mrc.data[index] = image
            minimum = min(minimum, float(image.min()))
            maximum = max(maximum, float(image.max()))
            total_sum += np.sum(image, dtype=np.float64)
            squared_sum += np.einsum("ij,ij->", image, image, dtype=np.float64)
            now = time.monotonic()
            if now - updated >= 8 or index + 1 == total:
                line = f"Projected {index + 1}/{total} views."
                message(line)
                if job is not None:
                    if progress:
                        job.log(line, id=progress)
                    else:
                        job.log(line)
                updated = now
        mean = total_sum / mrc.data.size
        mrc.header.dmin = minimum
        mrc.header.dmax = maximum
        mrc.header.dmean = mean
        mrc.header.rms = math.sqrt(max(0.0, squared_sum / mrc.data.size - mean * mean))
    write_views(table, directions, args.symmetry, sampling)
    return box, pixel_size


def log_template_montages(job, stack, views, directory):
    import mrcfile
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    count = len(views)
    page_size = 30
    thumbnail = directory / "template_preview_001.png"
    with mrcfile.mmap(stack, mode="r") as mrc:
        images = mrc.data.reshape(count, *mrc.data.shape[-2:])
        for page, start in enumerate(range(0, count, page_size), 1):
            stop = min(start + page_size, count)
            panels = stop - start
            columns = min(6 if panels % 6 == 0 else 5, panels)
            rows = math.ceil(panels / columns)
            figure = Figure(figsize=(1.6 * columns, 1.65 * rows), facecolor="white")
            FigureCanvasAgg(figure)
            for panel, index in enumerate(range(start, stop), 1):
                ax = figure.add_subplot(rows, columns, panel)
                image = images[index]
                low, high = np.percentile(image, (2, 98))
                if low == high:
                    low, high = image.min(), image.max()
                ax.imshow(image, cmap="gray", vmin=low, vmax=high)
                polar = np.degrees(np.arccos(np.clip(views[index, 2], -1.0, 1.0)))
                ax.set_title(f"{index + 1} · {polar:.1f}°", fontsize=9)
                ax.axis("off")
            path = directory / f"template_preview_{page:03d}.png"
            figure.tight_layout(pad=0.4)
            figure.savefig(path, dpi=150)
            figure.clear()
            page_label = f"views {start + 1}–{stop}" if panels > 1 else f"view {stop}"
            caption = f"Template {page_label} of {count}. Polar angles are measured from map +Z."
            job.log_plot(path, text=caption, formats=["png"])
    return thumbnail


def template_output(output, path, count, box, pixel_size):
    fields = {
        "blob/path": np.full(count, path),
        "blob/idx": np.arange(count, dtype=np.uint32),
        "blob/shape": np.full((count, 2), box, dtype=np.uint32),
        "blob/psize_A": np.full(count, pixel_size, dtype=np.float32),
    }
    missing = set(fields).difference(output.fields())
    if missing:
        raise RuntimeError(f"CryoSPARC template schema is missing {', '.join(sorted(missing))}.")
    if "blob/sign" in output.fields():
        fields["blob/sign"] = np.ones(count, dtype=np.int32)
    if "blob/format" in output.fields():
        fields["blob/format"] = np.full(count, "mrc")
    for name, values in fields.items():
        output[name] = values


def run_local(args, views, sampling):
    source = args.map.expanduser().resolve(strict=True)
    output = args.output.expanduser().absolute()
    table = output.with_name(f"{output.stem}_views.tsv")
    for target in (output, table):
        if os.path.lexists(target):
            raise FileExistsError(f"Output already exists: {target}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".templates-", dir=output.parent) as directory:
        staging = Path(directory)
        staged_stack, staged_table = staging / output.name, staging / table.name
        generate_stack(source, None, staged_stack, staged_table, views, sampling, args)
        # Link completed files on the same filesystem without overwriting a
        # competing process's output.
        os.link(staged_stack, output)
        try:
            os.link(staged_table, table)
        except OSError:
            output.unlink()
            raise
    message(f"Saved {output} and {table}.")


def run_cryosparc(args):
    cs = connect(args.instance_info)
    project = cs.find_project(args.project)
    project.find_workspace(args.workspace)
    job_uid, group = args.source
    source_job = project.find_job(job_uid)
    source = select_map(source_job, group)
    message(f"Using {args.project}/{source.job_uid}:{source.group} as the reference map.")
    symmetry_origin = "command line override"
    if args.symmetry is None:
        args.symmetry, field = infer_symmetry(source_job)
        symmetry_origin = f"{source_job.uid} {field}"
        message(f"Inferred {args.symmetry} from {symmetry_origin}.")
    sampling, views = select_views(args)
    if args.dry_run:
        return
    if importlib.util.find_spec("matplotlib") is None:
        raise RuntimeError("Install matplotlib to publish the template images in the CryoSPARC job log.")
    remote, local = mounted_project(project, args.project_dir)
    job = project.create_external_job(
        args.workspace, title=args.title or f"Create Templates ({args.symmetry}, {len(views)} views)")
    message(f"Created {args.project}/{args.workspace}/{job.uid}.")
    job.add_input(type="volume", name="volume", min=1, max=1, slots=["map"])
    if not job.connect("volume", source.job_uid, source.group):
        raise RuntimeError("CryoSPARC could not connect the reference map to the External job.")
    output = job.add_output(type="template", name="templates", slots=["blob"], alloc=len(views))
    job_root = local / job.uid if local is not None else None
    mounted_job = job_root is not None and job_root.is_dir() and os.access(job_root, os.W_OK)
    with job.run(), TemporaryDirectory(prefix=".cs-templates-", dir=job_root if mounted_job else None) as directory:
        staging = Path(directory)
        stack = staging / "templates.mrcs"
        table = staging / "template_views.tsv"
        job.log(f"Reference map {args.project}/{source.job_uid}:{source.group}. "
                f"Sampling {len(views)} views with {args.symmetry} symmetry ({sampling}, from {symmetry_origin}).")
        source_path = map_file(project, source, remote, local, staging)
        box, pixel_size = generate_stack(
            source_path, source.pixel_size, stack, table, views, sampling, args, job)
        for staged in (stack, table):
            if mounted_job:
                target = job_root / staged.name
                os.link(staged, target)
            else:
                job.upload(staged.name, staged)
        template_output(output, f"{job.uid}/{stack.name}", len(views), box, pixel_size)
        thumbnail = log_template_montages(job, stack, views, staging)
        job.save_output("templates", output, image=thumbnail)
        job.log(f"Saved {stack.name} and {table.name}. Connect the templates output to Template Picker.")
    message(f"Ready for Template Picker: {args.project}/{job.uid}:templates")


def main(argv=None):
    args = parse_args(argv)
    if np is None or importlib.util.find_spec("scipy") is None:
        raise RuntimeError("Install NumPy and SciPy with python -m pip install numpy scipy.")
    if not args.dry_run and importlib.util.find_spec("mrcfile") is None:
        raise RuntimeError("Install mrcfile with python -m pip install mrcfile.")
    if args.map is not None:
        sampling, views = select_views(args)
        if args.dry_run:
            message(f"Reference map {args.map.expanduser().resolve(strict=True)}.")
        else:
            run_local(args, views, sampling)
    else:
        run_cryosparc(args)


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from None
