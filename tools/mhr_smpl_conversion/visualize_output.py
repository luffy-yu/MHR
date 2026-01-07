"""
Visualization script for MHR-SMPL conversion output.

This script visualizes PLY mesh files from the mhr_smpl_conversion/output directory
using ScenePic for interactive 3D visualization.

Usage:
    python visualize_output.py [--output_dir PATH] [--save_html PATH]
"""

import argparse
import os
from pathlib import Path
from typing import Union

import numpy as np
import scenepic as sp
import trimesh

# Custom type definition for mesh colors
MeshMonoColors = Union[
    np.ndarray,  # 3-element array for uniform color
]
MeshPervertexColors = Union[
    np.ndarray,  # (N, 3) array for per-vertex colors
]


class ScenepicVisualization:
    """
    A simplified wrapper around ScenePic for visualizing 3D meshes.
    Based on the MHR visualization notebook.
    """

    def __init__(self) -> None:
        self.scene: sp.Scene = sp.Scene()
        self.meshes: list[list[trimesh.Trimesh]] = []
        self.mesh_names: list[str] = []
        self.mesh_colors: list = []
        self.mesh_opacity: list[float] = []
        self.num_meshes_per_frame: int = 0

        # Default colors
        self._WHITE = np.array([1.0, 1.0, 1.0])
        self._LIGHT_GRAY = np.array([0.7, 0.7, 0.7])
        self._DARK_GRAY = np.array([0.3, 0.3, 0.3])

        # Default camera (aspect ratio matches 800x600 canvas = 4/3)
        self.camera = sp.Camera(
            center=np.array([0.0, 1.0, 3.0], dtype=np.float32),
            look_at=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            fov_y_degrees=30.0,
            aspect_ratio=800.0 / 600.0,  # Match canvas dimensions
            far_crop_distance=20.0,
            near_crop_distance=0.01,
        )

        # Default shading
        self.shading = sp.Shading(
            bg_color=self._WHITE,
            ambient_light_color=self._LIGHT_GRAY,
            directional_light_color=self._DARK_GRAY,
            directional_light_dir=np.array([2, 1, 2]),
        )

    def add_meshes(
        self,
        meshes: list[list[trimesh.Trimesh]],
        mesh_names: list[str] | None = None,
        mesh_colors: list | None = None,
        mesh_opacity: list[float] | None = None,
    ) -> None:
        """Add meshes to the visualization."""
        self.meshes = meshes
        self.num_meshes_per_frame = len(meshes[0]) if meshes else 0

        self.mesh_names = (
            mesh_names
            if mesh_names is not None
            else [f"mesh_{i}" for i in range(self.num_meshes_per_frame)]
        )

        self.mesh_opacity = (
            mesh_opacity
            if mesh_opacity is not None
            else [1.0] * self.num_meshes_per_frame
        )

        # Use provided colors or generate rainbow colors
        if mesh_colors is not None:
            self.mesh_colors = mesh_colors
        else:
            import matplotlib.pyplot as plt
            color_indices = np.linspace(0, 0.85, self.num_meshes_per_frame)
            rainbow_cmap = plt.cm.rainbow_r
            self.mesh_colors = [rainbow_cmap(idx)[:3] for idx in color_indices]

    def _build_scene(self) -> None:
        """Build the ScenePic scene from added assets."""
        num_frames = len(self.meshes) if self.meshes else 1

        # Create canvas and main layer
        canvas = self.scene.create_canvas_3d(width=800, height=600)
        canvas.shading = self.shading
        canvas.camera = self.camera

        for frame_idx in range(num_frames):
            frame = canvas.create_frame()

            # Add meshes for this frame
            if self.meshes:
                for mesh_idx, mesh in enumerate(self.meshes[frame_idx]):
                    sp_mesh = self.scene.create_mesh(
                        layer_id=self.mesh_names[mesh_idx],
                        shared_color=sp.Color(*self.mesh_colors[mesh_idx][:3]),
                    )
                    # Use add_mesh_without_normals with raw arrays
                    vertices = np.array(mesh.vertices, dtype=np.float32)
                    triangles = np.array(mesh.faces, dtype=np.uint32)
                    sp_mesh.add_mesh_without_normals(vertices, triangles)
                    frame.add_mesh(sp_mesh)

    def show(self) -> None:
        """Display the visualization in a Jupyter notebook or browser."""
        self._build_scene()
        try:
            from IPython.display import display, HTML
            # Save to temp file and display
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.html', delete=False) as f:
                self.scene.save_as_html(f.name, title="MHR Visualization")
                with open(f.name, 'r') as rf:
                    display(HTML(rf.read()))
        except ImportError:
            # Not in notebook, save to temp file and open
            import tempfile
            import webbrowser
            with tempfile.NamedTemporaryFile(suffix='.html', delete=False) as f:
                self.scene.save_as_html(f.name, title="MHR Visualization")
                webbrowser.open(f'file://{f.name}')

    def save_to_html(self, filepath: str) -> None:
        """Save the visualization to an HTML file."""
        self._build_scene()
        self.scene.save_as_html(filepath, title="MHR Visualization")
        print(f"Saved visualization to {filepath}")


def load_ply_meshes(directory: str) -> dict[str, list[trimesh.Trimesh]]:
    """
    Load PLY meshes from a directory.

    Returns a dictionary mapping base names to lists of meshes (for animations).
    """
    meshes = {}
    ply_files = sorted(Path(directory).glob("*.ply"))

    for ply_file in ply_files:
        mesh = trimesh.load(str(ply_file), process=False)
        name = ply_file.stem
        meshes[name] = mesh

    return meshes


def visualize_conversion_output(output_dir: str, save_html: str | None = None) -> None:
    """
    Visualize all PLY files from the conversion output directory.

    Args:
        output_dir: Path to the output directory containing subdirectories with PLY files
        save_html: Optional path to save the HTML visualization
    """
    output_path = Path(output_dir)

    if not output_path.exists():
        print(f"Output directory not found: {output_dir}")
        return

    # Find all subdirectories with PLY files
    subdirs = [d for d in output_path.iterdir() if d.is_dir()]

    # If no subdirectories, check if the directory itself contains PLY files
    if not subdirs:
        ply_files = list(output_path.glob("*.ply"))
        if ply_files:
            print(f"No subdirectories found, but found {len(ply_files)} PLY files in {output_dir}")
            subdirs = [output_path]
        else:
            print(f"No subdirectories or PLY files found in {output_dir}")
            return

    print(f"Found {len(subdirs)} output directories:")
    for subdir in subdirs:
        print(f"  - {subdir.name}")

    # Visualize each subdirectory
    for subdir in subdirs:
        print(f"\nVisualizing: {subdir.name}")
        meshes = load_ply_meshes(str(subdir))

        if not meshes:
            print(f"  No PLY files found in {subdir.name}")
            continue

        print(f"  Found {len(meshes)} meshes")

        # Group meshes by frame index for animation
        # Expected naming: XXX_type.ply (e.g., 000_mhr.ply, 000_result_smplx.ply)
        frames_dict: dict[str, dict[str, trimesh.Trimesh]] = {}

        for name, mesh in meshes.items():
            # Try to extract frame index from name
            parts = name.split('_')
            if parts[0].isdigit():
                frame_idx = parts[0]
                mesh_type = '_'.join(parts[1:])
            else:
                # For names like img_subj00_result_smplx
                frame_idx = '_'.join(parts[:-1]) if 'result' in parts or 'sam3d' in parts else name
                mesh_type = parts[-1] if 'result' in name or 'sam3d' in name else 'mesh'
                if 'result' in name:
                    idx = name.find('result')
                    frame_idx = name[:idx-1]
                    mesh_type = name[idx:]
                elif 'sam3d' in name:
                    idx = name.find('sam3d')
                    frame_idx = name[:idx-1]
                    mesh_type = name[idx:]

            if frame_idx not in frames_dict:
                frames_dict[frame_idx] = {}
            frames_dict[frame_idx][mesh_type] = mesh

        # Get all unique mesh types
        all_types = set()
        for frame_meshes in frames_dict.values():
            all_types.update(frame_meshes.keys())
        all_types = sorted(all_types)

        # Build mesh list for visualization (frames x mesh_types)
        frame_indices = sorted(frames_dict.keys())
        visualization_meshes = []

        for frame_idx in frame_indices:
            frame_list = []
            for mesh_type in all_types:
                if mesh_type in frames_dict[frame_idx]:
                    frame_list.append(frames_dict[frame_idx][mesh_type])
            visualization_meshes.append(frame_list)

        # Create visualization
        viz = ScenepicVisualization()

        # Define colors for different mesh types
        color_map = {
            'mhr': np.array([0.2, 0.5, 0.8]),  # Blue for MHR
            'result_mhr': np.array([0.2, 0.5, 0.8]),  # Blue for result MHR
            'smplx': np.array([0.8, 0.3, 0.3]),  # Red for SMPLX
            'result_smplx': np.array([0.8, 0.3, 0.3]),  # Red for result SMPLX
            'sam3d': np.array([0.3, 0.8, 0.3]),  # Green for SAM3D
        }

        mesh_colors = [color_map.get(t, np.array([0.5, 0.5, 0.5])) for t in all_types]

        viz.add_meshes(
            meshes=visualization_meshes,
            mesh_names=list(all_types),
            mesh_colors=mesh_colors,
            mesh_opacity=[0.8] * len(all_types),
        )

        # Save or show
        if save_html:
            html_path = Path(save_html).parent / f"{Path(save_html).stem}_{subdir.name}.html"
            viz.save_to_html(str(html_path))
        else:
            html_path = subdir / "visualization.html"
            viz.save_to_html(str(html_path))


def main():
    parser = argparse.ArgumentParser(
        description="Visualize MHR-SMPL conversion output"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "output"),
        help="Path to the output directory",
    )
    parser.add_argument(
        "--save_html",
        type=str,
        default=None,
        help="Path to save HTML visualization (optional)",
    )

    args = parser.parse_args()
    visualize_conversion_output(args.output_dir, args.save_html)


if __name__ == "__main__":
    main()
