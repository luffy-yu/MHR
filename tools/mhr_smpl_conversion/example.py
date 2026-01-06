# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
pixi run python example.py --smpl path/to/smpl/model.pkl --smplx path/to/smplx/model.pkl -o output_dir

Supports both SMPLX model files (.npz, .pkl) and FBX files with SMPLH animation:
  pixi run python example.py --smplx path/to/SMPLX_NEUTRAL.npz -o output_dir
  pixi run python example.py --smplx path/to/animated.fbx -o output_dir
"""


import argparse
import os

import numpy as np
import smplx
from scipy.spatial.transform import Rotation

import torch
import trimesh
from mhr.mhr import MHR
from conversion import Conversion

_INPUT_FILE = "./data/example_smplx_poses.npy"  # Directory to store input data
_SAM3D_BODY_OUTPUT_DIR = (
    "./data/sam3d_body_outputs"  # Directory to store SAM3D body output
)
_OUTPUT_DIR = "./tmp_results"  # Directory to store conversion results

# Default SMPLX model path (for FBX input)
_DEFAULT_SMPLX_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
    "assets", "SMPLX_NEUTRAL.npz"
)

# SMPL-H joint names (as used in wooden model FBX)
SMPLH_JOINT_NAMES = [
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2",
    "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck",
    "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder",
    "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist",
    # Left hand
    "L_Index1", "L_Index2", "L_Index3", "L_Middle1", "L_Middle2", "L_Middle3",
    "L_Pinky1", "L_Pinky2", "L_Pinky3", "L_Ring1", "L_Ring2", "L_Ring3",
    "L_Thumb1", "L_Thumb2", "L_Thumb3",
    # Right hand
    "R_Index1", "R_Index2", "R_Index3", "R_Middle1", "R_Middle2", "R_Middle3",
    "R_Pinky1", "R_Pinky2", "R_Pinky3", "R_Ring1", "R_Ring2", "R_Ring3",
    "R_Thumb1", "R_Thumb2", "R_Thumb3",
]

# T-pose correction for SMPLX model when using wooden FBX input
# The wooden FBX rest pose is near T-pose, but SMPLX rest pose is A-pose.
# These corrections convert wooden T-pose (zero rotation) to SMPLX T-pose.
# Calibrated to make arms horizontal (within 0.5 degrees).
# NOTE: Only shoulder corrections are applied. The wooden FBX animation may have
# different arm positions than expected - this is intentional as the animation
# data should be preserved as-is.
SMPLX_TPOSE_CORRECTION = {
    "L_Shoulder": np.array([0.0, 0.0, 0.268781]),   # 15.40° Z rotation
    "R_Shoulder": np.array([0.0, 0.0, -0.141372]), # -8.10° Z rotation
}


def _compose_axis_angle(rot1: np.ndarray, rot2: np.ndarray) -> np.ndarray:
    """Compose two axis-angle rotations: result = rot2 * rot1."""
    r1 = Rotation.from_rotvec(rot1)
    r2 = Rotation.from_rotvec(rot2)
    return (r2 * r1).as_rotvec()


def euler_to_axis_angle(euler_angles: np.ndarray) -> np.ndarray:
    """
    Convert Euler angles (degrees, XYZ order) to axis-angle representation.

    Args:
        euler_angles: (N, 3) or (N, J, 3) euler angles in degrees

    Returns:
        axis_angle: same shape, in radians
    """
    original_shape = euler_angles.shape
    euler_flat = euler_angles.reshape(-1, 3)
    r = Rotation.from_euler('xyz', euler_flat, degrees=True)
    axis_angle = r.as_rotvec()
    return axis_angle.reshape(original_shape)


# FBX SDK helpers
try:
    import fbx
    FBX_AVAILABLE = True
except ImportError:
    FBX_AVAILABLE = False


def _loadFbxScene(fbxManager, filepath):
    """Load an FBX file into a scene."""
    importer = fbx.FbxImporter.Create(fbxManager, "")
    if not importer.Initialize(filepath, -1, fbxManager.GetIOSettings()):
        raise Exception(
            f"Failed to initialize FBX importer for: {filepath}\n"
            f"Error: {importer.GetStatus().GetErrorString()}"
        )
    fbxScene = fbx.FbxScene.Create(fbxManager, "")
    importer.Import(fbxScene)
    importer.Destroy()
    return fbxScene


def _collectAllNodes(node, nodes_dict=None):
    """Recursively collect all nodes in the scene hierarchy."""
    if nodes_dict is None:
        nodes_dict = {}
    nodes_dict[node.GetName()] = node
    for i in range(node.GetChildCount()):
        _collectAllNodes(node.GetChild(i), nodes_dict)
    return nodes_dict


def _getAnimCurveKeyframes(curve, time_start, time_end, frame_count) -> np.ndarray:
    """Extract keyframe values from an animation curve."""
    values = np.zeros(frame_count)
    if curve is None:
        return values

    time = fbx.FbxTime()
    for i in range(frame_count):
        t = time_start + (time_end - time_start) * i / max(frame_count - 1, 1)
        time.SetSecondDouble(t)
        result = curve.Evaluate(time)
        if isinstance(result, (tuple, list)):
            values[i] = float(result[0])
        else:
            values[i] = float(result)

    return values


def extract_smplx_params_from_fbx(
    fbx_path: str,
    fps: float = 30.0,
    device: torch.device = None,
    apply_tpose_correction: bool = True,
) -> dict:
    """
    Extract SMPL-H animation from FBX and convert to SMPLX parameters.

    If the FBX has no animation, extracts the static pose as a single frame.

    Args:
        fbx_path: Path to the FBX file
        fps: Frame rate for sampling
        device: PyTorch device
        apply_tpose_correction: Whether to apply T-pose correction for shoulder joints.
            Set to True when using A-pose SMPLX model (like SMPLX_NEUTRAL.npz).
            Set to False when using T-pose SMPLX model (like SMPLX_NEUTRAL_TPOSE.npz).

    Returns:
        dict: SMPLX parameters (global_orient, body_pose, left_hand_pose, etc.)
    """
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required to extract animation from FBX files")

    if device is None:
        device = torch.device("cpu")

    fbxManager = fbx.FbxManager.Create()
    ios = fbx.FbxIOSettings.Create(fbxManager, fbx.IOSROOT)
    fbxManager.SetIOSettings(ios)

    try:
        fbxScene = _loadFbxScene(fbxManager, fbx_path)
        rootNode = fbxScene.GetRootNode()
        all_nodes = _collectAllNodes(rootNode)

        print(f"[FBX] Found {len(all_nodes)} nodes in source")

        # Get animation info
        anim_stack_count = fbxScene.GetSrcObjectCount(
            fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId)
        )

        has_animation = False
        animLayer = None
        frame_count = 1
        time_start = 0.0
        time_end = 0.0

        if anim_stack_count > 0:
            animStack = fbxScene.GetSrcObject(
                fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId), 0
            )
            anim_layer_count = animStack.GetMemberCount(
                fbx.FbxCriteria.ObjectType(fbx.FbxAnimLayer.ClassId)
            )
            if anim_layer_count > 0:
                animLayer = animStack.GetMember(
                    fbx.FbxCriteria.ObjectType(fbx.FbxAnimLayer.ClassId), 0
                )

            timeSpan = animStack.GetLocalTimeSpan()
            time_start = timeSpan.GetStart().GetSecondDouble()
            time_end = timeSpan.GetStop().GetSecondDouble()
            duration = time_end - time_start

            # Check if there's actual animation data by looking for curves
            if animLayer is not None and duration > 0:
                for joint_name in SMPLH_JOINT_NAMES:
                    if joint_name in all_nodes:
                        node = all_nodes[joint_name]
                        for channel in ["X", "Y", "Z"]:
                            curve = node.LclRotation.GetCurve(animLayer, channel)
                            if curve and curve.KeyGetCount() > 0:
                                has_animation = True
                                break
                    if has_animation:
                        break

            if has_animation:
                frame_count = max(1, int(duration * fps) + 1)
                print(f"[FBX] Animation: {duration:.2f}s, {frame_count} frames at {fps} fps")
            else:
                print(f"[FBX] No animation data found, extracting static pose (1 frame)")
        else:
            print(f"[FBX] No animation stacks found, extracting static pose (1 frame)")

        # Extract rotations for each joint
        all_rotations = {}
        root_translations = None

        for joint_name in SMPLH_JOINT_NAMES:
            if joint_name not in all_nodes:
                continue

            node = all_nodes[joint_name]
            rotations = np.zeros((frame_count, 3))
            translations = np.zeros((frame_count, 3))

            if has_animation and animLayer is not None:
                # Get rotation curves from animation
                for i, channel in enumerate(["X", "Y", "Z"]):
                    curve = node.LclRotation.GetCurve(animLayer, channel)
                    if curve:
                        rotations[:, i] = _getAnimCurveKeyframes(
                            curve, time_start, time_end, frame_count
                        )

                # Get translation for root
                if joint_name == "Pelvis":
                    for i, channel in enumerate(["X", "Y", "Z"]):
                        curve = node.LclTranslation.GetCurve(animLayer, channel)
                        if curve:
                            translations[:, i] = _getAnimCurveKeyframes(
                                curve, time_start, time_end, frame_count
                            )
                    # Convert from cm to meters and make relative to first frame
                    root_translations = (translations - translations[0]) / 100.0
            else:
                # Extract static pose from LclRotation property
                rot = node.LclRotation.Get()
                rotations[0] = [rot[0], rot[1], rot[2]]

                if joint_name == "Pelvis":
                    trans = node.LclTranslation.Get()
                    translations[0] = [trans[0], trans[1], trans[2]]
                    # For static pose, no translation offset
                    root_translations = np.zeros((frame_count, 3))

            all_rotations[joint_name] = rotations

        # Convert euler angles to axis-angle for SMPLX
        body_pose = np.zeros((frame_count, 63))  # 21 body joints
        left_hand_pose = np.zeros((frame_count, 45))  # 15 left hand joints
        right_hand_pose = np.zeros((frame_count, 45))  # 15 right hand joints
        global_orient = np.zeros((frame_count, 3))

        # Body joints mapping (indices 1-21 in SMPL-H, excluding Pelvis at 0)
        body_joint_names = SMPLH_JOINT_NAMES[1:22]  # L_Hip to R_Wrist
        for i, joint_name in enumerate(body_joint_names):
            if joint_name in all_rotations:
                euler = all_rotations[joint_name]
                axis_angle = euler_to_axis_angle(euler)

                # Apply T-pose correction for shoulder joints
                # This converts from wooden FBX rest pose (near T-pose) to SMPLX rest pose (A-pose)
                # Only apply when using A-pose SMPLX model AND when there's no animation
                # For animated FBX, we preserve the original rotations to maintain the animation
                if apply_tpose_correction and not has_animation and joint_name in SMPLX_TPOSE_CORRECTION:
                    correction = SMPLX_TPOSE_CORRECTION[joint_name]
                    for f in range(frame_count):
                        axis_angle[f] = _compose_axis_angle(axis_angle[f], correction)

                body_pose[:, i*3:(i+1)*3] = axis_angle

        # Global orientation (Pelvis)
        if "Pelvis" in all_rotations:
            global_orient = euler_to_axis_angle(all_rotations["Pelvis"])

        # Left hand joints (indices 22-36)
        left_hand_names = SMPLH_JOINT_NAMES[22:37]
        for i, joint_name in enumerate(left_hand_names):
            if joint_name in all_rotations:
                euler = all_rotations[joint_name]
                axis_angle = euler_to_axis_angle(euler)
                left_hand_pose[:, i*3:(i+1)*3] = axis_angle

        # Right hand joints (indices 37-51)
        right_hand_names = SMPLH_JOINT_NAMES[37:52]
        for i, joint_name in enumerate(right_hand_names):
            if joint_name in all_rotations:
                euler = all_rotations[joint_name]
                axis_angle = euler_to_axis_angle(euler)
                right_hand_pose[:, i*3:(i+1)*3] = axis_angle

        # Create SMPLX parameters dict
        smplx_params = {
            "global_orient": torch.from_numpy(global_orient).float().to(device),
            "body_pose": torch.from_numpy(body_pose).float().to(device),
            "left_hand_pose": torch.from_numpy(left_hand_pose).float().to(device),
            "right_hand_pose": torch.from_numpy(right_hand_pose).float().to(device),
            "betas": torch.zeros(frame_count, 10).float().to(device),
            "expression": torch.zeros(frame_count, 10).float().to(device),
        }

        if root_translations is not None:
            smplx_params["transl"] = torch.from_numpy(root_translations).float().to(device)

        return smplx_params

    finally:
        fbxManager.Destroy()


class DEMO:
    def __init__(self):
        self.smpl_model = None
        self.smplx_model = None
        self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._device = torch.device("cpu")

    def run_examples(
        self,
        input_smplx_pose_file: str,
        output_dir: str,
        smpl_model_file: str | None,
        smplx_model_file: str | None,
        smplx_model_for_fbx: str | None = None,
    ):
        """
        Run conversion examples.

        Args:
            input_smplx_pose_file: Path to .npy file with SMPLX poses (used when smplx_model_file is .npz/.pkl)
            output_dir: Output directory
            smpl_model_file: Path to SMPL model file
            smplx_model_file: Path to SMPLX model file (.npz, .pkl) OR animated FBX file
            smplx_model_for_fbx: Path to SMPLX model file when smplx_model_file is an FBX
        """
        # Check if smplx_model_file is an FBX file
        is_fbx_input = smplx_model_file is not None and smplx_model_file.lower().endswith('.fbx')

        if smpl_model_file is not None and not is_fbx_input:
            # Unfortunately, SMPL model .pkl file may come with Chumpy, which is not compatible with
            # latest Python versions. Although the latest official SMPL model in .npz format is chumpy
            # free, the default smplx package does not support .npz file as SMPL model file.
            # So please provide either a chumpy-free SMPL model .pkl file or the official .npz file,
            # from which, a chumpy-free SMPL model .pkl file can be created.
            try:
                self.smpl_model = smplx.SMPL(
                    model_path=smpl_model_file,
                )
            except:
                print(
                    "If the provided SMPL model file is a .pkl file, please make sure it is chumpy free."
                )
                if smpl_model_file.endswith(".npz"):
                    converted_smpl_model_file = smpl_model_file.replace(
                        ".npz", "_generate_from_npz.pkl"
                    )
                    if not os.path.exists(converted_smpl_model_file):
                        smpl_model_data = dict(np.load(smpl_model_file))
                        import pickle

                        with open(converted_smpl_model_file, "wb") as f:
                            pickle.dump(smpl_model_data, f)
                    self.smpl_model = smplx.SMPL(
                        model_path=converted_smpl_model_file,
                    )

        if is_fbx_input:
            # Handle FBX input - extract animation and use default SMPLX model
            print(f"\n[FBX Mode] Processing FBX file: {smplx_model_file}")

            # Determine SMPLX model path
            actual_smplx_model = smplx_model_for_fbx or _DEFAULT_SMPLX_MODEL
            if not os.path.exists(actual_smplx_model):
                raise FileNotFoundError(
                    f"SMPLX model file not found: {actual_smplx_model}\n"
                    "For FBX input, you need to provide an SMPLX model file using --smplx-model argument,\n"
                    "or place SMPLX_NEUTRAL.npz in the assets directory."
                )

            print(f"[FBX Mode] Using SMPLX model: {actual_smplx_model}")

            # Detect if we're using a T-pose model (by checking filename)
            # T-pose models have "TPOSE" in the filename and don't need shoulder correction
            is_tpose_model = "TPOSE" in os.path.basename(actual_smplx_model).upper()
            apply_correction = not is_tpose_model

            if is_tpose_model:
                print("[FBX Mode] T-pose model detected, skipping shoulder correction")
            else:
                print("[FBX Mode] A-pose model detected, applying shoulder correction")

            # Load SMPLX model
            self.smplx_model = smplx.SMPLX(
                model_path=actual_smplx_model,
                gender="neutral",
                use_pca=False,
                flat_hand_mean=True,
            ).to(self._device)

            # Extract parameters from FBX
            smplx_paras = extract_smplx_params_from_fbx(
                smplx_model_file,
                fps=30.0,
                device=self._device,
                apply_tpose_correction=apply_correction,
            )
            smpl_paras = None

        elif smplx_model_file is not None:
            self.smplx_model = smplx.SMPLX(
                model_path=smplx_model_file,
                gender="neutral",
                use_pca=False,
                flat_hand_mean=True,
            ).to(self._device)
            smpl_paras, smplx_paras = self._get_parameter_data(input_smplx_pose_file)
        else:
            smpl_paras, smplx_paras = self._get_parameter_data(input_smplx_pose_file)

        os.makedirs(output_dir, exist_ok=True)

        # Example 1: Convert the SMPL parameters to MHR with PyMomentum and multiple identities
        if self.smpl_model is not None:
            print(
                "\nConverting SMPL parameters to MHR with PyMomentum and multiple identities."
            )
            example_output_dir = output_dir + "/smpl_para2mhr_pymomentum"
            os.makedirs(example_output_dir, exist_ok=True)
            mhr_vertices = (
                self.example_smpl_parameters_to_mhr_with_pymomentum_multiple_identity(
                    smpl_paras, example_output_dir
                )
            )

        # Example 2: Convert the SMPLX meshes to MHR with PyTorch and single identity
        if self.smplx_model is not None:
            print("\nConverting SMPLX meshes to MHR with PyTorch and single identity.")
            example_output_dir = output_dir + "/smplx_mesh2mhr_pytorch_single_identity"
            os.makedirs(example_output_dir, exist_ok=True)
            mhr_parameters = (
                self.example_smplx_meshes_to_mhr_with_pytorch_single_identity(
                    smplx_paras, example_output_dir
                )
            )

        # Example 3: Convert the MHR parameters to SMPLX with a single identity
        if self.smplx_model is not None:
            print("\nConverting MHR parameters to PyTorch with a single identity.")
            example_output_dir = output_dir + "/mhr_para2smplx_pytorch_single_identity"
            os.makedirs(example_output_dir, exist_ok=True)
            self.example_mhr_parameters_to_smplx_pytorch_single_identity(
                mhr_parameters, example_output_dir
            )

        # Example 4: Convert the SAM3D output to SMPLX
        if self.smplx_model is not None:
            print("\nConverting SAM3D output to SMPLX.")
            example_output_dir = output_dir + "/sam3d_output_to_smplx"
            os.makedirs(example_output_dir, exist_ok=True)
            self.example_sam3d_output_to_smplx(example_output_dir)

    def example_sam3d_output_to_smplx(self, output_dir: str):
        """Convert SAM3D output to SMPLX."""
        mhr_model = MHR.from_files(lod=1, device=self._device)

        # Load the SAM3D outputs
        subject_files = [
            f for f in os.listdir(_SAM3D_BODY_OUTPUT_DIR) if f.endswith(".npz")
        ]
        sam3d_outputs = []

        for subject_file in subject_files:
            subject_data = np.load(os.path.join(_SAM3D_BODY_OUTPUT_DIR, subject_file))
            sam3d_outputs.append(subject_data)
            mesh = trimesh.Trimesh(
                subject_data["pred_vertices"] + subject_data["pred_cam_t"][None, ...],
                mhr_model.character.mesh.faces,
                process=False,
            )
            mesh.export(f"{output_dir}/{subject_file[:-4]}_sam3d.ply")

        # ***** Core conversion code *****
        converter = Conversion(
            mhr_model=mhr_model, smpl_model=self.smplx_model, method="pytorch"
        )

        conversion_results = converter.convert_sam3d_output_to_smpl(
            sam3d_outputs=sam3d_outputs,
            return_smpl_meshes=True,
            return_smpl_parameters=False,
            return_smpl_vertices=False,
            return_fitting_errors=True,
        )

        print("Conversion errors:")
        print(conversion_results.result_errors)

        # Save the results
        print(f"Exporting the results to {output_dir}...")
        for i, mesh in enumerate(conversion_results.result_meshes):
            mesh.export(f"{output_dir}/{subject_files[i][:-4]}_result_smplx.ply")

    def example_smpl_parameters_to_mhr_with_pymomentum_multiple_identity(
        self, smpl_paras: dict[str, torch.Tensor], output_dir: str
    ):
        """Convert SMPL parameters to MHR."""
        # Compute the SMPLX meshes with multiple identities and export them.
        num_frames = smpl_paras["body_pose"].shape[0]
        for i in range(num_frames):
            smplx_vertices = (
                self.smpl_model(
                    global_orient=smpl_paras["global_orient"][i : i + 1],
                    body_pose=smpl_paras["body_pose"][i : i + 1],
                    betas=smpl_paras["betas"][i : i + 1],
                )
                .vertices.detach()
                .cpu()
                .numpy()[0]
            )
            smplx_mesh = trimesh.Trimesh(
                smplx_vertices, self.smpl_model.faces, process=False
            )
            smplx_mesh.export(f"{output_dir}/{i:03d}_smpl.ply")

        # ***** Core conversion code *****
        mhr_model = MHR.from_files(lod=1, device=self._device)
        converter = Conversion(
            mhr_model=mhr_model, smpl_model=self.smpl_model, method="pymomentum"
        )
        conversion_results = converter.convert_smpl2mhr(
            smpl_vertices=None,
            smpl_parameters=smpl_paras,
            single_identity=False,
            return_mhr_meshes=True,
            return_mhr_vertices=True,
            return_mhr_parameters=False,
            return_fitting_errors=True,
        )
        # ********************************

        print("Conversion errors:")
        print(conversion_results.result_errors)

        # Save the results
        for i, mesh in enumerate(conversion_results.result_meshes):
            mesh.vertices /= 100.0
            mesh.export(f"{output_dir}/{i:03d}_result_mhr.ply")

        return conversion_results.result_vertices

    def example_smplx_meshes_to_mhr_with_pytorch_single_identity(
        self, smplx_paras: dict, output_dir: str
    ):
        """Convert SMPL(X) meshes to MHR format."""
        # Compute the SMPLX meshes with single identity and export them.
        input_smpl_vertices = []
        for i in range(smplx_paras["body_pose"].shape[0]):
            smplx_vertices = self.smplx_model(
                global_orient=smplx_paras["global_orient"][i : i + 1],
                body_pose=smplx_paras["body_pose"][i : i + 1],
                betas=smplx_paras["betas"][0:1],
                expression=smplx_paras["expression"][i : i + 1],
                left_hand_pose=smplx_paras["left_hand_pose"][i : i + 1],
                right_hand_pose=smplx_paras["right_hand_pose"][i : i + 1],
            ).vertices.detach()
            input_smpl_vertices.append(smplx_vertices)
            smplx_mesh = trimesh.Trimesh(
                smplx_vertices.cpu().numpy()[0], self.smplx_model.faces, process=False
            )
            smplx_mesh.export(f"{output_dir}/{i:03d}_smplx.ply")
        input_smpl_vertices = torch.stack(input_smpl_vertices, dim=0)

        # ***** Core conversion code *****
        mhr_model = MHR.from_files(lod=1, device=self._device)
        converter = Conversion(
            mhr_model=mhr_model, smpl_model=self.smplx_model, method="pytorch"
        )
        conversion_results = converter.convert_smpl2mhr(
            smpl_vertices=input_smpl_vertices,
            smpl_parameters=None,
            single_identity=True,
            return_mhr_meshes=True,
            return_mhr_vertices=False,
            return_mhr_parameters=True,
            return_fitting_errors=True,
        )
        # ********************************

        print("Conversion errors:")
        print(conversion_results.result_errors)

        # Save the results
        for i, mesh in enumerate(conversion_results.result_meshes):
            mesh.vertices /= 100.0
            mesh.export(f"{output_dir}/{i:03d}_result_mhr.ply")

        return conversion_results.result_parameters

    def example_mhr_parameters_to_smplx_pytorch_single_identity(
        self, mhr_parameters: dict, output_dir: str
    ):
        """Convert MHR parameters to PyTorch."""
        mhr_model = MHR.from_files(lod=1, device=self._device)
        converter = Conversion(
            mhr_model=mhr_model, smpl_model=self.smplx_model, method="pytorch"
        )

        # Compute MHR meshes and export them.
        mhr_meshes, _ = converter._mhr_para2mesh(mhr_parameters, return_mesh=True)
        for i, mesh in enumerate(mhr_meshes):
            mesh.vertices /= 100.0
            mesh.export(f"{output_dir}/{i:03d}_mhr.ply")

        conversion_results = converter.convert_mhr2smpl(
            mhr_vertices=None,
            mhr_parameters=mhr_parameters,
            single_identity=True,
            return_smpl_meshes=True,
            return_smpl_parameters=False,
            return_smpl_vertices=False,
            return_fitting_errors=True,
        )

        print("Conversion errors:")
        print(conversion_results.result_errors)

        # Save the results
        for i, mesh in enumerate(conversion_results.result_meshes):
            mesh.export(f"{output_dir}/{i:03d}_result_smplx.ply")

    def _get_parameter_data(self, input_smplx_poses_file: str):
        """Get SMPL(X) data for examples."""
        # Load the SMPL(X) parameters
        smplx_full_poses = np.load(input_smplx_poses_file)
        num_frames = smplx_full_poses.shape[0]

        smplx_parameters, smpl_parameters = None, None
        # Generate the SMPL(X) parameters by adding random betas and expression coefficients.
        if self.smplx_model is not None:
            smplx_parameters = {
                "global_orient": np.zeros((num_frames, 3)),
                "body_pose": smplx_full_poses[:, 3:66],
                "left_hand_pose": smplx_full_poses[:, -90:-45],
                "right_hand_pose": smplx_full_poses[:, -45:],
                "betas": np.random.randn(1, self.smplx_model.num_betas).repeat(
                    num_frames, axis=0
                ),
                "expression": np.random.randn(
                    1, self.smplx_model.num_expression_coeffs
                ).repeat(num_frames, axis=0),
            }
            for k, v in smplx_parameters.items():
                smplx_parameters[k] = (
                    torch.from_numpy(v).to(torch.float32).to(self._device)
                )

        if self.smpl_model is not None:
            smpl_parameters = {
                "global_orient": np.zeros((num_frames, 3)),
                "body_pose": np.concatenate(
                    [smplx_full_poses[:, 3:66], np.zeros_like(smplx_full_poses[:, :6])],
                    axis=-1,
                ),
                "betas": np.random.randn(num_frames, 10),
            }
            for k, v in smpl_parameters.items():
                smpl_parameters[k] = (
                    torch.from_numpy(v).to(torch.float32).to(self._device)
                )

        return smpl_parameters, smplx_parameters


def _parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert SMPL(X) parameters/meshes into MHR format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using SMPLX model file (.npz or .pkl):
  python example.py --smplx /path/to/SMPLX_NEUTRAL.npz -o ./output

  # Using animated FBX file (requires SMPLX model for conversion):
  python example.py --smplx /path/to/animated.fbx -o ./output

  # Using animated FBX file with explicit SMPLX model:
  python example.py --smplx /path/to/animated.fbx --smplx-model /path/to/SMPLX_NEUTRAL.npz -o ./output
""",
    )

    parser.add_argument(
        "--smpl",
        type=str,
        required=False,
        default="./data/SMPL_NEUTRAL.pkl",
        help="Path to the SMPL model file. If not specified, SMPL related conversion will be skipped.",
    )

    parser.add_argument(
        "--smplx",
        type=str,
        required=False,
        default="./data/SMPLX_NEUTRAL.npz",
        help="Path to the SMPL-X model file (.npz, .pkl) OR animated FBX file with SMPLH skeleton.",
    )

    parser.add_argument(
        "--smplx-model",
        type=str,
        required=False,
        default=None,
        help="Path to SMPLX model file when --smplx is an FBX file. If not provided, uses default from assets.",
    )

    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=False,
        default=_INPUT_FILE,
        help="Path to the input .npy file containing SMPLX pose parameters.",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=str,
        required=False,
        default=_OUTPUT_DIR,
        help="Path to the output directory where results will be saved.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_arguments()
    demo = DEMO()
    demo.run_examples(
        args.input,
        args.output,
        args.smpl,
        args.smplx,
        smplx_model_for_fbx=args.smplx_model,
    )
