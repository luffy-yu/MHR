"""
Simple SMPLX to MHR conversion script.

Supports both SMPLX model files (.npz, .pkl) and FBX files with SMPLH animation.

Usage:
    # Using SMPLX model file (requires input pose file):
    python simple_convert.py --smplx /path/to/SMPLX_NEUTRAL.npz -i /path/to/poses.npy -o ./output

    # Using animated FBX file:
    python simple_convert.py --smplx /path/to/animated.fbx -o ./output

    # Using animated FBX file with explicit SMPLX model:
    python simple_convert.py --smplx /path/to/animated.fbx --smplx-model /path/to/SMPLX_NEUTRAL.npz -o ./output
"""

import argparse
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import torch
import trimesh
import smplx
from mhr.mhr import MHR

sys.path.append(os.path.dirname(__file__))
from conversion import Conversion

# Default paths
_DEFAULT_SMPLX_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
    "assets", "SMPLX_NEUTRAL.npz"
)
_DEFAULT_INPUT_FILE = "./data/example_smplx_poses.npy"
_DEFAULT_OUTPUT_DIR = "./output"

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


def euler_to_axis_angle(euler_angles: np.ndarray) -> np.ndarray:
    """Convert Euler angles (degrees, XYZ order) to axis-angle representation."""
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
) -> dict:
    """Extract SMPL-H animation from FBX and convert to SMPLX parameters."""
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
        if anim_stack_count == 0:
            raise ValueError("No animation stacks found in FBX file")

        animStack = fbxScene.GetSrcObject(
            fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId), 0
        )
        animLayer = animStack.GetMember(
            fbx.FbxCriteria.ObjectType(fbx.FbxAnimLayer.ClassId), 0
        )

        timeSpan = animStack.GetLocalTimeSpan()
        time_start = timeSpan.GetStart().GetSecondDouble()
        time_end = timeSpan.GetStop().GetSecondDouble()
        duration = time_end - time_start
        frame_count = max(1, int(duration * fps) + 1)

        print(f"[FBX] Animation: {duration:.2f}s, {frame_count} frames at {fps} fps")

        # Extract rotations for each joint
        all_rotations = {}
        root_translations = None

        for joint_name in SMPLH_JOINT_NAMES:
            if joint_name not in all_nodes:
                continue

            node = all_nodes[joint_name]
            rotations = np.zeros((frame_count, 3))
            translations = np.zeros((frame_count, 3))

            # Get rotation curves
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

            all_rotations[joint_name] = rotations

        # Convert euler angles to axis-angle for SMPLX
        body_pose = np.zeros((frame_count, 63))  # 21 body joints
        left_hand_pose = np.zeros((frame_count, 45))  # 15 left hand joints
        right_hand_pose = np.zeros((frame_count, 45))  # 15 right hand joints
        global_orient = np.zeros((frame_count, 3))

        # Body joints mapping (indices 1-21 in SMPL-H, excluding Pelvis at 0)
        body_joint_names = SMPLH_JOINT_NAMES[1:22]
        for i, joint_name in enumerate(body_joint_names):
            if joint_name in all_rotations:
                euler = all_rotations[joint_name]
                axis_angle = euler_to_axis_angle(euler)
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


def get_smplx_params_from_npy(
    npy_path: str,
    smplx_model,
    device: torch.device,
) -> dict:
    """Load SMPLX parameters from .npy file."""
    smplx_full_poses = np.load(npy_path)
    num_frames = smplx_full_poses.shape[0]

    smplx_parameters = {
        "global_orient": np.zeros((num_frames, 3)),
        "body_pose": smplx_full_poses[:, 3:66],
        "left_hand_pose": smplx_full_poses[:, -90:-45],
        "right_hand_pose": smplx_full_poses[:, -45:],
        "betas": np.random.randn(1, smplx_model.num_betas).repeat(num_frames, axis=0),
        "expression": np.random.randn(1, smplx_model.num_expression_coeffs).repeat(num_frames, axis=0),
    }

    for k, v in smplx_parameters.items():
        smplx_parameters[k] = torch.from_numpy(v).to(torch.float32).to(device)

    return smplx_parameters


def smplx_mesh2mhr_pytorch_single_identity(
    smplx_paras: dict,
    smplx_model,
    output_dir: str,
    device: torch.device,
):
    """Convert SMPL(X) meshes to MHR format with single identity."""
    os.makedirs(output_dir, exist_ok=True)

    # Compute the SMPLX meshes with single identity and export them
    input_smpl_vertices = []
    num_frames = smplx_paras["body_pose"].shape[0]

    print(f"Processing {num_frames} frames...")

    for i in range(num_frames):
        smplx_vertices = smplx_model(
            global_orient=smplx_paras["global_orient"][i : i + 1],
            body_pose=smplx_paras["body_pose"][i : i + 1],
            betas=smplx_paras["betas"][0:1],
            expression=smplx_paras["expression"][i : i + 1],
            left_hand_pose=smplx_paras["left_hand_pose"][i : i + 1],
            right_hand_pose=smplx_paras["right_hand_pose"][i : i + 1],
        ).vertices.detach()
        input_smpl_vertices.append(smplx_vertices)
        smplx_mesh = trimesh.Trimesh(
            smplx_vertices.cpu().numpy()[0], smplx_model.faces, process=False
        )
        smplx_mesh.export(f"{output_dir}/{i:03d}_smplx.ply")

    input_smpl_vertices = torch.stack(input_smpl_vertices, dim=0)

    # Core conversion code
    print("Loading MHR model...")
    mhr_model = MHR.from_files(lod=1, device=device)

    print("Creating converter...")
    converter = Conversion(
        mhr_model=mhr_model, smpl_model=smplx_model, method="pytorch"
    )

    print("Converting SMPLX to MHR...")
    conversion_results = converter.convert_smpl2mhr(
        smpl_vertices=input_smpl_vertices,
        smpl_parameters=None,
        single_identity=True,
        return_mhr_meshes=True,
        return_mhr_vertices=False,
        return_mhr_parameters=True,
        return_fitting_errors=True,
    )

    print("Conversion errors:")
    print(conversion_results.result_errors)

    # Save the results
    print(f"Exporting {len(conversion_results.result_meshes)} MHR meshes...")
    for i, mesh in enumerate(conversion_results.result_meshes):
        mesh.vertices /= 100.0
        mesh.export(f"{output_dir}/{i:03d}_result_mhr.ply")

    print(f"Output saved to: {output_dir}")
    return conversion_results.result_parameters


def main():
    parser = argparse.ArgumentParser(
        description="Convert SMPLX meshes to MHR format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using animated FBX file:
  python simple_convert.py --smplx /path/to/animated.fbx -o ./output

  # Using animated FBX file with explicit SMPLX model:
  python simple_convert.py --smplx /path/to/animated.fbx --smplx-model /path/to/SMPLX_NEUTRAL.npz -o ./output

  # Using SMPLX model file with pose input:
  python simple_convert.py --smplx /path/to/SMPLX_NEUTRAL.npz -i /path/to/poses.npy -o ./output
""",
    )

    parser.add_argument(
        "--smplx",
        type=str,
        required=True,
        help="Path to SMPLX model file (.npz, .pkl) OR animated FBX file with SMPLH skeleton.",
    )

    parser.add_argument(
        "--smplx-model",
        type=str,
        required=False,
        default=None,
        help="Path to SMPLX model file when --smplx is an FBX file. If not provided, uses default from assets.",
    )

    parser.add_argument(
        "-i", "--input",
        type=str,
        required=False,
        default=_DEFAULT_INPUT_FILE,
        help="Path to input .npy file with SMPLX poses (required when --smplx is a model file).",
    )

    parser.add_argument(
        "-o", "--output",
        type=str,
        required=False,
        default=_DEFAULT_OUTPUT_DIR,
        help="Output directory for results.",
    )

    args = parser.parse_args()

    # Device setup
    device = torch.device("cuda:0" if torch.cuda.is_available() else torch.device("cpu"))
    print(f"Using device: {device}")

    # Check if input is FBX
    is_fbx_input = args.smplx.lower().endswith('.fbx')

    if is_fbx_input:
        print(f"\n[FBX Mode] Processing FBX file: {args.smplx}")

        # Determine SMPLX model path
        actual_smplx_model = args.smplx_model or _DEFAULT_SMPLX_MODEL
        if not os.path.exists(actual_smplx_model):
            raise FileNotFoundError(
                f"SMPLX model file not found: {actual_smplx_model}\n"
                "For FBX input, provide an SMPLX model file using --smplx-model argument,\n"
                "or place SMPLX_NEUTRAL.npz in the assets directory."
            )

        print(f"[FBX Mode] Using SMPLX model: {actual_smplx_model}")

        # Load SMPLX model
        smplx_model = smplx.SMPLX(
            model_path=actual_smplx_model,
            gender="neutral",
            use_pca=False,
            flat_hand_mean=True,
        ).to(device)

        # Extract parameters from FBX
        smplx_paras = extract_smplx_params_from_fbx(
            args.smplx,
            fps=30.0,
            device=device,
        )

    else:
        print(f"\n[Model Mode] Using SMPLX model file: {args.smplx}")

        if not os.path.exists(args.smplx):
            raise FileNotFoundError(f"SMPLX model file not found: {args.smplx}")

        if not os.path.exists(args.input):
            raise FileNotFoundError(
                f"Input pose file not found: {args.input}\n"
                "When using SMPLX model file, you need to provide an input pose file with -i argument."
            )

        # Load SMPLX model
        smplx_model = smplx.SMPLX(
            model_path=args.smplx,
            gender="neutral",
            use_pca=False,
            flat_hand_mean=True,
        ).to(device)

        # Load parameters from npy
        smplx_paras = get_smplx_params_from_npy(args.input, smplx_model, device)

    # Run conversion
    smplx_mesh2mhr_pytorch_single_identity(
        smplx_paras=smplx_paras,
        smplx_model=smplx_model,
        output_dir=args.output,
        device=device,
    )


if __name__ == "__main__":
    main()
