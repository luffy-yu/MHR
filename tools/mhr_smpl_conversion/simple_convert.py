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

    # Export animation to a custom FBX template (e.g., high fidelity rig):
    python simple_convert.py --smplx /path/to/animated.fbx --fbx-template /path/to/high_fidelity_rig.fbx -o ./output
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

# MHR to high_fidelity_rig joint name mapping
# MHR uses lowercase with underscores, high_fidelity_rig uses CamelCase
MHR_TO_HIGH_FIDELITY_MAPPING = {
    # Root/Hips
    "body_world": None,  # No equivalent in high_fidelity_rig
    "root": "Hips",  # MHR 'root' maps to 'Hips' in high_fidelity_rig

    # Left Leg
    "l_upleg": "LeftLegUpper",
    "l_lowleg": "LeftLegLower",
    "l_foot": "LeftFootAnkle",
    "l_ball": "LeftFootBall",
    "l_lowleg_twist1_proc": "LeftLegLowerTwist1_jnt",
    "l_lowleg_twist2_proc": "LeftLegLowerTwist2_jnt",
    "l_lowleg_twist3_proc": "LeftLegLowerTwist3_jnt",
    "l_upleg_twist1_proc": "LeftLegUpperTwist1_jnt",
    "l_upleg_twist2_proc": "LeftLegUpperTwist2_jnt",
    "l_upleg_twist3_proc": "LeftLegUpperTwist3_jnt",

    # Right Leg
    "r_upleg": "RightLegUpper",
    "r_lowleg": "RightLegLower",
    "r_foot": "RightFootAnkle",
    "r_ball": "RightFootBall",
    "r_lowleg_twist1_proc": "RightLegLowerTwist1_jnt",
    "r_lowleg_twist2_proc": "RightLegLowerTwist2_jnt",
    "r_lowleg_twist3_proc": "RightLegLowerTwist3_jnt",
    "r_upleg_twist1_proc": "RightLegUpperTwist1_jnt",
    "r_upleg_twist2_proc": "RightLegUpperTwist2_jnt",
    "r_upleg_twist3_proc": "RightLegUpperTwist3_jnt",

    # Spine
    "c_spine0": "SpineLower",
    "c_spine1": "SpineMiddle",
    "c_spine2": "SpineUpper",
    "c_spine3": "Chest",

    # Neck/Head
    "c_neck": "Neck",
    "c_head": "Head",
    "c_jaw": "Jaw",
    "c_tongue0": "Tongue",

    # Left Arm
    "l_clavicle": "LeftShoulder",
    "l_uparm": "LeftArmUpper",
    "l_lowarm": "LeftArmLower",
    "l_wrist": "LeftHandWrist",
    "l_lowarm_twist1_proc": "LeftArmLowerTwist1_jnt",
    "l_lowarm_twist2_proc": "LeftArmLowerTwist2_jnt",
    "l_lowarm_twist3_proc": "LeftArmLowerTwist3_jnt",
    "l_uparm_twist1_proc": "LeftArmUpperTwist1",
    "l_uparm_twist2_proc": "LeftArmUpperTwist2",
    "l_uparm_twist3_proc": "LeftArmUpperTwist3",

    # Right Arm
    "r_clavicle": "RightShoulder",
    "r_uparm": "RightArmUpper",
    "r_lowarm": "RightArmLower",
    "r_wrist": "RightHandWrist",
    "r_lowarm_twist1_proc": "RightArmLowerTwist1_jnt",
    "r_lowarm_twist2_proc": "RightArmLowerTwist2_jnt",
    "r_lowarm_twist3_proc": "RightArmLowerTwist3_jnt",
    "r_uparm_twist1_proc": "RightArmUpperTwist1",
    "r_uparm_twist2_proc": "RightArmUpperTwist2",
    "r_uparm_twist3_proc": "RightArmUpperTwist3",

    # Left Hand
    "l_thumb0": "LeftHandThumbTrapezium",
    "l_thumb1": "LeftHandThumbMeta",
    "l_thumb2": "LeftHandThumbProximal",
    "l_thumb3": "LeftHandThumbDistal",
    "l_index1": "LeftHandIndexProximal",
    "l_index2": "LeftHandIndexIntermediate",
    "l_index3": "LeftHandIndexDistal",
    "l_middle1": "LeftHandMiddleProximal",
    "l_middle2": "LeftHandMiddleIntermediate",
    "l_middle3": "LeftHandMiddleDistal",
    "l_ring1": "LeftHandRingProximal",
    "l_ring2": "LeftHandRingIntermediate",
    "l_ring3": "LeftHandRingDistal",
    "l_pinky0": "LeftHandPinkyMeta",
    "l_pinky1": "LeftHandPinkyProximal",
    "l_pinky2": "LeftHandPinkyIntermediate",
    "l_pinky3": "LeftHandPinkyDistal",

    # Right Hand
    "r_thumb0": "RightHandThumbTrapezium",
    "r_thumb1": "RightHandThumbMeta",
    "r_thumb2": "RightHandThumbProximal",
    "r_thumb3": "RightHandThumbDistal",
    "r_index1": "RightHandIndexProximal",
    "r_index2": "RightHandIndexIntermediate",
    "r_index3": "RightHandIndexDistal",
    "r_middle1": "RightHandMiddleProximal",
    "r_middle2": "RightHandMiddleIntermediate",
    "r_middle3": "RightHandMiddleDistal",
    "r_ring1": "RightHandRingProximal",
    "r_ring2": "RightHandRingIntermediate",
    "r_ring3": "RightHandRingDistal",
    "r_pinky0": "RightHandPinkyMeta",
    "r_pinky1": "RightHandPinkyProximal",
    "r_pinky2": "RightHandPinkyIntermediate",
    "r_pinky3": "RightHandPinkyDistal",

    # Eyes
    "l_eye": "LeftEye",
    "r_eye": "RightEye",
}

# MHR arm hierarchy: clavicle joints and their children (descendants)
# When we zero out clavicle Y rotation, we need to propagate that rotation to all descendants
MHR_ARM_HIERARCHY = {
    "l_clavicle": [
        "l_uparm", "l_lowarm", "l_wrist_twist", "l_wrist",
        "l_pinky0", "l_pinky1", "l_pinky2", "l_pinky3",
        "l_ring1", "l_ring2", "l_ring3",
        "l_middle1", "l_middle2", "l_middle3",
        "l_index1", "l_index2", "l_index3",
        "l_thumb0", "l_thumb1", "l_thumb2", "l_thumb3",
        "l_lowarm_twist1_proc", "l_lowarm_twist2_proc", "l_lowarm_twist3_proc", "l_lowarm_twist4_proc",
        "l_uparm_twist0_proc", "l_uparm_twist1_proc", "l_uparm_twist2_proc", "l_uparm_twist3_proc", "l_uparm_twist4_proc",
    ],
    "r_clavicle": [
        "r_uparm", "r_lowarm", "r_wrist_twist", "r_wrist",
        "r_pinky0", "r_pinky1", "r_pinky2", "r_pinky3",
        "r_ring1", "r_ring2", "r_ring3",
        "r_middle1", "r_middle2", "r_middle3",
        "r_index1", "r_index2", "r_index3",
        "r_thumb0", "r_thumb1", "r_thumb2", "r_thumb3",
        "r_lowarm_twist1_proc", "r_lowarm_twist2_proc", "r_lowarm_twist3_proc", "r_lowarm_twist4_proc",
        "r_uparm_twist0_proc", "r_uparm_twist1_proc", "r_uparm_twist2_proc", "r_uparm_twist3_proc", "r_uparm_twist4_proc",
    ],
}


def _get_joint_mapping(template_nodes: dict, mhr_joint_names: list) -> dict:
    """
    Create a mapping from MHR joint indices to template node names.

    Tries multiple strategies:
    1. Direct name match (MHR name == template name)
    2. High fidelity rig mapping (MHR name -> high_fidelity_rig name)

    Args:
        template_nodes: Dictionary of template FBX node names to nodes
        mhr_joint_names: List of MHR joint names

    Returns:
        Dictionary mapping MHR joint index to template node name
    """
    mapping = {}

    for idx, mhr_name in enumerate(mhr_joint_names):
        # Strategy 1: Direct match
        if mhr_name in template_nodes:
            mapping[idx] = mhr_name
            continue

        # Strategy 2: High fidelity rig mapping
        if mhr_name in MHR_TO_HIGH_FIDELITY_MAPPING:
            hf_name = MHR_TO_HIGH_FIDELITY_MAPPING[mhr_name]
            if hf_name is not None and hf_name in template_nodes:
                mapping[idx] = hf_name
                continue

    return mapping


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


def axis_angle_to_euler(axis_angle: np.ndarray) -> np.ndarray:
    """Convert axis-angle representation to Euler angles (degrees, XYZ order)."""
    original_shape = axis_angle.shape
    axis_angle_flat = axis_angle.reshape(-1, 3)
    r = Rotation.from_rotvec(axis_angle_flat)
    euler = r.as_euler('xyz', degrees=True)
    return euler.reshape(original_shape)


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


def _clearExistingAnimations(fbxScene):
    """Remove all existing animation stacks from the scene."""
    anim_stack_count = fbxScene.GetSrcObjectCount(fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId))
    for i in range(anim_stack_count - 1, -1, -1):
        anim_stack = fbxScene.GetSrcObject(fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId), i)
        if anim_stack:
            anim_stack.Destroy()


def _animateSingleChannel(animLayer, component, name, values, frameDuration):
    """Animate a single channel (X, Y, or Z) with keyframes."""
    ncomp = {"X": 0, "Y": 1, "Z": 2}.get(name, 0)
    time = fbx.FbxTime()
    curve = component.GetCurve(animLayer, name, True)
    curve.KeyModifyBegin()
    for nth in range(len(values)):
        time.SetSecondDouble(nth * frameDuration)
        keyIndex = curve.KeyAdd(time)[0]
        curve.KeySetValue(keyIndex, values[nth][ncomp])
        curve.KeySetInterpolation(keyIndex, fbx.FbxAnimCurveDef.EInterpolationType.eInterpolationLinear)
    curve.KeyModifyEnd()


def _animateTranslationKeyFrames(animLayer, node, translations, frameDuration):
    """Animate translation keyframes for a node."""
    translations = np.asarray(translations, dtype=np.float64)
    if len(translations.shape) == 1:
        translations = translations.reshape(1, -1)
    _animateSingleChannel(animLayer, node.LclTranslation, "X", translations, frameDuration)
    _animateSingleChannel(animLayer, node.LclTranslation, "Y", translations, frameDuration)
    _animateSingleChannel(animLayer, node.LclTranslation, "Z", translations, frameDuration)


def _animateRotationKeyFrames(animLayer, node, euler_angles, frameDuration):
    """Animate rotation keyframes for a node using euler angles."""
    euler_angles = np.asarray(euler_angles, dtype=np.float64)
    if len(euler_angles.shape) == 1:
        euler_angles = euler_angles.reshape(1, -1)
    _animateSingleChannel(animLayer, node.LclRotation, "X", euler_angles, frameDuration)
    _animateSingleChannel(animLayer, node.LclRotation, "Y", euler_angles, frameDuration)
    _animateSingleChannel(animLayer, node.LclRotation, "Z", euler_angles, frameDuration)


def quaternion_to_euler(quaternions: np.ndarray, degrees: bool = True) -> np.ndarray:
    """Convert quaternions to Euler angles."""
    original_shape = quaternions.shape[:-1]
    quat_flat = quaternions.reshape(-1, 4)
    r = Rotation.from_quat(quat_flat)  # scipy expects (x, y, z, w)
    euler = r.as_euler('xyz', degrees=degrees)
    return euler.reshape(*original_shape, 3)


def transform_rotation_delta_between_spaces(
    delta_quat: np.ndarray,
    source_pre_rotation: np.ndarray,
    target_pre_rotation: np.ndarray,
) -> np.ndarray:
    """
    Transform a rotation delta from source joint space to target joint space.

    When retargeting animation between skeletons with different bind poses (pre-rotations),
    the rotation delta needs to be transformed to account for the different local
    coordinate systems.

    The transformation is:
    delta_target = inv(R_target_pre) * R_source_pre * delta_source * inv(R_source_pre) * R_target_pre

    This effectively:
    1. Transforms delta from source local space to world space
    2. Then transforms from world space to target local space

    Args:
        delta_quat: (N, 4) rotation deltas in (x, y, z, w) format
        source_pre_rotation: (3,) source joint pre-rotation in degrees (XYZ euler)
        target_pre_rotation: (3,) target joint pre-rotation in degrees (XYZ euler)

    Returns:
        transformed_delta: (N, 4) rotation deltas in target space
    """
    num_frames = delta_quat.shape[0]
    transformed_delta = np.zeros_like(delta_quat)

    # Convert pre-rotations from euler to rotation objects
    r_source_pre = Rotation.from_euler('xyz', source_pre_rotation, degrees=True)
    r_target_pre = Rotation.from_euler('xyz', target_pre_rotation, degrees=True)

    # Compute the transformation: inv(target_pre) * source_pre
    r_transform = r_target_pre.inv() * r_source_pre
    r_transform_inv = r_transform.inv()

    for f in range(num_frames):
        r_delta = Rotation.from_quat(delta_quat[f])
        # Transform: transform * delta * inv(transform)
        r_transformed = r_transform * r_delta * r_transform_inv
        transformed_delta[f] = r_transformed.as_quat()

    return transformed_delta


def compute_rotation_deltas(animated_quats: np.ndarray, rest_quats: np.ndarray) -> np.ndarray:
    """
    Compute rotation deltas between animated quaternions and rest pose quaternions.

    Args:
        animated_quats: (N, J, 4) animated quaternions in (x, y, z, w) format
        rest_quats: (J, 4) rest pose quaternions in (x, y, z, w) format

    Returns:
        delta_quats: (N, J, 4) rotation deltas in (x, y, z, w) format

    The delta represents the rotation that transforms from rest pose to animated pose:
    q_animated = q_rest * q_delta (in local space)
    Therefore: q_delta = inverse(q_rest) * q_animated
    """
    num_frames, num_joints, _ = animated_quats.shape
    delta_quats = np.zeros_like(animated_quats)

    for j in range(num_joints):
        # Get rest rotation for this joint
        r_rest = Rotation.from_quat(rest_quats[j])
        r_rest_inv = r_rest.inv()

        for f in range(num_frames):
            # Get animated rotation for this joint at this frame
            r_anim = Rotation.from_quat(animated_quats[f, j])
            # Compute delta: q_delta = q_rest_inv * q_animated
            r_delta = r_rest_inv * r_anim
            delta_quats[f, j] = r_delta.as_quat()

    return delta_quats


def apply_rotation_delta_to_template(
    delta_quats: np.ndarray,
    template_euler: np.ndarray,
) -> np.ndarray:
    """
    Apply rotation deltas to template's initial euler angles.

    Args:
        delta_quats: (N, 4) rotation deltas in (x, y, z, w) format
        template_euler: (3,) template's initial euler angles in degrees

    Returns:
        final_euler: (N, 3) final euler angles in degrees
    """
    num_frames = delta_quats.shape[0]
    final_euler = np.zeros((num_frames, 3))

    # Convert template euler to rotation
    r_template = Rotation.from_euler('xyz', template_euler, degrees=True)

    for f in range(num_frames):
        # Get delta rotation
        r_delta = Rotation.from_quat(delta_quats[f])
        # Apply: final = template * delta
        r_final = r_template * r_delta
        final_euler[f] = r_final.as_euler('xyz', degrees=True)

    return final_euler


def export_mhr_to_fbx_template(
    mhr_parameters: dict,
    template_fbx_path: str,
    output_fbx_path: str,
    mhr_model,
    fps: float = 30.0,
    root_translations: np.ndarray = None,
    spine_upper_offset_cm: float = 0.0,
):
    """
    Export MHR animation parameters to an FBX file using a template rig.

    Args:
        mhr_parameters: Dictionary containing MHR parameters (lbs_model_params, identity_coeffs, face_expr_coeffs)
        template_fbx_path: Path to the FBX template file (e.g., high_fidelity_rig.fbx or lod1.fbx)
        output_fbx_path: Path to save the output FBX file
        mhr_model: MHR model instance for parameter transform
        fps: Frame rate for the animation
        root_translations: Optional (N, 3) array of root translations in meters (for root motion)
        spine_upper_offset_cm: Offset in cm to apply to SpineUpper bone (positive = up). Used to
            match the HF rig proportions when converting from SMPL-H to High Fidelity rig.
    """
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required to export animation to FBX files")

    import pymomentum.geometry as pym_geometry

    print(f"[FBX Export] Loading template: {template_fbx_path}")

    # Get MHR character and skeleton
    character = mhr_model.character
    skeleton = character.skeleton
    param_transform = character.parameter_transform

    # Get parameters
    lbs_model_params = mhr_parameters.get("lbs_model_params")
    if lbs_model_params is None:
        print("[FBX Export] Warning: No lbs_model_params found in MHR results")
        print("[FBX Export] Available keys:", list(mhr_parameters.keys()))
        return

    # Convert to numpy if tensor
    if hasattr(lbs_model_params, 'cpu'):
        lbs_model_params = lbs_model_params.detach().cpu().numpy()

    identity_coeffs = mhr_parameters.get("identity_coeffs")
    if identity_coeffs is not None and hasattr(identity_coeffs, 'cpu'):
        identity_coeffs = identity_coeffs.detach().cpu().numpy()

    face_expr_coeffs = mhr_parameters.get("face_expr_coeffs")
    if face_expr_coeffs is not None and hasattr(face_expr_coeffs, 'cpu'):
        face_expr_coeffs = face_expr_coeffs.detach().cpu().numpy()

    num_frames = lbs_model_params.shape[0]

    # Set default coefficients if not provided
    if identity_coeffs is None:
        identity_coeffs = np.zeros((num_frames, 45), dtype=np.float32)
    if face_expr_coeffs is None:
        face_expr_coeffs = np.zeros((num_frames, 72), dtype=np.float32)

    # Combine into full model parameters: lbs + identity + face_expr
    full_model_params = np.concatenate([
        lbs_model_params,
        identity_coeffs,
        face_expr_coeffs,
    ], axis=1)

    print(f"[FBX Export] Model params shape: {full_model_params.shape}")

    # Convert to joint parameters using pymomentum
    model_params_torch = torch.tensor(full_model_params, dtype=torch.float32)
    joint_params = param_transform.apply(model_params_torch)

    # Get local skeleton state (includes quaternion rotations)
    local_state = pym_geometry.joint_parameters_to_local_skeleton_state(character, joint_params)
    # local_state shape: (N, num_joints, 8) where 8 = tx,ty,tz,rx,ry,rz,rw,s

    # Also get the rest pose local state to compute deltas
    rest_model_params = np.zeros((1, full_model_params.shape[1]), dtype=np.float32)
    rest_model_params_torch = torch.tensor(rest_model_params, dtype=torch.float32)
    rest_joint_params = param_transform.apply(rest_model_params_torch)
    rest_local_state = pym_geometry.joint_parameters_to_local_skeleton_state(character, rest_joint_params)

    local_state_np = local_state.numpy()
    rest_local_state_np = rest_local_state.numpy()
    num_joints = local_state_np.shape[1]

    print(f"[FBX Export] Exporting {num_frames} frames, {num_joints} joints at {fps} fps")

    # Extract translations and quaternions
    translations = local_state_np[:, :, :3]  # (N, J, 3)
    rest_translations = rest_local_state_np[0, :, :3]  # (J, 3)
    quaternions = local_state_np[:, :, 3:7]  # (N, J, 4) - (rx, ry, rz, rw)
    rest_quaternions = rest_local_state_np[0, :, 3:7]  # (J, 4)

    # Compute rotation deltas from rest pose
    rotation_delta_quats = compute_rotation_deltas(quaternions, rest_quaternions)  # (N, J, 4)

    # Get joint names from skeleton
    joint_names = skeleton.joint_names

    # Debug: Print first few joint names and their rest translations
    print(f"[FBX Export] First 5 joint names: {joint_names[:5]}")
    print(f"[FBX Export] body_world (idx 0) rest translation (m): {rest_translations[0]}")
    print(f"[FBX Export] root (idx 1) rest translation (m): {rest_translations[1]}")
    print(f"[FBX Export] root (idx 1) frame 0 translation (m): {translations[0, 1]}")

    # Load and process FBX
    fbxManager = fbx.FbxManager.Create()
    ios = fbx.FbxIOSettings.Create(fbxManager, fbx.IOSROOT)
    fbxManager.SetIOSettings(ios)

    try:
        # Load the template
        fbxScene = _loadFbxScene(fbxManager, template_fbx_path)

        # Set time mode
        timeMode = fbx.FbxTime().ConvertFrameRateToTimeMode(fps)
        fbxScene.GetGlobalSettings().SetTimeMode(timeMode)

        rootNode = fbxScene.GetRootNode()
        all_nodes = _collectAllNodes(rootNode)

        print(f"[FBX Export] Found {len(all_nodes)} nodes in template")
        print(f"[FBX Export] Template node names: {list(all_nodes.keys())[:10]}...")

        # Auto-detect if this is a High Fidelity rig (has SpineUpper, SpineMiddle, Chest hierarchy)
        is_hf_rig = "SpineUpper" in all_nodes and "Chest" in all_nodes and "SpineMiddle" in all_nodes

        # Note: Analysis shows LOD1/MHR and HF rig have identical skeleton from Hips through Chest.
        # The only difference is the Chest->Neck distance:
        #   LOD1: c_spine3 -> c_neck = 10.34 cm
        #   HF:   Chest -> Neck = 13.18 cm
        #   Difference: 2.84 cm (HF neck is higher)
        # SpineUpper offset is NOT needed since skeletons match from Hips to Chest.

        if is_hf_rig:
            print(f"[FBX Export] Auto-detected High Fidelity rig")

        # Create joint mapping from MHR to template
        joint_mapping = _get_joint_mapping(all_nodes, joint_names)
        print(f"[FBX Export] Mapped {len(joint_mapping)} joints from MHR to template")

        # Debug: Print some mappings
        mapped_examples = list(joint_mapping.items())[:5]
        for idx, target_name in mapped_examples:
            print(f"[FBX Export] Mapping: {joint_names[idx]} (idx {idx}) -> {target_name}")

        # Get MHR pre-rotations for each joint (as euler angles in degrees)
        mhr_pre_rotations = {}
        for idx, joint_name in enumerate(joint_names):
            pre_rot_quat = skeleton.joints[idx].pre_rotation  # (x, y, z, w)
            pre_rot_euler = Rotation.from_quat(pre_rot_quat).as_euler('xyz', degrees=True)
            mhr_pre_rotations[idx] = pre_rot_euler

        # Get template pre-rotations for mapped joints
        template_pre_rotations = {}
        for idx, target_name in joint_mapping.items():
            node = all_nodes[target_name]
            pre_rot = node.PreRotation.Get()
            template_pre_rotations[idx] = np.array([pre_rot[0], pre_rot[1], pre_rot[2]])

        # Clear existing animations
        _clearExistingAnimations(fbxScene)

        # Create animation stack and layer
        frameDuration = 1.0 / fps
        anim_stack = fbx.FbxAnimStack.Create(fbxScene, "MHR_Animation")
        anim_layer = fbx.FbxAnimLayer.Create(fbxScene, "BaseLayer")
        anim_stack.AddMember(anim_layer)

        # Set the animation time span to match the actual duration
        time_start = fbx.FbxTime()
        time_end = fbx.FbxTime()
        time_start.SetSecondDouble(0.0)
        time_end.SetSecondDouble((num_frames - 1) * frameDuration)
        anim_stack.SetLocalTimeSpan(fbx.FbxTimeSpan(time_start, time_end))

        # Joints that should have their Y rotation zeroed to prevent neck distortion
        # The MHR clavicle joints have significant Y pre-rotation (~-57°) which causes
        # the "triangular neck" effect when animated. By zeroing the Y component of
        # their rotation deltas, we preserve the arm motion while fixing the neck.
        CLAVICLE_JOINTS = {"l_clavicle", "r_clavicle"}

        # Pre-compute clavicle Y rotations and propagate to children
        # We need to do this before processing joints so children have the propagated Y rotation
        clavicle_y_rotations = {}  # {clavicle_name: array of Y-only Rotation objects per frame}

        # Build a mapping of joint name to index for fast lookup
        joint_name_to_idx = {name: idx for idx, name in enumerate(joint_names)}

        # First pass: Extract Y rotations from clavicle joints
        for clavicle_name in CLAVICLE_JOINTS:
            if clavicle_name not in joint_name_to_idx:
                continue
            clavicle_idx = joint_name_to_idx[clavicle_name]
            clavicle_deltas = rotation_delta_quats[:, clavicle_idx].copy()

            # Extract Y-only rotation for each frame
            y_rotations = []
            for f in range(num_frames):
                r_delta = Rotation.from_quat(clavicle_deltas[f])
                euler = r_delta.as_euler('xyz', degrees=True)
                # Create Y-only rotation
                r_y_only = Rotation.from_euler('y', euler[1], degrees=True)
                y_rotations.append(r_y_only)
            clavicle_y_rotations[clavicle_name] = y_rotations
            print(f"[FBX Export] Extracted Y rotation from '{clavicle_name}' for propagation to children")

        # Apply animation to each joint using the mapping
        animated_joints = 0
        root_motion_applied = False

        for joint_idx, joint_name in enumerate(joint_names):
            # Use joint mapping to find the target node name
            if joint_idx not in joint_mapping:
                continue

            target_node_name = joint_mapping[joint_idx]
            node = all_nodes[target_node_name]

            # Get rotation deltas for this joint (make a copy so we don't modify the original)
            joint_rotation_deltas = rotation_delta_quats[:, joint_idx].copy()

            # FIX: Zero out Y component of rotation deltas for clavicle joints
            # This prevents the "triangular neck" effect caused by clavicle Y rotation
            if joint_name in CLAVICLE_JOINTS:
                # Convert quaternion deltas to euler, zero Y, convert back
                for f in range(num_frames):
                    r_delta = Rotation.from_quat(joint_rotation_deltas[f])
                    euler = r_delta.as_euler('xyz', degrees=True)
                    # Zero out Y component
                    euler[1] = 0.0
                    r_fixed = Rotation.from_euler('xyz', euler, degrees=True)
                    joint_rotation_deltas[f] = r_fixed.as_quat()
                print(f"[FBX Export] Applied clavicle Y-fix to '{joint_name}' -> '{target_node_name}'")

            # FIX: Propagate clavicle Y rotation to the FIRST child only (uparm)
            # The uparm needs the Y rotation to maintain the correct arm orientation.
            # Other descendants (lowarm, wrist, fingers) don't need adjustment since
            # they are in uparm's coordinate system which now has the Y rotation.
            FIRST_CHILDREN = {"l_uparm", "r_uparm"}
            for clavicle_name, children in MHR_ARM_HIERARCHY.items():
                if joint_name in FIRST_CHILDREN and joint_name in children and clavicle_name in clavicle_y_rotations:
                    y_rotations = clavicle_y_rotations[clavicle_name]
                    # Compose Y rotation with existing rotation delta: R_new = R_y * R_child
                    for f in range(num_frames):
                        r_child = Rotation.from_quat(joint_rotation_deltas[f])
                        r_new = y_rotations[f] * r_child
                        joint_rotation_deltas[f] = r_new.as_quat()
                    print(f"[FBX Export] Propagated clavicle Y rotation to '{joint_name}' -> '{target_node_name}'")

            # Only transform rotation deltas for the root joint (Hips) when pre-rotations differ
            # Child joints inherit the coordinate system, so their deltas work correctly without transformation
            if joint_name == "root" and joint_idx in template_pre_rotations:
                source_pre_rot = mhr_pre_rotations[joint_idx]
                target_pre_rot = template_pre_rotations[joint_idx]

                # Check if pre-rotations are significantly different
                pre_rot_diff = np.abs(source_pre_rot - target_pre_rot)
                if np.any(pre_rot_diff > 1.0):  # More than 1 degree difference
                    # Transform rotation deltas from MHR space to template space
                    joint_rotation_deltas = transform_rotation_delta_between_spaces(
                        joint_rotation_deltas,
                        source_pre_rot,
                        target_pre_rot,
                    )

            # Apply rotation animation
            # Use rotation deltas from rest pose, composed with template's initial rotation
            initial_rot = node.LclRotation.Get()
            initial_euler = np.array([initial_rot[0], initial_rot[1], initial_rot[2]])
            final_rotations = apply_rotation_delta_to_template(
                joint_rotation_deltas,
                initial_euler,
            )

            _animateRotationKeyFrames(
                animLayer=anim_layer,
                node=node,
                euler_angles=final_rotations,
                frameDuration=frameDuration,
            )

            # Apply root motion to body_world or root joint
            # For high_fidelity_rig, body_world doesn't exist, so apply to Hips (mapped from root)
            if joint_name in ("body_world", "root") and root_translations is not None and not root_motion_applied:
                # Convert from meters to centimeters for FBX
                root_trans_cm = root_translations * 100.0
                initial_trans = node.LclTranslation.Get()
                initial_offset = np.array([initial_trans[0], initial_trans[1], initial_trans[2]])
                final_translations = root_trans_cm + initial_offset

                _animateTranslationKeyFrames(
                    animLayer=anim_layer,
                    node=node,
                    translations=final_translations,
                    frameDuration=frameDuration,
                )
                root_motion_applied = True
                print(f"[FBX Export] Applied root motion to '{target_node_name}'")

            # Apply SpineUpper offset if manually specified
            # NOTE: Analysis shows LOD1/MHR and HF rig have identical skeleton from Hips to Chest,
            # so this offset is NOT auto-applied. Only use if manually specified via --spine-upper-offset.
            if target_node_name == "SpineUpper" and spine_upper_offset_cm != 0.0:
                initial_trans = node.LclTranslation.Get()
                # SpineUpper's Y-axis in the HF rig is the vertical direction
                # Add offset to all frames (static offset, same value each frame)
                static_translation = np.tile(
                    np.array([[initial_trans[0], initial_trans[1] + spine_upper_offset_cm, initial_trans[2]]]),
                    (num_frames, 1)
                )
                _animateTranslationKeyFrames(
                    animLayer=anim_layer,
                    node=node,
                    translations=static_translation,
                    frameDuration=frameDuration,
                )
                print(f"[FBX Export] Applied SpineUpper offset: +{spine_upper_offset_cm}cm Y")

            animated_joints += 1

        print(f"[FBX Export] Animated {animated_joints} joints")

        # Save the FBX file
        exporter = fbx.FbxExporter.Create(fbxManager, "")
        ios_out = fbxManager.GetIOSettings()
        ios_out.SetBoolProp(fbx.EXP_FBX_EMBEDDED, True)
        ios_out.SetBoolProp(fbx.EXP_FBX_MATERIAL, True)
        ios_out.SetBoolProp(fbx.EXP_FBX_TEXTURE, True)

        if not exporter.Initialize(output_fbx_path, -1, ios_out):
            raise Exception(f"Failed to initialize FBX exporter: {exporter.GetStatus().GetErrorString()}")

        exporter.Export(fbxScene)
        exporter.Destroy()

        print(f"[FBX Export] Saved to: {output_fbx_path}")

    finally:
        fbxManager.Destroy()


def get_smplx_params_from_npy(
    npy_path: str,
    smplx_model,
    device: torch.device,
) -> dict:
    """Load SMPLX parameters from .npy file.

    Expected NPY format: (num_frames, 165) where:
      - [0:3] = global_orient (root rotation)
      - [3:66] = body_pose (21 joints × 3 axis-angle)
      - [-90:-45] = left_hand_pose (15 joints × 3)
      - [-45:] = right_hand_pose (15 joints × 3)
    """
    smplx_full_poses = np.load(npy_path)
    num_frames = smplx_full_poses.shape[0]

    smplx_parameters = {
        "global_orient": smplx_full_poses[:, 0:3],  # Include root rotation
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
    fbx_template_path: str | None = None,
    root_translations: np.ndarray = None,
    spine_upper_offset_cm: float = 0.0,
):
    """
    Convert SMPL(X) meshes to MHR format with single identity.

    Args:
        smplx_paras: SMPLX parameters dictionary
        smplx_model: SMPLX model instance
        output_dir: Output directory for results
        device: PyTorch device
        fbx_template_path: Optional path to FBX template for output
        root_translations: Optional root motion translations (N, 3) in meters
        spine_upper_offset_cm: Offset in cm to apply to SpineUpper bone (for HF rig)
    """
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
    print("Loading default MHR model (LOD 1)...")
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

    # Save the PLY results
    print(f"Exporting {len(conversion_results.result_meshes)} MHR meshes...")
    for i, mesh in enumerate(conversion_results.result_meshes):
        mesh.vertices /= 100.0
        mesh.export(f"{output_dir}/{i:03d}_result_mhr.ply")

    # Export to FBX template if provided
    if fbx_template_path is not None:
        output_fbx_name = os.path.splitext(os.path.basename(fbx_template_path))[0]
        output_fbx_path = os.path.join(output_dir, f"{output_fbx_name}_animated.fbx")

        print(f"\n[FBX Template] Exporting animation to: {output_fbx_path}")
        if root_translations is not None:
            print(f"[FBX Template] Root motion: {root_translations.shape[0]} frames, range X=[{root_translations[:, 0].min():.2f}, {root_translations[:, 0].max():.2f}]m")
        if spine_upper_offset_cm != 0.0:
            print(f"[FBX Template] SpineUpper offset: +{spine_upper_offset_cm}cm")
        export_mhr_to_fbx_template(
            mhr_parameters=conversion_results.result_parameters,
            template_fbx_path=fbx_template_path,
            output_fbx_path=output_fbx_path,
            mhr_model=mhr_model,
            fps=30.0,
            root_translations=root_translations,
            spine_upper_offset_cm=spine_upper_offset_cm,
        )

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

  # Export animation to a custom FBX template (e.g., high fidelity rig):
  python simple_convert.py --smplx /path/to/animated.fbx --fbx-template /path/to/high_fidelity_rig.fbx -o ./output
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

    parser.add_argument(
        "--fbx-template",
        type=str,
        required=False,
        default=None,
        help="Path to FBX template file for output (e.g., high_fidelity_rig.fbx). "
             "The converted MHR animation will be exported to this rig format.",
    )

    parser.add_argument(
        "--spine-upper-offset",
        type=float,
        required=False,
        default=0.0,
        help="Offset in cm to apply to SpineUpper bone (positive = up). "
             "Used to match HF rig proportions. Typical value: 2.0 for HF rig.",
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

    # Extract root translations if available
    root_trans = None
    if "transl" in smplx_paras:
        root_trans = smplx_paras["transl"]
        if hasattr(root_trans, 'cpu'):
            root_trans = root_trans.detach().cpu().numpy()

    # Run conversion
    smplx_mesh2mhr_pytorch_single_identity(
        smplx_paras=smplx_paras,
        smplx_model=smplx_model,
        output_dir=args.output,
        device=device,
        fbx_template_path=args.fbx_template,
        root_translations=root_trans,
        spine_upper_offset_cm=args.spine_upper_offset,
    )


if __name__ == "__main__":
    main()
