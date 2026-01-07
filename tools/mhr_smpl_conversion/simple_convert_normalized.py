"""
Simple SMPLX to MHR conversion script with first-frame normalization.

This script fixes the "triangle effect" around the neck when converting animated FBX files.
The issue occurs because the input FBX may not start from a T-pose, so the rotations
contain both the rest-pose offset AND the animation. This script normalizes by:
1. Extracting rotations from the input FBX
2. Computing deltas relative to frame 0 (treating frame 0 as the reference pose)
3. Feeding the NORMALIZED rotations through SMPLX → MHR pipeline
4. MHR handles the proper retargeting to the output FBX template

Usage:
    python simple_convert_normalized.py --smplx /path/to/animated.fbx --fbx-template /path/to/high_fidelity_rig.fbx -o ./output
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

# Import from original simple_convert
from simple_convert import (
    _DEFAULT_SMPLX_MODEL,
    _DEFAULT_OUTPUT_DIR,
    MHR_TO_HIGH_FIDELITY_MAPPING,
    SMPLH_JOINT_NAMES,
    FBX_AVAILABLE,
    _loadFbxScene,
    _collectAllNodes,
    _getAnimCurveKeyframes,
    _clearExistingAnimations,
    _animateSingleChannel,
    _animateTranslationKeyFrames,
    _animateRotationKeyFrames,
    euler_to_axis_angle,
    axis_angle_to_euler,
    quaternion_to_euler,
    _get_joint_mapping,
    compute_rotation_deltas,
    apply_rotation_delta_to_template,
    export_mhr_to_fbx_template,
    smplx_mesh2mhr_pytorch_single_identity,
)

if FBX_AVAILABLE:
    import fbx


def extract_animation_from_fbx(
    fbx_path: str,
    fps: float = 30.0,
) -> dict:
    """
    Extract animation data from FBX file.

    Returns rotations as euler angles (degrees) for each joint at each frame,
    plus root translations, and frame 0 rotations for denormalization.
    """
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required")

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

        # Extract rotations for each joint (as euler angles in degrees)
        all_rotations = {}  # joint_name -> (frame_count, 3) euler angles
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

        # Store frame 0 rotations for denormalization later
        frame0_rotations = {
            joint_name: rotations[0].copy()
            for joint_name, rotations in all_rotations.items()
        }

        return {
            "rotations": all_rotations,  # euler angles in degrees
            "root_translations": root_translations,
            "frame_count": frame_count,
            "fps": fps,
            "frame0_rotations": frame0_rotations,  # for denormalization
        }

    finally:
        fbxManager.Destroy()


def compute_rotation_deltas_from_frame0(rotations_euler: dict, skip_joints: set = None) -> dict:
    """
    Compute rotation deltas relative to frame 0.

    For each joint, compute: delta[f] = inv(rotation[0]) * rotation[f]
    This gives us the change from frame 0 to frame f.

    Args:
        rotations_euler: dict of joint_name -> (N, 3) euler angles in degrees
        skip_joints: set of joint names to skip normalization (keep original rotations)

    Returns:
        dict of joint_name -> (N, 3) delta euler angles in degrees (or original for skipped joints)
    """
    if skip_joints is None:
        skip_joints = set()

    deltas = {}

    for joint_name, euler_angles in rotations_euler.items():
        num_frames = euler_angles.shape[0]

        # Skip normalization for certain joints - keep original rotations
        if joint_name in skip_joints:
            deltas[joint_name] = euler_angles.copy()
            print(f"[Normalize] {joint_name}: SKIPPED (keeping original rotations)")
            continue

        delta_euler = np.zeros_like(euler_angles)

        # Get frame 0 rotation
        r_frame0 = Rotation.from_euler('xyz', euler_angles[0], degrees=True)
        r_frame0_inv = r_frame0.inv()

        for f in range(num_frames):
            r_frame = Rotation.from_euler('xyz', euler_angles[f], degrees=True)
            # Delta = inv(frame0) * frame_f
            r_delta = r_frame0_inv * r_frame
            delta_euler[f] = r_delta.as_euler('xyz', degrees=True)

        deltas[joint_name] = delta_euler

        # Debug: print frame 0 and delta for neck
        if joint_name == "Neck":
            print(f"[Normalize] {joint_name} frame 0 original: {euler_angles[0]}")
            print(f"[Normalize] {joint_name} frame 0 delta (should be ~0): {delta_euler[0]}")
            print(f"[Normalize] {joint_name} frame 50 original: {euler_angles[min(50, num_frames-1)]}")
            print(f"[Normalize] {joint_name} frame 50 delta: {delta_euler[min(50, num_frames-1)]}")

    return deltas


# Define the joint hierarchy for arms (shoulder -> elbow -> wrist -> fingers)
ARM_HIERARCHY = {
    "L_Shoulder": ["L_Elbow", "L_Wrist",
                   "L_Index1", "L_Index2", "L_Index3",
                   "L_Middle1", "L_Middle2", "L_Middle3",
                   "L_Pinky1", "L_Pinky2", "L_Pinky3",
                   "L_Ring1", "L_Ring2", "L_Ring3",
                   "L_Thumb1", "L_Thumb2", "L_Thumb3"],
    "R_Shoulder": ["R_Elbow", "R_Wrist",
                   "R_Index1", "R_Index2", "R_Index3",
                   "R_Middle1", "R_Middle2", "R_Middle3",
                   "R_Pinky1", "R_Pinky2", "R_Pinky3",
                   "R_Ring1", "R_Ring2", "R_Ring3",
                   "R_Thumb1", "R_Thumb2", "R_Thumb3"],
}


def preprocess_shoulder_y_rotation(rotations_euler: dict) -> dict:
    """
    First pass: Pre-process shoulder Y rotations by baking them into children.

    This fixes the "triangular neck" issue caused by shoulder Y rotation.
    The approach:
    1. Extract the Y component of shoulder rotation
    2. Zero out the shoulder Y rotation (keep only X, Z)
    3. Propagate the Y rotation to all descendant joints (elbow, wrist, fingers)

    This maintains the visual appearance of the arm while removing the problematic
    shoulder Y rotation that causes the neck distortion.

    Args:
        rotations_euler: dict of joint_name -> (N, 3) euler angles in degrees

    Returns:
        dict of joint_name -> (N, 3) euler angles with shoulder Y baked into children
    """
    result = {}

    # Copy all rotations first
    for joint_name, euler_angles in rotations_euler.items():
        result[joint_name] = euler_angles.copy()

    num_frames = next(iter(rotations_euler.values())).shape[0]

    # Process each shoulder
    for shoulder_name, children in ARM_HIERARCHY.items():
        if shoulder_name not in rotations_euler:
            continue

        shoulder_euler = rotations_euler[shoulder_name]

        print(f"\n[Shoulder Y Fix] Processing {shoulder_name}...")
        print(f"  Original frame 0: {shoulder_euler[0]}")
        print(f"  Original frame 50: {shoulder_euler[min(50, num_frames-1)]}")

        # For each frame, extract Y rotation and propagate to children
        new_shoulder_euler = np.zeros_like(shoulder_euler)

        for f in range(num_frames):
            # Decompose into XZ and Y components
            # We want to isolate the Y rotation
            euler_xyz = shoulder_euler[f]

            # Extract Y rotation (rotation around Y axis only)
            r_y_only = Rotation.from_euler('y', euler_xyz[1], degrees=True)

            # Create XZ rotation (zeroing Y)
            r_xz_only = Rotation.from_euler('xyz', [euler_xyz[0], 0.0, euler_xyz[2]], degrees=True)

            # Store the XZ-only rotation for shoulder
            new_shoulder_euler[f] = r_xz_only.as_euler('xyz', degrees=True)

            # Propagate Y rotation to all children
            for child_name in children:
                if child_name not in result:
                    continue

                # Get child's current rotation
                child_euler = result[child_name][f]
                r_child = Rotation.from_euler('xyz', child_euler, degrees=True)

                # Compose: r_y_only * r_child (apply Y rotation before child's local rotation)
                # This is equivalent to rotating the child's local coordinate system
                r_new_child = r_y_only * r_child

                # Store the new child rotation
                result[child_name][f] = r_new_child.as_euler('xyz', degrees=True)

        # Update shoulder with XZ-only rotation
        result[shoulder_name] = new_shoulder_euler

        print(f"  New frame 0 (XZ only): {new_shoulder_euler[0]}")
        print(f"  New frame 50 (XZ only): {new_shoulder_euler[min(50, num_frames-1)]}")

        # Show propagated rotation for elbow
        elbow_name = children[0]  # First child is elbow
        if elbow_name in result:
            print(f"  {elbow_name} original frame 0: {rotations_euler.get(elbow_name, np.zeros((1,3)))[0]}")
            print(f"  {elbow_name} new frame 0: {result[elbow_name][0]}")

    return result


def insert_tpose_frame0(rotations_euler: dict, root_translations: np.ndarray = None) -> tuple:
    """
    Insert a T-pose frame at the beginning (all rotations = 0).

    This allows standard normalization to work correctly when the original
    frame 0 is not a T-pose.

    Args:
        rotations_euler: dict of joint_name -> (N, 3) euler angles in degrees
        root_translations: (N, 3) root translations, or None

    Returns:
        (new_rotations, new_translations, original_frame0_rotations)
        - new_rotations: dict with T-pose inserted at frame 0
        - new_translations: translations with zero-motion at frame 0 (or None)
        - original_frame0_rotations: dict of original frame 0 rotations (for reference)
    """
    original_frame0 = {}
    new_rotations = {}

    for joint_name, euler_angles in rotations_euler.items():
        original_frame0[joint_name] = euler_angles[0].copy()

        # Insert T-pose (identity rotation = all zeros) at frame 0
        tpose_frame = np.zeros((1, 3))
        new_rotations[joint_name] = np.vstack([tpose_frame, euler_angles])

    # Handle translations
    new_translations = None
    if root_translations is not None:
        # Insert zero translation at frame 0 (T-pose position)
        zero_trans = np.zeros((1, 3))
        new_translations = np.vstack([zero_trans, root_translations])

    print(f"[T-pose Insert] Inserted T-pose at frame 0. Frame count: {next(iter(rotations_euler.values())).shape[0]} -> {next(iter(new_rotations.values())).shape[0]}")

    return new_rotations, new_translations, original_frame0


def remove_frame0_from_output(output_fbx_path: str, fps: float = 30.0) -> str:
    """
    Remove the first frame from an exported FBX file.

    This is used to remove the inserted T-pose frame after processing.

    Args:
        output_fbx_path: Path to the FBX file
        fps: Frame rate

    Returns:
        Path to the output file (same as input, modified in place)
    """
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required")

    print(f"\n[Remove Frame 0] Processing: {output_fbx_path}")

    fbxManager = fbx.FbxManager.Create()
    ios = fbx.FbxIOSettings.Create(fbxManager, fbx.IOSROOT)
    fbxManager.SetIOSettings(ios)

    try:
        fbxScene = _loadFbxScene(fbxManager, output_fbx_path)
        rootNode = fbxScene.GetRootNode()
        all_nodes = _collectAllNodes(rootNode)

        # Get animation info
        anim_stack_count = fbxScene.GetSrcObjectCount(
            fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId)
        )
        if anim_stack_count == 0:
            print("[Remove Frame 0] Warning: No animation stacks found")
            return output_fbx_path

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
        frameDuration = 1.0 / fps

        if frame_count <= 1:
            print("[Remove Frame 0] Warning: Only 1 frame, nothing to remove")
            return output_fbx_path

        print(f"[Remove Frame 0] Original: {frame_count} frames, removing frame 0")

        # For each animated node, shift all keyframes by 1 frame
        for node_name, node in all_nodes.items():
            # Handle rotation
            for channel in ["X", "Y", "Z"]:
                curve = node.LclRotation.GetCurve(animLayer, channel, False)
                if curve and curve.KeyGetCount() > 1:
                    # Get all keyframes starting from frame 1
                    new_keys = []
                    for i in range(1, curve.KeyGetCount()):
                        old_time = curve.KeyGetTime(i)
                        old_value = curve.KeyGetValue(i)
                        # Shift time back by 1 frame
                        new_time = fbx.FbxTime()
                        new_time.SetSecondDouble(old_time.GetSecondDouble() - frameDuration)
                        new_keys.append((new_time, old_value))

                    # Clear and re-add keyframes
                    curve.KeyModifyBegin()
                    # Remove all existing keys
                    while curve.KeyGetCount() > 0:
                        curve.KeyRemove(0)
                    # Add new keys
                    for new_time, value in new_keys:
                        key_index = curve.KeyAdd(new_time)[0]
                        curve.KeySetValue(key_index, value)
                    curve.KeyModifyEnd()

            # Handle translation
            for channel in ["X", "Y", "Z"]:
                curve = node.LclTranslation.GetCurve(animLayer, channel, False)
                if curve and curve.KeyGetCount() > 1:
                    new_keys = []
                    for i in range(1, curve.KeyGetCount()):
                        old_time = curve.KeyGetTime(i)
                        old_value = curve.KeyGetValue(i)
                        new_time = fbx.FbxTime()
                        new_time.SetSecondDouble(old_time.GetSecondDouble() - frameDuration)
                        new_keys.append((new_time, old_value))

                    curve.KeyModifyBegin()
                    while curve.KeyGetCount() > 0:
                        curve.KeyRemove(0)
                    for new_time, value in new_keys:
                        key_index = curve.KeyAdd(new_time)[0]
                        curve.KeySetValue(key_index, value)
                    curve.KeyModifyEnd()

        # Update animation time span
        new_time_end = fbx.FbxTime()
        new_time_end.SetSecondDouble((frame_count - 2) * frameDuration)
        new_time_start = fbx.FbxTime()
        new_time_start.SetSecondDouble(0.0)
        animStack.SetLocalTimeSpan(fbx.FbxTimeSpan(new_time_start, new_time_end))

        print(f"[Remove Frame 0] New frame count: {frame_count - 1}")

        # Save the FBX file
        exporter = fbx.FbxExporter.Create(fbxManager, "")
        ios_out = fbxManager.GetIOSettings()
        ios_out.SetBoolProp(fbx.EXP_FBX_EMBEDDED, True)

        if not exporter.Initialize(output_fbx_path, -1, ios_out):
            raise Exception(f"Failed to initialize FBX exporter")

        exporter.Export(fbxScene)
        exporter.Destroy()

        print(f"[Remove Frame 0] Saved to: {output_fbx_path}")
        return output_fbx_path

    finally:
        fbxManager.Destroy()


# SMPL-H to High Fidelity rig joint mapping
SMPLH_TO_HF_MAPPING = {
    "Pelvis": "Hips",
    "L_Hip": "LeftLegUpper",
    "R_Hip": "RightLegUpper",
    "Spine1": "SpineLower",
    "L_Knee": "LeftLegLower",
    "R_Knee": "RightLegLower",
    "Spine2": "SpineMiddle",
    "L_Ankle": "LeftFootAnkle",
    "R_Ankle": "RightFootAnkle",
    "Spine3": "SpineUpper",
    "L_Foot": "LeftFootBall",
    "R_Foot": "RightFootBall",
    "Neck": "Neck",
    "L_Collar": "LeftShoulder",
    "R_Collar": "RightShoulder",
    "Head": "Head",
    "L_Shoulder": "LeftArmUpper",
    "R_Shoulder": "RightArmUpper",
    "L_Elbow": "LeftArmLower",
    "R_Elbow": "RightArmLower",
    "L_Wrist": "LeftHandWrist",
    "R_Wrist": "RightHandWrist",
    # Hand joints
    "L_Index1": "LeftHandIndexProximal",
    "L_Index2": "LeftHandIndexIntermediate",
    "L_Index3": "LeftHandIndexDistal",
    "L_Middle1": "LeftHandMiddleProximal",
    "L_Middle2": "LeftHandMiddleIntermediate",
    "L_Middle3": "LeftHandMiddleDistal",
    "L_Pinky1": "LeftHandPinkyProximal",
    "L_Pinky2": "LeftHandPinkyIntermediate",
    "L_Pinky3": "LeftHandPinkyDistal",
    "L_Ring1": "LeftHandRingProximal",
    "L_Ring2": "LeftHandRingIntermediate",
    "L_Ring3": "LeftHandRingDistal",
    "L_Thumb1": "LeftHandThumbMeta",
    "L_Thumb2": "LeftHandThumbProximal",
    "L_Thumb3": "LeftHandThumbDistal",
    "R_Index1": "RightHandIndexProximal",
    "R_Index2": "RightHandIndexIntermediate",
    "R_Index3": "RightHandIndexDistal",
    "R_Middle1": "RightHandMiddleProximal",
    "R_Middle2": "RightHandMiddleIntermediate",
    "R_Middle3": "RightHandMiddleDistal",
    "R_Pinky1": "RightHandPinkyProximal",
    "R_Pinky2": "RightHandPinkyIntermediate",
    "R_Pinky3": "RightHandPinkyDistal",
    "R_Ring1": "RightHandRingProximal",
    "R_Ring2": "RightHandRingIntermediate",
    "R_Ring3": "RightHandRingDistal",
    "R_Thumb1": "RightHandThumbMeta",
    "R_Thumb2": "RightHandThumbProximal",
    "R_Thumb3": "RightHandThumbDistal",
}


def get_smplh_source_prerotations(fbx_path: str) -> dict:
    """Get pre-rotations from the source SMPL-H FBX for coordinate system transformation."""
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required")

    fbxManager = fbx.FbxManager.Create()
    ios = fbx.FbxIOSettings.Create(fbxManager, fbx.IOSROOT)
    fbxManager.SetIOSettings(ios)

    prerotations = {}
    try:
        fbxScene = _loadFbxScene(fbxManager, fbx_path)
        rootNode = fbxScene.GetRootNode()
        all_nodes = _collectAllNodes(rootNode)

        for joint_name in SMPLH_JOINT_NAMES:
            if joint_name in all_nodes:
                node = all_nodes[joint_name]
                pre_rot = node.PreRotation.Get()
                prerotations[joint_name] = np.array([pre_rot[0], pre_rot[1], pre_rot[2]])

        return prerotations

    finally:
        fbxManager.Destroy()


def get_template_prerotations(fbx_path: str) -> dict:
    """Get pre-rotations from the template FBX."""
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required")

    fbxManager = fbx.FbxManager.Create()
    ios = fbx.FbxIOSettings.Create(fbxManager, fbx.IOSROOT)
    fbxManager.SetIOSettings(ios)

    prerotations = {}
    try:
        fbxScene = _loadFbxScene(fbxManager, fbx_path)
        rootNode = fbxScene.GetRootNode()
        all_nodes = _collectAllNodes(rootNode)

        for node_name, node in all_nodes.items():
            pre_rot = node.PreRotation.Get()
            prerotations[node_name] = np.array([pre_rot[0], pre_rot[1], pre_rot[2]])

        return prerotations

    finally:
        fbxManager.Destroy()


def transform_rotation_for_different_prerotations(
    delta_euler: np.ndarray,
    source_prerot: np.ndarray,
    target_prerot: np.ndarray,
) -> np.ndarray:
    """
    Transform rotation deltas between skeletons with different pre-rotations.

    Since the SMPL-H skeleton has zero pre-rotations and we're computing deltas
    relative to frame 0, we don't need complex transformation. The deltas are
    already in a "neutral" space and can be applied directly.

    Args:
        delta_euler: (N, 3) rotation deltas in euler angles (degrees)
        source_prerot: (3,) source joint pre-rotation in degrees
        target_prerot: (3,) target joint pre-rotation in degrees

    Returns:
        transformed_euler: (N, 3) rotation deltas for target skeleton
    """
    # Since source has zero pre-rotations and we compute deltas from frame 0,
    # the deltas are already in world-aligned space. We can apply them directly
    # without transformation.
    return delta_euler


def export_animation_to_fbx_template(
    animation_deltas: dict,
    template_fbx_path: str,
    output_fbx_path: str,
    fps: float = 30.0,
    root_translations: np.ndarray = None,
    source_prerotations: dict = None,
):
    """
    Export animation deltas directly to an FBX template.

    This bypasses the MHR conversion and applies the animation deltas
    directly from SMPL-H space to the target rig.

    Args:
        animation_deltas: dict of joint_name -> (N, 3) delta euler angles in degrees
        template_fbx_path: Path to the FBX template file
        output_fbx_path: Path to save the output FBX file
        fps: Frame rate for the animation
        root_translations: Optional (N, 3) array of root translations in meters
        source_prerotations: Pre-rotations from the source FBX
    """
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required")

    print(f"[FBX Export] Loading template: {template_fbx_path}")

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

        # Get template pre-rotations
        template_prerotations = {}
        for node_name, node in all_nodes.items():
            pre_rot = node.PreRotation.Get()
            template_prerotations[node_name] = np.array([pre_rot[0], pre_rot[1], pre_rot[2]])

        # Clear existing animations
        _clearExistingAnimations(fbxScene)

        # Get frame count from first joint
        frame_count = next(iter(animation_deltas.values())).shape[0]
        frameDuration = 1.0 / fps

        # Create animation stack and layer
        anim_stack = fbx.FbxAnimStack.Create(fbxScene, "Animation")
        anim_layer = fbx.FbxAnimLayer.Create(fbxScene, "BaseLayer")
        anim_stack.AddMember(anim_layer)

        # Set the animation time span
        time_start = fbx.FbxTime()
        time_end = fbx.FbxTime()
        time_start.SetSecondDouble(0.0)
        time_end.SetSecondDouble((frame_count - 1) * frameDuration)
        anim_stack.SetLocalTimeSpan(fbx.FbxTimeSpan(time_start, time_end))

        print(f"[FBX Export] Exporting {frame_count} frames at {fps} fps")

        # Apply animation to each joint using the mapping
        animated_joints = 0
        root_motion_applied = False

        for smplh_name, delta_euler in animation_deltas.items():
            # Get target node name
            if smplh_name not in SMPLH_TO_HF_MAPPING:
                continue

            target_name = SMPLH_TO_HF_MAPPING[smplh_name]
            if target_name not in all_nodes:
                continue

            node = all_nodes[target_name]

            # Get pre-rotations for coordinate system transformation
            source_prerot = source_prerotations.get(smplh_name, np.zeros(3)) if source_prerotations else np.zeros(3)
            target_prerot = template_prerotations.get(target_name, np.zeros(3))

            # Check if pre-rotations are significantly different
            prerot_diff = np.abs(source_prerot - target_prerot)

            if np.any(prerot_diff > 1.0):  # More than 1 degree difference
                # Transform deltas to target coordinate system
                transformed_deltas = transform_rotation_for_different_prerotations(
                    delta_euler,
                    source_prerot,
                    target_prerot,
                )
            else:
                transformed_deltas = delta_euler

            # Apply deltas to template's initial rotation
            initial_rot = node.LclRotation.Get()
            initial_euler = np.array([initial_rot[0], initial_rot[1], initial_rot[2]])

            # Final rotation = initial + delta (compose rotations)
            final_rotations = np.zeros_like(transformed_deltas)
            r_initial = Rotation.from_euler('xyz', initial_euler, degrees=True)

            for f in range(frame_count):
                r_delta = Rotation.from_euler('xyz', transformed_deltas[f], degrees=True)
                r_final = r_initial * r_delta
                final_rotations[f] = r_final.as_euler('xyz', degrees=True)

            _animateRotationKeyFrames(
                animLayer=anim_layer,
                node=node,
                euler_angles=final_rotations,
                frameDuration=frameDuration,
            )

            # Apply root motion
            if smplh_name == "Pelvis" and root_translations is not None and not root_motion_applied:
                # Convert from meters to centimeters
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
                print(f"[FBX Export] Applied root motion to '{target_name}'")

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


def extract_smplx_params_from_fbx_normalized(
    fbx_path: str,
    fps: float = 30.0,
    device: torch.device = None,
    apply_shoulder_y_fix: bool = True,
) -> dict:
    """
    Extract SMPL-H animation from FBX and convert to SMPLX parameters,
    with rotations normalized relative to frame 0.

    This fixes the "triangle effect" by:
    1. First pass: Pre-processing shoulder Y rotations by baking them into children
    2. Second pass: Computing rotation deltas relative to frame 0 (T-pose)

    Args:
        fbx_path: Path to the animated FBX file
        fps: Frame rate for sampling
        device: PyTorch device
        apply_shoulder_y_fix: Whether to apply the two-pass shoulder Y fix
    """
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required")

    if device is None:
        device = torch.device("cpu")

    # First extract raw animation data
    animation_data = extract_animation_from_fbx(fbx_path, fps=fps)
    all_rotations = animation_data["rotations"]
    root_translations = animation_data["root_translations"]
    frame_count = animation_data["frame_count"]

    # ============================================================
    # FIRST PASS: Pre-process shoulder Y rotations
    # This fixes the "triangular neck" issue by baking shoulder Y
    # rotation into the arm children joints
    # ============================================================
    if apply_shoulder_y_fix:
        print(f"\n[PASS 1] Pre-processing shoulder Y rotations...")
        all_rotations = preprocess_shoulder_y_rotation(all_rotations)

    # Insert T-pose at frame 0 so normalization works correctly
    # (The original frame 0 may not be a T-pose)
    print(f"\n[PASS 2] Inserting T-pose at frame 0...")
    all_rotations_with_tpose, root_translations_with_tpose, _ = insert_tpose_frame0(
        all_rotations, root_translations
    )

    # Update frame count and translations
    frame_count = next(iter(all_rotations_with_tpose.values())).shape[0]
    root_translations = root_translations_with_tpose

    print(f"[PASS 2] Computing rotation deltas relative to frame 0 (T-pose)...")

    # Now normalization will work correctly since frame 0 is T-pose
    normalized_rotations = compute_rotation_deltas_from_frame0(all_rotations_with_tpose)

    # Convert normalized euler angles to axis-angle for SMPLX
    body_pose = np.zeros((frame_count, 63))  # 21 body joints
    left_hand_pose = np.zeros((frame_count, 45))  # 15 left hand joints
    right_hand_pose = np.zeros((frame_count, 45))  # 15 right hand joints
    global_orient = np.zeros((frame_count, 3))

    # Body joints mapping (indices 1-21 in SMPL-H, excluding Pelvis at 0)
    body_joint_names = SMPLH_JOINT_NAMES[1:22]
    for i, joint_name in enumerate(body_joint_names):
        if joint_name in normalized_rotations:
            euler = normalized_rotations[joint_name]
            axis_angle = euler_to_axis_angle(euler)
            body_pose[:, i*3:(i+1)*3] = axis_angle

    # Global orientation (Pelvis) - normalized
    if "Pelvis" in normalized_rotations:
        global_orient = euler_to_axis_angle(normalized_rotations["Pelvis"])

    # Left hand joints (indices 22-36)
    left_hand_names = SMPLH_JOINT_NAMES[22:37]
    for i, joint_name in enumerate(left_hand_names):
        if joint_name in normalized_rotations:
            euler = normalized_rotations[joint_name]
            axis_angle = euler_to_axis_angle(euler)
            left_hand_pose[:, i*3:(i+1)*3] = axis_angle

    # Right hand joints (indices 37-51)
    right_hand_names = SMPLH_JOINT_NAMES[37:52]
    for i, joint_name in enumerate(right_hand_names):
        if joint_name in normalized_rotations:
            euler = normalized_rotations[joint_name]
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

    # Also return frame0 rotations for denormalization
    smplx_params["_frame0_rotations"] = animation_data["frame0_rotations"]

    return smplx_params


def smplx_mesh2mhr_with_denormalization(
    smplx_paras: dict,
    smplx_model,
    output_dir: str,
    device: torch.device,
    fbx_template_path: str,
    root_translations: np.ndarray = None,
    frame0_rotations: dict = None,
):
    """
    Convert SMPL(X) meshes to MHR format and export with denormalization.

    This is similar to smplx_mesh2mhr_pytorch_single_identity but adds back
    the original frame 0 rotations to the final FBX output.
    """
    import pymomentum.geometry as pym_geometry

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

    # Export to FBX template with denormalization
    if fbx_template_path is not None:
        output_fbx_name = os.path.splitext(os.path.basename(fbx_template_path))[0]
        output_fbx_path = os.path.join(output_dir, f"{output_fbx_name}_animated.fbx")

        print(f"\n[FBX Template] Exporting animation to: {output_fbx_path}")
        if root_translations is not None:
            print(f"[FBX Template] Root motion: {root_translations.shape[0]} frames")
        if frame0_rotations is not None:
            print(f"[FBX Template] Denormalizing with frame 0 rotations from {len(frame0_rotations)} joints")

        export_mhr_to_fbx_with_denormalization(
            mhr_parameters=conversion_results.result_parameters,
            template_fbx_path=fbx_template_path,
            output_fbx_path=output_fbx_path,
            mhr_model=mhr_model,
            fps=30.0,
            root_translations=root_translations,
            frame0_rotations=frame0_rotations,
        )

    print(f"Output saved to: {output_dir}")
    return conversion_results.result_parameters


def export_mhr_to_fbx_with_denormalization(
    mhr_parameters: dict,
    template_fbx_path: str,
    output_fbx_path: str,
    mhr_model,
    fps: float = 30.0,
    root_translations: np.ndarray = None,
    frame0_rotations: dict = None,
):
    """
    Export MHR animation parameters to an FBX file with denormalization.

    This adds back the original frame 0 rotations that were removed during normalization.
    """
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

    # Combine into full model parameters
    full_model_params = np.concatenate([
        lbs_model_params,
        identity_coeffs,
        face_expr_coeffs,
    ], axis=1)

    print(f"[FBX Export] Model params shape: {full_model_params.shape}")

    # Convert to joint parameters using pymomentum
    model_params_torch = torch.tensor(full_model_params, dtype=torch.float32)
    joint_params = param_transform.apply(model_params_torch)

    # Get local skeleton state
    local_state = pym_geometry.joint_parameters_to_local_skeleton_state(character, joint_params)

    # Also get the rest pose local state to compute deltas
    rest_model_params = np.zeros((1, full_model_params.shape[1]), dtype=np.float32)
    rest_model_params_torch = torch.tensor(rest_model_params, dtype=torch.float32)
    rest_joint_params = param_transform.apply(rest_model_params_torch)
    rest_local_state = pym_geometry.joint_parameters_to_local_skeleton_state(character, rest_joint_params)

    local_state_np = local_state.numpy()
    rest_local_state_np = rest_local_state.numpy()
    num_joints = local_state_np.shape[1]

    print(f"[FBX Export] Exporting {num_frames} frames, {num_joints} joints at {fps} fps")

    # Extract quaternions
    quaternions = local_state_np[:, :, 3:7]  # (N, J, 4)
    rest_quaternions = rest_local_state_np[0, :, 3:7]  # (J, 4)

    # Compute rotation deltas from rest pose
    rotation_delta_quats = compute_rotation_deltas(quaternions, rest_quaternions)

    # Get joint names from skeleton
    joint_names = skeleton.joint_names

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

        # Create joint mapping from MHR to template
        joint_mapping = _get_joint_mapping(all_nodes, joint_names)
        print(f"[FBX Export] Mapped {len(joint_mapping)} joints from MHR to template")

        # Clear existing animations
        _clearExistingAnimations(fbxScene)

        # Create animation stack and layer
        frameDuration = 1.0 / fps
        anim_stack = fbx.FbxAnimStack.Create(fbxScene, "MHR_Animation")
        anim_layer = fbx.FbxAnimLayer.Create(fbxScene, "BaseLayer")
        anim_stack.AddMember(anim_layer)

        # Set the animation time span
        time_start = fbx.FbxTime()
        time_end = fbx.FbxTime()
        time_start.SetSecondDouble(0.0)
        time_end.SetSecondDouble((num_frames - 1) * frameDuration)
        anim_stack.SetLocalTimeSpan(fbx.FbxTimeSpan(time_start, time_end))

        # Build SMPL-H to HF rig mapping for denormalization
        # MHR joint name -> SMPL-H joint name
        MHR_TO_SMPLH = {
            "root": "Pelvis",
            "l_upleg": "L_Hip",
            "r_upleg": "R_Hip",
            "c_spine0": "Spine1",
            "l_lowleg": "L_Knee",
            "r_lowleg": "R_Knee",
            "c_spine1": "Spine2",
            "l_foot": "L_Ankle",
            "r_foot": "R_Ankle",
            "c_spine2": "Spine3",
            "l_ball": "L_Foot",
            "r_ball": "R_Foot",
            "c_neck": "Neck",
            "l_clavicle": "L_Collar",
            "r_clavicle": "R_Collar",
            "c_head": "Head",
            "l_uparm": "L_Shoulder",
            "r_uparm": "R_Shoulder",
            "l_lowarm": "L_Elbow",
            "r_lowarm": "R_Elbow",
            "l_wrist": "L_Wrist",
            "r_wrist": "R_Wrist",
        }

        # Apply animation to each joint
        animated_joints = 0
        root_motion_applied = False

        for joint_idx, joint_name in enumerate(joint_names):
            if joint_idx not in joint_mapping:
                continue

            target_node_name = joint_mapping[joint_idx]
            node = all_nodes[target_node_name]

            # Get rotation deltas for this joint
            joint_rotation_deltas = rotation_delta_quats[:, joint_idx]

            # Apply rotation animation
            initial_rot = node.LclRotation.Get()
            initial_euler = np.array([initial_rot[0], initial_rot[1], initial_rot[2]])
            final_rotations = apply_rotation_delta_to_template(
                joint_rotation_deltas,
                initial_euler,
            )

            # DENORMALIZATION: Add back frame 0 rotations from original SMPL-H
            if frame0_rotations is not None:
                smplh_name = MHR_TO_SMPLH.get(joint_name)
                if smplh_name and smplh_name in frame0_rotations:
                    frame0_euler = frame0_rotations[smplh_name]
                    # Compose the original frame 0 rotation with each frame's rotation
                    r_frame0 = Rotation.from_euler('xyz', frame0_euler, degrees=True)
                    for f in range(num_frames):
                        r_current = Rotation.from_euler('xyz', final_rotations[f], degrees=True)
                        # Final = frame0 * current_delta
                        r_final = r_frame0 * r_current
                        final_rotations[f] = r_final.as_euler('xyz', degrees=True)

            _animateRotationKeyFrames(
                animLayer=anim_layer,
                node=node,
                euler_angles=final_rotations,
                frameDuration=frameDuration,
            )

            # Apply root motion
            if joint_name in ("body_world", "root") and root_translations is not None and not root_motion_applied:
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


def extract_frame0_hf_rotations_from_fbx(
    fbx_path: str,
    fps: float = 30.0,
) -> dict:
    """
    Extract frame 0 rotations from an HF rig FBX file.

    Returns a dict of HF joint name -> (3,) euler angles at frame 0.
    """
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required")

    fbxManager = fbx.FbxManager.Create()
    ios = fbx.FbxIOSettings.Create(fbxManager, fbx.IOSROOT)
    fbxManager.SetIOSettings(ios)

    frame0_rotations = {}

    try:
        fbxScene = _loadFbxScene(fbxManager, fbx_path)
        rootNode = fbxScene.GetRootNode()
        all_nodes = _collectAllNodes(rootNode)

        # Get animation info
        anim_stack_count = fbxScene.GetSrcObjectCount(
            fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId)
        )
        if anim_stack_count == 0:
            return frame0_rotations

        animStack = fbxScene.GetSrcObject(
            fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId), 0
        )
        animLayer = animStack.GetMember(
            fbx.FbxCriteria.ObjectType(fbx.FbxAnimLayer.ClassId), 0
        )

        timeSpan = animStack.GetLocalTimeSpan()
        time_start = timeSpan.GetStart().GetSecondDouble()

        # Extract frame 0 rotation for each node
        for node_name, node in all_nodes.items():
            rotation = np.zeros(3)
            for i, channel in enumerate(["X", "Y", "Z"]):
                curve = node.LclRotation.GetCurve(animLayer, channel)
                if curve:
                    # Get value at time_start (frame 0)
                    fbx_time = fbx.FbxTime()
                    fbx_time.SetSecondDouble(time_start)
                    value = curve.Evaluate(fbx_time)
                    # Handle both scalar and tuple returns from FBX SDK
                    if isinstance(value, (tuple, list)):
                        rotation[i] = float(value[0])
                    else:
                        rotation[i] = float(value)
            frame0_rotations[node_name] = rotation

        return frame0_rotations

    finally:
        fbxManager.Destroy()


def postprocess_fbx_with_denormalization(
    input_fbx_path: str,
    output_fbx_path: str,
    frame0_hf_rotations: dict,
    fps: float = 30.0,
):
    """
    Post-process an exported FBX file to add back frame 0 rotations (denormalization).

    This uses frame 0 rotations that are already in HF rig space (from a reference
    conversion), not raw SMPL-H rotations.

    Args:
        input_fbx_path: Path to the FBX file exported by MHR (with normalized rotations)
        output_fbx_path: Path to save the denormalized FBX file
        frame0_hf_rotations: dict of HF joint name -> (3,) euler angles from frame 0
                            These should come from converting frame 0 without normalization
        fps: Frame rate for the animation
    """
    if not FBX_AVAILABLE:
        raise ImportError("FBX SDK is required")

    print(f"\n[Denormalization Post-Process] Input: {input_fbx_path}")
    print(f"[Denormalization Post-Process] Output: {output_fbx_path}")
    print(f"[Denormalization Post-Process] Frame 0 HF rotations from {len(frame0_hf_rotations)} joints")

    fbxManager = fbx.FbxManager.Create()
    ios = fbx.FbxIOSettings.Create(fbxManager, fbx.IOSROOT)
    fbxManager.SetIOSettings(ios)

    try:
        # Load the input FBX
        fbxScene = _loadFbxScene(fbxManager, input_fbx_path)

        rootNode = fbxScene.GetRootNode()
        all_nodes = _collectAllNodes(rootNode)

        print(f"[Denormalization] Found {len(all_nodes)} nodes")

        # Get animation info
        anim_stack_count = fbxScene.GetSrcObjectCount(
            fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId)
        )
        if anim_stack_count == 0:
            print("[Denormalization] Warning: No animation stacks found, nothing to denormalize")
            return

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
        frameDuration = 1.0 / fps

        print(f"[Denormalization] Animation: {duration:.2f}s, {frame_count} frames at {fps} fps")

        # Joints to SKIP during denormalization (keep as-is)
        # - Spine joints: affect overall posture/height
        # - Arm joints: were NOT normalized (skip_normalize_joints), so no denormalization needed
        SKIP_JOINTS = {
            # Skip spine joints that affect overall posture/height
            "Hips",
            "SpineLower",
            "SpineMiddle",
            "SpineUpper",
            # Skip arm joints - they were NOT normalized, so they already have correct rotations
            "LeftShoulder",
            "RightShoulder",
            "LeftArmUpper",
            "RightArmUpper",
            "LeftArmLower",
            "RightArmLower",
            "LeftHandWrist",
            "RightHandWrist",
        }

        # Standard denormalization for remaining joints
        denormalized_joints = 0

        for node_name, node in all_nodes.items():
            # Skip joints already handled
            if node_name in SKIP_JOINTS:
                continue
            if node_name in PARTIAL_DENORM_JOINTS:
                continue
            if node_name in ARM_JOINTS:
                continue

            if node_name not in frame0_hf_rotations:
                continue

            frame0_target = frame0_hf_rotations[node_name]

            # Get current rotation animation
            current_rotations = np.zeros((frame_count, 3))
            for i, channel in enumerate(["X", "Y", "Z"]):
                curve = node.LclRotation.GetCurve(animLayer, channel)
                if curve:
                    current_rotations[:, i] = _getAnimCurveKeyframes(
                        curve, time_start, time_end, frame_count
                    )

            current_frame0 = current_rotations[0].copy()

            # Compute the offset
            r_current_frame0 = Rotation.from_euler('xyz', current_frame0, degrees=True)
            r_target_frame0 = Rotation.from_euler('xyz', frame0_target, degrees=True)
            r_offset = r_current_frame0.inv() * r_target_frame0

            offset_euler = r_offset.as_euler('xyz', degrees=True)
            if np.allclose(offset_euler, 0, atol=0.1):
                continue

            # Apply offset to all frames
            denormalized_rotations = np.zeros_like(current_rotations)
            for f in range(frame_count):
                r_current = Rotation.from_euler('xyz', current_rotations[f], degrees=True)
                r_final = r_current * r_offset
                denormalized_rotations[f] = r_final.as_euler('xyz', degrees=True)

            _animateRotationKeyFrames(
                animLayer=animLayer,
                node=node,
                euler_angles=denormalized_rotations,
                frameDuration=frameDuration,
            )

            denormalized_joints += 1

            # Debug print for key joints
            if node_name in ("Neck", "LeftLegUpper", "Head"):
                print(f"[Denormalization] {node_name}: target_f0={frame0_target}, "
                      f"current_f0={current_frame0}, offset={offset_euler}")

        print(f"[Denormalization] Denormalized {denormalized_joints} joints")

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

        print(f"[Denormalization] Saved to: {output_fbx_path}")

    finally:
        fbxManager.Destroy()


def main():
    parser = argparse.ArgumentParser(
        description="Convert animated FBX to target rig with first-frame normalization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script fixes the "triangle effect" around the neck by normalizing rotations
relative to frame 0. It treats frame 0 as the reference pose and computes animation
deltas from there, then runs through the full SMPLX → MHR → FBX pipeline.

Examples:
  python simple_convert_normalized.py --smplx /path/to/animated.fbx --fbx-template /path/to/high_fidelity_rig.fbx -o ./output
""",
    )

    parser.add_argument(
        "--smplx",
        type=str,
        required=True,
        help="Path to animated FBX file with SMPLH skeleton.",
    )

    parser.add_argument(
        "--smplx-model",
        type=str,
        required=False,
        default=None,
        help="Path to SMPLX model file. If not provided, uses default from assets.",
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
        required=True,
        help="Path to FBX template file (e.g., high_fidelity_rig.fbx).",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Frame rate for the animation (default: 30).",
    )

    parser.add_argument(
        "--no-shoulder-y-fix",
        action="store_true",
        default=False,
        help="Disable the two-pass shoulder Y rotation fix (for debugging).",
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.smplx.lower().endswith('.fbx'):
        raise ValueError("Input must be an FBX file")

    if not os.path.exists(args.smplx):
        raise FileNotFoundError(f"Input FBX not found: {args.smplx}")

    if not os.path.exists(args.fbx_template):
        raise FileNotFoundError(f"Template FBX not found: {args.fbx_template}")

    os.makedirs(args.output, exist_ok=True)

    # Device setup
    device = torch.device("cuda:0" if torch.cuda.is_available() else torch.device("cpu"))
    print(f"Using device: {device}")

    print(f"\n[Normalized Conversion] Processing: {args.smplx}")
    print(f"[Normalized Conversion] Template: {args.fbx_template}")

    # Step 1: Determine SMPLX model path
    actual_smplx_model = args.smplx_model or _DEFAULT_SMPLX_MODEL
    if not os.path.exists(actual_smplx_model):
        raise FileNotFoundError(f"SMPLX model file not found: {actual_smplx_model}")

    print(f"[Step 1] Using SMPLX model: {actual_smplx_model}")

    # Load SMPLX model
    smplx_model = smplx.SMPLX(
        model_path=actual_smplx_model,
        gender="neutral",
        use_pca=False,
        flat_hand_mean=True,
    ).to(device)

    # Step 2: Extract NORMALIZED parameters from FBX
    # Apply shoulder Y fix unless disabled
    apply_shoulder_fix = not args.no_shoulder_y_fix
    if apply_shoulder_fix:
        print("\n[Step 2] Extracting animation with two-pass shoulder Y fix...")
    else:
        print("\n[Step 2] Extracting animation (shoulder Y fix DISABLED)...")

    smplx_paras = extract_smplx_params_from_fbx_normalized(
        args.smplx,
        fps=args.fps,
        device=device,
        apply_shoulder_y_fix=apply_shoulder_fix,
    )

    # Step 3: Extract root translations
    root_trans = None
    if "transl" in smplx_paras:
        root_trans = smplx_paras["transl"]
        if hasattr(root_trans, 'cpu'):
            root_trans = root_trans.detach().cpu().numpy()

    # Step 4: Run SMPLX → MHR conversion with normalized parameters
    # (Frame 0 is now T-pose, so the animation starts from frame 1)
    print("\n[Step 3] Running SMPLX → MHR conversion (with T-pose at frame 0)...")
    output_fbx_name = os.path.splitext(os.path.basename(args.fbx_template))[0]

    smplx_mesh2mhr_pytorch_single_identity(
        smplx_paras=smplx_paras,
        smplx_model=smplx_model,
        output_dir=args.output,
        device=device,
        fbx_template_path=args.fbx_template,
        root_translations=root_trans,
    )

    # Step 5: Remove the inserted T-pose frame from the output
    exported_fbx_path = os.path.join(args.output, f"{output_fbx_name}_animated.fbx")

    if os.path.exists(exported_fbx_path):
        print("\n[Step 4] Removing inserted T-pose frame from output...")
        remove_frame0_from_output(exported_fbx_path, fps=args.fps)
    else:
        print(f"[Warning] Exported FBX not found at {exported_fbx_path}")

    print(f"\n[Done] Output saved to: {args.output}")


if __name__ == "__main__":
    main()
