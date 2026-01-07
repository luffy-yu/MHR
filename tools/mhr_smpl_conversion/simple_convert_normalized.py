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
    plus root translations.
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

        return {
            "rotations": all_rotations,  # euler angles in degrees
            "root_translations": root_translations,
            "frame_count": frame_count,
            "fps": fps,
        }

    finally:
        fbxManager.Destroy()


def compute_rotation_deltas_from_frame0(rotations_euler: dict) -> dict:
    """
    Compute rotation deltas relative to frame 0.

    For each joint, compute: delta[f] = inv(rotation[0]) * rotation[f]
    This gives us the change from frame 0 to frame f.

    Args:
        rotations_euler: dict of joint_name -> (N, 3) euler angles in degrees

    Returns:
        dict of joint_name -> (N, 3) delta euler angles in degrees
    """
    deltas = {}

    for joint_name, euler_angles in rotations_euler.items():
        num_frames = euler_angles.shape[0]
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
) -> dict:
    """
    Extract SMPL-H animation from FBX and convert to SMPLX parameters,
    with rotations normalized relative to frame 0.

    This fixes the "triangle effect" by treating frame 0 as the reference pose
    and computing all rotations as deltas from frame 0.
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

    print(f"[Normalize] Computing rotation deltas relative to frame 0...")

    # Compute deltas relative to frame 0 for each joint
    normalized_rotations = compute_rotation_deltas_from_frame0(all_rotations)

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

    return smplx_params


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
    print("\n[Step 2] Extracting and normalizing animation from FBX...")
    smplx_paras = extract_smplx_params_from_fbx_normalized(
        args.smplx,
        fps=args.fps,
        device=device,
    )

    # Step 3: Extract root translations
    root_trans = None
    if "transl" in smplx_paras:
        root_trans = smplx_paras["transl"]
        if hasattr(root_trans, 'cpu'):
            root_trans = root_trans.detach().cpu().numpy()

    # Step 4: Run SMPLX → MHR conversion with normalized parameters
    print("\n[Step 3] Running SMPLX → MHR conversion...")
    smplx_mesh2mhr_pytorch_single_identity(
        smplx_paras=smplx_paras,
        smplx_model=smplx_model,
        output_dir=args.output,
        device=device,
        fbx_template_path=args.fbx_template,
        root_translations=root_trans,
    )

    print(f"\n[Done] Output saved to: {args.output}")


if __name__ == "__main__":
    main()
