import dataclasses

import einops
import numpy as np
from scipy.spatial.transform import Rotation

from openpi import transforms
from openpi.models import model as _model

# State dimension configuration
# Base state: [eef_pos(3), eef_axisangle(3), gripper(2)] = 8
# Camera pose: [pos(3), quat(4)] = 7 per camera
# Extended state: 8 + 7 + 7 = 22
BASE_STATE_DIM = 8
CAMERA_POSE_DIM = 7
USE_CAMERA_POSE = True
STATE_DIM = BASE_STATE_DIM + 2 * CAMERA_POSE_DIM if USE_CAMERA_POSE else BASE_STATE_DIM


def make_libero_example() -> dict:
    """Creates a random input example for the Libero policy."""
    example = {
        "observation/state": np.random.rand(BASE_STATE_DIM).astype(np.float32),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }
    if USE_CAMERA_POSE:
        example["observation/agent_cam_pose"] = np.random.rand(CAMERA_POSE_DIM).astype(np.float32)
        example["observation/wrist_cam_pose"] = np.random.rand(CAMERA_POSE_DIM).astype(np.float32)
    return example


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def _extrinsic_to_pose_7d(extrinsic_4x4: np.ndarray) -> np.ndarray:
    """
    Extract 7D pose (position + quaternion) from 4x4 extrinsic matrix.
    
    Args:
        extrinsic_4x4: np.ndarray of shape (4, 4) - camera extrinsic matrix
        
    Returns:
        pose_7d: np.ndarray of shape (7,) - [x, y, z, qw, qx, qy, qz]
    """
    rot_mat = extrinsic_4x4[:3, :3]
    pos = -rot_mat.T @ extrinsic_4x4[:3, 3]
    rot_mat_world = rot_mat.T
    quat_xyzw = Rotation.from_matrix(rot_mat_world).as_quat()
    quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
    return np.concatenate([pos, quat_wxyz]).astype(np.float32)


def _build_extended_state(base_state: np.ndarray, agent_cam_pose: np.ndarray, wrist_cam_pose: np.ndarray) -> np.ndarray:
    """
    Build extended state with camera poses.
    
    Args:
        base_state: np.ndarray of shape (8,) - [eef_pos, eef_axisangle, gripper]
        agent_cam_pose: np.ndarray of shape (7,) - [pos, quat]
        wrist_cam_pose: np.ndarray of shape (7,) - [pos, quat]
        
    Returns:
        extended_state: np.ndarray of shape (22,)
    """
    return np.concatenate([base_state, agent_cam_pose, wrist_cam_pose]).astype(np.float32)


@dataclasses.dataclass(frozen=True)
class LiberoInputs(transforms.DataTransformFn):
    """
    This class is used to convert inputs to the model to the expected format. It is used for both training and inference.

    For your own dataset, you can copy this class and modify the keys based on the comments below to pipe
    the correct elements of your dataset into the model.
    
    Extended to support camera pose in state:
    - Training: state already includes camera pose (22 dim) from dataset
    - Inference: state is built from base state (8 dim) + camera poses (7 dim each)
    """

    model_type: _model.ModelType
    use_camera_pose: bool = USE_CAMERA_POSE

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        state = data["observation/state"]
        
        if self.use_camera_pose:
            if len(state) == BASE_STATE_DIM:
                if "observation/agent_cam_pose" in data and "observation/wrist_cam_pose" in data:
                    agent_cam_pose = np.asarray(data["observation/agent_cam_pose"])
                    wrist_cam_pose = np.asarray(data["observation/wrist_cam_pose"])
                    state = _build_extended_state(state, agent_cam_pose, wrist_cam_pose)
                elif "observation/agent_extrinsic" in data and "observation/wrist_extrinsic" in data:
                    agent_cam_pose = _extrinsic_to_pose_7d(np.asarray(data["observation/agent_extrinsic"]))
                    wrist_cam_pose = _extrinsic_to_pose_7d(np.asarray(data["observation/wrist_extrinsic"]))
                    state = _build_extended_state(state, agent_cam_pose, wrist_cam_pose)

        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class LiberoOutputs(transforms.DataTransformFn):
    """
    This class is used to convert outputs from the model back the the dataset specific format. It is
    used for inference only.

    For your own dataset, you can copy this class and modify the action dimension based on the comments below.
    """

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :7])}
