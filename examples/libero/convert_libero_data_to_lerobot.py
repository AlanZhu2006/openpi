"""
Minimal example script for converting a dataset to LeRobot format.

We use the Libero dataset (stored in RLDS) for this example, but it can be easily
modified for any other data you have saved in a custom format.

Usage:
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/data

If you want to push your dataset to the Hugging Face Hub, you can use the following command:
uv run examples/libero/convert_libero_data_to_lerobot.py --data_dir /path/to/your/data --push_to_hub

Note: to run the script, you need to install tensorflow_datasets:
`uv pip install tensorflow tensorflow_datasets`

You can download the raw Libero datasets from https://huggingface.co/datasets/openvla/modified_libero_rlds
The resulting dataset will get saved to the $HF_LEROBOT_HOME directory.
Running this conversion script will take approximately 30 minutes.
"""

import shutil

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from scipy.spatial.transform import Rotation
import tensorflow_datasets as tfds
import tyro

REPO_NAME = "glbreeze/libero_cam"  # Name of the output dataset, also used for the Hugging Face Hub

RAW_DATASET_NAMES = [
    "libero_10",
    "libero_goal",
    "libero_object",
    "libero_spatial",
]  # For simplicity we will combine multiple Libero datasets into one training dataset

# RAW_DATASET_NAMES = [
#     "libero_10_no_noops",
#     "libero_goal_no_noops",
#     "libero_object_no_noops",
#     "libero_spatial_no_noops",
# ]  # For simplicity we will combine multiple Libero datasets into one training dataset

# RAW_DATASET_NAMES = ["libero_plus"]

# State dimension configuration
# Original state: [eef_pos(3), eef_axisangle(3), gripper(2)] = 8
# Camera pose: [pos(3), quat(4)] = 7 per camera
# Total: 8 + 7 + 7 = 22
USE_CAMERA_POSE_IN_STATE = True
STATE_DIM = 22 if USE_CAMERA_POSE_IN_STATE else 8


def extrinsic_to_pose_7d(extrinsic_4x4):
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
    return np.concatenate([pos, quat_wxyz])


def build_extended_state(base_state, agent_extrinsic, wrist_extrinsic):
    """
    Build extended state with camera poses.
    
    Args:
        base_state: np.ndarray of shape (8,) - original state [eef_pos, eef_axisangle, gripper]
        agent_extrinsic: np.ndarray of shape (4, 4) - agent camera extrinsic
        wrist_extrinsic: np.ndarray of shape (4, 4) - wrist camera extrinsic
        
    Returns:
        extended_state: np.ndarray of shape (22,)
    """
    if not USE_CAMERA_POSE_IN_STATE:
        return base_state
    
    agent_pose = extrinsic_to_pose_7d(agent_extrinsic)
    wrist_pose = extrinsic_to_pose_7d(wrist_extrinsic)
    return np.concatenate([base_state, agent_pose, wrist_pose])


def main(data_dir: str, *, push_to_hub: bool = False):
    # Clean up any existing dataset in the output directory
    output_path = HF_LEROBOT_HOME / REPO_NAME
    if output_path.exists():
        shutil.rmtree(output_path)

    # Create LeRobot dataset, define features to store
    # OpenPi assumes that proprio is stored in `state` and actions in `action`
    # LeRobot assumes that dtype of image data is `image`
    # State is extended to include camera poses: [eef(8) + agent_cam(7) + wrist_cam(7)] = 22
    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        robot_type="panda",
        fps=10,
        features={
            "image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (STATE_DIM,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["actions"],
            },
            "agent_extrinsic": {
                "dtype": "float32",
                "shape": (4, 4),
                "names": ["row", "col"],
            },
            "wrist_extrinsic": {
                "dtype": "float32",
                "shape": (4, 4),
                "names": ["row", "col"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    # Loop over raw Libero datasets and write episodes to the LeRobot dataset
    # You can modify this for your own data format
    for raw_dataset_name in RAW_DATASET_NAMES:
        raw_dataset = tfds.load(raw_dataset_name, data_dir=data_dir, split="train")
        for episode in raw_dataset:
            for step in episode["steps"].as_numpy_iterator():
                base_state = step["observation"]["state"]
                agent_extrinsic = step["observation"]["agent_extrinsic"]
                wrist_extrinsic = step["observation"]["wrist_extrinsic"]
                
                extended_state = build_extended_state(base_state, agent_extrinsic, wrist_extrinsic)
                
                dataset.add_frame(
                    {
                        "image": step["observation"]["image"],
                        "wrist_image": step["observation"]["wrist_image"],
                        "state": extended_state,
                        "actions": step["action"],
                        "agent_extrinsic": agent_extrinsic,
                        "wrist_extrinsic": wrist_extrinsic,
                        "task": step["language_instruction"].decode(),
                    }
                )
            dataset.save_episode()

    # Optionally push to the Hugging Face Hub
    if push_to_hub:
        dataset.push_to_hub(
            tags=["libero", "panda", "rlds"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )


if __name__ == "__main__":
    tyro.cli(main)
