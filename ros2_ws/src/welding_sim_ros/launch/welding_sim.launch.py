"""Launch the welding simulation node.

The welding_sim Python package lives at the repository root, outside this
ament package, so its parent directory is added to PYTHONPATH here.
Launch from the repo:  ros2 launch welding_sim_ros welding_sim.launch.py
"""
import os

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _repo_root():
    # src/welding_sim_ros/launch/<this file> -> repo root is four levels up
    # from the package directory. When installed, fall back to the
    # WELDING_SIM_REPO environment variable or the current directory.
    env = os.environ.get("WELDING_SIM_REPO")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.abspath(os.path.join(here, "..", "..", "..", ".."))
    if os.path.isdir(os.path.join(candidate, "welding_sim")):
        return candidate
    return os.getcwd()


def generate_launch_description():
    args = [
        DeclareLaunchArgument("duration", default_value="10.0",
                              description="Simulated seconds to publish (0 = run until stopped)"),
        DeclareLaunchArgument("rate", default_value="60.0",
                              description="Publish/step rate in Hz"),
        DeclareLaunchArgument("render", default_value="true",
                              description="Render and publish camera images"),
        DeclareLaunchArgument("seed", default_value="20261224",
                              description="RNG seed for IMU noise"),
        DeclareLaunchArgument("profile", default_value="",
                              description="Trajectory profile name (empty = config default)"),
        DeclareLaunchArgument("fault_magnitude", default_value="0.0",
                              description="Fault magnitude (units per profile)"),
        DeclareLaunchArgument("camera_name", default_value="wide",
                              description="Camera to publish on camera/image_raw"),
        DeclareLaunchArgument("config_path", default_value="",
                              description="Optional welding_sim YAML config path"),
        DeclareLaunchArgument("viewer", default_value="true",
                              description="Open MuJoCo viewer window (false = headless)"),
        DeclareLaunchArgument("shutdown_on_complete", default_value="false",
                              description="Exit the node when duration elapses"),
        DeclareLaunchArgument("angle_fusion", default_value="false",
                              description="Also launch IMU+tag angle fusion node"),
    ]
    node = Node(
        package="welding_sim_ros", executable="welding_sim_node",
        name="welding_sim", output="screen",
        parameters=[{
            "duration": ParameterValue(LaunchConfiguration("duration"), value_type=float),
            "rate": ParameterValue(LaunchConfiguration("rate"), value_type=float),
            "render": ParameterValue(LaunchConfiguration("render"), value_type=bool),
            "seed": ParameterValue(LaunchConfiguration("seed"), value_type=int),
            "profile": LaunchConfiguration("profile"),
            "fault_magnitude": ParameterValue(LaunchConfiguration("fault_magnitude"), value_type=float),
            "camera_name": LaunchConfiguration("camera_name"),
            "config_path": LaunchConfiguration("config_path"),
            "shutdown_on_complete": ParameterValue(LaunchConfiguration("shutdown_on_complete"), value_type=bool),
            "viewer": ParameterValue(LaunchConfiguration("viewer"), value_type=bool),
        }],
    )
    fusion = Node(
        package="welding_sim_ros", executable="angle_fusion_node",
        name="angle_fusion", output="screen",
        condition=IfCondition(LaunchConfiguration("angle_fusion")),
    )
    root = _repo_root()
    venv_pkgs = os.path.join(root, ".venv", "lib", "python3.12",
                             "site-packages")
    pythonpath = SetEnvironmentVariable(
        "PYTHONPATH",
        os.pathsep.join([root, venv_pkgs,
                         os.environ.get("PYTHONPATH", "")]))
    return LaunchDescription(args + [pythonpath, node, fusion])
