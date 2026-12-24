"""Launch the welding simulation node.

The welding_sim Python package lives at the repository root, outside this
ament package, so its parent directory is added to PYTHONPATH here.
Launch from the repo:  ros2 launch welding_sim_ros welding_sim.launch.py
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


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
        DeclareLaunchArgument("rate", default_value="30.0",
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
        DeclareLaunchArgument("shutdown_on_complete", default_value="false",
                              description="Exit the node when duration elapses"),
    ]
    node = Node(
        package="welding_sim_ros", executable="welding_sim_node",
        name="welding_sim", output="screen",
        parameters=[{
            "duration": LaunchConfiguration("duration"),
            "rate": LaunchConfiguration("rate"),
            "render": LaunchConfiguration("render"),
            "seed": LaunchConfiguration("seed"),
            "profile": LaunchConfiguration("profile"),
            "fault_magnitude": LaunchConfiguration("fault_magnitude"),
            "camera_name": LaunchConfiguration("camera_name"),
            "config_path": LaunchConfiguration("config_path"),
            "shutdown_on_complete": LaunchConfiguration("shutdown_on_complete"),
        }],
    )
    pythonpath = SetEnvironmentVariable(
        "PYTHONPATH",
        _repo_root() + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return LaunchDescription(args + [pythonpath, node])
