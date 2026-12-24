from setuptools import find_packages, setup
package_name = "welding_sim_ros"
setup(
    name=package_name, version="0.1.0", packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/welding_sim.launch.py"]),
    ],
    install_requires=["setuptools"], zip_safe=True,
    maintainer="Pratham Kelkar",
    maintainer_email="133006257+prathamkelkar@users.noreply.github.com",
    description="MuJoCo welding motion simulation ROS 2 node.",
    license="MIT",
    entry_points={"console_scripts": ["welding_sim_node = welding_sim_ros.node:main",
        "angle_fusion_node = welding_sim_ros.angle_fusion:main"]},
)
