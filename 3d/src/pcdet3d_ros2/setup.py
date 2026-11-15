from setuptools import setup
import os

package_name = 'pcdet3d_ros2'

# 递归收集 config 目录下的所有文件，安装到 share/<pkg>/config/...
def package_files(directory):
    paths = []
    for (path, _, filenames) in os.walk(directory):
        for filename in filenames:
            file = os.path.join(path, filename)
            # 计算安装时的相对目标目录（去掉开头的 directory/）
            rel = os.path.relpath(path, directory)
            install_dir = os.path.join('share', package_name, 'config', rel)
            paths.append((install_dir, [file]))
    return paths

data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    ('share/' + package_name + '/launch', ['launch/pcdet3d.launch.py']),
]

# 如果存在 config 目录，就把里面所有文件都带上
if os.path.isdir('config'):
    data_files += package_files('config')

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='you',
    maintainer_email='you@example.com',
    description='ROS2 3D detection using OpenPCDet PV-RCNN on /carla/points.',
    license='MIT',
    # 删掉 tests_require，避免 setuptools 的 warning（无功能影响）
    entry_points={
        'console_scripts': [
            'pcdet3d = pcdet3d_ros2.pcdet3d_node:main',
        ],
    },
)

