#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def _build_node(context, *args, **kwargs):
    pkg_share = get_package_share_directory('pcdet3d_ros2')
    default_params = os.path.join(pkg_share, 'config', 'pcdet3d.params.yaml')

    # 读取所有 LaunchConfiguration 的实际值
    # 规则：空字符串("")表示“用户没有显式传入”，不应覆盖 YAML
    def val(name):
        return LaunchConfiguration(name).perform(context)

    # 候选覆盖键（为空就不写入，从而不覆盖 YAML）
    maybe_keys = {
        'mode': val('mode'),
        'input_topic': val('input_topic'),
        'output_topic': val('output_topic'),
        'cfg_repo_root': val('cfg_repo_root'),

        'roi_front': val('roi_front'),
        'roi_back':  val('roi_back'),
        'roi_left':  val('roi_left'),
        'roi_right': val('roi_right'),

        'score_thresh': val('score_thresh'),
        'use_gpu':      val('use_gpu'),
        'use_amp':      val('use_amp'),
        'throttle_hz':  val('throttle_hz'),
        'max_points':   val('max_points'),
        'viz_topk':     val('viz_topk'),
        'marker_lifetime': val('marker_lifetime'),

        'npz_root':   val('npz_root'),
        'save_dir':   val('save_dir'),
        'save_every': val('save_every'),
    }

    # 只保留非空值，避免覆盖 YAML
    overrides = {k: v for k, v in maybe_keys.items() if str(v) != ''}

    return [
        Node(
            package='pcdet3d_ros2',
            executable='pcdet3d',
            name='pcdet3d',
            output='screen',
            parameters=[default_params, overrides]
        )
    ]

def generate_launch_description():
    # 所有参数的默认值统一设为 ""（表示“不覆盖 YAML”）
    args = [
        DeclareLaunchArgument('mode', default_value=''),
        DeclareLaunchArgument('input_topic', default_value=''),
        DeclareLaunchArgument('output_topic', default_value=''),
        DeclareLaunchArgument('cfg_repo_root', default_value=''),

        DeclareLaunchArgument('roi_front', default_value=''),
        DeclareLaunchArgument('roi_back',  default_value=''),
        DeclareLaunchArgument('roi_left',  default_value=''),
        DeclareLaunchArgument('roi_right', default_value=''),

        DeclareLaunchArgument('score_thresh', default_value=''),
        DeclareLaunchArgument('use_gpu',      default_value=''),
        DeclareLaunchArgument('use_amp',      default_value=''),
        DeclareLaunchArgument('throttle_hz',  default_value=''),
        DeclareLaunchArgument('max_points',   default_value=''),
        DeclareLaunchArgument('viz_topk',     default_value=''),
        DeclareLaunchArgument('marker_lifetime', default_value=''),

        DeclareLaunchArgument('npz_root',   default_value=''),
        DeclareLaunchArgument('save_dir',   default_value=''),
        DeclareLaunchArgument('save_every', default_value=''),
    ]

    return LaunchDescription(args + [OpaqueFunction(function=_build_node)])

