# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
from isaaclab.terrains import (
    TerrainGeneratorCfg, 
    HfRandomUniformTerrainCfg, 
    HfPyramidStairsTerrainCfg, 
    HfInvertedPyramidStairsTerrainCfg
)

from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG


@configclass
class UnitreeGo2RoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # 1. ROBOT CONFIGURATION
        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = 0.25

        # 2. SENSOR CONFIGURATION (Standard Downward Height Scanner for Stairs)
        # We restore the default downward scanner so the robot can "feel" the elevation of the steps.
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base"

        # 3. PROCEDURAL STAIRS CURRICULUM
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=2.0,
            num_rows=10,
            num_cols=20,
            curriculum=True, # THE MAGIC SAUCE: Automatically makes stairs steeper as the AI levels up
            sub_terrains={
                "flat": HfRandomUniformTerrainCfg(
                    proportion=0.2,
                    noise_range=(0.0, 0.0), 
                    noise_step=0.01 
                ),
                "stairs_up": HfPyramidStairsTerrainCfg(
                    proportion=0.4,
                    step_width=0.3,
                    step_height_range=(0.05, 0.20), # Starts at tiny 5cm bumps, grows to 20cm stairs
                    platform_width=3.0,
                ),
                "stairs_down": HfInvertedPyramidStairsTerrainCfg(
                    proportion=0.4,
                    step_width=0.3,
                    step_height_range=(0.05, 0.20),
                    platform_width=3.0,
                )
            }
        )

        # 4. COMMAND GENERATION (Standard Walking)
        self.commands.base_velocity.ranges.lin_vel_x = (0.5, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # 5. KINEMATIC INITIALIZATION (Safe Native Spawn)
        self.events.push_robot = None
        self.events.add_base_mass = None
        self.events.base_external_force_torque = None
        
        self.events.reset_base.params = {
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        }

        # 6. REWARD TOPOLOGY (Focus heavily on walking and balancing)
        self.rewards.track_lin_vel_xy_exp.weight = 2.0 
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        
        self.rewards.feet_air_time.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=".*_foot")
        self.rewards.feet_air_time.weight = 0.5
        self.rewards.dof_torques_l2.weight = -0.0001
        self.rewards.dof_acc_l2.weight = -2.5e-7
        self.rewards.action_rate_l2.weight = -0.01
            
        self.rewards.box_collision = RewTerm(
            func=mdp.undesired_contacts,
            weight=-0.5, 
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 0.1},
        )

        # --- ADD THIS CLEANUP BLOCK ---
        # Disable the parent class rewards that look for capitalized ANYmal joints
        if hasattr(self.rewards, "undesired_contacts"):
            self.rewards.undesired_contacts = None
        if hasattr(self.rewards, "base_height_l2"):
            self.rewards.base_height_l2.weight = 0.0
        # ------------------------------

        # Re-enable the parent rewards that punish the robot for tilting awkwardly on the stairs
        if hasattr(self.rewards, "flat_orientation_l2"):
            self.rewards.flat_orientation_l2.weight = -0.5

        # 7. TERMINATION CONDITIONS
        # If the belly or head hits the stairs, it dies. Legs are safe.
        self.terminations.base_contact.params["sensor_cfg"].body_names = ["base", "Head.*"]


@configclass
class UnitreeGo2RoughEnvCfg_PLAY(UnitreeGo2RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
            
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        
        # Command it to confidently walk forward up the stairs
        self.commands.base_velocity.ranges.lin_vel_x = (1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)