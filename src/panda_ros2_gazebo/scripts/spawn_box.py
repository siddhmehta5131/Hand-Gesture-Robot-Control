#!/usr/bin/env python3
import sys
import argparse
import subprocess
import os
from ament_index_python.packages import get_package_share_directory

def main():
    parser = argparse.ArgumentParser(description="Spawn a box in Gazebo.")
    parser.add_argument('--name', type=str, default='box', help='Name of the model')
    parser.add_argument('--x', type=float, default=0.5, help='X position')
    parser.add_argument('--y', type=float, default=0.0, help='Y position')
    parser.add_argument('--z', type=float, default=0.05, help='Z position')
    args, unknown = parser.parse_known_args()

    pkg_share = get_package_share_directory('panda_ros2_gazebo')
    sdf_path = os.path.join(pkg_share, 'description', 'models', 'box', 'box.sdf')

    if not os.path.exists(sdf_path):
        print(f"Error: Could not find box.sdf at {sdf_path}")
        return

    print(f"Spawning box '{args.name}' from {sdf_path} at ({args.x}, {args.y}, {args.z})")
    
    try:
        subprocess.run([
            "ros2", "run", "gazebo_ros", "spawn_entity.py",
            "-entity", args.name,
            "-file", sdf_path,
            "-x", str(args.x),
            "-y", str(args.y),
            "-z", str(args.z)
        ], check=True)
        print("Spawn successful!")
    except subprocess.CalledProcessError as e:
        print(f"Failed to spawn: {e}")

if __name__ == "__main__":
    main()
