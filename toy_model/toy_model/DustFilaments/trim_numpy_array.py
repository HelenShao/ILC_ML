#!/usr/bin/env python3
"""
Simple script to load a numpy file and keep the first 190720 images.
"""

import numpy as np
import argparse

def trim_numpy_array(input_path, output_path, target_size=190720):
    """Load array and keep first target_size images."""
    print(f"Loading: {input_path}")
    data = np.load(input_path)
    print(f"Original shape: {data.shape}")
    
    # Keep first target_size images
    trimmed_data = data[:target_size]
    print(f"Trimmed shape: {trimmed_data.shape}")
    
    # Save
    print(f"Saving to: {output_path}")
    np.save(output_path, trimmed_data)
    print("Done!")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="Input numpy file")
    parser.add_argument("output_path", help="Output numpy file")
    parser.add_argument("--target-size", type=int, default=190720, help="Number of images to keep")
    
    args = parser.parse_args()
    trim_numpy_array(args.input_path, args.output_path, args.target_size)

if __name__ == "__main__":
    main() 