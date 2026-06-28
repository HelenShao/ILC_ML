#!/usr/bin/env python3
"""
Simple runner script for DustFilaments visualization.
Usage:
    python run_visualization.py [--model_path PATH] [--num_samples N] [--subsample_size N] [--visualize_all]
"""

import subprocess
import sys
import os

def main():
    # Default parameters
    model_path = None  # Will use default path
    num_samples = 10
    subsample_size = 2000
    visualize_all = False
    
    # Parse command line arguments
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        
        if arg == "--model_path" and i + 1 < len(sys.argv):
            model_path = sys.argv[i + 1]
            i += 2
        elif arg == "--num_samples" and i + 1 < len(sys.argv):
            try:
                num_samples = int(sys.argv[i + 1])
                i += 2
            except ValueError:
                print("Error: num_samples must be an integer")
                sys.exit(1)
        elif arg == "--subsample_size" and i + 1 < len(sys.argv):
            try:
                subsample_size = int(sys.argv[i + 1])
                i += 2
            except ValueError:
                print("Error: subsample_size must be an integer")
                sys.exit(1)
        elif arg == "--visualize_all":
            visualize_all = True
            i += 1
        elif arg == "--help" or arg == "-h":
            print(__doc__)
            print("\nAvailable options:")
            print("  --model_path PATH     Path to the trained model checkpoint")
            print("  --num_samples N       Number of samples to visualize (default: 10)")
            print("  --subsample_size N    Number of samples to subsample for metrics (default: 2000)")
            print("  --visualize_all       Visualize all samples instead of just num_samples")
            print("  --help, -h            Show this help message")
            sys.exit(0)
        else:
            print(f"Error: Unknown argument '{arg}'")
            print("Use --help for usage information")
            sys.exit(1)
    
    # Build command
    cmd = ["python", "visualize_dustfilaments.py"]
    
    # Add arguments
    if model_path:
        cmd.extend(["--model_path", model_path])
    
    if visualize_all:
        cmd.append("--visualize_all")
    else:
        cmd.extend(["--num_samples", str(num_samples)])
    
    cmd.extend(["--subsample_size", str(subsample_size)])
    
    print("Running DustFilaments visualization with command:")
    print(" ".join(cmd))
    print()
    
    # Print configuration
    print("Configuration:")
    print(f"  Model path: {model_path or 'default'}")
    if visualize_all:
        print(f"  Visualization: All samples")
    else:
        print(f"  Visualization: {num_samples} samples")
    print(f"  Subsample size: {subsample_size}")
    print()
    
    # Run the visualization
    try:
        result = subprocess.run(cmd, check=True, cwd=os.path.dirname(__file__))
        print("\nVisualization completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"\nError running visualization: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print("Error: visualize_dustfilaments.py not found in current directory")
        sys.exit(1)

if __name__ == "__main__":
    main() 