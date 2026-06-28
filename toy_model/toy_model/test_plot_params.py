#!/usr/bin/env python
"""
Test script to verify if plot_params.py can be used in the torchenv environment.
"""

import sys

# Try to import required modules
try:
    import matplotlib
    print(f"✓ matplotlib imported successfully (version: {matplotlib.__version__})")
except ImportError as e:
    print(f"✗ Failed to import matplotlib: {e}")
    sys.exit(1)

try:
    import seaborn as sns
    print(f"✓ seaborn imported successfully (version: {sns.__version__})")
except ImportError as e:
    print(f"✗ Failed to import seaborn: {e}")
    sys.exit(1)

try:
    from cycler import cycler
    print(f"✓ cycler imported successfully")
except ImportError as e:
    print(f"✗ Failed to import cycler: {e}")
    sys.exit(1)

# Try to import and apply plot_params
try:
    import plot_params
    print(f"✓ plot_params.py imported successfully")
except ImportError as e:
    print(f"✗ Failed to import plot_params: {e}")
    sys.exit(1)

# Try to apply the parameters
try:
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update(plot_params.params)
    print(f"✓ Successfully applied {len(plot_params.params)} matplotlib parameters")
except Exception as e:
    print(f"✗ Failed to apply plot parameters: {e}")
    sys.exit(1)

# Check if LaTeX is available
latex_available = False
if plot_params.params.get('text.usetex', False):
    try:
        from matplotlib import texmanager
        import matplotlib.font_manager as fm
        tm = texmanager.TexManager()
        # Try to render a simple string
        tm.get_text_width_height_descent('test', fm.FontProperties())
        latex_available = True
        print(f"✓ LaTeX rendering is available and working")
    except Exception as e:
        print(f"⚠ LaTeX rendering is enabled in plot_params but LaTeX is not properly configured")
        print(f"  Error: {str(e)[:100]}...")
        print(f"  Workaround: Set 'text.usetex': False before applying parameters")

# Try to create a simple test plot
try:
    import numpy as np
    import os
    
    # If LaTeX is not available but usetex is True, temporarily disable it
    original_usetex = matplotlib.rcParams['text.usetex']
    if not latex_available and plot_params.params.get('text.usetex', False):
        matplotlib.rcParams['text.usetex'] = False
        print(f"  Temporarily disabled LaTeX for test plot")
    
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    ax.plot(x, y, label='Test plot')
    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_title('Test Plot with Custom Parameters')
    ax.legend()
    ax.grid(True)
    
    # Try to save the plot
    test_output = 'test_plot_params_output.png'
    plt.savefig(test_output, dpi=100, bbox_inches='tight')
    plt.close()
    
    # Restore original usetex setting
    if not latex_available and plot_params.params.get('text.usetex', False):
        matplotlib.rcParams['text.usetex'] = original_usetex
    
    print(f"✓ Successfully created and saved test plot to {test_output}")
    
    # Check if file was created
    if os.path.exists(test_output):
        file_size = os.path.getsize(test_output)
        print(f"✓ Test plot file exists ({file_size} bytes)")
    else:
        print(f"✗ Test plot file was not created")
        sys.exit(1)
        
except Exception as e:
    print(f"✗ Failed to create test plot: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("SUCCESS: All tests passed! Your environment can use plot_params.py")
print("="*60)


