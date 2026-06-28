import matplotlib.pyplot as plt
import numpy as np

def test_inverted_colors():
    """Test script to showcase the inverted color scheme"""
    
    # Set up the color scheme for inverted mode
    cmap_main = 'viridis'  # Good contrast on dark backgrounds
    cmap_saliency = 'plasma'  # Bright colors for saliency
    hist_color = '#FFA500'  # Orange - will become blue when inverted
    line_colors = {
        'mean_curve': '#0000FF',  # Blue - will become gold/yellow when inverted
        'patch_curve': '#808080',  # Gray - will remain gray when inverted
        'zero_line': '#00FFFF',  # Cyan - will become red when inverted
        'corr_line': '#FF00FF'  # Magenta - will become green when inverted
    }
    text_color = 'black'  # Will become white when inverted
    edge_color = 'black'  # Will become white when inverted
    
    # Create sample data
    x = np.linspace(0, 10, 100)
    y1 = np.sin(x) * 0.5 + 0.5  # Mean curve
    y2 = np.sin(x + 0.5) * 0.3 + 0.5  # Patch curve
    y_std = 0.1 * np.ones_like(x)  # Standard deviation
    
    # Create histogram data
    hist_data = np.random.normal(0.5, 0.2, 1000)
    
    # Create the figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Power Spectrum with all elements
    ax1.axhline(0, color=line_colors['zero_line'], linewidth=2, label='Zero line (Cyan → Red when inverted)')
    ax1.plot(x, y1, color=line_colors['mean_curve'], linewidth=3, label='Mean curve (Blue → Gold/Yellow when inverted)')
    ax1.fill_between(x, y1 - y_std, y1 + y_std, color=line_colors['mean_curve'], alpha=0.3, label='Shaded region (Blue → Gold/Yellow when inverted)')
    ax1.plot(x, y2, color=line_colors['patch_curve'], linewidth=2, marker='o', markersize=4, label='Patch curve (Gray → Gray when inverted)')
    ax1.set_xlabel('ℓ (Multipole)', color=text_color)
    ax1.set_ylabel('Normalized Cross Power Spectrum', color=text_color)
    ax1.set_title('Power Spectrum Plot Colors', color=text_color, fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Histogram
    n, bins, patches = ax2.hist(hist_data, bins=30, alpha=0.7, color=hist_color, edgecolor=edge_color, label='Histogram bars (Orange → Blue when inverted)')
    ax2.axvline(0.6, color=line_colors['corr_line'], linestyle='dashed', linewidth=2, label='Corr ≥ top_X (Magenta → Green when inverted)')
    ax2.axvline(0.3, color='#00FFFF', linestyle='dashed', linewidth=2, label='Corr < top_X (Cyan → Red when inverted)')
    ax2.set_xlabel('Correlation coefficient', color=text_color)
    ax2.set_ylabel('Frequency', color=text_color)
    ax2.set_title('Histogram Colors', color=text_color, fontsize=14)
    ax2.legend()
    
    # Plot 3: Sample image with viridis colormap
    sample_data = np.random.rand(50, 50)
    im = ax3.imshow(sample_data, cmap=cmap_main)
    ax3.set_title('Sample Image (Viridis colormap)', color=text_color, fontsize=14)
    ax3.set_xticks([])
    ax3.set_yticks([])
    plt.colorbar(im, ax=ax3)
    
    # Plot 4: Sample saliency map with plasma colormap
    saliency_data = np.random.rand(50, 50)
    im2 = ax4.imshow(saliency_data, cmap=cmap_saliency)
    ax4.set_title('Sample Saliency Map (Plasma colormap)', color=text_color, fontsize=14)
    ax4.set_xticks([])
    ax4.set_yticks([])
    plt.colorbar(im2, ax=ax4)
    
    # Set background colors
    fig.patch.set_facecolor('white')
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor('white')
    
    plt.tight_layout()
    plt.savefig('inverted_colors_showcase.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print color information
    print("=== Inverted Color Scheme Showcase ===")
    print("These colors are set up to look good when inverted for black background presentations:")
    print()
    print("Power Spectrum Plot:")
    print(f"  - Mean curve: {line_colors['mean_curve']} (Blue) → Gold/Yellow when inverted")
    print(f"  - Patch curve: {line_colors['patch_curve']} (Gray) → Gray when inverted")
    print(f"  - Zero line: {line_colors['zero_line']} (Cyan) → Red when inverted")
    print(f"  - Shaded region: Blue → Gold/Yellow when inverted")
    print()
    print("Histogram:")
    print(f"  - Histogram bars: {hist_color} (Orange) → Blue when inverted")
    print(f"  - Corr ≥ top_X line: {line_colors['corr_line']} (Magenta) → Green when inverted")
    print(f"  - Corr < top_X line: #00FFFF (Cyan) → Red when inverted")
    print()
    print("Images:")
    print(f"  - Main colormap: {cmap_main}")
    print(f"  - Saliency colormap: {cmap_saliency}")
    print()
    print("Text and axes:")
    print(f"  - Text color: {text_color} (Black) → White when inverted")
    print(f"  - Edge color: {edge_color} (Black) → White when inverted")
    print()
    print("Saved as 'inverted_colors_showcase.png'")

if __name__ == "__main__":
    test_inverted_colors() 