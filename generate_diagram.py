
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_architecture():
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis('off')

    # Styles
    box_props = dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='black', linewidth=1.5)
    arrow_props = dict(arrowstyle='->', lw=1.5)

    def draw_box(x, y, w, h, text, color='#f0f0f0'):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2", 
                                      linewidth=1, edgecolor='black', facecolor=color)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=10, wrap=True)
        return (x + w/2, y + h/2) # Return center
    
    def draw_arrow(start, end):
        ax.annotate('', xy=end, xytext=start, arrowprops=arrow_props)
    
    # Input
    cx1, cy1 = draw_box(10, 55, 20, 10, "Input Satellite\nVideo", '#e1f5fe')
    
    # Preprocessing
    cx2, cy2 = draw_box(40, 55, 20, 10, "Preprocessing\n(Bilateral Filter)", '#fff9c4')
    draw_arrow((cx1+10, cy1), (cx2-10, cy2))
    
    # Optimization Block
    opt_rect = patches.Rectangle((35, 25), 30, 25, linewidth=1, edgecolor='blue', facecolor='none', linestyle='--')
    ax.add_patch(opt_rect)
    ax.text(50, 48, "Optimization Core", ha='center', color='blue', fontsize=9)
    
    cx3, cy3 = draw_box(40, 35, 20, 10, "Global Optimization\n(CIWP-PSO)", '#ffccbc')
    draw_arrow((cx2, cy2-5), (cx3, cy3+5))

    cx4, cy4 = draw_box(40, 15, 20, 10, "Local Refinement\n(Simulated Annealing)", '#ffccbc')
    draw_arrow((cx3, cy3-5), (cx4, cy4+5))

    # Segmentation
    cx5, cy5 = draw_box(70, 15, 20, 10, "Segmentation\nLabels", '#c8e6c9')
    draw_arrow((cx4+10, cy4), (cx5-10, cy5))

    # Temporal
    cx6, cy6 = draw_box(70, 35, 20, 10, "Temporal\nConsistency", '#d1c4e9')
    draw_arrow((cx5, cy5+5), (cx6, cy6-5))

    # Output
    cx7, cy7 = draw_box(70, 55, 20, 10, "Final Segmented\nVideo", '#e1f5fe')
    draw_arrow((cx6, cy6+5), (cx7, cy7-5))

    # Quantum Module
    q_rect = patches.Rectangle((5, 15), 25, 30, linewidth=1, edgecolor='purple', facecolor='none', linestyle=':')
    ax.add_patch(q_rect)
    ax.text(17.5, 43, "Quantum Module", ha='center', color='purple', fontsize=9)
    
    cx8, cy8 = draw_box(7.5, 30, 20, 10, "Quantum Connector\n(IBM Qiskit)", '#e1bee7')
    
    # Connect Quantum to main flow (conceptual link)
    ax.annotate('', xy=(cx3-10, cy3), xytext=(cx8+10, cy8), 
                arrowprops=dict(arrowstyle='->', lw=1.5, ls='dashed', color='purple'))
    ax.text(32, 32, "Hybrid\nDemo", fontsize=8, color='purple')

    plt.title("QUASAR System Architecture", fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig('architecture.png', dpi=300, bbox_inches='tight')
    print("Architecture diagram saved to architecture.png")

if __name__ == "__main__":
    draw_architecture()
