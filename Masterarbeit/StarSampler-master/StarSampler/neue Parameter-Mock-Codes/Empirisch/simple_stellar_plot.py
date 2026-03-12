import numpy as np
import matplotlib.pyplot as plt

def plot_stellar_positions_2d(positions, sample_size, r_pl=1.0, save_path=None):
    """
    Einfacher 2D Plot der stellaren Positionen in der Beobachtungsebene
    
    Parameters:
    -----------
    positions : array_like, shape (3, N)
        3D Positionen [x, y, z] in kpc aus samples[:3]
    sample_size : int
        Anzahl der Sterne für Titel
    save_path : str, optional
        Pfad zum Speichern
    """
    
    # Extrahiere x, y Koordinaten (Projektionsebene)
    x = positions[0]  # x-Koordinaten
    y = positions[1]  # y-Koordinaten
    
    # Berechne projizierte Radien für Farbcodierung
    r_proj = np.sqrt(x**2 + y**2)
    
    # Erstelle Plot
    plt.figure(figsize=(8, 8))
    
    # Scatter plot eingefärbt nach projiziertem Radius
    scatter = plt.scatter(x, y, c=r_proj, s=3, alpha=0.7, cmap='viridis', edgecolors='none')
    
    # Füge Kreise für charakteristische Radien hinzu
    if len(r_proj) > 0:
        # Half-light radius (Median)
        r_half = np.median(r_proj)
        circle_half = plt.Circle((0, 0), r_half, fill=False, color='red', 
                               linestyle='--', linewidth=2, alpha=0.8)
        plt.gca().add_patch(circle_half)
        
        # Plummer-Radius
        circle_pl = plt.Circle((0, 0), r_pl, fill=False, color='orange', 
                             linestyle=':', linewidth=1.5, alpha=0.6)
        plt.gca().add_patch(circle_pl)
    
    # Formatierung
    plt.xlabel('x [kpc]', fontsize=14)
    plt.ylabel('y [kpc]', fontsize=14)
    plt.title(f'Stellar Positions - Sample {sample_size} stars', 
              fontsize=16)
    
    # Colorbar
    cbar = plt.colorbar(scatter, shrink=0.8)
    cbar.set_label('$R_{proj}$ [kpc]', fontsize=12)
    
    # Equal aspect ratio
    plt.axis('equal')
    
    # Grid
    plt.grid(True, alpha=0.3)
    
    # Legend für Kreise
    if len(r_proj) > 0:
        plt.plot([], [], 'r--', linewidth=2, label=f'$R_{{50}}$ = {r_half:.2f} kpc')
        plt.legend(loc='upper right')
    
    # Statistiken als Text
    if len(r_proj) > 0:
        stats_text = f'N = {len(x)}\n'
        stats_text += f'$R_{{proj}}$ range: {r_proj.min():.2f} - {r_proj.max():.2f} kpc\n'
        stats_text += f'$\\langle R_{{proj}} \\rangle$ = {r_proj.mean():.2f} kpc'
        
        plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
                verticalalignment='top', fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot gespeichert: {save_path}")
        plt.close()
    else:
        plt.show()
