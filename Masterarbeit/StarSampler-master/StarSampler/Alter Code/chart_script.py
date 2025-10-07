# Create a comprehensive flowchart for J-factor calculation workflow
diagram_code = """
flowchart TD
    A[Stellar Data<br/>Positions & Velocities] --> B[Jeans Modeling<br/>Chang & Necib Method]
    B --> C{Model<br/>Converged?}
    C -->|No| B
    C -->|Yes| D[Extract DM Params<br/>ρ₀, r_s, γ]
    D --> E[Line-of-Sight Integral<br/>∫ ρ²√(s²+R²) ds]
    E --> F[Angular Integration<br/>Over Solid Angle Ω]
    F --> G[Unit Conversion<br/>to GeV²/cm⁵]
    G --> H[Bootstrap Sampling<br/>N=1000 iterations]
    H --> I[Uncertainty Calc<br/>Error Propagation]
    I --> J[Final J-factor<br/>with Error Bars]
    
    %% Add equation annotations
    E -.-> E1[ρ(r) = ρ₀/(r/r_s)^γ]
    F -.-> F1[J = ∫∫ ρ²dΩds]
    G -.-> G1[Convert M☉/pc³<br/>→ GeV²/cm⁵]
"""

# Create the mermaid diagram
png_path, svg_path = create_mermaid_diagram(diagram_code, 'j_factor_workflow.png', 'j_factor_workflow.svg')
print(f"Flowchart saved as: {png_path} and {svg_path}")