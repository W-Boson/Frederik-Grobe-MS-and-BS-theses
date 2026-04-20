# ============================================================
# NEUE FUNKTIONEN FÜR POPULATIONSBASIERTE JEANS-ANALYSE
# ============================================================
# Füge diese Funktionen zu jeans_metallicity.py hinzu

def combine_population_results(pop_results, method='evidence'):
    """
    Kombiniere Jeans-Analyse Ergebnisse von mehreren Populationen.
    
    Parameters
    ----------
    pop_results : dict
        Von analyze_populations_separately() 
        {pop_id: {'pop_info': {...}, 'fit_result': OptimizeResult, ...}}
    
    method : str
        'evidence' - Bayesian evidence weighting (log-likelihood)
        'population' - Gewichtung nach Sternanzahl
        'equal' - Gleichgewichte alle Populationen
    
    Returns
    -------
    dict : Combined results with weighted parameters
    """
    
    if len(pop_results) == 0:
        raise ValueError("No population results to combine!")
    
    pop_ids = sorted(pop_results.keys())
    n_pops = len(pop_ids)
    
    # Extract parameters from each population
    rho0_list = []
    rs_list = []
    gamma_list = []
    beta_list = []
    logL_list = []
    n_stars_list = []
    
    for pop_id in pop_ids:
        res = pop_results[pop_id]['fit_result']
        pop_info = pop_results[pop_id]['pop_info']
        
        # Convert parameters to physical space
        rho0, rs, gamma, beta = to_physical_space(res.x)
        
        rho0_list.append(rho0)
        rs_list.append(rs)
        gamma_list.append(gamma)
        beta_list.append(beta)
        logL_list.append(res.fun)  # Negative log-likelihood
        n_stars_list.append(pop_info['n_stars'])
    
    # Calculate weights based on method
    if method == 'evidence':
        # Higher likelihood = better fit = higher weight
        logL_array = np.array(logL_list)
        # Convert negative log-likelihood to evidence
        # exp(-logL) gives unnormalized posterior probability
        evidence_weights = np.exp(-logL_array)
        weights = evidence_weights / np.sum(evidence_weights)
        
        print(f"\n⚖️ EVIDENCE-WEIGHTED COMBINATION:")
        print(f" Using negative log-likelihoods (lower is better)")
        
    elif method == 'population':
        # Weight by number of stars
        n_stars_array = np.array(n_stars_list)
        weights = n_stars_array / np.sum(n_stars_array)
        
        print(f"\n⚖️ POPULATION-WEIGHTED COMBINATION:")
        print(f" Using star counts per population")
        
    elif method == 'equal':
        # Equal weight
        weights = np.ones(n_pops) / n_pops
        
        print(f"\n⚖️ EQUAL-WEIGHTED COMBINATION:")
        print(f" All populations weighted equally")
    
    else:
        raise ValueError(f"Unknown combination method: {method}")
    
    # Print weights
    for pop_id, w, logL, n_stars in zip(pop_ids, weights, logL_list, n_stars_list):
        print(f" Pop {pop_id}: w={w:.3f} (logL={logL:.2f}, N={n_stars})")
    
    # Compute weighted averages
    rho0_combined = np.sum(np.array(rho0_list) * weights)
    rs_combined = np.sum(np.array(rs_list) * weights)
    gamma_combined = np.sum(np.array(gamma_list) * weights)
    beta_combined = np.sum(np.array(beta_list) * weights)
    
    # Error propagation (standard error of weighted mean)
    rho0_std = np.sqrt(np.sum(weights * (np.array(rho0_list) - rho0_combined)**2))
    rs_std = np.sqrt(np.sum(weights * (np.array(rs_list) - rs_combined)**2))
    gamma_std = np.sqrt(np.sum(weights * (np.array(gamma_list) - gamma_combined)**2))
    beta_std = np.sqrt(np.sum(weights * (np.array(beta_list) - beta_combined)**2))
    
    return {
        'method': method,
        'n_populations': n_pops,
        'weights': dict(zip(pop_ids, weights)),
        'rho0': rho0_combined,
        'rho0_std': rho0_std,
        'rs': rs_combined,
        'rs_std': rs_std,
        'gamma': gamma_combined,
        'gamma_std': gamma_std,
        'beta': beta_combined,
        'beta_std': beta_std,
        'individual_rho0': dict(zip(pop_ids, rho0_list)),
        'individual_rs': dict(zip(pop_ids, rs_list)),
        'individual_gamma': dict(zip(pop_ids, gamma_list)),
        'individual_beta': dict(zip(pop_ids, beta_list)),
        'individual_logL': dict(zip(pop_ids, logL_list)),
    }


def print_combined_results_table(pop_results, combined_results, galaxy_name='Galaxy'):
    """
    Erstelle schöne Vergleichstabelle aller Populationen + Combined.
    
    Parameters
    ----------
    pop_results : dict
        Population-spezifische Fitresultate
    
    combined_results : dict
        Von combine_population_results()
    
    galaxy_name : str
        Name der Galaxie für Header
    """
    
    print(f"\n{'='*100}")
    print(f"📊 JEANS ANALYSIS RESULTS BY POPULATION: {galaxy_name}")
    print(f"{'='*100}\n")
    
    # Tabellen-Header
    print(f"{'Pop':<6} {'[Fe/H]':<12} {'Stars':<8} {'log10(ρ₀)':<14} {'rs [kpc]':<12} {'γ':<10} {'β':<10}")
    print(f"{'-'*100}")
    
    # Individual populations
    pop_ids = sorted(pop_results.keys())
    for pop_id in pop_ids:
        pop_info = pop_results[pop_id]['pop_info']
        fit_result = pop_results[pop_id]['fit_result']
        
        rho0, rs, gamma, beta = to_physical_space(fit_result.x)
        
        feh_mean = pop_info['feh_mean']
        n_stars = pop_info['n_stars']
        log10_rho0 = np.log10(rho0)
        
        print(f"{pop_id:<6.0f} {feh_mean:<12.3f} {n_stars:<8.0f} {log10_rho0:<14.3f} {rs:<12.3f} {gamma:<10.3f} {beta:<10.3f}")
    
    # Combined results
    print(f"{'-'*100}")
    print(f"{'COMB':<6} {'-':<12} {'(all)':<8} {np.log10(combined_results['rho0']):<14.3f} {combined_results['rs']:<12.3f} {combined_results['gamma']:<10.3f} {combined_results['beta']:<10.3f}")
    print(f"{'('+combined_results['method']+')':<6} {'-':<12} {'-':<8} {'±'+f\"{combined_results['rho0_std']:.2e}\":<14} {'±'+f\"{combined_results['rs_std']:.3f}\":<12} {'±'+f\"{combined_results['gamma_std']:.3f}\":<10} {'±'+f\"{combined_results['beta_std']:.3f}\":<10}")
    
    print(f"\n{'='*100}\n")
    
    # Statistics
    print(f"📈 COMBINATION STATISTICS:\n")
    print(f" Method: {combined_results['method'].upper()}")
    
    print(f"\n Population Weights:")
    for pop_id, w in combined_results['weights'].items():
        print(f"  Pop {pop_id}: {w:.1%}")
    
    print(f"\n Parameter Ranges (min - max across populations):")
    rho0_list = list(combined_results['individual_rho0'].values())
    rs_list = list(combined_results['individual_rs'].values())
    gamma_list = list(combined_results['individual_gamma'].values())
    beta_list = list(combined_results['individual_beta'].values())
    
    print(f"  log10(ρ₀): {np.log10(min(rho0_list)):.3f} - {np.log10(max(rho0_list)):.3f}")
    print(f"  rs:        {min(rs_list):.3f} - {max(rs_list):.3f} kpc")
    print(f"  γ:         {min(gamma_list):.3f} - {max(gamma_list):.3f}")
    print(f"  β:         {min(beta_list):.3f} - {max(beta_list):.3f}")
    
    # Delta from combined
    print(f"\n Deviations from combined result (%):")
    for pop_id in pop_ids:
        rho0_delta = 100 * (combined_results['individual_rho0'][pop_id] - combined_results['rho0']) / combined_results['rho0']
        rs_delta = 100 * (combined_results['individual_rs'][pop_id] - combined_results['rs']) / combined_results['rs']
        gamma_delta = 100 * (combined_results['individual_gamma'][pop_id] - combined_results['gamma']) / combined_results['gamma']
        beta_delta = 100 * (combined_results['individual_beta'][pop_id] - combined_results['beta']) / combined_results['beta']
        
        print(f"  Pop {pop_id}: Δlog10(ρ₀)={rho0_delta:+.1f}%, Δrs={rs_delta:+.1f}%, Δγ={gamma_delta:+.1f}%, Δβ={beta_delta:+.1f}%")


def analyze_populations_with_combination(data, galaxy_key, config, fit_dark_matter, 
                                          n_populations=2, combination_method='evidence',
                                          plot=True):
    """
    COMPLETE WORKFLOW: Analyse Populationen separat und kombiniere.
    
    Parameters
    ----------
    data : dict
        Daten mit 'feh' Key
    
    galaxy_key : str
        Galaxy identifier
    
    config : dict
        Galaxy configuration
    
    fit_dark_matter : callable
        Jeans fitting function
    
    n_populations : int
        Anzahl der zu findenden Populationen
    
    combination_method : str
        'evidence', 'population', 'equal'
    
    plot : bool
        Generate plots?
    
    Returns
    -------
    dict : Combined results + metadata
    """
    
    print(f"\n{'='*80}")
    print(f"🔬 POPULATION-BASED JEANS ANALYSIS: {config['name']}")
    print(f"{'='*80}\n")
    
    # SCHRITT 1: Metallicity Analyse
    print("SCHRITT 1: Metallicity-Analyse")
    print("-" * 80)
    
    if 'feh' not in data or np.all(np.isnan(data['feh'])):
        raise ValueError("No [Fe/H] data available!")
    
    met_info = classify_metallicity_population(data['feh'], data.get('feh_error'))
    print(f"✅ [Fe/H] statistics:")
    print(f"   Total stars: {met_info['n_total']}")
    print(f"   With [Fe/H]: {met_info['n_measured']}")
    print(f"   Range: [{met_info['feh_min']:.2f}, {met_info['feh_max']:.2f}]")
    print(f"   Median: {met_info['feh_median']:.2f}")
    
    # SCHRITT 2: Find populations
    print(f"\nSCHRITT 2: Find {n_populations} adaptive populations")
    print("-" * 80)
    
    populations = split_by_metallicity_populations(
        data, 
        adaptive=True, 
        n_populations=n_populations
    )
    
    if not populations or len(populations) == 0:
        raise ValueError("Could not identify populations!")
    
    print(f"✅ Found {len(populations)} populations:")
    print_population_statistics(populations, galaxy_name=config['name'])
    
    # SCHRITT 3: Plot population info
    if plot:
        print(f"\nGenerating diagnostic plots...")
        try:
            plot_population_spatial_distribution(data, populations, galaxy_name=config['name'])
            plot_population_kinematics(data, populations, galaxy_name=config['name'])
        except Exception as e:
            print(f"⚠️ Warning: Could not generate plots: {e}")
    
    # SCHRITT 4: Separate Jeans analysis
    print(f"\nSCHRITT 3: Separate Jeans analysis per population")
    print("-" * 80)
    
    pop_results = analyze_populations_separately(
        data, galaxy_key, populations,
        fit_func=fit_dark_matter,
        config=config
    )
    
    if not pop_results or len(pop_results) == 0:
        raise ValueError("No successful fits!")
    
    print(f"✅ Completed fits for {len(pop_results)} populations")
    
    # SCHRITT 5: Combine results
    print(f"\nSCHRITT 4: Combine results ({combination_method} weighting)")
    print("-" * 80)
    
    combined = combine_population_results(pop_results, method=combination_method)
    
    # SCHRITT 6: Print comparison table
    print(f"\nSCHRITT 5: Results comparison")
    print("-" * 80)
    
    print_combined_results_table(pop_results, combined, galaxy_name=config['name'])
    
    return {
        'metallicity_info': met_info,
        'populations': populations,
        'pop_results': pop_results,
        'combined_results': combined,
        'galaxy': config['name'],
        'combination_method': combination_method,
    }
