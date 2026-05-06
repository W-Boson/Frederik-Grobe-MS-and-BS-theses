import numpy as np
import pandas as pd
import os

# Exakte Funktions-/Variablennamen aus den Quelldateien:
# generalized_jeans_analysis_with_metallicity_part_1.py
from generalized_jeans_analysis_with_metallicity_part_1 import (
    load_keck_data,
    load_mmfs_data,
    GALAXY_CONFIG,
)
# jeans_metallicity_part_1.py
from jeans_metallicity_part_1 import (
    classify_metallicity_population,
    split_by_metallicity_populations,
    print_population_statistics,
)

# ── Konfiguration ─────────────────────────────────────────────────────────────
DATA_DIR     = os.path.join(os.path.dirname(__file__), "Galaxie-Daten")
OUTPUT_DIR   = "jeans_results"
N_POPULATIONS = 2
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Datensatz-Definitionen ────────────────────────────────────────────────────
# galaxy_key muss EXAKT mit den Keys in GALAXY_CONFIG uebereinstimmen.
# Wird durchgehend als eindeutiger Bezeichner verwendet –
# nie GALAXY_CONFIG[key]["name"], da Original und Mocks denselben Namen teilen.
FILES = {
    "ursa_minor"     : (os.path.join(DATA_DIR, "table_keck_v2.csv"),             "keck"),
    "ursa_minor_mock" : (os.path.join(DATA_DIR, "mock_keck_format_UMi.csv"),       "keck"),
    "ursa_minor_mock_2": (os.path.join(DATA_DIR, "two_pop_mock_UMi.csv"),            "keck"),
    "carina"        : (os.path.join(DATA_DIR, "MMFS_Spectroscopy_Carina.csv"),   "mmfs"),
    "carina_mock"    : (os.path.join(DATA_DIR, "mock_keck_format_Carina.csv"),    "keck"),
    "carina_mock_2"   : (os.path.join(DATA_DIR, "two_pop_mock_Carina.csv"),         "keck"),
    "fornax"        : (os.path.join(DATA_DIR, "MMFS_Spectroscopy_Fornax.csv"),   "mmfs"),
    "fornax_mock"    : (os.path.join(DATA_DIR, "mock_keck_format_Fornax.csv"),    "keck"),
    "fornax_mock_2"   : (os.path.join(DATA_DIR, "two_pop_mock_Fornax.csv"),         "keck"),
    "sculptor"      : (os.path.join(DATA_DIR, "MMFS_Spectroscopy_Sculptor.csv"), "mmfs"),
    "sculptor_mock"  : (os.path.join(DATA_DIR, "mock_keck_format_Sculptor.csv"),  "keck"),
    "sculptor_mock_2" : (os.path.join(DATA_DIR, "two_pop_mock_Sculptor.csv"),       "keck"),
    "sextans"       : (os.path.join(DATA_DIR, "MMFS_Spectroscopy_Sextans.csv"),  "mmfs"),
    "sextans_mock"   : (os.path.join(DATA_DIR, "mock_keck_format_Sextans.csv"),   "keck"),
    "draco"         : (os.path.join(DATA_DIR, "Draco_Walker2023_MMFS_Format.csv"),"mmfs"),
    "draco_mock"     : (os.path.join(DATA_DIR, "mock_keck_format_Draco.csv"),     "keck"),
}

# Lesbare Anzeigenamen – NUR fuer Konsolenausgabe, nie als Dateiname/Key
DISPLAY_NAMES = {
    "ursa_minor"     : "Ursa Minor (Original)",
    "ursa_minor_mock" : "Ursa Minor (Mock 1)",
    "ursa_minor_mock_2": "Ursa Minor (Mock 2)",
    "carina"        : "Carina (Original)",
    "carina_mock"    : "Carina (Mock 1)",
    "carina_mock_2"   : "Carina (Mock 2)",
    "fornax"        : "Fornax (Original)",
    "fornax_mock"    : "Fornax (Mock 1)",
    "fornax_mock_2"   : "Fornax (Mock 2)",
    "sculptor"      : "Sculptor (Original)",
    "sculptor_mock"  : "Sculptor (Mock 1)",
    "sculptor_mock_2" : "Sculptor (Mock 2)",
    "sextans"       : "Sextans (Original)",
    "sextans_mock"   : "Sextans (Mock 1)",
    "draco"         : "Draco (Original)",
    "draco_mock"     : "Draco (Mock 1)",
}


def load_data(galaxy_key, file_path, data_format):
    """Laedt einen Datensatz und gibt das data-Dict zurueck."""
    if data_format == "keck":
        return load_keck_data(file_path, galaxy_key)
    elif data_format == "mmfs":
        return load_mmfs_data(file_path, galaxy_key)
    else:
        raise ValueError(f"Unbekanntes Format: {data_format}")


def compute_populations(galaxy_key, data, n_populations=2):
    """
    Fuehrt nur die GMM-Populationstrennung durch – kein Jeans-Fit.
    Gibt (populations_dict, boundaries_list, met_info_dict) zurueck.
    """
    feh     = data.get("feh")
    feh_err = data.get("feh_error")

    if feh is None or np.all(np.isnan(feh)):
        print(f"  Keine FeH-Daten – uebersprungen.")
        return None, None, None

    n_valid = int(np.sum(~np.isnan(feh)))
    print(f"  {n_valid} Sterne mit FeH-Messung")

    # Populationsgrenzen + Klassifikation (adaptiv via GMM)
    met_info = classify_metallicity_population(
        feh, feh_err,
        adaptive=True,
        n_populations=n_populations,
        print_stats=True,
    )

    boundaries = met_info.get("boundaries", {}).get("values", [])

    # Boolean-Masken pro Population
    populations = split_by_metallicity_populations(
        data, adaptive=True, n_populations=n_populations
    )

    if populations:
        # galaxy_key als Anzeigename: verhindert, dass gleiche config-Namen
        # Original vs. Mock in der Ausgabe verwechseln
        print_population_statistics(
            populations,
            galaxy_name=DISPLAY_NAMES.get(galaxy_key, galaxy_key),
            prefix="  ",
        )

    return populations, boundaries, met_info


def main():
    summary_rows = []
    masks_dict   = {}

    for galaxy_key, (file_path, data_format) in FILES.items():
        if not os.path.exists(file_path):
            print(f"[SKIP] {galaxy_key}: Datei nicht gefunden ({file_path})")
            continue

        display_name = DISPLAY_NAMES.get(galaxy_key, galaxy_key)
        print(f"\n{'='*60}")
        print(f"  {display_name}  [key: {galaxy_key}]  ({data_format})")
        print(f"{'='*60}")

        try:
            data = load_data(galaxy_key, file_path, data_format)
        except Exception as e:
            print(f"  [ERROR] Laden fehlgeschlagen: {e}")
            continue

        populations, boundaries, met_info = compute_populations(
            galaxy_key, data, n_populations=N_POPULATIONS
        )

        if populations is None:
            continue

        feh = data.get("feh", np.array([]))
        boundaries_str = ", ".join(f"{b:.3f}" for b in boundaries) if boundaries else "N/A"

        for pop_id, pop_info in sorted(populations.items()):
            mask = pop_info.get("mask", np.zeros(len(feh), dtype=bool))

            # Schluessel im npz: immer galaxy_key (eindeutig), nie config-Name
            npz_key = f"{galaxy_key}_pop{pop_id}"
            masks_dict[npz_key] = mask

            summary_rows.append({
                "galaxy_key"   : galaxy_key,       # eindeutiger Key
                "display_name" : display_name,      # nur zur Lesbarkeit
                "data_format"  : data_format,
                "pop_id"       : pop_id,
                "label"        : pop_info.get("label",      f"Pop {pop_id}"),
                "n_stars"      : pop_info.get("n_stars",    int(np.sum(mask))),
                "fraction"     : round(pop_info.get("fraction",   np.nan), 4),
                "feh_mean"     : round(pop_info.get("feh_mean",   np.nan), 4),
                "feh_median"   : round(pop_info.get("feh_median", np.nan), 4),
                "feh_std"      : round(pop_info.get("feh_std",    np.nan), 4),
                "feh_min"      : round(pop_info.get("feh_min",    np.nan), 4),
                "feh_max"      : round(pop_info.get("feh_max",    np.nan), 4),
                "boundary_type": met_info.get("boundaries", {}).get("type", "N/A"),
                "boundaries"   : boundaries_str,
                "assignment"   : pop_info.get("assignment", "boundary"),
                "npz_key"      : npz_key,           # direkter Verweis auf Maske
            })

    # ── CSV speichern ─────────────────────────────────────────────────────────
    df = pd.DataFrame(summary_rows)
    csv_path = os.path.join(OUTPUT_DIR, "populations_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n✓ CSV gespeichert: {csv_path}  ({len(df)} Zeilen)")
    print(df[["galaxy_key", "display_name", "pop_id", "n_stars", "feh_mean", "boundaries"]].to_string(index=False))

    # ── Masken speichern ──────────────────────────────────────────────────────
    # Schluessel: "<galaxy_key>_pop<id>", z.B. "ursaminormock2_pop0"
    # Laden: masks = np.load("jeans_results/populations_masks.npz")
    #        mask  = masks["sculptor_pop1"]
    npz_path = os.path.join(OUTPUT_DIR, "populations_masks.npz")
    np.savez(npz_path, **masks_dict)
    print(f"✓ Masken gespeichert: {npz_path}")
    print(f"  Verfuegbare Keys: {sorted(masks_dict.keys())}")

    print("\n──── Fertig ────")


if __name__ == "__main__":
    main()
