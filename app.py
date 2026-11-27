import streamlit as st

# La configuration Streamlit doit impérativement être la première instruction
st.set_page_config(page_title="DDoS Shield AI - Monitor", layout="wide", page_icon="🛡️")

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px

# --- CONSTANTES & CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ModeConfig:
    label: str
    models_dir: Path
    ref_data: Path
    scaler_dir: Path
    safe_labels: Tuple[str, ...]


MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
# Liste des 77 features attendues (identique pour tous les modes).
FEATURES_FILE = MODELS_DIR / "feature_columns.json"

MODE_CONFIGS: Dict[str, ModeConfig] = {
    "Détection Binaire": ModeConfig(
        label="Binaire",
        models_dir=MODELS_DIR / "binary_standard",
        ref_data=DATA_DIR / "processed" / "X_train.csv",
        scaler_dir=MODELS_DIR / "binary_standard",
        safe_labels=("0", 0, "normal", "benign", "benign_traffic"),
    ),
    "Détection Binaire equilibrée": ModeConfig(
        label="Binaire equilibrée",
        models_dir=MODELS_DIR / "binary_balanced",
        ref_data=DATA_DIR / "processed_eq" / "X_train.csv",
        scaler_dir=MODELS_DIR / "binary_balanced",
        safe_labels=("0", 0, "normal", "benign", "benign_traffic"),
    ),
    "Détection Binaire (Pondérée)": ModeConfig(
        label="Binaire pondérée",
        models_dir=MODELS_DIR / "binary_weighted",
        ref_data=DATA_DIR / "processed_class_weights" / "X_train.csv",
        scaler_dir=MODELS_DIR / "binary_weighted",
        safe_labels=("0", 0, "normal", "benign", "benign_traffic"),
    ),
}


# --- FONCTIONS UTILITAIRES ---
@st.cache_data(show_spinner=False)
def get_reference_columns(path_csv: Path) -> List[str]:
    """Retourne la liste des colonnes d'entraînement attendues.

    Lit l'en-tête du X_train.csv du mode s'il existe, sinon models/feature_columns.json.
    """
    if path_csv.exists():
        try:
            return pd.read_csv(path_csv, nrows=0).columns.tolist()
        except Exception:  # pylint: disable=broad-except
            pass
    if FEATURES_FILE.exists():
        try:
            return json.loads(FEATURES_FILE.read_text(encoding="utf-8"))
        except Exception:  # pylint: disable=broad-except
            return []
    return []


def _list_pickled_files(directory: Path) -> List[Path]:
    if not directory.exists():
        return []
    candidates: List[Path] = []
    for pattern in ("*.pkl", "*.joblib"):
        candidates.extend(directory.glob(pattern))
    return sorted(set(candidates))


def find_model_file(directory: Path, keywords: List[str]) -> Optional[Path]:
    """Tente de trouver un modèle correspondant aux mots-clés puis se rabat sur n'importe quel .pkl/.joblib."""
    files = _list_pickled_files(directory)
    keyword_files = [
        f
        for kw in keywords
        for f in files
        if kw.lower() in f.name.lower() and "scaler" not in f.name.lower()
    ]
    if keyword_files:
        return keyword_files[0]
    fallback = [f for f in files if "scaler" not in f.name.lower()]
    return fallback[0] if fallback else None


def find_scaler_file(directory: Path) -> Optional[Path]:
    files = _list_pickled_files(directory)
    for f in files:
        if "scaler" in f.name.lower():
            return f
    return None


def robust_preprocess(
    user_df: pd.DataFrame,
    expected_cols: List[str],
    scaler_path: Optional[Path],
) -> Tuple[pd.DataFrame, List[str]]:
    """Nettoie/ aligne les données utilisateur tout en conservant un journal d'actions."""
    logs: List[str] = []
    df = user_df.copy()

    # 1. Nettoyage des colonnes
    df.columns = df.columns.astype(str).str.strip()
    df = df.loc[:, ~df.columns.duplicated()]
    drop_cols = [c for c in df.columns if c.lower().startswith("unnamed") or c.lower() in {"label", "attack"}]
    if drop_cols:
        df = df.drop(columns=drop_cols, errors="ignore")
        logs.append(f"Colonnes ignorées: {', '.join(drop_cols)}")

    # 2. Alignement des colonnes
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        for col in missing:
            df[col] = 0
        logs.append(f"Ajout de {len(missing)} colonnes manquantes (valeur 0).")

    df = df[expected_cols]

    # 3. Typage + sanitation
    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)

    # 4. Scaling (uniquement pour la Régression Logistique, seule entraînée sur des données normalisées)
    if scaler_path and scaler_path.exists():
        try:
            scaler = joblib.load(scaler_path)
            df = pd.DataFrame(scaler.transform(df.values), columns=expected_cols)
            logs.append(f"Scaler appliqué: {scaler_path.name}")
        except Exception as exc:  # pylint: disable=broad-except
            logs.append(f"Impossible d'appliquer le scaler ({exc}).")
    else:
        logs.append("Pas de normalisation (modèle à base d'arbres).")

    return df, logs


def summarize_predictions(preds: np.ndarray, safe_labels: Tuple[str, ...]) -> Tuple[int, int, int, np.ndarray]:
    preds_str = pd.Series(preds).astype(str).str.lower().str.strip()
    safe_set = {str(lbl).lower().strip() for lbl in safe_labels}
    attacks_mask = ~preds_str.isin(safe_set)
    total = len(preds)
    attacks = int(attacks_mask.sum())
    safe = total - attacks
    return total, safe, attacks, attacks_mask.to_numpy()


# --- INTERFACE UTILISATEUR ---
st.sidebar.header("🎛️ Panneau de contrôle")
mode_name = st.sidebar.selectbox("Mode d'analyse", list(MODE_CONFIGS.keys()))
config = MODE_CONFIGS[mode_name]

algo_choice = st.sidebar.radio(
    "Famille d'algorithme",
    ["Random Forest", "Decision Tree", "Logistic Regression"],
)
KEYWORDS = {
    "Random Forest": ["forest", "rf"],
    "Decision Tree": ["tree", "dt"],
    "Logistic Regression": ["logistic", "lr", "regression"],
}

st.sidebar.markdown("---")
st.sidebar.info(
    "📁 Dossier modèles :\n"
    f"`{config.models_dir}`"
)

st.title(f"🛡️ DDoS Shield – {config.label}")
st.caption("Analysez vos flux réseau en quelques secondes.")

reference_cols = get_reference_columns(config.ref_data)
if not reference_cols:
    st.error(f"Impossible de charger les colonnes de référence (`{config.ref_data}` ou `{FEATURES_FILE}`).")
    st.stop()

with st.expander("📥 Télécharger un template CSV"):
    template = pd.DataFrame(columns=reference_cols)
    st.download_button(
        "Télécharger template_ddos.csv",
        data=template.to_csv(index=False).encode("utf-8"),
        mime="text/csv",
    )

uploaded = st.file_uploader("📂 Importer un CSV de logs réseau", type=["csv"])

if uploaded is None:
    st.info("Chargez un fichier pour lancer l'analyse.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded, low_memory=False)
except Exception as exc:  # pylint: disable=broad-except
    st.error(f"Impossible de lire le fichier: {exc}")
    st.stop()

st.subheader("1️⃣ Aperçu des données")
st.dataframe(raw_df.head(5))

if st.button("🔍 Lancer l'analyse", type="primary"):
    # 1. Modèle + scaler
    with st.spinner("Recherche des artefacts disponibles..."):
        model_path = find_model_file(config.models_dir, KEYWORDS[algo_choice])
        # Seule la Régression Logistique a été entraînée sur des données normalisées (voir notebooks).
        scaler_path = find_scaler_file(config.scaler_dir) if algo_choice == "Logistic Regression" else None

        if model_path is None:
            st.error("❌ Aucun modèle compatible trouvé.")
            st.code("\n".join(p.name for p in _list_pickled_files(config.models_dir)) or "(dossier vide)")
            st.stop()

        model = joblib.load(model_path)

    # 2. Prétraitement
    with st.spinner("Prétraitement des données en cours..."):
        prepared_df, prep_logs = robust_preprocess(raw_df, reference_cols, scaler_path)

    # 3. Inférence
    with st.spinner("Inférence en cours..."):
        try:
            predictions = model.predict(prepared_df)
        except Exception as exc:  # pylint: disable=broad-except
            st.error(f"Erreur pendant l'inférence: {exc}")
            st.stop()

    total, safe_count, attack_count, attack_mask = summarize_predictions(predictions, config.safe_labels)
    results = raw_df.copy()
    results["Prediction"] = predictions
    attacks_df = results[attack_mask]

    # 4. Résultats
    st.divider()
    st.subheader("2️⃣ Résultats du diagnostic")
    col_total, col_safe, col_attack = st.columns(3)
    col_total.metric("Paquets analysés", f"{total:,}")
    col_safe.metric("Trafic sain", f"{safe_count:,}", f"{(safe_count / total * 100 if total else 0):.1f}%")
    col_attack.metric("Menaces", f"{attack_count:,}", f"{(attack_count / total * 100 if total else 0):.1f}%")

    fig = px.pie(
        names=["Sain", "Attaque"],
        values=[safe_count, attack_count],
        color_discrete_sequence=["#2ca02c", "#d62728"],
        hole=0.35,
    )
    st.plotly_chart(fig, width="stretch")

    if attack_count == 0:
        st.success("✅ Aucun trafic malveillant détecté.")
    else:
        st.error(f"🚨 {attack_count} menaces détectées !")
        st.dataframe(attacks_df)
        st.download_button(
            "📥 Exporter la liste des menaces",
            data=attacks_df.to_csv(index=False).encode("utf-8"),
            file_name="menaces_detectees.csv",
            mime="text/csv",
        )

    # 5. Journal technique
    with st.expander("🛠️ Journal technique"):
        st.write("**Mode:**", mode_name)
        st.write("**Algorithme:**", algo_choice)
        st.write("**Modèle utilisé:**", model_path.name)
        st.write("**Scaler utilisé:**", scaler_path.name if scaler_path else "Aucun")
        st.write("**Logs preprocessing:**")
        for log in prep_logs:
            st.write("-", log)
        st.write("**Colonnes (référence):**", len(reference_cols))
        st.write("**Dimensions brut → prétraité:**", raw_df.shape, "→", prepared_df.shape)
        st.write("**Fichiers disponibles:**")
        st.code("\n".join(p.name for p in _list_pickled_files(config.models_dir)) or "(dossier vide)")
