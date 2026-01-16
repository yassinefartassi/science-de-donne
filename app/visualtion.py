import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
	sys.path.insert(0, str(ROOT_DIR))

DATA_PATH = ROOT_DIR / "data" / "accidents_enriched.csv"
MODEL_PATH = ROOT_DIR / "models" / "risk_model.pkl"


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
	return pd.read_csv(DATA_PATH)


def _numeric_columns(df: pd.DataFrame) -> list[str]:
	return df.select_dtypes(include="number").columns.tolist()


def _categorical_columns(df: pd.DataFrame) -> list[str]:
	return df.select_dtypes(exclude="number").columns.tolist()


def _safe_sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
	if len(df) <= n:
		return df
	return df.sample(n, random_state=seed)


def render(df: pd.DataFrame | None = None) -> None:
	st.title("Visualisations")
	st.caption(
		"Dashboard de visualisations sur `data/accidents_enriched.csv` (tables, distributions, "
		"boîtes à moustaches, heatmaps, scatter, et arbre de décision)."
	)

	if df is None:
		if not DATA_PATH.exists():
			st.error(f"Fichier introuvable: {DATA_PATH}")
			return
		with st.spinner("Chargement du dataset..."):
			df = load_data()

	st.write(f"Taille dataset: **{len(df):,}** lignes × **{len(df.columns)}** colonnes")

	tabs = st.tabs(
		[
			"Table",
			"Distributions (num)",
			"Catégories",
			"Boîte à moustaches",
			"Scatter",
			"Heatmap (corr)",
			"Heatmap (missing)",
			"Arbre (modèle)",
		]
	)

	with tabs[0]:
		st.subheader("Aperçu du dataset")
		c1, c2, c3 = st.columns([2, 1, 1])
		with c1:
			columns = st.multiselect(
				"Colonnes à afficher",
				options=df.columns.tolist(),
				default=df.columns.tolist()[:12],
			)
		with c2:
			n_rows = st.slider("Lignes", min_value=10, max_value=1000, value=50, step=10)
		with c3:
			random_sample = st.checkbox("Échantillon aléatoire", value=False)

		view_df = df[columns] if columns else df
		if random_sample:
			st.dataframe(view_df.sample(min(n_rows, len(view_df)), random_state=42))
		else:
			st.dataframe(view_df.head(n_rows))

		st.subheader("Stats rapides")
		num_cols = _numeric_columns(df)
		cat_cols = _categorical_columns(df)
		st.write(
			f"Colonnes numériques: **{len(num_cols)}** | Colonnes catégorielles: **{len(cat_cols)}**"
		)
		st.dataframe(df.describe(include="all").transpose().head(25))

	with tabs[1]:
		st.subheader("Distributions (numériques)")
		num_cols = _numeric_columns(df)
		if not num_cols:
			st.info("Aucune colonne numérique détectée.")
		else:
			c1, c2, c3 = st.columns([2, 1, 1])
			with c1:
				default = "Traffic Volume" if "Traffic Volume" in num_cols else num_cols[0]
				col = st.selectbox("Colonne", options=num_cols, index=num_cols.index(default))
			with c2:
				bins = st.slider("Bins", min_value=10, max_value=200, value=50)
			with c3:
				sample_n = st.slider(
					"Échantillon (perf)", min_value=1000, max_value=50000, value=20000, step=1000
				)

			plot_df = _safe_sample(df[[col]].dropna(), sample_n)
			fig, ax = plt.subplots(figsize=(12, 4))
			ax.hist(plot_df[col].astype(float), bins=bins)
			ax.set_title(f"Histogramme: {col}")
			ax.set_xlabel(col)
			ax.set_ylabel("Count")
			st.pyplot(fig, clear_figure=True)

			fig, ax = plt.subplots(figsize=(12, 2))
			sns.boxplot(x=plot_df[col].astype(float), ax=ax)
			ax.set_title(f"Boxplot: {col}")
			st.pyplot(fig, clear_figure=True)

	with tabs[2]:
		st.subheader("Variables catégorielles")
		cat_cols = _categorical_columns(df)
		if not cat_cols:
			st.info("Aucune colonne catégorielle détectée.")
		else:
			c1, c2 = st.columns([2, 1])
			with c1:
				default = (
					"Weather Conditions" if "Weather Conditions" in cat_cols else cat_cols[0]
				)
				col = st.selectbox("Colonne", options=cat_cols, index=cat_cols.index(default))
			with c2:
				top_k = st.slider("Top catégories", min_value=5, max_value=50, value=15)

			vc = df[col].astype(str).value_counts().head(top_k)
			st.dataframe(vc.to_frame("count"))
			fig, ax = plt.subplots(figsize=(12, 5))
			sns.barplot(x=vc.values, y=vc.index, ax=ax)
			ax.set_title(f"Top {top_k}: {col}")
			ax.set_xlabel("Count")
			ax.set_ylabel(col)
			st.pyplot(fig, clear_figure=True)

	with tabs[3]:
		st.subheader("Boîte à moustaches (numérique par catégorie)")
		num_cols = _numeric_columns(df)
		if not num_cols:
			st.info("Aucune colonne numérique détectée.")
		else:
			preferred_group = [
				c
				for c in [
					"Time of Day",
					"Urban/Rural",
					"Road Type",
					"Weather Conditions",
					"Road Condition",
				]
				if c in df.columns
			]
			cat_choices = ["(aucun)"] + df.columns.tolist()

			c1, c2, c3 = st.columns([2, 2, 1])
			with c1:
				default_y = "Traffic Volume" if "Traffic Volume" in num_cols else num_cols[0]
				y_col = st.selectbox(
					"Y (numérique)", options=num_cols, index=num_cols.index(default_y)
				)
			with c2:
				default_x = preferred_group[0] if preferred_group else "(aucun)"
				x_col = st.selectbox(
					"X (catégorie)", options=cat_choices, index=cat_choices.index(default_x)
				)
			with c3:
				max_cats = st.slider("Max catégories", min_value=5, max_value=50, value=15)

			use_cols = [y_col] + ([x_col] if x_col != "(aucun)" else [])
			plot_df = df[use_cols].dropna()
			plot_df = _safe_sample(plot_df, 30000)

			if x_col != "(aucun)":
				top = plot_df[x_col].astype(str).value_counts().head(max_cats).index
				plot_df = plot_df[plot_df[x_col].astype(str).isin(top)]
				fig, ax = plt.subplots(figsize=(12, 5))
				sns.boxplot(data=plot_df, x=x_col, y=y_col, ax=ax)
				ax.set_title(f"{y_col} par {x_col}")
				ax.tick_params(axis="x", rotation=30)
				st.pyplot(fig, clear_figure=True)
			else:
				fig, ax = plt.subplots(figsize=(10, 3))
				sns.boxplot(data=plot_df, y=y_col, ax=ax)
				ax.set_title(y_col)
				st.pyplot(fig, clear_figure=True)

	with tabs[4]:
		st.subheader("Scatter (numérique vs numérique)")
		num_cols = _numeric_columns(df)
		if len(num_cols) < 2:
			st.info("Pas assez de colonnes numériques pour un scatter.")
		else:
			c1, c2, c3 = st.columns([2, 2, 1])
			with c1:
				x = st.selectbox("X", options=num_cols, index=0)
			with c2:
				y = st.selectbox("Y", options=num_cols, index=1)
			with c3:
				sample_n = st.slider(
					"Échantillon", min_value=1000, max_value=50000, value=20000, step=1000
				)

			plot_df = _safe_sample(df[[x, y]].dropna(), sample_n)
			fig, ax = plt.subplots(figsize=(10, 5))
			ax.scatter(
				plot_df[x].astype(float),
				plot_df[y].astype(float),
				s=8,
				alpha=0.35,
			)
			ax.set_title(f"Scatter: {x} vs {y}")
			ax.set_xlabel(x)
			ax.set_ylabel(y)
			st.pyplot(fig, clear_figure=True)

	with tabs[5]:
		st.subheader("Heatmap de corrélation (numérique)")
		num_df = df.select_dtypes(include="number")
		if num_df.shape[1] < 2:
			st.info("Pas assez de colonnes numériques pour une corrélation.")
		else:
			method = st.selectbox("Méthode", ["pearson", "spearman"], index=0)
			corr = num_df.corr(method=method).fillna(0)
			fig, ax = plt.subplots(figsize=(12, 8))
			sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
			ax.set_title(f"Corrélation ({method})")
			st.pyplot(fig, clear_figure=True)

	with tabs[6]:
		st.subheader("Heatmap valeurs manquantes")
		missing = df.isna().mean().sort_values(ascending=False)
		c1, c2 = st.columns([1, 2])
		with c1:
			top_k = st.slider(
				"Top colonnes (missing)",
				min_value=5,
				max_value=min(50, len(df.columns)),
				value=min(20, len(df.columns)),
			)
			st.dataframe(missing.to_frame("missing_rate").head(top_k))

		with c2:
			cols = missing.head(top_k).index.tolist()
			sample_rows = min(2500, len(df))
			miss_sample = df[cols].sample(sample_rows, random_state=42)
			fig, ax = plt.subplots(figsize=(12, 5))
			sns.heatmap(miss_sample.isna(), cbar=False, ax=ax)
			ax.set_title("Missingness (échantillon)")
			st.pyplot(fig, clear_figure=True)

	with tabs[7]:
		st.subheader("Visualisation de l'arbre (DecisionTreeClassifier)")
		st.caption("Affiche l'arbre si `models/risk_model.pkl` est un DecisionTreeClassifier")

		if not MODEL_PATH.exists():
			st.info("Modèle introuvable: models/risk_model.pkl")
		else:
			try:
				import joblib
				from sklearn.tree import plot_tree

				model = joblib.load(MODEL_PATH)
				model_type = type(model).__name__
				st.write(f"Modèle chargé: **{model_type}**")
				if model_type != "DecisionTreeClassifier":
					st.info("Le modèle n'est pas un DecisionTreeClassifier.")
				else:
					max_depth = st.slider(
						"Profondeur max", min_value=1, max_value=10, value=4
					)
					fig, ax = plt.subplots(figsize=(18, 8))
					plot_tree(model, max_depth=max_depth, filled=True, fontsize=7, ax=ax)
					st.pyplot(fig, clear_figure=True)
			except Exception as e:
				st.error(f"Erreur visualisation arbre: {e}")


if __name__ == "__main__":
	st.set_page_config(page_title="Visualisations", layout="wide")
	render()
