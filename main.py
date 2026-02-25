"""
Title: XAI-based Bond Strength Prediction Pipeline
Environment: Python 3.8+
Description: Machine learning framework for predicting bond strength between SFCB and concrete.
             Includes Genetic Algorithm (GA) optimization, SHAP analysis, and 3D PDPs.
"""

import os
import glob
import time
import random
import warnings
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import xgboost as xgb
import shap
import joblib
from joblib import Parallel, delayed

from matplotlib import cm
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import partial_dependence
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor
from sklearn.base import clone

warnings.filterwarnings('ignore')

# ==========================================
# 1. Global Configuration
# ==========================================
CONFIG = {
    'data_path': r'./data',  # Path to the dataset directory or specific file
    'random_seed': 999,
    'test_size': 0.2,
    'save_fig_dir': './Output_Figures', 
    'save_data_dir': './Output_Data'
}

# --- Core Settings ---
N_JOBS = -1  # Utilize all available CPU cores
FIG_WIDTH_CM = 15
FIG_WIDTH_IN = FIG_WIDTH_CM / 2.54

# --- Variable Mapping ---
VAR_MAPPING = {
    'Concrete axial compressive strength/MPa': r'$f_\mathrm{c}$',
    'SFCB diameter/mm': r'$D$',
    'Ratio of bond length to SFCB diameter': r'$l/d$',
    'Steel core diameter/mm': r'$d_\mathrm{s}$',
    'FRP thickness/mm': r'$t_\mathrm{f}$',
    'Sectional steel ratio': r'$\alpha_\mathrm{s}$',
    'Ratio of cover thickness to SFCB diameter': r'$c/d$',
    'SFCB elastic modulus/GPa': r'$E_1$',
    'SFCB yield strength/MPa': r'$f_\mathrm{y}$',
    'SFCB post-yield elastic modulus/GPa': r'$E_2$',
    'SFCB secondary stiffness ratio': r'$E_2/E_1$',
    'SFCB ultimate strength/MPa': r'$f_\mathrm{u}$',
    'Peak bond strength/MPa': r'$\tau_\mathrm{u}$'
}

# Axis labels with corresponding units
VAR_UNITS = {
    r'$f_\mathrm{c}$': r'$f_\mathrm{c}$ (MPa)',
    r'$D$': r'$D$ (mm)',
    r'$l/d$': r'$l/d$',
    r'$d_\mathrm{s}$': r'$d_\mathrm{s}$ (mm)',
    r'$t_\mathrm{f}$': r'$t_\mathrm{f}$ (mm)',
    r'$\alpha_\mathrm{s}$': r'$\alpha_\mathrm{s}$',
    r'$c/d$': r'$c/d$',
    r'$E_1$': r'$E_1$ (GPa)',
    r'$f_\mathrm{y}$': r'$f_\mathrm{y}$ (MPa)',
    r'$E_2$': r'$E_2$ (GPa)',
    r'$E_2/E_1$': r'$E_2/E_1$',
    r'$f_\mathrm{u}$': r'$f_\mathrm{u}$ (MPa)',
    r'$\tau_\mathrm{u}$': r'$\tau_\mathrm{u}$ (MPa)'
}

# --- Color Palette ---
PAPER_COLORS = {'DeepBlue': '#6883B2', 'LightBlue': '#B5C1DB', 'DeepRed': '#AF5652', 'PaleGreen': '#CBE6E1'}
custom_cmap = mcolors.LinearSegmentedColormap.from_list("PaperTheme",
                                                        [PAPER_COLORS['DeepBlue'], "#FFFFFF", PAPER_COLORS['DeepRed']])

# --- Font Settings ---
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 8,
    'axes.titlesize': 8,
    'axes.labelsize': 8,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'axes.unicode_minus': False,
    'axes.linewidth': 0.8,
    'figure.dpi': 300,
    'figure.figsize': (FIG_WIDTH_IN, FIG_WIDTH_IN * 0.8),
    'mathtext.fontset': 'stix',
    'svg.fonttype': 'none',
    'pdf.fonttype': 42
})

os.makedirs(CONFIG['save_fig_dir'], exist_ok=True)
os.makedirs(CONFIG['save_data_dir'], exist_ok=True)


# ==========================================
# 2. Data Processing
# ==========================================
def load_and_process_data(path_input):
    print("=" * 30)
    print("[Step 1] Loading Data...")
    filepath = path_input
    if os.path.isdir(path_input):
        found_files = glob.glob(os.path.join(path_input, "*.xlsx")) + \
                      glob.glob(os.path.join(path_input, "*.xls")) + \
                      glob.glob(os.path.join(path_input, "*.csv"))
        found_files = [f for f in found_files if not os.path.basename(f).startswith("~$")]
        if not found_files: 
            raise FileNotFoundError(f"No data files found in {path_input}")
        filepath = found_files[0]
    elif not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    try:
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)
    except Exception as e:
        raise ValueError(f"File reading error: {e}")

    # Drop 'No.' column if it exists
    if 'No.' in df.columns: 
        df = df.drop(columns=['No.'])

    # Map variable names
    new_columns = {}
    for col in df.columns:
        for k, v in VAR_MAPPING.items():
            if k in col:
                new_columns[col] = v
                break
    df = df.rename(columns=new_columns)

    # Force numeric conversion and drop NaNs
    for col in df.columns: 
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()

    target_col = df.columns[-1]
    feature_cols = df.columns[:-1]
    return df[feature_cols], df[target_col], df


def get_train_test_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=CONFIG['test_size'],
                                                        random_state=CONFIG['random_seed'])
    scaler = MinMaxScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def save_plot_and_data(fig, fig_name, data_dict=None, skip_tight_layout=False):
    path_png = os.path.join(CONFIG['save_fig_dir'], f"{fig_name}.png")
    path_svg = os.path.join(CONFIG['save_fig_dir'], f"{fig_name}.svg")  # Editable in AI
    path_pdf = os.path.join(CONFIG['save_fig_dir'], f"{fig_name}.pdf")  # Vector format

    path_xls = os.path.join(CONFIG['save_data_dir'], f"{fig_name}_data.xlsx")

    if not skip_tight_layout: plt.tight_layout()

    fig.savefig(path_png, dpi=300, bbox_inches='tight')
    fig.savefig(path_svg, format='svg', bbox_inches='tight')
    fig.savefig(path_pdf, format='pdf', bbox_inches='tight')
    plt.close(fig)

    if data_dict:
        with pd.ExcelWriter(path_xls) as writer:
            for sheet_name, df in data_dict.items():
                safe_name = sheet_name[:30].replace('/', '_').replace('\\', '_').replace('$', '').replace('{', '').replace('}', '').replace(' ', '')
                df.to_excel(writer, sheet_name=safe_name)
    print(f"  [Output] Saved: {fig_name}")


def calculate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if np.any(mask) else 0.0
    return {'R2': r2, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape}


# ==========================================
# 3. Basic Plotting
# ==========================================
def plot_fig1_distribution(df):
    print("\n[Step 2] Plotting Fig.1 (Data Distribution)...")
    features = df.columns
    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FIG_WIDTH_IN, 2.0 * n_rows))
    plt.subplots_adjust(hspace=0.6, wspace=0.3)
    axes = axes.flatten()

    for i, col in enumerate(features):
        sns.histplot(df[col], kde=True, ax=axes[i],
                     color=PAPER_COLORS['LightBlue'], edgecolor=PAPER_COLORS['DeepBlue'],
                     linewidth=0.8, line_kws={'color': PAPER_COLORS['DeepBlue'], 'linewidth': 1.5})
        unit_label = VAR_UNITS.get(col, col)
        axes[i].set_xlabel(unit_label, fontweight='bold')
        axes[i].set_ylabel('Count', fontweight='bold')
        axes[i].set_title("")
    for j in range(i + 1, len(axes)): axes[j].axis('off')
    save_plot_and_data(fig, "Fig.1_Data_Distribution", {'Data': df}, skip_tight_layout=True)


def plot_fig2_heatmap(df):
    print("[Step 3] Plotting Fig.2 (Correlation Heatmap)...")
    corr = df.corr(method='pearson')
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=custom_cmap,
                ax=ax, square=True, linewidths=0.5, cbar_kws={"shrink": .7},
                annot_kws={"size": 6})
    ax.set_title("")
    fig.text(0.5, 0.01, "Pearson Correlation Heatmap", ha='center', fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    save_plot_and_data(fig, "Fig.2_Correlation_Heatmap", {'Correlation': corr})


# ==========================================
# 4. Model Training (Multi-Core Enabled)
# ==========================================
def get_base_models():
    # [Optimization] Enable multi-threading for supported models
    models = {
        # [Key Fix] Use 'lbfgs' solver for MLP to ensure convergence on small datasets
        'MLP': MLPRegressor(
            hidden_layer_sizes=(100,),
            solver='lbfgs', 
            max_iter=10000,  
            random_state=CONFIG['random_seed']
        ),
        'KNN': KNeighborsRegressor(n_neighbors=5, n_jobs=N_JOBS),
        'SVR': SVR(kernel='rbf'),
        'KRR': KernelRidge(alpha=1.0),
        'RF': RandomForestRegressor(n_estimators=100, random_state=CONFIG['random_seed'], n_jobs=N_JOBS),
        'AdaBoost': AdaBoostRegressor(n_estimators=50, random_state=CONFIG['random_seed']),
        'GBDT': GradientBoostingRegressor(n_estimators=100, random_state=CONFIG['random_seed']),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, objective='reg:squarederror', random_state=CONFIG['random_seed'],
                                    n_jobs=N_JOBS)
    }
    return models


def train_evaluate_models(models, X_train, y_train, X_test, y_test, prefix="Base"):
    results, metrics_list = {}, []
    for name, model in models.items():
        model.fit(X_train, y_train)
        train_pred, test_pred = model.predict(X_train), model.predict(X_test)
        results[name] = {'y_train_true': y_train.values, 'y_train_pred': train_pred,
                         'y_test_true': y_test.values, 'y_test_pred': test_pred}
        met = calculate_metrics(y_test, test_pred)
        met['Model'] = name
        metrics_list.append(met)
    return results, pd.DataFrame(metrics_list)


def plot_scatter_comparison(model_results, title_prefix, fig_name):
    model_names = list(model_results.keys())
    fig, axes = plt.subplots(4, 2, figsize=(FIG_WIDTH_IN, 11))
    plt.subplots_adjust(hspace=0.6, wspace=0.35)
    axes = axes.flatten()
    export_data = {}
    ticks = [0, 20, 40, 60, 80]
    target_label = VAR_UNITS[r'$\tau_\mathrm{u}$']

    for i, name in enumerate(model_names):
        res = model_results[name]
        ax = axes[i]

        ax.scatter(res['y_train_true'], res['y_train_pred'], c=PAPER_COLORS['DeepBlue'],
                   alpha=0.6, s=10, label='Train', edgecolors='none')
        ax.scatter(res['y_test_true'], res['y_test_pred'], c=PAPER_COLORS['DeepRed'],
                   alpha=0.7, s=10, label='Test', marker='^', edgecolors='none')

        ax.plot([0, 80], [0, 80], 'k--', lw=1)
        ax.plot([0, 80], [0, 96], 'k-.', lw=0.5, alpha=0.5)
        ax.plot([0, 80], [0, 64], 'k-.', lw=0.5, alpha=0.5)

        ax.set_xlim(0, 80)
        ax.set_ylim(0, 80)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel(f"Exp. {target_label}", fontweight='bold')
        ax.set_ylabel(f"Pre. {target_label}", fontweight='bold')

        r2_tr = r2_score(res['y_train_true'], res['y_train_pred'])
        r2_te = r2_score(res['y_test_true'], res['y_test_pred'])
        ax.text(0.05, 0.9, f'$R^2_{{tr}}={r2_tr:.3f}$', transform=ax.transAxes, color=PAPER_COLORS['DeepBlue'],
                fontsize=7)
        ax.text(0.05, 0.8, f'$R^2_{{te}}={r2_te:.3f}$', transform=ax.transAxes, color=PAPER_COLORS['DeepRed'],
                fontsize=7)

        ax.set_title("")
        ax.text(0.5, -0.45, f"({chr(97 + i)}) {name}", transform=ax.transAxes, ha='center', va='top', fontweight='bold')
        ax.legend(loc='lower right', fontsize=7, frameon=True, borderpad=0.2)

        s_tr_true = pd.Series(res['y_train_true'], name='True_Train').reset_index(drop=True)
        s_tr_pred = pd.Series(res['y_train_pred'], name='Pred_Train').reset_index(drop=True)
        s_te_true = pd.Series(res['y_test_true'], name='True_Test').reset_index(drop=True)
        s_te_pred = pd.Series(res['y_test_pred'], name='Pred_Test').reset_index(drop=True)
        export_data[name] = pd.concat([s_tr_true, s_tr_pred, s_te_true, s_te_pred], axis=1)

    save_plot_and_data(fig, fig_name, export_data, skip_tight_layout=True)


def plot_combined_bar_metrics(combined_df, fig_name):
    print("\n[Step 4] Plotting Fig.5 (Performance Metrics)...")
    metrics = ['R2', 'RMSE', 'MAE', 'MAPE']
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_IN, 7))
    plt.subplots_adjust(hspace=0.5, wspace=0.3)
    axes = axes.flatten()
    palette = {"Base": PAPER_COLORS['DeepBlue'], "GA-Optimized": PAPER_COLORS['DeepRed']}

    for i, metric in enumerate(metrics):
        ax = axes[i]
        sns.barplot(x='Model', y=metric, hue='Type', data=combined_df, ax=ax, palette=palette, edgecolor='white')
        ax.set_title("")
        ax.set_xlabel("")
        ax.text(0.5, -0.35, f"({chr(97 + i)}) {metric}", transform=ax.transAxes, ha='center', fontweight='bold')
        ax.tick_params(axis='x', rotation=45, labelsize=7)
        ax.set_ylabel(metric, fontweight='bold')
        if i == 1:
            ax.legend(loc='upper right', fontsize=7)
        else:
            ax.get_legend().remove()
    save_plot_and_data(fig, fig_name, {'Metrics': combined_df}, skip_tight_layout=True)


# ==========================================
# 5. GA Optimization & Robustness
# ==========================================
# Independent function for joblib parallelization
def evaluate_individual(estimator, params, X, y, cv, scoring):
    model = clone(estimator)
    model.set_params(**params)
    # Disable internal parallelization to prevent nested threading issues
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=1)  
    return np.mean(scores)


class SimpleGeneticOptimizer:
    def __init__(self, estimator, param_grid, cv=3, population_size=20, generations=15, mutation_rate=0.7,
                 elite_ratio=0.5, scoring='neg_root_mean_squared_error', n_jobs=N_JOBS):
        self.estimator = estimator
        self.param_grid = param_grid
        self.cv = cv
        self.pop_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elite_size = int(population_size * elite_ratio)
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.best_params_ = None
        self.best_score_ = -np.inf
        self.best_estimator_ = None

    def _get_random_params(self):
        return {k: random.choice(v) for k, v in self.param_grid.items()}

    def _crossover(self, p1, p2):
        child = p1.copy()
        keys = list(p1.keys())
        cut = len(keys) // 2
        for k in keys[cut:]: child[k] = p2[k]
        return child

    def _mutate(self, ind):
        if random.random() < self.mutation_rate:
            k = random.choice(list(self.param_grid.keys()))
            ind[k] = random.choice(self.param_grid[k])
        return ind

    def fit(self, X, y):
        pop = [self._get_random_params() for _ in range(self.pop_size)]
        for _ in range(self.generations):
            # [Core] Multi-core evaluation
            scores = Parallel(n_jobs=self.n_jobs)(
                delayed(evaluate_individual)(self.estimator, p, X, y, self.cv, self.scoring)
                for p in pop
            )

            sorted_idx = np.argsort(scores)[::-1]
            pop = [pop[i] for i in sorted_idx]
            if scores[sorted_idx[0]] > self.best_score_:
                self.best_score_ = scores[sorted_idx[0]]
                self.best_params_ = pop[0]
            new_pop = pop[:self.elite_size]
            while len(new_pop) < self.pop_size:
                child = self._crossover(random.choice(pop[:self.elite_size]), random.choice(pop[:self.elite_size]))
                new_pop.append(self._mutate(child))
            pop = new_pop
        self.best_estimator_ = clone(self.estimator)
        self.best_estimator_.set_params(**self.best_params_)
        self.best_estimator_.fit(X, y)
        return self


def perform_ga_optimization(X_train, y_train):
    print("\n[Step 5] Running GA Optimization (Multi-core)...")

    # Expanded parameter search space
    param_grids = {
        'MLP': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'alpha': [0.0001, 0.001],
                'learning_rate_init': [0.001, 0.01]},
        'KNN': {'n_neighbors': range(2, 10), 'leaf_size': range(10, 30)},
        'SVR': {'C': [10, 100, 500, 1000], 'epsilon': [0.001, 0.005, 0.01, 0.1], 'gamma': [0.01, 0.1, 1.0, 10.0]},
        'KRR': {'alpha': [0.01, 0.1, 1.0], 'gamma': [0.1, 1.0]},
        'RF': {'n_estimators': [100, 200], 'max_depth': [10, 20, None]},
        'AdaBoost': {'n_estimators': [50, 100], 'learning_rate': [0.1, 0.5, 1.0]},
        'GBDT': {'n_estimators': [100, 200], 'learning_rate': [0.05, 0.1], 'max_depth': [3, 5]},
        'XGBoost': {'n_estimators': [100, 200], 'learning_rate': [0.05, 0.1], 'max_depth': [3, 5, 7],
                    'subsample': [0.8, 1.0]}
    }

    base_models = get_base_models()
    ga_models = {}

    for name, model in base_models.items():
        print(f"  > Optimizing {name}...")
        # 50 generations, population of 25
        ga = SimpleGeneticOptimizer(model, param_grids[name], generations=50, population_size=25, n_jobs=N_JOBS)
        ga.fit(X_train, y_train)
        ga_models[name] = ga.best_estimator_
        print(f"    Best {name} params: {ga.best_params_}")

    return ga_models


def run_gaussian_noise_analysis(models_dict, X_test, y_test, scaler):
    print("\n[Step 6] Running Robustness Analysis...")
    noise_levels = [0.05, 0.10, 0.15]
    n_iters = 80
    names = list(models_dict.keys())

    fig, axes = plt.subplots(3, 3, figsize=(FIG_WIDTH_IN, 8))
    plt.subplots_adjust(hspace=0.6, wspace=0.4)
    X_test_orig = pd.DataFrame(scaler.inverse_transform(X_test), columns=X_test.columns)
    means = X_test_orig.mean()
    all_res = {}

    for row, name in enumerate(names):
        model = models_dict[name]
        for col, level in enumerate(noise_levels):
            ax = axes[row, col]
            rmses = []
            for _ in range(n_iters):
                noise = np.random.normal(0, means * level, X_test_orig.shape)
                X_noisy = pd.DataFrame(scaler.transform(X_test_orig + noise), columns=X_test.columns)
                rmses.append(np.sqrt(mean_squared_error(y_test, model.predict(X_noisy))))

            ax.plot(range(1, n_iters + 1), rmses, marker='o', markersize=1.5, lw=0.8, color=PAPER_COLORS['DeepBlue'])
            ax.set_xlim(0, n_iters + 1)
            ax.set_xticks([0, 20, 40, 60, 80])

            ax.set_title("")
            ax.text(0.5, -0.4, f"{name} (Noise: {int(level * 100)}%)", transform=ax.transAxes, ha='center',
                    fontweight='bold', fontsize=8)

            if row == 2: ax.set_xlabel("Iteration")
            if col == 0: ax.set_ylabel("RMSE")

            all_res[f'{name}_Noise{int(level * 100)}%'] = pd.DataFrame({'Iter': range(1, n_iters + 1), 'RMSE': rmses})
    save_plot_and_data(fig, "Fig.6_Robustness", all_res, skip_tight_layout=True)


# ==========================================
# 7. Explainable AI (SHAP & PDP)
# ==========================================
def plot_shap_analysis(model, X_train, scaler):
    print("\n[Step 7] Generating SHAP with Distribution Histogram...")

    # 1. Calculate SHAP values
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_train)
    except:
        explainer = shap.Explainer(model.predict, X_train)
        shap_values = explainer(X_train).values

    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]

    # 2. Inverse transform to real values
    X_train_real = pd.DataFrame(scaler.inverse_transform(X_train), columns=X_train.columns)

    # --- Fig 7 (Global Importance) ---
    fig_summary = plt.figure(figsize=(FIG_WIDTH_IN, 10))
    plt.subplots_adjust(hspace=0.4)
    plt.subplot(2, 1, 1)
    shap.summary_plot(shap_values, X_train, show=False, plot_type="dot", cmap=custom_cmap)
    plt.title("")
    plt.xlabel("SHAP value", fontweight='bold')
    plt.text(0.5, -0.2, "(a) SHAP Beeswarm Plot", transform=plt.gca().transAxes, ha='center', fontweight='bold')

    plt.subplot(2, 1, 2)
    shap.summary_plot(shap_values, X_train, show=False, plot_type="bar", color=PAPER_COLORS['DeepBlue'])
    plt.title("")
    plt.xlabel("mean(|SHAP value|)", fontweight='bold')
    plt.text(0.5, -0.2, "(b) Feature Importance", transform=plt.gca().transAxes, ha='center', fontweight='bold')

    save_plot_and_data(fig_summary, "Fig.7_SHAP_Global", {'SHAP': pd.DataFrame(shap_values, columns=X_train.columns)},
                       skip_tight_layout=True)

    # --- Fig 8 (Dependence Plot with Histogram Data Export) ---
    print("  > Plotting Fig.8 Dependence plots...")
    n_cols = 2
    n_rows = int(np.ceil(X_train.shape[1] / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(FIG_WIDTH_IN, 3.0 * n_rows))
    plt.subplots_adjust(hspace=0.6, wspace=0.4)
    axes = axes.flatten()

    fig8_dict = {}

    for i, col in enumerate(X_train.columns):
        ax = axes[i]
        x_val = X_train_real[col].values
        y_val = shap_values[:, i]

        # 1. Plot and calculate histogram data
        ax_hist = ax.twinx()
        # bins=20: Divide into 20 bins
        counts, bin_edges, patches = ax_hist.hist(x_val, bins=20, density=True, alpha=0.15, color='gray', bottom=0,
                                                  zorder=0)
        ax_hist.set_yticks([])
        ax_hist.set_ylim(0, ax_hist.get_ylim()[1] * 5)

        # 2. Scatter plot
        sc = ax.scatter(x_val, y_val, c=x_val, cmap=custom_cmap, s=15, alpha=0.9, edgecolors='none', lw=0.2, zorder=10)

        # 3. Labels and Colorbar
        unit_label = VAR_UNITS.get(col, col)
        ax.set_xlabel(unit_label, fontweight='bold')
        ax.set_ylabel("SHAP value", fontweight='bold')
        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=6)
        cbar.set_label(unit_label, rotation=270, labelpad=12, fontsize=7)
        ax.set_title("")
        ax.text(0.5, -0.35, f"Dependence: {col}", transform=ax.transAxes, ha='center', fontsize=8, fontweight='bold')

        # === Export Data Preparation ===
        # Scatter data
        df_scatter = pd.DataFrame({'Real_Value': x_val, 'SHAP': y_val})

        # Histogram data (Use left bin edges)
        hist_data = {
            'Hist_Bin_Edge_Left': bin_edges[:-1],  
            'Hist_Density': counts  
        }
        df_hist = pd.DataFrame(hist_data)

        # Concatenate dataframes
        df_export = pd.concat([df_scatter, df_hist], axis=1)
        fig8_dict[col] = df_export

    for j in range(i + 1, len(axes)): axes[j].axis('off')

    save_plot_and_data(fig, "Fig.8_SHAP_Dependence", fig8_dict, skip_tight_layout=True)


def plot_enhanced_3d_pdp(model, X_train):
    print("\n[Step 8] Generating 3D PDPs...")
    if hasattr(model, 'feature_importances_'):
        top_idx = np.argsort(model.feature_importances_)[::-1][:5]
        top_feats = X_train.columns[top_idx]
    else:
        top_feats = X_train.var().sort_values(ascending=False).index[:5]

    pairs = list(itertools.combinations(top_feats, 2))
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 13))
    plt.subplots_adjust(hspace=0.5, wspace=0.1)

    fig9_dict = {}
    for i, (f1, f2) in enumerate(pairs):
        if i >= 10: break
        ax = fig.add_subplot(5, 2, i + 1, projection='3d')
        pdp = partial_dependence(model, X_train, features=[f1, f2], grid_resolution=20)

        vals = pdp['grid_values'] if 'grid_values' in pdp else pdp['values']
        Z = pdp['average']
        if Z.ndim == 3: Z = Z[0]
        XX, YY = np.meshgrid(vals[0], vals[1])
        if Z.shape != XX.shape: Z = Z.T

        surf = ax.plot_surface(XX, YY, Z, cmap=custom_cmap, edgecolor='none', alpha=0.9, antialiased=True)

        ax.set_xlabel(f1, fontsize=7, labelpad=5)
        ax.set_ylabel(f2, fontsize=7, labelpad=5)
        ax.set_zlabel(r'$\tau_\mathrm{u}$', fontsize=7, labelpad=2)
        ax.set_title("")
        ax.text2D(0.5, -0.1, f"{f1} vs {f2}", transform=ax.transAxes, ha='center', fontweight='bold')
        ax.view_init(elev=35, azim=130)

        fig9_dict[f"{f1}_vs_{f2}"] = pd.DataFrame({'X': XX.ravel(), 'Y': YY.ravel(), 'Z': Z.ravel()})

    save_plot_and_data(fig, "Fig.9_Enhanced_3D_PDP", fig9_dict, skip_tight_layout=True)


# ==========================================
# 8. Main Execution Pipeline
# ==========================================
if __name__ == "__main__":
    start_time = time.time()

    X, y, df_full = load_and_process_data(CONFIG['data_path'])
    plot_fig1_distribution(df_full)
    plot_fig2_heatmap(df_full)
    X_train, X_test, y_train, y_test, scaler = get_train_test_data(X, y)

    base_models = get_base_models()
    base_results, base_metrics = train_evaluate_models(base_models, X_train, y_train, X_test, y_test, prefix="Base")
    plot_scatter_comparison(base_results, "Base", "Fig.3_Unoptimized_Scatter")

    ga_models = perform_ga_optimization(X_train, y_train)
    ga_results, ga_metrics = train_evaluate_models(ga_models, X_train, y_train, X_test, y_test, prefix="GA-Optimized")
    plot_scatter_comparison(ga_results, "GA", "Fig.4_GA_Optimized_Scatter")

    base_metrics['Type'] = 'Base'
    ga_metrics['Type'] = 'GA-Optimized'
    combined = pd.concat([base_metrics, ga_metrics], ignore_index=True)
    plot_combined_bar_metrics(combined, "Fig.5_Base_vs_GA_Comparison")

    best_name = ga_metrics.sort_values(by='R2', ascending=False).iloc[0]['Model']
    top3_names = ga_metrics.sort_values(by='R2', ascending=False).iloc[:3]['Model'].tolist()
    if len(top3_names) < 3: top3_names = ga_metrics['Model'].tolist()[:3]
    top3_models = {name: ga_models[name] for name in top3_names}

    print(f"\n[Result] Best Model Identified: {best_name}")
    run_gaussian_noise_analysis(top3_models, X_test, y_test, scaler)

    # Pass scaler to reconstruct real values for histograms
    plot_shap_analysis(ga_models[best_name], X_train, scaler)

    plot_enhanced_3d_pdp(ga_models[best_name], X_train)

    print(f"\n[Done] Completed in {time.time() - start_time:.2f}s. Results saved in {CONFIG['save_fig_dir']}")

    print("\n[Step 9] Saving Best Model for GUI Application...")
    save_dir = CONFIG['save_data_dir']
    model_path = os.path.join(save_dir, 'best_model.pkl')
    scaler_path = os.path.join(save_dir, 'scaler.pkl')

    # 1. Save the best model (e.g., GA-SVR) for GUI application
    joblib.dump(ga_models[best_name], model_path)

    # 2. Save the scaler (Crucial for correct GUI predictions)
    joblib.dump(scaler, scaler_path)

    print(f"  Saved Model: {model_path}")
    print(f"  Saved Scaler: {scaler_path}")
    print("Environment is ready for GUI execution.")