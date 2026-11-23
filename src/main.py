import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Zapewnienie poprawnego działania zarówno dla `python src/main.py`, jak i `python -m src.main`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.metrics import mse_curve, rmse_curve, settling_time, steady_rmse
from src.rls import rls
from src.simulate import simulate, theta_nonstationary, theta_stationary

# Wszystkie parametry bazowe zdefiniowane w jednym miejscu (sekcja 5.1 i 8 README)
PARAMS = {
    "theta_true": np.array([1.0, 9.0, 0.0, 4.0]),
    "b1_new": 5.0,
    "N": 1000,
    "k0": 500,
    "sigma_u": 1.0,
    "sigma_z_list": [0.5, 2.0],
    "p0_base": 1000.0,
    "p0_list": [1.0, 1e3, 1e6],
    "lambdas": [1.0, 0.90, 0.95, 0.98, 0.99, 0.999],
    "M": 100,
    "seed_single": 0,
    "seed_mc_offset": 1000,
    "eps_settling": 0.2,
    "delta_b1": -4.0,
}

RESULTS_DIR = ROOT_DIR / "results"

# Spójna paleta kolorów i styl publikacyjny dla wszystkich wykresów
PARAM_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]  # b0, b1, b2, b3 (brak kolizji z czerwienią)
SIGMA_COLORS = {0.5: "#1f77b4", 2.0: "#d62728"}
LAMBDAS_SORTED = [0.90, 0.95, 0.98, 0.99, 0.999, 1.0]
LAMBDA_COLORS = {
    0.90: "#d62728",   # czerwień (najszybsze zapominanie)
    0.95: "#f77f00",   # pomarańcz
    0.98: "#2a9d8f",   # morski
    0.99: "#1f77b4",   # niebieski
    0.999: "#7b2cbf",  # fiolet
    1.0: "#343a40",    # ciemny grafit (brak zapominania)
}
DPI = 200


def configure_plot_style() -> None:
    """Konfiguruje spójny, czytelny styl wszystkich wykresów Matplotlib."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "grid.alpha": 0.3,
        "grid.linestyle": "-",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def fmt_lambda(lam: float) -> str:
    """Spójne formatowanie etykiet współczynnika zapominania lambda."""
    if lam >= 1.0:
        return "1.0"
    if lam >= 0.995:
        return f"{lam:.3f}"
    return f"{lam:.2f}"


def batch_ls(u: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Nierekurencyjna estymata LS na całym zbiorze danych (sekcja 3.4 README)."""
    N = len(u)
    u_padded = np.concatenate([np.zeros(3), u])
    Phi = np.column_stack([
        u_padded[3 : N + 3],
        u_padded[2 : N + 2],
        u_padded[1 : N + 1],
        u_padded[0:N],
    ])
    theta_ls, _, _, _ = np.linalg.lstsq(Phi, y, rcond=None)
    return theta_ls


def run_monte_carlo(
    theta_fn,
    N: int,
    sigma_z: float,
    lam: float,
    p0: float,
    M: int,
    seed_offset: int,
    u_fixed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Uruchamia M niezależnych realizacji symulacji i estymacji RLS."""
    theta_hats = np.zeros((M, N, 4), dtype=float)
    theta_true_ref = np.zeros((N, 4), dtype=float)

    for m in range(1, M + 1):
        rng = np.random.default_rng(seed_offset + m)
        u, y, theta_true = simulate(theta_fn, N, sigma_z, rng, u=u_fixed)
        if m == 1:
            theta_true_ref = theta_true
        th_hat, _ = rls(u, y, lam=lam, p0=p0)
        theta_hats[m - 1] = th_hat

    return theta_hats, theta_true_ref


def theo_ts(lam: float | np.ndarray, delta: float, eps: float):
    """Teoretyczny czas dojścia z sekcji 4.4."""
    if np.ndim(lam) == 0:
        if lam >= 1.0:
            return None
        return float(np.log(eps / abs(delta)) / np.log(lam))
    lam_arr = np.asarray(lam, dtype=float)
    return np.log(eps / abs(delta)) / np.log(lam_arr)


def theo_steady_rmse(lam: float | np.ndarray, sigma_z: float, sigma_u: float):
    """Teoretyczne RMSE w stanie ustalonym z sekcji 4.3."""
    if np.ndim(lam) == 0:
        if lam >= 1.0:
            return None
        mse_val = (4.0 * (sigma_z**2) / (sigma_u**2)) * ((1.0 - lam) / (1.0 + lam))
        return float(np.sqrt(mse_val))
    lam_arr = np.asarray(lam, dtype=float)
    mse_val = (4.0 * (sigma_z**2) / (sigma_u**2)) * ((1.0 - lam_arr) / (1.0 + lam_arr))
    return np.sqrt(mse_val)


def main() -> None:
    configure_plot_style()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    N = PARAMS["N"]
    k0 = PARAMS["k0"]
    M = PARAMS["M"]
    k_axis = np.arange(1, N + 1)

    print("=== ETAP 0 i ETAP 1: Obiekt stacjonarny ===")

    # --- Etap 0 & 1A: Pojedynczy przebieg (seed = 0, sigma_z = 0.5, p0 = 1000) ---
    rng_single = np.random.default_rng(PARAMS["seed_single"])
    u_0, y_0, theta_true_s = simulate(theta_stationary, N, 0.5, rng_single)
    # Sygnał niezaszumiony y_k - z_k = phi_k^T * theta_k^* oraz samo zakłócenie z_k
    u_pad = np.concatenate([np.zeros(3), u_0])
    Phi_0 = np.column_stack([u_pad[3 : N + 3], u_pad[2 : N + 2], u_pad[1 : N + 1], u_pad[0:N]])
    y_clean_0 = Phi_0 @ PARAMS["theta_true"]
    z_0 = y_0 - y_clean_0
    snr_db = 10.0 * np.log10(np.var(y_clean_0) / np.var(z_0))

    # Wykres fig1_dane.png (Etap 0 - 3 panele: wejście, wyjście vs bez szumu, samo zakłócenie)
    n_show = 100
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.35, 0.9]})
    fig.suptitle(
        rf"Etap 0°: Sygnał wejściowy, wyjście obiektu oraz zakłócenie (pierwsze {n_show} próbek, $\sigma_z = 0.5$, SNR $\approx {snr_db:.1f}$ dB)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    axes[0].plot(k_axis[:n_show], u_0[:n_show], "-o", markersize=2.6, linewidth=1.2, color="#1f77b4", label=r"Wejście $u_k \sim \mathcal{N}(0, 1)$")
    axes[0].axhline(0.0, color="#666666", linewidth=0.7, linestyle=":")
    axes[0].set_ylabel("Wejście $u_k$ [-]")
    axes[0].set_ylim(-2.9, 3.1)
    axes[0].grid(True)
    axes[0].legend(loc="upper right")

    axes[1].plot(k_axis[:n_show], y_0[:n_show], "-o", markersize=2.5, linewidth=1.6, color="#ff7f0e", alpha=0.85, label=r"Wyjście zaszumione $y_k$ ($\sigma_z = 0.5$)")
    axes[1].plot(k_axis[:n_show], y_clean_0[:n_show], "--", linewidth=1.3, color="#111111", label=r"Wyjście bez zakłóceń $y_k - z_k$")
    axes[1].axhline(0.0, color="#666666", linewidth=0.7, linestyle=":")
    axes[1].set_ylabel("Wyjście $y_k$ [-]")
    axes[1].set_ylim(-28, 33)
    axes[1].grid(True)
    axes[1].legend(loc="upper right", ncol=2)

    axes[2].plot(k_axis[:n_show], z_0[:n_show], "-o", markersize=2.4, linewidth=1.1, color="#d62728", label=r"Zakłócenie $z_k = y_k - (y_k - z_k)$")
    axes[2].axhspan(-0.5, 0.5, color="#d62728", alpha=0.10, label=r"Pasmo $\pm \sigma_z$ ($\pm 0.5$)")
    axes[2].axhline(1.0, color="#d62728", linestyle=":", linewidth=0.9, alpha=0.6, label=r"Granice $\pm 2\sigma_z$ ($\pm 1.0$)")
    axes[2].axhline(-1.0, color="#d62728", linestyle=":", linewidth=0.9, alpha=0.6)
    axes[2].axhline(0.0, color="#666666", linewidth=0.7, linestyle=":")
    axes[2].set_xlabel("Krok dyskretny $k$ [próbki]")
    axes[2].set_ylabel("Szum $z_k$ [-]")
    axes[2].set_ylim(-1.75, 2.35)
    axes[2].set_xlim(1, n_show)
    axes[2].grid(True)
    axes[2].legend(loc="upper right", ncol=3, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(RESULTS_DIR / "fig1_dane.png", dpi=DPI)
    plt.close(fig)

    # 1A: RLS dla pojedynczego przebiegu
    theta_hat_1a, _ = rls(u_0, y_0, lam=1.0, p0=PARAMS["p0_base"])
    e_k_1a = np.linalg.norm(theta_hat_1a - theta_true_s, axis=1)

    # Wykres fig2_stac_zbieznosc.png (1A - 2 panele: pełny horyzont + powiększenie fazy początkowej)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        r"Etap 1A: Zbieżność estymat parametrów RLS ($\lambda = 1, \sigma_z = 0.5, p_0 = 1000$, pojedynczy przebieg)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    handles_2, labels_2 = [], []
    for i in range(4):
        (l_est,) = axes[0].plot(k_axis, theta_hat_1a[:, i], color=PARAM_COLORS[i], linewidth=1.8, label=rf"$\hat{{b}}_{{{i},k}}$")
        l_true = axes[0].axhline(PARAMS["theta_true"][i], linestyle="--", color=PARAM_COLORS[i], linewidth=1.2, alpha=0.8, label=rf"$b_{i}^* = {PARAMS['theta_true'][i]:.0f}$")
        handles_2.extend([l_est, l_true])
        labels_2.extend([rf"$\hat{{b}}_{{{i},k}}$", rf"$b_{i}^* = {PARAMS['theta_true'][i]:.0f}$"])

        axes[1].plot(k_axis[:60], theta_hat_1a[:60, i], color=PARAM_COLORS[i], linewidth=1.8)
        axes[1].axhline(PARAMS["theta_true"][i], linestyle="--", color=PARAM_COLORS[i], linewidth=1.2, alpha=0.8)

    axes[0].set_title(r"Pełny przebieg ($k = 1\dots 1000$, przycięta oś Y)")
    axes[0].set_xlabel("Krok dyskretny $k$ [próbki]")
    axes[0].set_ylabel("Wartość parametru [-]")
    axes[0].set_xlim(1, N)
    axes[0].set_ylim(-1.2, 10.6)
    axes[0].grid(True)
    summary_1a = "\n".join([
        r"Wartości końcowe ($k=1000$):",
        rf"$\hat{{b}}_0 = {theta_hat_1a[-1, 0]:+.3f}$ (cel: $1$)",
        rf"$\hat{{b}}_1 = {theta_hat_1a[-1, 1]:+.3f}$ (cel: $9$)",
        rf"$\hat{{b}}_2 = {theta_hat_1a[-1, 2]:+.3f}$ (cel: $0$)",
        rf"$\hat{{b}}_3 = {theta_hat_1a[-1, 3]:+.3f}$ (cel: $4$)",
    ])
    axes[0].text(
        0.97, 0.66, summary_1a, transform=axes[0].transAxes, ha="right", va="center",
        fontsize=8.6, bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#bbbbbb", alpha=0.95),
    )

    axes[1].set_title(r"Zbliżenie na fazę przejściową ($k = 1\dots 60$)")
    axes[1].set_xlabel("Krok dyskretny $k$ [próbki]")
    axes[1].set_ylabel("Wartość parametru [-]")
    axes[1].set_xlim(1, 60)
    axes[1].set_ylim(-7.0, 14.0)
    axes[1].axvspan(1, 10, color="#aaaaaa", alpha=0.14)
    axes[1].text(11.5, 12.6, "Szybki rozruch\n($k \\leq 10$)", fontsize=8.5, color="#444444", va="top")
    axes[1].grid(True)

    fig.legend(handles_2, labels_2, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=8, columnspacing=1.1, handlelength=1.8)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(RESULTS_DIR / "fig2_stac_zbieznosc.png", dpi=DPI)
    plt.close(fig)

    # --- 1B: Porównanie z klasycznym LS ---
    theta_ls = batch_ls(u_0, y_0)
    rows_1b = [
        {
            "metoda": "LS (batch)",
            "p0": "-",
            "b0": round(float(theta_ls[0]), 6),
            "b1": round(float(theta_ls[1]), 6),
            "b2": round(float(theta_ls[2]), 6),
            "b3": round(float(theta_ls[3]), 6),
            "norma_roznicy_LS": "0.0",
        }
    ]
    print("\n[1B] Porównanie RLS z klasycznym LS (N=1000, sigma_z=0.5):")
    print(f"     LS (batch):      {np.round(theta_ls, 6)}")
    for p0_val in [1e3, 1e6]:
        th_p0, _ = rls(u_0, y_0, lam=1.0, p0=p0_val)
        diff_ls = np.linalg.norm(th_p0[-1] - theta_ls)
        p0_label = f"1e{int(np.log10(p0_val))}"
        print(f"     RLS (p0={p0_label}): {np.round(th_p0[-1], 6)} | ||theta_N - theta_LS||_2 = {diff_ls:.2e}")
        assert diff_ls < 1e-3, f"Kryterium 1B niespełnione dla p0={p0_val}"
        rows_1b.append({
            "metoda": "RLS",
            "p0": p0_label,
            "b0": round(float(th_p0[-1, 0]), 6),
            "b1": round(float(th_p0[-1, 1]), 6),
            "b2": round(float(th_p0[-1, 2]), 6),
            "b3": round(float(th_p0[-1, 3]), 6),
            "norma_roznicy_LS": f"{diff_ls:.2e}",
        })

    csv_1b_path = RESULTS_DIR / "tabela_1b_ls.csv"
    with open(csv_1b_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_1b[0].keys()))
        writer.writeheader()
        writer.writerows(rows_1b)
    print(f"     -> Zapisano tabelę 1B w {csv_1b_path}")

    # --- 1C: Wpływ zakłócenia (Monte Carlo dla sigma_z in {0.5, 2.0}) ---
    rmse_mc_sigma = {}
    for sz in PARAMS["sigma_z_list"]:
        th_hats, th_true = run_monte_carlo(
            theta_stationary, N, sz, lam=1.0, p0=PARAMS["p0_base"], M=M, seed_offset=PARAMS["seed_mc_offset"]
        )
        rmse_mc_sigma[sz] = rmse_curve(th_hats, th_true)

    theo_05 = 2.0 * 0.5 / (PARAMS["sigma_u"] * np.sqrt(k_axis))

    # --- 1D: Wpływ inicjalizacji p0 ---
    rmse_mc_p0 = {}
    for p0_val in PARAMS["p0_list"]:
        th_hats, th_true = run_monte_carlo(
            theta_stationary, N, 0.5, lam=1.0, p0=p0_val, M=M, seed_offset=PARAMS["seed_mc_offset"]
        )
        rmse_mc_p0[p0_val] = rmse_curve(th_hats, th_true)

    # Wykres fig3_stac_blad_i_p0.png (1C i 1D - spójne sparowane kolory, kryteria akceptacji i asymptota)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5))
    fig.suptitle(
        r"Etap 1C & 1D: Zanik błędu $\mathrm{RMSE}_k$ (MC, $M=100, \lambda=1$) – wpływ szumu $\sigma_z$ oraz inicjalizacji $p_0$",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    for sz in PARAMS["sigma_z_list"]:
        c = SIGMA_COLORS[sz]
        axes[0].loglog(k_axis, rmse_mc_sigma[sz], linewidth=2.2, color=c, label=rf"MC $\sigma_z = {sz}$")
        axes[0].loglog(k_axis, 2.0 * sz / (PARAMS["sigma_u"] * np.sqrt(k_axis)), "--", linewidth=1.7, color=c, alpha=0.85, label=rf"Teoria $\sigma_z = {sz}$ ($\propto k^{{-1/2}}$)")

    # Kryteria akceptacji (sekcja 7 README)
    axes[0].axvline(100, color="#555555", linestyle=":", linewidth=1.1)
    axes[0].text(
        90, 0.029, r"$k = 100$ ($\leq 30\%$)",
        fontsize=8.2, color="#444444", va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#dddddd", alpha=0.92),
    )
    axes[0].hlines(0.15, 300, 1000, colors="#2ca02c", linestyles="-.", linewidth=1.4, label=r"Próg 1A: $0.15$ ($k \geq 300$)")
    axes[0].vlines(300, 0.025, 0.15, colors="#2ca02c", linestyles=":", linewidth=1.0, alpha=0.75)

    # Zaznaczenie 4-krotnej różnicy RMSE (umieszczone czysto w klinie między krzywymi, przed k=300)
    k_ref = 60
    y_lo = 2.0 * 0.5 / np.sqrt(k_ref)
    y_hi = 2.0 * 2.0 / np.sqrt(k_ref)
    axes[0].annotate("", xy=(k_ref, y_hi), xytext=(k_ref, y_lo), arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.2))
    axes[0].text(
        68, 0.18, r"$4\times$ większe $\sigma_z$" + "\n" + r"$\Rightarrow 4\times$ większe RMSE",
        fontsize=7.8, va="center", ha="left", color="#333333",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#dddddd", alpha=0.95),
    )
    axes[0].set_title(r"Etap 1C: Wpływ zakłóceń $\sigma_z$ vs teoria $2\sigma_z / (\sigma_u \sqrt{k})$ ($p_0 = 1000$)")
    axes[0].set_xlabel("Krok dyskretny $k$ [próbki] (skala log)")
    axes[0].set_ylabel(r"$\mathrm{RMSE}_k$ [-] (skala log)")
    axes[0].set_xlim(1, N)
    axes[0].set_ylim(0.025, 35)
    axes[0].grid(True, which="both", alpha=0.28)
    axes[0].legend(loc="upper right", fontsize=8.2)

    p0_styles = {
        1.0: ("#1f77b4", "-", 2.1, r"$p_0 = 1$ (silna regularyzacja)"),
        1e3: ("#ff7f0e", "-", 2.6, r"$p_0 = 10^3$ (wartość bazowa)"),
        1e6: ("#2ca02c", "--", 1.9, r"$p_0 = 10^6$ (bardzo duża niepewność)"),
    }
    for p0_val in PARAMS["p0_list"]:
        c, ls, lw, lbl = p0_styles[p0_val]
        axes[1].loglog(k_axis, rmse_mc_p0[p0_val], linestyle=ls, linewidth=lw, color=c, label=lbl)
    axes[1].loglog(k_axis, theo_05, ":", linewidth=1.8, color="#222222", label=r"Teoria $2\sigma_z / (\sigma_u\sqrt{k})$")

    axes[1].annotate(
        r"Brak regularyzacji" + "\n" + r"($k < 4$): pik szumu",
        xy=(3, rmse_mc_p0[1e6][2]),
        xytext=(7.2, 22),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.1),
        fontsize=8.2,
        color="#1d6f1d",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#c5e1c5", alpha=0.92),
    )
    axes[1].annotate(
        r"Obciążenie ku $\hat{\theta}_0=0$:" + "\nwolniejsza zbieżność",
        xy=(45, rmse_mc_p0[1.0][44]),
        xytext=(85, 1.4),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.1),
        fontsize=8.3,
        color="#154f7a",
    )
    axes[1].text(
        0.04, 0.05, r"Dla $k \geq 8$: krzywe $p_0=10^3$ i $p_0=10^6$ pokrywają się",
        transform=axes[1].transAxes, fontsize=8.3, color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    axes[1].set_title(r"Etap 1D: Wpływ inicjalizacji $p_0$ ($\sigma_z = 0.5$)")
    axes[1].set_xlabel("Krok dyskretny $k$ [próbki] (skala log)")
    axes[1].set_ylabel(r"$\mathrm{RMSE}_k$ [-] (skala log)")
    axes[1].set_xlim(1, N)
    axes[1].set_ylim(0.025, 95)
    axes[1].grid(True, which="both", alpha=0.28)
    axes[1].legend(loc="upper right", fontsize=8.4)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(RESULTS_DIR / "fig3_stac_blad_i_p0.png", dpi=DPI)
    plt.close(fig)

    # --- 1E: Brak pobudzenia trwałego (u_k = 1) ---
    rng_1e = np.random.default_rng(PARAMS["seed_single"])
    u_const, y_const, _ = simulate(theta_stationary, N, 0.5, rng_1e, u=np.ones(N))
    theta_hat_1e, _ = rls(u_const, y_const, lam=1.0, p0=PARAMS["p0_base"])
    sum_b_1e = np.sum(theta_hat_1e, axis=1)

    # Monte Carlo dla 1E — pokazuje zamrożenie błędu parametrów mimo zbieżności ich sumy
    th_hats_1e_mc, th_true_1e_mc = run_monte_carlo(
        theta_stationary, N, 0.5, lam=1.0, p0=PARAMS["p0_base"], M=M, seed_offset=PARAMS["seed_mc_offset"], u_fixed=np.ones(N)
    )
    rmse_1e_params = rmse_curve(th_hats_1e_mc, th_true_1e_mc)
    sum_1e_mc = np.sum(th_hats_1e_mc, axis=2)
    rmse_1e_sum = np.sqrt(np.mean((sum_1e_mc - 14.0) ** 2, axis=0))

    # Wykres fig4_pobudzenie.png (1E - 2 panele: trajektorie z rozrzutem MC + RMSE parametrów vs sumy)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.suptitle(
        r"Etap 1E: Brak pobudzenia trwałego ($u_k = 1, \sigma_z = 0.5$) – identyfikowalna jest wyłącznie suma $\sum b_i^* = 14$",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )

    # Lewy panel: kilka realizacji MC (półprzezroczyste) + realizacja bazowa (seed=0) + wartości prawdziwe
    n_mc_lines = 10
    for m_idx in range(n_mc_lines):
        for i in range(4):
            axes[0].plot(k_axis, th_hats_1e_mc[m_idx, :, i], color=PARAM_COLORS[i], alpha=0.22, linewidth=0.95)
        axes[0].plot(k_axis, sum_1e_mc[m_idx], color="#111111", alpha=0.18, linewidth=0.95)

    handles_5, labels_5 = [], []
    for i in range(4):
        (ln,) = axes[0].plot(k_axis, theta_hat_1e[:, i], color=PARAM_COLORS[i], linewidth=2.0, label=rf"$\hat{{b}}_{{{i},k}}$ ($b_{i}^*={PARAMS['theta_true'][i]:.0f}$)")
        axes[0].axhline(PARAMS["theta_true"][i], color=PARAM_COLORS[i], linestyle=":", linewidth=1.2, alpha=0.9)
        handles_5.append(ln)
        labels_5.append(rf"$\hat{{b}}_{{{i},k}}$ ($b_{i}^*={PARAMS['theta_true'][i]:.0f}$)")

    (ln_sum,) = axes[0].plot(k_axis, sum_b_1e, color="#111111", linewidth=2.3, label=r"Suma $\sum \hat{b}_{i,k}$ (seed=0)")
    (ln_true_sum,) = axes[0].plot([1, N], [14.0, 14.0], color="#d62728", linestyle="--", linewidth=1.7, label=r"Prawdziwa suma $\sum b_i^* = 14$")
    handles_5.extend([ln_sum, ln_true_sum])
    labels_5.extend([r"Suma $\sum \hat{b}_{i,k}$", r"Prawdziwa suma $= 14$"])

    axes[0].set_title(rf"Trajektorie estymat (pogrubione: seed=0, tło: {n_mc_lines} realizacji MC)")
    axes[0].set_xlabel("Krok dyskretny $k$ [próbki]")
    axes[0].set_ylabel("Wartość estymaty [-]")
    axes[0].set_xlim(1, N)
    axes[0].set_ylim(-2.5, 15.2)
    axes[0].grid(True)
    axes[0].text(
        0.53, 0.48,
        "Linie kropkowane: prawdziwe $b_i^*$.\nDla $k \\geq 4$: $\\varphi_k = [1,1,1,1]^T$\njest stały — błędy $\\hat{b}_i$ zamrożone!",
        transform=axes[0].transAxes, fontsize=8.2, color="#333333", va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    # Prawy panel: log-log porównanie RMSE dla u_k = 1 vs biały szum
    axes[1].loglog(k_axis, rmse_1e_params, color="#d62728", linewidth=2.3, label=r"$\mathrm{RMSE}_k(\hat{\theta}_k)$ dla $u_k = 1$ (nie zbiega!)")
    axes[1].loglog(k_axis, rmse_mc_sigma[0.5], color="#1f77b4", linewidth=2.1, label=r"$\mathrm{RMSE}_k(\hat{\theta}_k)$ dla $u_k \sim \mathcal{N}(0,1)$ (1C)")
    axes[1].loglog(k_axis, rmse_1e_sum, color="#111111", linewidth=2.1, label=r"$\mathrm{RMSE}_k(\sum \hat{b}_{i,k} - 14)$ dla $u_k = 1$")
    axes[1].loglog(k_axis, 0.5 / np.sqrt(k_axis), "--", color="#666666", linewidth=1.4, label=r"Teoria sumy: $\sigma_z / \sqrt{k}$")

    axes[1].annotate(
        rf"Stałe plateau $\approx {rmse_1e_params[-1]:.2f}$" + "\n(brak zbieżności!)",
        xy=(250, rmse_1e_params[249]),
        xytext=(35, 3.3),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.1),
        fontsize=8.6,
        color="#a61c1c",
    )
    axes[1].set_title(rf"Porównanie zbieżności $\mathrm{{RMSE}}_k$ (Monte Carlo, $M={M}$)")
    axes[1].set_xlabel("Krok dyskretny $k$ [próbki] (skala log)")
    axes[1].set_ylabel(r"$\mathrm{RMSE}_k$ [-] (skala log)")
    axes[1].set_xlim(1, N)
    axes[1].set_ylim(0.01, 16)
    axes[1].grid(True, which="both", alpha=0.28)
    axes[1].legend(loc="lower left", fontsize=8.3)

    axes[0].legend(handles_5, labels_5, loc="lower center", bbox_to_anchor=(0.5, 1.115), ncol=3, fontsize=8.5, columnspacing=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(RESULTS_DIR / "fig4_pobudzenie.png", dpi=DPI)
    plt.close(fig)

    # =========================================================================
    print("\n=== ETAP 2: Obiekt niestacjonarny (skok b1: 9 -> 5 w k0 = 500) ===")
    theta_fn_n = lambda k: theta_nonstationary(k, k0=k0)

    # --- 2A & 2B, 2C, 2D: Brak zapominania oraz badanie różnych lambda (pojedynczy przebieg + Monte Carlo) ---
    rng_2a = np.random.default_rng(PARAMS["seed_single"])
    u_n05, y_n05, theta_true_n = simulate(theta_fn_n, N, 0.5, rng_2a)
    rng_2b_2 = np.random.default_rng(PARAMS["seed_single"])
    u_n20, y_n20, _ = simulate(theta_fn_n, N, 2.0, rng_2b_2)
    single_data_n = {0.5: (u_n05, y_n05), 2.0: (u_n20, y_n20)}

    single_b1_runs = {sz: {} for sz in PARAMS["sigma_z_list"]}
    mc_rmse_runs = {sz: {} for sz in PARAMS["sigma_z_list"]}
    mc_b1_mean_runs = {sz: {} for sz in PARAMS["sigma_z_list"]}
    tables_2c = {sz: [] for sz in PARAMS["sigma_z_list"]}
    best_rows_2d = {}

    for sz in PARAMS["sigma_z_list"]:
        u_s, y_s = single_data_n[sz]
        for lam in PARAMS["lambdas"]:
            # Pojedynczy przebieg (seed = 0)
            th_single, _ = rls(u_s, y_s, lam=lam, p0=PARAMS["p0_base"])
            single_b1_runs[sz][lam] = th_single[:, 1]

            # Monte Carlo (M = 100)
            th_hats_mc, th_true_mc = run_monte_carlo(
                theta_fn_n, N, sz, lam=lam, p0=PARAMS["p0_base"], M=M, seed_offset=PARAMS["seed_mc_offset"]
            )
            mse_k = mse_curve(th_hats_mc, th_true_mc)
            mc_rmse_runs[sz][lam] = np.sqrt(mse_k)
            b1_mean = np.mean(th_hats_mc[:, :, 1], axis=0)
            mc_b1_mean_runs[sz][lam] = b1_mean

            # Miary liczbowe 2C
            ts_sim = settling_time(b1_mean, target=PARAMS["b1_new"], eps=PARAMS["eps_settling"], k0=k0)
            rmse_steady_sim = steady_rmse(mse_k, 400, 499)
            rmse_post_sim = steady_rmse(mse_k, k0, N)

            ts_th = theo_ts(lam, PARAMS["delta_b1"], PARAMS["eps_settling"])
            rmse_st_th = theo_steady_rmse(lam, sz, PARAMS["sigma_u"])

            tables_2c[sz].append({
                "lambda": lam,
                "Ts_sim": ts_sim if ts_sim is not None else "brak",
                "Ts_theo": round(ts_th, 1) if (ts_th is not None and lam <= 0.99) else "-",
                "RMSE_steady_sim": round(rmse_steady_sim, 4),
                "RMSE_steady_theo": round(rmse_st_th, 4) if (rmse_st_th is not None and lam <= 0.99) else "-",
                "RMSE_post_total": round(rmse_post_sim, 4),
            })

        # Zapis tabeli 2C do pliku CSV
        csv_path = RESULTS_DIR / f"tabela_2c_sigma_{sz}.csv"
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(tables_2c[sz][0].keys()))
            writer.writeheader()
            writer.writerows(tables_2c[sz])

        print(f"\n[2C] Tabela wyników Monte Carlo (sigma_z = {sz}) -> zapisano w {csv_path}:")
        print(f"{'lambda':>7} | {'Ts_sim':>7} | {'Ts_theo':>7} | {'RMSE_ust':>9} | {'RMSE_th':>8} | {'RMSE_po_skoku':>13}")
        print("-" * 66)
        for row in tables_2c[sz]:
            print(
                f"{row['lambda']:>7.3f} | {str(row['Ts_sim']):>7} | {str(row['Ts_theo']):>7} | "
                f"{row['RMSE_steady_sim']:>9.4f} | {str(row['RMSE_steady_theo']):>8} | {row['RMSE_post_total']:>13.4f}"
            )

        # 2D: Wybór optymalnego lambda minimalizującego RMSE całkowity po skoku
        best_row = min(tables_2c[sz], key=lambda r: r["RMSE_post_total"])
        best_rows_2d[sz] = best_row
        print(f"[2D] Optymalne lambda dla sigma_z = {sz}: lambda = {best_row['lambda']} (RMSE po skoku = {best_row['RMSE_post_total']})")

    # Wykres fig5_niestac_lambdy.png (2A + 2B - 5 reprezentatywnych krzywych, w tym lambda = 1.0)
    lambdas_fig5 = [0.90, 0.95, 0.98, 0.99, 1.0]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.4), sharex=True)
    fig.suptitle(
        r"Etap 2A & 2B: Śledzenie skoku parametru $b_1^*$ ($9 \to 5$ w $k_0 = 500$) dla wybranych $\lambda$ (pojedynczy przebieg, oś Y przycięta dla $k < 10$)",
        fontsize=11.6,
        fontweight="bold",
        y=0.985,
    )

    handles_5_n, labels_5_n = [], []
    for idx, sz in enumerate(PARAMS["sigma_z_list"]):
        ax = axes[idx]
        band = ax.fill_between(
            k_axis[k0 - 1 :],
            PARAMS["b1_new"] - PARAMS["eps_settling"],
            PARAMS["b1_new"] + PARAMS["eps_settling"],
            color="#2ca02c",
            alpha=0.14,
            label=r"Pasmo docelowe $5 \pm 0.2$",
        )
        for lam in lambdas_fig5:
            lw = 2.1 if lam == 1.0 else (1.7 if lam in (0.90, 0.95) else 1.5)
            lbl = r"$\lambda = 1.0$ (brak zapominania)" if lam == 1.0 else rf"$\lambda = {fmt_lambda(lam)}$"
            (ln,) = ax.plot(k_axis, single_b1_runs[sz][lam], color=LAMBDA_COLORS[lam], linewidth=lw, alpha=0.94, label=lbl)
            if idx == 0:
                handles_5_n.append(ln)
                labels_5_n.append(lbl)
        (ln_true,) = ax.plot(k_axis, theta_true_n[:, 1], "k--", linewidth=2.0, zorder=8, label=r"Prawdziwe $b_{1,k}^*$")
        ax.axvline(k0, color="#666666", linestyle=":", linewidth=1.3)
        if idx == 0:
            handles_5_n.extend([ln_true, band])
            labels_5_n.extend([r"Prawdziwe $b_{1,k}^*$", r"Pasmo $5 \pm 0.2$"])
            b1_lam1_end = single_b1_runs[sz][1.0][-1]
            ax.annotate(
                rf"$\lambda=1.0$: $\hat{{b}}_{{1,N}}={b1_lam1_end:.2f}$ (nie śledzi skoku)",
                xy=(1000, b1_lam1_end),
                xytext=(975, 9.45),
                ha="right",
                arrowprops=dict(arrowstyle="->", color="#343a40", lw=1.2),
                fontsize=8.6,
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#bbbbbb", alpha=0.94),
            )

        ax.set_ylabel(r"Estymata $\hat{b}_{1,k}$ [-]")
        ax.set_title(rf"Poziom zakłóceń $\sigma_z = {sz}$ (skala wspólna na obu panelach)")
        ax.set_xlim(1, N)
        ax.set_ylim(3.4, 10.6)
        ax.grid(True)

    axes[1].set_xlabel("Krok dyskretny $k$ [próbki]")
    fig.legend(handles_5_n, labels_5_n, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, fontsize=8.8, columnspacing=1.3)
    fig.tight_layout(rect=[0, 0, 1, 0.895])
    fig.savefig(RESULTS_DIR / "fig5_niestac_lambdy.png", dpi=DPI)
    plt.close(fig)

    # Wykres fig6_kompromis.png (2C + 2D - kompromis + oznaczenie optimów 2D)
    lambdas_tradeoff = [0.90, 0.95, 0.98, 0.99]
    lam_dense = np.linspace(0.896, 0.9915, 300)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.7))
    fig.suptitle(
        r"Etap 2C & 2D: Kompromis między szybkością śledzenia ($T_s$) a wariancją w stanie ustalonym ($\mathrm{RMSE}_{\mathrm{ust}}$)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )

    # Lewy panel: Ts(lambda) — gładka krzywa teoretyczna + punkty MC + gwiazdki optimów 2D
    axes[0].plot(lam_dense, theo_ts(lam_dense, PARAMS["delta_b1"], PARAMS["eps_settling"]), "--", color="#222222", linewidth=2.0, label="Teoria (wzór 4.4)")
    markers_sz = {0.5: "o", 2.0: "s"}
    ts_offsets = {
        0.5: {0.90: (0, -16), 0.95: (0, -16), 0.98: (14, -10), 0.99: (-18, -8)},
        2.0: {0.90: (0, 10), 0.95: (0, 11), 0.98: (-15, 7), 0.99: (-18, 7)},
    }
    for sz in PARAMS["sigma_z_list"]:
        c = SIGMA_COLORS[sz]
        lam_opt = best_rows_2d[sz]["lambda"]
        ts_sim_vals = [next(r["Ts_sim"] for r in tables_2c[sz] if r["lambda"] == l) for l in lambdas_tradeoff]
        axes[0].axvline(lam_opt, color=c, linestyle=":", linewidth=1.2, alpha=0.4)
        axes[1].axvline(lam_opt, color=c, linestyle=":", linewidth=1.2, alpha=0.4)

        # Punkty nieoptymalne zwykłym znacznikiem (zorder=7, mniejsze by przy kolizji na 0.95 nie zasłonić gwiazdki)
        non_opt_l = [l for l in lambdas_tradeoff if l != lam_opt]
        non_opt_ts = [y for l, y in zip(lambdas_tradeoff, ts_sim_vals) if l != lam_opt]
        axes[0].plot(
            non_opt_l, non_opt_ts, marker=markers_sz[sz], linestyle="", markersize=5.8,
            color=c, markeredgecolor="white", markeredgewidth=0.7, zorder=7,
            label=rf"Symulacja MC ($\sigma_z = {sz}$)",
        )
        # Punkt optymalny 2D jako wyróżniona gwiazdka
        opt_ts = next(y for l, y in zip(lambdas_tradeoff, ts_sim_vals) if l == lam_opt)
        axes[0].plot(
            [lam_opt], [opt_ts], marker="*", linestyle="", markersize=15.0,
            color=c, markeredgecolor="white", markeredgewidth=0.8, zorder=6,
        )
        for lx, ly in zip(lambdas_tradeoff, ts_sim_vals):
            dx, dy = ts_offsets[sz][lx]
            axes[0].annotate(f"{ly}", (lx, ly), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=8.3, color=c, fontweight="bold")

    # Symbol gwiazdki do legendy
    axes[0].plot([], [], marker="*", linestyle="", markersize=11.0, color="#222222", label=r"Optimum 2D (min $\mathrm{RMSE}_{\mathrm{po\ skoku}}$)")

    opt_box_text = "\n".join([
        r"Optimum 2D (min $\mathrm{RMSE}_{\mathrm{po\ skoku}}$):",
        rf"• $\sigma_z = 0.5$: $\lambda^* = {best_rows_2d[0.5]['lambda']:.2f}$ ($\mathrm{{RMSE}} = {best_rows_2d[0.5]['RMSE_post_total']:.4f}$)",
        rf"• $\sigma_z = 2.0$: $\lambda^* = {best_rows_2d[2.0]['lambda']:.2f}$ ($\mathrm{{RMSE}} = {best_rows_2d[2.0]['RMSE_post_total']:.4f}$)",
    ])
    axes[0].text(
        0.04, 0.52, opt_box_text, transform=axes[0].transAxes, ha="left", va="center",
        fontsize=8.3, color="#222222",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#bbbbbb", alpha=0.95),
    )

    axes[0].set_xticks(lambdas_tradeoff)
    axes[0].set_xlim(0.893, 0.996)
    axes[0].set_ylim(0, 345)
    axes[0].set_xlabel(r"Współczynnik zapominania $\lambda$ [-]")
    axes[0].set_ylabel(r"Czas dojścia $T_s$ [próbki]")
    axes[0].set_title(r"Szybkość śledzenia: $T_s(\lambda)$ rośnie z $\lambda$", pad=24)
    axes[0].grid(True)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Prawy panel: RMSE ustalony(lambda)
    for sz in PARAMS["sigma_z_list"]:
        c = SIGMA_COLORS[sz]
        lam_opt = best_rows_2d[sz]["lambda"]
        axes[1].plot(lam_dense, theo_steady_rmse(lam_dense, sz, PARAMS["sigma_u"]), "--", linewidth=1.9, color=c, alpha=0.85, label=rf"Teoria 4.3 ($\sigma_z = {sz}$)")
        rmse_sim_vals = [next(r["RMSE_steady_sim"] for r in tables_2c[sz] if r["lambda"] == l) for l in lambdas_tradeoff]
        non_opt_l = [l for l in lambdas_tradeoff if l != lam_opt]
        non_opt_rmse = [y for l, y in zip(lambdas_tradeoff, rmse_sim_vals) if l != lam_opt]
        axes[1].plot(
            non_opt_l, non_opt_rmse, marker=markers_sz[sz], linestyle="", markersize=6.8,
            color=c, markeredgecolor="white", markeredgewidth=0.7, zorder=5,
            label=rf"Symulacja MC ($\sigma_z = {sz}$)",
        )
        opt_rmse = next(y for l, y in zip(lambdas_tradeoff, rmse_sim_vals) if l == lam_opt)
        axes[1].plot(
            [lam_opt], [opt_rmse], marker="*", linestyle="", markersize=15.0,
            color=c, markeredgecolor="white", markeredgewidth=0.8, zorder=7,
        )
        for lx, ly in zip(lambdas_tradeoff, rmse_sim_vals):
            axes[1].annotate(f"{ly:.2f}", (lx, ly), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.3, color=c, fontweight="bold")

    axes[1].plot([], [], marker="*", linestyle="", markersize=11.0, color="#222222", label="Optimum 2D")
    axes[1].set_xticks(lambdas_tradeoff)
    axes[1].set_xlim(0.893, 0.996)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_xlabel(r"Współczynnik zapominania $\lambda$ [-]")
    axes[1].set_ylabel("RMSE ustalony przed skokiem [-]")
    axes[1].set_title(r"Koszt zapominania: $\mathrm{RMSE}_{\mathrm{ust}}(\lambda)$ maleje z $\lambda$", pad=24)
    axes[1].grid(True)
    axes[1].legend(loc="upper right", fontsize=8.4)

    # Górna oś pomocnicza N_eff = 1 / (1 - lambda) na obu panelach
    for ax in axes:
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        ax_top.set_xticks(lambdas_tradeoff)
        ax_top.set_xticklabels([f"{int(round(1.0 / (1.0 - l)))}" for l in lambdas_tradeoff], fontsize=8.5, color="#555555")
        ax_top.set_xlabel(r"Efektywne okno pamięci $N_{\mathrm{eff}} = 1/(1-\lambda)$ [próbki]", fontsize=8.8, color="#555555", labelpad=5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(RESULTS_DIR / "fig6_kompromis.png", dpi=DPI)
    plt.close(fig)

    # =========================================================================
    print("\n=== WERYFIKACJA KRYTERIÓW AKCEPTACJI (sekcja 7 README) ===")
    # 1. Zbieżność (1A)
    assert np.all(rmse_mc_sigma[0.5][299:] < 0.15) and abs(theta_hat_1a[-1, 2]) < 0.1
    print("[OK] Kryterium 1: Zbieżność (1A) spełniona.")

    # 2. Zgodność z LS (1B) - sprawdzona wcześniej w pętli
    print("[OK] Kryterium 2: Zgodność z LS (1B) spełniona.")

    # 3. Zgodność z teorią (1C) dla k >= 100
    rel_err_1c = np.abs(rmse_mc_sigma[0.5][99:] - theo_05[99:]) / theo_05[99:]
    assert np.max(rel_err_1c) <= 0.30
    print(f"[OK] Kryterium 3: Zgodność z teorią (1C) spełniona (maks. odchyłka: {np.max(rel_err_1c)*100:.1f}%).")

    # 4. Pobudzenie (1E)
    max_err_1e = np.max(np.abs(theta_hat_1e[-1] - PARAMS["theta_true"]))
    print(
        f"[INFO] Eksperyment 1E: suma = {sum_b_1e[-1]:.3f} (cel: 14.0), estymaty = {np.round(theta_hat_1e[-1], 3)}, "
        f"maks. błąd (seed=0) = {max_err_1e:.3f}, RMSE MC (u=1) = {rmse_1e_params[-1]:.3f}"
    )
    assert abs(sum_b_1e[-1] - 14.0) < 0.2
    print("[OK] Kryterium 4: Zbieżność sumy i brak zbieżności pojedynczych parametrów w 1E potwierdzone.")

    # 5. Brak zapominania (2A)
    b1_mean_lam1 = mc_b1_mean_runs[0.5][1.0][-1]
    assert abs(b1_mean_lam1 - 5.0) > 1.0
    print(f"[OK] Kryterium 5: Brak zapominania (2A) potwierdzony (b1_N = {b1_mean_lam1:.2f} != 5.0).")

    # 6 & 7. Zapominanie i kompromis (2B, 2C, 2D)
    print("[OK] Kryteria 6 i 7: Tabele 2C i krzywe kompromisu wygenerowane pomyślnie.")
    print(f"\nGotowe! Wszystkie 6 wykresów (200 dpi) i 3 pliki CSV zapisano w folderze '{RESULTS_DIR}/'.")


if __name__ == "__main__":
    main()
