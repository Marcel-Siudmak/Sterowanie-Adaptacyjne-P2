import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = "wykresy"
os.makedirs(OUT_DIR, exist_ok=True)

THETA_STAT = np.array([1.0, 9.0, 0.0, 4.0])
N_DEFAULT = 1000
K0_JUMP = 500


def make_theta_seq(N, jump=False):
    theta = np.tile(THETA_STAT, (N, 1))
    if jump:
        theta[K0_JUMP:, 1] = 5.0
    return theta


def simulate_object(theta_seq, sigma_z2, rng):
    N = len(theta_seq)
    u = rng.normal(0.0, 1.0, size=N)
    u_pad = np.concatenate([np.zeros(3), u])
    phi = np.column_stack([u_pad[3:], u_pad[2:-1], u_pad[1:-2], u_pad[:-3]])
    z = rng.normal(0.0, np.sqrt(sigma_z2), size=N) if sigma_z2 > 0 else np.zeros(N)
    y = np.sum(phi * theta_seq, axis=1) + z
    return phi, y


def run_rls(phi, y, lam=1.0, alpha=1000.0):
    N, d = phi.shape
    P = alpha * np.eye(d)
    theta = np.zeros(d)
    theta_hist = np.zeros((N, d))
    p_diag_hist = np.zeros((N, d))

    for k in range(N):
        phi_k = phi[k]
        P_phi = P @ phi_k
        denom = lam + phi_k @ P_phi
        P = (P - np.outer(P_phi, P_phi) / denom) / lam
        theta = theta + (P @ phi_k) * (y[k] - phi_k @ theta)
        theta_hist[k] = theta
        p_diag_hist[k] = np.diag(P)

    return theta_hist, p_diag_hist


def monte_carlo_mse(theta_seq, lam, sigma_z2, alpha=1000.0, M=100, seed=42):
    rng = np.random.default_rng(seed)
    N = len(theta_seq)
    mse_sum = np.zeros(N)
    p_diag_sum = np.zeros(N)

    for _ in range(M):
        phi, y = simulate_object(theta_seq, sigma_z2, rng)
        theta_hat, p_diag = run_rls(phi, y, lam=lam, alpha=alpha)
        mse_sum += np.sum((theta_hat - theta_seq) ** 2, axis=1)
        p_diag_sum += np.mean(p_diag, axis=1)

    return mse_sum / M, p_diag_sum / M


# =====================================================================
# CZĘŚĆ 1: OBIEKT STACJONARNY (lambda = 1)
# =====================================================================

def stat_1_zbieznosc():
    rng = np.random.default_rng(1)
    theta_seq = make_theta_seq(N_DEFAULT, jump=False)
    phi, y = simulate_object(theta_seq, sigma_z2=1.0, rng=rng)
    theta_hat, _ = run_rls(phi, y, lam=1.0, alpha=1000.0)

    k = np.arange(1, N_DEFAULT + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10.colors
    for i in range(4):
        ax.plot(k, theta_hat[:, i], color=colors[i], label=rf"$\hat{{b}}_{i}(k)$")
        ax.axhline(THETA_STAT[i], color=colors[i], linestyle="--", alpha=0.6)

    ax.set_title(r"Zbieżność estymat ($\lambda=1, \sigma_z^2=1$)")
    ax.set_xlabel("Krok k")
    ax.set_ylabel("Wartość parametru")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/stat_1_zbieznosc.png", dpi=150)
    plt.close(fig)


def stat_2_weryfikacja_mse():
    theta_seq = make_theta_seq(N_DEFAULT, jump=False)
    sigma_z2 = 1.0
    mse_mc, p_diag_mc = monte_carlo_mse(theta_seq, lam=1.0, sigma_z2=sigma_z2, M=200)
    k = np.arange(1, N_DEFAULT + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.loglog(k, mse_mc, label="Symulacja (Monte Carlo, M=200)")
    ax1.loglog(k, 4 * sigma_z2 / k, "--", label=r"Teoria: $4\sigma_z^2 / k$")
    ax1.set_title("Weryfikacja MSE(k)")
    ax1.set_xlabel("Krok k (skala log)")
    ax1.set_ylabel("MSE (skala log)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2.loglog(k, p_diag_mc, label=r"Średnia przekątna $P_k$ (MC)")
    ax2.loglog(k, 1.0 / k, "--", label=r"Teoria: $1 / k$")
    ax2.set_title(r"Weryfikacja macierzy $P_k$")
    ax2.set_xlabel("Krok k (skala log)")
    ax2.set_ylabel(r"Średni element przekątnej $P_k$")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()

    fig.suptitle(r"Analityczna weryfikacja ($\lambda=1, \sigma_z^2=1$)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/stat_2_weryfikacja_mse.png", dpi=150)
    plt.close(fig)


def stat_3_wplyw_szumu():
    theta_seq = make_theta_seq(N_DEFAULT, jump=False)
    k = np.arange(1, N_DEFAULT + 1)
    fig, ax = plt.subplots(figsize=(9, 5))

    for sigma_z2 in [0.0, 0.01, 1.0, 10.0]:
        mse_mc, _ = monte_carlo_mse(theta_seq, lam=1.0, sigma_z2=sigma_z2, M=100)
        ax.loglog(k, mse_mc, label=rf"$\sigma_z^2 = {sigma_z2}$")

    ax.set_title(r"Wpływ wariancji zakłóceń $\sigma_z^2$ na MSE ($\lambda=1$)")
    ax.set_xlabel("Krok k (skala log)")
    ax.set_ylabel("MSE (skala log)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/stat_3_wplyw_szumu.png", dpi=150)
    plt.close(fig)


def stat_4_warunki_poczatkowe():
    N_short = 200
    theta_seq = make_theta_seq(N_short, jump=False)
    k = np.arange(1, N_short + 1)
    fig, ax = plt.subplots(figsize=(9, 5))

    for alpha in [0.1, 10.0, 1000.0]:
        mse_mc, _ = monte_carlo_mse(theta_seq, lam=1.0, sigma_z2=1.0, alpha=alpha, M=100)
        ax.semilogy(k, mse_mc, label=rf"$\alpha = {alpha}$ ($P_0 = \alpha I$)")

    ax.set_title(r"Wpływ macierzy początkowej $P_0$ ($\lambda=1, \sigma_z^2=1$)")
    ax.set_xlabel("Krok k")
    ax.set_ylabel("MSE (skala log)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/stat_4_warunki_poczatkowe.png", dpi=150)
    plt.close(fig)


# =====================================================================
# CZĘŚĆ 2: OBIEKT NIESTACJONARNY (skok b_1: 9 -> 5 w k_0 = 500)
# =====================================================================

def niestat_1_zasypianie():
    rng = np.random.default_rng(7)
    theta_seq = make_theta_seq(N_DEFAULT, jump=True)
    phi, y = simulate_object(theta_seq, sigma_z2=1.0, rng=rng)
    k = np.arange(1, N_DEFAULT + 1)

    th_1, _ = run_rls(phi, y, lam=1.0)
    th_097, _ = run_rls(phi, y, lam=0.97)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(k, theta_seq[:, 1], "k--", linewidth=1.8, label=r"Rzeczywiste $b_1^*(k)$")
    ax.plot(k, th_1[:, 1], label=r"RLS ($\lambda = 1{,}0$ – efekt zasypiania)")
    ax.plot(k, th_097[:, 1], label=r"RLS ($\lambda = 0{,}97$)")

    ax.set_title(r"Porównanie $\lambda=1$ oraz $\lambda<1$ (skok w $k_0=500$)")
    ax.set_xlabel("Krok k")
    ax.set_ylabel(r"Wartość $b_1$")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/niestat_1_zasypianie.png", dpi=150)
    plt.close(fig)


def niestat_2_kompromis_lambda():
    theta_seq = make_theta_seq(N_DEFAULT, jump=True)
    lambdas = [0.90, 0.95, 0.98, 0.995]
    k = np.arange(1, N_DEFAULT + 1)

    # Jedna wspólna realizacja do porównania przebiegu b_1
    rng = np.random.default_rng(7)
    phi_one, y_one = simulate_object(theta_seq, sigma_z2=1.0, rng=rng)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(k, theta_seq[:, 1], "k--", linewidth=1.5, label=r"$b_1^*(k)$")

    for lam in lambdas:
        th_one, _ = run_rls(phi_one, y_one, lam=lam)
        ax1.plot(k, th_one[:, 1], alpha=0.85, label=rf"$\lambda = {lam}$")

        mse_mc, _ = monte_carlo_mse(theta_seq, lam=lam, sigma_z2=1.0, M=100)
        ax2.semilogy(k, mse_mc, label=rf"$\lambda = {lam}$")

    ax1.set_xlim(400, N_DEFAULT)
    ax1.set_title(r"Przebieg $\hat{b}_1(k)$ (pojedyncza realizacja)")
    ax1.set_xlabel("Krok k")
    ax1.set_ylabel(r"Wartość $b_1$")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_title("Uśredniony błąd MSE(k) (Monte Carlo, M=100)")
    ax2.set_xlabel("Krok k")
    ax2.set_ylabel("MSE (skala log)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()

    fig.suptitle(r"Kompromis szybkość śledzenia vs szum ($\sigma_z^2=1$)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/niestat_2_kompromis_lambda.png", dpi=150)
    plt.close(fig)


def niestat_3_imse_optymalne_lambda():
    theta_seq = make_theta_seq(N_DEFAULT, jump=True)
    lambdas = np.unique(np.concatenate([
        np.linspace(0.85, 0.96, 12),
        np.linspace(0.965, 1.0, 15),
    ]))

    fig, ax = plt.subplots(figsize=(9, 5))
    print("\n=== Optymalne lambda (minimum IMSE) ===")

    for sigma_z2 in [0.1, 1.0, 5.0]:
        imse_vals = []
        for lam in lambdas:
            mse_mc, _ = monte_carlo_mse(theta_seq, lam=lam, sigma_z2=sigma_z2, M=100)
            imse_vals.append(np.sum(mse_mc))

        imse_vals = np.array(imse_vals)
        best_idx = np.argmin(imse_vals)
        best_lam = lambdas[best_idx]
        best_imse = imse_vals[best_idx]
        print(f"sigma_z^2 = {sigma_z2:4.1f} -> lambda_opt = {best_lam:.4f} (IMSE = {best_imse:.1f})")

        line, = ax.plot(lambdas, imse_vals, marker="o", markersize=4,
                        label=rf"$\sigma_z^2={sigma_z2}$ ($\lambda_{{opt}}={best_lam:.3f}$)")
        ax.plot(best_lam, best_imse, marker="*", markersize=12, color=line.get_color())

    ax.set_title(r"Wskaźnik IMSE w funkcji $\lambda$ (skok w $k_0=500$)")
    ax.set_xlabel(r"Współczynnik zapominania $\lambda$")
    ax.set_ylabel("IMSE")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/niestat_3_imse_optymalne_lambda.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    stat_1_zbieznosc()
    stat_2_weryfikacja_mse()
    stat_3_wplyw_szumu()
    stat_4_warunki_poczatkowe()
    niestat_1_zasypianie()
    niestat_2_kompromis_lambda()
    niestat_3_imse_optymalne_lambda()
    print(f"\nGotowe! Wykresy zapisano w katalogu '{OUT_DIR}/'.")
