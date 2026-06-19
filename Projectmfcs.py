import numpy as np
from scipy.special import erfc
from scipy.optimize import brentq

# =====================================================
# System Parameters
# =====================================================
Bch = 120e3          # Channel bandwidth (Hz)
alpha = 0.35         # RRC roll-off factor
CN0_dBHz = 59.0      # Carrier-to-noise density ratio (dB-Hz)
BER_MAX = 1e-5       # BER requirement

NCYC = 4.0           # Minimum carrier cycles per bit
NSAMP = 12.0         # Samples per carrier cycle
FS_MAX = 6e6         # Maximum sampling frequency (Hz)

# =====================================================
# BPSK Functions
# =====================================================
def ber_bpsk(ebn0_db):
    """
    Theoretical BER of coherent BPSK.
    """
    gamma = 10 ** (np.asarray(ebn0_db) / 10)
    return 0.5 * erfc(np.sqrt(gamma))


def ebn0_from_rate(rb):
    """
    Compute Eb/N0 from bit rate.
    """
    return CN0_dBHz - 10 * np.log10(rb)


# =====================================================
# Required Eb/N0 for BER = 1e-5
# =====================================================
gamma_req = brentq(
    lambda g: 0.5 * erfc(np.sqrt(g)) - BER_MAX,
    0.01,
    100
)

gamma_req_db = 10 * np.log10(gamma_req)

# =====================================================
# Closed-form Limits
# =====================================================
rb_ber = 10 ** ((CN0_dBHz - gamma_req_db) / 10)
rb_bw = Bch / (1 + alpha)

rb_opt = min(rb_ber, rb_bw)

print("\n===== Closed-Form Analysis =====")
print(f"Required Eb/N0 = {gamma_req_db:.3f} dB")
print(f"BER-limited Rb = {rb_ber:.2f} bps")
print(f"Bandwidth-limited Rb = {rb_bw:.2f} bps")
print(f"Optimal Rb = {rb_opt:.2f} bps")

# =====================================================
# Grid Search Optimization
# =====================================================
rb_grid = np.arange(10e3, 100e3 + 1, 1e3)
fc_grid = np.arange(100e3, 500e3 + 1, 25e3)

best = None

for rb in rb_grid:

    ebn0_db = ebn0_from_rate(rb)
    ber = float(ber_bpsk(ebn0_db))

    for fc in fc_grid:

        feasible = (
            ber <= BER_MAX and
            (1 + alpha) * rb <= Bch and
            (fc / rb) >= NCYC and
            (NSAMP * fc) <= FS_MAX
        )

        if feasible:

            eta = rb / Bch

            candidate = (
                eta,      # maximize spectral efficiency
                -fc,      # prefer lower carrier frequency
                rb,
                fc,
                ber
            )

            if best is None or candidate > best:
                best = candidate

# =====================================================
# Check if Solution Exists
# =====================================================
if best is None:
    print("\nNo feasible solution found.")
    exit()

eta, _, rb_best, fc_best, ber_best = best

# =====================================================
# Shannon Limit Comparison
# =====================================================
shannon_ebn0 = (2 ** eta - 1) / eta
shannon_db = 10 * np.log10(shannon_ebn0)

gap_db = gamma_req_db - shannon_db

print("\n===== Optimal Design =====")
print(f"Bit Rate (Rb)       : {rb_best:.0f} bps")
print(f"Carrier Frequency   : {fc_best:.0f} Hz")
print(f"Spectral Efficiency : {eta:.4f} bits/s/Hz")
print(f"BER                 : {ber_best:.3e}")
print(f"Shannon Limit       : {shannon_db:.3f} dB")
print(f"Gap to Shannon      : {gap_db:.3f} dB")

# =====================================================
# Monte Carlo BER Validation
# =====================================================
def simulate_bpsk(ebn0_db, nbits=100000, seed=11):
    """
    Monte Carlo simulation of coherent BPSK.
    """

    rng = np.random.default_rng(seed)

    bits = rng.integers(0, 2, nbits)

    symbols = 2 * bits - 1

    gamma = 10 ** (ebn0_db / 10)

    noise_std = np.sqrt(1 / (2 * gamma))

    noise = rng.normal(0, noise_std, nbits)

    received = symbols + noise

    detected = (received >= 0).astype(int)

    errors = np.sum(bits != detected)

    return errors / nbits


mc_ber = simulate_bpsk(gamma_req_db)

print("\n===== Monte Carlo Validation =====")
print(f"Simulated BER = {mc_ber:.3e}")
print(f"Theoretical BER = {BER_MAX:.3e}")