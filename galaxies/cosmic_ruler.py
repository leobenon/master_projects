"""Explore the CMB acoustic ruler in a flat background cosmology.

Run without dependencies:
    python3 cosmic_ruler.py --ede 10 --match-angle
For interactive plots:
    python3 -m pip install matplotlib
    python3 cosmic_ruler.py --plot

The Gaussian EDE fraction is a teaching approximation motivated by the
transient early component in Poulin et al. (2019), doi:10.1103/PhysRevLett.122.221301,
and Poulin, Smith & Karwal (2023), doi:10.1016/j.dark.2023.101348.
It holds recombination and physical matter/radiation densities fixed and
does not fit CMB spectra or calculate cosmological perturbations.
"""
import argparse
import math

C = 299792.458  # km/s
OMEGA_B = 0.02237  # Physical density: Omega_b * (H0/100)**2
OMEGA_M = 0.1424
OMEGA_R = 4.18e-5
OMEGA_GAMMA = 2.47e-5
Z_STAR = 1089.9
A_STAR = 1 / (1 + Z_STAR)
A_CENTER = 1 / 3501
WIDTH = 0.55  # Standard deviation in ln(a)
H0_BASE = 67.4


def integrate(fn, start, stop, steps=512):
    """Composite Simpson integration; steps must be positive and even."""
    step = (stop - start) / steps
    total = fn(start) + fn(stop)
    for index in range(1, steps):
        total += (4 if index % 2 else 2) * fn(start + index * step)
    return total * step / 3


def inverse_a2_hubble(a, h0, peak):
    """Return 1 / (a^2 H), finite at a=0 in the radiation-era limit."""
    omega_lambda = (h0 / 100) ** 2 - OMEGA_M - OMEGA_R
    fraction = 0.0 if a == 0 else peak * math.exp(-0.5 * (math.log(a / A_CENTER) / WIDTH) ** 2)
    return math.sqrt((1 - fraction) /
                     (OMEGA_R + OMEGA_M * a + omega_lambda * a**4)) / 100


def sound_horizon(a, h0, peak):
    """Comoving radius in Mpc, integrating the varying plasma sound speed."""
    baryon_loading = 3 * OMEGA_B / (4 * OMEGA_GAMMA)
    return integrate(lambda x: C * inverse_a2_hubble(x, h0, peak)
                     / math.sqrt(3 * (1 + baryon_loading * x)), 0, a)


def comoving_distance(h0, peak):
    """Comoving distance to photon decoupling in Mpc, integrated in log(a)."""
    def integrand(log_a):
        a = math.exp(log_a)
        return C * a * inverse_a2_hubble(a, h0, peak)
    return integrate(integrand, math.log(A_STAR), 0)


def acoustic_angle(h0, peak):
    """Small-angle acoustic scale in radians."""
    return sound_horizon(A_STAR, h0, peak) / comoving_distance(h0, peak)


def match_angle(peak):
    """Find the H0 that restores the baseline angle with all other inputs fixed."""
    target = acoustic_angle(H0_BASE, 0)
    low, high = 45.0, 125.0
    for _ in range(32):
        midpoint = (low + high) / 2
        if acoustic_angle(midpoint, peak) < target:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2


def interactive_plot(initial_h0, initial_peak):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, Slider

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8))
    fig.subplots_adjust(bottom=.31, top=.83, wspace=.33)
    fig.suptitle("The CMB acoustic ruler", fontsize=17)
    x = [index / 100 for index in range(101)]
    baseline_radii = [sound_horizon(a * A_STAR, H0_BASE, 0) for a in x]
    base_angle = math.degrees(acoustic_angle(H0_BASE, 0))
    axes[0].plot(x, baseline_radii, "--", color="#536988", label="Baseline ΛCDM")
    line, = axes[0].plot(x, baseline_radii, color="#a34e0d", label="Your model")
    axes[0].set(xlabel="Scale factor / scale factor at decoupling",
                ylabel="Comoving sound horizon [Mpc]", xlim=(0, 1), ylim=(0, 160))
    axes[0].legend(loc="upper left")
    bars = axes[1].bar(["Baseline", "Your model"], [base_angle, base_angle],
                       color=["#536988", "#a34e0d"], width=.5)
    axes[1].set(ylabel="Acoustic angle [degrees]", ylim=(0, .85))
    axes[1].axhline(base_angle, color="#536988", linestyle="--", linewidth=1)
    result = fig.text(.5, .87, "", ha="center")
    fig.text(.5, .045, "Background-only experiment. Physical matter densities and decoupling redshift are fixed.",
             ha="center", fontsize=9)

    ede = Slider(fig.add_axes([.24, .20, .52, .035]), "Peak EDE [%]", 0, 20,
                 valinit=100 * initial_peak, valstep=.5)
    h0 = Slider(fig.add_axes([.24, .13, .52, .035]), "H₀ [km/s/Mpc]", 45, 125,
                valinit=initial_h0)
    button = Button(fig.add_axes([.79, .12, .18, .055]), "Match CMB angle")

    def redraw(_=None):
        peak = ede.val / 100
        radii = [sound_horizon(a * A_STAR, h0.val, peak) for a in x]
        distance = comoving_distance(h0.val, peak)
        angle = math.degrees(radii[-1] / distance)
        line.set_ydata(radii)
        bars[1].set_height(angle)
        result.set_text(f"At decoupling:   rₛ = {radii[-1]:.1f} Mpc    "
                        f"Dₘ = {distance / 1000:.2f} Gpc    θₛ = {angle:.3f}°")
        fig.canvas.draw_idle()

    ede.on_changed(redraw)
    h0.on_changed(redraw)
    button.on_clicked(lambda _: h0.set_val(match_angle(ede.val / 100)))
    redraw()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ede", type=float, default=0, help="Peak EDE percentage, 0 to 20")
    parser.add_argument("--h0", type=float, default=H0_BASE, help="H0 in km/s/Mpc, 45 to 125")
    parser.add_argument("--match-angle", action="store_true", help="Solve for H0 at the baseline acoustic angle")
    parser.add_argument("--plot", action="store_true", help="Open the interactive Matplotlib view")
    args = parser.parse_args()
    if not 0 <= args.ede <= 20 or not 45 <= args.h0 <= 125:
        parser.error("Use 0 <= --ede <= 20 and 45 <= --h0 <= 125.")
    peak = args.ede / 100
    h0 = match_angle(peak) if args.match_angle else args.h0
    if args.plot:
        try:
            interactive_plot(h0, peak)
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            parser.exit(1, "For interactive plots, install matplotlib: python3 -m pip install matplotlib\n")
    else:
        print(f"H0 = {h0:.2f} km/s/Mpc | peak EDE = {args.ede:.1f}%")
        print(f"r_s = {sound_horizon(A_STAR, h0, peak):.2f} Mpc")
        print(f"D_M = {comoving_distance(h0, peak):.2f} Mpc")
        print(f"theta_s = {math.degrees(acoustic_angle(h0, peak)):.5f} degrees")


if __name__ == "__main__":
    main()
