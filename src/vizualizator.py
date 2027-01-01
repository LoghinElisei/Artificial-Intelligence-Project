
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from experimente import ETICHETE_TOPOLOGII
from pso import RezultatPSO
from model_smart_home import RezultatSimulare, SmartHomeProblem


PROIECTII_PREDEFINITE: Dict[str, Tuple[int, int]] = {
    "Baterie (t_charge_start vs soc_target)": (0, 1),
    "Încălzire (t_preheat_start vs temp_preheat)": (2, 3),
    "Ore de start (t_charge_start vs t_preheat_start)": (0, 2),
    "Ținte (soc_target vs temp_preheat)": (1, 3),
}


def formateaza_ora(ora_simulare: float) -> str:
    ora_ceas = ora_simulare % 24.0
    ore = int(ora_ceas)
    minute = int(round((ora_ceas - ore) * 60.0))
    if minute == 60:
        ore = (ore + 1) % 24
        minute = 0
    return f"{ore:02d}:{minute:02d}"


def calculeaza_grila_2d(
    problema: SmartHomeProblem,
    punct_referinta: Sequence[float],
    idx_x: int,
    idx_y: int,
    rezolutie: int = 42,
    lim_x: Optional[Tuple[float, float]] = None,
    lim_y: Optional[Tuple[float, float]] = None,
) -> Tuple[List[float], List[float], List[List[float]]]:
    if idx_x == idx_y:
        raise ValueError("Axele X și Y trebuie să corespundă unor variabile diferite.")

    x_min, x_max = lim_x if lim_x is not None else problema.bounds[idx_x]
    y_min, y_max = lim_y if lim_y is not None else problema.bounds[idx_y]

    xs = [x_min + i * (x_max - x_min) / (rezolutie - 1) for i in range(rezolutie)]
    ys = [y_min + j * (y_max - y_min) / (rezolutie - 1) for j in range(rezolutie)]

    matrice_z: List[List[float]] = []
    candidat = list(punct_referinta)

    for y_val in ys:
        linie: List[float] = []
        candidat[idx_y] = y_val
        for x_val in xs:
            candidat[idx_x] = x_val
            linie.append(problema.evaluate(candidat))
        matrice_z.append(linie)

    return xs, ys, matrice_z


def _descriere_variabile_fixate(
    problema: SmartHomeProblem,
    punct_referinta: Sequence[float],
    idx_x: int,
    idx_y: int,
) -> str:
    unitati = ["h", "%", "h", "°C"]
    piese = []
    for idx in range(problema.dim):
        if idx not in (idx_x, idx_y):
            piese.append(
                f"{problema.var_names[idx]}={punct_referinta[idx]:.2f}{unitati[idx]}"
            )
    return "Fixate (gbest): " + ", ".join(piese)


def creeaza_animatie_2d(
    problema: SmartHomeProblem,
    rezultat_pso: RezultatPSO,
    idx_x: int = 0,
    idx_y: int = 1,
    rezolutie: int = 40,
    interval_ms: int = 110,
    fig: Optional[Figure] = None,
    repeta: bool = False,
    la_final: Optional[Callable[[], None]] = None,
) -> Tuple[Figure, FuncAnimation]:

    if not rezultat_pso.istoric_pozitii:
        raise ValueError(
            "RezultatPSO nu conține istoricul pozițiilor. Rulează optimizeaza(salveaza_pozitii=True)."
        )
    if idx_x == idx_y:
        raise ValueError("Alege două variabile diferite pentru axele X și Y.")

    x_min, x_max = problema.bounds[idx_x]
    pad_x = 0.05 * (x_max - x_min)
    lim_x = (x_min - pad_x, x_max + pad_x)

    y_min, y_max = problema.bounds[idx_y]
    pad_y = 0.05 * (y_max - y_min)
    lim_y = (y_min - pad_y, y_max + pad_y)

    punct_ref = rezultat_pso.pozitie_optima
    xs, ys, matrice_z = calculeaza_grila_2d(
        problema, punct_ref, idx_x, idx_y, rezolutie=rezolutie, lim_x=lim_x, lim_y=lim_y
    )

    if fig is None:
        fig = plt.figure(figsize=(11.5, 5.2))
    else:
        fig.clear()

    grid = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.28)
    ax_2d = fig.add_subplot(grid[0, 0])
    ax_conv = fig.add_subplot(grid[0, 1])

    toate_z = sorted(val for linie in matrice_z for val in linie)
    z_min = toate_z[0]
    z_plafon = toate_z[int(0.80 * (len(toate_z) - 1))]
    if z_plafon <= z_min:
        z_plafon = toate_z[-1] + 1e-6
    niveluri = [z_min + i * (z_plafon - z_min) / 24.0 for i in range(25)]

    contur_plin = ax_2d.contourf(
        xs, ys, matrice_z, levels=niveluri, cmap="viridis_r", alpha=0.90, extend="max"
    )
    ax_2d.contour(
        xs, ys, matrice_z, levels=niveluri[::2], colors="white", linewidths=0.45, alpha=0.55
    )
    bara_culoare = fig.colorbar(contur_plin, ax=ax_2d, pad=0.02)
    bara_culoare.set_label("Cost total estimat (RON)", fontsize=9)

    ax_2d.set_xlim(lim_x)
    ax_2d.set_ylim(lim_y)
    for x_lim in (x_min, x_max):
        ax_2d.axvline(x_lim, color="white", linestyle="--", linewidth=1.0, alpha=0.8)
    for y_lim in (y_min, y_max):
        ax_2d.axhline(y_lim, color="white", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_2d.set_xlabel(problema.etichete_variabile[idx_x], fontsize=10)
    ax_2d.set_ylabel(problema.etichete_variabile[idx_y], fontsize=10)

    nume_topo = ETICHETE_TOPOLOGII.get(rezultat_pso.topologie, rezultat_pso.topologie)
    ax_2d.set_title(
        f"Evoluția roiului PSO — {nume_topo}\n"
        f"{_descriere_variabile_fixate(problema, punct_ref, idx_x, idx_y)}",
        fontsize=10.5,
        fontweight="bold",
    )

    gbest_xs = [g[idx_x] for g in rezultat_pso.istoric_gbest]
    gbest_ys = [g[idx_y] for g in rezultat_pso.istoric_gbest]

    poz_init = rezultat_pso.istoric_pozitii[0]
    scatter_roi = ax_2d.scatter(
        [p[idx_x] for p in poz_init],
        [p[idx_y] for p in poz_init],
        s=44,
        c="#ffeb3b",
        edgecolors="#111111",
        linewidths=0.85,
        zorder=5,
        label="Particule",
    )
    (traiectorie_gbest,) = ax_2d.plot(
        [gbest_xs[0]],
        [gbest_ys[0]],
        color="#ff1744",
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        zorder=6,
        label="Traiectorie optim global",
    )
    (marker_gbest,) = ax_2d.plot(
        [gbest_xs[0]],
        [gbest_ys[0]],
        marker="*",
        markersize=15,
        color="#ff1744",
        markeredgecolor="white",
        markeredgewidth=0.9,
        linestyle="None",
        zorder=7,
        label="gbest curent",
    )
    ax_2d.legend(loc="lower right", fontsize=8.5, framealpha=0.88)

    caseta_info = ax_2d.text(
        0.02,
        0.03,
        "",
        transform=ax_2d.transAxes,
        fontsize=8.8,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="#555"),
        zorder=8,
    )

    convergenta = rezultat_pso.istoric_convergenta
    numar_cadre = len(convergenta)
    iteratii = list(range(numar_cadre))

    ax_conv.plot(iteratii, convergenta, color="#cccccc", linewidth=1.2, linestyle=":")
    (linie_conv,) = ax_conv.plot(
        [0], [convergenta[0]], color="#d62728", linewidth=2.2, label="Cost gbest"
    )
    (punct_conv,) = ax_conv.plot(
        [0], [convergenta[0]], marker="o", color="#d62728", markersize=6.5
    )

    c_min = min(convergenta)
    c_max = max(convergenta)
    marja = max(0.25, 0.10 * (c_max - c_min))
    ax_conv.set_xlim(0, max(1, numar_cadre - 1))
    ax_conv.set_ylim(c_min - marja, c_max + marja)
    ax_conv.set_title("Convergență gbest în timp real", fontsize=10.5, fontweight="bold")
    ax_conv.set_xlabel("Iterația (t)", fontsize=9.5)
    ax_conv.set_ylabel("Cost total (RON)", fontsize=9.5)
    ax_conv.grid(True, linestyle="--", alpha=0.45)
    ax_conv.legend(loc="upper right", fontsize=8.5)

    fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.12)

    def actualizeaza_cadru(cadru: int):
        poz_t = rezultat_pso.istoric_pozitii[cadru]
        scatter_roi.set_offsets([[p[idx_x], p[idx_y]] for p in poz_t])

        traiectorie_gbest.set_data(gbest_xs[: cadru + 1], gbest_ys[: cadru + 1])
        marker_gbest.set_data([gbest_xs[cadru]], [gbest_ys[cadru]])

        linie_conv.set_data(iteratii[: cadru + 1], convergenta[: cadru + 1])
        punct_conv.set_data([cadru], [convergenta[cadru]])

        gb = rezultat_pso.istoric_gbest[cadru]
        caseta_info.set_text(
            f"Iterația: {cadru}/{numar_cadre - 1}\n"
            f"Cost gbest: {convergenta[cadru]:.4f} RON\n"
            f"{problema.var_names[idx_x]}={gb[idx_x]:.2f}, "
            f"{problema.var_names[idx_y]}={gb[idx_y]:.2f}"
        )
        if cadru == numar_cadre - 1 and la_final is not None:
            la_final()

        return scatter_roi, traiectorie_gbest, marker_gbest, linie_conv, punct_conv, caseta_info

    actualizeaza_cadru(0)

    animatie = FuncAnimation(
        fig,
        actualizeaza_cadru,
        frames=numar_cadre,
        interval=interval_ms,
        blit=False,
        repeat=repeta,
    )
    return fig, animatie


def deseneaza_profil_24h(
    problema: SmartHomeProblem,
    x_optim: Sequence[float],
    titlu_suplimentar: str = "",
    fig: Optional[Figure] = None,
    afiseaza: bool = False,
) -> Tuple[Figure, RezultatSimulare]:
    sim = problema.simuleaza(x_optim)
    t_charge_start, soc_target, t_preheat_start, temp_preheat = x_optim

    if fig is None:
        fig = plt.figure(figsize=(11.5, 8.2))
    else:
        fig.clear()

    axe = fig.subplots(3, 1, sharex=True)
    ax_putere, ax_bat, ax_temp = axe

    ore = sim.ore_simulare
    ora_final = problema.ora_start + 24.0
    ora_schimb_tarif = problema.ora_final_tarif_ieftin

    for ax in axe:
        ax.axvspan(
            problema.ora_start,
            ora_schimb_tarif,
            color="#e8f5e9",
            alpha=0.55,
            zorder=0,
        )
        ax.axvspan(
            ora_schimb_tarif,
            ora_final,
            color="#ffebee",
            alpha=0.55,
            zorder=0,
        )
        ax.axvline(
            ora_schimb_tarif,
            color="#b71c1c",
            linestyle="--",
            linewidth=1.1,
            alpha=0.8,
            zorder=1,
        )
        ax.grid(True, linestyle=":", alpha=0.55, zorder=1)

    ax_putere.fill_between(
        ore, 0, sim.putere_solara_kw, color="#ffca28", alpha=0.35, label="Producție solară PV"
    )
    ax_putere.plot(ore, sim.putere_solara_kw, color="#f57f17", linewidth=1.8)
    ax_putere.plot(
        ore, sim.consum_baza_kw, color="#546e7a", linestyle="--", linewidth=1.4, label="Consum de bază"
    )
    ax_putere.plot(
        ore, sim.consum_total_kw, color="#1565c0", linewidth=2.0, label="Consum total (bază + pompă)"
    )
    ax_putere.plot(
        ore, sim.import_retea_kw, color="#c62828", linewidth=1.7, label="Import din rețea"
    )
    ax_putere.axhline(
        problema.limita_retea_kw,
        color="#6a1b9a",
        linestyle=":",
        linewidth=1.2,
        label=f"Prag putere rețea ({problema.limita_retea_kw:.1f} kW)",
    )
    ax_putere.set_ylabel("Putere (kW)")
    ax_putere.set_ylim(0, ax_putere.get_ylim()[1] * 1.25)
    ax_putere.legend(loc="upper left", ncol=3, fontsize=8.0, framealpha=0.92)

    ax_putere.text(
        13.0,
        1.02,
        f"Tarif ieftin ({problema.tarif_ieftin:.2f} RON/kWh)",
        transform=ax_putere.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#1b5e20",
        fontweight="bold",
    )
    ax_putere.text(
        25.0,
        1.02,
        f"Tarif scump ({problema.tarif_scump:.2f} RON/kWh)",
        transform=ax_putere.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#b71c1c",
        fontweight="bold",
    )
    ax_bat.plot(ore, sim.soc_procent, color="#2e7d32", linewidth=2.3, label="SoC baterie (%)")
    ax_bat.axhline(
        soc_target,
        color="#2e7d32",
        linestyle=":",
        linewidth=1.3,
        label=f"soc_target = {soc_target:.1f}%",
    )
    ax_bat.axvline(
        t_charge_start,
        color="#00695c",
        linestyle="-.",
        linewidth=1.3,
        label=f"t_charge_start = {formateaza_ora(t_charge_start)}",
    )
    ax_bat.set_ylim(-3, 108)
    ax_bat.set_ylabel("SoC baterie (%)", color="#1b5e20")

    ax_bat_p = ax_bat.twinx()
    ax_bat_p.bar(
        ore,
        sim.putere_baterie_kw,
        width=0.20,
        alpha=0.32,
        color=["#43a047" if p >= 0 else "#e53935" for p in sim.putere_baterie_kw],
        label="Flux baterie (+înc. / -desc. kW)",
    )
    ax_bat_p.axhline(0.0, color="#666666", linewidth=0.8)
    ax_bat_p.set_ylabel("Flux baterie (kW)", color="#444444")
    ax_bat_p.set_ylim(-problema.putere_max_baterie_kw * 1.35, problema.putere_max_baterie_kw * 1.35)

    linii1, et1 = ax_bat.get_legend_handles_labels()
    linii2, et2 = ax_bat_p.get_legend_handles_labels()
    ax_bat.legend(linii1 + linii2, et1 + et2, loc="upper left", ncol=2, fontsize=8.2, framealpha=0.9)

    ax_temp.axhspan(
        problema.temp_confort_min,
        problema.temp_confort_max,
        color="#bbdefb",
        alpha=0.38,
        label=f"Zonă confort [{problema.temp_confort_min:.0f}–{problema.temp_confort_max:.0f}°C]",
    )
    ax_temp.plot(
        ore, sim.temp_interioara_c, color="#d84315", linewidth=2.3, label="Temperatură interioară (°C)"
    )
    ax_temp.plot(
        ore, sim.temp_tinta_c, color="#6a1b9a", linestyle="--", linewidth=1.3, label="Temperatură țintă (°C)"
    )
    ax_temp.plot(
        ore, sim.temp_exterioara_c, color="#0277bd", linestyle="-.", linewidth=1.5, label="Temperatură exterioară (°C)"
    )
    ax_temp.axvline(
        t_preheat_start,
        color="#ef6c00",
        linestyle="-.",
        linewidth=1.3,
        label=f"t_preheat_start = {formateaza_ora(t_preheat_start)} ({temp_preheat:.1f}°C)",
    )
    ax_temp.set_ylabel("Temperatură (°C)")
    ax_temp.set_xlabel("Ora zilei (fereastră 24h: 07:00 → 07:00)")
    ax_temp.legend(loc="lower left", ncol=3, fontsize=8.2, framealpha=0.9)

    marcaje_x = [problema.ora_start + 2 * k for k in range(13)]
    ax_temp.set_xlim(problema.ora_start, ora_final)
    ax_temp.set_xticks(marcaje_x)
    ax_temp.set_xticklabels([formateaza_ora(h) for h in marcaje_x])

    penalitati = sim.penalitate_frig + sim.penalitate_cald + sim.penalitate_varf
    prefix = f"{titlu_suplimentar} — " if titlu_suplimentar else ""
    fig.suptitle(
        f"{prefix}Profil optim 24h | Cost total: {sim.cost_total:.2f} RON "
        f"(Energie: {sim.cost_energie:.2f} RON, Penalități: {penalitati:.3f} RON)\n"
        f"t_charge={formateaza_ora(t_charge_start)}, soc_target={soc_target:.1f}%, "
        f"t_preheat={formateaza_ora(t_preheat_start)}, temp_preheat={temp_preheat:.2f}°C | "
        f"Rețea zi/noapte: {sim.retea_zi_kwh:.2f}/{sim.retea_noapte_kwh:.2f} kWh",
        fontsize=10.2,
        fontweight="bold",
    )

    fig.subplots_adjust(left=0.07, right=0.93, top=0.89, bottom=0.08, hspace=0.18)

    if afiseaza:
        plt.show()

    return fig, sim


if __name__ == "__main__":
    from pso import OptimizatorPSO, PSOParams

    problema = SmartHomeProblem()
    parametri = PSOParams(
        num_particles=30,
        max_iterations=80,
        w=0.73,
        c1=2.0,
        c2=2.0,
        v_max_alpha=0.15,
        neighborhood_size=5,
        topology="gbest",
    )
    rezultat = OptimizatorPSO(problema, parametri).optimizeaza(seed=42, salveaza_pozitii=True)

    fig_anim, anim_ref = creeaza_animatie_2d(problema, rezultat, idx_x=0, idx_y=1)
    fig_prof, _ = deseneaza_profil_24h(
        problema, rezultat.pozitie_optima, titlu_suplimentar="PSO gbest"
    )
    plt.show()