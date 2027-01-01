from dataclasses import dataclass, replace
import statistics
import time
from typing import Callable, Dict, List, Optional, Sequence

from pso import OptimizatorPSO, PSOParams, RezultatPSO, TOPOLOGII_VALIDE
from model_smart_home import SmartHomeProblem

ETICHETE_TOPOLOGII: Dict[str, str] = {
    "gbest": "gbest (global)",
    "lbest_social": "lbest social (inel pe indici)",
    "lbest_geographical": "lbest geografic (distanță normalizată)",
}

CULORI_TOPOLOGII: Dict[str, str] = {
    "gbest": "#d62728",               # rosu
    "lbest_social": "#1f77b4",        # albastru
    "lbest_geographical": "#2ca02c",  # verde
}


@dataclass
class RezultatExperimentTopologie:

    topologie: str
    seeduri: List[int]
    costuri_finale: List[float]
    best: float
    worst: float
    mean: float
    std: float
    median: float
    timp_mediu_s: float
    curba_medie: List[float]
    curba_std: List[float]
    cel_mai_bun_rezultat: RezultatPSO


def ruleaza_experimente(
    problema: SmartHomeProblem,
    parametri_baza: Optional[PSOParams] = None,
    numar_rulari: int = 20,
    seed_start: int = 100,
    topologii: Sequence[str] = TOPOLOGII_VALIDE,
    callback_progres: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, RezultatExperimentTopologie]:

    if parametri_baza is None:
        parametri_baza = PSOParams(
            num_particles=30,
            max_iterations=80,
            w=0.73,
            c1=2.0,
            c2=2.0,
            v_max_alpha=0.15,
            neighborhood_size=5,
            topology="gbest",
        )

    seeduri = [seed_start + i for i in range(numar_rulari)]
    rezultate: Dict[str, RezultatExperimentTopologie] = {}
    total_rulari = len(topologii) * numar_rulari
    contor_curent = 0

    for topologie in topologii:
        parametri = replace(parametri_baza, topology=topologie)
        optimizator = OptimizatorPSO(problema, parametri)

        costuri_finale: List[float] = []
        timpi_rulare: List[float] = []
        toate_curbele: List[List[float]] = []
        cel_mai_bun: Optional[RezultatPSO] = None

        for idx_seed, seed in enumerate(seeduri, start=1):
            t0 = time.perf_counter()
            rez = optimizator.optimizeaza(seed=seed, salveaza_pozitii=False)
            durata = time.perf_counter() - t0

            costuri_finale.append(rez.cost_optim)
            timpi_rulare.append(durata)
            toate_curbele.append(rez.istoric_convergenta)

            if cel_mai_bun is None or rez.cost_optim < cel_mai_bun.cost_optim:
                cel_mai_bun = rez

            contor_curent += 1
            if callback_progres is not None:
                callback_progres(
                    contor_curent,
                    total_rulari,
                    f"{topologie}: rularea {idx_seed}/{numar_rulari} (seed={seed})",
                )

        # Statistici pe costurile finale
        best_val = min(costuri_finale)
        worst_val = max(costuri_finale)
        mean_val = statistics.mean(costuri_finale)
        std_val = statistics.stdev(costuri_finale) if len(costuri_finale) > 1 else 0.0
        median_val = statistics.median(costuri_finale)
        timp_mediu = statistics.mean(timpi_rulare)

        numar_puncte = len(toate_curbele[0])
        curba_medie: List[float] = []
        curba_std: List[float] = []
        for t in range(numar_puncte):
            valori_t = [curba[t] for curba in toate_curbele]
            curba_medie.append(statistics.mean(valori_t))
            curba_std.append(statistics.stdev(valori_t) if len(valori_t) > 1 else 0.0)

        assert cel_mai_bun is not None
        rezultate[topologie] = RezultatExperimentTopologie(
            topologie=topologie,
            seeduri=seeduri,
            costuri_finale=costuri_finale,
            best=best_val,
            worst=worst_val,
            mean=mean_val,
            std=std_val,
            median=median_val,
            timp_mediu_s=timp_mediu,
            curba_medie=curba_medie,
            curba_std=curba_std,
            cel_mai_bun_rezultat=cel_mai_bun,
        )

    return rezultate


def formateaza_tabel_statistici(
    rezultate: Dict[str, RezultatExperimentTopologie],
    problema: Optional[SmartHomeProblem] = None,
) -> str:

    linii: List[str] = []
    prima = next(iter(rezultate.values()))
    p = prima.cel_mai_bun_rezultat.parametri
    mod_w = (
        f"liniar {p.w_start:.2f}->{p.w_final:.2f}"
        if p.w_descrescator_liniar
        else f"fix {p.w:.2f}"
    )

    linii.append("=" * 92)
    linii.append(
        f"COMPARAȚIE STATISTICĂ PSO ({len(prima.seeduri)} rulări independente | "
        f"N={p.num_particles}, iter={p.max_iterations}, w={mod_w}, "
        f"c1={p.c1}, c2={p.c2}, k={p.neighborhood_size})"
    )
    linii.append("=" * 92)
    linii.append(
        f"{'Topologie':<22} | {'Best':>9} | {'Mean':>9} | {'Std':>9} | "
        f"{'Median':>9} | {'Worst':>9} | {'Timp(s)':>7}"
    )
    linii.append("-" * 92)

    for topologie, rez in rezultate.items():
        linii.append(
            f"{topologie:<22} | {rez.best:9.4f} | {rez.mean:9.4f} | "
            f"{rez.std:9.4f} | {rez.median:9.4f} | {rez.worst:9.4f} | "
            f"{rez.timp_mediu_s:7.3f}"
        )

    linii.append("=" * 92)

    # Identificam cea mai buna solutie globala dintre toate topologiile
    topologie_castigatoare = min(rezultate.values(), key=lambda r: r.best)
    best_pso = topologie_castigatoare.cel_mai_bun_rezultat
    x = best_pso.pozitie_optima

    linii.append(
        f"Cel mai bun cost global : {best_pso.cost_optim:.4f} RON "
        f"(topologie: {topologie_castigatoare.topologie}, seed={best_pso.seed})"
    )
    linii.append(
        f"Variabile optime        : t_charge_start={x[0]:.2f}h, "
        f"soc_target={x[1]:.1f}%, t_preheat_start={x[2]:.2f}h, "
        f"temp_preheat={x[3]:.2f}°C"
    )

    if problema is not None:
        # Comparatie cu scenariul de baza (fara incarcare din retea si fara pre-incalzire)
        cost_baza = problema.evaluate([19.0, 0.0, 19.0, 20.0])
        economie_ron = cost_baza - best_pso.cost_optim
        economie_proc = 100.0 * economie_ron / cost_baza if cost_baza > 0 else 0.0
        sim = problema.simuleaza(x)
        penalitati = sim.penalitate_frig + sim.penalitate_cald + sim.penalitate_varf

        linii.append(
            f"Față de scenariul de bază ({cost_baza:.2f} RON): "
            f"economie {economie_ron:.2f} RON/zi ({economie_proc:.1f}%)"
        )
        linii.append(
            f"Detalii simulare optimă : Energie={sim.cost_energie:.2f} RON | "
            f"Penalități={penalitati:.4f} RON | "
            f"Rețea zi/noapte={sim.retea_zi_kwh:.2f}/{sim.retea_noapte_kwh:.2f} kWh | "
            f"SoC final={sim.soc_final_procent:.1f}% | "
            f"T_in=[{sim.temp_min_c:.2f}, {sim.temp_max_c:.2f}]°C"
        )

    return "\n".join(linii)


def deseneaza_convergenta(
    rezultate: Dict[str, RezultatExperimentTopologie],
    ax=None,
    afiseaza_banda_std: bool = True,
    afiseaza: bool = True,
    salveaza_cale: Optional[str] = None,
):
    import matplotlib.pyplot as plt

    figura_creata = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))
        figura_creata = True
    else:
        fig = ax.figure

    for topologie, rez in rezultate.items():
        iteratii = list(range(len(rez.curba_medie)))
        culoare = CULORI_TOPOLOGII.get(topologie, None)
        eticheta = (
            f"{ETICHETE_TOPOLOGII.get(topologie, topologie)} "
            f"(Mean={rez.mean:.3f}, Std={rez.std:.3f})"
        )

        ax.plot(
            iteratii,
            rez.curba_medie,
            label=eticheta,
            color=culoare,
            linewidth=2.2,
        )

        if afiseaza_banda_std:
            lim_inf = [m - s for m, s in zip(rez.curba_medie, rez.curba_std)]
            lim_sup = [m + s for m, s in zip(rez.curba_medie, rez.curba_std)]
            ax.fill_between(iteratii, lim_inf, lim_sup, color=culoare, alpha=0.14)

    numar_rulari = len(next(iter(rezultate.values())).seeduri)
    ax.set_title(
        f"Comparație convergență medie PSO ({numar_rulari} rulări independente)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Iterația (t)")
    ax.set_ylabel("Cost total minim gbest (RON)")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", frameon=True)

    if figura_creata:
        fig.tight_layout()

    if salveaza_cale:
        fig.savefig(salveaza_cale, dpi=150, bbox_inches="tight")

    if afiseaza and figura_creata:
        plt.show()

    return fig, ax


if __name__ == "__main__":
    problema = SmartHomeProblem()
    parametri_default = PSOParams(
        num_particles=30,
        max_iterations=80,
        w=0.73,
        c1=2.0,
        c2=2.0,
        v_max_alpha=0.15,
        neighborhood_size=5,
        topology="gbest",
    )

    print("Rulez benchmark-ul statistic pe 20 de seed-uri...")

    def afiseaza_progres(curent: int, total: int, mesaj: str) -> None:
        if curent % 10 == 0 or curent == total:
            print(f"  [{curent:2d}/{total}] {mesaj}")

    rezultate = ruleaza_experimente(
        problema=problema,
        parametri_baza=parametri_default,
        numar_rulari=20,
        seed_start=100,
        callback_progres=afiseaza_progres,
    )

    print()
    print(formateaza_tabel_statistici(rezultate, problema=problema))

    deseneaza_convergenta(
        rezultate,
        afiseaza_banda_std=True,
        afiseaza=True,
    )