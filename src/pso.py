from dataclasses import dataclass, field
import math
import random
from typing import List, Optional, Protocol, Sequence, Tuple

class ProblemaOptimizare(Protocol):
    dim: int
    bounds: List[Tuple[float, float]]
    var_names: List[str]

    def evaluate(self, x: Sequence[float]) -> float:
        ...

TOPOLOGII_VALIDE = ("gbest", "lbest_social", "lbest_geographical")

@dataclass
class PSOParams:

    num_particles: int = 30
    max_iterations: int = 80
    w: float = 0.73  # factor de inertie fix - defineste compromisul intre explorare si exploatare
    w_descrescator_liniar: bool = False  # true -> w scade liniar de la w_start la w_final
    w_start: float = 0.90
    w_final: float = 0.40
    c1: float = 2.0  # coeficient cognitiv (pbest)
    c2: float = 2.0  # coeficient social (lbest / gbest)
    v_max_alpha: float = 0.15  # V_max[j] = alpha * (X_max[j] - X_min[j])
    neighborhood_size: int = 5  # dimensiunea vecinatatii k (3 sau 5)
    topology: str = "gbest"  # "gbest" | "lbest_social" | "lbest_geographical"

    def valideaza(self) -> None:
        if self.topology not in TOPOLOGII_VALIDE:
            raise ValueError(
                f"Topologie invalidă '{self.topology}'. Alege dintre: {TOPOLOGII_VALIDE}."
            )
        if self.num_particles < 2:
            raise ValueError("num_particles trebuie să fie cel puțin 2.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations trebuie să fie cel puțin 1.")
        if not (0.0 < self.v_max_alpha <= 1.0):
            raise ValueError("v_max_alpha trebuie să fie în intervalul (0, 1].")
        if self.neighborhood_size < 1:
            raise ValueError("neighborhood_size trebuie să fie cel puțin 1.")

@dataclass
class Particle:

    position: List[float]
    velocity: List[float]
    cost: float
    pbest_position: List[float]
    pbest_cost: float


@dataclass
class RezultatPSO:

    pozitie_optima: List[float]
    cost_optim: float
    topologie: str
    parametri: PSOParams
    seed: Optional[int]

    istoric_convergenta: List[float] = field(default_factory=list)
    istoric_gbest: List[List[float]] = field(default_factory=list)
    istoric_pozitii: List[List[List[float]]] = field(default_factory=list)
    istoric_costuri: List[List[float]] = field(default_factory=list)



class OptimizatorPSO:

    def __init__(self, problema: ProblemaOptimizare, parametri: PSOParams) -> None:
        parametri.valideaza()
        self.problema = problema
        self.parametri = parametri
        self.dim = problema.dim
        self.bounds = problema.bounds

        # V_max[j] = alpha * (X_max[j] - X_min[j])
        self.v_max: List[float] = [
            self.parametri.v_max_alpha * (lim_sup - lim_inf)
            for (lim_inf, lim_sup) in self.bounds
        ]

    @staticmethod
    def _clamp(valoare: float, lim_inf: float, lim_sup: float) -> float:
        if valoare < lim_inf:
            return lim_inf
        if valoare > lim_sup:
            return lim_sup
        return valoare

    def _calculeaza_inertie(self, iteratie: int) -> float:
        if not self.parametri.w_descrescator_liniar:
            return self.parametri.w
        if self.parametri.max_iterations <= 1:
            return self.parametri.w_final
        progres = iteratie / (self.parametri.max_iterations - 1)
        return self.parametri.w_start - (
            self.parametri.w_start - self.parametri.w_final
        ) * progres

    def _normalizeaza_pozitie(self, pozitie: Sequence[float]) -> List[float]:
        #Normalizeaza o pozitie in [0, 1]^D conform domeniului fiecarei variabile.
        normalizata: List[float] = []
        for j in range(self.dim):
            lim_inf, lim_sup = self.bounds[j]
            interval = lim_sup - lim_inf
            normalizata.append((pozitie[j] - lim_inf) / interval if interval > 0.0 else 0.0)
        return normalizata

    @staticmethod
    def _distanta_euclidiana(a: Sequence[float], b: Sequence[float]) -> float:
        return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))

    def _calculeaza_optimi_vecinatate(
        self,
        particule: List[Particle],
        pozitie_gbest: List[float],
    ) -> List[List[float]]:

        n = len(particule)
        topologie = self.parametri.topology

        # GBEST: vecinatate globala (intregul roi)
        if topologie == "gbest":
            return [pozitie_gbest for _ in range(n)]

        k = min(self.parametri.neighborhood_size, n)

        # LBEST SOCIAL: topologie inel circular pe indici (k vecini incluzand i)
        if topologie == "lbest_social":
            stanga = (k - 1) // 2
            dreapta = k - 1 - stanga
            optimi_vecini: List[List[float]] = []

            for i in range(n):
                cel_mai_bun = particule[i]
                for deplasare in range(-stanga, dreapta + 1):
                    idx = (i + deplasare) % n
                    candidat = particule[idx]
                    if candidat.pbest_cost < cel_mai_bun.pbest_cost:
                        cel_mai_bun = candidat
                optimi_vecini.append(cel_mai_bun.pbest_position)
            return optimi_vecini

        # LBEST GEOGRAPHICAL: cei mai apropiati k vecini ca distanta euclidiana
        #   pe coordonatele curente NORMALIZATE in [0, 1]
        if topologie == "lbest_geographical":
            pozitii_norm = [self._normalizeaza_pozitie(p.position) for p in particule]
            optimi_vecini = []

            for i in range(n):
                distante: List[Tuple[float, int]] = []
                for m in range(n):
                    dist = (
                        0.0
                        if m == i
                        else self._distanta_euclidiana(pozitii_norm[i], pozitii_norm[m])
                    )
                    distante.append((dist, m))

                # Particula i are distanta 0.0 => inclusa automat in primii k vecini
                distante.sort(key=lambda pereche: (pereche[0], pereche[1]))
                indici_vecini = [idx for _, idx in distante[:k]]

                cel_mai_bun = particule[indici_vecini[0]]
                for idx in indici_vecini[1:]:
                    candidat = particule[idx]
                    if candidat.pbest_cost < cel_mai_bun.pbest_cost:
                        cel_mai_bun = candidat
                optimi_vecini.append(cel_mai_bun.pbest_position)
            return optimi_vecini

        raise ValueError(f"Topologie necunoscută: {topologie}")

    def optimizeaza(
        self,
        seed: Optional[int] = None,
        salveaza_pozitii: bool = True,
    ) -> RezultatPSO:

        rng = random.Random(seed)
        n = self.parametri.num_particles

        # Initializarea roiului
        particule: List[Particle] = []
        pozitie_gbest: List[float] = []
        cost_gbest: float = math.inf

        for _ in range(n):
            poz = [rng.uniform(lim_inf, lim_sup) for (lim_inf, lim_sup) in self.bounds]
            vit = [rng.uniform(-0.5 * vm, 0.5 * vm) for vm in self.v_max]
            cost = self.problema.evaluate(poz)

            particula = Particle(
                position=poz,
                velocity=vit,
                cost=cost,
                pbest_position=list(poz),
                pbest_cost=cost,
            )
            particule.append(particula)

            # minimizare: pastram strict costul minim
            if cost < cost_gbest:
                cost_gbest = cost
                pozitie_gbest = list(poz)

        rezultat = RezultatPSO(
            pozitie_optima=list(pozitie_gbest),
            cost_optim=cost_gbest,
            topologie=self.parametri.topology,
            parametri=self.parametri,
            seed=seed,
        )

        # Salvam starea initiala (iteratia 0)
        rezultat.istoric_convergenta.append(cost_gbest)
        rezultat.istoric_gbest.append(list(pozitie_gbest))
        if salveaza_pozitii:
            rezultat.istoric_pozitii.append([list(p.position) for p in particule])
            rezultat.istoric_costuri.append([p.cost for p in particule])

        # Iteratiile PSO
        c1 = self.parametri.c1
        c2 = self.parametri.c2

        for t in range(self.parametri.max_iterations):
            w_t = self._calculeaza_inertie(t)

            optimi_vecini = self._calculeaza_optimi_vecinatate(particule, pozitie_gbest)

            for i, p in enumerate(particule):
                y_hat = optimi_vecini[i]

                for j in range(self.dim):
                    r1 = rng.random()
                    r2 = rng.random()

                    # Ecuatia standard PSO:
                    # v[i,j](t+1) = w * v[i,j](t)
                    #             + c1 * r1 * (y[i,j](t) - x[i,j](t))
                    #             + c2 * r2 * (y_hat[i,j](t) - x[i,j](t))
                    viteza_noua = (
                        w_t * p.velocity[j]
                        + c1 * r1 * (p.pbest_position[j] - p.position[j])
                        + c2 * r2 * (y_hat[j] - p.position[j])
                    )

                    # Clamping viteza in [-V_max[j], +V_max[j]]
                    viteza_noua = self._clamp(viteza_noua, -self.v_max[j], self.v_max[j])
                    p.velocity[j] = viteza_noua

                    # Actualizare pozitie si clamping in [X_min[j], X_max[j]]
                    lim_inf, lim_sup = self.bounds[j]
                    p.position[j] = self._clamp(
                        p.position[j] + viteza_noua, lim_inf, lim_sup
                    )

                # Evaluare noua pozitie
                p.cost = self.problema.evaluate(p.position)

                # Actualizare optim personal (pbest) - MINIMIZARE
                if p.cost < p.pbest_cost:
                    p.pbest_cost = p.cost
                    p.pbest_position = list(p.position)

                    # Actualizare optim global (gbest) - MINIMIZARE
                    if p.pbest_cost < cost_gbest:
                        cost_gbest = p.pbest_cost
                        pozitie_gbest = list(p.pbest_position)

            # Salvam starea dupa iteratia t+1
            rezultat.istoric_convergenta.append(cost_gbest)
            rezultat.istoric_gbest.append(list(pozitie_gbest))
            if salveaza_pozitii:
                rezultat.istoric_pozitii.append([list(p.position) for p in particule])
                rezultat.istoric_costuri.append([p.cost for p in particule])

        rezultat.pozitie_optima = list(pozitie_gbest)
        rezultat.cost_optim = cost_gbest
        return rezultat




#test pe SmartHomeProblem pentru toate cele 3 topologii
if __name__ == "__main__":
    from model_smart_home import SmartHomeProblem

    problema = SmartHomeProblem()
    seed_test = 42

    print("=" * 80)
    print(f"TEST RAPID PSO PE CASA INTELIGENTĂ (seed={seed_test}, 30 particule, 80 iterații)")
    print("=" * 80)

    for topologie in TOPOLOGII_VALIDE:
        parametri = PSOParams(
            num_particles=30,
            max_iterations=80,
            w=0.73,
            c1=2.0,
            c2=2.0,
            v_max_alpha=0.15,
            neighborhood_size=5,
            topology=topologie,
        )
        optimizator = OptimizatorPSO(problema, parametri)
        rez = optimizator.optimizeaza(seed=seed_test)
        sim = problema.simuleaza(rez.pozitie_optima)

        x = rez.pozitie_optima
        penalitati = sim.penalitate_frig + sim.penalitate_cald + sim.penalitate_varf
        print(f"\nTopologie: {topologie}")
        print(f"  Cost optim total : {rez.cost_optim:.4f} RON")
        print(
            f"  Soluție optimă   : t_charge={x[0]:.2f}h, soc_target={x[1]:.1f}%, "
            f"t_preheat={x[2]:.2f}h, temp_preheat={x[3]:.2f}°C"
        )
        print(
            f"  Detalii simulare : Energie={sim.cost_energie:.2f} RON | "
            f"Penalități={penalitati:.4f} RON | "
            f"SoC final={sim.soc_final_procent:.1f}% | "
            f"T_in=[{sim.temp_min_c:.2f}, {sim.temp_max_c:.2f}]°C"
        )

