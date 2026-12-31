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



