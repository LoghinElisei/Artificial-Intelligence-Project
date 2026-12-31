from dataclasses import dataclass, field
import math
from typing import List, Sequence, Tuple

@dataclass
class RezultatSimulare:

    cost_total: float
    cost_energie: float
    penalitate_frig: float
    penalitate_cald: float
    penalitate_varf: float #constrangere de retea, nu putem depasi maximul pe care ni-l aproba furnizorul

    #valori calculate pe parcursul celor 24 ore
    retea_zi_kwh: float #energia totala cumparata din retea ziua
    retea_noapte_kwh: float #energia totala cumparata din retea noaptea
    solar_total_kwh: float #energia produsa de panourile fotovoltaice
    solar_pierdut_kwh: float #energia pierduta
    temp_min_c: float #cea mai mica temperatura interioara atinsa, in casa
    temp_max_c: float
    soc_final_procent: float #nivelul de incarcare al bateriei la finalul simularii (ora 7:00 a doua zi)

    ore_simulare: List[float] = field(default_factory=list)  # 7.0 pana la 30.75, cu pasul 0.25 (15 minute)
    ore_ceas: List[float] = field(default_factory=list)  # 0.0 pana la 23.75 = ora reala
    este_tarif_ieftin: List[bool] = field(default_factory=list)
    tarif_ron_kwh: List[float] = field(default_factory=list)
    putere_solara_kw: List[float] = field(default_factory=list)
    consum_baza_kw: List[float] = field(default_factory=list)
    putere_pompa_kw: List[float] = field(default_factory=list)
    consum_total_kw: List[float] = field(default_factory=list)
    putere_baterie_kw: List[float] = field(default_factory=list)  # + incarcare, - descarcare
    soc_procent: List[float] = field(default_factory=list)
    import_retea_kw: List[float] = field(default_factory=list)
    solar_pierdut_kw: List[float] = field(default_factory=list)
    temp_interioara_c: List[float] = field(default_factory=list)
    temp_exterioara_c: List[float] = field(default_factory=list)
    temp_tinta_c: List[float] = field(default_factory=list)
    cost_cumulat_ron: List[float] = field(default_factory=list)

class SmartHomeProblem:

    """
      x[0] = t_charge_start  in [7.0, 19.0]   (ora start incarcare baterie din retea)
      x[1] = soc_target      in [0.0, 100.0]  (tinta SoC % pentru incarcarea din retea)
      x[2] = t_preheat_start in [7.0, 19.0]   (ora start pre-incalzire pe tarif ieftin)
      x[3] = temp_preheat    in [19.0, 25.0]  (temperatura tinta °C de pre-incalzire)
    """
    def __init__(self) -> None:
        self.dim: int = 4
        self.var_names: List[str] = [
            "t_charge_start",
            "soc_target",
            "t_preheat_start",
            "temp_preheat",
        ]
        self.etichete_variabile: List[str] = [
            "Start încărcare baterie (ora)",
            "Țintă SoC baterie (%)",
            "Start pre-încălzire (ora)",
            "Temperatură pre-încălzire (°C)",
        ]
        self.bounds: List[Tuple[float, float]] = [
            (7.0, 19.0),
            (0.0, 100.0),
            (7.0, 19.0),
            (19.0, 25.0),
        ]

        # discretizare temporala, pas de 15 min
        self.dt: float = 0.25
        self.numar_pasi: int = 96
        self.ora_start: float = 7.0
        self.ora_final_tarif_ieftin: float = 19.0

        # tarife ron/kWh
        self.tarif_ieftin: float = 1.3
        self.tarif_scump: float = 2.3

        # clopotul lui Gauss generat de panouri
        self.varf_pv_kw: float = 2.0
        self.ora_centru_pv: float = 15.0
        self.sigma_pv_ore: float = 1.5 #latimea curbei solare

        self.capacitate_baterie_kwh: float = 5.0
        self.putere_max_baterie_kw: float = 2.5
        self.soc_initial_procent: float = 15.0

        # model termic pentru o casa + pompa de caldura electrica
        self.masa_termica_kwh_pe_c: float = 4  # cata caldura (kWh) trebuie pentru a incalzi casa cu +1 grad
        self.pierderi_termice_kw_pe_c: float = 0.2  # coeficient pierderi caldura pe ora
        self.cop_pompa: float = 3.0  # coeficient de performanta - 1kWh curent produce 3 kWh caldura
        self.putere_max_pompa_kw: float = 2.5  # putere electrica maxima
        self.temp_initiala_c: float = 20.0

        self.temp_confort_min: float = 20.0
        self.temp_confort_max: float = 24.0
        self.pondere_penalitate_frig: float = 20.0
        self.pondere_penalitate_cald: float = 3.0

        self.limita_retea_kw: float = 5.8
        self.pondere_penalitate_varf: float = 1.5 # descurajeaza folosirea tuturor aparatelor in acelasi timp


