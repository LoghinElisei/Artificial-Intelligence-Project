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
        self.ora_centru_pv: float = 13.0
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

        self.limita_retea_kw: float = 5.0
        self.pondere_penalitate_varf: float = 1.5 # descurajeaza folosirea tuturor aparatelor in acelasi timp


    #calcule deterministice pentru cele 24h

    def putere_solara(self, ora_ceas: float) -> float:
        # productie energie electrica din fotovoltaice
        if ora_ceas < 5.5 or ora_ceas > 20.5:
            return 0.0
        z = (ora_ceas - self.ora_centru_pv) / self.sigma_pv_ore
        return self.varf_pv_kw * math.exp(-0.5 * z * z)

    def consum_baza(self, ora_ceas: float) -> float:
        #consum electric de baza al casei: redus noaptea, varf dimineata si seara
        dimineata = 0.55 * math.exp(-0.5 * ((ora_ceas - 8.0) / 1.0) ** 2)
        pranz = 0.20 * math.exp(-0.5 * ((ora_ceas - 13.0) / 1.5) ** 2)
        seara = 1.20 * math.exp(-0.5 * ((ora_ceas - 20.5) / 1.2) ** 2)
        return 0.15 + dimineata + pranz + seara

    def temperatura_exterioara(self, ora_ceas: float) -> float:
        #temperatura exterioara sinusoidala (°C): 2°C la 04:00, 12°C la 16:00
        return 7.0 - 5.0 * math.cos(2.0 * math.pi * (ora_ceas - 4.0) / 24.0)


    #evaluare si simulare

    def evaluate(self, x: Sequence[float]) -> float:
        # functia de fitness
        rezultat = self._ruleaza_simularea(x, salveaza_istoric=False)
        return rezultat.cost_total

    def simuleaza(self, x: Sequence[float]) -> RezultatSimulare:
        # ruleaza simularea completa si returneaza seriile de timp pe 24h
        return self._ruleaza_simularea(x, salveaza_istoric=True)

    def _ruleaza_simularea(
            self, x: Sequence[float], salveaza_istoric: bool
    ) -> RezultatSimulare:
        if len(x) != self.dim:
            raise ValueError(
                f"Se asteapta un vector de dimensiune {self.dim}, s-a primit {len(x)}."
            )

        ora_start_incarcare = float(x[0])
        soc_tinta = max(0.0, min(100.0, float(x[1])))
        ora_start_preincalzire = float(x[2])
        temp_preincalzire = float(x[3])

        # Stari initiale la ora 07:00
        e_baterie = (self.soc_initial_procent / 100.0) * self.capacitate_baterie_kwh #energia aflata in baterie la inceputul zilei
        e_baterie_tinta = (soc_tinta / 100.0) * self.capacitate_baterie_kwh # pragul de energie pana la care PSO vrea sa incarce bateria din retea in kWh
        t_int = self.temp_initiala_c

        cost_energie = 0.0
        penalitate_frig = 0.0
        penalitate_cald = 0.0
        penalitate_varf = 0.0

        retea_zi_kwh = 0.0
        retea_noapte_kwh = 0.0
        solar_total_kwh = 0.0
        solar_pierdut_kwh = 0.0
        temp_min = t_int
        temp_max = t_int

        rez = RezultatSimulare(
            cost_total=0.0,
            cost_energie=0.0,
            penalitate_frig=0.0,
            penalitate_cald=0.0,
            penalitate_varf=0.0,
            retea_zi_kwh=0.0,
            retea_noapte_kwh=0.0,
            solar_total_kwh=0.0,
            solar_pierdut_kwh=0.0,
            temp_min_c=t_int,
            temp_max_c=t_int,
            soc_final_procent=self.soc_initial_procent,
        )

        dt = self.dt
        cap_bat = self.capacitate_baterie_kwh
        p_max_bat = self.putere_max_baterie_kw

        for pas in range(self.numar_pasi):
            ora_sim = self.ora_start + pas * dt
            ora_ceas = ora_sim % 24.0
            tarif_ieftin_activ = ora_sim < self.ora_final_tarif_ieftin
            tarif = self.tarif_ieftin if tarif_ieftin_activ else self.tarif_scump

            p_solar = self.putere_solara(ora_ceas)
            p_baza = self.consum_baza(ora_ceas)
            t_ext = self.temperatura_exterioara(ora_ceas)

            # model termic si controlul pompei de caldura
            if tarif_ieftin_activ and ora_sim >= ora_start_preincalzire:
                t_tinta = temp_preincalzire
            else:
                t_tinta = self.temp_confort_min

            q_pierderi = self.pierderi_termice_kw_pe_c * (t_int - t_ext)
            q_necesar = q_pierderi + (self.masa_termica_kwh_pe_c / dt) * (t_tinta - t_int)
            p_pompa = max(0.0, min(self.putere_max_pompa_kw, q_necesar / self.cop_pompa))

            t_int_urm = t_int + (dt / self.masa_termica_kwh_pe_c) * (
                    self.cop_pompa * p_pompa - q_pierderi
            ) # temperatura din casa la finalul celor 15 minute

            # gestionarea bateriei si a consumului electric
            p_consum = p_baza + p_pompa
            p_bat_net = 0.0  # puterea neta care intra/iese din baterie + incarcare, - descarcare
            p_retea = 0.0 # puterea electrica trasa din reteaua publica
            p_pierdut = 0.0 # surplusul de putere solara rispit, in pasul curent de 15 minute

            if p_solar >= p_consum:
                # surplusul solar intra gratuit in baterie, limitat de P_max si 100% SoC
                surplus = p_solar - p_consum
                max_incarcare_cap = (cap_bat - e_baterie) / dt
                p_incarcare_solar = min(surplus, p_max_bat, max_incarcare_cap)
                e_baterie += p_incarcare_solar * dt
                p_bat_net += p_incarcare_solar
                p_pierdut = surplus - p_incarcare_solar

                # Pe tarif ieftin, dupa t_charge_start, completam din retea pana la soc_target
                if tarif_ieftin_activ and ora_sim >= ora_start_incarcare and e_baterie < e_baterie_tinta:
                    putere_ramasa = p_max_bat - p_incarcare_solar
                    putere_necesara = (e_baterie_tinta - e_baterie) / dt
                    p_incarcare_retea = min(putere_ramasa, putere_necesara)
                    e_baterie += p_incarcare_retea * dt
                    p_bat_net += p_incarcare_retea
                    p_retea += p_incarcare_retea
            else:
                deficit = p_consum - p_solar
                if not tarif_ieftin_activ:
                    # tarif scump (noaptea) : folosim prioritar bateria
                    max_descarcare_soc = e_baterie / dt
                    p_descarcare = min(deficit, p_max_bat, max_descarcare_soc)
                    e_baterie -= p_descarcare * dt
                    p_bat_net -= p_descarcare
                    p_retea = deficit - p_descarcare
                else:
                    # tarif ieftin (ziua): acoperim deficitul din retea (panourile nu produc destul cat consuma casa), pastram bateria
                    p_retea = deficit
                    if ora_sim >= ora_start_incarcare and e_baterie < e_baterie_tinta:
                        putere_necesara = (e_baterie_tinta - e_baterie) / dt
                        p_incarcare_retea = min(p_max_bat, putere_necesara)
                        e_baterie += p_incarcare_retea * dt
                        p_bat_net += p_incarcare_retea
                        p_retea += p_incarcare_retea

            if e_baterie < 0.0:
                e_baterie = 0.0
            elif e_baterie > cap_bat:
                e_baterie = cap_bat

            soc_curent = 100.0 * e_baterie / cap_bat

            # Calcul cost energie si penalitati
            cost_energie += p_retea * dt * tarif

            if t_int_urm < self.temp_confort_min:
                dif = self.temp_confort_min - t_int_urm
                penalitate_frig += self.pondere_penalitate_frig * (dif * dif) * dt
            elif t_int_urm > self.temp_confort_max:
                dif = t_int_urm - self.temp_confort_max
                penalitate_cald += self.pondere_penalitate_cald * (dif * dif) * dt

            if p_retea > self.limita_retea_kw:
                exces = p_retea - self.limita_retea_kw
                penalitate_varf += self.pondere_penalitate_varf * (exces * exces) * dt

            # transforma puterea instantanee (kW) in energie (kWh)
            if tarif_ieftin_activ:
                retea_zi_kwh += p_retea * dt
            else:
                retea_noapte_kwh += p_retea * dt
            solar_total_kwh += p_solar * dt
            solar_pierdut_kwh += p_pierdut * dt

            if t_int_urm < temp_min:
                temp_min = t_int_urm
            if t_int_urm > temp_max:
                temp_max = t_int_urm

            if salveaza_istoric:
                rez.ore_simulare.append(ora_sim)
                rez.ore_ceas.append(ora_ceas)
                rez.este_tarif_ieftin.append(tarif_ieftin_activ)
                rez.tarif_ron_kwh.append(tarif)
                rez.putere_solara_kw.append(p_solar)
                rez.consum_baza_kw.append(p_baza)
                rez.putere_pompa_kw.append(p_pompa)
                rez.consum_total_kw.append(p_consum)
                rez.putere_baterie_kw.append(p_bat_net)
                rez.soc_procent.append(soc_curent)
                rez.import_retea_kw.append(p_retea)
                rez.solar_pierdut_kw.append(p_pierdut)
                rez.temp_interioara_c.append(t_int_urm)
                rez.temp_exterioara_c.append(t_ext)
                rez.temp_tinta_c.append(t_tinta)
                rez.cost_cumulat_ron.append(
                    cost_energie + penalitate_frig + penalitate_cald + penalitate_varf
                )

            t_int = t_int_urm

        rez.cost_energie = cost_energie
        rez.penalitate_frig = penalitate_frig
        rez.penalitate_cald = penalitate_cald
        rez.penalitate_varf = penalitate_varf
        rez.cost_total = cost_energie + penalitate_frig + penalitate_cald + penalitate_varf
        rez.retea_zi_kwh = retea_zi_kwh
        rez.retea_noapte_kwh = retea_noapte_kwh
        rez.solar_total_kwh = solar_total_kwh
        rez.solar_pierdut_kwh = solar_pierdut_kwh
        rez.temp_min_c = temp_min
        rez.temp_max_c = temp_max
        rez.soc_final_procent = 100.0 * e_baterie / cap_bat
        return rez

# test: verificam daca varierea parametrilor schimba real costul (nu da rezultate plate sau banale), ca sa vedem daca are sens sa aplicam PSO
# sa fie functie non-triviala = sa nu fie plata ( atunci cand panourile umplu singure bateria) , sau lipita de un colt (0% / 100%)
if __name__ == "__main__":
    problema = SmartHomeProblem()

    scenarii = [
        ("Fara incarcare / fara pre-incalzire", [19.0, 0.0, 19.0, 20.0]),
        ("Incarcare prea devreme (07:00, 100%)", [7.0, 100.0, 19.0, 20.0]),
        ("Colt maxim (19:00, 100%, 07:00, 25°C)", [19.0, 100.0, 7.0, 25.0]),
        ("Colt frig (19:00, 0%, 07:00, 19°C)", [19.0, 0.0, 7.0, 19.0]),
        ("Strategie echilibrata (estimare)", [15.5, 86.0, 16.5, 22.8]),
    ]

    print("=" * 80)
    print("VERIFICARE SCENARII - SMART HOME (24h, 07:00 -> 07:00)")
    print("=" * 80)
    for nume, x in scenarii:
        r = problema.simuleaza(x)
        penalitati = r.penalitate_frig + r.penalitate_cald + r.penalitate_varf
        print(
            f"{nume:40s} | Total: {r.cost_total:6.2f} RON "
            f"(En: {r.cost_energie:5.2f}, Pen: {penalitati:5.2f}) | "
            f"SoC fin: {r.soc_final_procent:4.1f}% | "
            f"Retea noapte: {r.retea_noapte_kwh:4.2f} kWh"
        )

    # pe rand, variez cate o variabila, din min in max, si observ cum se modifica costul
    baza_x = [15.5, 86.0, 16.5, 22.8]
    print("\n" + "=" * 80)
    print("SCANARE 1D PE FIECARE VARIABILA (verificare minim interior)")
    print("=" * 80)
    for idx_dim, (lim_inf, lim_sup) in enumerate(problema.bounds):
        print(f"\nVariabila x[{idx_dim}] = {problema.var_names[idx_dim]} in [{lim_inf}, {lim_sup}]:")
        esantioane = [lim_inf + i * (lim_sup - lim_inf) / 10.0 for i in range(11)]
        valori = []
        for v in esantioane:
            candidat = list(baza_x)
            candidat[idx_dim] = v
            valori.append((v, problema.evaluate(candidat)))
        v_optim, c_optim = min(valori, key=lambda pereche: pereche[1])
        linie = "  ".join(f"{v:5.1f}:{c:5.2f}" for v, c in valori)
        print(f"  {linie}")
        print(f"  --> Minim local 1D la {v_optim:.2f} (cost {c_optim:.3f} RON)")