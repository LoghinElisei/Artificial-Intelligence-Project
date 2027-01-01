import threading
import tkinter as tk
from tkinter import ttk
from typing import Dict, Optional

from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from experimente import (
    RezultatExperimentTopologie,
    deseneaza_convergenta,
    formateaza_tabel_statistici,
    ruleaza_experimente,
)
from pso import OptimizatorPSO, PSOParams, RezultatPSO, TOPOLOGII_VALIDE
from model_smart_home import SmartHomeProblem
from vizualizator import (
    PROIECTII_PREDEFINITE,
    creeaza_animatie_2d,
    deseneaza_profil_24h,
    formateaza_ora,
)


PARAMETRI_STANDARD = PSOParams(
    num_particles=30,
    max_iterations=80,
    w=0.73,
    w_descrescator_liniar=False,
    c1=2.0,
    c2=2.0,
    v_max_alpha=0.15,
    neighborhood_size=5,
    topology="gbest",
)

NUMAR_RULARI_COMPARATIE = 15


class AplicatiePSOSmartHome:

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("PSO — Casa Inteligentă (Optimizare consum energetic)")
        self.root.geometry("1180x760")
        self.root.minsize(980, 640)

        self.problema = SmartHomeProblem()
        self.ultimul_rezultat: Optional[RezultatPSO] = None
        self.animatie_curenta: Optional[FuncAnimation] = None
        self.comparatie_activa: bool = False

        self._construieste_interfata()
        self.root.after(150, self.ruleaza_pso)

    def _construieste_interfata(self) -> None:
        stil = ttk.Style()
        try:
            stil.theme_use("clam")
        except tk.TclError:
            pass

        bara_sus = ttk.Frame(self.root, padding=(10, 8))
        bara_sus.pack(side=tk.TOP, fill=tk.X)

        self.var_topologie = tk.StringVar(value="gbest")
        self.var_proiectie = tk.StringVar(value=next(iter(PROIECTII_PREDEFINITE.keys())))
        self.var_seed = tk.IntVar(value=42)

        ttk.Label(bara_sus, text="Topologie:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(
            bara_sus,
            textvariable=self.var_topologie,
            values=list(TOPOLOGII_VALIDE),
            state="readonly",
            width=18,
        ).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(bara_sus, text="Proiecție 2D:").pack(side=tk.LEFT, padx=(0, 4))
        combo_proiectie = ttk.Combobox(
            bara_sus,
            textvariable=self.var_proiectie,
            values=list(PROIECTII_PREDEFINITE.keys()),
            state="readonly",
            width=38,
        )
        combo_proiectie.pack(side=tk.LEFT, padx=(0, 12))
        combo_proiectie.bind("<<ComboboxSelected>>", self._la_schimbare_proiectie)

        ttk.Label(bara_sus, text="Seed:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Spinbox(
            bara_sus, from_=0, to=9999, textvariable=self.var_seed, width=6
        ).pack(side=tk.LEFT, padx=(0, 14))

        self.btn_ruleaza = ttk.Button(
            bara_sus, text="▶ Rulează PSO", command=self.ruleaza_pso
        )
        self.btn_ruleaza.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_compara = ttk.Button(
            bara_sus,
            text=f"⚖ Compară topologiile ({NUMAR_RULARI_COMPARATIE} rulări)",
            command=self.porneste_comparatie,
        )
        self.btn_compara.pack(side=tk.LEFT)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(0, 4))

        tab_anim = ttk.Frame(self.notebook)
        self.notebook.add(tab_anim, text="1. Animație 2D")
        self.fig_anim = Figure(figsize=(10.5, 5.4), dpi=100)
        self.canvas_anim = FigureCanvasTkAgg(self.fig_anim, master=tab_anim)
        self.canvas_anim.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        tab_profil = ttk.Frame(self.notebook)
        self.notebook.add(tab_profil, text="2. Profil optim 24h")
        self.fig_profil = Figure(figsize=(10.5, 6.2), dpi=100)
        self.canvas_profil = FigureCanvasTkAgg(self.fig_profil, master=tab_profil)
        self.canvas_profil.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        tab_comp = ttk.Frame(self.notebook)
        self.notebook.add(tab_comp, text="3. Comparație topologii")
        self.fig_comp = Figure(figsize=(10.5, 4.0), dpi=100)
        self.canvas_comp = FigureCanvasTkAgg(self.fig_comp, master=tab_comp)
        self.canvas_comp.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.text_tabel = tk.Text(
            tab_comp, height=16, wrap=tk.NONE, font=("Consolas", 9), state=tk.DISABLED
        )
        self.text_tabel.pack(fill=tk.X, padx=8, pady=(4, 8))

        self.eticheta_status = ttk.Label(
            self.root,
            text="Pregătit.",
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=(8, 4),
        )
        self.eticheta_status.pack(side=tk.BOTTOM, fill=tk.X)

    def _opreste_animatia(self) -> None:
        if self.animatie_curenta is not None:
            try:
                if self.animatie_curenta.event_source is not None:
                    self.animatie_curenta.event_source.stop()
            except Exception:
                pass
            self.animatie_curenta = None

    def _construieste_parametri(self) -> PSOParams:
        return PSOParams(
            num_particles=PARAMETRI_STANDARD.num_particles,
            max_iterations=PARAMETRI_STANDARD.max_iterations,
            w=PARAMETRI_STANDARD.w,
            w_descrescator_liniar=PARAMETRI_STANDARD.w_descrescator_liniar,
            w_start=PARAMETRI_STANDARD.w_start,
            w_final=PARAMETRI_STANDARD.w_final,
            c1=PARAMETRI_STANDARD.c1,
            c2=PARAMETRI_STANDARD.c2,
            v_max_alpha=PARAMETRI_STANDARD.v_max_alpha,
            neighborhood_size=PARAMETRI_STANDARD.neighborhood_size,
            topology=self.var_topologie.get(),
        )

    def _mesaj_solutie(self, rezultat: RezultatPSO, prefix: str = "Finalizat") -> str:
        x = rezultat.pozitie_optima
        cost_baza = self.problema.evaluate([19.0, 0.0, 19.0, 20.0])
        economie = cost_baza - rezultat.cost_optim
        procent = 100.0 * economie / cost_baza if cost_baza > 0 else 0.0
        return (
            f"{prefix} ({rezultat.topologie}, seed={rezultat.seed}) | "
            f"Cost optim: {rezultat.cost_optim:.3f} RON (economie {economie:.2f} RON / {procent:.1f}%) | "
            f"t_charge={formateaza_ora(x[0])}, SoC={x[1]:.1f}%, "
            f"t_preheat={formateaza_ora(x[2])}, T={x[3]:.2f}°C"
        )

    def _porneste_animatia_2d(self, rezultat: RezultatPSO) -> None:
        self._opreste_animatia()
        idx_x, idx_y = PROIECTII_PREDEFINITE[self.var_proiectie.get()]

        def la_final_animatie() -> None:
            self.eticheta_status.configure(
                text=self._mesaj_solutie(rezultat, prefix="Simulare finalizată")
            )

        _, anim = creeaza_animatie_2d(
            self.problema,
            rezultat,
            idx_x=idx_x,
            idx_y=idx_y,
            rezolutie=40,
            interval_ms=110,
            fig=self.fig_anim,
            repeta=False,
            la_final=la_final_animatie,
        )
        self.animatie_curenta = anim
        self.canvas_anim.draw_idle()

    def ruleaza_pso(self) -> None:
        parametri = self._construieste_parametri()
        seed = int(self.var_seed.get())

        self.eticheta_status.configure(
            text=f"Simulez PSO ({parametri.topology}, seed={seed})..."
        )
        self.root.update_idletasks()

        rezultat = OptimizatorPSO(self.problema, parametri).optimizeaza(
            seed=seed, salveaza_pozitii=True
        )
        self.ultimul_rezultat = rezultat

        self._porneste_animatia_2d(rezultat)

        deseneaza_profil_24h(
            self.problema,
            rezultat.pozitie_optima,
            titlu_suplimentar=f"PSO {rezultat.topologie} (seed={seed})",
            fig=self.fig_profil,
            afiseaza=False,
        )
        self.canvas_profil.draw_idle()
        self.notebook.select(0)

    def _la_schimbare_proiectie(self, _event=None) -> None:
        if self.ultimul_rezultat is not None:
            self.eticheta_status.configure(text="Actualizez proiecția 2D...")
            self._porneste_animatia_2d(self.ultimul_rezultat)
            self.notebook.select(0)

    def porneste_comparatie(self) -> None:
        if self.comparatie_activa:
            return
        self._opreste_animatia()
        self.comparatie_activa = True
        self.btn_compara.configure(state=tk.DISABLED)
        self.btn_ruleaza.configure(state=tk.DISABLED)
        self.notebook.select(2)

        parametri = self._construieste_parametri()

        def worker() -> None:
            def progres(curent: int, total: int, mesaj: str) -> None:
                self.root.after(
                    0,
                    lambda c=curent, t=total, m=mesaj: self.eticheta_status.configure(
                        text=f"Comparație [{c}/{t}] — {m}"
                    ),
                )

            rezultate = ruleaza_experimente(
                problema=self.problema,
                parametri_baza=parametri,
                numar_rulari=NUMAR_RULARI_COMPARATIE,
                seed_start=100,
                callback_progres=progres,
            )
            self.root.after(0, lambda r=rezultate: self._finalizeaza_comparatie(r))

        threading.Thread(target=worker, daemon=True).start()

    def _finalizeaza_comparatie(
        self, rezultate: Dict[str, RezultatExperimentTopologie]
    ) -> None:
        self.comparatie_activa = False
        self.btn_compara.configure(state=tk.NORMAL)
        self.btn_ruleaza.configure(state=tk.NORMAL)

        self.fig_comp.clear()
        ax = self.fig_comp.add_subplot(111)
        deseneaza_convergenta(rezultate, ax=ax, afiseaza_banda_std=True, afiseaza=False)
        self.fig_comp.tight_layout()
        self.canvas_comp.draw_idle()

        tabel = formateaza_tabel_statistici(rezultate, problema=self.problema)
        self.text_tabel.configure(state=tk.NORMAL)
        self.text_tabel.delete("1.0", tk.END)
        self.text_tabel.insert(tk.END, tabel)
        self.text_tabel.configure(state=tk.DISABLED)

        castigator = min(rezultate.values(), key=lambda r: r.best)
        best_pso = castigator.cel_mai_bun_rezultat
        deseneaza_profil_24h(
            self.problema,
            best_pso.pozitie_optima,
            titlu_suplimentar=f"Best global ({castigator.topologie}, seed={best_pso.seed})",
            fig=self.fig_profil,
            afiseaza=False,
        )
        self.canvas_profil.draw_idle()

        self.eticheta_status.configure(
            text=f"Comparație finalizată! Best global: {best_pso.cost_optim:.4f} RON ({castigator.topologie})."
        )


def main() -> None:
    root = tk.Tk()
    AplicatiePSOSmartHome(root)
    root.mainloop()


if __name__ == "__main__":
    main()