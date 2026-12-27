"""Physiological parameters of the OSA oxygenation model.

All values reproduce ``OSAParameters.mat`` from the original MATLAB code
(Cardiovascular-Modeling-Laboratory/OSAModel). Derived quantities, which the
MATLAB code stores as precomputed numbers, are written here as explicit
formulas.

Unit system (same as the MATLAB code):
    volume mL, length cm, time s, amount mol, pressure mmHg, temperature K.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

#: Molar volume of an ideal gas at STP (mL/mol), used to convert mL O2 to mol.
MOLAR_VOLUME_STP = 22400.0


@dataclass(frozen=True)
class Parameters:
    """Base physiological parameters (healthy adult at rest).

    Only independent values are stored. Everything else is a derived property.
    """

    # Inspired gas and alveolar gas law
    y_o2: float = 0.21             # inspired O2 mole fraction (-)
    p_barometric: float = 760.0    # barometric pressure (mmHg)
    p_h2o: float = 47.0            # water vapour pressure at 37 °C (mmHg)
    r_gas: float = 62360.0         # gas constant (mL·mmHg / (mol·K))
    temperature: float = 310.0     # body temperature (K)

    # Blood O2 carrying
    beta_p: float = 1.4e-9         # O2 solubility in blood (mol / (mL·mmHg))
    c_hb: float = 2.3e-6           # hemoglobin concentration (mol Hb / mL blood)

    # Lung diffusion
    dl_o2_ml_min: float = 21.0     # lung O2 diffusing capacity (mL O2 / (min·mmHg))

    # Circulation
    heart_rate: float = 73.0       # heart rate (beats/min)
    stroke_volume: float = 70.0    # stroke volume (mL/beat)
    a_eff: float = 3000.0          # effective pulmonary capillary cross-section (cm²)
    v_pc: float = 130.0            # pulmonary capillary blood volume (mL)
    v_sys: float = 4600.0          # total systemic blood volume (mL)
    v_sys_a: float = 770.0         # systemic arterial blood volume (mL)
    v_sys_cap: float = 330.0       # systemic capillary blood volume (mL)

    # Metabolism
    mr_o2_ml_min: float = 240.0    # whole-body O2 consumption (mL O2 / min)

    # Breathing (normal subject)
    breathing_rate: float = 12.0   # breaths/min
    v_tidal: float = 500.0         # tidal volume (mL)
    v_end: float = 2300.0          # end-expiratory lung volume (mL)
    v_dead: float = 150.0          # anatomical dead space (mL), subtracted from the tidal volume

    # Initial condition
    p_ao2_init: float = 104.0      # initial alveolar O2 partial pressure (mmHg)

    # ------------------------------------------------------------------ derived
    @property
    def p_io2(self) -> float:
        """Inspired O2 partial pressure, humidified (mmHg)."""
        return self.y_o2 * (self.p_barometric - self.p_h2o)

    @property
    def dl_o2(self) -> float:
        """Lung O2 diffusing capacity (mol O2 / (s·mmHg))."""
        return self.dl_o2_ml_min / 60.0 / MOLAR_VOLUME_STP

    @property
    def k_l(self) -> float:
        """Alveolar–capillary transfer coefficient (mL blood / s).

        ``k_l = DL_O2 / beta_p``. In the MATLAB file it is stored as
        ``D_O2 * A / l_mem``, where ``D_O2 = DL_O2 * l_mem / (A * beta_p)``,
        so the membrane area and thickness cancel out.
        """
        return self.dl_o2 / self.beta_p

    @property
    def mr_o2(self) -> float:
        """Whole-body O2 consumption (mol O2 / s)."""
        return self.mr_o2_ml_min / 60.0 / MOLAR_VOLUME_STP

    @property
    def cardiac_output(self) -> float:
        """Blood flow, pulmonary = systemic (mL/s)."""
        return self.heart_rate * self.stroke_volume / 60.0

    @property
    def v_pc_velocity(self) -> float:
        """Blood velocity in the pulmonary capillaries (cm/s)."""
        return self.cardiac_output / self.a_eff

    @property
    def l_c(self) -> float:
        """Effective pulmonary capillary length (cm)."""
        return self.v_pc / self.a_eff

    @property
    def t_cycle(self) -> float:
        """Systemic circulation time: pulmonary vein → pulmonary artery (s)."""
        return self.v_sys / self.cardiac_output

    @property
    def t_sys_a(self) -> float:
        """Transit time through the systemic arteries (s)."""
        return self.v_sys_a / self.cardiac_output

    @property
    def t_sys_cap(self) -> float:
        """Transit time through the systemic capillaries (s)."""
        return self.v_sys_cap / self.cardiac_output

    @property
    def t_pc(self) -> float:
        """Transit time through the pulmonary capillaries (s)."""
        return self.l_c / self.v_pc_velocity

    # ------------------------------------------------------------------ helpers
    def with_(self, **changes: float) -> "Parameters":
        """Return a copy with some base parameters changed."""
        return replace(self, **changes)


DEFAULT = Parameters()
