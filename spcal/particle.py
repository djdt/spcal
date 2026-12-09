"""Functions for particle calculations."""
# Copyright 2022 Thomas Lockwood
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np


def atoms_per_particle(
    masses: float | np.ndarray,
    molar_mass: float,
) -> float | np.ndarray:
    """Number of atoms per particle.

    :math:`N = \\frac{m (kg) N_A ({mol}^{-1})}{M ({kg} \\cdot {mol}^{-1})}`

    Args:
        masses: array of particle masses (:math:`m`, kg)
        molar_mass: molecular weight (:math:`M`, kg/mol)
    """
    Na = 6.02214076e23
    return masses * Na / molar_mass


def cell_concentration(
    masses: float | np.ndarray, diameter: float, molar_mass: float
) -> float | np.ndarray:
    """Calculates intracellular concentrations.

    :math:`c (mol \\cdot L^{-1}) = \\frac{6 m (kg)}{
    4 \\pi (d (m))^3 M ({kg} \\cdot {mol}^{-1}) 1000 (L \\cdot m^3)}`

    Args:
        masses: array of material masses (:math:`m`, kg)
        diameter: cell diameter (:math:`d`, m)
        molar_mass: molecular weight (:math:`M`, kg/mol)
    """
    return masses / ((4.0 / 3.0 * np.pi * (diameter / 2.0) ** 3) * 1000.0 * molar_mass)


def nebulisation_efficiency_from_number_concentration(
    count: int, number_concentration: float, flow_rate: float, time: float
) -> float:
    """The nebulistaion efficiency given a number concentration.

    :math:`\\eta = \\frac{N}{c ({\\#} \\cdot L^{-1}) V (L \\cdot s^{-1}) T (s)}`

    Args:
        count: number of detected particles (:math:`N`)
        number_concentration: of reference material (:math:`c`, #/L)
        flow_rate: sample inlet flow (:math:`V`, L/s)
        time: total aquisition time (:math:`T`, s)
    """

    return count / (flow_rate * time * number_concentration)


def nebulisation_efficiency_from_mass_concentration(
    count: int, mass_concentration: float, mass: float, flow_rate: float, time: float
) -> float:
    """The nebulistaion efficiency given a defined concentration.

    This is the number concentration calculated using the mass of the particles.

    :math:`\\eta = \\frac{m (kg) N}{c ({kg} \\cdot L^{-1}) V (L \\cdot s^{-1}) T (s)}`

    Args:
        count: number of detected particles (:math:`N`)
        mass_concentration: of reference material (:math:`c`, kg/L)
        mass: of reference material (:math:`m`, kg)
        flow_rate: sample inlet flow (:math`V`, L/s)
        time: total aquisition time (:math`T`, s)
    """

    return (mass * count) / (flow_rate * time * mass_concentration)


def nebulisation_efficiency_from_mass(
    signal: float | np.ndarray,
    dwell: float,
    mass: float,
    flow_rate: float,
    response_factor: float,
    mass_fraction: float = 1.0,
) -> float:
    """Calculates efficiency for signals given a defined mass.

    If `signals` is an array, the mean of all non-zero values is used.

    :math:`\\eta = \\frac{m (kg) s (L \\cdot {kg}^{-1}) f}
    {\\overline{I} V (L \\cdot {s}^{-1}) t (s)}`

    Args:
        signal: mean reference particle signal or array (:math:`I`)
        dwell: dwell time (:math:`t`, s)
        mass: of reference particle (:math:`m`, kg)
        flow_rate: sample inlet flowrate (:math:`V`, L/s)
        response_factor: counts / concentration (:math:`s`, kg/L)
        mass_fraction: molar mass analyte / molar mass particle (:math:`f`)
    """
    if isinstance(signal, np.ndarray):
        signal = signal[signal > 0]  # filter zeros and nan
    signal = float(np.mean(signal))
    return (mass * response_factor * mass_fraction) / (signal * (dwell * flow_rate))


def particle_mass(
    signal: float | np.ndarray,
    dwell: float,
    efficiency: float,
    flow_rate: float,
    response_factor: float,
    mass_fraction: float = 1.0,
) -> float | np.ndarray:
    """Array of particle masses given their integrated responses.

    :math:`m (kg) = \\frac{\\eta t (s) I V (L \\cdot s^{-1})}
    {s (L \\cdot {kg}^{-1}) f}`

    Args:
        signal: array of particle signals (:math:`I`)
        dwell: dwell time (:math:`t`, s)
        efficiency: nebulisation efficiency (:math:`\\eta`)
        flow_rate: sample inlet flowrate (:math:`V`, L/s)
        response_factor: counts / concentration (:math:`s`, kg/L)
        mass_fraction:  molar mass analyte / molar mass particle (:math:`f`)
    """
    return signal * (dwell * flow_rate * efficiency / (response_factor * mass_fraction))


def particle_number_concentration(
    count: int, efficiency: float, flow_rate: float, time: float
) -> float:
    """Number concentration.

    :math:`{PNC} (L^{-1}) = \\frac{N}{\\eta V (L \\cdot s^{-1}) T (s)}`

    Args:
        count: number of detected particles (:math:`N`)
        efficiency: nebulisation efficiency (:math:`\\eta`)
        flow_rate: sample inlet flowrate (:math:`V`, L/s)
        time: total aquisition time (:math:`T`, s)
    """
    return count / (efficiency * flow_rate * time)


def particle_size(masses: float | np.ndarray, density: float) -> float | np.ndarray:
    """Array of particle diameters.

    :math:`d (m) = \\sqrt[3]{\\frac{6 m (kg)}{\\pi \\rho ({kg} \\cdot m^3)}}`

    Args:
        masses: array of particle signals (:math:`m`, kg)
        density: reference density (:math:`\\rho`, kg/m3)
    """
    return np.cbrt(6.0 / (np.pi * density) * masses)


def particle_total_concentration(
    masses: float | np.ndarray, efficiency: float, flow_rate: float, time: float
) -> float:
    """Concentration of material.

    :math:`C (kg L^{-1}) = \\sum{\\frac{m (kg)}{\\eta V (L \\cdot s^{-1}) T (s)}}`

    Args:
        masses: array of particle signals (:math:`m`, kg)
        efficiency: nebulisation efficiency (:math:`\\eta`)
        flow_rate: sample inlet flowrate (:math:`V`, L/s)
        time: total aquisition time (:math:`T`, s)
    """

    return np.sum(masses) / (efficiency * flow_rate * time)


def reference_particle_mass(density: float, diameter: float) -> float:
    """Calculates particle mass assusming a spherical particle.

    :math:`m (kg) = \\frac{4}{3} \\pi (\\frac{d (m)}{2})^3 \\rho ({kg} \\cdot m^3)`

    Args:
        density: reference density (:math:`\\rho`, kg/m3)
        diameter: reference diameter (:math:`d`, m)
    """
    return 4.0 / 3.0 * np.pi * (diameter / 2.0) ** 3 * density
