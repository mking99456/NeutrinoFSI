"""From uploaded LADS notebook, cells 14, 15, 22, 55. Scale is provisional for new generation configurations."""
import numpy as np
LADS_30MEV_239 = {
    # (Np, Nn, Nd): (cross section [mb], error [mb])

    (5,0,0): (0.04, 0.01),
    (4,0,0): (2.0,  0.2),

    (3,0,0): (26.8, 2.5),
    (3,1,0): (11.9, 1.3),

    (2,0,0): (72.9, 5.8),
    (2,1,0): (62.9, 6.6),
    (2,2,0): (5.6,  1.0),

    (2,0,1): (10.3, 1.2),   # 2pd
    (1,0,1): (9.8,  1.7),   # pd
    (1,1,1): (13.8, 2.4),   # pdn
}
## XS Scaling
def default_scaling_mb(A=40):
    r0_fm = 3.0 * 1.4
    r_fm = r0_fm * A**(1.0 / 3.0)

    area_fm2 = np.pi * r_fm**2

    return area_fm2 * 10.

def add_partial_xsec(
    topology_table,
    generator,
    energy_mev,
    n_thrown,
):
    out = topology_table.copy()

    scaling_mb = generator_scaling_mb(
        generator,
        energy_mev,
    )

    p = out["N"] / n_thrown

    out["partial_xsec_mb"] = (
        scaling_mb * p
    )

    out["partial_xsec_err_mb"] = (
        scaling_mb
        * np.sqrt(
            p * (1.0 - p) / n_thrown
        )
    )

    return out

## Scaling for INCL
# ============================================================
# INCL geometric throwing area
#
# Python translation of the relevant Pi+ + Ar-40 code path
# from geometricCross.h.
#
# All masses / energies are in MeV.
# Distances are in fm.
# Cross sections returned by the pi-N parameterizations are mb.
# ============================================================

PI = np.pi

M_P_MEV   = 938.27203
M_N_MEV   = 939.56536
M_PIC_MEV = 139.57018
M_PI0_MEV = 134.9766


# ------------------------------------------------------------
# Nuclear mass/radius machinery needed for Ar-40
# ------------------------------------------------------------

def incl_real_nucleus_mass(A, Z):
    """
    Translation of getRealMass(A,Z) for ordinary nuclei.
    """
    if Z == 0:
        return A * M_N_MEV
    elif A == Z:
        return A * M_P_MEV
    elif A > 1:
        # geometricCross.h uses 6.83 MeV separation energy
        return (
            Z * (M_P_MEV - 6.83)
            + (A - Z) * (M_N_MEV - 6.83)
        )
    else:
        return 0.0


def incl_radius_parameter(A, Z):
    """
    Only the A >= 28 branch is needed for Ar-40.
    """
    if A >= 28:
        return (2.745e-4 * A + 1.063) * A**(1.0 / 3.0)

    raise NotImplementedError(
        "This notebook implementation is currently specialized "
        "to A >= 28 targets."
    )


def incl_surface_diffuseness(A, Z):
    """
    Only the A >= 28 branch is needed for Ar-40.
    """
    if A >= 28:
        return 1.63e-4 * A + 0.510

    raise NotImplementedError(
        "This notebook implementation is currently specialized "
        "to A >= 28 targets."
    )


def incl_maximum_nuclear_radius(A, Z):
    """
    getMaximumNuclearRadius for A >= 19:
        Rmax = R + 8*a
    """
    return (
        incl_radius_parameter(A, Z)
        + 8.0 * incl_surface_diffuseness(A, Z)
    )

# ============================================================
# pi-N total cross-section parameterizations
# ============================================================

def incl_spn_pi_plus_phe(x):
    """
    Translation of spnPiPlusPHE(x).
    x = sqrt(s) in MeV.
    Returns mb.
    """
    if x <= 1306.0:
        y = x * x

        q2 = (
            (y - 1076.0**2)
            * (y - 800.0**2)
            / (4.0 * y)
        )

        if q2 > 0.0:
            q3 = q2**1.5
            f3 = q3 / (q3 + 180.0**3)

            sdel = (
                326.5
                / (
                    ((x - 1215.0) * 2.0 / 110.0)**2
                    + 1.0
                )
            )

            return sdel * f3

        return 0.0

    elif x <= 1754.0:
        return (
            -2.33730e-6 * x**3
            + 1.13819e-2 * x**2
            - 18.3993 * x
            + 9893.4
        )

    elif x <= 2150.0:
        return (
            1.13531e-6 * x**3
            - 6.91694e-3 * x**2
            + 13.9907 * x
            - 9360.76
        )

    else:
        return -3.18087 * np.log(x) + 52.9784


def incl_spn_pi_minus_phe(x):
    """
    Translation of spnPiMinusPHE(x).
    x = sqrt(s) in MeV.
    Returns mb.
    """
    if x <= 1275.8:
        y = x * x

        q2 = (
            (y - 1076.0**2)
            * (y - 800.0**2)
            / (4.0 * y)
        )

        if q2 > 0.0:
            q3 = q2**1.5
            f3 = q3 / (q3 + 180.0**3)

            sdel = (
                326.5
                / (
                    ((x - 1215.0) * 2.0 / 110.0)**2
                    + 1.0
                )
            )

            return sdel * f3 / 3.0

        return 0.0

    elif x <= 1495.0:
        return (
            0.00120683 * (x - 1372.52)**2
            + 26.2058
        )

    elif x <= 1578.0:
        return (
            1.15873e-5 * x**2
            + 49965.6
            / ((x - 1519.59)**2 + 2372.55)
        )

    elif x <= 2028.4:
        return (
            34.0248
            + 43262.2
            / ((x - 1681.65)**2 + 1689.35)
        )

    elif x <= 7500.0:
        return (
            3.3e-7 * (x - 7500.0)**2
            + 24.5
        )

    else:
        return 24.5
    
# ============================================================
# pi-N interaction distance
# ============================================================

def incl_sqrt_s(E1, pz1, E2, pz2=0.0):
    """
    Translation of squareTotalEnergyInCM /
    totalEnergyInCM for collinear momenta.
    """
    total_E = E1 + E2

    beta2 = ((pz1 + pz2) / total_E)**2

    if beta2 > 1.0:
        beta2 = 0.0

    s = (1.0 - beta2) * total_E**2

    return np.sqrt(s)


def incl_piN_total(pion, nucleon, pion_ke_mev, pz_mev):
    """
    Reproduce piNTot logic from geometricCross.h.
    """

    if pion == "PiPlus":
        m_pi = M_PIC_MEV
        pion_iso = +2

    elif pion == "PiMinus":
        m_pi = M_PIC_MEV
        pion_iso = -2

    elif pion == "PiZero":
        m_pi = M_PI0_MEV
        pion_iso = 0

    else:
        raise ValueError(pion)

    if nucleon == "Proton":
        m_N = M_P_MEV
        nucleon_iso = +1

    elif nucleon == "Neutron":
        m_N = M_N_MEV
        nucleon_iso = -1

    else:
        raise ValueError(nucleon)

    E_pi = m_pi + pion_ke_mev
    E_N = m_N

    sqrt_s = incl_sqrt_s(
        E_pi,
        pz_mev,
        E_N,
        0.0
    )

    if (
        (nucleon_iso == +1 and pion_iso == +2)
        or
        (nucleon_iso == -1 and pion_iso == -2)
    ):
        return incl_spn_pi_plus_phe(sqrt_s)

    elif (
        (nucleon_iso == +1 and pion_iso == -2)
        or
        (nucleon_iso == -1 and pion_iso == +2)
    ):
        return incl_spn_pi_minus_phe(sqrt_s)

    elif pion_iso == 0:
        return 0.5 * (
            incl_spn_pi_plus_phe(sqrt_s)
            + incl_spn_pi_minus_phe(sqrt_s)
        )

    raise RuntimeError("Unknown pi-N configuration")


def incl_interaction_distance_piN(pion_ke_mev):
    """
    geometricCross.h uses the largest of the six
    pi+/pi-/pi0 on p/n total cross sections.

    Returns:
        interaction distance [fm]
        largest pi-N cross section [mb]
    """

    # Input pp in the original code is a charged-pion
    # four-vector at the requested kinetic energy.
    pz = np.sqrt(
        (M_PIC_MEV + pion_ke_mev)**2
        - M_PIC_MEV**2
    )

    sigmas = []

    for pion in ["PiPlus", "PiMinus", "PiZero"]:
        for nucleon in ["Proton", "Neutron"]:

            sigmas.append(
                incl_piN_total(
                    pion,
                    nucleon,
                    pion_ke_mev,
                    pz,
                )
            )

    largest_sigma_mb = max(sigmas)

    # Header:
    # interactionDistance = sqrt(sigma / (10*pi))
    distance_fm = np.sqrt(
        largest_sigma_mb / (10.0 * PI)
    )

    return distance_fm, largest_sigma_mb

# ============================================================
# INCL maximum impact parameter and throwing cross section
# ============================================================

def incl_minimum_distance_piplus(
    pion_ke_mev,
    A=40,
    Z=18,
):
    """
    Translation of minimumDistance() for Pi+.

    This is the Coulomb minimum-distance term used by
    geometricCross.h.
    """

    projectile_mass = M_PIC_MEV
    nucleus_mass = incl_real_nucleus_mass(A, Z)

    reduced_mass = (
        projectile_mass * nucleus_mass
        / (projectile_mass + nucleus_mass)
    )

    kinetic_energy_cm = (
        pion_ke_mev
        * reduced_mass
        / projectile_mass
    )

    return (
        1.439964
        * Z
        * projectile_mass
        / (kinetic_energy_cm * reduced_mass)
    )


def incl_max_impact_parameter(
    pion_ke_mev,
    A=40,
    Z=18,
):
    """
    Translation of maxImpactParameter("PiPlus", ...).
    Returns bmax in fm.
    """

    minimum_distance = incl_minimum_distance_piplus(
        pion_ke_mev,
        A=A,
        Z=Z,
    )

    nuclear_radius = incl_maximum_nuclear_radius(
        A,
        Z,
    )

    interaction_distance, sigma_piN = (
        incl_interaction_distance_piN(
            pion_ke_mev
        )
    )

    rmax = nuclear_radius + interaction_distance

    bmax2 = (
        rmax
        * (rmax - minimum_distance)
    )

    if bmax2 <= 0.0:
        return 0.0

    return np.sqrt(bmax2)


def incl_scaling_mb(
    pion_ke_mev,
    A=40,
    Z=18,
):
    """
    Total INCL sampled geometric area in mb.
    """

    bmax_fm = incl_max_impact_parameter(
        pion_ke_mev,
        A=A,
        Z=Z,
    )

    # 1 fm^2 = 10 mb
    return PI * bmax_fm**2 * 10.0

def generator_scaling_mb(
    generator,
    energy_mev,
    A=40,
    Z=18,
):
    if generator == "INCL":
        return incl_scaling_mb(
            energy_mev,
            A=A,
            Z=Z,
        )

    return default_scaling_mb(A)
# ============================================================
# LADS Table 5: Ar(pi+, X), extrapolated to 0 MeV threshold
#
# Keys are (Np, Nn, Nd)
#
# Measurements:
#     (central value [mb], 1-sigma uncertainty [mb])
#
# Upper limits are stored separately and should NOT be
# treated as Gaussian measurements.
# ============================================================

LADS_0MEV = {
    70: {
        (3,0,0): (11.8, 3.6),   # 3p
        (2,0,0): (94.0, 23.0),  # 2p
        (2,1,0): (40.0, 12.0),  # 2p1n
        (2,0,1): (5.5, 1.9),    # 2pd
        (1,0,1): (18.0, 5.0),   # pd
        (1,1,1): (8.3, 2.9),    # pdn
    },

    118: {
        (4,0,0): (2.1, 1.0),    # 4p
        (3,0,0): (35.3, 8.1),   # 3p
        (3,1,0): (13.2, 3.2),   # 3pn
        (2,0,0): (110.0, 28.0), # 2p
        (2,1,0): (91.0, 21.0),  # 2p1n
        (3,0,1): (2.4, 1.0),    # 3pd
        (1,0,2): (2.5, 1.0),    # p2d
        (2,1,1): (8.3, 2.2),    # 2pdn
        (2,0,1): (15.0, 3.5),   # 2pd
        (1,0,1): (18.0, 4.3),   # pd
        (1,1,1): (18.0, 5.0),   # pdn
    },

    162: {
        (5,0,0): (0.25, 0.20),  # 5p
        (4,0,0): (4.9, 1.2),    # 4p
        (4,1,0): (3.9, 1.3),    # 4pn
        (3,0,0): (47.0, 10.0),  # 3p
        (3,1,0): (31.8, 8.0),   # 3pn
        (2,0,0): (79.0, 16.0),  # 2p
        (2,1,0): (123.0, 23.0), # 2p1n
        (3,1,1): (2.2, 1.0),    # 3pdn
        (3,0,1): (3.8, 1.0),    # 3pd
        (2,1,1): (12.0, 3.2),   # 2pdn
        (2,0,1): (12.0, 2.4),   # 2pd
        (1,0,1): (6.4, 1.7),    # pd
        (1,1,1): (16.0, 4.0),   # pdn
    },

    239: {
        (5,0,0): (0.64, 0.13),
        (4,0,0): (5.1, 1.0),
        (4,1,0): (7.4, 1.8),
        (3,0,0): (28.4, 4.0),
        (3,1,0): (33.2, 7.5),
        (2,0,0): (43.6, 5.2),
        (2,1,0): (75.0, 10.0),
        (2,2,0): (21.0, 8.0),
        (3,1,1): (6.3, 1.3),    # 3pdn
        (2,0,2): (2.4, 0.5),    # 2p2d
        (3,0,1): (5.5, 1.1),    # 3pd
        (1,1,2): (3.6, 1.0),    # p2dn
        (1,0,2): (0.7, 0.2),    # p2d
        (2,1,1): (19.0, 4.0),   # 2pdn
        (2,0,1): (7.9, 1.4),    # 2pd
        (1,0,1): (4.2, 1.0),    # pd
        (1,1,1): (10.6, 2.5),   # pdn
        (1,2,1): (6.0, 1.5),    # pd2n
    },

    330: {
        (6,0,0): (0.13, 0.04),  # 6p
        (5,0,0): (0.20, 0.04),  # 5p
        (5,1,0): (1.6, 0.3),    # 5pn
        (4,0,0): (3.2, 0.6),    # 4p
        (4,1,0): (3.7, 1.0),    # 4pn
        (4,2,0): (6.1, 1.2),    # 4p2n
        (3,0,0): (14.5, 2.6),   # 3p
        (3,1,0): (16.0, 3.9),   # 3pn
        (3,2,0): (13.5, 4.4),   # 3p2n
        (3,3,0): (5.4, 2.3),    # 3p3n
        (2,0,0): (14.3, 2.7),   # 2p
        (2,1,0): (31.9, 5.4),   # 2p1n
        (2,2,0): (26.4, 8.4),   # 2p2n
        (2,3,0): (9.1, 2.1),    # 2p3n
        (3,1,1): (17.6, 3.3),   # 3pdn
        (2,0,2): (3.9, 1.0),    # 2p2d
        (3,0,1): (1.8, 1.0),    # 3pd
        (1,1,2): (6.4, 1.1),    # p2dn
        (2,1,1): (24.8, 4.4),   # 2pdn
        (1,2,1): (20.3, 4.5),   # pd2n
    },
}


LADS_0MEV_UL = {
    70: {
        (3,1,0): 1.7,   # 3pn
        (1,0,2): 2.1,   # p2d
        (2,1,1): 1.1,   # 2pdn
        (0,0,2): 3.5,   # 2d
        (0,1,2): 2.2,   # 2dn
    },

    118: {
        (2,0,2): 2.0,   # 2p2d
        (1,1,2): 2.2,   # p2dn
        (0,0,2): 2.8,   # 2d
        (0,1,2): 3.7,   # 2dn
    },

    162: {
        (2,2,0): 10.0,  # 2p2n
        (2,0,2): 2.0,   # 2p2d
        (1,1,2): 2.4,   # p2dn
        (1,0,2): 2.2,   # p2d
        (0,0,2): 1.2,   # 2d
        (0,1,2): 2.8,   # 2dn
    },

    239: {
        (3,2,0): 3.2,   # 3p2n
        (2,3,0): 1.0,   # 2p3n
        (0,0,2): 0.1,   # 2d
        (0,1,2): 2.7,   # 2dn
    },

    330: {
        (1,0,1): 2.2,   # pd
        (0,1,2): 3.6,   # 2dn
    },
}


LADS_SUM_0MEV = {
    70:  (180.0, 43.0),
    118: (320.0, 65.0),
    162: (351.0, 40.0),
    239: (283.0, 28.0),
    330: (225.0, 17.0),
}
def lads_common_lambda2(energy):
    """
    Reconstruct an effective common fractional systematic
    from the individual Table 5 errors and the published sum.

    This is a covariance MODEL, not a published LADS
    covariance matrix.
    """

    values = np.array([
        x
        for x, err in LADS_0MEV[energy].values()
    ])

    errors = np.array([
        err
        for x, err in LADS_0MEV[energy].values()
    ])

    total, total_err = LADS_SUM_0MEV[energy]

    numerator = (
        total_err**2
        - np.sum(errors**2)
    )

    denominator = (
        total**2
        - np.sum(values**2)
    )

    lambda2 = numerator / denominator

    # Numerical / model-protection
    return max(lambda2, 0.0)


def lads_xsec_for_keys(energy, keys):
    """
    Sum measured LADS channels only.

    Returns:
        xsec
        naive error assuming independent channels
        reconstructed correlated error
    """

    measured = LADS_0MEV[energy]

    # Only actual measurements; ULs and dashes are excluded.
    used_keys = [
        key for key in keys
        if key in measured
    ]

    if len(used_keys) == 0:
        return np.nan, np.nan, np.nan, []

    values = np.array([
        measured[key][0]
        for key in used_keys
    ])

    errors = np.array([
        measured[key][1]
        for key in used_keys
    ])

    total = values.sum()

    # Naive independent error
    err_naive = np.sqrt(
        np.sum(errors**2)
    )

    # Common-systematic covariance model
    lambda2 = lads_common_lambda2(energy)

    variance_corr = (
        np.sum(errors**2)
        + lambda2 * (
            total**2
            - np.sum(values**2)
        )
    )

    err_corr = np.sqrt(
        max(variance_corr, 0.0)
    )

    return total, err_naive, err_corr, used_keys
