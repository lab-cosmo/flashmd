import ase.build
import ase.units
import numpy as np
import torch
from ase.md.velocitydistribution import thermalize_momenta

from flashmd import get_pretrained
from flashmd.ase.velocity_verlet import VelocityVerlet


def test_direct_step_is_galilean_covariant_on_gaas():
    _, model = get_pretrained("pet-omatpes", time_step=16)
    dt = 16 * ase.units.fs
    atoms = ase.build.bulk("GaAs", "zincblende", a=5.65, cubic=True)
    rng = np.random.default_rng(1216)
    atoms.positions += rng.normal(scale=0.012, size=atoms.positions.shape)
    thermalize_momenta(atoms, temperature_K=300, rng=rng)
    boosted = atoms.copy()
    velocity = np.array([0.005, -0.002, 0.003]) / ase.units.fs
    delta_p = atoms.get_masses()[:, None] * velocity
    boosted.set_momenta(atoms.get_momenta() + delta_p)

    with torch.inference_mode():
        for system in (atoms, boosted):
            VelocityVerlet(system, dt, model, device="cpu", rescale_energy=False).step()

    # Compare every Cartesian component. The COM constraint alone would pass
    # a test that only checked the net momentum or mean displacement.
    np.testing.assert_allclose(
        boosted.positions, atoms.positions + dt * velocity, rtol=0, atol=5e-6
    )
    np.testing.assert_allclose(
        boosted.get_momenta(), atoms.get_momenta() + delta_p, rtol=0, atol=1e-5
    )
