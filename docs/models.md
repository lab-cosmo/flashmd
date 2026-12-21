This is the complete list of FlashMD we make available through this library.

| Name                | Available timesteps (fs)        | Description                                                                 |
|---------------------|---------------------------------|-----------------------------------------------------------------------------|
| ``pet-mad-s-v1.5``  | ``2, 4, 8, 16, 32, 64, 128``    | Based on the PET-MAD-S v1.5 universal MLIP (r2SCAN). Latest, recommended and default |
| ``pet-omatpes-v2``  | ``1, 2, 4, 8, 16, 32, 64, 128`` | New version of the ``pet-omatpes`` models, more robust at high temperatures |
| ``pet-omatpes``     | ``1, 2, 4, 8, 16, 32, 64, 128`` | Trained on the MATPES-r2SCAN dataset; also available as symplectic models (see below) |

## Symplectic models

For the ``pet-omatpes`` MLIP, symplectic FlashMD models are also available, for time
steps of 2 and 16 fs. Each step starts from the prediction of the regular FlashMD model
and refines it with the symplectic model through a fixed-point (Anderson) iteration on
the midpoint of the step, which makes the integrator symplectic. Get them with
``symplectic=True``, and pass both models as a tuple to the integrator (ASE
``VelocityVerlet`` or the i-PI driver):

```py
import ase.build
import ase.units
import torch
from ase.md.velocitydistribution import thermalize_momenta

from flashmd import get_pretrained
from flashmd.ase import EnergyCalculator
from flashmd.ase.velocity_verlet import VelocityVerlet

atoms = ase.build.bulk("Al", "fcc", cubic=True)
thermalize_momenta(atoms, temperature_K=300)

device = "cuda" if torch.cuda.is_available() else "cpu"
energy_model, flashmd_model, symplectic_model = get_pretrained(
    "pet-omatpes", time_step=16, symplectic=True
)
atoms.calc = EnergyCalculator(energy_model, device=device)

dyn = VelocityVerlet(
    atoms=atoms,
    timestep=16 * ase.units.fs,
    model=(flashmd_model, symplectic_model),
    device=device,
)
dyn.run(100)
```

The solver can be tuned by passing ``(symplectic_model, config)`` instead of
``symplectic_model``, e.g. ``{"tol": 1e-5, "max_iter": 50}`` (the defaults).
