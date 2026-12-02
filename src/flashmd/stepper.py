# from ..utils.pretrained import load_pretrained_models
import ase.units
import torch
import vesin.metatomic
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import AtomisticModel, ModelEvaluationOptions, ModelOutput, System

from .constraints import enforce_physical_constraints


def _in_com_frame(system: System) -> System:
    """Build a model input with the whole-system center-of-mass velocity removed."""
    masses = system.get_data("masses").block().values
    momenta = system.get_data("momenta").block().values
    v_com = momenta.sum(dim=0) / masses.sum()
    internal_momenta = momenta - masses.unsqueeze(-1) * v_com

    centered = System(system.types, system.positions, system.cell, system.pbc)
    for options in system.known_neighbor_lists():
        centered.add_neighbor_list(options, system.get_neighbor_list(options))
    for name in system.known_data():
        data = system.get_data(name)
        if name in ("momenta", "momentum"):
            block = data.block()
            data = TensorMap(
                data.keys,
                [
                    TensorBlock(
                        internal_momenta,
                        block.samples,
                        block.components,
                        block.properties,
                    )
                ],
            )
        centered.add_data(name, data)
    return centered


class FlashMDStepper:
    def __init__(
        self,
        model: AtomisticModel,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.time_step = float(model.module.timestep) * ase.units.fs

        # one of these for each model:
        self.evaluation_options = ModelEvaluationOptions(
            length_unit="Angstrom",
            outputs={
                "positions": ModelOutput(per_atom=True),
                "momenta": ModelOutput(per_atom=True),
            },
        )

        self.dtype = getattr(torch, self.model.capabilities().dtype)
        self.device = device
        self.neighbor_list_calculators = vesin.metatomic.neighbor_lists_for_model(
            "angstrom", self.model
        )

        # vesin's CUDA brute_force algorithm is broken for triclinic cells,
        # so we use cell_list for all CUDA calculations to avoid potential issues. See
        # https://github.com/Luthaf/vesin/issues/157
        for neighbor_list in self.neighbor_list_calculators:
            neighbor_list._nl.algorithm = "cell_list"

    def step(self, system: System):
        if system.device.type != self.device.type:
            raise ValueError("System device does not match stepper device.")
        if system.positions.dtype != self.dtype:
            raise ValueError("System dtype does not match stepper dtype.")

        for calculator in self.neighbor_list_calculators:
            calculator.add_neighbor_list(system)

        masses = system.get_data("masses").block().values
        model_outputs = self.model(
            [_in_com_frame(system)], self.evaluation_options, check_consistency=False
        )
        # Use the lab-frame input to restore its COM drift and total momentum.
        model_outputs = enforce_physical_constraints(
            [system], model_outputs, timestep=self.time_step
        )

        new_q = model_outputs["positions"].block().values.squeeze(-1)
        new_p = model_outputs["momenta"].block().values.squeeze(-1)

        new_system = System(
            positions=new_q,
            types=system.types,
            cell=system.cell,
            pbc=system.pbc,
        )
        n = len(new_system)
        atom_samples = Labels(
            names=["system", "atom"],
            values=torch.vstack(
                [
                    torch.full((n,), 0, device=self.device),
                    torch.arange(n, device=self.device),
                ]
            ).T,
            assume_unique=True,
        )
        new_system.add_data(
            "momenta",
            TensorMap(
                keys=Labels.single().to(self.device),
                blocks=[
                    TensorBlock(
                        values=new_p.unsqueeze(-1),
                        samples=atom_samples,
                        components=[
                            Labels(
                                names="xyz",
                                values=torch.tensor(
                                    [[0], [1], [2]], device=self.device
                                ),
                            )
                        ],
                        properties=Labels.single().to(self.device),
                    )
                ],
            ),
        )
        new_system.add_data(
            "masses",
            TensorMap(
                keys=Labels.single().to(self.device),
                blocks=[
                    TensorBlock(
                        values=masses,
                        samples=atom_samples,
                        components=[],
                        properties=Labels.single().to(self.device),
                    )
                ],
            ),
        )
        return new_system
