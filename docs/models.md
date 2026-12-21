This is the complete list of FlashMD we make available through this library.

| Name                                  | Available timesteps (fs)        | Description                                                                          |
|---------------------------------------|---------------------------------|--------------------------------------------------------------------------------------|
| ``pet-mad-s-v1.5``                    | ``2, 4, 8, 16, 32, 64, 128``    | Based on the PET-MAD-S v1.5 universal MLIP (r2SCAN). Latest, recommended and default |
| ``pet-omatpes-v2``                    | ``1, 2, 4, 8, 16, 32, 64, 128`` | New version of the ``pet-omatpes`` models, more robust at high temperatures          |
| ``pet-omatpes``                       | ``1, 2, 4, 8, 16, 32, 64, 128`` | Trained on the MATPES-r2SCAN dataset                                                 |
| ``pet-omatpes`` (``symplectic=True``) | ``2, 16``                       | Symplectic FlashMD models, used together with the ``pet-omatpes`` model              |
