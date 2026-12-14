

import random

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator

import numpy as np

from experiments.E2E1 import config





STREAM_OFFSETS = config.SEED_STREAM_OFFSETS
REPLICATION_STRIDE = config.REPLICATION_STRIDE




@dataclass(frozen=True)
class ReplicationSeeds:
  

    replication_index: int

    system_a_python: int
    worker_generation: int

    adaptive_twin: int
    static_twin: int

    def as_dict(self) -> Dict[str, int]:
        return {
            "replication_index": self.replication_index,
            "system_a_python": self.system_a_python,
            "worker_generation": self.worker_generation,
            "adaptive_twin": self.adaptive_twin,
            "static_twin": self.static_twin,
        }




class SeedManager:
    

    def __init__(
        self,
        replication_index: int,
    ) -> None:

        if not isinstance(replication_index, int):
            raise TypeError(
                "replication_index must be an integer."
            )

        if replication_index < 0:
            raise ValueError(
                "replication_index cannot be negative."
            )

        self.replication_index = replication_index

        self.base_seed = config.BASE_RANDOM_SEED

        self.seeds = self._generate_seeds()

      
        self._python_stream_states = {}
        self._numpy_stream_states = {}

 

    def get_seed(
        self,
        stream_name: str,
    ) -> int:

        if stream_name not in STREAM_OFFSETS:
            raise KeyError(
                f"Unknown seed stream: {stream_name}. "
                f"Available streams: {list(STREAM_OFFSETS)}"
            )

        return (
            self.base_seed
            + self.replication_index * REPLICATION_STRIDE
            + STREAM_OFFSETS[stream_name]
        )

    def _generate_seeds(self) -> ReplicationSeeds:

        return ReplicationSeeds(
            replication_index=self.replication_index,

            system_a_python=self.get_seed(
                "system_a_python"
            ),

            worker_generation=self.get_seed(
                "worker_generation"
            ),

            adaptive_twin=self.get_seed(
                "adaptive_twin"
            ),

            static_twin=self.get_seed(
                "static_twin"
            ),
        )

    def get_replication_seeds(self) -> ReplicationSeeds:
        return self.seeds

  

    def seed_system_a(self) -> None:
       

        random.seed(
            self.seeds.system_a_python
        )

    def get_worker_generation_seed(self) -> int:
      

        return self.seeds.worker_generation

   

    def _get_twin_stream_name(
        self,
        stream_name: str,
    ) -> None:

        if stream_name not in (
            "adaptive_twin",
            "static_twin",
        ):
            raise ValueError(
                "Isolated random streams are only supported "
                "for 'adaptive_twin' and 'static_twin'."
            )

    @contextmanager
    def isolated_random_stream(
        self,
        stream_name: str,
    ) -> Iterator[None]:
       

        self._get_twin_stream_name(stream_name)

      

        if stream_name not in self._python_stream_states:

            twin_seed = self.seeds.as_dict()[
                stream_name
            ]

            python_rng = random.Random(
                twin_seed
            )

            numpy_rng = np.random.RandomState(
                twin_seed
            )

            self._python_stream_states[
                stream_name
            ] = python_rng.getstate()

            self._numpy_stream_states[
                stream_name
            ] = numpy_rng.get_state()

   

        original_python_state = random.getstate()

        original_numpy_state = np.random.get_state()

        try:

     

            random.setstate(
                self._python_stream_states[
                    stream_name
                ]
            )

            np.random.set_state(
                self._numpy_stream_states[
                    stream_name
                ]
            )


            yield

        

            self._python_stream_states[
                stream_name
            ] = random.getstate()

            self._numpy_stream_states[
                stream_name
            ] = np.random.get_state()

        finally:

          

            random.setstate(
                original_python_state
            )

            np.random.set_state(
                original_numpy_state
            )



    def validate(self) -> bool:
   

        regenerated = self._generate_seeds()

        if regenerated != self.seeds:
            raise AssertionError(
                "Seed generation is not deterministic."
            )

        seed_values = [
            self.seeds.system_a_python,
            self.seeds.worker_generation,
            self.seeds.adaptive_twin,
            self.seeds.static_twin,
        ]

        if len(seed_values) != len(set(seed_values)):
            raise AssertionError(
                "Duplicate seeds detected within replication."
            )

        return True




def validate_seed_manager(
    number_of_replications: int = 20,
) -> bool:
   

    if number_of_replications <= 0:
        raise ValueError(
            "number_of_replications must be positive."
        )

    all_seeds = []

    for replication_index in range(
        number_of_replications
    ):

        manager = SeedManager(
            replication_index
        )

        manager.validate()

        all_seeds.extend(
            [
                manager.seeds.system_a_python,
                manager.seeds.worker_generation,
                manager.seeds.adaptive_twin,
                manager.seeds.static_twin,
            ]
        )

    if len(all_seeds) != len(set(all_seeds)):
        raise AssertionError(
            "Duplicate seeds detected across replications."
        )

    return True




if __name__ == "__main__":

    print("=" * 65)
    print("E2E1 SEED MANAGER VALIDATION")
    print("=" * 65)

    valid = validate_seed_manager(
        config.NUM_REPLICATIONS
    )

    print(
        f"Seed validation: {'PASSED' if valid else 'FAILED'}"
    )

    for replication_index in range(2):

        manager = SeedManager(
            replication_index
        )

        print()
        print(
            f"Replication {replication_index + 1}"
        )

        for name, seed in (
            manager.seeds.as_dict().items()
        ):

            print(
                f"{name:25s}: {seed}"
            )

    print()
    print("=" * 65)
