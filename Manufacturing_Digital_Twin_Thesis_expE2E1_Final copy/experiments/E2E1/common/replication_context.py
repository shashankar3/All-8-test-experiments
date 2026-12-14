


from dataclasses import dataclass
from typing import Dict, Any

from system_b.digital_twin import DigitalTwin

from experiments.E2E1 import config

from experiments.E2E1.common.seed_manager import (
    SeedManager,
)

from experiments.E2E1.common.ground_truth_recorder import (
    GroundTruthRecorder,
)

from experiments.E2E1.common.event_router import (
    E2E1EventRouter,
)


@dataclass
class ReplicationContext:
    

    replication_index: int

    seed_manager: SeedManager

    ground_truth_recorder: GroundTruthRecorder

    adaptive_twin: DigitalTwin

    static_twin: DigitalTwin

    event_router: E2E1EventRouter

  

    @classmethod
    def create(
        cls,
        replication_index: int,
    ) -> "ReplicationContext":
        

        if replication_index < 0:
            raise ValueError(
                "replication_index cannot be negative."
            )

        if replication_index >= config.NUM_REPLICATIONS:
            raise ValueError(
                "replication_index exceeds configured "
                "number of replications."
            )

    

        seed_manager = SeedManager(
            replication_index=replication_index
        )

        seed_manager.validate()

     

        seed_manager.seed_system_a()

      

        ground_truth_recorder = GroundTruthRecorder()

       

        adaptive_twin = DigitalTwin()

        static_twin = DigitalTwin()

   

        adaptive_twin.start_training()

        static_twin.start_training()

   

        event_router = E2E1EventRouter(
            ground_truth_recorder=ground_truth_recorder,
            adaptive_twin=adaptive_twin,
            static_twin=static_twin,
            seed_manager=seed_manager,
            training_end=config.TRAINING_TIME,
            evaluation_end=config.SIMULATION_END_TIME,
        )

        return cls(
            replication_index=replication_index,
            seed_manager=seed_manager,
            ground_truth_recorder=ground_truth_recorder,
            adaptive_twin=adaptive_twin,
            static_twin=static_twin,
            event_router=event_router,
        )



    def begin_evaluation(self) -> None:
       

        self.adaptive_twin.start_sliding_window_adaptive_validation(
            window_size=config.ADAPTIVE_WINDOW_SIZE
        )

   

    def summary(self) -> Dict[str, Any]:
       

        return {
            "replication_index": self.replication_index,

            "seed_values": (
                self.seed_manager
                .get_replication_seeds()
                .as_dict()
            ),

            "ground_truth": (
                self.ground_truth_recorder.summary()
            ),

            "routing": (
                self.event_router.summary()
            ),

            "adaptive_mode": (
                self.adaptive_twin.get_mode()
            ),

            "static_mode": (
                self.static_twin.get_mode()
            ),
        }
