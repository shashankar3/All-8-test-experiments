


import math

from system_a.simulation.behaviour_engine import (
    BehaviourEngine,
)


class E2E1BehaviourEngine(BehaviourEngine):
   

    def __init__(
        self,
        *args,
        processing_time_scale: float = 1.0,
        **kwargs,
    ) -> None:

        

        args = list(args)

        if len(args) >= 3:
            args[2] = 0.0
            kwargs.pop("drift_per_job", None)
        else:
            kwargs["drift_per_job"] = 0.0

        super().__init__(
            *args,
            **kwargs,
        )

    
        self.drift_per_job = 0.0

        self.set_processing_time_scale(
            processing_time_scale
        )



    def set_processing_time_scale(
        self,
        scale: float,
    ) -> None:
      

        if isinstance(scale, bool) or not isinstance(
            scale,
            (int, float),
        ):
            raise TypeError(
                "Processing-time scale must be numeric."
            )

        scale = float(scale)

        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(
                "Processing-time scale must be finite "
                "and greater than zero."
            )

        self.processing_time_scale = scale

    def get_processing_time_scale(self) -> float:


        return self.processing_time_scale



    def get_hidden_state(self):
      

        state = super().get_hidden_state()

        unscaled_mean = float(
            state["current_mean_processing_time"]
        )
        state["unscaled_machine_mean_processing_time"] = unscaled_mean
        state["current_mean_processing_time"] = (
            unscaled_mean * self.processing_time_scale
        )
        state["drift_per_job"] = 0.0
        state["processing_time_scale"] = self.processing_time_scale

        return state

  

    def sample_processing_time(self) -> float:
       

        original_duration = (
            super().sample_processing_time()
        )

        return (
            original_duration
            * self.processing_time_scale
        )



    def sample_worker_processing_time(
        self,
        worker_id: str,
    ) -> float:
      

        original_duration = (
            super().sample_worker_processing_time(
                worker_id
            )
        )

        return (
            original_duration
            * self.processing_time_scale
        )
