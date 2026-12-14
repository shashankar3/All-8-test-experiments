


from common_model.models.machine_state import MachineState

from system_b.digital_twin import DigitalTwin


class L3LearnerInterface:
  

    def __init__(self):
        self.digital_twin = None
        self.markov_chain = None

        self.reset()

   

    def reset(self):
      

        
        self.digital_twin = DigitalTwin()

       
        self.markov_chain = (
            self.digital_twin.behaviour_estimator
            .get_markov_chain()
        )

        event_receiver = self.digital_twin.event_receiver

      
        if not hasattr(
            event_receiver,
            "enable_transition_learning_only",
        ):
            raise RuntimeError(
                "EventReceiver does not contain "
                "enable_transition_learning_only(). "
                "Apply the previously discussed EventReceiver "
                "changes before running L3."
            )

        event_receiver.enable_transition_learning_only()

        # Disable unrelated functionality.
        event_receiver.disable_validation()
        event_receiver.disable_adaptation()
        event_receiver.disable_rolling_prediction()

     

        self.digital_twin.operational_state.reset()

        # Clear any remembered interrupted state.
        self.digital_twin.state_synchronizer.pre_failure_state = None

     
        self.digital_twin.behaviour_estimator.observe_state_transition(
            MachineState.IDLE
        )



        if (
            event_receiver.markov_chain
            is not self.markov_chain
        ):
            raise RuntimeError(
                "BehaviourEstimator and EventReceiver "
                "are not using the same MarkovChain instance."
            )

        


        if (
            self.digital_twin.operational_state.machine_state
            != MachineState.IDLE
        ):
            raise RuntimeError(
                "System B did not initialise in IDLE."
            )

  

        if self.get_total_transitions() != 0:
            raise RuntimeError(
                "Markov learner was not reset correctly. "
                "Transition counts are not empty."
            )



    def receive_event(self, event):
       

        result = self.digital_twin.receive(event)

        # Verify synchronisation.
        synchronized_state = (
            self.digital_twin.operational_state.machine_state
        )

        reported_state = result.get("new_state")

        if (
            reported_state is not None
            and reported_state != synchronized_state.name
        ):
            raise RuntimeError(
                "Event interpretation and synchronisation "
                "produced different states. "
                f"EventReceiver: {reported_state}; "
                f"Synchronizer: {synchronized_state.name}."
            )

        return result

   

    def receive_events(self, events):
    

        results = []

        for event in events:
            results.append(self.receive_event(event))

        return results


    def get_transition_counts(self):
      

        counts = {}

        for (
            current_state,
            next_state,
        ), count in self.markov_chain.transition_counts.items():

            key = (
                current_state.name,
                next_state.name,
            )

            counts[key] = count

        return counts



    def get_transition_matrix(self):
       

        states = list(MachineState)

        matrix = {}

        for current_state in states:

            matrix[current_state.name] = {}

            for next_state in states:

                probability = (
                    self.markov_chain.get_transition_probability(
                        current_state,
                        next_state,
                    )
                )

                matrix[current_state.name][next_state.name] = (
                    float(probability)
                )

        return matrix



    def get_current_state(self):
     

        return (
            self.digital_twin.operational_state
            .machine_state.name
        )

  

    def get_total_transitions(self):
       

        return sum(
            self.markov_chain.transition_counts.values()
        )
