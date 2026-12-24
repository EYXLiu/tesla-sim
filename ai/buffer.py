
class RolloutBuffer:
    def __init__(self):
        self.observations = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

    def add_batch(
        self,
        observations,
        actions,
        log_probs,
        rewards,
        dones,
        values
    ):
        self.observations.append(observations)
        self.actions.append(actions)
        self.log_probs.append(log_probs)
        self.rewards.append(rewards)
        self.dones.append(dones)
        self.values.append(values)

    def clear(self):
        self.__init__()
