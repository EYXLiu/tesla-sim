
import socket
import json

class RocketCarEnvironment:

    def __init__(self, host="127.0.0.1", port=4242):
        self.socket = socket.create_connection(
            (host, port),
            timeout=10
        )

        self.socket.settimeout(None)

        self.reader = self.socket.makefile(
            "r",
            encoding="utf-8"
        )

    def send(self, message):
        self.socket.sendall(
            (json.dumps(message) + "\n").encode("utf-8")
        )

        response = self.reader.readline()

        if not response:
            raise ConnectionError("Godot disconnected")

        result = json.loads(response)

        if "error" in result:
            raise RuntimeError(result["error"])

        return result

    def reset(self):
        result = self.send({"cmd": "reset_batch"})

        return result["observations"]

    def step(self, actions, frames=4):
        result = self.send({
            "cmd": "step_batch",
            "actions": actions,
            "frames": frames
        })

        return (
            result["observations"],
            result["rewards"],
            result["dones"],
            result["successes"]
        )
        
    def reset_indices(self, indices):

        result = self.send({
            "cmd": "reset_indices",
            "indices": indices
        })
        
        all_observations = result["observations"]

        return [
            all_observations[i]
            for i in indices
        ]


    def close(self):
        self.reader.close()
        self.socket.close()
