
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
        result = self.send({"cmd": "reset"})

        return result["observation"]

    def step(self, action, frames=4):
        result = self.send({
            "cmd": "step",
            "action": action,
            "frames": frames
        })

        return (
            result["observation"],
            result["reward"],
            result["done"]
        )

    def close(self):
        self.reader.close()
        self.socket.close()
