
extends Node

@export var car_path: NodePath
@export var port: int = 4242

var server := TCPServer.new()
var peer: StreamPeerTCP

var car: RigidBody3D

var input_buffer := ""
var pending_step := false
var frames_remaining := 0

@export var target_height: float = 5.0
var initial_transform: Transform3D

func _ready() -> void:
	car = get_node(car_path) as RigidBody3D
	initial_transform = car.global_transform

	if car == null:
		push_error("Car node not found. Check car_path.")
		return

	var error := server.listen(port, "127.0.0.1")

	if error != OK:
		push_error("TCP server failed to start: " + str(error))
		return

	print("TCP server listening on port ", port)


func _process(_delta: float) -> void:
	if peer == null and server.is_connection_available():
		peer = server.take_connection()
		input_buffer = ""
		print("Python connected!" )

	if peer == null:
		return

	peer.poll()

	if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		print("Python disconnected.")
		peer = null
		pending_step = false
		return

	var available := peer.get_available_bytes()

	if available > 0:
		var result := peer.get_data(available)

		if result[0] == OK:
			input_buffer += result[1].get_string_from_utf8()

	while input_buffer.contains("\n"):
		var newline_index := input_buffer.find("\n")
		var line := input_buffer.substr(0, newline_index).strip_edges()

		input_buffer = input_buffer.substr(newline_index + 1)

		if not line.is_empty():
			handle_command(line)


func handle_command(line: String) -> void:
	if pending_step:
		send_response({"error": "A step is already running"})
		return

	var message = JSON.parse_string(line)

	if not message is Dictionary:
		send_response({"error": "Invalid JSON"})
		return

	match message.get("cmd", ""):
		"step":
			var action = message.get("action", {})

			if not action is Dictionary:
				send_response({"error": "Action must be a dictionary"})
				return

			var frames := clampi(
				int(message.get("frames", 4)),
				1,
				1000
			)

			car.set_ai_action(action)

			frames_remaining = frames
			pending_step = true

		"observe":
			send_response({
				"observation": get_observation()
			})

		"reset":
			car.reset_car(initial_transform)

			send_response({
				"observation": get_observation(),
				"done": is_episode_done(),
				"reward": calculate_reward()
			})

		_:
			send_response({"error": "Unknown command"})


func _physics_process(_delta: float) -> void:
	if not pending_step:
		return

	frames_remaining -= 1

	if frames_remaining <= 0:
		pending_step = false

		send_response({
			"observation": get_observation(),
			"done": false,
			"reward": 0.0
		})



func get_observation() -> Dictionary:
	var up_direction := car.global_transform.basis.y.normalized()

	var local_velocity := car.global_transform.basis.inverse() * car.linear_velocity

	var altitude_error := car.global_position.y - target_height

	return {
		"position": vector_to_array(car.global_position),
		"velocity": vector_to_array(car.linear_velocity),
		"local_velocity": vector_to_array(local_velocity),
		"rotation": vector_to_array(car.global_rotation),
		"angular_velocity": vector_to_array(car.angular_velocity),
		"up_direction": vector_to_array(up_direction),
		"altitude_error": altitude_error
	}



func vector_to_array(v: Vector3) -> Array:
	return [v.x, v.y, v.z]


func send_response(data: Dictionary) -> void:
	if peer == null:
		return

	var json := JSON.stringify(data) + "\n"
	var error := peer.put_data(json.to_utf8_buffer())

	if error != OK:
		push_warning("Failed to send TCP response: " + str(error))

# PPO

func calculate_reward() -> float:
	var height_error: float = abs(car.global_position.y - target_height)

	var horizontal_speed := Vector2(
		car.linear_velocity.x,
		car.linear_velocity.z
	).length()

	var vertical_speed: float = abs(car.linear_velocity.y)

	var up_direction := car.global_transform.basis.y.normalized()
	var tilt := acos(clampf(up_direction.dot(Vector3.UP), -1.0, 1.0))

	var reward := 0.0

	reward += exp(-height_error)
	reward -= 0.05 * horizontal_speed
	reward -= 0.05 * vertical_speed
	reward -= 0.25 * tilt

	return reward


func is_episode_done() -> bool:
	var position := car.global_position

	var up_direction := car.global_transform.basis.y.normalized()
	var tilt := acos(clampf(up_direction.dot(Vector3.UP), -1.0, 1.0))

	if position.y < -2.0 or position.y > 20.0:
		return true

	if abs(position.x) > 50.0 or abs(position.z) > 50.0:
		return true

	if tilt > deg_to_rad(120.0):
		return true

	return false
