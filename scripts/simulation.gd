
extends Node

@export var port: int = 4242

@export var car_scene: PackedScene
@export var car_count: int = 64

@export var stuck_timeout: float = 5.0
@export var stuck_check_interval: float = 0.5
@export var stuck_distance_threshold: float = 0.5

@export var target_position: Vector3 = Vector3(30, 0, 30)
@export var target_height: float = 0.0
@export var goal_radius: float = 2.0

@export var raycast_distance: float = 50.0
@export var physics_frames_per_step: int = 4

var server := TCPServer.new()
var peer: StreamPeerTCP
var input_buffer := ""

var pending_step := false
var frames_remaining := 0

var cars: Array[RigidBody3D] = []
var initial_transforms: Array[Transform3D] = []

var stuck_timers: Array[float] = []
var stuck_check_timers: Array[float] = []
var stuck_check_positions: Array[Vector3] = []
var previous_distances: Array[float] = []

var car_done: Array[bool] = []
var car_success: Array[bool] = []


var ray_directions := [
	# Horizontal
	Vector3.FORWARD,
	Vector3(1, 0, -1).normalized(),
	Vector3.RIGHT,
	Vector3(1, 0, 1).normalized(),
	Vector3.BACK,
	Vector3(-1, 0, 1).normalized(),
	Vector3.LEFT,
	Vector3(-1, 0, -1).normalized(),

	# Vertical
	Vector3.UP,
	Vector3.DOWN,

	# Diagonal vertical
	Vector3(0, 1, -1).normalized(),
	Vector3(0, -1, -1).normalized(),
	Vector3(0, 1, 1).normalized(),
	Vector3(0, -1, 1).normalized()
]


func _ready() -> void:

	process_mode = Node.PROCESS_MODE_ALWAYS
	get_tree().paused = true

	spawn_cars()

	var error = server.listen(port, "127.0.0.1")

	if error != OK:
		push_error("Could not start TCP server")


func spawn_cars() -> void:

	if car_scene == null:
		push_error("Car scene has not been assigned!")
		return

	for i in range(car_count):

		var new_car := car_scene.instantiate() as RigidBody3D

		add_child(new_car)

		new_car.process_mode = Node.PROCESS_MODE_PAUSABLE
		new_car.global_position = Vector3(0, 2.0, 0)

		cars.append(new_car)
		initial_transforms.append(new_car.global_transform)

		stuck_timers.append(0.0)
		stuck_check_timers.append(0.0)
		stuck_check_positions.append(new_car.global_position)

		car_done.append(false)
		car_success.append(false)
		previous_distances.append(new_car.global_position.distance_to(target_position))


func _process(_delta: float) -> void:

	if peer == null and server.is_connection_available():

		peer = server.take_connection()
		input_buffer = ""

		print("Python connected!")

	if peer == null:
		return

	peer.poll()

	if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:

		peer = null
		pending_step = false
		frames_remaining = 0

		return

	var available := peer.get_available_bytes()

	if available > 0:

		var result = peer.get_data(available)

		if result[0] == OK:
			input_buffer += result[1].get_string_from_utf8()

	while input_buffer.contains("\n"):

		var newline_index := input_buffer.find("\n")

		var line := input_buffer.substr(
			0,
			newline_index
		).strip_edges()

		input_buffer = input_buffer.substr(newline_index + 1)

		if not line.is_empty():
			handle_command(line)


# =========================================================
# PHYSICS STEP
# =========================================================

func _physics_process(delta: float) -> void:

	if not pending_step:
		return

	if frames_remaining <= 0:
		get_tree().paused = true
		complete_step()
		return

	for i in range(cars.size()):

		if car_done[i]:
			continue

		var current_car = cars[i]

		var crashed = current_car.global_position.y < -2.0

		var goal_distance = current_car.global_position.distance_to(
			target_position
		)

		var reached_goal = goal_distance < goal_radius

		stuck_check_timers[i] += delta

		if stuck_check_timers[i] >= stuck_check_interval:

			var distance_moved = current_car.global_position.distance_to(
				stuck_check_positions[i]
			)

			if distance_moved < stuck_distance_threshold:

				stuck_timers[i] += stuck_check_timers[i]

			else:

				stuck_timers[i] = 0.0

			stuck_check_positions[i] = current_car.global_position
			stuck_check_timers[i] = 0.0

		var stuck = stuck_timers[i] >= stuck_timeout

		if crashed or stuck or reached_goal:

			car_done[i] = true
			car_success[i] = reached_goal and not crashed and not stuck

			current_car.freeze = true

	frames_remaining -= 1


# =========================================================
# SEND RESULTS AFTER EACH ACTION
# =========================================================

func complete_step() -> void:

	var observations: Array = []
	var rewards: Array = []
	var dones: Array = []
	var successes: Array = []

	for i in range(cars.size()):

		var current_car = cars[i]

		observations.append(get_observation(current_car))

		var reward = calculate_reward(current_car, i)

		if car_done[i] and not car_success[i]:
			reward -= 30.0

		if car_success[i]:
			reward += 20.0

		rewards.append(reward)
		dones.append(car_done[i])
		successes.append(car_success[i])

	pending_step = false

	send_response({
		"observations": observations,
		"rewards": rewards,
		"dones": dones,
		"successes": successes
	})


# =========================================================
# TCP COMMAND HANDLING
# =========================================================

func handle_command(line: String) -> void:

	if pending_step:

		send_response({
			"error": "Previous step still running"
		})

		return

	var message = JSON.parse_string(line)

	if not message is Dictionary:

		send_response({
			"error": "Invalid JSON command"
		})

		return

	match message.get("cmd", ""):

		"step_batch":

			var actions = message.get("actions", [])

			if not actions is Array or actions.size() != cars.size():

				send_response({
					"error": "Expected one action per car"
				})

				return

			for i in range(cars.size()):

				if not actions[i] is Dictionary:

					send_response({
						"error": "Invalid action"
					})

					return

			for i in range(cars.size()):

				if not car_done[i]:

					cars[i].call(
						"set_ai_action",
						actions[i]
					)

			frames_remaining = max(
				int(message.get("frames", physics_frames_per_step)),
				1
			)

			pending_step = true
			get_tree().paused = false


		"observe_batch":

			var observations: Array = []

			for current_car in cars:
				observations.append(get_observation(current_car))

			send_response({
				"observations": observations
			})


		"reset_batch":

			for i in range(cars.size()):
				reset_car(i)

			await get_tree().physics_frame

			var observations: Array = []

			for current_car in cars:
				observations.append(get_observation(current_car))

			send_response({
				"observations": observations
			})


		"reset_indices":

			var indices = message.get("indices", [])

			for value in indices:
				if value is float or value is int:
					reset_car(int(value))

			await get_tree().physics_frame

			var observations: Array = []

			for current_car in cars:
				observations.append(get_observation(current_car))

			send_response({
				"observations": observations
			})


		_:

			send_response({
				"error": "Unknown command"
			})


# =========================================================
# RESET
# =========================================================

func reset_car(index: int) -> void:

	if index < 0 or index >= cars.size():
		return

	cars[index].reset_car(initial_transforms[index])

	cars[index].freeze = false
	cars[index].sleeping = false

	stuck_timers[index] = 0.0
	stuck_check_timers[index] = 0.0

	stuck_check_positions[index] = cars[index].global_position

	car_done[index] = false
	car_success[index] = false
	previous_distances[index] = cars[index].global_position.distance_to(target_position)


# =========================================================
# OBSERVATIONS
# =========================================================

func get_observation(current_car: RigidBody3D) -> Dictionary:

	var up_direction = (
		current_car.global_transform.basis.y.normalized()
	)

	var local_velocity = (
		current_car.global_transform.basis.inverse()
		* current_car.linear_velocity
	)

	var goal_direction = (
		target_position - current_car.global_position
	)

	var goal_distance = goal_direction.length()

	var local_goal_direction = (
		current_car.global_transform.basis.inverse()
		* goal_direction.normalized()
	)

	return {
		"position": vector_to_array(current_car.global_position),
		"velocity": vector_to_array(current_car.linear_velocity),
		"local_velocity": vector_to_array(local_velocity),
		"rotation": vector_to_array(current_car.global_rotation),
		"angular_velocity": vector_to_array(current_car.angular_velocity),
		"up_direction": vector_to_array(up_direction),

		"altitude_error": (
			current_car.global_position.y - target_height
		),

		"goal_position": vector_to_array(target_position),
		"goal_direction": vector_to_array(goal_direction),
		"local_goal_direction": vector_to_array(local_goal_direction),
		"goal_distance": goal_distance,

		"surroundings": get_surroundings(current_car)
	}


# =========================================================
# RAYCASTS
# =========================================================

func get_surroundings(current_car: RigidBody3D) -> Array:

	var results: Array = []

	var space_state = (
		current_car.get_world_3d().direct_space_state
	)

	for direction in ray_directions:

		var world_direction = (
			current_car.global_transform.basis
			* direction
		).normalized()

		var origin = current_car.global_position

		var end = origin + world_direction * raycast_distance

		var query = PhysicsRayQueryParameters3D.create(
			origin,
			end
		)

		query.exclude = [current_car.get_rid()]
		query.collision_mask = current_car.collision_mask

		var hit = space_state.intersect_ray(query)

		if hit.is_empty():

			results.append(raycast_distance)

		else:

			results.append(
				origin.distance_to(hit.position)
			)

	return results

# =========================================================
# REWARD
# =========================================================

func calculate_reward(current_car: RigidBody3D, index: int) -> float:
	var distance := current_car.global_position.distance_to(target_position)
	var reward := previous_distances[index] - distance
	previous_distances[index] = distance

	var up := current_car.global_transform.basis.y.normalized()
	reward -= (1.0 - up.dot(Vector3.UP)) * 0.02
	reward -= abs(current_car.linear_velocity.y) * 0.001
	return reward


# =========================================================
# HELPERS
# =========================================================

func vector_to_array(v: Vector3) -> Array:
	return [v.x, v.y, v.z]


func send_response(data: Dictionary) -> void:

	if peer == null:
		return

	var json := JSON.stringify(data) + "\n"

	peer.put_data(json.to_utf8_buffer())
